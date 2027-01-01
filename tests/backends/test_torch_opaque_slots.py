"""Concurrency, reset and lifetime contracts of the opaque slots behind full-graph capture."""

import gc
import threading
import weakref
from types import SimpleNamespace

import pytest

import structax as stx

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")

# A rendezvous that a correct lock makes impossible has to time out.
_BLOCKED = 0.5
_JOIN = 30


@pytest.fixture
def slots(monkeypatch):
    """The backend module with empty opaque tables, so no other test's slots take part."""
    from structax.backends import torch as backend

    torch._dynamo.reset()
    backend._pin_opaque_raw(None)
    monkeypatch.setattr(backend, "_opaque_box", SimpleNamespace())
    for name in ("_opaque_ids", "_opaque_eq"):
        monkeypatch.setattr(backend, name, {})
    monkeypatch.setattr(backend, "_opaque_instance_slots", [])
    yield backend
    # Graphs compiled here name slots of the temporary box.
    torch._dynamo.reset()


def _run_threads(*targets):
    errors = []

    def guarded(target):
        try:
            target()
        except BaseException as error:
            errors.append(error)

    threads = [threading.Thread(target=guarded, args=(t,), daemon=True) for t in targets]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(_JOIN)
    assert not any(thread.is_alive() for thread in threads), "opaque slot lookup deadlocked"
    if errors:
        raise errors[0]


class _Meeting:
    """Equal values that wait for the other thread after missing the equality table.

    The key takes the first hash, the lookup the second and the store the third.
    """

    def __init__(self, barrier):
        self.barrier = barrier
        self.hashes = 0

    def __eq__(self, other):
        return isinstance(other, _Meeting)

    def __hash__(self):
        self.hashes += 1
        if self.hashes == 3:
            try:
                self.barrier.wait(_BLOCKED)
            except threading.BrokenBarrierError:
                pass
        return 7


def test_concurrent_equal_values_share_one_slot(slots):
    barrier = threading.Barrier(2)
    values = [_Meeting(barrier), _Meeting(barrier)]
    names = [None, None]

    def pin(index):
        names[index] = slots._pin_opaque_raw(values[index])

    _run_threads(lambda: pin(0), lambda: pin(1))
    assert names[0] == names[1]
    assert len(vars(slots._opaque_box)) == 1


def test_pin_during_reset_pruning_keeps_its_slot_reclaimable(slots):
    """A slot pinned while another thread prunes must be tracked for the next reset."""
    pruning, pinned = threading.Event(), threading.Event()

    class _SlowKey:
        """Pause the pruning thread when it removes this value's equality entry."""

        armed = False

        def __hash__(self):
            if self.armed and threading.current_thread().name == "pruner":
                pruning.set()
                pinned.wait(_BLOCKED)
            return 11

    first = _SlowKey()
    slots._pin_opaque_raw(first)
    _SlowKey.armed = True
    torch._dynamo.reset()
    late = stx.Limits(max_dense_entries=41)
    names = {}

    def prune():
        threading.current_thread().name = "pruner"
        slots._pin_opaque_raw(stx.Limits(max_dense_entries=40))

    def pin():
        assert pruning.wait(_JOIN)
        names["late"] = slots._pin_opaque_raw(late)
        pinned.set()

    _run_threads(prune, pin)
    assert getattr(slots._opaque_box, names["late"]) is late
    torch._dynamo.reset()
    slots._pin_opaque_raw(stx.Limits(max_dense_entries=42))
    assert not hasattr(slots._opaque_box, names["late"])


def test_pinning_from_a_hash_reenters_the_lock(slots):
    inner = stx.Limits(max_dense_entries=51)

    class _Nested:
        def __hash__(self):
            slots._pin_opaque_raw(inner)
            return 13

    value, names = _Nested(), []
    _run_threads(lambda: names.append(slots._pin_opaque_raw(value)))
    assert getattr(slots._opaque_box, names[0]) is value


def test_finalizer_may_pin_while_slots_are_pruned(slots):
    """Dropping a pruned value can run user code, which must see consistent tables."""
    sibling = stx.Limits(max_dense_entries=61)
    names = []

    class _Finalized:
        __hash__ = None

        def __del__(self):
            names.append(slots._pin_opaque_raw(sibling))

    slots._pin_opaque_raw(_Finalized())
    slots._pin_opaque_raw(sibling)
    torch._dynamo.reset()
    slots._pin_opaque_raw(stx.Limits(max_dense_entries=62))
    gc.collect()
    assert len(names) == 1
    assert getattr(slots._opaque_box, names[0]) is sibling


@pytest.mark.parametrize("cache", ["missing", "another type"])
def test_unavailable_reset_sentinel_keeps_live_slots(slots, monkeypatch, cache):
    """Without a usable sentinel a reset goes unnoticed, so nothing may be pruned."""
    from torch._dynamo import utils

    limits = stx.Limits(max_dense_entries=71)
    name = slots._pin_opaque_raw(limits)
    with monkeypatch.context() as patch:
        if cache == "missing":
            patch.delattr(utils, "warn_once_cache")
        else:
            patch.setattr(utils, "warn_once_cache", {})
        other = slots._pin_opaque_raw(stx.Limits(max_dense_entries=72))
    assert getattr(slots._opaque_box, name) is limits
    assert slots._pin_opaque_raw(stx.Limits(max_dense_entries=71)) == name
    assert hasattr(slots._opaque_box, other)


def test_unhashable_and_tuple_values_keep_their_slots(slots):
    """Neither kind of value supports weak references, so slots must hold them strongly."""
    pair, unhashable = (1, float("nan")), [1, 2]
    name = slots._pin_opaque_raw(pair)
    assert slots._pin_opaque_raw((1, float("nan"))) == name
    other = slots._pin_opaque_raw(unhashable)
    assert slots._pin_opaque_raw([1, 2]) != other
    del unhashable
    gc.collect()
    assert getattr(slots._opaque_box, name) is pair
    assert getattr(slots._opaque_box, other) == [1, 2]


class _Owner:
    def __init__(self, factor):
        self.factor = factor

    def scale(self, x):
        return self.factor * x


def _returning(extra):
    """A function that captures a domain call returning `extra` beside a tensor."""
    from structax.backends import torch as backend

    def domain(x):
        return x + 1, extra

    def call(x):
        return backend.compiled_domain(domain, (x,), {}, lambda: None)

    return call


def test_reset_releases_the_owner_of_an_instance_slot(slots):
    class _Policy:
        __hash__ = None

    policy = _Policy()
    alive = weakref.ref(policy)
    slots._pin_opaque_raw(policy)
    del policy
    gc.collect()
    assert alive() is not None
    torch._dynamo.reset()
    slots._pin_opaque_raw(stx.Limits(max_dense_entries=81))
    gc.collect()
    assert alive() is None


def test_ahead_of_time_graph_keeps_a_returned_method_across_reset(slots):
    """`aot_compile` graphs outlive a reset, so callable slots cannot be reclaimed then."""
    x = torch.ones(3)
    compiled = torch.compile(
        _returning(_Owner(2.0).scale), fullgraph=True, backend="eager"
    ).aot_compile(((x,), {}))
    value, method = compiled(x)
    torch.testing.assert_close(method(value), torch.full((3,), 4.0))
    torch._dynamo.reset()
    slots._pin_opaque_raw(stx.Limits(max_dense_entries=91))
    gc.collect()
    value, method = compiled(x)
    torch.testing.assert_close(method(value), torch.full((3,), 4.0))


def test_running_graph_keeps_a_returned_method_across_reset(slots):
    """A reset during a compiled call leaves that frame to finish with its old slots."""
    x, resetting = torch.ones(3), []

    def backend(graph, _):
        def run(*args):
            if resetting:
                torch._dynamo.reset()
                slots._pin_opaque_raw(stx.Limits(max_dense_entries=101))
            return graph(*args)

        return run

    compiled = torch.compile(_returning(_Owner(3.0).scale), fullgraph=True, backend=backend)
    compiled(x)
    resetting.append(True)
    value, method = compiled(x)
    torch.testing.assert_close(method(value), torch.full((3,), 6.0))


def test_graphs_compiled_in_parallel_restore_their_own_values(slots):
    x, count = torch.ones(3), 4
    limits = [stx.Limits(max_dense_entries=200 + i) for i in range(count)]
    start, results = threading.Barrier(count), [None] * count

    def compile_one(index):
        compiled = torch.compile(
            _returning(limits[index]), fullgraph=True, backend="eager", isolate_recompiles=True
        )
        start.wait(_JOIN)
        results[index] = [compiled(x + index) for _ in range(3)]

    _run_threads(*(lambda i=i: compile_one(i) for i in range(count)))
    for index, calls in enumerate(results):
        for value, restored in calls:
            torch.testing.assert_close(value, x + index + 1)
            assert restored == limits[index]
