"""Concurrency, reset and lifetime contracts of the opaque slots behind full-graph capture."""

import gc
import threading
import weakref

import pytest

import structax as stx

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")

# A rendezvous that a correct lock makes impossible has to time out.
_BLOCKED = 0.5
_JOIN = 30


@pytest.fixture
def slots():
    """The backend module without instance slots left over from other tests."""
    from structax.backends import torch as backend

    torch._dynamo.reset()
    backend._pin_opaque_raw(None)
    yield backend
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


class _Colliding:
    """Values that share one hash, are equal by label and report each comparison.

    Pinning one beside an unequal value compares it once in the lookup and once in
    the store. Counting hashes instead would depend on whether tuples cache theirs.
    """

    def __init__(self, label, on_compare=None):
        self.label = label
        self.on_compare = on_compare
        self.compared = 0

    def __hash__(self):
        return 7

    def __eq__(self, other):
        for value in (self, other):
            if value.on_compare is not None:
                value.compared += 1
                value.on_compare(value.compared)
        return self.label == other.label


def _held(slots, kind, label):
    values = vars(slots._opaque_box).values()
    return [v for v in values if isinstance(v, kind) and v.label == label]


def test_concurrent_equal_values_share_one_slot(slots):
    barrier = threading.Barrier(2)

    def meet(compared):
        # Both threads have missed the lookup once they reach the store.
        if compared == 2:
            try:
                barrier.wait(_BLOCKED)
            except threading.BrokenBarrierError:
                pass

    slots._pin_opaque_raw(_Colliding("other"))
    values = [_Colliding("same", meet), _Colliding("same", meet)]
    names = [None, None]

    def pin(index):
        names[index] = slots._pin_opaque_raw(values[index])

    _run_threads(lambda: pin(0), lambda: pin(1))
    assert names[0] == names[1]
    assert len(_held(slots, _Colliding, "same")) == 1


def test_pin_during_reset_pruning_keeps_its_slot_reclaimable(slots):
    """A slot pinned while another thread prunes must be tracked for the next reset."""
    pruning, pinned = threading.Event(), threading.Event()

    class _SlowRelease:
        """Pause the pruning thread when it drops the last reference to this value."""

        __hash__ = None

        def __del__(self):
            pruning.set()
            pinned.wait(_BLOCKED)

    slots._pin_opaque_raw(_SlowRelease())
    torch._dynamo.reset()
    late = stx.Limits(max_dense_entries=41)
    names = {}

    def prune():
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


class _Fragile:
    """A value whose hash raises on demand, or on its `fails_on`-th call."""

    def __init__(self, fails_on=None):
        self.broken = False
        self.fails_on = fails_on
        self.hashes = 0

    def __hash__(self):
        self.hashes += 1
        if self.broken or self.hashes == self.fails_on:
            raise RuntimeError("unavailable hash")
        return 17


def test_raising_hash_during_pruning_does_not_leak_other_values(slots):
    """Pruning must release every instance slot even if a pinned value stops hashing."""
    first, other = _Fragile(), _Fragile()
    alive = [weakref.ref(first), weakref.ref(other)]
    slots._pin_opaque_raw(first)
    slots._pin_opaque_raw(other)
    first.broken = True
    torch._dynamo.reset()
    slots._pin_opaque_raw(stx.Limits(max_dense_entries=31))
    first.broken = False
    del first, other
    torch._dynamo.reset()
    slots._pin_opaque_raw(stx.Limits(max_dense_entries=32))
    gc.collect()
    assert [ref() is not None for ref in alive] == [False, False]


def test_failed_allocation_publishes_no_slot(slots):
    """The store into the equality table hashes the key a third time and may raise."""
    value = _Fragile(fails_on=3)
    alive = weakref.ref(value)
    with pytest.raises(RuntimeError, match="unavailable hash"):
        slots._pin_opaque_raw(value)
    assert not any(held is value for held in vars(slots._opaque_box).values())
    name = slots._pin_opaque_raw(value)
    assert getattr(slots._opaque_box, name) is value
    assert slots._pin_opaque_raw(value) == name
    del value
    torch._dynamo.reset()
    slots._pin_opaque_raw(stx.Limits(max_dense_entries=33))
    gc.collect()
    assert alive() is None

    # Comparing with an unequal key of the same hash can raise during the store too.
    def fail(compared):
        if compared == 2:
            raise RuntimeError("unavailable comparison")

    slots._pin_opaque_raw(_Colliding("other"))
    value = _Colliding("same", fail)
    alive = weakref.ref(value)
    with pytest.raises(RuntimeError, match="unavailable comparison"):
        slots._pin_opaque_raw(value)
    assert _held(slots, _Colliding, "same") == []
    name = slots._pin_opaque_raw(value)
    assert getattr(slots._opaque_box, name) is value
    assert slots._pin_opaque_raw(value) == name
    del value
    torch._dynamo.reset()
    slots._pin_opaque_raw(stx.Limits(max_dense_entries=33))
    gc.collect()
    assert alive() is None


class _Resetting:
    """Equal by label. Resets Dynamo and pins again at one hash or comparison, or at all."""

    def __init__(self, slots, label, event=None, at=None):
        self.slots = slots
        self.label = label
        self.event = event
        self.at = at
        self.seen = 0

    def notice(self, event):
        if event != self.event:
            return
        self.seen += 1
        if self.at in (None, self.seen):
            torch._dynamo.reset()
            self.slots._pin_opaque_raw(stx.Limits(max_dense_entries=34))

    def __hash__(self):
        self.notice("hash")
        return 19

    def __eq__(self, other):
        self.notice("compare")
        other.notice("compare")
        return self.label == other.label


def test_reset_while_a_value_is_hashed_keeps_its_slot_reclaimable(slots):
    """A nested pin can prune between an outer pin's lookup and its store."""

    class _Resetting:
        hashes = 0

        def __hash__(self):
            self.hashes += 1
            if self.hashes == 3:
                torch._dynamo.reset()
                slots._pin_opaque_raw(stx.Limits(max_dense_entries=34))
            return 19

    value = _Resetting()
    alive = weakref.ref(value)
    name = slots._pin_opaque_raw(value)
    assert getattr(slots._opaque_box, name) is value
    assert slots._pin_opaque_raw(value) == name
    del value
    torch._dynamo.reset()
    slots._pin_opaque_raw(stx.Limits(max_dense_entries=35))
    gc.collect()
    assert alive() is None


@pytest.mark.parametrize(
    ("event", "at"), [("hash", 1), ("hash", 2), ("hash", 3), ("compare", 1), ("compare", 2)]
)
def test_reset_while_a_value_is_keyed_keeps_one_reclaimable_slot(slots, event, at):
    """A nested pin can replace the table during any hash or comparison of an outer one."""
    slots._pin_opaque_raw(_Resetting(slots, "other"))
    value = _Resetting(slots, "same", event, at)
    alive = weakref.ref(value)
    name = slots._pin_opaque_raw(value)
    # Python versions whose tuples cache their hash never reach the third one.
    assert value.seen >= at or (event, at) == ("hash", 3)
    assert getattr(slots._opaque_box, name) is value
    assert slots._pin_opaque_raw(_Resetting(slots, "same")) == name
    assert slots._pin_opaque_raw(value) == name
    assert len(_held(slots, _Resetting, "same")) == 1
    del value
    torch._dynamo.reset()
    slots._pin_opaque_raw(stx.Limits(max_dense_entries=35))
    gc.collect()
    assert alive() is None


def test_equal_value_pinned_while_keying_shares_its_slot(slots):
    """A nested pin of an equal value wins without any reset taking place."""
    nested = []

    def pin_equal(compared):
        if compared == 2:
            nested.append(slots._pin_opaque_raw(_Colliding("same")))

    slots._pin_opaque_raw(_Colliding("other"))
    name = slots._pin_opaque_raw(_Colliding("same", pin_equal))
    assert nested == [name]
    assert len(_held(slots, _Colliding, "same")) == 1


def test_value_that_always_resets_is_refused(slots):
    """Retrying forever would hang every other thread on the lock."""
    with pytest.raises(RuntimeError, match="torch._dynamo.reset"):
        slots._pin_opaque_raw(_Resetting(slots, "same", "hash"))
    assert _held(slots, _Resetting, "same") == []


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
