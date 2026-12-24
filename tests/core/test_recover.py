"""Recovery keeps a checked carry's structure while selecting successful lanes."""

import subprocess
import sys
from dataclasses import dataclass, replace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.fields import status_field
from structax.operators import Guarded
from structax.result import worst_status


def answer(value, code, **diagnostics):
    return stx.Result(value, code, stx.Diagnostics(**diagnostics))


def test_numpy_fresh_process():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import numpy as np
import structax as stx
old = stx.Result(np.array(2.), stx.Status.OK, stx.Diagnostics())
bad = stx.Result(np.array(7.), -1, stx.Diagnostics())
assert stx.recover(bad, old).unwrap() == 2
assert not {"jax", "torch"} & sys.modules.keys()
""",
        ],
        check=True,
    )


@pytest.mark.parametrize("code", [0, stx.Status.NOT_CONVERGED, 2, 3, -1, 99])
def test_scalar_and_failed_fallback(code):
    candidate = answer(np.array(3.0), code, iterations=np.array(1))
    fallback = answer(np.array(np.nan), stx.Status.UNRESOLVED, iterations=np.array(8))
    result = stx.recover(candidate, fallback)
    expected = fallback if code else candidate
    np.testing.assert_equal(result.value, expected.value)
    assert result.status == expected.status
    assert result.diagnostics.iterations == expected.diagnostics.iterations


def test_equal_batch_row_and_column_sizes():
    data = np.arange(8.0).reshape(2, 2, 2)
    codes = np.array([[0, 1], [3, 0]])

    def make(x, s):
        return stx.Result(
            x, s, stx.Diagnostics(backward_error=x[:, 0]), status_axes=("batch", "column")
        )

    trial = make(data, codes)
    old = make(data + 10, np.zeros_like(codes))
    result = stx.recover(trial, old)
    expected = np.where(codes[:, None, :], data + 10, data)
    np.testing.assert_array_equal(result.value, expected)
    np.testing.assert_array_equal(result.diagnostics.backward_error, expected[:, 0])
    np.testing.assert_array_equal(result.status, np.zeros_like(codes))
    # Identical extents with batch roles select rows instead.
    batch = stx.recover(
        stx.Result(data, codes, stx.Diagnostics(), status_axes=("batch", "batch")),
        stx.Result(
            data + 10, np.zeros_like(codes), stx.Diagnostics(), status_axes=("batch", "batch")
        ),
    )
    np.testing.assert_array_equal(batch.value, np.where(codes[..., None], data + 10, data))


def test_batch_solve():
    def solve(d):
        return stx.solve(stx.diag(d, stx.positive_definite), jnp.ones(2))

    def produce(d):
        return stx.results(stx.batch(solve, d))

    trial = produce(jnp.array([[2.0, 4.0], [-1.0, 2.0]]))
    old = produce(jnp.ones((2, 2)))
    recovered = jax.jit(stx.recover)(trial, old)
    assert recovered.status_axes == ("batch",)
    np.testing.assert_allclose(recovered.unwrap(), [[0.5, 0.25], [1, 1]])


class Filter(NamedTuple):
    estimate: object
    status: object


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Carry:
    position: object
    code: object = status_field(lambda _: 4)


def test_composite_reduces_columns_and_selects_all_siblings():
    def carry(offset, codes, checks):
        x = jnp.arange(6.0).reshape(3, 2) + offset
        return {
            "state": Carry(x, jnp.asarray(checks)),
            "momentum": (x + 1, [x[:, 0].astype(int)]),
            "fit": answer(x[:, None, :], jnp.asarray(codes)),
        }

    trial = carry(0, [[0, 1], [0, 0], [0, 0]], [0, 0, 3])
    old = carry(10, [[0, 0]] * 3, [0, 0, 0])
    result = jax.jit(stx.recover)(trial, old)
    for leaf, new, previous in zip(*map(jax.tree.leaves, (result, trial, old)), strict=True):
        np.testing.assert_array_equal(leaf, jnp.stack([previous[0], new[1], previous[2]]))


def test_foreign_record_eager_jit_and_vmap():
    new = Filter(jnp.array([1.0, 2.0]), jnp.array([0, 2]))
    old = Filter(jnp.array([3.0, 4.0]), jnp.zeros(2, dtype=int))
    for recover in (stx.recover, jax.jit(stx.recover), jax.jit(jax.vmap(stx.recover))):
        result = recover(new, old)
        np.testing.assert_array_equal(result.estimate, [1.0, 4.0])
        np.testing.assert_array_equal(result.status, [0, 0])


def test_guarded_rollback():
    with stx.use_backend("numpy"):
        a = Guarded(stx.diag(np.ones(2)), np.array(3))
        b = Guarded(stx.diag(np.zeros(2)), np.array(0))
        result = stx.recover(a, b)
        assert result.status == 0
        np.testing.assert_array_equal(result.operator.values, b.operator.values)


def test_refactor_scan_rolls_back_storage_and_shared_slots():
    def factor(x):
        return stx.factor(stx.dense(x * jnp.eye(2), stx.positive_definite))

    def step(previous, x):
        trial = factor(x)
        saved = stx.recover(trial, previous)
        return saved, (worst_status(trial), stx.compute(stx.solve(saved, jnp.ones(2))))

    initial = factor(1.0)
    last, (codes, values) = jax.lax.scan(step, initial, jnp.array([2.0, -1.0, 4.0]))
    assert jax.tree.structure(last) == jax.tree.structure(initial)
    np.testing.assert_array_equal(codes != 0, [False, True, False])
    np.testing.assert_allclose(values, [[0.5, 0.5], [0.5, 0.5], [0.25, 0.25]])


def test_scan_grad_and_jvp_skip_failed_solve():
    def solve(x, rhs):
        return stx.results(stx.solve(stx.diag(x[None], stx.positive_definite), rhs))

    def step(previous, x):
        saved = stx.recover(solve(x, previous.value), previous)
        return saved, saved.value

    def trajectory(xs):
        initial = solve(jnp.array(1.0), jnp.ones(1))
        _, history = jax.lax.scan(step, initial, xs)
        return history.sum()

    def reference(xs):
        return 2 / xs[0] + 1 / (xs[0] * xs[2])

    xs = jnp.array([2.0, -1.0, 4.0])
    tangent = jnp.ones_like(xs)
    np.testing.assert_allclose(jax.jit(jax.grad(trajectory))(xs), jax.grad(reference)(xs))
    np.testing.assert_allclose(
        jax.jvp(trajectory, (xs,), (tangent,)), jax.jvp(reference, (xs,), (tangent,))
    )
    assert jnp.isnan(jax.grad(lambda x: solve(x, jnp.ones(1)).value.sum())(xs[1]))


@pytest.mark.torch
@pytest.mark.parametrize("record", [answer, Filter])
def test_torch_autograd_and_fullgraph(record):
    torch = pytest.importorskip("torch")
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    y = torch.tensor([3.0, 4.0], requires_grad=True)
    trial = record(x, torch.tensor([0, 2]))
    old = record(y, torch.tensor([0, 0]))
    for recover in (stx.recover, torch.compile(stx.recover, fullgraph=True, backend="eager")):
        result = recover(trial, old)
        value = result.value if record is answer else result.estimate
        torch.testing.assert_close(value, torch.tensor([1.0, 4.0]))
        dx, dy = torch.autograd.grad(value.sum(), (x, y))
        torch.testing.assert_close(dx, torch.tensor([1.0, 0.0]))
        torch.testing.assert_close(dy, torch.tensor([0.0, 1.0]))


@pytest.mark.torch
def test_torch_only_registered_container():
    torch = pytest.importorskip("torch")

    class State:
        def __init__(self, result, position):
            self.result = result
            self.position = position

    torch.utils._pytree.register_pytree_node(
        State, lambda s: ([s.result, s.position], None), lambda values, _: State(*values)
    )
    trial = State(Filter(torch.ones(2), torch.tensor([1, 0])), torch.arange(2))
    old = State(Filter(torch.zeros(2), torch.tensor([0, 0])), torch.arange(2) + 10)
    result = stx.recover(trial, old)
    torch.testing.assert_close(result.position, torch.tensor([10, 1]))
    assert worst_status(trial) == 1


def test_no_computed_status(monkeypatch):
    from structax.distributions import Gaussian

    def forbidden(self):
        pytest.fail("read Gaussian.status")

    assert not hasattr(Gaussian, "status")
    monkeypatch.setattr(Gaussian, "status", property(forbidden), raising=False)
    gaussian = Gaussian.from_covariance(
        stx.diag(np.ones(2), stx.positive_definite), mean=np.zeros(2)
    )
    for obj in (gaussian, np.array(1), stx.diag(np.ones(2))):
        with pytest.raises(TypeError, match="stored status"):
            stx.recover(obj, obj)
        assert worst_status(obj) == stx.Status.OK


@pytest.mark.parametrize("code", [True, 0.0, np.array(False), np.array(1.5)])
def test_reject_noninteger_status(code):
    value = answer(np.array(1.0), code)
    with pytest.raises(TypeError, match="integer"):
        stx.recover(value, value)


def test_reject_incompatible_carries():
    old = answer(np.ones(2), np.array(0))
    for trial in (
        [old],
        replace(old, value=np.ones(3)),
        replace(old, value=np.ones(2, dtype=np.float32)),
        replace(old, value=jnp.ones(2)),
        replace(old, diagnostics=stx.Diagnostics(origin="other")),
        replace(old, diagnostics=stx.Diagnostics(iterations=np.array(np.nan))),
    ):
        with pytest.raises((ValueError, TypeError)):
            stx.recover(trial, old)
    carry = (answer(np.ones(2), np.array([0, 2])), np.array(1))
    with pytest.raises(ValueError, match="vmap"):
        stx.recover(carry, carry)
    trial = answer(np.ones((2, 2)), np.array([0, 1]), iterations=np.array(1))
    old = answer(np.ones((2, 2)), np.array([0, 0]), iterations=np.array(2))
    with pytest.raises(ValueError, match="column"):
        stx.recover(trial, old)


@pytest.mark.torch
def test_torch_fullgraph_in_fresh_process():
    pytest.importorskip("torch")
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import torch
import structax as stx

a = stx.Result(torch.ones(2), torch.tensor([1, 0]), stx.Diagnostics())
b = stx.Result(torch.zeros(2), torch.tensor([0, 0]), stx.Diagnostics())
compiled = torch.compile(stx.recover, backend="eager", fullgraph=True)
torch.testing.assert_close(compiled(a, b).value, torch.tensor([0., 1.]))
assert "jax" not in sys.modules
""",
        ],
        check=True,
    )


def test_sharing_map_is_part_of_the_carry():
    from structax.fields import PyTreeNode

    @dataclass(frozen=True)
    class Shared(PyTreeNode):
        _preserve_sharing = True
        pair: tuple
        status: object

    x = np.ones(2)
    y = np.zeros(2)
    trial = Shared((x, x), np.array(1))
    old = Shared((y, y), np.array(0))
    saved = stx.recover(trial, old)
    assert saved.pair[0] is saved.pair[1]
    np.testing.assert_array_equal(saved.pair[0], y)
    with pytest.raises(ValueError, match="structure"):
        stx.recover(trial, replace(old, pair=(y, y.copy())))


def test_invalid_status_cannot_be_hidden_by_an_ok_lane():
    assert worst_status(Filter(np.ones(2), np.array([-1, 0]))) == stx.Status.VIOLATED
    result = stx.recover(Filter(np.array(2), 99), Filter(np.array(3), stx.Status.OK))
    assert result.estimate == 3 and result.status == 0


@pytest.mark.parametrize("name", ["jax", "torch"])
def test_python_status_on_device(name):
    xp = jnp if name == "jax" else pytest.importorskip("torch")
    trial = answer(xp.asarray(3.0), stx.Status.VIOLATED)
    old = answer(xp.asarray(2.0), stx.Status.OK)
    saved = stx.recover(trial, old)
    assert saved.value == 2 and saved.status == 0
    assert type(saved.value) is type(old.value)
    pair = stx.recover((trial, trial.value), (old, old.value))
    assert pair[1] == 2
    with pytest.raises(TypeError, match="backend"):
        stx.recover(trial, answer(np.array(2.0), stx.Status.OK))


def test_recover_numpy_input_factor_with_native_storage():
    def factor(x):
        return stx.factor(stx.dense(x * np.eye(2), stx.positive_definite))

    old = factor(2.0)
    trial = factor(-1.0)
    assert trial.status != 0
    saved = stx.recover(trial, old)
    assert saved.status == 0
    for actual, expected in zip(jax.tree.leaves(saved), jax.tree.leaves(old), strict=True):
        assert type(actual) is type(expected)
        np.testing.assert_equal(np.asarray(actual), np.asarray(expected))


@pytest.mark.torch
def test_dual_registry_factor_scan():
    pytest.importorskip("torch")
    from structax.backends import by_name

    by_name("torch")

    def factor(x):
        return stx.factor(stx.dense(x * jnp.eye(2), stx.positive_definite))

    def step(previous, x):
        saved = stx.recover(factor(x), previous)
        assert isinstance(saved.tree_layout.tree, jax.tree_util.PyTreeDef)
        return saved, stx.compute(stx.solve(saved, jnp.ones(2)))

    initial = factor(1.0)
    last, history = jax.lax.scan(step, initial, jnp.array([2.0, -1.0, 4.0]))
    assert jax.tree.structure(last) == jax.tree.structure(initial)
    np.testing.assert_allclose(history, [[0.5, 0.5], [0.5, 0.5], [0.25, 0.25]])


def test_reject_unevaluated_law_in_an_otherwise_successful_carry():
    from structax.distributions import Gaussian, StudentT

    ok = answer(np.array(1.0), np.array(0))
    invalid = stx.dense(np.diag([1.0, -1.0]), stx.positive_definite)
    valid = stx.dense(np.eye(2), stx.positive_definite)
    candidate = Gaussian.from_precision(invalid, linear=np.ones(2))
    fallback = Gaussian.from_precision(valid, linear=np.ones(2))
    assert candidate.mean.results().status == stx.Status.VIOLATED
    assert fallback.mean.results().ok
    with pytest.raises(TypeError, match="computed status"):
        stx.recover((ok, candidate), (ok, fallback))
    student = StudentT.from_scale(5, valid)
    with pytest.raises(TypeError, match="computed status"):
        stx.recover((ok, student), (ok, student))


@pytest.mark.parametrize("kind", ["gaussian", "computed"])
def test_reject_nested_computed_status(kind, monkeypatch):
    from structax.distributions import Gaussian

    def forbidden(self):
        pytest.fail("evaluated a computed status")

    @dataclass
    class Computed:
        value: object
        status = property(forbidden)

    if kind == "gaussian":
        assert not hasattr(Gaussian, "status")
        monkeypatch.setattr(Gaussian, "status", property(forbidden), raising=False)
        obj = Gaussian.from_covariance(
            stx.diag(np.ones(2), stx.positive_definite), mean=np.zeros(2)
        )
    else:
        obj = Computed(np.ones(2))
    carry = (answer(np.array(1.0), np.array(0)), obj)
    with pytest.raises(TypeError, match="computed"):
        stx.recover(carry, carry)


@pytest.mark.parametrize("with_dtype", [False, True])
def test_reject_computed_status_on_plain_object(with_dtype):
    class ComputedStatusObj:
        @property
        def status(self):
            pytest.fail("evaluated a computed status")

    obj = ComputedStatusObj()
    if with_dtype:
        obj.dtype = np.dtype(float)
    carry = (answer(np.array(1.0), np.array(0)), obj)
    with pytest.raises(TypeError, match="computed"):
        stx.recover(carry, carry)


def test_opaque_gaussian_exposes_stored_checks_to_worst_status(monkeypatch):
    from structax.distributions import Gaussian

    def forbidden(self):
        pytest.fail("evaluated Gaussian.status")

    assert not hasattr(Gaussian, "status")
    monkeypatch.setattr(Gaussian, "status", property(forbidden), raising=False)
    matrix = jnp.array([[1.0, 2.0], [2.0, 1.0]])
    failed = stx.factor(stx.dense(matrix, stx.positive_definite))
    assert failed.status == stx.Status.VIOLATED
    gaussian = Gaussian.from_covariance(failed, mean=jnp.ones(2))
    assert worst_status(gaussian) == stx.Status.VIOLATED
    assert worst_status({"g": gaussian}) == stx.Status.VIOLATED


def test_foreign_text_status_is_ignored_only_by_worst_status():
    @dataclass
    class Message:
        status: str = "ok"

    for record in (Message(), Filter(np.array(1), "ok")):
        assert worst_status(record) == stx.Status.OK
        assert worst_status((record, Filter(np.array(1), np.array(2)))) == stx.Status.UNRESOLVED
        with pytest.raises(TypeError, match="integer"):
            stx.recover(record, record)

    with pytest.raises(TypeError, match="integer"):
        worst_status(Carry(np.array(1), "ok"))


def test_traced_check_combines_with_python_status():
    @jax.jit
    def recover(code):
        trial = (answer(jnp.array(1.0), stx.Status.OK), Filter(jnp.array(2.0), code))
        old = (answer(jnp.array(3.0), stx.Status.UNRESOLVED), Filter(jnp.array(4.0), jnp.int32(0)))
        return stx.recover(trial, old)

    saved, state = recover(jnp.int32(1))
    assert saved.value == 3 and saved.status == 2 and state.estimate == 4
    saved, state = recover(jnp.int32(0))
    assert saved.value == 1 and saved.status == 0 and state.estimate == 2
