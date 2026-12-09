"""Public network plans share the SSA execution and storage boundaries."""

from weakref import ref

import array_api_compat
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax import ir
from structax.backends import by_name
from structax.egraph import execution
from structax.kernels import Work, declare
from structax.planner.structure import separate_inputs
from structax.serialization import plan_summary


def queries(a, b):
    return stx.einsum("ij,j->i", a, b), stx.trace(stx.diag(b))


def data():
    return np.arange(6.0).reshape(2, 3), np.array([1.0, 2.0, 3.0])


def test_network_runs_compiled_ssa_and_releases_intermediates(monkeypatch):
    a, b = data()
    a, b = a.astype(np.int32), b.astype(np.float32)
    with stx.use_backend("numpy"):
        plan = stx.plan(queries(a, b))
        assert isinstance(plan._program, ir.Program)
        assert "einsum" in {ins.op for ins in plan._program.body}
        cost = plan.cost()
        assert cost.factor + Work.sum(cost.queries.values()) + cost.checks == plan._program.work

        def no_emission(*args, **kwargs):
            pytest.fail("network execution reentered the emitter or eager dispatch")

        monkeypatch.setattr(execution, "_emit_network", no_emission)
        monkeypatch.setattr(array_api_compat, "array_namespace", no_emission)
        monkeypatch.setattr(declare, "backend_of", no_emission)
        # Mixed input dtypes force the contraction to create promoted arrays.
        # By the time the independent trace starts, those arrays have passed their last use.
        kernels = by_name("numpy").kernels
        einsum, reduce_sum = kernels["einsum"], kernels["sum"]
        operands = []
        scaled_a = 2 * a

        def contract(*arrays, **kwargs):
            operands.extend(
                ref(array) for array in arrays if array is not scaled_a and array is not b
            )
            return einsum(*arrays, **kwargs)

        def trace(*args, **kwargs):
            assert operands and all(operand() is None for operand in operands)
            return reduce_sum(*args, **kwargs)

        monkeypatch.setitem(kernels, "einsum", contract)
        monkeypatch.setitem(kernels, "sum", trace)
        result, trace = plan.results(queries(scaled_a, b))
        np.testing.assert_allclose(result.unwrap(), (2 * a) @ b)
        np.testing.assert_allclose(trace.unwrap(), b.sum())


@pytest.mark.parametrize("family", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("size", [0, 2])
def test_network_batch_and_shared_operand(family, size):
    a, b = data()
    array = {"numpy": np.asarray, "jax": jnp.asarray}.get(family)
    if array is None:
        array = pytest.importorskip("torch").as_tensor
    matrices = np.broadcast_to(a, (size, *a.shape)).copy()
    with stx.use_backend(family):
        q = stx.batch(queries, array(matrices), array(b), ndims=(1, 0))
        plan = stx.plan(q)
        result, trace = plan.results(q)
        np.testing.assert_allclose(result.value, matrices @ b)
        np.testing.assert_allclose(trace.value, np.full(size, b.sum()))
        assert result.status.shape == (size,)


def test_network_jax_jit_grad_and_jvp():
    a, b = map(jnp.asarray, data())
    plan = stx.plan(queries(a, b))

    def contraction(a):
        return plan(queries(a, b))[0].sum()

    np.testing.assert_allclose(jax.jit(jax.grad(contraction))(a), jnp.broadcast_to(b, a.shape))
    _, derivative = jax.jvp(contraction, (a,), (jnp.ones_like(a),))
    np.testing.assert_allclose(derivative, a.shape[0] * b.sum())


@pytest.mark.parametrize("method", [stx.CG(max_iterations=4), stx.GMRES(max_iterations=4)])
def test_network_iterative_solve_differentiates_the_equation(method):
    a = jnp.array([[3.0, 1.0], [1.0, 2.0]])
    b = jnp.eye(2)

    def query(a, b):
        operator = stx.assume(stx.einsum("ij->ij", a), stx.positive_definite)
        return stx.solve(operator, b, method=method)

    plan = stx.plan(query(a, b))
    grad = jax.jit(jax.grad(lambda a, b: plan(query(a, b)).sum(), argnums=(0, 1)))
    expected = jax.grad(lambda a, b: jnp.linalg.solve(a, b).sum(), argnums=(0, 1))
    for actual, reference in zip(grad(a, b), expected(a, b), strict=True):
        np.testing.assert_allclose(actual, reference, rtol=2e-5, atol=2e-6)


def test_network_torch_fullgraph():
    torch = pytest.importorskip("torch")
    a, b = map(torch.as_tensor, data())
    with stx.use_backend("torch"):
        q = queries(a, b)
        plan = stx.plan(q)
        _, inputs = separate_inputs(q)
        records, _ = torch.compile(plan.call, fullgraph=True, backend="eager")(*inputs)
        torch.testing.assert_close(records[0][0], a @ b)
        result, trace = torch.compile(plan, fullgraph=True, backend="eager")(q)
        torch.testing.assert_close(result, a @ b)
        torch.testing.assert_close(trace, b.sum())
        ai, bi = a.int(), b.int()
        exact = stx.einsum("ij,j->i", ai, bi)
        compiled = torch.compile(stx.plan(exact), fullgraph=True, backend="eager")
        torch.testing.assert_close(compiled(exact), ai @ bi)


def test_tuned_and_cached_network_program_roundtrips_without_planning(tmp_path, monkeypatch):
    a, b = data()
    q = queries(a, b)
    with stx.use_backend("numpy"):
        tuned = stx.plan(q, tune=True, tune_candidates=2, tune_repeats=1)
        timing = min(tuned.tuning.candidates, key=lambda t: t.seconds)
        assert tuned.tuning.selected == timing.index
        assert timing.work == tuned._program.work
        checkpoint = tmp_path / "selected.json"
        stx.serialization.save_plan(tuned, checkpoint)
        cache = tmp_path / "cache"
        static = stx.plan(q, cache=cache)

        def no_emission(*args):
            pytest.fail("checkpoint load repeated planning")

        monkeypatch.setattr(execution, "_emit_network", no_emission)
        for before, restored in (
            (tuned, stx.serialization.load_plan(checkpoint)),
            (static, stx.plan(q, cache=cache)),
        ):
            assert plan_summary(restored) == plan_summary(before)
            assert restored.tuning == before.tuning
            result, trace = restored(queries(2 * a, b))
            np.testing.assert_allclose(result, 2 * a @ b)
            np.testing.assert_allclose(trace, b.sum())
