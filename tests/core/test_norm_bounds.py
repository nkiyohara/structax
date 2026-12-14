"""Scale-separated factors and normwise residual checks in working precision."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.families.displacement import cauchy_like
from structax.families.tensor_network.tensor_ops import cp_unfold
from structax.families.tensor_train import TensorTrain


def _operators(scale, vector):
    # Each bound (and the positive 1-by-1 matrix it bounds) is linear in scale.
    large, small = vector * 1e20 * scale, vector * 1e-20
    factors = (vector * 1e30 * scale, vector * 1e10, vector * 1e-10)
    diagonal = tuple(map(stx.diag, factors))
    return (
        stx.rowwise_kron(large[:, None], small[:, None]),
        cp_unfold((large[:, None], small[:, None]), row_modes=0),
        stx.multi_dot(diagonal),
        stx.kron(*diagonal),
        TensorTrain(tuple(f.reshape(1, 1, 1, 1) for f in factors)),
        cauchy_like(vector * 1e-10, vector * 0, factors[0][:, None], factors[2][:, None]),
    )


def test_finite_factor_bounds_and_checked_solve(backend):
    one = backend.array(np.ones(1, np.float32))
    for operator, magnitude in zip(_operators(1, one), (1, 1, 1e30, 1e30, 1e30, 1e30), strict=True):
        np.testing.assert_allclose(operator.norm_bound(), magnitude, rtol=2e-6)
        query = stx.solve(operator, one * magnitude)
        for check in (False, True):
            np.testing.assert_allclose(
                stx.compute(query, verify_residuals=check, errors="raise"), [1], rtol=2e-6
            )


@pytest.mark.parametrize("lib", ["jax", "torch"])
def test_transformed_factor_bounds(lib):
    if lib == "jax":
        vector = jnp.ones(1)
        scales = jnp.array([0.5, 2])

        def transform(f):
            return jax.jit(jax.vmap(jax.value_and_grad(f)))
    else:
        torch = pytest.importorskip("torch")
        vector = torch.ones(1)
        scales = torch.tensor([0.5, 2])

        def transform(f):
            return torch.vmap(lambda x: (f(x), torch.func.grad(f)(x)))

    with stx.use_backend(lib):
        for i, magnitude in enumerate((1, 1, 1e30, 1e30, 1e30, 1e30)):

            def bound(x):
                return _operators(x, vector)[i].norm_bound() / magnitude

            values, grads = transform(bound)(scales)
            np.testing.assert_allclose(values, scales, rtol=2e-6)
            np.testing.assert_allclose(grads, [1, 1], rtol=2e-6)


def test_zero_and_nonfinite_factors(backend):
    one = backend.array(np.ones(1, np.float32))
    for scale in (0, float("inf"), float("nan")):
        for operator in _operators(scale, one):
            bound = np.asarray(operator.norm_bound())
            if scale == 0:
                assert bound == 0
            else:
                assert not np.isfinite(bound)


def test_inverse_coefficient_uses_original_frobenius_lower_bound(backend):
    basis, _ = np.linalg.qr(np.random.default_rng(4).normal(size=(3, 3)))
    matrix = ((basis * [1.0, 1e-5, 0.5]) @ basis.T).astype(np.float32)
    eye = np.eye(3, dtype=np.float32)
    op = stx.inv(stx.dense(backend.array(2 * eye))) + stx.dense(backend.array(matrix - 0.5 * eye))
    rhs = backend.array(np.array([1.0, -0.75, 0.25], np.float32))
    query = stx.solve(op, rhs)
    checked = stx.results(query)
    value = np.asarray(checked.unwrap())
    expected = checked.diagnostics.residual_norm / (
        np.linalg.norm(matrix) / np.sqrt(3) * np.linalg.norm(value) + np.linalg.norm(rhs)
    )
    np.testing.assert_allclose(checked.diagnostics.backward_error, expected, rtol=2e-6)
    assert np.isnan(stx.results(query, verify_residuals=False).diagnostics.backward_error)

    iterative = stx.solve(op, rhs, method=stx.GMRES(rtol=0.1, preconditioner=None))
    plan = stx.plan(iterative, limits=stx.Limits(max_dense_entries=0))
    assert "norm_fallback" not in {rule.name for rule in plan.rules_used}
    result = plan.results(iterative)
    assert result.ok
    assert np.isfinite(np.asarray(result.diagnostics.backward_error))


def test_optional_norm_respects_total_work_budget():
    from structax.queries import Norm

    with stx.use_backend("numpy"):
        eye = np.eye(3, dtype=np.float32)
        op = stx.inv(stx.dense(2 * eye)) + stx.dense(0.5 * eye)
        query = stx.solve(op, np.ones(3, np.float32))
        baseline = stx.plan(
            query, rules=stx.default_rules.without("norm_fallback", "norm_by_actions")
        )
        budget = int(baseline._program.work.flops)
        assert int(stx.plan(query)._program.work.flops) > budget
        limited = stx.plan(query, limits=stx.Limits(max_flops=budget))
        assert int(limited._program.work.flops) <= budget
        np.testing.assert_allclose(limited(query, errors="raise"), [1, 1, 1])
        graph = limited._graph
        assert graph.complete and graph.operator_egraph.complete
        assert (0, None) not in graph.residuals
        assert all(getattr(g, "query", None) is not Norm for g in graph.candidates)


@pytest.mark.parametrize("lib", ["jax", "torch"])
def test_zero_row_preserves_other_norm_derivatives(lib):
    if lib == "jax":
        array, grad = jnp.asarray, jax.grad
    else:
        torch = pytest.importorskip("torch")
        array, grad = torch.as_tensor, torch.func.grad
    with stx.use_backend(lib):
        matrix = array(np.array([[0, 0], [0, 1]], np.float32))
        right = array(np.ones((2, 2), np.float32))
        gradient = grad(lambda left: stx.rowwise_kron(left, right).norm_bound())(matrix)
        np.testing.assert_allclose(gradient, [[0, 0], [0, np.sqrt(2)]], rtol=2e-6)


def test_unrepresentable_complex_factor_norms_cancel(backend):
    large = backend.array(np.array([[3e38 + 3e38j]], dtype=np.complex64))
    small = backend.array(np.array([[1e-30]], dtype=np.complex64))
    expected = np.hypot(3e38, 3e38) * 1e-30
    operators = (
        stx.rowwise_kron(large, small),
        cp_unfold((small,), weights=large[0], row_modes=0),
        TensorTrain(tuple(f.reshape(1, 1, 1, 1) for f in (large, small))),
    )
    for operator in operators:
        np.testing.assert_allclose(operator.norm_bound(), expected, rtol=2e-6)


@pytest.mark.torch
def test_compiled_torch_checked_factor_bounds():
    from structax.planner.structure import bind_inputs, separate_inputs

    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        one = torch.ones(1, dtype=torch.float32)
        magnitudes = (1, 1, 1e30, 1e30, 1e30, 1e30)
        queries = tuple(
            stx.solve(operator, one * magnitude)
            for operator, magnitude in zip(_operators(1, one), magnitudes, strict=True)
        )
        plan = stx.plan(queries)
        from torch.fx.experimental.proxy_tensor import make_fx

        structure, arrays = separate_inputs(queries)

        def checked_solutions(*values):
            answers = plan.results(bind_inputs(structure, values))
            return tuple((a.value, a.status) for a in answers)

        # Capture the mixed plan's tensor program before full-graph compilation.
        numerical = make_fx(checked_solutions)(*arrays)
        answers = torch.compile(numerical, backend="eager", fullgraph=True)(*arrays)
        for value, status in answers:
            assert status == stx.Status.OK
            torch.testing.assert_close(value, one)


def test_long_half_precision_columns(backend):
    column = backend.array(np.ones((2**18, 1), np.float16))
    factor = backend.array(np.ones((1, 1), np.float16))
    bound = np.asarray(cp_unfold((column, factor), row_modes=0).norm_bound())
    assert bound.dtype == np.float16
    assert bound == 512


def test_static_bound_recurses_through_hypergraph_generators():
    from structax.algebra import TensorNetwork
    from structax.operators.base import bounded

    with stx.use_backend("numpy"):
        op = TensorNetwork.from_array(stx.inv(stx.dense(np.eye(2))))
        assert not bounded(op) and op.norm_bound() is None
