"""Scale-separated factors and normwise residual checks in working precision."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx
from structax.families.block_banded import block_banded
from structax.families.displacement import cauchy_like
from structax.families.tensor_network.tensor_ops import cp_unfold
from structax.families.tensor_train import TensorTrain


@pytest.mark.parametrize("n", [3000, pytest.param(5000, marks=pytest.mark.slow)])
def test_large_dense_lu_checks_both_float32_columns(n):
    rng = np.random.default_rng(1)
    a = rng.standard_normal((n, n)).astype(np.float32)
    b = rng.standard_normal((n, 2)).astype(np.float32)
    with stx.use_backend("numpy"):
        query = stx.solve(stx.dense(a), b)
        plan = stx.plan(query)
        assert "lu" in {rule.name for rule in plan.rules_used}
        result = plan.results(query)
    np.testing.assert_array_equal(result.status, [stx.Status.OK, stx.Status.OK])
    assert result.value.dtype == np.float32

    # Check the returned columns independently in double precision, without
    # allocating another dense coefficient or relying on a particular BLAS.
    x = result.value.astype(np.float64)
    residual = b - np.einsum("ij,jk->ik", a, x, dtype=np.float64)
    lower = np.sqrt(np.einsum("ij,ij->", a, a, dtype=np.float64) / n)
    denominator = lower * np.linalg.norm(x, axis=0) + np.linalg.norm(b.astype(float), axis=0)
    eps = np.finfo(np.float32).eps
    cutoff = 8 * n * eps / (1 + 8 * n * np.sqrt(eps))
    assert np.all(np.linalg.norm(residual, axis=0) / denominator < cutoff)
    measured = np.linalg.norm((a @ result.value - b).astype(float), axis=0)
    np.testing.assert_allclose(result.diagnostics.backward_error, measured / denominator, rtol=2e-6)


@pytest.mark.parametrize("scale", [1e-30, 1.0, 1e30])
def test_stored_matrix_lower_bound_scales_before_squaring(backend, scale):
    # Both cuts have rank bound 2 and Frobenius norm 5√6 times the scale.
    a = backend.array(np.full((2, 3), (3 + 4j) * scale, np.complex64))
    for op in (stx.dense(a), stx.dense(a).H, stx.einsum("ij->ji", a)):
        np.testing.assert_allclose(op.norm_bounds().lower, 5 * np.sqrt(3) * scale, rtol=2e-6)
    spike = backend.array(np.array([[scale, 0], [0, 0]], np.float32))
    assert float(stx.dense(spike).norm_bounds().lower) == float(np.float32(scale))


def test_stored_lower_bounds_for_structured_dense_blocks(backend):
    a = backend.array(np.array([[1, -1], [1, 1]], np.float32))
    blocks = backend.array(np.array([[[1, -1], [1, 1]], [[1, 1], [-1, 1]]], np.float32))
    d = stx.dense(a)
    for op in (
        stx.block_diag(d, d),
        stx.block([[d, None], [None, d]]),
        stx.structures.mapped_direct_sum(stx.dense, blocks),
        block_banded((blocks,), (0,)),
        stx.kron(d, stx.identity(2)),
        stx.einsum("ij,kl->ik|jl", a, stx.identity(2)),
    ):
        lower = to_host_array(op.norm_bounds().lower)
        assert lower.dtype == np.float32
        np.testing.assert_allclose(lower, np.sqrt(2), rtol=2e-6)
    np.testing.assert_allclose(stx.kron(d, d).norm_bounds().lower, 2, rtol=2e-6)
    np.testing.assert_allclose(stx.einsum("ij,kl->il|jk", a, a).norm_bounds().lower, 2, rtol=2e-6)


def test_stored_lower_bound_excludes_contracted_and_repeated_axes(backend):
    a = backend.array(np.ones((2, 2), np.float32))
    b = backend.array(np.array([[1], [-1]], np.float32))
    assert stx.einsum("ij,jk->ik", a, b).norm_bounds().lower is None
    assert stx.einsum("ii->i", a).norm_bounds().lower is None


def test_stored_lower_bound_preserves_half_precision_without_overflow(backend):
    # Even after dividing by the peak, 2^16 unit squares overflow float16.
    a = backend.array(np.full((256, 256), 128, np.float16))
    lower = to_host_array(stx.dense(a).norm_bounds().lower)
    assert lower.dtype == np.float16
    assert lower == 2048


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_subnormal_entries_keep_the_peak_lower_bound(backend, dtype):
    # The row has norm √3 u. Rounding it to the nearest subnormal gives
    # 2 u, which is too large to serve as a lower bound.
    u = np.finfo(dtype).smallest_subnormal
    entries = backend.array(np.full((1, 3), u, dtype))
    # A backend that flushes subnormal inputs to zero also sees a zero peak.
    peak = to_host_array(entries.max())
    for op in (stx.dense(entries), stx.einsum("ij->ji", entries)):
        lower = to_host_array(op.norm_bounds().lower)
        np.testing.assert_array_equal(lower, peak, strict=True)
        assert 0 <= float(lower) <= float(u)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_subnormal_norm_product_rounds_down(dtype):
    u = np.finfo(dtype).smallest_subnormal
    with stx.use_backend("numpy"):
        left = stx.diag(np.array([u], dtype))
        right = stx.diag(np.array([1.875], dtype))
        bounds = stx.kron(left, right).norm_bounds()
    # The exact product lies strictly between the first two subnormals.
    np.testing.assert_array_equal(bounds.lower, u, strict=True)
    np.testing.assert_array_equal(bounds.upper, dtype(2) * u, strict=True)


@pytest.mark.parametrize("network", [False, True], ids=["kronecker", "einsum"])
def test_overflowing_norm_product_keeps_a_resolved_solve(backend, network):
    h = np.array([[1, 1], [1, -1]], np.float32)
    a = backend.array(h * (1.5 * 2**63))
    b = backend.array(h * float(2**64))
    rhs = backend.array(np.full(4, 2**64, np.float32))
    op = stx.einsum("ij,kl->ik|jl", a, b) if network else stx.kron(stx.dense(a), stx.dense(b))
    # ‖H ⊗ H‖₂ = 2. The norm 1.5 · 2^128 exceeds the float32 range
    # although every matrix entry and the rounded solution fit in float32.
    with np.errstate(over="raise", invalid="raise"):
        bounds = op.norm_bounds()
        result = stx.results(stx.solve(op, rhs))
    assert float(bounds.lower) == np.finfo(np.float32).max
    assert np.isposinf(to_host_array(bounds.upper))
    assert result.status == stx.Status.OK
    assert result.diagnostics.backward_error == 0
    expected = np.array([1 / (1.5 * 2**63), 0, 0, 0], np.float32)
    np.testing.assert_array_equal(to_host_array(result.value), expected, strict=True)


def test_norm_product_checks_range_after_all_factors(backend):
    a = backend.array(np.array([[2.0**64]], np.float32))
    d = stx.dense(a)
    with np.errstate(over="raise", invalid="raise"):
        # The implicit identity may have a wider default dtype.
        lower = stx.kron(d, d, stx.identity(2)).norm_bounds().lower
        np.testing.assert_array_equal(to_host_array(lower), np.finfo(np.float32).max, strict=True)
        # A final factor or network coefficient can bring the product back in range.
        quarter = stx.diag(backend.array(np.array([0.25], np.float32)))
        for op in (stx.kron(d, d, quarter), 0.25 * stx.einsum("ij,kl->ik|jl", a, a)):
            bounds = op.norm_bounds()
            assert float(bounds.lower) == float(bounds.upper) == 2.0**126
        zero = stx.diag(backend.array(np.zeros(1, np.float32)))
        bounds = stx.kron(d, d, zero).norm_bounds()
        assert float(bounds.lower) == float(bounds.upper) == 0


def test_empty_stored_lower_bounds():
    with stx.use_backend("numpy"):
        empty = stx.dense(np.empty((0, 0), np.float32))
        for op in (empty, stx.kron(empty, empty), stx.block_diag(empty, empty)):
            assert op.norm_bounds().lower == 0


def _operators(scale, vector):
    # Each bound (and the positive 1-by-1 matrix it bounds) is linear in scale.
    large, small = vector * 1e20 * scale, vector * 1e-20
    factors = (vector * 1e30 * scale, vector * 1e10, vector * 1e-10)
    diagonal = tuple(map(stx.diag, factors))
    return (
        stx.tensor_ops.rowwise_kron(large[:, None], small[:, None]),
        cp_unfold((large[:, None], small[:, None]), row_modes=0),
        stx.structures.multi_dot(diagonal),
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

    iterative = stx.solve(op, rhs, method=stx.methods.GMRES(rtol=0.1, preconditioner=None))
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
            query, rules=stx.api.default_rules.without("norm_fallback", "norm_by_actions")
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
        gradient = grad(lambda left: stx.tensor_ops.rowwise_kron(left, right).norm_bound())(matrix)
        np.testing.assert_allclose(gradient, [[0, 0], [0, np.sqrt(2)]], rtol=2e-6)


def test_unrepresentable_complex_factor_norms_cancel(backend):
    large = backend.array(np.array([[3e38 + 3e38j]], dtype=np.complex64))
    small = backend.array(np.array([[1e-30]], dtype=np.complex64))
    expected = np.hypot(3e38, 3e38) * 1e-30
    operators = (
        stx.tensor_ops.rowwise_kron(large, small),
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
