"""Numerical guards on the column fallback for inverse diagonals."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.ir.program import column_loops


def near_singular(dtype):
    # After the first elimination the middle block is [[t, 1], [d, t]],
    # d = stored(1/3) - 1/3 = ±eps/12. Rounding the multiplier makes d
    # vanish, so the computed 1/t differs from t/(t²-d) by 1/6 relatively.
    t = np.sqrt(np.finfo(dtype).eps / 2)
    return np.array([[3, 1, 0, 0], [0, t, 1, 0], [1, 1 / 3, t, 0], [0, 0, 0, 1]], dtype=dtype)


def query(matrix, offset=0):
    offsets = range(1 - len(matrix), len(matrix))
    bands = tuple(matrix.diagonal(i) for i in offsets)
    return stx.diagonal(stx.inv(stx.banded(bands, offsets)), offset)


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.complex64, np.complex128])
@pytest.mark.parametrize("n", [4, 10])
def test_small_band_growth(dtype, n):
    matrix = np.eye(n, dtype=dtype)
    matrix[:4, :4] = near_singular(dtype)
    if np.iscomplexobj(matrix):
        matrix *= 1j
    with stx.use_backend("numpy"):
        q = query(matrix)
        plan = stx.plan(q)
        assert "diagonal_by_columns" in {rule.name for rule in plan.rules_used}
        for scale in (1, 2.0**-32, 2.0**32):
            result = plan.results(query(matrix * scale))
            assert int(result.status) == stx.Status.UNRESOLVED
            assert np.isnan(result.value).all()


def values(matrix):
    return stx.compute(query(matrix), errors="nan")


@pytest.mark.parametrize("dtype", [np.float32, np.complex128])
def test_growth_isolated_under_jax_transforms(dtype):
    def evaluate(matrix):
        result = stx.results(query(matrix))
        tangent = jax.jvp(values, (matrix,), (matrix,))[1]
        gradient = jax.grad(lambda x: values(x).real.sum())(matrix)
        return result.status, result.value, tangent, gradient

    bad = jnp.asarray(near_singular(dtype))
    good = jnp.eye(4, dtype=dtype)
    with stx.use_backend("jax"):
        status, *leaves = evaluate(bad)
        assert int(status) == stx.Status.UNRESOLVED
        for leaf in leaves:
            assert np.isnan(leaf).all()
        status, *leaves = jax.jit(jax.vmap(evaluate))(jnp.stack([bad, good]))
        np.testing.assert_array_equal(status, [stx.Status.UNRESOLVED, stx.Status.OK])
        for leaf, expected in zip(leaves, [np.ones(4), -np.ones(4), -np.eye(4)], strict=True):
            assert np.isnan(leaf[0]).all()
            np.testing.assert_array_equal(leaf[1], expected)


@pytest.mark.torch
@pytest.mark.parametrize("dtype", [np.float64, np.complex64])
def test_growth_fails_torch_derivatives(dtype):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        bad = torch.tensor(near_singular(dtype), requires_grad=True)
        result = stx.results(query(bad))
        assert int(result.status) == stx.Status.UNRESOLVED
        assert result.value.isnan().all()
        (gradient,) = torch.autograd.grad(values(bad).real.sum(), bad)
        assert gradient.isnan().all()
        assert torch.func.jvp(values, (bad,), (bad,))[1].isnan().all()


@pytest.mark.parametrize("offset", [-3, 0, 3])
@pytest.mark.parametrize("dense", [False, True])
def test_off_diagonal_growth_with_small_diagonal(offset, dense):
    # Every diagonal entry of the inverse is one. Growth occurs in its
    # last column, which the lower diagonal does not sample.
    def build(matrix):
        if dense:
            return stx.diagonal(stx.inv(stx.dense(matrix)), offset)
        return query(matrix, offset)

    with stx.use_backend("numpy"):
        shift = np.eye(4, k=1)
        bad = build(np.eye(4) + 1e5 * shift)
        rules = stx.api.default_rules.without("diagonal_sandwich", "diagonal_product_entries")
        plan = stx.plan(bad, rules=rules)
        assert "diagonal_by_columns" in {rule.name for rule in plan.rules_used}
        refused = plan.results(bad)
        assert int(refused.status) == stx.Status.UNRESOLVED
        assert np.isnan(refused.value).all()
        healthy = np.eye(4) + 0.5 * shift
        result = plan.results(build(healthy))
        assert result.ok
        np.testing.assert_array_equal(result.value, np.diagonal(np.linalg.inv(healthy), offset))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_healthy_scaled_bands(dtype):
    rng = np.random.default_rng(128)
    matrix = 5 * np.eye(4) + rng.normal(size=(4, 4))
    if np.issubdtype(dtype, np.complexfloating):
        matrix = matrix + 1j * rng.normal(size=(4, 4))
    d = np.array([0.125, 1, 2, 8])
    with stx.use_backend("numpy"):
        for scale in (1e-20, 1e20):
            for base in (np.eye(4), matrix, d[:, None] * matrix * d):
                a = (scale * base).astype(dtype)
                result = stx.results(query(a))
                assert result.ok and result.value.dtype == dtype
                expected = np.diag(np.linalg.inv(a.astype(np.complex128)))
                np.testing.assert_allclose(result.value, expected, rtol=100 * np.finfo(dtype).eps)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("verify_residuals", [False, True])
@pytest.mark.parametrize("left", [False, True])
def test_scaled_band_inverse_growth(dtype, verify_residuals, left):
    def build(matrix, scale):
        inverse = query(matrix).operator
        d = stx.diag(np.full(4, scale, dtype=dtype))
        return stx.diagonal(d @ inverse if left else inverse @ d)

    with stx.use_backend("numpy"):
        bad = build(near_singular(dtype), 2)
        plan = stx.plan(bad, verify_residuals=verify_residuals)
        healthy = np.eye(4, dtype=dtype) + 0.5 * np.eye(4, k=1, dtype=dtype)
        for scale in (2, 2.0**-32, 2.0**32):
            result = plan.results(build(healthy, scale))
            assert result.ok
            np.testing.assert_array_equal(result.value, np.full(4, scale, dtype=dtype))
        refused = plan.results(bad)
        assert int(refused.status) == stx.Status.UNRESOLVED
        assert np.isnan(refused.value).all()


@pytest.mark.parametrize(
    "backend,dtype", [("numpy", np.float32), ("numpy", np.float64), ("jax", np.float32)]
)
@pytest.mark.parametrize("n", [4, 10])
@pytest.mark.parametrize("offset", [-1, 0, 1])
@pytest.mark.parametrize("expression", ["inverse", "sum", "product"])
def test_dense_inverse_growth(backend, dtype, n, offset, expression):
    xp = jnp if backend == "jax" else np

    def build(matrix):
        inverse = stx.inv(stx.dense(xp.asarray(matrix)))
        identity = stx.dense(xp.eye(n, dtype=dtype))
        if expression == "sum":
            inverse = inverse + identity
        elif expression == "product":
            inverse = inverse @ stx.inv(identity)
        return stx.diagonal(inverse, offset)

    with stx.use_backend(backend):
        matrix = np.eye(n, dtype=dtype)
        matrix[:4, :4] = near_singular(dtype)
        bad = build(matrix)
        plan = stx.plan(bad)
        healthy = np.eye(n, dtype=dtype) + 0.5 * np.eye(n, k=1, dtype=dtype)
        result = plan.results(build(healthy))
        assert result.ok
        expected = np.linalg.inv(healthy)
        if expression == "sum":
            expected += np.eye(n, dtype=dtype)
        np.testing.assert_array_equal(result.value, np.diagonal(expected, offset))
        refused = plan.results(bad)
        assert int(refused.status) == stx.Status.UNRESOLVED
        assert np.isnan(refused.value).all()


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_diagonal_scale_between_inverses(offset):
    with stx.use_backend("numpy"):
        inverse = stx.inv(stx.dense(near_singular(np.float64)))
        scale = stx.diag(np.full(4, 2.0))
        identity = stx.inv(stx.dense(np.eye(4)))
        result = stx.results(stx.diagonal(inverse @ scale @ identity, offset))
        assert int(result.status) == stx.Status.UNRESOLVED
        assert np.isnan(result.value).all()


@pytest.mark.parametrize("offset", [-1, 1])
def test_shifted_kronecker_preserves_inverse_growth(offset):
    with stx.use_backend("numpy"):
        inverse = stx.inv(stx.dense(near_singular(np.float64)))
        grid = stx.kron(inverse, stx.dense(np.ones((2, 2))))
        result = stx.results(stx.diagonal(grid, offset))
        assert int(result.status) == stx.Status.UNRESOLVED
        assert np.isnan(result.value).all()


@pytest.mark.parametrize("stream", [False, True])
def test_inverse_projected_onto_resolved_subspace(stream):
    # R is nearly singular along (1, -1), but R (1, 1)ᵀ = 8 (1, 1)ᵀ.
    with stx.use_backend("numpy"):
        pair = np.array([[1.0, -1.0], [-1.0, 1.0]])
        r = 8 * np.eye(2) - (4 - 2.0**-49) * pair
        inverse = stx.inv(stx.dense(r, stx.positive_definite))
        h = np.full((2, 2), 1.1)
        # Independent inputs exercise the product rule even for equal values.
        q = stx.diagonal(stx.dense(h.T.copy()) @ inverse @ stx.dense(h))
        limits = stx.Limits(max_dense_entries=0) if stream else stx.Limits(max_column_loops=0)
        result = stx.results(q, limits=limits)
        assert result.ok
        np.testing.assert_allclose(result.value, np.full(2, 2 * 1.1**2 / 8), rtol=1e-14)
        assert int(stx.results(stx.diagonal(inverse)).status) == stx.Status.UNRESOLVED


@pytest.mark.parametrize("offset", [-1, 0, 1])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_dense_inverse_without_column_loops(offset, dtype):
    def build(matrix):
        return stx.diagonal(stx.inv(stx.dense(matrix)), offset)

    with stx.use_backend("numpy"):
        healthy = np.eye(4, dtype=dtype) + 0.5 * np.eye(4, k=1, dtype=dtype)
        plan = stx.plan(build(healthy), limits=stx.Limits(max_column_loops=0))
        assert column_loops(plan._program) == 0
        result = plan.results(build(healthy))
        assert result.ok
        np.testing.assert_array_equal(result.value, np.diagonal(np.linalg.inv(healthy), offset))
        refused = plan.results(build(near_singular(dtype)))
        assert int(refused.status) == stx.Status.UNRESOLVED
        assert np.isnan(refused.value).all()


@pytest.mark.parametrize("offset", [0, 1])
def test_dense_product_reuses_inverse(offset):
    def build(matrix, right):
        return stx.diagonal(stx.inv(stx.dense(matrix)) @ stx.dense(right), offset)

    with stx.use_backend("numpy"):
        rng = np.random.default_rng(128)
        healthy = 5 * np.eye(4) + rng.normal(size=(4, 4))
        right = rng.normal(size=(4, 4))
        q = build(healthy, right)
        plan = stx.plan(q, limits=stx.Limits(max_column_loops=0))
        assert column_loops(plan._program) == 0
        ops = [instruction.op for instruction in plan._program.body]
        assert ops.count("lu") == 1
        assert ops.count("solve_triangular") == 2
        result = plan.results(q)
        assert result.ok
        np.testing.assert_allclose(
            result.value, np.diagonal(np.linalg.solve(healthy, right), offset)
        )
        refused = plan.results(build(near_singular(np.float64), np.zeros_like(right)))
        assert int(refused.status) == stx.Status.UNRESOLVED
        assert np.isnan(refused.value).all()
