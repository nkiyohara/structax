"""Numerical guards on the column fallback for inverse diagonals."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx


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
        rules = stx.default_rules.without("diagonal_sandwich", "diagonal_product_entries")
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
