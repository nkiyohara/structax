"""Accuracy and work of inverse contractions across different planner routes."""

from fractions import Fraction

import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.distributions import Gaussian


def _limits(stream):
    if stream:
        return stx.Limits(max_dense_entries=0)
    return stx.Limits(max_dense_entries=64, max_column_loops=0)


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize(
    "dtype,condition",
    [(np.float64, 1e8), (np.float64, 1e10), (np.float64, 1e12), (np.float32, 1e4)],
)
def test_squared_inverse_trace(stream, dtype, condition):
    k = np.array([[1 + 2 / condition, 1], [1, 1 + 2 / condition]], dtype)
    v = np.array([[1, 0], [2, 1 + np.finfo(dtype).eps]], dtype)

    # The rank-one contribution is on the large eigenvalue. A single
    # extra ulp couples the small eigenvalue into the answer twice.
    def reference(matrix):
        a = Fraction(float(matrix[0, 0]))
        delta = Fraction(float(v[1, 1])) - 1
        return 2 / (a + 1) ** 2 + delta * (a * a + 1) / (a * a - 1) ** 2

    with stx.use_backend("numpy"):

        def query(x):
            inverse = stx.inv(stx.dense(x))
            return stx.trace(inverse @ stx.diag(np.ones(2, dtype)) @ inverse @ stx.dense(v))

        plan = stx.plan(query(k), limits=_limits(stream))
        if not stream:
            assert "trace_of_stored_product" in {r.name for r in plan.rules_used}
        result = plan.results(query(k))
        assert reference(k) > Fraction(3, 4)
        assert int(result.status) == stx.Status.UNRESOLVED
        good = np.array([[2, 1], [1, 2]], dtype)
        healthy = plan.results(query(good))
        assert healthy.ok
        np.testing.assert_allclose(
            healthy.value, float(reference(good)), rtol=8 * np.finfo(dtype).eps
        )


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("dtype,small", [(np.float64, 1e-8), (np.float32, 1e-3)])
def test_resolved_inverse_multiplier(stream, dtype, small):
    k = np.array([[2, 1, 0], [1, 2, 0], [0, 0, small]], dtype)
    m = np.array([[1, 0, 0], [0, 1, 1], [0, 1, 1]], dtype)
    expected = np.array([2 / 3, 2 / 3, 1 / float(k[2, 2])])
    with stx.use_backend("numpy"):
        product = stx.inv(stx.dense(k)) @ stx.dense(m)
        for query, reference in ((stx.diagonal, expected), (stx.trace, expected.sum())):
            result = stx.results(query(product), limits=_limits(stream))
            assert result.ok and result.value.dtype == dtype
            np.testing.assert_allclose(result.value, reference, rtol=4 * np.finfo(dtype).eps)


@pytest.mark.parametrize("dtype,condition,tol", [(np.float64, 1e8, 2e-10), (np.float32, 1e4, 3e-5)])
def test_resolved_gaussian_kl(dtype, condition, tol):
    k = np.diag(np.array([1, 1 / condition], dtype=dtype))
    with stx.use_backend("numpy"):
        p = Gaussian.from_covariance(stx.dense(np.eye(2, dtype=dtype)))
        q = Gaussian.from_covariance(stx.dense(k))
        small = float(k[1, 1])
        expected = (1 / small - 1 + np.log(small)) / 2
        np.testing.assert_allclose(p.kl_divergence(q), expected, rtol=tol)


def test_single_precision_gp_trace():
    n = 8
    eye = np.eye(n, dtype=np.float32)
    k = np.ones_like(eye) + 1e-3 * eye
    dk = eye + np.full_like(eye, 0.5)
    noise = float(k[0, 0]) - 1
    expected = (n - 1) / noise + (1 + n / 2) / (n + noise)
    with stx.use_backend("numpy"):
        query = stx.trace(stx.inv(stx.dense(k, stx.positive_definite)) @ stx.dense(dk))
        result = stx.results(query)
        assert result.ok
        np.testing.assert_allclose(result.value, expected, rtol=2e-4)


@pytest.mark.parametrize("left", [True, False])
def test_thin_tridiagonal_product_work(left):
    n = 400
    with stx.use_backend("numpy"):
        g = stx.dense(np.ones((n, 2)))
        t = stx.banded((np.ones(n - 1), 4 * np.ones(n), np.ones(n - 1)), (-1, 0, 1))
        inverse = stx.inv(t)
        query = stx.diagonal(inverse @ g @ g.T if left else g @ g.T @ inverse)
        plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0, max_column_loops=0))
        assert int(plan.cost().compute.flops) < 80 * n
        result = plan.results(query)
        assert result.ok
        # T diag(T⁻¹ G Gᵀ) = 2·1 for these two identical columns.
        d = result.value
        np.testing.assert_allclose(4 * d + np.pad(d[1:], (0, 1)) + np.pad(d[:-1], (1, 0)), 2)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("rotate", [False, True])
def test_projected_cholesky_gram(backend, rotate):
    # Fixed input words from a rotated spectrum (1, .8, .5, 1e-16).
    # Fraction elimination gives (K⁻¹)₀₀ ≈ 3.6379245495505895e15.
    # The final coordinate is independent and has inverse entry one.
    k = np.eye(5)
    k[:4, :4] = [
        [0.38842570336692894, -0.11591973302478245, -0.40645242469943244, 0.05679106607457213],
        [-0.11591973302478245, 0.6902895549660797, 0.12104160966081201, -0.1755843853727695],
        [-0.40645242469943244, 0.12104160966081201, 0.4405987595308972, 0.04654928508422815],
        [0.05679106607457213, -0.1755843853727695, 0.04654928508422815, 0.7806859821360944],
    ]
    xp = np if backend == "numpy" else jnp
    with stx.use_backend(backend):
        inverse = stx.inv(stx.dense(xp.asarray(k), stx.positive_definite))

        def query(i):
            g = stx.dense(xp.eye(5)[:, i : i + 1])
            return stx.trace(inverse @ g @ g.T if rotate else g.T @ inverse @ g)

        plan = stx.plan(query(0))
        assert "trace_cholesky_gram" in {r.name for r in plan.rules_used}
        assert [i.op for i in plan._program.body].count("cholesky") == 1
        solves = [i for i in plan._program.body if i.op == "solve_triangular"]
        assert len(solves) == 2
        assert solves[0].inputs[0] == solves[1].inputs[0]
        assert [dict(i.static)["orientation"] for i in solves] == ["plain", "adjoint"]
        assert int(plan.results(query(0)).status) == stx.Status.UNRESOLVED
        healthy = plan.results(query(4))
        assert healthy.ok
        np.testing.assert_allclose(healthy.value, 1)


@pytest.mark.parametrize("dtype,small", [(np.float64, 1e-8), (np.float32, 1e-3)])
def test_hermitian_projection_with_large_resolved_gain(dtype, small):
    with stx.use_backend("numpy"):
        k = np.diag(np.array([1, 1, small], dtype))
        g = stx.dense(np.eye(3, dtype=dtype)[:, -1:])
        product = g.H @ stx.inv(stx.dense(k, stx.positive_definite)) @ g
        for limits in (_limits(True), _limits(False)):
            result = stx.results(stx.diagonal(product), limits=limits)
            assert result.ok
            np.testing.assert_allclose(
                result.value, [1 / float(k[2, 2])], rtol=4 * np.finfo(dtype).eps
            )


@pytest.mark.parametrize("dtype,small", [(np.float32, 1e-4), (np.float64, 1e-9)])
def test_triangular_gram_uses_the_input_factor(dtype, small):
    # The input is T, not a covariance with condition number cond(T)².
    with stx.use_backend("numpy"):
        basis = stx.dense(np.eye(2, dtype=dtype))

        def query(pivot):
            t = stx.triangular(np.diag(np.array([1, pivot], dtype)))
            solved = stx.inv(t) @ basis
            return stx.diagonal(solved.H @ solved)

        healthy = stx.results(query(small))
        assert healthy.ok
        np.testing.assert_allclose(healthy.value, [1, small**-2], rtol=4 * np.finfo(dtype).eps)
        assert int(stx.results(query(np.finfo(dtype).eps)).status) == stx.Status.UNRESOLVED


@pytest.mark.parametrize("stream", [False, True])
def test_wide_gram_bounds_the_back_solve(stream):
    with stx.use_backend("numpy"):
        g = stx.dense(np.tile(np.eye(3), (1, 4)))

        def query(pivot):
            k = stx.dense(np.diag([1.0, 2.0, pivot]), stx.positive_definite)
            return stx.trace(g.H @ stx.inv(k) @ g)

        plan = stx.plan(query(0.5), limits=_limits(stream))
        healthy = plan.results(query(0.5))
        assert healthy.ok
        np.testing.assert_allclose(healthy.value, 14)
        assert int(plan.results(query(1e-16)).status) == stx.Status.UNRESOLVED


def test_wide_single_precision_identity_retains_projected_check():
    n = 128
    with stx.use_backend("numpy"):
        k = stx.dense(np.eye(n, dtype=np.float32), stx.positive_definite)
        g = stx.dense(np.ones((n, n + 1), dtype=np.float32))
        result = stx.results(stx.trace(g.H @ stx.inv(k) @ g))
        assert result.ok
        np.testing.assert_allclose(result.value, n * (n + 1))
