"""Fourier ordering, high-contrast thin inverses and partial definite pencils."""

import numpy as np
import pytest

import structax as stx
from structax.structures import block_circulant


def test_fourier_smallest_preserves_descending_ties():
    h = np.array([np.diag([3.0, 8.0]), np.diag([1.0, 0.0]), np.zeros((2, 2)), np.zeros((2, 2))])
    a = block_circulant(h)
    full = [8, 8, 8, 8, 4, 3 + 1j, 3 - 1j, 2]
    np.testing.assert_allclose(stx.compute(stx.eigvals(a)), full)
    for count in (1, 3):
        query = stx.eigvals(a, k=count, which="smallest")
        np.testing.assert_allclose(stx.compute(query), [2, 3 + 1j, 3 - 1j][:count])


def test_fourier_hermitian_largest_descends():
    a = block_circulant(np.array([np.diag([3.0, 8.0]), np.diag([1.0, 2.0])]), stx.hermitian)
    np.testing.assert_allclose(stx.compute(stx.eigvals(a)), [2, 4, 6, 10])
    np.testing.assert_allclose(stx.compute(stx.eigvals(a, k=2, which="largest")), [10, 6])


@pytest.mark.parametrize("diagonal", [False, True])
@pytest.mark.parametrize("case", ["coordinate", "rotated", "near_unit", "mixed"])
def test_thin_float32_contrast(case, diagonal):
    _check_thin(case, diagonal)


def _check_thin(case, diagonal):
    sigma = 2.0**-26
    u = np.eye(5, 2, dtype=np.float32)
    if case == "rotated":
        u[:2] = [[0.6, -0.8], [0.8, 0.6]]
    if case == "mixed":
        u = np.linalg.qr(np.random.default_rng(23).normal(size=u.shape))[0].astype(u.dtype)
    if case == "near_unit":
        u[2, 0] = 2.0**-13
    d = np.array([1, 2], dtype=np.float32)
    basis = stx.orthonormal(u)
    a = (
        sigma * stx.identity(5, dtype=u.dtype)
        + basis @ stx.diag(d, stx.positive_definite) @ basis.H
    )
    rhs = u.copy()
    rhs[3, 1] += sigma
    query = stx.diagonal(stx.inv(a)) if diagonal else stx.solve(a, rhs)
    actual = stx.compute(query, errors="raise")
    matrix = sigma * np.eye(5) + (u.astype(float) * d) @ u.T
    expected = np.diag(np.linalg.inv(matrix)) if diagonal else np.linalg.solve(matrix, rhs)
    assert actual.dtype == u.dtype
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("which", ["largest", "smallest"])
def test_partial_pencil_back_transform_width(which):
    rng = np.random.default_rng(141)
    root = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    metric = root @ root.conj().T
    a = (root * np.arange(1.0, 6.0)) @ root.conj().T
    query = stx.eigenpairs(
        stx.dense(a, stx.hermitian),
        metric=stx.dense(metric, stx.positive_definite),
        k=2,
        which=which,
    )
    plan = stx.plan(query)
    values, vectors = plan(query, errors="raise")
    np.testing.assert_allclose(values, [5, 4] if which == "largest" else [1, 2])
    np.testing.assert_allclose(a @ vectors, (metric @ vectors) * values, atol=1e-11)
    np.testing.assert_allclose(vectors.conj().T @ metric @ vectors, np.eye(2), atol=1e-11)
    solves = [i for i in plan._program.body if i.op == "solve_triangular"]
    assert solves[-1].inputs[1].shape == (5, 2)


@pytest.mark.parametrize("bad_metric", [False, True])
def test_partial_pencil_checks_unselected_block(bad_metric):
    a, b = np.diag([1.0, 2.0, 3.0, 4.0]), np.eye(4)
    (b if bad_metric else a)[0, 1] = 0.25
    query = stx.eigenpairs(
        stx.dense(a, stx.hermitian),
        metric=stx.dense(b, stx.positive_definite),
        k=1,
        which="largest",
    )
    assert stx.results(query).status == stx.Status.VIOLATED


@pytest.mark.parametrize("case", ["rotated", "near_unit", "mixed"])
def test_thin_without_wide_accumulation(jax_x64_disabled, case):
    with stx.use_backend("jax"):
        for diagonal in (False, True):
            _check_thin(case, diagonal)


def test_default_rank_one_inverse():
    u = np.eye(4, 1, dtype=np.float32)
    basis = stx.orthonormal(u)
    weight = stx.diag(np.ones(1, np.float32), stx.positive_definite)
    a = 2.0**-26 * stx.identity(4, dtype=u.dtype) + basis @ weight @ basis.H
    solve, diagonal = stx.compute((stx.solve(a, u[:, 0]), stx.diagonal(stx.inv(a))), errors="raise")
    np.testing.assert_array_equal(solve, u[:, 0])
    np.testing.assert_array_equal(diagonal, [1, 2**26, 2**26, 2**26])


def test_partial_pencil_checks_structured_unselected_block():
    a = stx.diag(np.array([1.0 + 1j, 2.0, 3.0]), stx.hermitian)
    b = stx.dense(np.eye(3), stx.positive_definite)
    query = stx.eigenpairs(a, metric=b, k=1, which="largest")
    assert stx.results(query).status == stx.Status.VIOLATED


def _unit_shifted(u, sigma=2.0**-26):
    basis = stx.orthonormal(u)
    weights = stx.diag(np.ones(u.shape[1], u.dtype), stx.positive_definite)
    return sigma * stx.identity(u.shape[0], dtype=u.dtype) + basis @ weights @ basis.H


def test_near_span_rounded_product(jax_x64_disabled):
    u = np.array([61, 19, 3, 2, 1, 0, 0, 0], np.float32) / 64
    b = np.float32(0.7) * u
    with stx.use_backend("jax"):
        result = stx.results(stx.solve(_unit_shifted(u[:, None]), b))
    assert result.status == stx.Status.UNRESOLVED
    assert np.isnan(result.value).all()


@pytest.mark.parametrize("offset", [-1, 1])
def test_householder_inverse_offset(jax_x64_disabled, offset):
    v = np.array([201, 130, 89, 17, 5], np.float32) / 256
    u = np.pad(np.eye(5, dtype=np.float32) - 2 * np.outer(v, v), ((0, 6), (0, 0)))
    with stx.use_backend("jax"):
        result = stx.results(stx.diagonal(stx.inv(_unit_shifted(u)), offset))
    assert result.status == stx.Status.UNRESOLVED
    assert np.isnan(result.value).all()


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_nonfinite_partial_pencil_is_unresolved(bad):
    a = stx.diag(np.array([bad, 2, 3, 4], complex), stx.hermitian)
    b = stx.dense(np.eye(4), stx.positive_definite)
    for k in (None, 1):
        query = stx.eigenpairs(a, metric=b, k=k, which="largest")
        assert stx.results(query).status == stx.Status.UNRESOLVED


@pytest.mark.parametrize("copies", [1, 4])
def test_projection_failure_is_per_column(jax_x64_disabled, copies):
    u = np.array([61, 19, 3, 2, 1, 0, 0, 0], np.float32) / 64
    rhs = np.column_stack((u, np.float32(0.7) * u) * copies)
    with stx.use_backend("jax"):
        query = stx.solve(_unit_shifted(u[:, None]), rhs)
        plan = stx.plan(query)
        assert "solve_shifted_thin" in {rule.name for rule in plan.rules_used}
        result = plan.results(query)
    np.testing.assert_array_equal(result.status, [stx.Status.OK, stx.Status.UNRESOLVED] * copies)
    np.testing.assert_array_equal(result.value[:, ::2], rhs[:, ::2])
    assert np.isnan(result.value[:, 1::2]).all()


def test_resolved_inverse_offset(jax_x64_disabled):
    u = np.array([[0.6], [0.8], [0], [0]], dtype=np.float32)
    with stx.use_backend("jax"):
        result = stx.results(stx.diagonal(stx.inv(_unit_shifted(u)), 1))
    assert result.status == stx.Status.OK
    np.testing.assert_allclose(result.value, [0.48 * (1 - 2**26), 0, 0], rtol=1e-6)


def test_coordinate_projection_resolves_all_columns(jax_x64_disabled):
    u = np.eye(64, 32, dtype=np.float32)
    rhs = np.column_stack((u[:, 0], u.sum(axis=1), np.ones(64, np.float32)))
    with stx.use_backend("jax"):
        result = stx.results(stx.solve(_unit_shifted(u, 1.0), rhs))
    expected = rhs.copy()
    expected[:32] /= 2
    np.testing.assert_array_equal(result.status, [stx.Status.OK] * 3)
    np.testing.assert_array_equal(result.value, expected)


def test_mixed_projection_with_moderate_shift(jax_x64_disabled):
    rng = np.random.default_rng(12)
    u = np.linalg.qr(rng.normal(size=(200, 10)))[0].astype(np.float32)
    rhs = (u @ rng.normal(size=10) + 0.1 * rng.normal(size=200)).astype(np.float32)
    with stx.use_backend("jax"):
        result = stx.results(stx.solve(_unit_shifted(u, 1e-3), rhs))
    assert result.status == stx.Status.OK
    expected = np.linalg.solve(1e-3 * np.eye(200) + u.astype(float) @ u.T, rhs)
    assert np.linalg.norm(np.asarray(result.value) - expected) <= 1e-6 * np.linalg.norm(expected)


def _mixed_block(n, rank, width, dtype):
    rng = np.random.default_rng(3)
    u = np.linalg.qr(rng.normal(size=(n, rank)))[0].astype(dtype)
    rhs = u @ rng.normal(size=(rank, width)) + 0.1 * rng.normal(size=(n, width))
    return u, rhs.astype(dtype)


@pytest.mark.parametrize("backend, dtype", [("numpy", np.float64), ("jax", np.float32)])
@pytest.mark.parametrize("n, rank, width", [(200, 10, 64), (64, 4, 8)])
@pytest.mark.parametrize("sigma", [1e-3, 1.0])
def test_shifted_thin_block_route(jax_x64_disabled, backend, dtype, n, rank, width, sigma):
    u, rhs = _mixed_block(n, rank, width, dtype)
    with stx.use_backend(backend):
        query = stx.solve(_unit_shifted(u, sigma), rhs)
        plan = stx.plan(query)
        assert "solve_shifted_thin" in {rule.name for rule in plan.rules_used}
        if sigma == 1.0:
            actual = plan(query, errors="raise")
            expected = np.linalg.solve(np.eye(n) + u.astype(float) @ u.T, rhs)
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_mixed_block_with_moderate_shift(jax_x64_disabled):
    u, rhs = _mixed_block(200, 10, 64, np.float32)
    with stx.use_backend("jax"):
        result = stx.results(stx.solve(_unit_shifted(u, 1e-3), rhs))
    ok = np.asarray(result.status) == stx.Status.OK
    assert ok.sum() >= 50
    expected = np.linalg.solve(1e-3 * np.eye(200) + u.astype(float) @ u.T, rhs[:, ok])
    error = np.linalg.norm(np.asarray(result.value)[:, ok] - expected, axis=0)
    assert np.all(error <= 1e-6 * np.linalg.norm(expected, axis=0))


def test_shifted_thin_block_preserves_small_complements(jax_x64_disabled):
    u = np.zeros((64, 4), np.float32)
    u[:5, 0] = np.array([61, 19, 3, 2, 1], np.float32) / 64
    u[5:8, 1:] = np.eye(3)
    rhs = np.tile(u, (1, 2))
    rhs[-1, 3] = 2.0**-26
    rhs[:, 4] *= np.float32(0.7)
    with stx.use_backend("jax"):
        result = stx.results(stx.solve(_unit_shifted(u), rhs))
    expected = np.tile(u, (1, 2))
    expected[-1, 3] = 1
    expected[:, 4] = np.nan
    statuses = [stx.Status.OK] * 8
    statuses[4] = stx.Status.UNRESOLVED
    np.testing.assert_array_equal(result.status, statuses)
    np.testing.assert_array_equal(result.value, expected)


@pytest.mark.parametrize("n, rank, sigma", [(1000, 5, 1e-3), (1000, 20, 1e-3), (50, 5, 2.0**-26)])
@pytest.mark.parametrize("offset", [1, -3])
def test_inverse_offset_normwise_accuracy(jax_x64_disabled, n, rank, sigma, offset):
    rng = np.random.default_rng(0)
    u = np.linalg.qr(rng.normal(size=(n, rank)))[0].astype(np.float32)
    with stx.use_backend("jax"):
        result = stx.results(stx.diagonal(stx.inv(_unit_shifted(u, sigma)), offset))
    assert result.status == stx.Status.OK
    expected = np.diag(np.linalg.inv(sigma * np.eye(n) + u.astype(float) @ u.T), offset)
    assert np.linalg.norm(np.asarray(result.value) - expected) <= 1e-6 * np.linalg.norm(expected)


@pytest.mark.parametrize("width", [32, 33, 64])
def test_coordinate_block_width(jax_x64_disabled, width):
    u = np.eye(200, 64, dtype=np.float32)
    rhs = u[:, :width].copy()
    with stx.use_backend("jax"):
        result = stx.results(stx.solve(_unit_shifted(u, 1.0), rhs))
    np.testing.assert_array_equal(result.status, [stx.Status.OK] * width)
    np.testing.assert_array_equal(result.value, rhs / 2)


def test_scaled_block_columns(jax_x64_disabled):
    u = np.eye(64, 4, dtype=np.float32)
    rhs = np.ones((64, 8), np.float32)
    rhs[:, 0] *= 2.0**64
    rhs[:, 1] *= 2.0**-80
    with stx.use_backend("jax"):
        result = stx.results(stx.solve(_unit_shifted(u, 1.0), rhs))
    expected = rhs.copy()
    expected[:4] /= 2
    np.testing.assert_array_equal(result.status, [stx.Status.OK] * 8)
    np.testing.assert_array_equal(result.value, expected)


def _check_near_span_block(backend, dtype, n, rank, width, mix, minimum, tolerance, seed=7):
    rng = np.random.default_rng(seed)
    u = np.linalg.qr(rng.normal(size=(n, rank)))[0].astype(dtype)
    rhs = (u @ rng.normal(size=(rank, width)) + mix * rng.normal(size=(n, width))).astype(dtype)
    with stx.use_backend(backend):
        query = stx.solve(_unit_shifted(u, 1e-3), rhs)
        plan = stx.plan(query)
        assert "solve_shifted_thin" in {rule.name for rule in plan.rules_used}
        result = plan.results(query)
    assert result.value.dtype == dtype
    ok = np.asarray(result.status) == stx.Status.OK
    assert ok.sum() >= minimum
    expected = np.linalg.solve(1e-3 * np.eye(n) + u.astype(float) @ u.T, rhs[:, ok])
    error = np.linalg.norm(np.asarray(result.value)[:, ok] - expected, axis=0)
    assert np.all(error <= tolerance * np.linalg.norm(expected, axis=0))


@pytest.mark.parametrize(
    "n, mix, minimum", [(200, 1e-2, 42), (200, 1e-3, 44), (1000, 1e-2, 63), (1000, 1e-3, 63)]
)
def test_near_span_block(jax_x64_disabled, n, mix, minimum):
    _check_near_span_block("jax", np.float32, n, 10, 64, mix, minimum, 1e-7 / mix)


@pytest.mark.parametrize("seed", [7, 25])
@pytest.mark.parametrize("backend, mix, minimum", [("jax", 1e-2, 9), ("numpy", 1e-5, 3)])
def test_rank_one_near_span_block(backend, mix, minimum, seed):
    _check_near_span_block(backend, np.float64, 100, 1, 16, mix, minimum, 1e-12, seed)
