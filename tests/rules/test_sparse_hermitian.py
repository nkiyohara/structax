"""Hermitian verification for direct factors under a zero dense formation budget."""

import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx
from structax.families.block_banded import block_tridiagonal
from structax.families.sparse.direct import inertia, static_sparse

LIMITS = stx.Limits(max_dense_entries=0)


@pytest.mark.parametrize("promise", [stx.hermitian, stx.positive_definite])
@pytest.mark.parametrize(
    "tail, expected",
    [
        ([np.nan], stx.Status.UNRESOLVED),
        ([np.inf], stx.Status.UNRESOLVED),
        ([1.0, np.nan], stx.Status.UNRESOLVED),
        ([np.finfo(float).max] * 2, stx.Status.UNRESOLVED),
        ([1.0, -3.0], stx.Status.VIOLATED),
        ([3.0, -1.0], stx.Status.OK),
    ],
)
def test_sparse_logdet_coalesced_pivots(backend, promise, tail, expected):
    indices = (0,) + (1,) * len(tail)
    a = static_sparse(backend.array([1.0, *tail]), indices, indices, (2, 2), promise)
    with np.errstate(over="ignore", invalid="ignore"):
        result = stx.results(stx.logdet(a), limits=LIMITS)
    assert int(result.status) == expected
    if expected == stx.Status.OK:
        np.testing.assert_allclose(to_host_array(result.value), np.log(2.0))
    else:
        assert np.isnan(to_host_array(result.value))


def _sparse(backend, matrix, promise):
    rows, cols = np.nonzero(matrix)
    return static_sparse(backend.array(matrix[rows, cols]), rows, cols, matrix.shape, promise)


@pytest.mark.parametrize("promise", [stx.hermitian, stx.positive_definite])
@pytest.mark.parametrize("dtype, large", [(np.float32, 1e6), (np.float64, 1e17)])
@pytest.mark.parametrize("mirror", [0.2, 1.0])
def test_sparse_mirror_scale(backend, promise, dtype, large, mirror):
    matrix = np.array([[large, 0, 0], [0, 2, 1], [0, mirror, 2]], dtype=dtype)
    a = _sparse(backend, matrix, promise)
    rhs = np.ones(3, dtype=dtype)
    queries = stx.logdet(a), stx.quadratic_form(stx.inv(a), backend.array(rhs))
    plan = stx.plan(queries, limits=LIMITS)
    assert any(prop == stx.hermitian for _, prop in plan.verified)
    expected = np.linalg.slogdet(matrix)[1], rhs @ np.linalg.solve(matrix, rhs)
    for result, reference in zip(plan.results(queries), expected, strict=True):
        if mirror == 1.0:
            assert int(result.status) == stx.Status.OK
            np.testing.assert_allclose(to_host_array(result.value), reference, rtol=2e-6)
        else:
            assert int(result.status) == stx.Status.VIOLATED
            assert np.isnan(to_host_array(result.value))


@pytest.mark.parametrize("mirror", [0.2, 1.0])
def test_sparse_saddle_point_zero_diagonal_pair(backend, mirror):
    # Eliminating the 2 first leaves a nonzero pivot for the first constraint.
    matrix = np.array([[1e17, 0, 0, 0], [0, 2, 1, 0], [0, 1, 0, 1], [0, 0, mirror, 0]])
    a = _sparse(backend, matrix, stx.hermitian)
    result = stx.results(inertia(a), limits=LIMITS)
    if mirror == 1.0:
        assert int(result.status) == stx.Status.OK
        np.testing.assert_array_equal(to_host_array(result.value), [3, 1, 0])
    else:
        assert int(result.status) == stx.Status.VIOLATED


@pytest.mark.parametrize("mirror", [0.2, 1.0])
def test_block_tridiagonal_saddle_point_zero_diagonal_pair(backend, mirror):
    # A symmetric saddle point is indefinite, so this promise uses block LU.
    diagonal = np.array([1e17 * np.eye(2), [[0.0, 1.0], [mirror, 0.0]]])
    off = backend.array(np.zeros((1, 2, 2)))
    a = block_tridiagonal(backend.array(diagonal), off, stx.hermitian, upper=off)
    query = stx.solve(a, backend.array(np.ones(4)))
    plan = stx.plan(query, limits=LIMITS)
    result = plan.results(query)
    if mirror == 1.0:
        assert int(result.status) == stx.Status.OK
        np.testing.assert_allclose(to_host_array(result.value), [1e-17, 1e-17, 1.0, 1.0])
    else:
        assert int(result.status) == stx.Status.VIOLATED
        assert np.isnan(to_host_array(result.value)).all()
    assert any(prop == stx.hermitian for _, prop in plan.verified)


@pytest.mark.parametrize("between_blocks", [False, True])
@pytest.mark.parametrize("mirror", [0.2, 1.0, np.nan, np.inf])
def test_block_tridiagonal_mirror_scale(backend, between_blocks, mirror):
    if between_blocks:
        diagonal = np.array([np.diag([1e17, 2.0])] * 2)
        lower = np.array([np.diag([1e16, 1.0])])
        upper = np.array([np.diag([1e16, mirror])])
    else:
        diagonal = np.array([[[1e17, 0, 0], [0, 2, 1], [0, mirror, 2]]])
        lower = upper = np.empty((0, 3, 3))
    a = block_tridiagonal(
        backend.array(diagonal),
        backend.array(lower),
        stx.positive_definite,
        upper=backend.array(upper),
    )
    query = stx.logdet(a)
    plan = stx.plan(query, limits=LIMITS)
    assert any(prop == stx.positive_definite for _, prop in plan.verified)
    with np.errstate(invalid="ignore"):
        result = plan.results(query)
    if mirror == 1.0:
        assert int(result.status) == stx.Status.OK
        matrix = diagonal[0]
        if between_blocks:
            matrix = np.block([[diagonal[0], upper[0]], [lower[0], diagonal[1]]])
        np.testing.assert_allclose(to_host_array(result.value), np.linalg.slogdet(matrix)[1])
    else:
        assert int(result.status) == stx.Status.VIOLATED
        assert np.isnan(to_host_array(result.value))
