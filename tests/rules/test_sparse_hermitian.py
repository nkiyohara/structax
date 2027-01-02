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


@pytest.mark.parametrize("noise", [1e-2, 1e-3])
def test_sparse_posterior_logdet_after_cancellation(backend, noise):
    prior = np.eye(4)
    prior[:3, :3] = [[1, 0.6, 0.36], [0.6, 1, 0.6], [0.36, 0.6, 1]]
    innovation = prior[:3, :3] + noise * np.eye(3)
    gain = prior[:, :3] @ np.linalg.inv(innovation)
    p, s = (_sparse(backend, a, stx.positive_definite) for a in (prior, innovation))
    rows, cols = np.nonzero(gain)
    k = static_sparse(backend.array(gain[rows, cols]), rows, cols, gain.shape)
    posterior = stx.assume(p - k @ s @ k.H, stx.positive_definite)
    result = stx.results(stx.logdet(posterior), limits=LIMITS)
    assert int(result.status) == stx.Status.OK
    reference = np.linalg.slogdet(prior - gain @ innovation @ gain.T)[1]
    np.testing.assert_allclose(to_host_array(result.value), reference, rtol=1e-13)


def test_sparse_indefinite_congruence_after_cancellation(backend):
    # The first two columns cancel, leaving a positive and a negative square.
    x, y = 1.234, 1.9
    matrix = np.array([[x, 3 * x, 0.05, 0], [y, 3 * y, 0, 0.05]])
    rows, cols = np.nonzero(matrix)
    m = static_sparse(backend.array(matrix[rows, cols]), rows, cols, matrix.shape)
    d = stx.diag(backend.array([1.0, -1 / 9, 1.0, -1.0]))
    result = stx.results(inertia(m @ d @ m.H), limits=LIMITS)
    assert int(result.status) == stx.Status.OK
    np.testing.assert_array_equal(to_host_array(result.value), [1, 1, 0])


@pytest.mark.parametrize("duplicates", [False, True])
@pytest.mark.parametrize("skew", [0.0, 0.001])
def test_sparse_pair_after_local_cancellation(backend, duplicates, skew):
    # Two orders of summation for a symmetric pair, with an unrelated large entry.
    left = np.array([[1e17, 0, 0], [0, 0.001, 1], [0, -0.9, 0.001]])
    right = np.array([[0, 0, 0], [0, 0, -0.9], [0, -0.1 + skew, 0]])
    last = np.array([[0, 0, 0], [0, 0, -0.1], [0, 1, 0]])
    if duplicates:
        part, rows, cols = np.nonzero([left, right, last])
        values = np.stack((left, right, last))[part, rows, cols]
        a = static_sparse(backend.array(values), rows, cols, left.shape, stx.positive_definite)
    else:
        terms = []
        for t in (left, right, last):
            rows, cols = np.nonzero(t)
            terms.append(static_sparse(backend.array(t[rows, cols]), rows, cols, t.shape))
        a = stx.assume(terms[0] + terms[1] + terms[2], stx.positive_definite)
    result = stx.results(stx.logdet(a), limits=LIMITS)
    if skew:
        assert int(result.status) == stx.Status.VIOLATED
        assert np.isnan(to_host_array(result.value))
    else:
        assert int(result.status) == stx.Status.OK
        np.testing.assert_allclose(to_host_array(result.value), np.log(1e11), rtol=1e-14)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_block_hermitian_lu_nonfinite(backend, bad):
    a = block_tridiagonal(
        backend.array([[[2.0]], [[3.0]]]),
        backend.array([[[bad]]]),
        stx.hermitian,
        upper=backend.array([[[1.0]]]),
    )
    rhs = backend.array(np.ones(2))
    queries = stx.solve(a, rhs), stx.quadratic_form(stx.inv(a), rhs)
    with np.errstate(invalid="ignore"):
        results = stx.results(queries, limits=LIMITS)
    for result in results:
        assert int(result.status) == stx.Status.UNRESOLVED
        assert np.isnan(to_host_array(result.value)).all()


def test_block_cholesky_overflowing_complex_diagonal(backend):
    a = block_tridiagonal(
        backend.array([[[1.5e308 + 1.5e308j]]]),
        backend.array(np.empty((0, 1, 1), dtype=complex)),
        stx.positive_definite,
    )
    with np.errstate(over="ignore", invalid="ignore"):
        result = stx.results(stx.logdet(a), limits=LIMITS)
    assert int(result.status) == stx.Status.VIOLATED
    assert np.isnan(to_host_array(result.value))


def test_duplicate_cancellation_cannot_hide_a_finite_asymmetric_pair(backend):
    # Even on the pair itself, a large cancelling prefix cannot justify 80% skew.
    a = static_sparse(
        backend.array([2.0, 1e17, -1e17, 1.0, 0.2, 2.0]),
        (0, 0, 0, 0, 1, 1),
        (0, 1, 1, 1, 0, 1),
        (2, 2),
        stx.positive_definite,
    )
    result = stx.results(stx.logdet(a), limits=LIMITS)
    assert int(result.status) == stx.Status.VIOLATED
    assert np.isnan(to_host_array(result.value))


def _unpromised_sparse(backend, matrix):
    rows, cols = np.nonzero(matrix)
    return static_sparse(backend.array(matrix[rows, cols]), rows, cols, matrix.shape)


def test_sparse_assembled_checkpoint(tmp_path, backend):
    from structax.serialization import load_plan, save_plan

    base = np.array([[3.0, 0.5, 0.0], [0.5, 4.0, 0.0], [0.0, 0.0, 3.0]])
    update = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.25], [0.0, 0.25, 1.0]])
    a = _sparse(backend, base, stx.positive_definite) + _sparse(
        backend, update, stx.positive_definite
    )
    rhs = np.arange(1.0, 4.0)
    queries = stx.logdet(a), stx.solve(a, backend.array(rhs)), stx.diagonal(stx.inv(a))
    plan = stx.plan(queries, limits=LIMITS)
    assert "assemble_sparse_sum" in plan.explain()
    path = tmp_path / "assembled.json"
    save_plan(plan, path)
    results = load_plan(path).results(queries)
    matrix = base + update
    expected = (
        np.linalg.slogdet(matrix)[1],
        np.linalg.solve(matrix, rhs),
        np.diag(np.linalg.inv(matrix)),
    )
    for result, reference in zip(results, expected, strict=True):
        assert int(result.status) == stx.Status.OK
        np.testing.assert_allclose(to_host_array(result.value), reference, rtol=1e-13)


@pytest.mark.parametrize("duplicates", [False, True])
@pytest.mark.parametrize("dtype, scale", [(np.float32, 1e37), (np.float64, 1e302)])
def test_sparse_overflowing_term_scale(backend, duplicates, dtype, scale):
    # The sum of magnitudes overflows, but the signed sums are representable.
    prefix = np.array([[0, np.finfo(dtype).max * 0.9], [0, 0]], dtype)
    tail = np.array([[scale, 0.5 * scale], [0.1 * scale, scale]], dtype)
    terms = np.stack((prefix, -prefix, tail))
    if duplicates:
        part, rows, cols = np.nonzero(terms)
        values = backend.array(terms[part, rows, cols])
        a = static_sparse(values, rows, cols, tail.shape, stx.positive_definite)
    else:
        x, y, z = (_unpromised_sparse(backend, t) for t in terms)
        a = stx.assume(x + y + z, stx.positive_definite)
    with np.errstate(over="ignore", invalid="ignore"):
        result = stx.results(stx.logdet(a), limits=LIMITS)
    assert int(result.status) == stx.Status.VIOLATED
    assert np.isnan(to_host_array(result.value))


def test_sparse_row_reduced_kkt_inertia(backend):
    matrix = np.array([[2, 0, 0.6, 0.7], [0, 3, 1, 0.5], [0.6, 1, 0, 0], [0.7, 0.5, 0, 0]])
    transform = np.diag([0.7, 1, 1, 1])
    transform[3, 2] = -0.7 / 0.6
    t = _unpromised_sparse(backend, transform)
    k = _sparse(backend, matrix, stx.hermitian)
    result = stx.results(inertia(t @ k @ t.H), limits=LIMITS)
    assert int(result.status) == stx.Status.OK
    np.testing.assert_array_equal(to_host_array(result.value), [2, 2, 0])


def test_sparse_float32_posterior(backend):
    prior = np.eye(4)
    prior[:3, :3] = [[1, 0.6, 0.36], [0.6, 1, 0.6], [0.36, 0.6, 1]]
    innovation = prior[:3, :3] + 1e-4 * np.eye(3)
    gain = prior[:, :3] @ np.linalg.inv(innovation)
    p, s, k = (_unpromised_sparse(backend, m.astype(np.float32)) for m in (prior, innovation, gain))
    posterior = stx.assume(p - k @ s @ k.H, stx.positive_definite)
    result = stx.results(stx.logdet(posterior), limits=LIMITS)
    assert int(result.status) == stx.Status.OK
    reference = np.linalg.slogdet(prior - gain @ innovation @ gain.T)[1]
    np.testing.assert_allclose(to_host_array(result.value), reference, atol=0.003, rtol=0)


def test_block_assembled_posterior(backend):
    prior = np.array([[1, 0.6, 0.36], [0.6, 1, 0.6], [0.36, 0.6, 1]])
    innovation = prior + 0.01 * np.eye(3)
    gain = prior @ np.linalg.inv(innovation)
    empty = backend.array(np.empty((0, 3, 3)))
    p = block_tridiagonal(backend.array(prior[None]), empty)
    s = block_tridiagonal(backend.array(innovation[None]), empty)
    k = block_tridiagonal(backend.array(gain[None]), empty, upper=empty)
    a = p - k @ s @ k.H
    rhs = np.ones(3)
    queries = (
        stx.logabsdet(a),
        stx.quadratic_form(stx.inv(a), backend.array(rhs)),
        stx.diagonal(stx.inv(a)),
    )
    matrix = prior - gain @ innovation @ gain.T
    inverse = np.linalg.inv(matrix)
    expected = np.linalg.slogdet(matrix)[1], rhs @ inverse @ rhs, np.diag(inverse)
    for result, reference in zip(stx.results(queries, limits=LIMITS), expected, strict=True):
        assert int(result.status) == stx.Status.OK
        np.testing.assert_allclose(to_host_array(result.value), reference, rtol=1e-12)


def test_block_assembled_saddle_point_skew(backend):
    empty = backend.array(np.empty((0, 3, 3)))
    left = np.array([[[1e17, 0, 0], [0, 0, 3], [0, 2.2, 0]]])
    right = np.array([[[0.0, 0, 0], [0, 0, 2], [0, 2, 0]]])
    a = block_tridiagonal(backend.array(left), empty) - block_tridiagonal(
        backend.array(right), empty
    )
    query = stx.solve(a, backend.array(np.ones(3)))
    plan = stx.plan(query, limits=LIMITS)
    assert any(prop == stx.hermitian for _, prop in plan.verified)
    result = plan.results(query)
    assert int(result.status) == stx.Status.VIOLATED
    assert np.isnan(to_host_array(result.value)).all()


@pytest.mark.parametrize("noise", [0.01, 0.001])
def test_sparse_rescaled_posterior(backend, noise):
    prior = np.array([[1, 0.6, 0.36], [0.6, 1, 0.6], [0.36, 0.6, 1]])
    innovation = prior + noise * np.eye(3)
    gain = prior @ np.linalg.inv(innovation)
    scale = np.array([0.3, 0.7, 1.9])
    p, s, k = (_unpromised_sparse(backend, m) for m in (prior, innovation, gain))
    d = stx.diag(backend.array(scale))
    a = stx.assume(d @ (p - k @ s @ k.H) @ d, stx.positive_definite)
    result = stx.results(stx.logdet(a), limits=LIMITS)
    assert int(result.status) == stx.Status.OK
    matrix = np.diag(scale) @ (prior - gain @ innovation @ gain.T) @ np.diag(scale)
    np.testing.assert_allclose(
        to_host_array(result.value), np.linalg.slogdet(matrix)[1], rtol=1e-13
    )


@pytest.mark.parametrize("blocked", [False, True])
@pytest.mark.parametrize("skew", [0.0, 0.01])
def test_shifted_kkt_after_congruence(backend, blocked, skew):
    matrix = np.array([[2, 0, 0.6, 0.7], [0, 3, 1, 0.5], [0.6, 1, 0, 0], [0.7, 0.5, 0, 0]])
    matrix[3, 0] += skew
    transform = np.diag([0.7, 1, 1, 1])
    transform[3, 2] = -0.7 / 0.6
    shift = np.array([0.1, 0.1, 0, 0])
    if blocked:
        empty = backend.array(np.empty((0, 4, 4)))
        t = block_tridiagonal(backend.array(transform[None]), empty, upper=empty)
        k = block_tridiagonal(backend.array(matrix[None]), empty)
        r = block_tridiagonal(backend.array(np.diag(shift)[None]), empty)
    else:
        t = _unpromised_sparse(backend, transform)
        k = _sparse(backend, matrix, stx.hermitian)
        r = stx.diag(backend.array(shift))
    a = stx.assume(t @ k @ t.H + r, stx.hermitian)
    query = stx.logabsdet(a) if blocked else inertia(a)
    result = stx.results(query, limits=LIMITS)
    if skew:
        assert int(result.status) == stx.Status.VIOLATED
    else:
        assert int(result.status) == stx.Status.OK
        reference = transform @ matrix @ transform.T + np.diag(shift)
        expected = np.linalg.slogdet(reference)[1] if blocked else [2, 2, 0]
        np.testing.assert_allclose(to_host_array(result.value), expected, rtol=1e-13)
