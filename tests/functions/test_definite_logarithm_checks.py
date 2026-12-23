"""Promised matrices that are singular, indefinite or not Hermitian, in every structure.

The trace of a logarithm is a determinant, which is finite for most of these matrices. Each
case names the structure that hides the defect from one factorization or one product."""

import ctypes
import platform
from contextlib import contextmanager
from dataclasses import replace
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax import kernels
from structax.calculus.literal_sums import finite_weights
from structax.families.block_banded.operators import block_tridiagonal
from structax.families.hierarchical.operators import hodlr
from structax.families.kronecker.kron_block import trace_inverse_kron_multi
from structax.fields import exact_float, exact_fraction, literal_one
from structax.functions.matrix_functions.log_closures import trace_log

PD = stx.positive_definite
SUBNORMAL = 2.0**-1030
UNRESOLVED, VIOLATED = stx.Status.UNRESOLVED, stx.Status.VIOLATED
DTYPES = (np.float32, np.float64, np.complex64, np.complex128)
ROOM = stx.Limits(max_dense_entries=4096)


def definite(entries):
    return stx.dense(entries, PD)


def stored(entries):
    return stx.dense(entries)


def tridiagonal(entries):
    bands = tuple(jnp.diagonal(entries, k) for k in (-1, 0, 1))
    return stx.banded(bands, (-1, 0, 1), PD)


def sparse(entries):
    rows, cols = np.nonzero(np.abs(np.subtract.outer(*[np.arange(len(entries))] * 2)) <= 1)
    return stx.sparsity.static_sparse(entries[rows, cols], rows, cols, entries.shape, PD)


def with_identity(operator):
    return lambda entries: stx.kron(operator(entries), stx.identity(2))


def rotated(entries, dtype):
    """A diagonal unitary similarity keeps the bands, the spectrum and the moduli."""
    entries = np.asarray(entries, dtype)
    if entries.dtype.kind == "c":
        phases = np.exp(0.7j * np.arange(len(entries))).astype(dtype)
        entries = phases[:, None] * entries * phases.conj()
        np.fill_diagonal(entries, entries.diagonal().real)
    return entries


def refused(result, *statuses):
    assert int(np.max(result.status)) in map(int, statuses)
    assert np.isnan(np.asarray(result.value)).all()


def informative_parts(tree):
    """Entries that a structure does not store have zero derivatives."""
    leaves = map(np.asarray, jax.tree.leaves(tree))
    return [(np.isfinite(part) & (part != 0)).any() for part in leaves]


def trace_of_log(a):
    return stx.trace(stx.linalg.logm(a))


def assert_refused(operator, data, *statuses, function=trace_of_log, limits=ROOM):
    """No value, gradient or tangent is finite, with residual verification or without."""
    query = function(operator(data))
    # A determinant of a fixed sparse pattern has no derivative rule.
    differentiable = operator is not sparse
    for verify in (True, False):
        refused(stx.results(query, limits=limits, verify_residuals=verify), *statuses)

        if not differentiable:
            continue

        def value(x, verify=verify):
            query = function(operator(x))
            answer = stx.compute(query, limits=limits, errors="nan", verify_residuals=verify)
            return jnp.sum(answer).real

        assert not any(informative_parts(jax.grad(value)(data)))
        assert not any(informative_parts(jax.jvp(value, (data,), (data,))))


# Numerically singular matrices.


def graded(eps):
    """2 [[t², t], [t, 1]] is singular, and its first pivot is small as well."""
    t = 1 / 64
    return 2 * np.array([[t * t, t], [t, 1]])


def chain(shift):
    """det = 5 (5 x − 2) vanishes at x = 2/5, which is not a binary fraction."""
    return lambda eps: np.array([[5, 1, 0], [1, 0.4 + shift * eps, 1], [0, 1, 5]])


def growing(eps):
    """Every pivot is one and the smallest eigenvalue is about 4⁻³⁰."""
    root = np.eye(30) - 2 * np.eye(30, k=-1)
    return root @ root.T


def equal_pair(eps):
    return np.array([[1 + 4 * eps, 1], [1, 1 + 4 * eps]])


def first_column(entries):
    return stx.toeplitz(entries[:, 0], PD)


SINGULAR = {
    f"{matrix.__name__}-{name}": (matrix, operator)
    for matrix in (graded, growing)
    for name, operator in (
        ("dense", definite),
        ("banded", tridiagonal),
        ("sparse", sparse),
        ("product", with_identity(definite)),
        ("banded product", with_identity(tridiagonal)),
        ("inverse", lambda entries: stx.inv(definite(entries))),
    )
} | {
    "chain-dense": (chain(0), definite),
    "chain-banded": (chain(0), tridiagonal),
    "chain-sparse": (chain(0), sparse),
    "shifted chain-dense": (chain(4), definite),
    "shifted chain-banded": (chain(4), tridiagonal),
    "pair-toeplitz": (equal_pair, first_column),
    "pair-dense": (equal_pair, definite),
}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", SINGULAR)
def test_trace_log_refuses_singular_matrices_in_every_structure(name, dtype):
    matrix, operator = SINGULAR[name]
    data = rotated(matrix(np.finfo(dtype).eps), dtype)
    if matrix is not equal_pair:  # A symmetric pair has a closed-form spectrum.
        assert trace_log in stx.plan(trace_of_log(operator(data)), limits=ROOM).rules_used
    assert_refused(operator, data, UNRESOLVED, VIOLATED)


@pytest.mark.parametrize("dtype", DTYPES)
def test_trace_log_refuses_a_low_rank_matrix_with_a_negligible_diagonal(dtype):
    rng = np.random.default_rng(0)
    u = rng.normal(size=(6, 2)) + 1j * rng.normal(size=(6, 2)) * (np.dtype(dtype).kind == "c")
    u = u.astype(dtype) if np.dtype(dtype).kind == "c" else u.real.astype(dtype)
    shift = np.full(6, np.finfo(dtype).eps / 2, u.real.dtype)

    def operator(basis):
        return stx.assume(stx.diag(shift) + stored(basis) @ stored(basis).H, PD)

    assert_refused(operator, u, UNRESOLVED, VIOLATED)


def spread_null_vector(shift):
    """The vector of ones is an eigenvector of the smallest eigenvalue, and every diagonal
    entry of the inverse holds only one part in n of it."""

    def matrix(n, eps):
        signs = np.repeat([2.0, -2.0], n // 2)
        return np.eye(n) * (1 + shift * eps) - 1 / n + np.outer(signs, signs)

    return matrix


def second_difference(n, eps):
    """The path Laplacian, whose null vector is also constant."""
    main = np.full(n, 2.0)
    main[[0, -1]] = 1
    return np.diag(main) - np.eye(n, k=1) - np.eye(n, k=-1)


def update(entries):
    """I − u uᴴ for the normalized first column of a projection I − u uᴴ."""
    column = -entries[:, :1] + jnp.eye(len(entries), 1, dtype=entries.dtype)
    column = column / jnp.sqrt(column[0, 0].real)
    return stx.assume(stx.identity(len(entries)) - stored(column) @ stored(column).H, PD)


SPREAD = {
    "dense": (spread_null_vector(0), definite, 128),
    "shifted dense": (spread_null_vector(64), definite, 128),
    "dense product": (spread_null_vector(0), with_identity(definite), 32),
    "dense inverse": (spread_null_vector(0), lambda x: stx.inv(definite(x)), 32),
    "dense sum": (
        spread_null_vector(0),
        lambda x: stx.assume(stored(x - jnp.eye(len(x), dtype=x.dtype)) + stx.identity(len(x)), PD),
        64,
    ),
    "banded": (second_difference, tridiagonal, 128),
    "sparse": (second_difference, sparse, 32),
    "low-rank": (lambda n, eps: np.eye(n) - 1 / n, update, 128),
}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", SPREAD)
def test_trace_log_refuses_a_null_vector_spread_over_every_row(name, dtype):
    matrix, operator, n = SPREAD[name]
    data = rotated(matrix(n, np.finfo(dtype).eps), dtype)
    limits = stx.Limits(max_dense_entries=4 * n * n)
    assert_refused(operator, data, UNRESOLVED, VIOLATED, limits=limits)


def test_a_spread_null_vector_is_refused_under_jit():
    data = spread_null_vector(0)(128, 0)

    def value(x):
        return stx.compute(trace_of_log(definite(x)), errors="nan")

    assert np.isnan(jax.jit(value)(data))
    assert not np.isfinite(jax.jit(jax.grad(value))(data)).any()


# Axes of a Kronecker sum whose spectra cancel.

FLIP = np.eye(2)[::-1]


def opposite_axes(shift, *, first=1.0, promise=PD):
    """(M I + F) ⊕ (−M I) + s I has the eigenvalues s ± 1. The eigenvalues of the first axis
    keep nothing of the ones beside a large M."""

    def operator(data):
        large, small = data
        unit = jnp.eye(2, dtype=large.dtype)
        skewed = stx.dense(large * unit + first * small, stx.hermitian)
        level = stx.dense(-large * unit + (1 - first) * small, stx.hermitian)
        total = stx.kron_sum(skewed, level) + shift * stx.identity(4, dtype=large.dtype)
        return stx.assume(total, promise)

    return operator


def opposite_data(dtype, exponents):
    size = 2.0 ** exponents[0 if np.finfo(dtype).bits == 32 else 1]
    return jnp.asarray(size, dtype), jnp.asarray(rotated(FLIP, dtype))


TOTAL, PARTIAL = (27, 56), (24, 53)


def inverse_trace(a):
    return stx.trace(stx.inv(a))


def solution(a):
    return stx.solve(a, jnp.arange(4, dtype=a.dtype))


def inverse_diagonal(a):
    return stx.diagonal(stx.inv(a))


@pytest.mark.parametrize("shift", [1, 2], ids=["singular", "definite"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_trace_log_refuses_axes_whose_spectra_cancel(dtype, shift):
    """A finite answer would be 0 in place of −∞, or 4 log 2 in place of 2 log 3."""
    data = opposite_data(dtype, TOTAL)
    assert trace_log in stx.plan(trace_of_log(opposite_axes(shift)(data)), limits=ROOM).rules_used
    assert_refused(opposite_axes(shift), data, UNRESOLVED)


@pytest.mark.parametrize(
    "sizes, first", [(TOTAL, 0.0), (PARTIAL, 1.0)], ids=["all digits", "some digits"]
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "function",
    [
        inverse_trace,
        inverse_diagonal,
        stx.logdet,
        stx.eigvals,
        solution,
        lambda a: stx.diagonal(stx.linalg.logm(a)),
        lambda a: stx.apply(stx.linalg.logm(a), jnp.arange(4, dtype=a.dtype)),
        lambda a: stx.trace(stx.linalg.sqrtm(a)),
    ],
    ids=[
        "inverse trace",
        "inverse diagonal",
        "logdet",
        "eigenvalues",
        "solve",
        "log diagonal",
        "log action",
        "root",
    ],
)
def test_functions_of_a_cancelled_kronecker_sum_are_refused(function, dtype, sizes, first):
    """The same rounding error reaches every rule that reads the spectrum of one axis."""
    data = opposite_data(dtype, sizes)
    operator = opposite_axes(3, first=first)
    # With more room these form the sum, whose entries cancel exactly.
    limits = stx.Limits() if function in (stx.logdet, solution) else ROOM
    assert_refused(operator, data, UNRESOLVED, VIOLATED, function=function, limits=limits)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_cancelled_sum_is_refused_under_weaker_promises_and_in_products(dtype):
    data = opposite_data(dtype, TOTAL)
    hermitian = opposite_axes(3, promise=stx.hermitian)
    for function in (trace_of_log, inverse_trace, stx.logdet):
        assert_refused(hermitian, data, UNRESOLVED, VIOLATED, function=function)

    def one_promised_axis(data):
        """Only one axis has a known eigenbasis, which leaves a block for each eigenvalue."""
        large, small = data
        unit = jnp.eye(2, dtype=dtype)
        axes = stx.dense(large * unit + small, stx.hermitian), stored(-large * unit)
        return stx.assume(stx.kron_sum(*axes) + 3 * stx.identity(4, dtype=dtype), PD)

    assert_refused(
        one_promised_axis, data, UNRESOLVED, VIOLATED, function=stx.logdet, limits=stx.Limits()
    )
    for verify in (True, False):
        result = stx.results(stx.slogdet(one_promised_axis(data)), verify_residuals=verify)
        refused(result, UNRESOLVED, VIOLATED)

    def product(data):
        return stx.kron(opposite_axes(3)(data), definite(jnp.eye(2, dtype=dtype) * 2))

    assert_refused(product, data, UNRESOLVED)


@pytest.mark.parametrize("function", [trace_of_log, stx.logdet, inverse_trace, inverse_diagonal])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_diagonal_axes_that_cancel_are_refused(dtype, function):
    """3 + M − M is four in floating point."""
    size = opposite_data(dtype, PARTIAL)[0]

    def operator(x):
        axes = stx.diag(x), stx.diag(jnp.full(2, size))
        return stx.assume(stx.kron_sum(*axes) - size * stx.identity(4, dtype=dtype), PD)

    data = jnp.full(2, 3, dtype)
    assert_refused(operator, data, UNRESOLVED, VIOLATED, function=function)


def partly_opposite_axes(shift, *, axes=2, promised=True):
    """(M I + F) ⊕ diag(−M, M) + s I has the eigenvalues s ± 1 beside 2 M + s ± 1, so that
    its largest eigenvalue says nothing about the two that cancel."""

    def operator(data):
        large, small = data
        unit = jnp.eye(2, dtype=large.dtype)
        signs = large * jnp.diag(jnp.asarray([-1, 1], large.dtype))
        second = stx.dense(signs, stx.hermitian) if promised else stored(signs)
        zero = (stx.dense(0 * unit, stx.hermitian),) * (axes - 2)
        total = stx.kron_sum(stx.dense(large * unit + small, stx.hermitian), second, *zero)
        shifted = total + shift * stx.identity(2**axes, dtype=large.dtype)
        return stx.assume(shifted, stx.hermitian)

    return operator


INVERTING = {
    "inverse trace": inverse_trace,
    "inverse diagonal": inverse_diagonal,
    "logdet": stx.logdet,
    "solve": lambda a: stx.solve(a, jnp.arange(a.shape[0], dtype=a.dtype)),
}


@pytest.mark.parametrize("shift", [1, 0.5], ids=["singular", "indefinite"])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", INVERTING)
def test_one_resolved_eigenvalue_does_not_hide_a_cancelled_one(name, dtype, shift):
    """The eigenvalue s − 1 is read as s, which is finite for s = 1 and of the other sign for
    s = 1/2."""
    data = opposite_data(dtype, TOTAL)
    for limits in (stx.Limits(max_dense_entries=0), stx.Limits()):
        assert_refused(
            partly_opposite_axes(shift),
            data,
            UNRESOLVED,
            function=INVERTING[name],
            limits=limits,
        )


@pytest.mark.parametrize("shift", [1, 0.5], ids=["singular", "indefinite"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_the_sign_of_a_cancelled_eigenvalue_is_refused(dtype, shift):
    data = opposite_data(dtype, TOTAL)
    for options in ({}, {"axes": 3}, {"promised": False}):
        query = stx.slogdet(partly_opposite_axes(shift, **options)(data))
        for verify in (True, False):
            refused(stx.results(query, verify_residuals=verify), UNRESOLVED)


@pytest.mark.parametrize("name", INVERTING)
@pytest.mark.parametrize("options", [{"axes": 3}, {"promised": False}], ids=["three axes", "block"])
def test_cancelled_eigenvalues_are_refused_in_other_axis_forms(name, options):
    for dtype in (np.float32, np.float64):
        result = stx.results(
            INVERTING[name](partly_opposite_axes(1, **options)(opposite_data(dtype, TOTAL)))
        )
        refused(result, UNRESOLVED)


@pytest.mark.parametrize("name", INVERTING)
def test_a_cancelled_eigenvalue_has_no_derivative_in_the_shift(name):
    data = opposite_data(np.float32, TOTAL)

    def value(shift):
        query = INVERTING[name](partly_opposite_axes(shift)(data))
        return jnp.sum(stx.compute(query, errors="nan"))

    shift = jnp.asarray(1, jnp.float32)
    assert np.isnan(jax.jit(value)(shift))
    assert np.isnan(jax.jit(jax.grad(value))(shift))
    assert np.isnan(jax.jit(lambda x: jax.jvp(value, (x,), (x,)))(shift)).all()


@pytest.mark.parametrize("dtype", DTYPES)
def test_partly_opposite_axes_keep_resolved_spectra(dtype):
    """The same axes with M = 64 and s = 1/2 have a negative eigenvalue, which is kept."""
    data = jnp.asarray(64, dtype), jnp.asarray(rotated(FLIP, dtype))
    values = np.array([-0.5, 1.5, 127.5, 129.5])
    rtol = 5000 * np.finfo(dtype).eps
    for options in ({}, {"promised": False}):
        operator = partly_opposite_axes(0.5, **options)(data)
        for limits in (stx.Limits(), ROOM):
            trace = stx.results(inverse_trace(operator), limits=limits)
            sign = stx.results(stx.slogdet(operator), limits=limits)
            assert trace.ok and sign.ok
            np.testing.assert_allclose(trace.value, (1 / values).sum(), rtol=rtol)
            np.testing.assert_allclose(sign.value[0], -1, rtol=rtol)
            np.testing.assert_allclose(sign.value[1], np.log(np.abs(values)).sum(), rtol=rtol)


@pytest.mark.parametrize("promise", [stx.hermitian, PD])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("name", INVERTING)
def test_stored_diagonals_that_cancel_are_refused(name, dtype, promise):
    """3 + M − M is four in floating point for the first M and three for the second."""

    def operator(data):
        entries, size = data
        terms = stx.diag(entries) + stx.diag(jnp.full(2, size)) + stx.diag(jnp.full(2, -size))
        return stx.assume(terms, promise)

    entries = jnp.asarray([3, 5], dtype)
    data = entries, opposite_data(dtype, (25, 54))[0]
    assert_refused(operator, data, UNRESOLVED, function=INVERTING[name])
    assert stx.results(INVERTING[name](operator((entries, jnp.asarray(64, dtype))))).ok


# Healthy sums of indefinite or singular matrices.


def band(diagonal, offdiagonal):
    size = len(offdiagonal) + 1
    return np.diag(np.full(size, diagonal)) + np.diag(offdiagonal, 1) + np.diag(offdiagonal, -1)


@pytest.mark.parametrize("dtype", DTYPES)
def test_one_separated_axis_keeps_an_indefinite_sum_with_zero_diagonal(dtype):
    """The diagonals of the terms cancel and the eigenvalues ±(√65 ± 1) do not."""
    plus, minus = (rotated(band(main, np.array([4.0, 1, 4])), dtype) for main in (1.0, -1.0))
    unit = np.eye(3, dtype=dtype)
    total = stx.kron(definite(unit), stx.dense(plus, stx.hermitian)) + stx.kron(
        stx.dense(unit, stx.hermitian), stx.dense(minus, stx.hermitian)
    )
    operator = stx.assume(total, stx.hermitian)
    query = stx.solve(operator, np.ones(12, dtype))
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=64))
    assert "separate_one_axis" in {rule.name for rule in plan.rules_used}
    expected = np.linalg.solve(np.kron(unit, plus + minus), np.ones(12, dtype))
    for verify in (True, False):
        limits = stx.Limits(max_dense_entries=64)
        result = stx.results(query, limits=limits, verify_residuals=verify)
        assert result.ok
        np.testing.assert_allclose(result.value, expected, atol=100 * np.finfo(dtype).eps)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("room", [16, 4096])
def test_an_indefinite_sum_with_zero_diagonal_keeps_its_inverse(dtype, room):
    """I ⊕ tridiag(4, −1, 4) is I ⊗ tridiag(4, 0, 4), whose inverse has a zero diagonal."""
    bands = tuple(np.full(size, entry, dtype) for size, entry in ((5, 4), (6, -1), (5, 4)))
    axis = stx.banded(bands, (-1, 0, 1), stx.hermitian)
    first = stx.dense(np.eye(4, dtype=dtype), stx.hermitian)
    total = stx.kron(first, stx.identity(6, dtype=dtype)) + stx.kron(
        stx.identity(4, dtype=dtype), axis
    )
    operator = stx.assume(total, stx.hermitian)
    for function in (inverse_trace, inverse_diagonal):
        result = stx.results(function(operator), limits=stx.Limits(max_dense_entries=room))
        assert result.ok
        np.testing.assert_allclose(result.value, 0, atol=200 * np.finfo(dtype).eps)


def opposite_band(shift, dtype, size, *, axis=6):
    """diag(−M, M) ⊕ tridiag(1, M, 1) + s I, whose second axis is not decomposed here."""
    bands = tuple(np.full(axis - abs(k), size if k == 0 else 1, dtype) for k in (-1, 0, 1))
    total = stx.kron_sum(
        stx.dense(np.diag([-size, size]).astype(dtype), stx.hermitian),
        stx.banded(bands, (-1, 0, 1), stx.hermitian),
    )
    return stx.assume(total + shift * stx.identity(2 * axis, dtype=dtype), stx.hermitian)


@pytest.mark.parametrize("name", ["inverse trace", "inverse diagonal", "solve"])
@pytest.mark.parametrize("room", [0, 16, None])
def test_cancelled_rows_are_refused_without_the_spectrum_of_an_axis(name, room):
    """The shift is lost beside M, and the block tridiag(1, 0, 1) is invertible."""
    limits = stx.Limits() if room is None else stx.Limits(max_dense_entries=room)
    for dtype, exponent in ((np.float32, 27), (np.float64, 56)):
        query = INVERTING[name](opposite_band(1.75, dtype, 2.0**exponent))
        for verify in (True, False):
            refused(stx.results(query, limits=limits, verify_residuals=verify), UNRESOLVED)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_large_indefinite_sums_with_a_banded_axis_stay_resolved(dtype):
    main = 2 * np.eye(300) - np.eye(300, k=1) - np.eye(300, k=-1)
    bands = tuple(np.diagonal(main, k).astype(dtype) for k in (-1, 0, 1))
    other = np.linspace(-9, 9, 8)
    total = stx.kron_sum(
        stx.dense(np.diag(other).astype(dtype), stx.hermitian),
        stx.banded(bands, (-1, 0, 1), stx.hermitian),
    )
    operator = stx.assume(total + 0.125 * stx.identity(2400, dtype=dtype), stx.hermitian)
    expected = (1 / (np.add.outer(other, np.linalg.eigvalsh(main)) + 0.125)).sum()
    for function in (inverse_trace, lambda a: stx.diagonal(stx.inv(a))):
        result = stx.results(function(operator))
        assert result.ok
        rtol = 1e-2 if dtype is np.float32 else 1e-9
        np.testing.assert_allclose(np.sum(result.value), expected, rtol=rtol)


def test_an_indefinite_sum_with_a_banded_axis_is_differentiated_under_jit():
    """The vectors that stand for an unknown spectrum are constants of the program."""
    bands = (np.full(5, 4.0), np.full(6, -1.0), np.full(5, 4.0))

    def value(bands):
        axis = stx.banded(bands, (-1, 0, 1), stx.hermitian)
        total = stx.kron_sum(stx.dense(np.eye(4), stx.hermitian), axis)
        operator = stx.assume(total, stx.hermitian)
        return jnp.sum(stx.compute(stx.solve(operator, jnp.arange(24.0))))

    def dense_value(bands):
        lower, main, upper = bands
        axis = jnp.diag(lower, -1) + jnp.diag(main) + jnp.diag(upper, 1)
        return jnp.sum(jnp.linalg.solve(jnp.kron(jnp.eye(4), axis + jnp.eye(6)), jnp.arange(24.0)))

    bands = tuple(map(jnp.asarray, bands))
    # Only the part of the derivative on Hermitian bands is defined.
    tangent = (jnp.ones(5), jnp.arange(6.0), jnp.ones(5))
    found = jax.jit(lambda t: jax.jvp(value, (bands,), (t,)))(tangent)
    np.testing.assert_allclose(found, jax.jvp(dense_value, (bands,), (tangent,)), rtol=1e-10)


def test_the_least_precise_axis_decides_what_cancels():
    """The shift is kept in double precision and the axes are decomposed in single."""
    data = opposite_data(np.float32, TOTAL)
    operator = partly_opposite_axes(np.float64(0.5))(data)
    assert operator.dtype == np.float64
    for function in INVERTING.values():
        refused(stx.results(function(operator)), UNRESOLVED)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_root_keeps_exact_zeros_of_a_sum(dtype):
    """1 − 1 is exact, so the zero eigenvalue of a semidefinite sum is known."""
    entries = stx.diag(np.array([1, 2], dtype))
    unit = stx.identity(2, dtype=dtype)
    sums = {
        "shift": (entries - unit, [0, 1]),
        "axes": (stx.kron_sum(entries, stx.diag(np.array([-1, -1], dtype))), [0, 0, 1, 1]),
    }
    for total, expected in sums.values():
        root = stx.linalg.sqrtm(stx.assume(total, stx.positive_semidefinite))
        for query in (stx.diagonal(root), root @ np.ones(len(expected), dtype)):
            result = stx.results(query)
            assert result.ok
            np.testing.assert_array_equal(result.value, expected)


@pytest.mark.parametrize("promise", [stx.hermitian, stx.positive_semidefinite])
def test_a_root_refuses_a_zero_that_replaces_lost_digits(promise):
    """(1 + M) − M is zero in floating point, and its root would lose an eigenvalue of one."""
    for dtype, exponent in ((np.float32, 27), (np.float64, 56)):
        size = np.full(2, 2.0**exponent, dtype)
        for total in (
            stx.diag(np.ones(2, dtype)) + stx.diag(size) + stx.diag(-size),
            stx.kron_sum(stx.diag(np.ones(2, dtype)), stx.diag(size))
            - 2.0**exponent * stx.identity(4, dtype=dtype),
        ):
            result = stx.results(stx.diagonal(stx.linalg.sqrtm(stx.assume(total, promise))))
            refused(result, UNRESOLVED)


def repeated(value):
    return stx.diag(jnp.stack([value, value]))


def lost_digits(size, part):
    """M + (M + p) − 2 M, where the sum of the first two terms is rounded."""
    return repeated(size) + repeated(size + part) - repeated(2 * size)


def lost_square(size, part):
    """(k + p) diag(k) − k², where the product is rounded for an odd k."""
    return (size + part) * repeated(size) - repeated(size * size)


def lost_tensor_square(size, part):
    square = stx.kron(repeated(size), repeated(size + part))
    return square - size * size * stx.identity(4, dtype=size.dtype)


@pytest.mark.parametrize("dtype, digits", [(np.float32, 24), (np.float64, 53)])
@pytest.mark.parametrize(
    "operator, part",
    [(lost_digits, 16), (lost_digits, 48), (lost_square, 0), (lost_tensor_square, 0)],
    ids=["zero for 16", "64 for 48", "product", "tensor product"],
)
def test_a_root_refuses_digits_lost_beside_large_terms(operator, part, dtype, digits):
    """Every term is large here, so an error far below each of them says nothing."""
    size = 2.0 ** (digits + 3) if operator is lost_digits else 2.0 ** ((digits + 1) // 2) + 1

    def query(size):
        total = stx.assume(operator(size, dtype(part)), stx.positive_semidefinite)
        return stx.diagonal(stx.linalg.sqrtm(total))

    size = jnp.asarray(size, dtype)
    refused(stx.results(query(size)), UNRESOLVED)
    assert np.isnan(jax.jit(lambda size: stx.compute(query(size), errors="nan"))(size)).all()


def decompositions(query):
    """The eigendecompositions in the plan of a query, and its result."""
    with stx.use_backend("numpy"):
        plan = stx.plan(query)
        return sum(i.op == "eigh" for i in plan._program.body), plan.results(query)


@pytest.mark.parametrize("name", ["root", "log", "solve"])
def test_the_size_of_a_formed_term_takes_no_eigendecomposition(name):
    """The entries of inv(A) bound its size. Only the sum needs its spectrum."""
    size = 24
    lag = np.abs(np.subtract.outer(np.arange(size), np.arange(size)))
    first, second = 0.5**lag, np.eye(size) + 0.25**lag
    ones = np.ones(size)
    if name == "solve":
        basis = np.random.default_rng(3).normal(size=(size, 2)) / size
        middle = np.diag([1.0, -0.2])
        unit = stx.diag(ones, PD)
        total = unit + stored(basis) @ stx.dense(middle, stx.hermitian) @ stored(basis).H
        query = stx.solve(total, ones)
        expected = np.linalg.solve(np.eye(size) + basis @ middle @ basis.T, ones)
        # One of the middle, and one of the small matrix whose signs it decides.
        most = 2
    else:
        total = stx.assume(stx.inv(definite(first)) + definite(second), PD)
        values, vectors = np.linalg.eigh(np.linalg.inv(first) + second)
        function, power = (
            (stx.linalg.sqrtm, np.sqrt) if name == "root" else (stx.linalg.logm, np.log)
        )
        query = stx.apply(function(total), ones)
        expected = vectors @ (power(values) * (vectors.T @ ones))
        most = 1
    count, result = decompositions(query)
    assert result.ok
    assert count == most
    np.testing.assert_allclose(result.value, expected, rtol=1e-10)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("function", [stx.linalg.sqrtm, stx.linalg.logm])
def test_digits_lost_beside_a_formed_term_are_refused(function, dtype):
    """inv(A) − inv(A) + s I keeps the digits of s only when s is not tiny beside inv(A)."""
    entries = rotated(0.5 ** np.abs(np.subtract.outer(np.arange(12), np.arange(12))), dtype)
    inverse = np.linalg.inv(entries.astype(np.result_type(dtype, np.float64)))
    eps = np.finfo(dtype).eps
    for shift, kept in ((eps, False), (1.0, True)):
        rest = (shift * np.eye(12) - inverse).astype(dtype)
        rest = stx.dense((rest + rest.conj().T) / 2, stx.hermitian)
        total = stx.assume(stx.inv(definite(entries)) + rest, PD)
        result = stx.results(stx.diagonal(function(total)))
        if kept:
            assert result.ok
            np.testing.assert_allclose(
                result.value, 1.0 if function is stx.linalg.sqrtm else 0.0, atol=2000 * eps
            )
        else:
            refused(result, UNRESOLVED, VIOLATED)


@pytest.mark.parametrize("weight", [4097, 134217729])
def test_a_root_refuses_a_rounded_literal_weight(weight):
    dtype = np.float32 if weight == 4097 else np.float64

    def root(size, square):
        total = weight * repeated(size) - repeated(square)
        query = stx.diagonal(stx.linalg.sqrtm(stx.assume(total, stx.positive_semidefinite)))
        return stx.results(query)

    data = jnp.asarray(weight, dtype), jnp.asarray(float(weight) ** 2, dtype)
    refused(root(*data), UNRESOLVED)
    refused(jax.jit(root)(*data), UNRESOLVED)


def root_diagonal(total):
    return stx.diagonal(stx.linalg.sqrtm(stx.assume(total, stx.positive_semidefinite)))


def assert_root_refused(operator, *data):
    """With and without compilation, where the latter may flush small numbers to zero."""

    def root(*data):
        return stx.results(root_diagonal(operator(*data)), limits=ROOM)

    refused(root(*data), UNRESOLVED)
    refused(jax.jit(root)(*data), UNRESOLVED)
    refused(root(*(np.asarray(part)[()] for part in data)), UNRESOLVED)


PRODUCTS = {
    "weight": lambda x, y, z: x * repeated(y) - repeated(z),
    "product": lambda x, y, z: repeated(x) @ repeated(y) - repeated(z),
    "tensor product": lambda x, y, z: (
        stx.kron(repeated(x), repeated(y)) - stx.kron(stx.identity(2, dtype=z.dtype), repeated(z))
    ),
}


@pytest.mark.parametrize("dtype, exponent", [(np.float32, -100), (np.float64, -600)])
@pytest.mark.parametrize("name", PRODUCTS)
def test_a_root_refuses_products_that_underflow(name, dtype, exponent):
    """The square of x is zero in floating point, and its root is x."""
    small = jnp.asarray(2.0**exponent, dtype)
    assert_root_refused(PRODUCTS[name], small, small, jnp.zeros((), dtype))


@pytest.mark.parametrize("scale", [1, 16, 2**10])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("name", PRODUCTS)
def test_a_root_refuses_rounding_errors_that_underflow(name, dtype, scale):
    """(1 + ε)² t − (1 + 2 ε) t = ε² t is lost, and so is a bound ε t on the error."""
    limits = np.finfo(dtype)
    unit, t = dtype(1), dtype(scale * limits.tiny)
    data = unit + limits.eps, (unit + limits.eps) * t, (unit + 2 * limits.eps) * t
    assert_root_refused(PRODUCTS[name], *map(jnp.asarray, data))


@pytest.mark.parametrize("scale", [2, 16, 2**10])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_root_refuses_sums_whose_last_digits_underflow(dtype, scale):
    limits = np.finfo(dtype)
    t = dtype(scale * limits.tiny)
    above = t * (dtype(1) + limits.eps)
    data = tuple(map(jnp.asarray, (t, above, 2 * t)))
    assert_root_refused(lambda x, y, z: repeated(x) + repeated(y) - repeated(z), *data)
    root = stx.results(root_diagonal(repeated(data[1]) - repeated(data[1])))
    assert root.ok
    np.testing.assert_array_equal(root.value, 0)


@pytest.mark.parametrize("name", PRODUCTS)
def test_a_root_refuses_products_rounded_before_promotion(name):
    """4097² is odd and needs 25 digits, and the last term has double precision."""
    data = jnp.float32(4097), jnp.float32(4097), jnp.float64(4097**2 - 1)
    assert_root_refused(PRODUCTS[name], *data)
    assert_root_refused(lambda y, z: 4097 * repeated(y) - repeated(z), *data[1:])


@pytest.mark.parametrize("part", [3, 12])
def test_sums_rounded_before_promotion_are_refused(part):
    """M + p has too many digits for single precision, and M is subtracted in double."""
    size = 2.0**27
    data = jnp.float32(size), jnp.float32(part), jnp.float64(size)

    def total(x, y, z):
        return repeated(x) + repeated(y) - repeated(z)

    assert_root_refused(total, *data)
    for function in (trace_of_log, stx.logdet, inverse_trace):
        result = stx.results(function(stx.assume(total(*data), PD)), limits=ROOM)
        refused(result, UNRESOLVED, VIOLATED)


@pytest.mark.parametrize("promised", [True, False])
def test_single_precision_axes_of_a_definite_double_sum_are_refused(promised):
    large, flip = opposite_data(np.float32, TOTAL)
    unit = jnp.eye(2, dtype=np.float32)
    level = -large * unit
    axes = (
        stx.dense(large * unit + flip, stx.hermitian),
        stx.dense(level, stx.hermitian) if promised else stored(level),
    )
    total = stx.kron_sum(*axes) + np.float64(3) * stx.identity(4, dtype=np.float64)
    assert total.dtype == np.float64
    for function in (inverse_trace, inverse_diagonal, stx.logdet, stx.slogdet):
        refused(stx.results(function(stx.assume(total, PD))), UNRESOLVED)
    if not promised:
        refused(stx.results(stx.slogdet(stx.assume(total, stx.hermitian))), UNRESOLVED)


@pytest.mark.parametrize("name", PRODUCTS)
@pytest.mark.parametrize("dtype, factor", [(np.int32, 2**16), (np.int64, 2**32)])
@pytest.mark.parametrize("more", [0, 1], ids=["wraps to zero", "wraps to a positive number"])
def test_a_root_refuses_integer_products_that_wrap_around(name, dtype, factor, more):
    """The square of 2¹⁶ is zero in 32 bits, and the sum is then taken in double precision."""
    size = jnp.asarray(factor + more, dtype)
    assert_root_refused(PRODUCTS[name], size, size, jnp.float64(0))


@pytest.mark.parametrize("dtype, part", [(np.int32, 2**30), (np.int64, 2**62)])
def test_a_root_refuses_integer_sums_that_wrap_around(dtype, part):
    """The exact sum is 4 part, and the first two terms give −2 part."""
    data = jnp.asarray(part, dtype), jnp.asarray(part, dtype), jnp.float64(-2.0 * part)
    assert_root_refused(lambda x, y, z: repeated(x) + repeated(y) - repeated(z), *data)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_a_root_keeps_integer_sums_in_range(dtype):
    large = np.iinfo(dtype).max // 2
    for first, second, expected in (([4, 9], [4, 0], [0, 3]), ([large, 5], [large, 1], [0, 2])):
        total = stx.diag(jnp.asarray(first, dtype)) - stx.diag(jnp.asarray(second, dtype))
        for evaluate in (stx.results, jax.jit(stx.results)):
            result = evaluate(root_diagonal(total))
            assert result.ok
            np.testing.assert_array_equal(result.value, expected)


@pytest.mark.parametrize("dtype, bits", [(np.float32, np.uint32), (np.float64, np.uint64)])
def test_a_root_refuses_a_stored_subnormal_number(dtype, bits):
    """XLA reads the smallest number as zero, but its root is a normal number."""
    smallest = jnp.asarray(np.ones((), bits).view(dtype))
    zero, unit = jnp.zeros((), dtype), jnp.ones((), dtype)
    assert_root_refused(lambda v, z: repeated(v) - repeated(z), smallest, zero)
    for operator in PRODUCTS.values():
        assert_root_refused(operator, smallest, unit, zero)
    for evaluate in (stx.results, jax.jit(stx.results)):
        result = evaluate(root_diagonal(repeated(zero) - repeated(-zero)))
        assert result.ok
        np.testing.assert_array_equal(result.value, 0)


class FloatingEnvironment(ctypes.Structure):
    """The layout of `fenv_t` in glibc on x86-64, which ends with the SSE control word."""

    _fields_ = [("x87", ctypes.c_uint32 * 7), ("mxcsr", ctypes.c_uint32)]


@contextmanager
def flushed_subnormals():
    """Read and write subnormal numbers as zero on this thread, as JAX does by itself."""
    if platform.machine() != "x86_64" or platform.libc_ver()[0] != "glibc":
        pytest.skip("needs the floating-point environment of glibc on x86-64")
    libm = ctypes.CDLL("libm.so.6")
    usual = FloatingEnvironment()
    assert libm.fegetenv(ctypes.byref(usual)) == 0
    flushing = FloatingEnvironment.from_buffer_copy(usual)
    flushing.mxcsr |= 0x8040
    try:
        assert libm.fesetenv(ctypes.byref(flushing)) == 0
        assert SUBNORMAL == 0
        yield
    finally:
        assert libm.fesetenv(ctypes.byref(usual)) == 0
        assert SUBNORMAL != 0


@contextmanager
def flushed(backend):
    """A backend that reads subnormal numbers as zero, with PyTorch at its usual default
    precision."""
    torch = pytest.importorskip("torch") if backend == "torch" else None
    default = torch and torch.get_default_dtype()
    try:
        if torch:
            torch.set_default_dtype(torch.float32)
        with stx.use_backend(backend), flushed_subnormals():
            yield
    finally:
        if torch:
            torch.set_default_dtype(default)


def flushed_root(route, operator, *data, promised=True, flush=True):
    """The root of a sum on one route, with data made before subnormal numbers are flushed.
    Without `flush`, only XLA flushes them."""

    def root(*data):
        total = operator(*data)
        return stx.results(
            root_diagonal(total) if promised else stx.diagonal(stx.linalg.sqrtm(total)), limits=ROOM
        )

    backend = route.split()[0]
    if backend == "torch":
        data = [pytest.importorskip("torch").as_tensor(part) for part in data]
    elif backend == "jax":
        data = [jnp.asarray(part) for part in data]
    with flushed(backend) if flush else stx.use_backend(backend):
        result = (jax.jit(root) if route == "jax jit" else root)(*data)
    return replace(result, value=np.asarray(result.value), status=np.asarray(result.status))


ROUTES = ("numpy", "jax", "jax jit", "torch")


def smallest(dtype, unit=1):
    """The smallest subnormal number, as the real or the imaginary part of two entries."""
    real = np.finfo(dtype).dtype
    parts = np.zeros((2, 2 if np.iscomplexobj(dtype(0)) else 1), real)
    parts[:, 0 if unit == 1 else 1] = np.ones(2, f"u{real.itemsize}").view(real)
    return parts.view(dtype)[:, 0]


@pytest.mark.parametrize("name", ["stored", "lost digits"])
def test_a_root_refuses_small_doubles_beside_a_single_default_precision(name):
    """The smallest normal double is zero in single precision."""
    zero, tiny = np.zeros(2), np.full(2, np.finfo(np.float64).tiny)
    total, data = {
        "stored": (lambda x, z: stx.diag(x) - stx.diag(z), (smallest(np.float64), zero)),
        "lost digits": (
            lambda x, y, z: stx.diag(x) - stx.diag(y) - stx.diag(z),
            (1.5 * tiny, tiny, zero),
        ),
    }[name]
    refused(flushed_root("torch", total, *data), UNRESOLVED)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("name", ["product", "conjugates", "weight"])
def test_a_root_refuses_a_subnormal_imaginary_part(name, dtype, route):
    """The product of i v and −i is v."""
    total = {
        "product": lambda x, y, z: stx.diag(x) @ stx.diag(y) - stx.diag(z),
        "conjugates": lambda x, y, z: stx.diag(x.conj()) @ stx.diag(y.conj()) - stx.diag(z),
        "weight": lambda x, y, z: x[0] * stx.diag(y) - stx.diag(z),
    }[name]
    data = smallest(dtype, 1j), np.full(2, -1j, dtype), np.zeros(2, dtype)
    refused(flushed_root(route, total, *data), UNRESOLVED)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("kind", ["real", "imaginary"])
@pytest.mark.parametrize("name", ["weight", "negated", "product", "repeated", "cancelled"])
def test_a_root_refuses_a_subnormal_literal(name, kind, route):
    """Python reads the literal 2⁻¹⁰³⁰ as zero as well, but the root is at least 2⁻¹⁵."""
    total = {
        "weight": lambda w, x, y, z: w * y - z,
        "negated": lambda w, x, y, z: z - w * -y,
        "product": lambda w, x, y, z: (w * x) @ y - z,
        "repeated": lambda w, x, y, z: w * y + w * y - z,
        "cancelled": lambda w, x, y, z: 1.0 * y + w * y - 1.0 * y - z,
    }[name]
    narrow, wide = (np.float32, np.float64) if kind == "real" else (np.complex64, np.complex128)
    unit, weight = (1, SUBNORMAL) if kind == "real" else (-1j, complex(0, SUBNORMAL))
    large = np.full(2, 2.0**1000, wide)
    data = np.full(2, unit, narrow), large if name == "product" else unit * large, np.zeros(2, wide)
    result = flushed_root(route, lambda *parts: total(weight, *map(stx.diag, parts)), *data)
    refused(result, UNRESOLVED)


def scaled_root(route, operator, dtype=np.float64, unit=1):
    """The root of an expression in a large Y, a unit X and a zero Z, which are diagonal, and
    a large dense K."""
    parts = np.full(2, unit * 2.0**1000, dtype), np.ones(2, dtype), np.zeros(2, dtype)
    entries = np.array([[2, 1], [1, 2]], dtype) * 2.0**1000

    def total(y, x, z, entries):
        return operator(stx.diag(y), stx.diag(x), stx.diag(z), dense(entries))

    return flushed_root(route, total, *parts, entries)


def dense(entries):
    return stx.dense(entries, stx.positive_semidefinite)


SMALL = 2.0**-515
LOST = {
    "twice a literal": lambda y, x, z, k: 2.0 * (SUBNORMAL * y) - z,
    "a literal of twice": lambda y, x, z, k: SUBNORMAL * (2 * y) - z,
    "minus one": lambda y, x, z, k: z - (-1.0) * (SUBNORMAL * y),
    "complex minus one": lambda y, x, z, k: (-1.0 + 0j) * (SUBNORMAL * -y) - z,
    "rounded product": lambda y, x, z, k: 3.0 * ((2.0**53 - 1) * x) - (3 * 2.0**53 - 4) * x,
    "one term left": lambda y, x, z, k: 1.0 * y + SUBNORMAL * y - 1.0 * y,
    "weight": lambda y, x, z, k: SUBNORMAL * y,
    "left factor": lambda y, x, z, k: stx.kron(SUBNORMAL * y, x),
    "right factor": lambda y, x, z, k: stx.kron(x, SUBNORMAL * y),
    "product": lambda y, x, z, k: (SUBNORMAL * x) @ y,
    "small factors": lambda y, x, z, k: (SMALL * x) @ (SMALL * x),
    "block": lambda y, x, z, k: stx.block_diag(SUBNORMAL * y, SUBNORMAL * y),
    "dense": lambda y, x, z, k: SUBNORMAL * k,
    "dense factor": lambda y, x, z, k: stx.kron(SUBNORMAL * k, x),
    "dense factors": lambda y, x, z, k: stx.kron(SMALL * (SMALL * x), SMALL * k),
}
KEPT = {
    "large weight": (lambda y, x, z, k: 2.0**30 * (SUBNORMAL * y) - z, 1),
    "largest weight": (lambda y, x, z, k: 2.0**1000 * (SUBNORMAL * x) - z, 2.0**-15),
    "normal weights": (lambda y, x, z, k: SMALL * (SMALL * y) - z, 2.0**-15),
    "normal weights alone": (lambda y, x, z, k: SMALL * (SMALL * y), 2.0**-15),
}


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("name", LOST)
def test_a_root_refuses_a_lost_product_of_scales(name, route):
    """None of these is zero, with or without a sum around the product."""
    refused(scaled_root(route, LOST[name]), UNRESOLVED)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("name", KEPT)
def test_a_root_keeps_a_product_of_scales_that_python_flushes(name, route):
    """The product underflows between the literals, but not with the entries."""
    operator, root = KEPT[name]
    result = scaled_root(route, operator)
    assert result.ok
    np.testing.assert_array_equal(result.value, root)


@pytest.mark.parametrize("route", ROUTES)
def test_a_root_refuses_a_subnormal_imaginary_weight(route):
    """The weight 1 + 2⁻¹⁰³⁰ i is not one, so it does not cancel."""
    imaginary = complex(0, SUBNORMAL)
    for operator in (
        lambda y, x, z, k: imaginary * y,
        lambda y, x, z, k: complex(1, SUBNORMAL) * y - y - z,
    ):
        refused(scaled_root(route, operator, np.complex128, -1j), UNRESOLVED)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("structure", [stx.diag, dense])
def test_a_root_refuses_stored_subnormal_numbers_without_a_sum(structure, route):
    shape = (2,) if structure is stx.diag else (2, 2)
    refused(flushed_root(route, structure, np.full(shape, SUBNORMAL)), UNRESOLVED)


SEMIDEFINITE = stx.positive_semidefinite
LARGE, HIDDEN = np.full(2, 2.0**1000), np.full(2, SUBNORMAL)
BESIDE = np.array([SUBNORMAL, 1.0])
UNIT, ORDER = np.eye(2), np.arange(2)


def invertible(entries):
    return stx.inv(definite(entries))


def placed(values, order):
    return stx.sparse(values, order, order, (2, 2), SEMIDEFINITE)


def halves(k):
    return stx.block_diag(SMALL * dense(k), dense(k))


COMPOSED = {
    "product": (lambda k, y: (SUBNORMAL * dense(k)) @ stx.diag(y), UNIT, LARGE),
    "normal factors": (lambda k: (SMALL * dense(k)) @ (SMALL * dense(k)), UNIT),
    "first two factors": (
        lambda k, y: (SMALL * dense(k)) @ (SMALL * dense(k)) @ stx.diag(y),
        UNIT,
        LARGE,
    ),
    "one block": (lambda k, y: stx.block_diag(SUBNORMAL * stx.diag(y), dense(k)), UNIT, LARGE),
    "blocks": (lambda k: stx.block_diag(SUBNORMAL * dense(k), SUBNORMAL * dense(k)), UNIT),
    "product of blocks": (lambda k: halves(k) @ halves(k), UNIT),
    "inverse": (lambda k: SUBNORMAL * invertible(k), UNIT * 2.0**-1000),
    "small inverse": (lambda k: 2.0**-600 * invertible(k), UNIT * 2.0**600),
    "root": (lambda k: SUBNORMAL * stx.linalg.sqrtm(definite(k)), UNIT * 2.0**1000),
    "dense beside one": (dense, np.diag(BESIDE)),
    "factor beside one": (lambda d, k: stx.kron(stx.diag(d), dense(k)), BESIDE, UNIT),
    "banded": (lambda d: stx.banded(d[None], [0], SEMIDEFINITE), HIDDEN),
    "banded beside one": (lambda d: stx.banded(d[None], [0], SEMIDEFINITE), BESIDE),
    "toeplitz": (lambda c: stx.toeplitz(c, SEMIDEFINITE), np.array([SUBNORMAL, 0.0])),
    "circulant": (lambda c: stx.circulant(c, SEMIDEFINITE), np.array([SUBNORMAL, 0.0])),
    "sparse": (placed, HIDDEN, ORDER),
    "sparse beside one": (placed, BESIDE, ORDER),
}
UNPROMISED = {
    "weight": (lambda a: SUBNORMAL * stx.dense(a), np.diag(LARGE)),
    "stored": (stx.dense, np.diag(HIDDEN)),
    "banded": (lambda d: SUBNORMAL * stx.banded(d[None], [0]), LARGE),
    "triangular weight": (lambda a: SUBNORMAL * stx.dense(a), np.triu(np.outer(LARGE, [1, 1]))),
    "small beside large": (
        lambda a: SUBNORMAL * stx.dense(a),
        np.array([[1.0, 2.0**1000], [0.0, 2.0**1000]]),
    ),
    "triangular": (stx.dense, np.array([[SUBNORMAL, 1.0], [0.0, 1.0]])),
    "inverse": (
        lambda a: SUBNORMAL * stx.inv(stx.dense(a)),
        np.array([[2.0, 0.0], [1.0, 2.0]]) * 2.0**-1000,
    ),
}


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("name", COMPOSED)
def test_a_root_refuses_hidden_numbers_in_every_structure(name, route):
    """The smallest eigenvalue of each matrix is positive, but is read or formed as zero."""
    operator, *data = COMPOSED[name]
    refused(flushed_root(route, operator, *data), UNRESOLVED)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("name", UNPROMISED)
def test_a_root_without_a_promise_refuses_hidden_numbers(name, route):
    operator, *data = UNPROMISED[name]
    refused(flushed_root(route, operator, *data, promised=False), UNRESOLVED)


@pytest.mark.parametrize("route", ROUTES)
def test_a_root_without_a_promise_keeps_normal_numbers_and_exact_zeros(route):
    upper = np.array([[4.0, 1.0], [0.0, 9.0]])
    for operator, data, root in (
        (stx.dense, upper, [2, 3]),
        (stx.dense, 0 * upper, 0),
        (lambda a: 4 * stx.dense(a), upper, [4, 6]),
        (lambda a: stx.dense(a) + 7 * stx.identity(2), upper, [11**0.5, 4]),
        (lambda d: 4 * stx.banded(d[None], [0]), np.array([4.0, 9.0]), [4, 6]),
        (lambda a: 4 * stx.inv(stx.dense(a)), upper, [1, 2 / 3]),
        (lambda a: 3 * stx.dense(a), np.array([[3, 1], [0, 12]]), [3, 6]),
    ):
        result = flushed_root(route, operator, data, promised=False)
        assert result.ok
        np.testing.assert_allclose(result.value, root, rtol=1e-6, atol=0)


@pytest.mark.parametrize("route", ROUTES)
def test_a_root_keeps_exact_zeros_in_every_structure(route):
    beside, unit = np.array([0.0, 4.0]), np.eye(2)
    for operator, data, root in (
        (dense, [np.diag(beside)], [0, 2]),
        (dense, [-0.0 * unit], 0),
        (lambda d: stx.banded(d[None], [0], SEMIDEFINITE), [beside], [0, 2]),
        (placed, [beside, np.arange(2)], [0, 2]),
        (lambda c: stx.toeplitz(c, SEMIDEFINITE), [0 * beside], 0),
        (lambda c: stx.circulant(c, SEMIDEFINITE), [0 * beside], 0),
        (lambda d, k: stx.kron(stx.diag(d), dense(k)), [beside, unit], [0, 0, 2, 2]),
        (lambda d, k: dense(k) @ stx.diag(d), [beside, unit], [0, 2]),
        (lambda d, k: stx.block_diag(stx.diag(d), dense(0 * k)), [beside, unit], [0, 2, 0, 0]),
        (lambda f: stx.dense(f) @ stx.dense(f).H, [np.array([[0.0, 2.0], [0, 0]])], [2, 0]),
        (lambda k: 4 * invertible(k), [4 * unit], 1),
        (lambda k: dense(k) @ dense(k), [np.diag([2, 3])], [2, 3]),
    ):
        result = flushed_root(route, operator, *data)
        assert result.ok
        np.testing.assert_allclose(result.value, root, rtol=1e-6, atol=0)


FACTORS = {
    "banded": lambda d, order: stx.banded((d,), [0]),
    "sparse": lambda d, order: stx.sparse(d, order, order, (2, 2)),
    "static sparse": lambda d, order: stx.sparsity.static_sparse(d, (0, 1), (0, 1), (2, 2)),
    "inverse": lambda d, order: stx.inv(stx.dense(d)),
}
WRAPPERS = {
    "alone": lambda a, one: a,
    "block": lambda a, one: stx.block_diag(a, stx.diag(one)),
    "kronecker": lambda a, one: stx.kron(stx.diag(one), a),
}


def scaled_columns(name, wrapper, entries, columns):
    """L D for a diagonal matrix L in one structure, with its data."""

    def operator(stored, columns, order, one):
        product = FACTORS[name](stored, order) @ stx.diag(columns)
        return WRAPPERS[wrapper](product, one)

    stored = np.diag(1 / entries) if name == "inverse" else entries
    return operator, stored, columns, ORDER, np.ones(2)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("promised", [True, False])
@pytest.mark.parametrize("name", FACTORS)
def test_a_root_refuses_one_lost_row_of_a_product_of_normal_numbers(name, promised, route):
    """The eigenvalues are 2⁻¹⁰³⁰ and 1. The second row must not stand for the first."""
    entries = np.array([SMALL, 1.0])
    operator, *data = scaled_columns(name, "alone", entries, entries)
    refused(flushed_root(route, operator, *data, promised=promised, flush=False), UNRESOLVED)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("promised", [True, False])
@pytest.mark.parametrize("wrapper", WRAPPERS)
@pytest.mark.parametrize("name", FACTORS)
def test_a_root_refuses_one_lost_row_of_a_product(name, wrapper, promised, route):
    """The eigenvalues are 2⁻³⁰ and 1, but the first column is read as zero."""
    operator, *data = scaled_columns(name, wrapper, np.array([2.0**1000, 1.0]), BESIDE)
    refused(flushed_root(route, operator, *data, promised=promised), UNRESOLVED)


def congruent(outer, middle):
    return stx.dense(outer) @ dense(middle) @ stx.dense(outer).H


COUPLED = np.array([[2.0, 1.0], [1.0, 2.0]])


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    "outer, middle",
    [
        (np.diag(BESIDE), COUPLED),
        (np.diag([SMALL, 1.0]), COUPLED),
        (np.array([[SMALL, 0.0], [1.0, 1.0]]), COUPLED),
        (np.array([[SMALL * 1j, 0.0], [1.0, 1.0]]), COUPLED.astype(complex)),
        (np.diag([2.0**500, 1.0]), np.diag(BESIDE)),
        (np.array([[2.0**500, 0.0], [2.0**500, 1.0]]), np.diag(BESIDE)),
    ],
)
def test_a_root_refuses_a_lost_row_of_a_congruence(outer, middle, route):
    """A row of B K Bᴴ is lost with its diagonal entry, also beside a large entry."""
    refused(flushed_root(route, congruent, outer, middle, promised=False), UNRESOLVED)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    "outer, middle",
    [
        (np.diag([3.0, 1.0]), COUPLED),
        (np.array([[0.0, 0.0], [1.0, 1.0]]), COUPLED),
        (np.array([[1.0, 1.0], [0.0, 2.0]]), np.diag([0.0, 1.0])),
        (np.diag([2.0**200, 1.0]), np.diag([2.0**-900, 1.0])),
        (np.eye(2), np.array([[1.0, SUBNORMAL], [SUBNORMAL, 1.0]])),
        (np.array([[2.0**-400, 0.0], [1.0, 1.0]]), COUPLED),
        (np.array([[1j, 0.0], [1.0, 2j]]), COUPLED.astype(complex)),
        (np.array([[1.0, 0.0], [1.0, 2.0]], np.float32), COUPLED.astype(np.float32)),
    ],
)
def test_a_root_keeps_the_rows_of_a_congruence(outer, middle, route):
    """Zero rows are exact, and so is a row whose entry beside the diagonal is negligible."""
    result = flushed_root(route, congruent, outer, middle, promised=False)
    assert result.ok
    values, vectors = np.linalg.eigh(outer @ middle @ outer.conj().T)
    expected = abs(vectors) ** 2 @ np.sqrt(np.maximum(values, 0))
    np.testing.assert_allclose(result.value, expected, rtol=1e-6, atol=1e-7)


def small_congruence(dtype, scale, coupling):
    """B K Bᴴ = [[1, c], [c, 1]] for K of some multiple of the smallest normal number. The
    arrays are made before subnormal numbers are flushed."""
    size = scale * float(np.finfo(dtype).tiny)
    middle = np.array([[size, coupling * size], [coupling * size, size]], dtype)
    return np.asarray(np.eye(2) / np.sqrt(size), dtype), middle


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("scale, coupling", [(1, 0.75), (4, 0.2), (2**10, 0.75 / 2**10)])
def test_a_root_refuses_a_lost_entry_beside_the_diagonal(scale, coupling, dtype, route):
    """K is definite with a normal diagonal, but its subnormal coupling is read as zero."""
    data = small_congruence(dtype, scale, coupling)
    assert 0 < data[1][0, 1] < np.finfo(dtype).tiny
    for promised in (False, True):
        refused(flushed_root(route, congruent, *data, promised=promised), UNRESOLVED)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("scale, coupling", [(4, 0.75), (2, 0.0), (2.0**60, 0.75 / 2.0**60)])
def test_a_root_keeps_a_congruence_of_small_numbers(scale, coupling, dtype, route):
    """The coupling is normal, zero, or below the rounding error of the product."""
    data = small_congruence(dtype, scale, coupling)
    result = flushed_root(route, congruent, *data, promised=False)
    assert result.ok
    expected = (np.sqrt(1 + coupling) + np.sqrt(1 - coupling)) / 2
    np.testing.assert_allclose(result.value, expected, rtol=8 * np.finfo(dtype).eps)


def near_the_limit(name, dtype):
    """B and K with entries or products beside the smallest normal number."""
    limits = np.finfo(dtype)
    tiny, largest = float(limits.tiny), float(limits.max)
    root, real = tiny**0.5, limits.dtype.type
    apart = np.diag([tiny, 1.0, 1.0])
    apart[1, 2] = apart[2, 1] = tiny / 2
    down, up = real(119) / real(100), real(193 if real == np.float32 else 174) / real(100)
    outer, middle = {
        "small normal K": (np.eye(2), 8 * tiny * np.eye(2)),
        "small normal B": (np.diag([1, 2 * root]), np.eye(2)),
        "subnormal K in other columns": (np.diag([1 / root, 1, 1]), apart),
        "negligible subnormal B": ([[1, tiny / 2]], np.eye(2)),
        "negligible product": ([[1, root / 64]], np.eye(2)),
        "coupled subnormal B": ([[0.75 * tiny, 1]], [[2 / tiny, 0.5], [0.5, 32 * tiny]]),
        "subnormal B beside a large K": (
            [[4.1 * root, 0.99 * tiny]],
            np.diag([1, 0.99 * largest]),
        ),
        "product rounded down": ([[down * root]], [[1 / (down * down)]]),
        "product above the roundings": ([[up * (2 * tiny) ** 0.5]], [[1 / (up * up)]]),
        "lost product": ([[4.1 * root, 0.99 * root]], np.eye(2)),
        "lost imaginary part": ([[(4.1 + 0.99j) * root]], np.eye(1)),
    }[name]
    wanted = np.result_type(dtype, np.complex64) if np.iscomplexobj(outer) else real
    return np.asarray(outer, wanted), np.asarray(middle, wanted)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "name",
    [
        "small normal K",
        "small normal B",
        "subnormal K in other columns",
        "negligible subnormal B",
        "negligible product",
        "product above the roundings",
    ],
)
def test_a_root_keeps_a_congruence_near_the_smallest_normal_number(name, dtype, route):
    """Each row counts only with the numbers that it reads and loses."""
    outer, middle = near_the_limit(name, dtype)
    result = flushed_root(route, congruent, outer, middle, promised=False)
    assert result.ok
    expected = np.linalg.norm(outer.astype(float) * np.sqrt(np.diag(middle)), axis=1)
    np.testing.assert_allclose(result.value, expected, rtol=8 * np.finfo(dtype).eps, atol=0)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "name",
    [
        "coupled subnormal B",
        "subnormal B beside a large K",
        "lost product",
        "lost imaginary part",
        "product rounded down",
    ],
)
def test_a_root_refuses_a_congruence_that_loses_part_of_a_row(name, dtype, route):
    """The rest of the row is normal, but the part that is read as zero changes the result."""
    data = near_the_limit(name, dtype)
    for promised in (False, True):
        refused(flushed_root(route, congruent, *data, promised=promised), UNRESOLVED)


ONE_ROW = {
    "transposed": (
        lambda d, x: stx.sparsity.static_sparse(d, (0, 1), (0, 1), (2, 2)).T @ stx.diag(x),
        np.array([2.0**1000, 1.0]),
        BESIDE,
    ),
    "toeplitz": (
        lambda c, x: stx.toeplitz(c, row=c[:1]) @ stx.diag(x),
        np.array([1.0, 0.1, 0.0]),
        np.array([SUBNORMAL, 1.0, 2.0]),
    ),
    "swapped": (
        lambda a, d, order: stx.inv(stx.dense(a)) @ stx.sparse(d, order, 1 - order, (2, 2)),
        np.array([[0.0, 1.0], [2.0**515, 0.0]]),
        np.array([1.0, SMALL]),
        ORDER,
    ),
    "root": (
        lambda a: 2.0**-530 * stx.linalg.sqrtm(dense(a)),
        np.diag([2.0**-1020, 1.0]),
    ),
}


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("name", ONE_ROW)
def test_a_root_refuses_one_lost_row_in_other_structures(name, route):
    operator, *data = ONE_ROW[name]
    refused(flushed_root(route, operator, *data, promised=False), UNRESOLVED)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("promised", [True, False])
@pytest.mark.parametrize("name", FACTORS)
def test_a_root_keeps_every_row_of_a_product(name, promised, route):
    """Normal rows of very different sizes, and a row that is exactly zero."""
    entries = np.array([2.0**500, 1.0])
    for columns, root in (([2.0**-900, 4.0], [2.0**-200, 2]), ([0.0, 4.0], [0, 2])):
        operator, *data = scaled_columns(name, "alone", entries, np.array(columns))
        result = flushed_root(route, operator, *data, promised=promised)
        assert result.ok
        np.testing.assert_allclose(result.value, root, rtol=1e-12, atol=0)


@pytest.mark.parametrize("route", ROUTES)
def test_a_root_keeps_a_scaled_covariance_with_a_subnormal_tail(route):
    points = 9.5 * np.arange(6)
    entries = np.exp(-0.5 * np.subtract.outer(points, points) ** 2)
    assert np.any((entries > 0) & (entries < np.finfo(np.float64).tiny))
    result = flushed_root(
        route, lambda k, d: stx.dense(k) @ stx.diag(d), entries, np.full(6, 4.0), promised=False
    )
    assert result.ok
    np.testing.assert_allclose(result.value, 2, rtol=1e-12)


REPEATED = {
    "cancelled ones": ([1.0, -1.0, SMALL, 1.0], [SMALL, 1.0]),
    "hidden": ([1.0, -1.0, SUBNORMAL, 1.0], [2.0**1000, 1.0]),
    "rounded": ([1.0, SMALL, -1.0, 1.0], [1.0, 1.0]),
}
STORED = {
    "dynamic": lambda d, order: stx.sparse(d, order, order, (2, 2)),
    "static": lambda d, order: stx.sparsity.static_sparse(d, (0, 0, 0, 1), (0, 0, 0, 1), (2, 2)),
}


def repeated_entries(structure, entries, columns):
    """A sparse matrix with three entries in its first place, times a diagonal matrix."""

    def operator(entries, order, columns):
        return STORED[structure](entries, order) @ stx.diag(columns)

    return operator, np.array(entries), np.array([0, 0, 0, 1]), np.array(columns)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("promised", [True, False])
@pytest.mark.parametrize("structure", STORED)
@pytest.mark.parametrize("name", REPEATED)
def test_a_root_refuses_a_row_lost_among_repeated_entries(name, structure, promised, route):
    """The entries that cancel must not stand for the small one that is left. In the last case
    it is lost in the sum."""
    operator, *data = repeated_entries(structure, *REPEATED[name])
    refused(flushed_root(route, operator, *data, promised=promised), UNRESOLVED)


@pytest.mark.parametrize("route", ["jax", "jax jit"])
@pytest.mark.parametrize("promised", [True, False])
def test_a_root_refuses_a_lost_row_of_repeated_normal_numbers(promised, route):
    operator, *data = repeated_entries("dynamic", *REPEATED["cancelled ones"])
    refused(flushed_root(route, operator, *data, promised=promised, flush=False), UNRESOLVED)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("structure", STORED)
def test_a_root_keeps_sums_of_repeated_entries(structure, route):
    for entries, columns, root in (
        ([3.3, -3.3, 0.0, 1.0], [2.0, 4.0], [0, 2]),
        ([1.0, 2.0, 1.0, 4.0], [1.0, 1.0], [2, 2]),
        ([1.1, -1.0, 0.7, 4.0], [4.0, 1.0], [3.2**0.5, 2]),
        ([1.0, SUBNORMAL, 0.0, 4.0], [4.0, 1.0], [2, 2]),
        ([2, -1, 3, 9], [1, 1], [2, 3]),
        ([2 + 1j, 2 - 1j, 0, 9], [1, 1], [2, 3]),
    ):
        operator, *data = repeated_entries(structure, entries, columns)
        result = flushed_root(route, operator, *data)
        assert result.ok
        np.testing.assert_allclose(result.value, root, rtol=1e-12, atol=0)


AROUND = {
    "alone": lambda c, y: c,
    "scaled rows": lambda c, y: stx.diag(y) @ c,
    "scaled columns": lambda c, y: c @ stx.diag(y),
}


def smallest_entries(structure, position, entries, dtype):
    """Multiples of the smallest normal number at one place, with a large scale."""
    unit, scale = (np.finfo(dtype).tiny, 2.0**110 if dtype is np.float32 else 2.0**1000)

    def operator(entries, order, scale):
        return AROUND[position](STORED[structure](entries, order), scale)

    entries = np.array([*entries, 0], dtype) * unit + np.array([0, 0, 0, 1], dtype)
    return operator, entries, np.array([0, 0, 0, 1]), np.array([scale, 1], dtype)


UNDERFLOWING = {
    "half": [1.5, -1, 0],
    "last digits": [1 + 2.0**-20, -1, 0],
    "half before another entry": [1.5, -1, 4],
    "last digits before another entry": [1 + 2.0**-20, -1, 4],
}


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("promised", [True, False])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("position", AROUND)
@pytest.mark.parametrize("structure", STORED)
@pytest.mark.parametrize("name", UNDERFLOWING)
def test_a_root_refuses_a_subnormal_sum_of_repeated_entries(
    name, structure, position, dtype, promised, route
):
    """The entries are normal, but the sum of the first two is not. A normal entry that
    follows does not bring back what is lost."""
    operator, *data = smallest_entries(structure, position, UNDERFLOWING[name], dtype)
    refused(flushed_root(route, operator, *data, promised=promised), UNRESOLVED)
    if route.startswith("jax"):
        result = flushed_root(route, operator, *data, promised=promised, flush=False)
        refused(result, UNRESOLVED)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("structure", STORED)
def test_a_root_keeps_exact_sums_of_the_smallest_entries(structure, dtype, route):
    for entries, total in (
        ([1, -1, 0], 0),
        ([1.5, 0, -1.5], 0),
        ([1, 1, -2], 0),
        ([1.5, 1.5, -3], 0),
        ([3, -1, 0], 2),
        ([2.5, -1, 0], 1.5),
        ([2.5, -1, 4], 5.5),
        ([1.5, 1.25, 1.25], 4),
    ):
        for position in AROUND:
            operator, *data = smallest_entries(structure, position, entries, dtype)
            result = flushed_root(route, operator, *data)
            assert result.ok
            scale = 1 if position == "alone" else float(data[2][0])
            root = (total * float(np.finfo(dtype).tiny) * scale) ** 0.5
            np.testing.assert_allclose(result.value, [root, 1], rtol=1e-6, atol=0)


CIRCULANTS = {
    "alone": (lambda c: stx.linalg.sqrtm(c), 0.5),
    "inverse": (lambda c: stx.linalg.sqrtm(stx.inv(c)), -0.5),
}


@pytest.mark.parametrize("size, limit", [(32, 0), (64, 100), (64, None)])
@pytest.mark.parametrize("name", CIRCULANTS)
def test_the_check_of_a_circulant_matrix_forms_no_matrix(name, size, limit):
    """The plan reads the spectrum by a fast transform, and so must the check."""
    lag = np.minimum(np.arange(size), size - np.arange(size))
    column = np.exp(-1.0 * lag) + 4 * (lag == 0)
    root, power = CIRCULANTS[name]
    query = stx.diagonal(root(stx.circulant(column, stx.hermitian)))
    with stx.use_backend("numpy"):
        plan = stx.plan(query, limits=stx.Limits(max_dense_entries=limit))
        result = plan.results(query)
    assert result.ok
    expected = np.mean(np.fft.fft(column).real ** power)
    np.testing.assert_allclose(result.value, expected, rtol=1e-12)
    largest = max(np.prod(v.shape, dtype=int) for i in plan._program.body for v in i.outputs)
    assert largest <= 2 * size


@pytest.mark.parametrize("name", ["alone", "inverse"])
def test_the_check_of_one_circulant_matrix_stays_fast_within_a_large_limit(name):
    column = np.r_[4.0, 1.0, np.zeros(61), 1.0]
    query = stx.diagonal(CIRCULANTS[name][0](stx.circulant(column, stx.hermitian)))
    with stx.use_backend("numpy"):
        plan = stx.plan(query, limits=ROOM)
        assert plan.results(query).ok
    assert all(np.prod(v.shape, dtype=int) <= 128 for i in plan._program.body for v in i.outputs)


def test_the_check_forms_no_factor_larger_than_the_product():
    """The plan stays within a limit that is far below the entries of each factor."""
    wide = np.random.default_rng(0).normal(size=(3, 40))
    lag = np.exp(-np.arange(40) / 9)
    with stx.use_backend("numpy"):
        left = stx.linear(lambda x: wide @ x, (3, 40), np.float64, adjoint=lambda y: wide.T @ y)
        product = left @ stx.toeplitz(lag, row=lag) @ left.H
        result = stx.results(root_diagonal(product), limits=stx.Limits(max_dense_entries=50))
    assert result.ok
    values, basis = np.linalg.eigh(
        wide @ lag[np.abs(np.subtract.outer(*[np.arange(40)] * 2))] @ wide.T
    )
    np.testing.assert_allclose(result.value, basis**2 @ np.sqrt(values), rtol=1e-10)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("structure", [dense, lambda k: stx.toeplitz(k[0], SEMIDEFINITE)])
def test_a_root_keeps_covariances_with_a_subnormal_tail(structure, dtype, route):
    """A smooth kernel decays through the subnormal range, far below the rounding errors."""
    points = np.linspace(0, 60, 64)
    entries = np.exp(-0.5 * np.subtract.outer(points, points) ** 2) + 0.01 * np.eye(64)
    entries = entries.astype(dtype)
    assert np.any((entries > 0) & (entries < np.finfo(dtype).tiny))
    result = flushed_root(route, structure, entries)
    assert result.ok
    values, basis = np.linalg.eigh(entries.astype(np.float64))
    expected = np.sum(basis**2 * np.sqrt(values), axis=1)
    np.testing.assert_allclose(result.value, expected, rtol=1e3 * np.finfo(dtype).eps)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_a_root_keeps_products_and_exact_zeros_without_a_sum(dtype, route):
    four, zero = np.full(2, 4, dtype), np.zeros(2, dtype)
    unit = -1j if np.iscomplexobj(four) else 1
    turned, entries = unit * four, np.array([[2, 1], [1, 2]], dtype)
    totals = (
        (lambda x, t, z, k: stx.diag(z), 0),
        (lambda x, t, z, k: 0.0 * stx.diag(x), 0),
        (lambda x, t, z, k: 3 * stx.diag(-z), 0),
        (lambda x, t, z, k: stx.kron(stx.diag(kernels.real(z)), stx.diag(kernels.real(x))), 0),
        (lambda x, t, z, k: stx.diag(z) @ stx.diag(x), 0),
        (lambda x, t, z, k: 4 * dense(0 * k), 0),
        (lambda x, t, z, k: stx.diag(x), 2),
        (lambda x, t, z, k: (1 / unit) * stx.diag(t), 2),
        (lambda x, t, z, k: 0.1 * (0.3 * stx.diag(x)), 2 * 0.03**0.5),
        (lambda x, t, z, k: stx.kron(stx.identity(2), stx.diag(x)), 2),
        (lambda x, t, z, k: stx.block_diag(stx.diag(x), stx.diag(x)), 2),
        (lambda x, t, z, k: 4 * dense(k), 1 + 3**0.5),
    )
    for total, root in totals:
        result = flushed_root(route, total, four, turned, zero, entries)
        assert result.ok
        np.testing.assert_allclose(result.value, root, rtol=1e-6)


def test_a_root_refuses_integers_that_wrap_around_without_a_sum():
    size = stx.diag(jnp.full(2, 2**16, np.int32))
    refused(stx.results(root_diagonal(stx.kron(size, size))), UNRESOLVED)


def test_literals_stay_exact_where_subnormal_numbers_are_flushed():
    """The arithmetic on literal weights keeps a subnormal part, and drops only zeros."""
    part, unit = Fraction(1, 2**1030), stx.identity(2)
    imaginary, one = complex(0, SUBNORMAL), complex(1, SUBNORMAL)
    with flushed_subnormals():
        assert not literal_one(one)
        assert literal_one(1.0) and literal_one(complex(1, -0.0))
        assert finite_weights((SUBNORMAL, imaginary)) == ((part, 0), (0, part))
        assert finite_weights((1, -0.0)) is None
        for value in (part, -part, 1 - Fraction(1, 2**53), Fraction(0)):
            assert exact_fraction(exact_float(value)) == value
        assert exact_float(Fraction(1, 3)) is exact_float(Fraction(2) ** 1024) is None
        assert exact_float(part / 2**60) is None
        stx.inv(SUBNORMAL * unit)
        with pytest.raises(ValueError, match="multiplied by zero"):
            stx.inv(0.0 * unit)
        assert finite_weights((complex(1, -SUBNORMAL),)) == ((1, -part),)
        assert (SUBNORMAL * unit - SUBNORMAL * unit).zero_map
        assert not (SUBNORMAL * unit + 0.0 * unit).zero_map
        assert (0.0 * unit + complex(0, -0.0) * unit + 0 * unit).zero_map


@pytest.mark.parametrize("route", ROUTES)
def test_a_root_refuses_an_imaginary_literal_that_rounds_to_zero(route):
    data = np.full(2, -1j, np.complex64), np.zeros(2, np.complex64)
    result = flushed_root(route, lambda x, z: 1e-50j * stx.diag(x) - stx.diag(z), *data)
    refused(result, UNRESOLVED)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_a_root_keeps_exact_zeros_where_subnormal_numbers_are_flushed(dtype, route):
    zero, one = np.zeros(2, dtype), np.ones(2, dtype)
    weight = 3 + 0j if np.iscomplexobj(one) else 3
    totals = (
        (lambda x, y: stx.diag(x) - stx.diag(y), zero, -zero),
        (lambda x, y: stx.diag(x) @ stx.diag(x) - stx.diag(y), one, one),
        (lambda x, y: weight * stx.diag(x) - stx.diag(y), one, 3 * one),
    )
    for total, *data in totals:
        result = flushed_root(route, total, *data)
        assert result.ok
        np.testing.assert_array_equal(result.value, 0)


def test_a_root_keeps_exact_zeros_of_other_dtypes():
    half = jnp.float64(2**25 + 1)
    integers = stx.diag(jnp.asarray([1, 2], np.int32))
    sums = {
        "mixed": (repeated(jnp.float32(3)) - repeated(jnp.float64(3)), 0),
        "mixed product": (jnp.float32(3) * repeated(half) - repeated(3 * half), 0),
        "integers": (3 * integers - integers - integers - integers, 0),
        "integer tensor": (stx.kron(integers, integers) - stx.identity(4), [0, 1, 1, 3]),
        "decimal weight": (0.1 * repeated(jnp.float64(1)) - 0.1 * stx.identity(2), 0),
    }
    for name, (total, squares) in sums.items():
        result = stx.results(root_diagonal(total), limits=ROOM)
        assert result.ok, name
        np.testing.assert_allclose(result.value, np.sqrt(squares), rtol=1e-6)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_root_keeps_entries_near_the_smallest_normal_number(dtype):
    tiny = jnp.asarray(np.finfo(dtype).tiny, dtype)
    result = stx.results(root_diagonal(repeated(tiny) + repeated(3 * tiny)))
    assert result.ok
    np.testing.assert_allclose(result.value, 2 * np.sqrt(np.asarray(tiny)), rtol=1e-6)


@pytest.mark.parametrize("dtype", DTYPES)
def test_a_root_keeps_zeros_of_exact_products(dtype):
    """Short factors and powers of two are multiplied without rounding."""
    entries, unit = stx.diag(np.array([1, 2], dtype)), stx.identity(2, dtype=dtype)
    long = np.array([1.1, 2.3]).astype(dtype)
    sums = {
        "weight": (3 * entries - 3 * unit, [0, 3]),
        "power of two": (2 * stx.diag(long) - stx.diag(2 * long), [0, 0]),
        "tensor": (stx.kron(entries, entries) - stx.identity(4, dtype=dtype), [0, 1, 1, 3]),
        "product": (entries @ entries - unit, [0, 3]),
        "large": (stx.diag(np.full(2, 2.0**60, dtype)) - 2.0**60 * unit, [0, 0]),
    }
    for name, (total, squares) in sums.items():
        query = stx.diagonal(stx.linalg.sqrtm(stx.assume(total, stx.positive_semidefinite)))
        result = stx.results(query, limits=ROOM)
        assert result.ok, name
        np.testing.assert_allclose(result.value, np.sqrt(squares), rtol=4 * np.finfo(dtype).eps)
        np.testing.assert_array_equal(np.asarray(result.value)[np.equal(squares, 0)], 0)


@pytest.mark.parametrize("room", [4, 4096])
def test_the_root_of_a_zero_kronecker_sum_is_zero(room):
    zero, unit = stx.dense(np.zeros((2, 2)), stx.hermitian), stx.identity(2)
    total = stx.assume(stx.kron(zero, unit) + stx.kron(unit, zero), stx.hermitian)
    result = stx.results(
        stx.linalg.sqrtm(total) @ np.ones(4), limits=stx.Limits(max_dense_entries=room)
    )
    assert result.ok
    np.testing.assert_array_equal(result.value, 0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("size", [0, 64])
def test_shifted_kronecker_sums_keep_resolved_spectra(dtype, size):
    """Axes of opposite sign are answered where the digits that cancel are not needed."""
    flip = rotated(FLIP, dtype)
    data = jnp.asarray(size, dtype), jnp.asarray(flip)
    answers = {
        trace_of_log: 2 * np.log(3),
        inverse_trace: 8 / 3,
        inverse_diagonal: np.full(4, 2 / 3),
        stx.logdet: 2 * np.log(3),
        lambda a: stx.trace(stx.linalg.sqrtm(a)): 2 * np.sqrt(3) + 2,
    }
    for first in (1.0, 0.0):
        operator = opposite_axes(2, first=first)
        for function, expected in answers.items():
            for verify in (True, False):
                query = function(operator(data))
                result = stx.results(query, limits=ROOM, verify_residuals=verify)
                assert result.ok
                np.testing.assert_allclose(result.value, expected, rtol=2000 * np.finfo(dtype).eps)
    gradient = jax.grad(
        lambda shift: stx.compute(trace_of_log(opposite_axes(shift)(data)), limits=ROOM).real
    )(jnp.asarray(2, data[0].real.dtype))
    np.testing.assert_allclose(gradient, 8 / 3, rtol=2000 * np.finfo(dtype).eps)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_large_kronecker_sums_stay_resolved(dtype):
    """Two second differences of order 30 with a positive shift."""
    main = 2 * np.eye(30) - np.eye(30, k=1) - np.eye(30, k=-1)
    axis = stx.dense(main.astype(dtype), stx.hermitian)
    total = stx.kron_sum(axis, axis) + stx.identity(900, dtype=dtype)
    values = np.linalg.eigvalsh(main)
    spectrum = np.add.outer(values, values) + 1
    for function, expected in (
        (trace_of_log, np.log(spectrum).sum()),
        (inverse_trace, (1 / spectrum).sum()),
    ):
        result = stx.results(function(stx.assume(total, PD)))
        assert result.ok
        np.testing.assert_allclose(result.value, expected, rtol=2000 * np.finfo(dtype).eps)


@pytest.mark.parametrize("dtype", DTYPES)
def test_trace_log_keeps_large_matrices_of_moderate_condition(dtype):
    """At n = 400 a trace of the inverse is far above its norm, also in single precision."""
    n, rng = 400, np.random.default_rng(4)
    samples = rng.normal(size=(n, n)) / np.sqrt(n)
    bands = 4 * np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)
    basis = np.asarray(rng.normal(size=(n, 3)), dtype)
    unit = np.eye(n, dtype=dtype)
    gram = rotated(samples @ samples.T + np.eye(n), dtype)
    gram = (gram + gram.conj().T) / 2
    cases = [
        (definite(gram), gram),
        (stx.assume(stored(gram) + stx.identity(n), PD), gram + unit),
        (tridiagonal(rotated(bands, dtype)), bands),
        (sparse(rotated(bands, dtype)), bands),
        (first_column(rotated(bands, dtype)), bands),
        (stx.assume(stx.identity(n) + stx.low_rank(basis), PD), unit + basis @ basis.T),
        (
            stx.assume(stx.identity(n) + stored(basis / n) @ stored(basis.T), PD),
            unit + basis @ basis.T / n,
        ),
    ]
    for operator, dense in cases:
        query = trace_of_log(operator)
        plan = stx.plan(query)
        assert trace_log in plan.rules_used
        result = plan.results(query)
        assert result.ok
        expected = np.linalg.slogdet(dense.astype(np.result_type(dense.dtype, np.float64)))[1]
        np.testing.assert_allclose(result.value, expected, rtol=2000 * np.finfo(dtype).eps)


@pytest.mark.parametrize("dtype", DTYPES)
def test_trace_log_keeps_resolved_matrices_in_every_structure(dtype):
    """The same structures a little further from singular, and wide scales across blocks."""
    entries = rotated([[5, 1, 0], [1, 1, 1], [0, 1, 5]], dtype)
    expected = np.linalg.slogdet(entries)[1]
    tolerance = 200 * np.finfo(dtype).eps
    for operator, copies in (
        (definite, 1),
        (tridiagonal, 1),
        (sparse, 1),
        (with_identity(definite), 2),
        (lambda x: stx.inv(definite(x)), -1),
        (lambda x: stx.block_diag(definite(1e-20 * x), definite(1e20 * x)), 2),
    ):
        result = stx.results(stx.trace(stx.linalg.logm(operator(entries))), limits=ROOM)
        assert result.ok
        np.testing.assert_allclose(result.value, copies * expected, rtol=tolerance)
    # Single precision resolves a large matrix of moderate condition.
    large = np.eye(300, dtype=dtype) + np.asarray(0.01, dtype)
    assert stx.results(stx.trace(stx.linalg.logm(definite(large)))).ok


def test_the_singularity_check_forms_no_matrix():
    n = 400
    i = np.arange(n)
    rows, cols = np.r_[i, i[1:], i[:-1]], np.r_[i, i[:-1], i[1:]]
    values = np.r_[np.full(n, 4.0), np.ones(2 * n - 2)]
    ones = np.ones(n - 1)
    basis = np.random.default_rng(1).normal(size=(n, 3))
    small = np.eye(5) + 0.1
    cases = {
        "banded": stx.banded((ones, np.full(n, 4.0), ones), (-1, 0, 1), PD),
        "sparse": stx.sparsity.static_sparse(values, rows, cols, (n, n), PD),
        "toeplitz": stx.toeplitz(np.r_[4.0, 1.0, np.zeros(n - 2)], PD),
        "low-rank": stx.assume(stx.identity(n) + stx.dense(basis) @ stx.dense(basis.T), PD),
        "three axes": stx.kron_sum(*[definite(small)] * 3),
    }
    for operator in cases.values():
        query = stx.trace(stx.linalg.logm(operator))
        plan = stx.plan(query, limits=stx.Limits(max_dense_entries=2000))
        assert trace_log in plan.rules_used
        assert plan.results(query).ok


# Matrices with a positive determinant and negative eigenvalues.


def low_rank_indefinite(form):
    basis, _ = np.linalg.qr(np.random.default_rng(2).normal(size=(12, 2)))
    q, scale = stored(basis), {"stored": 3.0, "definite": 0.5}[form.split()[1]]
    base = {
        "identity": stx.identity(12),
        "diagonal": stx.diag(1 + np.arange(12) / 24),
        "banded": stx.banded((np.full(11, 0.1), np.ones(12), np.full(11, 0.1)), (-1, 0, 1), PD),
    }[form.split()[0]]
    return stx.assume(base + stored(-scale * basis) @ q.T, PD)


@pytest.mark.parametrize("base", ["identity", "diagonal", "banded"])
def test_trace_log_counts_the_signs_of_a_low_rank_sum(base):
    """Two eigenvalues change sign together, so the determinant stays positive."""
    query = stx.trace(stx.linalg.logm(low_rank_indefinite(f"{base} stored")))
    assert trace_log in stx.plan(query).rules_used
    refused(stx.results(query), VIOLATED)
    query = stx.trace(stx.linalg.logm(low_rank_indefinite(f"{base} definite")))
    plan = stx.plan(query)
    assert trace_log in plan.rules_used and plan.relied_on == ()
    dense = np.asarray(
        stx.compute(stx.linalg.dense_entries(low_rank_indefinite(f"{base} definite")))
    )
    np.testing.assert_allclose(plan(query), np.linalg.slogdet(dense)[1], rtol=1e-12)


def test_trace_log_counts_the_signs_of_tensor_and_block_factors():
    signs, small = np.diag([1.0, 2.0, -1.0, -3.0]), np.eye(3) + 0.1
    hermitian = stx.dense(signs, stx.hermitian)
    for operator in (
        2 * stored(signs),
        -1 * stored(signs),
        stx.identity(4) + stored(signs - np.eye(4)),
        stx.kron(hermitian, definite(small)),
        stx.kron(hermitian, hermitian),
        stx.kron_sum(hermitian, stx.dense(0.1 * small, stx.hermitian)),
        stx.block_diag(hermitian, definite(small)),
        block_tridiagonal(np.stack([signs, signs]), np.zeros((1, 4, 4))),
        hodlr((signs, np.eye(4)), (((np.zeros((4, 1)), np.zeros((4, 1))),),)),
    ):
        query = stx.trace(stx.linalg.logm(stx.assume(operator, PD)))
        refused(stx.results(query, limits=ROOM), VIOLATED)


# Promises of symmetry that one scale or one vector cannot refute.


def masked_skew(dtype):
    """The largest entry sets a rounding error above the skew part of the others."""
    entries = np.diag([2, 3, 0.5 / (24 * np.finfo(dtype).eps)]).astype(dtype)
    entries[0, 1] = 0.4j if np.dtype(dtype).kind == "c" else 0.4
    return entries


def null_skew(dtype):
    """S x = 0 for x = 1 + cos(0, 1, 2), so I + S and its adjoint agree on x."""
    x, y, z = 1 + np.cos(np.arange(3.0))
    return (0.15 * np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])).astype(dtype)


ASYMMETRIC = {
    "masked dense": (masked_skew, definite),
    "masked product": (masked_skew, with_identity(definite)),
    "masked banded": (masked_skew, tridiagonal),
    "masked sparse": (masked_skew, sparse),
    "null sum": (null_skew, lambda s: stx.assume(stx.identity(3) + stored(s), PD)),
    "null diagonal sum": (null_skew, lambda s: stx.assume(stx.diag(np.ones(3)) + stored(s), PD)),
    "null low-rank sum": (
        null_skew,
        lambda s: stx.assume(
            stx.identity(6) + stored(jnp.eye(6, 3)) @ stored(s @ jnp.eye(3, 6)), PD
        ),
    ),
    "null product": (
        null_skew,
        lambda s: stx.assume(stx.kron(stored(jnp.eye(3) + s), stx.identity(2)), PD),
    ),
}


@pytest.mark.parametrize("kind", ["trace", "apply"])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", ASYMMETRIC)
def test_logarithms_refuse_a_skew_part_on_its_own_scale(name, dtype, kind):
    matrix, operator = ASYMMETRIC[name]

    def function(a):
        log = stx.linalg.logm(a)
        return stx.trace(log) if kind == "trace" else log @ np.ones(a.shape[0], dtype)

    assert_refused(operator, matrix(dtype), VIOLATED, function=function)


# Skew parts next to a large entry, or below the rounding error of terms that cancel.


def cancelling_rows(size, skew):
    """Row zero of U V is (M) + (skew − M) at column one, and column zero is empty."""

    def entries(dtype):
        top = np.zeros((2, 12), dtype)
        top[:, 1] = [size(dtype), skew - size(dtype)]
        return top

    return entries


def large(dtype):
    return 2.0 ** (21 if np.finfo(dtype).bits == 32 else 50)


def cancelling_product(right):
    left = jnp.zeros((12, 2), right.dtype).at[0].set(1)
    return stx.assume(stx.identity(12) + stored(left) @ stored(right), PD)


def full_product(right):
    """The same entries in square factors, next to a diagonal factor."""
    left = jnp.zeros((12, 12), right.dtype).at[0, :2].set(1)
    square = jnp.zeros((12, 12), right.dtype).at[:2].set(right)
    return stx.assume(stx.identity(12) + stored(left) @ stored(square), PD)


def wide_product(right):
    """A large entry of the diagonal that has no part in the skew pair."""
    left = jnp.zeros((12, 2), right.dtype).at[0].set(1)
    tail = jnp.zeros((2, 12), right.dtype).at[0, 11].set(1)
    head = jnp.zeros((12, 2), right.dtype).at[11, 0].set(1)
    main = stx.diag(np.r_[np.ones(11), large(right.dtype)].astype(right.real.dtype))
    terms = stored(left) @ stored(right + tail) + stored(head) @ stored(left.T)
    return stx.assume(main + terms, PD)


def three_terms(entries):
    """(M + 1/4) − M, which is lost when the terms are added in this order."""
    size = jnp.asarray(large(entries.dtype) * 2**8, entries.dtype)
    corner = jnp.zeros((3, 3), entries.dtype).at[0, 1].set(1)
    first, last = stored(jnp.eye(3) + size * corner), stored(-size * corner)
    return stx.assume(first + stored(entries) + last, PD)


def corner(dtype):
    entries = np.zeros((3, 3), dtype)
    entries[0, 1] = 0.25
    return entries


CANCELLED = {
    "thin product": (cancelling_rows(large, 0.25), cancelling_product),
    "moderate thin product": (cancelling_rows(lambda dtype: 2.0**9, 0.25), cancelling_product),
    "square product": (cancelling_rows(large, 0.25), full_product),
    "imaginary skew": (cancelling_rows(large, 0.25), lambda x: cancelling_product(1j * x)),
    "beside a large entry": (cancelling_rows(lambda dtype: 0.0, 0.25), wide_product),
    "three terms": (corner, three_terms),
}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", CANCELLED)
def test_logarithms_refuse_a_skew_part_below_cancelled_terms(name, dtype):
    matrix, operator = CANCELLED[name]
    assert_refused(operator, matrix(dtype), UNRESOLVED, VIOLATED)


@pytest.mark.parametrize("kind", ["inverse trace", "trace log"])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_an_imaginary_diagonal_counts_on_its_own_entry(dtype, kind):
    """An unrelated entry of the same axis is 2¹⁵ or 2⁴⁴ times as large."""
    large = 2.0 ** (15 if dtype is np.complex64 else 44)
    axis = np.diag([1 + 0.125j, 2, large]).astype(dtype)
    other = np.diag([1.0, 2.0]).astype(dtype)

    def operator(x):
        return stx.assume(stx.kron_sum(stored(x), stored(other)), PD)

    function = trace_of_log if kind == "trace log" else (lambda a: stx.trace(stx.inv(a)))
    limits = ROOM if kind == "trace log" else stx.Limits()
    assert_refused(operator, axis, VIOLATED, function=function, limits=limits)
    healthy = operator(axis.real.astype(dtype))
    assert stx.results(function(healthy), limits=limits).ok


def test_a_complex_diagonal_is_not_hermitian():
    entries = np.array([[2, 0.5], [0.5, 3 + 1j]])
    for operator in (definite, tridiagonal, sparse):
        assert_refused(operator, entries, VIOLATED)


def test_symmetry_is_not_required_of_the_parts_of_a_hermitian_matrix():
    """Two phases cancel in a product, and two skew parts in a sum."""
    rng = np.random.default_rng(3)
    a, b = (np.eye(n) + 0.1 * np.ones((n, n)) for n in (3, 2))
    skew = np.triu(rng.normal(size=(3, 3)), 1)
    u = rng.normal(size=(6, 2))
    middle = np.array([[2.0, 1.0], [1.0, 2.0]])
    for operator in (
        stx.kron(stored(1j * a), stored(-1j * b)),
        stored(a + skew) + stored(a - skew),
        stored(a + 1j * np.eye(3)) + stored(a - 1j * np.eye(3)),
        stx.kron_sum(stored(a + 1j * np.eye(3)), stored(b - 1j * np.eye(2))),
        stx.identity(6) + stored(u) @ stored(middle) @ stored(u.T),
        stx.identity(6) + stored(u) @ stored(u.T + np.eye(2, 6)) - stored(u) @ stored(np.eye(2, 6)),
    ):
        dense = np.asarray(stx.compute(stx.linalg.dense_entries(operator)))
        query = stx.trace(stx.linalg.logm(stx.assume(operator, PD)))
        result = stx.results(query, limits=ROOM)
        assert result.ok
        np.testing.assert_allclose(result.value, np.linalg.slogdet(dense)[1], rtol=1e-12)


# The inverse trace of a promised Kronecker sum.


UPPER = [[2, 5], [0, 3]]
NONNORMAL_SUMS = {
    "one nonnormal axis": ([[2, 20], [0, 3]], np.diag([1, 2, 3])),
    "two nonnormal axes": (UPPER, [[1, 4], [0, 2]]),
    "three nonnormal axes": (UPPER, UPPER, UPPER),
    "complex diagonal": (np.diag([2, 3 + 1j]), np.diag([1, 2, 3])),
    "complex corner": ([[2, 5j], [0, 3]], np.diag([1, 2, 3])),
}


@pytest.mark.parametrize("name", NONNORMAL_SUMS)
def test_a_positive_spectrum_does_not_make_a_kronecker_sum_definite(name):
    axes = tuple(
        np.asarray(axis, np.result_type(np.array(axis), 1.0)) for axis in NONNORMAL_SUMS[name]
    )

    def operator(axes):
        return stx.assume(stx.kron_sum(*map(stored, axes)), PD)

    def function(a):
        return stx.trace(stx.inv(a))

    plan = stx.plan(function(operator(axes)))
    assert trace_inverse_kron_multi in plan.rules_used
    assert plan.relied_on == ()
    assert {prop for _, prop in plan.verified} == {PD, stx.hermitian}
    assert_refused(operator, axes, VIOLATED, function=function, limits=stx.Limits())


@pytest.mark.parametrize("kind", ["trace", "diagonal", "logdet"])
def test_a_promised_axis_does_not_hide_a_nonnormal_one(kind):
    """An axis promised Hermitian selects its eigenbasis and leaves blocks for the other."""
    queries = {
        "trace": lambda a: stx.trace(stx.inv(a)),
        "diagonal": lambda a: stx.diagonal(stx.inv(a)),
        "logdet": stx.logdet,
    }
    nonnormal = np.array([[2.0, 20.0], [0.0, 3.0]])
    first = stored(nonnormal) if kind == "logdet" else stx.dense(np.diag([1.0, 2.0]), stx.hermitian)
    for second, refuses in ((nonnormal, True), (np.eye(2) + 0.1, kind == "logdet")):
        operator = stx.assume(stx.kron_sum(first, stored(second)), PD)
        result = stx.results(queries[kind](operator))
        if refuses:
            refused(result, VIOLATED)
        else:
            assert result.ok


def test_a_hermitian_kronecker_sum_keeps_its_inverse_trace():
    a, b = np.eye(3) + 0.2, np.array([[2, 0.5j], [-0.5j, 1]])
    for first, second in ((a, b), (a + 1j * np.eye(3), b - 1j * np.eye(2))):
        operator = stx.kron_sum(stored(first), stored(second))
        dense = np.kron(first, np.eye(2)) + np.kron(np.eye(3), second)
        result = stx.results(stx.trace(stx.inv(stx.assume(operator, PD))))
        assert result.ok
        np.testing.assert_allclose(result.value, np.trace(np.linalg.inv(dense)), rtol=1e-12)
