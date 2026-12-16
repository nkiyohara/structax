"""Promised matrices that are singular, indefinite or not Hermitian, in every structure.

The trace of a logarithm is a determinant, which is finite for most of these matrices. Each
case names the structure that hides the defect from one factorization or one product."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.families.block_banded.operators import block_tridiagonal
from structax.families.hierarchical.operators import hodlr
from structax.families.kronecker.kron_block import trace_inverse_kron_multi
from structax.functions.matrix_functions.log_closures import trace_log

PD = stx.positive_definite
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
    return stx.trace(stx.logm(a))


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
        result = stx.results(stx.trace(stx.logm(operator(entries))), limits=ROOM)
        assert result.ok
        np.testing.assert_allclose(result.value, copies * expected, rtol=tolerance)
    # Single precision resolves a large matrix of moderate condition.
    large = np.eye(300, dtype=dtype) + np.asarray(0.01, dtype)
    assert stx.results(stx.trace(stx.logm(definite(large)))).ok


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
        query = stx.trace(stx.logm(operator))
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
    query = stx.trace(stx.logm(low_rank_indefinite(f"{base} stored")))
    assert trace_log in stx.plan(query).rules_used
    refused(stx.results(query), VIOLATED)
    query = stx.trace(stx.logm(low_rank_indefinite(f"{base} definite")))
    plan = stx.plan(query)
    assert trace_log in plan.rules_used and plan.relied_on == ()
    dense = np.asarray(stx.compute(stx.dense_entries(low_rank_indefinite(f"{base} definite"))))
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
        query = stx.trace(stx.logm(stx.assume(operator, PD)))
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
        log = stx.logm(a)
        return stx.trace(log) if kind == "trace" else log @ np.ones(a.shape[0], dtype)

    assert_refused(operator, matrix(dtype), VIOLATED, function=function)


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
        dense = np.asarray(stx.compute(stx.dense_entries(operator)))
        query = stx.trace(stx.logm(stx.assume(operator, PD)))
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
