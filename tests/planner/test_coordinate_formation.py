"""Dense formation follows live coordinate data across SSA boundaries."""

import numpy as np
import pytest

import structax as stx
from structax import kernels as k
from structax.ir import ask
from structax.kernels.scans import semiseparable_scan
from structax.operators import Circulant, Diagonal, Product, Toeplitz
from structax.queries import Apply, DiagonalEntries, Trace
from structax.rules import Rules, fusion, reduction

TIGHT = stx.Limits(max_dense_entries=1)
FITS = stx.Limits(max_dense_entries=16)


@pytest.fixture(autouse=True)
def numpy_backend():
    with stx.use_backend("numpy"):
        yield


def _check_action(operator, rule, expected):
    x = np.arange(1.0, 5.0)
    query = stx.apply(operator, x)
    rules = Rules((rule,))
    np.testing.assert_array_equal(stx.compute(query, rules=rules, limits=FITS), expected @ x)
    with pytest.raises(stx.PlanningError, match="max_dense_entries"):
        stx.plan(query, rules=rules, limits=TIGHT)
    np.testing.assert_allclose(stx.compute(query, limits=TIGHT), expected @ x)


@pytest.mark.parametrize(
    "implementation",
    ["eq", "views", "mask", "outlined", "scatter", "rows", "basis", "map", "scan", "carry"],
)
def test_coordinate_diagonal(implementation):
    @k.subprogram
    def indices(d):
        i = k.arange(d, n=d.shape[0])
        return i[:, None], i[None, :]

    @k.subprogram
    def select(d, rows, cols):
        return k.where(k.eq(rows, cols), d, 0.0)

    @reduction(Apply)
    def action(a: Diagonal, vector):
        d, n = a.values, a.shape[0]
        i = k.arange(d, n=n)
        if implementation == "views":
            rows = k.broadcast_to(k.expand_dims(i[::-1], axis=1), shape=(n, n))
            cols = k.transpose(k.reshape(rows, shape=(n, n)))
            matrix = k.where(k.ne(rows, cols), 0.0, d)
        elif implementation == "mask":
            mask = k.where(k.eq(i[:, None], i), 1.0, 0.0)
            matrix = mask[:, :] * k.ones((n,), dtype=d.dtype) * d
        elif implementation == "outlined":
            matrix = select(d, *indices(d))
        elif implementation == "scatter":
            flat = k.scatter_add(d, i * (int(n) + 1), n=n * n)
            matrix = k.reshape(flat, shape=(n, n))
        elif implementation == "rows":
            rows = k.stack(
                tuple(k.pad(d[j : j + 1], before=j, after=int(n) - 1 - j) for j in range(int(n)))
            )
            matrix = k.scatter_add(rows, i, n=n)
        elif implementation == "basis":
            matrix = k.eye(n=n, dtype=d.dtype)[:, :] * d
        elif implementation == "map":
            matrix = k.map(lambda j: k.where(k.eq(j, i), d, 0.0), i, count=n)
        elif implementation == "scan":
            _, matrix = semiseparable_scan(lambda c, j: (c, k.where(k.eq(j, i), d, 0.0)), i[0], i)
        elif implementation == "carry":
            # The step reads the preceding coordinate only through its carry.
            _, matrix = semiseparable_scan(
                lambda c, j: (j, k.one_hot(c, n=n, dtype=d.dtype) * d),
                k.constant(value=0, dtype=i.dtype),
                i + 1,
            )
        else:
            matrix = k.where(k.eq(i[:, None], i[None, :]), d, 0.0)
        return matrix @ vector

    d = np.arange(1.0, 5.0)
    _check_action(stx.diag(d), action, np.diag(d))


@pytest.mark.parametrize("kind", ["band", "toeplitz", "circulant", "grid"])
def test_coordinate_lags(kind):
    @reduction(Apply)
    def action(a: Toeplitz | Circulant, vector):
        n = a.shape[0]
        i = k.arange(a.column, n=n)
        lag = i[:, None] - i[None, :]
        if kind == "circulant":
            offsets = k.where(lag < 0, lag + int(n), lag)
            matrix = k.gather(a.column, offsets)
        elif kind == "grid":
            # Decode the lag modulo n using the grid coordinate primitive.
            (offsets,) = k.grid_coordinates(lag + int(n), (int(n),))
            matrix = k.gather(a.column, offsets)
        elif kind == "band":
            matrix = k.where(k.abs(lag) <= 1, k.where(k.eq(lag, 0), a.column[0], a.column[1]), 0.0)
        else:
            matrix = k.gather(a.column, k.astype(k.abs(lag), dtype=i.dtype))
        return matrix @ vector

    d = np.arange(1.0, 5.0)
    lag = np.arange(4)[:, None] - np.arange(4)
    if kind in {"circulant", "grid"}:
        _check_action(stx.circulant(d), action, d[lag % 4])
    else:
        if kind == "band":
            d[2:] = 0
        _check_action(stx.toeplitz(d), action, d[np.abs(lag)])


@reduction(Apply)
def streamed_diagonal(a: Diagonal, vector):
    """Stream one row at a time, at higher cost than one small dense action."""
    i = k.arange(a.values, n=a.shape[0])
    products = a.values * vector
    return k.map(lambda j: k.sum(k.where(k.eq(i, j), products, 0.0)), i, count=a.shape[0])


def test_assembled_coordinate_selection_across_answer_boundary():
    @reduction(DiagonalEntries)
    def entries(a: Diagonal, offset):
        return a.values

    @reduction(Apply)
    def action(a: Diagonal, vector):
        i = k.arange(a.values, n=a.shape[0])
        return k.where(k.eq(i[:, None], i), ask(stx.diagonal(a)), 0.0) @ vector

    d = np.arange(1.0, 5.0)
    query = stx.apply(stx.diag(d), d + 1)
    rules = Rules((entries, action))
    np.testing.assert_array_equal(stx.compute(query, rules=rules, limits=FITS), d * (d + 1))
    with pytest.raises(stx.PlanningError, match="max_dense_entries"):
        stx.plan(query, rules=rules, limits=TIGHT)

    for limits, rule in ((FITS, action), (TIGHT, streamed_diagonal)):
        plan = stx.plan(query, rules=rules.extend(streamed_diagonal), limits=limits)
        assert rule in plan.rules_used
        np.testing.assert_array_equal(plan(query), d * (d + 1))


def test_fusion_cannot_assemble_a_coordinate_matrix():
    def group(queries, identify):
        yield queries[0].operator, queries

    @fusion(group)
    def combined(a, queries):
        i = k.arange(a.values, n=a.shape[0])
        matrix = k.where(k.eq(i[:, None], i[None, :]), a.values, 0.0)
        return tuple(matrix @ q.vector for q in queries)

    d = np.arange(1.0, 5.0)
    operator = stx.diag(d)
    queries = tuple(stx.apply(operator, d + j) for j in (1, 2))
    rules = Rules((combined, streamed_diagonal))
    for limits, rule in ((FITS, combined), (TIGHT, streamed_diagonal)):
        plan = stx.plan(queries, rules=rules, limits=limits)
        assert rule in plan.rules_used
        np.testing.assert_array_equal(plan(queries), [d * (d + 1), d * (d + 2)])


def test_square_rhs_stored_matrix_and_permitted_readout():
    @reduction(Apply)
    def action(a: Diagonal, vector):
        i = k.arange(a.values, n=a.shape[0])
        rows = k.scatter_add(vector * a.values[:, None], i, n=a.shape[0])
        return k.where(k.ge(i[:, None], 0), rows, 0.0)

    d = np.arange(1.0, 5.0)
    rhs = np.arange(16.0).reshape(4, 4)
    op = stx.diag(d, stx.positive_definite)
    query = stx.apply(op, rhs)
    np.testing.assert_array_equal(
        stx.compute(query, rules=Rules((action,)), limits=TIGHT), d[:, None] * rhs
    )
    np.testing.assert_array_equal(stx.compute(query, limits=TIGHT), d[:, None] * rhs)
    np.testing.assert_array_equal(stx.to_dense(stx.dense(rhs), limits=TIGHT), rhs)
    np.testing.assert_array_equal(stx.to_dense(op), np.diag(d))


def test_diagonal_eigenbasis_and_verification_fit():
    d = np.arange(1.0, 5.0)
    op = stx.diag(d, stx.positive_definite)
    values, vectors = stx.compute(stx.eigenpairs(op), limits=TIGHT)
    np.testing.assert_allclose(d[:, None] * vectors, vectors * values)


def test_rank_gram_with_same_width_as_the_operator():
    @reduction(Trace)
    def gram(a: Product):
        u = a.factors[0].matrix
        return k.sum(k.diagonal(u.T @ u))

    u = np.arange(16.0).reshape(4, 4)
    query = stx.trace(stx.low_rank(u))
    assert stx.compute(query, rules=Rules((gram,)), limits=TIGHT) == np.sum(u**2)


def test_readout_and_actions_can_share_an_operator():
    d = np.arange(1.0, 5.0)
    op = stx.diag(d)
    x = d + 1
    dense, action, other = stx.compute(
        (stx.linalg.dense_entries(op), stx.apply(op, x), stx.apply(stx.diag(d + 2), x))
    )
    np.testing.assert_array_equal(dense, np.diag(d))
    np.testing.assert_array_equal(action, d * x)
    np.testing.assert_array_equal(other, (d + 2) * x)


def test_scan_keeps_sibling_coordinate_and_rhs_results_separate():
    @reduction(Apply)
    def action(a: Diagonal, vector):
        d, n = a.values, a.shape[0]
        i = k.arange(d, n=n)
        _, _, rhs = semiseparable_scan(
            lambda carry, j, row: (j, k.eq(i, carry), row), i[0], i, vector
        )
        return d[:, None] * rhs

    d = np.arange(1.0, 5.0)
    rhs = np.arange(16.0).reshape(4, 4)
    result = stx.compute(stx.apply(stx.diag(d), rhs), rules=Rules((action,)), limits=TIGHT)
    np.testing.assert_array_equal(result, d[:, None] * rhs)


def test_sorting_coordinate_eigenvectors_is_a_permutation():
    from structax.functions.spectral.queries import Eigenpairs

    @reduction(Eigenpairs)
    def sorted_pairs(a: Diagonal, k, which):
        order = stx.kernels.argsort(a.values)
        eye = stx.kernels.eye(n=a.shape[0], dtype=a.dtype)
        return stx.kernels.gather(a.values, order), stx.kernels.gather(eye, order).T

    d = np.array([3.0, 2.0, 4.0, 1.0])
    query = stx.eigenpairs(stx.diag(d, stx.positive_definite))
    values, vectors = stx.compute(query, rules=Rules((sorted_pairs,)), limits=TIGHT)
    np.testing.assert_array_equal(values, np.sort(d))
    np.testing.assert_array_equal(vectors, np.eye(4)[:, np.argsort(d)])
