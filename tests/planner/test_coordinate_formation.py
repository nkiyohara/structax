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


@pytest.mark.parametrize(
    "kind",
    [
        "triangle",
        "constant_eye",
        "constant_mask",
        "constant_range",
        "prefix",
        "sort",
        "concatenate",
        "stack",
        "einsum",
        "is_zero",
        "component_abs",
        "ldexp",
        "complex",
        "vector_fill",
        "vector_product",
    ],
)
def test_compact_entries_expand_to_a_matrix(kind):
    @reduction(Apply)
    def action(a: Diagonal, vector):
        d, n = a.values, int(a.shape[0])
        i = k.arange(d, n=n)
        if kind == "triangle":
            matrix = k.tril(k.triu(k.broadcast_to(d, shape=(n, n))))
        elif kind in {"constant_eye", "constant_mask"}:
            identity = tuple(tuple(int(j == r) for j in range(n)) for r in range(n))
            if kind == "constant_eye":
                matrix = k.constant(value=identity, dtype=d.dtype) * d
            else:
                matrix = k.where(k.constant(value=identity, dtype=bool), d, 0.0)
        elif kind == "stack":
            matrix = k.stack(
                tuple(k.pad(d[j : j + 1], before=j, after=n - 1 - j) for j in range(n))
            )
        elif kind == "concatenate":
            padded = k.concatenate((d[:, None], k.zeros((n, n), dtype=d.dtype)), axis=1)
            matrix = padded.reshape((n * (n + 1),))[: n * n].reshape((n, n))
        elif kind == "einsum":
            mask = k.astype(k.is_zero(k.astype(i[:, None] - i, dtype=d.dtype)), dtype=d.dtype)[
                None, :, :
            ]
            matrix = k.einsum(mask, d, subscripts="bij,j->ij")
        else:
            if kind == "constant_range":
                i = k.constant(value=tuple(range(n)), dtype="index")
            elif kind == "prefix":
                i = k.prefix_sum(k.ones((n,), dtype="index"))
            elif kind == "sort":
                i = k.sort(i[::-1])
            delta = k.astype(i[:, None] - i, dtype=d.dtype)
            if kind == "is_zero":
                mask = k.is_zero(delta)
            elif kind == "component_abs":
                mask = k.eq(k.component_abs(delta), 0)
            elif kind == "ldexp":
                mask = k.eq(k.ldexp(delta, i), 0)
            elif kind == "complex":
                mask = k.eq(k.complex(delta, delta), 0)
            else:
                mask = k.eq(i[:, None], i)
            if kind == "vector_product":
                return k.sum(k.where(mask, d * vector, 0.0), axis=1)
            fill = 0 * vector[0] if kind == "vector_fill" else 0.0
            matrix = k.where(mask, d, fill)
        return matrix @ vector

    d = np.arange(1.0, 5.0)
    _check_action(stx.diag(d), action, np.diag(d))


@pytest.mark.parametrize("scalars", [False, True])
def test_stacked_circulant_columns(scalars):
    @reduction(Apply)
    def action(a: Circulant, vector):
        d, n = a.column, int(a.shape[0])

        def column(j):
            if scalars:
                return k.stack(tuple(d[(i - j) % n] for i in range(n)))
            return k.concatenate((d[n - j :], d[: n - j]))

        return k.stack(tuple(column(j) for j in range(n)), axis=1) @ vector

    d = np.arange(1.0, 5.0)
    _check_action(stx.circulant(d), action, d[np.arange(4)[:, None] - np.arange(4)])


def test_fft_of_basis_forms_all_circulant_columns():
    @reduction(Apply)
    def action(a: Circulant, vector):
        n = int(a.shape[0])
        basis = k.eye(n=n, dtype=a.dtype)
        spectrum = k.fft(a.column)[:, None] * k.fft(basis)
        matrix = n**0.5 * k.real(k.fft(spectrum, inverse=True))
        return matrix @ vector

    d = np.arange(1.0, 5.0)
    _check_action(stx.circulant(d), action, d[np.arange(4)[:, None] - np.arange(4)])


def test_assembled_kronecker_factor_obeys_its_own_limit():
    from structax.operators import Kronecker

    @reduction(DiagonalEntries)
    def entries(a: Diagonal, offset):
        return a.values

    @reduction(Apply)
    def action(a: Kronecker, vector):
        left, right = a.factors
        n, m = left.shape[0], right.shape[0]
        i = k.arange(n=n)
        matrix = k.where(k.eq(i[:, None], i), ask(stx.diagonal(left)), 0.0)
        return (matrix @ (vector.reshape((n, m)) * right.values)).reshape((n * m,))

    d, e = np.arange(1.0, 5.0), np.array([2.0, 3.0])
    x = np.arange(8.0)
    query = stx.apply(stx.kron(stx.diag(d), stx.diag(e)), x)
    rules = Rules((entries, action))
    expected = np.kron(d, e) * x
    np.testing.assert_array_equal(stx.compute(query, rules=rules, limits=FITS), expected)
    with pytest.raises(stx.PlanningError, match="16 entries"):
        stx.plan(query, rules=rules, limits=TIGHT)
    np.testing.assert_array_equal(stx.compute(query, limits=TIGHT), expected)


ZERO = stx.Limits(max_dense_entries=0)


@pytest.mark.parametrize("positive", [False, True])
@pytest.mark.parametrize("loops", [None, 1])
def test_inverse_kronecker_diagonal_with_equal_factor_sizes(positive, loops):
    n = 6
    d = np.arange(1.0, n + 1)
    matrix = np.diag(d) + 0.25 * np.eye(n, k=1)
    if positive:
        matrix += 0.25 * np.eye(n, k=-1)
    a = stx.dense(matrix, stx.positive_definite) if positive else stx.dense(matrix)
    query = stx.diagonal(stx.inv(stx.kron(a, stx.diag(d))))
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0, max_column_loops=loops))
    rules = {rule.name for rule in plan.rules_used}
    assert "diagonal_kron" in rules
    assert ("cholesky" if positive else "lu") in rules
    np.testing.assert_allclose(plan(query), np.kron(np.diag(np.linalg.inv(matrix)), 1 / d))


def test_stored_unit_triangle_supports_masking_and_eigenvectors():
    a = stx.triangular(np.array([[8.0, 3.0], [0.0, 5.0]]), unit=True)
    np.testing.assert_allclose(stx.compute(stx.norm(a), limits=ZERO), np.sqrt(2))
    values, vectors = stx.compute(stx.eigenpairs(a), limits=ZERO)
    np.testing.assert_allclose(values, 1)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=0), 1)


def test_shifted_single_hierarchical_leaf():
    from structax.families.hierarchical import hodlr

    matrix = np.eye(3) + np.ones((3, 3))
    a = hodlr((matrix,), (), stx.positive_definite)
    shifted = stx.assume(a + stx.diag(np.ones(3)), stx.positive_definite)
    y = np.arange(1.0, 4.0)
    result = stx.compute(stx.solve(shifted, y), limits=ZERO)
    np.testing.assert_allclose(result, np.linalg.solve(matrix + np.eye(3), y))


@pytest.mark.parametrize("op", [stx.block_diag, stx.kron])
@pytest.mark.parametrize("mixed", [False, True])
def test_composite_eigenvectors_fit_default_limits(op, mixed):
    matrix = np.array([[2.0, 1.0], [1.0, 4.0]])
    dense = stx.dense(matrix, stx.hermitian)
    d = np.array([2.0, 3.0])
    diagonal = stx.diag(d, stx.positive_definite)
    if op is stx.block_diag:
        a = op(diagonal if mixed else dense, dense)
        ref = np.block(
            [
                [np.diag(d) if mixed else matrix, np.zeros_like(matrix)],
                [np.zeros_like(matrix), matrix],
            ]
        )
    else:
        a = op(dense, diagonal if mixed else dense)
        ref = np.kron(matrix, np.diag(d) if mixed else matrix)
    values, vectors = stx.compute(stx.eigenpairs(a))
    np.testing.assert_allclose(ref @ vectors, vectors * values, atol=1e-12)
    np.testing.assert_allclose(vectors.T @ vectors, np.eye(4), atol=1e-12)


@pytest.mark.parametrize("kind", ["solve", "sum", "quadratic"])
def test_readout_with_related_operator(kind):
    d = np.arange(1.0, 5.0)
    y = d + 1
    diagonal = stx.diag(d, stx.positive_definite)
    column = 0.5 ** np.arange(4)
    toeplitz = stx.toeplitz(column, stx.positive_definite)
    matrix = column[np.abs(np.arange(4)[:, None] - np.arange(4))]
    if kind == "solve":
        query, expected = stx.solve(diagonal, y), y / d
    elif kind == "sum":
        query, expected = stx.apply(diagonal + toeplitz, y), d * y + matrix @ y
    else:
        query = stx.quadratic_form(stx.inv(toeplitz), y)
        expected = y @ np.linalg.solve(matrix, y)
    readout = stx.linalg.dense_entries(toeplitz if kind == "quadratic" else diagonal)
    dense, value = stx.compute((readout, query))
    np.testing.assert_allclose(dense, matrix if kind == "quadratic" else np.diag(d))
    np.testing.assert_allclose(value, expected)


@pytest.mark.parametrize("function, scalar", [(stx.expm, np.exp), (stx.linalg.sqrtm, np.sqrt)])
def test_stored_dense_function_action(function, scalar):
    matrix = np.array([[2.0, 1.0], [1.0, 2.0]])
    x = np.array([1.0, 1.0])
    result = stx.compute(stx.apply(function(stx.dense(matrix)), x), limits=ZERO)
    np.testing.assert_allclose(result, scalar(3.0) * x)


def test_reshaped_kronecker_rhs_is_not_a_factor():
    d = np.arange(1.0, 5.0)
    a = stx.diag(d)
    x = np.arange(16.0)
    y = stx.compute(stx.apply(stx.kron(a, a), x), limits=TIGHT)
    np.testing.assert_array_equal(y, np.kron(d, d) * x)


def test_readout_allows_only_its_own_assembly():
    from structax.queries import DenseEntries

    @k.subprogram
    def matrix(d):
        return k.diag(d)

    @reduction(DenseEntries)
    def readout(a: Diagonal):
        return matrix(a.values)

    @reduction(Apply)
    def duplicate(a: Diagonal, vector):
        i = k.arange(n=a.shape[0])
        return k.where(k.eq(i[:, None], i), a.values, 0.0) @ vector

    d = np.arange(1.0, 5.0)
    a = stx.diag(d)
    queries = stx.linalg.dense_entries(a), stx.apply(a, d + 1)
    dense, product = stx.compute(queries, rules=Rules((readout, streamed_diagonal)))
    np.testing.assert_array_equal(dense, np.diag(d))
    np.testing.assert_array_equal(product, d * (d + 1))
    with pytest.raises(stx.PlanningError, match="max_dense_entries"):
        stx.plan(queries, rules=Rules((readout, duplicate)))


def test_matrix_rhs_scalar_fill_does_not_exempt_compact_assembly():
    @reduction(Apply)
    def action(a: Diagonal, vector):
        i = k.arange(n=a.shape[0])
        return k.where(k.eq(i[:, None], i), a.values, 0 * vector[0, 0]) @ vector

    d = np.arange(1.0, 5.0)
    x = np.arange(16.0).reshape(4, 4)
    query = stx.apply(stx.diag(d), x)
    rules = Rules((action,))
    np.testing.assert_array_equal(stx.compute(query, rules=rules, limits=FITS), d[:, None] * x)
    with pytest.raises(stx.PlanningError, match="max_dense_entries"):
        stx.plan(query, rules=rules, limits=TIGHT)


def test_saved_joint_readout_keeps_its_allowance(tmp_path):
    d = np.arange(1.0, 5.0)
    a = stx.diag(d, stx.positive_definite)
    queries = stx.linalg.dense_entries(a), stx.solve(a, d + 1)
    path = tmp_path / "joint.json"
    stx.serialization.save_plan(stx.plan(queries), path)
    dense, solution = stx.serialization.load_plan(path)(queries)
    np.testing.assert_array_equal(dense, np.diag(d))
    np.testing.assert_allclose(solution, (d + 1) / d)


@pytest.mark.parametrize("mask_only", [False, True])
def test_singleton_wrapped_coefficient_contracted_to_a_vector(mask_only):
    @reduction(Apply)
    def action(a: Diagonal, vector):
        d = a.values
        i = k.arange(d, n=a.shape[0])
        mask = k.eq(i[None, :, None], i[None, None, :])
        if mask_only:
            return k.einsum(k.astype(mask, dtype=d.dtype), d * vector, subscripts="bij,j->i")
        matrix = k.where(mask, d, 0.0)
        return k.einsum(matrix, vector, subscripts="bij,j->i")

    d = np.arange(1.0, 5.0)
    _check_action(stx.diag(d), action, np.diag(d))


def _positive_band(n):
    offsets = (-2, -1, 0, 1, 2)
    bands = tuple(np.full(n - abs(j), 4.0 if j == 0 else 0.25) for j in offsets)
    a = stx.banded(bands, offsets, stx.positive_definite)
    return a, sum(np.diag(b, j) for b, j in zip(bands, offsets, strict=True))


@pytest.mark.parametrize("limit", [None, 0])
@pytest.mark.parametrize("method", [stx.methods.ArnoldiFunction, stx.methods.LanczosFunction])
@pytest.mark.parametrize("function, scalar", [(stx.expm, np.exp), (stx.linalg.sqrtm, np.sqrt)])
def test_full_krylov_basis_is_not_a_coefficient(limit, method, function, scalar):
    n = 6
    a, dense = _positive_band(n)
    y = np.arange(1.0, n + 1)
    query = stx.apply(function(a), y, method=method(num_steps=n))
    values, vectors = np.linalg.eigh(dense)
    result = stx.compute(query, limits=stx.Limits(max_dense_entries=limit))
    np.testing.assert_allclose(result, vectors @ (scalar(values) * (vectors.T @ y)), rtol=1e-9)


def test_square_band_storage_preserves_spectrum_and_cholesky():
    a, dense = _positive_band(3)
    values = stx.compute(stx.eigvals(a), limits=ZERO)
    np.testing.assert_allclose(np.sort(values), np.linalg.eigvalsh(dense))
    query = stx.solve(a, np.arange(3.0))
    plan = stx.plan(query, limits=ZERO)
    assert "banded_cholesky" in {rule.name for rule in plan.rules_used}
    np.testing.assert_allclose(plan(query), np.linalg.solve(dense, np.arange(3.0)))


@pytest.mark.parametrize("n", [12, 100])
@pytest.mark.parametrize("kind", ["solve", "shifted", "logdet"])
def test_selected_columns_are_not_a_dense_selection(n, kind):
    indices = np.array([0, 2, n - 1])
    selection = stx.selection(indices, n, distinct=True)
    column = 0.5 ** np.arange(n)
    a = stx.toeplitz(column, stx.positive_definite)
    selected = selection @ a @ selection.H
    ref = column[np.abs(indices[:, None] - indices)]
    if kind == "shifted":
        selected = selected + 0.1 * stx.identity(3)
        ref += 0.1 * np.eye(3)
    y = np.arange(3.0)
    query = stx.logdet(selected) if kind == "logdet" else stx.solve(selected, y)
    expected = np.linalg.slogdet(ref)[1] if kind == "logdet" else np.linalg.solve(ref, y)
    np.testing.assert_allclose(stx.compute(query), expected, atol=1e-12)


def test_compact_product_is_charged_only_on_the_operator_axes():
    @reduction(Trace)
    def product(a: Product):
        u = a.factors[0].matrix
        return k.sum(k.diagonal(u @ u.T))

    u = np.arange(8.0).reshape(4, 2)
    query = stx.trace(stx.low_rank(u))
    rules = Rules((product,))
    assert stx.compute(query, rules=rules, limits=FITS) == np.sum(u**2)
    with pytest.raises(stx.PlanningError, match="max_dense_entries"):
        stx.plan(query, rules=rules, limits=TIGHT)


@pytest.mark.parametrize(
    "kind", ["scale", "left", "right", "einsum", "slices", "outer", "broadcast"]
)
def test_weighted_thin_factors_reconstruct_the_coefficient(kind):
    @reduction(Apply)
    def action(a: Product, vector):
        first, weights, last = a.factors
        u, s, v = first.matrix, weights.values, last.matrix
        if kind == "scale":
            matrix = (u * 2) @ v
        elif kind == "left":
            matrix = (u * s) @ v
        elif kind == "right":
            matrix = u @ (s[:, None] * v)
        elif kind == "einsum":
            matrix = k.einsum(u, s, v, subscripts="ir,r,rj->ij")
        elif kind == "slices":
            matrix = (u[:, :1] * s[:1]) @ v[:1] + (u[:, 1:] * s[1:]) @ v[1:]
        elif kind == "outer":
            matrix = sum(k.outer(u[:, j] * s[j], v[j]) for j in range(2))
        else:
            matrix = k.sum(u[:, :, None] * s[None, :, None] * v[None, :, :], axis=1)
        return matrix @ vector

    u = np.arange(8.0).reshape(4, 2)
    v = np.arange(8.0).reshape(2, 4)
    s = np.array([2.0, 2.0 if kind == "scale" else 3.0])
    _check_action(stx.dense(u) @ stx.diag(s) @ stx.dense(v), action, (u * s) @ v)


@pytest.mark.parametrize("literal", [False, True])
@pytest.mark.parametrize("flat", [False, True])
def test_indexed_entries_keep_their_positions(literal, flat):
    @reduction(Apply)
    def action(a: Toeplitz, vector):
        d, n = a.column, int(a.shape[0])
        if literal:
            indices = tuple(tuple(abs(j - i) for i in range(n)) for j in range(n))
            values = tuple(x for row in indices for x in row) if flat else indices
            offsets = k.constant(value=values, dtype="index")
        else:
            i = k.arange(d, n=n)
            offsets = k.astype(k.abs(i[:, None] - i), dtype=i.dtype)
            if flat:
                offsets = offsets.reshape((n * n,))
        return k.gather(d, offsets).reshape((n, n)) @ vector

    d = np.arange(1.0, 5.0)
    _check_action(stx.toeplitz(d), action, d[np.abs(np.arange(4)[:, None] - np.arange(4))])


@pytest.mark.parametrize(
    "kind",
    [
        "constant",
        "view",
        "tent",
        "stack",
        "concatenate",
        "outer",
        "sum",
        "loop",
        "mask_sum",
        "column_loop",
        "flat_mask",
        "flat_constant",
        "stack_columns",
    ],
)
def test_basis_constructions_keep_their_positions(kind):
    @reduction(Apply)
    def action(a: Diagonal, vector):
        d, n = a.values, int(a.shape[0])
        i = k.arange(d, n=n)
        if kind in {"constant", "view"}:
            if kind == "constant":
                rows = tuple(tuple(int(j == r) for j in range(n)) for r in range(n))
                mask = k.constant(value=(rows,), dtype=d.dtype)
            else:
                mask = k.eye(n=n, dtype=d.dtype)[None, :, :]
            return k.einsum(mask, d * vector, subscripts="bij,j->i")
        if kind == "tent":
            matrix = k.maximum(1.0 - k.astype(k.abs(i[:, None] - i), dtype=d.dtype), 0.0) * d
        elif kind == "flat_constant":
            mask = k.constant(
                value=tuple(int(j % (n + 1) == 0) for j in range(n * n)), dtype="index"
            )
            matrix = k.where(k.eq(mask.reshape((n, n)), 1), d, 0.0)
        elif kind == "flat_mask":
            mask = k.eq(i[:, None], i).reshape((n * n,))
            matrix = k.where(mask.reshape((n, n)), d, 0.0)
        elif kind in {"stack", "concatenate", "stack_columns"}:
            rows = tuple(k.where(k.eq(i, j), d, 0.0) for j in range(n))
            if kind == "stack":
                matrix = k.stack(rows)
            elif kind == "stack_columns":
                matrix = k.stack(rows, axis=1)
            else:
                matrix = k.concatenate(tuple(row[None, :] for row in rows))
        else:
            eye = k.eye(n=n, dtype=d.dtype)
            if kind == "outer":
                matrix = sum(k.outer(eye[j], eye[j] * d) for j in range(n))
            elif kind == "sum":
                matrix = k.sum(eye[:, :, None] * eye[:, None, :] * d, axis=0)
            elif kind == "mask_sum":
                matrix = k.sum(eye[:, :, None] * eye[:, None, :], axis=0) * d
            elif kind == "column_loop":

                def add_column(j, acc):
                    return acc + k.outer(k.where(k.eq(i, j), d, 0.0), eye[j])

                matrix = k.fori_loop(0, n, add_column, k.zeros((n, n), dtype=d.dtype))
            else:
                matrix = k.fori_loop(
                    0,
                    n,
                    lambda j, acc: acc + k.outer(eye[j], eye[j] * d),
                    k.zeros((n, n), dtype=d.dtype),
                )
        return matrix @ vector

    d = np.arange(1.0, 5.0)
    _check_action(stx.diag(d), action, np.diag(d))


def test_exponential_lag_matrix():
    @reduction(Apply)
    def action(a: Toeplitz, vector):
        i = k.arange(a.column, n=a.shape[0])
        distance = k.astype(k.abs(i[:, None] - i), dtype=a.dtype)
        return (a.column[0] * k.exp(-distance)) @ vector

    d = 2 * np.exp(-np.arange(4.0))
    _check_action(stx.toeplitz(d), action, d[np.abs(np.arange(4)[:, None] - np.arange(4))])


@pytest.mark.parametrize("n", [3, 6, 12])
def test_composite_readout_and_streamed_kronecker_norm(n):
    d = np.arange(1.0, n + 1)
    column = 0.5 ** np.arange(n)
    diagonal, toeplitz = stx.diag(d), stx.toeplitz(column)
    t = column[np.abs(np.arange(n)[:, None] - np.arange(n))]
    entries = stx.compute(stx.linalg.dense_entries(diagonal @ toeplitz))
    np.testing.assert_allclose(entries, d[:, None] * t)
    norm = stx.compute(stx.norm(stx.kron_sum(toeplitz, diagonal)), limits=ZERO)
    np.testing.assert_allclose(
        norm, np.linalg.norm(np.kron(t, np.eye(n)) + np.kron(np.eye(n), np.diag(d)))
    )


def test_shrinking_gather_from_padded_entries_still_forms_a_matrix():
    @reduction(Apply)
    def action(a: Diagonal, vector):
        d, n = a.values, int(a.shape[0])
        i = k.arange(d, n=n)
        padded = k.pad(d, after=3 * n * n)
        index = k.where(k.eq(i[:, None], i), i, n)
        offsets = k.stack((index, index + n), axis=2)
        return k.sum(k.gather(padded, offsets), axis=2) @ vector

    d = np.arange(1.0, 5.0)
    _check_action(stx.diag(d), action, np.diag(d))


def test_woodbury_core_streams_implicit_jacobian_columns():
    weights = np.arange(8.0) / 8
    matrix = np.repeat(np.eye(2), 4, axis=1) * weights
    jacobian = stx.linear(
        lambda x, w: (w * x).reshape(2, 4).sum(axis=1),
        matrix.shape,
        matrix.dtype,
        adjoint=lambda y, w: np.repeat(y, 4) * w,
        inputs=(weights,),
    )
    h = stx.curvature.gauss_newton(jacobian, damping=1.0)
    y = np.arange(8.0)
    query = stx.solve(h, y)
    with pytest.raises(stx.PlanningError, match="max_dense_entries"):
        stx.plan(query, limits=ZERO)
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=4))
    np.testing.assert_allclose(plan(query), np.linalg.solve(np.eye(8) + matrix.T @ matrix, y))
