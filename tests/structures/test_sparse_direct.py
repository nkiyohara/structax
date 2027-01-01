from dataclasses import replace
from fractions import Fraction
from importlib import import_module

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from support.arrays import to_backend_array, to_host_array
from support.cases import representative_cases

import structax as stx
from structax.families.sparse import direct as sparse_direct
from structax.families.sparse.direct import (
    SparseOrdering,
    SparseTriangular,
    analyze_sparse,
    inertia,
    rules,
    selected_inverse_entries,
    static_sparse,
)
from structax.sparsity import update_sparse_cholesky

LIMITS = stx.Limits(max_dense_entries=0)

RULES = stx.api.default_rules.extend(*(rule for rule in rules if rule not in stx.api.default_rules))


@pytest.fixture(autouse=False)
def sparse_solvable_shape(monkeypatch):
    # Standalone lane wiring. The Wave Gate adds SparseTriangular to _solvable.
    forms = stx.rules.forms
    lower = SparseTriangular(np.ones(1), (0,), (0,), (1, 1))
    if forms.solvable.parts(lower) is None:
        original = forms._solvable

        def solvable(a):
            return (a,) if isinstance(a, SparseTriangular) else original(a)

        monkeypatch.setattr(forms, "_solvable", solvable)
        monkeypatch.setattr(forms, "solvable", replace(forms.solvable, parts=solvable))


def _plan(query, limits=LIMITS):
    return stx.plan(query, rules=RULES, limits=limits)


def _answer(query, limits=LIMITS):
    return _plan(query, limits).results(query)


def _reference(a, *properties, **kwargs):
    rows, cols = np.nonzero(a)
    return static_sparse(a[rows, cols], rows, cols, a.shape, *properties, **kwargs)


def _grid(width):
    n = width**2
    matrix = 5 * np.eye(n, dtype=np.float32)
    for i in range(n):
        if i % width:
            matrix[i, i - 1] = matrix[i - 1, i] = -1
        if i >= width:
            matrix[i, i - width] = matrix[i - width, i] = -1
    return matrix


def _factor_pattern_reference(matrix, permutation):
    pattern = matrix[np.ix_(permutation, permutation)] != 0
    parent, filled = [], []
    for j in range(len(matrix)):
        later = np.flatnonzero(pattern[j + 1 :, j]) + j + 1
        parent.append(int(later[0]) if later.size else -1)
        filled.extend((int(i), j) for i in (j, *later))
        pattern[np.ix_(later, later)] = True
    return tuple(parent), tuple(filled)


@pytest.mark.usefixtures("sparse_solvable_shape")
@pytest.mark.parametrize("width", [6, 8])
def test_ordering_and_elimination_tree(width):
    matrix = _grid(width)
    counts = {}
    for order in SparseOrdering:
        a = _reference(matrix, stx.positive_definite, ordering=order)
        analysis = analyze_sparse(a)
        assert sorted(analysis.permutation) == list(range(len(matrix)))
        if order is SparseOrdering.NATURAL:
            assert analysis.permutation == tuple(range(len(matrix)))
        parent, filled = _factor_pattern_reference(matrix, analysis.permutation)
        assert analysis.parent == parent
        assert tuple(zip(analysis.rows, analysis.cols, strict=True)) == filled
        assert analysis.nnz == analysis.column_ptr[-1] == len(filled)
        counts[order] = analysis.nnz

    assert counts["amd"] < counts["natural"]
    assert counts["nested_dissection"] < counts["natural"]


@pytest.mark.usefixtures("sparse_solvable_shape")
@pytest.mark.parametrize(
    "n",
    [
        1000,
        pytest.param(2000, marks=pytest.mark.slow),
        pytest.param(4000, marks=pytest.mark.slow),
        pytest.param(8000, marks=pytest.mark.slow),
    ],
)
def test_nested_dissection_diagonal_pattern(n, monkeypatch):
    scanned = 0

    def count_minimum(*args, **kwargs):
        nonlocal scanned
        if len(args) == 1 and isinstance(args[0], set):
            scanned += len(args[0])
        return min(*args, **kwargs)

    # Count the repeated minimum searches directly to avoid a wall-clock threshold.
    monkeypatch.setattr(sparse_direct.analysis, "min", count_minimum, raising=False)
    # A repeated search in the actual recursive routine must reach this counter.
    assert sparse_direct.analysis.min({1, 2}) == 1
    assert scanned == 2
    scanned = 0
    a = stx.sparsity.static_sparse(
        np.ones(n), range(n), range(n), (n, n), ordering="nested_dissection"
    )
    analysis = stx.sparsity.analyze_sparse(a)
    assert analysis.permutation == tuple(range(n))
    assert analysis.nnz == n
    assert scanned <= n


@pytest.mark.usefixtures("sparse_solvable_shape")
def test_fill_limit_refuses_planning():
    matrix = _grid(4)
    a = _reference(matrix, stx.positive_definite, ordering="natural")
    nnz = analyze_sparse(a).nnz
    a = replace(a, max_nnz=nnz - 1)
    with pytest.raises(stx.PlanningError) as error:
        _plan(stx.solve(a, np.ones(len(matrix), dtype=np.float32)))
    assert any(
        f"nnz(L)={nnz}, max_nnz={nnz - 1}" in attempt["reason"]
        for attempt in error.value.details()["attempts"]
    )
    small = _reference(np.array([[2.0, 1.0], [1.0, 2.0]], np.float32), stx.positive_definite)
    with pytest.raises(stx.PlanningError, match="stored_entries"):
        _plan(stx.solve(small, jnp.ones(2)), stx.Limits(max_dense_entries=0, max_stored_entries=1))


@pytest.mark.usefixtures("sparse_solvable_shape")
def test_static_coordinates_and_orientation():
    values = jnp.array([2j, 1, 4, -1j], dtype=jnp.complex64)
    a = static_sparse(values, (1, 0, 1, 1), (2, 0, 1, 2), (2, 3))
    assert a.rows == (0, 1, 1) and a.cols == (0, 1, 2)
    leaves = jax.tree.leaves(a)
    assert len(leaves) == 1 and leaves[0] is values
    expected = np.array([[1, 0, 0], [0, 4, 1j]])
    for op, matrix in [(a, expected), (a.T, expected.T), (a.H, expected.conj().T)]:
        rhs = jnp.ones((op.shape[1], 2), dtype=jnp.complex64)
        np.testing.assert_allclose(jax.jit(lambda m, x: m.matvec(x))(op, rhs), matrix @ rhs)
        np.testing.assert_allclose(op.to_sparse().matvec(rhs), matrix @ rhs)
        np.testing.assert_allclose(_answer(stx.diagonal(op, 1)).value, np.diag(matrix, 1))
        assert float(op.norm_bound()) >= np.linalg.norm(matrix, 2) - 1e-6
    square = static_sparse(jnp.array([2.0, 3.0, 4.0]), (0, 1, 1), (0, 0, 1), (2, 2))
    assert _answer(stx.trace(square)).value == 6
    with pytest.raises(ValueError, match="outside"):
        static_sparse([1.0], [2], [0], (2, 2))


@pytest.mark.usefixtures("sparse_solvable_shape")
def test_static_sparse_duplicate_narrow_integers():
    with jax.enable_x64():
        values = jnp.array([100, 100], dtype=jnp.int8)
        coords = (0, 0)
        a = static_sparse(values, coords, coords, (1, 1))
        x = jnp.ones(1, dtype=jnp.float64)
        answer = stx.results(a @ x)
        adjoint = stx.results(a.H @ x)
        for result in (answer, adjoint):
            assert result.ok
            assert result.value.dtype == np.float64
            np.testing.assert_array_equal(result.value, [200.0])
        assert a.norm_bound() >= 200
        np.testing.assert_array_equal(a.to_sparse().matvec(x), [200.0])
        solved = _answer(stx.solve(stx.assume(a, stx.positive_definite), x))
        assert solved.ok
        np.testing.assert_allclose(solved.value, [1 / 200], atol=0, rtol=1e-14)


def _cycle(dtype):
    return np.array([[5, 1, 0, 1], [1, 4, 1, 0], [0, 1, 6, 2], [1, 0, 2, 5]], dtype=dtype)


@pytest.mark.slow
@pytest.mark.usefixtures("sparse_solvable_shape")
@pytest.mark.parametrize("complex_", [False, True])
def test_spd_solve_determinants_and_selected_inverse(complex_):
    matrix = _cycle(np.complex64 if complex_ else np.float32)
    if complex_:
        matrix[0, 1], matrix[1, 0] = 1 + 0.5j, 1 - 0.5j
        matrix[3, 2], matrix[2, 3] = 2 + 0.3j, 2 - 0.3j
    # This ordering makes the coordinate (3, 1) a fill entry.
    a = _reference(matrix, stx.positive_definite, ordering="natural")
    b = jnp.arange(8, dtype=jnp.float32).reshape((4, 2))
    coords = ((0, 3, 1), (1, 1, 3))
    queries = (
        stx.solve(a, b),
        stx.logdet(a),
        stx.slogdet(a),
        stx.diagonal(stx.inv(a)),
        selected_inverse_entries(a, *coords),
        inertia(a),
    )
    plan = _plan(queries)
    results = plan.results(queries)
    for result in results:
        assert result.ok, result
    x, log, slog, diagonal, entries, counts = (r.value for r in results)
    inverse = np.linalg.inv(matrix)
    np.testing.assert_allclose(x, np.linalg.solve(matrix, b), rtol=2e-6, atol=2e-7)
    np.testing.assert_allclose(log, np.linalg.slogdet(matrix).logabsdet, rtol=2e-6)
    np.testing.assert_allclose(slog[0], 1)
    np.testing.assert_allclose(slog[1], log, rtol=2e-6)
    np.testing.assert_allclose(diagonal, np.diag(inverse), rtol=2e-6)
    np.testing.assert_allclose(entries, inverse[coords], rtol=2e-6)
    np.testing.assert_array_equal(counts, [4, 0, 0])
    assert "sparse_cholesky" in plan.explain()
    assert "selected_inverse_diagonal" in plan.explain()
    assert any(prop == stx.positive_definite for _, prop in plan.verified)
    assert np.max(results[0].diagnostics.backward_error) < 1e-6
    with pytest.raises(stx.PlanningError, match="outside the filled pattern"):
        _plan(selected_inverse_entries(a, [0], [2]))


@pytest.mark.slow
@pytest.mark.usefixtures("sparse_solvable_shape")
@pytest.mark.parametrize("ordering", ["amd", "nested_dissection"])
def test_permuted_solve_and_selected_inverse(ordering):
    matrix = _grid(3)
    a = _reference(matrix, stx.positive_definite, ordering=ordering)
    symbolic = analyze_sparse(a)
    assert symbolic.permutation != tuple(range(len(matrix)))
    r, c = (tuple(symbolic.permutation[i] for i in axis) for axis in (symbolic.rows, symbolic.cols))
    b = np.arange(len(matrix), dtype=np.float32)
    queries = stx.solve(a, b), stx.diagonal(stx.inv(a)), selected_inverse_entries(a, r, c)
    solution, diagonal, selected = _answer(queries)
    reference = np.linalg.inv(matrix)
    assert solution.ok and diagonal.ok and selected.ok
    np.testing.assert_allclose(solution.value, reference @ b, rtol=2e-6)
    np.testing.assert_allclose(diagonal.value, np.diag(reference), rtol=2e-6)
    np.testing.assert_allclose(selected.value, reference[r, c], rtol=3e-6)


@pytest.mark.usefixtures("sparse_solvable_shape")
@pytest.mark.parametrize("properties", [(stx.positive_definite,), (stx.hermitian,)])
def test_samples_for_coefficient_and_inverse(properties):
    matrix = np.array([[3.0, 1.0], [1.0, 5.0]], dtype=np.float32)
    a = _reference(matrix, *properties, ordering="natural")
    key = jax.random.key(37)
    queries = stx.sample(a, key, num_samples=8), stx.sample(stx.inv(a), key, num_samples=8)
    draws = jax.random.normal(key, (2, 8), dtype=matrix.dtype)
    factor = np.linalg.cholesky(matrix)
    forward, inverse = _answer(queries)
    assert forward.ok and inverse.ok
    np.testing.assert_allclose(forward.value, factor @ draws, rtol=2e-6, atol=2e-7)
    np.testing.assert_allclose(
        inverse.value, np.linalg.solve(factor.T, draws), rtol=2e-6, atol=2e-7
    )


@pytest.mark.usefixtures("sparse_solvable_shape")
def test_sqd_ldlt_and_breakdown():
    matrix = np.array([[2.0, 1.0], [1.0, -3.0]], dtype=np.float32)
    a = _reference(matrix, stx.hermitian)
    b = jnp.array([3.0, 5.0])
    queries = stx.solve(a, b), stx.slogdet(a), stx.diagonal(stx.inv(a)), inertia(a)
    plan = _plan(queries)
    solution, determinant, diagonal, counts = plan.results(queries)
    assert all(result.ok for result in (solution, determinant, diagonal, counts))
    np.testing.assert_allclose(solution.value, np.linalg.solve(matrix, b), rtol=2e-6)
    np.testing.assert_allclose(determinant.value, np.linalg.slogdet(matrix), rtol=2e-6)
    np.testing.assert_allclose(diagonal.value, np.diag(np.linalg.inv(matrix)), rtol=2e-6)
    np.testing.assert_array_equal(counts.value, [1, 1, 0])
    assert "sparse_ldlt" in plan.explain()

    broken = (
        (_reference(matrix, stx.positive_definite), stx.Status.VIOLATED),
        (_reference(np.ones((2, 2), np.float32), stx.hermitian), stx.Status.UNRESOLVED),
        (
            _reference(np.array([[0.0, 1.0], [1.0, 0.0]], np.float32), stx.hermitian),
            stx.Status.UNRESOLVED,
        ),
        (
            _reference(np.array([[2.0, 1.0], [0.0, 2.0]], np.float32), stx.hermitian),
            stx.Status.VIOLATED,
        ),
    )
    for coefficient, status in broken:
        result = _answer(stx.solve(coefficient, b))
        assert int(result.status) == status
        assert np.isnan(result.value).all()


@pytest.mark.usefixtures("sparse_solvable_shape")
def test_triangular_orientation():
    matrix = np.array([[2.0, 0, 0], [1j, 4.0, 0], [0, 2j, 3.0]], np.complex64)
    rows, cols = np.nonzero(matrix)
    a = SparseTriangular(
        jnp.asarray(matrix[rows, cols]), tuple(map(int, rows)), tuple(map(int, cols)), (3, 3)
    )
    x = jnp.ones((3, 2), dtype=jnp.complex64)
    for op, expected in (
        (a, matrix),
        (a.H, matrix.conj().T),
        (a.T, matrix.T),
        (a.conj(), matrix.conj()),
    ):
        result = _answer(stx.solve(op, x))
        assert result.ok
        np.testing.assert_allclose(result.value, np.linalg.solve(expected, x), rtol=1e-6)


@pytest.mark.usefixtures("sparse_solvable_shape")
def test_bordering_and_woodbury():
    matrix = _cycle(np.float32)
    a = _reference(matrix, stx.positive_definite)
    u = np.array([[1.0], [0.0], [0.0], [2.0]], dtype=np.float32)
    b = stx.dense(u)
    c = stx.diag(np.array([3.0], dtype=np.float32))
    block = stx.block(((a, b), (b.H, c)))
    bordered = np.block([[matrix, u], [u.T, np.array([[3.0]], dtype=np.float32)]])
    rhs = jnp.arange(5, dtype=jnp.float32)
    query = stx.solve(block, rhs)
    plan = _plan(query, stx.Limits(max_dense_entries=1))
    result = plan.results(query)
    assert result.ok and "eliminate_block" in plan.explain()
    np.testing.assert_allclose(result.value, np.linalg.solve(bordered, rhs), rtol=2e-6, atol=2e-7)

    update = stx.low_rank(u)
    queries = stx.solve(a, rhs[:4]), stx.solve(a + update, rhs[:4])
    plan = _plan(queries, stx.Limits(max_dense_entries=1))
    base, updated = plan.results(queries)
    reference = np.linalg.solve(matrix + u @ u.T, rhs[:4])
    assert base.ok and updated.ok and "woodbury" in plan.explain()
    assert sum(ins.op == "_sparse_eliminate" for ins in plan._program.body) == 1
    np.testing.assert_allclose(updated.value, reference, rtol=2e-6)

    factored = stx.factor(a, rules=RULES, limits=LIMITS)
    query = stx.solve(factored + update, rhs[:4])
    plan = _plan(query, stx.Limits(max_dense_entries=1))
    result = plan.results(query)
    assert result.ok and "woodbury" in plan.explain()
    assert "sparse_cholesky" not in plan.explain()
    np.testing.assert_allclose(result.value, reference, rtol=2e-6)


@pytest.mark.usefixtures("sparse_solvable_shape")
@pytest.mark.parametrize("alpha", [0.4, -0.2])
def test_explicit_cholesky_rank_one_update(alpha):
    matrix = _cycle(np.complex64)
    matrix[0, 1], matrix[1, 0] = 1 + 0.5j, 1 - 0.5j
    a = _reference(matrix, stx.positive_definite, ordering="natural")
    factored = stx.factor(a, rules=RULES, limits=LIMITS)
    lower = factored.factorization.factors[1]
    u = jnp.array([0.0, 1j, 0.5, 0.0], dtype=jnp.complex64)
    query = update_sparse_cholesky(lower, u, sign=alpha)
    plan = _plan(query)
    result = plan.results(query)
    assert result.ok and "update_sparse_cholesky" in plan.explain()
    updated = query.factored(result)
    rhs = np.arange(4, dtype=np.float32)
    wanted = matrix + alpha * np.outer(u, np.conj(u))
    solution = _answer(stx.solve(updated, rhs))
    assert solution.ok
    np.testing.assert_allclose(solution.value, np.linalg.solve(wanted, rhs), rtol=3e-6, atol=1e-6)

    invalid = update_sparse_cholesky(lower, jnp.array([1.0, 0.0, 1.0, 0.0]))
    result = _answer(invalid)
    assert int(result.status) == stx.Status.VIOLATED
    assert np.isnan(result.value).all()


@pytest.mark.usefixtures("sparse_solvable_shape")
def test_jax_transformations():
    rows, cols = (0, 0, 1, 1), (0, 1, 0, 1)
    b = jnp.array([2.0, 3.0])

    def solve(values):
        a = static_sparse(values, rows, cols, (2, 2), stx.positive_definite)
        return _answer(stx.solve(a, b)).value

    values = jnp.array([4.0, 1.0, 1.0, 3.0])
    direction = jnp.array([1.0, 0.1, 0.1, -0.5])
    actual = jax.jit(solve)(values)
    reference = lambda v: jnp.linalg.solve(v.reshape((2, 2)), b)  # noqa: E731
    np.testing.assert_allclose(actual, reference(values), rtol=2e-6)
    expected = jax.jvp(reference, (values,), (direction,))
    result = jax.jvp(solve, (values,), (direction,))
    np.testing.assert_allclose(result, expected, rtol=2e-6)
    np.testing.assert_allclose(
        jax.grad(lambda v: solve(v).sum())(values),
        jax.grad(lambda v: reference(v).sum())(values),
        rtol=2e-6,
    )
    batched = jnp.stack((values, 2 * values))
    np.testing.assert_allclose(
        jax.jit(jax.vmap(solve))(batched), jax.vmap(reference)(batched), rtol=2e-6
    )

    def exact(values):
        a = static_sparse(values, rows, cols, (2, 2), stx.positive_definite)
        logdet, diagonal = _answer((stx.logdet(a), stx.diagonal(stx.inv(a))))
        return logdet.value + diagonal.value.sum()

    def exact_reference(values):
        a = values.reshape((2, 2))
        return jnp.linalg.slogdet(a)[1] + jnp.trace(jnp.linalg.inv(a))

    np.testing.assert_allclose(
        jax.grad(exact)(values), jax.grad(exact_reference)(values), rtol=3e-6
    )
    np.testing.assert_allclose(
        jax.jvp(exact, (values,), (direction,)),
        jax.jvp(exact_reference, (values,), (direction,)),
        rtol=3e-6,
    )


@pytest.mark.usefixtures("sparse_solvable_shape")
def test_selected_inverse_and_sample_derivatives():
    values = jnp.array([4.0, 1.0, 1.0, 3.0])
    direction = jnp.array([1.0, 0.2, 0.2, -0.5])
    rows, cols = (0, 0, 1, 1), (0, 1, 0, 1)
    key = jax.random.key(94)

    def operator(v):
        return static_sparse(v, rows, cols, (2, 2), stx.positive_definite)

    def selected(v):
        return _answer(selected_inverse_entries(operator(v), (0, 1), (1, 1))).value

    def dense_selected(v):
        return jnp.linalg.inv(v.reshape((2, 2)))[:, 1]

    np.testing.assert_allclose(
        jax.jvp(selected, (values,), (direction,)),
        jax.jvp(dense_selected, (values,), (direction,)),
        rtol=3e-6,
    )
    np.testing.assert_allclose(
        jax.grad(lambda v: selected(v).sum())(values),
        jax.grad(lambda v: dense_selected(v).sum())(values),
        rtol=3e-6,
    )

    def sample(v):
        return _answer(stx.sample(stx.inv(operator(v)), key)).value

    def dense_sample(v):
        lower = jnp.linalg.cholesky(v.reshape((2, 2)))
        return jnp.linalg.solve(lower.T, jax.random.normal(key, (2,)))

    np.testing.assert_allclose(
        jax.jvp(sample, (values,), (direction,)),
        jax.jvp(dense_sample, (values,), (direction,)),
        rtol=3e-6,
    )


@pytest.mark.torch
@pytest.mark.usefixtures("sparse_solvable_shape")
def test_torch_cpu():
    torch = pytest.importorskip("torch")
    values = torch.tensor([4.0, 1.0, 1.0, 3.0], dtype=torch.float64, requires_grad=True)
    a = static_sparse(values, (0, 0, 1, 1), (0, 1, 0, 1), (2, 2), stx.positive_definite)
    b = torch.tensor([2.0, 3.0], dtype=torch.float64)
    solve, diagonal = _answer((stx.solve(a, b), stx.diagonal(stx.inv(a))))
    assert solve.ok and diagonal.ok
    expected = torch.linalg.solve(values.view(2, 2), b)
    torch.testing.assert_close(solve.value, expected)
    torch.testing.assert_close(diagonal.value, torch.linalg.inv(values.view(2, 2)).diagonal())
    (actual_grad,) = torch.autograd.grad(solve.value.sum(), values)
    (expected_grad,) = torch.autograd.grad(expected.sum(), values)
    torch.testing.assert_close(actual_grad, expected_grad)

    values = torch.tensor([2.0, 1.0, 1.0, -3.0], dtype=torch.float64)
    a = static_sparse(values, (0, 0, 1, 1), (0, 1, 0, 1), (2, 2), stx.hermitian)
    solution, entries = _answer((stx.solve(a, b), selected_inverse_entries(a, [0], [1])))
    assert solution.ok and entries.ok
    torch.testing.assert_close(solution.value, torch.linalg.solve(values.view(2, 2), b))
    torch.testing.assert_close(entries.value, torch.linalg.inv(values.view(2, 2))[0, 1:2])


@pytest.mark.usefixtures("sparse_solvable_shape")
def test_sparse_elimination_and_substitution_have_constant_ir_size():
    counts = []
    for width in (4, 16):
        matrix = _grid(width)
        a = _reference(matrix, stx.positive_definite)
        rhs = jnp.linspace(-1.0, 1.0, matrix.shape[0], dtype=jnp.float32)
        query = stx.solve(a, rhs)
        plan = _plan(query)
        counts.append(len(plan._program.body))
        assert sum(ins.op == "_sparse_eliminate" for ins in plan._program.body) == 1
        assert sum(ins.op == "_sparse_substitute" for ins in plan._program.body) == 2
        result = plan.results(query)
        assert result.ok
        np.testing.assert_allclose(matrix @ result.value, rhs, atol=2e-6)
    assert abs(counts[1] - counts[0]) <= 4


@pytest.mark.usefixtures("sparse_solvable_shape")
# Full composition sweep; individual families and AD have default representatives.
@pytest.mark.slow
def test_static_sum_weighted_gram_joint_factor_and_derivatives():
    n = 12
    shape = (n - 1, n)
    rows = (*range(n - 1), *range(n - 1), 0)
    cols = (*range(n - 1), *range(1, n), 0)
    rhs = jnp.linspace(1.0, 2.0, n)
    weights = jnp.linspace(1.0, 2.0, n - 1)
    values = jnp.asarray([1j] * (n - 1) + [0.3 + 0.2j] * (n - 1) + [-0.2j])
    base = static_sparse(jnp.linspace(3.0, 5.0, n), range(n), range(n), (n, n))

    def operator(v):
        j = static_sparse(v, rows, cols, shape)
        return stx.assume(base + j.H @ stx.diag(weights) @ j, stx.positive_definite)

    def queries(v):
        a = operator(v)
        return stx.solve(a, rhs), stx.diagonal(stx.inv(a))

    def reference(v):
        matrix = jnp.zeros(shape, dtype=v.dtype).at[jnp.asarray(rows), jnp.asarray(cols)].add(v)
        a = jnp.diag(base.values) + matrix.conj().T @ (weights[:, None] * matrix)
        return jnp.linalg.solve(a, rhs), jnp.diag(jnp.linalg.inv(a))

    p = _plan(queries(values))
    assert "assemble_sparse_sum" in p.explain()
    assert sum(ins.op == "_sparse_eliminate" for ins in p._program.body) == 1

    def observed(v):
        return p(queries(v))

    for v in (values, values.at[2].set(0)):
        assert all(r.ok for r in p.results(queries(v)))
        for actual, expected in zip(observed(v), reference(v), strict=True):
            np.testing.assert_allclose(actual, expected, rtol=4e-6, atol=3e-7)

    def loss(f, x):
        solved, inverse_diagonal = f(x)
        return jnp.real(solved.sum() + inverse_diagonal.sum())

    np.testing.assert_allclose(
        jax.grad(lambda x: loss(observed, x))(values),
        jax.grad(lambda x: loss(reference, x))(values),
        rtol=4e-6,
        atol=5e-8,
    )


@pytest.mark.usefixtures("sparse_solvable_shape")
def test_inverse_sandwich_contraction_and_cross_block():
    matrix = _grid(4).astype(np.complex64)
    matrix[0, 1], matrix[1, 0] = -1 + 0.2j, -1 - 0.2j
    a = _reference(matrix, stx.positive_definite)
    n = matrix.shape[0]
    b = np.zeros((30, n), dtype=np.complex64)
    b[:-1, 0], b[:-1, 1] = 1j, np.linspace(0.5, 1.5, 29)
    sparse_b = _reference(b)
    diagonal = stx.diagonal(sparse_b @ stx.inv(a) @ sparse_b.H)
    block = sparse_direct.sparse_inverse_block(a, sparse_b, rows=(0, 29, 4), cols=(3, 0))
    queries = diagonal, block
    p = _plan(queries)
    assert "diagonal_sparse_inverse_sandwich" in p.explain()
    assert "selected_sparse_inverse_block" in p.explain()
    assert sum(ins.op == "_sparse_selected" for ins in p._program.body) == 1
    diagonal_answer, block_answer = p.results(queries)
    assert diagonal_answer.ok and block_answer.ok
    expected = b @ np.linalg.solve(matrix, b.conj().T)
    np.testing.assert_allclose(diagonal_answer.value, np.diag(expected), atol=3e-7)
    np.testing.assert_allclose(block_answer.value, expected[np.ix_([0, 29, 4], [3, 0])], atol=3e-7)
    explicit = stx.factor(a, rules=RULES, limits=LIMITS)
    saved_cols = tuple(range(15))
    saved = sparse_direct.sparse_inverse_block(explicit, sparse_b, rows=(0, 29, 4), cols=saved_cols)
    p = _plan(saved)
    assert "selected_sparse_inverse_block" in p.explain()
    assert not any(ins.op == "_sparse_eliminate" for ins in p._program.body)
    answer = p.results(saved)
    assert answer.ok
    np.testing.assert_allclose(answer.value, expected[np.ix_([0, 29, 4], saved_cols)], atol=3e-7)

    # The opposite grid corners are outside the filled pattern. Use column solves.
    off = np.zeros((1, n), dtype=np.complex64)
    off[0, [0, n - 1]] = [1, 1j]
    missing = _reference(off)
    q = sparse_direct.sparse_inverse_block(a, missing, rows=(0,), cols=(0,))
    p = _plan(q)
    assert "solved_sparse_inverse_block" in p.explain()
    answer = p.results(q)
    assert answer.ok
    np.testing.assert_allclose(answer.value, off @ np.linalg.solve(matrix, off.conj().T), atol=3e-7)


@pytest.mark.slow
@pytest.mark.usefixtures("sparse_solvable_shape")
@pytest.mark.parametrize("alpha", [0.5, -0.15])
def test_batched_sparse_cholesky_update_with_fill_and_permutation(alpha):
    matrix = _grid(3).astype(np.complex64)
    matrix[0, 1], matrix[1, 0] = -1 + 0.2j, -1 - 0.2j
    a = _reference(matrix, stx.positive_definite)
    factor = stx.factor(a, rules=RULES, limits=LIMITS)
    lower = factor.factorization.factors[1]
    old = np.asarray(lower.values).copy()
    u = np.zeros((9, 2), dtype=np.complex64)
    u[[0, 8], 0] = [1 + 0.2j, -0.7]
    u[[0, 4], 1] = [-0.2j, 0.6]
    update = update_sparse_cholesky(factor, _reference(u), sign=alpha)
    plan = _plan(update)
    assert sum(ins.op == "_sparse_update" for ins in plan._program.body) == 1
    result = plan.results(update)
    assert result.ok
    assert result.value.shape[0] > old.shape[0]
    np.testing.assert_array_equal(lower.values, old)
    actual = update.factored(result)
    wanted = matrix + alpha * u @ u.conj().T
    rhs = jnp.arange(9.0, dtype=jnp.float32)
    solution = _answer(stx.solve(actual, rhs))
    assert solution.ok
    np.testing.assert_allclose(solution.value, np.linalg.solve(wanted, rhs), rtol=2e-6, atol=8e-7)

    bad = _answer(update_sparse_cholesky(factor, _reference(u), sign=-30))
    assert bad.status == stx.Status.UNRESOLVED
    assert np.all(np.isnan(bad.value))


@pytest.mark.usefixtures("sparse_solvable_shape")
def test_general_sparse_lu_selected_entries_and_shift_reuse():
    h = _grid(3).astype(np.complex64)
    h[0, 1], h[1, 0] = -1 + 0.7j, -1 - 0.7j
    s = _grid(3).astype(np.complex64) / 5
    s[0, 3], s[3, 0] = -0.2 + 0.3j, -0.2 - 0.3j
    left, right = _reference(h, stx.hermitian), _reference(s, stx.hermitian)
    rows, cols = (0, 1, 8, 3), (1, 0, 8, 0)
    rhs = jnp.arange(9.0, dtype=jnp.float32)
    unit_columns = jnp.eye(9, dtype=rhs.dtype)[:, jnp.asarray(cols)]

    def queries(shift):
        matrix = left - shift * right
        return (
            stx.solve(matrix, rhs),
            selected_inverse_entries(matrix, rows, cols),
            stx.solve(matrix, unit_columns),
        )

    first, second = jnp.array(0.2 + 0.3j), jnp.array(0.2 - 0.3j)
    p = _plan(queries(first))
    assert "sparse_lu" in p.explain()
    assert sum(ins.op == "_sparse_eliminate" for ins in p._program.body) == 1
    for shift in (first, second):
        solution, selected, columns = p.results(queries(shift))
        assert solution.ok and selected.ok and columns.ok
        matrix = h - np.asarray(shift) * s
        np.testing.assert_allclose(solution.value, np.linalg.solve(matrix, rhs), atol=6e-7)
        np.testing.assert_allclose(selected.value, np.linalg.inv(matrix)[rows, cols], atol=3e-7)
        np.testing.assert_allclose(
            selected.value, columns.value[rows, jnp.arange(len(rows))], atol=3e-7
        )

    near = _reference(np.array([[1, 1], [1, 1 + 1e-7j]], dtype=np.complex64))
    result = _answer(selected_inverse_entries(near, (0,), (0,)))
    assert result.status == stx.Status.UNRESOLVED
    assert np.isnan(result.value).all()


@pytest.mark.usefixtures("sparse_solvable_shape")
def test_sparse_lu_distinct_row_and_column_permutations():
    a = static_sparse(
        np.array([2j, 3, 4], dtype=np.complex64), (0, 1, 2), (1, 2, 0), (3, 3), ordering="natural"
    )
    rows, cols = (2, 0, 1, 2), (1, 2, 0, 1)
    rhs = jnp.arange(1.0, 4.0)
    queries = (
        stx.solve(a, rhs),
        selected_inverse_entries(a, rows, cols),
        stx.linalg.entries(stx.inv(a), rows, cols),
    )
    p = _plan(queries, stx.Limits(max_dense_entries=0, max_column_loops=0))
    assert "sparse_lu" in p.explain()
    assert sum(instr.op == "_sparse_selected" for instr in p._program.body) == 1
    solution, explicit, declarative = p.results(queries)
    assert solution.ok and explicit.ok and declarative.ok
    np.testing.assert_allclose(solution.value, [0.75, -0.5j, 2 / 3], atol=2e-7)
    for result in (explicit, declarative):
        np.testing.assert_allclose(result.value, [1 / 3, 0.25, -0.5j, 1 / 3], atol=2e-7)


@pytest.mark.usefixtures("sparse_solvable_shape")
def test_sparse_inverse_block_variations():
    matrix = _cycle(np.float32)
    rows, cols = np.nonzero(matrix)
    stored = jnp.asarray(matrix[rows, cols])
    left = _reference(np.array([[0, 1, 2, 0], [1, 0, 0, 1]], dtype=np.float32))
    right = _reference(np.array([[0, 0, 1, 0], [1, -1, 0, 0]], dtype=np.float32))

    def observed(scale):
        a = static_sparse(scale * stored, rows, cols, matrix.shape, stx.positive_definite)
        q = sparse_direct.sparse_inverse_block(a, left, right, rows=(1,), cols=(0, 1))
        return _answer(q).value.sum()

    left_dense = jnp.array([[1, 0, 0, 1]], dtype=stored.dtype)
    right_dense = jnp.array([[0, 0, 1, 0], [1, -1, 0, 0]], dtype=stored.dtype)

    def reference(scale):
        return (left_dense @ jnp.linalg.solve(scale * matrix, right_dense.T)).sum()

    np.testing.assert_allclose(jax.grad(observed)(1.0), jax.grad(reference)(1.0), atol=3e-7)
    np.testing.assert_allclose(
        jax.jvp(observed, (1.0,), (0.5,)),
        jax.jvp(reference, (1.0,), (0.5,)),
        atol=3e-7,
    )


@pytest.mark.usefixtures("sparse_solvable_shape")
@pytest.mark.parametrize("unit", [False, True])
def test_selected_inverse_from_supplied_triangular_root(unit):
    b = 0.4 + 0.3j
    lower = SparseTriangular(jnp.array([2j, b, -3j]), (0, 1, 1), (0, 0, 1), (2, 2), unit=unit)
    d0, d1 = (1, 1) if unit else (2j, -3j)
    below = -b / (d0 * abs(d1) ** 2)
    main = [1 / abs(d0) ** 2 + abs(b / (d0 * d1)) ** 2, 1 / abs(d1) ** 2]
    a = lower @ lower.H
    inv_a = stx.inv(a)
    rows, cols = (0, 1, 1, 0), (1, 0, 1, 1)
    queries = (
        selected_inverse_entries(a, rows, cols),
        stx.linalg.entries(inv_a, rows, cols),
        stx.diagonal(inv_a),
        stx.diagonal(inv_a, -1),
    )
    p = _plan(queries, stx.Limits(max_dense_entries=0, max_column_loops=0))
    assert sum(instr.op == "_sparse_selected" for instr in p._program.body) == 1
    paired = [below.conjugate(), below, main[1], below.conjugate()]
    for result, expected in zip(p.results(queries), (paired, paired, main, [below]), strict=True):
        assert result.ok
        np.testing.assert_allclose(result.value, expected, atol=3e-7)


@pytest.mark.usefixtures("sparse_solvable_shape")
@pytest.mark.parametrize(
    "name, corner, pivot",
    [
        # 1 / pivot overflows before the factor diagonal can bring it back.
        ("numpy", 1e10, 1e-310),
        ("torch", 1e10, 1e-310),
        # Here 1 / corner² underflows instead, unless the pivot is divided first.
        ("numpy", 1e160, 1e-310),
        ("torch", 1e160, 1e-310),
        # 1 / pivot is subnormal. XLA reads subnormal numbers as zero, so JAX
        # takes only this case: there a subnormal pivot is a singular one.
        ("numpy", 1e-100, 1.5e308),
        ("torch", 1e-100, 1.5e308),
        ("jax", 1e-100, 1.5e308),
    ],
)
def test_selected_inverse_divides_within_the_number_range(name, corner, pivot):
    if name == "torch":
        pytest.importorskip("torch")
    head, below, first = 2.0, 0.5, 3.0
    with stx.use_backend(name):

        def array(values):
            return to_backend_array(np.array(values), name)

        lower = SparseTriangular(array([head, below, corner]), (0, 1, 1), (0, 0, 1), (2, 2))
        a = lower @ stx.diag(array([first, pivot])) @ lower.H
        inv_a = stx.inv(a)
        rows, cols = (1, 1, 0), (1, 0, 0)
        queries = (
            selected_inverse_entries(a, rows, cols),
            stx.linalg.entries(inv_a, rows, cols),
            stx.diagonal(inv_a),
        )
        p = _plan(queries, stx.Limits(max_dense_entries=0, max_column_loops=0))
        assert sum(instr.op == "_sparse_selected" for instr in p._program.body) == 1
        results = p.results(queries)
    # A⁻¹ = L⁻ᵀ D⁻¹ L⁻¹, in exact rational arithmetic.
    last = 1 / (Fraction(corner) ** 2 * Fraction(pivot))
    cross = -last * Fraction(below) / Fraction(head)
    front = 1 / (Fraction(head) ** 2 * Fraction(first)) - cross * Fraction(below) / Fraction(head)
    paired = [float(last), float(cross), float(front)]
    for result, expected in zip(results, (paired, paired, paired[::-2]), strict=True):
        assert result.ok
        np.testing.assert_allclose(to_host_array(result.value), expected, rtol=1e-12)


def test_inverse_entries_outside_fill_and_runtime_indices():
    n = 6
    reference = diags((-1.0, 4.0, -1.0), (-1, 0, 1), shape=(n, n), format="csc")
    stored = reference.tocoo()
    a = static_sparse(
        stored.data, stored.row, stored.col, (n, n), stx.positive_definite, ordering="natural"
    )
    inv_a = stx.inv(a)
    rows, cols = (1, 0, 0), (1, 5, 5)
    factor = splu(reference)
    rhs = np.zeros(n)
    expected = []
    for i, j in zip(rows, cols, strict=True):
        rhs[j] = 1
        expected.append(factor.solve(rhs)[i])
        rhs[j] = 0
    for indices in ((rows, cols), (np.array(rows), np.array(cols))):
        query = stx.linalg.entries(inv_a, *indices)
        planned = _plan(query)
        assert "entries_apply" in planned.explain()
        result = planned.results(query)
        assert result.ok
        np.testing.assert_allclose(result.value, expected, rtol=2e-6)
        rebound = replace(query, rows=np.array(rows[::-1]), cols=np.array(cols[::-1]))
        result = planned.results(rebound)
        assert result.ok
        np.testing.assert_allclose(result.value, expected[::-1], rtol=2e-6)
        for invalid in (-1, n):
            rebound = replace(query, rows=np.array([invalid, 0, 0]))
            result = planned.results(rebound)
            assert result.status == stx.Status.VIOLATED
            assert np.isnan(result.value).all()


@pytest.mark.usefixtures("sparse_solvable_shape")
def test_dense_update_columns_have_one_factor_status():
    matrix = _cycle(np.float32)
    factor = stx.factor(_reference(matrix, stx.positive_definite), rules=RULES, limits=LIMITS)
    u = jnp.array([[0.3, 0.0], [0, 0.2], [0.4, 0.3], [0.2, -0.1]], dtype=jnp.float32)
    query = update_sparse_cholesky(factor, u, sign=-0.25)
    answer = _answer(query)
    assert answer.ok and answer.status.shape == ()
    rhs = jnp.ones(4, dtype=u.dtype)
    result = _answer(stx.solve(query.factored(answer), rhs))
    expected = _answer(stx.solve(_reference(matrix - 0.25 * u @ u.T, stx.positive_definite), rhs))
    assert result.ok and expected.ok
    np.testing.assert_allclose(result.value, expected.value, rtol=2e-6)


MODULES = (
    "sparse.direct",
    "sparse.direct.analysis",
    "sparse.direct.kernels",
    "sparse.direct.factor",
    "sparse.direct.selected_inverse",
    "sparse.direct.updates",
    "tiled",
    "tensor_train.tensor_trains",
)


@pytest.mark.parametrize("suffix", MODULES)
def test_direct_structure_imports(suffix):
    relocated = import_module(f"structax.families.{suffix}")
    assert relocated.__name__ == f"structax.families.{suffix}"


def test_sparse_direct_explicit_imports_preserve_internal_identity():
    from structax.families.sparse.direct.analysis import StaticSparse, stored_values
    from structax.families.sparse.direct.factor import _SparsePermutation
    from structax.families.sparse.direct.kernels import _sparse_eliminate
    from structax.families.sparse.direct.selected_inverse import _SelectedSparseTriangular

    assert StaticSparse is sparse_direct.StaticSparse
    assert stored_values is sparse_direct.analysis.stored_values
    assert _SparsePermutation is sparse_direct.factor._SparsePermutation
    assert _sparse_eliminate is sparse_direct.kernels._sparse_eliminate
    assert _SelectedSparseTriangular is sparse_direct.selected_inverse._SelectedSparseTriangular


def test_sparse_direct_solve_and_selected_inverse():
    matrix = np.array([[4.0, -1.0, 0.0], [-1.0, 5.0, -1.0], [0.0, -1.0, 3.0]], dtype=np.float32)
    rows, cols = np.nonzero(matrix)
    operator = sparse_direct.static_sparse(
        matrix[rows, cols], rows, cols, matrix.shape, stx.positive_definite
    )
    assert type(operator).__module__ == "structax.families.sparse.direct.analysis"
    rhs = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    queries = (stx.solve(operator, rhs), stx.diagonal(stx.inv(operator)), stx.logdet(operator))
    plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=0))
    answers = plan.results(queries)
    assert all(answer.ok for answer in answers)
    assert "sparse_cholesky" in {rule.name for rule in plan.rules_used}
    for answer, expected in zip(
        answers,
        (
            np.linalg.solve(matrix, rhs),
            np.diag(np.linalg.inv(matrix)),
            np.linalg.slogdet(matrix)[1],
        ),
        strict=True,
    ):
        np.testing.assert_allclose(answer.value, expected, rtol=2e-6, atol=2e-7)


@pytest.mark.usefixtures("sparse_solvable_shape")
@pytest.mark.parametrize(*representative_cases(("complex_", [False, True])))
def test_spd_solve_determinants_and_selected_inverse_smoke(complex_):
    test_spd_solve_determinants_and_selected_inverse(complex_)


@pytest.mark.usefixtures("sparse_solvable_shape")
@pytest.mark.parametrize(*representative_cases(("ordering", ["amd", "nested_dissection"])))
def test_permuted_solve_and_selected_inverse_smoke(ordering):
    test_permuted_solve_and_selected_inverse(ordering)


@pytest.mark.usefixtures("sparse_solvable_shape")
@pytest.mark.parametrize(*representative_cases(("alpha", [0.5, -0.15])))
def test_batched_sparse_cholesky_update_with_fill_and_permutation_smoke(alpha):
    test_batched_sparse_cholesky_update_with_fill_and_permutation(alpha)


_CANCEL = (0, 1, 1, 1)
_CANCEL_VALUES = np.array([2, 2**27, 1, -(2**27)], np.float32)


@pytest.mark.parametrize("properties", [(), (stx.positive_definite,)])
@pytest.mark.parametrize("operation, expected", [(stx.apply, [2, 1]), (stx.solve, [0.5, 1])])
def test_duplicate_precision_cancellation(properties, operation, expected):
    a = static_sparse(_CANCEL_VALUES, _CANCEL, _CANCEL, (2, 2), *properties)
    result = stx.results(operation(a, np.ones(2)), limits=LIMITS)
    assert result.status == stx.Status.OK
    np.testing.assert_allclose(result.value, expected, rtol=1e-14)


def test_duplicate_precision_action_jvp():
    def action(v):
        a = static_sparse(v, _CANCEL, _CANCEL, (2, 2))
        return stx.compute(stx.apply(a, jnp.ones(2)), limits=LIMITS)

    v = jnp.asarray(_CANCEL_VALUES)
    np.testing.assert_array_equal(jax.jvp(action, (v,), (v,)), [[2, 1], [2, 1]])


def test_duplicate_precision_constrained():
    def joint(v):
        a = static_sparse(v, _CANCEL, _CANCEL, (2, 2), stx.positive_definite)
        c = stx.dense(jnp.array([[1.0, 0.0]]))
        return stx.compute(
            (
                stx.linalg.constrained_solve(a, jnp.ones(2), constraints=c),
                stx.linalg.restricted_logdet(a, constraints=c),
            )
        )

    v = jnp.asarray(_CANCEL_VALUES)
    (x, volume), (dx, change) = jax.jvp(joint, (v,), (v,))
    np.testing.assert_allclose([x, dx], [[0, 1], [0, -1]], atol=1e-14)
    np.testing.assert_allclose([volume, change], [0, 1], atol=1e-14)


def test_duplicate_precision_overflow():
    i = (0, 0, 1, 1)
    a = static_sparse(np.full(4, 2.0**127, np.float32), i, i, (2, 2), stx.positive_definite)
    b = np.full(2, 2.0**128)
    result = stx.results(stx.solve(a, b), limits=LIMITS)
    assert result.status == stx.Status.OK
    np.testing.assert_array_equal(result.value, [1, 1])
    np.testing.assert_array_equal(stx.compute(a @ result.value) - b, 0)


@pytest.mark.parametrize("operation", [stx.apply, stx.solve])
def test_duplicate_precision_sub_ulp(operation):
    def evaluate(v, b):
        a = static_sparse(v, (0, 0), (0, 0), (1, 1), stx.positive_definite)
        return stx.compute(operation(a, b), limits=LIMITS)

    v, b = jnp.array([1, 2.0**-25], jnp.float32), jnp.ones(1)
    coefficient = 1 + 2.0**-25
    expected = coefficient if operation is stx.apply else 1 / coefficient
    sign = 1 if operation is stx.apply else -1
    y, dy = jax.jvp(lambda x: evaluate(x, b), (v,), (v,))
    np.testing.assert_allclose([y, dy], [[expected], [sign * expected]], rtol=1e-14)
    dv, db = jax.grad(lambda x, r: evaluate(x, r).sum(), (0, 1))(v, b)
    assert dv.dtype == v.dtype
    np.testing.assert_array_equal(dv, np.full(2, sign * expected / coefficient, np.float32))
    np.testing.assert_allclose(db, [expected], rtol=1e-14)


def test_duplicate_precision_joint_factors():
    v = np.array([1, 2.0**-25], np.float32)
    a = static_sparse(v, (0, 0), (0, 0), (1, 1), stx.positive_definite)
    narrow = np.ones(1, np.float32)
    wide = np.ones(1)
    with stx.use_backend("numpy"):
        queries = stx.solve(a, narrow), stx.solve(a, wide), stx.diagonal(a)
        low, high, diagonal = stx.results(queries, limits=LIMITS)
        assert low.ok and high.ok and diagonal.ok
        assert low.value.dtype == diagonal.value.dtype == np.float32
        np.testing.assert_array_equal([low.value, diagonal.value], [[1], [1]])
        cached = stx.factor(a, limits=LIMITS)
        for result in (high, stx.results(stx.solve(cached, wide), limits=LIMITS)):
            assert result.ok and result.value.dtype == np.float64
            np.testing.assert_allclose(result.value, [1 / (1 + 2.0**-25)], rtol=1e-14)


@pytest.mark.parametrize("operation", [stx.solve, stx.lstsq])
def test_duplicate_precision_batched(operation):
    def solve(v, b):
        a = static_sparse(v, _CANCEL, _CANCEL, (2, 2), stx.positive_definite)
        return stx.compute(operation(a, b), limits=LIMITS)

    v = jnp.asarray(_CANCEL_VALUES)
    b = jnp.array([[1 + 2j, 2], [3, 4j]], dtype=jnp.complex128)
    expected = b / jnp.array([[2], [1]])
    result = jax.jit(jax.vmap(solve, in_axes=(0, None)))(jnp.stack([v, 2 * v]), b)
    assert result.dtype == np.complex128
    np.testing.assert_allclose(result, [expected, expected / 2], rtol=1e-14)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.complex64])
def test_duplicate_precision_orientation(dtype):
    big = 2**12 if dtype == np.float16 else 2**27
    unit = 1 + 1j if dtype == np.complex64 else 1
    v = np.array([big * unit, unit, -big * unit, 2], dtype=dtype)
    a = static_sparse(v, (1, 1, 1, 0), (0, 0, 0, 1), (2, 2))
    b = np.ones(2)
    matrix = np.array([[0, 2], [unit, 0]])
    for op, ref in [(a, matrix), (a.T, matrix.T), (a.H, matrix.conj().T)]:
        np.testing.assert_array_equal(op.matvec(b), ref @ b)
        np.testing.assert_array_equal(op.to_sparse().matvec(b), ref @ b)
        np.testing.assert_array_equal(stx.compute(op @ b, limits=LIMITS), ref @ b)


@pytest.mark.parametrize("i", [(0, 1), (1, 0), (0, 0, 1)])
def test_duplicate_precision_independent_of_pattern(i):
    v = np.array([3 if j == 1 else 5 / i.count(0) for j in i], np.float32)
    a = static_sparse(v, i, i, (2, 2), stx.positive_definite)
    result = stx.results(stx.solve(a, np.ones(2)), limits=LIMITS)
    assert result.ok
    np.testing.assert_allclose(result.value, [1 / 5, 1 / 3], rtol=1e-14)


@pytest.mark.parametrize("bad", [[np.inf, -np.inf], [np.nan, 1]])
def test_duplicate_precision_nonfinite(bad):
    a = static_sparse(np.array(bad, np.float32), (0, 0), (0, 0), (1, 1))
    with np.errstate(invalid="ignore"):
        result = stx.results(stx.solve(a, np.ones(1)), limits=LIMITS, verify_residuals=False)
    assert not result.ok


@pytest.mark.torch
def test_duplicate_precision_torch():
    torch = pytest.importorskip("torch")
    v = torch.tensor(_CANCEL_VALUES, requires_grad=True)
    b = torch.ones(2, dtype=torch.float64, requires_grad=True)
    a = static_sparse(v, _CANCEL, _CANCEL, (2, 2), stx.positive_definite)
    applied, solved = stx.compute((a @ b, stx.solve(a, b)), limits=LIMITS)
    torch.testing.assert_close(applied, b.new_tensor([2, 1]))
    torch.testing.assert_close(solved, b.new_tensor([0.5, 1]))
    dv, db = torch.autograd.grad(solved.sum(), (v, b))
    torch.testing.assert_close(dv, v.new_tensor([-0.25, -1, -1, -1]))
    torch.testing.assert_close(db, solved)


def test_duplicate_precision_checkpoint(tmp_path):
    from structax.serialization import load_plan, save_plan

    a = static_sparse(_CANCEL_VALUES, _CANCEL, _CANCEL, (2, 2), stx.positive_definite)
    b = np.ones(2)
    query = (a @ b, stx.solve(a, b))
    path = tmp_path / "sparse.json"
    save_plan(stx.plan(query, limits=LIMITS), path)
    applied, solved = load_plan(path).results(query)
    assert applied.ok and solved.ok
    np.testing.assert_allclose([applied.value, solved.value], [[2, 1], [0.5, 1]], rtol=1e-14)


def test_duplicate_precision_preconditioner():
    from structax.methods import CG
    from structax.preconditioning import incomplete_cholesky_preconditioner

    a = static_sparse(_CANCEL_VALUES, _CANCEL, _CANCEL, (2, 2), stx.positive_definite)
    method = CG(preconditioner=incomplete_cholesky_preconditioner)
    result = stx.results(stx.solve(a, np.ones(2), method=method), limits=LIMITS)
    assert result.ok
    np.testing.assert_allclose(result.value, [0.5, 1], rtol=1e-14)


def test_duplicate_precision_sandwich():
    a = static_sparse(_CANCEL_VALUES, _CANCEL, _CANCEL, (2, 2), stx.positive_definite)
    b = _reference(np.eye(2))
    result = stx.results(stx.diagonal(b @ stx.inv(a) @ b.H), limits=LIMITS)
    assert result.ok
    np.testing.assert_allclose(result.value, [0.5, 1], rtol=1e-14)


def test_duplicate_precision_assembly_and_column_status():
    a = static_sparse(_CANCEL_VALUES, _CANCEL, _CANCEL, (2, 2), stx.positive_definite)
    shifted = a + stx.diag(np.ones(2, np.float32))
    b = np.array([[1.0, np.nan], [1.0, 1.0]])
    result = stx.results(stx.solve(shifted, b), limits=LIMITS)
    np.testing.assert_array_equal(result.status, [stx.Status.OK, stx.Status.UNRESOLVED])
    np.testing.assert_allclose(result.value[:, 0], [1 / 3, 1 / 2], rtol=1e-14)
    assert np.isnan(np.asarray(result.value[:, 1])).all()


def test_duplicate_precision_invalid_prebuilt_ic0():
    from structax.methods import CG
    from structax.preconditioning import incomplete_cholesky_preconditioner

    a = static_sparse(_CANCEL_VALUES, _CANCEL, _CANCEL, (2, 2), stx.positive_definite)
    method = CG(preconditioner=incomplete_cholesky_preconditioner(a))
    result = stx.results(stx.solve(a, np.ones(2), method=method), limits=LIMITS)
    assert result.status == stx.Status.UNRESOLVED


@pytest.mark.parametrize(
    "build, expected",
    [
        pytest.param(lambda a: a @ a, [4, 1], id="square"),
        pytest.param(lambda a: a.T @ a, [4, 1], id="gram"),
        pytest.param(lambda a: a + a, [4, 2], id="sum"),
        pytest.param(lambda a: a @ _reference(np.eye(2, dtype=np.float32)), [2, 1], id="eye"),
        pytest.param(lambda a: a @ stx.identity(2, dtype=np.float32), [2, 1], id="identity"),
        pytest.param(lambda a: stx.block_diag(a, a), [2, 1, 2, 1], id="block-diagonal"),
        pytest.param(lambda a: stx.block([[a, None], [None, a]]), [2, 1, 2, 1], id="block"),
    ],
)
def test_composite_sparse_apply(build, expected):
    a = static_sparse(_CANCEL_VALUES, _CANCEL, _CANCEL, (2, 2), stx.positive_definite)
    op = build(a)
    result = stx.results(stx.apply(op, np.ones(op.shape[1])), limits=LIMITS)
    assert result.ok and result.value.dtype == np.float64
    np.testing.assert_array_equal(result.value, expected)


def test_composite_sparse_apply_round_trip():
    a = static_sparse(_CANCEL_VALUES, _CANCEL, _CANCEL, (2, 2), stx.positive_definite)
    op = stx.block_diag(a, a)
    rhs = np.ones(4)
    solution = stx.results(stx.solve(op, rhs), limits=LIMITS)
    assert solution.ok
    np.testing.assert_allclose(solution.value, [0.5, 1, 0.5, 1], rtol=1e-14)
    np.testing.assert_allclose(stx.compute(op @ solution.value, limits=LIMITS), rhs, rtol=1e-14)


def test_composite_sparse_apply_jvp():
    def square(v):
        a = static_sparse(v, _CANCEL, _CANCEL, (2, 2), stx.positive_definite)
        return stx.compute(stx.apply(a @ a, jnp.ones(2)), limits=LIMITS)

    v = jnp.asarray(_CANCEL_VALUES)
    np.testing.assert_array_equal(jax.jvp(square, (v,), (v,)), [[4, 1], [8, 2]])


@pytest.mark.torch
def test_composite_sparse_apply_torch():
    torch = pytest.importorskip("torch")
    v = torch.tensor(_CANCEL_VALUES, requires_grad=True)
    a = static_sparse(v, _CANCEL, _CANCEL, (2, 2), stx.positive_definite)
    b = torch.ones(2, dtype=torch.float64)
    value = stx.compute(stx.apply(a @ a, b), limits=LIMITS)
    torch.testing.assert_close(value, b.new_tensor([4, 1]))
    (gradient,) = torch.autograd.grad(value.sum(), v)
    torch.testing.assert_close(gradient, v.new_tensor([4, 2, 2, 2]))


def test_composite_sparse_apply_native_precision():
    a = static_sparse(_CANCEL_VALUES, _CANCEL, _CANCEL, (2, 2), stx.positive_definite)
    value = stx.compute(stx.apply(a @ a, np.ones(2, np.float32)), limits=LIMITS)
    assert value.dtype == np.float32
    np.testing.assert_array_equal(value, [4, 0])


@pytest.mark.parametrize("props", [(stx.positive_definite,), (stx.hermitian,), ()])
def test_sparse_one_shot_status(backend, props):
    rhs = backend.array([1.0, 2.0])

    def check(values, expected):
        a = static_sparse(backend.array(values), (0, 0, 1, 1), (0, 1, 0, 1), (2, 2), *props)
        factor = stx.factor(a, limits=LIMITS)
        result = stx.results(stx.solve(a, rhs), limits=LIMITS)
        assert int(factor.status) == expected
        assert int(result.status) == expected
        if expected == stx.Status.OK:
            reference = np.linalg.solve(np.reshape(values, (2, 2)), [1.0, 2.0])
            np.testing.assert_allclose(to_host_array(result.value), reference, atol=1e-12)
        else:
            assert np.isnan(to_host_array(result.value)).all()

    for bad in (np.nan, np.inf):
        check([bad, 1.0, 1.0, 3.0], stx.Status.UNRESOLVED)
        check([4.0, bad, 1.0, 3.0], stx.Status.UNRESOLVED)
    if props:
        check([4.0, 2.0, 1.0, 3.0], stx.Status.VIOLATED)
        largest = np.finfo(float).max
        with np.errstate(over="ignore", invalid="ignore"):
            check([complex(largest, largest), 1.0, 1.0, 3.0], stx.Status.UNRESOLVED)
    if stx.positive_definite in props:
        check([-4.0, 1.0, 1.0, 3.0], stx.Status.VIOLATED)
    check([4.0, 1.0, 1.0, 3.0], stx.Status.OK)


@pytest.mark.parametrize("props", [(stx.positive_definite,), (stx.hermitian,), ()])
def test_sparse_one_shot_failed_gradient(autodiff_backend, props):
    rhs = autodiff_backend.array([1.0, 2.0])

    def loss(values):
        a = static_sparse(values, (0, 0, 1, 1), (0, 1, 0, 1), (2, 2), *props)
        result = stx.results(stx.solve(a, rhs), limits=LIMITS)
        return result.value.sum(), (stx.factor(a, limits=LIMITS).status, result.status)

    if autodiff_backend.name == "jax":
        evaluate = jax.jit(jax.value_and_grad(loss, has_aux=True))
    else:
        import torch

        def evaluate(values):
            values.requires_grad_()
            output = loss(values)
            return output, torch.autograd.grad(output[0], values)[0]

    for data in ([np.nan, 1.0, 1.0, 3.0], [4.0, np.inf, 1.0, 3.0]):
        ((value, (factor, solve)), grad) = evaluate(autodiff_backend.array(data))
        assert int(factor) == int(solve) == stx.Status.UNRESOLVED
        assert np.isnan(to_host_array(value))
        assert np.isnan(to_host_array(grad)).all()
