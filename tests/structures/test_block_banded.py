from collections import Counter
from dataclasses import replace
from importlib import import_module

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import cholesky_banded, solve_banded
from scipy.sparse import csc_matrix, diags, kron
from scipy.sparse.linalg import splu
from support.arrays import to_host_array
from support.cases import representative_cases

import structax as stx
from structax import kernels as k
from structax.backends import use_backend
from structax.families.block_banded import (
    BandedQ,
    BlockBanded,
    BlockBidiagonal,
    block_banded,
    block_bidiagonal,
    block_tridiagonal,
    bordered_block_banded,
    periodic_block_tridiagonal,
)
from structax.families.block_banded.rules import rules
from structax.generic import closure
from structax.ir import Region, ask
from structax.operators import Dense
from structax.queries import Trace
from structax.rules import Rules, reduction
from structax.structures import CyclicReduction

RULES = stx.api.default_rules.extend(*(rule for rule in rules if rule not in stx.api.default_rules))

NO_FORM = stx.Limits(max_dense_entries=0)


def dense_bands(bands, offsets, block_shape):
    p, q = bands[0].shape[1:]
    rows, columns = block_shape
    dtype = np.result_type(*(np.asarray(band).dtype for band in bands))
    result = np.zeros((rows * p, columns * q), dtype=dtype)
    for d, band in zip(offsets, bands, strict=True):
        for i, value in enumerate(band):
            row, column = i + max(-d, 0), i + max(d, 0)
            result[row * p : (row + 1) * p, column * q : (column + 1) * q] = value
    return result


def tridiagonal_bands(n, b, *, symmetric=False, seed=47):
    rng = np.random.default_rng(seed)
    lower, upper = rng.normal(scale=0.16, size=(2, max(0, n - 1), b, b))
    diagonal = 5 * np.eye(b) + rng.normal(scale=0.2, size=(n, b, b))
    if symmetric:
        diagonal = (diagonal + diagonal.swapaxes(-1, -2)) / 2
        upper = lower.swapaxes(-1, -2)
    return lower, diagonal, upper


def plan(query, *, rules=RULES):
    return stx.plan(query, rules=rules, limits=NO_FORM)


def ok(result):
    assert np.all(np.asarray(result.ok)), result
    return result.value


def jit_value_and_derivatives(function):
    point = jnp.asarray(0.2)
    forwards = jax.jit(lambda t: jax.jvp(function, (t,), (jnp.ones_like(t),)))
    reverse = jax.jit(jax.grad(lambda t: jnp.sum(function(t))))
    return (*forwards(point), reverse(point))


def names(planned):
    return {rule.name for rule in planned.rules_used}


@pytest.mark.parametrize("matrix_rhs", [False, True])
def test_rectangular_complex_bands_and_orientations(matrix_rhs):
    rng = np.random.default_rng(8)
    offsets = (-2, 0, 1, 2)
    bands = tuple(
        rng.normal(size=(n, 2, 3)) + 0.4j * rng.normal(size=(n, 2, 3)) for n in (1, 3, 3, 2)
    )
    a = block_banded(bands, offsets, block_shape=(3, 4))
    reference = dense_bands(bands, offsets, (3, 4))
    orientations = (
        (a, reference),
        (a.T, reference.T),
        (a.H, reference.conj().T),
        (a.conj(), reference.conj()),
    )
    for operator, matrix in orientations:
        shape = (matrix.shape[1], 2) if matrix_rhs else (matrix.shape[1],)
        rhs = rng.normal(size=shape)
        assert operator.shape == matrix.shape
        assert operator.dtype == matrix.dtype
        query = stx.apply(operator, rhs)
        np.testing.assert_allclose(ok(plan(query).results(query)), matrix @ rhs, atol=2e-14)
        assert operator.norm_bound() >= np.linalg.norm(matrix, ord=2)
    with pytest.raises(ValueError, match="band length"):
        block_banded(bands, offsets, block_shape=(4, 4))


@pytest.mark.parametrize("lower", [True, False])
def test_block_bidiagonal_uses_only_the_named_triangle(lower):
    bands = tridiagonal_bands(4, 2)
    diagonal = bands[1].astype(complex) * (1 + 0.3j)
    off = bands[0] * (1 - 0.2j)
    a = BlockBidiagonal(diagonal, off, lower=lower)
    reference = dense_bands(
        (np.tril(diagonal) if lower else np.triu(diagonal), off), (0, -1 if lower else 1), (4, 4)
    )
    rhs = np.arange(16.0).reshape(8, 2)
    cases = (
        (a, reference),
        (a.T, reference.T),
        (a.H, reference.conj().T),
        (a.conj(), reference.conj()),
    )
    for operator, matrix in cases:
        apply = stx.apply(operator, rhs)
        solve = stx.solve(operator, rhs)
        values = plan((apply, solve)).results((apply, solve))
        np.testing.assert_allclose(ok(values[0]), matrix @ rhs, atol=2e-14)
        np.testing.assert_allclose(ok(values[1]), np.linalg.solve(matrix, rhs), atol=2e-14)
        assert operator.norm_bound() >= np.linalg.norm(matrix, ord=2)


def test_cholesky_queries_on_a_state_space_precision():
    """A linear Gaussian chain as in Särkkä and García-Fernández (2021)."""
    n, b = 5, 2
    transition = 3 * np.array([[0.67, -0.15], [0.09, 0.48]])
    innovation_precision = np.array([[2.1, 0.11], [0.11, 1.4]])
    measurement = np.array([[0.8, 0.3], [-0.2, 0.6]])
    measurement_gram = measurement.T @ np.diag([0.9, 0.4]) @ measurement
    process = np.kron(np.eye(n), np.eye(b)) - np.kron(np.eye(n, k=-1), transition)
    reference = process.T @ np.kron(np.eye(n), innovation_precision) @ process + np.kron(
        np.eye(n), measurement_gram
    )
    diagonal = np.repeat((innovation_precision + measurement_gram)[None], n, axis=0)
    diagonal[:-1] = innovation_precision + transition.T @ innovation_precision @ transition
    diagonal[:-1] += measurement_gram
    asymmetry = np.max(np.abs(diagonal - diagonal.swapaxes(-1, -2)))
    assert 0 < asymmetry < 1e-15
    lower = np.repeat((-innovation_precision @ transition)[None], n - 1, axis=0)
    rhs = np.linspace(-0.3, 0.4, n * b)
    key = jax.random.key(5)

    def workload(diagonal):
        a = block_tridiagonal(diagonal, lower, stx.positive_definite, upper=None)
        assert a.H is a
        return (
            stx.solve(a, rhs),
            stx.logdet(a),
            stx.slogdet(a),
            stx.diagonal(stx.inv(a)),
            stx.sample(a, key, num_samples=3),
            stx.sample(stx.inv(a), key, num_samples=3),
        )

    queries = workload(diagonal)
    planned = plan(queries)
    assert {
        "block_tridiagonal_cholesky",
        "solve_block_bidiagonal",
        "diagonal_inv_block_tridiagonal",
    } <= names(planned)
    (factor_scan,) = (
        ins for ins in planned._program.body if ins.op == "_semiseparable_factor_scan"
    )
    assert k.declaration(factor_scan.op).kind == "factorization"
    (step,) = (arg for arg in factor_scan.inputs if isinstance(arg, Region))
    assert sum(ins.op == "cholesky" for ins in step.body) == 1
    factor = np.linalg.cholesky(reference)
    draws = jax.random.normal(key, (n * b, 3), dtype=jnp.float64)
    expected = (
        np.linalg.solve(reference, rhs),
        np.linalg.slogdet(reference)[1],
        np.linalg.slogdet(reference),
        np.diag(np.linalg.inv(reference)),
        factor @ draws,
        np.linalg.solve(factor.T, draws),
    )
    for result, reference_value in zip(planned.results(queries), expected, strict=True):
        np.testing.assert_allclose(ok(result), reference_value, rtol=2e-13, atol=2e-14)

    for perturbation in (1e-6, np.inf, np.nan):
        asymmetric = diagonal.copy()
        asymmetric[0, 0, 1] += perturbation
        for result in planned.results(workload(asymmetric)):
            assert result.status == stx.Status.VIOLATED
            values = result.value if isinstance(result.value, tuple) else (result.value,)
            assert all(np.isnan(value).all() for value in values)


def long_workload(n, symmetric):
    b = 4
    bands = tridiagonal_bands(n, b, symmetric=symmetric)
    properties = (stx.positive_definite,) if symmetric else ()
    a = block_tridiagonal(bands[1], bands[0], *properties, upper=bands[2])
    rhs = np.linspace(-0.3, 0.8, n * b * 2).reshape(n * b, 2)
    determinant = stx.logdet(a) if symmetric else stx.logabsdet(a)
    queries = (stx.solve(a, rhs), determinant, stx.diagonal(stx.inv(a)))
    if symmetric:
        queries += (stx.sample(a, jax.random.key(59), num_samples=2),)
    return bands, queries


@pytest.mark.slow
@pytest.mark.parametrize("symmetric", [True, False], ids=["cholesky", "lu"])
@pytest.mark.parametrize(
    "n", [16, pytest.param(250, marks=pytest.mark.slow), pytest.param(500, marks=pytest.mark.slow)]
)
def test_long_tridiagonal_plans_have_constant_size(n, symmetric):
    bands, queries = long_workload(n, symmetric)
    _, small_queries = long_workload(10, symmetric)
    joint = plan(queries)
    individual = tuple(plan(query) for query in queries)
    for actual, small in zip((*individual, joint), (*small_queries, small_queries), strict=True):
        assert len(actual._program.body) == len(plan(small)._program.body)
        assert sum(ins.op == "_semiseparable_factor_scan" for ins in actual._program.body) == 1
    factor_rule = "block_tridiagonal_cholesky" if symmetric else "block_tridiagonal_lu"
    assert {factor_rule, "solve_block_bidiagonal", "diagonal_inv_block_tridiagonal"} <= names(joint)

    matrix = dense_bands(bands, (-1, 0, 1), (n, n))
    bandwidth = 2 * bands[1].shape[1] - 1
    offsets = range(-bandwidth, bandwidth + 1)
    packed = np.zeros((len(offsets), len(matrix)))
    for offset in offsets:
        start = max(0, offset)
        values = matrix.diagonal(offset)
        packed[bandwidth - offset, start : start + len(values)] = values
    inverse = solve_banded((bandwidth, bandwidth), packed, np.eye(len(matrix)))
    sparse_lu = splu(csc_matrix(matrix))
    rhs = queries[0].vector
    expected = (
        sparse_lu.solve(rhs),
        np.log(np.abs(sparse_lu.U.diagonal())).sum(),
        inverse.diagonal(),
    )
    if symmetric:
        lower = cholesky_banded(packed[bandwidth:], lower=True)
        root = diags(
            [row[: len(matrix) - i] for i, row in enumerate(lower)], -np.arange(len(lower))
        )
        draws = jax.random.normal(queries[-1].key, rhs.shape, dtype=jnp.float64)
        expected += (root @ np.asarray(draws),)
    else:
        with pytest.raises(stx.PlanningError, match="positive_definite"):
            plan(
                stx.sample(
                    block_tridiagonal(bands[1], bands[0], upper=bands[2]), jax.random.key(59)
                )
            )
    separate = tuple(p.results(q) for p, q in zip(individual, queries, strict=True))
    for together, alone, reference in zip(joint.results(queries), separate, expected, strict=True):
        np.testing.assert_allclose(ok(together), reference, rtol=2e-13, atol=2e-14)
        np.testing.assert_allclose(ok(alone), reference, rtol=2e-13, atol=2e-14)


def test_plan_resolves_a_deep_instruction_chain():
    depth = 1700

    @reduction(Trace)
    def deep_trace(a: Dense):
        values = ask(stx.diagonal(a))
        for _ in range(depth):
            values = values + 1
        return k.sum(values)

    query = stx.trace(stx.dense(np.diag([2.0, 3.0])))
    planned = plan(query, rules=Rules((deep_trace, closure.diagonal_stored)))
    assert [ins.op for ins in planned._program.body].count("add") == depth
    assert ok(planned.results(query)) == 5 + 2 * depth


def test_local_lu_pivots_and_selected_inverse_with_complex_data():
    lower, diagonal, upper = tridiagonal_bands(4, 2)
    diagonal = diagonal[:, ::-1].copy() * (1 + 0.4j)
    upper = upper * (1 - 0.2j)
    a = block_tridiagonal(diagonal, lower, upper=upper)
    reference = dense_bands((lower, diagonal, upper), (-1, 0, 1), (4, 4))
    rhs = np.linspace(0.2, 0.8, 8)
    for operator, matrix in ((a, reference), (a.H, reference.conj().T)):
        queries = stx.solve(operator, rhs), stx.slogdet(operator), stx.diagonal(stx.inv(operator))
        planned = plan(queries)
        assert "block_tridiagonal_lu" in names(planned)
        references = (
            np.linalg.solve(matrix, rhs),
            np.linalg.slogdet(matrix),
            np.diag(np.linalg.inv(matrix)),
        )
        for result, expected in zip(planned.results(queries), references, strict=True):
            np.testing.assert_allclose(ok(result), expected, rtol=2e-13, atol=2e-14)
        cyclic = stx.solve(operator, rhs, method=CyclicReduction())
        np.testing.assert_allclose(ok(plan(cyclic).results(cyclic)), references[0], atol=2e-14)


@pytest.mark.parametrize("positive", [False, True])
def test_declarative_entries_and_diagonals_use_selected_inverse_blocks(backend, positive):
    array = backend.array
    count, width = 5, 2
    lower = np.array([[0.2, 0.1j], [-0.2j, 0.3]])
    main = np.array([[4, -0.3j], [0.3j, 5]])
    upper = lower.conj().T if positive else 0.5j * lower
    properties = (stx.positive_definite,) if positive else ()
    operator = block_tridiagonal(
        array(np.repeat(main[None], count, axis=0)),
        array(np.repeat(lower[None], count - 1, axis=0)),
        *properties,
        upper=array(np.repeat(upper[None], count - 1, axis=0)),
    )
    reference = sum(
        kron(diags(np.ones(count - abs(offset)), offset, shape=(count, count)), block)
        for offset, block in ((-1, lower), (0, main), (1, upper))
    ).tocsc()
    if not positive:
        operator, reference = operator.H, reference.conj().T.tocsc()
    n = count * width
    factor = splu(reference)
    inv_a = stx.inv(operator)

    def expected(rows, cols):
        rhs = np.zeros(n, dtype=reference.dtype)
        values = []
        for i, j in zip(rows, cols, strict=True):
            rhs[j] = 1
            values.append(factor.solve(rhs)[i])
            rhs[j] = 0
        return values

    rows, cols = (2, 0, 3, 6, 2), (0, 3, 3, 5, 0)
    queries = stx.linalg.entries(inv_a, rows, cols), stx.diagonal(inv_a), stx.diagonal(inv_a, 1)
    planned = stx.plan(queries, limits=stx.Limits(max_dense_entries=0, max_column_loops=0))
    assert "selected_inverse_block_cyclic" in names(planned)
    assert ("inverse_blocks_from_sqrt_factor" if positive else "selected_inverse_blocks") in names(
        planned
    )
    references = (
        expected(rows, cols),
        expected(range(n), range(n)),
        expected(range(n - 1), range(1, n)),
    )
    for answer, wanted in zip(planned.results(queries), references, strict=True):
        np.testing.assert_allclose(ok(answer), wanted, rtol=3e-13, atol=3e-14)

    entries_plan = stx.plan(queries[0], limits=stx.Limits(max_dense_entries=0, max_column_loops=0))
    rebound = replace(queries[0], rows=array([1, *rows[1:]]))
    result = entries_plan.results(rebound)
    assert result.status == stx.Status.VIOLATED
    assert np.isnan(to_host_array(result.value)).all()

    for indices in (((0, 3), (n - 1, 3)), (array([0, 3]), array([n - 1, 3]))):
        fallback = stx.linalg.entries(inv_a, *indices)
        fallback_plan = plan(fallback)
        assert "entries_apply" in names(fallback_plan)
        np.testing.assert_allclose(
            ok(fallback_plan.results(fallback)), expected(*indices), atol=3e-14
        )
        valid = replace(fallback, rows=array([3, 0]), cols=array([3, n - 1]))
        np.testing.assert_allclose(
            ok(fallback_plan.results(valid)), expected(*indices)[::-1], atol=3e-14
        )
        invalid = replace(fallback, cols=array([n, 3]))
        result = fallback_plan.results(invalid)
        assert result.status == stx.Status.VIOLATED
        assert np.isnan(to_host_array(result.value)).all()


def test_cholesky_promise_and_unresolved_block_pivot():
    lower = np.ones((1, 1, 1))
    d = np.array([[[1.0]], [[0.5]]])
    for a in (
        block_tridiagonal(d, lower, stx.positive_definite, upper=None),
        block_tridiagonal(4 * d, lower, stx.positive_definite, upper=-lower),
    ):
        q = stx.solve(a, np.ones(2))
        answer = plan(q).results(q)
        assert answer.status == stx.Status.VIOLATED
        assert np.isnan(answer.value).all()
    d[0] = 0
    a = block_tridiagonal(d, lower, upper=lower)
    for method in (None, CyclicReduction()):
        q = stx.solve(a, np.ones(2), method=method)
        answer = plan(q).results(q)
        # The cyclic ordering pivots on the second row, which is nonzero.
        if method is None:
            assert answer.status == stx.Status.UNRESOLVED
            assert np.isnan(answer.value).all()
        else:
            np.testing.assert_allclose(ok(answer), [0.5, 1])


@pytest.mark.slow
@pytest.mark.parametrize(
    ("n", "b"),
    [
        (1, 1),
        (5, 1),
        (7, 2),
        pytest.param(15, 3, marks=pytest.mark.slow),
        pytest.param(16, 4, marks=pytest.mark.slow),
        pytest.param(33, 2, marks=pytest.mark.slow),
    ],
)
def test_cyclic_reduction_against_sequential_and_dense(n, b):
    bands = tridiagonal_bands(n, b, symmetric=n % 2 == 1)
    a = block_tridiagonal(bands[1], bands[0], upper=bands[2])
    if n % 2 == 1:
        a = stx.assume(a, stx.positive_definite)
    matrix = dense_bands(bands, (-1, 0, 1), (n, n))
    rhs = np.linspace(-0.7, 0.9, 2 * n * b).reshape(n * b, 2)
    parallel = stx.solve(a, rhs, method=CyclicReduction())
    sequential = stx.solve(a, rhs)
    planned = plan(parallel)
    assert "solve_cyclic_reduction" in names(planned)
    assert "stx.structures.CyclicReduction()" in planned.explain()
    assert {instruction.op for instruction in planned._program.body}.isdisjoint({"map", "lu"})
    value = ok(planned.results(parallel))
    np.testing.assert_allclose(
        value, ok(plan(sequential).results(sequential)), rtol=2e-13, atol=2e-14
    )
    np.testing.assert_allclose(value, np.linalg.solve(matrix, rhs), rtol=2e-13, atol=2e-14)


def test_scalar_banded_qr_square_solve():
    bands = tuple(
        np.asarray(x) for x in ([0.5, 0.7, 0.6], [2.0, -4.0, 3.0, -3.0, 5.0], [1.0, 2.0, -1.0, 0.3])
    )
    matrix = sum(np.diag(values, offset) for values, offset in zip(bands, (-2, 0, 1), strict=True))
    a = stx.banded(bands, (-2, 0, 1))
    q = stx.solve(a, np.arange(5.0))
    qr_rules = RULES.without("banded_lu")
    planned = plan(q, rules=qr_rules)
    assert "banded_qr" in names(planned)
    np.testing.assert_allclose(
        ok(planned.results(q)), np.linalg.solve(matrix, q.vector), atol=2e-14
    )
    factor = stx.factor(a, rules=qr_rules, limits=NO_FORM)
    assert factor.ok
    assert isinstance(factor.factorization.factors[0], BandedQ)


@pytest.mark.slow
@pytest.mark.parametrize("wide", [True, False])
def test_complex_rectangular_least_squares(wide):
    rng = np.random.default_rng(91)
    offsets = (-1, 0, 1)
    bands = tuple(rng.normal(size=(n, 2, 2)) + 0.3j * rng.normal(size=(n, 2, 2)) for n in (3, 3, 2))
    base = block_banded(bands, offsets, block_shape=(4, 3))
    reference = dense_bands(bands, offsets, (4, 3))
    a, matrix = (base.H, reference.conj().T) if wide else (base, reference)
    rhs = rng.normal(size=(a.shape[0], 2))
    query = stx.lstsq(a, rhs)
    planned = plan(query)
    assert "banded_qr" in names(planned)
    expected = np.linalg.lstsq(matrix, rhs, rcond=None)[0]
    np.testing.assert_allclose(ok(planned.results(query)), expected, rtol=2e-13, atol=2e-14)


def test_periodic_corners_use_woodbury():
    n, b = 4, 2
    bands = tridiagonal_bands(n, b)
    corner_lower = np.array([[0.3, 0.2], [-0.1, 0.4]])
    corner_upper = np.array([[0.1, -0.4], [0.3, 0.2]])
    lower, diagonal, upper = bands
    periodic = periodic_block_tridiagonal(diagonal, lower, upper, corner_lower, corner_upper)
    matrix = dense_bands(bands, (-1, 0, 1), (n, n))
    matrix[-b:, :b], matrix[:b, -b:] = corner_lower, corner_upper
    rhs = np.linspace(-0.5, 0.6, n * b)
    queries = stx.solve(periodic, rhs), stx.slogdet(periodic)
    planned = plan(queries)
    assert {"woodbury", "determinant_lemma", "projected_inverse_qr"} <= names(planned)
    solution, determinant = planned.results(queries)
    np.testing.assert_allclose(ok(solution), np.linalg.solve(matrix, rhs), atol=2e-14)
    np.testing.assert_allclose(ok(determinant), np.linalg.slogdet(matrix), atol=2e-14)


def test_border_uses_block_elimination():
    n, b = 4, 2
    bands = tridiagonal_bands(n, b)
    base = block_tridiagonal(bands[1], bands[0], upper=bands[2])
    core = dense_bands(bands, (-1, 0, 1), (n, n))
    rows = np.arange(2 * n * b, dtype=float).reshape(2, n * b) / 40
    corner = np.array([[2.1, 0.05], [-0.1, 3.0]])
    border = bordered_block_banded(base, np.concatenate((rows, corner), axis=1))
    matrix = np.block([[core, rows.T], [rows, corner]])
    rhs = np.linspace(-0.5, 0.6, n * b + 2)
    queries = stx.solve(border, rhs), stx.slogdet(border)
    planned = plan(queries)
    assert {"eliminate_block", "projected_inverse_qr"} <= names(planned)
    solution, determinant = planned.results(queries)
    np.testing.assert_allclose(ok(solution), np.linalg.solve(matrix, rhs), atol=2e-14)
    np.testing.assert_allclose(ok(determinant), np.linalg.slogdet(matrix), atol=2e-14)


@pytest.mark.slow
@pytest.mark.parametrize("method", [None, CyclicReduction()])
def test_jax_jit_grad_and_jvp_match_dense(method):
    lower, diagonal, upper = (jnp.asarray(x) for x in tridiagonal_bands(3, 2, symmetric=True))
    shift = jnp.broadcast_to(jnp.eye(2), diagonal.shape)
    matrix = jnp.asarray(dense_bands((lower, diagonal, upper), (-1, 0, 1), (3, 3)))
    rhs = jnp.linspace(-1, 1, matrix.shape[0])

    def query(t):
        a = block_tridiagonal(diagonal + t * shift, lower, stx.positive_definite, upper=None)
        return stx.solve(a, rhs, method=method)

    planned = plan(query(0.0))

    def value(t):
        return planned(query(t))

    def dense(t):
        return jnp.linalg.solve(matrix + t * jnp.eye(matrix.shape[0]), rhs)

    for actual, expected in zip(
        jit_value_and_derivatives(value), jit_value_and_derivatives(dense), strict=True
    ):
        np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)


@pytest.mark.slow
@pytest.mark.parametrize("symmetric", [True, False], ids=["cholesky", "lu"])
def test_jax_direct_query_derivatives_match_dense(symmetric):
    bands = tridiagonal_bands(3, 2, symmetric=symmetric)
    lower, diagonal, upper = map(jnp.asarray, bands)
    matrix = jnp.asarray(dense_bands(bands, (-1, 0, 1), (3, 3)))
    rhs = jnp.linspace(0.1, 1, 12).reshape(6, 2)
    properties = (stx.positive_definite,) if symmetric else ()

    def queries(t):
        a = block_tridiagonal(diagonal + t * jnp.eye(2), lower, *properties, upper=upper)
        determinant = stx.logdet(a) if symmetric else stx.logabsdet(a)
        return stx.solve(a, rhs), determinant, stx.diagonal(stx.inv(a))

    planned = plan(queries(0.0))

    def pack(solution, determinant, diagonal):
        return jnp.concatenate((solution.ravel(), determinant[None], diagonal))

    def value(t):
        return pack(*planned(queries(t)))

    def reference(t):
        a = matrix + t * jnp.eye(6)
        return pack(
            jnp.linalg.solve(a, rhs), jnp.linalg.slogdet(a)[1], jnp.linalg.inv(a).diagonal()
        )

    for actual, expected in zip(
        jit_value_and_derivatives(value), jit_value_and_derivatives(reference), strict=True
    ):
        np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)


@pytest.mark.slow
@pytest.mark.parametrize("inverse", [False, True])
def test_sample_jax_differentiates_the_root_with_the_same_key(inverse):
    bands = tridiagonal_bands(3, 2, symmetric=True)
    lower, diagonal, _ = map(jnp.asarray, bands)
    matrix = jnp.asarray(dense_bands(bands, (-1, 0, 1), (3, 3)))
    key = jax.random.key(31)
    noise = jax.random.normal(key, (6,), dtype=matrix.dtype)

    def query(t):
        a = block_tridiagonal(diagonal + t * jnp.eye(2), lower, stx.positive_definite, upper=None)
        return stx.sample(stx.inv(a) if inverse else a, key)

    planned = plan(query(0.0))

    def value(t):
        return planned(query(t))

    def reference(t):
        root = jnp.linalg.cholesky(matrix + t * jnp.eye(6))
        if inverse:
            return jax.scipy.linalg.solve_triangular(root.T, noise, lower=False)
        return root @ noise

    for actual, expected in zip(
        jit_value_and_derivatives(value), jit_value_and_derivatives(reference), strict=True
    ):
        np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)


@pytest.mark.slow
@pytest.mark.parametrize("backend", ["jax", "torch", "numpy"])
@pytest.mark.parametrize(
    ("n", "dtype"),
    [(0, "complex128"), (1, "float32"), (2, "complex64"), (3, "float64"), (3, "complex128")],
)
def test_block_scans_across_backends(backend, n, dtype):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        array = torch.from_numpy
    else:
        array = jnp.asarray if backend == "jax" else np.asarray
    width = 2
    rtol = 32 * np.finfo(np.empty((), dtype=dtype).real.dtype).eps
    rng = np.random.default_rng(91)
    with use_backend(backend):
        key = jax.random.key(7) if backend == "jax" else array(np.asarray(7, dtype=np.int64))
        for symmetric in (True, False):
            lower, diagonal, upper = tridiagonal_bands(n, width, symmetric=symmetric)
            if np.dtype(dtype).kind == "c":
                lower = lower + 0.1j * rng.normal(size=lower.shape)
                imag = 0.1 * rng.normal(size=diagonal.shape)
                diagonal = diagonal + 1j * (imag - imag.swapaxes(-1, -2) if symmetric else imag)
                if symmetric:
                    upper = lower.swapaxes(-1, -2).conj()
            bands = tuple(x.astype(dtype) for x in (lower, diagonal, upper))
            properties = (stx.positive_definite,) if symmetric else ()
            a = block_tridiagonal(
                array(bands[1]), array(bands[0]), *properties, upper=array(bands[2])
            )
            rhs = np.linspace(0.1, 1.0, 2 * n * width, dtype=dtype).reshape(n * width, 2)
            determinant = stx.logdet(a) if symmetric else stx.logabsdet(a)
            queries = (stx.solve(a, array(rhs)), determinant, stx.diagonal(stx.inv(a)))
            matrix = dense_bands(bands, (-1, 0, 1), (n, n))
            expected = (
                np.linalg.solve(matrix, rhs),
                np.linalg.slogdet(matrix)[1],
                np.linalg.inv(matrix).diagonal(),
            )
            if symmetric:
                queries += (stx.sample(a, key, num_samples=2),)
                noise = stx.sample(
                    stx.identity(n * width, dtype=np.dtype(dtype)), key, num_samples=2
                )
                expected += (
                    np.linalg.cholesky(matrix) @ np.asarray(ok(plan(noise).results(noise))),
                )
            for result, reference in zip(plan(queries).results(queries), expected, strict=True):
                np.testing.assert_allclose(ok(result), reference, rtol=rtol, atol=rtol)


@pytest.mark.torch
def test_pytorch_cpu_block_routes():
    torch = pytest.importorskip("torch")
    n, b = 5, 2
    bands = tridiagonal_bands(n, b, symmetric=True)
    matrix = torch.tensor(dense_bands(bands, (-1, 0, 1), (n, n)))
    lower, diagonal, upper = tuple(torch.tensor(array) for array in bands)
    a = block_tridiagonal(diagonal, lower, stx.positive_definite, upper=None)
    rhs = torch.linspace(-0.2, 0.9, n * b, dtype=matrix.dtype)
    key = torch.tensor(82, dtype=torch.int64)
    queries = (
        stx.solve(a, rhs),
        stx.solve(a, rhs, method=CyclicReduction()),
        stx.solve(block_tridiagonal(diagonal, lower, upper=upper * 0.5), rhs),
        stx.lstsq(a, rhs),
        stx.diagonal(stx.inv(a)),
        stx.logdet(a),
        stx.sample(a, key),
        stx.sample(stx.inv(a), key),
    )
    changed = torch.tensor(dense_bands((bands[0], bands[1], bands[2] * 0.5), (-1, 0, 1), (n, n)))
    solution = torch.linalg.solve(matrix, rhs)
    noise_query = stx.sample(stx.identity(n * b, dtype=diagonal.dtype), key)
    noise = ok(plan(noise_query).results(noise_query))
    root = torch.linalg.cholesky(matrix)
    expected = (
        solution,
        solution,
        torch.linalg.solve(changed, rhs),
        solution,
        torch.linalg.inv(matrix).diag(),
        torch.linalg.slogdet(matrix).logabsdet,
        root @ noise,
        torch.linalg.solve(root.T, noise),
    )
    for query, reference in zip(queries, expected, strict=True):
        value = ok(plan(query).results(query))
        torch.testing.assert_close(value, reference, rtol=2e-13, atol=2e-14)

    corner_lower, corner_upper = lower[0], upper[0]
    periodic = periodic_block_tridiagonal(diagonal, lower, upper, corner_lower, corner_upper)
    matrix[-b:, :b], matrix[:b, -b:] = corner_lower, corner_upper
    torch.testing.assert_close(periodic.matvec(rhs), matrix @ rhs)
    query = stx.solve(periodic, rhs)
    torch.testing.assert_close(ok(plan(query).results(query)), torch.linalg.solve(matrix, rhs))


PACKAGE = "structax.families.block_banded"

RULE_NAMES = (
    "selected_inverse_entries",
    "inverse_blocks_tangent",
    "inverse_blocks_pullback",
    "inverse_blocks_from_sqrt_factor",
    "selected_inverse_blocks",
    "solve_block_cyclic_auto",
    "slogdet_block_cyclic",
    "logdet_block_cyclic",
    "selected_inverse_block_cyclic",
    "diagonal_block_bidiagonal",
    "trace_block_bidiagonal",
    "diagonal_inv_block_bidiagonal",
    "combine_block_banded_terms",
    "multiply_block_banded",
    "combine_block_diagonal_terms",
    "combine_mapped_direct_sum_diagonal",
    "multiply_aligned_block_diagonal",
    "through_block_closure",
    "block_closure_form",
    "apply_structured_block_bidiagonal",
    "empty_block_banded",
    "block_tridiagonal_cholesky",
    "block_tridiagonal_lu",
    "solve_block_bidiagonal",
    "solve_structured_block_bidiagonal",
    "solve_dplr_block_bidiagonal",
    "slogdet_structured_block_bidiagonal",
    "logdet_structured_block_bidiagonal",
    "trace_bidiagonal_inverse_product",
    "slogdet_block_bidiagonal",
    "diagonal_inv_block_tridiagonal",
    "solve_cyclic_reduction",
    "banded_qr",
    "least_squares_banded",
    "solvable_banded_qr",
    "slogdet_banded_q",
    "projected_inverse_qr",
    "logdet_block_banded_pullback",
    "logdet_block_banded_tangent",
    "logabsdet_block_banded_pullback",
    "logabsdet_block_banded_tangent",
    "slogdet_block_banded_pullback",
    "slogdet_block_banded_tangent",
)


def test_exports_and_rule_inventory_are_preserved():
    package = import_module(PACKAGE)
    exported = (
        BandedQ,
        BlockBanded,
        BlockBidiagonal,
        block_banded,
        block_bidiagonal,
        block_tridiagonal,
        bordered_block_banded,
        periodic_block_tridiagonal,
    )
    for value in exported:
        assert getattr(package, value.__name__) is value
        if value.__name__ in stx.structures.__all__:
            assert getattr(stx.structures, value.__name__) is value
        else:
            assert value in package.CODECS.builtin
    assert stx.structures.CyclicReduction is stx.methods.CyclicReduction
    assert package.RULES is rules
    assert rules is import_module(f"{PACKAGE}.rules").rules
    assert tuple(rule.name for rule in rules) == RULE_NAMES
    assert Counter(rule.kind for rule in rules) == {
        "reduction": 23,
        "factorization": 11,
        "tangent": 4,
        "derivative": 4,
        "rewrite": 1,
    }
    assert all(rule in stx.api.default_rules for rule in rules)


@pytest.mark.parametrize("backend", ("numpy", "jax"))
@pytest.mark.parametrize("positive", (False, True))
def test_solve_logdet_and_cyclic_reduction(backend, positive):
    convert = np.asarray if backend == "numpy" else jnp.asarray
    rng = np.random.default_rng(82)
    lower = rng.normal(scale=0.1, size=(4, 2, 2))
    diagonal = np.repeat(np.array([[[4.0, 0.2], [0.2, 3.0]]]), 5, axis=0)
    upper = lower.swapaxes(-1, -2) if positive else lower * 0.3
    matrix = np.zeros((10, 10))
    for i, d in enumerate(diagonal):
        matrix[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = d
    for i, (lo, up) in enumerate(zip(lower, upper, strict=True)):
        matrix[2 * i + 2 : 2 * i + 4, 2 * i : 2 * i + 2] = lo
        matrix[2 * i : 2 * i + 2, 2 * i + 2 : 2 * i + 4] = up
    rhs = rng.normal(size=(10, 2))
    with jax.enable_x64(), use_backend(backend):
        properties = (stx.positive_definite,) if positive else ()
        operator = block_tridiagonal(
            convert(diagonal), convert(lower), *properties, upper=convert(upper)
        )
        queries = (
            stx.solve(operator, convert(rhs)),
            stx.solve(operator, convert(rhs), method=CyclicReduction()),
            stx.logdet(operator) if positive else stx.slogdet(operator),
        )
        plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=0))
        assert "solve_cyclic_reduction" in {r.name for r in plan.rules_used}
        results = plan.results(queries)
        assert all(np.all(np.asarray(r.ok)) for r in results)
        for result in results[:2]:
            np.testing.assert_allclose(result.value, np.linalg.solve(matrix, rhs), atol=2e-13)
        expected = np.linalg.slogdet(matrix)[1] if positive else np.linalg.slogdet(matrix)
        np.testing.assert_allclose(results[2].value, expected, atol=2e-13)


@pytest.mark.slow
@pytest.mark.parametrize("backend", ("numpy", "jax"))
def test_bordered_block_banded_solve_and_determinant(backend):
    convert = np.asarray if backend == "numpy" else jnp.asarray
    main = np.array([4.0, 5.0, 6.0])
    off = np.array([0.2, -0.3])
    core = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
    border = np.array([[0.1, 0.3, -0.2]])
    corner = np.array([[2.0]])
    matrix = np.block([[core, border.T], [border, corner]])
    rhs = np.arange(4.0)
    with jax.enable_x64(), use_backend(backend):
        operator = block_tridiagonal(convert(main[:, None, None]), convert(off[:, None, None]))
        bordered = bordered_block_banded(operator, convert(border), boundary_block=convert(corner))
        queries = stx.solve(bordered, convert(rhs)), stx.slogdet(bordered)
        plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=0))
        assert "eliminate_block" in {r.name for r in plan.rules_used}
        solution, determinant = plan.results(queries)
        assert np.all(solution.ok) and np.all(determinant.ok)
        np.testing.assert_allclose(solution.value, np.linalg.solve(matrix, rhs), atol=2e-13)
        np.testing.assert_allclose(determinant.value, np.linalg.slogdet(matrix), atol=2e-13)


@pytest.mark.parametrize(
    *representative_cases(
        (
            "n",
            [
                16,
                pytest.param(250, marks=pytest.mark.slow),
                pytest.param(500, marks=pytest.mark.slow),
            ],
        ),
        ("symmetric", [True, False]),
    )
)
def test_long_tridiagonal_plans_have_constant_size_smoke(n, symmetric):
    test_long_tridiagonal_plans_have_constant_size(n, symmetric)


@pytest.mark.parametrize(
    *representative_cases(
        (
            ("n", "dtype"),
            [
                (0, "complex128"),
                (1, "float32"),
                (2, "complex64"),
                (3, "float64"),
                (3, "complex128"),
            ],
        ),
        ("backend", ["jax", "torch", "numpy"]),
    )
)
def test_block_scans_across_backends_smoke(backend, n, dtype):
    test_block_scans_across_backends(backend, n, dtype)


@pytest.mark.parametrize(
    *representative_cases(
        (
            ("n", "b"),
            [
                (1, 1),
                (5, 1),
                (7, 2),
                pytest.param(15, 3, marks=pytest.mark.slow),
                pytest.param(16, 4, marks=pytest.mark.slow),
                pytest.param(33, 2, marks=pytest.mark.slow),
            ],
        )
    )
)
def test_cyclic_reduction_against_sequential_and_dense_smoke(n, b):
    test_cyclic_reduction_against_sequential_and_dense(n, b)


@pytest.mark.parametrize(*representative_cases(("wide", [True, False])))
def test_complex_rectangular_least_squares_smoke(wide):
    test_complex_rectangular_least_squares(wide)


@pytest.mark.parametrize(*representative_cases(("method", [None, CyclicReduction()])))
def test_jax_jit_grad_and_jvp_match_dense_smoke(method):
    test_jax_jit_grad_and_jvp_match_dense(method)


@pytest.mark.parametrize(*representative_cases(("symmetric", [True, False])))
def test_jax_direct_query_derivatives_match_dense_smoke(symmetric):
    test_jax_direct_query_derivatives_match_dense(symmetric)


@pytest.mark.parametrize(*representative_cases(("inverse", [False, True])))
def test_sample_jax_differentiates_the_root_with_the_same_key_smoke(inverse):
    test_sample_jax_differentiates_the_root_with_the_same_key(inverse)


@pytest.mark.parametrize(*representative_cases(("backend", ("numpy", "jax"))))
def test_bordered_block_banded_solve_and_determinant_smoke(backend):
    test_bordered_block_banded_solve_and_determinant(backend)


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_cyclic_reduction_optional_residual_and_pivots(backend):
    if backend == "torch":
        array = pytest.importorskip("torch").as_tensor
    else:
        array = jnp.asarray if backend == "jax" else np.asarray
    with use_backend(backend):
        diagonal = array(np.array([1, 1e-5], np.float32))[:, None, None]
        off = array(np.ones((1, 1, 1), np.float32))
        op = block_tridiagonal(diagonal, off, upper=off)
        rhs = array(np.array([[0.3, 0], [1.2, 0]], np.float32))
        strict = stx.solve(op, rhs, method=CyclicReduction(rtol=0))
        unchecked = stx.results(strict, verify_residuals=False)
        assert np.asarray(unchecked.ok).all()
        assert np.isnan(np.asarray(unchecked.diagnostics.backward_error)).all()
        np.testing.assert_array_equal(
            stx.results(strict).status,
            [stx.Status.NOT_CONVERGED, stx.Status.OK],
        )
        loose = stx.solve(op, rhs, method=CyclicReduction(rtol=0.1))
        np.testing.assert_array_equal(stx.compute(loose, errors="raise"), unchecked.value)
        zero_pivot = block_tridiagonal(0 * diagonal, off, upper=off)
        query = stx.solve(zero_pivot, rhs, method=CyclicReduction())
        assert (
            np.asarray(stx.results(query, verify_residuals=False).status) == stx.Status.UNRESOLVED
        ).all()
