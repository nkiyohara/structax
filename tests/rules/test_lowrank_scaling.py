from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases
from support.lowrank import low_rank_problem, operator

import structax as stx
from structax.api import default_rules
from structax.calculus.update_parts import lowrank_choices, weighted_lowrank_parts
from structax.generic.closure import logdet_lowrank_update
from structax.generic.identities import woodbury
from structax.ir import Builder, Value
from structax.planner.search import _Search
from structax.queries import LogDet


def factorizations(plan):
    return [
        (ins.op, tuple(map(int, ins.outputs[0].shape)))
        for ins in plan._program.body
        if ins.op in ("cholesky", "lu", "eigh")
    ]


def check_answers(plan, queries, reference, rhs):
    solution, determinant = plan.results(queries)
    assert solution.ok and determinant.ok
    phase, magnitude = np.linalg.slogdet(reference)
    np.testing.assert_allclose(solution.value, np.linalg.solve(reference, rhs), atol=3e-14, rtol=0)
    expected = (phase, magnitude) if isinstance(determinant.value, tuple) else magnitude
    np.testing.assert_allclose(determinant.value, expected, atol=3e-14, rtol=0)


@pytest.fixture
def expansions(monkeypatch):
    calls = []
    expand = _Search.expand

    def count(self, goal):
        calls.append(goal)
        return expand(self, goal)

    monkeypatch.setattr(_Search, "expand", count)
    return calls


@pytest.mark.slow
@pytest.mark.parametrize(
    "n,k",
    [
        (30, 1),
        (30, 3),
        (30, 6),
        pytest.param(30, 10, marks=pytest.mark.slow),
        pytest.param(30, 20, marks=pytest.mark.slow),
        pytest.param(60, 15, marks=pytest.mark.slow),
    ],
)
def test_grouped_solve_and_logdet(n, k, expansions):
    diagonal, factors, rhs = low_rank_problem(n, k)
    matrix = operator(diagonal, factors)
    queries = (stx.solve(matrix, rhs), stx.logdet(matrix))
    reference = np.diag(diagonal) + factors @ factors.T

    default = stx.plan(queries)
    assert len(expansions) < 220 * k + 150
    assert all(rows * cols <= n for _, (rows, cols) in factorizations(default))
    check_answers(default, queries, reference, rhs)

    # With rank-one leaves the default form limit is n, so larger cores need an explicit limit.
    plan = default
    if k**2 > n:
        expansions.clear()
        plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=k**2))
        assert len(expansions) < 250 * k + 3 * k**2 + 150
    assert factorizations(plan) == [("cholesky", (k, k))]
    assert "[shared by solve(K, y), logdet(K)]" in plan.explain()
    if k > 1:
        assert plan.explain().count("grouped update") == 2
    if plan is not default:
        check_answers(plan, queries, reference, rhs)


@pytest.mark.slow
@pytest.mark.parametrize("n,k,form", [(30, 6, 4), pytest.param(30, 30, 1, marks=pytest.mark.slow)])
def test_canonical_peeling_when_the_group_does_not_fit(n, k, form, expansions):
    diagonal, factors, rhs = low_rank_problem(n, k)
    matrix = operator(diagonal, factors)
    queries = (stx.solve(matrix, rhs), stx.logdet(matrix))
    plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=form))
    assert len(expansions) < 200 * k
    assert all(rows * cols <= form for _, (rows, cols) in factorizations(plan))
    assert len(factorizations(plan)) <= k

    # The only coefficient sums the planner visits are successive prefixes.
    original = plan._graph.roots[1][0].operator.values
    coefficients = {
        tuple(goal.operator.values)
        for goal in plan._graph.candidates
        if getattr(goal, "query", None) is LogDet
        and isinstance(goal.operator.read(), type(matrix))
        and goal.operator.values
        and goal.operator.values[0] is original[0]
    }
    assert coefficients == {original[:size] for size in range(2, k + 2)}
    check_answers(plan, queries, np.diag(diagonal) + factors @ factors.T, rhs)


def test_canonical_choices_keep_kronecker_and_selection_updates():
    base = stx.identity(12)
    u = np.linspace(0.1, 0.5, 12)[:, None]
    v = stx.low_rank(u[::-1].copy())
    grid = stx.kron(stx.low_rank(u[:3]), stx.diag(np.arange(1.0, 5.0), stx.positive_definite))
    other = stx.kron(stx.diag(np.arange(1.0, 4.0)), stx.diag(np.arange(1.0, 5.0)))
    picks = stx.selection(np.array([1, 3]), 12)
    selected = picks.H @ stx.diag(np.array([0.2, 0.3])) @ picks
    matrix = base + grid + stx.low_rank(u) + other + v + selected
    assert [choice for _, choice in lowrank_choices(matrix)] == [(1, 2, 4, 5), 1, 4, 5]

    # A Kronecker base is still available when the ordinary update is peeled.
    matrix = grid + other + v
    assert [choice for _, choice in lowrank_choices(matrix)] == [(0, 2), 0, 2]
    query = stx.solve(matrix, np.ones(12))
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=16))
    result = plan.results(query)
    assert result.ok
    reference = (
        np.kron(u[:3] @ u[:3].T + np.diag(np.arange(1.0, 4.0)), np.diag(np.arange(1.0, 5.0)))
        + u[::-1] @ u[::-1].T
    )
    np.testing.assert_allclose(result.value, np.linalg.solve(reference, np.ones(12)))


def test_grouped_rectangular_kronecker_update():
    diagonal, factors, rhs = low_rank_problem(12, 5)
    first, second = factors[:2, :4], factors[:6, :3]
    grid = stx.kron(stx.dense(first), stx.dense(second))
    vector = factors[:, 4:]
    matrix = stx.diag(diagonal) + grid + stx.low_rank(vector)
    queries = stx.solve(matrix, rhs), stx.slogdet(matrix)
    plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=49))
    reference = np.diag(diagonal) + np.kron(first, second) + vector @ vector.T
    assert factorizations(plan) == [("lu", (7, 7))]
    check_answers(plan, queries, reference, rhs)


def test_grouped_selection_and_dense_update():
    diagonal, factors, rhs = low_rank_problem(12, 1)
    indices = np.array([2, 9])
    entries = np.array([0.4, 0.7])
    picks = stx.selection(indices, diagonal.size)
    selected = picks.H @ stx.diag(entries, stx.positive_definite) @ picks
    matrix = operator(diagonal, factors) + 0.8 * selected
    queries = stx.solve(matrix, rhs), stx.logdet(matrix)
    plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=9))
    reference = np.diag(diagonal) + factors @ factors.T
    reference[indices, indices] += 0.8 * entries
    check_answers(plan, queries, reference, rhs)

    # Exercise the batched alternative even when folding the selection into D costs less.
    def grouped(a):
        return (
            (label, choice) for label, choice in lowrank_choices(a) if isinstance(choice, tuple)
        )

    rules = default_rules.without(woodbury.name, logdet_lowrank_update.name).extend(
        replace(woodbury, choices=lambda a: grouped(a.operand)),
        replace(logdet_lowrank_update, choices=grouped),
    )
    plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=9), rules=rules)
    assert factorizations(plan) == [("cholesky", (3, 3))]
    check_answers(plan, queries, reference, rhs)


def test_grouped_rectangular_middle_and_complex_weight():
    diagonal, factors, rhs = low_rank_problem(12, 7)
    u, v, x, y = factors[:, :2], factors[:, 2:4], factors[:, 4:5], factors[:, 5:]
    c = np.array([[0.3, -0.4]])
    w = 0.6 + 0.2j
    matrix = stx.diag(diagonal) + w * (stx.dense(x) @ stx.dense(c) @ stx.dense(y).H)
    matrix -= 0.2 * stx.low_rank(u, v)
    queries = stx.solve(matrix, rhs), stx.slogdet(matrix)
    plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=9))
    reference = np.diag(diagonal) + w * (x @ c @ y.T) - 0.2 * (u @ v.T)
    assert factorizations(plan) == [("lu", (3, 3))]
    check_answers(plan, queries, reference, rhs)


def test_grouping_keeps_dynamic_weights_symbolic():
    diagonal, factors, _ = low_rank_problem(12, 3)
    inner = Value((), np.dtype("float64"))
    outer = Value((), np.dtype("float64"))
    middle = stx.identity(2) + stx.diag(np.array([0.3, 0.4])) * inner
    basis = stx.dense(factors[:, :2])
    matrix = stx.diag(diagonal) + (basis @ middle @ basis.H) * outer
    matrix += stx.low_rank(factors[:, 2:])
    with Builder((inner, outer)) as builder:
        _, _, center, _, _ = weighted_lowrank_parts(matrix, (1, 2))
        assert len(tuple(woodbury.body(stx.inv(matrix), choice=(1, 2)))) == 1
    assert not builder.body
    assert center.blocks[0].factors[0].weights == (outer,)
    assert center.blocks[0].factors[1] is middle


def test_indefinite_grouped_update_violates_logdet():
    diagonal = np.linspace(1.0, 2.0, 12)
    u, v = np.eye(12, 2).T
    matrix = stx.diag(diagonal, stx.positive_definite) - 2 * stx.low_rank(u[:, None])
    matrix -= 0.1 * stx.low_rank(v[:, None])
    limits = stx.Limits(max_dense_entries=4)
    logdet = stx.logdet(matrix)
    plan = stx.plan(logdet, limits=limits)
    assert "grouped update" in plan.explain()
    result = plan.results(logdet)
    assert int(result.status) == int(stx.Status.VIOLATED)
    assert np.isnan(result.value)

    rhs = np.ones_like(diagonal)
    queries = stx.solve(matrix, rhs), stx.slogdet(matrix)
    plan = stx.plan(queries, limits=limits)
    reference = np.diag(diagonal) - 2 * np.outer(u, u) - 0.1 * np.outer(v, v)
    check_answers(plan, queries, reference, rhs)


@pytest.mark.slow
def test_grouped_jit_grad_and_jvp():
    _check_grouped_jit_grad_and_jvp(9, 3)


def test_grouped_jit_grad_and_jvp_smoke():
    _check_grouped_jit_grad_and_jvp(4, 2)


def _check_grouped_jit_grad_and_jvp(n, rank):
    diagonal, factors, rhs = map(jnp.asarray, low_rank_problem(n, rank))
    limits = stx.Limits(max_dense_entries=rank**2)

    def structured(u):
        matrix = operator(diagonal, u)
        x, determinant = stx.compute((stx.solve(matrix, rhs), stx.logdet(matrix)), limits=limits)
        return jnp.vdot(rhs, x) + determinant

    def dense(u):
        matrix = jnp.diag(diagonal) + u @ u.T
        return jnp.vdot(rhs, jnp.linalg.solve(matrix, rhs)) + jnp.linalg.slogdet(matrix)[1]

    direction = jnp.cos(factors)
    np.testing.assert_allclose(jax.jit(structured)(factors), dense(factors), atol=3e-14)
    np.testing.assert_allclose(jax.grad(structured)(factors), jax.grad(dense)(factors), atol=3e-14)
    np.testing.assert_allclose(
        jax.jvp(structured, (factors,), (direction,)),
        jax.jvp(dense, (factors,), (direction,)),
        atol=3e-14,
    )


@pytest.mark.torch
def test_grouped_torch_cpu():
    torch = pytest.importorskip("torch")
    diagonal, factors, rhs = low_rank_problem(12, 4)
    matrix = operator(torch.from_numpy(diagonal), torch.from_numpy(factors))
    queries = stx.solve(matrix, torch.from_numpy(rhs)), stx.logdet(matrix)
    plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=16))
    assert factorizations(plan) == [("cholesky", (4, 4))]
    check_answers(plan, queries, np.diag(diagonal) + factors @ factors.T, rhs)


@pytest.mark.parametrize(
    *representative_cases(
        (
            "n,k",
            [
                (30, 1),
                (30, 3),
                (30, 6),
                pytest.param(30, 10, marks=pytest.mark.slow),
                pytest.param(30, 20, marks=pytest.mark.slow),
                pytest.param(60, 15, marks=pytest.mark.slow),
            ],
        )
    )
)
def test_grouped_solve_and_logdet_smoke(n, k, expansions):
    test_grouped_solve_and_logdet(n, k, expansions)


@pytest.mark.parametrize(
    *representative_cases(
        ("n,k,form", [(30, 6, 4), pytest.param(30, 30, 1, marks=pytest.mark.slow)])
    )
)
def test_canonical_peeling_when_the_group_does_not_fit_smoke(n, k, form, expansions):
    test_canonical_peeling_when_the_group_does_not_fit(n, k, form, expansions)
