"""Planner layering and behavior across trial compilation boundaries."""

from dataclasses import replace
from itertools import permutations

import numpy as np
import pytest
from test_layers import (
    ALLOWED_CROSS_PACKAGE_PRIVATE_IMPORTS,
    _runtime_graph_and_private_imports,
    _strongly_connected_components,
)

import structax as sx
from structax import kernels
from structax.planner.assemble import LimitExceeded, assemble
from structax.planner.extract import extract
from structax.planner.preconditioners import chan, strang
from structax.planner.search import search
from structax.planner.structure import split
from structax.queries import Trace
from structax.rules import Rules, closure, default_rules, factorizations, reduction, shapes


@pytest.fixture(autouse=True)
def numpy_backend():
    with sx.use_backend("numpy"):
        yield


def test_planner_runtime_import_graph_is_a_dag():
    modules, edges, private = _runtime_graph_and_private_imports()
    planner = {name for name in modules if name.startswith("structax.planner.")}
    internal = {name: edges[name] & planner for name in planner}
    sccs = _strongly_connected_components(planner, internal)
    cycle_edges = {(u, v) for scc in sccs for u in scc for v in internal[u] if v in scc}
    assert sccs == []
    assert cycle_edges == set()
    # Also reject paths that leave the planner and return through another package.
    assert not any(
        planner.intersection(scc) for scc in _strongly_connected_components(modules, edges)
    )
    assert private <= ALLOWED_CROSS_PACKAGE_PRIVATE_IMPORTS


@pytest.mark.parametrize("resource", ["flops", "memory"])
def test_assembly_carries_measurements_and_api_explains_limits(resource):
    query = sx.apply(sx.diag(np.arange(1.0, 5.0)), np.ones(4))
    graph = search(split(query)[0], default_rules, sx.Limits(), check=True)
    choice = extract(graph)
    work = assemble(graph, choice).program.work
    limited = replace(graph, limits=sx.Limits(**{resource: 0}))
    with pytest.raises(LimitExceeded) as signal:
        assemble(limited, choice)
    assert signal.value.work == work
    assert signal.value.column_loops is None
    with pytest.raises(sx.PlanningError) as failed:
        sx.plan(query, limits=limited.limits)
    task = failed.value.task()
    assert task["required_limits"][resource] == int(getattr(work, resource))
    assert task["exceeded"][resource]["limit"] == 0
    assert failed.value.query == "apply(K, y)"
    assert failed.value.options == (f"limits=sx.Limits({resource}={int(getattr(work, resource))})",)
    assert sx.plan(query, limits=sx.Limits(**task["required_limits"]))


def test_column_loop_limit_is_structured_and_keeps_its_remedy():
    values = np.arange(2.0, 7.0)
    a = sx.linear(lambda x, d: d * x, (5, 5), values.dtype, sx.positive_definite, inputs=(values,))
    query = sx.diagonal(a)
    plan = sx.plan(query)
    limited = replace(plan.graph, limits=sx.Limits(column_loops=0))
    with pytest.raises(LimitExceeded) as signal:
        assemble(limited, plan.choice)
    assert signal.value.column_loops == 1
    assert signal.value.work is None
    with pytest.raises(sx.PlanningError, match="column_loops requires 1, limit 0") as failed:
        sx.plan(query, limits=limited.limits)
    assert failed.value.options == (
        "increase Limits.column_loops to 1 or supply a structured reduction",
    )


def test_diagnostics_only_suggest_alternatives_that_compile():
    @reduction(Trace, forms=lambda a: (shapes.Request(a, shapes.dense),))
    def stored_trace(a: sx.Operator, forms):
        return kernels.sum(kernels.diagonal(forms[0].matrix))

    query = sx.trace(sx.diag(np.ones(4)))
    rules = Rules((stored_trace, factorizations.form_matrix, closure.apply_leaf))
    with pytest.raises(sx.PlanningError) as viable:
        sx.plan(query, rules=rules, limits=sx.Limits(form=0))
    assert viable.value.options == ("limits=sx.Limits(form=16)",)
    assert sx.compute(query, rules=rules, limits=sx.Limits(form=16)).unwrap() == 4
    with pytest.raises(sx.PlanningError) as unavailable:
        sx.plan(query, rules=rules.without("apply_leaf"), limits=sx.Limits(form=0))
    assert unavailable.value.options == ()


@pytest.mark.parametrize(
    ("excluded", "factory"),
    [
        ((), "chan"),
        (("diagonalize_circulant",), "jacobi"),
        (("diagonalize_circulant", "diagonal_structured"), None),
    ],
)
def test_auto_preconditioner_trials_fall_back_and_solve(excluded, factory):
    a = sx.toeplitz(np.array([6.0, 1.0, 0.5]), sx.positive_definite, n=7)
    rhs = np.arange(1.0, 8.0)
    query = sx.solve(a, rhs, method=sx.CG(preconditioner="auto", rtol=1e-12))
    plan = sx.plan(query, rules=default_rules.without(*excluded), limits=sx.Limits(form=7))
    choices = [step.preconditioner for step in plan.choice.values() if step.preconditioner]
    assert any(choice.name == factory for choice in choices)
    if excluded:
        assert any("inverse has no exact plan" in reason for c in choices for reason in c.skipped)
    np.testing.assert_allclose(plan(query).unwrap(), np.linalg.solve(a.matvec(np.eye(7)), rhs))


def test_automatic_prefix_choice_is_invariant_under_term_order():
    terms = (
        sx.diag(np.arange(2.0, 7.0), sx.positive_definite),
        sx.low_rank(np.arange(5.0).reshape(5, 1) / 10),
        sx.toeplitz(np.array([2.0, 0.1]), sx.positive_definite, n=5),
    )
    rhs = np.arange(1.0, 6.0)
    choices = []
    expected = np.linalg.solve(sum(a.matvec(np.eye(5)) for a in terms), rhs)
    for first, second, third in permutations(terms):
        query = sx.solve(first + second + third, rhs, method=sx.CG(rtol=1e-12))
        plan = sx.plan(query, limits=sx.Limits(form=0))
        choices.append(
            tuple(
                (c.preconditioner.name, c.preconditioner.skipped)
                for c in plan.choice.values()
                if c.preconditioner
            )
        )
        np.testing.assert_allclose(plan(query).unwrap(), expected, rtol=1e-10)
    assert choices[0]
    assert all(choice == choices[0] for choice in choices)


@pytest.mark.parametrize("n", [1, 5, 6])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.complex64])
@pytest.mark.parametrize("implicit_row", [True, False])
def test_explicit_and_planner_circulants_share_formulas(n, dtype, implicit_row):
    column = np.asarray([6, 1, 0.5], dtype=dtype)[:n]
    row = None if implicit_row else np.asarray([6, 0.25], dtype=dtype)[:n]
    if np.issubdtype(dtype, np.complexfloating):
        column = column * (1 + 0.1j)
    base = sx.toeplitz(column, row=row, n=n)
    for a in (base, base.T, base.H, base.T.H):
        for explicit, automatic in (
            (sx.chan_preconditioner, chan),
            (sx.strang_preconditioner, strang),
        ):
            left, right = explicit(a), automatic(a)
            assert left.orientation == right.orientation
            assert left.dtype == right.dtype
            np.testing.assert_array_equal(left.column, right.column)


def test_auto_chan_matches_explicit_factory_solve():
    a = sx.toeplitz(np.array([5.0, 1.0, 0.25]), sx.positive_definite, n=7)
    rhs = np.arange(1.0, 8.0)
    answers = []
    for preconditioner in ("auto", sx.chan_preconditioner):
        query = sx.solve(a, rhs, method=sx.CG(preconditioner=preconditioner, rtol=1e-12))
        answers.append(sx.compute(query))
    assert all(answer.ok for answer in answers)
    assert answers[0].diagnostics.iterations == answers[1].diagnostics.iterations
    np.testing.assert_allclose(answers[0].value, answers[1].value, rtol=1e-12)


@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_derivative_resource_failures_keep_public_diagnostics(mode):
    query = sx.logdet(sx.diag(np.arange(2.0, 7.0), sx.positive_definite))
    unlimited = sx.plan(query, check=False)
    needed = unlimited._derivative_program(mode).work.flops
    cap = int(unlimited.program.work.flops)
    assert needed > cap
    limited = sx.plan(query, check=False, limits=sx.Limits(flops=cap))
    for operation in (limited.cost, limited.explain):
        with pytest.raises(sx.PlanningError) as failed:
            operation(derivative=mode)
        assert failed.value.query == "logdet(K)"
        assert failed.value.task()["required_limits"] == {"flops": int(needed)}
        assert failed.value.options == (f"limits=sx.Limits(flops={int(needed)})",)


def test_auto_trial_budget_exhaustion_is_not_a_fallback(monkeypatch):
    from structax.planner import compile

    def exhausted(graph):
        raise sx.SearchBudgetExceeded("plan", "trial", ("budget exhausted",), ())

    monkeypatch.setattr(compile, "select", exhausted)
    a = sx.toeplitz(np.array([7.0, 0.2]), sx.positive_definite, n=4)
    query = sx.solve(a, np.ones(4), method=sx.CG(preconditioner="auto"))
    with pytest.raises(sx.SearchBudgetExceeded, match="budget exhausted"):
        sx.plan(query)
