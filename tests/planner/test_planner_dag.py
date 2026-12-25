from dataclasses import replace
from functools import partial
from itertools import permutations

import numpy as np
import pytest

import structax as stx
from structax import kernels
from structax.api import default_rules
from structax.generic import closure, factorizations
from structax.planner.assemble import assemble
from structax.planner.extract import extract
from structax.planner.search import search
from structax.planner.structure import separate_inputs
from structax.preconditioning.policy import chan, strang
from structax.queries import Trace
from structax.rules import Rules, reduction
from structax.rules import forms as factored_forms


@pytest.fixture(autouse=True)
def numpy_backend():
    with stx.use_backend("numpy"):
        yield


@pytest.mark.parametrize("resource", ["flops", "stored_entries"])
def test_assembly_carries_measurements_and_api_explains_limits(resource):
    field = {"flops": "max_flops", "stored_entries": "max_stored_entries"}[resource]
    query = stx.apply(stx.diag(np.arange(1.0, 5.0)), np.ones(4))
    graph = search(separate_inputs(query)[0], default_rules, stx.Limits(), verify_residuals=True)
    choice = extract(graph)
    work = assemble(graph, choice).program.work
    limited = replace(graph, limits=stx.Limits(**{field: 0}))
    with pytest.raises(stx.PlanningError) as signal:
        assemble(limited, choice)
    assert signal.value.context.work == work
    assert signal.value.details()["column_loops"] is None
    with pytest.raises(stx.PlanningError) as failed:
        stx.plan(query, limits=limited.limits)
    task = failed.value.details()
    assert task["required_limits"][field] == int(getattr(work, resource))
    assert task["exceeded"][resource]["limit"] == 0
    assert type(task["exceeded"][resource]["value"]) is int
    assert "input[" not in task["exceeded"][resource]["formula"]
    assert failed.value.query == "apply(K, y)"
    assert failed.value.options == (f"limits=stx.Limits({field}={int(getattr(work, resource))})",)
    assert stx.plan(query, limits=stx.Limits(**task["required_limits"]))


def test_column_loop_limit_is_structured_and_keeps_its_remedy():
    values = np.arange(2.0, 7.0)
    a = stx.linear(
        lambda x, d: d * x, (5, 5), values.dtype, stx.positive_definite, inputs=(values,)
    )
    query = stx.diagonal(a)
    plan = stx.plan(query)
    limited = replace(plan._graph, limits=stx.Limits(max_column_loops=0))
    with pytest.raises(stx.PlanningError) as signal:
        assemble(limited, plan._choice)
    assert signal.value.details()["column_loops"] == 1
    assert signal.value.context.work is None
    with pytest.raises(stx.PlanningError, match="column_loops requires 1, limit 0") as failed:
        stx.plan(query, limits=limited.limits)
    assert failed.value.options == (
        "increase Limits.max_column_loops to 1 or supply a structured reduction",
    )


def test_diagnostics_only_suggest_alternatives_that_compile():
    @reduction(Trace, forms=lambda a: (factored_forms.FormRequest(a, factored_forms.dense),))
    def stored_trace(a: stx.Operator, forms):
        return kernels.sum(kernels.diagonal(forms[0].matrix))

    query = stx.trace(stx.diag(np.ones(4)))
    rules = Rules((stored_trace, factorizations.materialize_dense, closure.apply_leaf))
    with pytest.raises(stx.PlanningError) as viable:
        stx.plan(query, rules=rules, limits=stx.Limits(max_dense_entries=0))
    assert viable.value.options == ("limits=stx.Limits(max_dense_entries=16)",)
    assert (
        stx.compute(query, rules=rules, limits=stx.Limits(max_dense_entries=16), errors="raise")
        == 4
    )
    with pytest.raises(stx.PlanningError) as unavailable:
        stx.plan(query, rules=rules.without("apply_leaf"), limits=stx.Limits(max_dense_entries=0))
    assert unavailable.value.options == ()


@pytest.mark.parametrize(
    ("excluded", "factory"),
    [
        ((), "jacobi"),
        (("diagonal_structured",), "chan"),
        (("diagonalize_circulant",), "jacobi"),
        (("diagonalize_circulant", "diagonal_structured"), None),
    ],
)
def test_auto_preconditioner_trials_fall_back_and_solve(excluded, factory):
    a = stx.toeplitz(np.array([6.0, 1.0, 0.5]), stx.positive_definite, n=7)
    rhs = np.arange(1.0, 8.0)
    query = stx.solve(a, rhs, method=stx.methods.CG(preconditioner="auto", rtol=1e-12))
    plan = stx.plan(
        query, rules=default_rules.without(*excluded), limits=stx.Limits(max_dense_entries=7)
    )
    choices = [step.preconditioner for step in plan._choice.values() if step.preconditioner]
    assert any(choice.name == factory for choice in choices)
    if excluded:
        assert any("inverse has no exact plan" in reason for c in choices for reason in c.skipped)
    np.testing.assert_allclose(
        plan(query, errors="raise"), np.linalg.solve(a.matvec(np.eye(7)), rhs)
    )


def test_automatic_prefix_choice_is_invariant_under_term_order():
    terms = (
        stx.diag(np.arange(2.0, 7.0), stx.positive_definite),
        stx.low_rank(np.arange(5.0).reshape(5, 1) / 10),
        stx.toeplitz(np.array([2.0, 0.1]), stx.positive_definite, n=5),
    )
    rhs = np.arange(1.0, 6.0)
    choices = []
    expected = np.linalg.solve(sum(a.matvec(np.eye(5)) for a in terms), rhs)
    for first, second, third in permutations(terms):
        query = stx.solve(first + second + third, rhs, method=stx.methods.CG(rtol=1e-12))
        plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
        choices.append(
            tuple(
                (c.preconditioner.name, c.preconditioner.skipped)
                for c in plan._choice.values()
                if c.preconditioner
            )
        )
        np.testing.assert_allclose(plan(query, errors="raise"), expected, rtol=1e-10)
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
    base = stx.toeplitz(column, row=row, n=n)
    for a in (base, base.T, base.H, base.T.H):
        for explicit, automatic in (
            (stx.preconditioning.circulant_preconditioner, chan),
            (partial(stx.preconditioning.circulant_preconditioner, kind="strang"), strang),
        ):
            left, right = explicit(a), automatic(a)
            assert left.orientation == right.orientation
            assert left.dtype == right.dtype
            np.testing.assert_array_equal(left.column, right.column)


def test_auto_chan_matches_explicit_factory_solve():
    a = stx.toeplitz(np.array([5.0, 1.0, 0.25]), stx.positive_definite, n=7)
    rhs = np.arange(1.0, 8.0)
    answers = []
    for preconditioner in ("auto", stx.preconditioning.circulant_preconditioner):
        query = stx.solve(a, rhs, method=stx.methods.CG(preconditioner=preconditioner, rtol=1e-12))
        answers.append(stx.results(query, rules=default_rules.without("jacobi")))
    assert all(answer.ok for answer in answers)
    assert answers[0].diagnostics.iterations == answers[1].diagnostics.iterations
    np.testing.assert_allclose(answers[0].value, answers[1].value, rtol=1e-12)


@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_derivative_resource_failures_keep_public_diagnostics(mode):
    query = stx.logdet(stx.diag(np.arange(2.0, 7.0), stx.positive_definite))
    unlimited = stx.plan(query, verify_residuals=False)
    needed = unlimited._derivative_program(mode).work.flops
    cap = int(unlimited._program.work.flops)
    assert needed > cap
    limited = stx.plan(query, verify_residuals=False, limits=stx.Limits(max_flops=cap))
    for operation in (limited.cost, limited.explain):
        with pytest.raises(stx.PlanningError) as failed:
            operation(derivative=mode)
        assert failed.value.query == "logdet(K)"
        assert failed.value.details()["required_limits"] == {"max_flops": int(needed)}
        assert failed.value.options == (f"limits=stx.Limits(max_flops={int(needed)})",)


def test_auto_trial_budget_exhaustion_is_not_a_fallback(monkeypatch):
    from structax.planner import trials

    def exhausted(graph):
        raise stx.SearchBudgetExceeded("plan", "trial", ("budget exhausted",), ())

    monkeypatch.setattr(trials, "select", exhausted)
    a = stx.toeplitz(np.array([7.0, 0.2]), stx.positive_definite, n=4)
    query = stx.solve(a, np.ones(4), method=stx.methods.CG(preconditioner="auto"))
    with pytest.raises(stx.SearchBudgetExceeded, match="budget exhausted"):
        stx.plan(query)


def test_assembly_planning_and_batch_failures_never_patch_exceptions(monkeypatch):
    def check_assignment(error, name, value):
        assert name not in {"_graph", "_work"}
        object.__setattr__(error, name, value)

    monkeypatch.setattr(stx.PlanningError, "__setattr__", check_assignment)
    query = stx.diag(np.ones(4)) @ np.ones(4)
    scalar = stx.plan(query)
    flops = int(scalar._program.work.flops)
    batch = stx.batch(lambda d, x: stx.diag(d) @ x, np.ones((2, 4)), np.ones((2, 4)))
    for request, cap, expected in ((query, 0, flops), (batch, flops, 2 * flops)):
        with pytest.raises(stx.PlanningError) as failed:
            stx.plan(request, limits=stx.Limits(max_flops=cap))
        error = failed.value
        assert type(error) is stx.PlanningError
        assert not hasattr(error, "_graph") and not hasattr(error, "_work")
        assert error.details()["required_limits"] == {"max_flops": expected}
        assert error.args == ("apply(K, y)", "K", error.missing, error.options)
