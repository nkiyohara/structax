"""Search for evidence over the actual priced SSA, with no reuse of ordinary plans."""

import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import structax as stx
from structax import kernels as k
from structax.errors import Unsupported
from structax.generic.closure_apply import solve_diagonal
from structax.interop import lean
from structax.interop.lean import _checked
from structax.ir import guard, require, run
from structax.ir.trace import checked_input
from structax.operators import Inverse
from structax.planner.pullback import Reverse

ROOT = Path(__file__).resolve().parents[2] / "lean"


@pytest.fixture
def system():
    with stx.use_backend("numpy"):
        d = np.array([2.0, -4.0])
        b = np.array([[6.0, 2.0, 8.0], [4.0, 8.0, 16.0]])
        yield d, b, stx.solve(stx.diag(d), b)


def unprotected(a: Inverse, vector):
    return vector / a.operand.values[:, None]


def wrong(a: Inverse, vector):
    d = a.operand.values
    ok = k.isfinite(d) & k.ne(d, 0)
    return guard(vector * checked_input(d, ok)[:, None], require(k.all(ok)))


def reciprocal(a: Inverse, vector):
    d = a.operand.values
    ok = k.isfinite(d) & k.ne(d, 0)
    return guard((1 / checked_input(d, ok))[:, None] * vector, require(k.all(ok)))


def redundant(a: Inverse, vector):
    return solve_diagonal.body(a, vector) * 2 / 2


def _rules(*bodies):
    # All alternatives cite exactly the same theorem.
    return stx.default_rules.without(solve_diagonal.name).extend(
        *(replace(solve_diagonal, name=body.__name__, body=body) for body in bodies)
    )


@pytest.mark.slow
@pytest.mark.parametrize("optimize", ["forward", "joint"])
def test_selection_matches_individually_checked_programs(system, lean_library, optimize):
    d, b, query = system
    bodies = (redundant, reciprocal, unprotected, wrong)
    settings = dict(optimize="joint", arguments=(d, b), wrt=(1,)) if optimize == "joint" else {}
    prices, eligible = {}, {}
    rules = _rules(*bodies)
    for body in bodies:
        plan = stx.plan(query, rules=_rules(body))
        reverse = 0
        if settings:
            # Pin only the forward body. Every reverse search must have the same
            # library, including alternatives for the transposed solve.
            graph = replace(plan._graph, rules=rules)
            assembled = replace(plan._assembled, graph=graph)
            with rules.bind(plan.backend).use():
                reverse = int(Reverse(assembled, plan.backend, wrt=(1,)).work.flops)
        prices[body.__name__] = int(plan._program.work.flops), reverse
        if body is wrong:
            with pytest.raises(ValueError, match="unsolved goals"):
                lean.CheckedDiagonalSolve(plan, lean_root=ROOT)
        elif body is unprotected:
            with pytest.raises(Unsupported, match="nonzero diagonal mask"):
                lean.CheckedDiagonalSolve(plan, lean_root=ROOT)
        else:
            checked = lean.CheckedDiagonalSolve(plan, lean_root=ROOT)
            np.testing.assert_array_equal(checked.results(query).value, b / d[:, None])
            eligible[body.__name__] = sum(prices[body.__name__])

    ordinary = stx.plan(query, rules=rules)
    assert ordinary.rules_used[0].name == "unprotected"
    selected = lean.plan(query, rules=rules, lean_root=ROOT, **settings)
    assert stx.plan(query, rules=rules) is ordinary
    assert selected.report.optimal and selected.report.objective.optimize == optimize
    assert selected.report.feasible == selected.report.priced == len(bodies)
    attempts = selected.report.attempts
    assert [a.outcome for a in attempts] == ["unsupported", "rejected", "accepted"]
    assert "nonzero diagonal mask" in attempts[0].reason
    assert "unsolved goals" in attempts[1].reason
    assert [a.rules[0] for a in attempts] == sorted(prices, key=lambda n: sum(prices[n]))[:3]
    for a in attempts:
        assert (a.forward_flops, a.reverse_flops) == prices[a.rules[0]]
    assert attempts[-1].rules[0] == min(eligible, key=eligible.get) == "reciprocal"
    assert selected.report.check_seconds > 0
    assert selected.rational_entries == b.size
    assert "unsupported" in selected.explain() and "rejected" in selected.explain()
    changed = b.copy()
    changed[0, 1] = np.inf
    with np.errstate(invalid="ignore"):
        result = selected.results(stx.solve(stx.diag(d), changed))
    np.testing.assert_array_equal(result.status, [0, 2, 0])
    np.testing.assert_array_equal(result.value, [[3.0, np.nan, 4.0], [-1.0, np.nan, -4.0]])


@pytest.mark.slow
def test_equal_cost_distinct_obligations_survive(system, lean_library):
    d, b, q = system
    chosen = lean.plan(q, lean_root=ROOT, rules=_rules(wrong, solve_diagonal.body))
    failed, passed = chosen.report.attempts
    assert failed.forward_flops == passed.forward_flops
    assert (failed.outcome, passed.outcome) == ("rejected", "accepted")
    np.testing.assert_array_equal(chosen.results(q).value, b / d[:, None])


@pytest.mark.slow
def test_no_acceptable_program_cannot_fall_back(system, lean_library):
    _, _, query = system
    with pytest.raises(lean.VerificationError) as error:
        lean.plan(query, rules=_rules(unprotected, wrong), lean_root=ROOT)
    assert error.value.reason == "exhausted"
    report = error.value.report
    assert not report.optimal and report.priced == 2
    assert [a.outcome for a in report.attempts] == ["unsupported", "rejected"]
    assert "unsolved goals" in report.attempts[-1].reason


@pytest.mark.slow
def test_joint_rejects_all_unverified_forward_candidates(system, lean_library):
    _, b, query = system
    with pytest.raises(lean.VerificationError) as error:
        lean.plan(
            query,
            rules=_rules(unprotected, wrong),
            lean_root=ROOT,
            optimize="joint",
            wrt=(b,),
        )
    assert error.value.reason == "exhausted"
    report = error.value.report
    assert report.objective.selected == (1,)
    assert not report.optimal and report.priced == 2
    assert all(attempt.reverse_flops > 0 for attempt in report.attempts)
    assert {a.outcome for a in report.attempts} == {"unsupported", "rejected"}


@pytest.mark.slow
def test_selected_output_keeps_shared_rhs_in_its_original_slot(system, lean_library):
    d, b, q = system
    product = stx.diag(d + 1) @ b
    queries = (product, q)
    with pytest.raises(Unsupported, match="Output 0"):
        lean.plan(queries, lean_root=ROOT)
    selected = lean.plan(queries, outputs=(1,), lean_root=ROOT)
    assert selected.outputs == (1,) and selected.rational_entries == b.size
    assert "namespace Output1" in selected.source and "namespace Output0" not in selected.source
    ordinary, checked = selected.results(queries)
    np.testing.assert_array_equal(ordinary.value, (d + 1)[:, None] * b)
    np.testing.assert_array_equal(checked.value, b / d[:, None])
    changed = d + 1
    changed[0] = np.inf
    bad, good = selected.results((stx.diag(changed) @ b, q))
    np.testing.assert_array_equal(good.value, b / d[:, None])
    np.testing.assert_array_equal(good.status, [0, 0, 0])
    assert np.all(bad.status == stx.Status.UNRESOLVED)
    assert np.isnan(bad.value).all()
    with pytest.raises(ValueError, match="differs"):
        selected.results((q, product))
    with pytest.raises(ValueError, match="differs"):
        selected.results((product, stx.solve(stx.diag(d), b.copy())))


@pytest.mark.slow
def test_shared_execution_checks_each_output_once(system, lean_library, monkeypatch):
    d, b, q = system
    rhs = b + 3
    queries = (q, stx.solve(stx.diag(d), rhs))
    selected = lean.plan(queries, lean_root=ROOT)
    assert selected.outputs == (0, 1)
    assert selected.source.count("example : Structax.CheckedSolve.Solves") == 2
    assert selected.rational_entries == 2 * b.size
    assert selected.report.attempts[0].forward_flops < 2 * int(stx.plan(q)._program.work.flops)
    calls = []

    def observe(program, inputs, backend):
        calls.append(program)
        return run(program, inputs, backend)

    monkeypatch.setattr(_checked, "run", observe)
    rhs[0, 1] = np.inf
    with np.errstate(invalid="ignore"):
        first, second = selected.results(queries)
    assert len(calls) == 1
    np.testing.assert_array_equal(first.value, b / d[:, None])
    np.testing.assert_array_equal(first.status, [0, 0, 0])
    np.testing.assert_array_equal(second.status, [0, 2, 0])
    np.testing.assert_array_equal(second.value[:, [0, 2]], rhs[:, [0, 2]] / d[:, None])
    assert np.isnan(second.value[:, 1]).all()


def test_another_outputs_rhs_cannot_satisfy_the_equation(system):
    d, b, q = system
    plan = stx.plan((q, stx.solve(stx.diag(d), b.copy())))
    swapped = replace(plan._program, results=tuple(reversed(plan._program.results)))
    with pytest.raises(Unsupported, match="another query's input"):
        _checked._CheckedProgram(plan._layout, swapped, (0,), lean_root=ROOT, timeout=30)


@pytest.mark.slow
def test_scope_is_bound_even_when_the_program_is_identical(system, lean_library):
    d, b, q = system
    first, last = (lean.plan((q, q), outputs=(i,), lean_root=ROOT) for i in (0, 1))
    assert first.fingerprint != last.fingerprint
    assert first.outputs == (0,) and last.outputs == (1,)
    for selected in (first, last):
        for result in selected.results((q, q)):
            np.testing.assert_array_equal(result.value, b / d[:, None])


@pytest.mark.parametrize("outputs", [(), (False,), (-1,), (0, 0), (1,), 0])
def test_invalid_scope_is_rejected_before_checking(system, outputs):
    with pytest.raises(ValueError, match="outputs"):
        lean.plan(system[2], lean_root=ROOT, outputs=outputs)


@pytest.mark.parametrize(
    "options",
    [
        {"timeout": np.inf},
        {"timeout": 0},
        {"attempt_timeout": np.nan},
        {"attempt_timeout": -1},
        {"max_attempts": 0},
        {"max_attempts": True},
        {"max_attempts": 1.5},
        {"wrt": (0,)},
    ],
)
def test_invalid_requests_cannot_be_silently_relaxed(system, options):
    with pytest.raises(ValueError, match=next(iter(options))):
        lean.plan(system[2], lean_root=ROOT, **options)


def test_bounds_apply_before_checking_and_have_distinct_failures(system, monkeypatch):
    def unexpected(*args):
        pytest.fail("The checker should not run")

    monkeypatch.setattr(_checked, "_check", unexpected)
    query = system[2]
    rules = _rules(reciprocal, unprotected)
    with pytest.raises(lean.VerificationError) as error:
        lean.plan(query, rules=rules, lean_root=ROOT, max_attempts=1)
    assert error.value.reason == "attempt_limit"
    report = error.value.report
    assert report.priced == 2 and len(report.attempts) == 1
    assert report.attempts[0].outcome == "unsupported"
    limits = stx.Limits(max_flops=report.attempts[0].forward_flops, max_column_loops=0)
    with pytest.raises(lean.VerificationError) as error:
        lean.plan(query, rules=rules, lean_root=ROOT, limits=limits)
    assert error.value.reason == "exhausted"
    assert error.value.report.priced == 1
    with pytest.raises(stx.SearchBudgetExceeded):
        lean.plan(query, rules=rules, lean_root=ROOT, limits=stx.Limits(search_budget=0))
    with pytest.raises(stx.PlanningError, match="flops requires"):
        lean.plan(query, rules=rules, lean_root=ROOT, limits=stx.Limits(max_flops=1))


@pytest.mark.parametrize("failure", ["missing", "not_ready", "no_confirmation", "timeout"])
def test_no_checker_or_timeout_never_executes(system, monkeypatch, failure):
    def broken(command, **options):
        assert 0 < options["timeout"] <= 10
        if failure == "missing":
            raise FileNotFoundError()
        if failure == "timeout":
            raise subprocess.TimeoutExpired(command, options["timeout"])
        return subprocess.CompletedProcess(command, int(failure == "not_ready"), "", "")

    monkeypatch.setattr(_checked.subprocess, "run", broken)
    with pytest.raises(lean.VerificationError) as caught:
        lean.plan(system[2], lean_root=ROOT, attempt_timeout=10)
    report = caught.value.report
    assert not report.optimal
    assert len(report.attempts) == 1
    if failure == "timeout":
        assert caught.value.reason == report.attempts[0].outcome == "timeout"
    else:
        assert caught.value.reason == "checker_unavailable"
        assert report.attempts[0].outcome == "unavailable"


def test_unexpected_verifier_error_is_not_a_refusal(system, monkeypatch):
    def bug(*args):
        raise ValueError("broken emitter")

    monkeypatch.setattr(_checked, "_check", bug)
    with pytest.raises(ValueError, match="broken emitter"):
        lean.plan(system[2], lean_root=ROOT, rules=_rules(reciprocal, redundant))


@pytest.mark.slow
def test_timeout_on_cheaper_policy_leaves_optimality_open(system, lean_library, monkeypatch):
    d, b, query = system
    check = _checked._check
    calls = []

    def delayed(source, root, seconds):
        calls.append(source)
        if len(calls) == 1:
            raise TimeoutError("checker deadline")
        return check(source, root, seconds)

    monkeypatch.setattr(_checked, "_check", delayed)
    selected = lean.plan(query, lean_root=ROOT, rules=_rules(solve_diagonal.body, reciprocal))
    assert len(calls) == 2 and calls[0] != calls[1] == selected.source
    first, last = selected.report.attempts
    assert first.forward_flops < last.forward_flops
    assert (first.outcome, last.outcome) == ("timeout", "accepted")
    assert not selected.report.optimal and "optimality unknown" in selected.explain()
    np.testing.assert_array_equal(selected.results(query).value, b / d[:, None])


def test_expired_global_deadline_cannot_issue_a_plan(system, monkeypatch):
    from structax.planner import verification

    clock = [5.0]
    monkeypatch.setattr(verification, "monotonic", lambda: clock[0])

    def late_result(source, root, seconds):
        clock[0] += 11
        return "late"

    monkeypatch.setattr(_checked, "_check", late_result)
    with pytest.raises(lean.VerificationError) as error:
        lean.plan(system[2], lean_root=ROOT, rules=_rules(reciprocal, redundant), timeout=10)
    assert error.value.reason == "timeout"
    report = error.value.report
    assert not report.optimal and report.priced == 2
    assert [a.outcome for a in report.attempts] == ["timeout"]


@pytest.mark.slow
def test_verified_planning_example(lean_library, monkeypatch):
    monkeypatch.chdir(ROOT.parent)
    path = ROOT.parent / "docs/concepts/lean-proofs.md"
    block = path.read_text().split("## Selecting a plan with a proof requirement", 1)[1]
    example = block.split("```py\n", 1)[1].split("```", 1)[0]
    scope = {}
    exec(compile(example, str(path), "exec"), scope)
    selected = scope["selected"]
    assert isinstance(selected, lean.VerifiedPlan)
    assert selected.outputs == (1,) and selected.report.optimal


def test_joint_never_silently_drops_the_derivative_requirement(system):
    d, b, query = system
    rules = stx.default_rules.without(*(r.name for r in stx.default_rules.of_kind("derivative")))
    ordinary = stx.plan(query, rules=rules)
    np.testing.assert_array_equal(ordinary(query), b / d[:, None])
    with pytest.raises(lean.VerificationError) as error:
        lean.plan(
            query,
            rules=rules,
            lean_root=ROOT,
            optimize="joint",
            arguments=(d, b),
            wrt=(1,),
        )
    assert error.value.reason == "no_joint_policy"
    report = error.value.report
    assert report.feasible == 1 and report.priced == 0
    assert not report.attempts and not report.optimal


@pytest.mark.slow
def test_bound_operand_pricing_is_independent_of_the_forward_proof(system, lean_library):
    d, b, q = system
    hardware = stx.api.HardwareProfile("cpu", flops_per_second=1e9, bytes_per_second=1e9)
    options = dict(optimize="joint", wrt=(b,), limits=stx.Limits(cost_model=hardware))
    ordinary = stx.plan(q, **options)
    checked = lean.plan(q, lean_root=ROOT, **options)
    assert checked.report.objective == ordinary.objective
    assert checked.report.objective.selected == (1,)
    (attempt,) = checked.report.attempts
    assert attempt.outcome == "accepted"
    assert attempt.estimated_seconds == ordinary.joint_cost.seconds > 0
    assert attempt.reverse_flops == ordinary.joint_cost.reverse.flops.value > 0
    np.testing.assert_array_equal(checked.results(q).value, b / d[:, None])
