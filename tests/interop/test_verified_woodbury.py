"""Select a low-rank solve and log determinant whose shared final program Lean accepts.

The slow cases run Lean. The others replace its process, since they concern the request,
the accounting and the refusals around it.
"""

import copy
import os
import pickle
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from math import ceil
from pathlib import Path

import numpy as np
import pytest

import structax as stx
from structax import kernels as k
from structax.backends import by_name
from structax.calculus.closure_parts import determinant_of_part
from structax.calculus.update_parts import (
    LowRankChoice,
    lowrank_core,
    lowrank_factors,
    weighted_lowrank_parts,
)
from structax.checks import structure_tolerance
from structax.errors import Unsupported
from structax.generic.closure_updates import logdet_factored_update
from structax.generic.identities import woodbury
from structax.interop import lean
from structax.interop.lean import _checked, _kernel, _planning, _woodbury
from structax.ir import Value, guard, require
from structax.kernels import CORE
from structax.kernels.library import KernelRef
from structax.operators import Inverse, Sum, identity, inv
from structax.planner import verification
from structax.planner.extract import feasible_candidates
from structax.planner.pullback import Reverse
from structax.planner.search import search
from structax.planner.structure import separate_inputs
from structax.planner.verification import ProofRejected
from structax.result import Status
from structax.serialization.plans import program_fingerprint

ROOT = Path(__file__).resolve().parents[2]
LEAN = ROOT / "lean"
LIMIT = stx.Limits(max_dense_entries=4)
READY = "ready with Lean 4.36.0\n"


@pytest.fixture(autouse=True)
def numpy_backend():
    with stx.use_backend("numpy"):
        yield


@pytest.fixture
def accepted(monkeypatch):
    """Stand in for a Lean process that accepts each proof it is given."""
    sources = []
    monkeypatch.setattr(_checked, "_check", lambda source, *rest: sources.append(source))
    return sources


@pytest.fixture
def never_executed(monkeypatch):
    monkeypatch.setattr(_woodbury, "run", lambda *args: pytest.fail("an unproved program ran"))


def _arrays(n=8, r=2, m=3, dtype=np.float64):
    d = np.arange(1, n + 1, dtype=dtype)
    u = (np.arange(n * r, dtype=dtype).reshape(n, r) % 7) / 8
    return d, u, np.arange(n * m, dtype=dtype).reshape(n, m)


def _gram(d, u, b):
    """A promised positive base, which each call tests."""
    a = stx.assume(stx.diag(d), stx.positive_definite) + stx.low_rank(u)
    return stx.solve(a, b), stx.logdet(a)


def _general(d, u, w, b):
    """A promise on the whole matrix, which a call can refute and never establish."""
    a = stx.assume(stx.diag(d) + stx.dense(u) @ stx.dense(w), stx.positive_definite)
    return stx.solve(a, b), stx.logdet(a)


def _pair():
    d, u, b = _arrays()
    return _general(d, u, u.T.copy(), b)


def _select(queries, **options):
    # A loaded machine may need minutes for a proof that usually takes seconds.
    defaults = {"lean_root": LEAN, "require": "exact", "limits": LIMIT, "timeout": 900}
    return lean.plan(queries, **{**defaults, **options})


def _preselected(plan, **options):
    return lean.check(plan, lean_root=LEAN, require="exact", timeout=900, **options)


# Alternatives to the two default rules. All of them cite the theorem of the rule they
# replace, so only the final program can tell them apart.
def _parts(a, choice):
    base, left, middle, right, weight = weighted_lowrank_parts(a, choice)
    left, right = lowrank_factors(left, middle, right)
    return base, left, right, lowrank_core(base, left, right, weight, a.dtype)


def exact_solve(a: Inverse, *, choice: LowRankChoice):
    yield from woodbury.body(a, choice=choice)


def flipped(a: Inverse, *, choice: LowRankChoice):
    """Adds the correction. This saves the scaling by -1."""
    base, left, right, core = _parts(a.operand, choice)
    solve = inv(base)
    yield solve + solve @ left @ inv(core) @ right @ solve


def regrouped(a: Inverse, *, choice: LowRankChoice):
    """A correct elimination, D⁻¹ (B − U Z), outside the form that the proof covers."""
    base, left, right, core = _parts(a.operand, choice)
    solve = inv(base)
    eye = identity(a.shape[0], dtype=a.dtype)
    yield solve @ (eye - left @ inv(core) @ right @ solve)


def exact_logdet(a: Sum, *, choice: LowRankChoice):
    return logdet_factored_update.body(a, choice=choice)


def _determinant(a, choice, combine):
    base, left, right, core = _parts(a, choice)
    phase, magnitude = determinant_of_part(base, a)
    small_phase, small = determinant_of_part(core, a)
    valid = require(k.abs(phase) > 0)
    sign = guard(phase * small_phase, valid)
    value = guard(combine(magnitude, small), valid)
    positive = k.abs(sign - 1) <= structure_tolerance(a.shape[0], value.dtype)
    return guard(value, require(positive, Status.VIOLATED))


def baseless(a: Sum, *, choice: LowRankChoice):
    """Omits log |det D| together with the check that it is finite."""
    return _determinant(a, choice, lambda magnitude, small: small)


def multiplied(a: Sum, *, choice: LowRankChoice):
    """Multiplies the two logarithms at the price of their sum, with every check in place."""
    return _determinant(a, choice, lambda magnitude, small: magnitude * small)


def _rules(solves, determinants):
    kept = stx.api.default_rules.without(woodbury.name, logdet_factored_update.name)
    return kept.extend(
        *(replace(woodbury, name=f.__name__, body=f) for f in solves),
        *(replace(logdet_factored_update, name=f.__name__, body=f) for f in determinants),
    )


def _choices(attempt):
    """The two varied rules behind an attempted program."""
    names = {f.__name__ for f in (exact_solve, flipped, regrouped)}
    others = {f.__name__ for f in (exact_logdet, baseless, multiplied)}
    (solve,) = names.intersection(attempt.rules)
    (determinant,) = others.intersection(attempt.rules)
    return solve, determinant


def _agree(queries, results):
    reference = np.diag(queries[1].operator.terms[0].values) + (
        np.asarray(stx.to_dense(queries[1].operator.terms[1]))
    )
    solution, logdet = results
    np.testing.assert_array_equal(solution.status, np.zeros_like(solution.status))
    assert logdet.status == 0
    np.testing.assert_allclose(reference @ solution.value, queries[0].vector, atol=1e-12)
    np.testing.assert_allclose(logdet.value, np.linalg.slogdet(reference)[1], rtol=1e-12)


def _solve_alone():
    """The same solve without the promise that only the determinant needs."""
    d, u, b = _arrays()
    return stx.solve(stx.diag(d) + stx.dense(u) @ stx.dense(u.T.copy()), b)


@pytest.mark.parametrize(
    "build",
    [_pair, lambda: _pair()[::-1], _solve_alone],
    ids=["solve-logdet", "logdet-solve", "solve"],
)
def test_default_request_is_refused_before_any_search(build, monkeypatch, accepted):
    queries = build()
    with monkeypatch.context() as patch:
        patch.setattr(_planning, "select_verified", lambda *a, **b: pytest.fail("searched"))
        with pytest.raises(Unsupported, match="no error bound.*require=.exact"):
            lean.plan(queries, lean_root=LEAN, limits=LIMIT)
    selected = _select(queries)
    assert selected.outputs == ((0, 1) if isinstance(queries, tuple) else (0,))
    assert set(selected.guarantees) == {lean.Guarantee.EXACT}
    assert not any(selected.bound_available)


def test_every_contract_explains_an_unsupported_query(accepted):
    d, u, b = _arrays()
    solve, _ = _gram(d, u, b)
    _, other = _gram(d, u.copy(), b)
    # Equal values in separate storage can diverge on a later call.
    with pytest.raises(Unsupported, match="Output 0 has no checked diagonal solve") as refusal:
        _select((solve, other))
    notes = "\n".join(refusal.value.__notes__)
    assert "As a low-rank update solve: " in notes
    assert "As a low-rank solve and logdet pair: " in notes and "same coefficient" in notes
    # Other queries that `lean.check` covers stay out of this selection.
    with pytest.raises(Unsupported):
        _select(stx.apply(stx.dense(np.eye(3)), np.ones(3)))
    assert not accepted


def _enumerate(queries, limits):
    """Group every feasible policy by its final program, without the code under test."""
    layout, _ = separate_inputs(queries)
    backend = by_name("numpy")
    programs = {}
    with stx.api.default_rules.bind(backend).use():
        graph = search(
            layout,
            stx.api.default_rules,
            limits,
            verify_residuals=True,
            default_dtype=backend.default_dtype,
            alternatives="preserve",
        )
        count = 0
        for assembled in feasible_candidates(graph):
            count += 1
            programs.setdefault(program_fingerprint(assembled.program, layout=layout), assembled)
    return layout, count, programs


def test_selection_exhausts_the_default_library(accepted):
    # At rank one the checked program is the third cheapest of those generated.
    queries = _gram(*_arrays(r=1, m=1))
    limits = stx.Limits(max_dense_entries=1)
    layout, count, programs = _enumerate(queries, limits)
    prices, eligible = {}, {}
    for key, assembled in programs.items():
        prices[key] = assembled.program.work.flops.value
        try:
            checker = _woodbury.CheckedWoodburyPair(
                layout, assembled.program, (0, 1), lean_root=LEAN, timeout=60
            )
        except Unsupported:
            continue
        assert "Joint.sound" in checker.source
        eligible[key] = prices[key]
    selected = _select(queries, limits=limits)
    report = selected.report
    assert (report.feasible, report.priced, report.programs) == (count, count, len(programs))
    assert len(programs) < count and len(report.attempts) < len(programs)
    best = min(eligible, key=eligible.get)
    assert program_fingerprint(selected.program(), layout=layout) == best
    assert report.attempts[-1].forward_flops == eligible[best]
    # Each attempt is a different program, and no cheaper one was passed over.
    cheaper = sorted(price for price in prices.values() if price < eligible[best])
    assert [a.forward_flops for a in report.attempts[:-1]] == cheaper and len(cheaper) == 2
    assert [a.outcome for a in report.attempts] == ["unsupported", "unsupported", "accepted"]
    assert report.optimal and f"{len(programs)} distinct programs" in report.explain()
    _agree(queries, selected.results(queries))


def test_attempt_limit_counts_programs(accepted):
    queries = _gram(*_arrays(r=1, m=1))
    with pytest.raises(lean.VerificationError) as error:
        _select(queries, limits=stx.Limits(max_dense_entries=1), max_attempts=2)
    report = error.value.report
    assert error.value.reason == "attempt_limit" and not report.optimal
    assert len(report.attempts) == 2 < report.programs < report.priced
    assert error.value.details()["programs"] == report.programs


def test_attempts_are_shared_only_between_the_same_programs():
    queries = _pair()
    plan = stx.plan(queries, limits=LIMIT)
    layout, program = plan._layout, plan._program
    identity_of = _planning._identity
    assert identity_of(layout, program) == identity_of(layout, copy.deepcopy(program))
    at = next(i for i, ins in enumerate(program.body) if ins.op == "mul")

    def altered(**changes):
        body = list(program.body)
        body[at] = replace(body[at], **changes)
        return replace(program, body=tuple(body))

    # An extension may reuse the name of a core kernel. The fingerprint spells both alike.
    foreign = altered(op=KernelRef(replace(CORE.specs["mul"], version=99)))
    assert program_fingerprint(foreign, layout=layout) == program_fingerprint(
        program, layout=layout
    )
    assert identity_of(layout, foreign) != identity_of(layout, program)
    # Opaque metadata is never assumed equal, not even to itself.
    opaque = altered(static=(("token", object()),))
    assert identity_of(layout, opaque) != identity_of(layout, opaque)


@pytest.mark.parametrize("rank", [1, 4])
@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
def test_equal_literals_of_one_floating_dtype_are_the_same_constant(rank, dtype, accepted):
    # √r of the norm bound equals the integer factor of 2 log |L|, or 1. Sharing keeps one.
    queries = _gram(*_arrays(n=16, r=rank, dtype=dtype))
    selected = _select(queries, limits=stx.Limits(max_dense_entries=rank**2))
    assert "def method : Method := .chol" in selected.source
    assert all(np.all(result.status == 0) for result in selected.results(queries))


def test_literals_that_store_different_bits_stay_distinct():
    same, real, integer = _kernel._same_literal, np.dtype("float64"), np.dtype("int32")
    assert same(2, 2.0, real) and same(0, 0.0, real) and same(float("nan"), float("nan"), real)
    for x, y, dtype in (
        (2, 2.5, real),
        (0, -0.0, real),
        (0.0, -0.0, real),
        (1, True, real),
        (1.0, np.float64(1), real),
        (2, 2.0, integer),
        (0, False, np.dtype(bool)),
        (2, 2.0, np.dtype("complex128")),
        (2, 2.0, None),
        (2, float("nan"), real),
    ):
        assert not same(x, y, dtype) and not same(y, x, dtype)


def _work_behind(program, answer):
    """Sum the work that one answer needs, by walking back from it."""
    defs = {v: ins for ins in program.body for v in ins.outputs}
    stack, used = list(answer.leaves()), {}
    while stack:
        ins = defs.get(stack.pop())
        if ins is not None and id(ins) not in used:
            used[id(ins)] = ins.work.flops.value
            stack.extend(ins.inputs)
    return sum(used.values())


def _remapped(program, **changes):
    """A copy whose first guard output alone has other metadata."""
    program = copy.deepcopy(program)
    guarded = next(ins.outputs[0] for ins in program.body if ins.op == "guard")
    for name, value in changes.items():
        assert getattr(guarded, name) != value
        object.__setattr__(guarded, name, value)
    return program


@pytest.mark.parametrize(
    "changes",
    [
        {"source": None},
        {"repeats": (2,)},
        {"source": Value((), np.dtype("float64"))},
    ],
    ids=["source", "repeats", "foreign-source"],
)
def test_altered_metadata_cannot_hide_the_valid_program(changes, monkeypatch, accepted):
    """The fingerprint omits this metadata, and the translation reads it."""
    queries = _pair()
    generate = verification.feasible_candidates

    def candidates(graph, **options):
        for assembled in generate(graph, **options):
            yield replace(assembled, program=_remapped(assembled.program, **changes))
            # An unaltered copy repeats the attempt of the original.
            yield replace(assembled, program=copy.deepcopy(assembled.program))
            yield assembled

    monkeypatch.setattr(verification, "feasible_candidates", candidates)
    selected = _select(queries, outputs=[0])
    report = selected.report
    assert (report.priced, report.programs) == (3, 2) and len(accepted) == 1
    assert [a.outcome for a in report.attempts] == ["unsupported", "accepted"]
    _agree(queries, selected.results(queries))


def test_costs_are_reported_apart(accepted):
    queries = _pair()
    ordinary = stx.plan(queries, limits=LIMIT)
    (forward,) = _select(queries).report.attempts
    assert forward.forward_flops == ordinary._program.work.flops.value
    assert forward.reverse_flops == 0
    # The same figure as the ordinary cost report, and a strict part of the price.
    assert forward.check_flops == ordinary.cost().checks.flops.value
    assert 0 < forward.check_flops < forward.forward_flops
    # One program per output would repeat the core and its factorization.
    program = ordinary._program
    alone = sum(_work_behind(program, answer) for answer in program.results[:2])
    factorization = sum(ins.work.flops.value for ins in program.body if ins.op == "lu")
    assert forward.reused_flops == alone - forward.forward_flops > factorization > 0

    priced = stx.plan(queries, limits=LIMIT, optimize="joint").joint_cost
    selected = _select(queries, optimize="joint")
    (joint,) = selected.report.attempts
    assert joint.reverse_flops == priced.reverse.flops.value > 0
    for name in ("forward_flops", "check_flops", "reused_flops", "stored_entries"):
        assert getattr(joint, name) == getattr(forward, name)
    # Offline checking has its own unit and enters no price.
    assert selected.report.check_seconds == joint.check_seconds > 0
    assert selected.rational_entries == 0 and "Exact rational checks" not in selected.explain()
    text = selected.explain()
    assert f"{joint.check_flops} of the forward FLOPs are runtime checks" in text
    assert f"Sharing between outputs saves {joint.reused_flops}" in text
    # One output has nothing to share.
    (single,) = _select(_solve_alone()).report.attempts
    assert single.reused_flops == 0 < single.check_flops


def test_both_objectives_obey_the_same_limits(accepted):
    queries = _pair()
    (joint,) = _select(queries, optimize="joint").report.attempts
    total = joint.forward_flops + joint.reverse_flops
    enough = replace(LIMIT, max_flops=ceil(total))
    for optimize in ("forward", "joint"):
        (attempt,) = _select(queries, limits=enough, optimize=optimize).report.attempts
        assert attempt.forward_flops == joint.forward_flops
    # The same cap admits the forward program but not its reverse pass.
    tight = replace(LIMIT, max_flops=ceil(total) - 1)
    assert _select(queries, limits=tight).report.optimal
    with pytest.raises(lean.VerificationError) as error:
        _select(queries, limits=tight, optimize="joint")
    assert error.value.reason == "no_joint_policy"
    assert error.value.report.feasible == 1 and not error.value.report.attempts
    # Below the forward work nothing is feasible, so Lean is never asked.
    accepted.clear()
    for optimize in ("forward", "joint"):
        with pytest.raises(stx.PlanningError, match="flops requires"):
            _select(queries, limits=replace(LIMIT, max_flops=1), optimize=optimize)
    assert not accepted


def _process(outcome):
    """Answer for the Lean process at each way in which it can end."""

    def run(command, **options):
        if command[0] == "git":
            # Acceptance is followed by a comparison of the Mathlib checkout.
            revision = _checked._environment(LEAN).mathlib_revision
            return subprocess.CompletedProcess(command, 0, revision + "\n", "")
        if outcome == "missing":
            raise FileNotFoundError()
        if outcome == "deadline":
            raise subprocess.TimeoutExpired(command, options["timeout"])
        code, out = {
            "silent": (0, ""),
            "crashed": (139, READY),
            "resources": (1, READY + "Check.lean:9:2: error: (deterministic) timeout at `whnf`\n"),
            "kernel": (1, READY + "Check.lean:9:2: error: (kernel) deterministic timeout\n"),
            "refused": (1, READY + "Check.lean:9:2: error: unsolved goals\n"),
            "accepted": (0, READY + READY.replace("ready", "checked")),
        }[outcome]
        return subprocess.CompletedProcess(command, code, out, "")

    return run


@pytest.mark.parametrize(
    ("outcome", "expected", "reason"),
    [
        ("missing", "unavailable", "checker_unavailable"),
        ("silent", "unavailable", "checker_unavailable"),
        ("crashed", "unavailable", "checker_unavailable"),
        ("deadline", "timeout", "timeout"),
        ("resources", "timeout", "timeout"),
        ("kernel", "timeout", "timeout"),
        ("refused", "rejected", "exhausted"),
        ("untranslated", "unsupported", "exhausted"),
    ],
)
def test_each_failure_keeps_its_own_outcome(outcome, expected, reason, monkeypatch, never_executed):
    rules = _rules([exact_solve], [baseless]) if outcome == "untranslated" else None
    monkeypatch.setattr(_checked.subprocess, "run", _process(outcome))
    with pytest.raises(lean.VerificationError) as error:
        _select(_pair(), rules=rules)
    assert error.value.reason == reason
    (attempt,) = error.value.report.attempts
    assert attempt.outcome == expected and attempt.reason
    assert not error.value.report.optimal
    assert error.value.details()["attempts"][0]["outcome"] == expected


def test_a_confirming_process_is_the_positive_control(monkeypatch):
    monkeypatch.setattr(_checked.subprocess, "run", _process("accepted"))
    selected = _select(_pair())
    assert selected.report.optimal
    _agree(_pair(), selected.results(_pair()))


def test_disabled_verifier_issues_nothing(monkeypatch, tmp_path, never_executed):
    queries = _pair()
    # No built project at the given root.
    with pytest.raises(lean.VerificationError) as error:
        _select(queries, lean_root=tmp_path)
    assert error.value.reason == "checker_unavailable"
    # A contract that skips certification leaves no binding to read back.
    with monkeypatch.context() as patch:
        patch.setattr(_checked._CheckedExecution, "_certify", lambda *args: None)
        with pytest.raises(AttributeError, match="fingerprint|_environment|source"):
            _select(queries)
    # A verifier without a verdict is an error, not an acceptance.
    layout, _ = separate_inputs(queries)
    with pytest.raises(TypeError, match="must return evidence"):
        verification.select_verified(
            layout,
            stx.api.default_rules,
            LIMIT,
            stx.plan(queries, limits=LIMIT).objective,
            lambda assembled, remaining: None,
            max_attempts=1,
            timeout=60,
        )


def test_only_lean_stops_a_cheaper_wrong_program(accepted):
    # With every proof waved through, the cheaper program wins. This is the control for
    # the slow cases, which refuse it. Its own residual check still reports the error.
    queries = _pair()
    selected = _select(queries, rules=_rules([exact_solve, flipped], [exact_logdet]))
    (attempt,) = selected.report.attempts
    assert _choices(attempt) == ("flipped", "exact_logdet")
    solution, logdet = selected.results(queries)
    assert np.all(solution.status[1:] == Status.UNRESOLVED) and logdet.status == 0


def test_timeout_on_a_cheaper_program_leaves_optimality_open(monkeypatch):
    queries = _pair()
    rules = _rules([exact_solve, flipped], [exact_logdet])
    sources = []

    def first_expires(source, *rest):
        sources.append(source)
        if len(sources) == 1:
            raise TimeoutError("Lean verification timed out")

    monkeypatch.setattr(_checked, "_check", first_expires)
    selected = _select(queries, rules=rules)
    first, last = selected.report.attempts
    assert (first.outcome, last.outcome) == ("timeout", "accepted")
    assert first.forward_flops < last.forward_flops
    assert selected.report.undecided == (0,) and not selected.report.optimal
    assert sources[0] != sources[1] == selected.source
    text = selected.explain()
    assert "Cost optimality unknown" in text and "No verdict on 1" in text
    assert "Minimum cost" not in text
    _agree(queries, selected.results(queries))

    # A refusal is a verdict, so the same order of attempts then supports the claim.
    def first_refused(source, *rest):
        sources.append(source)
        if len(sources) == 1:
            raise ProofRejected("unsolved goals")

    sources.clear()
    monkeypatch.setattr(_checked, "_check", first_refused)
    decided = _select(queries, rules=rules).report
    assert [a.outcome for a in decided.attempts] == ["rejected", "accepted"]
    assert decided.optimal and not decided.undecided and "Minimum cost" in decided.explain()


def test_a_subset_of_outputs_still_needs_the_whole_program(accepted, tmp_path):
    queries = _pair()
    both, second = _select(queries), _select(queries, outputs=(1,))
    assert second.outputs == (1,) and second.source == both.source
    assert second.fingerprint != both.fingerprint
    assert "\n1 | exact" in second.explain() and "\n0 | exact" not in second.explain()
    assert len(second.results(queries)) == 2
    # The program of the other output is not exempt from translation.
    for outputs in ((0,), (1,), (0, 1)):
        with pytest.raises(lean.VerificationError) as error:
            _select(queries, outputs=outputs, rules=_rules([exact_solve], [baseless]))
        assert error.value.reason == "exhausted"


def test_ordinary_run_needs_no_lean(accepted):
    queries = _pair()
    ordinary = stx.plan(queries, limits=LIMIT)
    selected = _select(queries)
    assert stx.plan(queries, limits=LIMIT) is ordinary
    for x, y in zip(ordinary.results(queries), selected.results(queries), strict=True):
        np.testing.assert_array_equal(x.value, y.value)
        np.testing.assert_array_equal(x.status, y.status)
    program = """
import sys, numpy as np, structax as stx
with stx.use_backend("numpy"):
    u = np.arange(16.0).reshape(8, 2) / 16
    a = stx.assume(stx.diag(np.arange(1.0, 9.0)), stx.positive_definite) + stx.low_rank(u)
    solution, logdet = stx.results((stx.solve(a, np.ones((8, 3))), stx.logdet(a)))
    assert solution.ok and logdet.ok
assert not any(name.startswith("structax.interop.lean") for name in sys.modules)
"""
    subprocess.run([sys.executable, "-c", program], check=True, env={**os.environ, "PATH": ""})


@pytest.mark.slow
@pytest.mark.parametrize("optimize", ["forward", "joint"])
def test_selection_matches_individually_checked_pairs(optimize, lean_library, monkeypatch):
    queries = _pair()
    solves, determinants = (flipped, regrouped, exact_solve), (baseless, exact_logdet)
    rules = _rules(solves, determinants)
    prices, verdicts = {}, {}
    for solve in solves:
        for determinant in determinants:
            key = solve.__name__, determinant.__name__
            plan = stx.plan(queries, limits=LIMIT, rules=_rules([solve], [determinant]))
            reverse = 0
            if optimize == "joint":
                # Pin the forward program only. Each reverse pass searches one library.
                graph = replace(plan._graph, rules=rules)
                assembled = replace(plan._assembled, graph=graph)
                with rules.bind(plan.backend).use():
                    work = Reverse(assembled, plan.backend, wrt=(0, 1, 2, 3)).work
                reverse = work.flops.value
            prices[key] = plan._program.work.flops.value, reverse
            try:
                checked = _preselected(plan)
            except ProofRejected as error:
                assert "Joint.check method query program" in str(error)
                verdicts[key] = "rejected"
            except Unsupported as error:
                assert "all logdet checks" in str(error)
                verdicts[key] = "unsupported"
            else:
                _agree(queries, checked.results(queries))
                verdicts[key] = "accepted"
    assert Counter(verdicts.values()) == {"unsupported": 3, "rejected": 2, "accepted": 1}
    best = min((k for k, v in verdicts.items() if v == "accepted"), key=lambda k: sum(prices[k]))

    # The ordinary planner takes the cheapest program, which has no evidence.
    ordinary = stx.plan(queries, limits=LIMIT, rules=rules)
    assert {"flipped", "baseless"} <= {rule.name for rule in ordinary.rules_used}
    calls = []
    execute = _woodbury.run

    def observe(program, arrays, backend):
        calls.append(program)
        return execute(program, arrays, backend)

    monkeypatch.setattr(_woodbury, "run", observe)
    selected = _select(queries, rules=rules, optimize=optimize)
    report = selected.report
    assert report.feasible == report.priced == report.programs == len(prices)
    assert report.optimal and report.objective.optimize == optimize
    attempts = {_choices(a): a for a in report.attempts}
    assert len(attempts) == len(report.attempts)
    for key, attempt in attempts.items():
        assert (attempt.forward_flops, attempt.reverse_flops) == prices[key]
        assert attempt.outcome == verdicts[key]
    totals = [sum(prices[key]) for key in attempts]
    assert totals == sorted(totals)
    assert list(attempts)[-1] == best == ("exact_solve", "exact_logdet")
    assert sum(prices["flipped", "exact_logdet"]) < sum(prices[best])
    assert all(key in attempts for key in prices if sum(prices[key]) < sum(prices[best]))
    assert not calls
    _agree(queries, selected.results(queries))
    assert len(calls) == 1


@pytest.mark.slow
def test_checked_solve_cannot_certify_the_determinant(lean_library, never_executed):
    # The same solve passes on its own. Beside a wrong determinant the request fails,
    # even if only the solve was asked for, because one program serves both.
    d, u, b = _arrays()
    a = stx.diag(d) + stx.dense(u) @ stx.dense(u.T.copy())
    rules = _rules([exact_solve], [multiplied])
    assert _select(stx.solve(a, b), rules=rules).report.attempts[-1].outcome == "accepted"
    for outputs in ((0,), None):
        with pytest.raises(lean.VerificationError) as error:
            _select(_pair(), rules=rules, outputs=outputs)
        assert error.value.reason == "exhausted"
        (attempt,) = error.value.report.attempts
        assert attempt.outcome == "rejected" and "Joint.check" in attempt.reason
    # Adding the proved determinant restores a program for the same request.
    selected = _select(_pair(), rules=_rules([exact_solve], [multiplied, exact_logdet]))
    assert _choices(selected.report.attempts[-1]) == ("exact_solve", "exact_logdet")


@pytest.mark.slow
def test_no_verified_pair_is_an_explicit_refusal(lean_library, never_executed):
    rules = _rules([flipped], [baseless, multiplied])
    assert stx.results(_pair(), limits=LIMIT, rules=rules)[1].status == 0
    for optimize in ("forward", "joint"):
        with pytest.raises(lean.VerificationError) as error:
            _select(_pair(), rules=rules, optimize=optimize)
        assert error.value.reason == "exhausted"
        report = error.value.report
        assert not report.optimal and report.programs == 2
        assert [a.outcome for a in report.attempts] == ["unsupported", "rejected"]


@pytest.mark.slow
def test_fused_outputs_keep_their_own_statuses(lean_library, monkeypatch):
    """Offer altered copies of the final program ahead of the one that search assembled."""
    queries = _pair()
    generate = verification.feasible_candidates

    def altered(program):
        defs = {v: ins for ins in program.body for v in ins.outputs}
        solve, log, *kept = program.results
        # The determinant reports success before its own finite test.
        early = defs[log.status].inputs[0]
        yield replace(program, results=(solve, replace(log, status=early), *kept))
        # The solve reports the status that its residual and finite tests join later.
        prior = next(v for v in defs[solve.status].inputs if v in defs)
        yield replace(program, results=(replace(solve, status=prior), log, *kept))

    def candidates(graph, **options):
        for assembled in generate(graph, **options):
            for program in altered(assembled.program):
                yield replace(assembled, program=program)
            yield assembled

    monkeypatch.setattr(verification, "feasible_candidates", candidates)
    report = _select(queries).report
    *refused, last = report.attempts
    assert report.programs == 3 and len(refused) == 2 and last.outcome == "accepted"
    assert {a.forward_flops for a in report.attempts} == {last.forward_flops}
    assert "rejected" in {a.outcome for a in refused} <= {"rejected", "unsupported"}


@pytest.mark.slow
def test_valid_and_failed_columns_share_one_selected_run(lean_library):
    d, u, b = _arrays()
    queries = _gram(d, u, b)
    selected = _select(queries)
    assert selected.report.programs < selected.report.priced and selected.report.optimal
    good = selected.run(queries)
    _agree(queries, good.results)
    # Exact agreement supplies no bound for any column, whatever its status.
    assert good.bounds == good.bound_established == (None, None)

    b[0, 1] = np.nan
    with np.errstate(invalid="ignore"):
        solution, logdet = selected.results(queries)
    np.testing.assert_array_equal(solution.status, [0, 2, 0])
    np.testing.assert_array_equal(solution.value[:, ::2], good.results[0].value[:, ::2])
    assert np.isnan(solution.value[:, 1]).all()
    assert logdet.status == 0 and logdet.value == good.results[1].value

    # New values in the same buffers are read again. Nothing of the last call survives.
    b[0, 1] = 1.0
    d += 0.5
    _agree(queries, selected.results(queries))
    # An equal buffer or the reverse order is another query.
    _, other = _gram(d, u.copy(), b)
    for stale in ((queries[0], other), queries[::-1], queries[0]):
        with pytest.raises(ValueError, match="query differs"):
            selected.run(stale)
    # A false claim that the base is positive definite fails both outputs.
    d[0] = -1
    with np.errstate(invalid="ignore"):
        solution, logdet = selected.results(queries)
    np.testing.assert_array_equal(solution.status, [3, 3, 3])
    assert logdet.status == 3 and np.isnan(logdet.value) and np.isnan(solution.value).all()


@pytest.mark.slow
def test_reload_rechecks_the_selected_program_and_false_claims(lean_library, tmp_path):
    d, u, b = _arrays()
    d[:2] = [-1, 1]
    u, w = np.eye(8, 2), np.zeros((2, 8))
    w[:, :2] = [[2, 2], [2, 5]]
    queries = _general(d, u, w, b)
    selected = _select(queries)
    _agree(queries, selected.results(queries))

    # The checked object cannot be stored. The ordinary plan and the record can.
    for store in (pickle.dumps, copy.deepcopy):
        with pytest.raises(TypeError, match="check it again"):
            store(selected)
    ordinary = stx.plan(queries, limits=LIMIT)
    stx.serialization.save_plan(ordinary, tmp_path / "plan.json")
    selected.save_evidence(tmp_path / "evidence.json")
    restored = stx.serialization.load_plan(tmp_path / "plan.json")
    again = _preselected(restored, evidence=tmp_path / "evidence.json")
    assert again.fingerprint == selected.fingerprint
    _agree(queries, again.results(queries))
    # The record names the program and both outputs, so it fits no other request.
    with pytest.raises(ValueError, match="Saved evidence differs"):
        _preselected(restored, outputs=(0,), evidence=tmp_path / "evidence.json")

    # A negative determinant refutes the promise on the whole matrix. The solve needs none.
    w[1, 1] = 1
    solution, logdet = selected.results(queries)
    np.testing.assert_array_equal(solution.status, [0, 0, 0])
    assert logdet.status == 3 and np.isnan(logdet.value)
    # A singular small factor leaves neither output.
    w[1, 1] = 3
    with np.errstate(divide="ignore", invalid="ignore"):
        solution, logdet = selected.results(queries)
    np.testing.assert_array_equal(solution.status, [2, 2, 2])
    assert logdet.status == 3 and np.isnan(logdet.value) and np.isnan(solution.value).all()
    # Two negative eigenvalues give a positive determinant, which no call can detect. The
    # promise therefore stays an unmet premise of the determinant.
    d[:2] = [1, 1]
    w[:] = -2 * u.T
    assert np.count_nonzero(np.linalg.eigvalsh(np.diag(d) + u @ w) < 0) == 2
    assert selected.results(queries)[1].status == 0
    (line,) = [x for x in selected.explain().splitlines() if x.startswith("Output 1:")]
    assert line.endswith("positive definite full matrix")


@pytest.mark.slow
def test_selection_stays_apart_from_export_and_preselected_checks(lean_library):
    queries = _pair()
    rules = _rules([exact_solve, flipped], [exact_logdet])
    plan = stx.plan(queries, limits=LIMIT, rules=rules)
    assert "flipped" in {rule.name for rule in plan.rules_used}
    # Checking the preselected program never looks for another one.
    with pytest.raises(ProofRejected, match="Joint.check"):
        _preselected(plan)
    # The export describes that plan. It neither accepts nor replaces it.
    proof = lean.prove(plan)
    assert not proof.certificates and {gap.root for gap in proof.gaps} == {0, 1}
    selected = _select(queries, rules=rules)
    assert [a.outcome for a in selected.report.attempts] == ["rejected", "accepted"]
    _agree(queries, selected.results(queries))


@pytest.mark.slow
def test_resource_limit_inside_lean_is_no_verdict(lean_library):
    statement = "theorem slow : (List.range 4000).length = 4000 := by decide"
    source = (
        "import Lean\n"
        'run_cmd IO.println s!"ready with Lean {Lean.versionString}"\n'
        f"set_option maxRecDepth 100000 in\nset_option maxHeartbeats 1 in\n{statement}\n"
    )
    environment = _checked._environment(LEAN)
    with pytest.raises(TimeoutError, match="own resource limit"):
        _checked._check(source + _checked._CONFIRM, environment, 900)
    wrong = source.replace("set_option maxHeartbeats 1 in\n", "").replace("= 4000 :=", "= 3 :=")
    with pytest.raises(ProofRejected):
        _checked._check(
            wrong.replace("range 4000", "range 4") + _checked._CONFIRM, environment, 900
        )


@pytest.mark.slow
def test_verified_woodbury_example(lean_library, monkeypatch):
    monkeypatch.chdir(ROOT)
    page = ROOT / "docs/concepts/lean-proofs.md"
    block = page.read_text().split("### Selecting a Woodbury solve and logdet", 1)[1]
    example = block.split("```py\n", 1)[1].split("```", 1)[0]
    scope = {}
    exec(compile(example, str(page), "exec"), scope)
    selected = scope["selected"]
    assert isinstance(selected, lean.VerifiedPlan) and selected.outputs == (0, 1)
    assert [a.outcome for a in selected.report.attempts][-1] == "accepted"
    assert len(selected.report.attempts) > 1


@pytest.mark.slow
def test_only_selection_retries_a_rejected_woodbury_pair(lean_library):
    queries = _pair()
    rules = _rules([exact_solve, flipped], [exact_logdet])
    plan = stx.plan(queries, limits=LIMIT, rules=rules)
    assert "flipped" in {rule.name for rule in plan.rules_used}
    with pytest.raises(ProofRejected, match="Joint.check"):
        _preselected(plan)
    selected = _select(queries, rules=rules)
    rejected, accepted = selected.report.attempts
    assert (rejected.outcome, accepted.outcome) == ("rejected", "accepted")
    assert "flipped" in rejected.rules and "exact_solve" in accepted.rules
    assert selected.outputs == (0, 1)
    assert selected.guarantees == (lean.Guarantee.EXACT,) * 2
    _agree(queries, selected.results(queries))


@pytest.mark.parametrize("middle", ["rectangular", "singular"])
def test_complex_woodbury_rewrite_stays_outside_checked_scope(middle, never_executed):
    rng = np.random.default_rng(17 if middle == "rectangular" else 9)

    def draw(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    if middle == "rectangular":
        u, c, v = draw((6, 1)), draw((1, 2)), draw((6, 2))
        weight, offset = 0.5 - 0.25j, 0.2j
    else:
        u, v = draw((6, 2)), draw((6, 2))
        c = np.diag([1 + 0.4j, 0j])
        weight, offset = 0.5 + 0.25j, 0.3j
    d = np.arange(2.0, 8.0) + offset
    b = draw(6)
    update = stx.dense(u) @ stx.dense(c) @ stx.dense(v).H
    if middle == "singular":
        core = np.eye(2) + v.conj().T @ np.linalg.solve(np.diag(d), u) @ (weight * c)
        assert np.linalg.matrix_rank(c) == 1
        assert np.linalg.matrix_rank(np.diag(d)) == 6
        assert np.linalg.matrix_rank(core) == 2
        query = stx.solve(weight * update + stx.diag(d), b)
    else:
        query = stx.solve(stx.diag(d) + weight * update, b)
    plan = stx.plan(query, limits=LIMIT)
    (step,) = plan.rewrite_steps
    assert step.rule is woodbury and step.choice == (1 if middle == "rectangular" else 0)
    actual = plan.results(query)
    assert actual.ok
    expected = np.linalg.solve(np.diag(d) + weight * (u @ c @ v.conj().T), b)
    np.testing.assert_allclose(actual.value, expected, rtol=1e-12, atol=1e-12)
    with pytest.raises(Unsupported, match="As a low-rank update solve: Expected an unweighted sum"):
        _preselected(plan)
