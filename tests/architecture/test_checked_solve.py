"""Bind an independently stated diagonal equation to the SSA run on new arrays."""

import json
import pickle
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import structax as stx
from structax.backends import by_name
from structax.errors import Unsupported
from structax.interop import lean
from structax.interop.lean import _checked, _dispatch
from structax.ir import run
from structax.planner.structure import separate_inputs

ROOT = Path(__file__).resolve().parents[2] / "lean"
DEAD = "must feed one of its results"


def _query(dtype=np.float64):
    return stx.solve(stx.diag(np.array([2, -4], dtype)), np.array([[6, 2, 8], [4, 8, 16]], dtype))


@pytest.fixture
def planned():
    with stx.use_backend("numpy"):
        yield stx.plan(_query())


def _change(plan, program):
    return replace(plan, _assembled=replace(plan._assembled, program=program))


@pytest.mark.slow
def test_checked_solve_runs_the_verified_program_after_loading(
    planned, lean_library, tmp_path, monkeypatch
):
    path = tmp_path / "plan.json"
    stx.serialization.save_plan(planned, path)
    restored = stx.serialization.load_plan(path)
    checked = lean.check(restored, lean_root=ROOT)
    assert isinstance(checked, _dispatch.Issued)
    assert "theorem checked : Solves entry status" in checked.source
    assert "set_option" not in checked.source
    assert checked._execution.lean_version in (ROOT / "lean-toolchain").read_text()
    calls = []

    def observe(program, arrays, backend):
        calls.append(program)
        return run(program, arrays, backend)

    monkeypatch.setattr(_checked, "run", observe)
    matrix = stx.diag(np.array([3.0, -2.0]))
    query = stx.solve(matrix, np.array([[9.0, 3.0, 12.0], [-6.0, 5.0, 0.0]]))
    result = checked.results(query)
    assert len(calls) == 1 and calls[0] is checked._execution._program
    np.testing.assert_array_equal(result.status, [0, 0, 0])
    np.testing.assert_array_equal(result.value, [[3.0, 1.0, 4.0], [3.0, -2.5, 0.0]])
    assert result.status_axes == ("column",)
    np.testing.assert_array_equal(result.diagnostics.backward_error, np.zeros(3))
    with np.errstate(invalid="ignore"):
        bad = checked.results(stx.solve(matrix, np.array([[9.0, np.inf, 12.0], [-6.0, 5.0, 0.0]])))
    np.testing.assert_array_equal(bad.status, [0, 2, 0])
    np.testing.assert_array_equal(bad.value, [[3.0, np.nan, 4.0], [3.0, np.nan, 0.0]])
    singular = checked.results(stx.solve(stx.diag(np.array([3.0, 0.0])), query.vector))
    np.testing.assert_array_equal(singular.status, [2, 2, 2])
    assert np.isnan(singular.value).all()
    with pytest.raises(ValueError, match="differs"):
        checked.results(_query(np.float32))
    with pytest.raises(ValueError, match="differs"):
        checked.results(stx.solve(matrix, np.ones((2, 2))))
    with pytest.raises(TypeError, match="check it again"):
        pickle.dumps(checked)
    # Simulate post-check corruption. No unchecked kernel may run.
    with monkeypatch.context() as patch:
        original = _checked.routine
        patch.setattr(
            _checked,
            "routine",
            lambda backend, op: np.add if op == "div" else original(backend, op),
        )
        with pytest.raises(Unsupported, match="Unexpected implementation of div"):
            checked.results(query)
    body = checked._execution._program.body
    # Swap rows without changing names, shapes, kernel bindings or the graph topology.
    reversed_rows = tuple(
        replace(ins, static=(("index", (("slice", None, None, -1), None)),))
        if ins.op == "getitem"
        else ins
        for ins in body
    )
    object.__setattr__(checked._execution._program, "body", reversed_rows)
    with pytest.raises(ValueError, match="changed"):
        checked.results(query)
    object.__setattr__(checked._execution._program, "body", body[:-1])
    with pytest.raises(ValueError, match="changed"):
        checked.results(query)
    assert len(calls) == 3


@pytest.mark.slow
def test_doubled_solve_with_original_theorem_is_rejected(planned, lean_library):
    from structax.generic.closure_apply import solve_diagonal

    def doubled(a, vector):
        x = solve_diagonal.body(a, vector)
        return x + x

    rules = stx.api.default_rules.without(solve_diagonal.name).extend(
        replace(solve_diagonal, body=doubled)
    )
    changed = stx.plan(_query(), rules=rules)
    with pytest.raises(ValueError, match="unsolved goals") as caught:
        lean.check(changed, lean_root=ROOT)
    assert "b * (1 + 1) = b" in str(caught.value)


@pytest.mark.slow
def test_checked_column_recomputes_error_from_returned_bits(planned, lean_library, monkeypatch):
    q = stx.solve(stx.diag(np.array([1e30], np.float32)), np.array([[1e-20, 1e30]], np.float32))
    checked = lean.check(stx.plan(q), lean_root=ROOT)

    def dishonest(program, arrays, backend):
        (record,) = run(program, arrays, backend)
        values = np.array([[0.0, 1.0]], np.float32)
        metrics = tuple((name, np.zeros_like(metric)) for name, metric in record.diagnostics)
        return (replace(record, value=values, status=np.zeros(2, np.int32), diagnostics=metrics),)

    monkeypatch.setattr(_checked, "run", dishonest)
    answer = checked.results(q)
    np.testing.assert_array_equal(answer.status, [2, 0])
    np.testing.assert_array_equal(answer.value, [[np.nan, 1.0]])
    np.testing.assert_array_equal(answer.diagnostics.backward_error, [np.nan, 0.0])
    assert answer.value.dtype == np.float32


@pytest.mark.parametrize("mutation", ["guard", "status", "index", "bound", "premise", "operand"])
def test_invalid_solve_cannot_reach_the_checker(planned, mutation, monkeypatch):
    p = planned._program
    (out,) = p.results
    body = list(p.body)

    def change(op, fn):
        index = next(i for i, ins in enumerate(body) if ins.op == op)
        body[index] = fn(body[index])

    if mutation == "guard":
        change("guard", lambda ins: replace(ins, inputs=ins.inputs[:1]))
    elif mutation == "status":
        previous = next(i.inputs[0] for i in body if i.outputs == (out.status,))
        p = replace(p, results=(replace(out, status=previous),))
    elif mutation == "index":
        change(
            "getitem",
            lambda ins: replace(ins, static=(("index", (("slice", None, None, -1), None)),)),
        )
    elif mutation == "bound":
        change("le", lambda ins: replace(ins, inputs=(ins.inputs[0], ins.inputs[0])))
    elif mutation == "premise":
        change("all", lambda ins: replace(ins, inputs=(body[0].outputs[0],)))
    else:
        change("div", lambda ins: replace(ins, inputs=(p.inputs[0], ins.inputs[1])))
    altered = _change(planned, replace(p, body=tuple(body)))
    monkeypatch.setattr(
        _checked, "_check", lambda *args: pytest.fail("unbound program reached Lean")
    )
    with pytest.raises(Unsupported):
        lean.check(altered, lean_root=ROOT)


def _product_query():
    d = np.arange(1.0, 9.0)
    return stx.diagonal(stx.inv(stx.diag(d) @ stx.diag(d.copy())))


def _dead(program, mutation):
    """Append instructions that no result reads. The projected proof stays the same."""

    def copy(ins, **changes):
        return replace(ins, outputs=tuple(replace(v) for v in ins.outputs), **changes)

    if mutation == "failing":
        # NumPy raises AxisError on every call. Only execution would reach it.
        reduction = next(ins for ins in program.body if ins.op == "all")
        extra = (copy(reduction, static=(("axis", (5,)),)),)
    elif mutation == "duplicate":
        extra = (copy(program.body[0]),)
    else:
        # A status check that reaches neither a guard nor the reported status.
        check = next(ins for ins in reversed(program.body) if ins.op == "check")
        extra = (copy(check),)
    return replace(program, body=(*program.body, *extra))


@pytest.mark.parametrize("require", ["bound", "exact"])
@pytest.mark.parametrize("mutation", ["failing", "duplicate", "status"])
@pytest.mark.parametrize("kind", ["solve", "product"])
def test_dead_instruction_cannot_reach_the_checker(kind, mutation, require, monkeypatch):
    with stx.use_backend("numpy"):
        query = _query() if kind == "solve" else _product_query()
        plan = stx.plan(query)
    altered = _change(plan, _dead(plan._program, mutation))
    if mutation == "failing":
        with np.errstate(all="ignore"), pytest.raises(np.exceptions.AxisError):
            run(altered._program, separate_inputs(query)[1], by_name("numpy"))
    monkeypatch.setattr(_checked, "_check", lambda *args: pytest.fail("dead code reached Lean"))
    with pytest.raises(Unsupported, match=DEAD):
        lean.check(altered, lean_root=ROOT, require=require)
    with pytest.raises(Unsupported, match=DEAD):
        lean.check(altered, lean_root=ROOT)
    # The emitter itself must refuse the program even when called directly.
    targets = _checked.checked_targets(altered._layout, (0,))
    with pytest.raises(Unsupported, match=DEAD) as failure:
        _checked._proof(altered._layout, altered._program, targets)
    assert DEAD in str(failure.value)
    assert len(targets) == 1 and targets[0].output == 0


@pytest.mark.parametrize("require", ["bound", "exact"])
@pytest.mark.parametrize("kind", ["solve", "product"])
def test_live_planned_program_still_reaches_the_checker(kind, require, monkeypatch):
    sources = []
    monkeypatch.setattr(_checked, "_check", lambda source, *args: sources.append(source))
    with stx.use_backend("numpy"):
        query = _query() if kind == "solve" else _product_query()
        plan = stx.plan(query)
        checked = lean.check(plan, lean_root=ROOT, require=require)
        (established,) = checked.run(query).bound_established
    assert sources == [checked.source]
    assert checked.guarantees == (lean.Guarantee.BOUND,)
    assert established and all(established)
    targets = _checked.checked_targets(plan._layout, (0,))
    proof = _checked._proof(plan._layout, plan._program, targets)
    assert proof.source == checked.source
    assert proof.source.count(f"Structax.IR.MBridge.{kind}_bounds") == 1


def test_unsupported_scopes_cannot_get_a_checked_solve(planned):
    # A tuple can be checked as a plan but is never a single solve.
    from structax.interop.lean._diagonal import solve_slots

    pair = stx.plan((_query(), _query()))
    with pytest.raises(Unsupported):
        solve_slots(pair._layout)
    for plan in (
        stx.plan(_query(), verify_residuals=False),
        stx.plan(_query(np.complex128)),
        stx.plan(stx.solve(stx.diag(np.ones(2)), np.ones(2))),
    ):
        with pytest.raises(Unsupported):
            lean.check(plan, lean_root=ROOT)


@pytest.mark.parametrize("failure", ["missing", "timeout", "empty", "rejected"])
def test_checker_failure_cannot_issue_an_executable(planned, monkeypatch, failure):
    def broken(command, **kwargs):
        if failure == "missing":
            raise FileNotFoundError()
        if failure == "timeout":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return subprocess.CompletedProcess(
            command, int(failure == "rejected"), stdout="", stderr=""
        )

    monkeypatch.setattr(_checked.subprocess, "run", broken)
    error = {
        "missing": Unsupported,
        "timeout": TimeoutError,
        "empty": ValueError,
        "rejected": ValueError,
    }
    with pytest.raises(error[failure]):
        lean.check(planned, lean_root=ROOT)


def test_symbolic_and_expanded_reductions_keep_the_same_surviving_index():
    from structax.interop.lean._operations import _reduction
    from structax.interop.lean._ssa import _program_terms
    from structax.interop.lean._tensor import _Scalar, _Tensor
    from structax.ir import Instruction, Output, Program, Value
    from structax.kernels.cost import Poly, Work

    source = Value(tuple(map(Poly.constant, (2, 3))), np.dtype("float64"))
    target = replace(source, shape=tuple(map(Poly.constant, (1, 3))))
    ins = Instruction("sum", (source,), (("axis", -2), ("keepdims", True)), (target,), Work())
    out = Output(target, Value((), np.dtype("int32")))
    program = Program((source,), (ins,), (out,))
    axes, positions = _reduction((2, 3), dict(ins.static), (1, 3))
    assert (axes, positions) == ((0,), {1: 1})
    assert _reduction((2, 3), {"axis": -2}, (3,)) == ((0,), {1: 0})
    entries = _Tensor((2, 3), lambda i: _Scalar(f"a{i[0]}{i[1]}"))
    resolve, _ = _program_terms(program.body, {source: lambda: entries})
    assert resolve(target).at((0, 2)).text == "(a02 + a12)"


def test_out_of_bounds_exact_index_cannot_wrap():
    from structax.interop.lean._ssa import _get_item
    from structax.interop.lean._tensor import _Tensor

    for index in (-4, 3):
        with pytest.raises(Unsupported, match="outside"):
            _get_item(_Tensor((3,), lambda i: i), (index,), ())


@pytest.mark.slow
def test_checked_theorem_may_not_add_premises(planned, lean_library, monkeypatch):
    emit = _checked.solve_source

    def conditional(layout, program):
        prefix, _ = emit(layout, program).split("theorem checked :")
        return prefix + "theorem checked (h : False) : Solves entry status := h.elim\n"

    monkeypatch.setattr(_checked, "solve_source", conditional)
    with pytest.raises(ValueError, match="False → Solves entry status"):
        lean.check(planned, lean_root=ROOT)


@pytest.mark.slow
def test_checked_alternative_reciprocal_uses_original_equation(planned, lean_library):
    from structax import kernels
    from structax.generic.closure_apply import solve_diagonal
    from structax.ir import guard, require
    from structax.ir.trace import checked_input

    def reciprocal(a, vector):
        d = a.operand.values
        usable = kernels.ne(0, d) & kernels.isfinite(d)
        valid = require(kernels.all(usable))
        reciprocal = 1 / checked_input(d, usable)
        return guard(reciprocal[:, None] * vector, valid)

    rules = stx.api.default_rules.without(solve_diagonal.name).extend(
        replace(solve_diagonal, body=reciprocal)
    )
    query = _query()
    changed = stx.plan(query, rules=rules)
    checked = lean.check(changed, lean_root=ROOT)
    assert " * b" in checked.source.split("def status")[0]
    result = checked.results(query)
    np.testing.assert_array_equal(result.status, [0, 0, 0])
    np.testing.assert_array_equal(result.value, [[3.0, 1.0, 4.0], [-1.0, -2.0, -4.0]])


@pytest.mark.slow
def test_example_with_a_built_lean_project(lean_library, monkeypatch):
    """The general docs job runs without a Lean installation."""
    monkeypatch.chdir(ROOT.parent)
    path = ROOT.parent / "docs/concepts/lean-proofs.md"
    _, block = path.read_text().split("## Checking a solve before execution", 1)
    example = block.split("```py\n", 1)[1].split("```", 1)[0]
    scope = {}
    exec(compile(example, str(path), "exec"), scope)
    assert isinstance(scope["checked"]._execution, _checked._CheckedProgram)


@pytest.mark.slow
def test_saved_binding_requires_fresh_verification(planned, lean_library, tmp_path, monkeypatch):
    path = tmp_path / "plan.json"
    evidence = tmp_path / "evidence.json"
    checked = lean.check(planned, lean_root=ROOT)
    stx.serialization.save_plan(planned, path)
    checked.save_evidence(evidence)
    restored = stx.serialization.load_plan(path)
    record = json.loads(evidence.read_bytes())
    assert record["allowed_axioms"] == ["propext", "Classical.choice", "Quot.sound"]
    assert isinstance(checked, _dispatch.Issued)
    assert record["lean_version"] == checked._execution.lean_version

    with monkeypatch.context() as patch:

        def unavailable(*args):
            raise _checked.CheckerUnavailable("offline")

        patch.setattr(_checked, "_check", unavailable)
        with pytest.raises(Unsupported, match="offline"):
            lean.check(restored, lean_root=ROOT, evidence=evidence)
        # A dead definition would leave the projected proof intact, yet every call runs it.
        # It is refused before the evidence is read.
        program = restored._program
        first = program.body[0]
        extra = replace(first, outputs=tuple(replace(v) for v in first.outputs))
        changed_plan = _change(restored, replace(program, body=(*program.body, extra)))
        with pytest.raises(Unsupported, match=DEAD):
            lean.check(changed_plan, lean_root=ROOT, evidence=evidence)
        # Exchanging independent definitions changes the whole SSA but not the projected proof.
        body = list(program.body)
        i = next(i for i in range(len(body) - 1) if not {*body[i].outputs} & {*body[i + 1].inputs})
        body[i : i + 2] = body[i + 1], body[i]
        changed_plan = _change(restored, replace(program, body=tuple(body)))
        targets = _checked.checked_targets(restored._layout, None)
        assert (
            _checked._proof(restored._layout, changed_plan._program, targets).source
            == _checked._proof(restored._layout, program, targets).source
        )
        with pytest.raises(ValueError, match="Saved evidence"):
            lean.check(changed_plan, lean_root=ROOT, evidence=evidence)

        for key, value in (
            ("ssa_sha256", "0" * 64),
            ("toolchain", "other:v" + checked._execution.lean_version),
            ("lean_version", "0.0.0"),
            ("mathlib_revision", "0" * 40),
            ("allowed_axioms", [*record["allowed_axioms"], "sorryAx"]),
            ("version", True),
        ):
            changed = {**record, key: value}
            evidence.write_text(json.dumps(changed, sort_keys=True, indent=2) + "\n")
            with pytest.raises(ValueError, match="Saved evidence"):
                lean.check(restored, lean_root=ROOT, evidence=evidence)

    checked.save_evidence(evidence)
    fresh = lean.check(restored, lean_root=ROOT, evidence=evidence)
    assert fresh.fingerprint == checked.fingerprint
    q = _query()
    q.vector[0, 0] = 10
    assert fresh.results(q).value[0, 0] == 5
    q.vector[0, 0] = np.nan
    np.testing.assert_array_equal(fresh.results(q).status, [2, 0, 0])


@pytest.mark.slow
def test_reload_reads_current_pins_and_scope(planned, lean_library, tmp_path, monkeypatch):
    q = _query()
    plan = stx.plan((q, q))
    evidence = tmp_path / "binding.json"
    lean.check(plan, outputs=(0,), lean_root=ROOT).save_evidence(evidence)
    monkeypatch.setattr(_checked, "_check", lambda *args: pytest.fail("stale binding"))

    def refuse(outputs=(0,)):
        with pytest.raises(ValueError, match="Saved evidence"):
            lean.check(plan, outputs=outputs, lean_root=tmp_path, evidence=evidence)

    toolchain = tmp_path / "lean-toolchain"
    manifest = tmp_path / "lake-manifest.json"
    manifest.write_bytes((ROOT / manifest.name).read_bytes())
    toolchain.write_text("leanprover/lean4:v4.0.0")
    refuse()
    toolchain.write_bytes((ROOT / toolchain.name).read_bytes())
    refuse(outputs=(1,))
    packages = json.loads(manifest.read_bytes())
    mathlib = next(p for p in packages["packages"] if p["name"] == "mathlib")
    mathlib["rev"] = "1" * 40
    manifest.write_text(json.dumps(packages))
    refuse()
    packages["packages"].append(mathlib)
    manifest.write_text(json.dumps(packages))
    with pytest.raises(Unsupported, match="Mathlib pins"):
        lean.check(plan, outputs=(0,), lean_root=tmp_path, evidence=evidence)
    manifest.write_bytes((ROOT / manifest.name).read_bytes())
    monkeypatch.setattr(_checked, "_ALLOWED_AXIOMS", ("propext",))
    refuse()


@pytest.mark.slow
@pytest.mark.parametrize("case", ["actions", "solve", "lu", "cholesky", "product"])
def test_evidence_round_trip_for_frozen_programs(case, lean_library, tmp_path):
    with stx.use_backend("numpy"):
        d = np.arange(1.0, 9.0)
        u = np.eye(8, 2)
        b = np.ones((8, 2))
        base = stx.diag(d)
        update = base + stx.dense(u) @ stx.dense(u.T.copy())
        if case == "actions":
            query = stx.apply(stx.dense(u), b[:2])
        elif case == "solve":
            query = stx.solve(update, b)
        elif case == "product":
            query = stx.diagonal(stx.inv(base @ stx.diag(d.copy())))
        else:
            if case == "cholesky":
                matrix = stx.assume(base, stx.positive_definite) + stx.low_rank(u)
            else:
                matrix = stx.assume(update, stx.positive_definite)
            query = stx.solve(matrix, b), stx.logdet(matrix)
        plan = stx.plan(query, limits=stx.Limits(max_dense_entries=4))
        path = tmp_path / "plan.json"
        evidence = tmp_path / "binding.json"
        require = lean.Guarantee.BOUND if case == "product" else lean.Guarantee.EXACT
        checked = lean.check(plan, lean_root=ROOT, require=require)
        checked.save_evidence(evidence)
        stx.serialization.save_plan(plan, path)
        restored = stx.serialization.load_plan(path)
        fresh = lean.check(restored, lean_root=ROOT, require=require, evidence=evidence)
        assert fresh.fingerprint == checked.fingerprint
        evidence.write_bytes(b"{}")
        with pytest.raises(ValueError, match="Saved evidence"):
            lean.check(restored, lean_root=ROOT, require=require, evidence=evidence)
        if case == "product":
            d[0] = 2
            assert fresh.run(query).results[0].value[0] == 0.5
            d[0] = 0
            with np.errstate(divide="ignore"):
                failed = fresh.run(query)
            assert failed.bounds == ((None,),)
            assert failed.results[0].status == stx.Status.UNRESOLVED
        else:
            b *= 2
            result = fresh.results(query)
            answer = result[0] if isinstance(result, tuple) else result
            assert answer.ok
            reference = u @ b[:2] if case == "actions" else np.linalg.solve(np.diag(d) + u @ u.T, b)
            np.testing.assert_allclose(answer.value, reference, rtol=1e-15)
            if case in ("lu", "cholesky"):
                assert isinstance(result, tuple)
                assert result[1].ok
                np.testing.assert_allclose(
                    result[1].value, np.linalg.slogdet(np.diag(d) + u @ u.T)[1], rtol=1e-15
                )
            b[0, 1] = np.nan
            result = fresh.results(query)
            answer = result[0] if isinstance(result, tuple) else result
            np.testing.assert_array_equal(answer.status, [0, 2])


def test_mathlib_checkout_must_match_manifest(planned, monkeypatch):
    version = (ROOT / "lean-toolchain").read_text().strip().split(":v")[-1]

    def mismatched(command, **kwargs):
        if command[0] == "lake":
            output = f"ready with Lean {version}\nchecked with Lean {version}\n"
        else:
            assert command == ["git", "rev-parse", "HEAD"]
            assert kwargs["cwd"].name == "mathlib"
            output = "1" * 40
        return subprocess.CompletedProcess(command, 0, output, "")

    monkeypatch.setattr(_checked.subprocess, "run", mismatched)
    with pytest.raises(_checked.CheckerProtocolError, match="Mathlib checkout"):
        lean.check(planned, lean_root=ROOT)


def test_environment_must_stay_fixed_during_verification(planned, monkeypatch):
    def changed(*args):
        monkeypatch.setattr(_checked, "_ALLOWED_AXIOMS", ("propext",))

    monkeypatch.setattr(_checked, "_check", changed)
    with pytest.raises(_checked.CheckerProtocolError, match="environment changed"):
        lean.check(planned, lean_root=ROOT)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"toolchain": "leanprover/lean4:v4.0.0"}, "Missing Lean kernel"),
        ({"mathlib_revision": "1" * 40}, "Mathlib checkout"),
    ],
)
def test_checker_cannot_certify_b_under_a_after_environment_switch(
    planned, monkeypatch, change, reason
):
    original = _checked._environment(ROOT)
    switched = replace(original, **change)
    # The old checker read A for the binding, B inside _check and A on return.
    snapshots = iter((original, switched, original))
    monkeypatch.setattr(_checked, "_environment", lambda root: next(snapshots))

    def run_under_b(command, **options):
        if command[0] == "lake":
            output = f"ready with Lean {switched.version}\nchecked with Lean {switched.version}\n"
        else:
            assert command == ["git", "rev-parse", "HEAD"]
            output = switched.mathlib_revision
        return subprocess.CompletedProcess(command, 0, output, "")

    monkeypatch.setattr(_checked.subprocess, "run", run_under_b)
    with pytest.raises(_checked.CheckerProtocolError, match=reason):
        lean.check(planned, lean_root=ROOT)


@pytest.mark.slow
def test_evidence_reload_in_fresh_process(planned, lean_library, tmp_path):
    checked = lean.check(planned, lean_root=ROOT)
    stx.serialization.save_plan(planned, tmp_path / "plan.json")
    checked.save_evidence(tmp_path / "evidence.json")
    script = """
import sys

import numpy as np
import structax as stx
from structax.interop import lean

with stx.use_backend("numpy"):
    restored = stx.serialization.load_plan("plan.json")
    fresh = lean.check(restored, lean_root=sys.argv[1], evidence="evidence.json")
    assert fresh.fingerprint == sys.argv[2]
    rhs = np.array([[9., 3., 12.], [-6., 5., 0.]])
    query = stx.solve(stx.diag(np.array([3., -2.])), rhs)
    np.testing.assert_array_equal(fresh.results(query).value, [[3., 1., 4.], [3., -2.5, 0.]])
    rhs[0, 1] = np.nan
    result = fresh.results(query)
    np.testing.assert_array_equal(result.status, [0, 2, 0])
    assert np.isnan(result.value[:, 1]).all()
"""
    subprocess.run(
        [sys.executable, "-I", "-c", script, str(ROOT), checked.fingerprint],
        cwd=tmp_path,
        check=True,
        timeout=180,
    )
