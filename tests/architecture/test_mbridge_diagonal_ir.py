"""Absorb the diagonal checkers through the Structax.IR query boundary.

One status lowering serves the diagonal and solve checkers. The pinned
definitions are unchanged, and each checked diagonal output derives its frozen
specification both directly and through `Structax.IR.MBridge`.
"""

import re
import subprocess
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import structax as stx
from structax.errors import Unsupported
from structax.interop import lean
from structax.interop.lean import _checked, _woodbury
from structax.interop.lean._templates import checked_imports
from structax.planner.verification import ProofRejected

ROOT = Path(__file__).resolve().parents[2]
LEAN = ROOT / "lean"
CHALLENGE = ROOT / "scripts/comparator/Challenge.lean"
SOLVE_BRIDGE = (
    "Structax.IR.MBridge.solve_bounds (Structax.IR.MBridge.Solve.Accepts.of_solves checked) kernel"
)
PRODUCT_BRIDGE = "Structax.IR.MBridge.product_bounds checked"


@pytest.fixture(autouse=True)
def numpy_backend():
    with stx.use_backend("numpy"):
        yield


def _pinned_queries():
    """The diagonal outputs emitted for the Comparator challenge."""
    d = stx.diag(np.array([3.0, 7.0]))
    e = stx.diag(np.array([5.0, 8.0]))
    b = np.array([[2.0, 3.0], [4.0, 5.0]])
    return stx.solve(d, b), stx.diagonal(stx.inv(d @ e))


def _source(plan, outputs=None):
    targets = _checked.checked_targets(plan._layout, outputs)
    return _checked._proof(plan._layout, plan._program, targets).source


def _namespace(source, name):
    body = source.split(f"namespace {name}\n", 1)[1]
    return body.split(f"end {name}\n", 1)[0]


def _definition(text, header):
    """One top-level definition up to the next blank line."""
    match = re.search(rf"(?m)^{re.escape(header)}.*?(?=\n\n)", text, re.DOTALL)
    assert match, header
    return match[0]


def test_pinned_definitions_survive_the_shared_lowering():
    emitted = _source(stx.plan(_pinned_queries()))
    challenge = CHALLENGE.read_text()
    for name, headers in (
        ("Output0", ("noncomputable def program", "noncomputable def entry", "def status")),
        ("Output1", ("def query", "def program", "def status")),
    ):
        ours, pinned = _namespace(emitted, name), _namespace(challenge, name)
        for header in headers:
            assert _definition(ours, header) == _definition(pinned, header)
        # The frozen theorem statements and their direct proofs are unchanged.
        for line in ("theorem checked :", "theorem bounded :"):
            assert _definition(ours, line) == _definition(pinned, line)


def test_each_output_derives_its_specification_through_both_paths():
    emitted = _source(stx.plan(_pinned_queries()))
    assert emitted.startswith(checked_imports("IR.MBridge", "TightDiagonalBounds"))
    solve, product = _namespace(emitted, "Output0"), _namespace(emitted, "Output1")
    assert solve.count("theorem bounded : Bounds entry status := bounds_of_solve checked") == 1
    assert solve.count(SOLVE_BRIDGE) == 1 and "product_bounds" not in solve
    # The bridge consumes the kernel identification, which the audit covers.
    assert solve.count("theorem kernel : Structax.IR.MBridge.Solve.Kernel entry") == 1
    assert solve.count("for decl in #[``checked, ``bounded, ``kernel]") == 1
    assert product.count("Bounds query program status := bounds_of_product checked") == 1
    assert product.count(PRODUCT_BRIDGE) == 1
    assert "solve_bounds" not in product and "kernel" not in product


def test_bound_export_requires_the_bridge_theorem():
    plan = stx.plan(_pinned_queries())
    declared = lean.theorems()
    obligations, gaps = _checked.bound_obligations(plan, declared)
    assert len(obligations) == 2 and not gaps
    for kind, bridge in (
        ("solve", "Structax.IR.MBridge.solve_bounds"),
        ("product", "Structax.IR.MBridge.product_bounds"),
    ):
        obligations, gaps = _checked.bound_obligations(plan, declared - {bridge})
        assert len(obligations) == 1
        (gap,) = gaps
        assert f"lacks the {kind} bound theorem" in gap.reason


def _solve_plan():
    d = stx.diag(np.array([2.0, -4.0]))
    return stx.plan(stx.solve(d, np.array([[6.0, 2.0, 8.0], [4.0, 8.0, 16.0]])))


def _alter(plan, program):
    return replace(plan, _assembled=replace(plan._assembled, program=program))


def _static(ins, **changes):
    return replace(ins, static=tuple((k, changes.get(k, v)) for k, v in ins.static))


def _finite_chain(program):
    """where(eq(prior, 0), logical_and(True, all(isfinite(x), axis=0)), True) and its mask."""
    defs = {out: ins for ins in program.body for out in ins.outputs}
    (record,) = program.results
    (where,) = [
        defs[ins.inputs[0]]
        for ins in program.body
        if ins.op == "check" and defs[ins.inputs[0]].op == "where"
    ]
    eq, conjunction, skip = (defs[v] for v in where.inputs)
    reduction = defs[conjunction.inputs[1]]
    mask = defs[defs[record.value].inputs[0]]
    (zero,) = [defs[v] for v in mask.inputs if v is not record.status]
    return {
        "where": where,
        "zero": defs[eq.inputs[1]],
        "initial": defs[conjunction.inputs[0]],
        "reduction": reduction,
        "isfinite": defs[reduction.inputs[0]],
        "mask_zero": zero,
        "skip": skip,
    }


def _mutate(program, kind):
    """Each mutation changes one status edge or static argument in place."""
    body = list(program.body)
    (record,) = program.results
    chain = _finite_chain(program)

    def edit(target, change):
        index = next(i for i, ins in enumerate(body) if ins is target)
        body[index] = change(target)

    check = next(ins for ins in body if ins.op == "check")
    divisor = program.inputs[0]
    # The residual's own scaling also compares exponents. Select the public tolerance test.
    error = dict(record.diagnostics)["backward_error"]
    (accepts_error,) = (ins for ins in body if ins.op == "le" and ins.inputs[0] is error)
    if kind == "otherwise_float":
        edit(check, lambda ins: _static(ins, otherwise=2.0))
    elif kind == "otherwise_numpy":
        edit(check, lambda ins: _static(ins, otherwise=np.int32(2)))
    elif kind == "zero_bool":
        edit(chain["zero"], lambda ins: _static(ins, value=False))
    elif kind == "zero_float":
        edit(chain["zero"], lambda ins: _static(ins, value=0.0))
    elif kind == "mask_zero_bool":
        edit(chain["mask_zero"], lambda ins: _static(ins, value=False))
    elif kind == "axis_float":
        edit(chain["reduction"], lambda ins: _static(ins, axis=(0.0,)))
    elif kind == "tolerance_numpy":
        le = accepts_error
        tolerance = next(ins for ins in body if le.inputs[1] in ins.outputs)
        edit(tolerance, lambda ins: _static(ins, value=np.float64(dict(ins.static)["value"])))
    elif kind == "initial_int":
        edit(chain["initial"], lambda ins: _static(ins, value=1))
    elif kind == "swapped_residual":
        norm = dict(record.diagnostics)["residual_norm"]
        le = accepts_error
        edit(le, lambda ins: replace(ins, inputs=(norm, ins.inputs[1])))
    elif kind == "swapped_finite":
        edit(chain["isfinite"], lambda ins: replace(ins, inputs=(program.inputs[-1],)))
    elif kind == "divisor_guard":
        finite = next(ins for ins in body if ins.op == "isfinite" and ins.inputs == (divisor,))
        guard = next(ins for ins in body if ins.op == "where" and ins.inputs[1] is divisor)
        edit(guard, lambda ins: replace(ins, inputs=(finite.outputs[0], *ins.inputs[1:])))
    elif kind == "disconnected_status":
        join = next(ins for ins in body if ins.op == "maximum" and record.status not in ins.outputs)
        return replace(program, results=(replace(record, status=join.outputs[0]),))
    else:
        raise AssertionError(kind)
    return replace(program, body=tuple(body))


def _differs(a, b):
    """Compare static arguments by type and value and operands by identity."""
    return any(
        x.op != y.op
        or repr(x.static) != repr(y.static)
        or any(u is not v for u, v in zip(x.inputs, y.inputs, strict=True))
        for x, y in zip(a.body, b.body, strict=True)
    ) or any(r.status is not s.status for r, s in zip(a.results, b.results, strict=True))


TYPE_SWAPS = (
    "otherwise_float",
    "otherwise_numpy",
    "zero_bool",
    "zero_float",
    "mask_zero_bool",
    "axis_float",
    "tolerance_numpy",
    "initial_int",
)


@pytest.mark.parametrize(
    "kind",
    [*TYPE_SWAPS, "swapped_residual", "swapped_finite", "divisor_guard", "disconnected_status"],
)
def test_malformed_diagonal_status_cannot_reach_lean(kind, monkeypatch):
    plan = _solve_plan()
    # Positive control: the same program lowers before any mutation.
    assert "theorem checked : Solves entry status" in _source(plan)
    altered = _alter(plan, _mutate(plan._program, kind))
    assert _differs(altered._program, plan._program)
    monkeypatch.setattr(
        _checked, "_check", lambda *args: pytest.fail("unbound program reached Lean")
    )
    with pytest.raises(Unsupported):
        lean.check(altered, lean_root=LEAN)


def test_woodbury_sites_share_strict_static_matching(monkeypatch):
    base = stx.diag(np.arange(1.0, 9.0))
    u = stx.dense(np.arange(16.0).reshape(8, 2))
    w = stx.dense(np.arange(16.0).reshape(2, 8))
    limits = stx.Limits(max_dense_entries=4)
    plan = stx.plan(stx.solve(base + u @ w, np.ones((8, 3))), limits=limits)
    signals = _woodbury._source(plan._layout, plan._program).split("def signals")[1]
    assert "if (if s6 = 0 then t.finite else true) then 0 else 2" in signals
    program = plan._program
    for change in ({"otherwise": 2.0}, {"otherwise": np.int32(2)}):
        body = tuple(
            _static(ins, **change) if ins.op == "check" and ins.outputs[0].per_column else ins
            for ins in program.body
        )
        monkeypatch.setattr(
            _checked, "_check", lambda *args: pytest.fail("unbound program reached Lean")
        )
        with pytest.raises(Unsupported):
            lean.check(_alter(plan, replace(program, body=body)), lean_root=LEAN, require="exact")


def _product_plan():
    return stx.plan(_pinned_queries()[1])


def _loosen(program, kind):
    """Replace one exact static argument by an equal value of another type, or add one."""
    defs = {out: ins for ins in program.body for out in ins.outputs}
    (record,) = program.results
    mask = defs[record.value]
    test = next(ins for ins in program.body if ins.op == "ne")
    target, change = {
        "sentinel_dtype": (defs[mask.inputs[2]], lambda ins: _static(ins, dtype=None)),
        "divisor_zero": (
            next(defs[v] for v in test.inputs if v in defs and defs[v].op == "constant"),
            lambda ins: _static(ins, value=False),
        ),
        "where_axis": (mask, lambda ins: replace(ins, static=(*ins.static, ("axis", False)))),
        # NumPy would read where=False as an output mask and leave the result uninitialized.
        "div_static": (
            next(ins for ins in program.body if ins.op == "div"),
            lambda ins: replace(ins, static=(("where", False),)),
        ),
    }[kind]
    body = tuple(change(ins) if ins is target else ins for ins in program.body)
    return replace(program, body=body)


@pytest.mark.parametrize("path", ["solve", "product"])
@pytest.mark.parametrize("kind", ["sentinel_dtype", "divisor_zero", "where_axis", "div_static"])
def test_loose_static_arguments_cannot_reach_lean(path, kind, monkeypatch):
    plan = _solve_plan() if path == "solve" else _product_plan()
    # Positive control: the unaltered program lowers. NumPy treats the loose
    # values as equal, so only a type-aware comparison can tell them apart.
    assert "theorem checked" in _source(plan)
    altered = _alter(plan, _loosen(plan._program, kind))
    assert _differs(altered._program, plan._program)
    monkeypatch.setattr(
        _checked, "_check", lambda *args: pytest.fail("unbound program reached Lean")
    )
    with pytest.raises(Unsupported):
        lean.check(altered, lean_root=LEAN)


@pytest.mark.parametrize("stop", [2.5, 2.0, True], ids=["fraction", "float", "bool"])
def test_product_identity_slice_needs_exact_bounds(stop, monkeypatch):
    plan = _product_plan()
    program = plan._program
    getitem = next(ins for ins in program.body if ins.op == "getitem")
    ((kind, start, bound, stride),) = dict(getitem.static)["index"]
    # Positive control: the recorded bound is a size polynomial of the exact length.
    assert int(bound) == 2 and "theorem checked" in _source(plan)
    sliced = _static(getitem, index=((kind, start, stop, stride),))
    body = tuple(sliced if ins is getitem else ins for ins in program.body)
    altered = _alter(plan, replace(program, body=body))
    assert _differs(altered._program, program)
    monkeypatch.setattr(
        _checked, "_check", lambda *args: pytest.fail("unbound program reached Lean")
    )
    with pytest.raises(Unsupported):
        lean.check(altered, lean_root=LEAN)


# A diagonal solve in Structax.IR. The kernel register R precedes d, b and c.
IR_SOLVE = """
open Structax.IR Structax.IR.MBridge Structax.IR.MBridge.Solve Structax.ErrorBounds
open scoped Matrix.Norms.L2Operator

def inputs : List Shape := [⟨3, none⟩, ⟨3, some 2⟩, ⟨3, some 2⟩]
def query : Query inputs 3 2 := ⟨[reg inputs 0, reg inputs 0], reg inputs 1⟩
def start := Start inputs 3
def scope : List Shape := ⟨3, some 2⟩ :: start
def program : Program start scope :=
  (Program.inputs : Program start start).bind (VALUE)
def plan : Plan inputs scope 3 2 :=
  ⟨program, ⟨reg scope 0, .finite .zero (reg scope 0) 2, .finite .zero (STATUS) CODE,
    .finite .zero (reg scope 0) 2⟩⟩

theorem decided : check query plan = true := by decide +kernel

theorem bounded (ρ : Env (Val ℝ) inputs) (tests : FiniteTests scope) (residual : Bool)
    (j : Fin 2) (ok : code ⟨decide (∀ i, query.coefficient ρ i ≠ 0), residual⟩ plan tests j = 0)
    {ε : ℝ} (he : 0 ≤ ε) (y : Fin 3 → ℝ)
    (hc : accepted ε (query.coefficient ρ) (fun i => ρ query.rhs i j) y) :
    guarantees ε (query.coefficient ρ) (fun i => ρ query.rhs i j) y
      (fun i => plan.program.run (initial ρ (Reciprocal.guarded (query.coefficient ρ)))
        plan.output.value i j) :=
  guarantees_of_check query plan decided ρ tests residual j ok he y hc

theorem reported (ρ : Env (Val ℝ) inputs) (w : Reciprocal 3 ℝ) (tests : FiniteTests scope)
    (t : Tests) (j : Fin 2) (ok : code t plan tests j = 0) :
    plan.output.column (plan.program.run (initial ρ w)) tests j =
      ⟨0, 0, some (fun i => plan.program.run (initial ρ w) plan.output.value i j)⟩ :=
  observed query plan ρ w tests t (Structax.IR.sound _ _ _ decided _ tests) j ok

theorem divisor :
    (Reciprocal.guarded (fun _ : Fin 1 => (DIVISOR : ℝ))).Contracts (fun _ => DIVISOR) :=
  Reciprocal.guarded_contracts (fun _ => by norm_num)

example : ¬ ∀ (c : Boundary 1) (y : Fin 1 → ℝ), accepted 0 c.coefficient c.rhs y →
    guarantees 0 c.coefficient c.rhs y c.exact := accepted_alone
example : ¬ ∀ o : Observed 1, o.Transfers →
    ‖Matrix.diagonal (o.read - o.target)‖ ≤ o.budget.error := transfer_alone
"""

VALID = {
    "VALUE": ".mul (reg start 0) (reg start 2)",
    "STATUS": "reg scope 0",
    "CODE": "2",
    "DIVISOR": "2",
}


def _ir_source(**changes):
    source = IR_SOLVE
    for key, value in {**VALID, **changes}.items():
        source = source.replace(key, value)
    audit = _checked._audit("decided", "bounded", "reported", "divisor")
    return checked_imports("IR.MBridge") + source + audit + _checked._CONFIRM


@pytest.mark.slow
def test_ir_diagonal_solve_composes_with_the_rational_check(lean_library):
    _checked._check(_ir_source(), _checked._environment(LEAN), 600)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("change", "failure"),
    [
        ({"VALUE": ".scale 1 (reg start 2)"}, "decide"),
        ({"VALUE": ".mul (reg start 0) (reg start 3)"}, "decide"),
        ({"STATUS": "reg scope 3"}, "decide"),
        ({"CODE": "3"}, "decide"),
        ({"DIVISOR": "0"}, "unsolved goals|linarith failed|norm_num"),
    ],
    ids=["unsolved", "swapped_rhs", "status_register", "failure_code", "zero_divisor"],
)
def test_lean_refuses_ir_diagonal_mutations(change, failure, lean_library):
    with pytest.raises(ProofRejected, match=failure):
        _checked._check(_ir_source(**change), _checked._environment(LEAN), 600)


@pytest.mark.slow
def test_checked_plan_derives_both_specifications(lean_library):
    queries = _pinned_queries()
    checked = lean.check(stx.plan(queries), lean_root=LEAN)
    assert checked.source.count(SOLVE_BRIDGE) == 1
    assert checked.source.count(PRODUCT_BRIDGE) == 1
    run = checked.run(queries)
    solve, product = run.bounds
    assert len(solve) == 2 and product is not None
    np.testing.assert_array_equal(run.results[0].status, [0, 0])


BRIDGE_MUTATIONS = {
    "solve": ("_SOLVE", SOLVE_BRIDGE, "Structax.IR.MBridge.product_bounds checked"),
    "product": ("_PRODUCT", PRODUCT_BRIDGE, "Structax.IR.MBridge.solve_bounds checked"),
    # The frozen contract alone no longer feeds the solve bridge.
    "solve_without_kernel": ("_SOLVE", SOLVE_BRIDGE, "Structax.IR.MBridge.solve_bounds checked"),
}


@pytest.mark.slow
@pytest.mark.parametrize("path", ["solve", "product", "solve_without_kernel"])
def test_bridge_cannot_derive_another_specification(path, lean_library, monkeypatch):
    template, bridge, other = BRIDGE_MUTATIONS[path]
    original = getattr(_checked, template)
    mutated = original.replace(bridge, other)
    assert mutated != original
    monkeypatch.setattr(_checked, template, mutated)
    with pytest.raises(ProofRejected):
        lean.check(stx.plan(_pinned_queries()), lean_root=LEAN)


# Print every Structax constant reachable from a root through types and values.
REACHABLE = """import Structax
open Lean

partial def reach (env : Environment) : List Name → NameSet → NameSet
  | [], seen => seen
  | name :: rest, seen =>
    if seen.contains name then reach env rest seen else
      let used := match env.find? name with
        | some info => info.getUsedConstantsAsSet.toList.filter (`Structax).isPrefixOf
        | none => []
      reach env (used ++ rest) (seen.insert name)

run_cmd do
  let env ← getEnv
  for root in [ROOTS] do
    for name in (reach env [root] {}).toList do
      IO.println s!"{root}\t{name}"
"""

# Shared execution, the decided checker and the reciprocal kernel.
SHARED = {
    "Structax.IR.Program.run",
    "Structax.IR.Agrees",
    "Structax.IR.sound",
    "Structax.IR.check",
    "Structax.IR.Reciprocal.guarded",
}
FROZEN = {
    "Structax.IR.MBridge.solve_bounds": {
        "Structax.CheckedSolve.bounds_of_solve",
        "Structax.CheckedSolve.Solves",
    },
    "Structax.IR.MBridge.product_bounds": {
        "Structax.CheckedProduct.bounds_of_product",
        "Structax.CheckedProduct.Term.exact_eq_target",
    },
}


def _reachable(path):
    roots = [
        *FROZEN,
        "Structax.CheckedSolve.bounds_of_solve",
        "Structax.CheckedProduct.bounds_of_product",
    ]
    path.write_text(REACHABLE.replace("ROOTS", ", ".join(f"``{r}" for r in roots)))
    result = subprocess.run(
        ["lake", "env", "lean", str(path)], cwd=LEAN, capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stdout + result.stderr
    edges = defaultdict(set)
    for line in result.stdout.splitlines():
        root, name = line.split("\t")
        edges[root].add(name)
    assert set(edges) == set(roots)
    return edges


@pytest.mark.slow
def test_bridges_route_through_shared_execution(lean_library, tmp_path):
    reachable = _reachable(tmp_path / "Reachable.lean")
    for bridge, frozen in FROZEN.items():
        assert SHARED <= reachable[bridge], bridge
        assert not frozen & reachable[bridge], bridge
    # Failing control: the frozen derivations reach none of the shared core,
    # so the check above distinguishes a bridge from a renamed frozen proof.
    for frozen in (
        "Structax.CheckedSolve.bounds_of_solve",
        "Structax.CheckedProduct.bounds_of_product",
    ):
        assert not SHARED & reachable[frozen], frozen


@pytest.mark.slow
def test_swapped_product_observations_are_rejected(lean_library):
    plan = stx.plan(_pinned_queries()[1])
    program = plan._program
    (mul,) = [ins for ins in program.body if ins.op == "mul"]
    swapped = replace(mul, inputs=mul.inputs[::-1])
    body = tuple(swapped if ins is mul else ins for ins in program.body)
    with pytest.raises(ProofRejected):
        lean.check(_alter(plan, replace(program, body=body)), lean_root=LEAN)
