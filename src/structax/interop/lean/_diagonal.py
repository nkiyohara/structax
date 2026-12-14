"""Checked diagonal solves and shared lowering for guarded diagonal programs."""

from dataclasses import dataclass
from math import isnan

import numpy as np

from ...checks import solve_tolerance
from ...errors import Unsupported
from ...ir import Instruction, Program, Value
from ...ir.layout import InputLayout, InputSlot
from ...operators import Diagonal, Inverse, Product
from ...queries import Apply
from ...result import Status
from ._ssa import _protected_divisor, _ssa_reader, _successful_value
from ._tensor import _number, _shape


def _require(condition, message):
    if not condition:
        raise Unsupported(f"Checked diagonal program requires {message}")


def _fin(i: int) -> str:
    # Bare numerals in Fin k wrap modulo k. Prove the range at every use.
    return f"⟨{i}, by decide⟩"


@dataclass(frozen=True, slots=True)
class SolveInputs:
    """Distinct local slots and the original coefficient's ordered uses of them."""

    diagonals: tuple[InputSlot, ...]
    rhs: InputSlot
    factors: tuple[int, ...]

    @property
    def indices(self) -> str:
        return "[" + ", ".join(map(_fin, self.factors)) + "]"


def solve_slots(layout: InputLayout) -> SolveInputs:
    query = layout.tree
    if not (
        layout.backend == "numpy"
        and type(query) is Apply
        and query.method is None
        and query.key is None
        and not query.operator.properties
    ):
        raise Unsupported("Expected a plain NumPy diagonal solve")
    op = query.operator
    # Inverting a product reverses the order of its factors.
    factors = tuple(reversed(op.factors)) if type(op) is Product else (op,)
    diagonals: dict[int, InputSlot] = {}
    uses = []
    for factor in factors:
        if not (
            type(factor) is Inverse
            and not factor.properties
            and type(factor.operand) is Diagonal
            and not factor.operand.properties
            and factor.operand.orientation == "plain"
            and type(factor.operand.values) is InputSlot
        ):
            raise Unsupported("Expected a plain NumPy diagonal solve")
        slot = factor.operand.values
        _require(diagonals.setdefault(slot.index, slot) == slot, "consistent input slots")
        uses.append(slot.index)
    b = query.vector
    _require(
        type(b) is InputSlot
        and not b.repeats
        and len(b.shape) == 2
        and min(b.shape) > 0
        and b.dtype in (np.dtype("float32"), np.dtype("float64"))
        and b.index == len(diagonals) > 0
        and set(diagonals) == set(range(b.index))
        and all(
            not d.repeats and d.shape == b.shape[:1] and d.dtype == b.dtype
            for d in diagonals.values()
        ),
        "real float32 or float64 diagonals (n,) and a matching RHS (n, m)",
    )
    return SolveInputs(tuple(diagonals[i] for i in range(b.index)), b, tuple(uses))


def _definition(defs, value, op) -> Instruction:
    ins = defs.get(value)
    if ins is None or ins.op != op or ins.outputs != (value,):
        raise Unsupported(f"Expected a single {op} definition")
    return ins


def _constant(defs, value):
    ins = _definition(defs, value, "constant")
    _require(not value.shape and dict(ins.static)["dtype"] == value.dtype, "a scalar literal")
    return dict(ins.static)["value"]


def _unmask(record, defs):
    guarded = _successful_value(record, defs)
    if not isinstance(guarded, Value) or guarded is record.value:
        raise Unsupported("Expected a failure mask tied to the returned status")
    sentinel = defs[record.value].inputs[2]
    _require(
        sentinel.dtype == guarded.dtype and isnan(_constant(defs, sentinel)), "a NaN failure value"
    )
    return guarded


def _entry(program, record):
    """A scalar denotes the entry at arbitrary row i and column j, shared across let bindings."""
    *diagonals, b = program.inputs
    d = diagonals[0]
    lines: list[str] = []
    slots = {v: i for i, v in enumerate(diagonals)}
    masks: dict[Value, int] = {}

    def index(value):
        return f"({_fin(slots[value])} : Fin {len(slots)})"

    def lower(ins, out, read, defs):
        _require(len(ins.outputs) == 1 and out.dtype == d.dtype, "uniform real arithmetic")
        args = ins.inputs
        divisor = _protected_divisor(ins, defs)
        if divisor in slots:
            _require(_shape(out) == _shape(d), "a row-wise divisor")
            masks[args[0]] = slots[divisor]
            expression = f"Term.protectedDiagonal {index(divisor)}"
        elif ins.op == "getitem":
            (source,) = args
            _require(
                dict(ins.static)["index"] == (("slice", None, None, None), None)
                and _shape(source) == _shape(d)
                and _shape(out) == (*_shape(d), 1),
                "the diagonal row index to be preserved",
            )
            expression = f"Term.expand {read(source)}"
        elif ins.op in ("add", "sub", "mul", "div"):
            left, right = args
            _require(
                np.broadcast_shapes(_shape(left), _shape(right)) == _shape(out)
                and all(not x.shape or len(x.shape) == len(out.shape) for x in args),
                "pointwise row and column alignment",
            )
            symbol = {"add": "+", "sub": "-", "mul": "*", "div": "/"}[ins.op]
            expression = f"{read(left)} {symbol} {read(right)}"
        elif ins.op == "constant":
            scalar = _number(out.dtype.type(_constant(defs, out))).text.replace("𝕜", "ℝ")
            expression = f"Term.literal (k := {len(slots)}) ({scalar})"
        else:
            raise Unsupported(f"No checked row semantics for {ins.op}")
        name = f"v{len(lines)}"
        lines.append(f"  let {name} := {expression}")
        return name

    def binding(v: Value):
        return lambda: f"(Term.diagonal {index(v)})"

    bindings = {v: binding(v) for v in slots}
    bindings[b] = lambda: "b"
    read, defs = _ssa_reader(program.body, bindings, lower)
    guarded = _unmask(record, defs)
    result = read(guarded)
    _require(
        len(masks) == len(slots) and set(masks.values()) == set(slots.values()),
        "one shared finite, nonzero diagonal mask per input",
    )
    return "\n".join([*lines, f"  {result}"]), defs, guarded, masks


def _solve_status(program, record, defs, guarded, masks):
    *diagonals, b = program.inputs
    d = diagonals[0]
    columns = _shape(b)[1:]
    diagnostics = dict(record.diagnostics)
    _require(
        tuple(diagnostics) == ("backward_error", "residual_norm", "rhs_norm")
        and len(record.diagnostics) == 3
        and all(_shape(x) == columns and x.dtype == d.dtype for x in diagnostics.values()),
        "per-column solve diagnostics",
    )
    return _status(program, record, defs, guarded, masks, columns, diagnostics)


def _status(program, record, defs, guarded, masks, columns=(), diagnostics=None):
    """Lower the returned status join. Numerical tests remain opaque Booleans."""
    d = program.inputs[0]
    checks = set()
    names: dict[Value, str] = {}
    lines: list[str] = []

    def predicate(value):
        ins = defs.get(value)
        if ins is None or value.dtype != np.dtype(bool):
            raise Unsupported("Expected a Boolean check")
        if ins.op == "all":
            _require(
                len(ins.inputs) == 1
                and ins.inputs[0] in masks
                and not ins.static
                and not value.shape,
                "all diagonal entries to be checked",
            )
            return f"valid {_fin(masks[ins.inputs[0]])}"
        _require(_shape(value) == columns, "column checks")
        if ins.op == "le" and diagnostics is not None:
            error, bound = ins.inputs
            _require(
                error is diagnostics["backward_error"]
                and bound.dtype == d.dtype
                and _constant(defs, bound) == solve_tolerance(int(d.shape[0]), d.dtype),
                "the returned backward error and standard tolerance",
            )
            return "residual"
        previous_ok, finite_check, skip = _definition(defs, value, "where").inputs
        previous, zero = _definition(defs, previous_ok, "eq").inputs
        initial, reduced = _definition(defs, finite_check, "logical_and").inputs
        reduction = _definition(defs, reduced, "all")
        (tested,) = _definition(defs, reduction.inputs[0], "isfinite").inputs
        _require(
            _constant(defs, zero) == Status.OK
            and _constant(defs, initial) is True
            and _constant(defs, skip) is True
            and dict(reduction.static) == {"axis": (0,)}
            and tested is defs[guarded].inputs[0],
            "a finite-result check on the returned columns",
        )
        return f"(if {visit(previous)} = 0 then finite else true)"

    def visit(value):
        if value in names:
            return names[value]
        _require(
            value.dtype == np.dtype("int32")
            and (not columns or value.per_column == bool(value.shape))
            and _shape(value) in ((), columns),
            "scalar or per-column statuses",
        )
        op = defs[value].op
        if op == "constant" and not columns:
            _require(_constant(defs, value) == Status.OK, "an initially successful status")
            expression = "0"
        elif op == "max" and not columns:
            (source,) = defs[value].inputs
            _require(not source.shape and not defs[value].static, "a scalar status reduction")
            expression = visit(source)
        elif op == "maximum":
            left, right = defs[value].inputs
            expression = f"max {visit(left)} {visit(right)}"
        else:
            check = _definition(defs, value, "check")
            (condition,) = check.inputs
            _require(
                dict(check.static) == {"otherwise": Status.UNRESOLVED}
                and value.shape == condition.shape,
                "UNRESOLVED on failed checks",
            )
            expression = f"if {predicate(condition)} then 0 else {int(Status.UNRESOLVED)}"
            checks.add(value)
        name = names[value] = f"s{len(names)}"
        lines.append(f"  let {name} : ℕ := {expression}")
        return name

    root = visit(record.status)
    _require(set(defs[guarded].inputs[1:]) == checks, "all value guards in the returned status")
    for ins in program.body:
        if ins.op == "guard":
            _require(
                set(ins.inputs[1:]) <= checks
                and ins.outputs[0].guards == ins.inputs[1:]
                and ins.outputs[0].shape == ins.inputs[0].shape
                and ins.outputs[0].dtype == ins.inputs[0].dtype,
                "guard preservation throughout the program",
            )
    return "\n".join([*lines, f"  {root}"])


def solve_source(layout: InputLayout, program: Program) -> str:
    inputs = solve_slots(layout)
    b = inputs.rhs
    _require(
        len(program.inputs) == len(inputs.diagonals) + 1 and len(program.results) == 1,
        "diagonal slots, one RHS and one output",
    )
    for slot, value in zip((*inputs.diagonals, b), program.inputs, strict=True):
        _require(
            slot.shape == _shape(value) and value.dtype == slot.dtype and not value.guards,
            "input slot identity, shape and dtype",
        )
    (record,) = program.results
    _require(
        not isinstance(record.value, tuple)
        and _shape(record.value) == b.shape
        and record.value.dtype == b.dtype
        and _shape(record.status) == b.shape[1:],
        "a solution matrix with one status per column",
    )
    entry, defs, guarded, masks = _entry(program, record)
    status = _solve_status(program, record, defs, guarded, masks)
    return (
        _SOURCE.replace("ARITY", str(len(inputs.diagonals)))
        .replace("FACTORS", inputs.indices)
        .replace("ENTRY_BODY", entry)
        .replace("STATUS_BODY", status)
    )


IMPORTS = """import Structax.CheckedProduct
import Structax.CheckedSolve
import Lean

run_cmd IO.println s!"ready with Lean {Lean.versionString}"
"""

_SOURCE = (
    IMPORTS
    + """
open Structax.CheckedSolve
open scoped Classical

noncomputable def program : Term (k := ARITY) .matrix :=
  let b := Term.rhs (k := ARITY)
ENTRY_BODY

noncomputable def entry : Entry ARITY := ⟨FACTORS, program.eval⟩

def status (valid : Fin ARITY → Bool) (residual finite : Bool) : ℕ :=
STATUS_BODY

theorem checked : Solves entry status := by
  have accepts (a : Fin ARITY → Bool) (b c : Bool) :
      status a b c = 0 ↔ (∀ i, a i = true) ∧ b ∧ c := by
    simp [status, Fin.forall_fin_succ]
    grind
  have solves (d : Fin ARITY → ℝ) (b : ℝ) (hd : ∀ s, d s ≠ 0) :
      coefficient entry.factors d * entry.value d b = b := by
    dsimp only [entry, coefficient, List.map, List.prod_cons, List.prod_nil, mul_one]
    conv => lhs; rhs; arg 1; dsimp only [program, HAdd.hAdd, HSub.hSub, HMul.hMul, HDiv.hDiv]
    dsimp only [Term.eval]
    simp only [ite_eq_left (hd _)]
    field_simp [hd]
  intro n m d b residual finite j
  dsimp only
  simp only [accepts, decide_eq_true_eq]
  exact ⟨True.intro, fun h i ↦ solves _ _ (fun s => h.1 s i)⟩

theorem bounded : Bounds entry status := bounds_of_solve checked
"""
)
