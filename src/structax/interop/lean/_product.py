"""Translate real diagonal products and bind their exact SSA observation sites."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from ...errors import Unsupported
from ...ir import Program, Value
from ...ir.layout import InputLayout, InputSlot
from ...kernels.cost import Poly
from ...operators import Diagonal, Inverse, Product
from ...queries import DiagonalEntries
from ._diagonal import IMPORTS, _definition, _fin, _require, _status, _unmask
from ._kernel import _exact, _static
from ._ssa import _finite_nonzero, _ssa_reader
from ._templates import let_body
from ._tensor import _shape


@dataclass(frozen=True, slots=True)
class ProductInputs:
    factors: tuple[int, ...]
    inverse: tuple[bool, ...]

    def query(self, slots: tuple[int, ...]) -> str:
        factors = (
            f"⟨{_fin(slots[i])}, {str(inv).lower()}⟩"
            for i, inv in zip(self.factors, self.inverse, strict=True)
        )
        return "[" + ", ".join(factors) + "]"


def product_slots(layout: InputLayout) -> ProductInputs:
    """Read factor multiplicity and inverse flags independently of the implementation."""
    q = layout.tree
    if not (
        layout.backend == "numpy"
        and type(q) is DiagonalEntries
        and q.offset == 0
        and q.method is None
        and q.key is None
        and type(q.operator) is Product
        and not q.operator.properties
        and len(q.operator.factors) >= 2
    ):
        raise Unsupported("Expected the main diagonal of a NumPy diagonal product")
    factors = []
    inverse = []
    slots: dict[int, InputSlot] = {}
    for factor in q.operator.factors:
        d = factor.operand if type(factor) is Inverse else factor
        if not (
            type(d) is Diagonal
            and not factor.properties
            and not d.properties
            and d.orientation == "plain"
            and type(d.values) is InputSlot
        ):
            raise Unsupported("Expected plain diagonal factors or their inverses")
        slot = d.values
        _require(slots.setdefault(slot.index, slot) == slot, "consistent input slots")
        factors.append(slot.index)
        inverse.append(type(factor) is Inverse)
    _require(
        set(slots) == set(range(len(slots)))
        and len(slots[0].shape) == 1
        and slots[0].shape[0] > 0
        and slots[0].dtype in (np.dtype("float32"), np.dtype("float64"))
        and all(
            not s.repeats and s.dtype == slots[0].dtype and s.shape == slots[0].shape
            for s in slots.values()
        ),
        "matching nonempty float32 or float64 diagonal vectors",
    )
    return ProductInputs(tuple(factors), tuple(inverse))


@dataclass(frozen=True, slots=True)
class Step:
    """Global input slot or arithmetic instruction, with ordered operand edges."""

    index: int
    operation: Literal["input", "reciprocal", "mul"]
    operands: tuple["Step", ...] = ()

    def term(self) -> str:
        """Fully expanded execution contract, independent of the generated let bindings."""
        if self.operation == "input":
            return f"(.input {_fin(self.index)})"
        if self.operation == "reciprocal":
            return f"(.reciprocal {_fin(self.index)} {_fin(self.operands[0].index)})"
        a, b = self.operands
        return f"(.mul {_fin(self.index)} {a.term()} {b.term()})"


def _full_slice(index, length: int) -> bool:
    """One identity slice. Bounds are exact integers or a size polynomial of that value."""
    if type(index) is not tuple or len(index) != 1:
        return False
    (item,) = index
    if type(item) is not tuple or len(item) != 4:
        return False
    kind, start, stop, stride = item
    return (
        _exact(kind, "slice")
        and (start is None or _exact(start, 0))
        and (stride is None or _exact(stride, 1))
        and (
            stop is None
            or _exact(stop, length)
            or (type(stop) is Poly and _exact(stop.value, length))
        )
    )


def product_source(
    query: str,
    program: Program,
    full: Program,
) -> tuple[str, Step]:
    """Lower live dataflow only. All identifiers refer to the original shared program."""
    (record,) = program.results
    d = program.inputs[0]
    shape = _shape(d)
    _require(
        type(record.value) is Value
        and _shape(record.value) == shape
        and record.value.dtype == d.dtype
        and not record.status.shape
        and not record.diagnostics
        and all(not v.guards for v in program.inputs),
        "one diagonal vector and its scalar status",
    )
    k = len(full.inputs)
    arity = f"{k} {len(full.body)}"
    slots = {v: i for i, v in enumerate(full.inputs)}
    ids = {ins.outputs[0]: i for i, ins in enumerate(full.body) if len(ins.outputs) == 1}
    inputs = {v: Step(slots[v], "input") for v in program.inputs}
    reciprocals: set[Value] = set()
    lines: list[str] = []

    def name(step: Step) -> str:
        return f"(.input {_fin(step.index)})" if step.operation == "input" else f"v{step.index}"

    def lower(ins, out, read, defs):
        _require(
            out in ids and out.dtype == d.dtype and _shape(out) == shape,
            "uniform vector arithmetic",
        )
        index = ids[out]
        if ins.op == "getitem":
            (source,) = ins.inputs
            selection = dict(ins.static).get("index")
            _require(
                _static(ins, {"index": selection}) and _full_slice(selection, shape[0]),
                "an identity slice of the diagonal",
            )
            return read(source)
        if ins.op == "div":
            unit, divisor = ins.inputs
            _require(
                _static(ins, {})
                and divisor in inputs
                and unit.dtype == d.dtype
                and _static(_definition(defs, unit, "constant"), {"dtype": d.dtype, "value": 1}),
                "a reciprocal of the original input",
            )
            reciprocals.add(divisor)
            step = Step(index, "reciprocal", (inputs[divisor],))
            expr = f".reciprocal {_fin(index)} {_fin(slots[divisor])}"
        elif ins.op == "mul":
            _require(_static(ins, {}), "a multiplication without static arguments")
            left, right = map(read, ins.inputs)
            step = Step(index, "mul", (left, right))
            expr = f".mul {_fin(index)} {name(left)} {name(right)}"
        else:
            raise Unsupported(f"No checked diagonal product semantics for {ins.op}")
        lines.append(f"  let {name(step)} : Term {arity} := {expr}")
        return step

    read, defs = _ssa_reader(program.body, {v: lambda v=v: inputs[v] for v in inputs}, lower)
    guarded = _unmask(record, defs)
    result: Step = read(guarded)
    _require(result.operation == "mul", "an observed multiplication")
    masks = {}
    for value, ins in defs.items():
        if ins.op == "logical_and":
            divisor = _finite_nonzero(value, defs)
            if divisor in reciprocals:
                masks[value] = slots[divisor]
    status = _status(program, record, defs, guarded, masks)
    source = (
        _SOURCE.replace("ARITY", arity)
        .replace("SLOTS", str(k))
        .replace("QUERY", query)
        .replace("PROGRAM", let_body(lines, name(result)))
        .replace("VALID", "valid" if masks else "_")
        .replace("STATUS", status)
    )
    return source, result


_SOURCE = (
    IMPORTS
    + """
open Structax.CheckedProduct

def query : List (Factor SLOTS) := QUERY

def program : Term ARITY :=
PROGRAM

def status (VALID : Fin SLOTS → Bool) (finite : Bool) : ℕ :=
STATUS

theorem checked : Implements query program status := by
  constructor
  · rfl
  · intro valid finite
    simp [query]
    unfold status
    grind

theorem bounded : Bounds query program status := bounds_of_product checked

theorem tight :
    Structax.TightDiagonalBounds.ProductBounds query program.read program.budget status :=
  by with_reducible exact Structax.TightDiagonalBounds.of_product checked
"""
)
