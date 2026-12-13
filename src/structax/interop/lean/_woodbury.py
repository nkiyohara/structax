"""Validate the final SSA for a diagonal base plus a factored low-rank update."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ...api import Plan
from ...backends import by_name
from ...errors import Unsupported
from ...ir import Program, Value, run
from ...ir.layout import InputLayout, InputSlot, input_slots
from ...operators import Dense, Diagonal, Inverse, Operator, Product, Sum
from ...queries import Apply
from ...result import Diagnostics, Result
from ._checked import _CONFIRM, _PRIMITIVES, _audit, _CheckedExecution, _result
from ._kernel import Graph, pivoted_solve, require
from ._registers import Registers, dense_expression, real_weight, shape_type
from ._solve_gates import boundary
from ._tensor import _shape

_ALLOWED = _PRIMITIVES | {
    "diagonal",
    "eye",
    "gather",
    "gt",
    "lu",
    "matmul",
    "pivots_to_permutation",
    "solve_triangular",
    "sum",
    "transpose",
    "triu",
}


@dataclass(frozen=True)
class _System:
    diagonal: InputSlot
    rhs: InputSlot
    rank: int
    expression: str


def _system(layout: InputLayout) -> _System:
    """Derive the specification from the query before reading any instructions."""
    q = layout.tree
    if not (
        layout.backend == "numpy"
        and type(q) is Apply
        and q.method is None
        and q.key is None
        and type(q.operator) is Inverse
        and not q.operator.properties
    ):
        raise Unsupported("Expected one plain NumPy solve")
    a = q.operator.operand
    if not (
        type(a) is Sum
        and not a.properties
        and len(a.terms) == 2
        and all(type(w) is int and w == 1 for w in a.weights)
    ):
        raise Unsupported("Expected an unweighted sum with no extra properties")
    base, update = a.terms if type(a.terms[0]) is Diagonal else a.terms[::-1]
    if not (
        type(base) is Diagonal
        and base.orientation == "plain"
        and not base.properties
        and type(update) is Product
        and len(update.factors) == 2
        and not update.properties
    ):
        raise Unsupported("Expected a diagonal plus a product of two dense factors")
    d, b = base.values, q.vector
    left, right = update.factors
    slots = input_slots(layout)

    def ref(x: InputSlot) -> str:
        require(
            type(x) is InputSlot and 0 <= x.index < len(slots) and slots[x.index] == x,
            "the original input slots",
        )
        return f"(reg inputs {x.index})"

    def factor(x: Operator) -> str:
        if type(x) is not Dense or x.properties:
            raise Unsupported("Expected a plain dense update factor")
        # Both admitted fields are real. Adjoint and transpose coincide.
        term = f"(.input {ref(x.matrix)})"
        return dense_expression(x, term, real=True)

    expression = f"⟨{ref(d)}, {factor(left)}, {factor(right)}, {ref(b)}⟩"
    r = int(left.shape[1])
    require(
        b.dtype in (np.dtype("float32"), np.dtype("float64"))
        and len(b.shape) == 2
        and min(b.shape) > 0
        and d.shape == b.shape[:1]
        and r > 0
        and left.shape == (b.shape[0], r)
        and right.shape == (r, b.shape[0]),
        "a real, nonempty matrix RHS and matching update factors",
    )
    return _System(d, b, r, expression)


class _Arithmetic:
    """Emit both regions in dependency order, sharing every reused register."""

    def __init__(
        self, graph: Graph, inputs: tuple[Value, ...], diagonal: Value, divisor: Value, rank: int
    ):
        self.graph = graph
        self.dtype = diagonal.dtype
        eyes = [i for i in graph.body if i.op == "eye"]
        require(len(eyes) == 1, "one identity for the small system")
        (identity,) = eyes
        (eye,) = identity.outputs
        require(_shape(eye) == (rank, rank) and eye.dtype == self.dtype, "a rank-sized identity")
        graph.read(eye, "eye", 0, n=eye.shape[0], dtype=self.dtype)
        self.diagonal = self._column(diagonal)
        self.divisor = self._column(divisor)
        self.registers = Registers((eye, self.divisor, self.diagonal, *inputs), "start")

    def _column(self, x: Value) -> Value:
        columns = [i.outputs[0] for i in self.graph.body if i.op == "getitem" and i.inputs == (x,)]
        require(len(columns) == 1, "one shared row broadcast")
        (v,) = columns
        self.graph.read(v, "getitem", 1, index=(("slice", None, None, None), None))
        require(
            _shape(v) == (*_shape(x), 1) and v.dtype == self.dtype, "a row-preserving broadcast"
        )
        return v

    def _literal(self, v: Value) -> str:
        return real_weight(self.graph.literal(v, self.dtype), self.dtype)

    def read(self, v: Value) -> None:
        regs = self.registers
        require(
            v is not self.diagonal and v is not self.divisor, "diagonal slots used only for scaling"
        )
        if v in regs.positions:
            return
        ins = self.graph.defs.get(v)
        if ins is None or ins.outputs != (v,) or v.dtype != self.dtype:
            raise Unsupported("Expected a typed matrix instruction in the arithmetic region")
        if ins.op == "guard":
            x = self.graph.unguard(v)
            self.read(x)
            regs.alias(v, x)
        elif ins.op == "div" or (ins.op == "mul" and ins.inputs[0].shape):
            a, b = self.graph.read(v, ins.op, 2)
            column, x = (b, a) if ins.op == "div" else (a, b)
            require(
                column is (self.divisor if ins.op == "div" else self.diagonal),
                "the protected divisor or original coefficient",
            )
            self.read(x)
            regs.bind(v, f".mul {regs.ref(column)} {regs.ref(x)}")
        else:
            for x in ins.inputs:
                if x.shape:
                    self.read(x)
            regs.arithmetic(ins, self._literal)
        self.graph.used.add(v)

    def check_action_input(self, v: Value, answer: Value) -> None:
        """Every residual term must act on the returned SSA value.

        A duplicate computation can have the same exact normal form and round
        differently. Stop at the original register before expanding expressions.
        """
        if v is answer:
            return
        ins = self.graph.defs.get(v)
        if ins is None or ins.op not in ("add", "mul", "matmul"):
            raise Unsupported("Residual must act on the returned solve register")
        left, right = ins.inputs
        if ins.op == "add":
            self.check_action_input(left, answer)
        self.check_action_input(right, answer)


def _source(layout: InputLayout, program: Program) -> str:
    spec = _system(layout)
    n, m = spec.rhs.shape
    r = spec.rank
    dtype = spec.rhs.dtype
    slots = input_slots(layout)
    require(program.results and len(slots) == len(program.inputs), "complete input binding")
    for i, (slot, v) in enumerate(zip(slots, program.inputs, strict=True)):
        require(
            slot.index == i
            and slot.dtype == v.dtype == dtype
            and slot.shape == _shape(v)
            and not (slot.repeats or v.repeats or v.guards or v.per_column or v.source is not None),
            "unmodified inputs of one real dtype",
        )
    graph = Graph(program)
    require(
        all(
            not v.repeats and (v.source is None or ins.op == "guard")
            for v, ins in graph.defs.items()
        ),
        "a straight-line program",
    )
    lu = pivoted_solve(graph, r, m, dtype)
    d, b = program.inputs[spec.diagonal.index], program.inputs[spec.rhs.index]
    output = boundary(graph, program, layout, lu, d, b)
    arithmetic = _Arithmetic(graph, program.inputs, d, output.divisor, r)
    arithmetic.read(lu.core)
    arithmetic.read(lu.projected)
    pre = arithmetic.registers
    post = arithmetic.registers = pre.resume(lu.solution, "solved")
    arithmetic.read(output.answer)
    arithmetic.read(output.reapplied)
    arithmetic.check_action_input(output.reapplied, output.answer)
    require(graph.used == graph.defs.keys(), "every instruction accounted for")
    shapes = ", ".join(shape_type(x.shape) for x in slots)
    return f"""import Structax.IR.Woodbury
import Lean

run_cmd IO.println s!"ready with Lean {{Lean.versionString}}"

open Structax.IR
open Structax.IR.Woodbury

def inputs : List Shape := [{shapes}]
def query : Query inputs {n} {r} {m} := {spec.expression}
def start := Start inputs {n} {r}
def prepared : List Shape := {pre.shapes()}
def prepare : Program start prepared :=
{pre.body()}

def solved := rect {r} {m} :: prepared
def finished : List Shape := {post.shapes()}
def finish : Program solved finished :=
{post.body()}

def signals (t : Tests) : ℕ × ℕ × ℕ :=
{output.gates}

def gates : Gates :=
  ⟨fun t => (signals t).1, fun t => (signals t).2.1, fun t => (signals t).2.2⟩

def program : Plan inputs prepared finished {n} {r} {m} :=
  ⟨prepare, {pre.ref(lu.core, "prepared")}, {pre.ref(lu.projected, "prepared")}, finish,
   {post.ref(output.answer, "finished")}, {post.ref(output.reapplied, "finished")}, gates⟩

theorem checked {{K : Type}} [RCLike K] (ρ : Env (Val K) inputs)
    (w : PivotedSolve {r} {m} K) (t : Tests) (j : Fin {m})
    (h : t.code = 0 → Premises query program ρ w j) :
    Woodbury.Agrees query program ρ w t j :=
  Woodbury.sound query program (by decide +kernel) ρ w t j h
"""


class CheckedWoodburySolve(_CheckedExecution):
    """Check the two SSA regions around a pivoted low-rank solve before execution.

    Accept one NumPy solve of (diag(d) + U W) X = B with a matrix RHS and
    real float32 or float64 storage. `Structax.IR.Woodbury.sound` composes
    `Structax.IR.PivotedSolve.solve` with the actual base solves, correction
    and residual action. Exact LU and triangular equations on a passing
    column are premises. No floating-point accuracy bound is inferred.
    """

    __slots__ = ()
    _primitives = _ALLOWED

    def __init__(self, plan: Plan, *, lean_root: str | Path, timeout: float = 120):
        deadline = self._freeze(plan._layout, plan._program, timeout)
        source = _source(self._layout, self._program)
        required = """
example {K : Type} [RCLike K] (ρ : Env (Val K) inputs) (w : PivotedSolve _ _ K)
    (t : Tests) (j : Fin _) (h : t.code = 0 → Premises query program ρ w j) :
    Woodbury.Agrees query program ρ w t j := checked ρ w t j h
"""
        self._certify(source + required + _audit("checked") + _CONFIRM, lean_root, deadline)

    def results(self, query: Apply, /) -> Result[np.ndarray]:
        """Execute the frozen program once and retain its per-column diagnostics."""
        record = run(self._program, self._inputs(query), by_name("numpy"))[0]
        return _result(record.value, record.status, Diagnostics(**dict(record.diagnostics)))
