"""Validate the final SSA for a diagonal base plus a factored low-rank update."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ...api import Plan
from ...backends import by_name
from ...errors import Unsupported
from ...ir import Program, Value, run
from ...ir.layout import InputLayout, InputSlot, input_slots, layout_key
from ...operators import Dense, Diagonal, Inverse, Operator, Product, Sum
from ...properties import positive_definite
from ...queries import Apply, LogDet
from ...result import Diagnostics, Result
from ._checked import _PRIMITIVES, _CheckedExecution, _ir_contract, _result
from ._kernel import Graph, cholesky_solve, pivoted_solve, require
from ._logdet import outputs
from ._registers import Registers, dense_expression, ir_header, real_weight, unchanged_inputs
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
    solve: int
    method: str | None


def _system(layout: InputLayout, *, joint: bool) -> _System:
    """Derive the specification from the query before reading any instructions."""
    tree = layout.tree
    solve = 0
    if joint:
        if type(tree) is not tuple or len(tree) != 2:
            raise Unsupported("Expected a pair of solve and logdet queries")
        solve = 1 if type(tree[0]) is LogDet else 0
    q = tree[solve] if joint else tree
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
    if joint:
        det = tree[1 - solve]
        require(
            type(det) is LogDet
            and det.key is None
            and det.method is None
            and layout_key(det.operator) == layout_key(a),
            "a logdet of exactly the same coefficient and input slots",
        )
    if not (
        type(a) is Sum and len(a.terms) == 2 and all(type(w) is int and w == 1 for w in a.weights)
    ):
        raise Unsupported("Expected an unweighted sum")
    base, update = a.terms if type(a.terms[0]) is Diagonal else a.terms[::-1]
    if not (
        type(base) is Diagonal
        and base.orientation == "plain"
        and type(update) is Product
        and len(update.factors) == 2
        and not update.properties
    ):
        raise Unsupported("Expected a diagonal plus a product of two dense factors")
    method = None
    if joint and base.properties == {positive_definite} and not a.properties:
        method = "chol"
    elif joint and a.properties == {positive_definite} and not base.properties:
        method = "lu"
    elif joint or a.properties or base.properties:
        raise Unsupported("Expected only the positive base or full-matrix promise for logdet")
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
    return _System(d, b, r, expression, solve, method)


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


def _source(layout: InputLayout, program: Program, *, joint: bool = False) -> str:
    spec = _system(layout, joint=joint)
    n, m = spec.rhs.shape
    r = spec.rank
    dtype = spec.rhs.dtype
    slots = input_slots(layout)
    require(
        len(program.results) >= (2 if joint else 1) and len(slots) == len(program.inputs),
        "complete input binding",
    )
    require(unchanged_inputs(slots, program.inputs, dtype), "unmodified inputs of one real dtype")
    graph = Graph(program)
    require(
        all(
            not v.repeats and (v.source is None or ins.op == "guard")
            for v, ins in graph.defs.items()
        ),
        "a straight-line program",
    )
    kernel = cholesky_solve if spec.method == "chol" else pivoted_solve
    factors = kernel(graph, r, m, dtype)
    d, b = program.inputs[spec.diagonal.index], program.inputs[spec.rhs.index]
    local = InputLayout(layout.tree[spec.solve], layout.backend) if joint else layout
    output = boundary(
        graph, program, local, factors, d, b, program.results[spec.solve], joint=joint
    )
    gates = output.gates
    if joint:
        gates = outputs(graph, program.results[1 - spec.solve], factors, d, gates)
    arithmetic = _Arithmetic(graph, program.inputs, output.diagonal, output.divisor, r)
    arithmetic.read(factors.core)
    arithmetic.read(factors.projected)
    pre = arithmetic.registers
    post = arithmetic.registers = pre.resume(factors.solution, "solved")
    arithmetic.read(output.answer)
    arithmetic.read(output.reapplied)
    arithmetic.check_action_input(output.reapplied, output.answer)
    require(graph.used == graph.defs.keys(), "every instruction accounted for")
    module = "IR.Joint" if joint else "IR.Woodbury"
    regions = f"""{ir_header(slots, module, "IR.Woodbury")}
def query : Query inputs {n} {r} {m} := {spec.expression}
def start := Start inputs {n} {r}
{pre.region("prepare", "prepared")}

def solved := rect {r} {m} :: prepared
{post.region("finish", "finished")}

"""
    core = pre.ref(factors.core, "prepared")
    projection = pre.ref(factors.projected, "prepared")
    registers = f"""prepare, {core}, {projection}, finish,
   {post.ref(output.answer, "finished")}, {post.ref(output.reapplied, "finished")}"""
    if joint:
        return (
            regions
            + f"""open Structax.IR.Woodbury.Joint

def method : Method := .{spec.method}
def program : Selected inputs prepared finished {n} {r} {m} :=
  ⟨{registers},
   {gates}⟩

theorem checked (ρ : Env (Val ℝ) inputs) (w : PivotedSolve {r} {m} ℝ)
    (t : Observations {m})
    (hs : ∀ j, code (.finiteSolve :: method.solveSites) (t.column j) = 0 →
      Premises query program ρ w j)
    (hd : code (.finiteLog :: method.logSites) t.scalar = 0 → FactorSpec method query program ρ w) :
    Joint.Agrees method query program ρ w t :=
  Joint.sound method query program (by decide +kernel) ρ w t hs hd
"""
        )
    return (
        regions
        + f"""def signals (t : Tests) : ℕ × ℕ × ℕ :=
{gates}

def gates : Gates :=
  ⟨fun t => (signals t).1, fun t => (signals t).2.1, fun t => (signals t).2.2⟩

def program : Plan inputs prepared finished {n} {r} {m} :=
  ⟨{registers}, gates⟩

theorem checked {{K : Type}} [RCLike K] (ρ : Env (Val K) inputs)
    (w : PivotedSolve {r} {m} K) (t : Tests) (j : Fin {m})
    (h : t.code = 0 → Premises query program ρ w j) :
    Woodbury.Agrees query program ρ w t j :=
  Woodbury.sound query program (by decide +kernel) ρ w t j h
"""
    )


class CheckedWoodburySolve(_CheckedExecution):
    """Check the two SSA regions around a pivoted low-rank solve before execution.

    Accept one NumPy solve of (diag(d) + U W) X = B with a matrix RHS and
    real float32 or float64 storage. `Structax.IR.Woodbury.sound` composes
    `Structax.IR.PivotedSolve.solve` with the actual base solves, correction
    and residual action. Exact LU and triangular equations on a passing
    column are premises. No floating-point accuracy bound is inferred.

    Experimental in v0.4.0: the scope, signature and evidence format may change.
    The check is exact agreement of the frozen forward program with the query.
    """

    __slots__ = ()
    _primitives = _ALLOWED

    def _scope(self, root: int) -> tuple[str, str]:
        return (
            "nonzero diagonal, exact LU and triangular solves on success",
            "NumPy kernels, residual and status checks",
        )

    def __init__(
        self,
        plan: Plan,
        *,
        lean_root: str | Path,
        timeout: float = 120,
        evidence: str | Path | None = None,
    ):
        deadline = self._freeze(plan._layout, plan._program, timeout)
        source = _source(self._layout, self._program)
        required = """
example {K : Type} [RCLike K] (ρ : Env (Val K) inputs) (w : PivotedSolve _ _ K)
    (t : Tests) (j : Fin _) (h : t.code = 0 → Premises query program ρ w j) :
    Woodbury.Agrees query program ρ w t j := checked ρ w t j h
"""
        self._certify(_ir_contract(source, required), lean_root, deadline, evidence)

    def results(self, query: Apply, /) -> Result[np.ndarray]:
        """Execute the frozen program once and retain its per-column diagnostics."""
        record = run(self._program, self._inputs(query), by_name("numpy"))[0]
        return _result(record.value, record.status, Diagnostics(**dict(record.diagnostics)))


class CheckedWoodburyPair(_CheckedExecution):
    """Check a NumPy solve and logdet of the same real low-rank update together.

    The tuple may use either order. A positive diagonal base plus U Uᵀ uses
    Cholesky. A positive-definite promise on the whole sum uses pivoted LU.
    The checked scalar and matrix expressions share one factorization.
    The claims concern exact arithmetic under local kernel equations, with
    no rounding bound or certification of a caller's positivity promise.

    Experimental in v0.4.0: the scope, signature and evidence format may change.
    The check is exact agreement of the frozen forward program with the query.
    """

    __slots__ = ()
    _primitives = _ALLOWED | {
        "astype",
        "cholesky",
        "ge",
        "imag",
        "log",
        "logical_not",
        "logical_or",
        "lt",
        "permutation_sign",
        "prod",
        "tril",
        "verify",
    }

    def _scope(self, root: int) -> tuple[str, str]:
        system = _system(self._layout, joint=True)
        promise = (
            "positive definite base" if system.method == "chol" else "positive definite full matrix"
        )
        assumptions = f"{promise}, nonzero diagonal and exact factorization on success"
        if root == system.solve:
            assumptions += ", exact triangular solves"
        return assumptions, "NumPy kernels, residual and status checks"

    def __init__(
        self,
        plan: Plan,
        *,
        lean_root: str | Path,
        timeout: float = 120,
        evidence: str | Path | None = None,
    ):
        deadline = self._freeze(plan._layout, plan._program, timeout)
        source = _source(self._layout, self._program, joint=True)
        required = """
example (ρ : Env (Val ℝ) inputs) (w : PivotedSolve _ _ ℝ) (t : Observations _)
    (hs : ∀ j, code (.finiteSolve :: method.solveSites) (t.column j) = 0 →
      Premises query program ρ w j)
    (hd : code (.finiteLog :: method.logSites) t.scalar = 0 → FactorSpec method query program ρ w) :
    Joint.Agrees method query program ρ w t := checked ρ w t hs hd
"""
        self._certify(_ir_contract(source, required), lean_root, deadline, evidence)

    def results(
        self, queries: tuple[Apply, LogDet] | tuple[LogDet, Apply], /
    ) -> tuple[Result, Result]:
        """Run the checked SSA once. Return results and diagnostics in query order."""
        records = run(self._program, self._inputs(queries), by_name("numpy"))
        a, b = records[:2]
        return (
            _result(a.value, a.status, Diagnostics(**dict(a.diagnostics))),
            _result(b.value, b.status, Diagnostics(**dict(b.diagnostics))),
        )
