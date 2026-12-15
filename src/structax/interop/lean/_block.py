"""Validate the final SSA of a 2 × 2 block solve through two shared LU factorizations."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ... import checks
from ... import kernels as k
from ...api import Plan
from ...backends import by_name
from ...errors import Unsupported
from ...ir import Builder, Instruction, Output, Program, Value, run
from ...ir.layout import InputLayout, InputSlot, input_slots
from ...kernels import Poly
from ...operators import Block, Dense, Inverse
from ...queries import Apply
from ...result import Diagnostics, Result
from ._checked import _PRIMITIVES, _CheckedExecution, _ir_contract, _result
from ._kernel import Graph, _static, require
from ._registers import Registers, ir_header, real_weight, shape_type, unchanged_inputs
from ._solve_gates import _metrics, result_gates
from ._tensor import _shape

_ALLOWED = _PRIMITIVES | {
    "concatenate",
    "diagonal",
    "eye",
    "gather",
    "ge",
    "gt",
    "lt",
    "lu",
    "matmul",
    "pivots_to_permutation",
    "solve_triangular",
    "sum",
    "triu",
}

# The order of the final guard. Lean names each site and compares the edges.
_SITES = ("pivotFactors", "pivotPivots", "schurFactors", "schurPivots", "residual", "finiteSolve")


@dataclass(frozen=True)
class _System:
    """The original 2 × 2 block system, read from the query before any instruction."""

    blocks: tuple[InputSlot, InputSlot, InputSlot, InputSlot]
    rhs: InputSlot
    p: int
    q: int
    m: int

    @property
    def expression(self) -> str:
        a, b, c, d = (f"(.input (reg inputs {x.index}))" for x in self.blocks)
        return f"⟨{a}, {b}, {c}, {d}, (reg inputs {self.rhs.index})⟩"


def _system(layout: InputLayout) -> _System:
    """Accept only four plain stored blocks and a real matrix RHS."""
    tree = layout.tree
    if not (
        layout.backend == "numpy"
        and type(tree) is Apply
        and tree.method is None
        and tree.key is None
        and type(tree.operator) is Inverse
        and not tree.operator.properties
    ):
        raise Unsupported("Expected one plain NumPy solve")
    a = tree.operator.operand
    if not (
        type(a) is Block
        and not a.properties
        and len(a.rows) == 2
        and all(len(row) == 2 for row in a.rows)
    ):
        raise Unsupported("Expected a 2 × 2 block coefficient")
    parts: list[Dense] = []
    for x in (x for row in a.rows for x in row):
        if type(x) is not Dense or x.properties or x.orientation != "plain":
            raise Unsupported("Expected four plain dense blocks")
        parts.append(x)
    slots = input_slots(layout)

    def ref(x: InputSlot) -> InputSlot:
        require(
            type(x) is InputSlot and 0 <= x.index < len(slots) and slots[x.index] == x,
            "the original input slots",
        )
        return x

    a0, b0, c0, d0 = (ref(x.matrix) for x in parts)
    rhs = ref(tree.vector)
    p, q = int(a0.shape[0]), int(d0.shape[0])
    m = int(rhs.shape[1]) if len(rhs.shape) == 2 else 0
    require(
        rhs.dtype in (np.dtype("float32"), np.dtype("float64"))
        and len(rhs.shape) == 2
        and m > 0
        and p > 0
        and q > 0
        and rhs.shape[0] == p + q
        and (a0.shape, b0.shape, c0.shape, d0.shape) == ((p, p), (p, q), (q, p), (q, q))
        and all(x.dtype == rhs.dtype for x in (a0, b0, c0, d0)),
        "a real, nonempty matrix RHS and conforming square diagonal blocks",
    )
    return _System((a0, b0, c0, d0), rhs, p, q, m)


@dataclass(frozen=True)
class _Factor:
    """One LU witness. Every substitution through it reads the same guarded copy and row map."""

    core: Value
    packed: Value
    pivots: Value
    rows: Value
    guarded: Value


@dataclass(frozen=True)
class _Use:
    """One substitution: the projected RHS register, its raw solution and the guarded result."""

    factor: _Factor
    rhs: Value
    raw: Value
    solution: Value


def _size(x: object) -> int:
    """An executable static size: an integer or a symbolic size with an integer value."""
    if type(x) is int:
        return x
    if type(x) is Poly and type(x.value) is int:
        return x.value
    raise Unsupported("Expected an integer static size in the checked solve")


class _Lowering:
    """Bind kernel results to start slots and every matrix instruction to one register."""

    def __init__(self, graph: Graph, program: Program, dtype: np.dtype):
        self.graph = graph
        self.dtype = dtype
        self.readers: Counter[Value] = Counter(x for ins in program.body for x in ins.inputs)
        for record in program.results:
            self.readers.update(record.leaves())
        self.pieces: dict[Value, tuple[Value, ...]] = {}
        self.registers: Registers | None = None

    def only(self, op: str, **attrs) -> list[Instruction]:
        return [i for i in self.graph.body if i.op == op and _static(i, attrs)]

    def factor(self, lu: Instruction) -> _Factor:
        """Each LU has one row map and one guarded copy, read by nothing else."""
        graph = self.graph
        (core,) = lu.inputs
        packed, pivots = lu.outputs
        maps = [i.outputs[0] for i in self.only("pivots_to_permutation") if i.inputs == (pivots,)]
        guards = [i.outputs[0] for i in graph.body if i.op == "guard" and i.inputs[0] is packed]
        require(len(maps) == 1 and len(guards) == 1, "one row map and one guarded copy per LU")
        (rows,), (guarded,) = maps, guards
        r = _shape(core)[0]
        require(
            graph.read(rows, "pivots_to_permutation", 1) == (pivots,)
            and graph.unguard(guarded) is packed
            and self.readers[packed] == 2
            and self.readers[pivots] == 1
            and all(v.dtype == self.dtype and _shape(v) == (r, r) for v in (core, packed, guarded))
            and all(v.dtype == np.dtype("int32") and _shape(v) == (r,) for v in (pivots, rows)),
            "a square LU whose packed factors are only tested and guarded",
        )
        graph.used.update(lu.outputs)
        return _Factor(core, packed, pivots, rows, guarded)

    def use(self, forward: Instruction, factors: tuple[_Factor, ...]) -> _Use:
        """L Y = P B and U X = Y read one factor and its own row map."""
        graph = self.graph
        guarded, permuted = forward.inputs
        (y,) = forward.outputs
        owners = [f for f in factors if f.guarded is guarded]
        require(len(owners) == 1, "a substitution through a guarded LU factor")
        (factor,) = owners
        rhs, rows = graph.read(permuted, "gather", 2)
        backs = [
            i
            for i in self.only("solve_triangular", lower=False, orientation="plain", unit=False)
            if i.inputs == (guarded, y)
        ]
        require(len(backs) == 1, "one back substitution for each forward substitution")
        (raw,) = backs[0].outputs
        solution = graph.guarded_result(raw)
        require(
            rows is factor.rows
            and self.readers[permuted] == self.readers[y] == self.readers[raw] == 1
            and _shape(rhs) == _shape(permuted) == _shape(y) == _shape(raw)
            and _shape(rhs)[0] == _shape(factor.core)[0]
            and all(v.dtype == self.dtype for v in (rhs, y, raw)),
            "the same LU row map on the RHS and a guarded solution read by nothing else",
        )
        graph.used.update((y, raw, permuted))
        return _Use(factor, rhs, raw, solution)

    def concat(self, v: Value) -> tuple[Value, ...]:
        """Two row blocks, recovered only through exact slices."""
        if v not in self.pieces:
            parts = self.graph.read(v, "concatenate", 2, axis=0)
            require(
                len({_shape(x)[1:] for x in (v, *parts)}) == 1
                and sum(_shape(x)[0] for x in parts) == _shape(v)[0]
                and all(x.dtype == v.dtype for x in parts),
                "a row concatenation of two blocks",
            )
            self.pieces[v] = parts
        return self.pieces[v]

    def piece(self, v: Value) -> Value | None:
        """Return the concatenated block that a slice reads back, if any."""
        ins = self.graph.defs.get(v)
        if ins is None or ins.op != "getitem" or len(ins.inputs) != 1:
            return None
        (whole,) = ins.inputs
        source = self.graph.defs.get(whole)
        if source is None or source.op != "concatenate":
            return None
        top, bottom = self.concat(whole)
        n = _shape(top)[0]
        start, stop = self.rows_of(v, whole)
        for part, span in ((top, (0, n)), (bottom, (n, n + _shape(bottom)[0]))):
            if (start, stop) == span:
                return part
        raise Unsupported("Expected a slice that recovers one concatenated block")

    def rows_of(self, v: Value, whole: Value) -> tuple[int, int]:
        """A static row slice of a matrix, with all columns."""
        ins = self.graph.defs[v]
        index: tuple[tuple[Any, ...], ...] = dict(ins.static).get("index", ())
        require(
            ins.inputs == (whole,)
            and len(ins.static) == 1
            and type(index) is tuple
            and len(index) == 1
            and type(index[0]) is tuple
            and len(index[0]) == 4
            and index[0][0] == "slice"
            and index[0][3] is None,
            "a static row slice",
        )
        _, start, stop, _ = index[0]
        rows = (_size(start), _size(stop))
        require(
            0 <= rows[0] < rows[1] <= _shape(whole)[0]
            and _shape(v) == (rows[1] - rows[0], *_shape(whole)[1:]),
            "a nonempty row slice",
        )
        self.graph.used.add(v)
        return rows

    def _literal(self, v: Value) -> str:
        return real_weight(self.graph.literal(v, self.dtype), self.dtype)

    def read(self, v: Value) -> None:
        """Bind v in dependency order. Guards and exact slices alias their operand."""
        regs = self.registers
        assert regs is not None
        if v in regs.positions:
            return
        graph = self.graph
        ins = graph.defs.get(v)
        if ins is None or ins.outputs != (v,) or v.dtype != self.dtype:
            raise Unsupported("Expected a typed matrix instruction in the block arithmetic")
        if ins.op == "guard":
            x = graph.unguard(v)
            self.read(x)
            regs.alias(v, x)
        elif (part := self.piece(v)) is not None:
            self.read(part)
            regs.alias(v, part)
        elif ins.op in ("add", "matmul", "mul", "neg"):
            for x in ins.inputs:
                if x.shape:
                    self.read(x)
            regs.arithmetic(ins, self._literal)
        else:
            raise Unsupported(f"No checked block arithmetic for {ins.op}")
        graph.used.add(v)

    def reads_answer(self, v: Value, answer: Value) -> None:
        """Every residual action reads a slice of the returned register, not a recomputed copy."""
        ins = self.graph.defs.get(v)
        if ins is None or ins.op not in ("add", "matmul"):
            raise Unsupported("Residual must act on the returned solve register")
        if ins.op == "add":
            for x in ins.inputs:
                self.reads_answer(x, answer)
            return
        x = ins.inputs[1]
        source = self.graph.defs.get(x)
        require(
            source is not None and source.op == "getitem" and source.inputs == (answer,),
            "a residual that reads the returned register",
        )


def _leaves(graph: Graph, status: Value, names: dict[Value, str]) -> frozenset[str]:
    """The checked sites joined into one scalar status."""
    if status in names:
        return frozenset((names[status],))
    ins = graph.defs.get(status)
    if ins is not None and ins.op == "constant":
        require(graph.literal(status, np.dtype("int32")) == 0, "an OK status")
        return frozenset()
    lhs, rhs = graph.read(status, "maximum", 2)
    require(not status.shape and status.dtype == np.dtype("int32"), "a scalar status join")
    return _leaves(graph, lhs, names) | _leaves(graph, rhs, names)


def _factor_tests(graph: Graph, f: _Factor, factors: Value, pivots: Value) -> None:
    """The finite test reads the packed factors. The pivot test reads the guarded copy."""
    with Builder((f.packed, f.guarded), default_dtype=f.packed.dtype) as trace:
        finite = trace.emit("check", k.all(k.isfinite(f.packed)), otherwise=2)[0]
        diagonal = k.abs(k.diagonal(f.guarded))
        scale = k.max(k.abs(k.triu(f.guarded)), axis=1)
        resolved = trace.emit("check", checks.resolved(diagonal, scale), otherwise=2)[0]
    graph.match(trace, ((finite, factors), (resolved, pivots)))


@dataclass(frozen=True)
class _Roles:
    """Each substitution in the elimination, identified by data flow alone."""

    coupling: _Use
    forward: _Use
    interior: _Use
    repeated: _Use
    back: _Use


def _ancestors(graph: Graph, v: Value) -> set[Value]:
    seen: set[Value] = set()
    pending = [v]
    while pending:
        x = pending.pop()
        if x not in seen:
            seen.add(x)
            ins = graph.defs.get(x)
            if ins is not None:
                pending.extend(ins.inputs)
    return seen


def _roles(graph: Graph, uses: list[_Use], pivot: _Factor, schur: _Factor, answer: Value) -> _Roles:
    """Lean checks the arithmetic of every role. Data flow only names the candidates."""
    interior = [u for u in uses if u.factor is schur]
    require(len(interior) == 1, "one substitution through the Schur complement")
    (inner,) = interior
    others = [u for u in uses if u.factor is pivot]
    require(len(others) + 1 == len(uses), "every other substitution through the pivot block")
    upstream = _ancestors(graph, schur.core)
    rows = _ancestors(graph, inner.rhs)
    result = _ancestors(graph, answer)

    def unique(candidates: list[_Use], role: str) -> _Use:
        require(len(candidates) == 1, f"one {role} substitution")
        return candidates[0]

    back = unique([u for u in others if inner.raw in _ancestors(graph, u.rhs)], "back")
    coupling = unique([u for u in others if u.solution in upstream], "coupling")
    forward = unique([u for u in others if u.solution in rows], "forward")
    rest = [u for u in others if u not in (back, coupling, forward)]
    repeated = unique(rest, "repeated") if rest else forward
    require(
        repeated.solution in result and inner.solution in result and back.solution in result,
        "an answer that reads the final substitutions",
    )
    return _Roles(coupling, forward, inner, repeated, back)


def _source(layout: InputLayout, program: Program) -> str:
    spec = _system(layout)
    p, q, m = spec.p, spec.q, spec.m
    dtype = spec.rhs.dtype
    slots = input_slots(layout)
    require(
        len(program.results) == 6 and len(slots) == len(program.inputs),
        "complete input binding with one solve and five factor records",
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
    lowering = _Lowering(graph, program, dtype)
    lus = lowering.only("lu")
    require(len(lus) == 2, "two LU factorizations")
    factors = tuple(lowering.factor(lu) for lu in lus)
    originals = [f for f in factors if f.core in program.inputs]
    require(len(originals) == 1, "one factored original diagonal block")
    (pivot,) = originals
    (schur,) = (f for f in factors if f is not pivot)
    a, _, _, d = (program.inputs[x.index] for x in spec.blocks)
    lower = pivot.core is d
    require(lower or pivot.core is a, "a pivot on a diagonal block")
    # The remaining block has `rest` rows and the pivot block `n` rows.
    rest, n = (p, q) if lower else (q, p)
    forwards = lowering.only("solve_triangular", lower=True, orientation="plain", unit=True)
    uses = [lowering.use(ins, factors) for ins in forwards]
    require(len(uses) == 5, "five substitutions")
    require(
        len([i for i in graph.body if i.op == "solve_triangular"]) == 2 * len(uses),
        "only paired substitutions",
    )

    record = program.results[0]
    output = result_gates(graph, record, (p + q, m), dtype)
    require(len(output.guarded.guards) == len(_SITES), "all block solve checks")
    sites: dict[str, Value] = dict(zip(_SITES, output.guarded.guards, strict=True))
    names = {v: name for name, v in sites.items()}
    require(len(names) == len(sites), "distinct status observations")
    x = graph.unguard(output.subject)
    b = program.inputs[spec.rhs.index]
    residual = sites["residual"]
    require(residual.per_column and _shape(residual) == (m,), "a per-column residual")
    (holds,) = graph.read(residual, "check", 1, otherwise=2)
    reapplied = _metrics(graph, program, layout, x, b, record, holds)
    _factor_tests(graph, pivot, sites["pivotFactors"], sites["pivotPivots"])
    _factor_tests(graph, schur, sites["schurFactors"], sites["schurPivots"])
    require(
        pivot.guarded.guards == (sites["pivotFactors"],)
        and schur.guarded.guards == (*schur.core.guards, sites["schurFactors"]),
        "each guarded factor carries its own finite test",
    )
    wires = output.wires(graph, sites)

    # Five internal records expose the factors under the checks that produced them.
    pivots = frozenset(("pivotFactors", "pivotPivots"))
    expected = {
        pivot.rows: frozenset(),
        pivot.guarded: frozenset(("pivotFactors",)),
        schur.core: pivots,
        schur.rows: pivots,
        schur.guarded: pivots | {"schurFactors"},
    }
    for kept in program.results[1:]:
        require(
            type(kept) is Output
            and isinstance(kept.value, Value)
            and not kept.diagnostics
            and expected.pop(kept.value, None) == _leaves(graph, kept.status, names),
            "factor records under exactly their own checks",
        )
    require(not expected, "one record of each factor")

    roles = _roles(graph, uses, pivot, schur, x)
    answer = lowering.concat(x)
    blocks = [i.outputs[0] for i in graph.body if i.op == "getitem" and i.inputs == (b,)]
    require(len(blocks) == 2, "two row blocks of the RHS")
    top_rows, bottom_rows = sorted(blocks, key=lambda v: lowering.rows_of(v, b))
    require(
        lowering.rows_of(top_rows, b) == (0, p) and lowering.rows_of(bottom_rows, b) == (p, p + q),
        "the row blocks of the original RHS",
    )
    (rows_other, rows_pivot) = (top_rows, bottom_rows) if lower else (bottom_rows, top_rows)
    other, pivot_rows = answer if lower else answer[::-1]
    re_top, re_bottom = lowering.concat(reapplied)
    re_other, re_pivot = (re_top, re_bottom) if lower else (re_bottom, re_top)
    for v in (re_top, re_bottom):
        lowering.reads_answer(v, x)

    eyes = [i for i in graph.body if i.op == "eye"]
    require(len(eyes) == 1, "one identity of the remaining block")
    (eye,) = eyes[0].outputs
    size = dict(eyes[0].static).get("n")
    graph.read(eye, "eye", 0, dtype=dtype, n=size)
    # The executed size, not only the declared register type, must match Lean's identity.
    require(
        _size(size) == rest and _shape(eye) == (rest, rest) and eye.dtype == dtype,
        "an identity of the remaining block",
    )
    zeros = []
    for ins in graph.body:
        if ins.op == "zeros":
            (z,) = ins.outputs
            executed = dict(ins.static).get("shape")
            graph.read(z, "zeros", 0, dtype=dtype, shape=executed)
            declared = _shape(z)
            require(
                type(executed) is tuple
                and tuple(map(_size, executed)) == declared
                and declared in ((n, m), (rest, m))
                and z.dtype == dtype,
                "conforming zero blocks",
            )
            zeros.append(z)
    slices = (rows_other, rows_pivot)
    kernel = [u.raw for u in uses]
    start = (eye, *zeros, *slices, *kernel)
    graph.used.update(start)
    lowering.registers = Registers((*start, *program.inputs), "start")
    for v in (
        schur.core,
        *(u.rhs for u in uses),
        other,
        pivot_rows,
        re_other,
        re_pivot,
    ):
        lowering.read(v)
    for v in (x, reapplied):
        graph.used.add(v)
    require(graph.used == graph.defs.keys(), "every instruction accounted for")
    regs = lowering.registers
    extra = ", ".join(shape_type(_shape(v)) for v in start)

    def slot(v: Value) -> str:
        return f"(reg start {start.index(v)})"

    def scope(v: Value) -> str:
        return regs.ref(v, "finished")

    def guard(v: Value) -> str:
        require(all(g in names for g in v.guards), "checked guards")
        return "[" + ", ".join("." + names[g] for g in v.guards) + "]"

    def role(u: _Use) -> str:
        return f"⟨{slot(u.raw)}, {scope(u.rhs)}, {guard(u.solution)}⟩"

    def among(shape: tuple[int, int]) -> str:
        return "[" + ", ".join(slot(z) for z in zeros if _shape(z) == shape) + "]"

    orientation = "Lower" if lower else "Upper"
    plan = ",\n   ".join(
        (
            "extra, program, " + slot(eye),
            among((n, m)) + ", " + among((rest, m)),
            slot(rows_other) + ", " + slot(rows_pivot),
            scope(pivot.core) + ", " + scope(schur.core) + ", " + guard(schur.core),
            *(role(u) for u in (roles.coupling, roles.forward, roles.interior)),
            *(role(u) for u in (roles.repeated, roles.back)),
            scope(other) + ", " + scope(pivot_rows),
            scope(re_other) + ", " + scope(re_pivot),
            wires,
        )
    )
    return f"""{ir_header(slots, "IR.Block", "IR.Block")}
def query : Query inputs {p} {q} {m} := {spec.expression}
def extra : List Shape := [{extra}]
def start : List Shape := extra ++ inputs
{regs.region("program", "finished", typed=True)}

def plan : Plan inputs finished {rest} {n} {m} :=
  ⟨{plan}⟩

theorem checked {{K : Type}} [RCLike K] (σ : Env (Val K) start) (f : Witness {rest} {n} K)
    (t : Observations {m}) (j : Fin {m}) (base : {orientation}.Base query plan σ)
    (h : code plan.wires.status (t.column j) = 0 → plan.Premises σ f j) :
    {orientation}.Agrees query plan σ t j :=
  {orientation}.sound query plan (by decide +kernel) σ f t j base h
"""


class CheckedBlockSolve(_CheckedExecution):
    """Check a NumPy solve with a 2 × 2 block coefficient eliminated through a Schur complement.

    The plan factors one diagonal block P and the Schur complement S of the
    other. Five substitutions read these two factorizations. Lean checks the
    frozen arithmetic against the original block equation for each returned
    column with `Structax.IR.Block.Lower.sound` or `Structax.IR.Block.Upper.sound`.
    Exact LU factorizations of P and S, a regular factor of P and the triangular
    equations of every substitution on a passing column are premises. The row
    blocks, zero padding and identity enter as start slots. No floating-point
    accuracy bound is inferred.

    Experimental: the scope, signature and evidence format may change.
    The check is exact agreement of the frozen forward program with the query.
    """

    __slots__ = ()
    _primitives = _ALLOWED

    def _scope(self, root: int) -> tuple[str, str]:
        return (
            "exact LU of the pivot block and Schur complement, exact triangular solves on success",
            "NumPy kernels, row blocks of the RHS, residual and status checks",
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
        orientation = "Lower" if "Lower.sound" in source else "Upper"
        # State the block equation on the returned registers without the generated names.
        required = f"""
example {{K : Type}} [RCLike K] (σ : Env (Val K) (plan.extra ++ inputs)) (f : Witness _ _ K)
    (t : Observations _) (j : Fin _) (base : {orientation}.Base query plan σ)
    (h : code plan.wires.status (t.column j) = 0 → plan.Premises σ f j)
    (ok : code plan.wires.status (t.column j) = 0) :
    query.coefficient (plan.inputs σ) * col ({orientation}.answer plan σ) j =
      col (plan.inputs σ query.rhs) j :=
  ((checked σ f t j base h).2 ok).1
"""
        self._certify(_ir_contract(source, required), lean_root, deadline, evidence)

    def results(self, query: Apply, /) -> Result[np.ndarray]:
        """Execute the frozen program once and retain its per-column diagnostics."""
        record = run(self._program, self._inputs(query), by_name("numpy"))[0]
        return _result(record.value, record.status, Diagnostics(**dict(record.diagnostics)))
