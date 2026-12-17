"""Validate products and definite solves of a two-term Kronecker pencil.

Array casts move entries between one-axis matrix products. Each one becomes a start
slot with the row-major view it applies, and Lean compares that view with the one its
role needs. Data flow only names the candidates here.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from math import prod
from pathlib import Path

import numpy as np

from ... import checks
from ... import kernels as k
from ...backends import by_name
from ...errors import Unsupported
from ...ir import Builder, Instruction, Output, Program, Value, run
from ...ir.layout import InputLayout, InputSlot, bind_inputs, input_slots
from ...kernels.cost import Poly
from ...operators import Dense, Inverse, Kronecker, Sum
from ...properties import hermitian, positive_definite
from ...queries import Apply
from ._actions import _ARITHMETIC, _BOUNDARY, _DTYPES
from ._actions import _Lowering as _ActionLowering
from ._bounds import VerifiedRun
from ._checked import _PRIMITIVES, _CheckedExecution, _ir_contract
from ._kernel import Graph, _exact, _sizes, _static, require
from ._registers import (
    Registers,
    dense_expression,
    ir_header,
    real_weight,
    shape_type,
    unchanged_inputs,
)
from ._solve_gates import (
    _metrics,
    cancellation_test,
    divisor_test,
    read_together,
    result_gates,
    row_test,
    verify_positive,
)
from ._tensor import _shape

_MOVES = frozenset({"reshape", "moveaxis"})
_REAL = (np.dtype("float32"), np.dtype("float64"))
_ROW = (("slice", None, None, None), None)


@dataclass(frozen=True)
class _Term:
    """One weighted Kronecker product, as input expressions."""

    weight: str
    left: str
    right: str

    @property
    def expression(self) -> str:
        return f"⟨{self.weight}, {self.left}, {self.right}⟩"


@dataclass(frozen=True)
class _Pencil:
    """The original coefficient and operand, read before any instruction."""

    terms: tuple[_Term, _Term]
    factors: tuple[tuple[InputSlot, InputSlot], tuple[InputSlot, InputSlot]]
    stored: tuple[tuple[Dense, Dense], tuple[Dense, Dense]]
    operand: InputSlot
    rows: tuple[int, int]
    columns: tuple[int, int]

    @property
    def expression(self) -> str:
        first, second = (t.expression for t in self.terms)
        return f"⟨⟨{first},\n    {second}⟩, (reg inputs {self.operand.index})⟩"

    def statement(self, field: str) -> str:
        """The coefficient and operand through Mathlib alone, over an environment `ρ`.

        Each `let` fixes the size of one matrix, so every product is an ordinary one.
        """
        (m, n), (p, q) = self.rows, self.columns
        width = (self.operand.shape[1:] or (1,))[0]
        matrix = f"Matrix (Fin {{}}) (Fin {{}}) {field}".format
        bound, parts = [], []
        for names, term in zip((("a₁", "b₁"), ("a₂", "b₂")), self.terms, strict=True):
            for name, x, shape in zip(
                names, (term.left, term.right), ((m, p), (n, q)), strict=True
            ):
                bound.append(f"let {name} : {matrix(*shape)} := Expr.eval {x} ρ")
            parts.append(
                f"(({term.weight} : ℚ) : {field}) • Matrix.kroneckerMap (· * ·) {' '.join(names)}"
            )
        index = "(finProdFinEquiv (m := {}) (n := {})).symm".format
        bound += [
            f"let coefficient : {matrix(m * n, p * q)} :=\n"
            f"      ({parts[0]} +\n        {parts[1]}).submatrix\n"
            f"        {index(m, n)} {index(p, q)}",
            f"let operand : {matrix(p * q, width)} := ρ (reg inputs {self.operand.index})",
        ]
        return "\n    ".join(bound)


def _read(layout: InputLayout, a, operand, dtypes) -> _Pencil:
    """Two weighted terms, each with two stored factors that conform on both axes."""
    if type(a) is not Sum or a.properties or len(a.terms) != 2:
        raise Unsupported("Expected a sum of two Kronecker products")
    slots = input_slots(layout)

    def ref(x) -> InputSlot:
        require(
            type(x) is InputSlot and 0 <= x.index < len(slots) and slots[x.index] == x,
            "the original input slots",
        )
        return x

    rhs = ref(operand)
    require(
        rhs.dtype in dtypes and len(rhs.shape) in (1, 2) and min(rhs.shape) > 0,
        "a nonempty vector or matrix operand of a supported dtype",
    )
    terms, factors, stored, shapes = [], [], [], []
    for weight, term in zip(a.weights, a.terms, strict=True):
        if type(term) is not Kronecker or term.properties or len(term.factors) != 2:
            raise Unsupported("Expected two Kronecker products of two factors each")
        parts = []
        for x in term.factors:
            if type(x) is not Dense:
                raise Unsupported("Expected stored dense factors")
            slot = ref(x.matrix)
            require(slot.dtype == rhs.dtype, "factors and an operand of one dtype")
            parts.append((slot, x))
        left, right = (dense_expression(x, f"(.input (reg inputs {s.index}))") for s, x in parts)
        terms.append(_Term(real_weight(weight, rhs.dtype), left, right))
        factors.append((parts[0][0], parts[1][0]))
        stored.append((parts[0][1], parts[1][1]))
        shapes.append(tuple(tuple(map(int, x.shape)) for _, x in parts))
    (first, second) = shapes
    (m, p), (n, q) = first
    require(
        first == second and min(m, n, p, q) > 0 and rhs.shape[0] == p * q,
        "terms with the same axes and a conforming operand",
    )
    return _Pencil(
        (terms[0], terms[1]), (factors[0], factors[1]), (stored[0], stored[1]), rhs, (m, n), (p, q)
    )


def _query(layout: InputLayout) -> _Pencil:
    """An action of the pencil. Its factors may be rectangular and carry no promise."""
    tree = layout.tree
    if not (
        layout.backend == "numpy"
        and type(tree) is Apply
        and tree.method is None
        and tree.key is None
        and type(tree.operator) is Sum
    ):
        raise Unsupported("Expected one plain NumPy product with a Kronecker pencil")
    pencil = _read(layout, tree.operator, tree.vector, _DTYPES)
    if any(x.properties for t in pencil.stored for x in t):
        raise Unsupported("Expected factors without property assumptions")
    return pencil


def _metric(parts: tuple[Dense, Dense]) -> int:
    """The term whose factor carries the definite promise. The first one wins."""
    promises = [frozenset(x.properties) for x in parts]
    for i, (metric, other) in enumerate(zip(promises, promises[::-1], strict=True)):
        if metric == {positive_definite} and other in ({hermitian}, {positive_definite}):
            return i
    raise Unsupported("Expected a definite and a symmetric factor on each axis")


def _definite(a: Sum) -> bool:
    """Positive multiples of products with definite factors only."""
    return all(w > 0 for w in a.weights) and all(
        isinstance(term, Kronecker)
        and all(x.properties == {positive_definite} for x in term.factors)
        for term in a.terms
    )


def _system(layout: InputLayout) -> tuple[_Pencil, tuple[int, int]]:
    """A solve with a square pencil that the promises reduce on each axis."""
    tree = layout.tree
    if not (
        layout.backend == "numpy"
        and type(tree) is Apply
        and tree.method is None
        and tree.key is None
        and type(tree.operator) is Inverse
        and not tree.operator.properties
    ):
        raise Unsupported("Expected one plain NumPy solve with a Kronecker pencil")
    pencil = _read(layout, tree.operator.operand, tree.vector, _REAL)
    if any(x.orientation != "plain" for t in pencil.stored for x in t):
        raise Unsupported("Expected factors in their stored orientation")
    require(
        pencil.rows == pencil.columns and len(pencil.operand.shape) == 2,
        "square axes and a matrix RHS",
    )
    first, second = pencil.stored
    axes = [_metric((x, y)) for x, y in zip(first, second, strict=True)]
    return pencil, (axes[0], axes[1])


# Array casts


@dataclass(frozen=True)
class _Cast:
    """A chain of reshapes with at most one exchange of the two leading axes."""

    source: Value
    view: str
    steps: tuple[Value, ...]


def _cast(defs: Mapping[Value, Instruction], v: Value, guarded: Mapping[Value, Value]) -> _Cast:
    """Compose the moves that produce v. Every static argument decides where entries go.

    `guarded` maps the result of a verified guard to its operand, which has the same entries.
    """
    chain: list[Instruction] = []
    x = guarded.get(v, v)
    while (ins := defs.get(x)) is not None and ins.op in _MOVES:
        chain.append(ins)
        (x,) = ins.inputs
        x = guarded.get(x, x)
    source, exchange = x, None
    for ins in reversed(chain):
        (x,), (y,) = ins.inputs, ins.outputs
        before, after = _shape(x), _shape(y)
        require(
            x.dtype == y.dtype == source.dtype and prod(before) == prod(after),
            "a cast that preserves every entry",
        )
        attrs = dict(ins.static)
        if ins.op == "reshape":
            require(
                attrs.keys() == {"shape"} and _sizes(attrs["shape"]) == after,
                "a reshape to its declared shape",
            )
            continue
        ends = (attrs.get("source"), attrs.get("destination"))
        require(
            attrs.keys() == {"source", "destination"}
            and all(type(i) is int for i in ends)
            and ends in ((0, 1), (1, 0))
            and len(before) in (2, 3)
            and after == (before[1], before[0], *before[2:]),
            "an exchange of the two leading axes",
        )
        require(exchange is None, "one exchange in each cast")
        exchange = (*before, 1)[:3]
    view = ".reshape" if exchange is None else ".swap " + " ".join(map(str, exchange))
    return _Cast(source, view, tuple(ins.outputs[0] for ins in chain))


def _casts(
    program: Program,
    *,
    guarded: Mapping[Value, Value] | None = None,
    matched: frozenset[Value] = frozenset(),
) -> dict[Value, _Cast]:
    """Every cast that something other than another cast reads, in execution order.

    A move inside a numerical predicate that is already `matched` is no cast of the plan.
    """
    defs = {out: ins for ins in program.body for out in ins.outputs}
    moved = [ins.outputs[0] for ins in program.body if ins.op in _MOVES]
    read = {x for ins in program.body if ins.op not in _MOVES for x in ins.inputs}
    return {v: _cast(defs, v, guarded or {}) for v in moved if v in read and v not in matched}


def _moved(casts: Mapping[Value, _Cast]) -> set[Value]:
    """The moves that these casts compose. Any other move is left unaccounted for."""
    return {v for cast in casts.values() for v in cast.steps}


@dataclass(frozen=True)
class _Branch:
    """One term: multiply the leading axis, exchange, multiply the other and flatten."""

    lead: Value
    turn: Value
    flat: Value


def _branches(
    defs: Mapping[Value, Instruction], casts: Mapping[Value, _Cast], value: Value
) -> tuple[_Branch, _Branch]:
    """Name the casts behind a sum of two terms. Lean checks what each one reads."""

    def operands(v: Value, op: str) -> tuple[Value, ...]:
        ins = defs.get(v)
        if ins is None or ins.op != op or len(ins.inputs) != 2:
            raise Unsupported(f"Expected {op} in the product with a Kronecker pencil")
        return ins.inputs

    def cast(v: Value) -> Value:
        require(v in casts, "a cast before each product along one axis")
        return v

    def branch(v: Value) -> _Branch:
        flat = v if v in casts else cast(operands(v, "mul")[1])
        turn = cast(operands(casts[flat].source, "matmul")[1])
        return _Branch(cast(operands(casts[turn].source, "matmul")[1]), turn, flat)

    first, second = map(branch, operands(value, "add"))
    require(first.lead is second.lead, "one shared grid of the operand")
    return first, second


class _Emitter:
    """Print slots and registers of one start scope."""

    def __init__(self, slots: list[tuple[Value, tuple[int, ...]]], casts: Mapping[Value, _Cast]):
        self.index = {v: i for i, (v, _) in enumerate(slots)}
        self.extra = ", ".join(shape_type(shape) for _, shape in slots)
        self.casts = casts

    def slot(self, v: Value) -> str:
        return f"(reg start {self.index[v]})"

    def move(self, regs: Registers, v: Value) -> str:
        c = self.casts[v]
        return f"⟨{regs.ref(c.source, 'finished')}, {self.slot(v)}, {c.view}⟩"

    def grid(self, regs: Registers, branches: tuple[_Branch, _Branch], value: Value) -> str:
        parts = [f"⟨{self.move(regs, b.turn)}, {self.move(regs, b.flat)}⟩" for b in branches]
        fields = (self.slot(branches[0].lead), *parts, regs.ref(value, "finished"))
        return "⟨" + ",\n      ".join(fields) + "⟩"

    def scopes(self, regs: Registers) -> str:
        return f"""def extra : List Shape := [{self.extra}]
def start : List Shape := extra ++ inputs
{regs.region("program", "finished", typed=True)}"""


# Each check is a separate theorem, so a rejection names what differs.
_ACCEPTED = """
theorem casts_accepted : plan.views = true := by decide +kernel
theorem arithmetic_accepted : plan.arithmetic query = true := by decide +kernel
theorem gates_accepted : plan.gates = true := by decide +kernel
"""


# Products


def _action_source(layout: InputLayout, program: Program) -> str:
    spec = _query(layout)
    slots = input_slots(layout)
    dtype = spec.operand.dtype
    require(
        len(program.results) == 1 and unchanged_inputs(slots, program.inputs, dtype),
        "one product of unmodified inputs of one dtype",
    )
    casts = _casts(program)
    require(casts.keys().isdisjoint(program.inputs), "stored casts")
    lowering = _ActionLowering(program, dtype, slots=tuple(casts), moved=_moved(casts))
    output = lowering.output(program.results[0])
    lowering.close(program)
    value = lowering.subject(program.results[0])
    branches = _branches(lowering.defs, casts, value)
    start = branches[0].lead
    named = {start, *(v for b in branches for v in (b.turn, b.flat))}
    require(named == casts.keys(), "only the casts of the two terms")
    emit = _Emitter([(v, _shape(v)) for v in casts], casts)
    regs = lowering.registers
    (m, n), (p, q) = spec.rows, spec.columns
    width = spec.operand.shape[1:]
    sizes = f"{m} {n} {p} {q} " + (f"(some {width[0]})" if width else "none")
    return f"""{ir_header(slots, "IR.KroneckerPencil", "IR.KroneckerPencil")}
def query : ActionQuery inputs {sizes} :=
  {spec.expression}
{emit.scopes(regs)}

def plan : Action inputs finished {sizes} :=
  ⟨extra, program,
   {emit.move(regs, start)},
   {emit.grid(regs, branches, value)},
   {output}⟩
{_ACCEPTED}
theorem checked {{K : Type}} [RCLike K] (σ : Env (Val K) start) (casts : plan.Casts σ)
    (tests : FiniteTests finished) : plan.Agrees query σ tests :=
  Action.sound query plan casts_accepted arithmetic_accepted gates_accepted σ casts tests
"""


# A statement about another register must fail at once, without unfolding the program.
_OPAQUE = "attribute [local irreducible] Program.run in"


def _action_contract(spec: _Pencil) -> str:
    """State the product with Mathlib's Kronecker product and the original slots alone."""
    rows = spec.rows[0] * spec.rows[1]
    width = (spec.operand.shape[1:] or (1,))[0]
    return f"""
{_OPAQUE}
example {{K : Type}} [RCLike K] (σ : Env (Val K) (plan.extra ++ inputs)) (casts : plan.Casts σ) :
    let ρ : Env (Val K) inputs := plan.inputs σ
    {spec.statement("K")}
    let returned : Matrix (Fin {rows}) (Fin {width}) K := plan.program.run σ plan.output.value
    returned = coefficient * operand :=
  (checked σ casts fun _ _ => true).1
example {{K : Type}} [RCLike K] (σ : Env (Val K) (plan.extra ++ inputs)) (casts : plan.Casts σ)
    (tests : FiniteTests finished) : plan.Agrees query σ tests := checked σ casts tests
"""


class CheckedKroneckerAction(_CheckedExecution):
    """Prove a product with a two-term Kronecker pencil through its index casts.

    `Structax.IR.KroneckerPencil.Action.sound` relates the frozen one-axis products and
    casts to the original Kronecker products, for rectangular factors of either field.
    """

    __slots__ = ()
    _primitives = _ARITHMETIC | _BOUNDARY | _MOVES
    _subject = "a product with a Kronecker pencil"

    @classmethod
    def _admits(cls, layout: InputLayout, outputs: tuple[int, ...]) -> None:
        _query(layout)

    def _scope(self, root: int) -> tuple[str, str, tuple[str, ...]]:
        return (
            "exact agreement, with no kernel premise",
            "NumPy reshape and moveaxis in row-major order, finite tests and status checks",
            (),
        )

    def __init__(
        self,
        layout: InputLayout,
        program: Program,
        outputs: tuple[int, ...],
        *,
        lean_root: str | Path,
        timeout: float,
        evidence: str | Path | None = None,
    ):
        deadline = self._freeze(layout, program, outputs, timeout)
        source = _action_source(self._layout, self._program)
        required = _action_contract(_query(self._layout))
        self._certify(_ir_contract(source, required), lean_root, deadline, evidence)

    def run(self, query: Apply, /) -> VerifiedRun:
        """Run the frozen program once. No output of this checker has a bound."""
        return self._unbounded(run(self._program, self._inputs(query), by_name("numpy")))


# Definite solves


@dataclass(frozen=True)
class _Axis:
    """The kernels that reduce both factors of one axis to diagonals."""

    swapped: bool
    metric: Value
    other: Value
    packed: Value
    half: Value
    turned: Value
    whitened: Value
    vectors: Value
    values: Value
    lower: Value
    basis: Value
    spectrum: Value

    @property
    def kernels(self) -> tuple[Value, ...]:
        return self.lower.guards


def _stored(entries: Value) -> tuple[Value, Value]:
    """The checks of a promised symmetric matrix: both triangles agree and are finite."""
    finite = k.all(k.isfinite(entries))
    magnitude = k.component_abs(entries)
    roots = k.sqrt(k.abs(k.diagonal(entries)))
    scale = k.maximum(k.maximum(magnitude, magnitude.T), roots[:, None] * roots[None, :])
    skew = k.component_abs(entries - entries.conj().T)
    close = k.all(skew <= checks.structure_tolerance(_shape(entries)[0], entries.dtype) * scale)
    return close | ~finite, finite


class _Solve:
    """Name the kernels and casts of one solve from its data flow."""

    def __init__(self, graph: Graph, casts: Mapping[Value, _Cast], dtype: np.dtype):
        self.graph = graph
        self.casts = casts
        self.dtype = dtype
        self.sites: dict[str, Value] = {}
        self.joined: dict[Value, Value] = {}

    def site(self, v: Value) -> None:
        if v not in self.sites.values():
            self.sites[f"mk {len(self.sites)}"] = v

    def join(self, v: Value, site: Value) -> None:
        """Let the code of a site be the maximum of its own check and v."""
        require(
            site in self.sites.values() and v not in self.checks,
            "a separate check beside a named site",
        )
        self.joined[v] = site

    @property
    def checks(self) -> frozenset[Value]:
        return frozenset((*self.sites.values(), *self.joined))

    def named(self, guards: tuple[Value, ...]) -> str:
        names = {v: name for name, v in self.sites.items()}
        require(self.checks.issuperset(guards), "checked guards")
        read_together(guards, self.joined)
        return "[" + ", ".join("." + names[g] for g in guards if g in names) + "]"

    def outputs(self, op: str, inputs: tuple[Value, ...], **attrs) -> tuple[Value, ...]:
        """The results of the only call of this kernel on these operands."""
        found = [
            i for i in self.graph.body if i.op == op and i.inputs == inputs and _static(i, attrs)
        ]
        require(len(found) == 1, f"one {op} of the same operands")
        self.graph.used.update(found[0].outputs)
        return found[0].outputs

    def axis(self, swapped: bool, metric: Value, other: Value) -> _Axis:
        """Factor the metric, whiten the other factor and diagonalize the result."""
        graph = self.graph
        (packed,) = self.outputs("cholesky", (metric,))
        (triangle,) = self.outputs("tril", (packed,), k=0)
        (half,) = self.outputs("solve_triangular", (triangle, other), lower=True)
        (turned,) = self.outputs("transpose", (half,))
        (whitened,) = self.outputs("solve_triangular", (triangle, turned), lower=True)
        values, vectors = self.outputs("eigh", (whitened,))
        basis, spectrum = map(graph.guarded_result, (vectors, values))
        # Two axes may share one factorization and still diagonalize different factors.
        copies = [
            i.outputs[0]
            for i in graph.body
            if i.op == "guard" and i.inputs == (packed, *spectrum.guards)
        ]
        require(
            len(copies) == 1 and graph.unguard(copies[0]) is packed,
            "one guarded factor of each axis",
        )
        (lower,) = copies
        n = _shape(metric)[0]
        square = (metric, other, packed, triangle, half, turned, whitened, vectors)
        require(
            all(v.dtype == self.dtype and _shape(v) == (n, n) for v in square)
            and values.dtype == self.dtype
            and _shape(values) == (n,)
            and len(lower.guards) == 4
            and lower.guards == basis.guards,
            "square kernels of one axis under the same four checks",
        )
        with Builder((metric, other, packed, values, vectors), default_dtype=self.dtype) as trace:

            def stored(entries: Value) -> Value:
                agrees, finite = _stored(entries)
                violated = trace.emit("check", agrees, otherwise=3)[0]
                return k.maximum(violated, trace.emit("check", finite, otherwise=2)[0])

            factored = verify_positive(trace, k.all(k.isfinite(packed)))
            diagonalized = k.all(k.isfinite(values)) & k.all(k.isfinite(vectors))
            expected = (
                stored(other),
                factored,
                stored(metric),
                trace.emit("check", diagonalized, otherwise=2)[0],
            )
        graph.match(trace, tuple(zip(expected, lower.guards, strict=True)))
        for status in lower.guards:
            self.site(status)
        return _Axis(
            swapped,
            metric,
            other,
            packed,
            half,
            turned,
            whitened,
            vectors,
            values,
            lower,
            basis,
            spectrum,
        )

    def substitution(self, v: Value, axis: _Axis, orientation: str) -> tuple[Value, Value, Value]:
        """A guarded substitution through this axis, its operand and its pivot check."""
        graph = self.graph
        raw = graph.unguard(v)
        lower, rhs = graph.read(
            raw, "solve_triangular", 2, lower=True, orientation=orientation, unit=False
        )
        require(
            lower is axis.lower
            and graph.guarded_result(raw) is v
            and _shape(rhs) == _shape(raw)
            and rhs.dtype == raw.dtype == self.dtype,
            "a substitution through the guarded factor of its axis",
        )
        with Builder((lower,), default_dtype=self.dtype) as trace:
            entries = k.abs(k.tril(lower))
            scale = k.max(entries, axis=1 if orientation == "plain" else 0)
            resolved = checks.resolved(k.abs(k.diagonal(lower)), scale)
            expected = trace.emit("check", resolved, otherwise=2)[0]
        for status in v.guards:
            ins = graph.defs.get(status)
            if ins is not None and ins.op == "check":
                try:
                    graph.match(trace, ((expected, status),))
                except Unsupported:
                    continue
                self.site(status)
                return raw, rhs, status
        raise Unsupported("Expected a pivot check on each substitution")

    def moved(self, v: Value) -> Value:
        """Step back through one cast."""
        require(v in self.casts, "a cast between the two axes")
        self.graph.used.add(v)
        return self.casts[v].source

    def rotated(self, v: Value, factor: Value, *, adjoint: bool) -> Value:
        """Step back through a product with the eigenvectors of one axis."""
        matrix, x = self.graph.read(v, "matmul", 2)
        if adjoint:
            (matrix,) = self.graph.read(matrix, "transpose", 1)
        require(matrix is factor, "the guarded eigenvectors of the same axis")
        return x


def _leaves(graph: Graph, status: Value, sites: frozenset[Value]) -> frozenset[Value]:
    """The checks joined into one scalar status."""
    if status in sites:
        return frozenset((status,))
    ins = graph.defs.get(status)
    if ins is not None and ins.op == "constant":
        require(_exact(graph.literal(status, np.dtype("int32")), 0), "an OK status")
        return frozenset()
    lhs, rhs = graph.read(status, "maximum", 2)
    require(not status.shape and status.dtype == np.dtype("int32"), "a scalar status join")
    return _leaves(graph, lhs, sites) | _leaves(graph, rhs, sites)


def _solve_source(layout: InputLayout, program: Program) -> str:
    spec, metrics = _system(layout)
    slots = input_slots(layout)
    (m, n), dtype = spec.rows, spec.operand.dtype
    r = spec.operand.shape[1]
    require(unchanged_inputs(slots, program.inputs, dtype), "unmodified inputs of one real dtype")
    graph = Graph(program)
    require(
        all(
            not v.repeats and (v.source is None or ins.op == "guard")
            for v, ins in graph.defs.items()
        ),
        "a straight-line program",
    )
    inputs = program.inputs
    b = inputs[spec.operand.index]
    pencil = bind_inputs(layout, inputs).operator.operand

    # The rows of an indefinite pencil are checked too. The answer then has its own guard.
    record = program.results[0]
    output = result_gates(graph, record, (m * n, r), dtype)
    returned = answer = graph.unguard(output.subject)
    matched: frozenset[Value] = frozenset()
    row_sites: tuple[Value, ...] = ()
    if not _definite(pencil):
        answer = graph.unguard(returned)
        row_sites = tuple(g for g in returned.guards if g not in answer.guards)
        require(len(row_sites) == 1, "one check of the rows on the answer")
        matched = row_test(graph, pencil, inputs, *row_sites)
    casts = _casts(program, guarded={returned: answer}, matched=matched)
    require(casts.keys().isdisjoint(program.inputs), "stored casts")
    solve = _Solve(graph, casts, dtype)

    axes = []
    for i, metric in enumerate(metrics):
        pair = [inputs[factors[i].index] for factors in spec.factors]
        axes.append(solve.axis(metric == 1, pair[metric], pair[1 - metric]))
    leading, trailing = axes

    # The answer, backwards through both sweeps to the right-hand side.
    last = solve.moved(answer)
    last_raw, last_rhs, last_site = solve.substitution(last, trailing, "adjoint")
    turn_back = solve.rotated(last_rhs, trailing.basis, adjoint=False)
    back = solve.moved(turn_back)
    back_raw, back_rhs, back_site = solve.substitution(back, leading, "adjoint")
    scaled = solve.rotated(back_rhs, leading.basis, adjoint=False)
    quotient = solve.moved(scaled)
    ratio = graph.unguard(quotient)
    spectral, row = graph.read(ratio, "div", 2)
    (protected,) = graph.read(row, "getitem", 1, index=_ROW)
    second = solve.rotated(solve.moved(spectral), trailing.basis, adjoint=True)
    second_raw, turn, second_site = solve.substitution(second, trailing, "plain")
    first = solve.rotated(solve.moved(turn), leading.basis, adjoint=True)
    first_raw, start, first_site = solve.substitution(first, leading, "plain")
    require(solve.moved(start) is b, "the original right-hand side")

    # The divisor is the pencil in the joint basis.
    _, divisor, _ = graph.read(protected, "where", 3)
    total = graph.unguard(divisor)
    own = [v for v in divisor.guards if v not in total.guards]
    fresh = [v for v in quotient.guards if v not in (*second.guards, *own)]
    require(len(own) == len(fresh) == 1, "two checks of the divisor")
    (cancellation_site,), (divisor_site,) = own, fresh
    divisor_test(graph, divisor, protected, divisor_site)
    solve.site(divisor_site)
    weighted = graph.read(total, "add", 2)
    cancellation_test(graph, pencil, total, weighted, cancellation_site)
    solve.join(cancellation_site, divisor_site)
    require(_shape(row) == (m * n, 1), "a divisor for each row")

    grids: list[tuple[Value, Value]] = []
    for part in weighted:
        _, grid = graph.read(part, "mul", 2)
        outer = solve.moved(grid)
        alpha, beta = graph.read(outer, "outer", 2)
        grids.append((grid, outer))
        require(
            _shape(outer) == (m, n) and _shape(alpha) == (m,) and _shape(beta) == (n,),
            "the diagonals of both axes",
        )
    units = {}
    for ins in graph.body:
        if ins.op == "ones":
            (v,) = ins.outputs
            graph.read(v, "ones", 0, dtype=dtype, shape=dict(ins.static).get("shape"))
            require(
                _sizes(dict(ins.static)["shape"]) == _shape(v) and len(_shape(v)) == 1,
                "a unit diagonal of its declared length",
            )
            units[_shape(v)[0]] = v
    require(units.keys() == {m, n}, "one unit diagonal for each axis length")

    residual_site, finite_site = output.guarded.guards[-2:]
    require(
        residual_site.per_column and _shape(residual_site) == (r,), "a per-column residual check"
    )
    (holds,) = graph.read(residual_site, "check", 1, otherwise=2)
    reapplied = _metrics(graph, program, layout, returned, b, record, holds)
    branches = _branches(graph.defs, casts, reapplied)
    again = branches[0].lead
    require(solve.moved(again) is last, "a residual that reads the returned answer")
    solve.site(residual_site)
    solve.site(finite_site)
    for v in row_sites:
        solve.join(v, residual_site)
    require(set(output.guarded.guards) == solve.checks, "every check on the answer")
    wires = output.wires(graph, solve.sites, solve.joined)

    # The factor records expose each diagonal and basis under the checks of its axis.
    ready = {v: frozenset(a.kernels) for a in axes for v in (a.lower, a.basis, a.spectrum)}
    expected = {
        **ready,
        **{v: frozenset() for v in units.values()},
        divisor: frozenset((*leading.kernels, *trailing.kernels, cancellation_site)),
    }
    known = solve.checks
    for kept in program.results[1:]:
        require(
            type(kept) is Output
            and isinstance(kept.value, Value)
            and not kept.diagnostics
            and expected.get(kept.value) == _leaves(graph, kept.status, known),
            "factor records under exactly their own checks",
        )

    # Start slots, with each vector as one column and the divisor check as a reciprocal.
    reciprocal = row
    kernels: dict[Value, tuple[int, ...]] = {}
    for a in axes:
        size = _shape(a.metric)[0]
        square = (size, size)
        kernels |= dict.fromkeys((a.packed, a.half, a.whitened, a.vectors), square)
        kernels[a.values] = (size, 1)
    kernels |= {v: (size, 1) for size, v in units.items()}
    kernels[reciprocal] = (m * n, m * n)
    kernels |= {v: _shape(v) for v in (first_raw, second_raw, back_raw, last_raw)}
    start_slots = [*kernels.items(), *((v, _shape(v)) for v in casts)]
    emit = _Emitter(start_slots, casts)
    regs = Registers((*emit.index, *inputs), "start")
    literal = lambda v: real_weight(graph.literal(v, dtype), dtype)  # noqa: E731

    def read(v: Value) -> None:
        """Bind the arithmetic in dependency order. Guards alias their operand."""
        if v in regs.positions:
            return
        ins = graph.defs.get(v)
        if ins is None or ins.outputs != (v,) or v.dtype != dtype:
            raise Unsupported("Expected typed arithmetic between the casts of the solve")
        operands = [x for x in ins.inputs if x.shape and x.dtype == dtype]
        if ins.op == "guard":
            x = graph.unguard(v)
            read(x)
            regs.alias(v, x)
        elif ins.op == "div":
            read(spectral)
            require(ins.inputs == (spectral, row), "a quotient by the protected divisor")
            regs.bind(v, f".mul {regs.ref(reciprocal)} {regs.ref(spectral)}")
        elif ins.op == "outer":
            alpha, beta = ins.inputs
            read(alpha)
            read(beta)
            flipped = Value((Poly.constant(1), *beta.shape), dtype)
            regs.bind(flipped, f".trans {regs.ref(beta)}")
            regs.bind(v, f".mul {regs.ref(alpha)} {regs.ref(flipped)}")
        elif ins.op in ("matmul", "transpose", "add", "mul"):
            for x in operands:
                read(x)
            regs.arithmetic(ins, literal)
        else:
            raise Unsupported(f"No checked arithmetic for {ins.op} in the Kronecker solve")
        graph.used.add(v)

    for a in axes:
        read(a.turned)
    for grid, _ in grids:
        read(casts[grid].source)
    read(divisor)
    for v in (start, turn, spectral, scaled, turn_back, answer, again):
        read(casts[v].source)
    for v in (last_rhs, back_rhs):
        read(v)
    for branch in branches:
        read(casts[branch.turn].source)
        read(casts[branch.flat].source)
    read(reapplied)
    graph.used.update(_moved(casts))
    named = {start, turn, spectral, scaled, turn_back, answer, again}
    named |= {g for g, _ in grids} | {v for b in branches for v in (b.turn, b.flat)}
    require(named == casts.keys(), "only the casts of both sweeps and the residual")
    graph.close()

    site = {v: "." + name for name, v in solve.sites.items()}

    def scope(v: Value) -> str:
        return regs.ref(v, "finished")

    def use(raw: Value, rhs: Value, guarded: Value) -> str:
        return f"⟨{emit.slot(raw)}, {scope(rhs)}, {solve.named(guarded.guards)}⟩"

    def axis(a: _Axis, forward: Value, adjoint: Value) -> str:
        size = _shape(a.metric)[0]
        kept = (a.packed, a.half, a.whitened, a.vectors, a.values, units[size])
        return (
            "⟨"
            + ", ".join(
                (
                    "true" if a.swapped else "false",
                    *map(emit.slot, kept),
                    "\n      " + ", ".join(map(scope, (a.metric, a.other, a.turned))),
                    solve.named(a.kernels),
                    f"({site[forward]})",
                    f"({site[adjoint]})",
                    solve.named(a.lower.guards),
                )
            )
            + "⟩"
        )

    fields = (
        "extra, program",
        axis(leading, first_site, back_site),
        axis(trailing, second_site, last_site),
        *(emit.move(regs, grid) for grid, _ in grids),
        f"{scope(divisor)}, {emit.slot(reciprocal)}, {solve.named(quotient.guards)}",
        emit.move(regs, start),
        use(first_raw, start, first),
        emit.move(regs, turn),
        use(second_raw, turn, second),
        emit.move(regs, spectral),
        emit.move(regs, scaled),
        use(back_raw, back_rhs, back),
        emit.move(regs, turn_back),
        use(last_raw, last_rhs, last),
        emit.move(regs, answer),
        emit.move(regs, again),
        emit.grid(regs, branches, reapplied),
        scope(answer),
        ", ".join(f"({site[v]})" for v in (divisor_site, residual_site, finite_site)),
        wires,
    )
    body = ",\n   ".join(fields)
    return f"""{ir_header(slots, "IR.KroneckerPencil", "IR.KroneckerPencil")}
def query : SolveQuery inputs {m} {n} {r} :=
  {spec.expression}
{emit.scopes(regs)}

def plan : Solve inputs finished {m} {n} {r} :=
  ⟨{body}⟩
{_ACCEPTED}
theorem checked (σ : Env (Val ℝ) start) (casts : plan.Casts σ) (t : Observations {r}) (j : Fin {r})
    (h : code plan.wires.status (plan.column t j) = 0 → plan.Premises σ j) :
    plan.Agrees query σ t j :=
  Solve.sound query plan casts_accepted arithmetic_accepted gates_accepted σ casts t j h
"""


def _solve_contract(spec: _Pencil) -> str:
    """State the system with Mathlib's Kronecker product and the original slots alone."""
    size, r = spec.operand.shape
    return f"""
{_OPAQUE}
example (σ : Env (Val ℝ) (plan.extra ++ inputs)) (casts : plan.Casts σ) (t : Observations {r})
    (j : Fin {r}) (h : plan.Premises σ j) (ok : code plan.wires.status (plan.column t j) = 0) :
    let ρ : Env (Val ℝ) inputs := plan.inputs σ
    {spec.statement("ℝ")}
    let returned : Matrix (Fin {size}) (Fin {r}) ℝ := plan.program.run σ plan.value
    coefficient * col returned j = col operand j :=
  ((checked σ casts t j fun _ => h).2 ok).1
example (σ : Env (Val ℝ) (plan.extra ++ inputs)) (casts : plan.Casts σ) (t : Observations {r})
    (j : Fin {r}) (h : code plan.wires.status (plan.column t j) = 0 → plan.Premises σ j) :
    plan.Agrees query σ t j := checked σ casts t j h
"""


class CheckedKroneckerSolve(_CheckedExecution):
    """Prove a solve with a definite two-term Kronecker pencil, reduced on each axis.

    `Structax.IR.KroneckerPencil.Solve.sound` relates the two factorizations, the casts
    and the four sweeps to the original system for each returned column.
    """

    __slots__ = ()
    _primitives = _PRIMITIVES | {
        "arange",
        "cholesky",
        "component_abs",
        "cos",
        "diagonal",
        "eigh",
        "ge",
        "gt",
        "logical_not",
        "logical_or",
        "matmul",
        "moveaxis",
        "ones",
        "outer",
        "reshape",
        "solve_triangular",
        "transpose",
        "tril",
        "verify",
    }
    _subject = "a definite Kronecker pencil solve"

    @classmethod
    def _admits(cls, layout: InputLayout, outputs: tuple[int, ...]) -> None:
        _system(layout)

    def _scope(self, root: int) -> tuple[str, str, tuple[str, ...]]:
        return (
            "exact Cholesky, eigendecomposition and triangular solves on each axis on success",
            "NumPy kernels, reshape and moveaxis in row-major order, residual and status checks",
            (
                "exact Cholesky of the definite factor of each axis",
                "exact orthogonal eigendecomposition of each whitened factor",
                "exact triangular solves",
                "exact reciprocals of the nonzero divisor",
            ),
        )

    def __init__(
        self,
        layout: InputLayout,
        program: Program,
        outputs: tuple[int, ...],
        *,
        lean_root: str | Path,
        timeout: float,
        evidence: str | Path | None = None,
    ):
        deadline = self._freeze(layout, program, outputs, timeout)
        source = _solve_source(self._layout, self._program)
        required = _solve_contract(_system(self._layout)[0])
        self._certify(_ir_contract(source, required), lean_root, deadline, evidence)

    def run(self, query: Apply, /) -> VerifiedRun:
        """Run the frozen program once. No output of this checker has a bound."""
        return self._unbounded(run(self._program, self._inputs(query), by_name("numpy")))
