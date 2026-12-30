"""Validate a tensor contraction whose one register also feeds a structured solve.

Two public outputs read the contraction. Each use of its register, each row region and
each status edge is named here from data flow, and Lean compares it with the role in the
query. The bound of a call reads the returned arrays and the original inputs alone.
"""

from collections.abc import Callable
from dataclasses import dataclass
from math import prod
from pathlib import Path
from typing import Any

import numpy as np

from ...backends import by_name
from ...certification.budgets import Budget, SolveErrors, Vector
from ...certification.budgets import error_enclosure as _error
from ...certification.budgets import root_bounds as _root
from ...certification.enclosures import Enclosure
from ...certification.guarantees import Guarantee
from ...certification.rationals import finite as _finite
from ...certification.rationals import fractions as _fractions
from ...certification.rationals import pairwise_sum as _sum
from ...errors import Unsupported
from ...ir import Output, Program, Value, run
from ...ir.layout import InputLayout, InputSlot, input_slots
from ...operators import BlockDiagonal, Dense, Diagonal, Inverse, Kronecker, Product
from ...queries import Apply, Query
from ._block import _factor_tests
from ._bounds import VerifiedRun, publish
from ._checked import _PRIMITIVES, _CheckedExecution, _ir_contract
from ._kernel import Graph, pivoted_solve, require, row_slice, row_stack
from ._kronecker import _ACCEPTED, _MOVES, _OPAQUE, _REAL, _ROW, _casts, _Emitter, _leaves, _moved
from ._registers import Registers, ir_header, real_weight, unchanged_inputs
from ._solve_gates import ResultGates, divisor_test, result_gates
from ._tensor import _shape


@dataclass(frozen=True)
class _Workload:
    """Both queries, read before any instruction. `action` indexes the contraction."""

    action: int
    left: InputSlot
    right: InputSlot
    operand: InputSlot
    diagonal: InputSlot
    block: InputSlot

    @property
    def solve(self) -> int:
        return 1 - self.action

    @property
    def slots(self) -> tuple[InputSlot, ...]:
        """The original operands in the order of the contract. One slot may appear twice."""
        return self.left, self.right, self.operand, self.diagonal, self.block

    @property
    def sizes(self) -> tuple[int, ...]:
        """The axes m, n, p, q of the contraction, the sizes a, b of the blocks and the columns."""
        (m, p), (n, q) = self.left.shape, self.right.shape
        return m, n, p, q, self.diagonal.shape[0], self.block.shape[0], self.operand.shape[1]

    @property
    def expression(self) -> str:
        left, right, operand, diagonal, block = (f"(reg inputs {s.index})" for s in self.slots)
        return f"⟨.input {left}, .input {right}, {operand}, {diagonal}, .input {block}, by decide⟩"

    def statement(self, field: str) -> str:
        """Both queries through Mathlib alone, over an environment `ρ`."""
        m, n, p, q, a, b, r = self.sizes
        left, right, operand, diagonal, block = (f"ρ (reg inputs {s.index})" for s in self.slots)
        matrix = f"Matrix (Fin {{}}) (Fin {{}}) {field}".format
        index = "(finProdFinEquiv (m := {}) (n := {})).symm".format
        lead = "(Matrix.diagonal fun i => diagonal i 0)"
        rows = f"(finSumFinEquiv (m := {a}) (n := {b})).symm"
        bound = (
            f"let left : {matrix(m, p)} := {left}",
            f"let right : {matrix(n, q)} := {right}",
            f"let operand : {matrix(p * q, r)} := {operand}",
            f"let diagonal : {matrix(a, 1)} := {diagonal}",
            f"let block : {matrix(b, b)} := {block}",
            f"let contraction : {matrix(m * n, r)} :=\n"
            f"      (Matrix.kroneckerMap (· * ·) left right).submatrix\n"
            f"        {index(m, n)} {index(p, q)} * operand",
            f"let coefficient : {matrix(a + b, a + b)} :=\n"
            f"      (Matrix.fromBlocks {lead} 0 0 block).submatrix\n"
            f"        {rows} {rows}",
        )
        return "\n    ".join(bound)


def _workload(layout: InputLayout) -> _Workload:
    """K X and (D ⊕ T)⁻¹ K X, with two stored factors of K and one operand in both."""
    tree = layout.tree
    if not (
        layout.backend == "numpy"
        and type(tree) is tuple
        and len(tree) == 2
        and all(type(q) is Apply and q.method is None and q.key is None for q in tree)
    ):
        raise Unsupported("Expected two plain NumPy products")
    slots = input_slots(layout)

    def ref(x) -> InputSlot:
        require(
            type(x) is InputSlot and 0 <= x.index < len(slots) and slots[x.index] == x,
            "the original input slots",
        )
        return x

    def stored(a) -> InputSlot:
        if type(a) is not Dense or a.properties or a.orientation != "plain":
            raise Unsupported("Expected plain dense factors and blocks")
        return ref(a.matrix)

    def factors(a) -> tuple[InputSlot, InputSlot]:
        if type(a) is not Kronecker or a.properties or len(a.factors) != 2:
            raise Unsupported("Expected one Kronecker product of two factors")
        left, right = map(stored, a.factors)
        return left, right

    def inverted(a) -> object:
        if type(a) is not Inverse or a.properties:
            raise Unsupported("Expected the inverse of each diagonal block")
        return a.operand

    solves = [i for i, q in enumerate(tree) if type(q.operator) is Product]
    if len(solves) != 1:
        raise Unsupported("Expected one contraction and one structured solve of it")
    (solve,) = solves
    product, operator = tree[solve].operator, tree[1 - solve].operator
    if product.properties or len(product.factors) != 2:
        raise Unsupported("Expected a structured inverse times the same contraction")
    inverse, again = product.factors
    if type(inverse) is not BlockDiagonal or inverse.properties or len(inverse.blocks) != 2:
        raise Unsupported("Expected a diagonal and a dense block")
    first, second = map(inverted, inverse.blocks)
    if type(first) is not Diagonal or first.properties or first.orientation != "plain":
        raise Unsupported("Expected a plain diagonal as the first block")
    left, right = factors(operator)
    operand = ref(tree[1 - solve].vector)
    require(
        factors(again) == (left, right) and ref(tree[solve].vector) == operand,
        "both outputs on one contraction",
    )
    spec = _Workload(1 - solve, left, right, operand, ref(first.values), stored(second))
    ranks = tuple(len(s.shape) for s in spec.slots)
    require(
        ranks == (2, 2, 2, 1, 2)
        and operand.dtype in _REAL
        and all(s.dtype == operand.dtype and min(s.shape) > 0 for s in spec.slots),
        "nonempty real operands of one dtype and a matrix of columns",
    )
    m, n, p, q, a, b, _ = spec.sizes
    require(
        operand.shape[0] == p * q and spec.block.shape == (b, b) and a + b == m * n,
        "two square blocks that partition the rows of the contraction",
    )
    return spec


def _tested(graph: Graph, gates: ResultGates) -> Value:
    """The register behind the finite test of an output, read from its own instructions."""
    (test,) = graph.defs[gates.final].inputs
    _, finite, _ = graph.defs[test].inputs
    _, every = graph.defs[finite].inputs
    (entries,) = graph.defs[every].inputs
    (x,) = graph.defs[entries].inputs
    return x


def _source(layout: InputLayout, program: Program) -> str:
    spec = _workload(layout)
    slots = input_slots(layout)
    m, n, p, q, a, b, r = spec.sizes
    dtype = spec.operand.dtype
    require(
        len(program.results) == 4 and unchanged_inputs(slots, program.inputs, dtype),
        "unmodified inputs of one real dtype, two outputs and two factor records",
    )
    graph = Graph(program)
    require(
        all(
            not v.repeats and (v.source is None or ins.op == "guard")
            for v, ins in graph.defs.items()
        ),
        "a straight-line program",
    )
    casts = _casts(program)
    require(casts.keys().isdisjoint(program.inputs), "stored casts")
    x, d = (program.inputs[s.index] for s in (spec.operand, spec.diagonal))

    records = program.results[spec.action], program.results[spec.solve]
    require(all(not record.diagnostics for record in records), "outputs without diagnostics")
    contraction, solve = (
        result_gates(graph, record, (rows, r), dtype)
        for record, rows in zip(records, (m * n, a + b), strict=True)
    )

    # The contraction, backwards from its one register through both casts.
    shared = contraction.subject

    def moved(v: Value) -> Value:
        require(v in casts, "a cast before each product along one axis")
        return casts[v].source

    _, turn = graph.read(moved(shared), "matmul", 2)
    _, lead = graph.read(moved(turn), "matmul", 2)
    require(moved(lead) is x and {shared, turn, lead} == casts.keys(), "the casts of one operand")

    # The answer stacks one quotient and one substitution, each on a region of that register.
    answer = solve.subject
    upper, lower = row_stack(graph, answer)
    quotient = graph.unguard(upper)
    region, row = graph.read(quotient, "div", 2)
    (protected,) = graph.read(row, "getitem", 1, index=_ROW)
    factors = pivoted_solve(graph, b, r, dtype)
    require(lower is factors.solution, "one LU below the quotient")
    raw = graph.unguard(lower)
    starts = {v: row_slice(graph, v, shared)[0] for v in (region, factors.projected)}
    require(len(upper.guards) == 1 and len(lower.guards) == 2, "the checks of each block")
    (divisor_site,), (factor_site, pivot_site) = upper.guards, lower.guards
    require(_shape(row) == (a, 1), "a divisor for each row")
    divisor_test(graph, d, protected, divisor_site)
    _factor_tests(graph, factors, factor_site, pivot_site)

    named = (contraction.final, solve.final, divisor_site, factor_site, pivot_site)
    sites = {f"mk {i}": v for i, v in enumerate(named)}
    site = {v: "." + name for name, v in sites.items()}
    require(len(site) == len(named), "distinct status observations")
    known = frozenset(named)
    expected = {
        factors.rows: frozenset[Value](),
        factors.guarded: frozenset((factor_site,)),
    }
    for kept in program.results[2:]:
        require(
            type(kept) is Output
            and isinstance(kept.value, Value)
            and not kept.diagnostics
            and expected.pop(kept.value, None) == _leaves(graph, kept.status, known),
            "factor records under exactly their own checks",
        )
    wires = contraction.wires(graph, sites), solve.wires(graph, sites)

    # Start slots. The divisor check passes a reciprocal, held as a diagonal matrix.
    held = [(row, (a, a)), *((v, _shape(v)) for v in (region, factors.projected, raw, answer))]
    emit = _Emitter([*held, *((v, _shape(v)) for v in casts)], casts)
    regs = Registers((*emit.index, *program.inputs), "start")
    for v in (casts[turn].source, casts[shared].source):
        regs.arithmetic(graph.defs[v], lambda x: real_weight(graph.literal(x, dtype), dtype))
    regs.bind(quotient, f".mul {regs.ref(row)} {regs.ref(region)}")
    regs.alias(upper, quotient)
    regs.alias(lower, raw)
    graph.used.update(_moved(casts))
    graph.close()

    def scope(v: Value) -> str:
        return regs.ref(v, "finished")

    def guard(v: Value) -> str:
        require(all(g in site for g in v.guards), "checked guards")
        return "[" + ", ".join(site[g] for g in v.guards) + "]"

    def port(gates: ResultGates, wires: str) -> str:
        fields = scope(gates.subject), scope(_tested(graph, gates)), f"({site[gates.final]})"
        return f"⟨{', '.join(fields)},\n    {wires}⟩"

    def rows(v: Value) -> str:
        return f"⟨{scope(graph.defs[v].inputs[0])}, {emit.slot(v)}, {starts[v]}⟩"

    fields = (
        "extra, program",
        emit.move(regs, lead),
        f"⟨{emit.move(regs, turn)}, {emit.move(regs, shared)}⟩",
        port(contraction, wires[0]),
        rows(region),
        rows(factors.projected),
        f"{scope(d)}, {emit.slot(row)}",
        f"{scope(factors.core)}, {scope(factors.projected)}, {emit.slot(raw)}",
        f"⟨{scope(upper)}, {scope(lower)}, {emit.slot(answer)}⟩",
        port(solve, wires[1]),
        ", ".join(f"({site[v]})" for v in (divisor_site, factor_site, pivot_site)),
        ", ".join(map(guard, (upper, factors.guarded, lower))),
    )
    sizes = " ".join(map(str, spec.sizes))
    body = ",\n   ".join(fields)
    return f"""{ir_header(slots, "IR.MixedTensorPlan", "IR.KroneckerPencil", "IR.MixedTensorPlan")}
def query : MixedTensorPlan.Query inputs {sizes} :=
  {spec.expression}
{emit.scopes(regs)}

def plan : MixedTensorPlan.Plan inputs finished {sizes} :=
  ⟨{body}⟩
{_ACCEPTED}
theorem checked {{K : Type}} [RCLike K] (σ : Env (Val K) start) (casts : plan.Casts σ)
    (t : Site → Fin {r} → ℕ) (j : Fin {r})
    (h : code plan.solve.wires.status (t · j) = 0 → plan.Premises σ j) :
    plan.Agrees query σ t j :=
  Plan.sound query plan casts_accepted arithmetic_accepted gates_accepted σ casts t j h

theorem bounded (ρ : Env (Val ℝ) inputs) : query.Bounds ρ := query.transfer ρ
"""


# A wrong residual then fails as a mismatch. Otherwise Lean unfolds both products in search
# of an agreement and stops at its resource limit.
_PRODUCT = "attribute [local irreducible] Matrix.instHMulOfFintypeOfMulOfAddCommMonoid in"


def _contract(spec: _Workload) -> str:
    """State both outputs and the bound through Mathlib and the original slots alone."""
    m, n, _, _, a, b, r = spec.sizes
    size = m * n
    norm = "‖(Matrix.toEuclideanLin {}).toContinuousLinearMap‖ ≤ upper".format
    return f"""
{_OPAQUE}
example {{K : Type}} [RCLike K] (σ : Env (Val K) (plan.extra ++ inputs)) (casts : plan.Casts σ)
    (t : Site → Fin {r} → ℕ) (j : Fin {r})
    (h : code plan.solve.wires.status (t · j) = 0 → plan.Premises σ j) :
    let ρ : Env (Val K) inputs := plan.inputs σ
    {spec.statement("K")}
    let returned : Matrix (Fin {size}) (Fin {r}) K := plan.program.run σ plan.contraction.value
    let solution : Matrix (Fin {size}) (Fin {r}) K := plan.program.run σ plan.solve.value
    returned = contraction ∧
      (code plan.solve.wires.status (t · j) = 0 →
        coefficient * col solution j = col contraction j) :=
  have c := checked σ casts t j h
  ⟨c.1, c.2.2.2⟩
{_PRODUCT}
example (ρ : Env (Val ℝ) inputs) (j : Fin {r}) (z : EuclideanSpace ℝ (Fin {size}))
    (least dominance upper lo hi : ℝ) :
    {spec.statement("ℝ")}
    0 < least → 0 < dominance → (∀ i, least ≤ |diagonal i 0|) →
    (∀ i, dominance + (∑ k ∈ Finset.univ.erase i, (|block i k| + |block k i|)) / 2 ≤ |block i i|) →
    {norm("(Matrix.diagonal fun i => diagonal i 0)")} →
    {norm("block")} →
    ‖WithLp.toLp 2 (fun i => contraction i j) - Matrix.toEuclideanLin coefficient z‖ ∈
      Set.Icc lo hi →
    ∃ x : EuclideanSpace ℝ (Fin {size}),
      (∀ w, Matrix.toEuclideanLin coefficient w = WithLp.toLp 2 (fun i => contraction i j) ↔
        w = x) ∧
      ‖z - x‖ ∈ Set.Icc (lo / upper) (1 / min least dominance * hi) :=
  fun p₁ p₂ d t u v => bounded ρ j ⟨least, dominance, upper, p₁, p₂, d, t, u, v⟩ z lo hi
"""


class _Evidence:
    """The exact contraction and both budgets of one call, from its original inputs.

    The columns of the contraction are the right-hand sides of the solve, so both outputs
    share one exact action. Nothing here reads the executed shared register.
    """

    def __init__(self, spec: _Workload, inputs: tuple[np.ndarray, ...]):
        self._images: dict[int, Vector] = {}
        left, right, operand, diagonal, block = (inputs[s.index] for s in spec.slots)
        self._operand = operand
        self._contraction = self._coefficient = None
        if _finite(left) and _finite(right):
            self._contraction = Budget.dense(left).kronecker(Budget.dense(right))
            if _finite(diagonal) and _finite(block):
                self._coefficient = Budget.block_diagonal(
                    Budget.diagonal(diagonal), Budget.dense(block)
                )

    def _image(self, budget: Budget, j: int) -> Vector:
        if j not in self._images:
            self._images[j] = budget._apply(_fractions(self._operand[:, j]))
        return self._images[j]

    def _readable(self, j: int, returned: np.ndarray) -> bool:
        """A nonfinite entry of the operand withholds the bounds of its own column alone."""
        return _finite(self._operand[:, j]) and _finite(returned)

    def contraction(self, j: int, returned: np.ndarray) -> Enclosure | None:
        """The distance of a returned column to the exact contraction."""
        budget = self._contraction
        if budget is None or not self._readable(j, returned):
            return None
        exact = zip(_fractions(returned), self._image(budget, j), strict=True)
        return _error(*_root(_sum([(y - x) ** 2 for y, x in exact])))

    def solve(self, j: int, returned: np.ndarray) -> SolveErrors | None:
        """The errors against the original system. Without stability there is no bound."""
        budget, coefficient = self._contraction, self._coefficient
        if budget is None or coefficient is None or not self._readable(j, returned):
            return None
        if coefficient.stability is None or not coefficient.stability.singular_lower:
            return None
        return coefficient._column(j, self._image(budget, j), _fractions(returned))


def _each_column(
    check: Callable[[int, np.ndarray], Any],
) -> Callable[[np.ndarray], tuple[Any, ...]]:
    return lambda value: tuple(check(j, value[:, j]) for j in range(value.shape[1]))


class CheckedMixedPlan(_CheckedExecution):
    """Prove a contraction and a structured solve of it that share one register.

    `Structax.IR.MixedTensorPlan.Plan.sound` relates the frozen program to both queries.
    `Structax.IR.MixedTensorPlan.Query.transfer` bounds each returned column of the solve
    from its residual in the original system. Evidence for one output never stands in for
    the other.
    """

    __slots__ = ()
    _primitives = (
        _PRIMITIVES
        | _MOVES
        | {
            "concatenate",
            "diagonal",
            "gather",
            "gt",
            "lu",
            "matmul",
            "pivots_to_permutation",
            "solve_triangular",
            "triu",
        }
    )
    _subject = "a tensor contraction and a structured solve of it"
    _guarantee = Guarantee.BOUND

    @classmethod
    def _admits(cls, layout: InputLayout, outputs: tuple[int, ...]) -> None:
        _workload(layout)

    def _scope(self, root: int) -> tuple[str, str, tuple[str, ...]]:
        trust = "reshape and moveaxis in row-major order, status and exact rational checks"
        if root == _workload(self._layout).action:
            return "exact agreement, with no kernel premise", f"NumPy {trust}", ()
        # The bound needs none of these. Agreement of the program with the query does.
        return (
            "a nonzero diagonal and a dominant dense block for the bound, "
            "exact kernels on success for agreement",
            f"NumPy kernels, {trust}",
            (
                "exact LU of the dense block",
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
        source = _source(self._layout, self._program)
        required = _contract(_workload(self._layout))
        self._certify(_ir_contract(source, required, "bounded"), lean_root, deadline, evidence)

    @property
    def rational_entries(self) -> int:
        """The entries of both blocks, both factors, the operand and each selected output."""
        spec = _workload(self._layout)
        m, n, *_, r = spec.sizes
        read = {s.index: prod(s.shape) for s in spec.slots}
        return sum(read.values()) + len(self.outputs) * m * n * r

    def run(self, query: tuple[Query, ...], /) -> VerifiedRun:
        """Execute once. Each selected output has a bound for every successful column."""
        inputs = self._inputs(query)
        # Keep the original snapshot for both bounds even if a kernel overwrites its inputs.
        records = run(self._program, tuple(x.copy() for x in inputs), by_name("numpy"))
        plain = self._unbounded(records)
        spec = _workload(self._layout)
        evidence = _Evidence(spec, inputs)
        results, bounds = list(plain.results), list(plain.bounds)
        shape = (spec.sizes[0] * spec.sizes[1], spec.sizes[-1])
        for i in self._outputs:
            check = evidence.contraction if i == spec.action else evidence.solve
            results[i], bounds[i] = publish(
                records[i], shape, spec.operand.dtype, _each_column(check)
            )
        return VerifiedRun(tuple(results), tuple(bounds), self.fingerprint)
