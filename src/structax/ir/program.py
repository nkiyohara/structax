"""Values, instructions, regions and programs."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

from .. import kernels
from ..errors import Unsupported
from ..fields import PyTreeNode
from ..kernels.cost import Poly, Work
from ..kernels.declare import SymbolicValue
from .pretty import format_instruction, format_program, format_region


def _binary(kernel, *, reflected=False):
    """Defer to structured operands unless they expose a checked kernel value."""

    def apply(self, other):
        if isinstance(other, PyTreeNode) and not hasattr(other, "__structax_value__"):
            return NotImplemented
        return kernel(other, self) if reflected else kernel(self, other)

    return apply


@dataclass(frozen=True, eq=False)
class Value(SymbolicValue):
    """An array that an instruction will produce, known by its shape and dtype.

    Sizes are polynomials in the named sizes of the inputs, which is how cost comes out
    as a formula. `guards` are the status values that must be `OK` for this value to be
    trusted: a Cholesky factor carries the check that the factorization succeeded.
    `repeats` are the counts of the regions the value is computed in, outermost first,
    empty for a value computed once per run.

    Arithmetic, indexing with static indices, `.conj()` and `.T` on a value record
    instructions. Using a value where a Python number or truth value is needed raises
    `Unsupported`: a plan may not depend on data.
    """

    shape: tuple[Poly, ...]
    dtype: Any
    guards: tuple["Value", ...] = ()
    per_column: bool = False
    repeats: tuple[int | Poly, ...] = ()
    source: "Value | None" = field(default=None, repr=False)

    __add__ = _binary(kernels.add)
    __radd__ = _binary(kernels.add, reflected=True)
    __sub__ = _binary(kernels.sub)
    __rsub__ = _binary(kernels.sub, reflected=True)
    __mul__ = _binary(kernels.mul)
    __rmul__ = _binary(kernels.mul, reflected=True)
    __truediv__ = _binary(kernels.div)
    __rtruediv__ = _binary(kernels.div, reflected=True)
    __matmul__ = _binary(kernels.matmul)
    __rmatmul__ = _binary(kernels.matmul, reflected=True)
    __lt__ = _binary(kernels.lt)
    __le__ = _binary(kernels.le)
    __gt__ = _binary(kernels.gt)
    __ge__ = _binary(kernels.ge)
    __and__ = _binary(kernels.logical_and)
    __rand__ = _binary(kernels.logical_and, reflected=True)
    __or__ = _binary(kernels.logical_or)

    def __neg__(self):
        return kernels.neg(self)

    def __abs__(self):
        return kernels.abs(self)

    def conj(self):
        return kernels.conj(self)

    @property
    def T(self):
        return kernels.transpose(self)

    @property
    def real(self):
        return kernels.real(self)

    @property
    def imag(self):
        return kernels.imag(self)

    @property
    def ndim(self):
        return len(self.shape)

    def __invert__(self):
        return kernels.logical_not(self)

    def reshape(self, shape):
        return kernels.reshape(self, shape=tuple(shape))

    def __getitem__(self, item):
        indices = item if isinstance(item, tuple) else (item,)
        encoded = tuple(
            ("slice", i.start, i.stop, i.step) if isinstance(i, slice) else i for i in indices
        )
        return kernels.getitem(self, index=encoded)

    def __bool__(self):
        raise Unsupported("A symbolic value cannot decide a branch")

    def __int__(self):
        raise Unsupported("A symbolic value has no numeric value at planning time")

    __float__ = __index__ = __int__


def deepest_repeats(values) -> tuple:
    """The repeats of the most deeply repeated of these values."""
    return max((v.repeats for v in values), key=len, default=())


@dataclass(frozen=True)
class Instruction:
    """One operation: `outputs = op(*inputs, **static)`.

    `inputs` are values and regions; `static` holds everything else, hashable. Two
    instructions with the same `op`, `inputs` and `static` are the same instruction.
    """

    op: str
    inputs: tuple[Any, ...]
    static: tuple[tuple[str, Any], ...]
    outputs: tuple[Value, ...]
    work: Work
    safety_mask: bool = field(default=False, repr=False, compare=False)

    @property
    def outlined(self):
        """The closed program called by this instruction, if any."""
        if self.op == "subprogram":
            return dict(self.static)["body"].program
        return None

    def blocks(self):
        """Every nested block executed at this call site."""
        yield from (arg for arg in self.inputs if isinstance(arg, Region))
        if (program := self.outlined) is not None:
            yield program

    @property
    def guarded_value(self) -> Value | None:
        """Operand passed through on success, for ranking a rule's numerical work."""
        if self.op == "guard":
            return self.inputs[0]
        if self.safety_mask:
            return self.inputs[1]
        return None

    def __str__(self):
        return format_instruction(self)


@dataclass(frozen=True)
class Region:
    """A sub-program that an instruction runs zero or more times: the body of a loop or
    of a map, or a function handed to an iterative kernel.

    `params` are its formal arguments and `captures` the outer values it reads. An
    instruction that does not depend on `params` never appears in `body`: it is
    emitted outside, so the factorization behind a preconditioner is computed once,
    not once per iteration.
    `status` is the worst status of its results, returned alongside them.
    """

    params: tuple[Value, ...]
    captures: tuple[Value, ...]
    body: tuple[Instruction, ...]
    results: tuple[Value, ...]
    status: Value
    releases: tuple[tuple[Value, ...], ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(
            self, "releases", _release_schedule(self.body, (*self.results, self.status))
        )

    def __str__(self):
        return format_region(self)


@dataclass(frozen=True)
class Output:
    """What a program returns for one query: its value, its status, and what was measured."""

    value: Value | tuple[Value, ...]
    status: Value
    diagnostics: tuple[tuple[str, Value], ...] = ()

    def leaves(self) -> Iterator[Value]:
        """All SSA values retained at this result boundary."""
        yield from self.value if isinstance(self.value, tuple) else (self.value,)
        yield self.status
        yield from (v for _, v in self.diagnostics)

    def map(self, read):
        """Substitute each register without changing the result layout."""
        return Output(
            tuple(map(read, self.value)) if isinstance(self.value, tuple) else read(self.value),
            read(self.status),
            tuple((name, read(v)) for name, v in self.diagnostics),
        )


@dataclass(frozen=True)
class Program:
    """A straight-line program from input arrays to results.

    `inputs` stand for the array slots of the queries, in slot order. `results` holds
    one `Output` for each query. For dense actions, `Structax.IR.sound` relates
    the scoped arithmetic instructions and the three output edges (guard,
    status, mask) to the original query at every column. The translation into
    that fragment and the numerical finiteness observations remain external.
    A 2 × 2 block solve reads one factorization of a diagonal block and one of
    its Schur complement in five substitutions. `Structax.IR.Block.Lower.sound`
    and `Structax.IR.Block.Upper.sound` relate them to the original block system.
    A sum of two Kronecker products is applied and solved one axis at a time.
    `Structax.IR.KroneckerPencil.Action.sound` and
    `Structax.IR.KroneckerPencil.Solve.sound` relate the reshapes and products to it.
    One contraction can serve two results, its own value and a block diagonal solve.
    `Structax.IR.MixedTensorPlan.Plan.sound` relates each use to its own query.
    `Structax.IR.MixedTensorPlan.Query.transfer` encloses the error of a returned solution
    without a kernel equation, and `Structax.IR.MixedTensorPlan.Plan.compose` joins both.
    `Structax.IR.MixedTensorPlan.intermediate_alone` shows that an exact contraction
    bounds no solution.
    A diagonal solve binds a reciprocal kernel's result ahead of the inputs.
    `Structax.IR.Reciprocal.guarded_contracts` discharges the kernel premise
    from the divisor test, and `Structax.IR.Reciprocal.ne_zero` shows that the
    premise forces a nonzero divisor. `Structax.IR.MBridge.Solve.observed`
    reports the register of a successful column unmasked.
    `Structax.IR.MBridge.Solve.guarantees_of_agrees` and
    `Structax.IR.MBridge.Solve.guarantees_of_check` combine agreement with the
    rational check on the returned bits.
    For compositional verification, `Structax.IR.Relational.Program.holds_iff`
    and `Structax.IR.Relational.success_cone_read_eq` tie relational SSA
    semantics and register evaluation to `Program.run`.
    `Structax.IR.Relational.holds_eq` and `Structax.IR.Relational.success_cone`
    propagate arithmetic agreements and output status cones.
    `Structax.IR.Relational.factors_solves`,
    `Structax.IR.Relational.factors_solves_all`,
    `Structax.IR.Relational.diag_solves`,
    `Structax.IR.Relational.diag_solves_all`,
    `Structax.IR.Relational.woodbury_solves`,
    `Structax.IR.Relational.woodbury_solves_all`,
    `Structax.IR.Relational.back_direct`,
    `Structax.IR.Relational.schur_solves`,
    `Structax.IR.Relational.schur_solves_all`,
    `Structax.IR.Relational.block_diag_solves`, and
    `Structax.IR.Relational.kron_action_holds` compose local derivation
    contracts across nested operator structures.
    """

    inputs: tuple[Value, ...]
    body: tuple[Instruction, ...]
    results: tuple[Output, ...]
    # An external map may vary only some of the inputs to a column group.
    independent: "Program | None" = field(default=None, repr=False, kw_only=True)
    releases: tuple[tuple[Value, ...], ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        retained = (v for result in self.results for v in result.leaves())
        object.__setattr__(self, "releases", _release_schedule(self.body, retained))

    def __str__(self):
        return format_program(self)

    def __repr__(self):
        return (
            f"Program(inputs={len(self.inputs)}, instructions={len(self.body)}, "
            f"results={len(self.results)})"
        )

    def invariant_values(self, shared):
        """Values independent of every mapped input, including region captures."""
        fixed = {v for v, keep in zip(self.inputs, shared, strict=True) if keep}
        for ins in self.body:
            if fixed.issuperset(dependencies(ins.inputs)):
                fixed.update(ins.outputs)
        return fixed

    def output_slots(self):
        """Result registers in public, diagnostic and retained output order."""
        return tuple(v for result in self.results for v in result.leaves())

    @property
    def work(self) -> Work:
        """The total work, with an instruction inside a region counted once for each
        time the region runs; depth follows the region's sequential steps."""
        return Work.sum(instruction.work for instruction in self.body)


def instructions(body: Iterable[Instruction]) -> Iterator[Instruction]:
    """Walk live instructions including regions and shared bodies at each call site."""
    for instruction in body:
        yield instruction
        for block in instruction.blocks():
            yield from instructions(block.body)


def column_loops(program: Program | Region) -> int:
    """Count column maps, including those nested in derivative regions.

    A one-hot basis action inside a map traverses matrix columns with quadratic
    work for a dense action. Ordinary batch and block maps are not column loops.
    """

    counts = {}

    def count(block):
        # A shared body can be called exponentially often in a compact DAG.
        # Price each call, computing the count only once per unique definition.
        key = id(block)
        if key not in counts:
            counts[key] = sum(
                int(ins.op == "map" and dict(ins.static).get("column_loop", False))
                + sum(count(child) for child in ins.blocks())
                for ins in block.body
            )
        return counts[key]

    return count(program)


def dependencies(operands):
    """The enclosing SSA values read by array and region operands."""
    return tuple(
        v for part in operands for v in (part.captures if isinstance(part, Region) else (part,))
    )


def _release_schedule(body, retained):
    """Release each temporary after its last read, including reads by nested regions."""
    keep = set(retained)
    last = {}
    for index, ins in enumerate(body):
        for value in (*ins.outputs, *dependencies(ins.inputs)):
            if value not in keep:
                last[value] = index
    releases = [[] for _ in body]
    for value, index in last.items():
        releases[index].append(value)
    return tuple(map(tuple, releases))


def live(body, results, params=(), *, values_only=False):
    """The live instructions and captures, optionally following only the value of a guard."""
    needed = dict.fromkeys(results)
    live = []
    for instruction in reversed(body):
        if any(v in needed for v in instruction.outputs):
            guarded = instruction.guarded_value if values_only else None
            if guarded is None:
                live.append(instruction)
            for v in instruction.outputs:
                needed.pop(v, None)
            if guarded is None:
                needed.update(dict.fromkeys(dependencies(instruction.inputs)))
            else:
                needed[guarded] = None
    return tuple(reversed(live)), tuple(v for v in needed if v not in params)
