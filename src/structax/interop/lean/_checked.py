"""Check a closed forward program offline and execute only that program."""

import subprocess
from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass, field, replace
from fractions import Fraction
from hashlib import sha256
from math import isfinite
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from ...api import Plan
from ...backends import by_name
from ...checks import tolerance
from ...errors import Unsupported
from ...fields import map_leaves
from ...ir import Program, Value, run
from ...ir.layout import InputLayout, InputSlot, input_slots
from ...ir.program import live
from ...kernels import CORE
from ...kernels.library import KernelRef, routine
from ...planner.structure import separate_inputs
from ...planner.verification import CheckerUnavailable, ProofRejected
from ...queries import Query
from ...result import Diagnostics, Result, Status
from ...serialization.plans import program_fingerprint
from ._diagonal import IMPORTS, solve_slots, solve_source

# Keep the required type and dependencies independent of the emitted proof.
_VALIDATE = """
example : Structax.CheckedSolve.Solves entry status := checked

open Lean
run_cmd do
  for ax in ← collectAxioms ``checked do
    unless #[``propext, ``Classical.choice, ``Quot.sound].contains ax do
      throwError "unexpected dependency {ax}"
"""

_CONFIRM = """
run_cmd IO.println s!"checked with Lean {Lean.versionString}"
"""


class CheckerProtocolError(ValueError):
    """The checker did not confirm the pinned toolchain and dependency audit."""


def _check(source: str, root: Path, timeout: float) -> str:
    if not (root / "Structax/CheckedSolve.lean").is_file():
        raise CheckerUnavailable("Expected a built Structax Lean project at lean_root")
    try:
        version = (root / "lean-toolchain").read_text().strip().split(":v")[-1]
    except OSError as error:
        raise CheckerUnavailable("Cannot read the Lean toolchain at lean_root") from error
    with TemporaryDirectory() as directory:
        path = Path(directory) / "Check.lean"
        path.write_text(source, encoding="utf-8")
        try:
            result = subprocess.run(
                ["lake", "env", "lean", "-DwarningAsError=true", str(path)],
                cwd=root,
                text=True,
                capture_output=True,
                timeout=timeout,
            )
        except OSError as error:
            raise CheckerUnavailable("Checking a solve requires Lake and Lean") from error
        except subprocess.TimeoutExpired as error:
            raise TimeoutError("Lean verification timed out") from error
    ready = f"ready with Lean {version}"
    expected = [ready, f"checked with Lean {version}"]
    messages = result.stdout.strip().splitlines()
    if result.returncode or messages != expected or result.stderr:
        log = (result.stdout + result.stderr).replace(str(path), "Check.lean")
        if result.returncode == 1 and ready in messages:
            raise ProofRejected(f"Lean verification failed\n{log}")
        raise CheckerProtocolError(f"Missing Lean kernel and dependency confirmation\n{log}")
    return version


# Only side-effect-free arithmetic used by the value, status and scaled norm paths.
# Native callbacks and extra instructions are outside the trusted interpreter.
_PRIMITIVES = frozenset(
    {
        "abs",
        "add",
        "all",
        "check",
        "constant",
        "div",
        "eq",
        "frexp",
        "getitem",
        "guard",
        "isfinite",
        "ldexp",
        "le",
        "logical_and",
        "max",
        "maximum",
        "mul",
        "ne",
        "neg",
        "sqrt",
        "sub",
        "sum_squares",
        "where",
        "zeros",
    }
)


def _bindings(program):
    """Reject substitutions, callback execution and region boundaries before lowering."""
    backend = by_name("numpy")
    defined = set(program.inputs)
    if len(defined) != len(program.inputs):
        raise Unsupported("Program input slots must be distinct")
    functions = {}
    for ins in program.body:
        op = ins.op
        spec = CORE.specs.get(op)
        if (
            op not in _PRIMITIVES
            or spec is None
            or spec.body is not None
            or spec.region
            or type(op) not in (str, KernelRef)
            or isinstance(op, KernelRef)
            and op.spec is not spec
            or any(type(x) is not Value or x not in defined for x in ins.inputs)
        ):
            raise Unsupported(f"Only closed core array operations are supported, found {op}")
        fn = routine(backend, op)
        if fn is not backend.kernels[op]:
            raise Unsupported(f"Unexpected implementation of {op}")
        functions[str(op)] = fn
        for value in ins.outputs:
            if value in defined or not set(value.guards) <= defined:
                raise Unsupported("Malformed SSA definition or guard")
            defined.add(value)
    if any(v not in defined for record in program.results for v in record.leaves()):
        raise ValueError("The checked program changed or contains an unbound result")
    return tuple(functions.items())


def _rational_column(diagonal, norm, rhs, answer, threshold):
    """Check ||Dx-b|| ≤ τ (||D|| ||x|| + ||b||) exactly, without a rounded square root."""
    u = tuple(Fraction(float(x)) for x in answer)
    v = tuple(Fraction(float(x)) for x in rhs)
    residual = sum((d * x - y) ** 2 for d, x, y in zip(diagonal, u, v, strict=True))
    a = norm**2 * sum(x * x for x in u)
    b = sum(y * y for y in v)
    excess = residual - threshold**2 * (a + b)
    return excess <= 0 or excess**2 <= 4 * threshold**4 * a * b


def _validate(d, b, record):
    """Conservatively invalidate a column when the returned bits fail the contract."""
    value, status = record.value.copy(), record.status.copy()
    if (
        value.shape != b.shape
        or status.shape != b.shape[1:]
        or value.dtype != b.dtype
        or status.dtype != np.dtype("int32")
    ):
        raise ValueError("Unexpected checked solve output type or shape")
    valid = np.isfinite(d).all() and np.all(d != 0)
    diagonal = tuple(Fraction(float(x)) for x in d) if valid else ()
    norm = max(map(abs, diagonal), default=Fraction(0))
    threshold = Fraction(float(tolerance(len(d), d.dtype)))
    for j in np.flatnonzero(status == Status.OK):
        if not (
            valid
            and np.isfinite(b[:, j]).all()
            and np.isfinite(value[:, j]).all()
            and _rational_column(diagonal, norm, b[:, j], value[:, j], threshold)
        ):
            status[j] = Status.UNRESOLVED
    value[:, status != Status.OK] = np.nan
    rejected = (record.status == Status.OK) & (status != Status.OK)
    metrics = {name: np.where(rejected, np.nan, metric) for name, metric in record.diagnostics}
    return Result(
        value,
        status,
        Diagnostics(
            backward_error=metrics["backward_error"],
            residual_norm=metrics["residual_norm"],
            rhs_norm=metrics["rhs_norm"],
        ),
        _masked=True,
        status_axes=("column",),
    )


@dataclass(frozen=True, slots=True)
class SolveTarget:
    """Positions of one diagonal and RHS in the shared input tuple."""

    output: int
    diagonal: int
    rhs: int
    layout: InputLayout = field(repr=False)


def solve_targets(layout: InputLayout, outputs: Iterable[int] | None) -> tuple[SolveTarget, ...]:
    """Keep global input identities even when an earlier output used the RHS first."""
    roots = layout.tree if isinstance(layout.tree, tuple) else (layout.tree,)
    if not all(isinstance(root, Query) for root in roots):
        raise Unsupported("Expected a query or a flat tuple of queries")
    try:
        requested = tuple(range(len(roots))) if outputs is None else tuple(outputs)
    except TypeError as error:
        raise ValueError("outputs must be an iterable of query indices") from error
    if (
        not requested
        or any(
            isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < len(roots)
            for i in requested
        )
        or len(set(requested)) != len(requested)
    ):
        raise ValueError("outputs must contain distinct, in-range query indices")
    targets = []
    for index in sorted(map(int, requested)):
        positions: dict[int, int] = {}

        def local(_, value):
            if not isinstance(value, InputSlot):
                return value
            return replace(value, index=positions.setdefault(value.index, len(positions)))

        root = InputLayout(map_leaves(roots[index], local), layout.backend)
        try:
            solve_slots(root)
        except Unsupported as error:
            raise Unsupported(
                f"Output {index} has no checked diagonal solve contract. {error}"
            ) from error
        diagonal, rhs = positions
        targets.append(SolveTarget(index, diagonal, rhs, root))
    return tuple(targets)


def _proof(layout: InputLayout, program: Program, targets: tuple[SolveTarget, ...]) -> str:
    """Project live definitions for proof only. Execution keeps the entire shared program."""
    slots = input_slots(layout)
    count = len(layout.tree) if isinstance(layout.tree, tuple) else 1
    if len(program.inputs) != len(slots) or len(program.results) != count:
        raise Unsupported("Expected one result per query and one input per slot")
    for i, (slot, value) in enumerate(zip(slots, program.inputs, strict=True)):
        if (
            slot.index != i
            or slot.shape != tuple(map(int, value.shape))
            or slot.dtype != value.dtype
        ):
            raise Unsupported("Program input binding differs from the query")
    if not isinstance(layout.tree, tuple):
        return solve_source(layout, program) + _VALIDATE + _CONFIRM

    parts = [IMPORTS]
    for target in targets:
        output = program.results[target.output]
        inputs = (program.inputs[target.diagonal], program.inputs[target.rhs])
        body, captures = live(program.body, tuple(output.leaves()), inputs)
        if captures:
            raise Unsupported(f"Output {target.output} depends on another query's input")
        local = Program(inputs, body, (output,))
        source = solve_source(target.layout, local).removeprefix(IMPORTS)
        name = f"Output{target.output}"
        parts.extend((f"namespace {name}", source, _VALIDATE, f"end {name}"))
    return "\n".join([*parts, _CONFIRM])


@dataclass(frozen=True, slots=True, init=False)
class _CheckedProgram:
    """One frozen execution, with an independent obligation for each selected output."""

    targets: tuple[SolveTarget, ...]
    source: str = field(repr=False)
    lean_version: str
    fingerprint: str
    _layout: InputLayout = field(repr=False)
    _program: Program = field(repr=False)
    _kernels: tuple[tuple[str, Callable], ...] = field(repr=False)

    def __init__(
        self,
        layout: InputLayout,
        program: Program,
        outputs: tuple[int, ...],
        *,
        lean_root: str | Path,
        timeout: float,
    ):
        if not isfinite(timeout) or timeout <= 0:
            raise ValueError("Lean timeout must be finite and positive")
        start = monotonic()
        layout = deepcopy(layout)
        program = replace(deepcopy(program))
        targets = solve_targets(layout, outputs)
        functions = _bindings(program)
        source = _proof(layout, program, targets)
        remaining = timeout - (monotonic() - start)
        if remaining <= 0:
            raise TimeoutError("Lean verification timed out while preparing the proof")
        version = _check(source, Path(lean_root), remaining)
        object.__setattr__(self, "targets", targets)
        object.__setattr__(self, "_layout", layout)
        object.__setattr__(self, "_program", program)
        object.__setattr__(self, "_kernels", functions)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "lean_version", version)
        object.__setattr__(self, "fingerprint", self._digest())

    def _digest(self):
        parts = (
            self.lean_version,
            CORE.fingerprint,
            repr(self.targets),
            program_fingerprint(self._program, layout=self._layout),
            self.source,
        )
        return sha256("\0".join(parts).encode()).hexdigest()

    def __reduce__(self):
        raise TypeError("Save the original plan and check it again after loading")

    def answers(self, query: Query | tuple[Query, ...]) -> tuple[Result, ...]:
        layout, arrays = separate_inputs(query)
        if layout != self._layout or any(type(x) is not np.ndarray for x in arrays):
            raise ValueError("The query differs from the checked NumPy solve")
        if _bindings(self._program) != self._kernels or self._digest() != self.fingerprint:
            raise ValueError("The checked program or its kernels changed")
        inputs = tuple(x.copy() for x in arrays)
        records = run(self._program, inputs, by_name("numpy"))
        answers = []
        selected = {t.output: t for t in self.targets}
        for i, record in enumerate(records):
            if i in selected:
                target = selected[i]
                answer = _validate(inputs[target.diagonal], inputs[target.rhs], record)
            else:
                answer = Result(
                    record.value,
                    record.status,
                    Diagnostics(**dict(record.diagnostics)),
                    _masked=True,
                    status_axes=("column",) if record.status.shape else (),
                )
            answers.append(answer)
        return tuple(answers)


class CheckedDiagonalSolve(_CheckedProgram):
    """Check and bind a NumPy diagonal solve with a matrix of right-hand sides.

    Pass a forward plan for a plain real diagonal and matching float32 or float64
    matrix. Set `lean_root` to a trusted Structax Lean project after `lake build`.
    Construction runs Lean with a timeout in seconds. A missing checker or
    unsupported program raises `Unsupported`, a rejected proof raises `ValueError`,
    and a timeout raises `TimeoutError`. No unchecked plan is returned.

    `source` is the exact-arithmetic theorem submitted to Lean. `fingerprint` binds
    it to the program, core kernels and toolchain. Use `results(query)` to run
    new values of the same layout. This path checks each successful column again
    using exact rationals on the returned bits. It does not certify floating-point
    kernels, diagnostic estimates or derivatives. After loading a saved plan,
    construct a new checked solve.
    """

    __slots__ = ()

    def __init__(self, plan: Plan, *, lean_root: str | Path, timeout: float = 120):
        solve_slots(plan._layout)
        super().__init__(plan._layout, plan._program, (0,), lean_root=lean_root, timeout=timeout)

    def results(self, query: Query, /) -> Result[np.ndarray]:
        """Run the checked SSA. Invalid columns return UNRESOLVED and NaN."""
        (answer,) = self.answers(query)
        return answer
