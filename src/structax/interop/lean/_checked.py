"""Check a closed forward program offline and execute only that program."""

import subprocess
from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass, field, replace
from hashlib import sha256
from math import isfinite, prod
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from ...api import Plan
from ...backends import by_name
from ...errors import Unsupported
from ...fields import map_leaves
from ...ir import Program, Value, run
from ...ir.layout import InputLayout, InputSlot, input_slots
from ...ir.program import Output, live
from ...kernels import CORE
from ...kernels.library import KernelRef, routine
from ...planner.report import output_keys
from ...planner.structure import separate_inputs
from ...planner.verification import CheckerUnavailable, ProofRejected
from ...queries import Query
from ...result import Diagnostics, Result
from ...serialization.plans import program_fingerprint
from ._bounds import Diagonal, VerifiedRun, validate
from ._diagonal import IMPORTS, solve_slots, solve_source
from ._manifest import BoundObligation, CertificateGap

# Keep the required type and dependencies independent of the emitted proof.
_VALIDATE = """
example : entry = ⟨FACTORS, program.eval⟩ := rfl
example : Structax.CheckedSolve.Solves entry status := checked
example : Structax.CheckedSolve.Bounds entry status := bounded

open Lean
run_cmd do
  for decl in #[``checked, ``bounded] do
    for ax in ← collectAxioms decl do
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


@dataclass(frozen=True, slots=True)
class SolveTarget:
    """Positions of all factors and the RHS in the shared input tuple."""

    output: int
    diagonals: tuple[int, ...]
    factors: tuple[int, ...]
    rhs: int
    layout: InputLayout = field(repr=False)

    def scope(self, program: Program) -> tuple[tuple[int, ...], int, Output]:
        """All original operands and every SSA leaf of this returned record."""
        return self.factors, self.rhs, program.results[self.output]


def _groups(
    program: Program, targets: tuple[SolveTarget, ...]
) -> tuple[tuple[SolveTarget, ...], ...]:
    groups: dict[tuple[tuple[int, ...], int, Output], list[SolveTarget]] = {}
    for target in targets:
        groups.setdefault(target.scope(program), []).append(target)
    return tuple(tuple(group) for group in groups.values())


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
            spec = solve_slots(root)
        except Unsupported as error:
            raise Unsupported(
                f"Output {index} has no checked diagonal solve contract. {error}"
            ) from error
        *diagonals, rhs = positions
        factors = tuple(diagonals[i] for i in spec.factors)
        targets.append(SolveTarget(index, tuple(diagonals), factors, rhs, root))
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

    def obligation(root, body):
        expected = _VALIDATE.replace("FACTORS", solve_slots(root).indices)
        return solve_source(root, body) + expected

    if not isinstance(layout.tree, tuple):
        return obligation(layout, program) + _CONFIRM

    parts = [IMPORTS]
    for group in _groups(program, targets):
        target = group[0]
        output = program.results[target.output]
        inputs = tuple(program.inputs[i] for i in (*target.diagonals, target.rhs))
        body, captures = live(program.body, tuple(output.leaves()), inputs)
        if captures:
            raise Unsupported(f"Output {target.output} depends on another query's input")
        local = Program(inputs, body, (output,))
        source = obligation(target.layout, local).removeprefix(IMPORTS)
        name = "Output" + "_".join(str(t.output) for t in group)
        parts.extend((f"namespace {name}", source, f"end {name}"))
    return "\n".join([*parts, _CONFIRM])


def bound_obligations(
    plan: Plan, declared: frozenset[str]
) -> tuple[tuple[BoundObligation, ...], tuple[CertificateGap, ...]]:
    """Export the checked execution contract separately from exact identities."""
    layout, program = plan._layout, plan._program
    paths = output_keys(layout.tree)
    try:
        if layout.backend != "numpy":
            raise Unsupported("Checked solve bounds require the NumPy backend")
        if "Structax.CheckedSolve.bounds_of_solve" not in declared:
            raise Unsupported("The Lean project lacks the solve bound theorem")
        _bindings(program)
    except Unsupported as error:
        return (), tuple(CertificateGap(i, path, str(error)) for i, path in enumerate(paths))

    obligations = []
    gaps = []
    for i, path in enumerate(paths):
        try:
            (target,) = solve_targets(layout, (i,))
            source = _proof(layout, program, (target,))
        except Unsupported as error:
            gaps.append(CertificateGap(i, path, str(error)))
            continue
        columns = solve_slots(target.layout).rhs.shape[1]
        obligations.append(BoundObligation(i, path, target.factors, target.rhs, columns, source))
    return tuple(obligations), tuple(gaps)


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

    @property
    def rational_entries(self) -> int:
        """Maximum number of solution entries checked after sharing identical outputs."""
        return sum(
            prod(solve_slots(group[0].layout).rhs.shape)
            for group in _groups(self._program, self.targets)
        )

    def run(self, query: Query | tuple[Query, ...], /) -> VerifiedRun:
        """Execute once and return both results and deterministic column bounds."""
        layout, arrays = separate_inputs(query)
        if layout != self._layout or any(type(x) is not np.ndarray for x in arrays):
            raise ValueError("The query differs from the checked NumPy solve")
        if _bindings(self._program) != self._kernels or self._digest() != self.fingerprint:
            raise ValueError("The checked program or its kernels changed")
        inputs = tuple(x.copy() for x in arrays)
        records = run(self._program, inputs, by_name("numpy"))
        if len(records) != len(self._program.results):
            raise ValueError("The checked program did not return every output")
        answers = []
        evidence = []
        diagonals = Diagonal.products(inputs, {t.factors for t in self.targets})
        checked = {}
        for group in _groups(self._program, self.targets):
            target = group[0]
            result = validate(
                diagonals[target.factors], target.rhs, inputs[target.rhs], records[target.output]
            )
            for member in group:
                checked[member.output] = result
        for i, record in enumerate(records):
            if i in checked:
                answer, bounds = checked[i]
            else:
                bounds = None
                answer = Result(
                    record.value,
                    record.status,
                    Diagnostics(**dict(record.diagnostics)),
                    _masked=True,
                    status_axes=("column",) if record.status.shape else (),
                )
            answers.append(answer)
            evidence.append(bounds)
        return VerifiedRun(tuple(answers), tuple(evidence), self.fingerprint)


class CheckedDiagonalSolve(_CheckedProgram):
    """Check and bind a NumPy diagonal solve with a matrix of right-hand sides.

    Pass a forward plan for a plain real diagonal or a product of such
    diagonals and a matching float32 or float64 RHS matrix. Set `lean_root`
    to a trusted Structax Lean project after `lake build`.
    Construction runs Lean with a timeout in seconds. A missing checker or
    unsupported program raises `Unsupported`, a rejected proof raises `ValueError`,
    and a timeout raises `TimeoutError`. No unchecked plan is returned.

    `source` contains the exact equation and conditional error theorem.
    `fingerprint` binds
    it to the program, core kernels and toolchain. Use `results(query)` to run
    new values of the same layout. This path checks each successful column again
    using exact rationals on the returned bits. Use `run(query)` to retain the
    resulting error bounds. It does not certify floating-point
    kernels, diagnostic estimates or derivatives. After loading a saved plan,
    construct a new checked solve.
    """

    __slots__ = ()

    def __init__(self, plan: Plan, *, lean_root: str | Path, timeout: float = 120):
        solve_slots(plan._layout)
        super().__init__(plan._layout, plan._program, (0,), lean_root=lean_root, timeout=timeout)

    def results(self, query: Query, /) -> Result[np.ndarray]:
        """Run the checked SSA. Invalid columns return UNRESOLVED and NaN."""
        (answer,) = self.run(query).results
        return answer
