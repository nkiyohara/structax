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
from typing import ClassVar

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
from ...queries import DiagonalEntries, Query
from ...result import Diagnostics, Result
from ...serialization.plans import program_fingerprint
from ._bounds import Diagonal, VerifiedRun, validate
from ._diagonal import IMPORTS, SolveInputs, solve_slots, solve_source
from ._manifest import BoundObligation, CertificateGap, ProductObligation
from ._observations import Observations, steps
from ._product import ProductInputs, Step, product_slots, product_source

# Keep the required type and dependencies independent of the emitted proof.
_SOLVE = """
example : entry = ⟨FACTORS, program.eval⟩ := rfl
example : Structax.CheckedSolve.Solves entry status := checked
example : Structax.CheckedSolve.Bounds entry status := bounded
"""

_PRODUCT = """
example : query = FACTORS := rfl
example : program = TERM := rfl
example : Structax.CheckedProduct.Implements query program status := checked
example : Structax.CheckedProduct.Bounds query program status := bounded
"""


def _audit(*declarations: str) -> str:
    """Apply one dependency policy to every checked execution contract."""
    names = ", ".join(f"``{decl}" for decl in declarations)
    return f"""
open Lean
run_cmd do
  for decl in #[{names}] do
    for ax in ← collectAxioms decl do
      unless #[``propext, ``Classical.choice, ``Quot.sound].contains ax do
        throwError "unexpected dependency {{ax}}"
"""


_CONFIRM = """
run_cmd IO.println s!"checked with Lean {Lean.versionString}"
"""


class CheckerProtocolError(ValueError):
    """The checker did not confirm the pinned toolchain and dependency audit."""


def _check(source: str, root: Path, timeout: float) -> str:
    if not (root / "Structax.lean").is_file():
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
            raise CheckerUnavailable("Checking a program requires Lake and Lean") from error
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


def _bindings(program: Program, primitives: frozenset[str] = _PRIMITIVES):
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
            op not in primitives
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


def _result(
    value: np.ndarray | tuple[np.ndarray, ...], status: np.ndarray, diagnostics: Diagnostics
) -> Result:
    """Preserve the kernel's own diagnostics and per-column failure mask."""
    return Result(
        value,
        status,
        diagnostics,
        _masked=True,
        status_axes=("column",) if status.shape else (),
    )


@dataclass(frozen=True, slots=True)
class Target:
    """A local query and the identities of its inputs in the shared execution."""

    output: int
    inputs: tuple[int, ...]
    spec: SolveInputs | ProductInputs
    layout: InputLayout = field(repr=False)

    @property
    def factors(self) -> tuple[int, ...]:
        return tuple(self.inputs[i] for i in self.spec.factors)


def _groups(program: Program, targets: tuple[Target, ...]) -> tuple[tuple[Target, ...], ...]:
    groups: dict[tuple[tuple[int, ...], SolveInputs | ProductInputs, Output], list[Target]] = {}
    for target in targets:
        key = target.inputs, target.spec, program.results[target.output]
        groups.setdefault(key, []).append(target)
    return tuple(tuple(group) for group in groups.values())


def checked_targets(layout: InputLayout, outputs: Iterable[int] | None) -> tuple[Target, ...]:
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
        product = type(root.tree) is DiagonalEntries
        try:
            spec = product_slots(root) if product else solve_slots(root)
        except Unsupported as error:
            kind = "product" if product else "solve"
            raise Unsupported(
                f"Output {index} has no checked diagonal {kind} contract. {error}"
            ) from error
        targets.append(Target(index, tuple(positions), spec, root))
    return tuple(targets)


@dataclass(frozen=True, slots=True)
class _Proof:
    source: str
    products: tuple[tuple[int, Step], ...]


def _proof(layout: InputLayout, program: Program, targets: tuple[Target, ...]) -> _Proof:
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

    parts = [IMPORTS]
    products = []
    for group in _groups(program, targets):
        target = group[0]
        output = program.results[target.output]
        inputs = tuple(program.inputs[i] for i in target.inputs)
        body, captures = live(program.body, tuple(output.leaves()), inputs)
        if captures:
            raise Unsupported(f"Output {target.output} depends on another query's input")
        local = Program(inputs, body, (output,))
        if isinstance(target.spec, SolveInputs):
            source = solve_source(target.layout, local)
            required = _SOLVE.replace("FACTORS", target.spec.indices)
        else:
            query = target.spec.query(target.inputs)
            source, step = product_source(query, local, program)
            required = _PRODUCT.replace("FACTORS", query).replace("TERM", step.term())
            products.append((target.output, step))
        checked = source.removeprefix(IMPORTS) + required + _audit("checked", "bounded")
        if isinstance(layout.tree, tuple):
            name = "Output" + "_".join(str(t.output) for t in group)
            parts.extend((f"namespace {name}", checked, f"end {name}"))
        else:
            parts.append(checked)
    return _Proof("\n".join([*parts, _CONFIRM]), tuple(products))


def bound_obligations(
    plan: Plan, declared: frozenset[str]
) -> tuple[tuple[BoundObligation | ProductObligation, ...], tuple[CertificateGap, ...]]:
    """Export the checked execution contract separately from exact identities."""
    layout, program = plan._layout, plan._program
    paths = output_keys(layout.tree)
    try:
        if layout.backend != "numpy":
            raise Unsupported("Checked bounds require the NumPy backend")
        _bindings(program)
    except Unsupported as error:
        return (), tuple(CertificateGap(i, path, str(error)) for i, path in enumerate(paths))

    obligations: list[BoundObligation | ProductObligation] = []
    gaps = []
    for i, path in enumerate(paths):
        try:
            (target,) = checked_targets(layout, (i,))
            if isinstance(target.spec, ProductInputs):
                if "Structax.CheckedProduct.bounds_of_product" not in declared:
                    raise Unsupported("The Lean project lacks the product bound theorem")
                if not plan._assembled.graph.verify_residuals:
                    raise Unsupported("Checked products require runtime checks")
            elif "Structax.CheckedSolve.bounds_of_solve" not in declared:
                raise Unsupported("The Lean project lacks the solve bound theorem")
            proof = _proof(layout, program, (target,))
        except Unsupported as error:
            gaps.append(CertificateGap(i, path, str(error)))
            continue
        if isinstance(target.spec, SolveInputs):
            rhs = target.inputs[target.spec.rhs.index]
            columns = target.spec.rhs.shape[1]
            obligations.append(BoundObligation(i, path, target.factors, rhs, columns, proof.source))
        else:
            ((_, root),) = proof.products
            ids = tuple(sorted(s.index for s in steps((root,)) if s.operation != "input"))
            obligations.append(
                ProductObligation(i, path, target.factors, target.spec.inverse, ids, proof.source)
            )
    return tuple(obligations), tuple(gaps)


@dataclass(frozen=True, slots=True, init=False)
class _CheckedExecution:
    """Freeze once before lowering. Recheck the same binding before each execution."""

    _primitives: ClassVar[frozenset[str]]
    source: str = field(repr=False)
    lean_version: str
    fingerprint: str
    _layout: InputLayout = field(repr=False)
    _program: Program = field(repr=False)
    _kernels: tuple[tuple[str, Callable], ...] = field(repr=False)

    def _freeze(self, layout: InputLayout, program: Program, timeout: float) -> float:
        if not isfinite(timeout) or timeout <= 0:
            raise ValueError("Lean timeout must be finite and positive")
        deadline = monotonic() + timeout
        frozen = replace(deepcopy(program))
        object.__setattr__(self, "_layout", deepcopy(layout))
        object.__setattr__(self, "_program", frozen)
        object.__setattr__(self, "_kernels", _bindings(frozen, self._primitives))
        return deadline

    def _certify(self, source: str, lean_root: str | Path, deadline: float) -> None:
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("Lean verification timed out while preparing the proof")
        version = _check(source, Path(lean_root), remaining)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "lean_version", version)
        object.__setattr__(self, "fingerprint", self._digest())

    def _witnesses(self) -> tuple[str, ...]:
        return ()

    def _digest(self):
        parts = (
            self.lean_version,
            CORE.fingerprint,
            *self._witnesses(),
            program_fingerprint(self._program, layout=self._layout),
            self.source,
        )
        return sha256("\0".join(parts).encode()).hexdigest()

    def _inputs(self, query: Query | tuple[Query, ...]) -> tuple[np.ndarray, ...]:
        layout, arrays = separate_inputs(query)
        if layout != self._layout or any(type(x) is not np.ndarray for x in arrays):
            raise ValueError("The query differs from the checked NumPy program")
        if (
            _bindings(self._program, self._primitives) != self._kernels
            or self._digest() != self.fingerprint
        ):
            raise ValueError("The checked program or its kernels changed")
        return tuple(x.copy() for x in arrays)

    def __reduce__(self):
        raise TypeError("Save the original plan and check it again after loading")


@dataclass(frozen=True, slots=True, init=False)
class _CheckedProgram(_CheckedExecution):
    """One frozen execution with a conditional bound for each selected output."""

    _primitives = _PRIMITIVES
    targets: tuple[Target, ...]
    _products: tuple[tuple[int, Step], ...] = field(repr=False)

    def __init__(
        self,
        layout: InputLayout,
        program: Program,
        outputs: tuple[int, ...],
        *,
        lean_root: str | Path,
        timeout: float,
    ):
        deadline = self._freeze(layout, program, timeout)
        targets = checked_targets(self._layout, outputs)
        proof = _proof(self._layout, self._program, targets)
        object.__setattr__(self, "targets", targets)
        object.__setattr__(self, "_products", proof.products)
        self._certify(proof.source, lean_root, deadline)

    def _witnesses(self) -> tuple[str, ...]:
        return repr(self.targets), repr(self._products)

    @property
    def rational_entries(self) -> int:
        """Solution entries plus distinct product inputs and arithmetic results."""
        solves = sum(
            prod(group[0].spec.rhs.shape)
            for group in _groups(self._program, self.targets)
            if isinstance(group[0].spec, SolveInputs)
        )
        observed = steps(step for _, step in self._products)
        return solves + sum(
            int(
                (
                    self._program.inputs[s.index]
                    if s.operation == "input"
                    else self._program.body[s.index].outputs[0]
                ).shape[0]
            )
            for s in observed
        )

    def run(self, query: Query | tuple[Query, ...], /) -> VerifiedRun:
        """Execute once and return results and deterministic bounds."""
        inputs = self._inputs(query)
        products = dict(self._products)
        backend = by_name("numpy")
        observations = Observations(self._program, inputs, tuple(products.values()))
        if products:
            records = run(self._program, inputs, backend, observe=observations.observe)
        else:
            records = run(self._program, inputs, backend)
        if len(records) != len(self._program.results):
            raise ValueError("The checked program did not return every output")
        answers = []
        evidence = []
        uses = {t.factors for t in self.targets if isinstance(t.spec, SolveInputs)}
        diagonals = Diagonal.products(inputs, uses)
        checked = {}
        for group in _groups(self._program, self.targets):
            target = group[0]
            record = records[target.output]
            if isinstance(target.spec, SolveInputs):
                rhs = target.inputs[target.spec.rhs.index]
                result = validate(diagonals[target.factors], rhs, inputs[rhs], record)
            else:
                result = observations.validate(products[target.output], record)
            for member in group:
                checked[member.output] = result
        for i, record in enumerate(records):
            if i in checked:
                answer, bounds = checked[i]
            else:
                bounds = None
                answer = _result(
                    record.value, record.status, Diagnostics(**dict(record.diagnostics))
                )
            answers.append(answer)
            evidence.append(bounds)
        return VerifiedRun(tuple(answers), tuple(evidence), self.fingerprint)


class CheckedPlan(_CheckedProgram):
    """Verify an existing NumPy plan, including after deserialization.

    Supply a trusted, built Lean project at `lean_root`. Verification must
    finish within `timeout` seconds. Every output requires a conditional
    guarantee unless `outputs` selects a nonempty subset of a flat tuple.
    Admitted operations are real diagonal solves with matrix RHS and main
    diagonals of products of real diagonals and their inverses. The entire
    program must use supported core kernels and retain its runtime checks.
    No alternative plan is considered. Use `run(query)` to recheck the values
    and retrieve a `VerifiedRun` on every execution.
    """

    __slots__ = ()

    def __init__(
        self,
        plan: Plan,
        *,
        lean_root: str | Path,
        outputs: Iterable[int] | None = None,
        timeout: float = 120,
    ):
        if not plan._assembled.graph.verify_residuals:
            raise Unsupported("Checked execution requires runtime checks")
        indices = tuple(t.output for t in checked_targets(plan._layout, outputs))
        super().__init__(plan._layout, plan._program, indices, lean_root=lean_root, timeout=timeout)


class CheckedDiagonalSolve(CheckedPlan):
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
        super().__init__(plan, lean_root=lean_root, timeout=timeout)

    def results(self, query: Query, /) -> Result[np.ndarray]:
        """Run the checked SSA. Invalid columns return UNRESOLVED and NaN."""
        (answer,) = self.run(query).results
        return answer
