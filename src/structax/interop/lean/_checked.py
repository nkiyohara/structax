"""Check a closed forward program offline and execute only that program."""

import json
import os
import re
import subprocess
from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass, field, replace
from hashlib import sha256
from math import isfinite, prod
from numbers import Integral, Real
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Any, ClassVar, TypeVar

import numpy as np

from ...api import Plan
from ...backends import by_name
from ...certification.guarantees import Claim, Guarantee, TcbTier, describe
from ...errors import Unsupported
from ...fields import array_leaves, map_leaves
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
from ._kernel import _all_live
from ._manifest import BoundObligation, CertificateGap, ProductObligation
from ._observations import Observations, steps
from ._product import ProductInputs, Step, product_slots, product_source

# Keep the required type and dependencies independent of the emitted proof.
# The frozen specification must also follow through Structax.IR.MBridge, from
# the status half of the contract and the reciprocal kernel identification.
# Structax.TightDiagonalBounds adds row-wise consequences and replaces neither.
# Its statements take any program of the right type. Compare their arguments
# without unfolding the statements, so that a wrong program is a type mismatch. Lean
# would otherwise compare the norms inside and can stop at its resource limit.
_SOLVE = """
example : entry = ⟨FACTORS, program.eval⟩ := rfl
example : Structax.CheckedSolve.Solves entry status := checked
example : Structax.CheckedSolve.Bounds entry status := bounded
example : Structax.CheckedSolve.Bounds entry status :=
  Structax.IR.MBridge.solve_bounds (Structax.IR.MBridge.Solve.Accepts.of_solves checked) kernel
example : Structax.TightDiagonalBounds.SolveBounds entry status := by with_reducible exact tight
"""

_PRODUCT = """
example : query = FACTORS := rfl
example : program = TERM := rfl
example : Structax.CheckedProduct.Implements query program status := checked
example : Structax.CheckedProduct.Bounds query program status := bounded
example : Structax.CheckedProduct.Bounds query program status :=
  Structax.IR.MBridge.product_bounds checked
example : Structax.TightDiagonalBounds.ProductBounds query program.read program.budget status :=
  by with_reducible exact tight
"""

# A Lean tree must provide the frozen implication, its bridge and the row-wise bounds.
_BRIDGES = {
    "solve": (
        "Structax.CheckedSolve.bounds_of_solve",
        "Structax.IR.MBridge.solve_bounds",
        "Structax.TightDiagonalBounds.of_solve",
    ),
    "product": (
        "Structax.CheckedProduct.bounds_of_product",
        "Structax.IR.MBridge.product_bounds",
        "Structax.TightDiagonalBounds.of_product",
    ),
}


_ALLOWED_AXIOMS = ("propext", "Classical.choice", "Quot.sound")


def _audit(*declarations: str) -> str:
    """Apply one dependency policy to every checked execution contract."""
    axioms = ", ".join(f"``{ax}" for ax in _ALLOWED_AXIOMS)
    names = ", ".join(f"``{decl}" for decl in declarations)
    return f"""
open Lean
run_cmd do
  for decl in #[{names}] do
    unless (← getEnv).find? decl matches some (.thmInfo _) do
      throwError "expected theorem {{decl}}"
    for ax in ← collectAxioms decl do
      unless #[{axioms}].contains ax do
        throwError "unexpected dependency {{ax}}"
"""


_CONFIRM = """
run_cmd IO.println s!"checked with Lean {Lean.versionString}"
"""


def _ir_contract(source: str, required: str, *also: str) -> str:
    """Check the separately stated consumer before auditing the IR theorem and any others."""
    return source + required + _audit("checked", *also) + _CONFIRM


class CheckerProtocolError(ValueError):
    """The checker did not confirm the pinned toolchain and dependency audit."""


@dataclass(frozen=True, slots=True)
class _Environment:
    root: Path
    toolchain: str
    mathlib_revision: str
    allowed_axioms: tuple[str, ...]
    mathlib: Path

    @property
    def version(self) -> str:
        return self.toolchain.split(":v")[-1]


def _environment(root: Path) -> _Environment:
    """Read the trusted project's pins afresh, including on every reload."""
    try:
        toolchain = (root / "lean-toolchain").read_text(encoding="utf-8").strip()
        manifest = json.loads((root / "lake-manifest.json").read_bytes())
        mathlib = root / manifest["packagesDir"] / "mathlib"
        (revision,) = (p["rev"] for p in manifest["packages"] if p["name"] == "mathlib")
        if not toolchain or not re.fullmatch("[0-9a-f]{40}", revision):
            raise ValueError("Invalid Lean or Mathlib pin")
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise CheckerUnavailable("Cannot read Lean and Mathlib pins at lean_root") from error
    return _Environment(root, toolchain, revision, _ALLOWED_AXIOMS, mathlib)


def _deadline(timeout: object) -> float:
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, Real)
        or not isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError("Lean timeout must be finite and positive")
    return monotonic() + float(timeout)


_Binding = TypeVar("_Binding")


def _verified_replay(
    source: str, lean_root: str | Path, deadline: float, bind: Callable[[_Environment], _Binding]
) -> _Binding:
    """Prepare the binding with the exact pins used for Lean and release it only on success."""
    environment = _environment(Path(lean_root).resolve())
    binding = bind(environment)
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError("Lean verification timed out while preparing the proof")
    _check(source, environment, remaining)
    # A final read may veto the check but never selects the pins used to verify it.
    if _environment(environment.root) != environment:
        raise CheckerProtocolError("Verification environment changed during checking")
    return binding


def _check(source: str, environment: _Environment, timeout: float) -> None:
    """Use the same pins for the checker process, its responses and the saved binding."""
    deadline = monotonic() + timeout
    if not (environment.root / "Structax.lean").is_file():
        raise CheckerUnavailable("Expected a built Structax Lean project at lean_root")
    version = environment.version
    with TemporaryDirectory() as directory:
        path = Path(directory) / "Check.lean"
        path.write_text(source, encoding="utf-8")
        try:
            result = subprocess.run(
                ["lake", "env", "lean", "-DwarningAsError=true", str(path)],
                cwd=environment.root,
                env={**os.environ, "ELAN_TOOLCHAIN": environment.toolchain},
                text=True,
                capture_output=True,
                timeout=timeout,
            )
        except OSError as error:
            raise CheckerUnavailable("Checking a program requires Lake and Lean") from error
        except subprocess.TimeoutExpired as error:
            raise TimeoutError("Lean verification timed out") from error
    ready = f"ready with Lean {version}"
    expected = f"{ready}\nchecked with Lean {version}\n"
    messages = result.stdout.strip().splitlines()
    if result.returncode or result.stdout != expected or result.stderr:
        log = (result.stdout + result.stderr).replace(str(path), "Check.lean")
        # Lean's own resource limit gives no verdict on the proof, unlike a failed goal.
        if ready in messages and re.search(r"\(deterministic\) timeout|deterministic timeout", log):
            raise TimeoutError(f"Lean stopped at its own resource limit\n{log}")
        if result.returncode == 1 and ready in messages:
            raise ProofRejected(f"Lean verification failed\n{log}")
        raise CheckerProtocolError(f"Missing Lean kernel and dependency confirmation\n{log}")
    # A manifest alone does not identify a stale checkout in a built project.
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=environment.mathlib,
            text=True,
            capture_output=True,
            check=True,
            timeout=deadline - monotonic(),
        ).stdout.strip()
    except subprocess.TimeoutExpired as error:
        raise TimeoutError("Mathlib revision check timed out") from error
    except (OSError, subprocess.CalledProcessError) as error:
        raise CheckerUnavailable("Cannot verify the Mathlib checkout") from error
    if revision != environment.mathlib_revision:
        raise CheckerProtocolError("Mathlib checkout differs from the pinned revision")


# Only side-effect-free arithmetic used by the value, status and scaled norm paths.
# Native callbacks and extra instructions are outside the trusted interpreter.
_PRIMITIVES = frozenset(
    {
        "abs",
        "add",
        "all",
        "backward_error_metrics",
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
        if not ins.outputs:
            raise Unsupported("Malformed SSA instruction without a result")
        for value in ins.outputs:
            if value in defined or not set(value.guards) <= defined:
                raise Unsupported("Malformed SSA definition or guard")
            defined.add(value)
    if any(v not in defined for record in program.results for v in record.leaves()):
        raise ValueError("The checked program changed or contains an unbound result")
    return tuple(functions.items())


def require_live(program: Program) -> None:
    """A proof may read only what an output needs, but every call runs each instruction.

    A lowering that reads the whole program refuses dead code itself, as `Graph.close` does.
    """
    if not _all_live(program):
        raise Unsupported("Every instruction of a checked program must feed one of its results")


def _result(
    value: np.ndarray | tuple[np.ndarray, ...], status: np.ndarray, diagnostics: Diagnostics
) -> Result[Any]:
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


def _queries(layout: InputLayout) -> tuple[Any, ...]:
    return layout.tree if isinstance(layout.tree, tuple) else (layout.tree,)


def checked_slots(layout: InputLayout) -> tuple[InputSlot, ...]:
    """The input slots in order. A changed layout may spell an index in any way or reuse it."""
    found: dict[int, InputSlot] = {}
    for slot in array_leaves(layout.tree):
        if isinstance(slot, InputSlot) and (
            type(slot) is not InputSlot
            or type(slot.index) is not int
            or type(slot.shape) is not tuple
            or any(type(size) is not int for size in slot.shape)
            or found.setdefault(slot.index, slot) != slot
        ):
            raise Unsupported("Expected distinct input slots of fixed shape")
    if set(found) != set(range(len(found))):
        raise Unsupported("Expected input slots numbered from zero")
    return tuple(found[i] for i in range(len(found)))


def selected_outputs(layout: InputLayout, outputs: Iterable[int] | None) -> tuple[int, ...]:
    """The requested output indices in query order. None requests all of them."""
    roots = _queries(layout)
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
    return tuple(sorted(map(int, requested)))


def checked_targets(layout: InputLayout, outputs: Iterable[int] | None) -> tuple[Target, ...]:
    """Keep global input identities even when an earlier output used the RHS first."""
    indices = selected_outputs(layout, outputs)
    roots = _queries(layout)
    targets = []
    for index in indices:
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
    """Project live definitions for proof only. Execution keeps the entire shared program.

    Each instruction must feed some result, so one outside every projection serves an
    output that was not selected.
    """
    require_live(program)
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
            audited: tuple[str, ...] = ("checked", "bounded", "kernel")
        else:
            query = target.spec.query(target.inputs)
            source, step = product_source(query, local, program)
            required = _PRODUCT.replace("FACTORS", query).replace("TERM", step.term())
            products.append((target.output, step))
            audited = ("checked", "bounded")
        checked = source.removeprefix(IMPORTS) + required + _audit(*audited) + _audit("tight")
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
            kind = "product" if isinstance(target.spec, ProductInputs) else "solve"
            if not set(_BRIDGES[kind]) <= declared:
                raise Unsupported(f"The Lean project lacks the {kind} bound theorem")
            if kind == "product" and not plan._assembled.graph.verify_residuals:
                raise Unsupported("Checked products require runtime checks")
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


@dataclass(frozen=True, slots=True, init=False, repr=False)
class _CheckedExecution:
    """Freeze once before lowering. Recheck the same binding before each execution.

    Each checker states the strongest contract it can prove and the tier of that
    evidence before it lowers anything. `lean.check` compares both with the request.
    """

    _primitives: ClassVar[frozenset[str]]
    _subject: ClassVar[str]
    _guarantee: ClassVar[Guarantee] = Guarantee.EXACT
    _tier: ClassVar[TcbTier] = TcbTier.INDEPENDENTLY_CHECKED
    # Whether Lean also proves what the program computes. A bound alone can do without it.
    _agreement: ClassVar[bool] = True
    source: str = field(repr=False)
    _environment: _Environment
    fingerprint: str
    _outputs: tuple[int, ...] = field(repr=False)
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
        evidence: str | Path | None = None,
    ):
        raise NotImplementedError

    @classmethod
    def _admits(cls, layout: InputLayout, outputs: tuple[int, ...]) -> None:
        """Raise `Unsupported` unless this checker covers the query. The program is not read."""
        raise NotImplementedError

    def run(self, query: Any, /) -> VerifiedRun:
        raise NotImplementedError

    @property
    def outputs(self) -> tuple[int, ...]:
        """The zero-based query indices that were checked, in query order.

        Every statement about an output starts here, so none can outlive a change
        to the binding that Lean accepted.
        """
        self._validate_binding()
        return self._outputs

    @property
    def guarantees(self) -> tuple[Guarantee, ...]:
        """Strongest checked contract for each selected output in query order."""
        return (self._guarantee,) * len(self.outputs)

    @property
    def bound_available(self) -> tuple[bool, ...]:
        """Whether a call can establish a bound for each selected output.

        `VerifiedRun.bound_established` says which columns of one call did.
        """
        return tuple(g is Guarantee.BOUND for g in self.guarantees)

    @property
    def rational_entries(self) -> int:
        """Entries that each call checks in exact rational arithmetic. Only a bound needs any."""
        return 0

    def program(self) -> Program:
        """A copy of the frozen program that Lean checked and `run` executes."""
        self._validate_binding()
        return deepcopy(self._program)

    def _scope(self, root: int) -> tuple[str, str, tuple[str, ...]]:
        """The assumptions, the trusted parts and the premises that nothing discharges."""
        return "exact arithmetic", "NumPy kernels and finite column tests", ()

    def _claim(self, root: int, guarantee: Guarantee) -> Claim:
        (value, *_) = self._program.results[root].leaves()
        profile = f"NumPy {np.dtype(value.dtype)}"
        return Claim(root, guarantee, self._tier, profile, *self._scope(root))

    def explain(self) -> str:
        """Show the guarantee, trust and unmet premises of each output, and what is not covered."""
        return describe(map(self._claim, self.outputs, self.guarantees))

    def __repr__(self) -> str:
        return f"{type(self).__name__}\n{self.explain()}"

    def _freeze(
        self, layout: InputLayout, program: Program, outputs: tuple[int, ...], timeout: float
    ) -> float:
        deadline = _deadline(timeout)
        frozen = replace(deepcopy(program))
        object.__setattr__(self, "_layout", deepcopy(layout))
        object.__setattr__(self, "_program", frozen)
        object.__setattr__(self, "_outputs", outputs)
        object.__setattr__(self, "_kernels", _bindings(frozen, self._primitives))
        return deadline

    def _require_outputs(self, records: tuple[Any, ...]) -> None:
        if len(records) != len(self._program.results):
            raise ValueError("The checked program did not return every output")

    def _unbounded(self, records: tuple[Any, ...]) -> VerifiedRun:
        """Keep statuses and diagnostics. Exact agreement alone never supplies a bound."""
        self._require_outputs(records)
        # Records past the queries hold shared factors.
        answers = tuple(
            _result(record.value, record.status, Diagnostics(**dict(record.diagnostics)))
            for record in records[: len(_queries(self._layout))]
        )
        return VerifiedRun(answers, (None,) * len(answers), self.fingerprint)

    @property
    def lean_version(self) -> str:
        return self._environment.version

    def _certify(
        self, source: str, lean_root: str | Path, deadline: float, evidence: str | Path | None
    ) -> None:
        def bind(environment: _Environment) -> bytes:
            object.__setattr__(self, "_environment", environment)
            object.__setattr__(self, "source", source)
            binding = self._evidence()
            if evidence is not None and Path(evidence).read_bytes() != binding:
                raise ValueError(
                    "Saved evidence differs from the program or verification environment"
                )
            return binding

        binding = _verified_replay(source, lean_root, deadline, bind)
        object.__setattr__(self, "fingerprint", sha256(binding).hexdigest())

    def _witnesses(self) -> tuple[str, ...]:
        """A request for every output keeps the binding of a checker without `outputs`."""
        every = tuple(range(len(_queries(self._layout))))
        outputs = self._canonical_outputs()
        return () if outputs == every else (repr(outputs),)

    def _canonical_outputs(self) -> tuple[int, ...]:
        """Refuse any other spelling of a selection. `True == 1`, so types are compared too."""
        outputs = self._outputs
        if (
            type(outputs) is not tuple
            or any(type(i) is not int for i in outputs)
            or outputs != tuple(i for i in range(len(_queries(self._layout))) if i in outputs)
        ):
            raise ValueError("The checked outputs changed from distinct indices in query order")
        return outputs

    def _evidence(self) -> bytes:
        """Canonical static binding. Never deserialize proof text or runtime observations."""
        record = {
            "schema": "structax.lean.evidence",
            "version": 1,
            "toolchain": self._environment.toolchain,
            "lean_version": self.lean_version,
            "mathlib_revision": self._environment.mathlib_revision,
            "allowed_axioms": self._environment.allowed_axioms,
            "ssa_sha256": program_fingerprint(self._program, layout=self._layout),
            "kernels": CORE.fingerprint,
            "source_sha256": sha256(self.source.encode()).hexdigest(),
            "witnesses_sha256": sha256(json.dumps(self._witnesses()).encode()).hexdigest(),
        }
        return (json.dumps(record, sort_keys=True, indent=2) + "\n").encode()

    def _validate_binding(self) -> bytes:
        if _bindings(self._program, self._primitives) != self._kernels:
            raise ValueError("The checked program or its kernels changed")
        binding = self._evidence()
        if sha256(binding).hexdigest() != self.fingerprint:
            raise ValueError("The checked program or its kernels changed")
        return binding

    def save_evidence(self, path: str | Path) -> None:
        """Save a static binding for comparison via `evidence=` on fresh verification."""
        Path(path).write_bytes(self._validate_binding())

    def _inputs(self, query: Query | tuple[Query, ...]) -> tuple[np.ndarray, ...]:
        layout, arrays = separate_inputs(query)
        if layout != self._layout or any(type(x) is not np.ndarray for x in arrays):
            raise ValueError("The query differs from the checked NumPy program")
        self._validate_binding()
        return tuple(x.copy() for x in arrays)

    def __reduce__(self):
        raise TypeError("Save the original plan and check it again after loading")


@dataclass(frozen=True, slots=True, init=False, repr=False)
class _CheckedProgram(_CheckedExecution):
    """One frozen execution with a conditional bound for each selected output."""

    @classmethod
    def _admits(cls, layout: InputLayout, outputs: tuple[int, ...]) -> None:
        checked_targets(layout, outputs)

    def _scope(self, root: int) -> tuple[str, str, tuple[str, ...]]:
        target = next(t for t in self.targets if t.output == root)
        condition = (
            "nonzero diagonal and passing column checks"
            if isinstance(target.spec, SolveInputs)
            else "valid reciprocals and observed product witnesses"
        )
        # Each call evaluates these premises. A failing column gets no bound.
        return condition, "NumPy observations and exact rational checks", ()

    _subject = "diagonal solves and products"
    _guarantee = Guarantee.BOUND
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
        evidence: str | Path | None = None,
    ):
        deadline = self._freeze(layout, program, outputs, timeout)
        targets = checked_targets(self._layout, outputs)
        proof = _proof(self._layout, self._program, targets)
        object.__setattr__(self, "targets", targets)
        object.__setattr__(self, "_products", proof.products)
        self._certify(proof.source, lean_root, deadline, evidence)

    def _witnesses(self) -> tuple[str, ...]:
        # The targets name the proved outputs, so they identify both in the binding.
        if self._canonical_outputs() != tuple(target.output for target in self.targets):
            raise ValueError("The checked outputs differ from the proved targets")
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
        # Kernels may overwrite operands. Check every column against the original snapshot.
        operands = tuple(x.copy() for x in inputs)
        if products:
            records = run(self._program, operands, backend, observe=observations.observe)
        else:
            records = run(self._program, operands, backend)
        self._require_outputs(records)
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
                factors = tuple(zip(target.factors, target.spec.inverse, strict=True))
                result = observations.validate(products[target.output], record, factors)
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
