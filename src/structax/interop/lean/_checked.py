"""Check a closed forward program offline and execute only that program."""

import subprocess
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field, replace
from fractions import Fraction
from hashlib import sha256
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ...api import Plan
from ...backends import by_name
from ...checks import tolerance
from ...errors import Unsupported
from ...ir import Program, Value, run
from ...ir.layout import InputLayout
from ...kernels import CORE
from ...kernels.library import KernelRef, routine
from ...planner.structure import separate_inputs
from ...queries import Query
from ...result import Diagnostics, Result, Status
from ...serialization.plans import program_fingerprint
from ._diagonal import solve_slots, solve_source

# Keep the required type and dependencies independent of the emitted proof.
_VALIDATE = """
example : Structax.CheckedSolve.Solves entry status := checked

open Lean
run_cmd do
  for ax in ← collectAxioms ``checked do
    unless #[``propext, ``Classical.choice, ``Quot.sound].contains ax do
      throwError "unexpected dependency {ax}"
  IO.println s!"checked with Lean {Lean.versionString}"
"""


def _check(source: str, root: Path, timeout: float) -> str:
    if not isfinite(timeout) or timeout <= 0:
        raise ValueError("Lean timeout must be finite and positive")
    if not (root / "Structax/CheckedSolve.lean").is_file():
        raise Unsupported("Expected a built Structax Lean project at lean_root")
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
        except FileNotFoundError as error:
            raise Unsupported("Checking a solve requires Lake and Lean") from error
        except subprocess.TimeoutExpired as error:
            raise TimeoutError("Lean verification timed out") from error
    if result.returncode:
        raise ValueError(f"Lean verification failed\n{result.stdout}{result.stderr}")
    version = (root / "lean-toolchain").read_text().strip().split(":v")[-1]
    if result.stdout.strip() != f"checked with Lean {version}" or result.stderr:
        raise ValueError("Missing Lean kernel and dependency confirmation for this toolchain")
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
    }
)


def _bindings(program):
    """Reject substitutions, callback execution and region boundaries before lowering."""
    backend = by_name("numpy")
    defined = set(program.inputs)
    if len(defined) != len(program.inputs):
        raise Unsupported("The two input slots must be distinct")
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


@dataclass(frozen=True, slots=True, init=False)
class CheckedDiagonalSolve:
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

    source: str = field(repr=False)
    lean_version: str
    fingerprint: str
    _layout: InputLayout = field(repr=False)
    _program: Program = field(repr=False)
    _kernels: tuple[tuple[str, Callable], ...] = field(repr=False)

    def __init__(self, plan: Plan, *, lean_root: str | Path, timeout: float = 120):
        layout = deepcopy(plan._layout)
        program = replace(deepcopy(plan._program))
        functions = _bindings(program)
        source = solve_source(layout, program) + _VALIDATE
        version = _check(source, Path(lean_root), timeout)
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
            repr(solve_slots(self._layout)),
            program_fingerprint(self._program),
            self.source,
        )
        return sha256("\0".join(parts).encode()).hexdigest()

    def __reduce__(self):
        raise TypeError("Save the original plan and check it again after loading")

    def results(self, query: Query, /) -> Result[np.ndarray]:
        """Run the checked SSA. Invalid columns return UNRESOLVED and NaN."""
        layout, arrays = separate_inputs(query)
        if layout != self._layout or any(type(x) is not np.ndarray for x in arrays):
            raise ValueError("The query differs from the checked NumPy solve")
        if _bindings(self._program) != self._kernels or self._digest() != self.fingerprint:
            raise ValueError("The checked program or its kernels changed")
        d, b = (x.copy() for x in arrays)
        (record,) = run(self._program, (d, b), by_name("numpy"))
        return _validate(d, b, record)
