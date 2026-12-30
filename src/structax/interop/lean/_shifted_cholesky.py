"""Bound the errors of a dense or banded positive definite solve from a shifted factor.

With δ ≥ ‖A − σ I − L Lᵀ‖₂ the smallest eigenvalue of A is at least σ − δ, whatever L is. A
positive margin then bounds the error of every column by its residual for the original A and
b. All of this is checked in integer arithmetic on the stored bits, so a rounded factor, its
success flag and the program that computed the answer need no trust. The program is frozen
and runs as it is. Unlike the other checkers, this one does not prove what it computes.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from math import ldexp
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ...backends import by_name
from ...certification.budgets import SolveErrors
from ...certification.dyadic import Dyadic, Pair
from ...certification.dyadic import binary_format as _format
from ...certification.dyadic import encloses as _encloses
from ...certification.dyadic import quotient as _quotient
from ...certification.dyadic import root as _root
from ...certification.dyadic import squares as _squares
from ...certification.dyadic import times as _times
from ...certification.dyadic import words as _words
from ...certification.enclosures import Verdict
from ...certification.guarantees import Guarantee, TcbTier
from ...checks import solve_tolerance
from ...errors import Unsupported
from ...ir import Output, Program, Value, run
from ...ir.layout import InputLayout, InputSlot
from ...kernels import Poly
from ...operators import Banded, Dense, Inverse
from ...properties import positive_definite
from ...queries import Apply
from ._bounds import VerifiedRun, publish
from ._checked import _PRIMITIVES, _CheckedExecution, _ir_contract, checked_slots, require_live
from ._dyadic import (
    DyadicCertificate,
    _claim,
    _largest,
    _row,
    _Solve,
    _store,
    _Stored,
)
from ._templates import checked_imports
from ._tensor import _shape

# The largest system that one call checks in Python integers.
MAX_ORDER = 1 << 12
MAX_PRODUCTS = 1 << 21

_ZERO, _ONE = Dyadic(0, 0), Dyadic(1, 0)


@dataclass(frozen=True, slots=True)
class _System:
    """The input slots of a symmetric coefficient and its right-hand side.

    `lower[p]` and `upper[p]` hold the band at distance p from the diagonal, or None for a
    band of zeros. Both are empty for a coefficient stored as one `dense` array.
    """

    rhs: InputSlot
    width: int
    dense: InputSlot | None = None
    lower: tuple[InputSlot | None, ...] = ()
    upper: tuple[InputSlot | None, ...] = ()

    @property
    def products(self) -> int:
        """Products for the defect L Lᵀ and for the residuals of all columns."""
        n, m = _shape(self.rhs)
        return n * (self.width + 1) * (self.width + 2) // 2 + m * n * (2 * self.width + 1)

    @property
    def tractable(self) -> bool:
        return self.rhs.shape[0] <= MAX_ORDER and self.products <= MAX_PRODUCTS


def _diagonals(a: Banded, n: int) -> dict[int, InputSlot]:
    """The bands by offset. The operator adds all of its bands, so none may share an offset."""
    offsets, bands = a.offsets, a.bands
    if (
        type(offsets) is not tuple
        or any(type(k) is not int or not -n < k < n for k in offsets)
        or len(set(offsets)) != len(offsets)
    ):
        raise Unsupported("Expected distinct integer offsets inside the matrix")
    if type(bands) is not tuple or len(bands) != len(offsets):
        raise Unsupported("Expected one band for each offset")
    if any(
        type(band) is not InputSlot or band.shape != (n - abs(k),)
        for k, band in zip(offsets, bands, strict=True)
    ):
        raise Unsupported("Expected each band to have the length of its diagonal")
    return dict(zip(offsets, bands, strict=True))


def _system(layout: InputLayout) -> _System:
    """Read the coefficient from the query. No array value and no instruction is in scope."""
    q = layout.tree
    if not (
        layout.backend == "numpy"
        and type(q) is Apply
        and q.method is None
        and q.key is None
        and type(q.operator) is Inverse
    ):
        raise Unsupported("Expected one plain NumPy solve")
    a = q.operator.operand
    if not (type(a) is Dense or type(a) is Banded) or a.orientation not in ("plain", "conjugate"):
        raise Unsupported("Expected a dense or banded coefficient as it is stored")
    if positive_definite not in a.properties:
        raise Unsupported("Expected the promise positive_definite, which every call checks")
    b, slots = q.vector, checked_slots(layout)
    if (
        type(b) is not InputSlot
        or any(not isinstance(s.dtype, np.dtype) for s in slots)
        or b.dtype not in (np.dtype("float32"), np.dtype("float64"))
        or len(b.shape) != 2
        or min(b.shape) <= 0
        or any(s.dtype != b.dtype or s.repeats for s in slots)
    ):
        raise Unsupported("Expected nonempty real inputs of one dtype and a matrix RHS")
    n = b.shape[0]
    if isinstance(a, Dense):
        if type(a.matrix) is not InputSlot or a.matrix.shape != (n, n):
            raise Unsupported("Expected a square coefficient of the order of the RHS")
        return _System(b, n - 1, dense=a.matrix)
    bands = _diagonals(a, n)
    if 0 not in bands or any(-k not in bands for k in bands):
        raise Unsupported("Expected the main diagonal and the bands on both of its sides")
    width = max(bands)
    return _System(
        b,
        width,
        lower=tuple(bands.get(-p) for p in range(width + 1)),
        upper=tuple(bands.get(p) for p in range(width + 1)),
    )


_METRICS = ("backward_error", "residual_norm", "rhs_norm")


def _describes(value: object, shape: tuple[int, ...], dtype: np.dtype) -> bool:
    """Compare stored sizes and dtypes. `int(6.5)` is 6, and None equals float64 in NumPy."""
    if type(value) is not Value or type(value.shape) is not tuple:
        return False
    sizes = tuple(size.value if type(size) is Poly else size for size in value.shape)
    return (
        all(type(size) is int for size in sizes)
        and sizes == shape
        and isinstance(value.dtype, np.dtype)
        and value.dtype == dtype
    )


def _readable(record: object) -> bool:
    """Whether `Output.leaves` can list the values of a record."""
    return (
        type(record) is Output
        and type(record.diagnostics) is tuple
        and all(
            type(entry) is tuple and len(entry) == 2 and type(entry[0]) is str
            for entry in record.diagnostics
        )
        and all(type(value) is Value for value in record.leaves())
    )


def _validate_records(layout: InputLayout, program: Program) -> None:
    """Refuse a program whose records `run` could not read, before Lean accepts a statement.

    The statement is about the query alone, so no proof would notice such a record.
    """
    slots, b = checked_slots(layout), _system(layout).rhs
    if (
        type(program.inputs) is not tuple
        or len(program.inputs) != len(slots)
        or not all(
            _describes(value, slot.shape, slot.dtype)
            for slot, value in zip(slots, program.inputs, strict=True)
        )
    ):
        raise Unsupported("The inputs of the checked program differ from those of the query")
    defined = {*program.inputs, *(value for ins in program.body for value in ins.outputs)}
    # Records past the first hold shared factors.
    if (
        type(program.results) is not tuple
        or not program.results
        or not all(_readable(r) and defined.issuperset(r.leaves()) for r in program.results)
    ):
        raise Unsupported("The checked program lacks a result or returns an undefined value")
    record, columns = program.results[0], b.shape[1:]
    if (
        not _describes(record.value, b.shape, b.dtype)
        or not _describes(record.status, columns, np.dtype("int32"))
        or tuple(name for name, _ in record.diagnostics) != _METRICS
        or not all(_describes(metric, columns, b.dtype) for _, metric in record.diagnostics)
    ):
        raise Unsupported(
            "The checked program must return one matrix with a status and "
            f"{', '.join(_METRICS)} for each column"
        )


# The Lean statement for one query. The checks of a call are its premises.


def _source(system: _System) -> tuple[str, str]:
    """The proof for every set of input and output bits, and what a consumer requires."""
    f = _format(system.rhs.dtype).name
    n, m = _shape(system.rhs)
    w, rhs = system.width, system.rhs.index
    if system.dense is not None:
        a, theorem = system.dense.index, "dense_certifies"
        stored = f"""def low (x : Inputs) (p j : ℕ) : ℕ := x {a} (j + p) j
def up (x : Inputs) (p i : ℕ) : ℕ := x {a} i (i + p)"""
        matrix = f"dense {f} {n} {n} (x {a})"
    else:
        theorem = "certifies"

        def side(name: str, bands: Iterable[InputSlot | None]) -> str:
            found = ", ".join("none" if s is None else f"some {s.index}" for s in bands)
            return f"""def {name} (x : Inputs) (p i : ℕ) : ℕ :=
  ((([{found}] : List (Option ℕ)).getD p none).map fun slot => x slot i 0).getD 0"""

        stored = f"{side('low', system.lower)}\n{side('up', system.upper)}"
        matrix = f"stored {f} {n} {w} (low x) (up x)"
    b, y = f"(fun i => x {rhs} i j)", "(fun i => y i j)"
    given = f"""(x : Inputs) (l : ℕ → ℕ → Number) (σ δ norm : Number)
    (mirror : mirrorCheck {f} {n} {w} (low x) (up x) = true)
    (shift : defectCheck {f} {n} {w} (low x) l σ δ = true)
    (y : ℕ → ℕ → ℕ) (w : ℕ → Bounds) (s : ℕ → Scale) (j : Fin {m})
    (column : columnCheck {f} {n} {w} (low x) {b} {y} norm (σ - δ) (w j) = true)
    (scale : backwardCheck {f} {n} {w} (low x) {b} {y} norm (w j) (s j) = true) :"""
    source = f"""{checked_imports("ErrorBounds.ShiftedCholesky")}
open Structax.ErrorBounds Structax.ErrorBounds.Dyadic Structax.ErrorBounds.ShiftedCholesky

-- A premise about other arrays fails at once. Nothing here needs to unfold a check.
attribute [local irreducible] mirrorCheck defectCheck columnCheck backwardCheck

/-- A bit pattern by input slot, row and column. A vector has the single column 0. -/
abbrev Inputs := ℕ → ℕ → ℕ → ℕ
{stored}
noncomputable def coefficient (x : Inputs) : Matrix (Fin {n}) (Fin {n}) ℝ := {matrix}

theorem checked {given}
    Certified (coefficient x) (vector {f} {n} {b}) (vector {f} {n} {y}) (w j) (s j) :=
  {theorem} mirror shift column scale
"""
    solution = f"Stability.op (coefficient x) z = vector {f} {n} {b}"
    error = f"‖vector {f} {n} {y} - z‖"
    required = f"""
example {given}
    (∃! z, {solution}) ∧ ∀ z, {solution} →
      (w j).forwardLower.toReal ≤ {error} ∧ {error} ≤ (w j).forwardUpper.toReal :=
  have h := checked x l σ δ norm mirror shift y w s j column scale
  ⟨h.1, h.2.1.2⟩
"""
    return source, required


# The evidence of one call.


def _bands(system: _System, inputs: tuple[np.ndarray, ...]) -> tuple[np.ndarray, np.ndarray]:
    """The stored words on both sides of the diagonal, each in band storage."""
    n = int(system.rhs.shape[0])
    word = _words(inputs[system.rhs.index]).dtype
    low, up = (np.zeros((system.width + 1, n), word) for _ in range(2))
    if system.dense is not None:
        words = _words(inputs[system.dense.index])
        for p in range(n):
            low[p, : n - p], up[p, : n - p] = np.diagonal(words, -p), np.diagonal(words, p)
        return low, up
    for side, bands in ((low, system.lower), (up, system.upper)):
        for p, slot in enumerate(bands):
            if slot is not None:
                side[p, : n - p] = _words(inputs[slot.index])
    return low, up


def _mirrored(low: np.ndarray, up: np.ndarray) -> bool:
    """`mirrorCheck`. Equal words are equal numbers, and the shift drops the sign of a zero."""
    x, y = (np.where(words << 1 == 0, 0, words) for words in (low, up))
    return np.array_equal(x, y)


def _propose(stored: _Stored) -> tuple[Dyadic, np.ndarray] | None:
    """A shift below the smallest eigenvalue and a rounded factor. Nothing here is trusted.

    A search over powers of two finds the largest shift with a floating-point factor, and
    three more steps refine it. The entries are scaled near one, where no processor mode
    treats them as zero.
    """
    values = stored.values()
    sizes = [x.man.bit_length() + x.exp for row in values for x in row if x.man]
    if not sizes:
        return None
    top = max(sizes) + max(sizes) % 2
    band = np.array([[ldexp(x.man, x.exp - top) for x in row] for row in values])
    cholesky = by_name("numpy").kernels["banded_cholesky"]

    def factor(shift: float) -> np.ndarray | None:
        moved = band.copy()
        moved[0] -= shift
        with np.errstate(all="ignore"):
            lower = cholesky(moved, width=len(band) - 1)
        return lower if np.isfinite(lower).all() else None

    # No eigenvalue bound exceeds the smallest diagonal entry.
    least = float(band[0].min())
    if least <= 0:
        return None
    best = None
    fails, works = 0, np.finfo(np.float64).nmant + 2
    while works - fails > 1:
        middle = (fails + works) // 2
        lower = factor(ldexp(least, -middle))
        if lower is None:
            fails = middle
        else:
            works, best = middle, (ldexp(least, -middle), lower)
    if best is None:
        return None
    for step in (2, 4, 8):
        lower = factor(best[0] + ldexp(least, -works) / step)
        if lower is not None:
            best = best[0] + ldexp(least, -works) / step, lower
    shift = Dyadic.of(best[0])
    return Dyadic(shift.man, shift.exp + top), np.ldexp(best[1], top // 2)


class _Scale(NamedTuple):
    """`backwardCheck`, whose fields these are."""

    column: int
    norm_lower: Dyadic
    answer: tuple[Dyadic, Dyadic]
    rhs: tuple[Dyadic, Dyadic]
    lower: Dyadic
    upper: Dyadic

    @staticmethod
    def _square(a: list[list[Dyadic]], column: int) -> Dyadic:
        """The squared 2-norm of one column of the symmetric matrix."""

        def term(p: int, j: int, _: int) -> Pair:
            return _times(a[p][j], a[p][j])

        return _row(len(a) - 1, len(a[0]), column, term)

    @classmethod
    def norm(cls, matrix: _Stored) -> tuple[int, Dyadic]:
        """The column of largest norm and a lower bound on that norm."""
        a = matrix.values()
        squares = [cls._square(a, i) for i in range(len(a[0]))]
        largest = _largest(squares)
        return squares.index(largest), _root(largest)[0]

    def _scales(self, norm_upper: Dyadic) -> tuple[Dyadic, Dyadic]:
        return (
            self.norm_lower * self.answer[0] + self.rhs[0],
            norm_upper * self.answer[1] + self.rhs[1],
        )

    @classmethod
    def propose(
        cls, arrays: tuple[_Stored, ...], solve: _Solve, norm: tuple[int, Dyadic]
    ) -> "_Scale":
        answer, rhs = (_root(_squares(s.values()[0])) for s in (arrays[2], arrays[1]))
        scale = cls(*norm, answer, rhs, _ZERO, _ONE)
        low, high = scale._scales(solve.norm)
        w = solve.bounds
        if high.man:
            scale = scale._replace(lower=_quotient(w.residual_lower, high, False))
        if not w.residual_upper.man:
            scale = scale._replace(upper=_ZERO)
        elif low.man:
            upper = _quotient(w.residual_upper, low, True)
            scale = scale._replace(upper=upper if upper <= _ONE else _ONE)
        return scale

    def accepts(self, arrays: tuple[_Stored, ...], solve: _Solve) -> bool:
        a, (b,), (y,) = (s.values() for s in arrays)
        low, high = self._scales(solve.norm)
        w = solve.bounds
        return (
            0 <= self.column < len(b)
            and self.norm_lower.man >= 0
            and self.norm_lower * self.norm_lower <= self._square(a, self.column)
            and _encloses(*self.answer, _squares(y))
            and _encloses(*self.rhs, _squares(b))
            and (self.lower.man <= 0 or (high.man > 0 and self.lower * high <= w.residual_lower))
            and (
                (w.residual_upper.man <= 0 and self.upper.man >= 0)
                or _ONE <= self.upper
                or (low.man > 0 and w.residual_upper <= self.upper * low)
            )
        )


def _errors(
    j: int, certificate: DyadicCertificate, norm: tuple[int, Dyadic], tolerance: Fraction
) -> SolveErrors | None:
    """Add the backward error. A column that certainly fails the status check has no bound."""
    arrays, solve = certificate._arrays, certificate._witness
    if type(solve) is not _Solve:
        raise TypeError("Expected the errors of a symmetric solve")
    scale = _Scale.propose(arrays, solve, norm)
    if not scale.accepts(arrays, solve):
        raise ValueError("The check rejected its own proposal")
    residual, forward = certificate.enclosures
    backward = _claim(
        "joint relative backward error",
        scale.lower,
        scale.upper,
        TcbTier.INDEPENDENTLY_CHECKED,
    )
    if backward.decide(tolerance) is Verdict.FAIL:
        return None
    return SolveErrors(j, residual, forward, backward)


def _certify_columns(
    system: _System, inputs: tuple[np.ndarray, ...], value: np.ndarray
) -> tuple[SolveErrors | None, ...]:
    """Evaluate every check on the original inputs and the returned bits.

    No column has evidence if the matrix is not finite or not symmetric, or if no shift
    leaves a positive margin. The residual is that of A, never that of A − σ I.
    """
    b = inputs[system.rhs.index]
    missing = (None,) * b.shape[1]
    low, up = _bands(system, inputs)
    band = low.view(b.dtype)
    stored = _store(band, "band")
    if not stored.finite() or not _mirrored(low, up):
        return missing
    proposal = _propose(stored)
    if proposal is None:
        return missing
    shift, factor = proposal
    shifted = DyadicCertificate.shifted_cholesky(band, factor, shift, banded=True)
    # The margin σ − δ is the only evidence of definiteness. One defect serves every column.
    if shifted.stability is None or not shifted.stability.singular_lower:
        return missing
    norm = _Scale.norm(stored)
    tolerance = Fraction(solve_tolerance(len(b), b.dtype))
    return tuple(
        None if c is None else _errors(j, c, norm, tolerance)
        for j, c in enumerate(shifted.solve_errors(b, value))
    )


class CheckedDefiniteSolve(_CheckedExecution):
    """Bound both errors of each call, for a system within the limits of the exact checks.

    `Structax.ErrorBounds.ShiftedCholesky.certifies` and `dense_certifies` state what the
    accepted checks of one column imply for the original system.
    """

    __slots__ = ()
    _primitives = _PRIMITIVES | {
        "banded_cholesky",
        "banded_lu",
        "banded_lu_solve",
        "banded_substitution",
        "cholesky",
        "component_abs",
        "concatenate",
        "diagonal",
        "eye",
        "gather",
        "ge",
        "gt",
        "logical_not",
        "logical_or",
        "lt",
        "lu",
        "matmul",
        "pad",
        "pivots_to_permutation",
        "solve_triangular",
        "sum",
        "transpose",
        "tril",
        "triu",
        "verify",
    }
    _subject = "a dense or banded positive definite solve"
    _guarantee = Guarantee.BOUND
    _agreement = False

    @classmethod
    def _admits(cls, layout: InputLayout, outputs: tuple[int, ...]) -> None:
        if not _system(layout).tractable:
            raise Unsupported(
                f"The exact checks cover an order of at most {MAX_ORDER} and at most "
                f"{MAX_PRODUCTS} products for each call"
            )

    def _scope(self, root: int) -> tuple[str, str, tuple[str, ...]]:
        # Each call evaluates these premises. A failing column gets no bound.
        return (
            "symmetric entries, a positive shifted margin and passing column checks; "
            "no exact agreement of the program",
            "NumPy's view of memory and exact integer checks",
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
        self._admits(layout, outputs)
        _validate_records(layout, program)
        deadline = self._freeze(layout, program, outputs, timeout)
        # No proof reads the program, yet each call runs all of it.
        require_live(self._program)
        source, required = _source(_system(self._layout))
        self._certify(_ir_contract(source, required), lean_root, deadline, evidence)

    @property
    def rational_entries(self) -> int:
        """Entries of the returned solution, each checked against the original system."""
        n, m = _shape(_system(self._layout).rhs)
        return n * m

    def run(self, query: Apply, /) -> VerifiedRun:
        """Execute once and enclose both errors of each successful column."""
        inputs = self._inputs(query)
        # A kernel must not be able to change what its answer is compared with.
        original = tuple(x.copy() for x in inputs)
        system = _system(self._layout)
        records = run(self._program, inputs, by_name("numpy"))
        self._require_outputs(records)
        b = original[system.rhs.index]
        answer, bounds = publish(
            records[0],
            b.shape,
            b.dtype,
            lambda value: _certify_columns(system, original, value),
        )
        return VerifiedRun((answer,), (bounds,), self.fingerprint)


class LargeDefiniteSolve(_CheckedExecution):
    """The same query beyond the limits. Only the rounded diagnostics of a run remain.

    The tier makes every request refuse it. Nothing constructs an instance.
    """

    __slots__ = ()
    _primitives = CheckedDefiniteSolve._primitives
    _subject = (
        f"a positive definite solve beyond the exact checks, which cover an order of at most "
        f"{MAX_ORDER} and at most {MAX_PRODUCTS} products for each call"
    )
    _guarantee = Guarantee.BOUND
    _agreement = False
    _tier = TcbTier.DIAGNOSTIC

    @classmethod
    def _admits(cls, layout: InputLayout, outputs: tuple[int, ...]) -> None:
        if _system(layout).tractable:
            raise Unsupported("The exact checks cover this system")
