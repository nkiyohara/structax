"""Discharge diagonal error bounds using the original operands and returned bits."""

from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from math import prod
from typing import TYPE_CHECKING, Any, Literal, TypeVar

import numpy as np

from ...checks import solve_tolerance
from ...result import Diagnostics, Result, Status
from ._enclosures import Enclosure
from ._guarantees import TcbTier

if TYPE_CHECKING:
    # The budgets import the arithmetic of this module.
    from ._budgets import SolveErrors

Bound = TypeVar("Bound")

# Python evaluates the premises on the returned bits. Lean proved the implication.
_TIER = TcbTier.INDEPENDENTLY_CHECKED


@dataclass(frozen=True, slots=True)
class ColumnBounds:
    """Deterministic bounds for one successful real diagonal solve column.

    The input slots refer to the original query layout. All magnitudes are
    exact fractions of the binary input and output values. The joint bound
    limits both relative perturbations in the induced 2-norm. Each column
    may require a different, unstructured matrix perturbation.

    `componentwise_backward` is the largest |dᵢ yᵢ - bᵢ| / (|dᵢ| |yᵢ| + |bᵢ|), where d
    is the product of all factors and 0 / 0 counts as 0. It is the smallest relative
    change of the entries dᵢ and bᵢ that gives a diagonal system solved by this
    column. This perturbs the composed diagonal. It does not bound the perturbation
    of a factor that is used twice or shared between columns.

    `row_errors` holds the exact signed error yᵢ - xᵢ = (dᵢ yᵢ - bᵢ) / dᵢ of each row.
    """

    factor_slots: tuple[int, ...]
    rhs_slot: int
    column: int
    joint_backward: Fraction
    residual_squared: Fraction
    inverse_norm: Fraction
    componentwise_backward: Fraction
    row_errors: tuple[Fraction, ...] = field(repr=False)

    @property
    def forward_squared(self) -> Fraction:
        """Upper bound on the squared 2-norm of the absolute solution error."""
        return self.inverse_norm**2 * self.residual_squared

    @property
    def forward_squared_exact(self) -> Fraction:
        """The squared 2-norm of the absolute solution error itself.

        `forward_squared` can exceed it by the squared condition number of the
        coefficient. The fraction has a common denominator of all rows, so its size
        grows with their number. It is computed on each access.
        """
        return _sum([e * e for e in self.row_errors])

    @property
    def enclosures(self) -> tuple[Enclosure, ...]:
        """The same evidence by quantity. Only the joint error was compared to a threshold."""
        return (
            Enclosure(
                quantity="joint relative backward error",
                upper=self.joint_backward,
                threshold=self.joint_backward,
                tcb_tier=_TIER,
            ),
            Enclosure(
                quantity="squared residual 2-norm", exact=self.residual_squared, tcb_tier=_TIER
            ),
            Enclosure(
                quantity="inverse 2-norm of the coefficient",
                exact=self.inverse_norm,
                tcb_tier=_TIER,
            ),
            Enclosure(
                quantity="squared 2-norm of the absolute solution error",
                exact=self.forward_squared_exact,
                upper=self.forward_squared,
                tcb_tier=_TIER,
            ),
            Enclosure(
                quantity="componentwise relative backward error of the composed diagonal",
                exact=self.componentwise_backward,
                tcb_tier=_TIER,
            ),
        )


@dataclass(frozen=True, slots=True)
class ProductBound:
    """Absolute induced 2-norm bounds for a real diagonal product or a factor.

    For an input, `index` is its zero-based query slot. Otherwise it indexes
    the instruction in the final shared program. `norm_upper` bounds the
    mathematical target. `local_error` measures only this operation against
    its observed operands. `error` includes all propagated errors. Repeated
    operands share the same immutable evidence object.

    `error` multiplies norms that different rows may attain. `direct_error` is the
    largest |yᵢ - ∏ⱼ dⱼᵢ| over the rows of the returned vector, with the reciprocal
    of each inverted factor. It is exact and never exceeds `error`. Only an output
    of the query has one. An operand has None.
    """

    index: int
    operation: Literal["input", "reciprocal", "mul"]
    operands: tuple["ProductBound", ...]
    norm_upper: Fraction
    local_error: Fraction
    error: Fraction
    direct_error: Fraction | None = None

    @property
    def enclosures(self) -> tuple[Enclosure, ...]:
        """The same evidence by quantity. No threshold applies to a product."""
        return (
            Enclosure(quantity="2-norm of the target", upper=self.norm_upper, tcb_tier=_TIER),
            Enclosure(
                quantity="2-norm error of this operation", exact=self.local_error, tcb_tier=_TIER
            ),
            Enclosure(
                quantity="2-norm of the absolute error",
                exact=self.direct_error,
                upper=self.error,
                tcb_tier=_TIER,
            ),
        )


@dataclass(frozen=True, slots=True)
class VerifiedRun:
    """Results and independently checked bounds from one execution.

    Both tuples follow query order, including for a single root. An unselected
    output has no bounds. A solve has one entry per RHS column, a `ColumnBounds` for a
    diagonal coefficient and a `SolveErrors` for a positive diagonal plus a Gram.
    A diagonal product has one entry for its entire vector. A failed status
    always has None in the corresponding entry. The fingerprint identifies the checked
    program. The evidence describes the returned arrays before user mutation.
    An output checked only for exact agreement has no bounds either.
    A dense or banded positive definite solve has a `SolveErrors` for each column.
    """

    results: tuple[Result[Any], ...]
    bounds: tuple[tuple["ColumnBounds | ProductBound | SolveErrors | None", ...] | None, ...]
    fingerprint: str

    @property
    def bound_established(self) -> tuple[tuple[bool, ...] | None, ...]:
        """Where this call discharged the premises of a bound, in the shape of `bounds`.

        The checked object's `bound_available` only says that a bound can be
        established. A failed column is False here whatever it says.
        """
        return tuple(
            None if entries is None else tuple(b is not None for b in entries)
            for entries in self.bounds
        )


# The unsigned word of each format and its number of stored fraction bits.
_WORDS: dict[np.dtype, tuple[np.dtype, int]] = {
    np.dtype("float32"): (np.dtype("uint32"), 23),
    np.dtype("float64"): (np.dtype("uint64"), 52),
}


def _words(values: np.ndarray) -> tuple[np.ndarray, int, int]:
    """The stored bits, the number of fraction bits and the largest exponent field."""
    if values.dtype not in _WORDS:
        raise TypeError(f"Expected float32 or float64 values, not {values.dtype}")
    word, width = _WORDS[values.dtype]
    return values.view(word), width, (1 << (8 * word.itemsize - 1 - width)) - 1


def _finite(values: np.ndarray) -> bool:
    words, width, top = _words(values)
    return bool(np.all((words >> width) & top != top))


def _fractions(values: np.ndarray) -> tuple[Fraction, ...]:
    """Decode the entries of a finite vector from their bits.

    No floating-point operation reads an entry. A process can set the processor to treat
    subnormal numbers as zero, and even a conversion or a comparison would then lose them.
    """
    words, width, top = _words(values)
    sign, hidden = (top + 1) << width, 1 << width
    # The exponent of the last fraction bit in a subnormal number, negated.
    shift = top // 2 - 1 + width
    entries = []
    for word in words.tolist():
        exponent, mantissa = (word >> width) & top, word & (hidden - 1)
        if exponent == top:
            raise ValueError("An infinity or NaN has no exact value")
        if exponent:
            mantissa = (mantissa | hidden) << (exponent - 1)
        entries.append(Fraction(-mantissa if word & sign else mantissa, 1 << shift))
    return tuple(entries)


def _sum(values: list[Fraction]) -> Fraction:
    """Add in pairs. Unrelated denominators would otherwise accumulate in every step."""
    while len(values) > 1:
        values = [sum(values[i : i + 2], Fraction()) for i in range(0, len(values), 2)]
    return values[0] if values else Fraction()


def _squared_norm(values: tuple[Fraction, ...]) -> Fraction:
    return sum((x * x for x in values), Fraction())


@dataclass(frozen=True, slots=True)
class Diagonal:
    slots: tuple[int, ...]
    entries: tuple[Fraction, ...]
    norm: Fraction
    inverse_norm: Fraction
    threshold: Fraction

    @classmethod
    def products(
        cls, inputs: tuple[np.ndarray, ...], uses: set[tuple[int, ...]]
    ) -> dict[tuple[int, ...], "Diagonal | None"]:
        """Read each distinct factor once, retaining every occurrence in a product."""
        factors = {}
        for slot in {i for group in uses for i in group}:
            values = inputs[slot]
            if _finite(values) and all(entries := _fractions(values)):
                factors[slot] = entries
        operators: dict[tuple[int, ...], Diagonal | None] = {}
        for slots in uses:
            if any(i not in factors for i in slots):
                operators[slots] = None
                continue
            rows = zip(*(factors[i] for i in slots), strict=True)
            entries = tuple(prod(row, start=Fraction(1)) for row in rows)
            magnitudes = tuple(map(abs, entries))
            operators[slots] = cls(
                slots,
                entries,
                max(magnitudes),
                1 / min(magnitudes),
                Fraction(solve_tolerance(len(entries), inputs[slots[0]].dtype)),
            )
        return operators

    def check(self, slot: int, j: int, rhs: np.ndarray, answer: np.ndarray) -> ColumnBounds | None:
        """Evaluate ErrorBounds.accepted without a rounded square root."""
        if not _finite(rhs) or not _finite(answer):
            return None
        x, b = _fractions(answer), _fractions(rhs)
        rows = tuple(zip(self.entries, x, b, strict=True))
        residuals = tuple(d * u - v for d, u, v in rows)
        residual = _squared_norm(residuals)
        a2 = self.norm**2 * _squared_norm(x)
        b2 = _squared_norm(b)
        excess = residual - self.threshold**2 * (a2 + b2)
        if excess > 0 and excess**2 > 4 * self.threshold**4 * a2 * b2:
            return None
        # A zero denominator forces a zero residual, and the quotient counts as zero.
        componentwise = max(
            (
                abs(r) / (abs(d * u) + abs(v))
                for r, (d, u, v) in zip(residuals, rows, strict=True)
                if r
            ),
            default=Fraction(),
        )
        return ColumnBounds(
            self.slots,
            slot,
            j,
            self.threshold,
            residual,
            self.inverse_norm,
            componentwise,
            tuple(r / d for r, d in zip(residuals, self.entries, strict=True)),
        )


def validate(diagonal: Diagonal | None, rhs_slot: int, b: np.ndarray, record):
    """Check each successful column of a diagonal solve."""

    def certify(value: np.ndarray) -> tuple[ColumnBounds | None, ...]:
        if diagonal is None:
            return (None,) * b.shape[1]
        return tuple(diagonal.check(rhs_slot, j, b[:, j], value[:, j]) for j in range(b.shape[1]))

    return publish(b, record, certify)


def publish(
    b: np.ndarray, record, certify: Callable[[np.ndarray], tuple[Bound | None, ...]]
) -> tuple[Result[Any], tuple[Bound | None, ...]]:
    """Never upgrade a failed status or publish a bound on a rejected column.

    `certify` sees the returned matrix and gives the evidence of each column, or None.
    """
    value, status = record.value.copy(), record.status.copy()
    if (
        value.shape != b.shape
        or status.shape != b.shape[1:]
        or value.dtype != b.dtype
        or status.dtype != np.dtype("int32")
    ):
        raise ValueError("Unexpected checked solve output type or shape")
    bounds = tuple(
        bound if code == Status.OK else None
        for bound, code in zip(certify(value), status, strict=True)
    )
    for j, bound in enumerate(bounds):
        if bound is None and status[j] == Status.OK:
            status[j] = Status.UNRESOLVED
    value[:, status != Status.OK] = np.nan
    rejected = (record.status == Status.OK) & (status != Status.OK)
    metrics = {name: np.where(rejected, np.nan, metric) for name, metric in record.diagnostics}
    result = Result(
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
    return result, bounds
