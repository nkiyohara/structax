"""Discharge diagonal error bounds using the original operands and returned bits."""

from dataclasses import dataclass
from fractions import Fraction
from math import prod
from typing import Any, Literal

import numpy as np

from ...checks import solve_tolerance
from ...result import Diagnostics, Result, Status
from ._enclosures import Enclosure
from ._guarantees import TcbTier

# Python evaluates the premises on the returned bits. Lean proved the implication.
_TIER = TcbTier.INDEPENDENTLY_CHECKED


@dataclass(frozen=True, slots=True)
class ColumnBounds:
    """Deterministic bounds for one successful real diagonal solve column.

    The input slots refer to the original query layout. All magnitudes are
    exact fractions of the binary input and output values. The joint bound
    limits both relative perturbations in the induced 2-norm. Each column
    may require a different, unstructured matrix perturbation.
    """

    factor_slots: tuple[int, ...]
    rhs_slot: int
    column: int
    joint_backward: Fraction
    residual_squared: Fraction
    inverse_norm: Fraction

    @property
    def forward_squared(self) -> Fraction:
        """Upper bound on the squared 2-norm of the absolute solution error."""
        return self.inverse_norm**2 * self.residual_squared

    @property
    def enclosures(self) -> tuple[Enclosure, ...]:
        """The same evidence by quantity. Only the backward error was compared to a threshold."""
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
                upper=self.forward_squared,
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
    """

    index: int
    operation: Literal["input", "reciprocal", "mul"]
    operands: tuple["ProductBound", ...]
    norm_upper: Fraction
    local_error: Fraction
    error: Fraction

    @property
    def enclosures(self) -> tuple[Enclosure, ...]:
        """The same evidence by quantity. No threshold applies to a product."""
        return (
            Enclosure(quantity="2-norm of the target", upper=self.norm_upper, tcb_tier=_TIER),
            Enclosure(
                quantity="2-norm error of this operation", exact=self.local_error, tcb_tier=_TIER
            ),
            Enclosure(quantity="2-norm of the absolute error", upper=self.error, tcb_tier=_TIER),
        )


@dataclass(frozen=True, slots=True)
class VerifiedRun:
    """Results and independently checked bounds from one execution.

    Both tuples follow query order, including for a single root. An unselected
    output has no bounds. A solve has one entry per RHS column.
    A diagonal product has one entry for its entire vector. A failed status
    always has None in the corresponding entry. The fingerprint identifies the checked
    program. The evidence describes the returned arrays before user mutation.
    An output checked only for exact agreement has no bounds either.
    """

    results: tuple[Result[Any], ...]
    bounds: tuple[tuple[ColumnBounds | ProductBound | None, ...] | None, ...]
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


def _fractions(values: np.ndarray) -> tuple[Fraction, ...]:
    return tuple(Fraction(float(x)) for x in values)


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
            if np.isfinite(values).all() and np.all(values != 0):
                factors[slot] = _fractions(values)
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
        if not np.isfinite(rhs).all() or not np.isfinite(answer).all():
            return None
        x, b = _fractions(answer), _fractions(rhs)
        residual = _squared_norm(
            tuple(d * u - v for d, u, v in zip(self.entries, x, b, strict=True))
        )
        a2 = self.norm**2 * _squared_norm(x)
        b2 = _squared_norm(b)
        excess = residual - self.threshold**2 * (a2 + b2)
        if excess > 0 and excess**2 > 4 * self.threshold**4 * a2 * b2:
            return None
        return ColumnBounds(self.slots, slot, j, self.threshold, residual, self.inverse_norm)


def validate(diagonal: Diagonal | None, rhs_slot: int, b: np.ndarray, record):
    """Never upgrade a failed status or publish a bound on a rejected column."""
    value, status = record.value.copy(), record.status.copy()
    if (
        value.shape != b.shape
        or status.shape != b.shape[1:]
        or value.dtype != b.dtype
        or status.dtype != np.dtype("int32")
    ):
        raise ValueError("Unexpected checked solve output type or shape")
    bounds: list[ColumnBounds | None] = []
    for j, code in enumerate(status):
        bound = None
        if code == Status.OK:
            if diagonal is not None:
                bound = diagonal.check(rhs_slot, j, b[:, j], value[:, j])
            if bound is None:
                status[j] = Status.UNRESOLVED
        bounds.append(bound)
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
    return result, tuple(bounds)
