"""A posteriori checks of the supplied numbers, independent of the execution plan."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np

from ..backends import is_device_array, native_backend_of, working_dtype
from ..fields import array_leaves
from ..operators import Inverse, Sum, operators_in
from ..properties import positive_definite
from ..queries import Apply, Query
from ..result import Result, Status
from .actions import Action, Work, concrete, decode, read, weight
from .dyadic import Dyadic, encloses, quotient, root, squares
from .enclosures import Enclosure
from .guarantees import TcbTier


class CertificationLevel(StrEnum):
    """Only BOUND establishes an absolute error enclosure for the answer."""

    UNRESOLVED = "unresolved"
    DIAGNOSTIC = "diagnostic"
    BOUND = "bound"


@dataclass(frozen=True, slots=True, kw_only=True)
class ColumnCertification:
    """An absolute 2-norm error enclosure or the reason this column was refused."""

    column: int
    residual: Enclosure | None = None
    forward: Enclosure | None = None
    reason: str | None = None

    @property
    def level(self) -> CertificationLevel:
        if self.reason is not None or self.forward is None or self.residual is None:
            return CertificationLevel.UNRESOLVED
        if not self.residual.tcb_tier.verified or not self.forward.tcb_tier.verified:
            return CertificationLevel.DIAGNOSTIC
        return CertificationLevel.BOUND


@dataclass(frozen=True, slots=True, kw_only=True)
class Certification:
    """Numerical evidence about one call, with independent outcomes in RHS order.

    A global refusal has a reason and no columns. Otherwise each refused column
    carries its own reason. Recheck after any input or result changes.
    """

    columns: tuple[ColumnCertification, ...] = ()
    reason: str | None = None

    @property
    def certified(self) -> bool:
        """Whether every column has a checked bound."""
        return self.level is CertificationLevel.BOUND

    @property
    def level(self) -> CertificationLevel:
        if self.reason is not None or not self.columns:
            return CertificationLevel.UNRESOLVED
        levels = {column.level for column in self.columns}
        if CertificationLevel.UNRESOLVED in levels:
            return CertificationLevel.UNRESOLVED
        if CertificationLevel.DIAGNOSTIC in levels:
            return CertificationLevel.DIAGNOSTIC
        return CertificationLevel.BOUND

    def __reduce__(self):
        raise TypeError("Recheck the query and result to obtain numerical evidence")


def _within(square: Dyadic, reference: Dyadic, rtol: Dyadic, atol: Dyadic) -> bool:
    """Compare √square ≤ atol + rtol √reference without rounding either root."""
    relative = rtol * rtol * reference
    excess = square - atol * atol - relative
    return excess.man <= 0 or excess * excess <= Dyadic(4, 0) * atol * atol * relative


def _host_conversion(query: Apply, result: Result[Any]) -> bool:
    """Some runtimes bind host doubles to single-precision input slots.

    A native double input rules out that conversion. Check the residual against
    the original host words even when execution used lower precision.
    """
    runtime = native_backend_of(result.value)
    if runtime is not native_backend_of(result.status):
        return False
    if any(
        is_device_array(x) and x.dtype == np.float64
        for x in array_leaves((query.operator, query.vector))
    ):
        return False
    # Use the execution binding contract without transferring any input values.
    bound = runtime.bind_host_input(np.empty(0, dtype=np.float64), np.dtype(np.float32))
    return bound.dtype == np.float32


def _column(
    j: int,
    action: Action,
    solve: bool,
    scale: Dyadic,
    rhs: np.ndarray,
    value: np.ndarray,
    rtol: Dyadic,
    atol: Dyadic,
) -> ColumnCertification:
    b, y = decode(rhs), decode(value)
    target = tuple(scale * v for v in b) if solve else action.apply(b)
    observed = action.apply(y) if solve else y
    square = squares(u - v for u, v in zip(target, observed, strict=True))
    if not _within(square, squares(target), rtol, atol):
        raise ValueError("Residual exceeds tolerance")
    low, high = root(square)
    if not encloses(low, high, square):
        raise ValueError("Invalid residual enclosure")
    tier = TcbTier.INDEPENDENTLY_CHECKED
    residual = Enclosure(
        quantity="residual 2-norm", lower=low.fraction, upper=high.fraction, tcb_tier=tier
    )
    if solve:
        # ‖r‖ / ‖A‖ ≤ ‖y - x‖ ≤ ‖r‖ / σ_min(A). Check both proposals by multiplication.
        low = quotient(low, action.norm, False)
        high = quotient(high, action.singular, True)
        if not encloses(low * action.norm, high * action.singular, square):
            raise ValueError("Invalid solution error enclosure")
    forward = Enclosure(
        quantity="absolute error 2-norm", lower=low.fraction, upper=high.fraction, tcb_tier=tier
    )
    return ColumnCertification(column=j, residual=residual, forward=forward)


def certify(
    query: Query,
    result: Result[Any],
    *,
    rtol: float = 1e-5,
    atol: float = 0.0,
    max_work: int = 2**21,
) -> Certification:
    """Check a concrete real solve or action against its query on the host.

    Compare the residual norm to `atol + rtol * reference_norm`. The reference
    is the right-hand side for a solve and the exact output for an action.
    A solve additionally needs a positive lower bound on its least singular
    value derived from the coefficient. A failed check returns no error bound.

    `max_work` limits the total scalar entries visited in structured storage
    and vector operations. This check synchronizes devices and runs outside
    tracing and differentiation. It makes no claim about the producing program.
    """
    if type(max_work) is not int or max_work < 0:
        raise ValueError("max_work must be a nonnegative integer")
    relative, absolute = Dyadic.of(rtol), Dyadic.of(atol)
    if min(relative.man, absolute.man) < 0:
        raise ValueError("Expected nonnegative tolerances")
    if type(query) is not Apply or type(result) is not Result:
        return Certification(reason="Expected an apply or solve query and a Result")
    work = Work(max_work)
    try:
        op = query.operator
        b, y, status = map(concrete, (query.vector, result.value, result.status))
        if b.ndim not in (1, 2) or not b.size or b.shape[0] != op.shape[1]:
            raise ValueError("Invalid RHS shape")
        if y.shape != (op.shape[0], *b.shape[1:]):
            raise ValueError("Result shape disagrees with the query")
        axes = () if b.ndim == 1 else ("column",)
        if (
            status.dtype.kind not in "iu"
            or status.shape != b.shape[1:]
            or result.status_axes != axes
        ):
            raise ValueError("Invalid status layout or dtype")
        work.spend(b.size + y.size)
        solve = False
        for part in operators_in(op):
            work.spend(1)
            if type(part) is Inverse:
                solve = True
                break
        scale = Dyadic(1, 0)
        declared_pd = positive_definite in op.properties
        if solve and type(op) is Sum and len(op.terms) == len(op.weights) == 1:
            # w A⁻¹ b solves A y = w b. Never round 1/w to reconstruct A.
            scale = weight(op.weights[0], work)
            if declared_pd and scale.man <= 0:
                raise ValueError("A declared positive definite inverse needs a positive scale")
            op = op.terms[0]
        action = read(op, work, inverse=solve, declared_pd=declared_pd)
        expected = working_dtype(b.dtype, *work.dtypes)
        if y.dtype != expected and not (
            expected == np.float64 and y.dtype == np.float32 and _host_conversion(query, result)
        ):
            raise ValueError("Result dtype disagrees with the query")
        if solve and action.singular.man <= 0:
            raise ValueError("No positive stability bound for this solve")
    except (ValueError, TypeError, IndexError, ArithmeticError, RecursionError) as error:
        return Certification(reason=str(error))

    columns: list[ColumnCertification] = []
    for j, code in enumerate(status.reshape(-1)):
        if code != Status.OK:
            columns.append(ColumnCertification(column=j, reason=f"Unsuccessful status {code}"))
            continue
        try:
            column = _column(
                j,
                action,
                solve,
                scale,
                b if b.ndim == 1 else b[:, j],
                y if y.ndim == 1 else y[:, j],
                relative,
                absolute,
            )
        except (ValueError, TypeError, ArithmeticError) as error:
            column = ColumnCertification(column=j, reason=str(error))
        columns.append(column)
    return Certification(columns=tuple(columns))
