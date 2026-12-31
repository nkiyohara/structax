"""A posteriori checks of the supplied numbers, independent of the execution plan."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

import numpy as np

from ..backends import is_device_array, native_backend_of, working_dtype
from ..backends.base import host_rounding_issue
from ..fields import array_leaves
from ..operators import Inverse, Sum, operators_in
from ..properties import positive_definite
from ..queries import Apply, Query
from ..result import Result, Status
from .actions import Action, Work, concrete, decode, read, weight
from .dyadic import Dyadic, binary_format, encloses, quotient, root, squares
from .enclosures import Enclosure
from .floating import FloatingAction, Reader, VectorWork, scalar
from .guarantees import TcbTier
from .rounding import Ball, UnverifiedPrecision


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
        if self.forward is None or self.residual is None:
            return CertificationLevel.UNRESOLVED
        if not self.residual.tcb_tier.verified or not self.forward.tcb_tier.verified:
            return CertificationLevel.DIAGNOSTIC
        return CertificationLevel.UNRESOLVED if self.reason else CertificationLevel.BOUND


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

    def explain(self) -> str:
        """Summarize each refusal or diagnostic in column order."""
        return self.reason or "\n".join(
            f"Column {c.column} {c.level.value} {c.reason or ''}".rstrip() for c in self.columns
        )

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
    return _finish(j, action, solve, low, high)


def _finish(
    j: int, action: Action | FloatingAction, solve: bool, low: Dyadic, high: Dyadic
) -> ColumnCertification:
    tier = TcbTier.INDEPENDENTLY_CHECKED
    residual = Enclosure(
        quantity="residual 2-norm", lower=low.fraction, upper=high.fraction, tcb_tier=tier
    )
    if solve:
        # ‖r‖ / ‖A‖ ≤ ‖y - x‖ ≤ ‖r‖ / σ_min(A). Check both proposals by multiplication.
        left = quotient(low, action.norm, False)
        right = quotient(high, action.singular, True)
        if left.man < 0 or left * action.norm > low or right * action.singular < high:
            raise ValueError("Invalid solution error enclosure")
        low, high = left, right
    forward = Enclosure(
        quantity="absolute error 2-norm", lower=low.fraction, upper=high.fraction, tcb_tier=tier
    )
    return ColumnCertification(column=j, residual=residual, forward=forward)


def _diagnostic(status: np.ndarray, reason: str) -> Certification:
    def unknown(name):
        # Nonnegativity alone gives no finite upper bound.
        return Enclosure(quantity=name, lower=Dyadic.of(0).fraction, tcb_tier=TcbTier.DIAGNOSTIC)

    return Certification(
        columns=tuple(
            ColumnCertification(
                column=j,
                reason=reason,
                residual=unknown("residual 2-norm"),
                forward=unknown("absolute error 2-norm"),
            )
            if code == Status.OK
            else ColumnCertification(column=j, reason=f"Unsuccessful status {code}")
            for j, code in enumerate(status.reshape(-1))
        )
    )


def _profile(query, result, floating):
    if floating and (issue := host_rounding_issue()):
        return issue
    for x in array_leaves((query.operator, query.vector, result.value)):
        if not hasattr(x, "dtype"):
            continue
        backend = native_backend_of(x)
        if not backend.is_concrete(x):
            raise ValueError("Certification requires concrete array storage")
        name = str(x.dtype).split(".")[-1]
        if "float" in name and name not in ("float32", "float64"):
            return f"Unverified floating-point precision {x.dtype}, expected float32 or float64"
        if not floating:
            continue
        try:
            if issue := backend.certification_issue(x):
                return issue
        except (AttributeError, RuntimeError, ValueError) as error:
            return f"Unverified floating-point profile: {error}"
    return None


def _floating_columns(action, solve, scale, rhs, value, status, rtol, atol, eft):
    """Share contractions across RHS columns, isolating exceptional arithmetic."""
    b = Ball.exact(rhs.reshape(len(rhs), -1))
    y = Ball.exact(value.reshape(len(value), -1))
    codes = status.reshape(-1)
    columns: dict[int, ColumnCertification] = {}
    good = []
    for j, code in enumerate(codes):
        if code != Status.OK:
            columns[j] = ColumnCertification(column=j, reason=f"Unsuccessful status {code}")
        elif not np.isfinite(b.mid[:, j]).all() or not np.isfinite(y.mid[:, j]).all():
            columns[j] = ColumnCertification(column=j, reason="Nonfinite RHS or result")
        else:
            good.append(j)

    def check(indices):
        if not indices:
            return
        try:
            x = b.map(lambda v: v[:, indices])
            z = y.map(lambda v: v[:, indices])
            if solve:
                target = x if scale == Dyadic.of(1) else x.scale(scalar(scale), eft)
                observed = action.apply(z)
            else:
                target, observed = action.apply(x), z
            residual = target.add(Ball(-observed.mid, observed.rad))
        except UnverifiedPrecision:
            raise
        except ArithmeticError as error:
            if len(indices) > 1:
                for j in indices:
                    check([j])
            else:
                j = indices[0]
                columns[j] = ColumnCertification(column=j, reason=str(error))
            return
        for i, j in enumerate(indices):
            try:
                low, high = residual.map(lambda v: v[:, i]).norm()
                reference, _ = target.map(lambda v: v[:, i]).norm()
                if high > atol + rtol * reference:
                    raise ValueError("Residual upper bound exceeds tolerance")
                columns[j] = _finish(j, action, solve, low, high)
            except (ValueError, ArithmeticError) as error:
                columns[j] = ColumnCertification(column=j, reason=str(error))

    try:
        check(good)
    except UnverifiedPrecision as error:
        return _diagnostic(status, str(error))
    return Certification(columns=tuple(columns[j] for j in range(len(codes))))


def certify(
    query: Query,
    result: Result[Any],
    *,
    rtol: float = 1e-5,
    atol: float = 0.0,
    max_work: int = 2**21,
    mode: Literal["dyadic", "rump", "eft"] = "dyadic",
    require: Literal["bound"] | None = None,
) -> Certification:
    """Check an action or solve, optionally requiring a bound for every column.

    The default uses exact dyadic arithmetic. Use `mode="rump"` for vectorized
    binary64 enclosures or `mode="eft"` for compensated arithmetic. Both
    require verified full precision. A failed `require="bound"` raises ValueError.
    Compare the residual norm to `atol + rtol * reference_norm`. The reference
    is the right-hand side for a solve and the exact output for an action.
    A solve additionally needs a positive lower bound on its least singular
    value derived from the coefficient.

    `max_work` charges scalar entries in exact mode and blocks of 64 entries
    in floating modes. All modes synchronize devices and run outside tracing
    and differentiation. The check makes no claim about the producing program.
    """
    if mode not in ("dyadic", "rump", "eft") or require not in (None, "bound"):
        raise ValueError("Expected dyadic, rump or eft and an optional bound requirement")
    with np.errstate(invalid="raise", over="raise", divide="raise", under="ignore"):
        report = _certify(query, result, rtol=rtol, atol=atol, max_work=max_work, mode=mode)
    if require and not report.certified:
        raise ValueError(f"Required bound unavailable: {report.explain()}")
    return report


def _certify(
    query: Query,
    result: Result[Any],
    *,
    rtol: float = 1e-5,
    atol: float = 0.0,
    max_work: int = 2**21,
    mode: str,
) -> Certification:
    if type(max_work) is not int or max_work < 0:
        raise ValueError("max_work must be a nonnegative integer")
    relative, absolute = Dyadic.of(rtol), Dyadic.of(atol)
    if min(relative.man, absolute.man) < 0:
        raise ValueError("Expected nonnegative tolerances")
    if type(query) is not Apply or type(result) is not Result:
        return Certification(reason="Expected an apply or solve query and a Result")
    work = Work(max_work) if mode == "dyadic" else VectorWork(max_work)
    try:
        op = query.operator
        status = concrete(result.status)
        if issue := _profile(query, result, mode != "dyadic"):
            return _diagnostic(status, issue)
        b, y = map(concrete, (query.vector, result.value))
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
        action: Action | FloatingAction
        if mode == "dyadic":
            action = read(op, work, inverse=solve, declared_pd=declared_pd)
        else:
            binary_format(b.dtype)
            binary_format(y.dtype)
            runtime = native_backend_of(result.value)

            def matmul(a, x):
                return runtime.certification_matmul(a, x, result.value)

            action = Reader(work, matmul, mode == "eft").read(op, solve, declared_pd)
        for dtype in work.dtypes:
            if dtype is not None and str(dtype).split(".")[-1] in ("float16", "bfloat16"):
                return _diagnostic(status, f"Unverified floating-point precision {dtype}")
        expected = working_dtype(b.dtype, *work.dtypes)
        if y.dtype != expected and not (
            expected == np.float64 and y.dtype == np.float32 and _host_conversion(query, result)
        ):
            raise ValueError("Result dtype disagrees with the query")
        if solve and action.singular.man <= 0:
            raise ValueError("No positive stability bound for this solve")
        if isinstance(action, FloatingAction):
            return _floating_columns(
                action, solve, scale, b, y, status, relative, absolute, mode == "eft"
            )
    except (
        ValueError,
        TypeError,
        IndexError,
        ArithmeticError,
        RecursionError,
        RuntimeError,
    ) as error:
        return Certification(reason=str(error))

    columns: list[ColumnCertification] = []
    for j, code in enumerate(status.reshape(-1)):
        if code != Status.OK:
            columns.append(ColumnCertification(column=j, reason=f"Unsuccessful status {code}"))
            continue
        try:
            rhs = b if b.ndim == 1 else b[:, j]
            value = y if y.ndim == 1 else y[:, j]
            column = _column(j, action, solve, scale, rhs, value, relative, absolute)
        except (ValueError, TypeError, ArithmeticError) as error:
            column = ColumnCertification(column=j, reason=str(error))
        columns.append(column)
    return Certification(columns=tuple(columns))
