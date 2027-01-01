"""Outward binary64 arithmetic for vector enclosures.

All elementwise operations run on a checked, gradual-underflow host. Only the
two dense contractions use the backend. Their reduction tree may be arbitrary,
including fused multiply-add, with at most k roundings on any path.
`Structax.ErrorBounds.FloatingPoint.accumulation` and
`Structax.ErrorBounds.FloatingPoint.path_error` control each path.
`Structax.ErrorBounds.FloatingPoint.dot_error` adds the absolute errors
and `Structax.ErrorBounds.FloatingPoint.matvec_residual` propagates
the result through a rounded subtraction.
"""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from .dyadic import Dyadic, encloses, root

Matmul = Callable[[np.ndarray, np.ndarray], np.ndarray]
_U = 2.0**-53
_TINY = 2.0**-1022
_ETA = 2.0**-1074


class UnverifiedPrecision(ValueError):
    """A contraction did not honor the backend profile."""


def up(x):
    return np.nextafter(x, np.inf)


def down(x):
    return np.nextafter(x, -np.inf)


def gamma(k: int, u: float = _U) -> float:
    """Round the quotient out. k*u is exact for binary unit roundoff below one."""
    if not 0 <= k * u < 1:
        raise ValueError("Expected k * u < 1")
    if not k:
        return 0.0
    return float(up(k * u / down(1 - k * u)))


def _allowance(k: int, eta: float) -> tuple[float, float]:
    # At most 2k absolute errors, each amplified by at most 1 + gamma.
    g = gamma(k)
    if g >= 1:
        raise ValueError("Cannot recover the absolute dot with gamma >= 1")
    return g, float(up(up(2 * k * eta) * up(1 + g)))


def positive_sum(value, k: int, eta: float = _ETA):
    """Undo rounding of a nonnegative sum or dot, including its own floor.

    Use `Structax.ErrorBounds.FloatingPoint.magnitude` with an outward allowance.
    """
    g, floor = _allowance(k, eta)
    return up(up(value + floor) / down(1 - g))


def _error(value, magnitude, k: int, eta: float = _ETA):
    g, floor = _allowance(k, eta)
    return Ball(value, up(up(g * positive_sum(magnitude, k, eta)) + floor))


def _two_sum(a, b):
    """Knuth reconstruction, with the exact differences of
    `Structax.ErrorBounds.FloatingPoint.twoSum` under gradual underflow.
    """
    s = a + b
    z = s - a
    return s, (a - (s - z)) + (b - z)


def _split(a):
    c = (2**27 + 1) * a
    high = c - (c - a)
    return high, a - high


def _two_prod(a, b):
    """Apply Dekker splitting only within its safe range.

    `Structax.ErrorBounds.FloatingPoint.twoProd` recombines the four pieces.
    If either factor lies outside [2^-450, 2^450] in magnitude, the
    least bit of a partial product might underflow. Carry the full
    single-product uncertainty for those entries instead of trusting a tail.
    """
    p = a * b
    safe = (
        (abs(a) >= 2.0**-450) & (abs(a) <= 2.0**450) & (abs(b) >= 2.0**-450) & (abs(b) <= 2.0**450)
    )
    ah, al = _split(np.where(safe, a, 0.0))
    bh, bl = _split(np.where(safe, b, 0.0))
    tail = al * bl - (((p - ah * bh) - al * bh) - ah * bl)
    radius = np.where(safe, 0.0, up(up(2 * _U * abs(p)) + _ETA))
    return p, np.where(safe, tail, 0.0), radius


def _compensated(a, b):
    """Reduce high parts by TwoSum, rounding only the sum of corrections.

    `Structax.ErrorBounds.FloatingPoint.compensated` bounds one correction.
    `Structax.ErrorBounds.FloatingPoint.compensated_node` combines both tails.
    """
    high, low, radius = _two_prod(a, b)
    while high.shape[1] > 1:
        if high.shape[1] % 2:
            high, low, radius = (np.pad(t, ((0, 0), (0, 1))) for t in (high, low, radius))
        high, carry = _two_sum(high[:, ::2], high[:, 1::2])
        low, first = _two_sum(low[:, ::2], low[:, 1::2])
        low, second = _two_sum(low, carry)
        radius = up(up(radius[:, ::2] + radius[:, 1::2]) + up(abs(first) + abs(second)))
    result, tail = _two_sum(high, low)
    return Ball(result, up(radius + abs(tail)))


class Ball(NamedTuple):
    """Componentwise absolute uncertainty, with arrays shaped (rows, columns)."""

    mid: np.ndarray
    rad: np.ndarray

    @classmethod
    def exact(cls, x: np.ndarray) -> "Ball":
        return cls(x.astype(np.float64, copy=False), np.zeros(x.shape))

    def map(self, f) -> "Ball":
        return Ball(f(self.mid), f(self.rad))

    def add(self, other: "Ball") -> "Ball":
        """Use `Structax.ErrorBounds.FloatingPoint.residual_tail` on a signed operand."""
        mid, tail = _two_sum(self.mid, other.mid)
        return Ball(mid, up(up(self.rad + other.rad) + abs(tail)))

    def scale(self, a, eft: bool) -> "Ball":
        if eft:
            p, tail, radius = _two_prod(a, self.mid)
            error = up(abs(tail) + radius)
        else:
            p = a * self.mid
            error = up(up(2 * _U * abs(p)) + _ETA)
        return Ball(p, up(error + up(abs(a) * self.rad)))

    def norm(self) -> tuple[Dyadic, Dyadic]:
        """Normalize before squaring. Restore the scale with integer arithmetic."""
        lo = np.maximum(0, down(abs(self.mid) - self.rad))
        hi = up(abs(self.mid) + self.rad)
        scale = hi.max()
        factor = Dyadic.of(scale)
        k = int(hi.size)
        g, floor = _allowance(k, _ETA)
        lower = np.sum(np.square(np.maximum(0, down(lo / scale))))
        upper = np.sum(np.square(up(hi / scale)))
        lower = np.maximum(0, down(down(lower - floor) / up(1 + g)))
        bottom, top = Dyadic.of(lower), Dyadic.of(positive_sum(upper, k))
        low, high = root(bottom)[0], root(top)[1]
        if not encloses(low, high, bottom) or not encloses(low, high, top):
            raise ValueError("Invalid norm enclosure")
        return factor * low, factor * high


def dense(a: np.ndarray, x: Ball, matmul: Matmul, eft: bool) -> Ball:
    """Include |A| times the incoming uncertainty once, on the original entries."""
    k = a.shape[1]
    if eft:
        parts = [_compensated(a, col) for col in x.mid.T]
        center = Ball(*(np.hstack(t) for t in zip(*parts, strict=True)))
    else:
        # Zero subnormal inputs explicitly. Flushing an *operand* can cost
        # tiny times a huge partner, not just tiny. Bound these terms separately.
        aa, xx = abs(a), abs(x.mid)
        sa, sx = (aa < _TINY) & (aa != 0), (xx < _TINY) & (xx != 0)
        left = np.where(sa, 0.0, a) if sa.any() else a
        right = np.where(sx, 0.0, x.mid) if sx.any() else x.mid
        p = matmul(left, right)
        mag = matmul(abs(left), abs(right))
        if p.dtype != np.float64 or mag.dtype != np.float64:
            raise UnverifiedPrecision("Matmul failed to preserve binary64")
        # A subnormal intermediate can be flushed on production or consumption.
        center = _error(p, mag, k, 2 * _TINY)
        if sa.any() or sx.any():
            lost = up(up(aa.max(axis=1, keepdims=True) * _TINY) + up(xx.max(axis=0) * _TINY))
            center = Ball(p, up(center.rad + up(k * lost)))
    if not x.rad.any():
        return center
    # The host elementwise reduction handles subnormal radius operands.
    incoming = np.einsum("ij,jk->ik", abs(a), x.rad)
    return Ball(center.mid, up(center.rad + positive_sum(incoming, k)))


def scatter(rows, count: int, terms: np.ndarray) -> np.ndarray:
    out = np.zeros((count, *terms.shape[1:]))
    np.add.at(out, rows, terms)
    return out


def accumulate(rows, count: int, terms: Ball, k: int) -> Ball:
    """Enclose a COO reduction, including repeated coordinates."""
    mid = scatter(rows, count, terms.mid)
    mag = scatter(rows, count, abs(terms.mid))
    incoming = positive_sum(scatter(rows, count, terms.rad), k)
    return Ball(mid, up(_error(mid, mag, k).rad + incoming))
