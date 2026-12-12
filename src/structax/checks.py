"""What is measured to decide a status.

Tolerances scale with the problem. A pivot, a residual or an eigenvalue gap is compared
with `c · n · ε` times the size of what it is measured against, never with an absolute
number, so rescaling the inputs does not change a status. These functions are written
with kernels, so they become instructions of the program like everything else.
"""

from typing import Any

import numpy as np

from . import kernels as k
from .backends import canonical_dtype, working_dtype
from .kernels.declare import inexact

Array = Any


def tolerance(n: int, dtype: Any, c: float = 8.0) -> float:
    """`c · n · ε` for the working precision of `dtype`."""
    dtype = canonical_dtype(dtype)
    if dtype.kind in "biu":
        dtype = working_dtype(dtype)
        if dtype == "real":
            dtype = canonical_dtype(k.constant(value=0, dtype="real"))
    return c * int(n) * np.finfo(dtype).eps


def hermitian(a: Array) -> Array:
    """Check both triangles on a common binary scale before taking their difference."""
    if not int(a.shape[0]):
        return k.all(k.isfinite(a))
    magnitude = k.component_abs(a)
    largest = k.max(magnitude)
    _, exponent = k.frexp(largest)
    scaled = k.ldexp(a, -exponent)
    error = k.component_abs(scaled - k.conj(scaled).T)
    return k.all(error <= tolerance(a.shape[0], a.dtype) * k.max(k.component_abs(scaled)))


def backward_error(a_x: Array, x: Array, b: Array, norm: Array | None) -> Array:
    """‖b − A x‖ / (norm ‖x‖ + ‖b‖) per column, in the 2-norm, with 0/0 = 0,
    where a lower bound on ‖A‖ gives an upper bound on the relative joint
    backward error. With `norm=None`, the action already evaluated provides
    the directional lower estimate ‖Ax‖ ≤ ‖A‖ ‖x‖.
    """
    # The ratio can be finite even when a physical column norm overflows.
    return _relative_error(a_x, x, norm, *_scaled_residual(a_x, b))


def backward_error_metrics(a_x: Array, x: Array, b: Array, norm: Array | None):
    """Return backward error, residual norm and RHS norm from one residual evaluation.

    The norms are unscaled physical 2-norms, per column. No operator action or
    additional norm reduction is performed; the error retains overflow-safe scaling.
    """
    residual, rhs_norm, exponent = _scaled_residual(a_x, b)
    error = _relative_error(a_x, x, norm, residual, rhs_norm, exponent)
    return error, k.ldexp(residual, exponent), k.ldexp(rhs_norm, exponent)


def _relative_error(a_x, x, norm, residual, rhs_norm, exponent):
    if norm is None:
        power, length = scaled_length(a_x)
        bound = k.ldexp(length, power - exponent)
    else:
        power, length = scaled_length(x)
        if np.isscalar(norm):
            norm = _scalar_like(norm, length)
        fraction, norm_power = k.frexp(norm)
        fraction = k.where(k.isfinite(norm), fraction, float("nan"))
        length = length * fraction
        power = power + norm_power - exponent
        # Put a large bound in its own units before adding or dividing.
        shift = k.where(k.eq(length, 0), 0, k.maximum(power, 0))
        bound = k.ldexp(length, power - shift)
        residual = k.ldexp(residual, -shift)
        rhs_norm = k.ldexp(rhs_norm, -shift)
    return k.div(residual, _nonzero(bound + rhs_norm))


def joint_backward_error_bound(a_x: Array, x: Array, b: Array, bounds):
    """Upper bound on joint backward error using the original checked action.

    The product ||A|| ||x|| dominates ||Ax|| even for a zero solution. A
    supplied lower endpoint may tighten that estimate. The upper endpoint
    cannot certify an upper bound on the ratio. This is an exact-arithmetic
    implication conditional on the supplied action and norm evidence.
    """
    directional = backward_error(a_x, x, b, None)
    if bounds.lower is None:
        return directional
    return -k.maximum(-directional, -backward_error(a_x, x, b, bounds.lower))


def within_tolerance(a_x: Array, b: Array, rtol: float, atol: float) -> Array:
    """Whether ‖b − A x‖ ≤ rtol ‖b‖ + atol per column, computed with the same scaling
    as `backward_error` so that very small and very large systems behave alike."""
    if isinstance(rtol, (int, float)) and isinstance(atol, (int, float)) and rtol == atol == 0:
        return k.all(k.logical_and(k.isfinite(a_x), k.eq(a_x, b)), axis=0)
    residual, rhs_norm, exponent = _scaled_residual(a_x, b)
    absolute = _scalar_like(atol, rhs_norm)
    threshold = k.add(k.mul(rtol, rhs_norm), k.ldexp(absolute, -exponent))
    return k.logical_and(k.isfinite(residual), k.le(residual, threshold))


def _scalar_like(value, array):
    return k.ones((), dtype=canonical_dtype(array), like=array) * value


def _scaled_residual(a_x, b):
    dtype = inexact(a_x, b)
    if canonical_dtype(b).kind in "biu":
        b = k.astype(b, dtype=dtype)
    if canonical_dtype(a_x).kind in "biu":
        a_x = k.astype(a_x, dtype=dtype)
    b_max = _column_max(b)
    _, exponent = k.frexp(k.maximum(b_max, _column_max(a_x)))
    # A common binary scale keeps adjacent inputs distinct and opposite extremes finite.
    difference = k.sub(k.ldexp(b, -exponent), k.ldexp(a_x, -exponent))
    r_power, r_length = scaled_length(difference)
    b_power, b_length = scaled_length(b, b_max)
    return k.ldexp(r_length, r_power), k.ldexp(b_length, b_power - exponent), exponent


def _column_max(x):
    magnitude = k.component_abs(x) if canonical_dtype(x).kind == "c" else k.abs(x)
    return (k.max if int(x.shape[0]) else k.sum)(magnitude, axis=0)


def _nonzero(x):
    return k.where(k.eq(x, 0), 1, x)


def scaled_length(x, largest=None):
    """The binary exponent and the Euclidean length in units of that power, per column."""
    # Safe scaling before summing squares: Blue (1978), Anderson (2017, Algorithm 978).
    if largest is None:
        largest = _column_max(x)
    _, exponent = k.frexp(largest)
    unit = k.ldexp(x, -exponent)
    return exponent, k.sqrt(k.sum_squares(unit))


def column_norm(x):
    """The Euclidean norm of each column."""
    exponent, length = scaled_length(x)
    return k.ldexp(length, exponent)


def resolved(pivots: Array, scale: Array) -> Array:
    """Whether every pivot is finite and larger than `tolerance · scale`."""
    n = max(pivots.shape, default=1)
    magnitude = k.abs(pivots)
    threshold = k.mul(tolerance(n, magnitude.dtype), k.abs(scale))
    return k.all(k.logical_and(k.isfinite(pivots), k.gt(magnitude, threshold)))


def least_squares_error(a_x: Array, a_h_r: Array, x: Array, b: Array, norm: Array | None) -> Array:
    """‖Aᴴ (b − A x)‖ / (‖A‖ (‖A‖ ‖x‖ + ‖b‖)) per column, with 0/0 = 0: the residual's
    departure from orthogonality to the range of A, relative to what rounding allows.
    `a_h_r` is Aᴴ (b − A x) applied by the operator's own definition. Without a bound on
    ‖A‖ it is replaced by ‖A x‖ / ‖x‖, which can only be stricter."""

    log_x = _log_length(x)
    if norm is None:
        # At x=0 the action gives no positive lower estimate for ||A||.
        log_a = k.where(k.eq(log_x, -float("inf")), -float("inf"), _log_length(a_x) - log_x)
    else:
        log_a = _log_bound(norm)
    denominator = log_a + _log_denominator(log_a + log_x, _log_length(b))
    return k.where(
        k.all(k.isfinite(a_x), axis=0), _relative_length(a_h_r, denominator), float("nan")
    )


def least_squares_converged(a_x, a_h_r, x, b, rtol, atol, *, witness=None):
    """Test compatibility or stationarity with lower bounds measured on the original operator."""
    log_x, log_ax = _log_length(x), _log_length(a_x)
    log_a = k.where(k.eq(log_x, -float("inf")), -float("inf"), log_ax - log_x)
    if witness is not None:
        direction, image = witness
        log_v = _log_length(direction)
        measured = _log_length(image) - log_v
        log_a = k.maximum(log_a, k.where(k.isfinite(measured), measured, -float("inf")))
    log_r = _log_length(b - a_x)
    log_atol = _log_bound(atol)
    compatible = _log_denominator(
        log_atol, _log_bound(rtol) + _log_denominator(_log_length(b), log_a + log_x)
    )
    stationary = _log_denominator(log_atol, _log_bound(rtol) + log_a + log_r)
    finite = k.logical_and(k.all(k.isfinite(a_x), axis=0), k.all(k.isfinite(a_h_r), axis=0))
    return k.logical_and(
        finite, k.where(log_r <= compatible, True, _log_length(a_h_r) <= stationary)
    )


def projected_error(projected_residual: Array, x: Array, b: Array, sigma_max: Array) -> Array:
    """‖Uᴴ r‖ / (σ_max ‖x‖ + ‖b‖) per column, with 0/0 = 0, for a residual r already
    projected onto the kept left singular vectors U; computed with the same scaling
    as `backward_error`."""
    denominator = _log_denominator(_log_bound(sigma_max) + _log_length(x), _log_length(b))
    return _relative_length(projected_residual, denominator)


def _log_length(vector):
    exponent, length = scaled_length(vector)
    return k.astype(exponent, dtype=canonical_dtype(length)) * np.log(2.0).item() + k.log(length)


def _log_bound(norm):
    if isinstance(norm, (int, float)):
        if norm == 0:
            return -float("inf")
        return float(np.log(norm)) if norm > 0 and np.isfinite(norm) else float("nan")
    return k.where(k.isfinite(norm), k.log(norm), float("nan"))


def _log_denominator(ax, b):
    # Products such as ||A||² ||x|| can overflow even if the final ratio is moderate.
    peak = k.maximum(ax, b)
    shift = k.where(k.isfinite(peak), peak, 0)
    return shift + k.log(k.exp(ax - shift) + k.exp(b - shift))


def _relative_length(vector, log_denominator):
    numerator = _log_length(vector)
    both_zero = k.logical_and(k.eq(numerator, -float("inf")), k.eq(log_denominator, -float("inf")))
    return k.where(both_zero, 0, k.exp(numerator - log_denominator))
