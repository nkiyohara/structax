"""What is measured to decide a status.

Tolerances scale with the problem. Pivots and eigenvalue gaps use `c · n · ε`
relative to their scale. Direct solves use `solve_tolerance` for the measured
backward error. These functions use kernels to emit instructions of the program.
"""

from typing import Any, NamedTuple

import numpy as np

from . import kernels as k
from .backends import array_dtype, backend_of, canonical_dtype, native_backend_of
from .backends.accuracy import Accuracy

Array = Any


_accuracy = Accuracy(
    k,
    canonical_dtype,
    lambda: canonical_dtype(k.constant(value=0, dtype="real")),
    backend_name=lambda *args: backend_of(*args).name,
)
tolerance = _accuracy.tolerance  # Compatibility for raw roundoff estimates.
pivot_tolerance = _accuracy.pivot_tolerance
gap_tolerance = _accuracy.gap_tolerance
midpoint_tolerance = _accuracy.midpoint_tolerance
structure_tolerance = _accuracy.structure_tolerance
orthogonality_tolerance = _accuracy.orthogonality_tolerance
relation_tolerance = _accuracy.relation_tolerance
cancellation_tolerance = _accuracy.cancellation_tolerance
solve_tolerance = _accuracy.solve_tolerance
backward_error = _accuracy.backward_error
backward_error_metrics = _accuracy.backward_error_metrics
within_tolerance = _accuracy.within_tolerance
at_most = _accuracy.at_most
residual = _accuracy.residual
combine = _accuracy.combine
quotient = _accuracy.quotient
scaled_length = _accuracy.scaled_length


def hermitian(a: Array) -> Array:
    """Check both triangles on a common binary scale before taking their difference."""
    if not int(a.shape[0]):
        return k.all(k.isfinite(a))
    magnitude = k.component_abs(a)
    largest = k.max(magnitude)
    _, exponent = k.frexp(largest)
    scaled = k.ldexp(a, -exponent)
    error = k.component_abs(scaled - k.conj(scaled).T)
    return k.all(error <= structure_tolerance(a.shape[0], a.dtype) * k.max(k.component_abs(scaled)))


def hermitian_pairs(a: Array) -> Array:
    """Compare adjoint entries on their own scale so large diagonals cannot mask skew.
    Cancellation can leave a tiny residual on just one side, so each pair is also
    measured against the geometric mean of its diagonal entries. The roots are taken
    before multiplying, so the diagonal product need not be representable."""
    magnitude = k.component_abs(a)
    scale = k.maximum(magnitude, magnitude.T)
    roots = k.sqrt(k.abs(k.diagonal(a)))
    scale = k.maximum(scale, roots[:, None] * roots[None, :])
    error = k.component_abs(a - k.conj(a).T)
    return k.all(error <= structure_tolerance(a.shape[0], a.dtype) * scale)


class SolveErrorBounds(NamedTuple):
    residual_norm: Array
    forward_error_upper: Array | None
    missing: str | None


def solve_error_bounds(result, *, inverse_norm_upper=None) -> SolveErrorBounds:
    """Report a conditional absolute solution error for a checked solve.

    The caller supplies an upper bound on ‖A⁻¹‖₂ for this system. Neither
    ‖A‖₂ nor a condition estimate supplies that premise. The implication
    assumes an exact residual norm and exact arithmetic, without bounding
    rounding in the measured residual or the product. Failed columns and
    invalid numerical premises yield NaN. A real scalar or array may
    broadcast to the measured residual shape without adding any axes
    or columns. The residual determines the device and precision.
    """
    residual = result.diagnostics.residual_norm
    upper = inverse_norm_upper
    if upper is not None:
        source = upper if hasattr(upper, "dtype") else np.asarray(upper)
        if array_dtype(source).kind not in "iuf":
            raise TypeError("inverse_norm_upper must be a real number or a real numeric array")
    # Diagnostics uses a plain Python NaN for an unmeasured norm. A measured
    # NumPy scalar can also be NaN, and np.float64 is a subclass of float.
    if residual is None or (type(residual) is float and np.isnan(residual)):
        return SolveErrorBounds(residual, None, "missing residual norm")
    if upper is None:
        return SolveErrorBounds(residual, None, "missing inverse norm upper bound")
    upper = native_backend_of(residual).asarray(upper, like=residual, dtype=array_dtype(residual))
    if np.broadcast_shapes(upper.shape, residual.shape) != residual.shape:
        raise ValueError("inverse_norm_upper must broadcast to the residual shape")
    valid = k.logical_and(k.eq(result.status, 0), k.isfinite(residual))
    valid = k.logical_and(valid, k.logical_and(k.isfinite(upper), k.gt(upper, 0)))
    bound = k.mul(residual, k.where(valid, upper, 1.0))
    return SolveErrorBounds(residual, k.where(valid, bound, float("nan")), None)


def joint_backward_error_bound(a_x: Array, x: Array, b: Array, bounds):
    """Upper bound on joint backward error using the original checked action.

    The product ||A|| ||x|| dominates ||Ax|| even for a zero solution. A
    supplied lower endpoint may tighten that estimate. The upper endpoint
    cannot certify an upper bound on the ratio. This is an exact-arithmetic
    implication conditional on the supplied action and norm evidence.

    `Structax.ErrorBounds.joint_backward` gives separate matrix and RHS
    perturbations for a single column. Other denominators change the claim.
    `Structax.ErrorBounds.rhs_backward` uses only the RHS norm.
    `Structax.ErrorBounds.matrix_backward` gives a rank-one correction and
    `Structax.ErrorBounds.matrix_relative` bounds it relative to the operator.
    `Structax.ErrorBounds.matrix_of_rhs` gives the weaker factor ε/(1−ε)
    when only the RHS-relative test passes.

    A solution error bound also needs stability. `Structax.ErrorBounds.forward`
    uses a bounded left inverse. `Structax.ErrorBounds.forward_coercive` uses
    a positive lower bound on the Hermitian part. These extra premises are
    outside this floating-point diagnostic.
    """
    directional = backward_error(a_x, x, b, None)
    if bounds.lower is None:
        return directional
    return -k.maximum(-directional, -backward_error(a_x, x, b, bounds.lower))


def column_norm(x):
    """The Euclidean norm of each column."""
    exponent, length = scaled_length(x)
    return k.ldexp(length, exponent)


def resolved(pivots: Array, scale: Array) -> Array:
    """Whether every pivot is finite and larger than `pivot_tolerance · |scale|`."""
    n = max(pivots.shape, default=1)
    magnitude = k.abs(pivots)
    threshold = k.mul(pivot_tolerance(n, magnitude.dtype), k.abs(scale))
    return k.all(k.logical_and(k.isfinite(pivots), k.gt(magnitude, threshold)))


def least_squares_error(
    a_x: Array, a_h_r: Array, x: Array, b: Array, norm: Array | None, *, power: Any = 0
) -> Array:
    """‖Aᴴ (b − A x)‖ / (‖A‖ (‖A‖ ‖x‖ + ‖b‖)) per column, with 0/0 = 0: the residual's
    departure from orthogonality to the range of A, relative to what rounding allows.
    2^power · `a_h_r` is Aᴴ (b − A x) applied by the operator's own definition, as `combine`
    returns it, so that it cannot underflow with the scale of b. Without a bound on
    ‖A‖ it is replaced by ‖A x‖ / ‖x‖, which can only be stricter."""

    log_x = _log_length(x)
    if norm is None:
        # At x=0 the action gives no positive lower estimate for ||A||.
        log_a = k.where(k.eq(log_x, -float("inf")), -float("inf"), _log_length(a_x) - log_x)
    else:
        log_a = _log_bound(norm)
    denominator = log_a + _log_denominator(log_a + log_x, _log_length(b))
    return k.where(
        k.all(k.isfinite(a_x), axis=0), _relative_length(a_h_r, denominator, power), float("nan")
    )


def least_squares_converged(a_x, normal, x, b, rtol, atol, *, residual, witness=None):
    """Test compatibility or stationarity with lower bounds measured on the original operator.

    `residual` is `residual(a_x, b)`, and `normal` is what `combine` makes of its images
    under Aᴴ.
    """
    log_x, log_ax = _log_length(x), _log_length(a_x)
    log_a = k.where(k.eq(log_x, -float("inf")), -float("inf"), log_ax - log_x)
    if witness is not None:
        direction, image = witness
        log_v = _log_length(direction)
        measured = _log_length(image) - log_v
        log_a = k.maximum(log_a, k.where(k.isfinite(measured), measured, -float("inf")))
    (power, a_h_r), unresolved = normal
    log_r = _log_norm(*residual.norm)
    log_atol = _log_bound(atol)
    compatible = _log_denominator(
        log_atol, _log_bound(rtol) + _log_denominator(_log_length(b), log_a + log_x)
    )
    stationary = _log_denominator(log_atol, _log_bound(rtol) + log_a + log_r)
    finite = k.logical_and(k.all(k.isfinite(a_x), axis=0), k.all(k.isfinite(a_h_r), axis=0))
    log_normal = k.maximum(_log_length(a_h_r, power), _log_norm(*unresolved))
    return k.logical_and(finite, k.where(log_r <= compatible, True, log_normal <= stationary))


def projected_error(projected_residual: Array, x: Array, b: Array, sigma_max: Array) -> Array:
    """‖Uᴴ r‖ / (σ_max ‖x‖ + ‖b‖) per column, with 0/0 = 0, for a residual r already
    projected onto the kept left singular vectors U; computed with the same scaling
    as `backward_error`."""
    denominator = _log_denominator(_log_bound(sigma_max) + _log_length(x), _log_length(b))
    return _relative_length(projected_residual, denominator)


def _log_length(vector, power=0):
    exponent, length = scaled_length(vector)
    return _log_norm(exponent + power, length)


def _log_norm(exponent, length):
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


def _relative_length(vector, log_denominator, power=0):
    numerator = _log_length(vector, power)
    both_zero = k.logical_and(k.eq(numerator, -float("inf")), k.eq(log_denominator, -float("inf")))
    return k.where(both_zero, 0, k.exp(numerator - log_denominator))
