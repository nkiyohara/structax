"""The same scaled residual arithmetic for traced rules and native solves."""

from typing import Any

import numpy as np

from .array_api import working_dtype

Array = Any


class Accuracy:
    """Bind per-column checks to symbolic kernels or one native operation table."""

    def __init__(self, kernels, dtype, default_dtype):
        self.k = kernels
        self.dtype = dtype
        self.default_dtype = default_dtype

    def tolerance(self, n: int, dtype: Any, c: float = 8.0) -> float:
        """`c · n · ε` for the working precision of `dtype`."""
        dtype = self.dtype(dtype)
        if dtype.kind in "biu":
            dtype = working_dtype(dtype)
            if dtype == "real":
                dtype = self.default_dtype()
        return c * int(n) * np.finfo(dtype).eps

    def solve_tolerance(self, n: int, dtype: Any) -> float:
        """Backward-error threshold for a direct solve in the returned dtype.

        At 8 n ε ≥ 1 the usual test accepts x = 0 for every nonzero RHS.
        Fall back to one rounding of the exact solution x to y. For binary
        round-to-nearest without underflow or overflow, ‖y − x‖ ≤ (ε/2) ‖y‖,
        so ‖b − A y‖ ≤ (ε/2) ‖A‖ ‖y‖. A lower norm estimate or rounding in
        the residual can make this conservative test fail.
        """
        # Scale by n in host precision. Even 8 * n can overflow in float16.
        budget = int(n) * float(self.tolerance(1, dtype))
        return budget if budget < 1 else float(self.tolerance(1, dtype, c=0.5))

    def backward_error(self, a_x: Array, x: Array, b: Array, norm: Array | None) -> Array:
        """‖b − A x‖ / (norm ‖x‖ + ‖b‖) per column, in the 2-norm, with 0/0 = 0,
        where a lower bound on ‖A‖ gives an upper bound on the relative joint
        backward error. With `norm=None`, the action already evaluated provides
        the directional lower estimate ‖Ax‖ ≤ ‖A‖ ‖x‖.
        """
        # The ratio can be finite even when a physical column norm overflows.
        return self._relative_error(a_x, x, norm, *self._scaled_residual(a_x, b))

    def backward_error_metrics(self, a_x: Array, x: Array, b: Array, norm: Array | None):
        """Return backward error, residual norm and RHS norm from one residual evaluation.

        The norms are unscaled physical 2-norms, per column. No operator action or
        additional norm reduction is performed; the error retains overflow-safe scaling.
        """
        residual, rhs_norm, exponent = self._scaled_residual(a_x, b)
        error = self._relative_error(a_x, x, norm, residual, rhs_norm, exponent)
        return error, self.k.ldexp(residual, exponent), self.k.ldexp(rhs_norm, exponent)

    def _relative_error(self, a_x, x, norm, residual, rhs_norm, exponent):
        if norm is None:
            power, length = self.scaled_length(a_x)
            bound = self.k.ldexp(length, power - exponent)
        else:
            power, length = self.scaled_length(x)
            if np.isscalar(norm):
                norm = self._scalar_like(norm, length)
            fraction, norm_power = self.k.frexp(norm)
            fraction = self.k.where(self.k.isfinite(norm), fraction, float("nan"))
            length = length * fraction
            power = power + norm_power - exponent
            # Put a large bound in its own units before adding or dividing.
            shift = self.k.where(self.k.eq(length, 0), 0, self.k.maximum(power, 0))
            bound = self.k.ldexp(length, power - shift)
            residual = self.k.ldexp(residual, -shift)
            rhs_norm = self.k.ldexp(rhs_norm, -shift)
        return self.k.div(residual, self._nonzero(bound + rhs_norm))

    def within_tolerance(self, a_x: Array, b: Array, rtol: float, atol: float) -> Array:
        """Whether ‖b − A x‖ ≤ rtol ‖b‖ + atol per column, computed with the same scaling
        as `backward_error` so that very small and very large systems behave alike."""
        if isinstance(rtol, (int, float)) and isinstance(atol, (int, float)) and rtol == atol == 0:
            return self.k.all(self.k.logical_and(self.k.isfinite(a_x), self.k.eq(a_x, b)), axis=0)
        residual, rhs_norm, exponent = self._scaled_residual(a_x, b)
        absolute = self._scalar_like(atol, rhs_norm)
        threshold = self.k.add(self.k.mul(rtol, rhs_norm), self.k.ldexp(absolute, -exponent))
        return self.k.logical_and(self.k.isfinite(residual), self.k.le(residual, threshold))

    def _scalar_like(self, value, array):
        return self.k.ones((), dtype=self.dtype(array), like=array) * value

    def _scaled_residual(self, a_x, b):
        dtype = working_dtype(self.dtype(a_x), self.dtype(b))
        if dtype == "real":
            dtype = self.default_dtype()
        if self.dtype(b).kind in "biu":
            b = self.k.astype(b, dtype=dtype)
        if self.dtype(a_x).kind in "biu":
            a_x = self.k.astype(a_x, dtype=dtype)
        b_max = self._column_max(b)
        _, exponent = self.k.frexp(self.k.maximum(b_max, self._column_max(a_x)))
        # A common binary scale keeps adjacent inputs distinct and opposite extremes finite.
        difference = self.k.sub(self.k.ldexp(b, -exponent), self.k.ldexp(a_x, -exponent))
        r_power, r_length = self.scaled_length(difference)
        b_power, b_length = self.scaled_length(b, b_max)
        return self.k.ldexp(r_length, r_power), self.k.ldexp(b_length, b_power - exponent), exponent

    def _column_max(self, x):
        magnitude = self.k.component_abs(x) if self.dtype(x).kind == "c" else self.k.abs(x)
        return (self.k.max if int(x.shape[0]) else self.k.sum)(magnitude, axis=0)

    def _nonzero(self, x):
        return self.k.where(self.k.eq(x, 0), 1, x)

    def scaled_length(self, x, largest=None):
        """The binary exponent and the Euclidean length in units of that power, per column."""
        # Safe scaling before summing squares: Blue (1978), Anderson (2017, Algorithm 978).
        if self.dtype(x).kind in "biu":
            dtype = working_dtype(self.dtype(x))
            x = self.k.astype(x, dtype=self.default_dtype() if dtype == "real" else dtype)
        if largest is None:
            largest = self._column_max(x)
        _, exponent = self.k.frexp(largest)
        unit = self.k.ldexp(x, -exponent)
        return exponent, self.k.sqrt(self.k.sum_squares(unit))
