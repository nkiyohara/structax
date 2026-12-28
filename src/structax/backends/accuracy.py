"""The same scaled residual arithmetic for traced rules and native solves.

Norms are pairs (power, length) that stand for 2^power · length. A residual, a
right-hand side and an absolute tolerance keep separate powers until they are
compared, so a large entry cannot make a small residual or tolerance vanish.
"""

from math import frexp, sqrt
from typing import Any, Literal, NamedTuple

import numpy as np
from array_api_compat import is_jax_array

from .array_api import working_dtype
from .base import is_torch_array
from .guarded_accuracy import (
    jax_eager_fast_error,
    jax_eager_fast_lengths,
    jax_guarded_backward_error_metrics,
    numpy_fast_error,
    numpy_fast_lengths,
    torch_compiled_backward_error_metrics,
    torch_residual_format,
)

Array = Any


def stored_norm_lower_bound(k, magnitude, peak, rank_bound, dtype):
    """Lower-bound ‖A‖₂ from disjoint stored entries of A (possibly a subset).

    Both the largest entry and ‖A‖_F / √rank_bound are lower bounds, since
    each singular value is at most ‖A‖₂. Normalize before squaring and divide
    before rescaling so even an unrepresentable Frobenius norm can be used.
    """
    if not magnitude.shape:
        return peak
    info = np.finfo(dtype)
    # A subnormal endpoint can round up by a large relative amount (e.g.
    # √3 times the smallest subnormal rounds to twice that value). Keep
    # the entry itself and avoid a division by a subnormal or zero.
    # In a backend's default precision the float64 threshold can become zero.
    tiny = k.constant(peak, value=float(info.tiny), dtype=dtype)
    normal = k.logical_and(k.isfinite(peak), k.ge(peak, tiny))
    divisor = k.where(normal, peak, 1)
    unit = magnitude / divisor
    # Even a sum of unit squares can exceed the range of half precision.
    if dtype == np.float16:
        unit = k.astype(unit, dtype=np.float32)
    energy = k.sum(k.sum_squares(unit))
    gain = k.sqrt(k.maximum(energy / rank_bound, 1))
    # If the improved endpoint would overflow, keep the entry witness.
    gain = k.where(k.lt(peak, float(info.max) / gain), gain, 1)
    result = peak * gain
    if dtype == np.float16:
        result = k.astype(result, dtype=dtype)
    return k.where(normal, result, peak)


def spectral_gap(n: int, precision: np.finfo) -> float:
    """Relative separation used both in operator simplification and at execution."""
    return float(8.0 * int(n) * precision.eps)


def residual_format(a_dtype, b_dtype, default_dtype=None):
    """The dtype of b − A x, whether each operand needs a cast, and its exponent range.

    A cast changes only the precision, since a real operand may meet a complex one.
    """
    dtype = working_dtype(a_dtype, b_dtype)
    if dtype == "real":
        dtype = default_dtype()
    info = np.finfo(dtype)
    casts = tuple(
        source.kind not in "fc" or np.finfo(source).dtype != info.dtype
        for source in (a_dtype, b_dtype)
    )
    return np.dtype(dtype).name, *casts, int(info.maxexp), int(info.nmant)


class Residual(NamedTuple):
    """The norm of a residual, its two scaled parts, and what products with them can lose."""

    norm: Any
    parts: tuple
    losses: tuple
    rows: int


class Accuracy:
    """Bind per-column checks to symbolic kernels or one native operation table."""

    def __init__(self, kernels, dtype, default_dtype, *, backend_name=None):
        self.k = kernels
        self.dtype = dtype
        self.default_dtype = default_dtype
        self._backend_name = backend_name

    def _precision(self, dtype: Any) -> np.finfo:
        dtype = self.dtype(dtype)
        if dtype.kind in "biu":
            dtype = working_dtype(dtype)
            if dtype == "real":
                dtype = self.default_dtype()
        return np.finfo(dtype)

    def _roundoff(self, n: int, dtype: Any, c: float = 8.0) -> float:
        """`c · n · ε` for the working precision of `dtype`."""
        return float(c * int(n) * self._precision(dtype).eps)

    # Compatibility for callers measuring raw roundoff. Decisions below
    # share only the arithmetic, so changing one policy cannot retune another.
    tolerance = _roundoff

    def pivot_tolerance(self, n: int, dtype: Any, *, c: float = 8.0) -> float:
        """Relative numerical-zero floor for pivots, divisors and rank.

        Require magnitude strictly above c n ε times the local entry or
        singular-value scale. This first-order allowance for elimination
        roundoff is uncapped. At c n ε ≥ 1 even the largest entry may fail.
        """
        return self._roundoff(n, dtype, c)

    def gap_tolerance(self, n: int, dtype: Any) -> float:
        """Relative separation floor for spectral nodes and selection cuts.

        Compare distances strictly against 8 n ε times the spectral scale
        (one for normalized data). Below this first-order perturbation scale
        individual directions may be ambiguous. This is no conditioning
        guarantee for nonnormal spectra.
        """
        return spectral_gap(n, self._precision(dtype))

    def midpoint_tolerance(
        self,
        dtype: Any,
        *,
        rule: Literal["balanced", "frechet", "singular"] = "balanced",
        n: int = 1,
    ) -> float:
        """Relative spacing for switching a smooth divided difference to its midpoint slope.

        The balanced cutoff ε^(1/3) trades quadratic slope error against
        ε / spacing from subtraction. Fréchet actions use √(8 ε) so the
        omitted quadratic term stays at roundoff on the local node scale.
        Singular maps only merge numerical splits of repeated nodes, within
        8 n ε of the larger singular value for ambient dimension n.
        """
        if rule == "singular":
            return self._roundoff(n, dtype)
        if rule == "frechet":
            return self._roundoff(1, dtype) ** 0.5
        if rule == "balanced":
            return self._roundoff(1, dtype, 1.0) ** (1 / 3)
        raise ValueError(f"Unknown midpoint rule {rule!r}")

    def structure_tolerance(self, n: int, dtype: Any, *, c: float = 8.0) -> float:
        """Allow defects ≤ c n ε times the scale of a structural identity.

        This covers accumulated rounding in symmetry, phase and other
        promises, with unit scale for normalized quantities. Like any
        linear roundoff estimate it is informative only for c n ε ≪ 1.
        """
        return self._roundoff(n, dtype, c)

    def orthogonality_tolerance(self, n: int, dtype: Any, *, c: float = 8.0) -> float:
        """Allow c n ε for n-term inner products of normalized vectors.

        Use unit scale against identity, or multiply by the operand scale
        for projections. The first-order model assumes c n ε ≪ 1.
        """
        return self._roundoff(n, dtype, c)

    def relation_tolerance(self, n: int, dtype: Any, *, c: float = 8.0) -> float:
        """Relative defect budget for auxiliary equations and reconstructions.

        Allow ≤ c n ε times the reference action or data scale for n-term
        accumulation, with larger factors for multistage decompositions.
        This uncapped estimate assumes c n ε ≪ 1. Direct solves and least
        squares use the bounded solve_tolerance instead.
        """
        return self._roundoff(n, dtype, c)

    def cancellation_tolerance(self, n: int, dtype: Any) -> float:
        """Resolve a sum above 8 n ε times the sum of absolute terms.

        This first-order accumulation estimate screens cancellation when
        8 n ε is small. At or above one it can reject even like-signed sums.
        """
        return self._roundoff(n, dtype)

    def solve_tolerance(self, n: int, dtype: Any) -> float:
        """Direct backward error or least-squares stationarity, per column.

        Accept normalized error ≤ 8 n ε / (1 + 8 n √ε) in the returned
        precision for n ≥ 0, including zero budget for an empty system.

        Require η/(8 n ε) + η/√ε ≤ 1. The first term budgets accumulated
        roundoff. The second reserves half the significand for accuracy in
        the measured residual (η² ≤ ε). The policy screens residuals and
        gives no forward-error guarantee.
        """
        info = self._precision(dtype)
        eps = float(info.eps)
        # Only the denominator varies, so rounding cannot reverse the
        # ordering even when the dimension loses bits in host precision.
        scale = 8 * int(n)
        cutoff = eps / (sqrt(eps) + 1 / scale) if scale else 0.0
        # Execution, the SSA check and the exact audit use the same literal.
        return float(info.dtype.type(cutoff))

    def backward_error(self, a_x: Array, x: Array, b: Array, norm: Array | None) -> Array:
        """‖b − A x‖ / (norm ‖x‖ + ‖b‖) per column, in the 2-norm, with 0/0 = 0,
        where a lower bound on ‖A‖ gives an upper bound on the relative joint
        backward error. With `norm=None`, the action already evaluated provides
        the directional lower estimate ‖Ax‖ ≤ ‖A‖ ‖x‖.
        """
        fast = self._guarded_metrics(a_x, x, b, norm)
        if fast is not None:
            return fast[0]
        # The ratio can be finite even when a physical column norm overflows.
        residual, rhs, exponent = self._lengths(a_x, b)
        if exponent is None:
            error = self._fast_error_from_lengths(a_x, x, b, norm, residual[1], rhs[1])
            if error is not None:
                return error
            return self._relative_error(a_x, x, norm, residual, rhs, 0)
        return self._relative_error(a_x, x, norm, residual, rhs, exponent)

    def backward_error_metrics(
        self, a_x: Array, x: Array, b: Array, norm: Array | None
    ) -> tuple[Array, Array, Array]:
        """Return backward error, residual norm and RHS norm from one residual evaluation.

        The norms are unscaled physical 2-norms, per column. No operator action or
        additional norm reduction is performed; the error retains overflow-safe scaling.
        """
        emit = getattr(self.k, "backward_error_metrics", None)
        if emit is not None and emit.tracing() and self._active_backend_name(a_x, b) is None:
            if norm is None:
                return emit(a_x, a_x, b)
            if isinstance(norm, (int, float, np.integer, np.floating)) and not isinstance(
                norm, (bool, np.bool_)
            ):
                real_dt = np.finfo(np.dtype(self._residual_format(a_x, b)[0])).dtype
                norm = self.k.constant(b, value=float(norm), dtype=real_dt)
            return emit(a_x, x, b, norm)
        fast = self._guarded_metrics(a_x, x, b, norm)
        if fast is not None:
            return fast
        residual, rhs, exponent = self._lengths(a_x, b)
        if exponent is None:
            r_norm, b_norm = residual[1], rhs[1]
            error = self._fast_error_from_lengths(a_x, x, b, norm, r_norm, b_norm)
            if error is None:
                error = self._relative_error(a_x, x, norm, residual, rhs, 0)
            return error, r_norm, b_norm
        error = self._relative_error(a_x, x, norm, residual, rhs, exponent)
        r_phys, b_phys = (self.k.ldexp(length, power) for power, length in (residual, rhs))
        return error, r_phys, b_phys

    def _backward_error_metrics_scaled(
        self, a_x: Array, x: Array, b: Array, norm: Array | None
    ) -> tuple[Array, Array, Array]:
        """Full ``frexp``/``ldexp`` scaled metrics used as the robust fallback."""
        residual, rhs, exponent = self._lengths_scaled(a_x, b)
        error = self._relative_error(a_x, x, norm, residual, rhs, exponent)
        r_phys, b_phys = (self.k.ldexp(length, power) for power, length in (residual, rhs))
        return error, r_phys, b_phys

    def _active_backend_name(self, *operands: Array) -> str | None:
        if any(
            not (is_torch_array(v) or is_jax_array(v) or isinstance(v, (np.ndarray, np.generic)))
            for v in operands
        ):
            return None
        if all(is_torch_array(v) for v in operands):
            return "torch"
        if any(is_jax_array(v) for v in operands):
            return "jax"
        # NumPy arrays follow Structax's active backend when going through structax.kernels,
        # and stay NumPy when invoked through NumPy's own NativeOperations.
        if self._backend_name is not None:
            return self._backend_name(*operands)
        if getattr(self.k, "__dict__", {}).get("xp") is np:
            return "numpy"
        return None

    def _guarded_metrics(
        self, a_x: Array, x: Array, b: Array, norm: Array | None
    ) -> tuple[Array, Array, Array] | None:
        """Backend-dispatched guarded normal-range path for traced JAX and compiled PyTorch."""
        operands = (a_x, b) if norm is None else (a_x, x, b)
        backend_name = self._active_backend_name(*operands)
        if backend_name == "torch":
            return torch_compiled_backward_error_metrics(self, a_x, x, b, norm)
        if backend_name == "jax":
            if self.dtype(a_x).kind in "biu" or self.dtype(b).kind in "biu":
                return None
            from jax.core import Tracer

            all_args = (*operands, norm) if norm is not None else operands
            if not any(isinstance(v, Tracer) for v in all_args):
                # Eager JAX runs through _lengths/_fast_error_from_lengths to avoid
                # lax.cond eager compilation overhead and preserve single-_lengths reuse.
                return None
            res_dtype = np.dtype(self._residual_format(a_x, b)[0])
            return jax_guarded_backward_error_metrics(self, a_x, x, b, norm, res_dtype)
        return None

    def _fast_error_from_lengths(self, a_x, x, b, norm, r_norm, b_norm):
        res_dtype = np.dtype(self._residual_format(a_x, b)[0])
        backend_name = self._active_backend_name(a_x, b)
        if backend_name == "numpy":
            return numpy_fast_error(a_x, x, norm, r_norm, b_norm, res_dtype)
        if backend_name == "jax":
            return jax_eager_fast_error(a_x, x, norm, r_norm, b_norm, res_dtype)
        return None

    def _relative_error(self, a_x, x, norm, residual, rhs, exponent):
        # A ratio needs one common power, here that of the larger of b and A x.
        residual, rhs_norm = (
            self.k.ldexp(length, power - exponent) for power, length in (residual, rhs)
        )
        if norm is None:
            power, length = self.scaled_length(a_x)
            bound = self.k.ldexp(length, power - exponent)
        else:
            power, length = self.scaled_length(x)
            if isinstance(norm, (int, float, np.integer, np.floating)):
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
        """Whether ‖b − A x‖ ≤ rtol ‖b‖ + atol per column, at any scale of the three terms."""
        if isinstance(rtol, (int, float)) and isinstance(atol, (int, float)) and rtol == atol == 0:
            return self.k.all(self.k.logical_and(self.k.isfinite(a_x), self.k.eq(a_x, b)), axis=0)
        residual, rhs, _ = self._lengths_scaled(a_x, b)
        return self.at_most(residual, (rtol, rhs), (atol,))

    def at_most(self, value, *terms):
        """Whether a finite norm is at most a finite sum of products of nonnegative factors.

        The norm is a pair (power, length). So is a factor, unless it is a number or
        an array. All terms are divided by the largest of them. What underflows is then
        negligible against that one, and a zero bound admits only a zero norm.
        """
        power, length = value
        products = []
        for factors in terms:
            literal = [isinstance(f, (int, float)) for f in factors]
            if any(number and f == 0 for number, f in zip(literal, factors, strict=True)):
                continue
            exponent, fraction = self._product(factors, self.dtype(length))
            if all(literal):
                fraction = self._scalar_like(fraction, length)
            else:
                # The power of a zero product must not become the common one.
                exponent = self.k.where(self.k.eq(fraction, 0), power, exponent)
            products.append((exponent, fraction))
        largest = power
        for exponent, _ in products:
            largest = self.k.maximum(largest, exponent)
        bound = self._scalar_like(0, length)
        for exponent, fraction in products:
            bound = bound + self.k.ldexp(fraction, exponent - largest)
        within = self.k.le(self.k.ldexp(length, power - largest), bound)
        # An infinite factor is an overflow, not a tolerance that admits everything.
        finite = self.k.logical_and(self.k.isfinite(length), self.k.isfinite(bound))
        return self.k.logical_and(finite, within)

    def quotient(self, x, y):
        """‖x‖ / ‖y‖ per column as a pair (power, length), or zero where y vanishes."""
        (power, length), (unit, divisor) = self.scaled_length(x), self.scaled_length(y)
        vanishes = self.k.eq(divisor, 0)
        length = self.k.where(vanishes, 0, length)
        return power + -unit, self.k.div(length, self.k.where(vanishes, 1, divisor))

    def _product(self, factors, dtype):
        """The power and the fraction of a product of numbers, arrays and pairs."""
        ordinary = int(np.finfo(dtype).maxexp) // 4
        power, fraction = 0, 1.0
        for factor in factors:
            if isinstance(factor, tuple):
                exponent, value = factor
            elif isinstance(factor, (int, float)):
                # The number itself can lie outside the range of the working precision.
                # One of ordinary size stays the literal that the caller wrote.
                value, exponent = frexp(factor)
                if abs(exponent) <= ordinary:
                    value, exponent = float(factor), 0
            else:
                value, exponent = self.k.frexp(factor)
            power, fraction = exponent + power, value * fraction
        return power, fraction

    def _scalar_like(self, value, array):
        return self.k.ones((), dtype=self.dtype(array), like=array) * value

    def residual(self, a_x, b, bounds=()):
        """The residual b − A x of each column, prepared for the adjoint of A.

        One scale cannot hold every residual: a product of Aᴴ with a small row can vanish
        beside a large row, and yet decide whether Aᴴ r is small. The rows are therefore split
        where they fall below about the square root of the range under the largest one, and
        each part has its own power. `parts` are two pairs (power, vector). Apply Aᴴ to both
        vectors and pass the images to `combine`.

        A part lifts its smallest row above one by the length of a significand if it can.
        Products with the smallest normal entries of A then stay normal, and so do their
        differences. `bounds` estimate ‖A‖, each as a tuple of factors as in `at_most`. They
        keep products with a large A finite.
        """
        _, _, _, maxexp, nmant = self._residual_format(a_x, b)
        _, _, (power, exponents, offset, difference) = self._difference(a_x, b)
        length = self._length(self.k.ldexp(difference, offset + -power))
        half = maxexp // 2 - 1
        digits = nmant + 1
        limit = self._room(bounds, half + digits, maxexp, length)
        split = power - half
        parts, losses = [], []
        for rows in (self.k.le(split + 1, exponents), self.k.le(exponents, split)):
            rows = self.k.logical_and(rows, self.k.ne(difference, 0))
            top = self._maximum(self.k.where(rows, exponents, split))
            room = self._maximum(top + -self.k.where(rows, exponents, top)) + (1 + digits)
            shift = -self.k.maximum(-room, -limit)
            vector = self.k.ldexp(self.k.where(rows, difference, 0), offset + (shift + -top))
            parts.append((top + -shift, self._joined(vector, a_x, b)))
            # Each product below the smallest normal number can be lost. So can a row that
            # falls below it already here, times any entry of A.
            lowest = 2 - maxexp
            entry = self.k.where(
                self.k.le(room, shift + (digits + maxexp - 2)), lowest, lowest + maxexp
            )
            losses.append((top + -shift + entry, self.k.le(room, shift)))
        rows = int(difference.shape[0]).bit_length() + 2
        return Residual((power, length), tuple(parts), tuple(losses), rows)

    def _room(self, bounds, default, maxexp, length):
        """How far above one a vector may reach before Aᴴ is applied to it."""
        largest = None
        for factors in bounds:
            power, fraction = self._product(factors, self.dtype(length))
            known = self.k.logical_and(self.k.isfinite(fraction), self.k.ne(fraction, 0))
            _, exponent = self.k.frexp(self.k.where(known, fraction, 1))
            exponent = self.k.where(known, exponent + power, -4 * maxexp)
            largest = exponent if largest is None else self.k.maximum(largest, exponent)
        if largest is None:
            return min(default, maxexp - 2)
        room = self.k.where(
            self.k.le(largest, -4 * maxexp), default, self.k.maximum(3 * maxexp // 4 + -largest, 0)
        )
        return -self.k.maximum(-room, 2 - maxexp)

    def combine(self, residual, images):
        """Aᴴ r as a pair (power, vector), and a bound on what the two products lost.

        `images` are Aᴴ applied to the vectors of `residual`. The vector holds the real parts
        of a complex Aᴴ r above its imaginary parts. The bound is a norm, zero if every product
        with a normal entry of A is represented.

        The images can cancel in one coordinate and leave a much smaller one to decide. Each
        coordinate therefore has its own power until they are added.
        """
        _, _, _, maxexp, _ = self._residual_format(*images)
        images = [
            self._components(image) if self.dtype(image).kind == "c" else image for image in images
        ]
        powers = [
            self._exponents(image, power, maxexp)
            for (power, _), image in zip(residual.parts, images, strict=True)
        ]
        common = self.k.maximum(*powers)
        total = self.k.add(
            *(
                self.k.ldexp(image, power + -common)
                for (power, _), image in zip(residual.parts, images, strict=True)
            )
        )
        power = self._maximum(self._exponents(total, common, maxexp))
        lost = self.k.maximum(
            *(self.k.where(exact, -8 * maxexp, power) for power, exact in residual.losses)
        )
        exact = self.k.logical_and(*(exact for _, exact in residual.losses))
        unresolved = self.k.where(exact, self._scalar_like(0, residual.norm[1]), 1)
        columns = int(images[0].shape[0]).bit_length()
        vector = self.k.ldexp(total, common + -power)
        return (power, vector), (lost + (residual.rows + columns), unresolved)

    def _exponents(self, x, power, maxexp):
        """The exponents of the real entries of 2^power · x. That of a zero is below all others."""
        _, exponents = self.k.frexp(x)
        return self.k.where(self.k.eq(x, 0), -8 * maxexp, exponents + power)

    def _lengths_scaled(self, a_x, b):
        """Pure ``frexp``/``ldexp`` scaled norms of ``b - A x`` and ``b``."""
        name, _, cast_b, _, _ = self._residual_format(a_x, b)
        if cast_b:
            b = self.k.astype(b, dtype=np.dtype(name))
        exponent, b_max, (power, _, offset, difference) = self._difference(a_x, b)
        length = self._length(self.k.ldexp(difference, offset + -power))
        return (power, length), self.scaled_length(b, b_max), exponent

    def _lengths(self, a_x, b):
        """The norms of b − A x and b, and the exponent of the larger of A x and b."""
        if self.dtype(a_x).kind in "fc" and self.dtype(b).kind in "fc":
            backend_name = self._active_backend_name(a_x, b)
            if backend_name in ("numpy", "jax"):
                res_dtype = np.dtype(self._residual_format(a_x, b)[0])
                fast = (
                    numpy_fast_lengths(a_x, b, res_dtype)
                    if backend_name == "numpy"
                    else jax_eager_fast_lengths(a_x, b, res_dtype)
                )
                if fast is not None:
                    return (0, fast[0]), (0, fast[1]), None
        return self._lengths_scaled(a_x, b)

    def _residual_format(self, a_x, b):
        if is_torch_array(a_x) and is_torch_array(b):
            return torch_residual_format(a_x.dtype, b.dtype)
        return residual_format(self.dtype(a_x), self.dtype(b), self.default_dtype)

    def _difference(self, a_x, b):
        """The exponent of the larger operand, max |b| and the residual, per column.

        The residual is (power, exponents, offset, difference): about the exponent of its
        largest entry, those of all entries, and b − A x = 2^offset · difference. Each entry
        has its own offset, so no row loses digits to another. A small entry is lifted,
        which is exact and keeps the difference of neighbors normal on a processor that
        flushes subnormal numbers. A large one is halved, also exactly, so that opposite
        extremes stay finite. The imaginary parts of a complex column are further rows.
        """
        name, cast_a, cast_b, maxexp, nmant = self._residual_format(a_x, b)
        if cast_a:
            a_x = self.k.astype(a_x, dtype=np.dtype(name))
        if cast_b:
            b = self.k.astype(b, dtype=np.dtype(name))
        if "c" in (self.dtype(a_x).kind, self.dtype(b).kind):
            a_x, b = self._components(a_x), self._components(b)
        magnitude = self._magnitude(b)
        b_max = self._maximum(magnitude)
        magnitude = self.k.maximum(magnitude, self._magnitude(a_x))
        _, exponent = self.k.frexp(self._maximum(magnitude))
        # Cotangents pass through 2^-offset, so lift only below the middle of the range.
        small = self.k.le(magnitude, 2.0 ** (maxexp // 2 - nmant))
        offset = self.k.where(small, -(nmant + 1), 1)
        shift = -offset
        difference = self.k.sub(self.k.ldexp(b, shift), self.k.ldexp(a_x, shift))
        # A zero has no exponent. The smallest normal number stands in for it. That is below
        # every other entry before the offsets, and at most a few digits above it after them.
        magnitude = self.k.maximum(self._magnitude(difference), 2.0 ** (2 - maxexp))
        _, exponents = self.k.frexp(magnitude)
        exponents = exponents + offset
        return exponent, b_max, (self._maximum(exponents), exponents, offset, difference)

    def _components(self, x):
        """The real parts of a column above its imaginary parts."""
        parts = (self.k.real(x), self.k.imag(x)) if self.dtype(x).kind == "c" else (x, x * 0)
        return self.k.concatenate(list(parts), axis=0)

    def _joined(self, vector, a_x, b):
        """Undo `_components`."""
        if "c" not in (self.dtype(a_x).kind, self.dtype(b).kind):
            return vector
        n = int(b.shape[0])
        return self.k.complex(vector[:n], vector[n:])

    def _magnitude(self, x):
        return self.k.component_abs(x) if self.dtype(x).kind == "c" else self.k.abs(x)

    def _maximum(self, x):
        return (self.k.max if int(x.shape[0]) else self.k.sum)(x, axis=0)

    def _column_max(self, x):
        return self._maximum(self._magnitude(x))

    def _nonzero(self, x):
        return self.k.where(self.k.eq(x, 0), 1, x)

    def scaled_length(self, x, largest=None):
        """The binary exponent and the Euclidean length in units of that power, per column."""
        # Safe scaling before summing squares: Blue (1978), Anderson (2017, Algorithm 978).
        exponent, unit = self._unit(x, largest)
        return exponent, self._length(unit)

    def _unit(self, x, largest=None):
        if self.dtype(x).kind in "biu":
            dtype = working_dtype(self.dtype(x))
            x = self.k.astype(x, dtype=self.default_dtype() if dtype == "real" else dtype)
        if largest is None:
            largest = self._column_max(x)
        _, exponent = self.k.frexp(largest)
        return exponent, self.k.ldexp(x, -exponent)

    def _length(self, unit):
        sq = self.k.sum_squares(unit)
        if is_torch_array(sq) or is_jax_array(sq):
            # Guard sqrt(0) on autodiff backends so zero-RHS and flushed subnormal
            # columns keep finite zero cotangents without altering symbolic IR.
            zero = self.k.eq(sq, 0)
            return self.k.where(zero, 0, self.k.sqrt(self.k.where(zero, 1, sq)))
        return self.k.sqrt(sq)
