"""Substitution with a saved band factorization, over the whole range of the precision.

`banded_lu` scales a small band up, as A = 2^e A₀ with e ≤ 0, so that no product in the
factors of A₀ is lost. Then A⁻¹ b = A₀⁻¹ (2^−e b). The substitutions with L and U can still
leave the range where the solution does not. Plain arithmetic is used for the columns where
it cannot have lost a term, and the others carry an exponent with every entry.
"""

from dataclasses import replace

import numpy as np

from ...backends import canonical_dtype
from ...backends.operations import Operations
from ...kernels import Kernels, composite_kernel
from ...kernels.declare import inexact
from ...operators import BandedLU
from .pivoted import solve_with_exponents


def _substitute(ops, a, rhs):
    """The result of each of the two substitutions with the factors of A."""
    n, span, options = a.shape[0], a.lower + a.upper, {"orientation": a.orientation}

    def with_lower(x):
        options_lower = dict(options, lower=a.lower, upper=a.upper, unit_upper=True)
        return ops.banded_lu_solve(a.factors, a.pivots, x, **options_lower) if a.lower else x

    def with_upper(x):
        steps = ops.astype(ops.arange(a.pivots, n=n), dtype=canonical_dtype(a.pivots))
        return ops.banded_lu_solve(a.factors[: span + 1], steps, x, lower=0, upper=span, **options)

    stages = with_lower, with_upper
    first, second = stages if a.orientation in ("plain", "conjugate") else stages[::-1]
    middle = first(rhs)
    return middle, second(middle)


def _flops(factors, pivots, scale, vector, exponent, *, lower, upper, **_):
    # Columns that need exponents cost more, but they are rare.
    return factors.shape[1] * (2 * lower + upper + 1) * vector.shape[1]


@composite_kernel(
    result=lambda factors, pivots, scale, vector, exponent, **_: (
        vector.shape,
        inexact(factors, vector),
    ),
    flops=_flops,
    depth=lambda factors, *_, **__: factors.shape[1],
    kernel_class="trsm",
)
def scaled_band_solve(
    factors, pivots, scale, vector, exponent, *, lower, upper, orientation="plain", backend
):
    """A⁻¹ b for the factors of 2^(−scale) A and the columns b of `vector` · 2^`exponent`.

    `vector` is a matrix. `exponent` is zero, or has an entry for each real and imaginary
    part, of shape (parts, rows, columns). An entry of b may then lie outside the range.
    """
    ops, dtype = Operations(backend.kernels), inexact(factors, vector)
    # Real factors can meet a complex side. Both then need the same parts for each entry.
    factors, vector = (ops.astype(x, dtype=dtype) for x in (factors, vector))
    if not all(vector.shape):
        return vector
    precision = np.finfo(dtype)
    a = BandedLU(factors, pivots, lower, upper, orientation=orientation)
    exponent = exponent - scale

    def split(x):
        parts = (ops.real(x), ops.imag(x)) if dtype.kind == "c" else (x,)
        return ops.concatenate(tuple(part[None] for part in parts))

    def smallest(parts, axis=(0, 1)):
        """The size of the smallest nonzero part in each column."""
        size = ops.abs(parts)
        return -ops.max(ops.where(size != 0, -size, -precision.max), axis=axis)

    def power(size):
        return ops.frexp(size)[1]

    def substituted(x):
        """The middle and the last result for x · 2^`exponent` in plain arithmetic."""
        x = ops.ldexp(split(x), exponent)
        return _substitute(ops, a, x[0] if x.shape[0] == 1 else x[0] + 1j * x[1])

    given, scaled = split(vector), ops.ldexp(split(vector), exponent)
    middle, value = substituted(vector)
    middle, found, entries = split(middle), split(value), split(factors)
    # A product inside the substitutions takes one factor from L or U, and the other from a
    # column of b, of the middle result or of x. If all of them lie above the range by the
    # width of the mantissa, so do the differences between them.
    low = -ops.maximum(-smallest(scaled), ops.maximum(-smallest(middle), -smallest(found)))
    weak = -ops.maximum(-power(smallest(entries, axis=None)), 0)
    margin = power(low) + weak - (precision.minexp + precision.nmant + 2)
    # A quotient by a large pivot can also be lost. It is then a zero after the stage with U.
    quotients = found if orientation in ("plain", "conjugate") else middle
    strong = ops.maximum(power(ops.max(ops.abs(entries))), 0)
    kept = (margin > 0) & (ops.all(quotients != 0, axis=(0, 1)) | (margin > strong))
    kept = kept & ops.all(ops.isfinite(value), axis=0)
    kept = kept & ops.all((scaled != 0) | (given == 0), axis=(0, 1))

    def carried():
        fixed = backend.stop_gradient(vector)
        factors = replace(a, factors=backend.stop_gradient(a.factors))
        x = solve_with_exponents(factors, split(fixed), exponent, ops)
        # The solve is linear, so its derivative is the plain solve of a direction.
        return ops.where(kept, value, x + substituted(vector - fixed)[1])

    if backend.is_concrete(kept):
        return value if bool(ops.all(kept)) else carried()
    return backend.cond(~ops.all(kept), carried, lambda: value)


KERNELS = Kernels(scaled_band_solve)

scaled_band_solve = KERNELS.entry(scaled_band_solve)
