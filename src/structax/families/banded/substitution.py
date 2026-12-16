"""Substitution with a saved band factorization, over the whole range of the precision.

`banded_lu` scales a small band up, as A = 2^e A₀ with e ≤ 0, so that no product in the
factors of A₀ is lost. Then A⁻¹ b = A₀⁻¹ (2^−e b). One large entry of 2^−e b can overflow
when the solution does not, and one scale for the column would have to lose its small
entries instead. The solve is linear, so such a column is split into groups of entries
with scales of their own, and the solutions are added.
"""

import numpy as np

from ...backends import canonical_dtype
from ...backends.operations import Operations
from ...kernels import Kernels, composite_kernel
from ...kernels import structured as structured_kernels


@composite_kernel(
    result=lambda factors, pivots, scale, vector, exponent, **_: (vector.shape, vector.dtype),
    # A column that stays in the range takes one substitution. The others are rare.
    flops=lambda factors, pivots, scale, vector, exponent, **band: (
        structured_kernels.banded_lu_solve.flops(factors, pivots, vector, **band)
    ),
    depth=lambda factors, *_, **__: factors.shape[1],
    kernel_class="trsm",
)
def scaled_band_solve(
    factors, pivots, scale, vector, exponent, *, lower, upper, orientation="plain", backend
):
    """A⁻¹ b for the factors of 2^(−scale) A and the columns b of `vector` · 2^`exponent`.

    `vector` is a matrix in the precision of the factors. `exponent` is zero, or has an
    entry for each real and imaginary part, of shape (parts, rows, columns). An entry of b
    may then lie outside the range.
    """
    if not all(vector.shape):
        return vector
    ops, dtype = Operations(backend.kernels), canonical_dtype(vector)
    precision, unused = np.finfo(dtype), -(2**20)
    parts = (ops.real(vector), ops.imag(vector)) if dtype.kind == "c" else (vector,)
    parts = ops.concatenate(tuple(part[None] for part in parts))

    def solve(*groups, common=0):
        """2^common A⁻¹ b for each group of entries of b, substituted as 2^(shift − e) b."""
        scaled = [ops.ldexp(entries, exponent - scale + shift) for entries, shift in groups]
        scaled = ops.concatenate(tuple(scaled), axis=2)
        rhs = scaled[0] if scaled.shape[0] == 1 else scaled[0] + 1j * scaled[1]
        values = ops.banded_lu_solve(
            factors, pivots, rhs, lower=lower, upper=upper, orientation=orientation
        )
        width = vector.shape[1]
        return [
            ops.ldexp(values[:, i * width : (i + 1) * width], common - shift)
            for i, (_, shift) in enumerate(groups)
        ]

    # The binary exponent of each entry at the scale of the factors.
    _, size = ops.frexp(parts)
    size = size + exponent - scale
    finite = ops.isfinite(parts)
    used = finite & (parts != 0)
    tiny = used & (size <= precision.minexp)
    (whole,) = solve((ops.where(tiny, 0, parts), 0))
    in_range = ops.all(ops.isfinite(whole), axis=0)

    def grouped():
        def largest(group):
            return ops.max(ops.where(group, size, unused), axis=(0, 1))

        # The scale of a group leaves room above it for an inverse as large as 1/ε. Large
        # entries lose the fewest products at the scale of b, so that one comes first.
        top = precision.maxexp
        room = top - precision.nmant - 3
        large = ~finite | (used & (size > room))
        high, low = largest(finite & ~tiny), largest(tiny)
        down = -ops.maximum(high - room, 0)
        as_given = ops.maximum(down, scale - ops.maximum(high + scale - top, 0))
        up = ops.where(high == unused, 0, ops.maximum(room - high, 0))
        unit = ops.where(low == unused, 0, -low)
        # Solutions that are near the bottom of the range are added above it.
        common = -ops.maximum(-up, -unit)
        big, lowered, rest, small = solve(
            (ops.where(large, parts, 0), as_given),
            (ops.where(large, parts, 0), down),
            (ops.where(large | tiny, 0, parts), up),
            (ops.where(tiny, parts, 0), unit),
            common=common,
        )
        big = ops.where(ops.all(ops.isfinite(big), axis=0), big, lowered)
        # Next to entries below the range, a larger scale also keeps more of the others.
        raised = (low != unused) & (up > 0) & ops.all(ops.isfinite(rest), axis=0)
        small = ops.where(ops.isfinite(small), small, 0)
        return ops.where(
            in_range & ~raised,
            whole + ops.ldexp(small, -common),
            ops.ldexp(big + rest + small, -common),
        )

    again = ~ops.all(in_range) | ~ops.all(~tiny)
    if backend.is_concrete(again):
        return grouped() if again else whole
    return backend.cond(again, grouped, lambda: whole)


KERNELS = Kernels(scaled_band_solve)

scaled_band_solve = KERNELS.entry(scaled_band_solve)
