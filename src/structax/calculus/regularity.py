"""A sufficient numerical check that a square matrix is invertible."""

from typing import Any, NamedTuple

from .. import kernels as k
from ..checks import pivot_tolerance

Array = Any


class InverseCertificate(NamedTuple):
    """What a computed inverse X shows about A, and about every matrix within a given
    entrywise distance of it.

    Let M bound |A X − I| together with its own rounding and the distance times |X|. If
    M d ≤ θ d for some d > 0 and θ < 1/2, then |A X − I| has norm below one in the maximum
    norm weighted by d, so A X and A are invertible. A singular A makes A X singular
    and fails for every X, however small pivots or a condition estimate came out.
    The trace of M bounds the relative change of det A to first order."""

    valid: Array
    magnitude: Array
    weights: Array
    contraction: Array
    trace: Array

    def bound(self, y: Array) -> Array:
        """An entrywise upper bound of |A⁻¹| y for the columns y ≥ 0 of a certified A.

        |A⁻¹| ≤ |X| (I + M + M² + …), and y ≤ c d gives Mʲ y ≤ c θʲ d."""
        if not int(self.magnitude.shape[0]):
            return y
        scale = k.max(y / self.weights[:, None], axis=0)
        tail = 2 * self.contraction * self.weights[:, None] * scale[None, :]
        return k.matmul(self.magnitude, y + tail)


def certify_inverse(
    matrix: Array, inverse: Array, error: Array | None = None
) -> InverseCertificate:
    """Check a computed inverse. A few power steps choose the weights, which makes the
    outcome independent of row and column scaling."""
    n = int(matrix.shape[0])
    magnitude = k.abs(inverse)
    if not n:
        return InverseCertificate(k.all(k.isfinite(magnitude)), *(magnitude,) * 3, k.sum(magnitude))
    identity = k.eye(n=n, dtype=matrix.dtype)
    rounding = k.matmul(k.abs(matrix), magnitude) + k.abs(identity)
    bound = k.abs(k.matmul(matrix, inverse) - identity)
    bound = bound + pivot_tolerance(n, magnitude.dtype) * rounding
    if error is not None:
        bound = bound + k.matmul(error, magnitude)
    weights = k.ones((n,), dtype=magnitude.dtype, like=magnitude)
    for _ in range(3):
        weights = k.matmul(bound, weights)
        weights = weights / k.max(weights)
    contraction = k.max(k.matmul(bound, weights) / weights)
    # A nonfinite entry or a weight lost to underflow compares false.
    valid = k.all(weights > 0) & (contraction < 0.5)
    return InverseCertificate(valid, magnitude, weights, contraction, k.sum(k.diagonal(bound)))
