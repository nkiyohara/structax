"""A sufficient numerical check that a square matrix is invertible."""

from typing import Any

from .. import kernels as k
from ..checks import pivot_tolerance

Array = Any


def certified_regular(matrix: Array, inverse: Array, error: Array | None = None) -> Array:
    """Whether a computed inverse X shows that A, and every matrix within the entrywise
    distance `error` of it, is invertible.

    Let M bound |A X − I| together with its own rounding and `error` · |X|. If M d < d / 2
    for some d > 0, then |A X − I| has norm below one in the maximum norm weighted
    by d, so A X and A are invertible. A singular A makes A X singular and fails for every
    X, however small pivots or a condition estimate came out. The power
    steps for d make the check independent of row and column scaling."""
    n = int(matrix.shape[0])
    if not n:
        return k.all(k.isfinite(k.abs(matrix)))
    identity = k.eye(n=n, dtype=matrix.dtype)
    magnitude = k.abs(inverse)
    rounding = k.matmul(k.abs(matrix), magnitude) + k.abs(identity)
    bound = k.abs(k.matmul(matrix, inverse) - identity)
    bound = bound + pivot_tolerance(n, magnitude.dtype) * rounding
    if error is not None:
        bound = bound + k.matmul(error, magnitude)
    weights = k.ones((n,), dtype=magnitude.dtype, like=magnitude)
    for _ in range(3):
        weights = k.matmul(bound, weights)
        weights = weights / k.max(weights)
    image = k.matmul(bound, weights)
    # A nonfinite entry or a weight lost to underflow compares false.
    return k.all((weights > 0) & (image < weights / 2))
