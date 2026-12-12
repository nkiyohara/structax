"""Triangular factors with shared storage and explicit diagonal conventions."""

from ...operators import triangular as triangular


def packed_lu(packed):
    """Expose L and U over a single partial-pivoting LU buffer."""
    return triangular(packed, unit=True), triangular(packed, lower=False)
