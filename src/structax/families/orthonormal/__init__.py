"""Orthonormal factors in column orientation."""

from ... import kernels
from ...operators import orthonormal as orthonormal


def right_singular_vectors(vh):
    """Convert the Vᴴ returned by the thin SVD into orthonormal columns."""
    return orthonormal(kernels.conj(kernels.transpose(vh)))
