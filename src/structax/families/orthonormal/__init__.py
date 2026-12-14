"""Orthonormal factors in column orientation."""

from ... import kernels
from ...kernels import Kernels
from ...operators import Orthonormal as Orthonormal
from ...operators import orthonormal as orthonormal
from ...rules.codecs import Codecs


def right_singular_vectors(vh):
    """Convert the Vᴴ returned by the thin SVD into orthonormal columns."""
    return orthonormal(kernels.conj(kernels.transpose(vh)))


RULES = ()
KERNELS = Kernels()
CODECS = Codecs(builtin=(Orthonormal,), plan_types=())
