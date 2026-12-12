"""Triangular factors with shared storage and explicit diagonal conventions."""

from ...kernels import Kernels
from ...operators import Triangular as Triangular
from ...operators import triangular as triangular
from ...rules.codecs import Codecs
from . import algebra


def packed_lu(packed):
    """Expose L and U over a single partial-pivoting LU buffer."""
    return triangular(packed, unit=True), triangular(packed, lower=False)


RULES = algebra.RULES
KERNELS = Kernels()
CODECS = Codecs(builtin=(Triangular,), plan_types=())
