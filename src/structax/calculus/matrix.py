"""Materialization in the working precision of a query."""

from .. import kernels
from ..ir import ask
from ..operators import Dense, Identity, Orthonormal, Triangular
from ..queries import apply
from ..rules.forwarding import as_original


def matrix_array(a, dtype):
    """Materialize an operator in the requested dtype, using stored entries when available."""
    if isinstance(a, (Dense, Orthonormal)):
        return as_original(a.in_orientation(a.matrix), dtype)
    if isinstance(a, Triangular):
        return as_original(a.entries(), dtype)
    eye = kernels.eye(n=a.shape[1], dtype=dtype)
    return eye if isinstance(a, Identity) else as_original(ask(apply(a, eye)), dtype)
