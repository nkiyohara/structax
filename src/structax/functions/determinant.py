"""Determinant closures for matrix functions."""

from .. import kernels
from ..calculus.closure_parts import Array
from ..ir import ask, guard, require
from ..operators import AppliedFunction
from ..queries import LogAbsDet, trace
from ..rules.core import reduction


@reduction(
    LogAbsDet,
    where=lambda a: a.function.name == "expm",
    proof="Structax.ExpClosures.logabsdet_exp",
)
def logabsdet_exp(a: AppliedFunction) -> Array:
    """The logarithm of the determinant magnitude of exp(A) is Re tr(A)."""
    value = ask(trace(a.operand))
    return guard(kernels.real(value), require(kernels.isfinite(value)))
