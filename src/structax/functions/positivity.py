"""Order properties of the built-in scalar functions."""

from ..operators import AppliedFunction, Operator
from ..properties import hermitian, positive_definite
from ..rules.core import fact
from ..rules.core import infer as infer


def _positive_function_kind(a, domain):
    from .matrix_functions.scalar import coshm, inv_sqrtm

    if domain == "hermitian":
        return a.function.name == "expm" or a.function is coshm
    return a.function.name in ("fractional_matrix_power", "sqrtm") or a.function is inv_sqrtm


@fact(
    positive_definite,
    when=hermitian,
    where=lambda a: _positive_function_kind(a, "hermitian"),
    proof="Structax.Algebra.positive_function",
)
def positive_hermitian_function(a: AppliedFunction) -> tuple[Operator, ...]:
    """Exponential and hyperbolic cosine are strictly positive on the real spectrum."""
    return (a.operand,)


@fact(
    positive_definite,
    when=positive_definite,
    where=lambda a: _positive_function_kind(a, "positive"),
    proof="Structax.Algebra.positive_function",
)
def positive_definite_function(a: AppliedFunction) -> tuple[Operator, ...]:
    """Real powers and square roots preserve a strictly positive spectrum."""
    return (a.operand,)
