"""Real powers on tensor products of positive definite factors."""

from dataclasses import replace
from numbers import Real

from ...operators import AppliedFunction, Kronecker, kron
from ...properties import positive_definite
from ...queries import Apply, Query
from ...rules.core import Pullback, derivative, properties_of, reduction, tangent
from ...rules.forwarding import forward_query
from .derivatives import matrix_function_pullback, matrix_function_tangent
from .scalar import inv_sqrtm

_POWER = "Structax.SpectralDeriv.power_kronecker"


def _power_product(query):
    a = query.operator
    return (
        query.method is None
        and isinstance(a, AppliedFunction)
        and isinstance(a.operand, Kronecker)
        and (
            a.function.name == "sqrtm"
            or a.function is inv_sqrtm
            or a.function.name == "fractional_matrix_power"
            and isinstance(a.function.exponent, Real)
        )
        and all(positive_definite in properties_of(p) for p in a.operand.factors)
    )


def _distribute(a):
    return kron(*(a.function(p) for p in a.operand.factors))


def _child(query):
    return replace(query, operator=_distribute(query.operator))


@reduction(Query, where=_power_product, batchable=True, proof=_POWER)
def power_kronecker(query: Query):
    """A real power of positive definite tensor factors is the tensor of their powers."""
    return forward_query(query, _distribute(query.operator))


@derivative(
    Apply,
    where=_power_product,
    producers=(power_kronecker,),
    specializes=matrix_function_pullback,
    via=_child,
    proof=_POWER,
)
def power_kronecker_pullback(query: Apply, value, cotangent, *, delegate):
    """Differentiate the small factors and transpose their tensor product rule."""
    back = delegate(value, cotangent)
    return Pullback(back.arguments, lambda a: back.scalar(_distribute(a)))


@tangent(
    Apply,
    where=_power_product,
    producers=(power_kronecker,),
    specializes=matrix_function_tangent,
    via=_child,
    proof=_POWER,
)
def power_kronecker_tangent(query: Apply, value, d, *, delegate):
    """Differentiate each power on its own axis, then apply the tensor product rule."""
    return delegate(value, lambda f: d(lambda q: f(_child(q))))


rules = (power_kronecker, power_kronecker_pullback, power_kronecker_tangent)
