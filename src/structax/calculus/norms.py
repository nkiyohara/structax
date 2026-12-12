"""Differentials of spectral and Frobenius norms."""

from dataclasses import replace
from typing import Any

from .. import kernels as k
from ..ir import ask, guard, require
from ..operators import (
    Dense,
    Diagonal,
)
from ..queries import (
    Norm,
    svdvals,
    trace,
)
from ..rules.core import Pullback, derivative, tangent
from .lowrank import PROOF


def _normalized(a, value):
    denominator = k.where(value > 0, value, 1)
    if isinstance(a, Dense):
        return replace(a, matrix=a.matrix / denominator)
    if isinstance(a, Diagonal):
        return replace(a, values=a.values / denominator)
    return a * (1 / denominator)


@derivative(Norm, where=lambda q: q.ord == "fro", proof=PROOF + "frobenius_differential")
def norm_pullback(query: Norm, value: Any, cotangent: Any) -> Pullback:
    """d‖A‖F = Re tr((A/‖A‖F)ᴴ dA), with no differentiation of a factorization."""
    valid = require(value > 0)
    unit = _normalized(query.operator, value)
    return Pullback({}, lambda a: guard(cotangent * k.real(ask(trace(unit.H @ a))), valid))


@tangent(Norm, where=lambda q: q.ord == "fro", proof=PROOF + "frobenius_differential")
def norm_tangent(query: Norm, value: Any, d: Any) -> Any:
    """The Frobenius tangent pairs the normalized original operator with its variation."""
    valid = require(value > 0)
    unit = _normalized(query.operator, value)
    return guard(d(lambda q: k.real(ask(trace(unit.H @ q.operator)))), valid)


def leading_singular(query):
    return svdvals(query.operator, k=1) if min(map(int, query.operator.shape)) else None


@derivative(
    Norm, where=lambda q: q.ord == 2, via=leading_singular, proof="Structax.Derivatives.svals"
)
def spectral_norm_pullback(query: Norm, value: Any, cotangent: Any, *, delegate) -> Pullback:
    """Use the analytic derivative of the leading, separated singular value."""
    child = leading_singular(query)
    if child is None:
        return Pullback({}, lambda a: k.zeros((), dtype=value.dtype))
    return delegate(value[None], cotangent[None])


@tangent(Norm, where=lambda q: q.ord == 2, via=leading_singular, proof="Structax.Derivatives.svals")
def spectral_norm_tangent(query: Norm, value: Any, d: Any, *, delegate) -> Any:
    """The spectral tangent uses only the leading singular direction and its gap."""
    if leading_singular(query) is None:
        return k.zeros((), dtype=value.dtype)

    def vary(f):
        return d(lambda q: f(leading_singular(q)))

    return delegate(value[None], vary)[0]
