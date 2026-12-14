"""Triangular identities and query reductions."""

from typing import Any

from ...checks import pivot_tolerance
from ...ir import ask, guard, require
from ...operators import (
    Inverse,
)
from ...operators.capabilities import inverse_diagonal_guards, is_scalar_triangular
from ...queries import (
    DiagonalEntries,
    Query,
    diagonal,
)
from ...rules.core import reduction

Array = Any


@reduction(
    Query,
    where=lambda q: (
        isinstance(q.operator, Inverse)
        and not q.offset
        and is_scalar_triangular(q.operator.operand)
    ),
    proof="Structax.Closure.diagonal_inverse_triangular",
)
def diagonal_inverse_triangular(query: DiagonalEntries) -> Array:
    """The inverse triangle has reciprocal pivots, with the solve's pivot checks."""
    from ...calculus.closure_parts import checked_reciprocal

    a = query.operator.operand
    values = ask(diagonal(a))
    result = checked_reciprocal(a, values)
    for valid in inverse_diagonal_guards(a, values, rtol=pivot_tolerance(1, values.dtype)):
        result = guard(result, require(valid))
    return result


RULES = (diagonal_inverse_triangular,)
