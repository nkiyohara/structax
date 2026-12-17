"""Shared structure and numerical checks for arithmetic on scalar queries."""

from .. import kernels as k
from ..checks import pivot_tolerance
from ..fields import literal_one
from ..ir import guard, require
from ..operators import Dense, Diagonal, Product, Sum, same
from ..queries import LogDet
from .update_parts import adjoint_update_bases


def logdet_ratio_parts(query, *, reverse=False):
    if query.op != "-" or len(query.children) != 2:
        return None
    numerator, denominator = query.children[::-1] if reverse else query.children
    if any(
        type(q) is not LogDet or q.method is not None or q.key is not None for q in query.children
    ):
        return None
    a, base = numerator.operator, denominator.operator
    if not (
        isinstance(a, Sum)
        and len(a.terms) == 2
        and all(map(literal_one, a.weights))
        and isinstance(base, (Dense, Diagonal))
        and base.orientation == "plain"
    ):
        return None
    for b, update in (a.terms, a.terms[::-1]):
        if same(b, base) and isinstance(update, Product) and len(update.factors) == 2:
            u, v = update.factors
            if (
                isinstance(u, Dense)
                and 0 < int(u.shape[1]) < int(u.shape[0])
                and adjoint_update_bases(u, v)
            ):
                return base, u
    return None


def checked_residual(query, x, y, value):
    """Check the residual of two independently evaluated scalar queries."""
    scale = k.maximum(k.abs(x), k.abs(y))
    tolerance = pivot_tolerance(1, scale.dtype)
    for reverse in (False, True):
        parts = logdet_ratio_parts(query, reverse=reverse)
        if parts is None:
            continue
        # A nonzero Gram update strictly increases the log determinant.
        # Independent evaluation can lose the entire increase to rounding.
        _, basis = parts
        zero = k.all(k.eq(basis.matrix, 0))
        increase = -value if reverse else value
        reliable = zero | (increase > tolerance * k.maximum(scale, 1))
        return guard(k.where(zero, 0, value), require(reliable))
    # Exact zeros are ordinary results. A nonzero residual can be below
    # the rounding uncertainty in the two operands.
    resolved = k.eq(value, 0) | (k.abs(value) > tolerance * scale)
    return guard(value, require(resolved))
