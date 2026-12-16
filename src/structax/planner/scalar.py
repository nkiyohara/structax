"""Scalar syntax shared by forward evaluation and the two linear maps."""

from .. import kernels as k
from ..checks import hermitian_pairs, pivot_tolerance
from ..checks import resolved as resolved_pivots
from ..ir import ask, guard, hold, require
from ..ir.layout import layout_key
from ..ir.trace import current
from ..queries import LogDet, ScalarExpression, scalar_terms, working_precision
from ..result import Status
from ..rules.core import reduction
from ..rules.forwarding import as_original


def combine(query, values, *, tangent=False):
    dtype = current().descriptions(query)[0][1]
    x = as_original(values[0], dtype)
    if len(values) == 2:
        y = as_original(values[1], dtype)
    else:
        y = k.constant(value=query.constant, dtype=dtype)
    if query.op == "*":
        return x * y
    if query.op == "/":
        return x / y
    if tangent and len(values) == 1:
        return -x if query.op == "r-" else x
    if query.op == "r-":
        x, y = y, x
    value = x + y if query.op == "+" else x - y
    if tangent:
        return value
    scale = k.maximum(k.abs(x), k.abs(y))
    if query.op == "-" and len(query.children) == 2:
        left, right = query.children
        # Identical SSA inputs, metadata and keys establish an exact zero
        # only after executing both children with all their guards.
        if layout_key(left) == layout_key(right):
            return value
        if isinstance(left, LogDet) and isinstance(right, LogDet):
            scale = k.maximum(scale, 1)
    # Do not claim significant digits after subtraction at the rounding floor.
    resolved = (k.abs(value) > pivot_tolerance(1, scale.dtype) * scale) | k.eq(scale, 0)
    return guard(value, require(resolved))


@reduction(ScalarExpression)
def scalar_arithmetic(query: ScalarExpression):
    """Evaluate both children in written order and join their checks."""
    values = []
    for index, child in enumerate(query.children):
        value = ask(child)
        if isinstance(value, tuple):
            raise TypeError("Expected one scalar result per query")
        hold(str(index), value)
        checks = [require(k.isfinite(value))]
        if (
            type(child) is LogDet
            and child.method is None
            and child.operator.stored_matrix is not None
        ):
            # A promised dense coefficient can pass a one-triangle factorization
            # even when asymmetric, or acquire a tiny positive pivot by rounding.
            a = as_original(child.operator.stored_matrix, working_precision(child.operator))
            if int(a.shape[0]):
                pivots = k.real(k.diagonal(k.cholesky(a)))
                checks.extend(
                    (
                        require(hermitian_pairs(a), Status.VIOLATED),
                        require(resolved_pivots(pivots * pivots, k.diagonal(a))),
                    )
                )
        values.append(guard(value, *checks))
    return combine(query, values)


def cotangents(query, bar):
    """Transpose scalar arithmetic and project each seed to its original field."""
    if len(query.children) == 2:
        bars = (bar, bar if query.op == "+" else -bar)
    else:
        bars = (combine(query, (bar,), tangent=True),)
    return tuple(
        as_original(b, current().descriptions(q)[0][1])
        for q, b in zip(query.children, bars, strict=True)
    )


def measurements(query, children):
    """Retain leaf measurements in expression order, without assuming independence."""
    if len(children) == 1:
        return children[0].diagnostics
    fields = [dict(result.diagnostics) for result in children]
    result = []
    for name in dict.fromkeys(key for row in fields for key in row):
        parts = []
        for q, row in zip(query.children, fields, strict=True):
            count = len(tuple(scalar_terms(q)))
            if name in row:
                parts.append(row[name].reshape((count,)))
            else:
                other = next(r[name] for r in fields if name in r)
                dtype = other.dtype if other.dtype.kind == "f" else current().dtype("real")
                parts.append(k.zeros((count,), dtype=dtype) + float("nan"))
        result.append((name, k.concatenate(tuple(parts), axis=0)))
    return tuple(result)
