"""Scalar syntax shared by forward evaluation and the two linear maps."""

import numpy as np

from .. import kernels as k
from ..calculus.scalar import checked_residual
from ..ir import ask, guard, hold, require
from ..ir.trace import current
from ..queries import ScalarExpression, scalar_terms
from ..rules.core import reduction
from ..rules.forwarding import as_original


def combine(query, values, *, tangent=False):
    dtype = current().descriptions(query)[0][1]
    x = as_original(values[0], dtype)
    if len(values) == 2:
        y = as_original(values[1], dtype)
    else:
        limits = np.finfo(dtype)
        if query.constant and not float(limits.tiny) <= abs(query.constant) <= float(limits.max):
            raise ValueError(f"Nonzero scalar constants must be finite normal numbers in {dtype}")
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
    if tangent or len(values) == 1 or any(isinstance(q, ScalarExpression) for q in query.children):
        return value
    return checked_residual(query, x, y, value)


@reduction(ScalarExpression)
def scalar_arithmetic(query: ScalarExpression):
    """Evaluate both children in written order and join their checks."""
    values = []
    for index, child in enumerate(query.children):
        value = ask(child)
        if isinstance(value, tuple):
            raise TypeError("Expected one scalar result per query")
        hold(str(index), value)
        values.append(guard(value, require(k.isfinite(value))))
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
