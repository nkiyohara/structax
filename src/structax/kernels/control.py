"""Portable control flow inside a native kernel body."""

from ..backends import backend_of


def fori_loop(lower, upper, body, initial):
    """Fold over the half-open integer interval with a fixed-shape state."""
    return backend_of(initial).fori_loop(lower, upper, body, initial)


def while_loop(condition, body, initial):
    """Iterate while a scalar predicate holds."""
    return backend_of(initial).while_loop(condition, body, initial)


def branch(predicate, yes, no):
    """Evaluate one of two nullary branches with identical output signatures."""
    return backend_of(predicate).cond(predicate, yes, no)


def scan(step, initial, inputs, *, reverse=False):
    """Return the last carry and the stacked per-step outputs."""
    return backend_of(initial, inputs).kernels["scan"](step, initial, inputs, reverse=reverse)


def associative_scan(combine, inputs):
    """Inclusive prefixes over a leading sequence axis."""
    backend = backend_of(inputs)
    if isinstance(inputs, tuple):
        return backend.associative_scan(combine, inputs)
    return backend.associative_scan(lambda x, y: (combine(x[0], y[0]),), (inputs,))[0]


def set_at(array, index, value):
    """Functional indexed update preserving the input."""
    return backend_of(array).set_at(array, index, value)


def linear_solve(matvec, rhs, solve, transpose_solve=None, *, symmetric=False):
    """Solve an equation, differentiating the equation through a transpose solve.

    The solver callbacks take (action, rhs). Pass differentiable operator data
    explicitly through the action on backends supporting closure differentiation.
    """
    return backend_of(rhs).linear_solve(matvec, rhs, solve, transpose_solve, symmetric=symmetric)
