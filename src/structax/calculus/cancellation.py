"""The size of the terms of a sum before they cancel.

Each term of a sum is factorized, or added, with an error relative to its own size. The
eigenvalues of the sum can be far smaller, and then say nothing about that error."""

from functools import reduce
from operator import add, mul
from typing import Any

from .. import kernels
from ..checks import pivot_tolerance
from ..ir import ask
from ..operators import Dense, Diagonal, Factored, Identity, Kronecker, Operator, Sum
from ..operators.helpers import weight_value
from ..properties import positive_definite
from ..queries import diagonal, eigvals
from ..rules.core import properties_of
from .factorizations import diagonal_values

Array = Any


def _weighted(a):
    return [(weight_value(w, a.dtype), term) for w, term in zip(a.weights, a.terms, strict=True)]


def term_scale(a: Operator) -> Array:
    """The size of A, with the sizes of terms added where A is a sum.

    For a stored matrix this is a lower bound on ‖A‖, within the root of its order. The
    tolerances on pivots and eigenvalues leave more room than that, and an upper bound
    would refuse large matrices without any cancellation."""
    if isinstance(a, Factored):
        return term_scale(a.operator)
    if isinstance(a, Sum):
        return reduce(add, (kernels.abs(w) * term_scale(term) for w, term in _weighted(a)))
    if isinstance(a, Kronecker):
        return reduce(mul, map(term_scale, a.factors))
    bounds = a.norm_bounds()
    size = bounds.upper if bounds.lower is None else bounds.lower
    return kernels.max(kernels.abs(ask(eigvals(a)))) if size is None else size


def main_diagonal(a: Operator) -> Array:
    """The main diagonal of A, read from storage where that shows it."""
    if isinstance(a, Kronecker):
        return reduce(kernels.kron, map(main_diagonal, a.factors))
    if isinstance(a, (Diagonal, Identity)):
        return diagonal_values(a)
    if isinstance(a, Dense):
        return kernels.diagonal(a.in_orientation(a.matrix))
    return ask(diagonal(a))


def survives_cancellation(a: Operator, values: Array, sizes: Array, order: int) -> Array:
    """Whether sums of eigenvalues of A keep digits beyond the rounding errors of terms of
    these sizes. Every entry must in a definite A, where its sign is promised. Otherwise
    entries may vanish, but not all of them."""
    left = kernels.abs(values)
    if positive_definite not in properties_of(a):
        sizes, left = kernels.max(sizes), kernels.max(left)
    return kernels.all(left >= pivot_tolerance(order, values.dtype) * sizes)


def resolved_diagonal(a: Sum) -> Array:
    """Whether every diagonal entry of a sum exceeds the rounding error of its own terms. No
    eigenvalue of a definite matrix can be resolved if its smallest entry there is not."""
    parts = [w * ask(diagonal(term)) for w, term in _weighted(a)]
    left, sizes = kernels.abs(reduce(add, parts)), reduce(add, map(kernels.abs, parts))
    return kernels.all(left >= pivot_tolerance(len(parts), a.dtype) * sizes)
