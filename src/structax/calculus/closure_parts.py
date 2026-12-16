"""Lightweight structural readings shared by closure rules and structure providers."""

from typing import Any

from .. import kernels
from ..checks import hermitian_pairs
from ..ir import ask, guard, require, verify_promise
from ..operators import Dense, Operator, Selection, Sum, same
from ..properties import hermitian, positive_definite
from ..queries import slogdet
from ..rules import core

Array = Any


def determinant_of_part(part, operator):
    """Read a part determinant in the enclosing operator's result dtypes."""
    phase, magnitude = ask(slogdet(part))
    (_, phase_type), (_, real_type) = slogdet(operator).output_spec(frozenset())
    return kernels.astype(phase, dtype=phase_type), kernels.astype(magnitude, dtype=real_type)


def checked_reciprocal(a, values):
    valid = require(kernels.all(kernels.isfinite(values) & kernels.ne(values, 0)))
    if positive_definite in core.properties_of(a):
        positive = kernels.all(
            kernels.isfinite(values)
            & (kernels.real(values) > 0)
            & kernels.eq(kernels.imag(values), 0)
        )
        valid = kernels.maximum(valid, verify_promise(positive_definite, a, positive))
    return guard(1 / values, valid)


def selected_principal(a):
    left, right = a.factors[0], a.factors[-1]
    return (
        isinstance(left, Selection)
        and isinstance(right, Selection)
        and left.orientation in ("plain", "conjugate")
        and right.orientation in ("transpose", "adjoint")
        and left.same_picks(right)
        and left.n == right.n
    )


def weighted_dense_parts(a):
    """Read a stored dense term and its weight, or return None.

    A single weighted term is the normal-form representation of scalar scaling.
    This structural reading never materializes an operator or inspects array data.
    """
    weight = 1
    if isinstance(a, Sum) and len(a.terms) == 1:
        (a,), (weight,) = a.terms, a.weights
    return (a, weight) if isinstance(a, Dense) else None


def stored_hermitian(a: Operator, entries: Array) -> Array:
    """`VIOLATED` where a stored A is not Hermitian. Cholesky reads one triangle."""
    finite = kernels.all(kernels.isfinite(entries))
    return verify_promise(hermitian, a, hermitian_pairs(entries) | ~finite)


def hermitian_leaves(a: Operator) -> tuple[Dense, ...]:
    """The stored matrices in A that are promised Hermitian themselves, each once. The
    promise of a leaf is its own, so it is checked wherever the leaf occurs."""
    if isinstance(a, Dense):
        return (a,) if hermitian in core.properties_of(a) else ()
    leaves: list[Dense] = []
    for part in a.operands():
        for leaf in hermitian_leaves(part):
            if not any(same(leaf, other) for other in leaves):
                leaves.append(leaf)
    return tuple(leaves)
