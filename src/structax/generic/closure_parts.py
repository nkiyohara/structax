"""Lightweight structural readings shared by closure rules and structure providers."""

from typing import Any

from .. import kernels
from ..ir import ask, guard, require, verify_promise
from ..operators import (
    Dense,
    Selection,
    Sum,
)
from ..properties import positive_definite
from ..queries import (
    slogdet,
)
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


def _selected_principal(a):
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
