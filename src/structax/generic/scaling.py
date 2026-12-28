"""Place a unit scalar phase without destroying a structured factorization."""

from .. import kernels
from ..operators import (
    BlockDiagonal,
    Dense,
    Diagonal,
    Inverse,
    Kronecker,
    Operator,
    Product,
    Sum,
    dense,
    diag,
    inv,
)
from ..operators.expressions import is_real
from ..properties import hermitian, positive_semidefinite
from ..queries import working_precision
from ..rules.core import properties_of
from ..rules.forms import congruent_product


def square_congruence(a: Product) -> tuple[Operator, Operator] | None:
    """Return X, M for X M Xᴴ with square X."""
    parts = congruent_product(a)
    if parts is None or parts[0].shape[0] != parts[0].shape[1]:
        return None
    return parts


def _scale_part(part, phase):
    """Absorb the phase, or leave it on the smallest part that cannot store it."""
    scaled = absorb_phase(part, phase)
    return part * phase if scaled is None else scaled


def absorb_phase(part, phase):
    """Move the phase to one factor, preserving the remaining operator structure."""
    if isinstance(part, (Dense, Diagonal)):
        dtype = working_precision(part, phase)
        properties = (
            (hermitian,) if is_real(phase.dtype) and hermitian in properties_of(part) else ()
        )
        if isinstance(part, Dense):
            entries = part.in_orientation(part.matrix)
            return dense(phase * kernels.astype(entries, dtype=dtype), *properties)
        entries = part.checked_values()
        if part.orientation in ("adjoint", "conjugate"):
            entries = kernels.conj(entries)
        return diag(phase * kernels.astype(entries, dtype=dtype), *properties)
    if isinstance(part, BlockDiagonal):
        return BlockDiagonal(tuple(_scale_part(b, phase) for b in part.blocks))
    if isinstance(part, Inverse):
        # For a unit phase u, u X⁻¹ = (conj(u) X)⁻¹.
        return inv(_scale_part(part.operand, kernels.conj(phase)))
    if (
        isinstance(part, Sum)
        and len(part.terms) == 1
        and type(part.weights[0]) in (int, float, complex)
        and part.weights[0] == -1
    ):
        # Unary negation is represented as a one-term sum.
        return absorb_phase(part.terms[0], -phase)
    if isinstance(part, Product) and positive_semidefinite in properties_of(part):
        # Keep a Gram product intact for the positive semidefinite scaling rule.
        return None
    if isinstance(part, Product) and (parts := square_congruence(part)) is not None:
        # Keep the adjoint pair intact so the basis never needs to be formed.
        basis, middle = parts
        return basis @ _scale_part(middle, phase) @ basis.H
    if isinstance(part, (Product, Kronecker)):
        order = list(range(len(part.factors)))
        if isinstance(part, Kronecker):
            order.sort(key=lambda i: isinstance(part.factors[i], Inverse))
        for i in order:
            scaled = absorb_phase(part.factors[i], phase)
            if scaled is not None:
                return type(part)((*part.factors[:i], scaled, *part.factors[i + 1 :]))
        if isinstance(part, Kronecker):
            # The checked Kronecker rule requests a budgeted form for each
            # factor. Only the first form needs the extra phase.
            first, *rest = part.factors
            return Kronecker((Sum((phase,), (first,)), *rest))
    return None
