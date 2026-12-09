"""Optional operations that structure families register for the planner."""

from __future__ import annotations

from functools import singledispatch
from typing import TYPE_CHECKING, Any

from ..errors import Unsupported

if TYPE_CHECKING:
    from .base import Operator


@singledispatch
def is_directly_solvable(op: Operator) -> bool:
    """Whether a direct solve rule can use the operator without factorization."""
    return False


@singledispatch
def is_structured_block_bidiagonal(op: Operator) -> bool:
    """Whether a block bidiagonal rule should preserve the individual blocks."""
    return False


@singledispatch
def has_specialized_apply(op: Operator) -> bool:
    """Whether a dedicated apply rule handles this operator."""
    return is_structured_block_bidiagonal(op)


@singledispatch
def is_scalar_triangular(op: Operator) -> bool:
    """Whether scalar triangular identities apply to the operator."""
    return False


@singledispatch
def inverse_diagonal_guards(op: Operator, values, *, rtol):
    """Extra kernel checks on stored entries and pivot scales for a triangular inverse."""
    return ()


@singledispatch
def slice_principal(op: Operator, start: int, stop: int, valid) -> Operator:
    """Extract the contiguous principal submatrix `[start:stop, start:stop]`."""
    raise Unsupported(f"{type(op).__name__} does not support contiguous principal slicing")


@singledispatch
def supports_principal_slice(op: Operator) -> bool:
    """A registered slicer supports its type unless an instance-specific check overrides it."""
    return slice_principal.dispatch(type(op)) is not slice_principal.dispatch(object)


@singledispatch
def stored_frobenius_parts(op: Operator) -> tuple[Any, ...] | None:
    """Disjoint entry arrays whose squared magnitudes sum to ‖A‖_F², if available.

    Implementations may use kernels to recover entries, for example to sum duplicate
    sparse coordinates.
    """
    return None
