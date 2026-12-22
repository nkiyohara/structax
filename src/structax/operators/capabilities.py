"""Optional operations that structure families register for the planner."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import partial, singledispatch
from typing import TYPE_CHECKING, Any

from ..errors import Unsupported

if TYPE_CHECKING:
    from .base import Operator
    from .guarded import Guarded


@singledispatch
def wider_storage_dtype(a: Operator, dtype: Any) -> Any:
    """A wider entry dtype required before reducing storage or factoring, if any."""
    return None


@singledispatch
def is_directly_solvable(a: Operator) -> bool:
    """Whether a direct solve rule can use the operator without factorization."""
    return False


@singledispatch
def is_structured_block_bidiagonal(a: Operator) -> bool:
    """Whether a block bidiagonal rule should preserve the individual blocks."""
    return False


@singledispatch
def has_specialized_apply(a: Operator) -> bool:
    """Whether a dedicated apply rule handles this operator."""
    return is_structured_block_bidiagonal(a)


@singledispatch
def is_scalar_triangular(a: Operator) -> bool:
    """Whether scalar triangular identities apply to the operator."""
    return False


@singledispatch
def inverse_diagonal_guards(a: Operator, values: Any, *, rtol: Any) -> Iterable[Any]:
    """Extra kernel checks on stored entries and pivot scales for a triangular inverse."""
    return ()


@singledispatch
def principal_slice(a: Operator, start: int, stop: int, valid: Any) -> Operator:
    """Extract the contiguous principal submatrix `[start:stop, start:stop]`."""
    raise Unsupported(f"{type(a).__name__} does not support contiguous principal slicing")


@singledispatch
def stored_frobenius_parts(a: Operator) -> tuple[Any, ...]:
    """Disjoint stored entry arrays whose squared magnitudes sum to ‖A‖_F²."""
    raise Unsupported(f"{type(a).__name__} does not expose stored Frobenius parts")


@singledispatch
def adjoint_defects(a: Operator) -> tuple[tuple[Any, Any], ...] | None:
    """Pairs (error, scale) over the stored entries of `a` and their counterparts in its
    adjoint, which vanish together where `a` is Hermitian. `None` where a class does not
    expose its entries. An entry counts on its own scale, see `checks.hermitian_pairs`."""
    return None


@singledispatch
def supports(a: Operator, capability: Callable[..., Any]) -> bool:
    """Whether the class of `a` registers its own implementation of `capability`."""
    return capability.dispatch(type(a)) is not capability.dispatch(object)


def register_guarded_capabilities(kind: type[Guarded]) -> None:
    """Delegate queries about structure and keep the guard on returned operators."""

    def forward(capability, wrapper, *args, **kwargs):
        return capability(wrapper.operator, *args, **kwargs)

    for capability in (
        wider_storage_dtype,
        is_directly_solvable,
        is_structured_block_bidiagonal,
        has_specialized_apply,
        is_scalar_triangular,
        inverse_diagonal_guards,
        stored_frobenius_parts,
        adjoint_defects,
        supports,
    ):
        capability.register(kind, partial(forward, capability))

    @principal_slice.register(kind)
    def guarded_slice(wrapper, start, stop, valid):
        return wrapper._with_operator(principal_slice(wrapper.operator, start, stop, valid))
