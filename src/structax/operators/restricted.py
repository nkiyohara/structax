"""Operators restricted to the kernel of a constraint."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .. import kernels
from ..backends import working_dtype
from ..fields import static
from .base import Operator
from .helpers import _inexact_kind


@dataclass(frozen=True, repr=False, eq=False)
class _Restricted:
    """A square coefficient A and a constraint C of exact `rank` on the same space."""

    coefficient: Operator
    constraints: Operator
    rank: int = static()

    @property
    def shape(self):
        return self.coefficient.shape

    @property
    def dtype(self):
        dtype = working_dtype(self.coefficient.dtype, self.constraints.dtype)
        return _inexact_kind(dtype) or "real"

    def _transform(self, adjoint):
        if adjoint:
            return type(self)(self.coefficient.H, self.constraints, self.rank)
        return type(self)(self.coefficient.T, self.constraints.conj(), self.rank)


@dataclass(frozen=True, repr=False, eq=False)
class RestrictedInverse(_Restricted, Operator):
    """X = Z (Zᴴ A Z)⁻¹ Zᴴ for an orthonormal basis Z of the kernel of C.

    X does not depend on the choice of Z. It is the leading block of the inverse of
    [[A, Cᴴ], [C, 0]] when C has full row rank, so A itself may be singular.
    `added` marks a C whose sums were already taken in the precision of the result.
    """

    added: bool = static(default=False)

    _bound_fields = ()

    @property
    def free(self) -> int:
        """The dimension of the kernel of C."""
        return int(self.shape[0]) - self.rank

    def _transform(self, adjoint):
        return replace(super()._transform(adjoint), added=self.added)


@dataclass(frozen=True, repr=False, eq=False)
class RestrictedShift(_Restricted, Operator):
    """P A P + γ (I − P) for the orthogonal projector P onto the kernel of C.

    The shift acts only on the directions that the constraint removes, so it does not
    change A on the kernel of C. γ is a bound on ‖A‖ whenever one is available, and one
    otherwise.
    """

    _bound_fields = ("coefficient",)

    def shift(self):
        bound = self.coefficient.norm_bound()
        return 1 if bound is None else kernels.where(kernels.eq(bound, 0), 1, bound)

    def norm_bound(self):
        # The two terms act on orthogonal subspaces, and ‖P A P‖ ≤ ‖A‖ ≤ γ.
        return None if self.coefficient.norm_bound() is None else self.shift()


__all__ = ["RestrictedInverse", "RestrictedShift"]
