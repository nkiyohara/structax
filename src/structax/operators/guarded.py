"""Attach a stored numerical status to an operator."""

from dataclasses import dataclass, replace

import numpy as np

from .. import kernels
from ..backends import canonical_dtype, native_backend_of, register_kinds
from ..fields import array_leaves, static, status_field
from ..properties import diagonally_dominant, positive_diagonal
from ..result import Status
from .base import Operator, as_tensor_network
from .capabilities import register_guarded_capabilities
from .expressions import Inverse, operators_in
from .helpers import Array, DType, transposed_properties


def diagonal_checks(a):
    """Yield the promises that stored diagonals and row margins can decide."""
    for part in operators_in(a):
        promised = part.properties.intersection((diagonally_dominant, positive_diagonal))
        if not promised or (margins := part.diagonal_margins()) is None:
            continue
        diagonal, off = margins
        if diagonally_dominant in promised:
            holds = kernels.all(
                kernels.isfinite(diagonal) & kernels.isfinite(off) & (kernels.abs(diagonal) > off)
            )
            yield diagonally_dominant, part, holds
        if positive_diagonal in promised:
            holds = kernels.all(
                kernels.isfinite(diagonal)
                & (kernels.real(diagonal) > 0)
                & kernels.eq(kernels.imag(diagonal), 0)
            )
            yield positive_diagonal, part, holds


@dataclass(frozen=True, repr=False, eq=False)
class Guarded(Operator):
    """A linear map whose query results inherit a stored numerical status."""

    _display_wrapped = True
    _bound_fields = ("operator",)

    operator: Operator
    # Status codes are integer indices into Status, including after an entry cast.
    status: Array = status_field(lambda _: len(Status))
    origin: str | None = static(default=None, kw_only=True)

    def __post_init__(self):
        status = self.status
        if isinstance(status, int) and not isinstance(status, bool):
            status = Status(status)
            like = next(iter(array_leaves(self.operator)), None)
            status = kernels.constant(like, value=int(status), dtype="index")
            object.__setattr__(self, "status", status)
        dtype = canonical_dtype(status) if hasattr(status, "dtype") else None
        if getattr(dtype, "kind", None) not in ("i", "u"):
            raise TypeError("a guarded operator needs integer status codes")
        # A layout slot or an SSA placeholder has shape and dtype only.
        if hasattr(status, "tolist"):
            if native_backend_of(status).is_concrete(status):
                codes = np.asarray(status.tolist())
                if np.any((codes < 0) | (codes >= len(Status))):
                    raise ValueError("a guarded operator needs valid Status codes")
            else:
                valid = (status >= 0) & (status < len(Status))
                failure = kernels.constant(status, value=int(Status.VIOLATED), dtype=dtype)
                object.__setattr__(self, "status", kernels.where(valid, status, failure))
        properties = self.properties | self.operator.properties
        if properties != self.operator.properties:
            object.__setattr__(self, "operator", replace(self.operator, properties=properties))
        object.__setattr__(self, "properties", properties)

    @property
    def stored_statuses(self):
        return (self.status,)

    @property
    def ok(self) -> Array:
        """Whether this stored status is successful everywhere."""
        return kernels.all(kernels.eq(self.status, int(Status.OK)))

    @property
    def shape(self) -> tuple[int, int]:
        return self.operator.shape

    @property
    def tensor_shape(self) -> tuple[int, ...]:
        return self.operator.tensor_shape

    @property
    def dtype(self) -> DType:
        return self.operator.dtype

    @property
    def signature(self):
        """The wrapped operator's tensor axes, when it has a typed matrix cut."""
        operator = self.operator
        if isinstance(operator, Inverse):
            signature = getattr(operator.operand, "signature", None)
            return signature.T if signature is not None else None
        return getattr(operator, "signature", None)

    def matvec(self, x):
        return self.operator.matvec(x)

    def _apply_parts(self, vector, action):
        return action(self.operator, vector)

    def _diagonal_margins(self):
        return self.operator.diagonal_margins()

    def norm_bounds(self):
        return self.operator.norm_bounds()

    def norm_bound(self):
        return self.operator.norm_bound()

    def known_inverse(self):
        if isinstance(self.operator, Inverse):
            return self._with_operator(self.operator.operand)
        inverse = self.operator.known_inverse()
        return None if inverse is None else self._with_operator(inverse)

    def _with_operator(self, operator):
        return replace(self, operator=operator, properties=operator.properties)

    def _transform(self, adjoint):
        operator = self.operator.H if adjoint else self.operator.T
        return replace(self, operator=operator, properties=transposed_properties(self.properties))

    def conj(self) -> Operator:
        operator = self.operator.conj()
        return self if operator is self.operator else replace(self, operator=operator)

    @property
    def real(self) -> Operator:
        operator = self.operator.real
        return self if operator is self.operator else self._with_operator(operator)

    @property
    def imag(self) -> Operator:
        return self._with_operator(self.operator.imag)

    def transpose(self, axes=None):
        return self.T if axes is None else self._with_operator(self.operator.transpose(axes))

    def sum(self, axis=None):
        return self._with_operator(self.operator.sum(axis))

    def mean(self, axis=None):
        return self._with_operator(self.operator.mean(axis))

    @property
    def guarded_source(self):
        return self.operator


def guard_operator(operator: Operator, status: Array, *, origin: str | None = None) -> Guarded:
    """Carry `status` into queries on `operator`, with an optional source label."""
    return Guarded(operator, status, origin=origin)


@as_tensor_network.register
def _guarded_network(a: Guarded):
    graph = as_tensor_network(a.operator)
    return type(graph).from_array(a, signature=graph.signature)


register_guarded_capabilities(Guarded)
register_kinds(Guarded)
