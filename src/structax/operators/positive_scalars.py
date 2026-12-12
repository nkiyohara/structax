"""A structural promise that a real scalar is finite and strictly positive."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Any, ClassVar

from .. import kernels as k
from ..backends import array_dtype, canonical_dtype, register_kinds, working_dtype
from ..fields import PyTreeNode
from ..kernels.array import check, guard
from ..result import Status


def positive_literal(value):
    """Whether a literal is known to be finite, real and strictly positive."""
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and not hasattr(value, "dtype")
        and isfinite(value)
        and value > 0
    )


def checked_positive(value, *, like=None, dtype=None):
    """Check positivity with kernels, retaining the check on symbolic results."""
    if isinstance(value, PositiveScalar):
        value = value.value
    if positive_literal(value):
        # Construction already checked literals. Keep them weak until arithmetic
        # supplies an array dtype, just like the corresponding bare Python scalar.
        return value
    if not hasattr(value, "dtype"):
        value = k.constant(value=value, dtype="real")
    if array_dtype(value).kind in "iu":
        if isinstance(like, PositiveScalar):
            like = like.value
        if dtype is None and like is not None:
            peer = canonical_dtype(like) if hasattr(like, "dtype") else type(like)
            if array_dtype(peer).kind in "fc":
                dtype = working_dtype(canonical_dtype(value), peer)
        if dtype is not None:
            if getattr(dtype, "kind", None) == "c":
                dtype = dtype.type(0).real.dtype
            value = k.astype(value, dtype=dtype)
    valid = k.isfinite(value) & (value > 0)
    status = check(valid, otherwise=int(Status.VIOLATED))
    # Integer entries have no NaN. Their invalid sentinel is zero, with the same
    # status guard; inexact arithmetic checks after adopting the operand's dtype.
    fill = 0 if array_dtype(value).kind in "iu" else float("nan")
    return guard(k.where(valid, value, fill), status)


@dataclass(frozen=True)
class PositiveScalar(PyTreeNode):
    """A finite positive scalar, checked when used in numerical arithmetic.

    The promise belongs to structure; the scalar array remains a differentiable
    leaf. Construction validates shape and dtype without inspecting array values.
    """

    value: Any
    __array_priority__: ClassVar[int] = 1000

    def __post_init__(self):
        value = self.value
        if getattr(value, "shape", ()) != ():
            raise ValueError("positive needs a scalar")
        dtype = canonical_dtype(value if hasattr(value, "dtype") else type(value))
        if dtype.kind not in "iuf":
            raise TypeError("positive needs a real scalar, excluding booleans")
        if not hasattr(value, "dtype") and isinstance(value, Real):
            if not positive_literal(value):
                raise ValueError("positive needs a finite, strictly positive literal")
        elif not hasattr(value, "dtype"):
            raise TypeError("positive needs a scalar array or real literal")

    @property
    def shape(self):
        return ()

    @property
    def ndim(self):
        return 0

    @property
    def dtype(self):
        value = self.value
        return canonical_dtype(value if hasattr(value, "dtype") else type(value))

    def __structax_value__(self, *, like=None):
        """The checked numerical operand consumed by kernels."""
        return checked_positive(self, like=like)

    def conjugate(self):
        return self

    conj = conjugate

    def __mul__(self, other):
        if isinstance(other, PositiveScalar):
            return positive_scalar(
                checked_positive(self, like=other) * checked_positive(other, like=self)
            )
        if isinstance(other, PyTreeNode):
            return NotImplemented
        value = checked_positive(self, like=other) * other
        return positive_scalar(value) if positive_literal(other) else value

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, PositiveScalar):
            return positive_scalar(
                checked_positive(self, like=other) / checked_positive(other, like=self)
            )
        if isinstance(other, PyTreeNode):
            return NotImplemented
        value = checked_positive(self, like=other) / other
        return positive_scalar(value) if positive_literal(other) else value

    def __rtruediv__(self, other):
        if isinstance(other, PyTreeNode):
            return NotImplemented
        value = other / checked_positive(self, like=other)
        return positive_scalar(value) if positive_literal(other) else value

    def __add__(self, other):
        if isinstance(other, PositiveScalar):
            return positive_scalar(
                checked_positive(self, like=other) + checked_positive(other, like=self)
            )
        if isinstance(other, PyTreeNode):
            return NotImplemented
        value = checked_positive(self, like=other) + other
        return positive_scalar(value) if positive_literal(other) else value

    __radd__ = __add__

    def __sub__(self, other):
        if isinstance(other, PositiveScalar):
            other = checked_positive(other, like=self)
        elif isinstance(other, PyTreeNode):
            return NotImplemented
        return checked_positive(self, like=other) - other

    def __rsub__(self, other):
        return other - checked_positive(self, like=other)

    def __neg__(self):
        return -checked_positive(self)

    def __abs__(self):
        return checked_positive(self)

    def __pow__(self, exponent):
        if not isinstance(exponent, Real) or isinstance(exponent, bool):
            return NotImplemented
        value = checked_positive(self, dtype=working_dtype(self.dtype))
        if positive_literal(value):
            return positive_scalar(value**exponent)
        powered = k.power(value, exponent=exponent)
        # In particular, NaN**0 must not erase a violated input promise.
        return positive_scalar(k.where(k.isfinite(value), powered, float("nan")))


def positive_scalar(value: Any) -> PositiveScalar:
    """Promise that a scalar is real, finite and strictly positive."""
    return value if isinstance(value, PositiveScalar) else PositiveScalar(value)


register_kinds(PositiveScalar)
