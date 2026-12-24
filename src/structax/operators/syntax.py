"""Implement Python operator syntax using the assembled expression vocabulary."""

from __future__ import annotations

from cmath import isfinite
from numbers import Number

from ..backends import arithmetic_dtype
from ..fields import literal_one, literal_zero
from .base import Operator, same
from .builders import block_diag, inv, kron, multi_dot, pinv
from .conversion import _axis_selection, _convert_operator
from .display import _operator_text
from .expressions import imag_part, is_real, real_part
from .helpers import Array, _aligned, _same_dtype, _weight, coalesce_terms, promote_dtypes


def _apply(a, x):
    from ..queries import apply

    return apply(a, x)


def _plain_zero(a):
    return a.zero_map and a.erased_source is None and not a.properties


def _add(self, other: "Operator") -> "Operator":
    from .expressions import _summands

    if not isinstance(other, Operator):
        return NotImplemented
    if not _aligned(self.shape, other.shape):
        raise ValueError(f"incompatible summands {self.shape} and {other.shape}")
    dtype = promote_dtypes(self.dtype, other.dtype)
    if _plain_zero(self) and dtype == other.dtype:
        return other
    if _plain_zero(other) and dtype == self.dtype:
        return self
    left_weights, left_terms = _summands(self)
    right_weights, right_terms = _summands(other)
    return canonical_sum(
        left_weights + right_weights, left_terms + right_terms, shape=self.shape, dtype=dtype
    )


def _scale(self, scalar: Array) -> "Operator":
    from .expressions import Sum, _summands

    if isinstance(scalar, Operator):
        return NotImplemented
    if getattr(scalar, "shape", ()) != ():
        raise TypeError("operator scaling needs a scalar")
    if not hasattr(scalar, "dtype") and not isinstance(scalar, Number):
        return NotImplemented
    arithmetic_dtype(scalar if hasattr(scalar, "dtype") else type(scalar))
    weights, terms = _summands(self)
    scaled = tuple(_weight(scalar, weight) for weight in weights)
    if any(weight is NotImplemented for weight in scaled):
        # One literal cannot hold the product, so both scales stay.
        return Sum((scalar,), (self,))
    return Sum(scaled, terms)


def canonical_sum(weights, terms, *, shape, dtype):
    """Construct a sum in first-seen order without reading array values."""
    from .expressions import Sum, checked_parts, checks_indices, operators_in
    from .leaves import Zero, zero_map

    def erased(weight, term):
        """A term of weight zero as the zero map, with weight one so that sums can drop it.
        Only an action can decide a domain check, so a term with one stays."""
        if literal_zero(weight) and term.erased_source is None:
            if any(op.requires_domain_check for op in operators_in(term)):
                return weight, term
            term = zero_map(term.shape, term.dtype, source=tuple(checked_parts(term)))
        # A nonfinite weight times zero is NaN. An int is finite, also beyond double range.
        finite = type(weight) is int or type(weight) in (float, complex) and isfinite(weight)
        return (1 if finite and term.erased_source is not None else weight), term

    # A zero coefficient still has to preserve domain, index and status checks.
    weights, terms = coalesce_terms(
        weights,
        terms,
        same,
        lambda term: (
            checks_indices(term)
            or any(op.requires_domain_check or op.stored_statuses for op in operators_in(term))
        ),
    )
    if not terms:
        return Zero(shape, dtype)
    weights, terms = zip(*map(erased, weights, terms), strict=True)
    if all(term.erased_source is not None for term in terms) and all(map(literal_one, weights)):
        return zero_map(shape, dtype, source=sum((term.erased_source for term in terms), ()))
    result = Sum(weights, terms)
    # A cancelled term may have contributed a wider entry dtype.
    if not _same_dtype(result.dtype, dtype):
        first = weights[0]
        if getattr(dtype, "kind", None) == "c" and isinstance(first, Number):
            promoted = Sum((complex(first), *weights[1:]), terms)
            if _same_dtype(promoted.dtype, dtype):
                result = promoted
        if not _same_dtype(result.dtype, dtype):
            result = Sum((*weights, 1), (*terms, Zero(shape, dtype)))
    if len(result.terms) == 1 and literal_one(result.weights[0]):
        term = result.terms[0]
        if _same_dtype(term.dtype, dtype):
            return term
    return result


class Syntax:
    """Static expression operations shared by all operator kinds."""

    add = staticmethod(_add)
    scale = staticmethod(_scale)
    apply = staticmethod(_apply)
    format = staticmethod(_operator_text)
    selection = staticmethod(_axis_selection)
    convert = staticmethod(_convert_operator)
    canonical_sum = staticmethod(canonical_sum)
    real = staticmethod(real_part)
    imag = staticmethod(imag_part)
    is_real = staticmethod(is_real)
    direct_sum = staticmethod(block_diag)
    pseudoinverse = staticmethod(pinv)
    product = staticmethod(multi_dot)
    inverse = staticmethod(inv)
    kronecker = staticmethod(kron)
