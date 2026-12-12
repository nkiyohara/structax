"""The common interface for linear maps and oriented leaves."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from functools import singledispatch
from numbers import Number
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol, overload

from .. import kernels
from ..backends import arithmetic_dtype
from ..errors import Unsupported
from ..fields import (
    Structured,
    dataclass_fields,
    literal_one,
    static,
)
from ..properties import (
    Property,
    hermitian,
    positive_definite,
    positive_semidefinite,
    skew_hermitian,
    symmetric,
)
from .helpers import (
    Array,
    DType,
    _aligned,
    _full_slice,
    _same_dtype,
    _selection_source,
    _weight,
    coalesce_terms,
    in_orientation,
    orientations,
    promote_dtypes,
    transposed_properties,
)
from .traversal import NormBounds, Traversal

if TYPE_CHECKING:
    from ..queries import Apply


class _ArrayOperand(Protocol):
    """An array accepted as the right operand of a matrix product."""

    @property
    def ndim(self) -> int: ...

    @property
    def dtype(self) -> Any: ...


@singledispatch
def as_tensor_network(operand):
    """Lift an operator into its registered tensor representation."""
    raise TypeError(f"No tensor representation for {type(operand).__name__}")


@dataclass(frozen=True, repr=False, eq=False, kw_only=True)
class Operator(Structured, Traversal):
    """A linear map from 𝔽ⁿ to 𝔽ᵐ, described by how it is built.

    Combine operators with `+`, `-`, `@`, scalar `*` and `/`, `.H` and `.T`.
    `properties` holds what was promised about this expression with `assume`.
    `bounded` says whether the kind has a norm bound from structure; a composite
    has one when all its parts do.
    """

    _serializable: ClassVar[bool] = True
    # A linear assembly of operands only needs its custom variation when a
    # child itself requires a saved coefficient.
    variation_from_operands: ClassVar[bool] = False
    # A symbolic cancellation must preserve the domain of a partial map.
    requires_domain_check: ClassVar[bool] = False

    @property
    def promises(self):
        return self.properties

    @property
    def stored_statuses(self):
        return self._stored_statuses

    @property
    def _stored_statuses(self):
        # compat(v0.4) Allow legacy status hooks during provider migration.
        return tuple(
            getattr(self, f.name)
            for f in dataclass_fields(type(self))
            if f.metadata.get("status") and getattr(self, f.name) is not None
        )

    def direct_cost(self, query):
        """Optional intrinsic cost. Otherwise the planner prices the traced action."""
        return None

    def action(self, x, apply_operand):
        """Apply this operator using a supplied evaluator for each child."""
        if type(self)._apply_parts is not Operator._apply_parts:
            return self._apply_parts(x, apply_operand)
        if type(self).matvec is not Operator.matvec:
            return self.matvec(x)
        raise Unsupported(f"{type(self).__name__} has no direct action")

    def action_variation(self, x, *, apply_operand, vary_operand, storage_tangent):
        """Coefficient variation at fixed x, before adding the action on dx."""
        raise Unsupported(f"{type(self).__name__} has no nested action variation")

    def diagonal_margins(self):
        return self._diagonal_margins()

    def norm_bounds(self) -> NormBounds:
        if type(self).norm_bound is Operator.norm_bound:
            return NormBounds()
        return NormBounds(upper=self.norm_bound())

    @property
    def intrinsic_isometry(self) -> bool:
        """Whether this representation has orthonormal columns without extra assumptions."""
        return False

    @property
    def intrinsic_unitary(self) -> bool:
        return self.intrinsic_isometry and self.shape[0] == self.shape[1]

    @property
    def composite_action(self) -> bool:
        return (
            type(self).action is not Operator.action
            or type(self)._apply_parts is not Operator._apply_parts
        )

    def known_inverse(self):
        """An exact inverse already available in this representation, if any."""
        return None

    @property
    def bounded(self):
        return (
            type(self).norm_bound is not Operator.norm_bound
            or type(self).norm_bounds is not Operator.norm_bounds
        )

    _bound_fields: ClassVar[tuple[str, ...] | None] = None

    properties: frozenset[Property] = static(default=frozenset())

    def __repr__(self):
        from .display import _operator_text

        for depth in (3, 2, 1, 0):
            text = _operator_text(self, depth, top=True)
            if len(text) <= 210 or depth == 0:
                return text

    def _display_shape(self):
        return "×".join(str(int(size)) for size in self.shape)

    def _display_expression(self):
        return self

    @property
    def shape(self) -> tuple[int, int]:
        """`(m, n)` for a map from 𝔽ⁿ to 𝔽ᵐ. Every kind defines this."""
        raise NotImplementedError

    @property
    def tensor_shape(self) -> tuple[int, ...]:
        """Shape of the explicit entries, retaining the axes of a tensor boundary."""
        return self.shape

    @property
    def dtype(self) -> DType:
        """The result type of the scalars the operator holds, `None` when it holds no scalars,
        as a permutation does, and the token `"complex"` when its scalars are complex at the
        precision of what it meets, as the DFT transform's are."""
        raise NotImplementedError

    def matvec(self, x: Array) -> Array:
        """The map applied to `x` of shape `(n,)` or `(n, k)`, straight from the definition.

        This is what the operator *means*. It is unplanned and unchecked; use
        `stx.apply` for a planned product. Kinds without a direct action, such as
        `Inverse`, raise `Unsupported`.
        """
        return self.action(x, lambda part, value: part.matvec(value))

    def _apply_parts(self, vector, action):
        """Apply a composite operator using `action(part, vector)` for its children."""
        raise Unsupported(f"{type(self).__name__} has no direct action")

    def _diagonal_margins(self):
        """Stored diagonal entries and absolute off-diagonal row sums, or None.

        Implementations must use O(stored entries) work without forming the map.
        These quantities let the planner verify diagonal promises cheaply.
        """
        return None

    def norm_bound(self) -> Array | None:
        """An upper bound on the spectral norm, from the structure alone, or None when the
        structure gives none, as for a map known only by its action."""
        return self.norm_bounds().upper

    def oriented(self, by: "Orientation") -> "Operator":
        """Represent a transpose, adjoint or conjugate without touching storage."""
        from .expressions import is_real

        if by == "plain":
            return self
        if by == "conjugate":
            if is_real(self.dtype):
                return self
            return replace(self._transform(False)._transform(True), properties=self.promises)
        if by == "adjoint":
            if self.promises.intersection(
                (hermitian, positive_definite, positive_semidefinite)
            ) or (symmetric in self.promises and is_real(self.dtype)):
                return self
            if skew_hermitian in self.promises:
                return -self
            return self._transform(True)
        if by == "transpose":
            if symmetric in self.promises or (
                self.promises.intersection((hermitian, positive_definite, positive_semidefinite))
                and is_real(self.dtype)
            ):
                return self
            return self._transform(False)
        raise ValueError(f"Unknown orientation {by!r}")

    @property
    def H(self) -> "Operator":
        """The adjoint (conjugate transpose)."""
        return self.oriented("adjoint")

    @property
    def T(self) -> "Operator":
        """The transpose."""
        return self.oriented("transpose")

    def sum(self, axis=None):
        """Sum the selected tensor axes."""
        return as_tensor_network(self).sum(axis)

    def mean(self, axis=None):
        """Average the selected tensor axes."""
        return as_tensor_network(self).mean(axis)

    def transpose(self, axes=None):
        """Transpose the operator or permute its tensor axes."""
        return self.T if axes is None else as_tensor_network(self).transpose(axes)

    def conj(self) -> "Operator":
        """Entrywise conjugation."""
        return self.oriented("conjugate")

    @property
    def real(self) -> "Operator":
        """The entrywise real part as a real linear map."""
        from .expressions import real_part

        return real_part(self)

    @property
    def imag(self) -> "Operator":
        """The entrywise imaginary part as a real linear map."""
        from .expressions import imag_part

        return imag_part(self)

    def __add__(self, other: "Operator") -> "Operator":
        from .expressions import _summands
        from .leaves import Zero

        if not isinstance(other, Operator):
            return NotImplemented
        if not _aligned(self.shape, other.shape):
            raise ValueError(f"incompatible summands {self.shape} and {other.shape}")
        dtype = promote_dtypes(self.dtype, other.dtype)
        if isinstance(self, Zero) and not self.properties and dtype == other.dtype:
            return other
        if isinstance(other, Zero) and not other.properties and dtype == self.dtype:
            return self
        left_weights, left_terms = _summands(self)
        right_weights, right_terms = _summands(other)
        return canonical_sum(
            left_weights + right_weights, left_terms + right_terms, shape=self.shape, dtype=dtype
        )

    def __sub__(self, other: "Operator") -> "Operator":
        return self + (-other)

    def __neg__(self) -> "Operator":
        return self * -1

    def __mul__(self, scalar: Array) -> "Operator":
        from .expressions import Sum, _summands

        if isinstance(scalar, Operator):
            return NotImplemented
        if getattr(scalar, "shape", ()) != ():
            raise TypeError("operator scaling needs a scalar")
        if not hasattr(scalar, "dtype") and not isinstance(scalar, Number):
            return NotImplemented
        arithmetic_dtype(scalar if hasattr(scalar, "dtype") else type(scalar))
        weights, terms = _summands(self)
        return Sum(tuple(_weight(scalar, weight) for weight in weights), terms)

    def __rmul__(self, scalar: Array) -> "Operator":
        return self * scalar

    def __truediv__(self, scalar: Array) -> "Operator":
        if not hasattr(scalar, "dtype") and not isinstance(scalar, Number):
            return NotImplemented
        arithmetic_dtype(scalar if hasattr(scalar, "dtype") else type(scalar))
        return self * (1 / scalar)

    @overload
    def __matmul__(self, other: "Operator") -> "Operator": ...

    @overload
    def __matmul__(self, other: _ArrayOperand) -> "Apply": ...

    def __matmul__(self, other: "Operator | Array") -> "Operator | Apply":
        """The product with another operator, or, with an array b, the query `A b`, to be
        answered by `stx.compute`. `matvec` is the product computed right away."""
        from .builders import multi_dot

        if not isinstance(other, Operator):
            if not hasattr(other, "shape") or not hasattr(other, "dtype"):
                return NotImplemented
            # Queries are built on operators; K @ b is where an operator makes a query.
            from ..queries import apply

            return apply(self, other)
        return multi_dot((self, other))

    def __rmatmul__(self, other: Array) -> "Apply":
        """The lazy product of a row vector and this operator."""
        if not hasattr(other, "shape") or not hasattr(other, "dtype"):
            return NotImplemented
        if len(other.shape) == 2:
            raise ValueError("For a matrix B on the left of A, use stx.compute(A.T @ B.T).T")
        if len(other.shape) != 1:
            raise ValueError("left multiplication of an operator needs a one-dimensional vector")
        return self.T @ other

    def __getitem__(self, key) -> "Operator":
        """Select rows and columns by slices or 1D integer indices. A single
        selector picks rows, and a length-one selector keeps its axis."""
        from .conversion import _axis_selection

        if isinstance(key, tuple):
            if len(key) != 2:
                raise IndexError("operator indexing needs one row selector or two axis selectors")
            rows, cols = key
        else:
            rows, cols = key, slice(None)
        m, n = map(int, self.shape)
        if _full_slice(rows) and _full_slice(cols):
            return self
        like = _selection_source(self, rows, cols)
        left = _axis_selection(rows, m, like)
        same_axes = rows is cols or (
            isinstance(rows, slice) and isinstance(cols, slice) and rows == cols
        )
        right = left if m == n and same_axes else _axis_selection(cols, n, like)
        result = self if left is None else left @ self
        return result if right is None else result @ right.H

    def astype(self, dtype: DType) -> "Operator":
        """Cast stored entries without forming the matrix. Refuse casts that can
        discard imaginary parts, truncate to integers or invalidate promises."""
        if dtype is None:
            raise TypeError("astype needs a numeric dtype")
        result = self.to(dtype=dtype)
        return replace(self) if result is self else result

    def to(self, device: Any = None, *, dtype: DType = None) -> "Operator":
        """Move stored arrays within their backend and optionally cast the entries."""
        from .conversion import _convert_operator

        if dtype is None and device is None:
            return self
        target = None if dtype is None else arithmetic_dtype(dtype)
        if target is not None and target.kind not in "iufc":
            raise TypeError(f"expected a numeric dtype, got {target}")
        result = _convert_operator(self, device, target)
        if target is not None and target.kind in "iu" and isinstance(result.dtype, str):
            raise ValueError(f"{type(self).__name__} needs a floating or complex dtype")
        return result

    __array_priority__ = 1000
    __array_ufunc__ = None

    def __array__(self, dtype=None, copy=None):
        raise TypeError("Cannot convert Operator directly to an array; use stx.to_dense(op).")

    def _transform(self, adjoint):
        return Oriented(
            self,
            "adjoint" if adjoint else "transpose",
            properties=transposed_properties(self.promises),
        )


Orientation = Literal["plain", "transpose", "adjoint", "conjugate"]


@dataclass(frozen=True, repr=False, eq=False, kw_only=True)
class Oriented(Operator):
    """A representation only. An adjoint action still needs an implementation."""

    operand: Operator = field(kw_only=False)
    orientation: Orientation = static(kw_only=False)

    @property
    def shape(self):
        shape = self.operand.shape
        return shape[::-1] if self.orientation in ("transpose", "adjoint") else shape

    @property
    def dtype(self):
        return self.operand.dtype

    def _transform(self, adjoint):
        by = orientations[adjoint][self.orientation]
        if by == "plain":
            return self.operand
        return replace(self, orientation=by, properties=transposed_properties(self.promises))

    def norm_bound(self):
        return self.operand.norm_bound()

    def norm_bounds(self):
        return self.operand.norm_bounds()


@dataclass(frozen=True, repr=False, eq=False, kw_only=True)
class Leaf(Operator):
    """An operator that is not built from other operators.

    `orientation` says whether the leaf stands for its stored matrix, its transpose,
    its adjoint or its entrywise conjugate. That is how `.T` and `.H` are taken without
    touching an array, and why every leaf that can be solved with can also be solved
    with transposed.
    """

    _serializable: ClassVar[bool] = False

    orientation: Orientation = static(default="plain")

    def _size(self, size):
        return tuple(size[::-1] if self.orientation in ("transpose", "adjoint") else size)

    def oriented(self, by):
        if isinstance(by, str):
            return super().oriented(by)
        # compat(v0.4) Previous spelling for orienting stored arrays.
        return self.in_orientation(by)

    def in_orientation(self, array):
        """Read an operator or its array in this leaf's stored orientation."""
        if isinstance(array, Operator):
            return in_orientation(array, self.orientation)
        if self.orientation in ("transpose", "adjoint"):
            array = kernels.transpose(array)
        return kernels.conj(array) if self.orientation in ("adjoint", "conjugate") else array

    def _transform(self, adjoint):
        orientation = orientations[adjoint][self.orientation]
        return replace(
            self, orientation=orientation, properties=transposed_properties(self.properties)
        )


class Entrywise(Leaf):
    """Entries defined on a domain that can be restricted before evaluation."""

    _serializable: ClassVar[bool] = False

    def _on_support(self, support):
        raise NotImplementedError


def bounded(a: Operator) -> bool:
    def visit(part):
        if isinstance(part, Operator):
            names = part._bound_fields
            if names is None:
                names = (item.name for item in fields(part) if not item.metadata.get("static"))
            return part.bounded and all(visit(getattr(part, name)) for name in names)
        if isinstance(part, Structured):
            return all(
                visit(getattr(part, f.name)) for f in fields(part) if not f.metadata.get("static")
            )
        if isinstance(part, (tuple, list)):
            return all(map(visit, part))
        return True

    return visit(a)


def same(a: Operator, b: Operator) -> bool:
    """Whether two operators are the same expression: the same kinds and static fields,
    built on the very same arrays. No value is read."""

    def equal(left, right):
        if left is right:
            return True
        if type(left) is not type(right):
            return False
        if isinstance(left, Structured):
            return all(
                getattr(left, field.name) == getattr(right, field.name)
                if field.metadata.get("static")
                else equal(getattr(left, field.name), getattr(right, field.name))
                for field in fields(left)
            )
        if isinstance(left, tuple):
            return len(left) == len(right) and all(equal(x, y) for x, y in zip(left, right))
        if hasattr(left, "shape") and hasattr(left, "dtype"):
            return False
        return left == right

    return equal(a, b)


def canonical_sum(weights, terms, *, shape, dtype):
    """Construct a sum in first-seen order without reading array values."""
    from .expressions import Inverse, Pseudoinverse, Sum, operators_in
    from .leaves import Zero

    # A zero coefficient still has to validate the domain of an inverse.
    weights, terms = coalesce_terms(
        weights,
        terms,
        same,
        lambda term: any(
            isinstance(op, (Inverse, Pseudoinverse)) or op.stored_statuses
            for op in operators_in(term)
        ),
    )
    if not terms:
        return Zero(shape, dtype)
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
