"""The common interface for linear maps and oriented leaves."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from functools import singledispatch
from numbers import Number
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol, overload

from .. import kernels
from ..backends import arithmetic_dtype
from ..errors import Unsupported
from ..fields import (
    Structured,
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
class Operator(Structured):
    """A linear map from 𝔽ⁿ to 𝔽ᵐ, described by how it is built.

    Combine operators with `+`, `-`, `@`, scalar `*` and `/`, `.H` and `.T`.
    `properties` holds what was promised about this expression with `assume`.
    `bounded` says whether the kind has a norm bound from structure; a composite
    has one when all its parts do.
    """

    serializable: ClassVar[bool] = True

    directly_solvable: ClassVar[bool] = False

    @property
    def _stored_statuses(self):
        return ()

    def known_inverse(self):
        """An exact inverse already available in this representation, if any."""
        return None

    def is_directly_solvable(self) -> bool:
        """Whether this structure has a direct solve rule without factorization."""
        return self.directly_solvable

    def is_structured_block_bidiagonal(self) -> bool:
        """Whether block bidiagonal rules should preserve the blocks' structure."""
        return False

    def has_specialized_apply(self) -> bool:
        """Whether a dedicated structure-specific apply rule replaces `apply_leaf`."""
        return self.is_structured_block_bidiagonal()

    def is_scalar_triangular(self) -> bool:
        """Whether scalar triangular identities apply to this operator."""
        return False

    def inverse_diagonal_guards(self, values, *, rtol):
        """Additional Boolean checks for reciprocal triangular pivots.

        The caller checks the pivots themselves. Implementations check stored
        entries and pivot scales using the supplied one-entry relative tolerance.
        Return an iterable of scalar predicates, computed only with kernels.
        """
        return ()

    supports_principal_slice: ClassVar[bool] = False

    def slice_principal(self, start: int, stop: int, valid) -> "Operator":
        """Extract the contiguous principal submatrix `[start:stop, start:stop]`."""
        raise Unsupported(f"{type(self).__name__} does not support contiguous principal slicing")

    has_stored_frobenius_parts: ClassVar[bool] = False

    def stored_frobenius_parts(self) -> tuple[Any, ...]:
        """Disjoint stored entry arrays whose squared magnitudes sum to ‖A‖_F²."""
        raise Unsupported(f"{type(self).__name__} does not expose stored Frobenius parts")

    bounded: ClassVar[bool] = True
    bound_fields: ClassVar[tuple[str, ...] | None] = None

    properties: frozenset[Property] = static(default=frozenset())

    def __repr__(self):
        from .display import _operator_text

        for depth in (3, 2, 1, 0):
            text = _operator_text(self, depth, top=True)
            if len(text) <= 210 or depth == 0:
                return text

    def _display_expression(self):
        return self

    @property
    def shape(self) -> tuple[int, int]:
        """`(m, n)` for a map from 𝔽ⁿ to 𝔽ᵐ. Every kind defines this."""
        raise NotImplementedError

    @property
    def dtype(self) -> DType:
        """The result type of the scalars the operator holds, `None` when it holds no scalars,
        as a permutation does, and the token `"complex"` when its scalars are complex at the
        precision of what it meets, as the Fourier transform's are."""
        raise NotImplementedError

    def matvec(self, x: Array) -> Array:
        """The map applied to `x` of shape `(n,)` or `(n, k)`, straight from the definition.

        This is what the operator *means*. It is unplanned and unchecked; use
        `stx.apply` for a planned product. Kinds without a direct action, such as
        `Inverse`, raise `Unsupported`.
        """
        return self.apply_parts(x, lambda part, value: part.matvec(value))

    def apply_parts(self, vector, action):
        """Apply a composite operator using `action(part, vector)` for its children."""
        raise Unsupported(f"{type(self).__name__} has no direct action")

    def diagonal_margins(self):
        """Stored diagonal entries and absolute off-diagonal row sums, or None.

        Implementations must use O(stored entries) work without forming the map.
        These quantities let the planner verify diagonal promises cheaply.
        """
        return None

    def norm_bound(self) -> Array | None:
        """An upper bound on the spectral norm, from the structure alone, or None when the
        structure gives none, as for a map known only by its action."""
        return None

    @property
    def H(self) -> "Operator":
        """The adjoint (conjugate transpose)."""
        if self.properties.intersection((hermitian, positive_definite, positive_semidefinite)):
            return self
        if skew_hermitian in self.properties:
            return -self
        return self._transform(True)

    @property
    def T(self) -> "Operator":
        """The transpose."""
        if symmetric in self.properties:
            return self
        return self._transform(False)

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
        """Entrywise conjugation, distributed through the expression to its leaves."""
        from .expressions import is_real

        if is_real(self.dtype):
            return self
        return replace(self._transform(False)._transform(True), properties=self.properties)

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
        from .builders import product

        if not isinstance(other, Operator):
            if not hasattr(other, "shape") or not hasattr(other, "dtype"):
                return NotImplemented
            # Queries are built on operators; K @ b is where an operator makes a query.
            from ..queries import apply

            return apply(self, other)
        return product(self, other)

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

    def _transform(self, adjoint):
        raise Unsupported(f"{type(self).__name__} has no orientation rule")


Orientation = Literal["plain", "transpose", "adjoint", "conjugate"]


@dataclass(frozen=True, repr=False, eq=False, kw_only=True)
class Leaf(Operator):
    """An operator that is not built from other operators.

    `orientation` says whether the leaf stands for its stored matrix, its transpose,
    its adjoint or its entrywise conjugate. That is how `.T` and `.H` are taken without
    touching an array, and why every leaf that can be solved with can also be solved
    with transposed.
    """

    serializable: ClassVar[bool] = False

    orientation: Orientation = static(default="plain")

    def _size(self, size):
        return tuple(size[::-1] if self.orientation in ("transpose", "adjoint") else size)

    def oriented(self, array):
        """The stored array as the matrix this leaf stands for, in its orientation."""
        if self.orientation in ("transpose", "adjoint"):
            array = kernels.transpose(array)
        return kernels.conj(array) if self.orientation in ("adjoint", "conjugate") else array

    def in_orientation(self, operator: Operator) -> Operator:
        """`operator`, standing for the stored matrix, taken in this leaf's orientation:
        as it is, transposed, adjoint or conjugate."""
        return in_orientation(operator, self.orientation)

    def _transform(self, adjoint):
        orientation = orientations[adjoint][self.orientation]
        return replace(
            self, orientation=orientation, properties=transposed_properties(self.properties)
        )


class Entrywise(Leaf):
    """Entries defined on a domain that can be restricted before evaluation."""

    serializable: ClassVar[bool] = False

    def _on_support(self, support):
        raise NotImplementedError


def bounded(a: Operator) -> bool:
    def visit(part):
        if isinstance(part, Operator):
            names = part.bound_fields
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
    from .expressions import Sum, operators_in
    from .leaves import Zero

    weights, terms = coalesce_terms(
        weights, terms, same, lambda term: any(op._stored_statuses for op in operators_in(term))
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
