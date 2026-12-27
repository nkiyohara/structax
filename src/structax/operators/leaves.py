"""Stored and structured leaf operators."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import reduce
from math import ceil, log2, pi, sqrt
from operator import add
from typing import ClassVar

import numpy as np

from .. import kernels
from ..backends import array_dtype, canonical_dtype, fft_scale, working_dtype
from ..fields import coordinate_field, static
from ..kernels.array import check, guard
from ..kernels.callbacks import ActionCallback
from ..properties import Property, unitary
from ..result import Status
from .base import Leaf, Operator
from .capabilities import (
    adjoint_defects,
    inverse_diagonal_guards,
    is_directly_solvable,
    is_scalar_triangular,
)
from .helpers import (
    Array,
    DType,
    _bijective_indices,
    _checked_indices,
    _matrix_bound,
    action_input,
    adjoint_pair_defect,
    checked_index_data,
    checked_psd_diagonal,
    diagonal_defects,
    promote_dtypes,
    stored_matrix_lower_bound,
)
from .traversal import ActionCost, NormBounds


@dataclass(frozen=True, repr=False, eq=False)
class Dense(Leaf):
    """A stored matrix."""

    _serializable: ClassVar[bool] = True

    matrix: Array

    def direct_cost(self, query):
        if query == "apply":
            m, n = map(int, self.shape)
            return ActionCost(m * n, m, m * n + n, matrix_available=True)
        return None

    @property
    def shape(self):
        return self._size(self.matrix.shape)

    @property
    def dtype(self):
        return canonical_dtype(self.matrix)

    def _diagonal_margins(self):
        """The diagonal and the sum of the other magnitudes in each row.

        With half of the sum from the row and half from the column, the margin bounds the
        Hermitian part (`Structax.ErrorBounds.Stability.gershgorin_coercive`) and the
        smallest singular value (`Structax.ErrorBounds.Stability.gershgorin_stable`) from
        below. Both follow from `Structax.ErrorBounds.Stability.gershgorin_form`.
        """
        entries = kernels.astype(self.in_orientation(self.matrix), dtype=working_dtype(self.dtype))
        d = kernels.diagonal(entries)
        index = kernels.arange(entries, n=self.shape[0])
        off = kernels.where(kernels.eq(index[:, None], index), 0, kernels.abs(entries))
        return d, kernels.sum(off, axis=1)

    def norm_bounds(self):
        """Stored entries bound the norm from below, and the Schur test bounds it from above.

        An entry is at most the norm of its column, which
        `Structax.ErrorBounds.Stability.column_le_norm` bounds by the 2-norm.
        `Structax.ErrorBounds.Stability.norm_le_schur` is the Schur test. The Frobenius
        norm is another upper bound (`Structax.ErrorBounds.Stability.norm_le_frobenius`).
        """
        return NormBounds(stored_matrix_lower_bound(self.matrix, self.shape), self.norm_bound())

    def norm_bound(self):
        return _matrix_bound(self.matrix)

    def matvec(self, x):
        return kernels.matmul(self.in_orientation(self.matrix), x)

    @property
    def stored_matrix(self):
        return self.matrix


@dataclass(frozen=True, repr=False, eq=False)
class Diagonal(Leaf):
    """`diag(values)`."""

    _serializable: ClassVar[bool] = True

    values: Array

    def direct_cost(self, query):
        if query == "apply":
            m, n = map(int, self.shape)
            return ActionCost(n, m, 2 * n)
        return None

    @property
    def shape(self):
        return (self.values.shape[0], self.values.shape[0])

    @property
    def dtype(self):
        return canonical_dtype(self.values)

    def _diagonal_margins(self):
        d = kernels.astype(self.values, dtype=working_dtype(self.dtype))
        if self.orientation in ("adjoint", "conjugate"):
            d = kernels.conj(d)
        return d, kernels.zeros(d.shape, dtype=kernels.real(d).dtype, like=d)

    def norm_bounds(self):
        """The largest magnitude is the norm.

        The smallest one bounds the singular values from below
        (`Structax.ErrorBounds.Stability.diagonal_stable`), and the smallest real part
        bounds the Hermitian part (`Structax.ErrorBounds.Stability.diagonal_coercive`).
        """
        value = self.norm_bound()
        return NormBounds(value, value)

    def norm_bound(self):
        return kernels.max(kernels.abs(self.values)) if int(self.shape[0]) else 0

    def checked_values(self):
        """Stored values, checking a nonnegative-diagonal promise when present."""
        return checked_psd_diagonal(self.values, self.properties)

    def matvec(self, x):
        values = self.checked_values()
        if self.orientation in ("adjoint", "conjugate"):
            values = kernels.conj(values)
        return (values if len(x.shape) == 1 else values[:, None]) * x


@dataclass(frozen=True, repr=False, eq=False)
class Identity(Leaf):
    """The identity on 𝔽ⁿ."""

    _serializable: ClassVar[bool] = True
    implicit_coefficients = True

    n: int = static()
    scalar_type: DType = static(default=None)

    def direct_cost(self, query):
        if query == "apply":
            m, n = map(int, self.shape)
            return ActionCost(n, m, 2 * n)
        return None

    @property
    def shape(self):
        return (self.n, self.n)

    @property
    def dtype(self):
        return self.scalar_type

    intrinsic_isometry = True

    def norm_bounds(self):
        value = self.norm_bound()
        return NormBounds(value, value)

    def norm_bound(self):
        return kernels.constant(value=int(all(map(int, self.shape))), dtype="real")

    def matvec(self, x):
        dtype = promote_dtypes(self.dtype, canonical_dtype(x))
        return x if x.dtype == dtype else kernels.astype(x, dtype=dtype)

    def _transform(self, adjoint):
        return self


@dataclass(frozen=True, repr=False, eq=False)
class Triangular(Leaf):
    """A triangular matrix. Only the named triangle of `matrix` is read; `unit` takes the
    diagonal as ones."""

    _serializable: ClassVar[bool] = True

    @property
    def triangular_storage(self):
        return self

    matrix: Array
    lower: bool = static(default=True)
    unit: bool = static(default=False)

    def direct_cost(self, query):
        if query == "apply":
            m, n = map(int, self.shape)
            return ActionCost(n * n // 2, n, 2 * n)
        return None

    @property
    def shape(self):
        return self._size(self.matrix.shape)

    @property
    def dtype(self):
        return canonical_dtype(self.matrix)

    def _triangle(self):
        if self.lower:
            return kernels.tril(self.matrix, k=-1 if self.unit else 0)
        return kernels.triu(self.matrix, k=1 if self.unit else 0)

    def entries(self):
        """The effective triangular matrix, with its unit diagonal if present, in the
        leaf's orientation."""
        triangle = self._triangle()
        if self.unit:
            triangle = triangle + kernels.eye(n=self.shape[0], dtype=self.dtype)
        return self.in_orientation(triangle)

    def norm_bound(self):
        return _matrix_bound(self._triangle(), diagonal=int(self.unit))

    def matvec(self, x):
        matrix = self._triangle()
        result = kernels.matmul(self.in_orientation(matrix), x)
        return result + x if self.unit else result


@inverse_diagonal_guards.register
def _triangular_inverse_diagonal_guards(op: Triangular, values, *, rtol):
    if op.unit or not int(op.shape[0]):
        return ()
    stored = kernels.tril(op.matrix) if op.lower else kernels.triu(op.matrix)
    scale = kernels.max(
        kernels.abs(stored), axis=0 if op.orientation in ("adjoint", "transpose") else 1
    )
    return (kernels.all(kernels.abs(values) > (rtol * int(max(values.shape))) * scale),)


@is_scalar_triangular.register
def _scalar_triangle(op: Triangular) -> bool:
    return True


@dataclass(frozen=True, repr=False, eq=False)
class Orthonormal(Leaf):
    """A matrix with orthonormal columns: unitary when square, an isometry when tall."""

    _serializable: ClassVar[bool] = True

    @property
    def basis_matrix(self):
        return self.matrix

    @property
    def basis_storage(self):
        return self

    matrix: Array

    def direct_cost(self, query):
        if query == "apply":
            m, n = map(int, self.shape)
            return ActionCost(m * n, m, m * n + n, matrix_available=True)
        return None

    @property
    def shape(self):
        return self._size(self.matrix.shape)

    @property
    def dtype(self):
        return canonical_dtype(self.matrix)

    @property
    def intrinsic_isometry(self):
        return self.shape[0] >= self.shape[1]

    def norm_bounds(self):
        value = self.norm_bound()
        return NormBounds(value, value)

    def norm_bound(self):
        return kernels.constant(value=int(all(map(int, self.shape))), dtype="real")

    def matvec(self, x):
        return kernels.matmul(self.in_orientation(self.matrix), x)


@is_directly_solvable.register
def _square_orthonormal(op: Orthonormal) -> bool:
    return op.shape[0] == op.shape[1]


@dataclass(frozen=True, repr=False, eq=False)
class Permutation(Leaf):
    """`x ↦ x[indices]`. The indices are an array, since a pivoted factorization
    computes them."""

    _serializable: ClassVar[bool] = True
    implicit_coefficients = True

    @property
    def index_storage(self):
        return self.indices

    def known_inverse(self):
        return self.H

    @property
    def basis_storage(self):
        return self

    indices: Array = coordinate_field(lambda op: op.indices.shape[0])
    scalar_type: DType = static(default=None, kw_only=True)

    @property
    def shape(self):
        return (self.indices.shape[0], self.indices.shape[0])

    @property
    def dtype(self):
        return self.scalar_type

    def norm_bound(self):
        return kernels.constant(value=1, dtype="real")

    @property
    def requires_index_check(self):
        """Only indices that a kernel constructed as a bijection need no check."""
        return _bijective_indices not in self.properties

    def index_status(self):
        """VIOLATED unless every index is in range and each position occurs once."""
        n = self.shape[0]
        indices, status = checked_index_data(self.indices, int(n))
        if not int(n):
            return status
        dtype = np.int64 if n > np.iinfo(np.int32).max else np.int32
        ones = kernels.ones((n,), dtype=dtype, like=indices)
        counts = kernels.scatter_add(ones, indices, n=n)
        valid = check(kernels.all(kernels.eq(counts, 1)), otherwise=int(Status.VIOLATED))
        # Substituting zero for an index out of range can itself complete a bijection.
        return kernels.maximum(status, valid)

    def index_checks(self):
        return (self.index_status(),) if self.requires_index_check else ()

    def checked_indices(self):
        """Safe indices guarded by VIOLATED unless each position occurs once."""
        if not self.requires_index_check:
            return self.indices
        indices, _ = checked_index_data(self.indices, int(self.shape[0]))
        return guard(indices, self.index_status())

    def matvec(self, x):
        indices = self.checked_indices()
        if self.orientation in ("adjoint", "transpose"):
            indices = kernels.inverse_permutation(indices)
        return kernels.gather(action_input(self, x), indices)


@dataclass(frozen=True, repr=False, eq=False)
class Selection(Leaf):
    """`x ↦ x[indices]`, picking k of n entries, repeats allowed: a k × n matrix of
    zeros and ones with one 1 per row. Its adjoint adds each entry back to where it was
    picked from. The indices are an array, so one plan serves new indices of the same
    length.

    `interval` is a static promise about them: `(start, stop)` for consecutive indices,
    or `(start, stop, step)` with a step above one for evenly spaced ones. Every
    execution checks it against the stored indices."""

    _serializable: ClassVar[bool] = True
    implicit_coefficients = True
    requires_index_check: ClassVar[bool] = True

    @property
    def axis_support(self):
        return self

    @property
    def index_storage(self):
        return self.indices

    indices: Array = coordinate_field(lambda op: op.n)
    n: int = static()
    distinct: bool = static(default=False, kw_only=True)
    interval: tuple[int, int] | tuple[int, int, int] | None = static(default=None, kw_only=True)
    scalar_type: DType = static(default=None, kw_only=True)

    def __post_init__(self):
        if type(self.distinct) is not bool:
            raise TypeError("distinct must be a static boolean promise")
        if self.interval is not None:
            start, stop, step = (*self.interval, 1)[:3]
            if len(self.interval) == 3 and step < 2:
                raise ValueError(
                    "a selection step must exceed one; omit it for consecutive indices"
                )
            if not 0 <= start <= stop <= self.n or len(range(start, stop, step)) != int(
                self.indices.shape[0]
            ):
                raise ValueError("selection interval must match its index count and lie in [0, n]")

    @property
    def progression(self) -> range | None:
        """The promised indices as a range with a positive step, or None without a promise."""
        return None if self.interval is None else range(*self.interval)

    @property
    def contiguous(self) -> tuple[int, int] | None:
        """The promised `(start, stop)` of consecutive indices, or None, also for a step."""
        steps = self.progression
        return None if steps is None or steps.step != 1 else (steps.start, steps.stop)

    @property
    def shape(self):
        return self._size((self.indices.shape[0], self.n))

    @property
    def dtype(self):
        return self.scalar_type

    def index_status(self):
        """Verify bounds and static selection promises without inspecting values on the host."""
        indices, status = checked_index_data(self.indices, self.n)
        if not self.distinct and self.interval is None:
            return status
        valid = kernels.ones((), dtype="bool", like=indices)
        if self.distinct and int(indices.shape[0]) > 1:
            ordered = kernels.sort(indices)
            valid = valid & kernels.all(kernels.ne(ordered[1:], ordered[:-1]))
        if (steps := self.progression) is not None:
            expected = kernels.arange(indices, n=len(steps))
            if steps.step != 1:
                expected = expected * steps.step
            expected = expected + steps.start
            valid = valid & kernels.all(kernels.eq(indices, expected))
        return kernels.maximum(status, check(valid, otherwise=int(Status.VIOLATED)))

    def index_checks(self):
        return (self.index_status(),)

    def checked_indices(self):
        """Safe indices guarded by VIOLATED when bounds or promises fail."""
        indices, _ = checked_index_data(self.indices, self.n)
        return guard(indices, self.index_status())

    def same_picks(self, other):
        """The same stored picks and static promises, independently of orientation."""
        return (
            isinstance(other, type(self))
            and self.indices is other.indices
            and self.n == other.n
            and self.distinct == other.distinct
            and self.interval == other.interval
        )

    def norm_bound(self):
        """√(the largest number of times one entry is picked)."""
        k = self.indices.shape[0]
        if k == 0:
            return kernels.zeros((), dtype="real", like=self.indices)
        indices = self.checked_indices()
        count_dtype = np.int64 if k > np.iinfo(np.int32).max else np.int32
        ones = kernels.ones((k,), dtype=count_dtype, like=indices)
        counts = kernels.scatter_add(ones, indices, n=self.n)
        return kernels.sqrt(kernels.max(counts))

    def matvec(self, x):
        """The unchecked action substitutes index zero for an out-of-range entry; a planned
        action reports VIOLATED."""
        indices = self.checked_indices()
        x = action_input(self, x)
        if self.orientation in ("adjoint", "transpose"):
            return kernels.scatter_add(x, indices, n=self.n)
        return kernels.gather(x, indices)


@dataclass(frozen=True, repr=False, eq=False)
class Sparse(Leaf):
    """An m × n matrix stored by its nonzero entries: `values[k]` at `(rows[k], cols[k])`,
    duplicates adding. The arrays are inputs, so one plan serves new entries and
    coordinates with the same number of entries; the shape is static."""

    _serializable: ClassVar[bool] = True
    requires_index_check: ClassVar[bool] = True

    @property
    def entry_support(self):
        return self

    values: Array
    rows: Array = coordinate_field(lambda op: op.size[0])
    cols: Array = coordinate_field(lambda op: op.size[1])
    size: tuple[int, int] = static()

    @property
    def shape(self):
        return self._size(self.size)

    @property
    def dtype(self):
        return canonical_dtype(self.values)

    def index_checks(self):
        """VIOLATED if any row, or any column, is out of range."""
        _, rows = checked_index_data(self.rows, self.size[0])
        _, cols = checked_index_data(self.cols, self.size[1])
        return rows, cols

    def checked_coordinates(self):
        """The rows and columns with out-of-range entries replaced by zero, guarded by
        `VIOLATED` if any row lies outside [0, m) or any column outside [0, n)."""
        return _checked_indices(self.rows, self.size[0]), _checked_indices(self.cols, self.size[1])

    def norm_bound(self):
        """√(c r), with c and r the largest column and row sums of the absolute stored
        values. It bounds the 2-norm (Golub and Van Loan, Matrix Computations, 4th ed.,
        §2.3), also when duplicate entries cancel, though then less tightly."""
        if self.values.shape[0] == 0:
            return kernels.zeros((), dtype="real", like=self.values)
        rows, cols = self.checked_coordinates()
        values = self.values
        if self.dtype.kind in "iu":
            values = kernels.astype(values, dtype=working_dtype(self.dtype))
        absolute = kernels.abs(values)
        row_sums = kernels.scatter_add(absolute, rows, n=self.size[0])
        col_sums = kernels.scatter_add(absolute, cols, n=self.size[1])
        return kernels.sqrt(kernels.max(row_sums)) * kernels.sqrt(kernels.max(col_sums))

    def matvec(self, x):
        """Gather x at the columns, scale by the values, and scatter-add into the rows;
        transposed, rows and columns swap, and the adjoint also conjugates the values."""
        rows, cols = self.checked_coordinates()
        if self.orientation in ("transpose", "adjoint"):
            rows, cols = cols, rows
        values = self.values
        if self.orientation in ("adjoint", "conjugate"):
            values = kernels.conj(values)
        if len(x.shape) == 2:
            values = kernels.reshape(values, shape=(values.shape[0], 1))
        selected = kernels.gather(x, cols)
        return kernels.scatter_add(kernels.mul(values, selected), rows, n=self.shape[0])


@dataclass(frozen=True, repr=False, eq=False)
class Linear(Leaf):
    """A map known only by its action `function`, and by `adjoint` when given.

    `inputs` are the arrays the function depends on, passed to it after its argument.
    Giving them here instead of closing over them lets one plan serve new values and
    lets derivatives reach them.
    """

    _serializable: ClassVar[bool] = False

    bounded = False

    inputs: tuple[Array, ...]
    function: ActionCallback = static()
    size: tuple[int, int] = static()
    scalar_type: DType = static()
    adjoint: ActionCallback | None = static(default=None)

    @property
    def shape(self):
        return self._size(self.size)

    @property
    def dtype(self):
        return self.scalar_type

    def matvec(self, x):
        if len(x.shape) == 2:
            return kernels.transpose(
                kernels.map(self.matvec, kernels.transpose(x), count=x.shape[1])
            )
        conjugated = self.orientation in ("transpose", "conjugate")
        vector = kernels.conj(x) if conjugated else x
        result_spec = ((self.shape[0],), promote_dtypes(self.dtype, canonical_dtype(x)))
        if self.orientation in ("transpose", "adjoint"):
            result = kernels.call_adjoint(
                self.function, vector, *self.inputs, like=result_spec, adjoint=self.adjoint
            )
        else:
            shape, dtype = result_spec
            result = kernels.call(self.function, vector, *self.inputs, shape=shape, dtype=dtype)
        return kernels.conj(result) if conjugated else result


@dataclass(frozen=True, repr=False, eq=False)
class Zero(Leaf):
    """The zero map from 𝔽ⁿ to 𝔽ᵐ. It holds nothing."""

    _serializable: ClassVar[bool] = True
    implicit_coefficients = True

    size: tuple[int, int] = static()
    scalar_type: DType = static(default=None)

    def direct_cost(self, query):
        if query == "apply":
            m, n = map(int, self.shape)
            return ActionCost(n, m, 2 * n)
        return None

    @property
    def shape(self):
        return self._size(self.size)

    @property
    def dtype(self):
        return self.scalar_type

    def norm_bounds(self):
        value = self.norm_bound()
        return NormBounds(value, value)

    def norm_bound(self):
        return kernels.constant(value=0, dtype="real")

    def matvec(self, x):
        return kernels.zeros(
            (self.shape[0], *x.shape[1:]), dtype=promote_dtypes(self.dtype, canonical_dtype(x))
        )

    zero_map = True


@dataclass(frozen=True, repr=False, eq=False)
class CheckedZero(Zero):
    """The zero map left by an operator whose index or status checks still apply.

    `source` holds the parts with those checks and is never applied. Every rule for
    `Zero` holds, and each answer reports the checks.
    """

    source: tuple[Operator, ...] = ()

    @property
    def erased_source(self):
        return self.source


@dataclass(frozen=True, repr=False, eq=False)
class Circulant(Leaf):
    """The circulant matrix with first column `column`. The DFT transform
    diagonalizes it."""

    _serializable: ClassVar[bool] = True

    column: Array

    def direct_cost(self, query):
        if query == "apply":
            m, n = map(int, self.shape)
            return ActionCost(3 * n * max(1, ceil(log2(max(n, 1)))), n, 2 * n)
        return None

    @property
    def shape(self):
        return (self.column.shape[0],) * 2

    @property
    def dtype(self):
        return canonical_dtype(self.column)

    def norm_bound(self):
        return kernels.sum(kernels.abs(self.column))

    def spectrum(self):
        """The eigenvalues √n · F c, in the leaf's orientation."""
        transposed = self.orientation in ("transpose", "conjugate")
        scale = fft_scale(int(self.shape[0]), inverse=transposed)
        values = kernels.fft(self.column, inverse=transposed, exact=True) * scale
        return kernels.conj(values) if self.orientation in ("adjoint", "conjugate") else values

    def matvec(self, x):
        values = self.spectrum()
        if len(x.shape) == 2:
            values = values[:, None]
        result = kernels.fft(values * kernels.fft(x, exact=True), inverse=True, exact=True)
        return (
            result
            if promote_dtypes(self.dtype, canonical_dtype(x)).kind == "c"
            else kernels.real(result)
        )


# A side with at most this many stored entries costs less as a stencil than as an FFT
# embedding of twice the order, and its action rounds each entry independently.
_STENCIL_ENTRIES = 8


@dataclass(frozen=True, repr=False, eq=False)
class Toeplitz(Leaf):
    """The Toeplitz matrix of order `n` with first column `column` and first row `row`.

    With `row` given its first entry is ignored. Without `row`, the entries above the diagonal
    are the conjugates of those below and the diagonal is `column[0]`, so the matrix is
    Hermitian when that entry is real.
    The stored entries may be fewer than `n`; the rest are zero, so the bandwidth is
    part of the structure.
    """

    _serializable: ClassVar[bool] = True

    column: Array
    row: Array | None
    n: int = static()

    @property
    def shape(self):
        return self.n, self.n

    @property
    def dtype(self):
        return promote_dtypes(
            canonical_dtype(self.column),
            canonical_dtype(self.row) if self.row is not None else None,
        )

    def norm_bound(self):
        upper = self.column if self.row is None else self.row
        return kernels.sum(kernels.abs(self.column)) + kernels.sum(kernels.abs(upper[1:]))

    @property
    def acts_by_stencil(self):
        """Whether `matvec` sums over the stored lags, rather than by a circulant embedding
        of order 2n. The lengths are static, so the choice never depends on entries."""
        sides = (self.column,) if self.row is None else (self.column, self.row)
        return max(int(side.shape[0]) for side in sides) <= _STENCIL_ENTRIES

    def _stencil(self, upper, x):
        """(T x)ᵢ = Σₖ cₖ xᵢ₋ₖ over the stored lags alone."""
        transposed = self.orientation in ("transpose", "adjoint")
        diagonals = [(0, self.column[0])]
        for offset, side in ((-1, self.column[1:]), (1, upper)):
            offset = -offset if transposed else offset
            diagonals += [(offset * (i + 1), side[i]) for i in range(int(side.shape[0]))]
        pieces = []
        for offset, entry in diagonals:
            if self.orientation in ("adjoint", "conjugate"):
                entry = kernels.conj(entry)
            # Multiplying whole columns, the main diagonal first, keeps the order symbolic in
            # the cost. A slice alone would have a numeric length.
            before, after = max(-offset, 0), max(offset, 0)
            scaled = entry * x
            if offset:
                kept = scaled[after : self.n - before]
                scaled = kernels.pad(kept, before=before, after=after)
            pieces.append(scaled)
        return reduce(add, pieces)

    def matvec(self, x):
        """Apply a stencil when every stored side is short, and a circulant embedding by
        FFT otherwise. The lengths are static, so the choice never depends on entries.

        `Structax.ToeplitzSelection.stencil_action` sums over the stored lags."""
        upper = kernels.conj(self.column[1:]) if self.row is None else self.row[1:]
        if self.acts_by_stencil:
            return self._stencil(upper, x)
        # The column and reversed upper diagonals meet across the zero-padded gap.
        embedding = kernels.concatenate(
            (
                kernels.pad(self.column, after=2 * self.n - self.column.shape[0] - upper.shape[0]),
                kernels.flip(upper),
            )
        )
        padded = kernels.pad(x, after=self.n)
        return Circulant(embedding, orientation=self.orientation).matvec(padded)[: self.n]

    @property
    def stored_axis_lengths(self):
        return tuple(
            v.shape[0]
            for v in (self.column, self.row)
            if v is not None and int(v.shape[0]) == int(self.shape[0])
        )

    def preconditioner_hint(self, path):
        return (
            "consider Chan circulant preconditioning with "
            "stx.methods.CG(preconditioner="
            f"stx.preconditioning.circulant_preconditioner({path})); "
            f"stx.preconditioning.circulant_preconditioner({path}, kind='strang') "
            "is also an option when "
            "its positive definiteness is established"
        )


@dataclass(frozen=True, repr=False, eq=False)
class Banded(Leaf):
    """A square banded matrix: `bands[i]` holds the diagonal at `offsets[i]`, positive
    above the main diagonal, each of length n − |offset|."""

    _serializable: ClassVar[bool] = True

    bands: tuple[Array, ...]
    offsets: tuple[int, ...] = static()

    def direct_cost(self, query):
        if query == "apply":
            m, n = map(int, self.shape)
            return ActionCost(len(self.offsets) * n, m, len(self.offsets) * n + n)
        return None

    @property
    def shape(self):
        n = self.bands[0].shape[0] + abs(self.offsets[0])
        return n, n

    @property
    def dtype(self):
        return promote_dtypes(*(canonical_dtype(band) for band in self.bands))

    def _diagonal_margins(self):
        n = self.shape[0]
        d = kernels.zeros((n,), dtype=working_dtype(self.dtype), like=self.bands[0])
        off = kernels.real(d)
        for offset, band in zip(self.offsets, self.bands, strict=True):
            band = kernels.astype(band, dtype=working_dtype(self.dtype))
            if self.orientation in ("transpose", "adjoint"):
                offset = -offset
            if offset == 0:
                d = kernels.conj(band) if self.orientation in ("adjoint", "conjugate") else band
            else:
                off = off + kernels.pad(
                    kernels.abs(band), before=max(-offset, 0), after=max(offset, 0)
                )
        return d, off

    def norm_bounds(self):
        """Each stored entry is a coordinate of A eⱼ, hence bounded by ‖A‖₂.

        The triangle inequality over shifted diagonal matrices gives the upper
        endpoint. A raw record with repeated offsets may cancel at a coordinate.
        """
        maxima = tuple(kernels.max(kernels.abs(b)) for b in self.bands)
        distinct = len(set(self.offsets)) == len(self.offsets)
        lower = reduce(kernels.maximum, maxima) if distinct else None
        return NormBounds(lower=lower, upper=sum(maxima))

    def norm_bound(self):
        return sum(kernels.max(kernels.abs(band)) for band in self.bands)

    def matvec(self, x):
        pieces = []
        for offset, band in zip(self.offsets, self.bands, strict=True):
            if self.orientation in ("transpose", "adjoint"):
                offset = -offset
            if self.orientation in ("adjoint", "conjugate"):
                band = kernels.conj(band)
            start = max(offset, 0)
            part = x[start : start + band.shape[0]]
            values = band * part if len(x.shape) == 1 else band[:, None] * part
            pieces.append(kernels.pad(values, before=max(-offset, 0), after=start))
        return reduce(add, pieces)


is_directly_solvable.register(Banded, is_scalar_triangular)


@is_scalar_triangular.register
def _one_sided_bands(op: Banded) -> bool:
    return min(op.offsets) >= 0 or max(op.offsets) <= 0


@inverse_diagonal_guards.register
def _banded_inverse_diagonal_guards(op: Banded, values, *, rtol):
    if not int(op.shape[0]):
        return ()
    scale = reduce(kernels.maximum, (kernels.max(kernels.abs(b)) for b in op.bands))
    return (kernels.all(kernels.abs(values) > (rtol * int(max(values.shape))) * scale),)


@adjoint_defects.register
def _stored_diagonal_defects(op: Diagonal):
    return diagonal_defects(op.values)


@adjoint_defects.register(Identity)
@adjoint_defects.register(Zero)
def _no_defects(op):
    return ()


@adjoint_defects.register
def _circulant_defects(op: Circulant):
    column = op.column
    reflected = kernels.concatenate((column[:1], kernels.flip(column[1:])))
    return (adjoint_pair_defect(column, reflected, column[:1], column[:1]),)


@adjoint_defects.register
def _toeplitz_defects(op: Toeplitz):
    column, row = op.column, op.row
    found = diagonal_defects(column[:1])
    if row is None:
        return found
    width = max(int(column.shape[0]), int(row.shape[0]))
    below = kernels.pad(column[1:], after=width - column.shape[0])
    above = kernels.pad(row[1:], after=width - row.shape[0])
    return (*found, adjoint_pair_defect(below, above, column[:1], column[:1]))


@adjoint_defects.register
def _banded_defects(op: Banded):
    bands: dict[int, Array] = {}
    for offset, band in zip(op.offsets, op.bands, strict=True):
        bands[offset] = bands[offset] + band if offset in bands else band
    n = int(op.shape[0])
    main = bands.get(0)
    if main is None:
        main = kernels.zeros((n,), dtype=array_dtype(op.bands[0]), like=op.bands[0])
    found = diagonal_defects(main)
    for offset in sorted({abs(offset) for offset in bands} - {0}):
        band = bands[offset if offset in bands else -offset]
        missing = kernels.zeros(band.shape, dtype=array_dtype(band), like=band)
        above, below = bands.get(offset, missing), bands.get(-offset, missing)
        found += (adjoint_pair_defect(above, below, main[: n - offset], main[offset:]),)
    return found


@dataclass(frozen=True, repr=False, eq=False)
class ToeplitzLevinson(Leaf):
    """A Hermitian positive definite Toeplitz matrix held as its Levinson–Durbin
    generators: the last column of the inverse, scaled to end in one, and the prediction
    error variances. It has no `matvec`; it is solved with by the Gohberg–Semencul
    formula and gives its log determinant from the variances."""

    _serializable: ClassVar[bool] = True
    fixed_precision = True

    bounded = False
    last: Array
    variances: Array

    @property
    def shape(self):
        return (self.last.shape[0],) * 2

    @property
    def dtype(self):
        return canonical_dtype(self.last)


@dataclass(frozen=True, repr=False, eq=False)
class BandedLU(Leaf):
    """A banded matrix held as its LU factorization with partial pivoting, in LAPACK
    band storage. The factors interleave row swaps and eliminations, which no product
    of a permutation and banded triangles expresses. They are the factors of A/2^exponent,
    so that products of small entries of A stay in range. It has no `matvec`; it is what
    the banded LU factorization returns, and is solved with directly."""

    _serializable: ClassVar[bool] = True
    fixed_precision = True

    bounded = False

    factors: Array
    pivots: Array
    lower: int = static()
    upper: int = static()
    exponent: Array | int = 0

    @property
    def shape(self):
        return (self.factors.shape[1],) * 2

    @property
    def dtype(self):
        return canonical_dtype(self.factors)


@dataclass(frozen=True, repr=False, eq=False)
class DFT(Leaf):
    """The unitary discrete DFT transform on 𝔽ⁿ. It holds no scalars."""

    _serializable: ClassVar[bool] = True
    implicit_coefficients = True

    def validate_scalar_type(self, dtype):
        if dtype.kind != "c":
            raise ValueError("A DFT operator needs a complex dtype")

    @property
    def basis_storage(self):
        return self

    n: int = static()
    scalar_type: DType = static(default="complex", kw_only=True)

    def direct_cost(self, query):
        if query == "apply":
            m, n = map(int, self.shape)
            return ActionCost(3 * n * max(1, ceil(log2(max(n, 1)))), n, 2 * n)
        return None

    @property
    def shape(self):
        return self.n, self.n

    @property
    def dtype(self):
        return self.scalar_type

    intrinsic_isometry = True

    def norm_bounds(self):
        value = self.norm_bound()
        return NormBounds(value, value)

    def norm_bound(self):
        return kernels.constant(value=int(all(map(int, self.shape))), dtype="real")

    def matvec(self, x):
        if isinstance(self.scalar_type, np.dtype):
            source = canonical_dtype(x)
            dtype = promote_dtypes(self.scalar_type, source)
            # FFT supplies the complex field itself. Elevate real input precision
            # without allocating an unnecessary complex copy first.
            if source.kind != "c":
                dtype = dtype.type(0).real.dtype
            if dtype != source:
                x = kernels.astype(x, dtype=dtype)
        return kernels.fft(x, inverse=self.orientation in ("adjoint", "conjugate"))

    def _transform(self, adjoint):
        return super()._transform(True) if adjoint else self


@dataclass(frozen=True, repr=False, eq=False)
class DST(Leaf):
    """The orthogonal discrete sine transform (DST-I) on ℝⁿ, which diagonalizes every
    symmetric tridiagonal Toeplitz matrix. It holds no scalars and is its own inverse."""

    _serializable: ClassVar[bool] = True
    implicit_coefficients = True

    def validate_scalar_type(self, dtype):
        if dtype.kind not in "fc":
            raise ValueError("A sine operator needs a floating or complex dtype")

    @property
    def basis_storage(self):
        return self

    n: int = static()
    scalar_type: DType = static(default=None, kw_only=True)

    @property
    def shape(self):
        return self.n, self.n

    @property
    def dtype(self):
        return self.scalar_type

    intrinsic_isometry = True

    def norm_bounds(self):
        value = self.norm_bound()
        return NormBounds(value, value)

    def norm_bound(self):
        return kernels.constant(value=int(all(map(int, self.shape))), dtype="real")

    def matvec(self, x):
        return kernels.dst(action_input(self, x))

    def _transform(self, adjoint):
        return self


@is_directly_solvable.register
def _direct_leaf_solve(
    op: Diagonal | Identity | Triangular | Permutation | ToeplitzLevinson | BandedLU | DFT | DST,
) -> bool:
    return True


@dataclass(frozen=True, repr=False, eq=False)
class DCT(Leaf):
    """The orthonormal DCT-II on a cell-centered grid."""

    _serializable: ClassVar[bool] = True

    n: int = static()
    properties: frozenset[Property] = static(default=frozenset((unitary,)), kw_only=True)

    @property
    def shape(self):
        return self.n, self.n

    @property
    def dtype(self):
        return "real"

    intrinsic_isometry = True

    def norm_bounds(self):
        value = self.norm_bound()
        return NormBounds(value, value)

    def norm_bound(self):
        return kernels.constant(value=int(all(map(int, self.shape))), dtype="real")

    def matvec(self, x):
        x = kernels.astype(x, dtype=working_dtype(self.dtype, canonical_dtype(x)))
        inverse = self.orientation in ("adjoint", "transpose")
        n = self.n
        k = kernels.arange(n=n)
        angle = kernels.astype(k, dtype=x.real.dtype) * (pi / (2 * n))
        phase = kernels.exp(1j * angle)
        # Only the constant mode has a different normalization. Build the
        # weights directly so the FFT workspace needs no coordinate mask.
        dc = kernels.constant(k, value=(sqrt(2),), dtype=x.real.dtype)
        weight = kernels.concatenate((dc, kernels.ones((n - 1,), dtype=x.real.dtype, like=k)))
        if x.ndim == 2:
            phase, weight = phase[:, None], weight[:, None]

        def transform(value):
            if inverse:
                spectrum = value * phase * weight
                spectrum = kernels.concatenate(
                    (
                        spectrum,
                        kernels.zeros(spectrum[:1].shape, dtype=spectrum.dtype, like=spectrum),
                        spectrum[1:][::-1].conj(),
                    )
                )
                return kernels.fft(spectrum, inverse=True)[:n].real
            extended = kernels.concatenate((value, value[::-1]))
            return (kernels.fft(extended)[:n] * phase.conj()).real / weight

        result = transform(x.real)
        if array_dtype(x).kind == "c":
            result = result + 1j * transform(x.imag)
        return kernels.astype(result, dtype=x.dtype)


@dataclass(frozen=True, repr=False, eq=False)
class ReflectiveTridiagonal(Leaf):
    """A real symmetric tridiagonal stencil with cell-centered reflection."""

    _serializable: ClassVar[bool] = True

    center: Array
    neighbor: Array
    n: int = static()

    @property
    def shape(self):
        return self.n, self.n

    @property
    def dtype(self):
        return promote_dtypes(canonical_dtype(self.center), canonical_dtype(self.neighbor))

    def norm_bound(self):
        return kernels.abs(self.center + 2 * self.neighbor) + 4 * kernels.abs(self.neighbor)

    def matvec(self, x):
        x = action_input(self, x)
        edges = x[1:] - x[:-1]
        zero = kernels.zeros(x[:1].shape, dtype=x.dtype, like=x)
        laplacian = kernels.concatenate((edges, zero)) - kernels.concatenate((zero, edges))
        return (self.center + 2 * self.neighbor) * x + self.neighbor * laplacian

    def _transform(self, adjoint):
        return self


@dataclass(frozen=True, repr=False, eq=False)
class SymplecticForm(Operator):
    """The symplectic form J with upper-right block I and lower-left block −I."""

    _serializable: ClassVar[bool] = True

    m: int = static()
    scalar_type: DType = static(default=None)
    transposed: bool = static(default=False)

    @property
    def shape(self):
        return (2 * self.m, 2 * self.m)

    @property
    def dtype(self):
        return self.scalar_type

    def norm_bound(self):
        return kernels.constant(value=1, dtype="real")

    def _transform(self, adjoint):
        return replace(self, transposed=not self.transposed)

    def matvec(self, x):
        return self.block_action(action_input(self, x), self.m, self.transposed)

    @staticmethod
    def block_action(x, m, transpose=False):
        if not m:
            return x
        q, p = x[:m], x[m:]
        return kernels.concatenate((-p, q)) if transpose else kernels.concatenate((p, -q))


def zero_map(shape, dtype, source=()):
    return CheckedZero(shape, dtype, source=source) if source else Zero(shape, dtype)


def matrix_view(array):
    """Preserve an existing buffer as an operator without numerical conversion."""
    return Dense(array)
