"""Stored and structured leaf operators."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import reduce
from math import pi, prod, sqrt
from operator import add
from typing import ClassVar

import numpy as np

from .. import kernels
from ..answers import Status
from ..backends import canonical_dtype, working_dtype
from ..fields import static
from ..kernels.array import check, guard
from ..properties import Property, unitary
from .base import Leaf, Operator
from .helpers import (
    Array,
    DType,
    _bijective_indices,
    _checked_indices,
    _matrix_bound,
    action_input,
    checked_index_data,
    checked_psd_diagonal,
    promote_dtypes,
)


@dataclass(frozen=True, repr=False, eq=False)
class Dense(Leaf):
    """A stored matrix."""

    serializable: ClassVar[bool] = True

    matrix: Array

    @property
    def shape(self):
        return self._size(self.matrix.shape)

    @property
    def dtype(self):
        return canonical_dtype(self.matrix)

    def diagonal_margins(self):
        entries = kernels.astype(self.oriented(self.matrix), dtype=working_dtype(self.dtype))
        d = kernels.diagonal(entries)
        index = kernels.arange(entries, n=self.shape[0])
        off = kernels.where(kernels.eq(index[:, None], index), 0, kernels.abs(entries))
        return d, kernels.sum(off, axis=1)

    def norm_bound(self):
        return _matrix_bound(self.matrix)

    def matvec(self, x):
        return kernels.matmul(self.oriented(self.matrix), x)


@dataclass(frozen=True, repr=False, eq=False)
class Diagonal(Leaf):
    """`diag(values)`."""

    serializable: ClassVar[bool] = True

    values: Array

    directly_solvable: ClassVar[bool] = True

    @property
    def shape(self):
        return (self.values.shape[0], self.values.shape[0])

    @property
    def dtype(self):
        return canonical_dtype(self.values)

    def diagonal_margins(self):
        d = kernels.astype(self.values, dtype=working_dtype(self.dtype))
        if self.orientation in ("adjoint", "conjugate"):
            d = kernels.conj(d)
        return d, kernels.zeros(d.shape, dtype=kernels.real(d).dtype, like=d)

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

    serializable: ClassVar[bool] = True

    n: int = static()
    scalar_type: DType = static(default=None)

    directly_solvable: ClassVar[bool] = True

    @property
    def shape(self):
        return (self.n, self.n)

    @property
    def dtype(self):
        return self.scalar_type

    def norm_bound(self):
        return kernels.constant(value=1, dtype="real")

    def matvec(self, x):
        dtype = promote_dtypes(self.dtype, canonical_dtype(x))
        return x if x.dtype == dtype else kernels.astype(x, dtype=dtype)

    def _transform(self, adjoint):
        return self


@dataclass(frozen=True, repr=False, eq=False)
class Triangular(Leaf):
    """A triangular matrix. Only the named triangle of `matrix` is read; `unit` takes the
    diagonal as ones."""

    serializable: ClassVar[bool] = True

    matrix: Array
    lower: bool = static(default=True)
    unit: bool = static(default=False)

    directly_solvable: ClassVar[bool] = True

    def inverse_diagonal_guards(self, values, *, rtol):
        if self.unit or not int(self.shape[0]):
            return ()
        stored = kernels.tril(self.matrix) if self.lower else kernels.triu(self.matrix)
        scale = kernels.max(
            kernels.abs(stored), axis=0 if self.orientation in ("adjoint", "transpose") else 1
        )
        return (kernels.all(kernels.abs(values) > (rtol * int(max(values.shape))) * scale),)

    def is_scalar_triangular(self) -> bool:
        return True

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
        return self.oriented(triangle)

    def norm_bound(self):
        return _matrix_bound(self._triangle(), diagonal=int(self.unit))

    def matvec(self, x):
        matrix = self._triangle()
        result = kernels.matmul(self.oriented(matrix), x)
        return result + x if self.unit else result


@dataclass(frozen=True, repr=False, eq=False)
class Orthonormal(Leaf):
    """A matrix with orthonormal columns: unitary when square, an isometry when tall."""

    serializable: ClassVar[bool] = True

    matrix: Array

    def is_directly_solvable(self) -> bool:
        return self.shape[0] == self.shape[1]

    @property
    def shape(self):
        return self._size(self.matrix.shape)

    @property
    def dtype(self):
        return canonical_dtype(self.matrix)

    def norm_bound(self):
        return kernels.constant(value=1, dtype="real")

    def matvec(self, x):
        return kernels.matmul(self.oriented(self.matrix), x)


@dataclass(frozen=True, repr=False, eq=False)
class Permutation(Leaf):
    """`x ↦ x[indices]`. The indices are an array, since a pivoted factorization
    computes them."""

    serializable: ClassVar[bool] = True

    indices: Array = field(metadata={"coordinate": lambda op: op.indices.shape[0]})
    scalar_type: DType = static(default=None, kw_only=True)

    directly_solvable: ClassVar[bool] = True

    @property
    def shape(self):
        return (self.indices.shape[0], self.indices.shape[0])

    @property
    def dtype(self):
        return self.scalar_type

    def norm_bound(self):
        return kernels.constant(value=1, dtype="real")

    def checked_indices(self):
        """Safe indices guarded by VIOLATED unless each position occurs once."""
        if _bijective_indices in self.properties:
            return self.indices
        n = self.shape[0]
        indices = _checked_indices(self.indices, int(n))
        if not int(n):
            return indices
        dtype = np.int64 if n > np.iinfo(np.int32).max else np.int32
        ones = kernels.ones((n,), dtype=dtype, like=indices)
        counts = kernels.scatter_add(ones, indices, n=n)
        valid = check(kernels.all(kernels.eq(counts, 1)), otherwise=int(Status.VIOLATED))
        return guard(indices, valid)

    def matvec(self, x):
        indices = self.checked_indices()
        if self.orientation in ("adjoint", "transpose"):
            indices = kernels.inverse_permutation(indices)
        return kernels.gather(action_input(self, x), indices)


@dataclass(frozen=True, repr=False, eq=False)
class AxisPermutation(Leaf):
    """Tensor-axis transposition in row-major order, with no stored index array."""

    serializable: ClassVar[bool] = True
    directly_solvable: ClassVar[bool] = True

    tensor_shape: tuple[int, ...] = static()
    axes: tuple[int, ...] = static()
    scalar_type: DType = static(default=None, kw_only=True)

    @property
    def shape(self):
        n = prod(self.tensor_shape)
        return n, n

    @property
    def dtype(self):
        return self.scalar_type

    def norm_bound(self):
        return kernels.constant(value=1, dtype="real")

    def determinant_sign(self):
        """Each inverted pair swaps a × b axes in every remaining tensor block."""
        dims = self.tensor_shape
        size = prod(dims)
        if not size:
            return 1
        exponent = sum(
            (dims[i] * (dims[i] - 1) // 2)
            * (dims[j] * (dims[j] - 1) // 2)
            * (size // (dims[i] * dims[j]))
            for p, i in enumerate(self.axes)
            for j in self.axes[p + 1 :]
            if i > j
        )
        return -1 if exponent % 2 else 1

    def _inverse_axes(self):
        return tuple(self.axes.index(i) for i in range(len(self.axes)))

    def _transform(self, adjoint):
        if self.orientation in ("transpose", "adjoint"):
            return replace(self, orientation="plain")
        return replace(
            self,
            tensor_shape=tuple(self.tensor_shape[i] for i in self.axes),
            axes=self._inverse_axes(),
            orientation="plain",
        )

    def matvec(self, x):
        shape, axes = self.tensor_shape, self.axes
        if self.orientation in ("transpose", "adjoint"):
            shape, axes = tuple(shape[i] for i in axes), self._inverse_axes()
        x = action_input(self, x)
        tensor = kernels.reshape(x, shape=(*shape, *x.shape[1:]))
        tensor = kernels.moveaxis(tensor, source=axes, destination=tuple(range(len(axes))))
        return kernels.reshape(tensor, shape=x.shape)


@dataclass(frozen=True, repr=False, eq=False)
class Selection(Leaf):
    """`x ↦ x[indices]`, picking k of n entries, repeats allowed: a k × n matrix of
    zeros and ones with one 1 per row. Its adjoint adds each entry back to where it was
    picked from. The indices are an array, so one plan serves new indices of the same
    length."""

    serializable: ClassVar[bool] = True

    indices: Array = field(metadata={"coordinate": lambda op: op.n})
    n: int = static()
    distinct: bool = static(default=False, kw_only=True)
    interval: tuple[int, int] | None = static(default=None, kw_only=True)
    scalar_type: DType = static(default=None, kw_only=True)

    def __post_init__(self):
        if type(self.distinct) is not bool:
            raise TypeError("distinct must be a static boolean promise")
        if self.interval is not None:
            start, stop = self.interval
            if not 0 <= start <= stop <= self.n or stop - start != int(self.indices.shape[0]):
                raise ValueError("selection interval must match its index count and lie in [0, n]")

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
        if self.interval is not None:
            start, stop = self.interval
            expected = kernels.arange(indices, n=stop - start) + start
            valid = valid & kernels.all(kernels.eq(indices, expected))
        return kernels.maximum(status, check(valid, otherwise=int(Status.VIOLATED)))

    def checked_indices(self):
        """Safe indices guarded by VIOLATED when bounds or promises fail."""
        indices, _ = checked_index_data(self.indices, self.n)
        return guard(indices, self.index_status())

    def same_picks(self, other):
        """The same stored picks and static promises, independently of orientation."""
        return (
            isinstance(other, Selection)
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

    serializable: ClassVar[bool] = True

    values: Array
    rows: Array = field(metadata={"coordinate": lambda op: op.size[0]})
    cols: Array = field(metadata={"coordinate": lambda op: op.size[1]})
    size: tuple[int, int] = static()

    @property
    def shape(self):
        return self._size(self.size)

    @property
    def dtype(self):
        return canonical_dtype(self.values)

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

    serializable: ClassVar[bool] = False

    bounded = False

    inputs: tuple[Array, ...]
    function: Callable[..., Array] = static()
    size: tuple[int, int] = static()
    scalar_type: DType = static()
    adjoint: Callable[..., Array] | None = static(default=None)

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

    serializable: ClassVar[bool] = True

    size: tuple[int, int] = static()
    scalar_type: DType = static(default=None)

    @property
    def shape(self):
        return self._size(self.size)

    @property
    def dtype(self):
        return self.scalar_type

    def norm_bound(self):
        return kernels.constant(value=0, dtype="real")

    def matvec(self, x):
        return kernels.zeros(
            (self.shape[0], *x.shape[1:]), dtype=promote_dtypes(self.dtype, canonical_dtype(x))
        )


@dataclass(frozen=True, repr=False, eq=False)
class Circulant(Leaf):
    """The circulant matrix with first column `column`. The Fourier transform
    diagonalizes it."""

    serializable: ClassVar[bool] = True

    column: Array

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
        values = kernels.fft(self.column, inverse=transposed) * int(self.shape[0]) ** 0.5
        return kernels.conj(values) if self.orientation in ("adjoint", "conjugate") else values

    def matvec(self, x):
        values = self.spectrum()
        if len(x.shape) == 2:
            values = values[:, None]
        result = kernels.fft(values * kernels.fft(x), inverse=True)
        return (
            result
            if promote_dtypes(self.dtype, canonical_dtype(x)).kind == "c"
            else kernels.real(result)
        )


@dataclass(frozen=True, repr=False, eq=False)
class Toeplitz(Leaf):
    """The Toeplitz matrix of order `n` with first column `column` and first row `row`.

    With `row` given its first entry is ignored. Without `row`, the entries above the diagonal
    are the conjugates of those below and the diagonal is `column[0]`, so the matrix is
    Hermitian when that entry is real.
    The stored entries may be fewer than `n`; the rest are zero, so the bandwidth is
    part of the structure.
    """

    serializable: ClassVar[bool] = True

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

    def matvec(self, x):
        upper = kernels.conj(self.column[1:]) if self.row is None else self.row[1:]
        # The column and reversed upper diagonals meet across the zero-padded gap.
        embedding = kernels.concatenate(
            (
                kernels.pad(self.column, after=2 * self.n - self.column.shape[0] - upper.shape[0]),
                kernels.flip(upper),
            )
        )
        padded = kernels.pad(x, after=self.n)
        return Circulant(embedding, orientation=self.orientation).matvec(padded)[: self.n]


@dataclass(frozen=True, repr=False, eq=False)
class Banded(Leaf):
    """A square banded matrix: `bands[i]` holds the diagonal at `offsets[i]`, positive
    above the main diagonal, each of length n − |offset|."""

    serializable: ClassVar[bool] = True

    bands: tuple[Array, ...]
    offsets: tuple[int, ...] = static()

    def is_directly_solvable(self) -> bool:
        return self.is_scalar_triangular()

    def is_scalar_triangular(self) -> bool:
        return min(self.offsets) >= 0 or max(self.offsets) <= 0

    def inverse_diagonal_guards(self, values, *, rtol):
        if not int(self.shape[0]):
            return ()
        scale = reduce(kernels.maximum, (kernels.max(kernels.abs(b)) for b in self.bands))
        return (kernels.all(kernels.abs(values) > (rtol * int(max(values.shape))) * scale),)

    @property
    def shape(self):
        n = self.bands[0].shape[0] + abs(self.offsets[0])
        return n, n

    @property
    def dtype(self):
        return promote_dtypes(*(canonical_dtype(band) for band in self.bands))

    def diagonal_margins(self):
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


@dataclass(frozen=True, repr=False, eq=False)
class ToeplitzLevinson(Leaf):
    """A Hermitian positive definite Toeplitz matrix held as its Levinson–Durbin
    generators: the last column of the inverse, scaled to end in one, and the prediction
    error variances. It has no `matvec`; it is solved with by the Gohberg–Semencul
    formula and gives its log determinant from the variances."""

    serializable: ClassVar[bool] = True

    bounded = False
    last: Array
    variances: Array

    directly_solvable: ClassVar[bool] = True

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
    of a permutation and banded triangles expresses. It has no `matvec`; it is what the
    banded LU factorization returns, and is solved with directly."""

    serializable: ClassVar[bool] = True

    bounded = False

    factors: Array
    pivots: Array
    lower: int = static()
    upper: int = static()

    directly_solvable: ClassVar[bool] = True

    @property
    def shape(self):
        return (self.factors.shape[1],) * 2

    @property
    def dtype(self):
        return canonical_dtype(self.factors)


@dataclass(frozen=True, repr=False, eq=False)
class Fourier(Leaf):
    """The unitary discrete Fourier transform on 𝔽ⁿ. It holds no scalars."""

    serializable: ClassVar[bool] = True

    n: int = static()
    scalar_type: DType = static(default="complex", kw_only=True)

    directly_solvable: ClassVar[bool] = True

    @property
    def shape(self):
        return self.n, self.n

    @property
    def dtype(self):
        return self.scalar_type

    def norm_bound(self):
        return kernels.constant(value=1, dtype="real")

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
class Sine(Leaf):
    """The orthogonal discrete sine transform (DST-I) on ℝⁿ, which diagonalizes every
    symmetric tridiagonal Toeplitz matrix. It holds no scalars and is its own inverse."""

    serializable: ClassVar[bool] = True

    n: int = static()
    scalar_type: DType = static(default=None, kw_only=True)

    directly_solvable: ClassVar[bool] = True

    @property
    def shape(self):
        return self.n, self.n

    @property
    def dtype(self):
        return self.scalar_type

    def norm_bound(self):
        return kernels.constant(value=1, dtype="real")

    def matvec(self, x):
        return kernels.dst(action_input(self, x))

    def _transform(self, adjoint):
        return self


@dataclass(frozen=True, repr=False, eq=False)
class Cosine(Leaf):
    """The orthonormal DCT-II on a cell-centered grid."""

    serializable: ClassVar[bool] = True

    n: int = static()
    properties: frozenset[Property] = static(default=frozenset((unitary,)), kw_only=True)

    @property
    def shape(self):
        return self.n, self.n

    @property
    def dtype(self):
        return "real"

    def norm_bound(self):
        return kernels.constant(value=1, dtype="real")

    def matvec(self, x):
        x = kernels.astype(x, dtype=working_dtype(self.dtype, canonical_dtype(x)))
        inverse = self.orientation in ("adjoint", "transpose")
        n = self.n
        k = kernels.arange(n=n)
        angle = kernels.astype(k, dtype=x.real.dtype) * (pi / (2 * n))
        phase = kernels.exp(1j * angle)
        weight = kernels.where(kernels.eq(k, 0), sqrt(2), 1)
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
        if canonical_dtype(x).kind == "c":
            result = result + 1j * transform(x.imag)
        return kernels.astype(result, dtype=x.dtype)


@dataclass(frozen=True, repr=False, eq=False)
class ReflectiveTridiagonal(Leaf):
    """A real symmetric tridiagonal stencil with cell-centered reflection."""

    serializable: ClassVar[bool] = True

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

    serializable: ClassVar[bool] = True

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
        return self.action(action_input(self, x), self.m, self.transposed)

    @staticmethod
    def action(x, m, transpose=False):
        if not m:
            return x
        q, p = x[:m], x[m:]
        return kernels.concatenate((-p, q)) if transpose else kernels.concatenate((p, -q))
