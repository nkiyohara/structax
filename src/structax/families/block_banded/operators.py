"""Block-banded operators, constructors, and operator-local helpers."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import reduce
from math import prod
from operator import add, index
from typing import ClassVar

from ... import kernels as k
from ...backends import canonical_dtype, register_kinds, working_dtype
from ...errors import Unsupported
from ...fields import ShapeOnlyArray, static
from ...ir import guard
from ...operators import (
    Array,
    BlockDiagonal,
    Leaf,
    MappedDirectSum,
    NormBounds,
    Operator,
    Zero,
    block,
    dense,
    diag,
    identity,
    selection,
)
from ...operators.capabilities import (
    is_directly_solvable,
    is_structured_block_bidiagonal,
    principal_slice,
    stored_frobenius_parts,
)
from ...operators.helpers import array_input, promote_dtypes, static_size, stored_matrix_lower_bound
from ...properties import Property, assume, hermitian, validate_builder
from ...queries import Query, working_precision


def _cast(x, dtype):
    return x if canonical_dtype(x) == dtype else k.astype(x, dtype=dtype)


def _transpose(x):
    return k.moveaxis(x, source=-1, destination=-2)


def _adjoint(x):
    return k.conj(_transpose(x))


def _band_length(size, offset):
    rows, columns = size
    return max(0, min(rows - max(-offset, 0), columns - max(offset, 0)))


def _band_norm(band):
    absolute = k.abs(_cast(band, working_dtype(canonical_dtype(band))))
    if band.shape[0] == 0:
        return k.sum(absolute)
    entries = k.reshape(absolute, shape=(band.shape[0], prod(band.shape[1:])))
    scale = k.max(entries, axis=1)
    unit = entries / k.where(k.eq(scale, 0), 1, scale)[:, None]
    return k.max(scale * k.sqrt(k.sum(unit * unit, axis=1)))


def _band_action(items, rows, columns, row_width, column_width, vector, dtype):
    if rows == 0:
        return k.zeros((0, *vector.shape[1:]), dtype=dtype, like=vector)
    width = prod(vector.shape[1:])
    grid = k.reshape(_cast(vector, dtype), shape=(columns, column_width, width))

    def products():
        for offset, band in items:
            count = band.shape[0]
            if count != 0:
                first_row, first_column = max(-offset, 0), max(offset, 0)
                values = k.matmul(_cast(band, dtype), grid[first_column : first_column + count])
                yield k.pad(values, before=first_row, after=rows - first_row - count)

    value = reduce(add, products())
    return k.reshape(value, shape=(rows * row_width, *vector.shape[1:]))


@dataclass(frozen=True, repr=False, eq=False)
class BlockBanded(Leaf):
    """Block diagonals, with positive offsets above the main block diagonal."""

    _serializable: ClassVar[bool] = True

    bands: tuple[Array, ...]
    offsets: tuple[int, ...] = static()
    blocks: tuple[int, int] = static()
    adjoint_upper: bool = static(default=False)

    @property
    def oriented_block_shape(self):
        return self._size(self.bands[0].shape[1:])

    @property
    def shape(self):
        rows, columns = self._size(self.blocks)
        p, q = self.oriented_block_shape
        return rows * p, columns * q

    @property
    def dtype(self):
        return promote_dtypes(*(canonical_dtype(band) for band in self.bands))

    def _bands(self):
        transposed = self.orientation in ("transpose", "adjoint")
        conjugated = self.orientation in ("conjugate", "adjoint")
        for offset, band in zip(self.offsets, self.bands, strict=True):
            if self.adjoint_upper and offset > 0:
                band = _adjoint(band)
            if transposed:
                offset, band = -offset, _transpose(band)
            yield offset, k.conj(band) if conjugated else band

    def norm_bounds(self):
        # Every entry of the main block diagonal belongs to the original matrix.
        if self.offsets.count(0) != 1:
            return super().norm_bounds()
        main = self.bands[self.offsets.index(0)]
        lower = stored_matrix_lower_bound(main, self.shape)
        return NormBounds(lower, self.norm_bound())

    def norm_bound(self):
        return sum(_band_norm(band) for band in self.bands)

    def matvec(self, x):
        rows, columns = self._size(self.blocks)
        p, q = self.oriented_block_shape
        dtype = promote_dtypes(self.dtype, canonical_dtype(x))
        return _band_action(self._bands(), rows, columns, p, q, x, dtype)


@principal_slice.register
def _slice_block_banded(op: BlockBanded, start: int, stop: int, valid):
    p, q = map(int, op.bands[0].shape[1:])
    if p != q or start % p or stop % p:
        raise Unsupported("block-banded slices must align with square block boundaries")
    lo, hi = start // p, stop // p
    size = stop - start
    pairs = [
        (offset, guard(band[lo : hi - abs(offset)], valid))
        for offset, band in zip(op.offsets, op.bands, strict=True)
        if abs(offset) < hi - lo
    ]
    if not pairs:
        return diag(guard(k.zeros((size,), dtype=op.dtype), valid))
    offsets, bands = zip(*pairs, strict=True)
    return replace(op, bands=bands, offsets=offsets, blocks=(hi - lo, hi - lo))


@stored_frobenius_parts.register
def _block_bands(op: BlockBanded):
    return op.bands


def block_banded(
    bands: Sequence[Array],
    offsets: Sequence[int],
    *properties: Property,
    block_shape: tuple[int, int] | None = None,
) -> BlockBanded:
    """Build a block-banded map. Give `block_shape=(rows, columns)` for a rectangular grid."""
    bands = tuple(array_input(band, 3) for band in bands)
    offsets = tuple(index(offset) for offset in offsets)
    if not bands or len(bands) != len(offsets) or len(set(offsets)) != len(offsets):
        raise ValueError("block_banded needs one band per distinct offset")
    if block_shape is None:
        order = bands[0].shape[0] + abs(offsets[0])
        block_shape = (order, order)
    if len(block_shape) != 2:
        raise ValueError("block_shape must be a pair of block counts")
    blocks = tuple(static_size(size, "block count") for size in block_shape)
    widths = bands[0].shape[1:]
    empty = blocks == (0, 0) and offsets == (0,)
    if not all(widths) or not (empty or all(blocks)):
        raise ValueError("block counts and block dimensions must be positive")
    for offset, band in zip(offsets, bands, strict=True):
        if band.shape[1:] != widths or not (empty or band.shape[0]):
            raise ValueError("block bands need nonempty arrays with a common block shape")
        if band.shape[0] != _band_length(blocks, offset):
            raise ValueError("block band length does not match its offset and the block grid")
    return assume(BlockBanded(bands, offsets, blocks), *properties)


def block_tridiagonal(
    diagonal: Array, lower: Array, *properties: Property, upper: Array | None = None
) -> BlockBanded:
    """The block tridiagonal matrix with these diagonal, lower and upper blocks.

    For N blocks of order b, solves, `logdet` and the blocks of the inverse inside
    the band cost O(N b³) by block Cholesky or block LU, never the (N b)³ of the full
    matrix. `stx.methods.CyclicReduction` trades work for O(log N) depth.

    Args:
        diagonal: An array of shape ``(N, b, b)``.
        lower: An array of shape ``(N - 1, b, b)``: block ``i`` sits below
            diagonal block ``i``.
        upper: An array of shape ``(N - 1, b, b)``. Omit it to use the adjoints of
            `lower`, which makes the matrix Hermitian; the diagonal blocks must then
            be Hermitian too.
        *properties: Promises about the matrix, such as `stx.positive_definite`.

    Returns:
        The N b × N b operator. With N = 1 it is the single diagonal block.
    """
    validate_builder(properties, diagonal=diagonal, lower=lower, upper=upper)
    lower, diagonal = array_input(lower, 3), array_input(diagonal, 3)
    count = diagonal.shape[0]
    if diagonal.shape[1] != diagonal.shape[2] or lower.shape != (
        max(0, count - 1),
        *diagonal.shape[1:],
    ):
        raise ValueError(
            "block_tridiagonal needs square diagonal blocks and max(0, N - 1) lower blocks"
        )
    implicit_upper = upper is None and isinstance(lower, ShapeOnlyArray)
    if upper is None:
        # Retain the input slice itself: mapped constructors have no numerical
        # values, and their leaves must preserve the identity of those slices.
        upper = lower if implicit_upper else _adjoint(lower)
        properties = (*properties, hermitian)
    else:
        upper = array_input(upper, 3)
    if upper.shape != lower.shape:
        raise ValueError("block_tridiagonal needs matching lower and upper block shapes")
    if count <= 1:
        return block_banded((diagonal,), (0,), *properties)
    result = block_banded((lower, diagonal, upper), (-1, 0, 1), *properties)
    return replace(result, adjoint_upper=implicit_upper)


@dataclass(frozen=True, repr=False, eq=False)
class BlockBidiagonal(Leaf):
    """A block bidiagonal map.

    Operator sequences and stacks retain each block's structure. Array inputs
    retain the triangular-factor convention: only the named diagonal triangle
    is used.
    """

    _serializable: ClassVar[bool] = True

    diagonal: Array | tuple[Operator, ...] | MappedDirectSum
    off_diagonal: Array | tuple[Operator, ...] | MappedDirectSum
    lower: bool = static(default=True)

    def __post_init__(self):
        if isinstance(self.diagonal, (Sequence, MappedDirectSum, BlockDiagonal)):
            for name in ("diagonal", "off_diagonal"):
                value = getattr(self, name)
                if isinstance(value, BlockDiagonal):
                    value = value.blocks
                if isinstance(value, Sequence):
                    value = tuple(value)
                if not isinstance(value, (tuple, MappedDirectSum)):
                    raise TypeError("structured bands need operator sequences or stacks")
                object.__setattr__(self, name, value)
            count, width = self._grid()
            if count < 1 or width < 1:
                raise ValueError("structured diagonal needs at least one nonempty block")
            for band, length in ((self.diagonal, count), (self.off_diagonal, count - 1)):
                blocks = (band.bind_block(),) if isinstance(band, MappedDirectSum) else band
                size = band.num_blocks if isinstance(band, MappedDirectSum) else len(band)
                if size != length or any(
                    not isinstance(part, Operator) or part.shape != (width, width)
                    for part in blocks
                ):
                    raise ValueError("expected N square diagonal and N - 1 off-diagonal blocks")
            return
        if len(self.diagonal.shape) != 3:
            raise ValueError("expected diagonal blocks of shape (N, b, b)")
        count, rows, columns = self.diagonal.shape
        if not rows or rows != columns:
            raise ValueError("diagonal blocks must be square with positive width")
        if self.off_diagonal.shape != (max(0, count - 1), rows, columns):
            raise ValueError("expected N - 1 off-diagonal blocks of the same size")

    @property
    def structured(self):
        return isinstance(self.diagonal, (tuple, MappedDirectSum))

    def _grid(self):
        if isinstance(self.diagonal, MappedDirectSum):
            return self.diagonal.num_blocks, self.diagonal.bind_block().shape[0]
        if isinstance(self.diagonal, tuple):
            if not self.diagonal or not isinstance(self.diagonal[0], Operator):
                raise ValueError("structured diagonal needs operator blocks")
            return len(self.diagonal), self.diagonal[0].shape[0]
        return self.diagonal.shape[:2]

    def _operators(self):
        def parts(band):
            blocks = (
                tuple(
                    band.bind_block(tuple(x[i] for x in band.arrays()))
                    for i in range(band.num_blocks)
                )
                if isinstance(band, MappedDirectSum)
                else band
            )
            if self.orientation in ("transpose", "adjoint"):
                blocks = tuple(part.T for part in blocks)
            if self.orientation in ("conjugate", "adjoint"):
                blocks = tuple(part.T.H for part in blocks)
            return blocks

        lower = self.lower != (self.orientation in ("transpose", "adjoint"))
        return parts(self.diagonal), parts(self.off_diagonal), lower

    @property
    def oriented_block_shape(self):
        _, b = self._grid()
        return b, b

    @property
    def shape(self):
        n, b = self._grid()
        return (n * b, n * b)

    @property
    def dtype(self):
        if self.structured:
            bands = (self.diagonal, self.off_diagonal)
            return promote_dtypes(
                *(
                    p.dtype
                    for band in bands
                    for p in ((band.bind_block(),) if isinstance(band, MappedDirectSum) else band)
                )
            )
        return promote_dtypes(canonical_dtype(self.diagonal), canonical_dtype(self.off_diagonal))

    def _entries(self):
        diagonal = k.tril(self.diagonal) if self.lower else k.triu(self.diagonal)
        off = self.off_diagonal
        lower = self.lower
        if self.orientation in ("transpose", "adjoint"):
            diagonal, off, lower = _transpose(diagonal), _transpose(off), not lower
        if self.orientation in ("conjugate", "adjoint"):
            diagonal, off = k.conj(diagonal), k.conj(off)
        return diagonal, off, lower

    def norm_bound(self):
        if self.structured:
            diagonal, off, _ = self._operators()
            bounds = [p.norm_bound() for p in (*diagonal, *off)]
            if any(bound is None for bound in bounds):
                return None
            return reduce(k.maximum, bounds[: len(diagonal)]) + (
                reduce(k.maximum, bounds[len(diagonal) :]) if off else 0
            )
        diagonal, off, _ = self._entries()
        return _band_norm(diagonal) + _band_norm(off)

    variation_from_operands: ClassVar[bool] = True

    def action_variation(self, x, *, apply_operand, vary_operand, storage_tangent):
        if not self.structured:
            return storage_tangent.matvec(x)
        return self._apply_parts(x, vary_operand, storage_tangent)

    def _apply_parts(self, vector, action, *aligned):
        if not self.structured:
            return self.matvec(vector)
        diagonal, off, lower = self._operators()
        count, width = self._grid()
        rhs = k.reshape(vector, shape=(count, width, *vector.shape[1:]))
        bands = tuple(op._operators() for op in aligned)
        diagonals = zip(diagonal, *(band[0] for band in bands), strict=True)
        offsets = zip(off, *(band[1] for band in bands), strict=True)
        values = [action(*parts, rhs[i]) for i, parts in enumerate(diagonals)]
        for i, parts in enumerate(offsets):
            row, column = (i + 1, i) if lower else (i, i + 1)
            values[row] = values[row] + action(*parts, rhs[column])
        return k.concatenate(tuple(values))

    def matvec(self, x):
        if self.structured:
            return self._apply_parts(x, lambda part, value: part.matvec(value))
        diagonal, off, lower = self._entries()
        count, width, _ = diagonal.shape
        items = ((0, diagonal), (-1 if lower else 1, off))
        dtype = promote_dtypes(self.dtype, canonical_dtype(x))
        return _band_action(items, count, count, width, width, x, dtype)


@is_structured_block_bidiagonal.register
def _has_structured_blocks(op: BlockBidiagonal) -> bool:
    return op.structured


@is_directly_solvable.register
def _block_bidiagonal_solve(op: BlockBidiagonal) -> bool:
    return True


def block_bidiagonal(diagonal, off_diagonal, *properties: Property, lower: bool = True) -> Operator:
    """Build from operator sequences, direct sums, stacks, or 3-D arrays.

    Array diagonal blocks read only the triangle selected by `lower`, as in `triangular`.
    """
    structured = isinstance(diagonal, (BlockDiagonal, MappedDirectSum)) or (
        isinstance(diagonal, Sequence) and all(isinstance(part, Operator) for part in diagonal)
    )
    if not structured:
        diagonal, off_diagonal = array_input(diagonal, 3), array_input(off_diagonal, 3)
    return assume(BlockBidiagonal(diagonal, off_diagonal, lower=lower), *properties)


def _stack(values):
    return k.concatenate(tuple(value[None, ...] for value in values))


def _plane_action(q, values, *, adjoint):
    """Apply [q, orthogonal(q)] or its adjoint to two rows."""
    second = k.concatenate((-k.conj(q[1:]), k.conj(q[:1])))
    rotation = k.concatenate((q[:, None], second[:, None]), axis=1)
    return k.matmul(_adjoint(rotation) if adjoint else rotation, values)


def _rotate_rows(values, i, q, *, adjoint):
    pair = _stack(values[i - 1 : i + 1])
    rotated = _plane_action(q, pair, adjoint=adjoint)
    values[i - 1], values[i] = rotated[0], rotated[1]


def _rotation_rows(rows, columns, lower):
    return tuple(i for j in range(columns) for i in range(min(j + lower, rows - 1), j, -1))


@dataclass(frozen=True, repr=False, eq=False)
class BandedQ(Leaf):
    """Thin orthonormal factor stored as adjacent two-row rotations."""

    _serializable: ClassVar[bool] = True

    rotations: Array
    size: tuple[int, int] = static()
    lower: int = static()

    @property
    def shape(self):
        return self._size(self.size)

    @property
    def dtype(self):
        return canonical_dtype(self.rotations)

    def norm_bound(self):
        return 1

    def matvec(self, x):
        rows, columns = self.size
        adjoint = self.orientation in ("transpose", "adjoint")
        conjugated = self.orientation in ("transpose", "conjugate")
        dtype = promote_dtypes(self.dtype, canonical_dtype(x))
        x = _cast(k.conj(x) if conjugated else x, dtype)
        work = x if adjoint or rows == columns else k.pad(x, after=rows - columns)
        values = [work[i] for i in range(rows)]
        steps = _rotation_rows(rows, columns, self.lower)
        indices = range(len(steps)) if adjoint else reversed(range(len(steps)))
        for j in indices:
            i = steps[j]
            _rotate_rows(values, i, _cast(self.rotations[j], dtype), adjoint=adjoint)
        result = _stack(values[:columns] if adjoint else values)
        return k.conj(result) if conjugated else result


def periodic_block_tridiagonal(
    diagonal,
    lower,
    upper,
    corner_lower,
    corner_upper,
    *properties: Property,
    core_properties: Sequence[Property] = (),
) -> Operator:
    """Add periodic corner blocks through a low-rank update on the endpoints.

    See L. G. Molinari, Linear Algebra Appl. 429 (2008), for block tridiagonal
    matrices with corners. The `core_properties` apply before adding the corners.
    """
    core = block_tridiagonal(diagonal, lower, *core_properties, upper=upper)
    count, width = core.blocks[0], core.bands[0].shape[1]
    corner_lower, corner_upper = array_input(corner_lower, 2), array_input(corner_upper, 2)
    if corner_lower.shape != (width, width) or corner_upper.shape != (width, width):
        raise ValueError("periodic corner blocks must match the diagonal block shape")
    if any(isinstance(x, ShapeOnlyArray) for x in (*core.bands, corner_lower, corner_upper)):
        # Express the endpoint injections as operators, retaining each factory
        # input slice unchanged even when the corners overlap existing bands.
        unit = identity(width, dtype=core.dtype)
        padding = Zero(((count - 1) * width, width), core.dtype)
        first, last = block(((unit,), (padding,))), block(((padding,), (unit,)))
        return assume(
            core + last @ dense(corner_lower) @ first.H + first @ dense(corner_upper) @ last.H,
            *properties,
        )
    if count == 1:
        (diagonal,) = core.bands
        return block_banded(
            (k.add(k.add(diagonal, corner_lower), corner_upper),), (0,), *properties
        )
    if count == 2:
        lower, diagonal, upper = core.bands
        return block_tridiagonal(
            diagonal, k.add(lower, corner_lower), *properties, upper=k.add(upper, corner_upper)
        )
    first = k.arange(core.bands[0], n=width)
    endpoints = selection(k.concatenate((first, first + (count - 1) * width)), core.shape[0]).H
    corners = block_banded((corner_lower[None], corner_upper[None]), (-1, 1))
    return assume(core + endpoints @ corners @ endpoints.H, *properties)


def _as_operator(a):
    return a if isinstance(a, Operator) else dense(a)


def bordered_block_banded(
    core: Operator,
    boundary_rows,
    *properties: Property,
    boundary_columns=None,
    boundary_block=None,
) -> Operator:
    """Append a border to a square core, defaulting upper columns to the lower adjoint.

    When `boundary_block` is omitted, split it from the last columns of `boundary_rows`.
    """
    validate_builder(
        properties,
        core=core,
        boundary_rows=boundary_rows,
        boundary_columns=boundary_columns,
        boundary_block=boundary_block,
    )
    n, columns = core.shape
    if n != columns:
        raise ValueError("the bordered core must be square")
    lower = _as_operator(boundary_rows)
    if boundary_block is None:
        if lower.shape[1] != n + lower.shape[0]:
            raise ValueError("pass the square boundary block or include it in boundary_rows")
        lower, boundary_block = lower[:, :n], lower[:, n:]
    upper = lower.H if boundary_columns is None else _as_operator(boundary_columns)
    return assume(block(((core, upper), (lower, _as_operator(boundary_block)))), *properties)


@dataclass(frozen=True, repr=False, kw_only=True)
class InverseBlocks(Query):
    """Inverse blocks on one block diagonal inside the original band envelope."""

    offset: int = static(default=0)

    def output_spec(self, properties):
        a = self.operator
        if not isinstance(a, BlockBanded):
            raise Unsupported("selected inverse blocks require the original block grid")
        width = a.bands[0].shape[1]
        return (a.blocks[0] - abs(self.offset), width, width), working_precision(a)


def inverse_blocks(a: BlockBanded, offset: int = 0) -> InverseBlocks:
    """Request selected inverse blocks without forming the complete inverse."""
    offset = index(offset)
    if a.blocks[0] != a.blocks[1] or a.bands[0].shape[1] != a.bands[0].shape[2] or not a.blocks[0]:
        raise ValueError("selected inverse blocks require a nonempty square block grid")
    if abs(offset) > max(map(abs, a.offsets)) or abs(offset) >= a.blocks[0]:
        raise ValueError("selected inverse offset is outside the band envelope")
    return InverseBlocks(operator=a, offset=offset)


register_kinds()
