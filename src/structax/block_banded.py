"""Block-banded operators and direct factorizations."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import reduce
from math import prod
from operator import add, index
from typing import Any, ClassVar

from . import kernels as k
from .backends import backend_of, canonical_dtype, register_kinds, working_dtype
from .checks import backward_error, resolved, tolerance
from .errors import Unsupported
from .fields import array_leaves, static
from .ir import ask, check, guard, verify
from .methods import Method
from .operators import (
    Array,
    Banded,
    BlockDiagonal,
    Dense,
    Diagonal,
    Identity,
    Inverse,
    Leaf,
    Operator,
    Product,
    Stack,
    Sum,
    banded,
    block,
    dense,
    diag,
    identity,
    inv,
    select,
)
from .operators.builders import _permutation_from_bijection
from .operators.helpers import _array, _promote, _static_size
from .properties import Property, assume, hermitian, isometry, positive_definite, unitary
from .queries import (
    Apply,
    Diag,
    LeastSquares,
    LogDet,
    Query,
    SLogDet,
    Trace,
    apply,
    diagonal,
    logdet,
    slogdet,
    solve,
    trace,
    working_precision,
)
from .rules import shapes
from .rules.closure import _determinant_of_part, as_original
from .rules.core import factorization, properties_of, reduction, rewrite
from .rules.structured import banded_lu
from .semiseparable import (
    _register_scans,
    _scan_memory,
    _scan_regions,
    _scan_results,
    _scan_work,
    _semiseparable_factor_scan,
    _semiseparable_scan,
)

_BANDED = "Golub & Van Loan, Matrix Computations, 4th ed., §4.3"
_CYCLIC = "B. L. Buzbee, G. H. Golub and C. W. Nielson, SIAM J. Numer. Anal. 7 (1970)"
_SELECTED = "A. M. Erisman and W. F. Tinney, Commun. ACM 18 (1975)"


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

    serializable: ClassVar[bool] = True

    bands: tuple[Array, ...]
    offsets: tuple[int, ...] = static()
    blocks: tuple[int, int] = static()

    def __post_init__(self):
        _register_scans(self.bands[0])

    @property
    def shape(self):
        return self._size(
            tuple(n * width for n, width in zip(self.blocks, self.bands[0].shape[1:], strict=True))
        )

    @property
    def dtype(self):
        return _promote(*(canonical_dtype(band) for band in self.bands))

    def conj(self):
        """Conjugate the band entries, keeping the block grid."""
        return self.T.H

    def _bands(self):
        transposed = self.orientation in ("transpose", "adjoint")
        conjugated = self.orientation in ("conjugate", "adjoint")
        for offset, band in zip(self.offsets, self.bands, strict=True):
            if transposed:
                offset, band = -offset, _transpose(band)
            yield offset, k.conj(band) if conjugated else band

    def norm_bound(self):
        return sum(_band_norm(band) for band in self.bands)

    def matvec(self, x):
        rows, columns = self._size(self.blocks)
        p, q = self._size(self.bands[0].shape[1:])
        dtype = _promote(self.dtype, canonical_dtype(x))
        return _band_action(self._bands(), rows, columns, p, q, x, dtype)


def block_banded(
    bands: Sequence[Array],
    offsets: Sequence[int],
    *properties: Property,
    block_shape: tuple[int, int] | None = None,
) -> BlockBanded:
    """Build a block-banded map. Give `block_shape=(rows, columns)` for a rectangular grid."""
    bands = tuple(_array(band, 3) for band in bands)
    offsets = tuple(index(offset) for offset in offsets)
    if not bands or len(bands) != len(offsets) or len(set(offsets)) != len(offsets):
        raise ValueError("block_banded needs one band per distinct offset")
    if block_shape is None:
        order = bands[0].shape[0] + abs(offsets[0])
        block_shape = (order, order)
    if len(block_shape) != 2:
        raise ValueError("block_shape must be a pair of block counts")
    blocks = tuple(_static_size(size, "block count") for size in block_shape)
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


def block_tridiagonal(lower, diag, upper=None, *properties: Property) -> BlockBanded:
    """Build a block tridiagonal map. Omit upper to use the adjoints of lower.

    With upper omitted, the diagonal blocks must be Hermitian. Empty maps use
    zero blocks in each band.
    """
    lower, diag = _array(lower, 3), _array(diag, 3)
    count = diag.shape[0]
    if diag.shape[1] != diag.shape[2] or lower.shape != (max(0, count - 1), *diag.shape[1:]):
        raise ValueError(
            "block_tridiagonal needs square diagonal blocks and max(0, N - 1) lower blocks"
        )
    if upper is None:
        upper = _adjoint(lower)
        properties = (*properties, hermitian)
    else:
        upper = _array(upper, 3)
    if upper.shape != lower.shape:
        raise ValueError("block_tridiagonal needs matching lower and upper block shapes")
    if count <= 1:
        return block_banded((diag,), (0,), *properties)
    return block_banded((lower, diag, upper), (-1, 0, 1), *properties)


@dataclass(frozen=True, repr=False, eq=False)
class BlockBidiagonal(Leaf):
    """A block bidiagonal map.

    Operator sequences and stacks retain each block's structure. Array inputs
    retain the triangular-factor convention: only the named diagonal triangle
    is used.
    """

    serializable: ClassVar[bool] = True

    diagonal: Array | tuple[Operator, ...] | Stack
    off_diagonal: Array | tuple[Operator, ...] | Stack
    lower: bool = static(default=True)

    def __post_init__(self):
        if isinstance(self.diagonal, (Sequence, Stack, BlockDiagonal)):
            for name in ("diagonal", "off_diagonal"):
                value = getattr(self, name)
                if isinstance(value, BlockDiagonal):
                    value = value.blocks
                if isinstance(value, Sequence):
                    value = tuple(value)
                if not isinstance(value, (tuple, Stack)):
                    raise TypeError("structured bands need operator sequences or stacks")
                object.__setattr__(self, name, value)
            count, width = self._grid()
            if count < 1 or width < 1:
                raise ValueError("structured diagonal needs at least one nonempty block")
            for band, length in ((self.diagonal, count), (self.off_diagonal, count - 1)):
                blocks = (band.block(),) if isinstance(band, Stack) else band
                size = band.count if isinstance(band, Stack) else len(band)
                if size != length or any(
                    not isinstance(part, Operator) or part.shape != (width, width)
                    for part in blocks
                ):
                    raise ValueError("expected N square diagonal and N - 1 off-diagonal blocks")
            leaves = array_leaves(self)
            _register_structured_scan(leaves[0] if leaves else None)
            return
        if len(self.diagonal.shape) != 3:
            raise ValueError("expected diagonal blocks of shape (N, b, b)")
        count, rows, columns = self.diagonal.shape
        if not rows or rows != columns:
            raise ValueError("diagonal blocks must be square with positive width")
        if self.off_diagonal.shape != (max(0, count - 1), rows, columns):
            raise ValueError("expected N - 1 off-diagonal blocks of the same size")
        _register_scans(self.diagonal)

    @property
    def structured(self):
        return isinstance(self.diagonal, (tuple, Stack))

    def _grid(self):
        if isinstance(self.diagonal, Stack):
            return self.diagonal.count, self.diagonal.block().shape[0]
        if isinstance(self.diagonal, tuple):
            if not self.diagonal or not isinstance(self.diagonal[0], Operator):
                raise ValueError("structured diagonal needs operator blocks")
            return len(self.diagonal), self.diagonal[0].shape[0]
        return self.diagonal.shape[:2]

    def _operators(self):
        def parts(band):
            blocks = (
                tuple(band.block(tuple(x[i] for x in band.arrays())) for i in range(band.count))
                if isinstance(band, Stack)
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
    def shape(self):
        n, b = self._grid()
        return (n * b, n * b)

    @property
    def dtype(self):
        if self.structured:
            bands = (self.diagonal, self.off_diagonal)
            return _promote(
                *(
                    p.dtype
                    for band in bands
                    for p in ((band.block(),) if isinstance(band, Stack) else band)
                )
            )
        return _promote(canonical_dtype(self.diagonal), canonical_dtype(self.off_diagonal))

    def conj(self):
        """Conjugate the stored triangular factor."""
        return self.T.H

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

    def apply_parts(self, vector, action, *aligned):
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
            return self.apply_parts(x, lambda part, value: part.matvec(value))
        diagonal, off, lower = self._entries()
        count, width, _ = diagonal.shape
        items = ((0, diagonal), (-1 if lower else 1, off))
        dtype = _promote(self.dtype, canonical_dtype(x))
        return _band_action(items, count, count, width, width, x, dtype)


@reduction(
    Apply,
    batchable=True,
    where=lambda a: a.structured,
    proof="Structax.BlockBanded.bidiagonal_apply",
)
def apply_structured_block_bidiagonal(a: BlockBidiagonal, vector: Array) -> Array:
    """Apply each diagonal and adjacent block through its own planned action."""
    return a.apply_parts(vector, lambda part, value: ask(apply(part, value), columns=True))


def block_bidiagonal(diagonal, off_diagonal, *properties: Property, lower: bool = True) -> Operator:
    """Build from operator sequences, direct sums, stacks, or 3-D arrays.

    Array diagonal blocks read only the triangle selected by `lower`, as in `triangular`.
    """
    structured = isinstance(diagonal, (BlockDiagonal, Stack)) or (
        isinstance(diagonal, Sequence) and all(isinstance(part, Operator) for part in diagonal)
    )
    if not structured:
        diagonal, off_diagonal = _array(diagonal, 3), _array(off_diagonal, 3)
    return assume(BlockBidiagonal(diagonal, off_diagonal, lower=lower), *properties)


@rewrite(
    where=lambda a: a.shape == (0, 0),
    proof="Structax.Semiseparable.empty_eq_identity",
)
def empty_block_banded(a: BlockBanded | BlockBidiagonal):
    """The empty square map is the identity."""
    yield identity(0, a.dtype)


def _is_tridiagonal(a):
    return (
        0 < a.blocks[0] == a.blocks[1]
        and a.bands[0].shape[1] == a.bands[0].shape[2]
        and all(abs(offset) <= 1 for offset in a.offsets)
    )


def _tridiagonal(a, dtype):
    bands = dict(a._bands())
    count, width = a.blocks[0], a.bands[0].shape[1]
    return tuple(
        _cast(bands[offset], dtype)
        if offset in bands
        else k.zeros((count - abs(offset), width, width), dtype=dtype, like=a.bands[0])
        for offset in (-1, 0, 1)
    )


def _stack(values):
    return k.concatenate(tuple(value[None, ...] for value in values))


def _block_diagonal(blocks):
    count, width, _ = blocks.shape
    indices = k.mul(k.arange(blocks, n=width), int(width) + 1)
    entries = k.reshape(blocks, shape=(count, width * width))
    return _transpose(k.gather(_transpose(entries), indices))


def _adjoints_agree(blocks, opposite):
    adjoint = _adjoint(opposite)
    scale = k.maximum(k.abs(blocks), k.abs(adjoint))
    close = k.abs(blocks - adjoint) <= tolerance(blocks.shape[-1], scale.dtype) * scale
    return k.all(k.isfinite(scale) & close)


@factorization(
    (shapes.root, shapes.solvable),
    when=positive_definite,
    where=_is_tridiagonal,
    verifies=(positive_definite,),
    proof="Structax.BlockBanded.cholesky",
    reference=_BANDED,
)
def block_tridiagonal_cholesky(a: BlockBanded) -> Operator:
    """Eliminate one block at a time to factor A = L Lᴴ, with bidiagonal L."""
    lower, diagonal, upper = _tridiagonal(a, working_precision(a))
    state = k.zeros(diagonal.shape[1:], dtype=diagonal.dtype, like=diagonal)

    def step(correction, block, below):
        factor = k.cholesky(block - correction)
        off = _adjoint(k.solve_triangular(factor, _adjoint(below), lower=True))
        return k.matmul(off, _adjoint(off)), factor, off

    _, factors, off = _semiseparable_factor_scan(step, state, diagonal, k.pad(lower, after=1))
    is_hermitian = _adjoints_agree(diagonal, diagonal) & _adjoints_agree(upper, lower)
    status = verify(positive_definite, a, is_hermitian & k.all(k.isfinite(factors)))
    root = BlockBidiagonal(guard(factors, status), guard(off[:-1], status))
    return root @ root.H


def _needs_lu(a):
    return _is_tridiagonal(a) and positive_definite not in properties_of(a)


@factorization(
    shapes.solvable,
    where=_needs_lu,
    proof="Structax.BlockBanded.lu",
    reference=_BANDED,
)
def block_tridiagonal_lu(a: BlockBanded) -> Operator:
    """Eliminate block rows with partial pivoting inside each diagonal block."""
    lower, diagonal, upper = _tridiagonal(a, working_precision(a))
    count, width, _ = diagonal.shape
    state = k.zeros((2 * width, width), dtype=diagonal.dtype, like=diagonal)
    identity = k.eye(n=width, dtype=diagonal.dtype)

    def step(state, block, below, above):
        multiplier, correction = state[:width], state[width:]
        schur = block - correction
        factors, pivots = k.lu(schur)
        order = k.pivots_to_permutation(pivots)
        left_off = k.gather(multiplier, order)
        right_off = k.solve_triangular(factors, k.gather(above, order), lower=True, unit=True)
        multiplier = _transpose(
            k.solve_triangular(factors, _transpose(below), lower=False, orientation="transpose")
        )
        state = k.concatenate((multiplier, k.matmul(multiplier, right_off)))
        valid = resolved(k.diagonal(factors), k.max(k.abs(schur)))
        return (
            state,
            k.tril(factors, k=-1) + identity,
            k.triu(factors),
            left_off,
            right_off,
            order,
            valid,
        )

    _, left_diagonal, right_diagonal, left_off, right_off, orders, valid = (
        _semiseparable_factor_scan(
            step, state, diagonal, k.pad(lower, after=1), k.pad(upper, after=1)
        )
    )
    status = check(k.all(valid))
    left = BlockBidiagonal(guard(left_diagonal, status), guard(left_off[1:], status))
    right = BlockBidiagonal(
        guard(right_diagonal, status), guard(right_off[:-1], status), lower=False
    )
    orders = orders + k.arange(orders, n=count)[:, None] * int(width)
    return _permutation_from_bijection(k.reshape(orders, shape=(count * width,))).H @ left @ right


@reduction(
    Apply,
    where=lambda a: isinstance(a.operand, BlockBidiagonal) and not a.operand.structured,
    proof="Structax.BlockBanded.bidiagonal_solve",
    reference=_BANDED,
)
def solve_block_bidiagonal(a: Inverse, vector: Array) -> Array:
    """Solve a block bidiagonal system by forward or backward substitution."""
    diagonal, off, lower = a.operand._entries()
    count, width, _ = diagonal.shape
    dtype = working_precision(a.operand, vector)
    vector = _cast(vector, dtype)
    if count == 0:
        return vector
    columns = prod(vector.shape[1:])
    rhs = k.reshape(vector, shape=(count, width, columns))
    diagonal, off = _cast(diagonal, dtype), _cast(off, dtype)
    state = k.zeros((width, columns), dtype=rhs.dtype, like=rhs)

    def step(previous, block, incoming, load):
        value = k.solve_triangular(block, load - k.matmul(incoming, previous), lower=lower)
        return value, value

    if not lower:
        diagonal, off, rhs = k.flip(diagonal), k.flip(off), k.flip(rhs)
    _, result = _semiseparable_scan(step, state, diagonal, k.pad(off, before=1), rhs)
    if not lower:
        result = k.flip(result)
    pivots = _block_diagonal(diagonal)
    valid = k.all(k.isfinite(pivots) & (k.abs(pivots) > 0))
    return guard(k.reshape(result, shape=vector.shape), check(valid))


def _dplr_parts(part):
    """Recognize diagonal plus stored thin products, without inspecting values."""
    terms = zip(part.weights, part.terms, strict=True) if isinstance(part, Sum) else ((1, part),)
    diagonal, updates = [], []
    for weight, term in terms:
        if isinstance(term, (Identity, Diagonal)):
            diagonal.append((weight, term))
        elif (
            isinstance(term, Product)
            and len(term.factors) == 2
            and all(isinstance(factor, Dense) for factor in term.factors)
            and term.factors[0].shape[1] < part.shape[0]
        ):
            updates.append((weight, *term.factors))
        else:
            return None
    return diagonal, updates


def _parallel_work(step, state, *arrays):
    # Exact composition retains the sum of the ranks; it never compresses or
    # forms a block. Budget all levels and the sequential fallback.
    n, b, r = map(int, arrays[2].shape)
    columns = state.shape[1]
    work = _scan_work(step, state, *arrays)
    while n > 1:
        pairs = n // 2
        work += pairs * (4 * b * r * r + 12 * b * r + 8 * b * (r + 1) * columns)
        n, r = pairs, 2 * r
    return work + 64 * prod(arrays[-1].shape) + 16 * prod(arrays[2].shape)


def _parallel_memory(step, state, *arrays):
    n, b, r = map(int, arrays[2].shape)
    memory = _scan_memory(step, state, *arrays)
    while n > 1:
        memory += 16 * n * b * (r + state.shape[1] + 1) + 4 * n * r * r
        n, r = n // 2, 2 * r
    return memory


@k.kernel(
    result=_scan_results,
    flops=_parallel_work,
    depth=lambda step, state, *xs: (
        k.Poly.log2(max(1, xs[0].shape[0]), ceiling=True) * sum(ins.work.depth for ins in step.body)
    ),
    memory=_parallel_memory,
    regions=_scan_regions,
)
def _structured_bidiagonal_scan(step, state, *arrays):
    """Exact DPLR affine reduction, retaining every generated rank."""


def _register_structured_scan(like=None):
    _register_scans(like)
    backend = backend_of() if like is None else backend_of(like)
    name = _structured_bidiagonal_scan.__name__
    if name in backend.kernels:
        return
    sequential = backend.kernels[_semiseparable_scan.__name__]
    if backend.name == "jax":
        from functools import partial

        from .backends.jax_parallel import structured_bidiagonal_scan

        backend.kernels[name] = partial(structured_bidiagonal_scan, sequential)
    else:
        backend.kernels[name] = sequential


def _diagonal_entries(part, dtype, like):
    if isinstance(part, Identity):
        return k.ones((part.n,), dtype=dtype, like=like)
    values = _cast(part.values, dtype)
    return k.conj(values) if part.orientation in ("adjoint", "conjugate") else values


def _solve_dplr(diagonal, off, rhs, lower):
    """Pack only diagonal vectors and thin update factors for a scan."""
    dtype = canonical_dtype(rhs)
    width = int(rhs.shape[1])
    parts = [_dplr_parts(part) for part in off]
    rank = max((sum(left.shape[1] for _, left, _ in updates) for _, updates in parts), default=0)
    coefficients, lefts, rights = [], [], []
    for diagonal_terms, updates in parts:
        coefficient = k.zeros((width,), dtype=dtype, like=rhs)
        for weight, part in diagonal_terms:
            coefficient = coefficient + weight * _diagonal_entries(part, dtype, rhs)
        left = (
            k.concatenate(
                tuple(weight * _cast(u.oriented(u.matrix), dtype) for weight, u, _ in updates),
                axis=1,
            )
            if updates
            else k.zeros((width, 0), dtype=dtype, like=rhs)
        )
        right = (
            k.concatenate(tuple(_cast(v.oriented(v.matrix), dtype) for _, _, v in updates))
            if updates
            else k.zeros((0, width), dtype=dtype, like=rhs)
        )
        missing = rank - int(left.shape[1])
        coefficients.append(coefficient)
        lefts.append(
            k.concatenate((left, k.zeros((width, missing), dtype=dtype, like=rhs)), axis=1)
        )
        rights.append(k.pad(right, after=missing))
    d = _stack([_diagonal_entries(part, dtype, rhs) for part in diagonal])
    a = _stack(coefficients) if off else k.zeros((0, width), dtype=dtype, like=rhs)
    u = _stack(lefts) if off else k.zeros((0, width, rank), dtype=dtype, like=rhs)
    v = _stack(rights) if off else k.zeros((0, rank, width), dtype=dtype, like=rhs)
    if not lower:
        d, a, u, v, rhs = (k.flip(x) for x in (d, a, u, v, rhs))
    state = k.zeros(rhs.shape[1:], dtype=dtype, like=rhs)

    def step(previous, pivot, coefficient, left, right, load):
        incoming = coefficient[:, None] * previous + k.matmul(left, k.matmul(right, previous))
        value = (load - incoming) / pivot[:, None]
        return value, value

    _, result = _structured_bidiagonal_scan(
        step, state, d, k.pad(a, before=1), k.pad(u, before=1), k.pad(v, before=1), rhs
    )
    status = check(k.all(k.isfinite(d) & (k.abs(d) > 0)))
    return guard(k.flip(result) if not lower else result, status)


def _dplr_bidiagonal(a):
    if (
        not isinstance(a.operand, BlockBidiagonal)
        or not a.operand.structured
        or not array_leaves(a.operand)
    ):
        return False
    diagonal, off = (
        (band.block(),) if isinstance(band, Stack) else band
        for band in (a.operand.diagonal, a.operand.off_diagonal)
    )
    return all(
        isinstance(part, (Identity, Diagonal)) and not part.properties for part in diagonal
    ) and all(_dplr_parts(part) is not None for part in off)


@reduction(
    Apply,
    where=_dplr_bidiagonal,
    proof="Structax.BlockBanded.structured_cyclic_reduction",
    reference=_CYCLIC,
)
def solve_dplr_block_bidiagonal(a: Inverse, vector: Array) -> Array:
    """Solve diagonal pivots with diagonal plus low-rank off-diagonal blocks."""
    diagonal, off, lower = a.operand._operators()
    count, width = a.operand._grid()
    vector = _cast(vector, working_precision(a.operand, vector))
    rhs = k.reshape(vector, shape=(count, width, prod(vector.shape[1:])))
    return k.reshape(_solve_dplr(diagonal, off, rhs, lower), shape=vector.shape)


@reduction(
    Apply,
    where=lambda a: (
        isinstance(a.operand, BlockBidiagonal) and a.operand.structured and not _dplr_bidiagonal(a)
    ),
    proof="Structax.BlockBanded.bidiagonal_solve",
    reference=_BANDED,
)
def solve_structured_block_bidiagonal(a: Inverse, vector: Array) -> Array:
    """Substitute using each block's own solve and action."""
    diagonal, off, lower = a.operand._operators()
    count, width = a.operand._grid()
    vector = _cast(vector, working_precision(a.operand, vector))
    rhs = k.reshape(vector, shape=(count, width, prod(vector.shape[1:])))
    order = range(count) if lower else reversed(range(count))
    values = [None] * count
    previous = None
    for i in order:
        load = rhs[i]
        if previous is not None:
            load = load - ask(apply(off[i - 1 if lower else i], previous))
        previous = ask(solve(diagonal[i], load))
        values[i] = previous
    return k.reshape(k.concatenate(tuple(values)), shape=vector.shape)


@reduction(
    SLogDet,
    where=lambda a: a.structured,
    proof="Structax.BlockBanded.structured_bidiagonal_det",
)
def slogdet_structured_block_bidiagonal(a: BlockBidiagonal) -> tuple[Array, Array]:
    """The determinant is the product of the diagonal-block determinants."""
    diagonal, _, _ = a._operators()
    values = [_determinant_of_part(part, a) for part in diagonal]
    return reduce(lambda x, y: x * y, (p for p, _ in values)), sum(v for _, v in values)


@reduction(
    LogDet,
    when=positive_definite,
    where=lambda a: a.structured,
    proof="Structax.BlockBanded.structured_bidiagonal_det",
)
def logdet_structured_block_bidiagonal(a: BlockBidiagonal) -> Array:
    """Positive definite block triangles have positive definite diagonal blocks."""
    diagonal, _, _ = a._operators()
    dtype = logdet(a).result(properties_of(a))[1]
    return sum(
        as_original(ask(logdet(assume(part, positive_definite))), dtype) for part in diagonal
    )


@reduction(SLogDet, where=lambda a: not a.structured, proof="Structax.BlockBanded.bidiagonal_det")
def slogdet_block_bidiagonal(a: BlockBidiagonal) -> tuple[Array, Array]:
    """The determinant is the product of the scalar triangular pivots."""
    values = _block_diagonal(a._entries()[0])
    return ask(slogdet(diag(k.reshape(values, shape=(a.shape[0],)))))


def _matching_bidiagonal_triangles(a):
    if len(a.factors) != 2 or not isinstance(a.factors[0], Inverse):
        return False
    left, right = a.factors[0].operand, a.factors[1]
    return (
        isinstance(left, BlockBidiagonal)
        and isinstance(right, BlockBidiagonal)
        and left.structured
        and right.structured
        and left._grid() == right._grid()
        and (left.lower != (left.orientation in ("transpose", "adjoint")))
        == (right.lower != (right.orientation in ("transpose", "adjoint")))
    )


@reduction(
    Trace,
    where=_matching_bidiagonal_triangles,
    proof="Structax.BlockBanded.triangular_inverse_trace",
)
def trace_bidiagonal_inverse_product(a: Product) -> Array:
    """The trace of A⁻¹ B uses only their matching triangular diagonal blocks."""
    left = a.factors[0].operand._operators()[0]
    right = a.factors[1]._operators()[0]
    return sum(ask(trace(inv(x) @ y)) for x, y in zip(left, right, strict=True))


def _is_block_tridiagonal_inverse(a):
    return (
        isinstance(a, Inverse) and isinstance(a.operand, BlockBanded) and _is_tridiagonal(a.operand)
    )


def _inverse_factor_request(a):
    return (shapes.Request(a.operand, shapes.solvable),)


def _selected_diagonal(form):
    if (root_parts := shapes.root.parts(form)) is not None:
        (left,) = root_parts
        right, order = left.H, None
    else:
        pivot, left, right = form.factors
        order = pivot.H.indices
    left_diagonal, left_off, _ = left._entries()
    right_diagonal, right_off, _ = right._entries()
    count, width, _ = left_diagonal.shape
    identity = k.eye(n=width, dtype=left_diagonal.dtype)
    state = k.zeros((width, width), dtype=left_diagonal.dtype, like=left_diagonal)
    orders = ()
    if order is not None:
        order = k.reshape(k.inverse_permutation(order), shape=(count, width))
        orders = (order - k.arange(order, n=count)[:, None] * int(width),)

    def step(next_block, left_pivot, right_pivot, below, above, *orders):
        middle = identity + k.matmul(above, k.matmul(next_block, below))
        left_solved = k.solve_triangular(
            left_pivot, _transpose(middle), lower=True, orientation="transpose"
        )
        inverse = k.solve_triangular(right_pivot, _transpose(left_solved), lower=False)
        selected = _transpose(k.gather(_transpose(inverse), orders[0])) if orders else inverse
        return inverse, k.diagonal(selected)

    arrays = (left_diagonal, right_diagonal, k.pad(left_off, after=1), k.pad(right_off, after=1))
    _, blocks = _semiseparable_scan(step, state, *(k.flip(x) for x in (*arrays, *orders)))
    return k.reshape(k.flip(blocks), shape=(count * width,))


@reduction(
    Diag,
    where=lambda a: _is_block_tridiagonal_inverse(a),
    forms=_inverse_factor_request,
    proof="Structax.BlockBanded.selected_inverse",
    reference=_SELECTED,
)
def diagonal_inv_block_tridiagonal(a: Inverse, forms: Any, offset: int) -> Array:
    """Recover the main inverse diagonal from successive trailing inverse blocks."""
    if offset:
        raise Unsupported("the block selected inverse gives only the main diagonal")
    form = forms[0]
    if not isinstance(form, Product) or not all(
        isinstance(part, BlockBidiagonal) for part in form.factors[-2:]
    ):
        raise Unsupported("the block selected inverse needs block bidiagonal factors")
    return as_original(_selected_diagonal(form), Diag(operator=a).result(properties_of(a))[1])


@dataclass(frozen=True)
class CyclicReduction(Method):
    """Solve a block tridiagonal system in logarithmically many stages."""

    rtol: float | None = static(default=None)
    atol: float = static(default=0.0)

    def __post_init__(self):
        if self.rtol is not None:
            self._real("rtol")
        self._real("atol")


def _batch_rows(array, indices):
    count, rows, columns = array.shape
    positions = k.arange(array, n=count) * int(rows) + indices
    return k.gather(k.reshape(array, shape=(count * rows, columns)), positions)


def _batch_solve(diagonal, rhs):
    """Solve independent pivoted block systems with batched row operations."""
    slab = k.concatenate((diagonal, rhs), axis=2)
    width = int(diagonal.shape[1])
    rows = k.arange(diagonal, n=width)[None, :]
    good = []
    for column in range(width):
        entries = k.abs(slab[:, :, column])
        candidates = rows >= column
        maximum = k.max(k.where(candidates, entries, 0), axis=1)
        # Ties select the first eligible row.
        priority = k.where(candidates & k.eq(entries, maximum[:, None]), width - rows, 0)
        choice = width - k.max(priority, axis=1)
        choice = k.where(choice < width, choice, column)
        pivot = _batch_rows(slab, choice)
        slab = k.where(k.eq(rows, choice[:, None])[:, :, None], slab[:, column : column + 1], slab)
        divisor = pivot[:, column]
        valid = k.isfinite(divisor) & (k.abs(divisor) > 0)
        good.append(k.all(valid))
        pivot = pivot / k.where(valid, divisor, 1)[:, None]
        selected = k.eq(rows, column)[:, :, None]
        slab = k.where(
            selected, pivot[:, None], slab - slab[:, :, column : column + 1] * pivot[:, None]
        )
    return slab[:, :, width:], k.all(_stack(good))


def _cyclic_reduction(lower, diagonal, upper, rhs):
    lower, upper = k.pad(lower, before=1), k.pad(upper, after=1)
    width = int(diagonal.shape[1])
    stages, valid = [], []
    while diagonal.shape[0] > 1:
        solved, good = _batch_solve(
            diagonal[1::2], k.concatenate((lower[1::2], upper[1::2], rhs[1::2]), axis=2)
        )
        to_left, to_right, load = k.split(solved, sizes=(width, width, rhs.shape[2]), axis=2)
        stages.append((to_left, to_right, load))
        valid.append(good)

        n_even, n_odd = diagonal[::2].shape[0], solved.shape[0]
        prior = k.pad(solved, before=1)[:n_even]
        following = k.pad(solved, after=n_even - n_odd)
        from_left = k.matmul(lower[::2], prior)
        from_right = k.matmul(upper[::2], following)
        lower = -from_left[:, :, :width]
        upper = -from_right[:, :, width : 2 * width]
        diagonal = diagonal[::2] - from_left[:, :, width : 2 * width] - from_right[:, :, :width]
        rhs = rhs[::2] - from_left[:, :, 2 * width :] - from_right[:, :, 2 * width :]

    value, good = _batch_solve(diagonal, rhs)
    valid.append(good)
    for to_left, to_right, load in reversed(stages):
        n_odd = load.shape[0]
        left = value[:n_odd]
        right = k.pad(value, after=1)[1 : n_odd + 1]
        odd = load - k.matmul(to_left, left) - k.matmul(to_right, right)
        pairs = k.concatenate((left[:, None], odd[:, None]), axis=1)
        interleaved = k.reshape(pairs, shape=(2 * n_odd, width, rhs.shape[2]))
        value = k.concatenate((interleaved, value[n_odd:]))
    return value, k.all(_stack(valid))


@reduction(
    Apply,
    where=_is_block_tridiagonal_inverse,
    method=CyclicReduction,
    proof="Structax.BlockBanded.cyclic_reduction",
    reference=_CYCLIC,
)
def solve_cyclic_reduction(
    a: Inverse, vector: Array, method: CyclicReduction, key: Array | None
) -> Array:
    """Eliminate all odd block rows together and recover them after solving the even rows."""
    coefficient = a.operand
    dtype = working_dtype(coefficient.dtype, canonical_dtype(vector))
    lower, diagonal, upper = _tridiagonal(coefficient, dtype)
    rhs = k.reshape(_cast(vector, dtype), shape=(*diagonal.shape[:2], prod(vector.shape[1:])))
    value, valid = _cyclic_reduction(lower, diagonal, upper, rhs)
    value = k.reshape(value, shape=vector.shape)
    error = backward_error(coefficient.matvec(value), value, vector, coefficient.norm_bound())
    accurate = error <= tolerance(coefficient.shape[0], value.dtype)
    return guard(value, check(valid), check(accurate, per_column=True))


_QR = "S. Olver and A. Townsend, A Fast and Well-Conditioned Spectral Method, SIAM Rev. 55 (2013)"


def _plane_rotation(pair):
    q, r = k.qr(pair)
    return q[:, 0], r[0, 0]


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

    serializable: ClassVar[bool] = True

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
        dtype = _promote(self.dtype, canonical_dtype(x))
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


def _q_factor(rotations, source, shape, lower, dtype):
    rotations = _stack(rotations) if rotations else k.zeros((0, 2), dtype=dtype, like=source)
    q = BandedQ(rotations, shape, lower)
    return assume(q, unitary if shape[0] == shape[1] else isometry)


def _qr_parts(form):
    if isinstance(form, Product) and len(form.factors) == 2:
        left, right = form.factors
        if isinstance(left, BandedQ) and isinstance(right, Banded):
            return left, right
        if isinstance(left, Banded) and isinstance(right, BandedQ):
            return left, right
    return None


_banded_qr = shapes.Shape("banded QR", _qr_parts, part_names=("left factor", "right factor"))


def _can_qr(a):
    return min(a.shape) > 0 and (
        isinstance(a, Banded) or a.bands[0].shape[1] == a.bands[0].shape[2]
    )


def _qr_entries(a, dtype):
    """Read a scalar entry from its band and give the scalar bandwidth."""
    if isinstance(a, BlockBanded):
        stored, width = dict(a._bands()), int(a.bands[0].shape[1])
    else:
        transposed = a.orientation in ("transpose", "adjoint")
        conjugated = a.orientation in ("conjugate", "adjoint")
        stored = {
            -offset if transposed else offset: k.conj(band) if conjugated else band
            for offset, band in zip(a.offsets, a.bands, strict=True)
        }
        width = 1
    bands = {offset: _cast(band, dtype) for offset, band in stored.items()}
    sub = max(0, -min(bands) * width + width - 1)
    sup = max(0, max(bands) * width + width - 1)
    zero = k.zeros((), dtype=dtype, like=a.bands[0])

    def entry(i, j):
        block_i, row = divmod(i, width)
        block_j, column = divmod(j, width)
        offset = block_j - block_i
        if offset not in bands:
            return zero
        band = bands[offset]
        position = block_i - max(-offset, 0)
        return band[position, row, column] if isinstance(a, BlockBanded) else band[position]

    return sub, sup, entry


@factorization(
    _banded_qr,
    where=_can_qr,
    proof="Structax.BlockBanded.banded_qr",
    reference=_QR,
)
def banded_qr(a: Banded | BlockBanded) -> Operator:
    """Eliminate subdiagonals with local rotations, keeping upper-band fill only."""
    wide = a.shape[0] < a.shape[1]
    if wide:
        a = a.H
    rows, columns = map(int, a.shape)
    dtype = working_precision(a)
    lower, upper, entry = _qr_entries(a, dtype)
    span = min(columns, lower + upper + 1)
    work = {}
    rotations, upper_rows = [], []
    for column in range(columns):
        end = min(rows, column + lower + 1)
        stop = min(columns, column + span)
        for row in range(column, end):
            if row not in work:
                work[row] = _stack([entry(row, j) for j in range(column, stop)])
        for row in range(end - 1, column, -1):
            pair = _stack([work[row - 1], work[row]])
            q, pivot = _plane_rotation(pair[:, :1])
            rotations.append(q)
            rest = _plane_action(q, pair[:, 1:], adjoint=True)
            work[row - 1] = k.concatenate((pivot[None], rest[0]))
            work[row] = rest[1]
        panel_row = work.pop(column)
        upper_rows.append(k.pad(panel_row, after=span - panel_row.shape[0]))
        for row in range(column + 1, end):
            work[row] = k.pad(work[row], after=int(stop < columns))
    packed = _stack(upper_rows)
    r = banded(tuple(packed[: columns - d, d] for d in range(span)), tuple(range(span)))
    q = _q_factor(rotations, a.bands[0], (rows, columns), lower, dtype)
    return r.H @ q.H if wide else q @ r


@reduction(
    LeastSquares,
    forms=lambda a: (shapes.Request(a, _banded_qr),),
    proof="Structax.BlockBanded.banded_lstsq",
    reference=_QR,
)
def least_squares_banded(
    a: Banded | BlockBanded,
    forms: Any,
    vector: Array,
    rtol: float | None,
    rank: int | None,
) -> Array:
    """Use thin QR for a full-column-rank fit, or thin LQ for a full-row-rank fit."""
    if rtol is not None or rank is not None:
        raise Unsupported("banded QR least squares requires the default rank and tolerance")
    left, right = _banded_qr.parts(forms[0])
    if isinstance(left, BandedQ):
        coordinates = ask(apply(left.H, vector), columns=True)
        return ask(solve(right, coordinates), columns=True)
    coordinates = ask(solve(left, vector), columns=True)
    return ask(apply(right.H, coordinates), columns=True)


@factorization(
    shapes.solvable,
    where=lambda a: (
        a.shape[0] == a.shape[1]
        and (
            positive_definite not in properties_of(a)
            if isinstance(a, Banded)
            else not _is_tridiagonal(a)
        )
    ),
    forms=lambda a: (shapes.Request(a, _banded_qr),),
    fallback_for=banded_lu,
    proof="Structax.BlockBanded.banded_qr",
    reference=_QR,
)
def solvable_banded_qr(a: Banded | BlockBanded, forms: Any) -> Operator:
    """Use square banded QR as a product of an orthogonal and a triangular factor."""
    return forms[0]


@reduction(
    SLogDet,
    where=lambda a: a.shape[0] == a.shape[1],
    proof="Structax.BlockBanded.rotation_det",
)
def slogdet_banded_q(a: BandedQ) -> tuple[Array, Array]:
    """Each plane rotation has determinant one."""
    (_, phase), (_, magnitude) = slogdet(a).result(frozenset())
    valid = check(k.all(k.isfinite(a.rotations)))
    return (
        guard(k.ones((), dtype=phase, like=a.rotations), valid),
        guard(k.zeros((), dtype=magnitude, like=a.rotations), valid),
    )


def periodic_block_tridiagonal(
    lower,
    diag,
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
    core = block_tridiagonal(lower, diag, upper, *core_properties)
    count, width = core.blocks[0], core.bands[0].shape[1]
    corner_lower, corner_upper = _array(corner_lower, 2), _array(corner_upper, 2)
    if corner_lower.shape != (width, width) or corner_upper.shape != (width, width):
        raise ValueError("periodic corner blocks must match the diagonal block shape")
    if count == 1:
        (diagonal,) = core.bands
        return block_banded(
            (k.add(k.add(diagonal, corner_lower), corner_upper),), (0,), *properties
        )
    if count == 2:
        lower, diagonal, upper = core.bands
        return block_tridiagonal(
            k.add(lower, corner_lower), diagonal, k.add(upper, corner_upper), *properties
        )
    first = k.arange(core.bands[0], n=width)
    endpoints = select(k.concatenate((first, first + (count - 1) * width)), core.shape[0]).H
    corners = block_banded((corner_lower[None], corner_upper[None]), (-1, 1))
    return assume(core + endpoints @ corners @ endpoints.H, *properties)


def _as_operator(a):
    return a if isinstance(a, Operator) else dense(a)


def bordered_block_banded(
    core: Operator,
    boundary_rows,
    boundary_columns=None,
    boundary_block=None,
    *properties: Property,
) -> Operator:
    """Append a border to a square core, defaulting upper columns to the lower adjoint.

    When `boundary_block` is omitted, split it from the last columns of `boundary_rows`.
    """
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


def _small_projected_inverse(a):
    """A narrow interface containing a projection of a larger block-banded inverse."""
    rows, columns = a.shape
    return rows == columns and any(
        isinstance(term, Product)
        and any(
            isinstance(part, Inverse)
            and isinstance(part.operand, BlockBanded)
            and rows < part.shape[0]
            for part in term.factors[1:-1]
        )
        for term in a.terms
    )


@factorization(
    shapes.solvable,
    where=_small_projected_inverse,
    proof="Structax.BlockBanded.projected_qr",
    reference=_QR,
)
def projected_inverse_qr(a: Sum) -> Operator:
    """Factor a narrow projected inverse update by applying it one column at a time."""
    width = int(a.shape[0])
    dtype = working_precision(a)
    rotations, rows, triangular = [], [], []
    for j in range(width):
        index = k.arange(n=width)
        vector = k.astype(k.eq(index, j), dtype=dtype)
        column = ask(apply(a, vector))
        values = [column[i] for i in range(width)]
        for i, q in zip(rows, rotations, strict=True):
            _rotate_rows(values, i, q, adjoint=True)
        for i in range(width - 1, j, -1):
            pair = _stack(values[i - 1 : i + 1])[:, None]
            q, pivot = _plane_rotation(pair)
            rows.append(i)
            rotations.append(q)
            values[i - 1] = pivot
        triangular.append(_stack(values[: j + 1]))
    bands = tuple(_stack([triangular[i + d][i] for i in range(width - d)]) for d in range(width))
    q = _q_factor(rotations, triangular[0], (width, width), width - 1, dtype)
    return q @ banded(bands, tuple(range(width)))


def _bidiagonal_pivots(a, dtype):
    values = _cast(_block_diagonal(a.diagonal), dtype)
    return k.conj(values) if a.orientation in ("conjugate", "adjoint") else values


@reduction(Diag, proof="Structax.BlockBanded.bidiagonal_diagonal")
def diagonal_block_bidiagonal(a: BlockBidiagonal, offset: int) -> Array:
    """The main diagonal of a block triangle concatenates its block diagonals."""
    if offset:
        raise Unsupported("block bidiagonal diagonal requires offset zero")
    if a.structured:
        return _cast(
            k.concatenate(tuple(ask(diagonal(part)) for part in a._operators()[0])), a.dtype
        )
    return k.reshape(_bidiagonal_pivots(a, a.dtype), shape=(a.shape[0],))


@reduction(Trace, proof="Structax.BlockBanded.bidiagonal_trace")
def trace_block_bidiagonal(a: BlockBidiagonal) -> Array:
    """The trace of a block triangle sums the traces of its diagonal blocks."""
    if a.structured:
        return _cast(sum(ask(trace(part)) for part in a._operators()[0]), a.dtype)
    return k.sum(_bidiagonal_pivots(a, a.dtype))


@reduction(
    Diag,
    where=lambda a: isinstance(a.operand, BlockBidiagonal),
    proof="Structax.BlockBanded.bidiagonal_inverse_diagonal",
)
def diagonal_inv_block_bidiagonal(a: Inverse, offset: int) -> Array:
    """The diagonal blocks of an inverse block triangle are the inverse diagonal blocks."""
    if offset:
        raise Unsupported("inverse block bidiagonal diagonal requires offset zero")
    base = a.operand
    if base.structured:
        return _cast(
            k.concatenate(tuple(ask(diagonal(inv(part))) for part in base._operators()[0])),
            working_precision(a),
        )
    # Array-backed diagonal blocks are themselves triangular, so only their pivots matter.
    pivots = _bidiagonal_pivots(base, working_precision(a))
    valid = check(k.all(k.isfinite(pivots) & (k.abs(pivots) > 0)))
    return guard(k.reshape(1 / pivots, shape=(base.shape[0],)), valid)


def _packed_layout(a, hint=None):
    """(block rows, block columns, row width, column width), without reading values."""
    if isinstance(a, BlockBanded):
        return (*a._size(a.blocks), *a._size(a.bands[0].shape[1:]))
    if isinstance(a, BlockBidiagonal) and not a.structured:
        count, width = a._grid()
        return count, count, width, width
    if isinstance(a, BlockDiagonal) and a.blocks:
        m, n = a.blocks[0].shape
        if all(part.shape == (m, n) for part in a.blocks):
            return len(a.blocks), len(a.blocks), m, n
    if isinstance(a, (Diagonal, Identity)) and hint is not None:
        rows, cols, p, q = hint
        if rows == cols and p == q and a.shape == (rows * p, cols * q):
            return hint
    if isinstance(a, Sum):
        layout = next((s for t in a.terms if (s := _packed_layout(t)) is not None), hint)
        if layout is not None and all(_packed_layout(t, layout) == layout for t in a.terms):
            return layout
    if isinstance(a, Product):
        layouts = _product_layouts(a)
        if layouts is not None:
            return layouts[0][0], layouts[-1][1], layouts[0][2], layouts[-1][3]
    return None


def _product_layouts(a):
    layouts = [_packed_layout(t) for t in a.factors]
    if not any(s is not None for s in layouts):
        return None
    for i, term in enumerate(a.factors):
        if layouts[i] is None:
            previous = next((s for s in reversed(layouts[:i]) if s is not None), None)
            following = next((s for s in layouts[i + 1 :] if s is not None), None)
            n, width = (previous[1], previous[3]) if previous else (following[0], following[2])
            layouts[i] = _packed_layout(term, (n, n, width, width))
            if layouts[i] is None:
                return None
    if any(x[1] != y[0] or x[3] != y[2] for x, y in zip(layouts, layouts[1:])):
        return None
    return layouts


def _packed_bands(a, layout, dtype, like):
    rows, cols, p, q = layout
    if isinstance(a, BlockBanded):
        return {d: _cast(x, dtype) for d, x in a._bands()}
    if isinstance(a, BlockBidiagonal):
        main, off, lower = a._entries()
        return {
            0: _cast(main, dtype),
            **({-1 if lower else 1: _cast(off, dtype)} if rows > 1 else {}),
        }
    if isinstance(a, (Diagonal, Identity)):
        values = k.reshape(_diagonal_entries(a, dtype, like), shape=(rows, p))
        unit = k.one_hot(k.arange(like, n=p), n=p, dtype=dtype)
        return {0: values[:, :, None] * unit}
    if isinstance(a, BlockDiagonal):
        unit = k.one_hot(k.arange(like, n=q), n=q, dtype=dtype)
        return {0: _stack(tuple(ask(apply(part, unit)) for part in a.blocks))}
    if isinstance(a, Sum):
        result = {}
        for weight, term in zip(a.weights, a.terms, strict=True):
            for d, values in _packed_bands(term, layout, dtype, like).items():
                values = values * weight
                result[d] = result[d] + values if d in result else values
        return result
    layouts = _product_layouts(a)
    result = _packed_bands(a.factors[0], layouts[0], dtype, like)
    current = layouts[0]
    for term, right_layout in zip(a.factors[1:], layouts[1:], strict=True):
        right = _packed_bands(term, right_layout, dtype, like)
        out = (current[0], right_layout[1], current[2], right_layout[3])
        merged = {}
        for i, left_values in result.items():
            for j, right_values in right.items():
                offset = i + j
                start = max(0, -i, -offset)
                stop = min(current[0], current[1] - i, out[1] - offset)
                if stop <= start:
                    continue
                left_start = start - max(-i, 0)
                r = start + i - max(-j, 0)
                values = k.matmul(
                    left_values[left_start : left_start + stop - start],
                    right_values[r : r + stop - start],
                )
                before = start - max(-offset, 0)
                length = _band_length(out[:2], offset)
                values = k.pad(values, before=before, after=length - before - (stop - start))
                merged[offset] = merged[offset] + values if offset in merged else values
        result, current = merged, out
    if not result:
        result[0] = k.zeros((_band_length(layout[:2], 0), p, q), dtype=dtype, like=like)
    return result


def _pack_expression(a):
    layout = _packed_layout(a)
    leaves = array_leaves(a)
    bands = _packed_bands(a, layout, a.dtype, leaves[0])
    offsets = tuple(sorted(bands))
    return BlockBanded(
        tuple(bands[d] for d in offsets), offsets, layout[:2], properties=properties_of(a)
    )


@factorization(
    shapes.leaf,
    where=lambda a: _packed_layout(a) is not None,
    proof="Structax.BlockBanded.combine_bands",
)
def combine_block_banded_terms(a: Sum) -> Operator:
    """Add compatible block bands and diagonal shifts on their union of offsets."""
    return _pack_expression(a)


@factorization(
    shapes.leaf,
    where=lambda a: _packed_layout(a) is not None,
    proof="Structax.BlockBanded.multiply_bands",
)
def multiply_block_banded(a: Product) -> Operator:
    """Multiply packed block bands by convolving offsets over valid inner block indices."""
    return _pack_expression(a)


def _direct_sum_parts(a):
    if isinstance(a, BlockDiagonal):
        return a.blocks
    if isinstance(a, Stack):
        return tuple(a.block(tuple(x[i] for x in a.arrays())) for i in range(a.count))
    return None


def _aligned_sum(a, kind):
    bases = [t for t in a.terms if isinstance(t, kind)]
    if not bases or not all(isinstance(t, (kind, Diagonal, Identity)) for t in a.terms):
        return False

    def partition(t):
        return (
            (t.block().shape,) * t.count
            if isinstance(t, Stack)
            else tuple(p.shape for p in t.blocks)
        )

    shapes_ = partition(bases[0])
    return (
        bool(shapes_)
        and all(m == n for m, n in shapes_)
        and all(tuple(p.shape for p in _direct_sum_parts(t)) == shapes_ for t in bases)
    )


def _combine_direct_sum(a, kind):
    base = next(t for t in a.terms if isinstance(t, kind))
    blocks = _direct_sum_parts(base)
    result, start = [], 0
    for i, part in enumerate(blocks):
        end = start + part.shape[0]
        terms = []
        for weight, term in zip(a.weights, a.terms, strict=True):
            if isinstance(term, kind):
                value = _direct_sum_parts(term)[i]
            elif isinstance(term, Identity):
                value = identity(part.shape[0], dtype=a.dtype)
            else:
                value = diag(_diagonal_entries(term, a.dtype, term.values)[start:end])
            terms.append(weight * value)
        combined = reduce(add, terms)
        if isinstance(combined, Sum) and all(
            isinstance(t, (Dense, Diagonal, Identity)) for t in combined.terms
        ):
            like = array_leaves(combined)[0]
            n = part.shape[0]
            unit = k.one_hot(k.arange(like, n=n), n=n, dtype=a.dtype)
            entries = []
            for w, t in zip(combined.weights, combined.terms, strict=True):
                matrix = (
                    _cast(t.oriented(t.matrix), a.dtype)
                    if isinstance(t, Dense)
                    else _diagonal_entries(t, a.dtype, like)[:, None] * unit
                )
                entries.append(w * matrix)
            combined = Dense(reduce(add, entries), properties=properties_of(combined))
        inherited = properties_of(a) & {hermitian, positive_definite}
        result.append(assume(combined, *inherited))
        start = end
    return BlockDiagonal(tuple(result), properties=properties_of(a))


_block_combination = shapes.Shape(
    "block_combination", lambda a: (a,) if isinstance(a, (BlockDiagonal, Stack)) else None
)


@factorization(
    _block_combination,
    where=lambda a: _aligned_sum(a, BlockDiagonal),
    proof="Structax.Sparse.assemble_sum",
)
def combine_block_diagonal_terms(a: Sum) -> Operator:
    """An aligned sum of direct sums adds its blocks independently."""
    return _combine_direct_sum(a, BlockDiagonal)


@factorization(
    _block_combination,
    where=lambda a: _aligned_sum(a, Stack),
    proof="Structax.BlockBanded.combine_direct_sum",
)
def combine_stack_diagonal(a: Sum) -> Operator:
    """A scalar diagonal shift splits over the blocks of a stack."""
    return _combine_direct_sum(a, Stack)


def _aligned_product(a):
    return all(isinstance(t, BlockDiagonal) for t in a.factors) and all(
        len(x.blocks) == len(y.blocks)
        and all(p.shape[1] == q.shape[0] for p, q in zip(x.blocks, y.blocks, strict=True))
        for x, y in zip(a.factors, a.factors[1:])
    )


@factorization(
    _block_combination, where=_aligned_product, proof="Structax.BlockBanded.multiply_direct_sum"
)
def multiply_aligned_block_diagonal(a: Product) -> Operator:
    """Products of aligned direct sums multiply their corresponding blocks."""
    from operator import matmul

    return BlockDiagonal(
        tuple(reduce(matmul, parts) for parts in zip(*(t.blocks for t in a.factors), strict=True)),
        properties=properties_of(a),
    )


def _block_closure_requests(a):
    subject = a.operand if isinstance(a, Inverse) else a
    options = []
    if isinstance(subject, (Sum, Product)) and _packed_layout(subject) is not None:
        options.append((shapes.Request(subject, shapes.leaf),))
    if (
        isinstance(subject, Sum)
        and (_aligned_sum(subject, BlockDiagonal) or _aligned_sum(subject, Stack))
    ) or (isinstance(subject, Product) and _aligned_product(subject)):
        options.append((shapes.Request(subject, _block_combination),))
    return tuple(options)


@reduction(
    Query,
    forms=_block_closure_requests,
    where=lambda q: bool(_block_closure_requests(q.operator)),
    proof="Structax.Closure.through_a_form",
)
def through_block_closure(query: Query, forms: Any) -> Any:
    """Evaluate a query on an equal packed band or aligned direct sum."""
    form = inv(forms[0]) if isinstance(query.operator, Inverse) else forms[0]
    return ask(replace(query, operator=form))


@factorization(
    (shapes.solvable, shapes.root, shapes.congruence),
    where=lambda a: bool(_block_closure_requests(a)),
    forms=lambda a, *, shape: tuple(
        (shapes.Request(option[0], shape),) for option in _block_closure_requests(a)
    ),
    proof="Structax.Structured.through_combined_leaf",
)
def block_closure_form(a: Sum | Product, forms: Any) -> Operator:
    """An exact block closure inherits every factorization of the resulting operator."""
    return forms[0]


rules = (
    diagonal_block_bidiagonal,
    trace_block_bidiagonal,
    diagonal_inv_block_bidiagonal,
    combine_block_banded_terms,
    multiply_block_banded,
    combine_block_diagonal_terms,
    combine_stack_diagonal,
    multiply_aligned_block_diagonal,
    through_block_closure,
    block_closure_form,
    apply_structured_block_bidiagonal,
    empty_block_banded,
    block_tridiagonal_cholesky,
    block_tridiagonal_lu,
    solve_block_bidiagonal,
    solve_structured_block_bidiagonal,
    solve_dplr_block_bidiagonal,
    slogdet_structured_block_bidiagonal,
    logdet_structured_block_bidiagonal,
    trace_bidiagonal_inverse_product,
    slogdet_block_bidiagonal,
    diagonal_inv_block_tridiagonal,
    solve_cyclic_reduction,
    banded_qr,
    least_squares_banded,
    solvable_banded_qr,
    slogdet_banded_q,
    projected_inverse_qr,
)

register_kinds()
