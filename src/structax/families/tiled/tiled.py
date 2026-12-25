"""Point kernels and multidimensional convolution."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import isfinite, prod, sqrt
from numbers import Real
from typing import ClassVar

import numpy as np

from ... import kernels
from ...algebra import TensorNetwork
from ...backends import arithmetic_dtype, canonical_dtype, register_kinds, working_dtype
from ...checks import structure_tolerance
from ...fields import static
from ...ir import ask, guard, verify_promise
from ...kernels.callbacks import TileCallback
from ...operators import (
    Array,
    Circulant,
    Diagonal,
    Entrywise,
    Kronecker,
    Operator,
    Product,
    Selection,
    Sparse,
    diag,
    identity,
    kron,
    same,
    selection,
)
from ...operators.helpers import promote_dtypes, static_size
from ...properties import (
    Property,
    assume,
    hermitian,
    positive_definite,
    positive_semidefinite,
    validate_builder,
)
from ...queries import DiagonalEntries, LogDet, Trace, apply, diagonal
from ...rules.core import fact, reduction, rewrite
from ...rules.forms import congruent_product
from ..fourier import DFT, dft
from .boundary import BoundaryConvolution

_TRANSPOSED = ("transpose", "adjoint")
_CONJUGATED = ("conjugate", "adjoint")


@dataclass(frozen=True)
class _KernelBlock:
    kernel: TileCallback
    transposed: bool

    def __call__(self, columns, rows, *parameters):
        if self.transposed:
            return kernels.transpose(self.kernel(columns, rows, *parameters))
        return self.kernel(rows, columns, *parameters)


def _slice(x, start, stop):
    return kernels.getitem(x, index=(("slice", start, stop, None),))


def _tile_indices(array, tile, width):
    return tile * width + kernels.arange(array, n=width)


def _sum_range(term, count, like, *, tile_size=1):
    """Sum an interval, retaining at most two tile sums per level."""

    def interval(start, length):
        if length == 1:
            return term(start)
        if length <= tile_size:
            indices = start + kernels.arange(like, n=length)
            return kernels.sum(kernels.map(term, indices, count=length), axis=0)
        half, tail = divmod(length, 2)
        first = start + half * kernels.arange(like, n=2)
        parts = kernels.map(lambda i: interval(i, half), first, count=2)
        result = kernels.sum(parts, axis=0)
        return result + term(start + 2 * half) if tail else result

    return interval(kernels.zeros((), dtype=np.int32, like=like), count)


class _PointKernel(Entrywise):
    _serializable: ClassVar[bool] = False

    def _on_support(self, support):
        if isinstance(support, Sparse):
            return _MaskedKernel(self, support)
        return _SelectedKernel(self, support)

    def _domain(self):
        return self, ()

    def _representation(self):
        kernel, supports = self._domain()
        for index, support in enumerate(supports):
            if isinstance(support, Sparse):
                return _sparse_on_points(kernel, supports, index, self.dtype)
        return _cartesian_kernel(kernel, supports)

    def _cartesian(self):
        return not any(isinstance(s, Sparse) for s in self._domain()[1])


@dataclass(frozen=True, repr=False, eq=False)
class TiledKernel(_PointKernel):
    """A point kernel evaluated in blocks or at individual pairs of points."""

    _serializable: ClassVar[bool] = False

    left: Array
    right: Array
    parameters: tuple[Array, ...]
    kernel: TileCallback = static()
    tile_size: int = static()
    scalar_type: np.dtype = static()
    bound: float | None = static(default=None)

    @property
    def shape(self):
        return self._size((self.left.shape[0], self.right.shape[0]))

    @property
    def dtype(self):
        return self.scalar_type

    @property
    def bounded(self):
        return self.bound is not None

    def norm_bound(self):
        return self.bound

    def _points(self):
        if self.orientation in _TRANSPOSED:
            return self.right, self.left
        return self.left, self.right

    def _block(self, rows, columns, active=None):
        # `call` costs the Cartesian product of its output rows and first input length.
        action = _KernelBlock(self.kernel, self.orientation in _TRANSPOSED)
        inputs = (action, columns, rows, *self.parameters)
        call = kernels.call if active is None else kernels.call_if
        block = call(
            *(inputs if active is None else (active, *inputs)),
            shape=(rows.shape[0], columns.shape[0]),
            dtype=self.dtype,
        )
        return kernels.conj(block) if self.orientation in _CONJUGATED else block

    def _pairs(self, rows, columns, active=None):
        count = rows.shape[0]
        if not int(count):
            return kernels.zeros((count,), dtype=self.dtype, like=rows) + kernels.zeros(
                (), dtype=self.dtype, like=columns
            )

        return kernels.map(
            lambda i: self._pair(rows, columns, i, active),
            kernels.arange(rows, n=count),
            count=count,
        )

    def _pair(self, rows, columns, index, active=None):
        row = kernels.reshape(kernels.gather(rows, index), shape=(1, *rows.shape[1:]))
        col = kernels.reshape(kernels.gather(columns, index), shape=(1, *columns.shape[1:]))
        present = None if active is None else kernels.gather(active, index)
        return kernels.reshape(self._block(row, col, present), shape=())

    def matvec(self, x):
        m, n = map(int, self.shape)
        dtype = promote_dtypes(self.dtype, canonical_dtype(x))
        if not m or not n or 0 in x.shape[1:]:
            empty = kernels.zeros((m, *x.shape[1:]), dtype=dtype, like=x)
            return (
                empty
                + kernels.zeros((), dtype=dtype, like=self.left)
                + kernels.zeros((), dtype=dtype, like=self.right)
            )
        if len(x.shape) == 2 and x.shape[1] > self.tile_size:
            width = self.tile_size
            rhs_width = int(x.shape[1])
            count = (rhs_width + width - 1) // width
            # Very large RHS arrays need separate row and column indexing.
            wide = n * rhs_width > np.iinfo(np.int32).max

            def panel(tile):
                j = _tile_indices(x, tile, width)
                columns = kernels.where(j < rhs_width, j, 0)
                if wide:
                    picked = kernels.gather(kernels.transpose(x), columns)
                    return kernels.transpose(self._apply_tiles(kernels.transpose(picked)))
                return kernels.transpose(self._apply_tiles(x, columns))

            panels = kernels.map(panel, kernels.arange(x, n=count), count=count)
            result = kernels.reshape(panels, shape=(count * width, m))
            return kernels.transpose(_slice(result, 0, x.shape[1]))
        return self._apply_tiles(x)

    def _apply_tiles(self, x, rhs_columns=None):
        left, right = self._points()
        m, n = map(int, self.shape)
        result_columns = x.shape[1:]
        if rhs_columns is not None:
            stride = int(x.shape[1])
            x = kernels.reshape(x, shape=(n * stride,))
            result_columns = rhs_columns.shape
        height, width = min(m, self.tile_size), min(n, self.tile_size)
        if height == m and width == n:
            # Keep even a small non-scalar grid split into blocks.
            if n > 1:
                width = (n + 1) // 2
            elif m > 1:
                height = (m + 1) // 2
        row_count, col_count = (m + height - 1) // height, (n + width - 1) // width

        def apply_rows(tile):
            indices = _tile_indices(left, tile, height)
            rows = kernels.gather(left, kernels.where(indices < m, indices, 0))

            def contribution(column_tile):
                j = _tile_indices(right, column_tile, width)
                valid = j < n
                safe = kernels.where(valid, j, 0)
                block = self._block(rows, kernels.gather(right, safe))
                mask = kernels.reshape(valid, shape=(1, width))
                if rhs_columns is not None:
                    safe = kernels.reshape(safe, shape=(width, 1)) * stride + rhs_columns
                return kernels.matmul(kernels.where(mask, block, 0), kernels.gather(x, safe))

            return _sum_range(contribution, col_count, right)

        tiles = kernels.map(apply_rows, kernels.arange(left, n=row_count), count=row_count)
        result = kernels.reshape(tiles, shape=(row_count * height, *result_columns))
        return _slice(result, 0, m)


def tiled_kernel(
    kernel: TileCallback,
    left: Array,
    *properties: Property,
    right: Array | None = None,
    tile_size: int = 64,
    parameters: Sequence[Array] = (),
    bound: float | None = None,
    dtype=None,
) -> TiledKernel:
    """`K[i, j] = kernel(left[i:i+1], right[j:j+1], *parameters)[0, 0]`.

    The callable returns a Cartesian block for two point batches of any positive
    lengths. Points are rank one or two with matching trailing shapes. Omit `right`
    to share the point set. Pass differentiable values through `parameters`.
    `dtype` declares the block dtype and defaults to the promotion of the point and
    parameter dtypes. `bound`, when given, promises an upper bound on the 2-norm.
    Row and column selections and sparse Hadamard masks restrict which pairs are evaluated.
    """
    validate_builder(
        properties,
        kernel=kernel,
        left=left,
        right=right,
        tile_size=tile_size,
        parameters=parameters,
        bound=bound,
        dtype=dtype,
    )
    if not callable(kernel):
        raise TypeError("tiled_kernel needs a callable")
    width = static_size(tile_size, "tile_size")
    if not width:
        raise ValueError("tile_size must be positive")
    left = left if hasattr(left, "shape") else np.asarray(left)
    right = left if right is None else right if hasattr(right, "shape") else np.asarray(right)
    if len(left.shape) not in (1, 2) or left.shape[1:] != right.shape[1:] or not right.shape:
        raise ValueError("point sets must have rank one or two and matching trailing shapes")
    if bound is not None:
        if not isinstance(bound, Real) or isinstance(bound, (bool, np.bool_)):
            raise TypeError("bound must be a finite nonnegative real scalar")
        if not isfinite(bound) or bound < 0:
            raise ValueError("bound must be a finite nonnegative real scalar")
        bound = float(bound)
    params = tuple(parameters)
    point_types = (arithmetic_dtype(left), arithmetic_dtype(right))
    parameter_types = tuple(
        arithmetic_dtype(p) if hasattr(p, "dtype") else "complex" if type(p) is complex else None
        for p in params
    )
    if any(not hasattr(p, "dtype") and type(p) not in (int, float, complex) for p in params):
        raise TypeError("kernel parameters must be arrays or Python numbers")
    scalar_type = (
        promote_dtypes(*point_types, *parameter_types) if dtype is None else arithmetic_dtype(dtype)
    )
    return assume(TiledKernel(left, right, params, kernel, width, scalar_type, bound), *properties)


@reduction(DiagonalEntries, where=_PointKernel._cartesian, proof="Structax.Tiled.diagonal_kernel")
def diagonal_tiled_kernel(a: _PointKernel, offset: int) -> Array:
    """Read k(xᵢ, yⱼ) at the paired indices of the requested diagonal."""
    row, col, count = diagonal(a, offset).span()
    kernel = a._representation()
    left, right = kernel._points()
    entries = kernel._pairs(_slice(left, row, row + count), _slice(right, col, col + count))
    return kernels.astype(entries, dtype=a.dtype)


@reduction(Trace, where=_PointKernel._cartesian, proof="Structax.Tiled.trace_kernel")
def trace_tiled_kernel(a: _PointKernel) -> Array:
    """Sum paired diagonal entries in tiles, retaining scalar partial sums."""
    kernel = a._representation()
    left, right = kernel._points()
    count = min(map(int, a.shape))
    if not count:
        return kernels.zeros((), dtype=a.dtype, like=left) + kernels.zeros(
            (), dtype=a.dtype, like=right
        )
    return _sum_range(
        lambda i: kernels.astype(kernel._pair(left, right, i), dtype=a.dtype),
        count,
        left,
        tile_size=kernel.tile_size,
    )


def _cartesian_kernel(kernel, selections):
    if not selections:
        return kernel
    points = list(kernel._points())
    bound = kernel.bound
    for pick in reversed(selections):
        axis = int(pick.orientation in _TRANSPOSED)
        points[axis] = kernels.gather(points[axis], pick.checked_indices())
        if bound is not None:
            bound *= sqrt(int(pick.indices.shape[0]))
            bound = bound if isfinite(bound) else None
    left, right = points[::-1] if kernel.orientation in _TRANSPOSED else points
    return replace(kernel, left=left, right=right, bound=bound, properties=frozenset())


def _coordinates(mask):
    rows, cols = mask.checked_coordinates()
    if mask.orientation in _TRANSPOSED:
        rows, cols = cols, rows
    values = kernels.conj(mask.values) if mask.orientation in _CONJUGATED else mask.values
    return (rows, cols), values


def _positions(sorted_keys, probes):
    """Lower bounds and exact matches for a batch of lexicographic keys."""
    n = int(sorted_keys[0].shape[0])
    position = (
        kernels.zeros(
            probes[0].shape,
            dtype=np.int64 if n > np.iinfo(np.int32).max // 2 else np.int32,
            like=probes[0],
        )
        - 1
    )
    for bit in reversed(range(n.bit_length())):
        candidate = position + 2**bit
        safe = kernels.where(candidate < n, candidate, n - 1)
        before = False
        for key, requested in reversed(tuple(zip(sorted_keys, probes, strict=True))):
            actual = kernels.gather(key, safe)
            before = kernels.where(kernels.eq(actual, requested), before, actual < requested)
        position = kernels.where(kernels.logical_and(candidate < n, before), candidate, position)
    first = position + 1
    safe = kernels.where(first < n, first, n - 1)
    present = first < n
    for key, requested in zip(sorted_keys, probes, strict=True):
        present = kernels.logical_and(present, kernels.eq(kernels.gather(key, safe), requested))
    return safe, present


def _lookup(keys, probes, weights=None):
    """Test structural presence and sum duplicate weights without packing coordinate pairs."""
    n = int(keys[0].shape[0])
    if not n:
        zero = kernels.zeros(probes[0].shape, dtype=np.int32, like=probes[0])
        for array in (*keys, *probes[1:]):
            zero = zero + kernels.zeros((), dtype=np.int32, like=array)
        return zero > 0, None if weights is None else kernels.astype(
            zero, dtype=canonical_dtype(weights)
        )
    order = kernels.argsort(keys[-1])
    for key in reversed(keys[:-1]):
        order = kernels.gather(order, kernels.argsort(kernels.gather(key, order)))
    sorted_keys = tuple(kernels.gather(key, order) for key in keys)
    position, present = _positions(sorted_keys, probes)
    if weights is None:
        return present, None
    groups, _ = _positions(sorted_keys, keys)
    totals = kernels.scatter_add(weights, groups, n=n)
    return present, kernels.gather(totals, position)


def _sparse_on_points(kernel, supports, mask_index, dtype):
    """The outermost COO mask supplies the candidates; inner supports filter their pairs."""
    outer, mask, inner = supports[:mask_index], supports[mask_index], supports[mask_index + 1 :]
    coordinates, values = _coordinates(mask)
    weights, active = [values], None
    for axis in (0, 1):
        image = None
        for pick in outer:
            if int(pick.orientation in _TRANSPOSED) == axis:
                indices = pick.checked_indices()
                image = indices if image is None else kernels.gather(indices, image)
        if image is not None:
            present, _ = _lookup((image,), (coordinates[axis],))
            active = present if active is None else kernels.logical_and(active, present)

    probes = list(coordinates)
    for support in inner:
        if isinstance(support, Selection):
            axis = int(support.orientation in _TRANSPOSED)
            probes[axis] = kernels.gather(support.checked_indices(), probes[axis])
        else:
            keys, coefficient = _coordinates(support)
            present, coefficient = _lookup(keys, probes, coefficient)
            active = present if active is None else kernels.logical_and(active, present)
            weights.append(coefficient)

    left, right = kernel._points()
    entries = kernel._pairs(
        kernels.gather(left, probes[0]), kernels.gather(right, probes[1]), active
    )
    for weight in weights:
        entries = entries * (weight if active is None else kernels.where(active, weight, 0))
    selected = Sparse(kernels.astype(entries, dtype=dtype), *coordinates, mask.shape)
    for pick in reversed(outer):
        selected = selected @ pick if pick.orientation in _TRANSPOSED else pick @ selected
    return selected


class _RestrictedKernel(_PointKernel):
    _serializable: ClassVar[bool] = False

    def _domain(self):
        kernel, supports = self.source._domain()
        return self.in_orientation(kernel), tuple(
            self.in_orientation(s) for s in (self.support, *supports)
        )

    def matvec(self, x):
        return self._representation().matvec(
            kernels.astype(x, dtype=promote_dtypes(self.dtype, canonical_dtype(x)))
        )


@dataclass(frozen=True, repr=False, eq=False)
class _SelectedKernel(_RestrictedKernel):
    _serializable: ClassVar[bool] = False
    source: _PointKernel
    support: Selection

    @property
    def axis(self):
        return int(self.support.orientation in _TRANSPOSED)

    @property
    def shape(self):
        shape = list(self.source.shape)
        shape[self.axis] = self.support.indices.shape[0]
        return self._size(shape)

    @property
    def factors(self):
        source = self.source
        middle = (
            source.factors
            if isinstance(source, (Product, _SelectedKernel)) and not source.properties
            else (source,)
        )
        factors = (self.support, *middle) if self.axis == 0 else (*middle, self.support)
        if self.orientation in _TRANSPOSED:
            factors = factors[::-1]
        return tuple(self.in_orientation(part) for part in factors)

    def _display_expression(self):
        return Product(self.factors, properties=self.properties)

    @property
    def dtype(self):
        return promote_dtypes(self.source.dtype, self.support.dtype)

    @property
    def bounded(self):
        return self.source.bounded

    def norm_bound(self):
        if not self.bounded:
            return None
        if self._cartesian():
            return self.source.norm_bound() * self.support.norm_bound()
        return self._representation().norm_bound()


@dataclass(frozen=True, repr=False, eq=False)
class _MaskedKernel(_RestrictedKernel):
    _serializable: ClassVar[bool] = False
    _bound_fields = ()

    source: _PointKernel
    support: Sparse

    @property
    def shape(self):
        return self._size(self.support.shape)

    def _display_expression(self):
        left = TensorNetwork.from_array(self.in_orientation(self.source))
        right = TensorNetwork.from_array(self.in_orientation(self.support))
        return replace(left.multiply(right), properties=self.properties)

    @property
    def dtype(self):
        return promote_dtypes(self.source.dtype, self.support.dtype)

    def norm_bound(self):
        return self._representation().norm_bound()


@fact(
    hermitian,
    when=hermitian,
    proof="Structax.Algebra.hermitian_congruence",
    where=lambda a: congruent_product(Product(a.factors)) is not None,
)
def hermitian_selected_kernel(a: _SelectedKernel):
    """A principal restriction preserves Hermitian symmetry."""
    return (congruent_product(Product(a.factors))[1],)


@fact(
    positive_semidefinite,
    when=positive_semidefinite,
    proof="Structax.Algebra.posSemidef_congruence",
    where=lambda a: congruent_product(Product(a.factors)) is not None,
)
def positive_semidefinite_selected_kernel(a: _SelectedKernel):
    """A principal restriction preserves positive semidefiniteness."""
    return (congruent_product(Product(a.factors))[1],)


def _gathers(part):
    return isinstance(part, Selection) and part.orientation not in _TRANSPOSED


def _scatters(part):
    return isinstance(part, Selection) and part.orientation in _TRANSPOSED


@rewrite(proof="Structax.Tiled.select_kernel")
def select_tiled_kernel(a: _SelectedKernel):
    """Expose the point kernel on its selected row and column grids."""
    selected = a._representation()
    if selected.dtype != a.dtype:
        selected = identity(selected.shape[0], dtype=a.dtype) @ selected
    yield assume(selected, *a.properties)


@rewrite(proof="Structax.Tiled.sparse_hadamard_kernel")
def sparse_hadamard_tiled_kernel(a: _MaskedKernel):
    """Multiply the sparse entries by the paired kernel entries before summing duplicates."""
    yield assume(a._representation(), *a.properties)


def _flat_index(coordinates, grid):
    index = coordinates[0]
    for coordinate, width in zip(coordinates[1:], grid[1:], strict=True):
        index = index * width + coordinate
    return index


def _grid_indices(like, shape, grid, origin, *, wrap=False):
    flat = kernels.arange(like, n=prod(shape))
    coordinates = kernels.grid_coordinates(flat, shape)
    if wrap:

        def wrapped(c, start, width):
            (residue,) = kernels.grid_coordinates(c, (width,))
            shift = (-start) % width
            return kernels.where(residue >= shift, residue - shift, residue + (width - shift))

        coordinates = tuple(wrapped(*axis) for axis in zip(coordinates, origin, grid, strict=True))
    else:
        coordinates = tuple(c + start for c, start in zip(coordinates, origin, strict=True))
    return _flat_index(coordinates, grid)


def _fft_grid(column, grid):
    spectrum = kernels.reshape(column, shape=grid)
    for axis in range(len(grid)):
        spectrum = kernels.fft(spectrum, axis=axis)
    return kernels.reshape(spectrum, shape=column.shape)


def _periodic_spectrum(column, spectrum, grid):
    # Im FFT(c) = Im FFT((c − conj(c[−⋅])) / 2). The latter is exactly zero for
    # a Hermitian column, so the congruence rule can verify positive definiteness.
    indices = kernels.arange(column, n=column.shape[0])
    coordinates = kernels.grid_coordinates(indices, grid)
    reflected = tuple(
        kernels.where(kernels.eq(i, 0), i, width - i)
        for i, width in zip(coordinates, grid, strict=True)
    )
    half = column * 0.5
    skew = half - kernels.conj(kernels.gather(half, _flat_index(reflected, grid)))
    return kernels.real(spectrum) + 1j * kernels.imag(_fft_grid(skew, grid))


@dataclass(frozen=True, repr=False, eq=False)
class _PeriodicSpectrum(Diagonal):
    """The DFT eigenvalues of a periodic convolution."""

    _serializable: ClassVar[bool] = False


def convolution(
    kernel: Array,
    input_shape: Sequence[int],
    *properties: Property,
    boundary: str = "periodic",
) -> Operator:
    """Convolve row-major grids with a kernel of the same rank as `input_shape`.

    `reflect` uses cell-face reflection and DCT-II; `dirichlet` uses odd extension
    about the exterior zero nodes and DST-I. Both require odd kernel lengths and
    symmetry under reversal of each individual axis, checked at execution. Complex
    symmetric taps are allowed. Dirichlet extension differs from zero padding for
    wide stencils. These modes retain the kernel's real or complex dtype.

    Periodic convolution wraps each axis with the kernel at origin `k // 2`, as
    in `scipy.ndimage.convolve(..., mode="wrap", origin=0)`. Multiple taps at the
    same wrapped index add. Finite convolution uses zero extension and kernel
    origin zero. The full grid has side `n + k - 1`. `same` takes `n` values from
    `(k - 1) // 2`; `valid` takes `abs(n - k) + 1` from `min(n, k) - 1` on each axis
    and requires one grid to be at least as large as the other along every axis.
    The finite conventions match `scipy.signal.convolve`. FFTs give the operator
    a complex dtype at the working precision of the kernel.
    """
    if boundary not in ("periodic", "full", "same", "valid", "reflect", "dirichlet"):
        raise ValueError("unknown convolution boundary")
    kernel = kernel if hasattr(kernel, "shape") else np.asarray(kernel)
    dtype = arithmetic_dtype(kernel)
    shape = tuple(static_size(n, "input dimension") for n in input_shape)
    taps = tuple(map(int, kernel.shape))
    if not shape or len(shape) != len(taps) or 0 in shape or 0 in taps:
        raise ValueError("input and kernel must have the same positive rank and axis lengths")

    if boundary in ("reflect", "dirichlet"):
        if any(k % 2 == 0 for k in taps):
            raise ValueError("reflect and dirichlet require odd kernel lengths")
        if max(prod(taps), prod(2 * (n + 1) for n in shape)) > np.iinfo(np.int32).max:
            raise ValueError("convolution grid or kernel exceeds the 32-bit index range")
        return assume(BoundaryConvolution(kernel, shape, boundary), *properties)

    axes = tuple(zip(shape, taps, strict=True))
    zero = (0,) * len(shape)
    periodic = boundary == "periodic"
    grid = shape if periodic else tuple(n + k - 1 for n, k in axes)
    if boundary == "valid":
        if any(n < k for n, k in axes) and any(n > k for n, k in axes):
            raise ValueError("valid convolution requires one grid to contain the other")
        output = tuple(abs(n - k) + 1 for n, k in axes)
        origin = tuple(min(n, k) - 1 for n, k in axes)
    elif boundary == "same":
        output, origin = shape, tuple((k - 1) // 2 for k in taps)
    else:
        output, origin = grid, zero

    size = prod(grid)
    if max(size, prod(taps)) > np.iinfo(np.int32).max:
        raise ValueError("convolution grid or kernel exceeds the 32-bit index range")
    tap_origin = tuple(-(k // 2) for k in taps) if periodic else zero
    positions = _grid_indices(kernel, taps, grid, tap_origin, wrap=periodic)
    weights = kernels.reshape(kernel, shape=(prod(taps),))
    # FFTs operate on inexact weights, including when wrapped taps need to add.
    if dtype.kind == "f" and dtype.itemsize < 4:
        dtype = np.dtype(np.float32)
    dtype = working_dtype(dtype)
    weights = kernels.astype(weights, dtype=dtype)
    column = kernels.scatter_add(weights, positions, n=size)
    spectrum = _fft_grid(column, grid)
    if periodic:
        spectrum = _periodic_spectrum(column, spectrum, grid)
    spectrum = spectrum * sqrt(size)

    transform = kron(*(dft(n) for n in grid))
    middle = _PeriodicSpectrum(spectrum) if periodic else diag(spectrum)
    operator = transform.H @ middle @ transform
    if shape != grid:
        operator = operator @ selection(_grid_indices(kernel, shape, grid, zero), size).H
    if output != grid or origin != zero:
        operator = selection(_grid_indices(kernel, output, grid, origin), size) @ operator
    return assume(operator, *properties)


def _fourier_sandwich(a):
    factors = a.factors
    left = factors[0] if _gathers(factors[0]) else None
    right = factors[-1] if _scatters(factors[-1]) else None
    center = factors[int(left is not None) : len(factors) - int(right is not None)]
    if len(center) != 3:
        return None
    basis, middle, dual = center
    axes = basis.factors if isinstance(basis, Kronecker) else (basis,)
    grid = tuple(int(axis.n) for axis in axes if isinstance(axis, DFT))
    if (
        not isinstance(middle, Diagonal)
        or len(grid) != len(axes)
        or prod(grid) > np.iinfo(np.int32).max
        or not same(basis.H, dual)
    ):
        return None
    return left, basis, middle, right, grid


def _is_periodic_convolution(a):
    if isinstance(a, Circulant):
        return True
    parts = _fourier_sandwich(a)
    return (
        parts is not None
        and parts[0] is None
        and parts[3] is None
        and isinstance(parts[2], _PeriodicSpectrum)
    )


@reduction(
    LogDet,
    where=_is_periodic_convolution,
    when=hermitian,
    proof="Structax.Sparse.spectral_determinant",
)
def logdet_periodic_convolution(a: Circulant | Product) -> Array:
    """Read the determinant from the spectrum with a rounding-level Hermitian check."""
    values = a.spectrum() if isinstance(a, Circulant) else _fourier_sandwich(a)[2].values
    magnitude = kernels.abs(values)
    scale = kernels.max(magnitude)
    skew = kernels.max(kernels.abs(kernels.imag(values)))
    symmetric = kernels.isfinite(scale) & (
        skew <= structure_tolerance(values.shape[0], magnitude.dtype) * scale
    )
    positive = kernels.all(kernels.real(values) > 0)
    return guard(
        kernels.sum(kernels.log(magnitude)),
        verify_promise(hermitian, a, symmetric),
        verify_promise(positive_definite, a, positive & symmetric),
    )


@reduction(
    DiagonalEntries,
    where=lambda a: _fourier_sandwich(a) is not None,
    proof="Structax.Tiled.diagonal_fourier_sandwich",
)
def diagonal_fourier_sandwich(a: Product, offset: int) -> Array:
    """Read a DFT sandwich at the paired row and column displacements."""
    left, basis, middle, right, grid = _fourier_sandwich(a)
    query = diagonal(a, offset)
    row, col, count = query.span()
    _, dtype = query.output_spec(frozenset())
    weights = middle.values
    if not int(count):
        return kernels.zeros((count,), dtype=dtype, like=weights)
    if middle.orientation in _CONJUGATED:
        weights = kernels.conj(weights)
    column = ask(apply(basis, weights)) / sqrt(prod(grid))
    indices = kernels.arange(weights, n=count)
    rows = row + indices if left is None else _slice(left.checked_indices(), row, row + count)
    cols = col + indices if right is None else _slice(right.checked_indices(), col, col + count)
    rows = kernels.grid_coordinates(kernels.astype(rows, dtype=np.int32), grid)
    cols = kernels.grid_coordinates(kernels.astype(cols, dtype=np.int32), grid)
    distance = tuple(r - c for r, c in zip(rows, cols, strict=True))
    wrapped = tuple(kernels.where(d < 0, d + n, d) for d, n in zip(distance, grid, strict=True))
    return kernels.astype(kernels.gather(column, _flat_index(wrapped, grid)), dtype=dtype)


rules = (
    hermitian_selected_kernel,
    positive_semidefinite_selected_kernel,
    diagonal_tiled_kernel,
    trace_tiled_kernel,
    select_tiled_kernel,
    sparse_hadamard_tiled_kernel,
    diagonal_fourier_sandwich,
    logdet_periodic_convolution,
)

register_kinds()
