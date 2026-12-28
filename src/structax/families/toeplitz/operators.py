"""First-class block and multilevel Toeplitz operators.

BTTB uses centered signed lags: ``kernel[i + shape - 1]`` stores lag ``i``.
BCCB uses modular lags: ``kernel[i % shape]`` stores lag ``i``. Grid axes are
flattened in C order, with the block coordinate innermost.
"""

from dataclasses import dataclass
from functools import reduce
from math import prod
from operator import add
from typing import ClassVar

from ... import kernels as k
from ...backends import canonical_dtype, register_kinds, working_dtype
from ...families.fourier import dft
from ...fields import static
from ...operators import Array, Identity, Leaf, kron
from ...operators.helpers import array_input
from ...operators.traversal import NormBounds
from ...properties import Property, assume, hermitian, symmetric
from .convolution import (
    _oriented_lags,
    toeplitz_grid_apply,
    toeplitz_grid_frobenius,
    toeplitz_grid_spectrum,
)


@dataclass(frozen=True, repr=False, eq=False)
class BCCB(Leaf):
    """A scalar multilevel circulant with a modular first-column kernel."""

    _serializable: ClassVar[bool] = True
    kernel: Array

    @property
    def grid(self):
        return tuple(self.kernel.shape)

    @property
    def oriented_block_shape(self):
        return self._size(self.block_shape)

    @property
    def block_shape(self):
        return 1, 1

    @property
    def shape(self):
        r, c = self.oriented_block_shape
        return prod(self.grid) * r, prod(self.grid) * c

    @property
    def dtype(self):
        return working_dtype(canonical_dtype(self.kernel))

    def coordinates(self):
        return k.reshape(
            k.astype(self.kernel, dtype=self.dtype), shape=(*self.grid, *self.block_shape)
        )

    def matvec(self, x):
        return toeplitz_grid_apply(
            self.coordinates(), x, grid=self.grid, orientation=self.orientation, periodic=True
        )

    def norm_bound(self):
        return toeplitz_grid_frobenius(self.coordinates(), grid=self.grid, periodic=True)

    def norm_bounds(self):
        """Each lag entry is an entry of A, hence at most ‖A‖₂. Without this lower bound
        an accurate solve with an ill-conditioned matrix could not be recognized."""
        return NormBounds(lower=k.max(k.abs(self.kernel)), upper=self.norm_bound())

    def unitary_basis(self):
        """Scalar periodic grids share a tensor product of DFT bases."""
        if self.oriented_block_shape != (1, 1):
            return None
        return kron(*(dft(n).H for n in self.grid))

    def spectral_parts(self):
        values = toeplitz_grid_spectrum(
            self.coordinates(), grid=self.grid, orientation=self.orientation
        )
        return self.unitary_basis(), k.reshape(values, shape=(prod(self.grid),))

    def sum_parts(self, a):
        """The leaf equal to a sum this leaf is a term of, and the size of the terms."""
        if not same_grid(a.terms):
            return None
        lags, magnitude = lag_sum(a)
        return BCCB(k.reshape(lags, shape=self.grid)), magnitude


@dataclass(frozen=True, repr=False, eq=False)
class BlockCirculant(BCCB):
    """A multilevel circulant with a matrix at each modular lag."""

    @property
    def grid(self):
        return tuple(self.kernel.shape[:-2])

    @property
    def block_shape(self):
        return tuple(self.kernel.shape[-2:])


@dataclass(frozen=True, repr=False, eq=False)
class SummedBlockCirculant(BlockCirculant):
    """A block circulant sum whose terms may have cancelled.

    `magnitude` is the sum of the largest entries of the weighted terms. The entries of
    the sum carry rounding errors relative to it, however small the sum itself is.
    """

    magnitude: Array


def same_grid(parts):
    """On a common grid, equal operator shapes imply equal oriented block shapes."""
    first = next((a for a in parts if isinstance(a, BCCB)), None)
    return first is not None and all(
        a.shape == first.shape
        and (isinstance(a, Identity) or (isinstance(a, BCCB) and a.grid == first.grid))
        for a in parts
    )


def lag_sum(a):
    """The lag blocks of a sum, and the sum of the largest entries of its terms.

    Adding lags keeps an exact cancellation exact. Adding spectra would leave the
    rounding error of a transform, which can pass for a small positive spectrum.
    """
    first = next(term for term in a.terms if isinstance(term, BCCB))
    n, b = prod(first.grid), first.oriented_block_shape[0]
    lags, magnitudes = [], []
    for weight, term in zip(a.weights, a.terms, strict=True):
        if isinstance(term, Identity):
            # The identity has the block I at lag zero and no other lag.
            values = k.pad(k.eye(first.kernel, n=b, dtype=a.dtype)[None], after=n - 1)
            values = weight * k.reshape(values, shape=(*first.grid, b, b))
        else:
            values = weight * k.astype(
                _oriented_lags(k, term.coordinates(), term.grid, term.orientation, True),
                dtype=a.dtype,
            )
        size = k.max(k.abs(values))
        if isinstance(term, SummedBlockCirculant):
            size = k.maximum(size, k.abs(weight * term.magnitude))
        lags.append(values)
        magnitudes.append(size)
    return reduce(add, lags), reduce(add, magnitudes)


@dataclass(frozen=True, repr=False, eq=False)
class BTTB(Leaf):
    """A scalar multilevel Toeplitz matrix with centered signed-lag storage."""

    _serializable: ClassVar[bool] = True
    kernel: Array
    grid: tuple[int, ...] = static()

    @property
    def oriented_block_shape(self):
        return self._size(self.block_shape)

    @property
    def block_shape(self):
        return 1, 1

    @property
    def dtype(self):
        return working_dtype(canonical_dtype(self.kernel))

    @property
    def shape(self):
        return (prod(self.grid),) * 2

    def coordinates(self):
        return k.reshape(k.astype(self.kernel, dtype=self.dtype), shape=(*self.kernel.shape, 1, 1))

    def matvec(self, x):
        return toeplitz_grid_apply(
            self.coordinates(), x, grid=self.grid, orientation=self.orientation, periodic=False
        )

    def norm_bound(self):
        return toeplitz_grid_frobenius(self.coordinates(), grid=self.grid, periodic=False)


@dataclass(frozen=True, repr=False, eq=False)
class BlockToeplitz(Leaf):
    """One-dimensional Toeplitz blocks, including rectangular blocks.

    The first row's zero block is ignored. If omitted, upper blocks are the
    adjoints of lower blocks; the zero block must still be promised Hermitian.
    """

    _serializable: ClassVar[bool] = True
    column: Array
    row: Array | None

    @property
    def grid(self):
        return (self.column.shape[0],)

    @property
    def oriented_block_shape(self):
        return self._size(self.block_shape)

    @property
    def block_shape(self):
        return tuple(self.column.shape[1:])

    @property
    def shape(self):
        n = self.grid[0]
        r, c = self.oriented_block_shape
        return n * r, n * c

    @property
    def dtype(self):
        return working_dtype(
            canonical_dtype(self.column),
            canonical_dtype(self.row if self.row is not None else self.column),
        )

    def coordinates(self):
        column = k.astype(self.column, dtype=self.dtype)
        if self.row is None:
            # transpose reverses all axes; reshape a stack of individual blocks.
            row = k.map(lambda block: k.conj(k.transpose(block)), column, count=self.grid[0])
        else:
            row = k.astype(self.row, dtype=self.dtype)
        return k.concatenate((k.flip(row[1:]), column))

    def matvec(self, x):
        return toeplitz_grid_apply(
            self.coordinates(), x, grid=self.grid, orientation=self.orientation, periodic=False
        )

    def norm_bound(self):
        return toeplitz_grid_frobenius(self.coordinates(), grid=self.grid, periodic=False)


def bccb(kernel, *properties: Property) -> BCCB:
    """Build a scalar BCCB; each kernel axis specifies one periodic grid dimension."""
    if isinstance(kernel, Property):
        raise TypeError("kernel must be an array, got a Property")
    kernel = array_input(kernel, len(kernel.shape))
    if not kernel.shape or any(n < 1 for n in kernel.shape):
        raise ValueError("BCCB requires nonempty grid axes")
    return assume(BCCB(kernel), *properties)


def block_circulant(kernel, *properties: Property) -> BlockCirculant:
    """Build a block circulant from ``grid + (rows, columns)`` modular storage."""
    if isinstance(kernel, Property):
        raise TypeError("kernel must be an array, got a Property")
    kernel = array_input(kernel, len(kernel.shape))
    if len(kernel.shape) < 3 or any(n < 1 for n in kernel.shape):
        raise ValueError("block circulant storage needs grid axes and two nonempty block axes")
    return assume(BlockCirculant(kernel), *properties)


def bttb(kernel, *properties: Property, shape) -> BTTB:
    """Build an ND Toeplitz matrix from a kernel of shape ``tuple(2*n-1 for n in shape)``."""
    grid = tuple(shape)
    kernel = array_input(kernel, len(grid))
    if not grid or any(not isinstance(n, int) or n < 1 for n in grid):
        raise ValueError("BTTB shape must contain positive integer grid sizes")
    if tuple(kernel.shape) != tuple(2 * n - 1 for n in grid):
        raise ValueError("BTTB signed-lag kernel must have size 2*n-1 along each axis")
    return assume(BTTB(kernel, grid), *properties)


def block_toeplitz(column, *properties: Property, row=None) -> BlockToeplitz:
    """Build Toeplitz blocks; omission of the first row requires square blocks."""
    column = array_input(column, 3)
    row = None if row is None else array_input(row, 3)
    if any(n < 1 for n in column.shape) or (row is not None and row.shape != column.shape):
        raise ValueError("block Toeplitz rows and columns need matching nonempty block storage")
    if row is None and column.shape[1] != column.shape[2]:
        raise ValueError("rectangular blocks require an explicit first row")
    op = BlockToeplitz(column, row)
    if hermitian in properties and op.dtype.kind != "c":
        properties = (*properties, symmetric)
    return assume(op, *properties)


register_kinds()
