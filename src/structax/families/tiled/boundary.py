"""Even-kernel convolution on reflected and odd-extended grids."""

from dataclasses import dataclass
from math import prod, sqrt
from typing import ClassVar

from ... import kernels
from ...backends import arithmetic_dtype, register_kinds, working_dtype
from ...errors import Unsupported
from ...fields import static
from ...ir import ask, guard, require
from ...operators import (
    DCT,
    DFT,
    DST,
    Array,
    Diagonal,
    Inverse,
    Kronecker,
    Leaf,
    Product,
    dct,
    diag,
    dst,
    kron,
    same,
)
from ...queries import DiagonalEntries, apply
from ...result import Status
from ...rules import forms
from ...rules.core import factorization, reduction


@dataclass(frozen=True, repr=False, eq=False)
class BoundaryConvolution(Leaf):
    """Axis-even odd-length taps on a reflected or odd-extended grid.

    Reflection is about the outside cell faces (-1/2 and n-1/2). Dirichlet
    extension is odd about the exterior zero nodes (-1 and n), with period
    2(n+1); it is not zero padding for stencils wider than three taps.
    """

    _serializable: ClassVar[bool] = True
    kernel: Array
    grid: tuple[int, ...] = static()
    boundary: str = static()

    @property
    def shape(self):
        n = prod(self.grid)
        return n, n

    @property
    def dtype(self):
        return working_dtype(arithmetic_dtype(self.kernel))

    def norm_bound(self):
        return kernels.sum(kernels.abs(self.kernel))

    def unitary_basis(self):
        """The fixed cosine or sine basis of the boundary extension."""
        return kron(*(dct(n).H if self.boundary == "reflect" else dst(n) for n in self.grid))

    def spectral_parts(self):
        taps = tuple(map(int, self.kernel.shape))
        finite = kernels.isfinite(self.kernel)
        symmetric = kernels.all(kernels.ones((), dtype=bool, like=self.kernel))
        for axis in range(len(taps)):
            reflected = kernels.flip(self.kernel, axis=axis)
            symmetric &= kernels.all(
                kernels.where(
                    finite & kernels.isfinite(reflected), kernels.eq(self.kernel, reflected), True
                )
            )
        weights = guard(
            kernels.astype(self.kernel, dtype=self.dtype),
            require(kernels.all(finite)),
            require(symmetric, Status.VIOLATED),
        )
        periodic = tuple(2 * (n + int(self.boundary == "dirichlet")) for n in self.grid)
        coordinates = kernels.grid_coordinates(kernels.arange(weights, n=prod(taps)), taps)
        index = 0
        for c, k, width in zip(coordinates, taps, periodic, strict=True):
            # grid_coordinates implements positive modular reduction, also for wide taps.
            (c,) = kernels.grid_coordinates(c - k // 2, (width,))
            index = index * width + c
        column = kernels.scatter_add(
            kernels.reshape(weights, shape=(prod(taps),)), index, n=prod(periodic)
        )
        column = kernels.reshape(column, shape=periodic)

        def transform(x):
            for axis in range(len(periodic)):
                x = kernels.fft(x, axis=axis)
            return kernels.real(x) * sqrt(prod(periodic))

        values = transform(kernels.real(column))
        if self.dtype.kind == "c":
            values = values + 1j * transform(kernels.imag(column))
        start = int(self.boundary == "dirichlet")
        values = values[tuple(slice(start, start + n) for n in self.grid)]
        if self.orientation in ("conjugate", "adjoint"):
            values = kernels.conj(values)
        return self.unitary_basis(), kernels.reshape(values, shape=(prod(self.grid),))

    def matvec(self, x):
        basis, values = self.spectral_parts()
        return basis.matvec(diag(values).matvec(basis.H.matvec(x)))


@factorization(
    forms.eigen,
    proof="Structax.Boundary.spectral_form",
    reference="G. Strang, The Discrete DCT Transform, SIAM Review 41 (1999), "
    "https://doi.org/10.1137/S0036144598336745",
)
def boundary_convolution_eigen(a: BoundaryConvolution):
    """An axis-even stencil acts diagonally on its cosine or sine modes."""
    basis, values = a.spectral_parts()
    return basis @ diag(values) @ basis.H


def _sandwich(a):
    if len(a.factors) != 3:
        return None
    basis, middle, dual = a.factors
    axes = basis.factors if isinstance(basis, Kronecker) else (basis,)
    if not same(basis.H, dual) or not all(
        isinstance(axis, (DST, DFT))
        or isinstance(axis, DCT)
        and axis.orientation in ("adjoint", "transpose")
        for axis in axes
    ):
        return None
    if not (
        isinstance(middle, Diagonal)
        or isinstance(middle, Inverse)
        and isinstance(middle.operand, Diagonal)
    ):
        return None
    return axes, middle


def _squared_axis(x, axis, transform):
    x = kernels.moveaxis(x, source=axis, destination=0)
    shape = x.shape
    n = int(shape[0])
    x = kernels.reshape(x, shape=(n, prod(shape[1:])))
    total = kernels.sum(x, axis=0)
    if isinstance(transform, DFT):
        result = kernels.broadcast_to(total / n, shape=x.shape)
    elif isinstance(transform, DST):
        padded = kernels.concatenate((kernels.zeros((1, x.shape[1]), dtype=x.dtype, like=x), x))
        cosine_sum = (kernels.fft(padded) + kernels.fft(padded, inverse=True)) * (sqrt(n + 1) / 2)
        result = (total - cosine_sum[1:]) / (n + 1)
    else:
        padded = kernels.pad(x, after=n)
        cosine_sum = (kernels.fft(padded) + kernels.fft(padded, inverse=True)) * (sqrt(2 * n) / 2)
        result = (total + cosine_sum[1::2] - x[0]) / n
    if x.dtype.kind != "c":
        result = kernels.real(result)
    result = kernels.astype(result, dtype=x.dtype)
    return kernels.moveaxis(kernels.reshape(result, shape=shape), source=0, destination=axis)


@reduction(
    DiagonalEntries,
    where=lambda a: _sandwich(a) is not None and not _fourier_sandwich(a),
    proof="Structax.Boundary.diagonal_sandwich",
)
def diagonal_boundary_sandwich(a: Product, offset: int):
    """Apply squared sine/cosine basis entries by FFTs to the spectral diagonal."""
    return _diagonal_sandwich(a, offset)


def _fourier_sandwich(a):
    parts = _sandwich(a)
    return parts is not None and any(isinstance(axis, DFT) for axis in parts[0])


@reduction(
    DiagonalEntries,
    where=_fourier_sandwich,
    proof="Structax.SpectralDeriv.diagonal_sandwich",
)
def diagonal_transform_sandwich(a: Product, offset: int):
    """Contract squared moduli of mixed DFT, sine and cosine tensor modes."""
    return _diagonal_sandwich(a, offset)


def _diagonal_sandwich(a, offset):
    if offset:
        raise Unsupported("the squared transform computes the main diagonal")
    axes, middle = _sandwich(a)
    values = ask(apply(middle, kernels.ones((a.shape[0],), dtype=a.dtype)))
    shape = tuple(int(axis.n) for axis in axes)
    values = kernels.reshape(values, shape=shape)
    for i, transform in enumerate(axes):
        values = _squared_axis(values, i, transform)
    return kernels.reshape(values, shape=(a.shape[0],))


rules = (boundary_convolution_eigen, diagonal_boundary_sandwich, diagonal_transform_sandwich)
register_kinds()
