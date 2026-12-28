"""One Cholesky factor per frequency block of a Hermitian positive definite circulant.

The DFT makes a block circulant matrix A block diagonal. With Âₖ = Lₖ Lₖᴴ at every
frequency, the block circulant matrix R whose frequency blocks are Lₖ satisfies
A = R Rᴴ. One factorization of the blocks then answers solves, determinants, samples
and inverse entries. A real A has conjugate blocks at opposite frequencies, so R is
real as well.
"""

from dataclasses import dataclass
from math import prod
from typing import ClassVar

import numpy as np

from ... import kernels
from ...backends import canonical_dtype
from ...backends.base import array_namespace
from ...backends.operations import Operations
from ...fields import static
from ...kernels.cost import Poly
from ...kernels.declare import composite_kernel
from ...kernels.library import Kernels
from ...operators import Array, Leaf
from ...operators.capabilities import is_directly_solvable
from ...operators.expressions import column_norm_product
from .convolution import _fft_work, _grid_fft, _oriented_lags, _swap_block_axes


def _adjoint(k, blocks):
    return _swap_block_axes(k, k.conj(blocks))


def _lags(k, values, grid, real):
    lags = _grid_fft(k, values, grid, inverse=True) / prod(grid) ** 0.5
    return k.real(lags) if real else lags


def _dtype(array, real):
    return np.empty((), dtype=canonical_dtype(array)).real.dtype if real else canonical_dtype(array)


def _substitute(k, lower, y, *, adjoint=False):
    """Solve L x = y or Lᴴ x = y in every block, one block row at a time."""
    b = int(lower.shape[-1])
    rows = [None] * b
    for i in reversed(range(b)) if adjoint else range(b):
        row = y[..., i : i + 1, :]
        known = rows[i + 1 :] if adjoint else rows[:i]
        if known:
            if adjoint:
                weights = _adjoint(k, lower[..., i + 1 :, i : i + 1])
            else:
                weights = lower[..., i : i + 1, :i]
            row = row - weights @ k.concatenate(tuple(known), axis=-2)
        rows[i] = row / k.real(lower[..., i : i + 1, i : i + 1])
    return k.concatenate(tuple(rows), axis=-2)


def _identity_blocks(k, blocks):
    eye = k.eye(blocks, n=blocks.shape[-1], dtype=k.dtype_of(blocks.dtype))
    return k.broadcast_to(eye, shape=tuple(blocks.shape))


def _inverse_gram(k, lower):
    inverse = _substitute(k, lower, _identity_blocks(k, lower))
    return _adjoint(k, inverse) @ inverse


@composite_kernel(
    result=lambda h, magnitude=None, **_: (
        (h.shape, "complex"),
        ((), np.bool_),
        ((), np.bool_),
        ((), np.bool_),
    ),
    flops=lambda h, magnitude=None, *, grid, **kw: (
        _fft_work(h, grid=grid, **kw) + prod(grid) * (3 * h.shape[-1] ** 3 + 20 * h.shape[-1] ** 2)
    ),
    memory=lambda h, magnitude=None, **_: 8 * prod(h.shape),
    kind="factorization",
)
def block_circulant_cholesky(h, magnitude=None, *, grid, orientation, backend):
    """Factor the DFT blocks Âₖ = Lₖ Lₖᴴ.

    Returns Lₖ, whether the lags are Hermitian, whether a finite block has no
    Cholesky factor, and whether λmin(A) exceeds the rounding error of λmax(A).
    When the lags are a sum that may have cancelled, `magnitude` is the size of its
    terms, and λmin(A) must exceed their rounding error as well.
    """
    grid = tuple(map(int, grid))
    k = Operations(backend.kernels)
    xp = array_namespace(h)
    b = h.shape[-1]
    n = prod(grid) * b
    tolerance = 8 * n * float(np.finfo(k.dtype_of(h.dtype)).eps)
    finite = k.all(k.isfinite(h))
    # Each pair is compared on the scale of its own output channels, so one large
    # channel cannot hide a skew part of a small one.
    reflected = _oriented_lags(k, h, grid, "adjoint", True)
    zero = h[(0,) * len(grid)]
    roots = k.sqrt(k.concatenate(tuple(k.abs(zero[j : j + 1, j]) for j in range(b))))
    scale = k.maximum(k.maximum(k.abs(h), k.abs(reflected)), roots[:, None] * roots[None, :])
    hermitian = k.all(k.abs(h - reflected) <= tolerance * scale)
    h = _oriented_lags(k, (h + reflected) / 2, grid, orientation, True)
    values = _grid_fft(k, h, grid) * prod(grid) ** 0.5
    values = (values + _adjoint(k, values)) / 2
    eye = _identity_blocks(k, values)
    lower = k.cholesky(k.where(finite, values, eye))
    factored = k.all(k.isfinite(lower))
    lower = k.where(factored, lower, eye)
    inverse = _substitute(k, lower, eye)
    # These bound λmax and 1/λmin from above, up to a factor b. The first avoids squares,
    # which underflow for small matrices and would hide their conditioning.
    largest = b * k.max(k.abs(values))
    if magnitude is not None:
        largest = k.maximum(largest, magnitude)
        finite = finite & k.isfinite(magnitude)
    smallest = k.max(xp.sum(k.abs(inverse) ** 2, axis=(-2, -1)))
    resolved = finite & (tolerance * largest * smallest < 1)
    return lower, hermitian | ~finite, finite & ~factored, resolved


@composite_kernel(
    result=lambda lower, rhs, *, real, **_: (
        rhs.shape,
        np.result_type(_dtype(lower, real), canonical_dtype(rhs)),
    ),
    flops=lambda lower, rhs, *, grid, sweep, **_: (
        20 * prod(rhs.shape) * (1 + Poly.log2(prod(grid)))
        + (8 if sweep == "solve_gram" else 4) * prod(lower.shape) * prod(rhs.shape[1:])
    ),
    memory=lambda lower, rhs, **_: 4 * prod(rhs.shape),
)
def block_circulant_sweep(lower, rhs, *, grid, orientation, real, sweep, backend):
    """Act with the blocks Lₖ between one FFT pair: as R, as R⁻¹ or as (R Rᴴ)⁻¹."""
    grid = tuple(map(int, grid))
    k = Operations(backend.kernels)
    # conj(R) x = conj(R conj(x)), and likewise for the transpose and the adjoint.
    conjugate = orientation in ("conjugate", "transpose")
    adjoint = orientation in ("adjoint", "transpose")
    x = k.conj(rhs) if conjugate else rhs
    x = x.reshape((*grid, lower.shape[-1], 1 if rhs.ndim == 1 else rhs.shape[1]))
    x = _grid_fft(k, x, grid)
    if sweep == "apply":
        x = (_adjoint(k, lower) if adjoint else lower) @ x
    elif sweep == "solve":
        x = _substitute(k, lower, x, adjoint=adjoint)
    else:
        x = _substitute(k, lower, _substitute(k, lower, x), adjoint=True)
    out = _grid_fft(k, x, grid, inverse=True).reshape(rhs.shape)
    if conjugate:
        out = k.conj(out)
    if real and k.dtype_of(rhs.dtype).kind != "c":
        out = k.real(out)
    return out


@composite_kernel(
    result=lambda lower, *, real, **_: (lower.shape, _dtype(lower, real)),
    flops=lambda lower, *, grid, **_: (
        _fft_work(lower, grid=grid) + 10 * prod(grid) * lower.shape[-1] ** 3
    ),
    memory=lambda lower, **_: 4 * prod(lower.shape),
)
def block_circulant_inverse_lags(lower, *, grid, real, backend):
    """The lag blocks of A⁻¹ from the blocks Lₖ."""
    grid = tuple(map(int, grid))
    k = Operations(backend.kernels)
    return _lags(k, _inverse_gram(k, lower), grid, real)


@composite_kernel(
    result=lambda lower, h, *, real, **_: (
        lower.shape,
        np.result_type(_dtype(lower, real), canonical_dtype(h)),
    ),
    flops=lambda lower, h, *, grid, **_: (
        2 * _fft_work(lower, grid=grid) + 26 * prod(grid) * lower.shape[-1] ** 3
    ),
    memory=lambda lower, h, **_: 8 * prod(lower.shape),
)
def block_circulant_inverse_variation(lower, h, *, grid, orientation, real, backend):
    """The lag blocks of A⁻¹ H A⁻¹ for a block circulant H with lags h."""
    grid = tuple(map(int, grid))
    k = Operations(backend.kernels)
    blocks = _inverse_gram(k, lower)
    varied = _grid_fft(k, _oriented_lags(k, h, grid, orientation, True), grid)
    varied = varied * prod(grid) ** 0.5
    real = real and k.dtype_of(h.dtype).kind != "c"
    return _lags(k, blocks @ varied @ blocks, grid, real)


KERNELS = Kernels(
    block_circulant_cholesky,
    block_circulant_sweep,
    block_circulant_inverse_lags,
    block_circulant_inverse_variation,
)
block_circulant_cholesky = KERNELS.entry(block_circulant_cholesky)
block_circulant_sweep = KERNELS.entry(block_circulant_sweep)
block_circulant_inverse_lags = KERNELS.entry(block_circulant_inverse_lags)
block_circulant_inverse_variation = KERNELS.entry(block_circulant_inverse_variation)


@dataclass(frozen=True, repr=False, eq=False)
class BlockCirculantRoot(Leaf):
    """The block circulant R with A = R Rᴴ and lower triangular frequency blocks.

    `factor` holds the blocks Lₖ on the frequency grid. `real_valued` says that R maps
    real vectors to real vectors.
    """

    _serializable: ClassVar[bool] = True
    factor: Array
    real_valued: bool = static()

    @property
    def grid(self):
        return tuple(self.factor.shape[:-2])

    @property
    def oriented_block_shape(self):
        return self._size(self.factor.shape[-2:])

    @property
    def shape(self):
        return tuple(prod(self.grid) * size for size in self.oriented_block_shape)

    @property
    def dtype(self):
        return _dtype(self.factor, self.real_valued)

    def _sweep(self, x, sweep):
        return block_circulant_sweep(
            self.factor,
            x,
            grid=self.grid,
            orientation=self.orientation,
            real=self.real_valued,
            sweep=sweep,
        )

    def matvec(self, x):
        return self._sweep(x, "apply")

    def solve(self, x):
        """R⁻¹ x in the orientation of this leaf."""
        return self._sweep(x, "solve")

    def solve_gram(self, x):
        """(R Rᴴ)⁻¹ x with both substitutions inside one FFT pair."""
        return self._sweep(x, "solve_gram")

    def log_pivots(self):
        """log |det R|, from the positive diagonals of the triangular blocks."""
        b = self.factor.shape[-1]
        blocks = kernels.reshape(self.factor, shape=(prod(self.grid), b, b))
        return sum(kernels.sum(kernels.log(kernels.real(blocks[:, j, j]))) for j in range(int(b)))

    def norm_bound(self):
        b = self.factor.shape[-1]
        blocks = kernels.reshape(self.factor, shape=(prod(self.grid), b * b))
        return kernels.max(column_norm_product((blocks.T,)))


@is_directly_solvable.register
def _root_solve(op: BlockCirculantRoot) -> bool:
    return True
