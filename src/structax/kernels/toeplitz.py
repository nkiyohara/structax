"""Costed instructions for Toeplitz recurrences and multilevel FFTs."""

from math import prod

import numpy as np

from ..backends import working_dtype
from .cost import Poly
from .declare import kernel


def _fft_work(h, *, grid, **_):
    n = prod(grid)
    return 10 * n * prod(h.shape[-2:]) * (1 + Poly.log2(n))


def _block_work(h, *, grid, **kwargs):
    return _fft_work(h, grid=grid, **kwargs) + 20 * prod(grid) * h.shape[-1] ** 3


def _action_shape(h, rhs, *, grid, orientation, **_):
    rows = h.shape[-1] if orientation in ("transpose", "adjoint") else h.shape[-2]
    return (prod(grid) * rows, *rhs.shape[1:]), working_dtype(h.dtype, rhs.dtype)


def _action_work(h, rhs, *, grid, periodic=True, **kwargs):
    grid = grid if periodic else tuple(2 * n for n in grid)
    width = rhs.shape[1] if len(rhs.shape) == 2 else 1
    return _fft_work(h, grid=grid, **kwargs) * (1 + width)


@kernel(
    result=_action_shape,
    flops=_action_work,
    memory=lambda h, rhs, *, grid, **_: (
        8
        * prod(2 * n for n in grid)
        * (prod(h.shape[-2:]) + sum(h.shape[-2:]) * prod(rhs.shape[1:]))
    ),
)
def toeplitz_grid_apply(h, rhs, *, grid, orientation, periodic):
    """Apply a periodic or zero-padded multilevel block convolution."""


@kernel(
    result=lambda h, *, orientation, **_: (
        (
            *h.shape[:-2],
            *(h.shape[-2:][::-1] if orientation in ("transpose", "adjoint") else h.shape[-2:]),
        ),
        "complex",
    ),
    flops=_fft_work,
)
def toeplitz_grid_spectrum(h, *, grid, orientation):
    """Return the unnormalized Fourier blocks."""


@kernel(
    result=lambda h, rhs, **kw: (_action_shape(h, rhs, **kw), ((), np.bool_)),
    flops=lambda h, rhs, **kw: _block_work(h, **kw) + _action_work(h, rhs, **kw),
    memory=lambda h, rhs, **_: 8 * prod(h.shape) + 4 * prod(rhs.shape),
)
def toeplitz_grid_solve(h, rhs, *, grid, orientation):
    """Solve independent frequency blocks, checking finite nonsingular factors."""


@kernel(
    result=lambda h, *, grid, **_: (((prod(grid) * h.shape[-1],), h.dtype), ((), np.bool_)),
    flops=_block_work,
    memory=lambda h, **_: 8 * prod(h.shape),
)
def toeplitz_grid_inverse_diagonal(h, *, grid, orientation):
    """Average the diagonals of the inverse Fourier blocks."""


@kernel(
    result=lambda h, **_: (((), h.dtype), ((), "real")),
    flops=_block_work,
    memory=lambda h, **_: 8 * prod(h.shape),
)
def toeplitz_grid_slogdet(h, *, grid, orientation):
    """Multiply block determinant phases and add log magnitudes."""


@kernel(
    result=lambda h, *, grid, singular, hermitian, **_: (
        (
            (prod(grid) * min(h.shape[-2:], key=int) if singular else prod(grid) * h.shape[-1],),
            "real" if singular or hermitian else "complex",
        ),
        ((), np.bool_),
    ),
    flops=_block_work,
    memory=lambda h, **_: 8 * prod(h.shape),
)
def toeplitz_grid_values(h, *, grid, orientation, singular, hermitian):
    """Sorted eigenvalues or singular values of independent Fourier blocks."""


@kernel(
    result=lambda h, noise, **_: (
        (noise.shape, noise.dtype),
        ((), np.bool_),
        ((), np.bool_),
        ((), np.bool_),
    ),
    flops=lambda h, noise, **kw: _block_work(h, **kw) + _action_work(h, noise, **kw),
    memory=lambda h, noise, **_: 8 * prod(h.shape) + 4 * prod(noise.shape),
)
def toeplitz_grid_sample(h, noise, *, grid, orientation, inverse):
    """Apply a checked Hermitian Fourier square root to standard normal noise."""


def _diagonal_shape(h, *, grid, orientation, offset, **_):
    r, c = h.shape[-2:]
    if orientation in ("transpose", "adjoint"):
        r, c = c, r
    n = prod(grid)
    return (max(0, min(n * r - max(0, -offset), n * c - max(0, offset))),), h.dtype


@kernel(result=_diagonal_shape, flops=lambda h, **kw: 2 * prod(_diagonal_shape(h, **kw)[0]))
def toeplitz_grid_diagonal(h, *, grid, orientation, periodic, offset):
    """Read the requested entries directly from lag storage."""


@kernel(result=lambda h, **_: ((), "real"), flops=lambda h, **_: 6 * prod(h.shape))
def toeplitz_grid_frobenius(h, *, grid, periodic):
    """Weight squared lag magnitudes by their occurrence counts."""


@kernel(
    result=lambda h, *, grid, **_: ((*grid, *h.shape[-2:]), h.dtype),
    flops=lambda h, **_: 8 * prod(h.shape),
    memory=lambda h, **_: 3 * prod(h.shape),
)
def toeplitz_grid_precondition(h, *, grid, method):
    """Chan averaging or Strang truncation of signed lag coordinates."""


@kernel(
    result=lambda first, last: ((first.shape, first.dtype), ((), np.bool_)),
    flops=lambda first, last: 8 * first.shape[0],
    memory=lambda first, last: 5 * first.shape[0],
)
def toeplitz_gs_diagonal(first, last):
    """Linear-time Gohberg–Semencul diagonal from the first and last inverse columns."""


@kernel(
    result=lambda column, noise, **_: ((noise.shape, noise.dtype), ((), np.bool_), ((), np.bool_)),
    flops=lambda column, noise, **_: 12 * column.shape[0] ** 2 * (1 + prod(noise.shape[1:])),
    memory=lambda column, noise, **_: 8 * (column.shape[0] + prod(noise.shape)),
)
def toeplitz_innovations(column, noise, *, inverse):
    """Apply an exact innovations covariance or precision root in quadratic time."""
