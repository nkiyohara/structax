"""Coordinate transformations, exact innovations, and explicit FFT embeddings.

Default sampling uses an O(n²) innovations recurrence, without forming an n by n
root. A circulant embedding is an explicit method: its spectrum is checked at
runtime and an indefinite embedding returns VIOLATED, without selecting a different
algorithm from the values. Inverse samples use the adjoint whitening root; cropping
an inverse embedding would give the wrong covariance.
"""

from math import prod
from typing import Literal

import numpy as np

from ... import kernels as k
from ...backends import register_kinds
from ...backends.base import array_namespace
from ...backends.operations import Operations
from ...calculus.differentials import generator_products
from ...kernels.declare import composite_kernel
from ...kernels.library import Kernels
from ...operators import Operator, Toeplitz
from ...properties import hermitian, implied, positive_definite, positive_semidefinite, symmetric
from .convolution import (
    _action_shape,
    _action_work,
    _fft_work,
    _grid_fft,
    _oriented_lags,
    _spectrum,
    _swap_block_axes,
)
from .operators import BCCB, BTTB, BlockCirculant, BlockToeplitz


def _inverse_blocks(k, values):
    eye = k.eye(values, n=values.shape[-1], dtype=k.dtype_of(values.dtype))
    eye = k.broadcast_to(eye, shape=tuple(values.shape))
    return k.solve_checked(values, eye)


def _hermitian_blocks(k, values, dtype):
    scale = k.maximum(k.max(k.abs(values)), 1)
    tolerance = 32 * np.finfo(dtype).eps * scale
    return k.all(k.abs(values - _swap_block_axes(k, k.conj(values))) <= tolerance)


def _block_work(h, *, grid, **kwargs):
    return _fft_work(h, grid=grid, **kwargs) + 20 * prod(grid) * h.shape[-1] ** 3


@composite_kernel(
    result=lambda h, rhs, **kw: (_action_shape(h, rhs, **kw), ((), np.bool_)),
    flops=lambda h, rhs, **kw: _block_work(h, **kw) + _action_work(h, rhs, **kw),
    memory=lambda h, rhs, **_: 8 * prod(h.shape) + 4 * prod(rhs.shape),
)
def toeplitz_grid_solve(h, rhs, *, grid, orientation, backend):
    """Solve independent frequency blocks, checking finite nonsingular factors."""
    grid = tuple(map(int, grid))
    k = Operations(backend.kernels)
    inverse, valid = _inverse_blocks(k, _spectrum(k, h, grid, orientation))
    x = rhs.reshape((*grid, inverse.shape[-1], 1 if rhs.ndim == 1 else rhs.shape[1]))
    out = _grid_fft(k, inverse @ _grid_fft(k, x, grid), grid, inverse=True)
    out = out.reshape(rhs.shape)
    if k.dtype_of(h.dtype).kind != "c" and k.dtype_of(rhs.dtype).kind != "c":
        out = k.real(out)
    return out, valid & k.all(k.isfinite(out))


@composite_kernel(
    result=lambda h, *, grid, **_: (((prod(grid) * h.shape[-1],), h.dtype), ((), np.bool_)),
    flops=_block_work,
    memory=lambda h, **_: 8 * prod(h.shape),
)
def toeplitz_grid_inverse_diagonal(h, *, grid, orientation, backend):
    """Average the diagonals of the inverse DFT blocks."""
    grid = tuple(map(int, grid))
    k = Operations(backend.kernels)
    values, valid = _inverse_blocks(k, _spectrum(k, h, grid, orientation))
    n = prod(grid)
    b = values.shape[-1]
    values = values.reshape((n, b, b))
    diagonal = k.concatenate(tuple(k.sum(values[:, j, j])[None] / n for j in range(b)))
    result = k.concatenate((diagonal,) * n)
    return (k.real(result) if k.dtype_of(h.dtype).kind != "c" else result), valid


@composite_kernel(
    result=lambda h, **_: (((), h.dtype), ((), "real")),
    flops=_block_work,
    memory=lambda h, **_: 8 * prod(h.shape),
)
def toeplitz_grid_slogdet(h, *, grid, orientation, backend):
    """Multiply block determinant phases and add log magnitudes."""
    k = Operations(backend.kernels)
    values = _spectrum(k, h, tuple(map(int, grid)), orientation)
    phase, magnitude = k.slogdet(values)
    phase = k.prod(phase.reshape((-1,)))
    if k.dtype_of(h.dtype).kind != "c":
        phase = k.real(phase)
    return phase, k.sum(magnitude)


@composite_kernel(
    version=2,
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
def toeplitz_grid_values(h, *, grid, orientation, singular, hermitian, which=None, backend):
    """Sorted eigenvalues or singular values of independent DFT blocks."""
    k = Operations(backend.kernels)
    values = _spectrum(k, h, tuple(map(int, grid)), orientation)
    xp = array_namespace(h)
    valid = k.all(k.isfinite(values))
    if singular:
        result = xp.linalg.svdvals(values)
        result = k.flip(k.sort(result.reshape((-1,))))
    elif hermitian:
        valid = valid & _hermitian_blocks(k, values, k.dtype_of(h.dtype))
        result = k.sort(xp.linalg.eigvalsh(values).reshape((-1,)))
        if which == "largest":
            result = k.flip(result)
    else:
        result = xp.linalg.eigvals(values).reshape((-1,))
        # Only the primary magnitude key changes direction for the low end.
        for key, descending in ((k.imag, True), (k.real, True), (k.abs, which != "smallest")):
            result = k.gather(result, xp.argsort(key(result), descending=descending, stable=True))
    return result, valid


@composite_kernel(
    result=lambda h, noise, **_: (
        (noise.shape, noise.dtype),
        ((), np.bool_),
        ((), np.bool_),
        ((), np.bool_),
    ),
    flops=lambda h, noise, **kw: _block_work(h, **kw) + _action_work(h, noise, **kw),
    memory=lambda h, noise, **_: 8 * prod(h.shape) + 4 * prod(noise.shape),
)
def toeplitz_grid_sample(h, noise, *, grid, orientation, inverse, backend):
    """Apply a checked Hermitian DFT square root to standard normal noise."""
    grid = tuple(map(int, grid))
    k = Operations(backend.kernels)
    dtype = k.dtype_of(h.dtype)
    values = _spectrum(k, h, grid, orientation)
    xp = array_namespace(h)
    herm = _hermitian_blocks(k, values, dtype)
    eigenvalues, basis = xp.linalg.eigh(values)
    finite = k.isfinite(eigenvalues)
    refuted = xp.any(finite & (eigenvalues <= 0))
    resolved = k.all(finite)
    safe = k.where(eigenvalues > 0, eigenvalues, 1)
    roots = 1 / k.sqrt(safe) if inverse else k.sqrt(safe)
    root = (basis * roots[..., None, :]) @ _swap_block_axes(k, k.conj(basis))
    x = noise.reshape((*grid, h.shape[-1], 1 if noise.ndim == 1 else noise.shape[1]))
    out = _grid_fft(k, root @ _grid_fft(k, x, grid), grid, inverse=True)
    out = out.reshape(noise.shape)
    if dtype.kind != "c":
        out = k.real(out)
    return out, herm, refuted, resolved & k.all(k.isfinite(out))


def _diagonal_shape(h, *, grid, orientation, offset, **_):
    r, c = h.shape[-2:]
    if orientation in ("transpose", "adjoint"):
        r, c = c, r
    n = prod(grid)
    return (max(0, min(n * r - max(0, -offset), n * c - max(0, offset))),), h.dtype


@composite_kernel(
    result=_diagonal_shape, flops=lambda h, **kw: 2 * prod(_diagonal_shape(h, **kw)[0])
)
def toeplitz_grid_diagonal(h, *, grid, orientation, periodic, offset, backend):
    """Read the requested entries directly from lag storage."""
    grid = tuple(map(int, grid))
    k = Operations(backend.kernels)
    h = _oriented_lags(k, h, grid, orientation, periodic)
    r, c = h.shape[-2:]
    start_i, start_j = max(0, -offset), max(0, offset)
    length = max(0, min(prod(grid) * r - start_i, prod(grid) * c - start_j))
    i, j = np.arange(length) + start_i, np.arange(length) + start_j
    ic, jc = np.unravel_index(i // r, grid), np.unravel_index(j // c, grid)
    lag = tuple(
        (a - b) % n if periodic else a - b + n - 1 for a, b, n in zip(ic, jc, grid, strict=True)
    )
    indices = (*lag, i % r, j % c)
    indices = tuple(backend.place_indices(index, like=h) for index in indices)
    return h[indices]


@composite_kernel(
    result=lambda h, *, grid, **_: ((*grid, *h.shape[-2:]), h.dtype),
    flops=lambda h, **_: 8 * prod(h.shape),
    memory=lambda h, **_: 3 * prod(h.shape),
)
def toeplitz_grid_precondition(h, *, grid, method, backend):
    """Chan averaging or Strang truncation of signed lag coordinates."""
    k = Operations(backend.kernels)
    # Separable averaging of all signed representatives of each periodic lag.
    for axis, size in enumerate(grid):
        n = int(size)
        h = k.moveaxis(h, source=axis, destination=0)
        pieces = [h[n - 1 : n]]
        for j in range(1, n):
            positive = h[n - 1 + j : n + j]
            negative = h[j - 1 : j]
            if method == "chan":
                value = ((n - j) * positive + j * negative) / n
            elif 2 * j == n:
                value = (positive + negative) / 2
            else:
                value = positive if 2 * j < n else negative
            pieces.append(value)
        h = k.moveaxis(k.concatenate(pieces), source=0, destination=axis)
    return h


def _gs_length(first, offset):
    return first.shape[0] - abs(offset)


@composite_kernel(
    result=lambda first, last, *, offset=0: (
        ((_gs_length(first, offset),), first.dtype),
        ((), np.bool_),
    ),
    flops=lambda first, last, *, offset=0: 8 * _gs_length(first, offset),
    memory=lambda first, last, *, offset=0: 5 * _gs_length(first, offset),
    version=2,
)
def toeplitz_gs_diagonal(first, last, *, offset=0, backend):
    """Linear-time Gohberg–Semencul diagonal from the first and last inverse columns."""
    k = Operations(backend.kernels)
    xp = array_namespace(first)
    finite = k.all(k.isfinite(first)) & k.all(k.isfinite(last))
    # The formula is homogeneous of degree one. Normalize both inverse
    # columns before their quadratic products, then restore that scale.
    scale = k.maximum(k.max(k.abs(first)), k.max(k.abs(last)))
    scale = k.where(scale > 0, scale, 1)
    first, last = first / scale, last / scale
    cumulative = xp.cumsum(generator_products(k, first, last, offset), 0)
    # A zero endpoint can acquire roundoff in a DFT-based solve. Refuse an
    # endpoint indistinguishable from zero relative to its inverse column.
    eps = np.finfo(k.dtype_of(first.dtype)).eps
    threshold = 8 * first.shape[0] * eps * k.max(k.abs(first))
    pivot = k.abs(first[0]) > threshold
    result = (cumulative / k.where(pivot, first[0], 1)) * scale
    return result, pivot & finite & k.all(k.isfinite(result))


@composite_kernel(
    result=lambda column, noise, **_: ((noise.shape, noise.dtype), ((), np.bool_), ((), np.bool_)),
    flops=lambda column, noise, **_: 12 * column.shape[0] ** 2 * (1 + prod(noise.shape[1:])),
    memory=lambda column, noise, **_: 8 * (column.shape[0] + prod(noise.shape)),
)
def toeplitz_innovations(column, noise, *, inverse, backend):
    """Apply an exact innovations covariance or precision root in quadratic time."""
    k = Operations(backend.kernels)
    vector = noise.ndim == 1
    z = noise[:, None] if vector else noise
    prediction = column[:1] * 0 + 1
    variance = k.real(column[0])
    output = k.zeros(z.shape, dtype=k.dtype_of(z.dtype), like=z)
    refuted = k.isfinite(variance) & (variance <= 0)
    resolved = k.isfinite(variance)
    for i in range(column.shape[0]):
        if i:
            safe = k.where(variance > 0, variance, 1)
            gamma = -k.sum(column[1 : i + 1] * k.flip(prediction)) / safe
            prediction = k.concatenate((prediction, prediction[:1] * 0)) + gamma * k.concatenate(
                (prediction[:1] * 0, k.conj(k.flip(prediction)))
            )
            variance = variance * (1 - k.abs(gamma) ** 2)
            refuted = refuted | (k.isfinite(variance) & (variance <= 0))
            resolved = resolved & k.isfinite(variance)
        root = k.sqrt(k.where(variance > 0, variance, 1))
        if inverse:
            contribution = k.conj(k.flip(prediction))[:, None] * (z[i] / root)[None, :]
            output = k.concatenate((output[: i + 1] + contribution, output[i + 1 :]))
        else:
            value = root * z[i] - k.sum(prediction[1:, None] * k.flip(output[:i]), axis=0)
            output = k.concatenate((output[:i], value[None, :], output[i + 1 :]))
    out = output[:, 0] if vector else output
    return out, refuted, resolved & k.all(k.isfinite(out))


def toeplitz_coordinates(a: Toeplitz):
    """The full first column and row in the operator's orientation."""
    column = k.pad(k.astype(a.column, dtype=a.dtype), after=a.n - a.column.shape[0])
    row = (
        k.conj(column)
        if a.row is None
        else k.pad(k.astype(a.row, dtype=a.dtype), after=a.n - a.row.shape[0])
    )
    row = k.concatenate((column[:1], row[1:]))
    if a.orientation in ("transpose", "adjoint"):
        column, row = row, column
    if a.orientation in ("conjugate", "adjoint"):
        column, row = k.conj(column), k.conj(row)
    return column, row


def from_spectrum(values, a, *, dtype=None):
    """Recover a periodic kernel from unnormalized frequency blocks."""
    for axis in range(len(a.grid)):
        values = k.fft(values, axis=axis, inverse=True)
    values = values / int(prod(a.grid)) ** 0.5
    if (a.dtype if dtype is None else dtype).kind != "c":
        values = k.real(values)
    if isinstance(a, BlockCirculant):
        return BlockCirculant(values)
    return BCCB(k.reshape(values, shape=a.grid))


def grid_circulant_preconditioner(a: Operator, *, kind: Literal["chan", "strang"] = "chan"):
    """Return the Chan (nearest in Frobenius norm) or Strang BCCB approximation.

    Pass the result as ``CG(preconditioner=...)``, ``MINRES(preconditioner=...)``
    or ``GMRES(preconditioner=...)``. Chan averaging preserves PD promises;
    Strang truncation does not. Even-grid Strang ties are averaged to preserve
    Hermitian symmetry.
    """
    if not isinstance(a, (BTTB, BlockToeplitz)):
        raise TypeError("BCCB preconditioning needs a BTTB or BlockToeplitz operator")
    if a.shape[0] != a.shape[1]:
        raise ValueError("a preconditioner requires square blocks")
    if kind not in ("chan", "strang"):
        raise ValueError("kind must be 'chan' or 'strang'")
    values = toeplitz_grid_precondition(a.coordinates(), grid=a.grid, method=kind)
    preserved = (
        (hermitian, symmetric, positive_definite, positive_semidefinite)
        if kind == "chan"
        else (hermitian, symmetric)
    )
    properties = implied(a.properties).intersection(preserved)
    if isinstance(a, BlockToeplitz):
        return BlockCirculant(values, orientation=a.orientation, properties=properties)
    return BCCB(k.reshape(values, shape=a.grid), orientation=a.orientation, properties=properties)


register_kinds()


KERNELS = Kernels(
    toeplitz_grid_solve,
    toeplitz_grid_inverse_diagonal,
    toeplitz_grid_slogdet,
    toeplitz_grid_values,
    toeplitz_grid_sample,
    toeplitz_grid_diagonal,
    toeplitz_grid_precondition,
    toeplitz_gs_diagonal,
    toeplitz_innovations,
)

toeplitz_grid_solve = KERNELS.entry(toeplitz_grid_solve)
toeplitz_grid_inverse_diagonal = KERNELS.entry(toeplitz_grid_inverse_diagonal)
toeplitz_grid_slogdet = KERNELS.entry(toeplitz_grid_slogdet)
toeplitz_grid_values = KERNELS.entry(toeplitz_grid_values)
toeplitz_grid_sample = KERNELS.entry(toeplitz_grid_sample)
toeplitz_grid_diagonal = KERNELS.entry(toeplitz_grid_diagonal)
toeplitz_grid_precondition = KERNELS.entry(toeplitz_grid_precondition)
toeplitz_gs_diagonal = KERNELS.entry(toeplitz_gs_diagonal)
toeplitz_innovations = KERNELS.entry(toeplitz_innovations)
