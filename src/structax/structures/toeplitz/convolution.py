"""Multilevel Toeplitz convolution, spectra, and lag norms."""

from math import prod

import numpy as np

from ...backends import working_dtype
from ...backends.operations import Operations
from ...kernels.cost import Poly
from ...kernels.declare import composite_kernel
from ...kernels.library import Kernels


def _namespace(backend):
    if backend.name == "torch":
        import torch

        return torch
    if backend.name == "jax":
        import jax.numpy as jnp

        return jnp
    return np


def _grid_fft(k, x, grid, *, inverse=False):
    for axis in range(len(grid)):
        x = k.fft(x, axis=axis, inverse=inverse)
    return x


def _swap_block_axes(k, x):
    return k.moveaxis(x, source=-1, destination=-2)


def _oriented_lags(k, h, grid, orientation, periodic):
    if orientation in ("transpose", "adjoint"):
        for axis in range(len(grid)):
            if periodic:
                # Modular negation fixes lag zero and reverses the remaining lags.
                h = k.moveaxis(h, source=axis, destination=0)
                h = k.concatenate((h[:1], k.flip(h[1:])))
                h = k.moveaxis(h, source=0, destination=axis)
            else:
                h = k.flip(h, axis=axis)
        h = _swap_block_axes(k, h)
    return k.conj(h) if orientation in ("conjugate", "adjoint") else h


def _pad_after(k, x, axis, count):
    shape = list(x.shape)
    shape[axis] = count
    padding = k.zeros(tuple(shape), dtype=k.dtype_of(x.dtype), like=x)
    return k.concatenate((x, padding), axis=axis)


def _spectrum(k, h, grid, orientation):
    return _grid_fft(k, _oriented_lags(k, h, grid, orientation, True), grid) * prod(grid) ** 0.5


def _fft_work(h, *, grid, **_):
    n = prod(grid)
    return 10 * n * prod(h.shape[-2:]) * (1 + Poly.log2(n))


def _action_shape(h, rhs, *, grid, orientation, **_):
    rows = h.shape[-1] if orientation in ("transpose", "adjoint") else h.shape[-2]
    return (prod(grid) * rows, *rhs.shape[1:]), working_dtype(h.dtype, rhs.dtype)


def _action_work(h, rhs, *, grid, periodic=True, **kwargs):
    grid = grid if periodic else tuple(2 * n for n in grid)
    width = rhs.shape[1] if len(rhs.shape) == 2 else 1
    return _fft_work(h, grid=grid, **kwargs) * (1 + width)


@composite_kernel(
    result=_action_shape,
    flops=_action_work,
    memory=lambda h, rhs, *, grid, **_: (
        8
        * prod(2 * n for n in grid)
        * (prod(h.shape[-2:]) + sum(h.shape[-2:]) * prod(rhs.shape[1:]))
    ),
)
def toeplitz_grid_apply(h, rhs, *, grid, orientation, periodic, backend):
    """Apply a periodic or zero-padded multilevel block convolution."""
    grid = tuple(map(int, grid))
    k = Operations(backend.kernels)
    h = _oriented_lags(k, h, grid, orientation, periodic)
    rows, cols = h.shape[-2:]
    vector = rhs.ndim == 1
    width = 1 if vector else rhs.shape[1]
    x = rhs.reshape((*grid, cols, width))
    sizes = grid
    if not periodic:
        xp = _namespace(backend)
        sizes = tuple(2 * n for n in grid)
        for axis, n in enumerate(grid):
            # Signed lags have zero at n-1. Shift it to the start of the FFT axis.
            h = _pad_after(k, h, axis, 1)
            h = xp.roll(h, -(n - 1), axis)
            x = _pad_after(k, x, axis, n)
    values = _grid_fft(k, h, sizes) * prod(sizes) ** 0.5
    out = _grid_fft(k, values @ _grid_fft(k, x, sizes), sizes, inverse=True)
    out = out[tuple(slice(0, n) for n in grid)].reshape((prod(grid) * rows, width))
    if k.dtype_of(h.dtype).kind != "c" and k.dtype_of(rhs.dtype).kind != "c":
        out = k.real(out)
    return out[:, 0] if vector else out


@composite_kernel(
    result=lambda h, *, orientation, **_: (
        (
            *h.shape[:-2],
            *(h.shape[-2:][::-1] if orientation in ("transpose", "adjoint") else h.shape[-2:]),
        ),
        "complex",
    ),
    flops=_fft_work,
)
def toeplitz_grid_spectrum(h, *, grid, orientation, backend):
    """Return the unnormalized DFT blocks."""
    return _spectrum(Operations(backend.kernels), h, tuple(map(int, grid)), orientation)


@composite_kernel(result=lambda h, **_: ((), "real"), flops=lambda h, **_: 6 * prod(h.shape))
def toeplitz_grid_frobenius(h, *, grid, periodic, backend):
    """Weight squared lag magnitudes by their occurrence counts."""
    grid = tuple(map(int, grid))
    k = Operations(backend.kernels)
    weight = np.ones(h.shape[:-2])
    if periodic:
        weight *= prod(grid)
    else:
        for axis, n in enumerate(grid):
            shape = [1] * len(grid)
            shape[axis] = 2 * n - 1
            weight *= (n - np.abs(np.arange(2 * n - 1) - n + 1)).reshape(shape)
    weight = k.constant(h, value=weight, dtype=k.dtype_of(k.real(h).dtype))
    # Scale before squaring so a representable Frobenius norm survives in float32.
    if not all(h.shape):
        return k.sum(k.abs(h))
    _, exponent = k.frexp(k.max(k.component_abs(h)))
    unit = k.ldexp(h, -exponent)
    return k.ldexp(k.sqrt(k.sum(weight[..., None, None] * k.abs(unit) ** 2)), exponent)


KERNELS = Kernels(
    toeplitz_grid_apply,
    toeplitz_grid_spectrum,
    toeplitz_grid_frobenius,
)

toeplitz_grid_apply = KERNELS.entry(toeplitz_grid_apply)
toeplitz_grid_spectrum = KERNELS.entry(toeplitz_grid_spectrum)
toeplitz_grid_frobenius = KERNELS.entry(toeplitz_grid_frobenius)
