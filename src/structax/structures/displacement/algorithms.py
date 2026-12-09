"""Displacement transformations and numerical algorithms."""

from functools import cache
from math import pi

import numpy as np

from ... import kernels as k
from ...backends import canonical_dtype
from ...ir import guard, require
from ...operators import (
    Toeplitz,
    diag,
    fourier,
)
from ...properties import implied, positive_definite
from .operators import _CONJUGATED, _TRANSPOSED, CauchyLike, GKOFactor, _dtype


def _toeplitz_coordinates(a):
    dtype = _dtype(a.column, a.row if a.row is not None else a.column)
    column = k.pad(k.astype(a.column, dtype=dtype), after=a.n - a.column.shape[0])
    if a.row is None:
        return column, k.conj(column)
    row = k.pad(k.astype(a.row, dtype=dtype), after=a.n - a.row.shape[0])
    return column, row


def _toeplitz_cauchy_form(a):
    n = a.n
    column, row = _toeplitz_coordinates(a)
    if a.orientation in _TRANSPOSED:
        column, row = k.concatenate((column[:1], row[1:])), column
    if a.orientation in _CONJUGATED:
        column, row = k.conj(column), k.conj(row)

    indices = k.arange(column, n=n)
    dtype = np.promote_types(canonical_dtype(column), np.complex64)
    angles = k.astype(indices, dtype=dtype) * (1j * pi / n)
    phase = k.exp(-angles)
    omega = k.exp(2 * angles)
    lam = k.exp(2 * angles + (1j * pi / n))

    # Backward shifts Z₁ and Z₋₁ leave only the first column and last row.
    first = k.concatenate((column[1:] + k.flip(row[1:]), 2 * column[:1]))
    last = k.pad(row[1:] - k.flip(column[1:]), before=1)
    left = k.concatenate(
        (first[:, None], k.astype(k.eq(indices, n - 1), dtype=dtype)[:, None]), axis=1
    )
    right = k.concatenate(
        (k.astype(k.eq(indices, 0), dtype=dtype)[:, None], k.conj(last)[:, None]), axis=1
    )
    return CauchyLike(omega, lam, k.fft(left), k.fft(phase[:, None] * right)), phase


def toeplitz_to_cauchy_like(a: Toeplitz) -> CauchyLike:
    """Return F T D₀⁻¹ Fᴴ, where D₀[k,k] = exp(−πik/n) and F is the unitary DFT."""
    return _toeplitz_cauchy_form(a)[0]


def _heinig_product(a, middle, phase):
    transform = fourier(a.n)
    return transform.H @ middle @ transform @ diag(phase)


def _general_toeplitz(a):
    return positive_definite not in implied(a.properties)


def _fft_size(count):
    return 1 << (count - 1).bit_length()


@cache
def _schur_cost(count):
    if count <= 1:
        return 2
    left = count // 2
    length = _fft_size(count)
    # Two FFTs of coefficient pairs, one of four transfer columns, and two inverse pairs.
    fft = 12 * length * k.Poly.log2(length)
    return _schur_cost(left) + _schur_cost(count - left) + fft + 16 * length + 2 * left


def _schur_work(column):
    count = column.shape[0] - 1
    n = int(count)
    overhead = 20 * column.shape[0]
    if n and n == _fft_size(n):
        levels = k.Poly.log2(count)
        return count * (6 * levels**2 + 23 * levels + 2) + overhead
    return _schur_cost(n) + overhead


def _schur_output(column):
    n = column.shape[0]
    dtype = column.dtype
    return ((n,), dtype), ((n,), np.finfo(dtype).dtype), ((), np.bool_)


@k.kernel(
    result=_schur_output,
    flops=_schur_work,
    memory=lambda column: 112 * column.shape[0],
    kind="factorization",
)
def _generalized_schur(column):
    """Return the last inverse column and prediction variances by Schur doubling."""


def _gko_output(omega, lam, u, v):
    n = omega.shape[0]
    return ((n,), "index"), (u.shape, u.dtype), (v.shape, v.dtype), ((n,), u.dtype), ((), np.bool_)


@k.kernel(
    result=_gko_output,
    flops=lambda omega, lam, u, v: (12 * u.shape[1] + 34) * omega.shape[0] ** 2,
    memory=lambda omega, lam, u, v: (12 * u.shape[1] + 20) * omega.shape[0],
    kind="factorization",
)
def _gko_elimination(omega, lam, u, v):
    """Generate the pivot rows of the successive GKO Schur complements."""


@k.kernel(
    result=lambda omega, lam, u, v, left, right, pivots, rhs, **_: (rhs.shape, rhs.dtype),
    flops=lambda omega, lam, u, v, left, right, pivots, rhs, **_: (
        (14 * u.shape[1] + 6 * _rhs_width(rhs) + 18) * omega.shape[0] ** 2
    ),
    memory=lambda omega, lam, u, v, left, right, pivots, rhs, **_: (
        (12 * u.shape[1] + 6 * _rhs_width(rhs) + 14) * omega.shape[0]
    ),
)
def _gko_substitution(omega, lam, u, v, left, right, pivots, rhs, *, transposed):
    """Solve with the unit triangles reconstructed from the pivot generators."""


def _rhs_width(rhs):
    return rhs.shape[1] if len(rhs.shape) == 2 else 1


def _square_displacement(a):
    return a.shape[0] == a.shape[1] and (not isinstance(a, Toeplitz) or _general_toeplitz(a))


def _gko_factor(a):
    omega, lam, u, v = a._generators()
    order, left, right, pivots, resolved = _gko_elimination(omega, lam, u, v)
    return GKOFactor(a, order, left, right, guard(pivots, require(resolved)))
