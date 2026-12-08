"""NumPy band recurrences with optional leading axes of independent problems.

Scalar and leading-batch kernel dispatch use these same implementations and dtype
promotion. The final two factor axes are always lower-band storage (width + 1, n).
"""

import numpy as np


def _validate(bands, width):
    if bands.ndim < 2 or width < 0 or bands.shape[-2] != width + 1:
        raise ValueError("Lower band storage must have width + 1 rows")


def banded_cholesky(bands, *, width):
    _validate(bands, width)
    n = bands.shape[-1]
    correction = np.zeros((*bands.shape[:-2], width, width), dtype=bands.dtype)
    result = np.empty_like(bands)
    for j in range(n):
        column = np.where(j + np.arange(width + 1) < n, bands[..., :, j], 0)
        current = column.copy()
        if width:
            current[..., :width] -= correction[..., :, 0]
        valid = (current[..., 0].real > 0) & (column[..., 0].imag == 0)
        diagonal = np.sqrt(np.where(valid, current[..., 0].real, np.nan))
        result[..., 0, j] = diagonal
        if width:
            below = current[..., 1:] / diagonal[..., None]
            result[..., 1:, j] = below
            correction[..., :-1, :-1] = correction[..., 1:, 1:]
            correction[..., -1, :] = 0
            correction[..., :, -1] = 0
            correction += below[..., :, None] * below[..., None, :].conj()
    return result


def banded_substitution(factor, b, *, width, orientation="plain"):
    _validate(factor, width)
    vector = b.ndim == factor.ndim - 1
    rhs = b[..., None] if vector else b
    if rhs.ndim != factor.ndim or rhs.shape[:-1] != (*factor.shape[:-2], factor.shape[-1]):
        raise ValueError("Band factor and right-hand sides have incompatible shapes")
    if orientation not in ("plain", "conjugate", "transpose", "adjoint"):
        raise ValueError(f"Unknown band orientation {orientation!r}")
    if orientation in ("conjugate", "adjoint"):
        factor = factor.conj()
    result = np.empty_like(rhs, dtype=np.result_type(factor, b))
    n = rhs.shape[-2]
    reverse = orientation in ("transpose", "adjoint")
    for j in range(n - 1, -1, -1) if reverse else range(n):
        value = rhs[..., j, :].astype(result.dtype, copy=True)
        for offset in range(1, min(width, n - j - 1 if reverse else j) + 1):
            k = j + offset if reverse else j - offset
            value -= factor[..., offset, j if reverse else k, None] * result[..., k, :]
        result[..., j, :] = value / factor[..., 0, j, None]
    return result[..., 0] if vector else result


def banded_inverse_diagonal(factor, *, width):
    _validate(factor, width)
    n = factor.shape[-1]
    trailing = np.zeros((*factor.shape[:-2], width, width), dtype=factor.dtype)
    result = np.empty((*factor.shape[:-2], n), dtype=factor.real.dtype)
    for j in range(n - 1, -1, -1):
        weights = np.where(j + np.arange(1, width + 1) < n, factor[..., 1:, j], 0)
        weights = weights / factor[..., :1, j]
        cross = -(trailing @ weights[..., None])[..., 0]
        diagonal = (1 / np.abs(factor[..., 0, j])) ** 2 - (weights.conj() * cross).sum(-1).real
        result[..., j] = diagonal
        if width:
            trailing[..., 1:, 1:] = trailing[..., :-1, :-1]
            trailing[..., 0, 0] = diagonal
            trailing[..., 0, 1:] = cross[..., :-1].conj()
            trailing[..., 1:, 0] = cross[..., :-1]
    return result
