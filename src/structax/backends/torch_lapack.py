"""Optional SciPy LAPACK routines for eager PyTorch band kernels.

SciPy is an eager CPU optimization, never part of an autograd or compiled
region. The dispatcher selects native tensor recurrences before inspecting
values under compile, vmap, reverse AD or forward AD. Do not mark these host
routines allow_in_graph: NumPy conversion would discard derivatives and device
placement. Schur/Hessenberg/Sylvester have explicit eager-only guards in torch.py.
"""

from functools import wraps

import numpy as np
import torch

_DTYPES = (torch.float32, torch.float64, torch.complex64, torch.complex128)
_TRANSPOSE = {"plain": 0, "conjugate": 0, "transpose": 1, "adjoint": 2}


def _eager_cpu(x):
    return (
        type(x) in (torch.Tensor, torch.nn.Parameter)
        and x.device.type == "cpu"
        and x.layout == torch.strided
        and (not torch.is_grad_enabled() or not x.requires_grad)
        and torch.autograd.forward_ad.unpack_dual(x).tangent is None
    )


def with_lapack(routine, fallback):
    @wraps(fallback)
    def run(*args, **options):
        # Diagonal bands already have a vectorized native path. Avoid NumPy
        # conversion and finite-value host checks for this common case.
        if options.get("width") == 0:
            return fallback(*args, **options)
        # Guard the transform as well as the input tensors. A transformed
        # function may close over an ordinary tensor.
        if (
            torch.compiler.is_compiling()
            or torch.jit.is_tracing()
            or torch._C._are_functorch_transforms_active()
            or args[0].dtype not in _DTYPES
            or not all(_eager_cpu(x) for x in args)
        ):
            return fallback(*args, **options)
        try:
            from scipy.linalg.lapack import get_lapack_funcs
        except ImportError:
            return fallback(*args, **options)

        arrays = tuple(x.numpy(force=True) for x in args)
        # Keep the recurrence's breakdown behavior, including partially valid
        # factors and the distinction between infinities and NaNs.
        if all(np.isfinite(x).all() for x in arrays):
            result = routine(get_lapack_funcs, *arrays, **options)
            if result is not None:
                if isinstance(result, tuple):
                    return tuple(torch.from_numpy(x) for x in result)
                return torch.from_numpy(result)
        return fallback(*args, **options)

    return run


def _band_shape(bands, rows, width):
    return bands.ndim == 2 and bands.shape[0] == rows and 0 <= width < bands.shape[1]


def _zero_padding(bands, diagonal):
    # LAPACK leaves the unused corners unspecified. The recurrence stores zeros.
    n = bands.shape[1]
    for row, band in enumerate(bands):
        offset = row - diagonal
        if offset < 0:
            band[:-offset] = 0
        elif offset > 0:
            band[max(0, n - offset) :] = 0


def banded_cholesky(lapack, bands, *, width):
    if not _band_shape(bands, width + 1, width) or np.any(bands[0].imag != 0):
        return None
    pbtrf = lapack("pbtrf", dtype=bands.dtype)
    factor, info = pbtrf(bands.copy(order="F"), lower=1, overwrite_ab=1)
    if info == 0:
        _zero_padding(factor, diagonal=0)
        if np.isfinite(factor).all():
            return factor


def _rhs(b, n, orientation):
    if b.ndim not in (1, 2) or b.shape[0] != n or not b.size or orientation not in _TRANSPOSE:
        return None
    return b[:, None] if b.ndim == 1 else b


def _solution(value, info, b):
    if info == 0 and np.isfinite(value).all():
        return value[:, 0] if b.ndim == 1 else value


def banded_substitution(lapack, factor, b, *, width, orientation="plain"):
    if not _band_shape(factor, width + 1, width):
        return None
    rhs = _rhs(b, factor.shape[1], orientation)
    if rhs is None:
        return None
    tbtrs = lapack("tbtrs", dtype=factor.dtype)
    if orientation == "conjugate":
        factor = factor.conj()
    value, info = tbtrs(factor, rhs, uplo="L", trans="NTC"[_TRANSPOSE[orientation]])
    return _solution(value, info, b)


def banded_lu(lapack, bands, *, lower, upper):
    if min(lower, upper) < 0 or not _band_shape(bands, lower + upper + 1, max(lower, upper)):
        return None
    # gbtrf needs another `lower` rows for fill above the original upper band.
    storage = np.zeros((bands.shape[0] + lower, bands.shape[1]), dtype=bands.dtype, order="F")
    storage[lower:] = bands
    gbtrf = lapack("gbtrf", dtype=bands.dtype)
    factors, pivots, info = gbtrf(storage, lower, upper, overwrite_ab=1)
    if info == 0:
        _zero_padding(factors, diagonal=lower + upper)
        # gbtrf hides the numerator. A zero in L can be exact or flushed,
        # even when every original entry was well scaled. Replay ambiguous
        # divisions in the checked recurrence, ignoring the unused corners.
        tiny = np.finfo(bands.dtype).tiny
        for offset, row in enumerate(factors[lower + upper + 1 :], 1):
            if np.any(np.abs(row[:-offset]) <= tiny):
                return None
        if np.isfinite(factors).all():
            return factors, pivots.astype(np.int32, copy=False)


def banded_lu_solve(
    lapack, factors, pivots, b, *, lower, upper, orientation="plain", unit_upper=False
):
    diagonal = lower + upper
    if min(lower, upper) < 0 or not _band_shape(factors, lower + diagonal + 1, max(lower, upper)):
        return None
    n = factors.shape[1]
    if unit_upper:
        factors = factors.copy()
        factors[:diagonal], factors[diagonal] = 0, 1
    rhs = _rhs(b, n, orientation)
    if rhs is None or pivots.shape != (n,) or pivots.dtype.kind not in "iu":
        return None
    steps = np.arange(n)
    # gbtrs assumes nonsingular factors and valid row indices.
    if np.any(factors[diagonal] == 0) or np.any(
        (pivots < steps) | (pivots > np.minimum(steps + lower, n - 1))
    ):
        return None
    gbtrs = lapack("gbtrs", dtype=factors.dtype)
    if orientation == "conjugate":
        factors = factors.conj()
    value, info = gbtrs(factors, lower, upper, rhs, pivots, trans=_TRANSPOSE[orientation])
    return _solution(value, info, b)
