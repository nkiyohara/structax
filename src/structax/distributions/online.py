"""Fixed-storage Gaussian conditioning in square-root and information form."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil, log2, prod
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .. import kernels as k
from .._domain import eye_like, pd_status, stop_gradient
from ..api import results
from ..api.domain_functions import domain_function
from ..backends import array_dtype, backend_of, canonical_dtype, register_kinds, scaled_mul3
from ..errors import PlanningError
from ..fields import PyTreeNode, array_leaves, static, status_field
from ..kernels.factor_updates import cholesky_update
from ..limits import Limits
from ..operators import (
    Banded,
    Dense,
    Diagonal,
    Identity,
    Operator,
    Product,
    Selection,
    banded,
    dense,
    diag,
    guard_operator,
)
from ..operators.helpers import checked_index_data
from ..operators.positive_scalars import PositiveScalar
from ..properties import positive_definite
from ..queries import apply, dense_entries, solve, working_precision
from ..result import Result, Status
from ..rules import Rules
from ._common import _adjoint, _connect, _result, _worst
from .geometry import _checked_entries

if TYPE_CHECKING:
    from .gaussian import Gaussian


def _budget(limits, inputs, n, *, dense_size=0, workspace):
    bound = limits.dense_entry_limit(array_leaves(inputs), dimension=n)
    if dense_size > bound or (
        limits.max_stored_entries is not None and workspace > limits.max_stored_entries
    ):
        raise PlanningError(
            "Gaussian.online",
            "fixed precision state and update workspace",
            (f"need {dense_size} dense entries and {workspace} stored entries",),
            ("pass observation_like= for a local observation or increase Limits",),
        )


def _finite(status, *values):
    for value in values:
        status = k.maximum(status, k.where(k.all(k.isfinite(value)), 0, int(Status.UNRESOLVED)))
    return status


def _rows(weights, values):
    return weights if values.ndim == 1 else weights[:, None]


def _cast(value, like):
    if array_dtype(value).kind == "c" and array_dtype(like).kind != "c":
        raise ValueError("complex observations require a complex online prior")
    return k.astype(value, dtype=array_dtype(like))


def _diagonal_values(operator, like):
    entries = _cast(operator.values, like)
    return k.conj(entries) if operator.orientation in ("adjoint", "conjugate") else entries


def _mask_missing(weight, values):
    # Finite entries still contribute to the derivative with respect to w at zero.
    return k.where((_rows(weight, values) == 0) & ~k.isfinite(values), 0, values)


def _local(H, n):
    """Describe local storage without reading even one observation entry."""
    if H.shape[1] != n:
        raise ValueError("observation width must match the prior")
    mix = None
    if isinstance(H, Product) and len(H.factors) == 2:
        mix, H = H.factors
        if not isinstance(mix, (Dense, Diagonal)) or not isinstance(H, Selection):
            return None
    if isinstance(H, (Diagonal, Identity)) or (
        isinstance(H, Selection) and H.orientation in ("plain", "conjugate")
    ):
        return H, mix
    return None


def _band_factor(operator, like, status):
    n = operator.shape[0]
    b = max(map(abs, operator.offsets))
    bands = dict(zip(operator.offsets, operator.bands, strict=True))
    zero = k.zeros((n,), dtype=like.dtype, like=like)
    rows = []
    for d in range(b + 1):
        row = _cast(bands.get(-d, zero[: n - d]), like)
        upper = _cast(bands.get(d, zero[: n - d]), like)
        finite = k.all(k.isfinite(row)) & k.all(k.isfinite(upper))
        symmetric = k.all(row == k.conj(upper))
        status = k.maximum(status, k.where(finite & ~symmetric, int(Status.VIOLATED), 0))
        status = _finite(status, upper)
        if operator.orientation in ("transpose", "conjugate"):
            row = k.conj(row)
        rows.append(k.pad(row, after=d)[None, :])
    packed = k.concatenate(tuple(rows))
    status = _finite(status, packed)
    identity = k.astype(k.arange(like, n=b + 1)[:, None] == 0, dtype=like.dtype)
    lower = k.banded_cholesky(k.where(status == 0, packed, identity), width=b)
    # A breakdown on finite Hermitian storage refutes positive definiteness.
    failed = (status == 0) & ~k.all(k.isfinite(lower))
    return lower, k.where(failed, int(Status.VIOLATED), status)


def _dense_factor(prior, like, status):
    operator = prior.operator
    if isinstance(operator, Dense):
        matrix = _cast(operator.in_orientation(operator.matrix), like)
    else:
        try:
            entries = prior._compute(dense_entries(operator))
        except PlanningError as error:
            raise PlanningError(
                error.query,
                error.where,
                error.missing,
                (*error.options, "pass observation_like= for a local observation"),
                details=error.details(),
                context=error.context,
            ) from error
        matrix = _cast(entries.value, like)
        status = k.maximum(status, _worst(entries.status))
    status = k.maximum(status, pd_status(matrix))
    eye = eye_like(matrix.shape[0], like)
    safe = k.where(status == 0, matrix, eye)
    lower = k.cholesky(safe)
    if prior._form == "covariance":
        return lower, status
    # For P = L Lᴴ, the covariance root is L⁻ᴴ.
    return _adjoint(k.solve_triangular(lower, eye, lower=True)), status


def _band_precision(lower):
    """Accumulate the lower diagonals of L Lᴴ without forming the square."""
    width, n = lower.shape
    bands = []
    offsets = []
    for d in range(width):
        row = sum(
            k.pad(lower[j + d, : n - d - j] * k.conj(lower[j, : n - d - j]), before=j)
            for j in range(width - d)
        )
        bands.append(row)
        offsets.append(-d)
        if d:
            bands.append(k.conj(row))
            offsets.append(d)
    return banded(bands, offsets, positive_definite)


def _guard_band_weights(factor, rhs, weight, keep):
    """A missing wide row is valid only at zero weight, with no weight derivative."""

    def tangent(inputs, directions, outputs):
        df, dh, dw, _ = directions
        if dw is None:
            return df, dh
        valid = k.all(inputs[3] | (dw == 0))
        # Even a structurally zero tangent is invalid in a forbidden direction.
        return tuple(
            k.where(
                valid,
                dx if dx is not None else k.zeros(x.shape, dtype=x.dtype, like=x),
                float("nan"),
            )
            for x, dx in zip(outputs, (df, dh), strict=True)
        )

    def pullback(inputs, outputs, seeds):
        _, _, w, allowed = inputs
        # A rejected candidate sends zero seeds through both outputs. In that
        # case even its unavailable weight derivatives must leave recovery alone.
        used = k.zeros((), dtype="bool", like=w)
        for seed in seeds:
            if seed is not None:
                used = used | ~k.all(seed == 0)
        zero = k.zeros(w.shape, dtype=w.dtype, like=w)
        return *seeds, k.where(used & ~allowed, float("nan"), zero), None

    guard = backend_of(factor).implicit(
        lambda f, h, w, allowed: (f, h),
        jvp=tangent,
        vjp=pullback,
        second=lambda *_: (None,) * 4,
    )
    return guard(factor, rhs, weight, keep)


def _any_subnormal(x):
    """Scalar check for IEEE-754 subnormal entries (even under FTZ), real or complex."""
    x = stop_gradient(x)
    if array_dtype(x).kind == "c":
        return k.any_subnormal(k.real(x)) | k.any_subnormal(k.imag(x))
    return k.any_subnormal(x)


def _exact_nonzero(x):
    """Bit-exact nonzero mask (True for subnormals even under FTZ)."""
    x = stop_gradient(x)
    if array_dtype(x).kind == "c":
        return ~k.is_zero(k.real(x)) | ~k.is_zero(k.imag(x))
    return ~k.is_zero(x)


def _is_subnormal(x):
    """Elementwise IEEE-754 subnormal mask, even where hardware flushes to zero."""
    x = stop_gradient(x)
    if array_dtype(x).kind == "c":
        real, imag = k.real(x), k.imag(x)
        tiny = float(np.finfo(canonical_dtype(real)).tiny)
        return (~k.is_zero(real) & (k.abs(real) < tiny)) | (~k.is_zero(imag) & (k.abs(imag) < tiny))
    tiny = float(np.finfo(canonical_dtype(x)).tiny)
    return ~k.is_zero(x) & (k.abs(x) < tiny)


def _floor_exp(x):
    """Exact floor(log2(|x|)) for finite normal entries, minexp - 1 for subnormals, 0 for zero."""
    mag = k.component_abs(stop_gradient(x))
    info = np.finfo(canonical_dtype(mag))
    _, exp = k.frexp(k.where(k.isfinite(mag), mag, 0))
    normal_exp = k.where(_exact_nonzero(x), exp - 1, 0)
    return k.where(_is_subnormal(x), info.minexp - 1, normal_exp)


def _peak_exponent(x, *, axis=None):
    """Binary exponent of the largest finite component along `axis` (or globally)."""
    if not prod(x.shape):
        shape = (
            ()
            if axis is None
            else tuple(size for i, size in enumerate(x.shape) if i != (axis % x.ndim))
        )
        return k.zeros(shape, dtype=np.int32, like=x)
    magnitude = k.component_abs(stop_gradient(x))
    magnitude = k.where(k.isfinite(magnitude), magnitude, 0)
    peak = k.max(magnitude) if axis is None else k.max(magnitude, axis=axis)
    _, exponent = k.frexp(peak)
    return exponent


def _scalar_pair3(a, b, c, denom=None):
    """Order three factors into ``(p_ab, third)`` whose product equals ``a * b * c / denom``."""
    dtype = np.result_type(canonical_dtype(a), canonical_dtype(b), canonical_dtype(c))
    a = k.astype(a, dtype=dtype)
    b = k.astype(b, dtype=dtype)
    c = k.astype(c, dtype=dtype)
    ma = k.component_abs(stop_gradient(a))
    mb = k.component_abs(stop_gradient(b))
    mc = k.component_abs(stop_gradient(c))
    s1 = ma > mb
    lo, hi = k.where(s1, b, a), k.where(s1, a, b)
    mlo, mhi = k.where(s1, mb, ma), k.where(s1, ma, mb)
    s2 = mhi > mc
    mid, v3 = k.where(s2, c, hi), k.where(s2, hi, c)
    mmid, m3 = k.where(s2, mc, mhi), k.where(s2, mhi, mc)
    s3 = mlo > mmid
    v1, v2 = k.where(s3, mid, lo), k.where(s3, lo, mid)
    m1 = k.where(s3, mmid, mlo)
    if denom is not None:
        v3 = v3 / denom
    all_small = m3 < 1
    all_large = m1 > 1
    first = k.where(all_small, v2, v1)
    second = k.where(all_large, v2, v3)
    third = k.where(all_small, v1, k.where(all_large, v3, v2))
    return first * second, third


def _mul3_div(a, b, c, denom=None, *, prefer_ab=False):
    """Multiply three arrays in magnitude-safe order with balanced AD on local paths."""
    if prefer_ab and denom is None:
        return scaled_mul3(a, b, c)
    p_ab, third = _scalar_pair3(a, b, c, denom)
    return p_ab * third


def _mul4(a, b, c, d, denom=None):
    """Multiply four arrays in magnitude-safe order without scaling cotangents."""
    dtype = np.result_type(
        canonical_dtype(a), canonical_dtype(b), canonical_dtype(c), canonical_dtype(d)
    )
    a = k.astype(a, dtype=dtype)
    b = k.astype(b, dtype=dtype)
    c = k.astype(c, dtype=dtype)
    d = k.astype(d, dtype=dtype)
    ma = k.component_abs(stop_gradient(a))
    mb = k.component_abs(stop_gradient(b))
    mc = k.component_abs(stop_gradient(c))
    md = k.component_abs(stop_gradient(d))
    # 4-element sorting network -> v1 <= v2 <= v3 <= v4.
    s = ma > mb
    a1, b1 = k.where(s, b, a), k.where(s, a, b)
    ma1, mb1 = k.where(s, mb, ma), k.where(s, ma, mb)
    s = mc > md
    c1, d1 = k.where(s, d, c), k.where(s, c, d)
    mc1, md1 = k.where(s, md, mc), k.where(s, mc, md)
    s = ma1 > mc1
    v1, c2 = k.where(s, c1, a1), k.where(s, a1, c1)
    m1, mc2 = k.where(s, mc1, ma1), k.where(s, ma1, mc1)
    s = mb1 > md1
    b2, v4 = k.where(s, d1, b1), k.where(s, b1, d1)
    mb2, m4 = k.where(s, md1, mb1), k.where(s, mb1, md1)
    s = mb2 > mc2
    v2, v3 = k.where(s, c2, b2), k.where(s, b2, c2)
    if denom is not None:
        v4 = v4 / denom
    all_small = m4 < 1
    all_large = m1 > 1
    p_left = k.where(all_small, v3, v1)
    p_right = k.where(all_large, v2, v4)
    r1 = k.where(all_small, v1, k.where(all_large, v3, v2))
    r2 = k.where(all_small, v2, k.where(all_large, v4, v3))
    return _mul3_div(p_left * p_right, r1, r2)


def _info_underflow_status(status, term, factors, prec_exp, coord_rhs):
    """Reject nonzero updates that lose precision to subnormals/underflow when relevant."""
    if not prod(term.shape):
        return status
    nonzero = _exact_nonzero(factors[0])
    input_sub = _is_subnormal(factors[0])
    true_exp = _floor_exp(factors[0])
    for factor in factors[1:]:
        nonzero = nonzero & _exact_nonzero(factor)
        input_sub = input_sub | _is_subnormal(factor)
        true_exp = true_exp + _floor_exp(factor)
    term_mag = k.component_abs(stop_gradient(term))
    info = np.finfo(canonical_dtype(term_mag))
    tiny = float(info.tiny)
    rhs_mag = k.component_abs(stop_gradient(coord_rhs))
    rhs_exp = _floor_exp(coord_rhs)
    matters = (rhs_mag < tiny) | (true_exp >= rhs_exp - info.nmant)
    mean_representable = (true_exp - prec_exp) >= info.minexp
    lost = nonzero & (input_sub | (term_mag < tiny)) & mean_representable & matters
    return k.maximum(status, k.where(k.all(~lost), 0, int(Status.UNRESOLVED)))


def _matrix_linear_and_check(
    columns, weight, y, indices, factor_diag, rhs, status, *, channel_shift=None
):
    """Compute ``(columns * weight) @ y`` and check entrywise underflow using only 2D arrays."""
    m = weight.shape[0]
    if not m or not prod(y.shape):
        linear_cols = (columns * weight[None, :]) @ y
        return linear_cols, status
    # Per row i, attach weight[i] to whichever side moves the intermediate closer to 1.
    c_row = k.max(k.component_abs(stop_gradient(columns)), axis=0)
    y_row = (
        k.component_abs(stop_gradient(y))
        if y.ndim == 1
        else k.max(k.component_abs(stop_gradient(y)), axis=1)
    )
    w_row = k.abs(stop_gradient(weight))
    on_y = k.where(w_row < 1, y_row > c_row, y_row < c_row)
    left = columns * k.where(on_y, 1, weight)[None, :]
    right = _rows(k.where(on_y, weight, 1), y) * y
    raw_linear = left @ right
    if channel_shift is None:
        linear_cols = raw_linear
    elif y.ndim == 1:
        linear_cols = k.ldexp(raw_linear, channel_shift)
    else:
        linear_cols = k.ldexp(raw_linear, channel_shift[None, :])

    # Bit-exact, relevance-gated subnormal and entrywise underflow check strictly in 2D.
    real_dtype = canonical_dtype(k.real(y))
    info = np.finfo(real_dtype)
    tiny = float(info.tiny)
    fmax = float(info.max)
    active_ji = _exact_nonzero(columns) & _exact_nonzero(weight)[None, :]
    y_nz = _exact_nonzero(y)
    new_rhs = rhs + k.scatter_add(linear_cols, indices, n=rhs.shape[0])
    col_prec = 2 * _floor_exp(k.gather(factor_diag, indices))
    col_rhs = k.gather(new_rhs, indices)
    col_rhs_mag = k.component_abs(stop_gradient(col_rhs))
    c_exp = _floor_exp(columns)
    w_exp = _floor_exp(weight)
    sub_c = _is_subnormal(columns)
    sub_w = _is_subnormal(weight)
    sub_y = _is_subnormal(y)
    if y.ndim == 1:
        # (k, m) is 2D: check every active (j, i) entry directly.
        active = active_ji & y_nz[None, :]
        entry_sub = sub_c | sub_w[None, :] | sub_y[None, :]
        shift_exp = 0 if channel_shift is None else channel_shift
        prod_exp = c_exp + w_exp[None, :] + _floor_exp(y)[None, :] + shift_exp
        col_rhs_exp = _floor_exp(col_rhs)
        entry_mag = (
            k.component_abs(stop_gradient(left)) * k.component_abs(stop_gradient(right))[None, :]
        )
        if channel_shift is not None:
            entry_mag = k.ldexp(entry_mag, channel_shift)
        matters = (col_rhs_mag[:, None] < tiny) | (prod_exp >= col_rhs_exp[:, None] - info.nmant)
        sub_scale_exp = k.where(
            col_rhs_mag[:, None] < tiny,
            -col_prec[:, None] // 2,
            k.maximum(col_rhs_exp[:, None] - col_prec[:, None], -col_prec[:, None] // 2),
        )
        sub_matters = (prod_exp - col_prec[:, None]) >= sub_scale_exp - info.nmant
        mean_rep = (prod_exp - col_prec[:, None]) >= info.minexp
        lost = active & mean_rep & ((entry_sub & sub_matters) | ((entry_mag < tiny) & matters))
        ok = k.all(~lost)
    else:
        # Strictly 2D matmul checks (no (k, m, d) temporary), balancing each row by its
        # midpoint effective y exponent so neither huge nor tiny channels underflow/overflow.
        left_abs = k.component_abs(stop_gradient(left))
        right_abs = k.component_abs(stop_gradient(right))
        norm_ji = active_ji & ~sub_c & ~sub_w[None, :]
        y_norm_nz = y_nz & ~sub_y
        has_norm_contrib = (
            k.astype(norm_ji, dtype=real_dtype) @ k.astype(y_norm_nz, dtype=real_dtype)
        ) > 0
        abs_lin = left_abs @ right_abs
        if channel_shift is not None:
            abs_lin = k.ldexp(abs_lin, channel_shift[None, :])
        sub_cw = active_ji & (sub_c | sub_w[None, :])
        has_sub = (
            (k.astype(sub_cw, dtype=real_dtype) @ k.astype(y_nz, dtype=real_dtype))
            + (k.astype(active_ji, dtype=real_dtype) @ k.astype(y_nz & sub_y, dtype=real_dtype))
        ) > 0
        inv_p_exp = k.maximum(0, -col_prec)
        min_i32 = np.iinfo(np.int32).min // 4
        y_eff_exp = _floor_exp(y) + (0 if channel_shift is None else channel_shift[None, :])
        row_has_y = ~k.all(~y_nz, axis=1)
        y_row_max = k.where(row_has_y, k.max(k.where(y_nz, y_eff_exp, min_i32), axis=1), 0)
        y_row_min = k.where(row_has_y, -k.max(k.where(y_nz, -y_eff_exp, min_i32), axis=1), 0)
        y_row_mid = (y_row_max + y_row_min) // 2
        c_mag = k.where(sub_c, tiny * 0.5, k.component_abs(stop_gradient(columns)))
        w_mag_eff = k.where(sub_w, tiny * 0.5, w_row)
        y_mag_eff = k.where(sub_y, tiny * 0.5, k.component_abs(stop_gradient(y)))
        c_unit = k.ldexp(c_mag, -c_exp)
        w_unit = k.ldexp(w_mag_eff, -w_exp)
        cw_unit = c_unit * w_unit[None, :]
        cw_base_exp = c_exp + w_exp[None, :] + inv_p_exp[:, None]
        left_flushed = norm_ji & (left_abs < tiny)
        right_flushed = y_norm_nz & ~sub_w[:, None] & (right_abs < tiny)
        computed_lin_mean = k.ldexp(abs_lin, inv_p_exp[:, None])
        rhs_mean = k.ldexp(col_rhs_mag, inv_p_exp[:, None])
        rhs_small = col_rhs_mag < tiny
        fmax_s = k.ones((), dtype=real_dtype, like=abs_lin) * fmax
        prior_sd = k.ldexp(k.ones(col_prec.shape, dtype=real_dtype, like=abs_lin), -col_prec // 2)
        prior_sd = k.where(k.isfinite(prior_sd), prior_sd, fmax_s)
        sub_scale = k.maximum(rhs_mean, prior_sd[:, None])
        y_shift_base = 0 if channel_shift is None else channel_shift[None, :]

        # Evaluate at max, mid, and min per-row exponents, masking each pass to
        # channels with y_eff_exp <= y_ref and shifting by y_ref + 1 (clamped to
        # maxexp) so y_mag_scaled <= 1. Lift non-overflowing cw entries by row-sum
        # headroom before summing across m rows so m sub-tiny rows whose sum is
        # >= tiny are not dropped prematurely.
        headroom = min(int(ceil(log2(max(m, 1)))) + 4, info.maxexp // 4)
        lift_limit = info.maxexp - 2 * headroom
        ok = k.ones((), dtype=np.bool_, like=abs_lin)
        for y_ref in (y_row_max, y_row_mid, y_row_min):
            band = y_nz & (y_eff_exp <= y_ref[:, None])
            y_ref_hi = k.where(y_ref < info.maxexp, y_ref + 1, info.maxexp)
            cw_exp_pass = cw_base_exp + y_ref_hi[None, :]
            can_lift = cw_exp_pass <= lift_limit
            cw_hi = k.where(~can_lift, k.ldexp(cw_unit, cw_exp_pass), 0)
            cw_hi = k.where(k.isfinite(cw_hi), k.where(cw_hi < tiny, 0, cw_hi), fmax_s)
            cw_lo = k.where(can_lift, k.ldexp(cw_unit, cw_exp_pass + headroom), 0)
            cw_lo = k.where(k.isfinite(cw_lo), k.where(cw_lo < tiny, 0, cw_lo), fmax_s)
            y_mag_scaled = k.where(band, k.ldexp(y_mag_eff, y_shift_base - y_ref_hi[:, None]), 0)
            y_mag_scaled = k.where(
                k.isfinite(y_mag_scaled), k.where(y_mag_scaled < tiny, 0, y_mag_scaled), fmax_s
            )
            y_norm_scaled = k.where(y_norm_nz, y_mag_scaled, 0)

            def _sum_scaled(mask_left, right, _hi=cw_hi, _lo=cw_lo):
                m_hi = _hi if mask_left is None else k.where(mask_left, _hi, 0)
                m_lo = _lo if mask_left is None else k.where(mask_left, _lo, 0)
                return (m_hi @ right) + k.ldexp(m_lo @ right, -headroom)

            mean_contrib = _sum_scaled(norm_ji, y_norm_scaled)
            sub_contrib = _sum_scaled(sub_cw, y_mag_scaled) + _sum_scaled(
                None, k.where(sub_y, y_mag_scaled, 0)
            )
            flushed_contrib = _sum_scaled(left_flushed, y_norm_scaled) + _sum_scaled(
                norm_ji, k.where(right_flushed, y_norm_scaled, 0)
            )
            gap = k.where(
                k.isfinite(mean_contrib)
                & k.isfinite(computed_lin_mean)
                & (mean_contrib < 0.5 * fmax),
                k.maximum(0, mean_contrib - computed_lin_mean),
                0,
            )
            gap_tol = (4 * m + 16) * float(info.eps) * mean_contrib
            gap_lost_contrib = k.where(gap > gap_tol, gap, 0)
            row_lost = k.maximum(flushed_contrib, gap_lost_contrib)
            flush_lost = (
                has_norm_contrib
                & (((abs_lin < tiny) & (mean_contrib >= tiny)) | (row_lost >= tiny))
                & (
                    rhs_small
                    | (
                        k.where(abs_lin < tiny, mean_contrib, row_lost)
                        >= float(info.eps) * rhs_mean
                    )
                )
            )
            sub_lost = (
                has_sub & (sub_contrib >= tiny) & (sub_contrib >= float(info.eps) * sub_scale)
            )
            ok = ok & k.all(~(flush_lost | sub_lost))
    return linear_cols, k.maximum(status, k.where(ok, 0, int(Status.UNRESOLVED)))


def _weighted_norm_squared(u, weight):
    # Squaring first can overflow or underflow even at moderate gain.
    return k.sum(k.real((k.conj(u) * weight) * u))


def _potter_underflow_ok(
    root, row_det, u_det, column, mean, innovation, w_det, gain, u_max, rescale
):
    """Cold check for dense Potter when u/column has tiny entries or inputs are subnormal."""
    info = np.finfo(canonical_dtype(k.real(u_det)))
    eps = info.eps
    tiny = float(info.tiny)
    fmax = float(info.max)
    u_mag = k.component_abs(u_det)
    row_mag = k.component_abs(row_det)
    zero_s = k.zeros((), dtype=u_mag.dtype, like=u_mag)
    fmax_s = k.ones((), dtype=u_mag.dtype, like=u_mag) * fmax
    scale = float(2.0 ** ((-info.minexp) // 2))

    innov_mag = k.component_abs(stop_gradient(innovation))
    innov_max = innov_mag if innov_mag.ndim == 0 else k.max(innov_mag)
    active_obs = _exact_nonzero(w_det) & (innov_max > 0)
    alpha2_det = 1 + stop_gradient(gain)
    col_mag = k.component_abs(stop_gradient(column))
    col_max = k.max(col_mag)
    mean_old_mag = k.component_abs(stop_gradient(mean))

    # Any normal product a * b < tiny requires both a < 1 and b < 1, so scaling
    # [tiny, 1) entries by scale = 2^(-minexp/2) gives (1/tiny) * |S|@|u| and
    # (1/tiny) * |row|@|S| without underflow or overflow down to tiny².
    s_abs = k.component_abs(stop_gradient(root))
    s_row_max = k.max(s_abs, axis=1)
    s_max = k.max(s_row_max)
    coord_scale = k.maximum(mean_old_mag, _rows(s_row_max, mean_old_mag))

    # Per-channel bound on tiny * (w * |innov| / alpha²) without overflow or FTZ literals.
    g_hi = k.maximum(w_det, innov_mag)
    g_lo = k.where(w_det >= innov_mag, innov_mag, w_det)
    tiny_g = ((tiny * g_hi) / alpha2_det) * g_lo
    tiny_g_fin = k.isfinite(tiny_g)
    tiny_g_safe = k.where(tiny_g_fin, tiny_g, fmax_s)
    sub_g = 0.5 * tiny_g

    mean_ch_max = k.max(mean_old_mag, axis=0)
    col_true_max = k.where(rescale, col_max * u_max, col_max)
    step_est_ch = (col_true_max * (w_det / alpha2_det)) * innov_mag
    global_scale = k.maximum(
        k.maximum(mean_ch_max, k.where(k.isfinite(step_est_ch), step_est_ch, 0)),
        s_max,
    )
    sub_row_est = (sub_g * s_max) * s_max
    sub_row_lost = _any_subnormal(row_det) & ~k.all(
        ~((sub_row_est >= tiny) & (sub_row_est >= float(eps) * global_scale))
    )
    sub_w_est = 0.5 * (((tiny * innov_mag) / alpha2_det) * col_true_max)
    sub_w_lost = (
        _is_subnormal(w_det)
        & (u_max > 0)
        & ~k.all(~((sub_w_est >= tiny) & (sub_w_est >= float(eps) * global_scale)))
    )

    s_up = k.where((s_abs >= tiny) & (s_abs < 1), s_abs * scale, 0)
    row_norm_abs = k.where(row_mag >= tiny, row_mag, 0)
    row_up = k.where((row_mag >= tiny) & (row_mag < 1), row_mag * scale, 0)
    u_norm_abs = k.where(u_mag >= tiny, u_mag, 0)
    u_up = k.where((u_mag >= tiny) & (u_mag < 1), u_mag * scale, 0)

    abs_u = row_norm_abs @ s_abs
    abs_u_up = row_up @ s_up
    u_flushed_up = k.where((u_mag < tiny) & (abs_u < tiny), abs_u_up, 0)
    u_peak = k.max(u_flushed_up)
    u_unit = u_flushed_up / k.where(u_peak > 0, u_peak, 1)

    abs_col_and_u = s_abs @ k.stack((u_norm_abs, u_unit), axis=1)
    abs_col = abs_col_and_u[:, 0]
    u_lost_unit = abs_col_and_u[:, 1]
    u_peak_g = k.where(
        tiny_g_fin,
        u_peak * tiny_g_safe,
        k.where(u_peak > 0, fmax_s, zero_s),
    )
    u_peak_g = k.where(k.isfinite(u_peak_g), u_peak_g, fmax_s)
    u_lost_mean = _rows(u_lost_unit, mean_old_mag) * u_peak_g

    abs_col_up = s_up @ u_up
    col_lost_mean = k.where(
        tiny_g_fin,
        _rows(abs_col_up, mean_old_mag) * tiny_g_safe,
        k.where(_rows(abs_col_up, mean_old_mag) > 0, fmax_s, zero_s),
    )

    # Compare each coordinate and channel against max(|mean_{j,c}|, max_k |S_{j,k}|).
    col_flushed = ~rescale & ~k.all(
        ~(
            _rows((col_mag < tiny) & (abs_col < tiny), mean_old_mag)
            & (col_lost_mean >= tiny)
            & (col_lost_mean >= float(eps) * coord_scale)
        )
    )
    u_flushed = ~k.all(~((u_lost_mean >= tiny) & (u_lost_mean >= float(eps) * coord_scale)))
    rescaled_flushed = (
        rescale
        & (col_max < tiny)
        & ~k.all(~((tiny_g >= tiny) & (tiny_g >= float(eps) * global_scale)))
    )
    return ~active_obs | (
        ~sub_row_lost & ~sub_w_lost & ~col_flushed & ~u_flushed & ~rescaled_flushed
    )


def _potter_row(carry, data):
    """Assimilate one row with covariance S Sᴴ and smooth updates at zero weight."""
    root, mean, status = carry
    row, observed, weight = data
    u = k.conj(row @ root)
    # A rejected projection must be finite before the matrix product and
    # squared norm, since even a zero recovery cotangent times infinity is NaN.
    detached = stop_gradient(u)
    w_det = stop_gradient(weight)
    spread_ok = (
        (status == 0)
        & k.all(k.isfinite(detached))
        & k.isfinite(_weighted_norm_squared(detached, w_det))
    )
    u = k.where(spread_ok, u, 0)
    u_det = stop_gradient(u)
    row_det = stop_gradient(row)
    info = np.finfo(canonical_dtype(k.real(u)))
    eps = info.eps
    tiny = float(info.tiny)
    u_mag = k.component_abs(u_det)
    row_mag = k.component_abs(row_det)
    if prod(row.shape):
        ur_max = k.max(
            k.stack(
                (k.where(k.isfinite(u_mag), u_mag, 0), k.where(k.isfinite(row_mag), row_mag, 0))
            ),
            axis=1,
        )
        u_max, row_max = ur_max[0], ur_max[1]
    else:
        u_max = k.zeros((), dtype=u_mag.dtype, like=u_mag)
        row_max = k.zeros((), dtype=row_mag.dtype, like=row_mag)
    # Rescale u only when it is tiny relative to row (small S), keeping normal
    # paths, GPU scheduling, and reverse-mode AD identical to base.
    rescale = (
        spread_ok
        & (u_max >= tiny)
        & (u_max < tiny**0.75)
        & (u_max < 0.5 * row_max)
        & k.isfinite(u_max)
    )
    u_scale = k.where(rescale, u_max, 1)
    u_inv = k.where(rescale, 1 / u_scale, 1)
    column = root @ (u * u_inv)
    # A small weight can keep the gain finite even when S u overflows.
    # Keep infinity out of the weight pullback on recovered lanes.
    column_ok = k.all(k.isfinite(stop_gradient(column)))
    column = k.where(column_ok, column, 0)
    gain = _weighted_norm_squared(u, k.where(spread_ok, weight, 0))
    # The root contracts by alpha = sqrt(1 + gain) along u. Allow diffuse
    # priors but leave a margin below 1/eps for forming S Sᴴ in as_gaussian.
    valid = spread_ok & column_ok & k.isfinite(gain) & (gain <= eps**-0.75)
    # A rejected row can overflow the prediction. Even finite predictions
    # and observations can overflow on subtraction, poisoning a zero gain.
    innovation = observed - k.where(valid, row, 0) @ mean
    valid = valid & k.all(k.isfinite(innovation))

    safe_innov = k.where(valid, innovation, 0)
    weight = k.where(valid, weight, 0)
    alpha = k.sqrt(1 + k.where(valid, gain, 0))

    p_ab, third = _scalar_pair3(u_scale, weight, safe_innov, alpha * alpha)
    mean_new = mean + (_rows(column, mean) * p_ab) * third

    # Dividing a small weight by alpha² can flush it to zero. Apply it to
    # the column first, keeping division first for large weights.
    small = weight < 1
    scaled_w = k.where(rescale, weight * u_scale, weight)
    root_col = k.where(small, scaled_w, 1) * column
    root_w = k.where(small, 1, scaled_w)
    # S' = S - c (S u) uᴴ gives 2c - c² ||u||² = weight / alpha².
    scaled = (root_w / (alpha * (alpha + 1))) * root_col
    root_new = root - scaled[:, None] * k.conj(u)[None, :]

    # Cold O(n²) flush/subnormal check runs only when some entry is < tiny or subnormal
    # and is decoupled from the root/mean updates (which remain finite on underflow).
    if prod(row.shape) and prod(mean.shape):
        col_mag = k.component_abs(stop_gradient(column))
        need_check = valid & (
            ~k.all((col_mag >= tiny) & (u_mag >= tiny))
            | _any_subnormal(row_det)
            | _is_subnormal(w_det)
        )
        ok_check = backend_of(root).cond(
            need_check,
            lambda: _potter_underflow_ok(
                root,
                row_det,
                u_det,
                column,
                mean,
                safe_innov,
                w_det,
                k.where(valid, gain, 0),
                u_max,
                rescale,
            ),
            lambda: k.ones((), dtype=np.bool_, like=valid),
        )
        valid = valid & ok_check
    status = k.maximum(status, k.where(valid, 0, int(Status.UNRESOLVED)))

    return (root_new, mean_new, k.astype(status, dtype=np.int32)), status


def _block_resolution(root, design, weight, status):
    # Later rows can resolve directions left uncertain by the first row.
    # Compare the whole block's observed precision to the final marginal
    # variances, requiring half the digits to survive as in batch conditioning.
    # The verdict belongs to this block: it neither sees earlier blocks nor
    # anticipates later ones, so it depends on how the rows are grouped.
    root = stop_gradient(k.where(status == 0, root, 0))
    variance = k.sum(k.real(root * k.conj(root)), axis=1)
    weighted = k.sqrt(stop_gradient(weight))[:, None] * stop_gradient(design)
    precision = k.sum(k.abs(k.where(status == 0, weighted, 0)) ** 2, axis=0)
    limit = np.finfo(canonical_dtype(variance)).eps ** -0.5
    resolved = k.all(precision * variance <= limit)
    return k.maximum(status, k.where(resolved, 0, int(Status.UNRESOLVED)))


@dataclass(frozen=True, eq=False)
class OnlineGaussian(PyTreeNode):
    """An immutable Gaussian state for sequential noisy observations.

    Each update returns a new state with the same three array shapes.
    The scalar integer `status` covers every channel. Use `stx.recover`
    to roll back a failed update, or vectorize independent streams.

    Examples:
        >>> from structax.distributions import Gaussian
        >>> prior = Gaussian.from_covariance(stx.dense(np.eye(2)))
        >>> state = prior.online()
        >>> H = stx.dense(np.array([[1., 1.]]))
        >>> updated = state.condition(H, np.array([3.]), noise=1.)
        >>> print(np.allclose(updated.mean(), [1., 1.]))
        True
    """

    _factor: Any
    _rhs: Any
    status: Any = status_field(lambda _: len(Status))
    _kind: str = static()
    _law: type[Gaussian] = static()
    limits: Limits = static()
    errors: Literal["nan", "raise", "warn"] = static()
    event_axis: int = static()
    verify_residuals: bool = static()
    _rules: Rules = static()

    @classmethod
    def _from_prior(cls, prior, observation_like):
        if prior.support_factor is not None:
            raise ValueError(
                "online conditioning requires a full-rank prior without affine support"
            )
        operator = prior.operator
        n = operator.shape[0]
        local = None if observation_like is None else _local(observation_like, n)
        kind = "dense"
        if local is not None:
            mix = local[1]
            if isinstance(operator, Diagonal) and (not isinstance(mix, Dense) or mix.shape[1] == 1):
                kind = "diagonal"
            elif isinstance(operator, Banded) and prior._form != "covariance":
                kind = "banded"
        parameter = prior._parameter_result()
        rhs = k.astype(parameter.value, dtype=working_precision(operator, parameter.value))
        status = _worst(parameter.status)
        canonical = prior._form == "canonical"
        width = (
            n
            if kind == "dense"
            else (1 if kind == "diagonal" else max(map(abs, operator.offsets)) + 1)
        )
        _budget(
            prior.limits,
            (operator, rhs),
            n,
            dense_size=n * n if kind == "dense" else 0,
            workspace=width * n + prod(rhs.shape) + 1,
        )
        if kind == "diagonal":
            values, code = _checked_entries(_diagonal_values(operator, rhs))
            status = k.maximum(status, code)
            factor = 1 / values if prior._form == "covariance" else values
            if not canonical:
                mean = rhs
                rhs = _rows(factor, mean) * mean
                zero = k.zeros(mean.shape, dtype=mean.dtype, like=mean)
                status = _info_underflow_status(
                    status, rhs, (_rows(factor, mean), mean), _rows(_floor_exp(factor), mean), zero
                )
        elif kind == "banded":
            factor, status = _band_factor(operator, rhs, status)
            if not canonical:
                image = prior._compute(apply(operator, rhs))
                status = k.maximum(status, _worst(image.status))
                rhs = image.value
        else:
            factor, status = _dense_factor(prior, rhs, status)
            if canonical:
                rhs = factor @ (_adjoint(factor) @ rhs)
        state = cls(
            factor,
            rhs,
            status,
            kind,
            type(prior),
            prior.limits,
            prior.errors,
            prior.event_axis,
            prior.verify_residuals,
            prior._rules,
        )
        return state._commit(factor, rhs, status, prior)

    def _commit(self, factor, rhs, status, *sources):
        status = k.astype(_finite(status, factor, rhs), dtype=np.int32)
        ok = status == 0

        def checked(value):
            return _connect(k.where(ok, value, float("nan")), ok, *sources)

        return replace(self, _factor=checked(factor), _rhs=checked(rhs), status=status)

    @property
    def ok(self):
        """Whether all channels have succeeded."""
        return self.status == int(Status.OK)

    def _safe(self):
        ok = self.status == 0
        f = self._factor
        if self._kind == "dense":
            fallback = eye_like(f.shape[0], f)
        elif self._kind == "banded":
            fallback = k.astype(k.arange(f, n=f.shape[0])[:, None] == 0, dtype=f.dtype)
        else:
            fallback = 1
        return k.where(ok, f, fallback), k.where(ok, self._rhs, 0)

    def _entries(self, operator):
        if isinstance(operator, Dense):
            return _cast(operator.in_orientation(operator.matrix), self._rhs), self.status
        answer = results(
            dense_entries(operator),
            limits=self.limits,
            rules=self._rules,
            verify_residuals=self.verify_residuals,
        )
        return _cast(answer.value, self._rhs), k.maximum(self.status, _worst(answer.status))

    def _noise(self, rows, noise, noise_precision, *, strict=False):
        if (noise is None) == (noise_precision is None):
            raise ValueError("pass exactly one of noise and noise_precision")
        value = noise if noise is not None else noise_precision
        like = self._rhs
        if isinstance(value, Operator):
            if value.shape != (rows, rows):
                raise ValueError("noise shape must match observation rows")
            if isinstance(value, Diagonal):
                value = _diagonal_values(value, like)
            elif isinstance(value, Identity):
                value = 1.0
            else:
                if self._kind == "diagonal" and rows > 1 and not strict:
                    raise ValueError("a diagonal state requires independent observation noise")
                matrix, status = self._entries(value)
                # Scale by an exact power of two before pd_status so broadcast division
                # inside pd_status never forms a subnormal 1/scale on extreme matrices.
                if rows:
                    m_abs = k.component_abs(stop_gradient(matrix))
                    m_peak = k.max(k.where(k.isfinite(m_abs), m_abs, 0))
                    _, m_exp = k.frexp(k.where(m_peak > 0, m_peak, 1))
                    pd_matrix = k.ldexp(matrix, -k.where(m_peak > 0, m_exp - 1, 0))
                else:
                    pd_matrix = matrix
                status = k.maximum(status, pd_status(pd_matrix))
                eye = eye_like(rows, like)
                matrix = k.where(status == 0, matrix, eye)
                # Jacobi diagonal equilibration preserves mixed-scale diagonals
                # while keeping Cholesky and triangular solves well-scaled.
                diag_mag = k.abs(k.real(k.diagonal(stop_gradient(matrix))))
                info = np.finfo(canonical_dtype(diag_mag))
                half_cap = min(-info.minexp, info.maxexp - 1) // 2 - 2
                _, d_exp = k.frexp(k.where(k.isfinite(diag_mag) & (diag_mag > 0), diag_mag, 1))
                half = (d_exp - 1) // 2
                half = k.where(
                    half > half_cap, half_cap, k.where(half < -half_cap, -half_cap, half)
                )
                scaled = k.ldexp(matrix, -(half[:, None] + half[None, :]))
                root = k.cholesky(scaled)
                c = _adjoint(root) if noise is None else k.solve_triangular(root, eye, lower=True)
                return k.ldexp(c, half[None, :] if noise is None else -half[None, :]), status
        if isinstance(value, PositiveScalar):
            value = value.value
            strict = True
        if getattr(value, "shape", ()) not in ((), (rows,)):
            raise ValueError("noise must be scalar, diagonal or a square operator")
        value = value * k.ones((rows,), like=like, dtype=like.dtype)
        value, code = _checked_entries(value, semidefinite=noise is None and not strict)
        w = k.real(_cast(value, like))
        return (1 / w if noise is not None else w), k.maximum(self.status, code)

    def _local_design(self, local, weight, status):
        """Mask missing rows while their entries still have independent validity."""
        rhs = self._rhs
        m, n = weight.shape[0], rhs.shape[0]
        selection, mix = local
        if isinstance(selection, Selection):
            indices, _ = checked_index_data(selection.indices, n)
            status = k.maximum(status, selection.index_status())
        else:
            indices = k.arange(rhs, n=n)
        if isinstance(mix, Dense):
            design, _ = self._entries(mix)
            if design.shape[1] == 1:
                # Every row scales the same selected coordinate.
                indices = indices + k.zeros((m,), like=indices, dtype=indices.dtype)
                design = design[:, 0]
        elif isinstance(selection, Diagonal) or isinstance(mix, Diagonal):
            design = _diagonal_values(mix if mix is not None else selection, rhs)
        else:
            design = k.ones((m,), dtype=rhs.dtype, like=rhs)
        if weight.ndim == 1:
            design = _mask_missing(weight, design)
        status = _finite(status, design)
        return indices, k.where(status == 0, design, 0), status

    def _local_update(self, factor, rhs, local, y, weight, status):
        m, n = y.shape[0], rhs.shape[0]
        if local is None:
            raise ValueError("expected a selection or local observation")
        indices, design, status = self._local_design(local, weight, status)
        if self._kind == "diagonal":
            if design.ndim != 1:
                raise ValueError("mixed rows do not preserve diagonal precision")
            diag_factors: tuple[Any, ...]
            if weight.ndim == 2:
                # Whiten the single row directly without squaring small roots first.
                scale = weight[:, 0]
                delta_terms = k.real(_mul4(k.conj(design), k.conj(scale), scale, design))
                diag_factors = (
                    _rows(k.conj(design), y),
                    _rows(k.conj(scale), y),
                    _rows(scale, y),
                    y,
                )
                linear_terms = _mul4(*diag_factors)
            else:
                delta_terms = k.real(_mul3_div(k.conj(design), weight, design, prefer_ab=True))
                diag_factors = (_rows(k.conj(design), y), _rows(weight, y), y)
                linear_terms = _mul3_div(*diag_factors, prefer_ab=True)
            delta = k.scatter_add(delta_terms, indices, n=n)
            linear = k.scatter_add(linear_terms, indices, n=n)
            new_factor = factor + delta
            new_rhs = rhs + linear
            prec_exp = _rows(k.gather(_floor_exp(new_factor), indices), linear_terms)
            status = _info_underflow_status(
                status, linear_terms, diag_factors, prec_exp, k.gather(new_rhs, indices)
            )
            return new_factor, new_rhs, status

        width = factor.shape[0] - 1
        real_info = np.finfo(canonical_dtype(k.real(y)))
        half_cap = min(-real_info.minexp, real_info.maxexp - 1) // 2 - 2
        if design.ndim == 1 and weight.ndim == 1:
            # Separate rows have no cross terms. Stream each rank-one column
            # so even observing all n coordinates needs only one n-vector.
            delta_terms = k.real(_mul3_div(k.conj(design), weight, design, prefer_ab=True))
            status = _finite(status, delta_terms)
            stream_factors = (_rows(k.conj(design), y), _rows(weight, y), y)
            linear_terms = _mul3_div(*stream_factors, prefer_ab=True)
            linear = k.scatter_add(linear_terms, indices, n=n)
            safe_design = k.where(status == 0, design, 0)

            def step(carry, data):
                lower, code = carry
                i, x, w = data
                w_mag = k.abs(stop_gradient(w))
                _, w_exp = k.frexp(k.where(k.isfinite(w_mag) & (w_mag > 0), w_mag, 1))
                half = (w_exp - 1) // 2
                half = k.where(
                    half > half_cap, half_cap, k.where(half < -half_cap, -half_cap, half)
                )
                u = k.scatter_add(k.ldexp(k.conj(x), half)[None, None], i[None], n=n)
                updated, check = cholesky_update(
                    lower, u, k.ldexp(w, -2 * half)[None], bandwidth=width
                )
                return (updated, k.maximum(code, check)), check

            (factor, status), _ = k.scan(
                step, (factor, k.astype(status, dtype=np.int32)), (indices, safe_design, weight)
            )
            new_rhs = rhs + linear
            prec_exp = _rows(2 * k.gather(_floor_exp(factor[0]), indices), linear_terms)
            status = _info_underflow_status(
                status, linear_terms, stream_factors, prec_exp, k.gather(new_rhs, indices)
            )
            return factor, new_rhs, status

        outside = k.abs(indices[:, None] - indices[None, :]) > width
        if weight.ndim == 2:
            # Extract per-column noise root scales so C = hat_c * diag(s) with O(1) hat_c.
            # This preserves mixed-scale coordinates without global peak erasure.
            c_col_peak = (
                k.max(k.component_abs(stop_gradient(weight)), axis=0)
                if m
                else k.zeros((m,), dtype=k.real(y).dtype, like=y)
            )
            _, c_col_raw = k.frexp(
                k.where(k.isfinite(c_col_peak) & (c_col_peak > 0), c_col_peak, 1)
            )
            c_col_exp = k.where(c_col_peak > 0, c_col_raw - 1, 0)
            c_col_exp = k.where(
                c_col_exp > half_cap,
                half_cap,
                k.where(c_col_exp < -half_cap, -half_cap, c_col_exp),
            )
            hat_c = k.ldexp(weight, -c_col_exp[None, :])
            s = k.ldexp(k.ones((m,), like=y, dtype=k.real(y).dtype), c_col_exp)

            # Per-column normalized Gram check (non-differentiable) catches band fill
            # at arbitrarily small scales without erasing mixed-scale columns.
            hat_c_det = stop_gradient(hat_c)
            design_det = stop_gradient(design)
            if design.ndim == 1:
                h_exp = k.where(_exact_nonzero(design_det), _floor_exp(design_det), 0)
                col_exp = c_col_exp + h_exp
                hat_h = k.ldexp(design_det, -h_exp)
                norm_a = hat_c_det * hat_h[None, :]
            else:
                k_cols = design.shape[1]
                h_nz = _exact_nonzero(design_det)
                entry_exps = c_col_exp[:, None] + _floor_exp(design_det)
                min_i32 = np.iinfo(np.int32).min // 4
                col_exp = (
                    k.max(k.where(h_nz, entry_exps, min_i32), axis=0)
                    if m
                    else k.zeros((k_cols,), dtype=np.int32, like=y)
                )
                col_nz = ~k.all(~h_nz, axis=0) if m else k.zeros((k_cols,), dtype=np.bool_, like=y)
                col_exp = k.where(col_nz, col_exp, 0)
                norm_h = k.where(
                    h_nz, k.ldexp(design_det, c_col_exp[:, None] - col_exp[None, :]), 0
                )
                norm_a = hat_c_det @ norm_h
            norm_gram = _adjoint(norm_a) @ norm_a
            gram = k.ldexp(norm_gram, col_exp[:, None] + col_exp[None, :])
            status = _finite(status, gram)
            fits = k.all(~outside | (norm_gram == 0) | ~k.isfinite(norm_gram))
            status = k.maximum(status, k.where(fits, 0, int(Status.VIOLATED)))

            ones_w = k.ones((m,), like=y, dtype=k.real(y).dtype)
            keep = k.ones((m,), like=y, dtype=np.bool_)
            w_design = weight * design[None, :] if design.ndim == 1 else weight @ design
            u = k.scatter_add(k.where(status == 0, _adjoint(w_design), 0), indices, n=n)
            factor, code = cholesky_update(factor, u, ones_w, bandwidth=width)
            status = k.maximum(status, code)

            # Linear term H^H diag(s_left) (hat_c^H hat_c) diag(s_right) y.
            # Shift a per-channel power of two across hat_c^H hat_c only when s * y
            # would overflow or underflow, so independent channels never mask each other.
            y_nz = _exact_nonzero(y)
            if m and prod(y.shape):
                max_exp_hi = real_info.maxexp - 3
                min_exp_lo = real_info.minexp + 3
                c_max = k.max(c_col_exp)
                c_min = -k.max(-c_col_exp)
                up_cap = max_exp_hi - c_max
                dn_cap = c_min - min_exp_lo
                pos_shift = k.where(c_max > 0, k.where(c_max < up_cap, c_max, up_cap), 0)
                neg_shift = k.where(c_min < 0, k.where(-c_min < dn_cap, c_min, -dn_cap), 0)
                if y.ndim == 1:
                    sy_exp = c_col_exp + _floor_exp(y)
                    sy_hi = ~k.all(~(y_nz & (sy_exp > max_exp_hi)))
                    sy_lo = ~k.all(~(y_nz & (sy_exp < min_exp_lo)))
                else:
                    sy_exp = c_col_exp[:, None] + _floor_exp(y)
                    sy_hi = ~k.all(~(y_nz & (sy_exp > max_exp_hi)), axis=0)
                    sy_lo = ~k.all(~(y_nz & (sy_exp < min_exp_lo)), axis=0)
                shift = k.where(sy_hi, pos_shift, k.where(sy_lo, neg_shift, 0))
            elif y.ndim == 1:
                shift = k.zeros((), dtype=np.int32, like=y)
            else:
                shift = k.zeros((y.shape[1],), dtype=np.int32, like=y)
            if y.ndim == 1:
                s_right = k.ldexp(s, -shift)
                s_left = k.ldexp(s, shift)
            else:
                s_right = k.ldexp(s[:, None], -shift[None, :])
                s_left = k.ldexp(s[:, None], shift[None, :])
            sy = s_right * y
            v = _adjoint(hat_c) @ (hat_c @ sy)
            if design.ndim == 1:
                safe_h = k.where(status == 0, design, 0)
                corr_factors = (_rows(k.conj(safe_h), v), s_left, v)
                linear_cols = _mul3_div(*corr_factors, prefer_ab=True)
                linear = k.scatter_add(linear_cols, indices, n=n)
                new_rhs = rhs + linear
                prec_exp = _rows(2 * k.gather(_floor_exp(factor[0]), indices), linear_cols)
                status = _info_underflow_status(
                    status, linear_cols, corr_factors, prec_exp, k.gather(new_rhs, indices)
                )
                # Also catch if s_right * y flushed before reaching v on mixed-scale C.
                status = _info_underflow_status(
                    status,
                    sy,
                    (_rows(k.conj(safe_h), y), s_left, s_right, y),
                    prec_exp,
                    k.gather(new_rhs, indices),
                )
            else:
                columns = k.where(status == 0, _adjoint(design), 0)
                linear_cols, status = _matrix_linear_and_check(
                    columns, s, v, indices, factor[0], rhs, status, channel_shift=shift
                )
                linear = k.scatter_add(linear_cols, indices, n=n)
                new_rhs = rhs + linear
                # Also catch if s_right * y flushed before reaching v on mixed-scale C.
                if m and prod(y.shape):
                    tiny = float(real_info.tiny)
                    sy_flushed = y_nz & (k.component_abs(stop_gradient(sy)) < tiny)
                    col_prec = 2 * _floor_exp(k.gather(factor[0], indices))
                    col_rhs = k.gather(new_rhs, indices)
                    col_rhs_mag = k.component_abs(stop_gradient(col_rhs))
                    c_nz = _exact_nonzero(columns)
                    c_exp = _floor_exp(columns)
                    if y.ndim == 1:
                        active_sy = c_nz & sy_flushed[None, :]
                        prod_exp = c_exp + (2 * c_col_exp)[None, :] + _floor_exp(y)[None, :]
                        col_rhs_exp = _floor_exp(col_rhs)
                        matters = (col_rhs_mag[:, None] < tiny) | (
                            prod_exp >= col_rhs_exp[:, None] - real_info.nmant
                        )
                        mean_rep = (prod_exp - col_prec[:, None]) >= real_info.minexp
                        sy_ok = k.all(~(active_sy & mean_rep & matters))
                    else:
                        inv_p_exp = k.maximum(0, -col_prec)
                        min_i32 = np.iinfo(np.int32).min // 4
                        y_f_exp = _floor_exp(y)
                        row_has_f = ~k.all(~sy_flushed, axis=1)
                        y_f_max = k.where(
                            row_has_f, k.max(k.where(sy_flushed, y_f_exp, min_i32), axis=1), 0
                        )
                        y_f_min = k.where(
                            row_has_f, -k.max(k.where(sy_flushed, -y_f_exp, min_i32), axis=1), 0
                        )
                        y_f_mid = (y_f_max + y_f_min) // 2
                        fmax = float(real_info.max)
                        fmax_s = k.ones((), dtype=real_info.dtype, like=col_rhs_mag) * fmax
                        c_unit = k.ldexp(k.component_abs(stop_gradient(columns)), -c_exp)
                        cw2_base = c_exp + (2 * c_col_exp)[None, :] + inv_p_exp[:, None]
                        y_f_mag = k.where(sy_flushed, k.component_abs(stop_gradient(y)), 0)
                        rhs_mean = k.ldexp(col_rhs_mag, inv_p_exp[:, None])
                        headroom = min(int(ceil(log2(max(m, 1)))) + 4, real_info.maxexp // 4)
                        lift_limit = real_info.maxexp - 2 * headroom
                        sy_ok = k.ones((), dtype=np.bool_, like=col_rhs_mag)
                        for y_ref in (y_f_max, y_f_mid, y_f_min):
                            band_f = sy_flushed & (y_f_exp <= y_ref[:, None])
                            y_ref_hi = k.where(
                                y_ref < real_info.maxexp, y_ref + 1, real_info.maxexp
                            )
                            cw2_exp_pass = cw2_base + y_ref_hi[None, :]
                            can_lift = cw2_exp_pass <= lift_limit
                            cw2_hi = k.where(~can_lift, k.ldexp(c_unit, cw2_exp_pass), 0)
                            cw2_hi = k.where(
                                k.isfinite(cw2_hi), k.where(cw2_hi < tiny, 0, cw2_hi), fmax_s
                            )
                            cw2_lo = k.where(can_lift, k.ldexp(c_unit, cw2_exp_pass + headroom), 0)
                            cw2_lo = k.where(
                                k.isfinite(cw2_lo), k.where(cw2_lo < tiny, 0, cw2_lo), fmax_s
                            )
                            y_f_scaled = k.where(band_f, k.ldexp(y_f_mag, -y_ref_hi[:, None]), 0)
                            y_f_scaled = k.where(
                                k.isfinite(y_f_scaled),
                                k.where(y_f_scaled < tiny, 0, y_f_scaled),
                                fmax_s,
                            )
                            sy_mean_contrib = (cw2_hi @ y_f_scaled) + k.ldexp(
                                cw2_lo @ y_f_scaled, -headroom
                            )
                            sy_lost = (sy_mean_contrib >= tiny) & (
                                (col_rhs_mag < tiny)
                                | (sy_mean_contrib >= float(real_info.eps) * rhs_mean)
                            )
                            sy_ok = sy_ok & k.all(~sy_lost)
                    status = k.maximum(status, k.where(sy_ok, 0, int(Status.UNRESOLVED)))
            factor, rhs = _guard_band_weights(factor, new_rhs, ones_w, keep)
            return factor, rhs, status

        # Banded mixed (weight.ndim == 1, design shape (m, k)).
        w_mag = k.abs(stop_gradient(weight))
        _, w_exp = k.frexp(k.where(k.isfinite(w_mag) & (w_mag > 0), w_mag, 1))
        half_w = k.where(w_mag > 0, (w_exp - 1) // 2, 0)
        half_w = k.where(
            half_w > half_cap, half_cap, k.where(half_w < -half_cap, -half_cap, half_w)
        )
        hat_w = k.ldexp(weight, -2 * half_w)
        row_peak = (
            k.max(k.component_abs(stop_gradient(design)), axis=1)
            if prod(design.shape)
            else k.zeros((m,), dtype=k.real(y).dtype, like=y)
        )
        row_active = (w_mag > 0) & (row_peak > 0)
        h_row_exp = k.where(row_peak > 0, _peak_exponent(design, axis=1) - 1, 0)
        row_gram_exp = h_row_exp + half_w
        if m:
            min_exp = np.iinfo(np.int32).min // 4
            peak_gram_exp = k.max(k.where(row_active, row_gram_exp, min_exp))
            peak_gram_exp = k.where(k.all(~row_active), 0, peak_gram_exp)
        else:
            peak_gram_exp = k.zeros((), dtype=np.int32, like=y)
        design_det = stop_gradient(design)
        gram_h = k.where(
            row_active[:, None],
            k.ldexp(design_det, (half_w - peak_gram_exp)[:, None]),
            0,
        )
        norm_gram = (_adjoint(gram_h) * stop_gradient(hat_w)[None, :]) @ gram_h
        gram = k.ldexp(norm_gram, 2 * peak_gram_exp)
        status = _finite(status, gram)
        fits = k.all(~outside | (norm_gram == 0) | ~k.isfinite(norm_gram))
        status = k.maximum(status, k.where(fits, 0, int(Status.VIOLATED)))
        # Keep zero-weight columns for the signed update's weight derivative.
        # Only a missing row outside the envelope must be removed entirely.
        first = -k.max(k.where(design != 0, -indices[None, :], -n), axis=1)
        last = k.max(k.where(design != 0, indices[None, :], -1), axis=1)
        status = k.maximum(
            status, k.where(k.all(~row_active | (last - first <= width)), 0, int(Status.VIOLATED))
        )
        keep = (weight > 0) | (last - first <= width)
        columns = k.where(keep[None, :] & (status == 0), _adjoint(design), 0)
        u = k.scatter_add(k.ldexp(columns, half_w[None, :]), indices, n=n)
        factor, code = cholesky_update(factor, u, hat_w, bandwidth=width)
        status = k.maximum(status, code)
        linear_cols, status = _matrix_linear_and_check(
            columns, weight, y, indices, factor[0], rhs, status
        )
        linear = k.scatter_add(linear_cols, indices, n=n)
        factor, rhs = _guard_band_weights(factor, rhs + linear, weight, keep)
        return factor, rhs, status

    def condition(
        self, observation: Operator, y, *, noise=None, noise_precision=None
    ) -> OnlineGaussian:
        """Assimilate y = observation x + ε, preserving the prior's channel count.

        Supply exactly one noise covariance or precision. Zero scalar or
        diagonal precision omits the corresponding rows, including NaN data.
        Missing rows may contain NaN design entries in dense, diagonal,
        identity and selection observations, including a selection multiplied
        on the left by a dense or diagonal operator. Other operators must
        pass their checks as a whole.
        In a banded state, a missing row that would widen the band has a NaN
        precision derivative because no positive weight is admissible.
        A failed update poisons the entire state until explicitly recovered.
        """
        m, n = observation.shape
        if n != self._rhs.shape[0] or y.shape != (m, *self._rhs.shape[1:]):
            raise ValueError("observation and channel shapes must match the online state")
        d = prod(y.shape[1:])
        dense_state = self._kind == "dense"
        workspace = (
            2 * n * n + m * n + (n + m) * d + 2 * n
            if dense_state
            # Row weights and design entries remain even without channels.
            else 2 * prod(self._factor.shape) + n * d + m * max(1, d)
        )
        if (noise is None) == (noise_precision is None):
            raise ValueError("pass exactly one of noise and noise_precision")
        metric = noise if noise is not None else noise_precision
        correlated = isinstance(metric, Operator) and not isinstance(metric, (Diagonal, Identity))
        if correlated:
            workspace += 2 * m * m
        local = _local(observation, n)
        if self._kind == "diagonal":
            if local is None:
                raise ValueError("expected a selection or local observation")
            if isinstance(local[1], Dense) and local[1].shape[1] != 1:
                raise ValueError("mixed rows do not preserve diagonal precision")
            if correlated and m > 1:
                raise ValueError("a diagonal state requires independent observation noise")
        dense_size = max(n * n, m * n) if dense_state else 0
        if correlated:
            dense_size = max(dense_size, m * m)
        if dense_state and not correlated and local is not None and isinstance(local[1], Dense):
            # Repeated selections can make the masked mix wider than its expansion.
            columns = local[1].shape[1]
            dense_size = max(dense_size, m * columns)
            workspace += m * max(0, columns - n)
        if self._kind == "banded":
            if local is None:
                raise ValueError("expected a selection or local observation")
            mix = local[1]
            # A single selected coordinate expands to one index per row.
            # Only vector designs with independent weights stream the update.
            mixed = isinstance(mix, Dense) and mix.shape[1] != 1
            if mixed or correlated:
                columns = mix.shape[1] if mixed else m
                dense_size = max(dense_size, columns * columns, m * columns)
                # Repeated indices allow more columns than states. The k-by-m design
                # and k-by-d data term then exceed their scattered counterparts.
                workspace += columns * columns + max(n, columns) * m + max(0, columns - n) * d
        budget_inputs = (
            (self._factor, observation, y, metric)
            if isinstance(metric, Operator)
            else (self._factor, observation, y)
        )
        _budget(
            self.limits,
            budget_inputs,
            n,
            dense_size=dense_size,
            workspace=workspace,
        )
        weight, status = self._noise(m, noise, noise_precision)
        factor, rhs = self._safe()
        observed = _cast(y, rhs)
        if weight.ndim == 1:
            observed = _mask_missing(weight, observed)
        status = _finite(status, observed, weight)
        observed = k.where(status == 0, observed, 0)
        weight = k.where(status == 0, weight, 0)
        if dense_state:
            if weight.ndim == 1 and local is not None:
                indices, design, status = self._local_design(local, weight, status)
                if design.ndim == 1:
                    matches = indices[:, None] == k.arange(rhs, n=n)[None, :]
                    design = k.where(matches, design[:, None], 0)
                else:
                    design = k.transpose(k.scatter_add(k.transpose(design), indices, n=n))
            else:
                # General operators may have failed as a whole before rows are available.
                design, code = self._entries(observation)
                status = k.maximum(status, code)
                if weight.ndim == 1:
                    design = _mask_missing(weight, design)
            status = _finite(status, design)
            design = k.where(status == 0, design, 0)
            if weight.ndim == 2:
                # Per-row whitening scaling preserves mixed-scale rows while keeping
                # C @ design and C @ y from spuriously underflowing or overflowing.
                info = np.finfo(canonical_dtype(k.real(rhs)))
                half_cap = min(-info.minexp, info.maxexp - 1) // 2 - 2
                c_row_peak = (
                    k.max(k.component_abs(stop_gradient(weight)), axis=1)
                    if m
                    else k.zeros((m,), dtype=k.real(rhs).dtype, like=rhs)
                )
                _, c_row_raw = k.frexp(
                    k.where(k.isfinite(c_row_peak) & (c_row_peak > 0), c_row_peak, 1)
                )
                shift = k.where(c_row_peak > 0, c_row_raw - 1, 0)
                shift = k.where(
                    shift > half_cap, half_cap, k.where(shift < -half_cap, -half_cap, shift)
                )
                hat_c = k.ldexp(weight, -shift[:, None])
                design = hat_c @ design
                observed = hat_c @ observed
                weight = k.ldexp(k.ones((m,), like=rhs, dtype=k.real(rhs).dtype), 2 * shift)
            carry = factor, rhs, k.astype(status, dtype=np.int32)
            if m == 1:
                carry, _ = _potter_row(carry, (design[0], observed[0], weight[0]))
            elif m:
                carry, _ = k.scan(_potter_row, carry, (design, observed, weight))
            factor, rhs, status = carry
            status = _block_resolution(factor, design, weight, status)
        else:
            factor, rhs, status = self._local_update(factor, rhs, local, observed, weight, status)
        return self._commit(factor, rhs, status, self, observation, y, noise, noise_precision)

    @domain_function
    def mean(self) -> Result[Any]:
        """Return the posterior mean for each channel."""
        if self._kind == "dense":
            return self._answer(self._rhs)
        f, rhs = self._safe()
        if self._kind == "diagonal":
            f_real = k.real(stop_gradient(f))
            e_f = _floor_exp(f_real)
            half_exp = np.finfo(array_dtype(f_real)).maxexp // 2 - 4
            valid_f = (f_real > 0) & k.isfinite(f_real)
            scale = k.where(
                valid_f & (e_f < -half_exp),
                -1 - e_f,
                k.where(valid_f & (e_f > half_exp), -e_f, 0),
            )
            value = k.ldexp(rhs, _rows(scale, rhs)) / _rows(k.ldexp(f, scale), rhs)
        else:
            b = f.shape[0] - 1
            intermediate = k.banded_substitution(f, rhs, width=b)
            value = k.banded_substitution(f, intermediate, width=b, orientation="adjoint")
        return self._answer(value)

    def _answer(self, value):
        answer = _result(value, status=self.status)
        return replace(answer, value=_connect(answer.value, answer.status == 0, self))

    @domain_function
    def variance(self) -> Result[Any]:
        """Return marginal variances shared by every channel."""
        f, _ = self._safe()
        if self._kind == "dense":
            value = k.sum(k.real(f * k.conj(f)), axis=1)
        elif self._kind == "diagonal":
            value = 1 / k.real(f)
        else:
            value = k.banded_inverse_diagonal(f, width=f.shape[0] - 1)
        return self._answer(value)

    def as_gaussian(self) -> Gaussian:
        """Expose a law guarded by this state's stored status.

        A dense state forms its covariance from the root, which rounds the entries.
        `log_prob` on the state probes for a lost direction. This law does not.
        """
        f, _ = self._safe()
        is_dense = self._kind == "dense"
        if is_dense:
            operator = dense(f @ _adjoint(f), positive_definite)
        else:
            operator = (
                diag(f, positive_definite) if self._kind == "diagonal" else _band_precision(f)
            )
        make_law = self._law.from_covariance if is_dense else self._law.from_precision
        return make_law(
            guard_operator(operator, self.status),
            mean=self.mean.results(),
            limits=self.limits,
            errors=self.errors,
            event_axis=self.event_axis,
            verify_residuals=self.verify_residuals,
            rules=self._rules,
        )

    @domain_function
    def log_prob(self, x, *, event_axis: int | None = None) -> Result[Any]:
        """Return the log density of each event.

        A dense state forms its covariance from its root, and rounding can lose a
        direction that the observations have made sharp. The density is then
        `UNRESOLVED` if a fixed set of probes finds the loss. The probes can miss
        a direction that is nearly orthogonal to all of them.
        """
        law = self.as_gaussian()
        if self._kind != "dense":
            return law.log_prob.results(x, event_axis=event_axis)
        # The density and the check share one factorization of the covariance.
        law = law.factor()
        answer = law.log_prob.results(x, event_axis=event_axis)
        check = k.where(self._probes_resolved(law), 0, int(Status.UNRESOLVED))
        # A failure of the density itself says more than this check.
        status = k.where(
            answer.status == 0,
            k.astype(check, dtype=array_dtype(answer.status)),
            answer.status,
        )
        value = k.where(status == 0, answer.value, float("nan"))
        return replace(answer, value=_connect(value, status == 0, self, x), status=status)

    def _probes_resolved(self, law):
        """Look for a direction that S holds but the rounded Σ = S Sᴴ has lost.

        Rounding the entries of Σ moves the variance of vᴴ x by about
        ε Σⱼ |vⱼ|² Σⱼⱼ. A variance within 4ε of that sum can change by a quarter or
        more, even though every coordinate variance is accurate.

        One step of inverse iteration from four fixed starts proposes directions v,
        and S gives their variances. With the factor of Σ this takes O(n²), where a
        certificate over all directions would need another O(n³) decomposition. The
        smallest ratio is at most the ratio of any v, so apart from its own rounding
        the check refuses only a covariance that has lost a direction, and v needs no
        residual check. The converse fails. A sharp direction nearly orthogonal to
        all four starts, or a mixture of several sharp ones, can be missed.
        """
        root = stop_gradient(self._safe()[0])
        spread = k.sqrt(k.sum(k.real(root * k.conj(root)), axis=1))[:, None]
        index = k.astype(k.arange(root, n=root.shape[0]) + 1, dtype=spread.dtype)
        waves = k.astype(k.arange(root, n=4) + 1, dtype=spread.dtype)
        starts = k.cos(index[:, None] ** 2 * waves[None, :])
        probe = results(
            solve(law.covariance, k.astype(spread * starts, dtype=root.dtype)),
            limits=self.limits,
            rules=self._rules,
            verify_residuals=False,
        )
        # Weigh coordinates by their spreads, so their units do not matter.
        scaled = spread * stop_gradient(probe.value)
        peak = k.max(k.abs(scaled), axis=0)
        scaled = scaled / k.where(peak > 0, peak, 1)[None, :]
        rows = root / k.where(spread > 0, spread, 1)
        variance = k.sum(k.abs(_adjoint(rows) @ scaled) ** 2, axis=0)
        limit = 4 * np.finfo(canonical_dtype(spread)).eps * k.sum(k.abs(scaled) ** 2, axis=0)
        return k.all(variance > limit)

    @domain_function
    def sample(self, key, *, num_samples: int | None = None) -> Result[Any]:
        """Draw from the current law, with events on the prior's event axis."""
        return self.as_gaussian().sample.results(key, num_samples=num_samples)

    def predict(
        self, observation: Operator, *, noise=None, noise_precision=None, offset=None
    ) -> Gaussian:
        """Predict observation x + offset with optional strictly positive definite noise.

        This is a non-mutating observation prediction, not a time evolution.
        With both noise arguments omitted it is a noiseless pushforward.
        """
        state = self
        if noise_precision is not None:
            if isinstance(noise_precision, (float, int)) and noise_precision == 0:
                raise ValueError("prediction requires strictly positive precision")
            weight, status = self._noise(observation.shape[0], noise, noise_precision, strict=True)
            precision = (
                diag(weight, positive_definite)
                if weight.ndim == 1
                else dense(_adjoint(weight) @ weight, positive_definite)
            )
            # The predicted mean also depends on the validity of the noise
            # promise, even though it does not read the covariance.
            state = replace(self, status=k.astype(status, dtype=np.int32))
            noise_precision = precision
        return state.as_gaussian().predict(
            observation, noise=noise, noise_precision=noise_precision, offset=offset
        )


register_kinds(OnlineGaussian)
