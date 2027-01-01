"""Typed observation noise whiteners and scale-safe arithmetic for OnlineGaussian."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite, log2, prod
from typing import Any

import numpy as np

from .. import kernels as k
from .._domain import eye_like, pd_status, stop_gradient
from ..backends import array_dtype, canonical_dtype, scaled_mul3
from ..kernels.safe_math import Gate
from ..operators import Diagonal, Identity, Operator, dense, diag
from ..operators.positive_scalars import PositiveScalar
from ..properties import positive_definite
from ..result import Status
from ._common import _adjoint
from .geometry import _checked_entries


def _rows(weights: Any, values: Any) -> Any:
    return weights if values.ndim == 1 else weights[:, None]


def _cast(value: Any, like: Any) -> Any:
    val_dtype = array_dtype(value)
    like_dtype = array_dtype(like)
    if val_dtype.kind == "c" and like_dtype.kind != "c":
        raise ValueError("complex observations require a complex online prior")
    if val_dtype == like_dtype:
        return value
    return k.astype(value, dtype=like_dtype)


def _per_row(value: Any, rows: int, like: Any) -> Any:
    """Repeat a scalar or diagonal for each row, in the array library of `like`.

    Selecting entries copies their bits. A product with ones would turn a subnormal
    precision into zero where the processor flushes it, before any check could see it.
    """
    if isinstance(value, (np.ndarray, np.generic)) and value.dtype.kind in "fc":
        dtype = array_dtype(like) if value.dtype.kind == array_dtype(like).kind else value.dtype
        value = k.constant(like, value=value, dtype=dtype)
    if not hasattr(value, "shape") or array_dtype(value).kind not in "fc":
        return value * k.ones((rows,), like=like, dtype=like.dtype)
    return k.where(k.ones((rows,), like=like, dtype=np.bool_), value, 0)


def _diagonal_values(operator: Any, like: Any) -> Any:
    entries = _cast(operator.values, like)
    return k.conj(entries) if operator.orientation in ("adjoint", "conjugate") else entries


def _any_subnormal(x: Any) -> Any:
    """Scalar check for IEEE-754 subnormal entries (even under FTZ), real or complex."""
    x = stop_gradient(x)
    if array_dtype(x).kind == "c":
        return k.any_subnormal(k.real(x)) | k.any_subnormal(k.imag(x))
    return k.any_subnormal(x)


def _exact_nonzero(x: Any) -> Any:
    """Bit-exact nonzero mask (True for subnormals even under FTZ)."""
    x = stop_gradient(x)
    if array_dtype(x).kind == "c":
        return ~k.is_zero(k.real(x)) | ~k.is_zero(k.imag(x))
    return ~k.is_zero(x)


def _is_subnormal(x: Any) -> Any:
    """Elementwise IEEE-754 subnormal mask, even where hardware flushes to zero."""
    x = stop_gradient(x)
    if array_dtype(x).kind == "c":
        real, imag = k.real(x), k.imag(x)
        tiny = float(np.finfo(canonical_dtype(real)).tiny)
        return (~k.is_zero(real) & (k.abs(real) < tiny)) | (~k.is_zero(imag) & (k.abs(imag) < tiny))
    tiny = float(np.finfo(canonical_dtype(x)).tiny)
    return ~k.is_zero(x) & (k.abs(x) < tiny)


def _floor_exp(x: Any) -> Any:
    """Exact floor(log2(|x|)) for finite normal entries, minexp - 1 for subnormals, 0 for zero."""
    mag = k.component_abs(stop_gradient(x))
    info = np.finfo(canonical_dtype(mag))
    _, exp = k.frexp(k.where(k.isfinite(mag), mag, 0))
    normal_exp = k.where(_exact_nonzero(x), exp - 1, 0)
    return k.where(_is_subnormal(x), info.minexp - 1, normal_exp)


def _subnormal_units(x: Any) -> Any:
    """Each subnormal entry of a real array in units of the smallest one, and zero elsewhere.

    The bits of a subnormal number count those units. Reading them as an integer gives a
    normal number, also where every operation on the number itself would read zero.
    """
    x = stop_gradient(x)
    # XLA can reorder the folded bits of a transposed constant, so view a vector.
    flat = k.reshape(x, shape=(-1,))
    bits = np.dtype(f"int{np.finfo(canonical_dtype(x)).bits}")
    word = k.zeros((), dtype=bits, like=x).dtype
    units = k.astype(k.abs(flat).view(word), dtype=canonical_dtype(x))
    units = k.where(_is_subnormal(flat), k.where(flat.view(word) < 0, -units, units), 0)
    return k.reshape(units, shape=x.shape)


def _exponent(x: Any) -> Any:
    """Exact floor(log2(|x|)) for finite nonzero entries, also subnormal ones, 0 for zero."""
    x = stop_gradient(x)
    parts = (k.real(x), k.imag(x)) if array_dtype(x).kind == "c" else (x,)
    info = np.finfo(canonical_dtype(parts[0]))
    units = k.abs(_subnormal_units(parts[0]))
    for part in parts[1:]:
        units = k.maximum(units, k.abs(_subnormal_units(part)))
    return k.where(
        _is_wholly_subnormal(x), _floor_exp(units) + info.minexp - info.nmant, _floor_exp(x)
    )


def _is_wholly_subnormal(x: Any) -> Any:
    """Whether the larger component of each entry is subnormal."""
    return _exact_nonzero(x) & (k.component_abs(x) < float(np.finfo(canonical_dtype(x)).tiny))


def _scaled(x: Any, exponent: Any) -> Any:
    """`ldexp(x, exponent)` that also reads subnormal entries where the processor flushes them.

    The derivative is that of `ldexp`, at every entry.
    """
    info = np.finfo(canonical_dtype(x))
    parts = (k.real(x), k.imag(x)) if array_dtype(x).kind == "c" else (x,)
    moved = []
    for part in parts:
        units = _subnormal_units(part)
        # JAX 0.10 gives an arbitrary result for a subnormal number. Hand over a zero in
        # its place, which still carries the derivative, and add the exact value.
        normal = k.where(units == 0, part, part - stop_gradient(part))
        exact = k.ldexp(units, exponent + info.minexp - info.nmant)
        moved.append(k.ldexp(normal, exponent) + exact)
    return k.complex(*moved) if len(moved) == 2 else moved[0]


def mask_nonfinite(gate: Gate, x: Any) -> tuple[Any, Gate]:
    """Record nonfinite entries of `x` and zero them, or all of `x` once `gate` has failed.

    `Gate.check_finite` also zeroes the finite entries beside a new failure, so its
    result waits for a reduction over the whole array. Products only need finite
    operands, and masking by entry lets one pass compute them with the verdict.
    """
    finite = k.isfinite(stop_gradient(x))
    return k.where(finite & gate.ok, x, 0), gate.require(k.all(finite))


def _peak_exponent(x: Any, *, axis: int | None = None) -> Any:
    """Binary exponent of the largest finite component along ``axis`` (or globally)."""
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


def _scalar_pair3(a: Any, b: Any, c: Any, denom: Any = None) -> tuple[Any, Any]:
    """Order three factors into ``(p_ab, third)`` whose product equals ``a * b * c / denom``."""
    da, db, dc = canonical_dtype(a), canonical_dtype(b), canonical_dtype(c)
    if not (da == db == dc):
        dtype = np.result_type(da, db, dc)
        if da != dtype:
            a = k.astype(a, dtype=dtype)
        if db != dtype:
            b = k.astype(b, dtype=dtype)
        if dc != dtype:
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


def _mul3_div(a: Any, b: Any, c: Any, denom: Any = None, *, prefer_ab: bool = False) -> Any:
    """Multiply three arrays in magnitude-safe order with balanced AD on local paths."""
    if prefer_ab and denom is None:
        return scaled_mul3(a, b, c)
    p_ab, third = _scalar_pair3(a, b, c, denom)
    return p_ab * third


def _mul4(a: Any, b: Any, c: Any, d: Any, denom: Any = None) -> Any:
    """Multiply four arrays in magnitude-safe order without scaling cotangents."""
    da, db, dc, dd = (
        canonical_dtype(a),
        canonical_dtype(b),
        canonical_dtype(c),
        canonical_dtype(d),
    )
    if not (da == db == dc == dd):
        dtype = np.result_type(da, db, dc, dd)
        if da != dtype:
            a = k.astype(a, dtype=dtype)
        if db != dtype:
            b = k.astype(b, dtype=dtype)
        if dc != dtype:
            c = k.astype(c, dtype=dtype)
        if dd != dtype:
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


def _balanced_shift_pair(exponent: Any, left_exp: Any, right_exp: Any) -> tuple[Any, Any]:
    """Split nonpositive ``exponent`` into ``(s_left, s_right)`` balancing both operands."""
    target = (exponent + right_exp - left_exp) // 2
    s_left = k.where(target < exponent, exponent, k.where(target > 0, 0, target))
    return s_left, exponent - s_left


def _info_underflow_status(
    status: Any,
    term: Any,
    factors: tuple[Any, ...],
    prec_exp: Any,
    coord_rhs: Any,
    *,
    extra_exp: Any = 0,
) -> Any:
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
    true_exp = true_exp + extra_exp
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
    columns: Any,
    weight: Any,
    y: Any,
    indices: Any,
    factor_diag: Any,
    rhs: Any,
    status: Any,
    *,
    channel_shift: Any = None,
    weight_exp: Any = None,
) -> tuple[Any, Any]:
    """Compute ``(columns * (2^weight_exp * weight)) @ y`` and check entrywise underflow in 2D."""
    m = weight.shape[0]
    if not m or not prod(y.shape):
        linear_cols = (columns * weight[None, :]) @ y
        return linear_cols, status
    # Per row i, split any power-of-two weight exponent across columns and y before
    # attaching weight[i] to whichever side moves the intermediate closer to 1.
    if weight_exp is not None:
        c_row_exp = _peak_exponent(columns, axis=0) - 1
        y_row_exp = _peak_exponent(y, axis=1) - 1 if y.ndim == 2 else _floor_exp(y)
        s_c, s_y = _balanced_shift_pair(weight_exp, c_row_exp, y_row_exp)
        cols_eff = k.ldexp(columns, s_c[None, :])
        y_eff = k.ldexp(y, _rows(s_y, y))
    else:
        cols_eff, y_eff = columns, y
    c_row = k.max(k.component_abs(stop_gradient(cols_eff)), axis=0)
    y_row = (
        k.component_abs(stop_gradient(y_eff))
        if y.ndim == 1
        else k.max(k.component_abs(stop_gradient(y_eff)), axis=1)
    )
    w_row = k.abs(stop_gradient(weight))
    on_y = k.where(w_row < 1, y_row > c_row, y_row < c_row)
    left = cols_eff * k.where(on_y, 1, weight)[None, :]
    right = _rows(k.where(on_y, weight, 1), y_eff) * y_eff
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
    w_exp = _floor_exp(weight) if weight_exp is None else _floor_exp(weight) + weight_exp
    sub_c = _is_subnormal(columns)
    sub_w = _is_subnormal(weight)
    sub_y = _is_subnormal(y)
    if y.ndim == 1:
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
        w_unit = k.ldexp(w_mag_eff, -_floor_exp(weight))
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

            def _sum_scaled(mask_left: Any, right_mat: Any, _hi: Any = cw_hi, _lo: Any = cw_lo):
                m_hi = _hi if mask_left is None else k.where(mask_left, _hi, 0)
                m_lo = _lo if mask_left is None else k.where(mask_left, _lo, 0)
                return (m_hi @ right_mat) + k.ldexp(m_lo @ right_mat, -headroom)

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


@dataclass(frozen=True)
class DiagonalWhitener:
    """Independent per-row observation precision ``W = diag(2^exponent * weight)``.

    Storing an optional binary exponent prevents ``1 / noise`` from flushing to zero or
    subnormals when ``noise > 8.5e37`` (float32) or ``noise > 4.5e307`` (float64), while
    keeping ``exponent=None`` and ``C^inf``-smooth ``w = 0`` derivatives for precision inputs.
    """

    weight: Any
    exponent: Any | None = None

    @property
    def rows(self) -> int:
        return int(self.weight.shape[0])

    def mask_missing(self, values: Any) -> Any:
        """Zero out nonfinite entries on zero-weight rows while preserving finite w=0 AD."""
        return k.where((_rows(self.weight, values) == 0) & ~k.isfinite(values), 0, values)

    def sanitize(self, gate: Gate) -> tuple[DiagonalWhitener, Gate]:
        # A constant weight stays constant, since it does not depend on the gate.
        finite = k.isfinite(stop_gradient(self.weight))
        weight = k.where(finite, self.weight, 0)
        return DiagonalWhitener(weight, self.exponent), gate.require(k.all(finite))

    def effective_exp(self) -> Any:
        base = _floor_exp(self.weight)
        return base if self.exponent is None else base + self.exponent

    def weighted_product(self, left: Any, right: Any) -> Any:
        """Compute ``left * (2^exponent * weight) * right`` without intermediate underflow."""
        w = _rows(self.weight, right)
        if self.exponent is None or not prod(right.shape):
            return _mul3_div(left, w, right, prefer_ab=True)
        exp = _rows(self.exponent, right)
        s_left, s_right = _balanced_shift_pair(exp, _floor_exp(left), _floor_exp(right))
        return _mul3_div(k.ldexp(left, s_left), w, k.ldexp(right, s_right), prefer_ab=True)

    def scaled_cholesky_weights(self, half_cap: int) -> tuple[Any, Any]:
        """Split ``2^exponent * weight`` into ``(half_exp, hat_w)`` with ``hat_w`` near 1."""
        w_mag = k.abs(stop_gradient(self.weight))
        w_exp = self.effective_exp()
        half = k.where(w_mag > 0, w_exp // 2, 0)
        half = k.where(half > half_cap, half_cap, k.where(half < -half_cap, -half_cap, half))
        rem = -2 * half if self.exponent is None else self.exponent - 2 * half
        return half, k.ldexp(self.weight, rem)

    def potter_rows(self, design: Any, observed: Any) -> tuple[Any, Any, Any, Any]:
        """Return ``(design, observed, weight, weight_exp)`` without preshifting rows."""
        return design, observed, self.weight, self.exponent

    def precision_operator(self) -> Operator:
        w = self.weight if self.exponent is None else k.ldexp(self.weight, self.exponent)
        return diag(w, positive_definite)


@dataclass(frozen=True)
class RootWhitener:
    """Correlated observation precision root ``C`` with ``W = Cᴴ C`` (shape ``(m, m)``)."""

    root: Any

    @property
    def rows(self) -> int:
        return int(self.root.shape[0])

    def mask_missing(self, values: Any) -> Any:
        return values

    def sanitize(self, gate: Gate) -> tuple[RootWhitener, Gate]:
        root, gate = gate.check_finite(self.root)
        return RootWhitener(root), gate

    def potter_rows(self, design: Any, observed: Any) -> tuple[Any, Any, Any, Any]:
        """Equilibrate rows of ``C`` by exact powers of two and whiten ``(design, observed)``."""
        m = self.rows
        info = np.finfo(canonical_dtype(k.real(observed)))
        half_cap = min(-info.minexp, info.maxexp - 1) // 2 - 2
        c_row_peak = (
            k.max(k.component_abs(stop_gradient(self.root)), axis=1)
            if m
            else k.zeros((m,), dtype=k.real(observed).dtype, like=observed)
        )
        _, c_row_raw = k.frexp(k.where(k.isfinite(c_row_peak) & (c_row_peak > 0), c_row_peak, 1))
        shift = k.where(c_row_peak > 0, c_row_raw - 1, 0)
        shift = k.where(shift > half_cap, half_cap, k.where(shift < -half_cap, -half_cap, shift))
        hat_c = k.ldexp(self.root, -shift[:, None])
        weight = k.ldexp(k.ones((m,), like=observed, dtype=k.real(observed).dtype), 2 * shift)
        return hat_c @ design, hat_c @ observed, weight, None

    def precision_operator(self) -> Operator:
        return dense(_adjoint(self.root) @ self.root, positive_definite)


NoiseWhitener = DiagonalWhitener | RootWhitener


def is_correlated(metric: Any) -> bool:
    """Whether a noise covariance or precision needs a matrix root to whiten it."""
    return isinstance(metric, Operator) and not isinstance(metric, (Diagonal, Identity))


def prepare_whitener(
    rows: int,
    like: Any,
    noise: Any,
    noise_precision: Any,
    entries_fn: Any,
    status: Any,
    *,
    strict: bool = False,
) -> tuple[NoiseWhitener, Gate]:
    """Validate observation noise or precision and return a typed whitener and status gate."""
    if (noise is None) == (noise_precision is None):
        raise ValueError("pass exactly one of noise and noise_precision")
    value = noise if noise is not None else noise_precision
    gate = Gate.start(status)
    if isinstance(value, Operator):
        if value.shape != (rows, rows):
            raise ValueError("noise shape must match observation rows")
        if not is_correlated(value):
            value = _diagonal_values(value, like) if isinstance(value, Diagonal) else 1.0
        else:
            matrix, code = entries_fn(value)
            gate = gate.merge(code)
            # Scale by an exact power of two before pd_status so broadcast division
            # inside pd_status never forms a subnormal 1/scale on extreme matrices.
            if rows:
                m_abs = k.component_abs(stop_gradient(matrix))
                m_peak = k.max(k.where(k.isfinite(m_abs), m_abs, 0))
                _, m_exp = k.frexp(k.where(m_peak > 0, m_peak, 1))
                pd_matrix = _scaled(matrix, -k.where(m_peak > 0, m_exp - 1, 0))
            else:
                pd_matrix = matrix
            gate = gate.merge(pd_status(pd_matrix))
            eye = eye_like(rows, like)
            matrix = gate.sanitize(matrix, fallback=eye)
            # Jacobi diagonal equilibration preserves mixed-scale diagonals
            # while keeping Cholesky and triangular solves well-scaled.
            diag_mag = k.abs(k.real(k.diagonal(stop_gradient(matrix))))
            info = np.finfo(canonical_dtype(diag_mag))
            half_cap = min(-info.minexp, info.maxexp - 1) // 2 - 2
            _, d_exp = k.frexp(k.where(k.isfinite(diag_mag) & (diag_mag > 0), diag_mag, 1))
            half = (d_exp - 1) // 2
            half = k.where(half > half_cap, half_cap, k.where(half < -half_cap, -half_cap, half))
            scaled = _scaled(matrix, -(half[:, None] + half[None, :]))
            root = k.cholesky(scaled)
            c = _adjoint(root) if noise is None else k.solve_triangular(root, eye, lower=True)
            scaled_c = k.ldexp(c, half[None, :] if noise is None else -half[None, :])
            return RootWhitener(scaled_c), gate
    if isinstance(value, PositiveScalar):
        value = value.value
        strict = True
    literal = value if isinstance(value, (int, float)) and not isinstance(value, bool) else None
    if getattr(value, "shape", ()) not in ((), (rows,)):
        raise ValueError("noise must be scalar, diagonal or a square operator")
    semidefinite = noise is None and not strict
    if literal is not None and isfinite(literal):
        real_dtype = np.finfo(array_dtype(like)).dtype
        real_info = np.finfo(real_dtype)
        hi_thresh = float(2.0 ** (real_info.maxexp // 2 - 4))
        tiny = float(real_info.tiny)
        fmax = float(real_info.max)
        if 0 <= literal <= fmax:
            rounded = float(real_dtype.type(literal))
            if noise is None and (rounded > 0 or (semidefinite and rounded == 0)):
                w = k.broadcast_to(k.constant(like, value=rounded, dtype=real_dtype), shape=(rows,))
                return DiagonalWhitener(w), gate
            if noise is not None and tiny <= rounded <= hi_thresh:
                inv_w = float(real_dtype.type(1.0) / real_dtype.type(rounded))
                if tiny <= inv_w <= fmax:
                    w = k.broadcast_to(
                        k.constant(like, value=inv_w, dtype=real_dtype), shape=(rows,)
                    )
                    return DiagonalWhitener(w), gate
    value = _per_row(value, rows, like)
    value, code = _checked_entries(value, semidefinite=semidefinite)
    gate = gate.merge(code)
    w = k.real(_cast(value, like))
    if noise is None:
        return DiagonalWhitener(w), gate
    # Normalize extreme noise variances (> 2^(maxexp // 2 - 4): ~1.15e18 f32, ~8.4e152 f64)
    # by an exact even power of two so w * 2^shift in [1, 4), keeping 1 / (w * 2^shift) in
    # (0.25, 1] and its derivative -1 / (w * 2^shift)^2 O(1) without overflow or FTZ.
    real_info = np.finfo(canonical_dtype(w))
    hi_thresh = float(2.0 ** (real_info.maxexp // 2 - 4))
    if literal is not None and literal <= hi_thresh:
        # The size of a Python number is known before tracing.
        return DiagonalWhitener(1 / w), gate
    w_det = stop_gradient(w)
    large = k.isfinite(w_det) & (w_det > hi_thresh)
    _, w_exp = k.frexp(k.where(large, w_det, 1))
    shift = k.where(large, -2 * ((w_exp - 1) // 2), 0)
    return DiagonalWhitener(1 / k.ldexp(w, shift), exponent=shift), gate
