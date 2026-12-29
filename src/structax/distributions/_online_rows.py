"""Row preparation, local missing-row masking, and Potter assimilation for OnlineGaussian."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import prod
from typing import Any

import numpy as np

from .. import kernels as k
from .._domain import stop_gradient
from ..backends import array_dtype, backend_of, canonical_dtype
from ..kernels.safe_math import Gate, weighted_norm_sq
from ..operators import Dense, Diagonal, Identity, Operator, Product, Selection
from ..operators.helpers import checked_index_data
from ._online_noise import (
    NoiseWhitener,
    RootWhitener,
    _any_subnormal,
    _cast,
    _diagonal_values,
    _is_subnormal,
    _rows,
    _scalar_pair3,
    mask_nonfinite,
)

Hold = Callable[[str, Any], Any]
"""Checks a named array against the storage planned for it, and returns the array."""


@dataclass(frozen=True, eq=False)
class LocalObservation:
    """An observation of selected coordinates, optionally mixed on the left."""

    selection: Operator
    mix: Operator | None

    @property
    def columns(self) -> int | None:
        """Selected coordinates that each row mixes, or None when each row reads one.

        A single selected coordinate expands to one index per row.
        """
        if isinstance(self.mix, Dense) and self.mix.shape[1] != 1:
            return self.mix.shape[1]
        return None


def describe_local(observation: Operator, n: int) -> LocalObservation | None:
    """Describe local observation storage without reading any observation entry."""
    if observation.shape[1] != n:
        raise ValueError("observation width must match the prior")
    mix: Operator | None = None
    if isinstance(observation, Product) and len(observation.factors) == 2:
        mix, observation = observation.factors
        if not isinstance(mix, (Dense, Diagonal)) or not isinstance(observation, Selection):
            return None
    if isinstance(observation, (Diagonal, Identity)) or (
        isinstance(observation, Selection) and observation.orientation in ("plain", "conjugate")
    ):
        return LocalObservation(observation, mix)
    return None


@dataclass(frozen=True)
class PreparedLocalRows:
    """Row-local design, indices, observations, whitener, and accumulated status gate."""

    indices: Any
    design: Any
    observed: Any
    whitener: NoiseWhitener
    gate: Gate


@dataclass(frozen=True)
class PreparedDenseRows:
    """Prepared dense design, observations, row weights, optional exponents, and status gate."""

    design: Any
    observed: Any
    weight: Any
    weight_exp: Any | None
    gate: Gate


def _prepare_local_design(
    local: LocalObservation,
    rhs: Any,
    whitener: NoiseWhitener,
    entries_fn: Any,
    gate: Gate,
    hold: Hold | None = None,
) -> tuple[Any, Any, Gate]:
    """Extract local design entries, keeping row-local validity until after missing-row omission."""
    m, n = whitener.rows, rhs.shape[0]
    selection, mix = local.selection, local.mix
    if isinstance(selection, Selection):
        indices, _ = checked_index_data(selection.indices, n)
        gate = gate.merge(selection.index_status())
    else:
        indices = k.arange(rhs, n=n)
    if isinstance(mix, Dense):
        design, _ = entries_fn(mix)
        if hold is not None:
            design = hold("mix", design)
        if local.columns is None:
            # Every row scales the same selected coordinate.
            indices = indices + k.zeros((m,), like=indices, dtype=indices.dtype)
            design = design[:, 0]
    elif isinstance(selection, Diagonal) or isinstance(mix, Diagonal):
        design = _diagonal_values(mix if mix is not None else selection, rhs)
    else:
        design = k.ones((m,), dtype=rhs.dtype, like=rhs)
    design = whitener.mask_missing(design)
    design, gate = gate.check_finite(design)
    return indices, design, gate


def prepare_local_rows(
    local: LocalObservation,
    y: Any,
    rhs: Any,
    whitener: NoiseWhitener,
    entries_fn: Any,
    gate: Gate,
) -> PreparedLocalRows:
    """Prepare local rows, masking missing rows before recording finiteness failures."""
    observed = whitener.mask_missing(_cast(y, rhs))
    whitener, gate = whitener.sanitize(gate)
    observed, gate = gate.check_finite(observed)
    indices, design, gate = _prepare_local_design(local, rhs, whitener, entries_fn, gate)
    return PreparedLocalRows(indices, design, observed, whitener, gate)


def prepare_dense_rows(
    observation: Operator,
    local: LocalObservation | None,
    y: Any,
    rhs: Any,
    whitener: NoiseWhitener,
    entries_fn: Any,
    gate: Gate,
    hold: Hold,
) -> PreparedDenseRows:
    """Prepare dense design and observations, preserving row-local validity on local layouts.

    Pass `local=None` for correlated noise, whose whitening combines the rows.
    `hold` checks a dense mix before it expands to one column per state.
    """
    n = rhs.shape[0]
    observed = whitener.mask_missing(_cast(y, rhs))
    whitener, gate = whitener.sanitize(gate)
    observed, gate = mask_nonfinite(gate, observed)
    if local is not None:
        indices, design, gate = _prepare_local_design(local, rhs, whitener, entries_fn, gate, hold)
        if design.ndim == 1:
            matches = indices[:, None] == k.arange(rhs, n=n)[None, :]
            design = k.where(matches, design[:, None], 0)
        else:
            design = k.transpose(k.scatter_add(k.transpose(design), indices, n=n))
    else:
        # General operators may have failed as a whole before rows are available.
        design, code = entries_fn(observation)
        gate = gate.merge(code)
        design = whitener.mask_missing(design)
    design, gate = mask_nonfinite(gate, design)
    design, observed, weight, weight_exp = whitener.potter_rows(design, observed)
    if isinstance(whitener, RootWhitener):
        # Combining finite rows can still overflow.
        design, gate = mask_nonfinite(gate, design)
    return PreparedDenseRows(design, observed, weight, weight_exp, gate)


def guard_band_weights(factor: Any, rhs: Any, weight: Any, keep: Any) -> tuple[Any, Any]:
    """A missing wide row is valid only at zero weight, with no weight derivative."""

    def tangent(inputs: Any, directions: Any, outputs: Any):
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

    def pullback(inputs: Any, outputs: Any, seeds: Any):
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


def _potter_underflow_ok(
    root: Any,
    row_det: Any,
    u_det: Any,
    column: Any,
    mean: Any,
    innovation: Any,
    w_det: Any,
    gain: Any,
    u_max: Any,
    rescale: Any,
    w_exp: Any = None,
    *,
    xp: Any = None,
    real_dtype: Any = None,
    row_complex: bool | None = None,
    w_complex: bool | None = None,
) -> Any:
    """Cold check for dense Potter when u/column has tiny entries or inputs are subnormal."""
    if xp is None:
        xp = backend_of(root)
    ops = xp.kernels
    stop = xp.stop_gradient
    if real_dtype is None:
        real_dtype = canonical_dtype(ops["real"](u_det))
    if row_complex is None:
        row_complex = array_dtype(row_det).kind == "c"
    if w_complex is None:
        w_complex = array_dtype(w_det).kind == "c"
    info = np.finfo(real_dtype)
    eps = float(info.eps)
    tiny = float(info.tiny)
    fmax = float(info.max)
    scale = float(2.0 ** ((-info.minexp) // 2))

    where = ops["where"]
    maximum = ops["maximum"]
    comp_abs = ops["component_abs"]
    all_fn = ops["all"]
    max_fn = ops["max"]
    isfinite = ops["isfinite"]
    is_zero = ops["is_zero"]
    any_subnormal = ops["any_subnormal"]
    real = ops["real"]
    imag = ops["imag"]
    abs_fn = ops["abs"]
    ldexp = ops["ldexp"]
    matmul = ops["matmul"]

    u_mag = comp_abs(u_det)
    row_mag = comp_abs(row_det)
    zero_s = ops["zeros"](like=u_mag, shape=(), dtype=real_dtype)
    fmax_s = ops["ones"](like=u_mag, shape=(), dtype=real_dtype) * fmax

    innov_mag = comp_abs(stop(innovation))
    innov_max = innov_mag if innov_mag.ndim == 0 else max_fn(innov_mag)
    w_nz = (~is_zero(real(w_det)) | ~is_zero(imag(w_det))) if w_complex else ~is_zero(w_det)
    active_obs = w_nz & (innov_max > 0)
    alpha2_det = 1 + stop(gain)
    col_mag = comp_abs(stop(column))
    col_max = max_fn(col_mag)
    mean_old_mag = comp_abs(stop(mean))

    # Any normal product a * b < tiny requires both a < 1 and b < 1, so scaling
    # [tiny, 1) entries by scale = 2^(-minexp/2) gives (1/tiny) * |S|@|u| and
    # (1/tiny) * |row|@|S| without underflow or overflow down to tiny².
    s_abs = comp_abs(stop(root))
    s_row_max = max_fn(s_abs, axis=1)
    s_max = max_fn(s_row_max)
    coord_scale = maximum(mean_old_mag, _rows(s_row_max, mean_old_mag))

    # Per-channel bound on tiny * (w * |innov| / alpha²) without overflow or FTZ literals.
    g_hi = maximum(w_det, innov_mag)
    g_lo = where(w_det >= innov_mag, innov_mag, w_det)
    tiny_g = ((tiny * g_hi) / alpha2_det) * g_lo
    if w_exp is not None:
        tiny_g = ldexp(tiny_g, w_exp)
    tiny_g_fin = isfinite(tiny_g)
    tiny_g_safe = where(tiny_g_fin, tiny_g, fmax_s)
    sub_g = 0.5 * tiny_g

    mean_ch_max = max_fn(mean_old_mag, axis=0)
    col_true_max = where(rescale, where(rescale, col_max, 0) * where(rescale, u_max, 0), col_max)
    if w_exp is not None:
        tiny_s = ops["ones"](like=u_mag, shape=(), dtype=real_dtype) * tiny
        col_hi = col_true_max >= ldexp(tiny_s, -w_exp)
        col_est = where(col_hi, ldexp(col_true_max, w_exp), col_true_max)
        step_est_ch = (col_est * (w_det / alpha2_det)) * innov_mag
        step_est_ch = where(col_hi, step_est_ch, ldexp(step_est_ch, w_exp))
    else:
        step_est_ch = (col_true_max * (w_det / alpha2_det)) * innov_mag
    global_scale = maximum(
        maximum(mean_ch_max, where(isfinite(step_est_ch), step_est_ch, 0)),
        s_max,
    )
    row_has_sub = (
        (any_subnormal(real(row_det)) | any_subnormal(imag(row_det)))
        if row_complex
        else any_subnormal(row_det)
    )
    sub_row_est = (sub_g * s_max) * s_max
    sub_row_lost = row_has_sub & ~all_fn(
        ~((sub_row_est >= tiny) & (sub_row_est >= eps * global_scale))
    )
    if w_complex:
        wr, wi = real(w_det), imag(w_det)
        w_is_sub = (~is_zero(wr) & (abs_fn(wr) < tiny)) | (~is_zero(wi) & (abs_fn(wi) < tiny))
    else:
        w_is_sub = ~is_zero(w_det) & (abs_fn(w_det) < tiny)
    sub_w_est = 0.5 * (((tiny * innov_mag) / alpha2_det) * col_true_max)
    sub_w_lost = (
        w_is_sub & (u_max > 0) & ~all_fn(~((sub_w_est >= tiny) & (sub_w_est >= eps * global_scale)))
    )

    s_up = where((s_abs >= tiny) & (s_abs < 1), s_abs, 0) * scale
    row_norm_abs = where(row_mag >= tiny, row_mag, 0)
    row_up = where((row_mag >= tiny) & (row_mag < 1), row_mag, 0) * scale
    u_norm_abs = where(u_mag >= tiny, u_mag, 0)
    u_up = where((u_mag >= tiny) & (u_mag < 1), u_mag, 0) * scale

    abs_u = matmul(row_norm_abs, s_abs)
    abs_u_up = matmul(row_up, s_up)
    u_flushed_up = where((u_mag < tiny) & (abs_u < tiny), abs_u_up, 0)
    u_peak = max_fn(u_flushed_up)
    u_pos = u_peak > 0
    u_unit = where(u_pos, u_flushed_up / where(u_pos, u_peak, 1), 0)

    abs_col_and_u = matmul(s_abs, ops["stack"](u_norm_abs, u_unit, axis=1))
    abs_col = abs_col_and_u[:, 0]
    u_lost_unit = abs_col_and_u[:, 1]
    u_peak_g = where(
        tiny_g_fin,
        u_peak * tiny_g_safe,
        where(u_pos, fmax_s, zero_s),
    )
    u_peak_g = where(isfinite(u_peak_g), u_peak_g, fmax_s)
    u_lost_mean = _rows(u_lost_unit, mean_old_mag) * u_peak_g

    abs_col_up = matmul(s_up, u_up)
    col_lost_mean = where(
        tiny_g_fin,
        _rows(abs_col_up, mean_old_mag) * tiny_g_safe,
        where(_rows(abs_col_up, mean_old_mag) > 0, fmax_s, zero_s),
    )

    col_flushed = ~rescale & ~all_fn(
        ~(
            _rows((col_mag < tiny) & (abs_col < tiny), mean_old_mag)
            & (col_lost_mean >= tiny)
            & (col_lost_mean >= eps * coord_scale)
        )
    )
    u_flushed = ~all_fn(~((u_lost_mean >= tiny) & (u_lost_mean >= eps * coord_scale)))
    rescaled_flushed = (
        rescale & (col_max < tiny) & ~all_fn(~((tiny_g >= tiny) & (tiny_g >= eps * global_scale)))
    )
    return ~active_obs | (
        ~sub_row_lost & ~sub_w_lost & ~col_flushed & ~u_flushed & ~rescaled_flushed
    )


def potter_row(
    carry: tuple[Any, Any, Any], data: tuple[Any, ...], hold: Hold
) -> tuple[Any, Any, Any]:
    """Assimilate one row with covariance S Sᴴ and smooth updates at zero weight.

    The row and the carry must be finite, but the new root and mean may not be.
    `hold` checks the row's image under the root and the update column.
    """
    root, mean, status = carry
    row, observed, weight, w_exp = (*data, None)[:4]
    gate = Gate.start(status)
    info = np.finfo(canonical_dtype(k.real(root)))
    tiny = float(info.tiny)
    half_exp = None if w_exp is None else w_exp // 2

    def whitened(image: Any) -> Any:
        return image if half_exp is None else k.ldexp(image, half_exp)

    image = hold("projection", k.conj(row @ root))
    # The root contracts by alpha = sqrt(1 + gain) along u. Allow diffuse
    # priors but leave a margin below 1/eps for forming S Sᴴ in as_gaussian.
    # Each term bounds the gain from below, so an entry above the limit, or a
    # nonfinite one, already refutes it. Masking such entries one at a time keeps
    # every later product finite, since even a zero recovery cotangent times
    # infinity is NaN. It also lets one pass over the row reach all verdicts.
    gain_limit = info.eps**-0.75
    w_det = stop_gradient(weight)
    image_det = stop_gradient(image)
    image_w = whitened(image_det)
    admissible = k.real((k.conj(image_w) * w_det) * image_w) <= gain_limit
    u = k.where(admissible, image, 0)
    u_w = whitened(u)
    gain = weighted_norm_sq(u_w, weight, ops=k)
    # Even finite predictions and observations can overflow on subtraction,
    # poisoning a zero gain.
    innovation = observed - row @ mean
    gate = gate.require(
        k.all(admissible) & (gain <= gain_limit) & k.all(k.isfinite(stop_gradient(innovation)))
    )
    safe_innov = gate.sanitize(innovation)

    # Rescale u only when it is tiny relative to row (small S), so that a normal
    # update multiplies the stored root by u itself.
    u_det, row_det = stop_gradient(u), stop_gradient(row)
    u_mag = k.where(admissible, k.component_abs(image_det), 0)
    if prod(row.shape):
        u_max, row_max = k.max(u_mag), k.max(k.component_abs(row_det))
    else:
        u_max = row_max = k.zeros((), dtype=u_mag.dtype, like=u_mag)
    rescale = (u_max >= tiny) & (u_max < tiny**0.75) & (u_max < 0.5 * row_max)
    u_scale = k.where(rescale, u_max, 1)
    column = hold("projection", root @ (u / u_scale))
    # A small weight can keep the gain finite even when S u overflows.
    # Keep infinity out of the weight pullback on recovered lanes.
    column, gate = mask_nonfinite(gate, column)
    weight = gate.sanitize(weight)
    alpha = k.sqrt(1 + gate.sanitize(gain))

    p_ab, third = _scalar_pair3(u_scale, weight, safe_innov, alpha * alpha)
    if w_exp is not None:
        # Absorb as much of the negative power-of-two shift into p_ab as its magnitude
        # supports (keeping p_ab_s ~ O(1) so neither JVP nor VJP overflows near fmax),
        # and apply any remaining shift elementwise on column to avoid flushing small entries.
        p_mag = k.component_abs(stop_gradient(p_ab))
        p_nz = (p_mag > 0) & k.isfinite(p_mag)
        _, p_exp = k.frexp(k.where(p_nz, p_mag, 1))
        p_exp = k.where(p_nz, p_exp - 1, 0)
        neg_w = -w_exp
        pos_p = k.where(p_exp > 0, p_exp, 0)
        e_p = -k.where(pos_p < neg_w, pos_p, neg_w)
        e_rem = w_exp - e_p
        p_ab_s = k.ldexp(p_ab, e_p)
        tiny_s = k.ones((), dtype=u_mag.dtype, like=u_mag) * tiny
        col_r = _rows(column, mean)
        col_thresh = k.ldexp(tiny_s, -e_rem)
        col_big = k.component_abs(stop_gradient(col_r)) >= col_thresh
        col_m = k.where(col_big, k.ldexp(col_r, e_rem), col_r)
        delta_mean = (col_m * p_ab_s) * third
        delta_mean = k.where(col_big, delta_mean, k.ldexp(delta_mean, e_rem))
    else:
        delta_mean = (_rows(column, mean) * p_ab) * third
    mean_new = mean + delta_mean

    # Dividing a small weight by alpha² can flush it to zero. Apply it to
    # the column first, keeping division first for large weights.
    small = weight < 1
    scaled_w = k.where(rescale, weight * u_scale, weight)
    root_col = k.where(small, scaled_w, 1) * column
    root_w = k.where(small, 1, scaled_w)
    # S' = S - c (S u) uᴴ gives 2c - c² ||u||² = weight / alpha².
    # Split any even power-of-two noise shift equally across scaled and u_w so
    # neither factor underflows before their outer product.
    scaled = (root_w / (alpha * (alpha + 1))) * root_col
    if half_exp is not None:
        scaled = k.ldexp(scaled, half_exp)
    root_new = root - scaled[:, None] * k.conj(u_w)[None, :]

    # Cold O(n²) flush/subnormal check runs only when some entry is < tiny or subnormal
    # and is decoupled from the root/mean updates (which remain finite on underflow).
    if prod(row.shape) and prod(mean.shape):
        col_mag = k.component_abs(stop_gradient(column))
        need_check = gate.ok & (
            ~k.all((col_mag >= tiny) & (u_mag >= tiny))
            | _any_subnormal(row_det)
            | _is_subnormal(w_det)
        )

        xp = backend_of(root)
        u_real_dtype = canonical_dtype(k.real(u_det))
        row_complex = array_dtype(row_det).kind == "c"
        w_complex = array_dtype(w_det).kind == "c"

        def check_underflow() -> Any:
            return _potter_underflow_ok(
                root,
                row_det,
                u_det,
                column,
                mean,
                innovation,
                w_det,
                gain,
                u_max,
                rescale,
                w_exp,
                xp=xp,
                real_dtype=u_real_dtype,
                row_complex=row_complex,
                w_complex=w_complex,
            )

        if not xp.is_concrete(need_check):
            skipped = k.ones((), dtype=np.bool_, like=gate.ok)
            gate = gate.require(xp.cond(need_check, check_underflow, lambda: skipped))
        elif need_check:
            # Eager JAX would compile a conditional again for each new closure.
            gate = gate.require(check_underflow())

    return root_new, mean_new, gate.status


def block_resolution(
    root: Any, design: Any, weight: Any, status: Any, *, weight_exp: Any = None
) -> Any:
    """Compare one block's observed precision to final marginal variances (grouping-local).

    The variances are the row norms of the root as it is stored. An infinite or NaN
    entry makes its row's norm fail the comparison even for an unobserved coordinate,
    so a resolved root is also finite.
    """
    # Later rows can resolve directions left uncertain by the first row.
    # Compare the whole block's observed precision to the final marginal
    # variances, requiring half the digits to survive as in batch conditioning.
    # The verdict belongs to this block: it neither sees earlier blocks nor
    # anticipates later ones, so it depends on how the rows are grouped.
    gate = Gate.start(status)
    root = stop_gradient(root)
    variance = k.sum(k.real(root * k.conj(root)), axis=1)
    # The order of these products decides the verdict within rounding of the limit.
    w_root = k.sqrt(stop_gradient(weight))
    if weight_exp is not None:
        w_root = k.ldexp(w_root, weight_exp // 2)
    # The mask also keeps a compiler from regrouping the square as w |h|², which can
    # overflow or vanish when the weight is a constant.
    weighted = gate.sanitize(w_root[:, None] * stop_gradient(design))
    precision = k.sum(k.abs(weighted) ** 2, axis=0)
    limit = np.finfo(canonical_dtype(variance)).eps ** -0.5
    return gate.require(~gate.ok | k.all(precision * variance <= limit)).status
