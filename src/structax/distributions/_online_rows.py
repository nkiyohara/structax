"""Row preparation, local missing-row masking, and Potter assimilation for OnlineGaussian."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import prod
from typing import Any

import numpy as np

from .. import kernels as k
from .._domain import stop_gradient
from ..backends import backend_of, canonical_dtype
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


@dataclass(frozen=True)
class _RowUpdate:
    """Detached values of one Potter update, as its underflow checks read them."""

    xp: Any
    root: Any
    row: Any
    row_subnormal: Any
    u_mag: Any
    u_max: Any
    rescale: Any
    col_mag: Any
    mean_mag: Any
    innov_mag: Any
    weight: Any
    weight_exp: Any | None
    weight_subnormal: Any
    alpha2: Any

    @property
    def info(self) -> Any:
        return np.finfo(canonical_dtype(self.u_mag))

    def scalar(self, value: float) -> Any:
        """A constant array, which unlike a literal keeps its dtype in every product."""
        return self.xp.kernels["ones"](like=self.u_mag, shape=(), dtype=self.u_mag.dtype) * value


def _flushed_step(update: _RowUpdate) -> Any:
    """Bound tiny * w |innovation| / alpha² per channel.

    This is how far the mean moves for a product just below the smallest normal
    number. The order of the factors avoids overflow and flushed literals.
    """
    ops, w, innov = update.xp.kernels, update.weight, update.innov_mag
    high = ops["maximum"](w, innov)
    low = ops["where"](w >= innov, innov, w)
    step = ((float(update.info.tiny) * high) / update.alpha2) * low
    return step if update.weight_exp is None else ops["ldexp"](step, update.weight_exp)


def _potter_underflow_risk(update: _RowUpdate, step: Any) -> Any:
    """Whether `_potter_underflow_ok` could fail, without a pass over the root.

    An entry of u or the column below `tiny` is either a true zero or lost at most
    n products, each below `tiny`. `_potter_underflow_ok` rejects a loss only when
    it moves some mean by eps times the largest entry in that row of the root.
    A lost entry of u moves row i by at most n² step max|S[i]|. A lost entry of the
    column moves it by at most n step. The factor of 2 covers rounding. A huge or
    NaN step is capped first, so scaling it cannot overflow. The cap is still a risk.

    The pivot |S[i, i]| stands in for the largest entry of row i. It is never larger,
    so a small or zero pivot can only request a check that the row did not need. Reading
    n pivots instead of n² entries matters because every row of a scan pays for it.
    """
    ops = update.xp.kernels
    all_fn, max_fn = ops["all"], ops["max"]
    eps, tiny = float(update.info.eps), float(update.info.tiny)
    n = update.u_mag.shape[0]
    cap = float(update.info.max) / (4.0 * n * n)
    step = ops["where"](step < cap, step, cap)
    u_risk = ~all_fn(update.u_mag >= tiny) & ~all_fn(2.0 * n * n * step < eps)
    peak = step if step.ndim == 0 else max_fn(step)
    lost = 2.0 * n * peak
    # JAX forms an n x n mask to trace its own `diagonal`.
    pivots = ops["component_abs"](ops["reshape"](update.root, shape=(-1,))[:: n + 1])
    settled = (update.col_mag >= tiny) | (eps * pivots > lost)
    column_risk = ~update.rescale & ~(lost < tiny) & ~all_fn(settled)
    rescaled_risk = update.rescale & (max_fn(update.col_mag) < tiny)
    return update.row_subnormal | update.weight_subnormal | u_risk | column_risk | rescaled_risk


def _step_scales(update: _RowUpdate) -> tuple[Any, Any, Any]:
    """The largest root entry, column entry before rescaling, and mean or root per channel."""
    ops = update.xp.kernels
    where, maximum, max_fn = ops["where"], ops["maximum"], ops["max"]
    rescale, innov = update.rescale, update.innov_mag
    s_max = max_fn(max_fn(ops["component_abs"](update.root), axis=1))
    col_max = max_fn(update.col_mag)
    col_true_max = where(
        rescale, where(rescale, col_max, 0) * where(rescale, update.u_max, 0), col_max
    )
    ratio = update.weight / update.alpha2
    if update.weight_exp is None:
        moved = (col_true_max * ratio) * innov
    else:
        w_exp, ldexp = update.weight_exp, ops["ldexp"]
        high = col_true_max >= ldexp(update.scalar(float(update.info.tiny)), -w_exp)
        moved = (where(high, ldexp(col_true_max, w_exp), col_true_max) * ratio) * innov
        moved = where(high, moved, ldexp(moved, w_exp))
    moved = where(ops["isfinite"](moved), moved, 0)
    global_scale = maximum(maximum(max_fn(update.mean_mag, axis=0), moved), s_max)
    return s_max, col_true_max, global_scale


def _whole_column_lost(update: _RowUpdate, step: Any) -> Any:
    """Whether a loss that scales the whole column would move a mean noticeably.

    The causes are a flushed subnormal row entry, a flushed subnormal weight, and a
    column that vanished although u was rescaled first.
    """
    all_fn = update.xp.kernels["all"]
    eps, tiny = float(update.info.eps), float(update.info.tiny)
    s_max, col_true_max, global_scale = _step_scales(update)

    def matters(moved: Any) -> Any:
        return ~all_fn(~((moved >= tiny) & (moved >= eps * global_scale)))

    from_row = ((0.5 * step) * s_max) * s_max
    from_weight = 0.5 * (((tiny * update.innov_mag) / update.alpha2) * col_true_max)
    rescaled = update.rescale & (update.xp.kernels["max"](update.col_mag) < tiny) & matters(step)
    return (
        (update.row_subnormal & matters(from_row))
        | (update.weight_subnormal & (update.u_max > 0) & matters(from_weight))
        | rescaled
    )


def _flushed_product_lost(update: _RowUpdate, step: Any) -> Any:
    """Whether products flushed in u = Sᴴ hᴴ or S u would move a mean noticeably.

    Any normal product a * b < tiny requires a < 1 and b < 1. Scaling entries in
    [tiny, 1) by 2^(-minexp / 2) gives |S| @ |u| / tiny and |row| @ |S| / tiny
    without underflow or overflow down to tiny².
    """
    ops = update.xp.kernels
    where, maximum, all_fn, max_fn = ops["where"], ops["maximum"], ops["all"], ops["max"]
    isfinite, matmul = ops["isfinite"], ops["matmul"]
    info = update.info
    eps, tiny = float(info.eps), float(info.tiny)
    raised = float(2.0 ** ((-info.minexp) // 2))
    largest = update.scalar(float(info.max))
    u_mag, col_mag, mean_mag = update.u_mag, update.col_mag, update.mean_mag

    def raise_small(x: Any) -> Any:
        return where((x >= tiny) & (x < 1), x, 0) * raised

    s_abs, row_mag = ops["component_abs"](update.root), ops["component_abs"](update.row)
    s_up = raise_small(s_abs)
    coord_scale = maximum(mean_mag, _rows(max_fn(s_abs, axis=1), mean_mag))
    step_finite = isfinite(step)
    step_safe = where(step_finite, step, largest)

    def matters(moved: Any) -> Any:
        return (moved >= tiny) & (moved >= eps * coord_scale)

    # Entries of u that lost all their products, relative to the largest loss.
    exact_u = matmul(where(row_mag >= tiny, row_mag, 0), s_abs)
    u_lost = where((u_mag < tiny) & (exact_u < tiny), matmul(raise_small(row_mag), s_up), 0)
    u_peak = max_fn(u_lost)
    u_any = u_peak > 0
    u_unit = where(u_any, u_lost / where(u_any, u_peak, 1), 0)
    images = matmul(s_abs, ops["stack"](where(u_mag >= tiny, u_mag, 0), u_unit, axis=1))
    exact_column, u_image = images[:, 0], images[:, 1]
    none = ops["zeros"](like=u_mag, shape=(), dtype=u_mag.dtype)
    peak_step = where(step_finite, u_peak * step_safe, where(u_any, largest, none))
    peak_step = where(isfinite(peak_step), peak_step, largest)
    u_flushed = ~all_fn(~matters(_rows(u_image, mean_mag) * peak_step))

    column_lost = _rows(matmul(s_up, raise_small(u_mag)), mean_mag)
    column_moved = where(step_finite, column_lost * step_safe, where(column_lost > 0, largest, 0))
    flushed = _rows((col_mag < tiny) & (exact_column < tiny), mean_mag)
    return u_flushed | (~update.rescale & ~all_fn(~(flushed & matters(column_moved))))


def _potter_underflow_ok(update: _RowUpdate, step: Any) -> Any:
    """Whether every underflow in a dense Potter update leaves the mean accurate.

    This costs three products with the root. `_potter_underflow_risk` decides when it runs.
    It runs inside a conditional, where Dynamo cannot trace the dispatch of `kernels`.
    The checks therefore call the backend's routines directly.
    """
    innov = update.innov_mag
    innov_max = innov if innov.ndim == 0 else update.xp.kernels["max"](innov)
    observed = ~update.xp.kernels["is_zero"](update.weight) & (innov_max > 0)
    return ~observed | (~_whole_column_lost(update, step) & ~_flushed_product_lost(update, step))


def _holds_if(xp: Any, needed: Any, check: Callable[[], Any]) -> Any:
    """Evaluate a scalar check where it is needed, and accept elsewhere."""
    accepted = k.ones((), dtype=np.bool_, like=needed)
    if xp.is_concrete(needed):
        # Eager JAX would compile a conditional again for each new closure.
        return check() if needed else accepted
    return xp.cond(needed, check, lambda: accepted)


def _shifted_mean_step(column: Any, p_ab: Any, third: Any, w_exp: Any) -> Any:
    """Return `2^w_exp * column * p_ab * third` for a nonpositive `w_exp`.

    Absorb as much of the shift into p_ab as its magnitude supports (keeping it O(1) so
    neither JVP nor VJP overflows near fmax), and apply any remaining shift elementwise
    on the column to avoid flushing small entries.
    """
    p_mag = k.component_abs(stop_gradient(p_ab))
    used = (p_mag > 0) & k.isfinite(p_mag)
    _, p_exp = k.frexp(k.where(used, p_mag, 1))
    p_exp = k.where(used, p_exp - 1, 0)
    available, needed = k.where(p_exp > 0, p_exp, 0), -w_exp
    absorbed = -k.where(available < needed, available, needed)
    rest = w_exp - absorbed
    tiny = float(np.finfo(canonical_dtype(p_mag)).tiny)
    smallest = k.ones((), dtype=p_mag.dtype, like=p_mag) * tiny
    large = k.component_abs(stop_gradient(column)) >= k.ldexp(smallest, -rest)
    step = (k.where(large, k.ldexp(column, rest), column) * k.ldexp(p_ab, absorbed)) * third
    return k.where(large, step, k.ldexp(step, rest))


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
    row_det = stop_gradient(row)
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
        delta_mean = _shifted_mean_step(_rows(column, mean), p_ab, third, w_exp)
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

    # Entries below `tiny` and subnormal inputs may hide an underflow. The checks are
    # decoupled from the root and mean updates, which remain finite on underflow.
    if prod(row.shape) and prod(mean.shape):
        col_mag = k.component_abs(stop_gradient(column))
        row_subnormal, weight_subnormal = _any_subnormal(row_det), _is_subnormal(w_det)
        small = ~k.all((col_mag >= tiny) & (u_mag >= tiny))
        suspect = gate.ok & (small | row_subnormal | weight_subnormal)
        xp = backend_of(root)
        if not xp.is_concrete(suspect) or suspect:
            update = _RowUpdate(
                xp=xp,
                root=stop_gradient(root),
                row=row_det,
                row_subnormal=row_subnormal,
                u_mag=u_mag,
                u_max=u_max,
                rescale=rescale,
                col_mag=col_mag,
                mean_mag=k.component_abs(stop_gradient(mean)),
                innov_mag=k.component_abs(stop_gradient(innovation)),
                weight=w_det,
                weight_exp=w_exp,
                weight_subnormal=weight_subnormal,
                alpha2=1 + stop_gradient(gain),
            )
            step = _flushed_step(update)
            # A traced risk implies `suspect`. One conditional on it is cheaper on a
            # GPU than two, since each waits for its predicate on the host.
            at_risk = gate.ok & _potter_underflow_risk(update, step)
            gate = gate.require(_holds_if(xp, at_risk, lambda: _potter_underflow_ok(update, step)))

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
