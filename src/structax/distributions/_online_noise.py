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


def _normal(x: Any) -> Any:
    """Entries whose exponent `_floor_exp` gives exactly: neither zero nor subnormal."""
    return _exact_nonzero(x) & ~_is_subnormal(x)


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


def _half_exponent_cap(like: Any) -> int:
    """The largest binary exponent whose square stays normal, with a small margin."""
    info = np.finfo(canonical_dtype(k.real(like)))
    return min(-info.minexp, info.maxexp - 1) // 2 - 2


def _clamp(exponent: Any, cap: int) -> Any:
    """Restrict exponents to `[-cap, cap]`."""
    return k.where(exponent > cap, cap, k.where(exponent < -cap, -cap, exponent))


def _root_exponents(root: Any, cap: int, *, axis: int) -> Any:
    """Clamped exponents of the peaks of a square root along `axis`, zero for zero peaks."""
    m = root.shape[0]
    real = k.component_abs(stop_gradient(root))
    peak = k.max(real, axis=axis) if m else k.zeros((m,), dtype=real.dtype, like=root)
    _, exponent = k.frexp(k.where(k.isfinite(peak) & (peak > 0), peak, 1))
    return _clamp(k.where(peak > 0, exponent - 1, 0), cap)


def _promoted(*factors: Any) -> tuple[Any, ...]:
    """Bring factors of different precisions to their common dtype."""
    dtypes = [canonical_dtype(factor) for factor in factors]
    if all(dtype == dtypes[0] for dtype in dtypes):
        return factors
    common = np.result_type(*dtypes)
    return tuple(
        factor if dtype == common else k.astype(factor, dtype=common)
        for factor, dtype in zip(factors, dtypes, strict=True)
    )


def _exchange(swap: Any, low: Any, high: Any) -> tuple[Any, Any]:
    """One comparator of a sorting network: trade the operands where `swap` holds."""
    return k.where(swap, high, low), k.where(swap, low, high)


def _scalar_pair3(a: Any, b: Any, c: Any, denom: Any = None) -> tuple[Any, Any]:
    """Order three factors into ``(p_ab, third)`` whose product equals ``a * b * c / denom``."""
    a, b, c = _promoted(a, b, c)
    ma, mb, mc = (k.component_abs(stop_gradient(x)) for x in (a, b, c))
    swap = ma > mb
    lo, hi = _exchange(swap, a, b)
    mlo, mhi = _exchange(swap, ma, mb)
    swap = mhi > mc
    mid, v3 = _exchange(swap, hi, c)
    mmid, m3 = _exchange(swap, mhi, mc)
    swap = mlo > mmid
    v1, v2 = _exchange(swap, lo, mid)
    m1 = k.where(swap, mmid, mlo)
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
    a, b, c, d = _promoted(a, b, c, d)
    ma, mb, mc, md = (k.component_abs(stop_gradient(x)) for x in (a, b, c, d))
    # 4-element sorting network -> v1 <= v2 <= v3 <= v4.
    swap = ma > mb
    a1, b1 = _exchange(swap, a, b)
    ma1, mb1 = _exchange(swap, ma, mb)
    swap = mc > md
    c1, d1 = _exchange(swap, c, d)
    mc1, md1 = _exchange(swap, mc, md)
    swap = ma1 > mc1
    v1, c2 = _exchange(swap, a1, c1)
    m1, mc2 = _exchange(swap, ma1, mc1)
    swap = mb1 > md1
    b2, v4 = _exchange(swap, b1, d1)
    mb2, m4 = _exchange(swap, mb1, md1)
    v2, v3 = _exchange(mb2 > mc2, b2, c2)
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


def _reaches_rhs(exponent: Any, rhs_mag: Any, rhs_exp: Any, info: Any) -> Any:
    """Whether a term of this exponent changes digits of its information entry."""
    return (rhs_mag < float(info.tiny)) | (exponent >= rhs_exp - info.nmant)


def _reaches_mean(exponent: Any, prec_exp: Any, info: Any) -> Any:
    """Whether a term of this exponent is still a normal number once the precision divides it."""
    return (exponent - prec_exp) >= info.minexp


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
    rhs_mag = k.component_abs(stop_gradient(coord_rhs))
    matters = _reaches_rhs(true_exp, rhs_mag, _floor_exp(coord_rhs), info)
    lost = nonzero & (input_sub | (term_mag < float(info.tiny)))
    lost = lost & _reaches_mean(true_exp, prec_exp, info) & matters
    return Gate.start(status).require(k.all(~lost)).status


def _clipped(magnitude: Any, largest: Any, info: Any) -> Any:
    """Cap infinite magnitudes and drop subnormal ones, which products could not keep."""
    kept = k.where(magnitude < float(info.tiny), 0, magnitude)
    return k.where(k.isfinite(magnitude), kept, largest)


def _exponent_bands(present: Any, exponent: Any, info: Any) -> list[tuple[Any, Any]]:
    """Cover the entries of each row by three bands that share one power of two.

    A band holds the entries up to the largest, middle or smallest exponent of the row.
    Dividing it by two to the returned exponent brings its largest entry below one.
    """
    occupied = ~k.all(~present, axis=1)
    absent = np.iinfo(np.int32).min // 4
    high = k.where(occupied, k.max(k.where(present, exponent, absent), axis=1), 0)
    low = k.where(occupied, -k.max(k.where(present, -exponent, absent), axis=1), 0)
    return [
        (
            present & (exponent <= reference[:, None]),
            k.where(reference < info.maxexp, reference + 1, info.maxexp),
        )
        for reference in (high, (high + low) // 2, low)
    ]


@dataclass(frozen=True)
class _LiftedMagnitudes:
    """Magnitudes held as `high + 2^-headroom * low`, where `low` is used if it fits.

    The lift keeps small products normal. The headroom keeps sums of them finite.
    """

    high: Any
    low: Any
    headroom: int

    @classmethod
    def build(
        cls, unit: Any, exponent: Any, terms: int, largest: Any, info: Any
    ) -> _LiftedMagnitudes:
        """Hold `2^exponent * unit` for sums of this many terms."""
        headroom = min(int(ceil(log2(max(terms, 1)))) + 4, info.maxexp // 4)
        fits = exponent <= info.maxexp - 2 * headroom
        high = k.where(~fits, k.ldexp(unit, exponent), 0)
        low = k.where(fits, k.ldexp(unit, exponent + headroom), 0)
        return cls(_clipped(high, largest, info), _clipped(low, largest, info), headroom)

    def matmul(self, right: Any, keep: Any = None) -> Any:
        """Multiply by `right`, using only the entries in `keep` if it is given."""
        high = self.high if keep is None else k.where(keep, self.high, 0)
        low = self.low if keep is None else k.where(keep, self.low, 0)
        return (high @ right) + k.ldexp(low @ right, -self.headroom)


@dataclass(frozen=True)
class _ReachedEntries:
    """The updated information entries that design columns add to, and their precisions."""

    precision_exp: Any
    magnitude: Any
    exponent: Any

    @classmethod
    def gather(cls, factor_diag: Any, rhs: Any, indices: Any) -> _ReachedEntries:
        """Read the entries at `indices` beside the diagonal of a precision factor."""
        entries = k.gather(rhs, indices)
        return cls(
            2 * _floor_exp(k.gather(factor_diag, indices)),
            k.component_abs(stop_gradient(entries)),
            _floor_exp(entries),
        )

    @property
    def lift(self) -> Any:
        """Powers of two that bring the change of a mean with small precision into range."""
        return k.maximum(0, -self.precision_exp)


@dataclass(frozen=True)
class _LinearTerms:
    """The product `columns @ diag(2^weight_exp * weight) @ y` and the factors that formed it.

    Each weight and its power of two are split over `left` and `right`. Every channel of
    the product still has to be scaled by `2^channel_shift`.
    """

    columns: Any
    weight: Any
    y: Any
    weight_exp: Any
    channel_shift: Any
    left: Any
    right: Any

    @classmethod
    def split(
        cls, columns: Any, weight: Any, y: Any, weight_exp: Any, channel_shift: Any
    ) -> _LinearTerms:
        """Attach each weight to the side that moves the intermediate closer to one."""
        # Per row i, split any power-of-two weight exponent across columns and y first.
        if weight_exp is not None:
            c_row_exp = _peak_exponent(columns, axis=0) - 1
            y_row_exp = _peak_exponent(y, axis=1) - 1 if y.ndim == 2 else _floor_exp(y)
            s_c, s_y = _balanced_shift_pair(weight_exp, c_row_exp, y_row_exp)
            cols_eff = k.ldexp(columns, s_c[None, :])
            y_eff = k.ldexp(y, _rows(s_y, y))
        else:
            cols_eff, y_eff = columns, y
        c_row = k.max(k.component_abs(stop_gradient(cols_eff)), axis=0)
        y_row = k.component_abs(stop_gradient(y_eff))
        if y.ndim == 2:
            y_row = k.max(y_row, axis=1)
        on_y = k.where(k.abs(stop_gradient(weight)) < 1, y_row > c_row, y_row < c_row)
        left = cols_eff * k.where(on_y, 1, weight)[None, :]
        right = _rows(k.where(on_y, weight, 1), y_eff) * y_eff
        return cls(columns, weight, y, weight_exp, channel_shift, left, right)

    def product(self) -> Any:
        raw = self.left @ self.right
        if self.channel_shift is None:
            return raw
        return k.ldexp(raw, self.channel_shift if raw.ndim == 1 else self.channel_shift[None, :])

    def total_weight_exp(self) -> Any:
        exponent = _floor_exp(self.weight)
        return exponent if self.weight_exp is None else exponent + self.weight_exp


def _vector_terms_ok(terms: _LinearTerms, reached: _ReachedEntries, info: Any) -> Any:
    """Whether one channel keeps every product `columns[j, i] * weight[i] * y[i]` that matters."""
    columns, weight, y, shift = terms.columns, terms.weight, terms.y, terms.channel_shift
    precision_exp, rhs_mag = reached.precision_exp[:, None], reached.magnitude[:, None]
    rhs_exp, tiny = reached.exponent[:, None], float(info.tiny)
    active = _exact_nonzero(columns) & _exact_nonzero(weight)[None, :]
    active = active & _exact_nonzero(y)[None, :]
    subnormal = _is_subnormal(columns) | _is_subnormal(weight)[None, :]
    subnormal = subnormal | _is_subnormal(y)[None, :]
    exponent = _floor_exp(columns) + terms.total_weight_exp()[None, :] + _floor_exp(y)[None, :]
    exponent = exponent + (0 if shift is None else shift)
    left_abs = k.component_abs(stop_gradient(terms.left))
    magnitude = left_abs * k.component_abs(stop_gradient(terms.right))[None, :]
    if shift is not None:
        magnitude = k.ldexp(magnitude, shift)
    # Compare a subnormal input with the prior deviation too, since its digits are lost.
    prior_exp = -precision_exp // 2
    scale_exp = k.maximum(rhs_exp - precision_exp, prior_exp)
    scale_exp = k.where(rhs_mag < tiny, prior_exp, scale_exp)
    inexact = subnormal & ((exponent - precision_exp) >= scale_exp - info.nmant)
    flushed = (magnitude < tiny) & _reaches_rhs(exponent, rhs_mag, rhs_exp, info)
    lost = active & _reaches_mean(exponent, precision_exp, info) & (inexact | flushed)
    return k.all(~lost)


def _matrix_terms_ok(terms: _LinearTerms, reached: _ReachedEntries, info: Any) -> Any:
    """Whether several channels keep every product that matters, without a third dimension.

    Sums of magnitudes stand in for the separate products. They are formed in units of the
    mean, once per exponent band of `y`, so that they hold what the product itself lost.
    """
    columns, weight, y, shift = terms.columns, terms.weight, terms.y, terms.channel_shift
    m = weight.shape[0]
    tiny, fmax, eps = float(info.tiny), float(info.max), float(info.eps)
    real = info.dtype
    shifts = 0 if shift is None else shift[None, :]
    sub_c, sub_w, sub_y = _is_subnormal(columns), _is_subnormal(weight), _is_subnormal(y)
    c_exp, y_nz = _floor_exp(columns), _exact_nonzero(y)
    active = _exact_nonzero(columns) & _exact_nonzero(weight)[None, :]
    cw_normal = active & ~sub_c & ~sub_w[None, :]
    cw_subnormal = active & (sub_c | sub_w[None, :])
    y_normal = y_nz & ~sub_y

    def meet(left: Any, right: Any) -> Any:
        """Count the rows in which both masks hold."""
        return k.astype(left, dtype=real) @ k.astype(right, dtype=real)

    has_normal = meet(cw_normal, y_normal) > 0
    has_subnormal = (meet(cw_subnormal, y_nz) + meet(active, y_nz & sub_y)) > 0

    left_abs = k.component_abs(stop_gradient(terms.left))
    right_abs = k.component_abs(stop_gradient(terms.right))
    computed = left_abs @ right_abs
    if shift is not None:
        computed = k.ldexp(computed, shift[None, :])
    left_flushed = cw_normal & (left_abs < tiny)
    right_flushed = y_normal & ~sub_w[:, None] & (right_abs < tiny)

    largest = k.ones((), dtype=real, like=computed) * fmax
    lift = reached.lift[:, None]
    computed_mean = k.ldexp(computed, lift)
    rhs_mean = k.ldexp(reached.magnitude, lift)
    prior_sd = k.ldexp(
        k.ones(reached.precision_exp.shape, dtype=real, like=computed), -reached.precision_exp // 2
    )
    prior_sd = k.where(k.isfinite(prior_sd), prior_sd, largest)
    subnormal_scale = k.maximum(rhs_mean, prior_sd[:, None])

    # A subnormal entry counts as half the smallest normal number, whatever its digits.
    c_mag = k.where(sub_c, tiny * 0.5, k.component_abs(stop_gradient(columns)))
    w_mag = k.where(sub_w, tiny * 0.5, k.abs(stop_gradient(weight)))
    y_mag = k.where(sub_y, tiny * 0.5, k.component_abs(stop_gradient(y)))
    cw_unit = k.ldexp(c_mag, -c_exp) * k.ldexp(w_mag, -_floor_exp(weight))[None, :]
    cw_exp = c_exp + terms.total_weight_exp()[None, :] + lift

    ok = k.ones((), dtype=np.bool_, like=computed)
    for band, top in _exponent_bands(y_nz, _floor_exp(y) + shifts, info):
        cw = _LiftedMagnitudes.build(cw_unit, cw_exp + top[None, :], m, largest, info)
        values = k.where(band, k.ldexp(y_mag, shifts - top[:, None]), 0)
        values = _clipped(values, largest, info)
        normal_values = k.where(y_normal, values, 0)

        expected = cw.matmul(normal_values, cw_normal)
        flushed = cw.matmul(normal_values, left_flushed) + cw.matmul(
            k.where(right_flushed, normal_values, 0), cw_normal
        )
        comparable = k.isfinite(expected) & k.isfinite(computed_mean) & (expected < 0.5 * fmax)
        gap = k.where(comparable, k.maximum(0, expected - computed_mean), 0)
        gap = k.where(gap > (4 * m + 16) * eps * expected, gap, 0)
        missing = k.maximum(flushed, gap)
        vanished = computed < tiny
        flush_lost = (
            has_normal
            & ((vanished & (expected >= tiny)) | (missing >= tiny))
            & (
                (reached.magnitude < tiny)
                | (k.where(vanished, expected, missing) >= eps * rhs_mean)
            )
        )
        inexact = cw.matmul(values, cw_subnormal) + cw.matmul(k.where(sub_y, values, 0))
        sub_lost = has_subnormal & (inexact >= tiny) & (inexact >= eps * subnormal_scale)
        ok = ok & k.all(~(flush_lost | sub_lost))
    return ok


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
    if not weight.shape[0] or not prod(y.shape):
        return (columns * weight[None, :]) @ y, status
    terms = _LinearTerms.split(columns, weight, y, weight_exp, channel_shift)
    linear = terms.product()
    new_rhs = rhs + k.scatter_add(linear, indices, n=rhs.shape[0])
    reached = _ReachedEntries.gather(factor_diag, new_rhs, indices)
    info = np.finfo(canonical_dtype(k.real(y)))
    terms_ok = _vector_terms_ok if y.ndim == 1 else _matrix_terms_ok
    return linear, Gate.start(status).require(terms_ok(terms, reached, info)).status


def _scaled_targets_ok(
    columns: Any, scale_exp: Any, y: Any, scaled_y: Any, reached: _ReachedEntries
) -> Any:
    """Whether targets that `2^scale_exp` flushed could not have moved a mean.

    The noise root applies that scale twice, before and after its unit-size core.
    """
    info = np.finfo(canonical_dtype(k.real(y)))
    tiny = float(info.tiny)
    flushed = _exact_nonzero(y) & (k.component_abs(stop_gradient(scaled_y)) < tiny)
    c_exp, y_exp = _floor_exp(columns), _floor_exp(y)
    both_exp = c_exp + (2 * scale_exp)[None, :]
    if y.ndim == 1:
        exponent = both_exp + y_exp[None, :]
        rhs_mag, rhs_exp = reached.magnitude[:, None], reached.exponent[:, None]
        lost = _exact_nonzero(columns) & flushed[None, :]
        lost = lost & _reaches_mean(exponent, reached.precision_exp[:, None], info)
        return k.all(~(lost & _reaches_rhs(exponent, rhs_mag, rhs_exp, info)))
    rhs_mag, lift = reached.magnitude, reached.lift[:, None]
    largest = k.ones((), dtype=info.dtype, like=rhs_mag) * float(info.max)
    c_unit = k.ldexp(k.component_abs(stop_gradient(columns)), -c_exp)
    y_mag = k.where(flushed, k.component_abs(stop_gradient(y)), 0)
    rhs_mean = k.ldexp(rhs_mag, lift)
    ok = k.ones((), dtype=np.bool_, like=rhs_mag)
    for band, top in _exponent_bands(flushed, y_exp, info):
        factor = _LiftedMagnitudes.build(
            c_unit, both_exp + lift + top[None, :], y.shape[0], largest, info
        )
        values = _clipped(k.where(band, k.ldexp(y_mag, -top[:, None]), 0), largest, info)
        moved = factor.matmul(values)
        relevant = (rhs_mag < tiny) | (moved >= float(info.eps) * rhs_mean)
        ok = ok & k.all(~((moved >= tiny) & relevant))
    return ok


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
        half = _clamp(half, half_cap)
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
        shift = _root_exponents(self.root, _half_exponent_cap(observed), axis=1)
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
            _, d_exp = k.frexp(k.where(k.isfinite(diag_mag) & (diag_mag > 0), diag_mag, 1))
            half = _clamp((d_exp - 1) // 2, _half_exponent_cap(like))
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
