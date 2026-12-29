"""Update plans for OnlineGaussian: each layout budgets the arrays that it then fills."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from math import ceil, log2, prod
from typing import Any

import numpy as np

from .. import kernels as k
from .._domain import stop_gradient
from ..backends import canonical_dtype
from ..errors import PlanningError
from ..fields import array_leaves
from ..kernels.factor_updates import cholesky_update
from ..kernels.safe_math import Gate
from ..limits import Limits
from ..operators import Dense, Operator
from ..result import Status
from ._common import _adjoint
from ._online_noise import (
    DiagonalWhitener,
    NoiseWhitener,
    RootWhitener,
    _exact_nonzero,
    _floor_exp,
    _info_underflow_status,
    _matrix_linear_and_check,
    _mul3_div,
    _mul4,
    _peak_exponent,
    _rows,
    is_correlated,
    mask_nonfinite,
)
from ._online_rows import (
    LocalObservation,
    PreparedLocalRows,
    block_resolution,
    describe_local,
    guard_band_weights,
    potter_row,
    prepare_dense_rows,
    prepare_local_rows,
)

Shape = tuple[int, ...]


@dataclass(frozen=True)
class Buffer:
    """An array's shape, and whether `Limits.max_dense_entries` bounds its formation."""

    shape: Shape
    formed: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", tuple(int(dim) for dim in self.shape))


@dataclass(frozen=True)
class Slot:
    """Named arrays that take turns in the same storage, held in `copies` instances."""

    arrays: Mapping[str, Buffer]
    copies: int = 1


@dataclass(frozen=True)
class Storage:
    """The arrays that an online state or update holds, and their cost against `Limits`."""

    slots: tuple[Slot, ...]
    hint: str = "pass observation_like= for a local observation or increase Limits"

    @property
    def dense_entries(self) -> int:
        """Entries of the largest formed matrix."""
        buffers = (buffer for slot in self.slots for buffer in slot.arrays.values())
        return max((prod(buffer.shape) for buffer in buffers if buffer.formed), default=0)

    @property
    def stored_entries(self) -> int:
        """Total entries, counting each slot at its largest occupant."""
        return sum(
            slot.copies * max(prod(buffer.shape) for buffer in slot.arrays.values())
            for slot in self.slots
        )

    def require(self, limits: Limits, inputs: Any, n: int) -> None:
        """Refuse storage beyond the limits before any array is formed."""
        dense, stored = self.dense_entries, self.stored_entries
        bound = limits.dense_entry_limit(array_leaves(inputs), dimension=n)
        if dense > bound or (
            limits.max_stored_entries is not None and stored > limits.max_stored_entries
        ):
            raise PlanningError(
                "Gaussian.online",
                "fixed precision state and update workspace",
                (f"need {dense} dense entries and {stored} stored entries",),
                (self.hint,),
            )

    def buffer(self, name: str) -> Buffer:
        """The planned array of this name."""
        return next(slot.arrays[name] for slot in self.slots if name in slot.arrays)

    def hold(self, name: str, array: Any) -> Any:
        """Return an executed array after checking its static shape against the budget."""
        planned = self.buffer(name).shape
        actual = tuple(int(dim) for dim in array.shape)
        if actual != planned:
            raise RuntimeError(
                f"online update formed {name!r} with shape {actual}, budgeted {planned}"
            )
        return array


@dataclass(frozen=True, eq=False)
class UpdatePlan:
    """One layout's update, from the storage it is charged for to its execution.

    A subclass lists every slot in `storage`, and every array named there passes
    through `Storage.hold` when it runs. Elementwise temporaries are not charged.
    """

    observation: Operator
    local: LocalObservation | None
    factor: Shape
    rhs: Shape
    observed: Shape
    correlated: bool

    @property
    def storage(self) -> Storage:
        raise NotImplementedError

    def _noise_slots(self) -> tuple[Slot, ...]:
        """The noise matrix and its whitening root."""
        m = self.observed[0]
        return (Slot({"noise": Buffer((m, m), True)}, copies=2),) if self.correlated else ()

    def run(
        self,
        factor: Any,
        rhs: Any,
        y: Any,
        whitener: NoiseWhitener,
        entries_fn: Callable[[Operator], tuple[Any, Any]],
        gate: Gate,
    ) -> tuple[Any, Any, Any]:
        """Assimilate the observation and return the new factor, right side and status.

        The status covers the finiteness of the factor.
        """
        storage = self.storage
        if isinstance(whitener, RootWhitener):
            storage.hold("noise", whitener.root)
        factor, rhs, status = self._assimilate(storage, factor, rhs, y, whitener, entries_fn, gate)
        return storage.hold("factor", factor), storage.hold("rhs", rhs), status

    def _assimilate(
        self,
        storage: Storage,
        factor: Any,
        rhs: Any,
        y: Any,
        whitener: Any,
        entries_fn: Callable[[Operator], tuple[Any, Any]],
        gate: Gate,
    ) -> tuple[Any, Any, Any]:
        raise NotImplementedError


@lru_cache
def _potter_step(projection: Buffer) -> Callable[[Any, Any], tuple[Any, Any]]:
    """A Potter row update for a scan, with projections checked against their planned buffer.

    A row can overflow the arrays that it hands on. The next row multiplies by them,
    so nonfinite entries are recorded and masked in between.

    Eager scans reuse a compiled body only for the same function object, so equal
    plans must share one step.
    """
    hold = Storage((Slot({"projection": projection}, copies=2),)).hold

    def step(carry: Any, data: Any) -> tuple[Any, Any]:
        root, mean, status = potter_row(carry, data, hold)
        root, gate = mask_nonfinite(Gate.start(status), root)
        mean, gate = mask_nonfinite(gate, mean)
        return (root, mean, gate.status), gate.status

    return step


class DenseUpdate(UpdatePlan):
    """Potter updates of a covariance root, one whitened row at a time."""

    @property
    def storage(self) -> Storage:
        m, n = self.observation.shape
        design = {"design": Buffer((m, n), True)}
        if self.local is not None and isinstance(self.local.mix, Dense):
            # Repeated selections can make the masked mix wider than its expansion.
            design["mix"] = Buffer(self.local.mix.shape, True)
        return Storage(
            (
                Slot({"factor": Buffer(self.factor, True)}, copies=2),
                Slot(design),
                Slot({"rhs": Buffer(self.rhs)}),
                Slot({"observed": Buffer(self.observed)}),
                # A row's image under the root and the update column.
                Slot({"projection": Buffer((n,))}, copies=2),
                *self._noise_slots(),
            )
        )

    def _assimilate(self, storage, factor, rhs, y, whitener, entries_fn, gate):
        rows = prepare_dense_rows(
            self.observation, self.local, y, rhs, whitener, entries_fn, gate, storage.hold
        )
        design = storage.hold("design", rows.design)
        observed = storage.hold("observed", rows.observed)
        carry = factor, rhs, rows.gate.status
        row_data: tuple[Any, ...] = (design, observed, rows.weight)
        if rows.weight_exp is not None:
            row_data = (*row_data, rows.weight_exp)
        m = self.observed[0]
        if m == 1:
            carry = potter_row(carry, tuple(part[0] for part in row_data), storage.hold)
        elif m:
            carry, _ = k.scan(_potter_step(storage.buffer("projection")), carry, row_data)
        factor, rhs, status = carry
        status = block_resolution(factor, design, rows.weight, status, weight_exp=rows.weight_exp)
        return factor, rhs, status


class LocalUpdate(UpdatePlan):
    """An update of a diagonal or banded precision by rows with known coordinates."""

    @property
    def storage(self) -> Storage:
        """Rows that touch one coordinate each need no matrix beyond correlated noise."""
        return Storage(
            (
                Slot({"factor": Buffer(self.factor)}, copies=2),
                Slot({"rhs": Buffer(self.rhs)}),
                # Row weights and design entries remain even without channels.
                Slot({"design": Buffer(self.observed[:1]), "observed": Buffer(self.observed)}),
                *self._noise_slots(),
            )
        )

    def _assimilate(self, storage, factor, rhs, y, whitener, entries_fn, gate):
        assert self.local is not None
        rows = prepare_local_rows(self.local, y, rhs, whitener, entries_fn, gate)
        storage.hold("observed", rows.observed)
        factor, rhs, status = self._update(storage, factor, rhs, rows)
        return factor, rhs, Gate.start(status).require_finite(factor).status

    def _update(
        self, storage: Storage, factor: Any, rhs: Any, rows: PreparedLocalRows
    ) -> tuple[Any, Any, Any]:
        raise NotImplementedError


class DiagonalUpdate(LocalUpdate):
    """Coordinatewise precision additions."""

    def _update(self, storage, factor, rhs, rows):
        indices, y, whitener, gate = rows.indices, rows.observed, rows.whitener, rows.gate
        design = storage.hold("design", rows.design)
        n = rhs.shape[0]
        diag_factors: tuple[Any, ...]
        if isinstance(whitener, RootWhitener):
            # Whiten the single row directly without squaring small roots first.
            scale = whitener.root[:, 0]
            delta_terms = k.real(_mul4(k.conj(design), k.conj(scale), scale, design))
            diag_factors = (
                _rows(k.conj(design), y),
                _rows(k.conj(scale), y),
                _rows(scale, y),
                y,
            )
            linear_terms = _mul4(*diag_factors)
            extra_exp: Any = 0
        else:
            delta_terms = k.real(whitener.weighted_product(k.conj(design), design))
            diag_factors = (_rows(k.conj(design), y), _rows(whitener.weight, y), y)
            linear_terms = whitener.weighted_product(_rows(k.conj(design), y), y)
            extra_exp = 0 if whitener.exponent is None else _rows(whitener.exponent, y)
        delta = k.scatter_add(delta_terms, indices, n=n)
        linear = k.scatter_add(linear_terms, indices, n=n)
        new_factor = factor + delta
        new_rhs = rhs + linear
        prec_exp = _rows(k.gather(_floor_exp(new_factor), indices), linear_terms)
        status = _info_underflow_status(
            gate.status,
            linear_terms,
            diag_factors,
            prec_exp,
            k.gather(new_rhs, indices),
            extra_exp=extra_exp,
        )
        return new_factor, new_rhs, status


class BandedStreamUpdate(LocalUpdate):
    """Rank-one band updates by independent rows that touch one coordinate each."""

    def _update(self, storage, factor, rhs, rows):
        indices, y, whitener, gate = rows.indices, rows.observed, rows.whitener, rows.gate
        assert isinstance(whitener, DiagonalWhitener)
        design = storage.hold("design", rows.design)
        weight, n = whitener.weight, rhs.shape[0]
        width = factor.shape[0] - 1
        # Separate rows have no cross terms. Stream each rank-one column
        # so even observing all n coordinates needs only one n-vector.
        delta_terms = k.real(whitener.weighted_product(k.conj(design), design))
        gate = gate.require_finite(delta_terms)
        stream_factors = (_rows(k.conj(design), y), _rows(weight, y), y)
        linear_terms = whitener.weighted_product(_rows(k.conj(design), y), y)
        linear = k.scatter_add(linear_terms, indices, n=n)
        safe_design = gate.sanitize(design)
        half_all, w_unit_all = whitener.scaled_cholesky_weights(_half_exponent_cap(y))

        def step(carry, data):
            lower, code = carry
            i, x, half_i, w_unit = data
            u = k.scatter_add(k.ldexp(k.conj(x), half_i)[None, None], i[None], n=n)
            updated, check = cholesky_update(lower, u, w_unit[None], bandwidth=width)
            return (updated, k.maximum(code, check)), check

        (factor, status), _ = k.scan(
            step,
            (factor, gate.status),
            (indices, safe_design, half_all, w_unit_all),
        )
        new_rhs = rhs + linear
        prec_exp = _rows(2 * k.gather(_floor_exp(factor[0]), indices), linear_terms)
        extra_exp = 0 if whitener.exponent is None else _rows(whitener.exponent, y)
        status = _info_underflow_status(
            status,
            linear_terms,
            stream_factors,
            prec_exp,
            k.gather(new_rhs, indices),
            extra_exp=extra_exp,
        )
        return factor, new_rhs, status


class BandedGramUpdate(LocalUpdate):
    """Band updates whose rows couple coordinates, checked through a formed Gram matrix."""

    @property
    def storage(self) -> Storage:
        m, n = self.observed[0], self.rhs[0]
        assert self.local is not None
        # Whitening turns separate rows into a square design with one column per row.
        columns = m if self.local.columns is None else self.local.columns
        return Storage(
            (
                Slot({"factor": Buffer(self.factor)}, copies=2),
                Slot({"gram": Buffer((columns, columns), True)}),
                # Repeated indices allow more columns than states. The design and
                # the linear terms then exceed their scattered counterparts.
                Slot({"columns": Buffer((columns, m), True), "scattered": Buffer((n, m))}),
                Slot({"rhs": Buffer(self.rhs), "linear": Buffer((columns, *self.rhs[1:]))}),
                Slot({"weight": Buffer((m,)), "observed": Buffer(self.observed)}),
                *self._noise_slots(),
            )
        )


class BandedMixedUpdate(BandedGramUpdate):
    """Independent rows that each mix several selected coordinates."""

    def _update(self, storage, factor, rhs, rows):
        indices, design, y, gate = rows.indices, rows.design, rows.observed, rows.gate
        whitener = rows.whitener
        assert isinstance(whitener, DiagonalWhitener)
        weight = storage.hold("weight", whitener.weight)
        m, n = whitener.rows, rhs.shape[0]
        width, half_cap = factor.shape[0] - 1, _half_exponent_cap(y)
        outside = k.abs(indices[:, None] - indices[None, :]) > width
        w_mag = k.abs(stop_gradient(weight))
        half_w, hat_w = whitener.scaled_cholesky_weights(half_cap)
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
        norm_gram = storage.hold(
            "gram", (_adjoint(gram_h) * stop_gradient(hat_w)[None, :]) @ gram_h
        )
        gram = k.ldexp(norm_gram, 2 * peak_gram_exp)
        gate = gate.require_finite(gram)
        fits = k.all(~outside | (norm_gram == 0) | ~k.isfinite(norm_gram))
        gate = gate.require(fits, failure=Status.VIOLATED)
        # Keep zero-weight columns for the signed update's weight derivative.
        # Only a missing row outside the envelope must be removed entirely.
        first = -k.max(k.where(design != 0, -indices[None, :], -n), axis=1)
        last = k.max(k.where(design != 0, indices[None, :], -1), axis=1)
        gate = gate.require(k.all(~row_active | (last - first <= width)), failure=Status.VIOLATED)
        keep = (weight > 0) | (last - first <= width)
        columns = storage.hold("columns", k.where(keep[None, :] & gate.ok, _adjoint(design), 0))
        u = storage.hold(
            "scattered", k.scatter_add(k.ldexp(columns, half_w[None, :]), indices, n=n)
        )
        factor, code = cholesky_update(factor, u, hat_w, bandwidth=width)
        gate = gate.merge(code)
        linear_cols, status = _matrix_linear_and_check(
            columns, weight, y, indices, factor[0], rhs, gate.status, weight_exp=whitener.exponent
        )
        linear = k.scatter_add(storage.hold("linear", linear_cols), indices, n=n)
        factor, rhs = guard_band_weights(factor, rhs + linear, weight, keep)
        return factor, rhs, status


class BandedCorrelatedUpdate(BandedGramUpdate):
    """Rows coupled by a correlated noise root."""

    def _update(self, storage, factor, rhs, rows):
        indices, design, y, gate = rows.indices, rows.design, rows.observed, rows.gate
        whitener = rows.whitener
        assert isinstance(whitener, RootWhitener)
        m, n = whitener.rows, rhs.shape[0]
        width, half_cap = factor.shape[0] - 1, _half_exponent_cap(y)
        real_info = np.finfo(canonical_dtype(k.real(y)))
        outside = k.abs(indices[:, None] - indices[None, :]) > width

        # Extract per-column noise root scales so C = hat_c * diag(s) with O(1) hat_c.
        # This preserves mixed-scale coordinates without global peak erasure.
        c_col_peak = (
            k.max(k.component_abs(stop_gradient(whitener.root)), axis=0)
            if m
            else k.zeros((m,), dtype=k.real(y).dtype, like=y)
        )
        _, c_col_raw = k.frexp(k.where(k.isfinite(c_col_peak) & (c_col_peak > 0), c_col_peak, 1))
        c_col_exp = k.where(c_col_peak > 0, c_col_raw - 1, 0)
        c_col_exp = k.where(
            c_col_exp > half_cap,
            half_cap,
            k.where(c_col_exp < -half_cap, -half_cap, c_col_exp),
        )
        hat_c = k.ldexp(whitener.root, -c_col_exp[None, :])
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
            norm_h = k.where(h_nz, k.ldexp(design_det, c_col_exp[:, None] - col_exp[None, :]), 0)
            norm_a = hat_c_det @ norm_h
        norm_gram = storage.hold("gram", _adjoint(norm_a) @ norm_a)
        gram = k.ldexp(norm_gram, col_exp[:, None] + col_exp[None, :])
        gate = gate.require_finite(gram)
        fits = k.all(~outside | (norm_gram == 0) | ~k.isfinite(norm_gram))
        gate = gate.require(fits, failure=Status.VIOLATED)

        ones_w = storage.hold("weight", k.ones((m,), like=y, dtype=k.real(y).dtype))
        keep = k.ones((m,), like=y, dtype=np.bool_)
        w_design = whitener.root * design[None, :] if design.ndim == 1 else whitener.root @ design
        w_columns = storage.hold("columns", _adjoint(w_design))
        u = storage.hold("scattered", k.scatter_add(gate.sanitize(w_columns), indices, n=n))
        factor, code = cholesky_update(factor, u, ones_w, bandwidth=width)
        gate = gate.merge(code)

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
        status = gate.status
        if design.ndim == 1:
            safe_h = gate.sanitize(design)
            corr_factors = (_rows(k.conj(safe_h), v), s_left, v)
            linear_cols = _mul3_div(*corr_factors, prefer_ab=True)
            linear = k.scatter_add(storage.hold("linear", linear_cols), indices, n=n)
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
            columns = gate.sanitize(_adjoint(design))
            linear_cols, status = _matrix_linear_and_check(
                columns, s, v, indices, factor[0], rhs, status, channel_shift=shift
            )
            linear = k.scatter_add(storage.hold("linear", linear_cols), indices, n=n)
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
                        y_ref_hi = k.where(y_ref < real_info.maxexp, y_ref + 1, real_info.maxexp)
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
        factor, rhs = guard_band_weights(factor, new_rhs, ones_w, keep)
        return factor, rhs, status


def _half_exponent_cap(like: Any) -> int:
    """The largest binary exponent whose square stays normal, with a small margin."""
    info = np.finfo(canonical_dtype(k.real(like)))
    return min(-info.minexp, info.maxexp - 1) // 2 - 2


def plan_update(
    kind: str, factor: Any, rhs: Any, observation: Operator, y: Any, metric: Any
) -> UpdatePlan:
    """Choose the update for a state's layout from static shapes and operator types."""
    local = describe_local(observation, observation.shape[1])
    correlated = is_correlated(metric)
    layout: type[UpdatePlan]
    if kind == "dense":
        layout = DenseUpdate
        if correlated:
            # Whitening combines rows, so none can be masked on its own.
            local = None
    elif local is None:
        raise ValueError("expected a selection or local observation")
    elif kind == "diagonal":
        if local.columns is not None:
            raise ValueError("mixed rows do not preserve diagonal precision")
        if correlated and y.shape[0] > 1:
            raise ValueError("a diagonal state requires independent observation noise")
        layout = DiagonalUpdate
    elif correlated:
        layout = BandedCorrelatedUpdate
    else:
        layout = BandedStreamUpdate if local.columns is None else BandedMixedUpdate
    return layout(
        observation, local, tuple(factor.shape), tuple(rhs.shape), tuple(y.shape), correlated
    )
