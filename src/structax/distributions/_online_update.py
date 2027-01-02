"""Update plans for OnlineGaussian: each layout budgets the arrays that it then fills."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from math import prod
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
    _half_exponent_cap,
    _info_underflow_status,
    _matrix_linear_and_check,
    _mul3_div,
    _mul4,
    _peak_exponent,
    _ReachedEntries,
    _root_exponents,
    _rows,
    _scaled_targets_ok,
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
        gate = _check_band(gate, gram, norm_gram, indices, width)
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

        # Extract per-column noise root scales so C = hat_c * diag(s) with O(1) hat_c.
        # This preserves mixed-scale coordinates without global peak erasure.
        root_exp = _root_exponents(whitener.root, half_cap, axis=0)
        hat_c = k.ldexp(whitener.root, -root_exp[None, :])
        norm_a, col_exp = _unit_whitened_design(stop_gradient(hat_c), root_exp, design, y)
        norm_gram = storage.hold("gram", _adjoint(norm_a) @ norm_a)
        gram = k.ldexp(norm_gram, col_exp[:, None] + col_exp[None, :])
        gate = _check_band(gate, gram, norm_gram, indices, width)

        ones_w = storage.hold("weight", k.ones((m,), like=y, dtype=k.real(y).dtype))
        keep = k.ones((m,), like=y, dtype=np.bool_)
        w_design = whitener.root * design[None, :] if design.ndim == 1 else whitener.root @ design
        w_columns = storage.hold("columns", _adjoint(w_design))
        u = storage.hold("scattered", k.scatter_add(gate.sanitize(w_columns), indices, n=n))
        factor, code = cholesky_update(factor, u, ones_w, bandwidth=width)
        gate = gate.merge(code)

        new_rhs, status = self._correlated_rhs(storage, factor[0], rhs, hat_c, root_exp, rows, gate)
        factor, rhs = guard_band_weights(factor, new_rhs, ones_w, keep)
        return factor, rhs, status

    def _correlated_rhs(self, storage, factor_diag, rhs, hat_c, root_exp, rows, gate):
        """Add `Hᴴ diag(s_left) (hat_cᴴ hat_c) diag(s_right) y` and check what it flushed."""
        indices, design, y = rows.indices, rows.design, rows.observed
        m, n = y.shape[0], rhs.shape[0]
        s = k.ldexp(k.ones((m,), like=y, dtype=k.real(y).dtype), root_exp)
        shift = _channel_shift(y, root_exp)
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
            factors = (_rows(k.conj(safe_h), v), s_left, v)
            linear_cols = _mul3_div(*factors, prefer_ab=True)
            linear = k.scatter_add(storage.hold("linear", linear_cols), indices, n=n)
            new_rhs = rhs + linear
            prec_exp = _rows(2 * k.gather(_floor_exp(factor_diag), indices), linear_cols)
            coord_rhs = k.gather(new_rhs, indices)
            status = _info_underflow_status(status, linear_cols, factors, prec_exp, coord_rhs)
            # Also catch if s_right * y flushed before reaching v on mixed-scale C.
            sy_factors = (_rows(k.conj(safe_h), y), s_left, s_right, y)
            return new_rhs, _info_underflow_status(status, sy, sy_factors, prec_exp, coord_rhs)
        columns = gate.sanitize(_adjoint(design))
        linear_cols, status = _matrix_linear_and_check(
            columns, s, v, indices, factor_diag, rhs, status, channel_shift=shift
        )
        linear = k.scatter_add(storage.hold("linear", linear_cols), indices, n=n)
        new_rhs = rhs + linear
        # Also catch if s_right * y flushed before reaching v on mixed-scale C.
        if m and prod(y.shape):
            reached = _ReachedEntries.gather(factor_diag, new_rhs, indices)
            kept = _scaled_targets_ok(columns, root_exp, y, sy, reached)
            status = Gate.start(status).require(kept).status
        return new_rhs, status


def _check_band(gate: Gate, gram: Any, unit_gram: Any, indices: Any, width: int) -> Gate:
    """Require a finite Gram matrix whose couplings between coordinates stay in the band.

    Scaling can flush an entry of `gram`, so its band is read from `unit_gram`.
    """
    outside = k.abs(indices[:, None] - indices[None, :]) > width
    gate = gate.require_finite(gram)
    fits = k.all(~outside | (unit_gram == 0) | ~k.isfinite(unit_gram))
    return gate.require(fits, failure=Status.VIOLATED)


def _unit_whitened_design(hat_c: Any, root_exp: Any, design: Any, y: Any) -> tuple[Any, Any]:
    """Write the whitened design as `A diag(2^col_exp)`, and return A and `col_exp`.

    Scaling each column on its own catches band fill at arbitrarily small scales
    without erasing mixed-scale columns. No derivative passes through it.
    """
    design = stop_gradient(design)
    if design.ndim == 1:
        h_exp = k.where(_exact_nonzero(design), _floor_exp(design), 0)
        return hat_c * k.ldexp(design, -h_exp)[None, :], root_exp + h_exp
    m, columns = design.shape
    nonzero = _exact_nonzero(design)
    if m:
        absent = np.iinfo(np.int32).min // 4
        exponents = root_exp[:, None] + _floor_exp(design)
        col_exp = k.max(k.where(nonzero, exponents, absent), axis=0)
        col_exp = k.where(~k.all(~nonzero, axis=0), col_exp, 0)
    else:
        col_exp = k.zeros((columns,), dtype=np.int32, like=y)
    scaled = k.ldexp(design, root_exp[:, None] - col_exp[None, :])
    return hat_c @ k.where(nonzero, scaled, 0), col_exp


def _channel_shift(y: Any, root_exp: Any) -> Any:
    """A power of two per channel to move across `hat_cᴴ hat_c`, or zero.

    It is used only when `s * y` would overflow or underflow, so independent channels
    never mask each other.
    """
    if not prod(y.shape):
        return k.zeros(y.shape[1:], dtype=np.int32, like=y)
    info = np.finfo(canonical_dtype(k.real(y)))
    highest, lowest = info.maxexp - 3, info.minexp + 3
    top, bottom = k.max(root_exp), -k.max(-root_exp)
    room_up, room_down = highest - top, bottom - lowest
    down = k.where(top > 0, k.where(top < room_up, top, room_up), 0)
    up = k.where(bottom < 0, k.where(-bottom < room_down, bottom, -room_down), 0)
    present = _exact_nonzero(y)
    exponent = _rows(root_exp, y) + _floor_exp(y)
    over = ~k.all(~(present & (exponent > highest)), axis=0)
    under = ~k.all(~(present & (exponent < lowest)), axis=0)
    return k.where(over, down, k.where(under, up, 0))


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
