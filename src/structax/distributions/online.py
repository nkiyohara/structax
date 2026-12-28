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
from ..backends import array_dtype, canonical_dtype, register_kinds
from ..errors import PlanningError
from ..fields import PyTreeNode, array_leaves, static, status_field
from ..kernels.factor_updates import cholesky_update
from ..kernels.safe_math import Gate
from ..limits import Limits
from ..operators import (
    Banded,
    Dense,
    Diagonal,
    Identity,
    Operator,
    banded,
    dense,
    diag,
    guard_operator,
)
from ..properties import positive_definite
from ..queries import apply, dense_entries, solve, working_precision
from ..result import Result, Status
from ..rules import Rules
from ._common import _adjoint, _connect, _result, _worst
from ._online_noise import (
    DiagonalWhitener,
    RootWhitener,
    _cast,
    _diagonal_values,
    _exact_nonzero,
    _floor_exp,
    _info_underflow_status,
    _matrix_linear_and_check,
    _mul3_div,
    _mul4,
    _peak_exponent,
    _rows,
    prepare_whitener,
)
from ._online_rows import (
    PreparedLocalRows,
    block_resolution,
    describe_local,
    guard_band_weights,
    potter_row,
    prepare_dense_rows,
    prepare_local_rows,
)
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


def _band_factor(operator, like, status):
    n = operator.shape[0]
    b = max(map(abs, operator.offsets))
    bands = dict(zip(operator.offsets, operator.bands, strict=True))
    zero = k.zeros((n,), dtype=like.dtype, like=like)
    gate = Gate.start(status)
    rows = []
    for d in range(b + 1):
        row = _cast(bands.get(-d, zero[: n - d]), like)
        upper = _cast(bands.get(d, zero[: n - d]), like)
        finite = k.all(k.isfinite(row)) & k.all(k.isfinite(upper))
        symmetric = k.all(row == k.conj(upper))
        gate = gate.require(symmetric | ~finite, failure=Status.VIOLATED).require_finite(upper)
        if operator.orientation in ("transpose", "conjugate"):
            row = k.conj(row)
        rows.append(k.pad(row, after=d)[None, :])
    packed = k.concatenate(tuple(rows))
    gate = gate.require_finite(packed)
    identity = k.astype(k.arange(like, n=b + 1)[:, None] == 0, dtype=like.dtype)
    lower = k.banded_cholesky(gate.sanitize(packed, fallback=identity), width=b)
    # A breakdown on finite Hermitian storage refutes positive definiteness.
    gate = gate.require(~(gate.ok & ~k.all(k.isfinite(lower))), failure=Status.VIOLATED)
    return lower, gate.status


def _dense_factor(prior, like, status):
    operator = prior.operator
    gate = Gate.start(status)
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
        gate = gate.merge(_worst(entries.status))
    gate = gate.merge(pd_status(matrix))
    eye = eye_like(matrix.shape[0], like)
    lower = k.cholesky(gate.sanitize(matrix, fallback=eye))
    if prior._form == "covariance":
        return lower, gate.status
    # For P = L Lᴴ, the covariance root is L⁻ᴴ.
    return _adjoint(k.solve_triangular(lower, eye, lower=True)), gate.status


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


def _banded_correlated_update(
    factor: Any,
    rhs: Any,
    rows: PreparedLocalRows,
    whitener: RootWhitener,
    width: int,
    half_cap: int,
) -> tuple[Any, Any, Any]:
    """Assimilate correlated noise rows into a banded Cholesky precision factor."""
    indices, design, y, gate = rows.indices, rows.design, rows.observed, rows.gate
    m, n = whitener.rows, rhs.shape[0]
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
    norm_gram = _adjoint(norm_a) @ norm_a
    gram = k.ldexp(norm_gram, col_exp[:, None] + col_exp[None, :])
    gate = gate.require_finite(gram)
    fits = k.all(~outside | (norm_gram == 0) | ~k.isfinite(norm_gram))
    gate = gate.require(fits, failure=Status.VIOLATED)

    ones_w = k.ones((m,), like=y, dtype=k.real(y).dtype)
    keep = k.ones((m,), like=y, dtype=np.bool_)
    w_design = whitener.root * design[None, :] if design.ndim == 1 else whitener.root @ design
    u = k.scatter_add(gate.sanitize(_adjoint(w_design)), indices, n=n)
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
        columns = gate.sanitize(_adjoint(design))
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
                    y_ref_hi = k.where(y_ref < real_info.maxexp, y_ref + 1, real_info.maxexp)
                    cw2_exp_pass = cw2_base + y_ref_hi[None, :]
                    can_lift = cw2_exp_pass <= lift_limit
                    cw2_hi = k.where(~can_lift, k.ldexp(c_unit, cw2_exp_pass), 0)
                    cw2_hi = k.where(k.isfinite(cw2_hi), k.where(cw2_hi < tiny, 0, cw2_hi), fmax_s)
                    cw2_lo = k.where(can_lift, k.ldexp(c_unit, cw2_exp_pass + headroom), 0)
                    cw2_lo = k.where(k.isfinite(cw2_lo), k.where(cw2_lo < tiny, 0, cw2_lo), fmax_s)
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
                        (col_rhs_mag < tiny) | (sy_mean_contrib >= float(real_info.eps) * rhs_mean)
                    )
                    sy_ok = sy_ok & k.all(~sy_lost)
            status = k.maximum(status, k.where(sy_ok, 0, int(Status.UNRESOLVED)))
    factor, rhs = guard_band_weights(factor, new_rhs, ones_w, keep)
    return factor, rhs, status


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
        local = None if observation_like is None else describe_local(observation_like, n)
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
        gate = Gate.start(status).require_finite(factor, rhs)
        ok = gate.ok

        def checked(value):
            return _connect(k.where(ok, value, float("nan")), ok, *sources)

        return replace(self, _factor=checked(factor), _rhs=checked(rhs), status=gate.status)

    @property
    def ok(self):
        """Whether all channels have succeeded."""
        return self.status == int(Status.OK)

    def _safe(self):
        gate = Gate.start(self.status)
        f = self._factor
        if self._kind == "dense":
            fallback: Any = eye_like(f.shape[0], f)
        elif self._kind == "banded":
            fallback = k.astype(k.arange(f, n=f.shape[0])[:, None] == 0, dtype=f.dtype)
        else:
            fallback = 1
        return gate.sanitize(f, fallback=fallback), gate.sanitize(self._rhs)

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

    def _local_update(self, factor, rhs, rows: PreparedLocalRows):
        indices, design, y, whitener, gate = (
            rows.indices,
            rows.design,
            rows.observed,
            rows.whitener,
            rows.gate,
        )
        m, n = y.shape[0], rhs.shape[0]
        if self._kind == "diagonal":
            if design.ndim != 1:
                raise ValueError("mixed rows do not preserve diagonal precision")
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

        width = factor.shape[0] - 1
        real_info = np.finfo(canonical_dtype(k.real(y)))
        half_cap = min(-real_info.minexp, real_info.maxexp - 1) // 2 - 2
        if isinstance(whitener, RootWhitener):
            return _banded_correlated_update(factor, rhs, rows, whitener, width, half_cap)

        assert isinstance(whitener, DiagonalWhitener)
        weight = whitener.weight
        if design.ndim == 1:
            # Separate rows have no cross terms. Stream each rank-one column
            # so even observing all n coordinates needs only one n-vector.
            delta_terms = k.real(whitener.weighted_product(k.conj(design), design))
            gate = gate.require_finite(delta_terms)
            stream_factors = (_rows(k.conj(design), y), _rows(weight, y), y)
            linear_terms = whitener.weighted_product(_rows(k.conj(design), y), y)
            linear = k.scatter_add(linear_terms, indices, n=n)
            safe_design = gate.sanitize(design)
            half_all, w_unit_all = whitener.scaled_cholesky_weights(half_cap)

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

        # Banded mixed (DiagonalWhitener, design shape (m, k)).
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
        norm_gram = (_adjoint(gram_h) * stop_gradient(hat_w)[None, :]) @ gram_h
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
        columns = k.where(keep[None, :] & gate.ok, _adjoint(design), 0)
        u = k.scatter_add(k.ldexp(columns, half_w[None, :]), indices, n=n)
        factor, code = cholesky_update(factor, u, hat_w, bandwidth=width)
        gate = gate.merge(code)
        linear_cols, status = _matrix_linear_and_check(
            columns, weight, y, indices, factor[0], rhs, gate.status, weight_exp=whitener.exponent
        )
        linear = k.scatter_add(linear_cols, indices, n=n)
        factor, rhs = guard_band_weights(factor, rhs + linear, weight, keep)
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
        local = describe_local(observation, n)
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
                columns = mix.shape[1] if isinstance(mix, Dense) and mixed else m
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
        whitener, gate = prepare_whitener(
            self._kind, m, self._rhs, noise, noise_precision, self._entries, self.status
        )
        factor, rhs = self._safe()
        if dense_state:
            prepared = prepare_dense_rows(observation, local, y, rhs, whitener, self._entries, gate)
            carry = factor, rhs, prepared.gate.status
            if prepared.weight_exp is None:
                row_data: tuple[Any, ...] = (prepared.design, prepared.observed, prepared.weight)
            else:
                row_data = (
                    prepared.design,
                    prepared.observed,
                    prepared.weight,
                    prepared.weight_exp,
                )
            if m == 1:
                carry, _ = potter_row(carry, tuple(part[0] for part in row_data))
            elif m:
                carry, _ = k.scan(potter_row, carry, row_data)
            factor, rhs, status = carry
            status = block_resolution(
                factor, prepared.design, prepared.weight, status, weight_exp=prepared.weight_exp
            )
        else:
            if local is None:
                raise ValueError("expected a selection or local observation")
            local_rows = prepare_local_rows(local, y, rhs, whitener, self._entries, gate)
            factor, rhs, status = self._local_update(factor, rhs, local_rows)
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
            whitener, gate = prepare_whitener(
                self._kind,
                observation.shape[0],
                self._rhs,
                noise,
                noise_precision,
                self._entries,
                self.status,
                strict=True,
            )
            # The predicted mean also depends on the validity of the noise
            # promise, even though it does not read the covariance.
            state = replace(self, status=gate.status)
            noise_precision = whitener.precision_operator()
        return state.as_gaussian().predict(
            observation, noise=noise, noise_precision=noise_precision, offset=offset
        )


register_kinds(OnlineGaussian)
