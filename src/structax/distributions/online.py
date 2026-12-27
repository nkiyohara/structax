"""Fixed-storage Gaussian conditioning in square-root and information form."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import prod
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .. import kernels as k
from .._domain import eye_like, pd_status, stop_gradient
from ..api import results
from ..api.domain_functions import domain_function
from ..backends import array_dtype, backend_of, canonical_dtype, register_kinds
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
from ..queries import apply, dense_entries, working_precision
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


def _scale_parts(x):
    """Split an array into a unit-magnitude array and integer binary exponent."""
    magnitude = k.component_abs(stop_gradient(x))
    _, exponent = k.frexp(k.where(k.isfinite(magnitude), magnitude, 0))
    return k.ldexp(x, -exponent), exponent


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


def _scaled_product(*terms):
    """Multiply arrays elementwise without spurious intermediate underflow or overflow.

    Returns ``(product, unit_product, exponent)`` with ``product = ldexp(unit_product, exponent)``.
    """
    unit, exponent = _scale_parts(terms[0])
    for term in terms[1:]:
        part, shift = _scale_parts(term)
        unit = unit * part
        exponent = exponent + shift
    return k.ldexp(unit, exponent), unit, exponent


def _underflow_status(status, term, unit, exponent, prec_exp, coord_rhs):
    """Reject nonzero updates flushed to zero in information form when the mean is nonzero."""
    if not prod(term.shape):
        return status
    unit_mag = k.component_abs(stop_gradient(unit))
    term_mag = k.component_abs(stop_gradient(term))
    flushed = (unit_mag > 0) & (term_mag == 0)
    _, unit_shift = k.frexp(k.where(k.isfinite(unit_mag), unit_mag, 0))
    true_exp = exponent + unit_shift
    info = np.finfo(canonical_dtype(term_mag))
    rhs_mag = k.component_abs(stop_gradient(coord_rhs))
    _, rhs_exp = k.frexp(k.where(k.isfinite(rhs_mag), rhs_mag, 0))
    matters = (rhs_mag == 0) | (true_exp >= rhs_exp - info.nmant)
    mean_representable = (true_exp - prec_exp) >= info.minexp
    lost = flushed & mean_representable & matters
    return k.maximum(status, k.where(k.all(~lost), 0, int(Status.UNRESOLVED)))


def _potter_row(carry, data):
    """Assimilate one row with covariance S Sᴴ and smooth updates at zero weight."""
    root, mean, status = carry
    row, observed, weight = data
    row_exp = _peak_exponent(row)
    root_exp = _peak_exponent(root)
    hat_row = k.ldexp(row, -row_exp)
    hat_root = k.ldexp(root, -root_exp)
    hat_u = k.conj(hat_row @ hat_root)
    u_exp = row_exp + root_exp
    u = k.ldexp(hat_u, u_exp)
    # A rejected projection must be finite before the matrix product and
    # squared norm, since even a zero recovery cotangent times infinity is NaN.
    detached = stop_gradient(u)
    detached_hat_u = stop_gradient(hat_u)
    w_unit, w_exp = _scale_parts(weight)
    raw_gain = k.sum(k.real(k.conj(detached_hat_u) * stop_gradient(w_unit) * detached_hat_u))
    spread_ok = (
        (status == 0)
        & k.all(k.isfinite(detached))
        & k.isfinite(k.ldexp(raw_gain, 2 * u_exp + w_exp))
    )
    hat_u = k.where(spread_ok, hat_u, 0)
    hat_column = hat_root @ hat_u
    col_exp = u_exp + root_exp
    column = k.ldexp(hat_column, col_exp)
    # A small weight can keep the gain finite even when S u overflows.
    # Keep infinity out of the weight pullback on recovered lanes.
    column_ok = k.all(k.isfinite(stop_gradient(column)))
    hat_column = k.where(column_ok, hat_column, 0)
    safe_w_unit = k.where(spread_ok, w_unit, 0)
    gain = k.ldexp(k.sum(k.real(k.conj(hat_u) * safe_w_unit * hat_u)), 2 * u_exp + w_exp)
    # The root contracts by alpha = sqrt(1 + gain) along u. Allow diffuse
    # priors but leave a margin below 1/eps for forming S Sᴴ in as_gaussian.
    eps = np.finfo(canonical_dtype(gain)).eps
    valid = spread_ok & column_ok & k.isfinite(gain) & (gain <= eps**-0.75)
    # A rejected row can overflow the prediction. Even finite predictions
    # and observations can overflow on subtraction, poisoning a zero gain.
    innovation = observed - k.where(valid, row, 0) @ mean
    valid = valid & k.all(k.isfinite(innovation))
    innovation = k.where(valid, innovation, 0)
    safe_w_unit = k.where(valid, w_unit, 0)
    status = k.maximum(status, k.where(valid, 0, int(Status.UNRESOLVED)))
    alpha = k.sqrt(1 + k.where(valid, gain, 0))

    # Keep scaled column, weight, and innovation mantissas separate until the
    # final ldexp so small weights or columns never flush before meeting y.
    innov_unit, innov_exp = _scale_parts(innovation)
    mean_step = k.ldexp(
        _rows((safe_w_unit / (alpha * alpha)) * hat_column, mean) * innov_unit,
        col_exp + w_exp + innov_exp,
    )
    mean = mean + mean_step
    # S' = S - c (S u) uᴴ gives 2c - c² ||u||² = weight / alpha².
    root_step = k.ldexp(
        ((safe_w_unit / (alpha * (alpha + 1))) * hat_column)[:, None] * k.conj(hat_u)[None, :],
        col_exp + u_exp + w_exp,
    )
    root = root - root_step

    return (root, mean, k.astype(status, dtype=np.int32)), status


def _block_resolution(root, design, weight, status):
    # Later rows can resolve directions left uncertain by the first row.
    # Compare the whole block's observed precision to the final marginal
    # variances, requiring half the digits to survive as in batch conditioning.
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
                rhs, unit, exp = _scaled_product(_rows(factor, mean), mean)
                prec_mag = k.component_abs(stop_gradient(factor))
                _, prec_exp = k.frexp(k.where(k.isfinite(prec_mag), prec_mag, 1))
                zero = k.zeros(mean.shape, dtype=mean.dtype, like=mean)
                status = _underflow_status(status, rhs, unit, exp, _rows(prec_exp, mean), zero)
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
                status = k.maximum(status, pd_status(matrix))
                eye = eye_like(rows, like)
                matrix = k.where(status == 0, matrix, eye)
                half = _peak_exponent(matrix) // 2
                root = k.cholesky(k.ldexp(matrix, -2 * half))
                c = _adjoint(root) if noise is None else k.solve_triangular(root, eye, lower=True)
                return k.ldexp(c, half if noise is None else -half), status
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
            if weight.ndim == 2:
                # Whiten the single row directly without squaring small roots first.
                scale = weight[:, 0]
                scaled_design, _, _ = _scaled_product(scale, design)
                delta_terms, _, _ = _scaled_product(k.conj(scaled_design), scaled_design)
                linear_terms, linear_unit, linear_exp = _scaled_product(
                    _rows(k.conj(design), y),
                    _rows(k.conj(scale), y),
                    _rows(scale, y),
                    y,
                )
            else:
                delta_terms, _, _ = _scaled_product(k.conj(design), weight, design)
                linear_terms, linear_unit, linear_exp = _scaled_product(
                    _rows(k.conj(design), y),
                    _rows(weight, y),
                    y,
                )
            delta = k.scatter_add(k.real(delta_terms), indices, n=n)
            linear = k.scatter_add(linear_terms, indices, n=n)
            new_factor = factor + delta
            new_rhs = rhs + linear
            prec_mag = k.component_abs(stop_gradient(new_factor))
            _, prec_exp = k.frexp(k.where(k.isfinite(prec_mag), prec_mag, 1))
            status = _underflow_status(
                status,
                linear_terms,
                linear_unit,
                linear_exp,
                _rows(k.gather(prec_exp, indices), linear_terms),
                k.gather(new_rhs, indices),
            )
            return new_factor, new_rhs, status

        width = factor.shape[0] - 1
        if design.ndim == 1 and weight.ndim == 1:
            # Separate rows have no cross terms. Stream each rank-one column
            # so even observing all n coordinates needs only one n-vector.
            delta_terms, _, _ = _scaled_product(k.conj(design), weight, design)
            status = _finite(status, delta_terms)
            linear_terms, linear_unit, linear_exp = _scaled_product(
                _rows(k.conj(design), y),
                _rows(weight, y),
                y,
            )
            linear = k.scatter_add(linear_terms, indices, n=n)
            safe_design = k.where(status == 0, design, 0)

            def step(carry, data):
                lower, code = carry
                i, x, w = data
                w_mag = k.abs(stop_gradient(w))
                _, w_exp = k.frexp(k.where(k.isfinite(w_mag), w_mag, 0))
                half = w_exp // 2
                u = k.scatter_add(k.ldexp(k.conj(x), half)[None, None], i[None], n=n)
                updated, check = cholesky_update(
                    lower, u, k.ldexp(w, -2 * half)[None], bandwidth=width
                )
                return (updated, k.maximum(code, check)), check

            (factor, status), _ = k.scan(
                step, (factor, k.astype(status, dtype=np.int32)), (indices, safe_design, weight)
            )
            new_rhs = rhs + linear
            diag_mag = k.component_abs(stop_gradient(factor[0]))
            _, diag_exp = k.frexp(k.where(k.isfinite(diag_mag), diag_mag, 1))
            status = _underflow_status(
                status,
                linear_terms,
                linear_unit,
                linear_exp,
                _rows(2 * k.gather(diag_exp, indices), linear_terms),
                k.gather(new_rhs, indices),
            )
            return factor, new_rhs, status

        outside = k.abs(indices[:, None] - indices[None, :]) > width
        if weight.ndim == 2:
            c_exp = _peak_exponent(weight)
            h_exp = _peak_exponent(design)
            y_exp = _peak_exponent(y, axis=0)
            hat_c = k.ldexp(weight, -c_exp)
            hat_h = k.ldexp(design, -h_exp)
            hat_y = k.ldexp(y, -y_exp)
            w_design = hat_c * hat_h[None, :] if design.ndim == 1 else hat_c @ hat_h
            w_y = hat_c @ hat_y
            # Check the effective Gram on selected coordinates at unit scale so
            # correlated fill cannot be hidden by intermediate underflow.
            norm_gram = _adjoint(w_design) @ w_design
            gram = k.ldexp(norm_gram, 2 * (c_exp + h_exp))
            status = _finite(status, gram)
            fits = k.all(~outside | (norm_gram == 0) | ~k.isfinite(norm_gram))
            status = k.maximum(status, k.where(fits, 0, int(Status.VIOLATED)))
            ones_w = k.ones((m,), like=y, dtype=k.real(y).dtype)
            keep = k.ones((m,), like=y, dtype=np.bool_)
            columns_unit = k.where(status == 0, _adjoint(w_design), 0)
            raw_linear = columns_unit @ w_y
            linear_exp = 2 * c_exp + h_exp + y_exp
            linear_cols = k.ldexp(raw_linear, linear_exp)
            linear = k.scatter_add(linear_cols, indices, n=n)
            u = k.scatter_add(k.ldexp(columns_unit, c_exp + h_exp), indices, n=n)
            factor, code = cholesky_update(factor, u, ones_w, bandwidth=width)
            new_rhs = rhs + linear
            diag_mag = k.component_abs(stop_gradient(factor[0]))
            _, diag_exp = k.frexp(k.where(k.isfinite(diag_mag), diag_mag, 1))
            status = _underflow_status(
                k.maximum(status, code),
                linear_cols,
                raw_linear,
                linear_exp,
                _rows(2 * k.gather(diag_exp, indices), linear_cols),
                k.gather(new_rhs, indices),
            )
            factor, rhs = _guard_band_weights(factor, new_rhs, ones_w, keep)
            return factor, rhs, status

        # Scale rows by binary exponents so Gram, linear, and Cholesky updates
        # avoid spurious intermediate underflow or overflow while preserving AD.
        h_exp = _peak_exponent(design, axis=1)
        w_mag = k.abs(stop_gradient(weight))
        _, w_exp = k.frexp(k.where(k.isfinite(w_mag), w_mag, 0))
        half_w = w_exp // 2
        hat_h = k.ldexp(design, -h_exp[:, None])
        hat_w = k.ldexp(weight, -2 * half_w)
        row_peak = (
            k.max(k.component_abs(stop_gradient(design)), axis=1)
            if prod(design.shape)
            else k.zeros((m,), dtype=k.real(y).dtype, like=y)
        )
        row_active = (w_mag > 0) & (row_peak > 0)
        row_gram_exp = h_exp + half_w
        if m:
            min_exp = np.iinfo(np.int32).min // 4
            peak_gram_exp = k.max(k.where(row_active, row_gram_exp, min_exp))
            peak_gram_exp = k.where(k.all(~row_active), 0, peak_gram_exp)
        else:
            peak_gram_exp = k.zeros((), dtype=np.int32, like=y)
        gram_h = k.where(
            row_active[:, None], k.ldexp(hat_h, (row_gram_exp - peak_gram_exp)[:, None]), 0
        )
        norm_gram = (_adjoint(gram_h) * hat_w[None, :]) @ gram_h
        gram = k.ldexp(norm_gram, 2 * peak_gram_exp)
        status = _finite(status, gram)
        fits = k.all(~outside | (norm_gram == 0) | ~k.isfinite(norm_gram))
        status = k.maximum(status, k.where(fits, 0, int(Status.VIOLATED)))
        # Keep zero-weight columns for the signed update's weight derivative.
        # Only a missing row outside the envelope must be removed entirely.
        first = -k.max(k.where(design != 0, -indices[None, :], -n), axis=1)
        last = k.max(k.where(design != 0, indices[None, :], -1), axis=1)
        # Also reject active wide rows even if scaled down relative to a larger row.
        status = k.maximum(
            status, k.where(k.all(~row_active | (last - first <= width)), 0, int(Status.VIOLATED))
        )
        keep = (weight > 0) | (last - first <= width)
        columns_unit = k.where(keep[None, :] & (status == 0), _adjoint(hat_h), 0)
        y_unit, y_exp = _scale_parts(y)
        w_unit, w_full_exp = _scale_parts(weight)
        term_unit = _rows(w_unit, y) * y_unit
        term_exp = _rows(h_exp + w_full_exp, y) + y_exp
        scaled_y = k.ldexp(term_unit, term_exp)
        # An all-zero design row contributes 0 even if w * y would overflow.
        row_zero = row_peak == 0
        scaled_y = k.where(_rows(row_zero, y) & ~k.isfinite(stop_gradient(scaled_y)), 0, scaled_y)
        linear_cols = columns_unit @ scaled_y
        linear = k.scatter_add(linear_cols, indices, n=n)
        u = k.scatter_add(k.ldexp(columns_unit, row_gram_exp[None, :]), indices, n=n)
        factor, code = cholesky_update(factor, u, hat_w, bandwidth=width)
        status = k.maximum(status, code)
        new_rhs = rhs + linear
        if m and prod(y.shape):
            diag_mag = k.component_abs(stop_gradient(factor[0]))
            _, diag_exp = k.frexp(k.where(k.isfinite(diag_mag), diag_mag, 1))
            col_prec = 2 * k.gather(diag_exp, indices)
            active_col = k.component_abs(stop_gradient(columns_unit)) > 0
            max_i32 = np.iinfo(np.int32).max // 4
            row_prec = -k.max(k.where(active_col, -col_prec[:, None], -max_i32), axis=0)
            col_rhs_mag = k.component_abs(stop_gradient(k.gather(new_rhs, indices)))
            if y.ndim == 1:
                row_rhs_mag = k.max(k.where(active_col, col_rhs_mag[:, None], 0), axis=0)
            else:
                row_rhs_mag = k.max(
                    k.where(active_col[:, :, None], col_rhs_mag[:, None, :], 0), axis=0
                )
            row_has_col = ~k.all(~active_col, axis=0)
            status = _underflow_status(
                status,
                k.where(_rows(row_has_col, y), scaled_y, 0),
                k.where(_rows(row_has_col, y), term_unit, 0),
                term_exp,
                _rows(row_prec, y),
                row_rhs_mag,
            )
        factor, rhs = _guard_band_weights(factor, new_rhs, weight, keep)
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
        _budget(
            self.limits,
            (self._factor, observation, y),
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
                # Keep the whitening matrix at unit scale so C @ design and C @ y
                # do not spuriously underflow or overflow before _potter_row.
                info = np.finfo(canonical_dtype(k.real(rhs)))
                c_exp = _peak_exponent(weight)
                half_lo, half_hi = info.minexp // 2, (info.maxexp - 1) // 2
                shift = k.where(c_exp > half_hi, half_hi, k.where(c_exp < half_lo, half_lo, c_exp))
                hat_c = k.ldexp(weight, -shift)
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
            value = rhs / _rows(f, rhs)
        else:
            b = f.shape[0] - 1
            f_exp = _peak_exponent(f)
            r_exp = _peak_exponent(rhs, axis=0)
            hat_f = k.ldexp(f, -f_exp)
            intermediate = k.banded_substitution(hat_f, k.ldexp(rhs, -r_exp), width=b)
            value = k.banded_substitution(hat_f, intermediate, width=b, orientation="adjoint")
            value = k.ldexp(value, r_exp - 2 * f_exp)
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
            f_exp = _peak_exponent(f)
            value = k.ldexp(
                k.banded_inverse_diagonal(k.ldexp(f, -f_exp), width=f.shape[0] - 1),
                -2 * f_exp,
            )
        return self._answer(value)

    def as_gaussian(self) -> Gaussian:
        """Expose a law guarded by this state's stored status."""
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
        """Return the log density of each event."""
        return self.as_gaussian().log_prob.results(x, event_axis=event_axis)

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
