"""Fixed-storage Gaussian conditioning in square-root and information form."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import prod
from typing import TYPE_CHECKING, Any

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
            entries = prior._compute(dense_entries(prior._precision))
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
    if isinstance(operator, Dense) and prior._form == "covariance":
        # Reverse both axes to obtain K = U Uᴴ with U upper triangular.
        # Then R = U⁻¹ without forming the normal matrix of the inverse.
        def reverse(a):
            return k.flip(k.flip(a, axis=0), axis=1)

        upper = reverse(k.cholesky(reverse(safe)))
        return k.solve_triangular(upper, eye, lower=False), status
    return _adjoint(k.cholesky(safe)), status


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


def _variance(r):
    # P = Rᴴ R, so diag(P⁻¹) consists of row norms, not column norms.
    inverse = k.solve_triangular(r, eye_like(r.shape[0], r), lower=False)
    return k.sum(k.abs(inverse) ** 2, axis=1)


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


def _zero_weight_rows(r, z, design, observed, weight):
    """Restore the differential of the rows omitted by square-root whitening."""

    def value(r, z, h, y, w):
        # All weights reaching this rule are zero. Autograd needs distinct outputs.
        return r * 1, z * 1

    def tangent(inputs, directions, outputs):
        r, z, h, y, w = inputs
        dr, dz, dh, dy, dw = directions
        upper, projected = outputs

        # For A = [r; h], B = [z; y], W = diag(1, w), the outputs R, Z
        # satisfy Rᴴ R = Aᴴ W A and Rᴴ Z = Aᴴ W B. Use the same output R
        # for every row so mixed derivatives include changes in earlier steps.
        a, da = k.concatenate((r, h)), k.concatenate((dr, dh))
        b, db = k.concatenate((z, y)), k.concatenate((dz, dy))
        weights = k.concatenate((k.ones((r.shape[0],), dtype=w.dtype, like=w), w))
        changes = k.concatenate((k.zeros((r.shape[0],), dtype=w.dtype, like=w), dw))
        # V = A R⁻¹, D = dA R⁻¹. U = dR R⁻¹ is upper triangular with
        # real diagonal, hence determined by U + Uᴴ = R⁻ᴴ d(Aᴴ W A) R⁻¹.
        vh = k.solve_triangular(upper, _adjoint(a), lower=False, orientation="adjoint")
        direction_h = k.solve_triangular(upper, _adjoint(da), lower=False, orientation="adjoint")
        weighted = vh * weights[None, :]
        cross = weighted @ _adjoint(direction_h)
        change = cross + _adjoint(cross) + (vh * changes[None, :]) @ _adjoint(vh)
        u = k.triu(change, k=1) + 0.5 * k.diag(k.real(k.diagonal(change)))
        linear = (direction_h * weights[None, :] + vh * changes[None, :]) @ b + weighted @ db
        return u @ upper, linear - _adjoint(u) @ projected

    def restore():
        omitted = k.where(weight == 0, weight, 0)
        return backend_of(r).apply_jvp(value, tangent, r, z, design, observed, omitted)

    # The branch also preserves the custom rule under scan linearization on
    # JAX 0.10.2. Positive rows already contributed through QR.
    return k.branch(k.all(weight > 0), lambda: (r, z), restore)


def _srif(r, z, design, observed, status):
    # Only the design is full column rank. Augmenting it by the response
    # makes the QR pullback singular at exact fits and for wide responses.
    status = _finite(status, design, observed)
    a = k.concatenate((r, k.where(status == 0, design, 0)))
    rhs = k.concatenate((z, k.where(status == 0, observed, 0)))
    q, t = k.qr(a)
    projected = _adjoint(q) @ rhs
    pivots = k.diagonal(t)
    magnitude = k.abs(pivots)
    valid = k.all(k.isfinite(t)) & k.all(magnitude > 0)
    status = k.maximum(status, k.where(valid, 0, int(Status.UNRESOLVED)))
    phase = k.conj(pivots) / k.where(valid, magnitude, 1)
    r = phase[:, None] * t
    z = _rows(phase, projected) * projected

    # As in batch conditioning, require half the digits to survive rounding
    # the observed precision on conversion to the public precision law.
    safe = k.where(valid, stop_gradient(r), eye_like(r.shape[0], r))
    spread = _variance(safe)
    gain = k.sum(k.abs(stop_gradient(design)) ** 2, axis=0)
    resolved = k.all(gain * spread <= np.finfo(canonical_dtype(spread)).eps ** -0.5)
    return r, z, k.maximum(status, k.where(resolved, 0, int(Status.UNRESOLVED)))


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
    errors: str = static()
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
                rhs = _rows(factor, rhs) * rhs
        elif kind == "banded":
            factor, status = _band_factor(operator, rhs, status)
            if not canonical:
                image = prior._compute(apply(operator, rhs))
                status = k.maximum(status, _worst(image.status))
                rhs = image.value
        else:
            factor, status = _dense_factor(prior, rhs, status)
            rhs = (
                k.solve_triangular(factor, rhs, lower=False, orientation="adjoint")
                if canonical
                else factor @ rhs
            )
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
                root = k.cholesky(matrix)
                c = _adjoint(root) if noise is None else k.solve_triangular(root, eye, lower=True)
                return c, status
        if isinstance(value, PositiveScalar):
            value = value.value
            strict = True
        if getattr(value, "shape", ()) not in ((), (rows,)):
            raise ValueError("noise must be scalar, diagonal or a square operator")
        value = value * k.ones((rows,), like=like, dtype=like.dtype)
        value, code = _checked_entries(value, semidefinite=noise is None and not strict)
        w = k.real(_cast(value, like))
        return (1 / w if noise is not None else w), k.maximum(self.status, code)

    def _local_update(self, factor, rhs, H, y, weight, status):
        m, n = H.shape
        local = _local(H, n)
        if local is None:
            raise ValueError("expected a selection or local observation")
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
        design = k.where(status == 0, design, 0)
        if self._kind == "diagonal":
            if design.ndim != 1:
                raise ValueError("mixed rows do not preserve diagonal precision")
            if weight.ndim == 2:
                weight = k.abs(weight[:, 0]) ** 2
            weighted = k.conj(design) * weight
            delta = k.scatter_add(k.abs(design) ** 2 * weight, indices, n=n)
            linear = k.scatter_add(_rows(weighted, y) * y, indices, n=n)
            return factor + delta, rhs + linear, status

        width = factor.shape[0] - 1
        if design.ndim == 1 and weight.ndim == 1:
            # Separate rows have no cross terms. Stream each rank-one column
            # so even observing all n coordinates needs only one n-vector.
            linear = k.scatter_add(_rows(k.conj(design) * weight, y) * y, indices, n=n)

            def step(carry, data):
                lower, code = carry
                i, x, w = data
                u = k.scatter_add(k.conj(x)[None, None], i[None], n=n)
                updated, check = cholesky_update(lower, u, w[None], bandwidth=width)
                return (updated, k.maximum(code, check)), check

            (factor, status), _ = k.scan(
                step, (factor, k.astype(status, dtype=np.int32)), (indices, design, weight)
            )
            return factor, rhs + linear, status

        if weight.ndim == 2:
            design = weight * design[None, :] if design.ndim == 1 else weight @ design
            y = weight @ y
            weight = k.ones((m,), like=y, dtype=k.real(y).dtype)
        # Check the effective Gram on selected coordinates. A correlated
        # observation can introduce fill between two individually narrow rows.
        weighted = _adjoint(design) * weight[None, :]
        gram = weighted @ design
        outside = k.abs(indices[:, None] - indices[None, :]) > width
        status = _finite(status, gram)
        fits = k.all(~outside | (gram == 0) | ~k.isfinite(gram))
        status = k.maximum(status, k.where(fits, 0, int(Status.VIOLATED)))
        # Keep zero-weight columns for the signed update's weight derivative.
        # Only a missing row outside the envelope must be removed entirely.
        first = -k.max(k.where(design != 0, -indices[None, :], -n), axis=1)
        last = k.max(k.where(design != 0, indices[None, :], -1), axis=1)
        keep = (weight > 0) | (last - first <= width)
        columns = k.where(keep[None, :] & (status == 0), _adjoint(design), 0)
        linear = k.scatter_add((columns * weight[None, :]) @ y, indices, n=n)
        u = k.scatter_add(columns, indices, n=n)
        factor, code = cholesky_update(factor, u, weight, bandwidth=width)
        factor, rhs = _guard_band_weights(factor, rhs + linear, weight, keep)
        return factor, rhs, k.maximum(status, code)

    def condition(self, H: Operator, y, *, noise=None, noise_precision=None) -> OnlineGaussian:
        """Assimilate y = H x + ε, preserving the prior's channel count.

        Supply exactly one noise covariance or precision. Zero scalar or
        diagonal precision omits the corresponding rows, including NaN data.
        In a banded state, a missing row that would widen the band has a NaN
        precision derivative because no positive weight is admissible.
        A failed update poisons the entire state until explicitly recovered.
        """
        m, n = H.shape
        if n != self._rhs.shape[0] or y.shape != (m, *self._rhs.shape[1:]):
            raise ValueError("observation and channel shapes must match the online state")
        d = prod(y.shape[1:])
        dense_state = self._kind == "dense"
        workspace = (
            (n + m) * (2 * n + d) + n * n
            if dense_state
            else 2 * prod(self._factor.shape) + n * d + m * d
        )
        metric = noise if noise is not None else noise_precision
        if isinstance(metric, Operator) and not isinstance(metric, (Diagonal, Identity)):
            workspace += 2 * m * m
        if self._kind == "banded":
            local = _local(H, n)
            if local is not None and isinstance(local[1], Dense):
                columns = local[1].shape[1]
                workspace += columns * columns + n * m
        _budget(
            self.limits,
            (self._factor, H, y),
            n,
            dense_size=max(n * n, m * n) if dense_state else 0,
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
            design, code = self._entries(H)
            status = k.maximum(status, code)
            if weight.ndim == 1:
                active = weight > 0
                design = _mask_missing(weight, design)
                root = k.where(active, k.sqrt(k.where(active, weight, 1)), 0)
                status = _finite(status, design)
                design = k.where(status == 0, design, 0)
                factor, rhs, status = _srif(
                    factor, rhs, root[:, None] * design, _rows(root, observed) * observed, status
                )
                if noise_precision is not None:
                    factor, rhs = _zero_weight_rows(factor, rhs, design, observed, weight)
            else:
                status = _finite(status, design)
                design = weight @ k.where(status == 0, design, 0)
                observed = weight @ observed
                factor, rhs, status = _srif(factor, rhs, design, observed, status)
        else:
            factor, rhs, status = self._local_update(factor, rhs, H, observed, weight, status)
        return self._commit(factor, rhs, status, self, H, y, noise, noise_precision)

    @domain_function
    def mean(self) -> Result[Any]:
        """Return the posterior mean for each channel."""
        f, rhs = self._safe()
        if self._kind == "dense":
            value = k.solve_triangular(f, rhs, lower=False)
        elif self._kind == "diagonal":
            value = rhs / _rows(f, rhs)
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
            value = _variance(f)
        elif self._kind == "diagonal":
            value = 1 / k.real(f)
        else:
            value = k.banded_inverse_diagonal(f, width=f.shape[0] - 1)
        return self._answer(value)

    def as_gaussian(self) -> Gaussian:
        """Expose a precision-form law guarded by this state's stored status."""
        f, _ = self._safe()
        if self._kind == "dense":
            precision = dense(_adjoint(f) @ f, positive_definite)
        elif self._kind == "diagonal":
            precision = diag(f, positive_definite)
        else:
            precision = _band_precision(f)
        return self._law.from_precision(
            guard_operator(precision, self.status),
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

    def predict(self, H: Operator, *, noise=None, noise_precision=None, offset=None) -> Gaussian:
        """Predict H x + offset with optional strictly positive definite noise.

        This is a non-mutating observation prediction, not a time evolution.
        With both noise arguments omitted it is a noiseless pushforward.
        """
        state = self
        if noise_precision is not None:
            if isinstance(noise_precision, (float, int)) and noise_precision == 0:
                raise ValueError("prediction requires strictly positive precision")
            weight, status = self._noise(H.shape[0], noise, noise_precision, strict=True)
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
            H, noise=noise, noise_precision=noise_precision, offset=offset
        )


register_kinds(OnlineGaussian)
