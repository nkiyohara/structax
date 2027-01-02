"""Fixed-storage Gaussian conditioning in square-root and information form."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .. import kernels as k
from .._domain import eye_like, pd_status, stop_gradient
from ..api import results
from ..api.domain_functions import domain_function
from ..backends import (
    array_dtype,
    canonical_dtype,
    dynamo_compiling,
    register_kinds,
    run_domain_fullgraph,
)
from ..errors import PlanningError
from ..fields import PyTreeNode, static, status_field
from ..kernels.safe_math import Gate
from ..limits import Limits
from ..operators import (
    Banded,
    Dense,
    Diagonal,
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
from . import _online_window as window
from ._common import _adjoint, _connect, _result, _worst
from ._online_noise import (
    _cast,
    _diagonal_values,
    _floor_exp,
    _info_underflow_status,
    _rows,
    prepare_whitener,
)
from ._online_rows import describe_local
from ._online_update import Buffer, Slot, Storage, plan_update
from .geometry import _checked_entries

if TYPE_CHECKING:
    from .gaussian import Gaussian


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


@dataclass(frozen=True, eq=False)
class OnlineGaussian(PyTreeNode):
    """An immutable Gaussian state for sequential noisy observations.

    Each update returns a new state with the same array shapes.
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
    def _from_prior(cls, prior, observation_like, max_observations):
        if dynamo_compiling():
            return run_domain_fullgraph(
                cls._from_prior_impl, (cls, prior, observation_like, max_observations)
            )
        return cls._from_prior_impl(cls, prior, observation_like, max_observations)

    @staticmethod
    def _from_prior_impl(cls, prior, observation_like, max_observations):
        if prior.support_factor is not None:
            raise ValueError(
                "online conditioning requires a full-rank prior without affine support"
            )
        operator = prior.operator
        n = int(operator.shape[0])
        local = None if observation_like is None else describe_local(observation_like, n)
        if max_observations is not None:
            return window.initialize(cls, prior, max_observations)
        kind = "dense"
        if local is not None:
            if isinstance(operator, Diagonal) and local.columns is None:
                kind = "diagonal"
            elif isinstance(operator, Banded) and prior._form != "covariance":
                kind = "banded"
        parameter = prior._parameter_result()
        precision = working_precision(operator, parameter.value)
        rhs = (
            parameter.value
            if array_dtype(parameter.value) == precision
            else k.astype(parameter.value, dtype=precision)
        )
        status = _worst(parameter.status)
        canonical = prior._form == "canonical"
        shape: tuple[int, ...] = (n, n) if kind == "dense" else (n,)
        if kind == "banded":
            shape = (max(map(abs, operator.offsets)) + 1, n)
        storage = Storage(
            (
                Slot({"factor": Buffer(shape, formed=kind == "dense")}),
                Slot({"rhs": Buffer(tuple(rhs.shape))}),
                Slot({"status": Buffer(())}),
            )
        )
        storage.require(prior.limits, (operator, rhs), n)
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
        factor, rhs = storage.hold("factor", factor), storage.hold("rhs", rhs)
        status = storage.hold("status", status)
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
        return state._commit(factor, rhs, Gate.start(status).require_finite(factor).status, prior)

    def _commit(self, factor, rhs, status, *sources):
        """Store a factor that `status` already covers, and poison a failed state."""
        gate = Gate.start(status).require_finite(rhs)
        ok = gate.ok

        def checked(value):
            return _connect(k.where(ok, value, float("nan")), ok, *sources)

        return replace(self, _factor=checked(factor), _rhs=checked(rhs), status=gate.status)

    @property
    def ok(self):
        """Whether all channels have succeeded."""
        return self.status == int(Status.OK)

    @property
    def max_observations(self) -> int | None:
        """Capacity in observation rows, or None for a stream without slots."""
        return self._factor.active.shape[0] if self._kind == "window" else None

    @property
    def active(self):
        """Boolean occupancy mask in slot order for a fixed-capacity stream."""
        if self._kind != "window":
            raise ValueError("slot inspection requires max_observations=...")
        return self._factor.active

    @property
    def count(self):
        """Number of occupied slots as a scalar integer array."""
        if dynamo_compiling():
            return run_domain_fullgraph(OnlineGaussian._count_impl, (self,))
        return self._count_impl()

    def _count_impl(self):
        return k.sum(k.astype(self.active, dtype=np.int32))

    @property
    def covariance(self) -> Operator:
        """Return the checked posterior covariance operator."""
        return self.as_gaussian().covariance

    def remove(self, index) -> OnlineGaussian:
        """Remove one slot or a nonempty sequence of distinct occupied slots.

        Requires `max_observations=`. Indices are zero-based integers, including
        traced scalars and vectors. An empty slot, duplicate or out-of-range
        index sets `Status.VIOLATED` for the whole request.
        """
        if self._kind != "window":
            raise ValueError("remove(index) requires online(max_observations=...)")
        return run_domain_fullgraph(window.remove, (self, index))

    def _safe(self, *, root_fallback=None):
        """Return the stored arrays, or finite stand-ins once the status has failed.

        The stand-in for a dense root is the identity. Pass `root_fallback` where
        nothing needs its covariance to be invertible.
        """
        gate = Gate.start(self.status)
        f = self._factor
        if self._kind == "dense":
            fallback: Any = eye_like(f.shape[0], f) if root_fallback is None else root_fallback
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
        if dynamo_compiling():
            return run_domain_fullgraph(
                OnlineGaussian._condition_impl,
                (self, observation, y),
                {"noise": noise, "noise_precision": noise_precision},
            )
        return self._condition_impl(observation, y, noise=noise, noise_precision=noise_precision)

    def _condition_impl(
        self, observation: Operator, y, *, noise=None, noise_precision=None
    ) -> OnlineGaussian:
        m, n = int(observation.shape[0]), int(observation.shape[1])
        rhs_shape = tuple(int(dim) for dim in self._rhs.shape)
        if n != rhs_shape[0] or tuple(int(dim) for dim in y.shape) != (m, *rhs_shape[1:]):
            raise ValueError("observation and channel shapes must match the online state")
        if (noise is None) == (noise_precision is None):
            raise ValueError("pass exactly one of noise and noise_precision")
        if self._kind == "window":
            return window.condition(self, observation, y, noise, noise_precision)
        metric = noise if noise is not None else noise_precision
        plan = plan_update(self._kind, self._factor, self._rhs, observation, y, metric)
        stored_noise = (metric,) if isinstance(metric, Operator) else ()
        inputs = (self._factor, observation, y, *stored_noise)
        plan.storage.require(self.limits, inputs, n)
        whitener, gate = prepare_whitener(
            m, self._rhs, noise, noise_precision, self._entries, self.status
        )
        # An update never inverts a covariance root, so zero stands in for a failed one.
        factor, rhs = self._safe(root_fallback=0)
        factor, rhs, status = plan.run(factor, rhs, y, whitener, self._entries, gate)
        return self._commit(factor, rhs, status, self, observation, y, noise, noise_precision)

    @domain_function
    def mean(self) -> Result[Any]:
        """Return the posterior mean for each channel."""
        if self._kind in ("dense", "window"):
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
        if self._kind == "window":
            return window.checked(answer, self)
        value = _connect(answer.value, answer.status == 0, self)
        return replace(answer, value=value, _masked=True)

    @domain_function
    def variance(self) -> Result[Any]:
        """Return marginal variances shared by every channel."""
        if self._kind == "window":
            return self._answer(self._factor.variance)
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
        if dynamo_compiling():
            return run_domain_fullgraph(OnlineGaussian._as_gaussian_impl, (self,))
        return self._as_gaussian_impl()

    def _as_gaussian_impl(self) -> Gaussian:
        if self._kind == "window":
            return window.as_gaussian(self)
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
        if self._kind == "window":
            return window.log_prob(self, x, event_axis)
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
        value = _connect(value, status == 0, self, x)
        return replace(answer, value=value, status=status, _masked=True)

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
        if dynamo_compiling():
            return run_domain_fullgraph(
                OnlineGaussian._predict_impl,
                (self, observation),
                {"noise": noise, "noise_precision": noise_precision, "offset": offset},
            )
        return self._predict_impl(
            observation, noise=noise, noise_precision=noise_precision, offset=offset
        )

    def _predict_impl(
        self, observation: Operator, *, noise=None, noise_precision=None, offset=None
    ) -> Gaussian:
        state = self
        if noise_precision is not None:
            if isinstance(noise_precision, (float, int)) and noise_precision == 0:
                raise ValueError("prediction requires strictly positive precision")
            whitener, gate = prepare_whitener(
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
