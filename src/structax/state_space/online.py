"""One-state Kalman filtering with a checked, fixed-structure carry."""

from dataclasses import dataclass, replace
from typing import Any, Literal, Self

from array_api_compat import array_namespace

from .. import kernels as k
from .._domain import guard_derivatives, pd_status
from ..api.domain_functions import domain_function
from ..backends import dynamo_compiling, native_backend_of, register_kinds, run_domain_fullgraph
from ..distributions import Gaussian
from ..fields import PyTreeNode, static, status_field
from ..operators import Array, dense, guard_operator
from ..properties import positive_definite
from ..result import Diagnostics, Result, Status
from ._numerics import _eye, _field_array, _mv, _result, variance_status
from .filtering import _condition_noise, _likelihood, _masked_observation, _predict, _update


def _array(value, like, shape, name):
    a = _field_array(array_namespace(like), value, like)
    if a.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    return a


def _finite(status, *arrays):
    xp = array_namespace(status)
    for a in arrays:
        status = xp.maximum(status, xp.where(xp.all(xp.isfinite(a)), 0, int(Status.UNRESOLVED)))
    return status


@dataclass(frozen=True, eq=False)
class OnlineFilter(PyTreeNode):
    """Streaming Kalman belief returned by `LinearGaussianStateSpace.online`.

    Each operation returns a new state. `covariance` is the current dense
    covariance and `log_likelihood` accumulates the observed log densities.
    The scalar `status` covers the entire prefix. Use `stx.recover(trial, old)`
    to discard a failed operation, including its time advance.

    Overrides are single arrays in the model's dtype and apply once.
    A prediction uses the most recent update at the departing time for
    `cross_covariance`. A prediction without an update uses marginal Q.
    """

    _model: Any
    _mean: Any
    covariance: Any
    log_likelihood: Any
    _time: Any
    _pending: Any
    _y: Any
    _mask: Any
    _h: Any
    _r: Any
    status: Any = status_field(lambda _: len(Status))
    _length: int | None = static()
    errors: Literal["nan", "raise", "warn"] = static()

    @classmethod
    def _start(cls, model, length):
        if dynamo_compiling():
            return run_domain_fullgraph(cls._start_impl, (cls, model, length))
        return cls._start_impl(cls, model, length)

    @staticmethod
    def _start_impl(cls, model, length):
        mean, p = model.initial_mean, model.initial_covariance
        xp = array_namespace(p)
        h, r = model.observation_matrices, model.observation_noise
        h = xp.zeros_like(h if h.ndim == 2 else h[0])
        y = xp.zeros_like(h[:, 0])
        time = xp.zeros_like(model._time_status)
        status = _finite(xp.maximum(model._time_status, pd_status(p)), mean)
        state = cls(
            _model=model,
            _mean=mean,
            covariance=p,
            log_likelihood=xp.zeros_like(xp.real(mean[0])),
            _time=time,
            _pending=xp.zeros_like(time, dtype=xp.bool),
            _y=y,
            _mask=xp.zeros_like(y, dtype=xp.bool),
            _h=h,
            _r=_eye(r),
            status=status,
            _length=length,
            errors=model.errors,
        )
        return state._commit(mean, p, state.log_likelihood, status, (mean, p))

    @domain_function
    def mean(self) -> Result[Array]:
        """Return the current mean of shape ``(d,)``, or use `mean.results()` for status."""
        return Result(self._mean, self.status, Diagnostics(), _masked=True)

    def as_gaussian(self) -> Gaussian:
        """Expose the current belief with its stored status and planning options."""
        if dynamo_compiling():
            return run_domain_fullgraph(OnlineFilter._as_gaussian_impl, (self,))
        return self._as_gaussian_impl()

    def _as_gaussian_impl(self) -> Gaussian:
        return Gaussian.from_covariance(
            guard_operator(dense(self.covariance, positive_definite), self.status),
            mean=self._mean,
            errors=self.errors,
            **self._options(),
        )

    def _options(self):
        return dict(
            limits=self._model.limits,
            rules=self._model.rules,
            verify_residuals=self._model.verify_residuals,
        )

    def _commit(self, mean, p, likelihood, status, sources, **changes):
        result = _result((mean, p, likelihood), status)
        mean, p, likelihood = (guard_derivatives(x, result.ok, sources) for x in result.value)
        return replace(
            self,
            _mean=mean,
            covariance=p,
            log_likelihood=likelihood,
            status=result.status,
            **changes,
        )

    def _matrix(self, default, override, name, *, transition=False):
        if override is not None:
            return _array(override, self._mean, default.shape[-2:], name)
        if default.ndim == 2:
            return default
        # A T-row transition schedule has an unused leading entry. A missing
        # row produces a checked failure even on backends that clamp indices.
        xp = array_namespace(default)
        i = self._time + int(transition and default.shape[0] == self._length)
        if not default.shape[0]:
            return xp.full_like(xp.sum(default, axis=0), float("nan"))
        row = k.gather(default, xp.where(i < default.shape[0], i, 0))
        return xp.where(i < default.shape[0], row, float("nan"))

    def predict(
        self,
        *,
        transitions: Array | None = None,
        process_noise: Array | None = None,
        offset: Array | None = None,
        cross_covariance: Array | None = None,
    ) -> Self:
        """Advance once using F, Q and an optional additive state offset.

        `cross_covariance` is Cov(w[t], v[t]) on this outgoing transition.
        Pass a zero matrix to override a correlated model with independence.
        """
        if dynamo_compiling():
            return run_domain_fullgraph(
                OnlineFilter._predict_impl,
                (self,),
                {
                    "transitions": transitions,
                    "process_noise": process_noise,
                    "offset": offset,
                    "cross_covariance": cross_covariance,
                },
            )
        return self._predict_impl(
            transitions=transitions,
            process_noise=process_noise,
            offset=offset,
            cross_covariance=cross_covariance,
        )

    def _predict_impl(
        self,
        *,
        transitions: Array | None = None,
        process_noise: Array | None = None,
        offset: Array | None = None,
        cross_covariance: Array | None = None,
    ) -> Self:
        active = array_namespace(self._pending).ones_like(self._pending)
        return self._advance(active, transitions, process_noise, offset, cross_covariance)

    def _advance(self, active, transitions, process_noise, offset, cross_covariance):
        model = self._model
        xp = array_namespace(self._mean)
        f = self._matrix(model.transitions, transitions, "transitions", transition=True)
        q = self._matrix(model.process_noise, process_noise, "process_noise", transition=True)
        # step on a prior uses the identity map, without checking unused rows.
        f = xp.where(active, f, _eye(f))
        q = xp.where(active, q, _eye(q))
        b = xp.zeros_like(self._mean)
        if offset is not None:
            b = xp.where(active, _array(offset, b, b.shape, "offset"), b)
        status = _finite(xp.maximum(self.status, pd_status(q)), f, b)
        sources: tuple[Any, ...] = (self._mean, self.covariance, f, q, b)
        regression = None
        if cross_covariance is not None or model.cross_covariance is not None:
            if model.cross_covariance is None:
                s = _array(cross_covariance, f, (f.shape[0], self._y.shape[0]), "cross_covariance")
            else:
                s = self._matrix(
                    model.cross_covariance, cross_covariance, "cross_covariance", transition=True
                )
            s = xp.where(self._pending, s, 0)
            sources += (s, self._r, self._h, self._y)
            y, h, r = _masked_observation(self._y, self._h, self._r, self._mask)
            regression, q, status = _condition_noise(
                q, self._r, s, status, mask=self._mask, masked_r=r, **self._options()
            )
        # A rejected branch still receives zero cotangents during recovery.
        # Keep NaNs out of products so their pullbacks also return zero.
        good = status == 0
        f, b = xp.where(good, f, 0), xp.where(good, b, 0)
        if regression is not None:
            regression = xp.where(good, regression, 0)
            f = f - regression @ xp.where(good, h, 0)
            b = b + _mv(regression, xp.where(good, y, 0))
        mean, p = _predict(
            f,
            xp.where(good & active, q, 0),
            xp.where(good, self._mean, 0),
            xp.where(good, self.covariance, _eye(self.covariance)),
            b,
        )
        status = variance_status(status, p)
        return self._commit(
            mean,
            p,
            self.log_likelihood,
            status,
            sources,
            _time=self._time + xp.astype(active, self._time.dtype),
            _pending=xp.zeros_like(self._pending),
        )

    def update(
        self,
        y: Array,
        *,
        mask: Array | None = None,
        observation: Array | None = None,
        noise: Array | None = None,
    ) -> Self:
        """Condition at the current time using observation matrix H and noise R.

        `y` has shape ``(m,)``. A boolean scalar or vector marks observed entries.
        Multiple updates at one time use independent measurements. Only the
        last measurement couples to the next process increment.
        """
        if dynamo_compiling():
            return run_domain_fullgraph(
                OnlineFilter._update_impl,
                (self, y),
                {"mask": mask, "observation": observation, "noise": noise},
            )
        return self._update_impl(y, mask=mask, observation=observation, noise=noise)

    def _update_impl(
        self,
        y: Array,
        *,
        mask: Array | None = None,
        observation: Array | None = None,
        noise: Array | None = None,
    ) -> Self:
        xp = array_namespace(self._mean)
        y = _array(y, self._mean, self._y.shape, "y")
        h = self._matrix(self._model.observation_matrices, observation, "observation")
        r = self._matrix(self._model.observation_noise, noise, "noise")
        if mask is None:
            mask = xp.ones_like(y, dtype=xp.bool)
        else:
            mask = native_backend_of(y).asarray(mask, like=y)
            if mask.dtype != xp.bool or mask.shape not in ((), y.shape):
                raise ValueError("mask must be boolean with shape () or (m,)")
            mask = xp.broadcast_to(mask, y.shape)
        values, matrix, noise_matrix = _masked_observation(y, h, r, mask)
        status = _finite(xp.maximum(self.status, pd_status(r)), h, values)
        good = status == 0
        posterior = _update(
            xp.where(good, self._mean, 0),
            xp.where(good, self.covariance, _eye(self.covariance)),
            xp.where(good, matrix, 0),
            xp.where(good, noise_matrix, _eye(r)),
            xp.where(good, values, 0),
            **self._options(),
        )
        status = variance_status(xp.maximum(status, posterior.status), posterior.covariance)
        likelihood = self.log_likelihood + _likelihood(posterior.likelihood_term, mask, h)
        return self._commit(
            posterior.mean,
            posterior.covariance,
            likelihood,
            status,
            (self._mean, self.covariance, self.log_likelihood, y, h, r),
            _pending=xp.ones_like(self._pending),
            _y=y,
            _mask=mask,
            _h=h,
            _r=r,
        )

    def step(
        self,
        y: Array,
        *,
        mask: Array | None = None,
        transitions: Array | None = None,
        process_noise: Array | None = None,
        observation: Array | None = None,
        noise: Array | None = None,
        offset: Array | None = None,
        cross_covariance: Array | None = None,
    ) -> Self:
        """Predict after a previous update, then observe y.

        On the initial or explicitly predicted prior this only updates.
        Otherwise F, Q, offset and cross_covariance describe the transition
        into the new state. H and R describe its new observation.
        """
        if dynamo_compiling():
            return run_domain_fullgraph(
                OnlineFilter._step_impl,
                (self, y),
                {
                    "mask": mask,
                    "transitions": transitions,
                    "process_noise": process_noise,
                    "observation": observation,
                    "noise": noise,
                    "offset": offset,
                    "cross_covariance": cross_covariance,
                },
            )
        return self._step_impl(
            y,
            mask=mask,
            transitions=transitions,
            process_noise=process_noise,
            observation=observation,
            noise=noise,
            offset=offset,
            cross_covariance=cross_covariance,
        )

    def _step_impl(
        self,
        y: Array,
        *,
        mask: Array | None = None,
        transitions: Array | None = None,
        process_noise: Array | None = None,
        observation: Array | None = None,
        noise: Array | None = None,
        offset: Array | None = None,
        cross_covariance: Array | None = None,
    ) -> Self:
        prior = self._advance(self._pending, transitions, process_noise, offset, cross_covariance)
        return prior._update_impl(y, mask=mask, observation=observation, noise=noise)


register_kinds(OnlineFilter)
