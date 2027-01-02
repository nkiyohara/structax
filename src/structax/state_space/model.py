"""Linear Gaussian model construction, observation preparation and sampling."""

from dataclasses import dataclass, replace
from operator import index
from typing import Any, Literal, Self

from array_api_compat import array_namespace

from .. import kernels as k
from .._domain import adjoint as _adjoint
from .._domain import equation_operator, guard_derivatives, pd_status, sample_key, stability_status
from .._domain import stop_gradient as _stop
from ..api import results as execute_results
from ..api.defaults import default_rules
from ..api.domain_functions import domain_function, validate_errors
from ..backends import array_dtype, backend_of, native_backend_of, register_kinds
from ..families.lti_state_space.algorithms import time_scan
from ..fields import PyTreeNode, array_leaves, map_leaves, static
from ..kernels import streams
from ..limits import Limits, strict_bool
from ..operators import Array, Operator, block_diag, dense
from ..properties import positive_definite
from ..queries import dense_entries, sample, solve
from ..result import Diagnostics, Result, Status
from ..rules import Rules
from ._numerics import Observations, _eye, _field_array, _mv, _result
from .bridging import BridgeState, condition_endpoints
from .discretize import _discretize
from .filtering import FilteringState, _condition_noise, _masked_observation, filter_observations
from .online import OnlineFilter
from .smoothing import SmoothingState, smooth_observations


def _stationary_covariance(a, q, discrete, limits, rules, verify_residuals):
    if a.ndim != 2 or q.ndim != 2:
        raise ValueError("stationary initialization requires time-invariant dynamics and noise")
    xp = array_namespace(a)
    code, gap = stability_status(_stop(a), discrete, 0)
    unstable = gap <= 0
    code = xp.maximum(xp.where(unstable, int(Status.VIOLATED), code), pd_status(q, positive=False))
    safe = xp.where(code == 0, a, -0.5 * _eye(a))
    coefficient = equation_operator(_adjoint(safe), discrete)
    rhs = q if discrete else -q
    answer = execute_results(
        solve(coefficient, rhs.reshape(-1)),
        limits=limits,
        rules=rules,
        verify_residuals=verify_residuals,
    )
    p = answer.value.reshape(a.shape)
    code = xp.maximum(code, answer.status)
    return xp.where(code == 0, (p + _adjoint(p)) / 2, float("nan")), code


@dataclass(frozen=True, eq=False, init=False)
class LinearGaussianStateSpace(PyTreeNode):
    """A discrete or continuous-discrete linear Gaussian state-space model.

    The model is x[0] ~ N(m₀, P₀), x[t+1] = F[t] x[t] + w[t] with
    w[t] ~ N(0, Q[t]), and y[t] = H[t] x[t] + v[t] with v[t] ~ N(0, R[t]).
    Matrices may be invariant or have leading time axes. Covariances must be
    positive definite; no jitter is added. Complex parameters describe proper
    complex Gaussian variables. Build a model sampled from a continuous SDE with
    `from_continuous`.

    `sample` infers T from time-varying parameters (or ``times``); an entirely
    invariant model has a one-point sampling horizon. Inference takes T from y.

    Args:
        transitions: F, of shape ``(d, d)``, or ``(T − 1, d, d)`` for a time-varying
            model. T entries are also accepted, with entry zero unused.
        process_noise: Q, with the same conventions as `transitions`.
        observation_matrices: H, of shape ``(m, d)`` or ``(T, m, d)``.
        observation_noise: R, of shape ``(m, m)`` or ``(T, m, m)``.
        initial_mean: m₀, of shape ``(d,)``. Defaults to zero.
        initial_covariance: P₀, of shape ``(d, d)``. Defaults to the identity.
            For stable time-invariant dynamics, ``"stationary"`` uses the
            infinite-time covariance.
        cross_covariance: Cov(w[t], v[t]), shape ``(d, m)`` or with the transition
            time axis. For continuous models w is the discretized increment.
        limits: Resource limits applied to every constituent plan.
        rules: The rules every constituent plan may use.

    Examples:
        A scalar random walk observed with unit noise:

        >>> from structax.state_space import LinearGaussianStateSpace
        >>> model = LinearGaussianStateSpace(np.eye(1), np.eye(1), np.eye(1), np.eye(1))
        >>> y = np.array([[0.5], [1.0], [0.0]])
        >>> print(f"{float(model.log_likelihood(y)):.4f}")
        -4.3085
        >>> print(np.round(np.asarray(model.smooth(y).means[:, 0]), 4))
        [0.3462 0.5385 0.2692]
    """

    _result_tree_leaf = True

    transitions: Any
    process_noise: Any
    observation_matrices: Any
    observation_noise: Any
    initial_mean: Any
    initial_covariance: Any
    cross_covariance: Any
    limits: Limits = static(default=Limits())
    errors: Literal["nan", "raise", "warn"] = static(default="nan")
    verify_residuals: bool = static(default=True)
    rules: Rules = static(default=default_rules)
    _length: int | None = static(default=None)
    _time_status: Any = 0

    def __init__(
        self,
        transitions: Array | Operator,
        process_noise: Array | Operator,
        observation_matrices: Array | Operator,
        observation_noise: Array | Operator,
        initial_mean: Array | None = None,
        initial_covariance: Array | Operator | Literal["stationary"] | None = None,
        *,
        cross_covariance: Array | Operator | Literal[0] | None = None,
        rules: Rules | None = None,
        limits: Limits | None = None,
        verify_residuals: bool = True,
        errors: Literal["nan", "raise", "warn"] = "nan",
    ):
        verify_residuals = strict_bool(verify_residuals)
        validate_errors(errors)
        limits = Limits() if limits is None else limits
        rules = default_rules if rules is None else rules
        statuses = []

        def form_entries(a):
            if isinstance(a, Operator):
                formation_limits = limits._with_formation_budget(
                    array_leaves(a), dimension=max(a.shape, key=int)
                )
                answer = execute_results(
                    dense_entries(a),
                    limits=formation_limits,
                    rules=rules,
                    verify_residuals=verify_residuals,
                )
                statuses.append(answer.status)
                return answer.value
            return a

        values = [
            form_entries(a)
            for a in (transitions, process_noise, observation_matrices, observation_noise)
        ]
        if type(cross_covariance) in (int, float) and cross_covariance == 0:
            cross_covariance = None
        if cross_covariance is not None:
            values.append(form_entries(cross_covariance))
        initial_covariance = form_entries(initial_covariance)
        if isinstance(initial_covariance, str):
            if initial_covariance != "stationary":
                raise ValueError("the only named initial covariance is 'stationary'")
            initial_covariance = None
            stationary = True
        else:
            stationary = False
        backend = backend_of(*values, initial_mean, initial_covariance)
        values = list(map(backend.asarray, values))
        xp = array_namespace(*values)
        if any(a.ndim not in (2, 3) or array_dtype(a).kind not in "fc" for a in values):
            raise TypeError(
                "model matrices must be floating or complex arrays with two or three axes"
            )
        dtype = xp.result_type(
            *(a.dtype for a in values),
            *(a.dtype for a in (initial_mean, initial_covariance) if a is not None),
        )
        values = [xp.astype(a, dtype) for a in values]
        cross = values.pop() if cross_covariance is not None else None
        f, q, h, r = values
        d, m = f.shape[-1], h.shape[-2]
        if (
            not d
            or not m
            or f.shape[-2:] != (d, d)
            or q.shape[-2:] != (d, d)
            or h.shape[-1] != d
            or r.shape[-2:] != (m, m)
        ):
            raise ValueError(
                "expected transitions/process_noise (d,d), observation_matrices (m,d), "
                "observation_noise (m,m)"
            )
        mean = (
            xp.zeros((d,), dtype=f.dtype, device=backend.device_of(f))
            if initial_mean is None
            else backend.asarray(initial_mean, like=f, dtype=dtype)
        )
        if stationary:
            cov, code = _stationary_covariance(
                f, q, True, limits, rules, verify_residuals=verify_residuals
            )
            statuses.append(code)
        else:
            cov = (
                _eye(f)
                if initial_covariance is None
                else backend.asarray(initial_covariance, like=f, dtype=dtype)
            )
        if mean.shape != (d,) or cov.shape != (d, d):
            raise ValueError("initial_mean and initial_covariance must have shapes (d,) and (d,d)")
        if cross is not None and cross.shape[-2:] != (d, m):
            raise ValueError("cross_covariance must have trailing shape (d, m)")
        dynamics = (f, q) if cross is None else (f, q, cross)
        lengths = [a.shape[0] for a in (h, r) if a.ndim == 3]
        length = (
            lengths[0] if lengths else next((a.shape[0] + 1 for a in dynamics if a.ndim == 3), None)
        )
        if length is not None:
            if length < 1 or any(n != length for n in lengths):
                raise ValueError("inconsistent or empty observation time axes")
            for a in dynamics:
                if a.ndim == 3 and a.shape[0] not in (length - 1, length):
                    raise ValueError("transition time axes must have T-1 or T entries")
        for name, value in zip(
            ("transitions", "process_noise", "observation_matrices", "observation_noise"),
            values,
            strict=True,
        ):
            object.__setattr__(self, name, value)
        for name, value in {
            "cross_covariance": cross,
            "initial_mean": mean,
            "initial_covariance": cov,
            "limits": limits,
            "rules": rules,
            "errors": errors,
            "verify_residuals": verify_residuals,
            "_length": length,
            "_time_status": backend.asarray(
                xp.max(xp.stack(statuses)) if statuses else 0, like=f, dtype=xp.int32
            ),
        }.items():
            object.__setattr__(self, name, value)

    def __repr__(self):
        return (
            f"LinearGaussianStateSpace(state_dim={self.transitions.shape[-1]}, "
            f"observation_dim={self.observation_matrices.shape[-2]}, "
            f"length={self._length}, errors={self.errors!r})"
        )

    @domain_function
    @classmethod
    def from_continuous(
        cls,
        drift: Array,
        diffusion: Array,
        times: Array,
        observation_matrices: Array,
        observation_noise: Array,
        initial_mean: Array | None = None,
        initial_covariance: Array | Literal["stationary"] | None = None,
        *,
        cross_covariance: Array | Operator | Literal[0] | None = None,
        rules: Rules | None = None,
        limits: Limits | None = None,
        verify_residuals: bool = True,
        errors: Literal["nan", "raise", "warn"] = "nan",
    ) -> Result[Self]:
        """Sample the continuous SDE dx = A x dt + dβ at the given observation times.

        Each transition and process noise is the exact `stx.state_space.van_loan_step` over
        the interval between consecutive times.

        Args:
            drift: The drift A, of shape ``(d, d)``.
            diffusion: The diffusion Q, the instantaneous covariance of dβ.
            times: Strictly increasing, finite real observation times, of length T.
            observation_matrices: H, as for the constructor.
            observation_noise: R, as for the constructor.
            cross_covariance: Covariance of the interval increment with observation
                noise at its left endpoint, as for the discrete constructor.
            initial_mean: m₀ at the first time. Defaults to zero.
            initial_covariance: P₀ at the first time. Defaults to the identity.
            limits: Resource limits applied to every constituent plan.
            rules: The rules every constituent plan may use.

        Returns:
            A `LinearGaussianStateSpace` on the T observation times.
        """
        verify_residuals = strict_bool(verify_residuals)
        validate_errors(errors)
        backend = backend_of(drift, diffusion, times)
        times = backend.asarray(times)
        if times.ndim != 1 or not times.shape[0] or array_dtype(times).kind not in "iuf":
            raise ValueError("times must be a nonempty one-dimensional real array")
        xp = array_namespace(times)
        drift, diffusion = (backend.asarray(v, like=times) for v in (drift, diffusion))
        ordered = xp.all(times[1:] > times[:-1])
        grid = xp.astype(times, xp.result_type(xp.real(drift).dtype, times.dtype, xp.float32))
        intervals = grid[1:] - grid[:-1]
        representable = xp.all(xp.isfinite(intervals) & (intervals > 0))
        status = xp.where(representable, 0, int(Status.UNRESOLVED))
        status = xp.where(ordered, status, int(Status.VIOLATED))
        status = xp.where(xp.all(xp.isfinite(grid)), status, int(Status.UNRESOLVED))
        if (
            drift.ndim != 2
            or not drift.shape[0]
            or drift.shape != (drift.shape[0],) * 2
            or diffusion.shape != drift.shape
        ):
            raise ValueError("drift and diffusion must have the same nonempty square shape")
        status = xp.maximum(status, pd_status(diffusion, positive=False))
        status = xp.maximum(status, xp.where(xp.all(xp.isfinite(drift)), 0, int(Status.UNRESOLVED)))
        if isinstance(initial_covariance, str) and initial_covariance == "stationary":
            initial_covariance, stationary_status = _stationary_covariance(
                drift,
                diffusion,
                False,
                limits or Limits(),
                rules or default_rules,
                verify_residuals=verify_residuals,
            )
            status = xp.maximum(status, stationary_status)
        good = status == 0
        (f, q), step_status = _discretize(
            xp.where(good, drift, 0),
            xp.where(good, diffusion, _eye(diffusion)),
            xp.where(good, intervals, 1),
            verify_residuals=verify_residuals,
        )
        status = xp.maximum(status, step_status)
        # The placeholders above carry no derivative to a rejected drift,
        # diffusion or time. Connect those inputs to the sampled dynamics, so
        # a failed discretization never reports a finite derivative.
        valid = status == 0
        sources = tuple(a for a in (drift, diffusion, grid) if array_dtype(a).kind in "fc")
        f, q = (guard_derivatives(a, valid, sources) for a in (f, q))
        model = cls(
            f,
            q,
            observation_matrices,
            observation_noise,
            initial_mean,
            initial_covariance,
            errors=errors,
            verify_residuals=verify_residuals,
            limits=limits,
            rules=rules,
            cross_covariance=cross_covariance,
        )
        # A single time has no intervals, so F and Q are empty and no cotangent
        # reaches them. Every query reads the never-empty prior, so it carries
        # the same connection.
        for name in ("initial_mean", "initial_covariance"):
            prior = guard_derivatives(getattr(model, name), valid, sources)
            object.__setattr__(model, name, prior)
        status = xp.astype(xp.maximum(model._time_status, status), xp.int32)
        object.__setattr__(model, "_time_status", status)
        return Result(model, status, Diagnostics())

    def _unbroadcast(self, length):
        values = []
        for a, transition in (
            (self.transitions, True),
            (self.process_noise, True),
            (self.observation_matrices, False),
            (self.observation_noise, False),
        ):
            size = max(length - 1, 0) if transition else length
            if a.ndim == 2:
                values.append(a)
            elif transition and a.shape[0] == length:
                values.append(a[1:])
            elif a.shape[0] != size:
                raise ValueError("model time axes must match the observation length")
            else:
                values.append(a)
        return tuple(values)

    def _arrays(self, length):
        xp = array_namespace(self.transitions)
        f, q, h, r = self._unbroadcast(length)
        return tuple(
            xp.broadcast_to(a, (size, *a.shape)) if a.ndim == 2 else a
            for a, size in ((f, length - 1), (q, length - 1), (h, length), (r, length))
        )

    def _cross(self, length):
        s = self.cross_covariance
        if s is None:
            return None
        if s.ndim == 2:
            return array_namespace(s).broadcast_to(s, (length - 1, *s.shape))
        if s.shape[0] == length:
            return s[1:]
        if s.shape[0] != length - 1:
            raise ValueError("cross_covariance time axis must match the transitions")
        return s

    def _prepare(self, y, mask, *, sampling=False, allow_empty=False):
        xp = array_namespace(self.transitions)
        y = _field_array(xp, y, self.transitions)
        if y.ndim != 2 or y.shape[1] != self.observation_matrices.shape[-2]:
            raise ValueError("observations must have shape (T,m)")
        if not allow_empty and not y.shape[0]:
            raise ValueError("observations must have shape (T,m), with T positive")
        length = y.shape[0]
        f_raw, q_raw, h_raw, r_raw = self._unbroadcast(length)
        has_mask = mask is not None
        if not has_mask:
            mask = xp.ones_like(y, dtype=xp.bool)
        else:
            mask = native_backend_of(y).asarray(mask, like=y)
            if mask.dtype != xp.bool or mask.shape not in ((length,), y.shape):
                raise ValueError("mask must be boolean with shape (T,) or (T,m)")
            if mask.ndim == 1:
                mask = xp.broadcast_to(mask[:, None], y.shape)
        status = self._time_status
        for a, active in (
            (q_raw, length > 1),
            (r_raw, True),
            (self.initial_covariance, True),
        ):
            if active and a.shape[0]:
                status = xp.maximum(status, xp.max(pd_status(a)))
        finite = (
            (xp.all(xp.isfinite(f_raw)) if length > 1 else True)
            & xp.all(xp.isfinite(h_raw))
            & xp.all(xp.isfinite(self.initial_mean))
            & xp.all(xp.isfinite(xp.where(mask, y, 0) if has_mask else y))
        )
        status = xp.maximum(status, xp.where(finite, 0, int(Status.UNRESOLVED)))
        f, q, h, r = (
            xp.broadcast_to(a, (size, *a.shape)) if a.ndim == 2 else a
            for a, size in (
                (f_raw, max(0, length - 1)),
                (q_raw, max(0, length - 1)),
                (h_raw, length),
                (r_raw, length),
            )
        )
        regression = offset = None
        s = self._cross(length) if length else None
        full_r = r
        if has_mask:
            y, h, r = _masked_observation(y, h, r, mask)
        if s is not None and length > 1:
            regression, q, status = _condition_noise(
                q,
                full_r[:-1],
                s,
                status,
                mask=mask[:-1] if has_mask else None,
                masked_r=r[:-1],
                limits=self.limits,
                rules=self.rules,
                verify_residuals=self.verify_residuals,
            )
            if not sampling:
                # x[t+1] | x[t], y[t] has an affine mean and independent noise.
                f = f - regression @ h[:-1]
                offset = xp.where(status == 0, _mv(regression, y[:-1]), 0)
        # Invalid models retain their status; safe operands prevent eager LAPACK
        # exceptions. These placeholders can never escape as a successful value.
        good = status == 0
        f, h, y = (xp.where(good, a, xp.zeros_like(a)) for a in (f, h, y))
        q, r, p = (xp.where(good, a, _eye(a)) for a in (q, r, self.initial_covariance))
        mean = xp.where(good, self.initial_mean, xp.zeros_like(self.initial_mean))
        return Observations(f, q, h, r, mean, p, y, mask, status, offset, regression)

    def _checked_derivatives(self, result, y=None, *, differentiable=None):
        # Keep sources from before _prepare masked missing coordinates and
        # substituted finite placeholders for invalid models.
        sources = tuple(a for a in array_leaves((self, y)) if array_dtype(a).kind in "fc")
        valid = result.ok
        if differentiable is not None:
            valid = valid & differentiable
        value = map_leaves(result.value, lambda _, x: guard_derivatives(x, valid, sources))
        return replace(result, value=value, _masked=True)

    @domain_function
    def smooth(
        self, y: Array, *, mask: Array | None = None, parallel: bool = False
    ) -> Result[SmoothingState]:
        """Exact smoothed moments and log p(y).

        Correlated models use a backward information scan. Otherwise,
        the states' joint precision given y is block tridiagonal, so one planned
        factorization of it gives every marginal, the lag-one covariances and the
        log likelihood. Forward and reverse derivatives use work and storage
        linear in T, through block inverse identities rather than a differentiated
        factorization.

        Args:
            parallel: Use parallel filtering for the forward pass.
            y: Observations of shape ``(T, m)``.
            mask: A boolean array of shape ``(T,)`` or ``(T, m)``, True where
                observed. Missing coordinates are marginalized.

        Returns:
            A `SmoothingState`. Use `smooth.results(...)` for status and diagnostics.
        """
        result = smooth_observations(
            self._prepare(y, mask),
            parallel=parallel,
            limits=self.limits,
            rules=self.rules,
            verify_residuals=self.verify_residuals,
        )
        return self._checked_derivatives(result, y)

    @domain_function
    def log_likelihood(
        self, y: Array, *, mask: Array | None = None, parallel: bool = False
    ) -> Result[Any]:
        """The exact marginal log density log p(y), with linear-time derivatives.

        Args:
            parallel: Use parallel filtering for the forward pass.
            y: Observations of shape ``(T, m)``.
            mask: A boolean array of shape ``(T,)`` or ``(T, m)``, True where
                observed. Missing coordinates are marginalized.

        Returns:
            The scalar log density. Use `log_likelihood.results(...)` for diagnostics.
        """
        result = self.filter.results(y, mask=mask, parallel=parallel)
        return Result(result.value.log_likelihood, result.status, result.diagnostics, _masked=True)

    def online(self, *, length: int | None = None) -> OnlineFilter:
        """Start a checked streaming filter at the initial Gaussian prior.

        The first `step(y)` observes this prior. Later steps predict before
        observing, just as in `filter`.

        Args:
            length: Number of observations T. Required when only transitions,
                process noise or cross covariance have time axes. Each such
                array uses all T-1 rows or skips row zero of T rows.
                Time-varying observation matrices or noise supply T directly.
                Invariant models need no length.
        """
        if length is None:
            if (
                self._length is not None
                and self.observation_matrices.ndim == self.observation_noise.ndim == 2
            ):
                raise ValueError("pass length=T when only transition-side arrays vary with time")
            length = self._length
        else:
            length = index(length)
            if length < 1:
                raise ValueError("length must be positive")
            self._unbroadcast(length)
            if self.cross_covariance is not None and self.cross_covariance.ndim == 3:
                self._cross(length)
        return OnlineFilter._start(self, length)

    @domain_function
    def filter(
        self,
        y: Array,
        *,
        mask: Array | None = None,
        parallel: bool = False,
        return_predictions: bool = False,
    ) -> Result[FilteringState]:
        """Kalman filter moments, by Joseph-form updates or an associative scan.

        The log likelihood is computed from the causal innovations. An empty
        observation sequence gives empty moments and zero log likelihood.

        `Status.OK` does not certify the accuracy of the covariances. Both
        filters propagate P itself, and an update cancels most of it when a
        precise sensor observes a mixture of uncertain states. As a rough guide
        for small Q, the moments and the likelihood may be wrong without a
        failure once R falls below 100 eps H P Hᴴ. With ``parallel=True`` this
        can begin near 10⁶ eps H P Hᴴ on long sequences. An innovation
        covariance that rounding leaves indefinite reports `Status.UNRESOLVED`.

        Args:
            y: Observations of shape ``(T, m)``.
            mask: A boolean array of shape ``(T,)`` or ``(T, m)``, True where
                observed. Missing coordinates are marginalized.
            return_predictions: Include state moments before each observation.
            parallel: Use the five-element associative operator of Särkkä and
                García-Fernández, with O(T) work and O(log T) scan depth,
                including on JAX under ``jit`` and ``vmap``. The default is a
                sequential scan.

        Returns:
            A `FilteringState`. Use `filter.results(...)` for status and diagnostics.
        """
        result = filter_observations(
            self._prepare(y, mask, allow_empty=True),
            parallel=parallel,
            return_predictions=return_predictions,
            limits=self.limits,
            rules=self.rules,
            verify_residuals=self.verify_residuals,
        )
        return self._checked_derivatives(result, y)

    @domain_function
    def bridge(
        self,
        start: Array,
        end: Array,
        *,
        length: int | None = None,
        start_noise: Array | None = None,
        end_noise: Array | None = None,
        key: int | Array | None = None,
        num_samples: int | None = None,
    ) -> Result[BridgeState]:
        """Condition the latent trajectory on independent start and end measurements.

        The starting prior is the model's initial Gaussian, and the measurements
        observe the first and last states directly.

        Args:
            start: The measurement of the first state, of shape ``(d,)``.
            end: The measurement of the last state, of shape ``(d,)``.
            length: The number of states, at least two, for invariant dynamics.
                Defaults to the grid given at construction.
            start_noise: The positive definite noise covariance of `start`. Omit it
                to fix the first state exactly.
            end_noise: The positive definite noise covariance of `end`. Omit it to
                fix the last state exactly.
            key: A random key, to also draw trajectories.
            num_samples: The number of draws when `key` is given. Omit for one unbatched draw.

        Returns:
            A `BridgeState`. Draws have shape ``(length, d)`` by default or
            ``(num_samples, length, d)``.
        """
        length = self._length if length is None else index(length)
        if length is None or length < 2:
            raise ValueError("bridge requires a time grid with at least two states")
        if num_samples is not None and (
            isinstance(num_samples, bool) or index(num_samples) < 0 or key is None
        ):
            raise ValueError("num_samples requires a key and must be a nonnegative integer")
        f, q, h, _ = self._arrays(length)
        status = self._time_status
        if self.cross_covariance is not None:
            # The endpoints depend only on marginal Q, but still require a valid model.
            status = self._prepare(array_namespace(h).zeros_like(h[..., 0]), None).status
        result = condition_endpoints(
            f,
            q,
            self.initial_mean,
            self.initial_covariance,
            start,
            end,
            start_noise=start_noise,
            end_noise=end_noise,
            key=key,
            num_samples=num_samples,
            time_status=status,
            limits=self.limits,
            rules=self.rules,
            verify_residuals=self.verify_residuals,
        )
        return self._checked_derivatives(result, (start, end, start_noise, end_noise))

    @domain_function
    def sample(
        self, key: int | Array, *, num_samples: int | None = None
    ) -> Result[tuple[Any, Any]]:
        """Draw states and observations from the model.

        At singular conditional process noise, the draw is defined but the
        unrestricted covariance derivative is not. Sample derivatives are NaN
        on that boundary.

        Args:
            key: A random key.
            num_samples: The number of independent trajectories. With the default, one.

        Returns:
            The pair ``(states, observations)``, of shapes
            ``(T, d)`` and ``(T, m)``, or ``(num_samples, T, d)`` and ``(num_samples, T, m)``.
        """
        if num_samples is not None and (isinstance(num_samples, bool) or index(num_samples) < 0):
            raise ValueError("num_samples must be a nonnegative integer")
        xp = array_namespace(self.transitions)
        length = self._length or 1
        y = xp.zeros(
            (length, self.observation_matrices.shape[-2]),
            dtype=self.transitions.dtype,
            device=native_backend_of(self.transitions).device_of(self.transitions),
        )
        f, q, h, r, mean, p, _, _, status, _, regression = self._prepare(y, None, sampling=True)
        key = k.fold_in(sample_key(key, f), tag=streams.STATE_SPACE)
        keys = k.split_key(key, count=2)
        # A block diagonal of independent innovations keeps every root local.
        # Use the same differentiable Cholesky sampler as independent noise
        # for every PD block. Only a singular block needs a separate PSD root.
        blocks = q
        differentiable = None
        if regression is not None:
            values, vectors = xp.linalg.eigh(_stop(q))
            regular = xp.all(values > 0, axis=-1)
            differentiable = xp.all(regular)
            blocks = xp.where(regular[:, None, None], q, _eye(q))
        innovations = block_diag(*(dense(a, positive_definite) for a in (p, *tuple(blocks))))
        noise = block_diag(*(dense(a, positive_definite) for a in tuple(r)))
        draws = execute_results(
            (
                sample(innovations, key=keys[0], num_samples=num_samples),
                sample(noise, key=keys[1], num_samples=num_samples),
            ),
            limits=self.limits,
            rules=self.rules,
            verify_residuals=self.verify_residuals,
        )
        state_noise, observation_noise = draws
        columns = 1 if num_samples is None else num_samples
        z = state_noise.value.reshape(length, mean.shape[0], columns)
        v = observation_noise.value.reshape(length, h.shape[-2], columns)
        first = mean[:, None] + z[0]
        if length > 1:

            def step(previous, row):
                a, increment = row
                value = a @ previous + increment
                return value, value

            increments = z[1:]
            if regression is not None:
                root = (vectors * xp.sqrt(values)[:, None, :]) @ _adjoint(vectors)
                increments = xp.where(regular[:, None, None], increments, root @ increments)
                increments = increments + regression @ v[:-1]
            _, rest = time_scan(step, first, (f, increments))
            states = xp.concat((first[None], rest), axis=0)
        else:
            states = first[None]
        observations = h @ states + v
        values = tuple(
            a[..., 0] if num_samples is None else xp.moveaxis(a, -1, 0)
            for a in (states, observations)
        )
        for draw in draws:
            status = xp.maximum(status, xp.max(draw.status))
        return self._checked_derivatives(_result(values, status), differentiable=differentiable)


register_kinds(LinearGaussianStateSpace)
