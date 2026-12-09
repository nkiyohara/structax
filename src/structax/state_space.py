"""Linear Gaussian trajectories, built above the structured linear algebra API.

`LinearGaussianStateSpace` describes a discrete or continuous-discrete linear Gaussian
state-space model. Its methods filter (`filter`, returning `FilteringState`),
smooth (`smooth`, returning `SmoothingState`), condition on two endpoints
(`bridge`, returning `BridgeState`), evaluate the exact marginal log likelihood,
and sample. Each is a planned structured computation with linear work in the
number of time steps.

A transition at index t maps x[t] to x[t+1]. Observation matrices map x[t]
to y[t]. A boolean mask uses True for observed coordinates. Missing coordinates
are marginalized, including when the observation noise has correlations.
"""

from dataclasses import dataclass
from math import log, pi
from operator import index
from typing import Any, Literal, Self

import numpy as np
from array_api_compat import array_namespace, is_torch_array

from . import kernels as k
from ._domain import adjoint as _adjoint
from ._domain import (
    domain_function,
    equation_operator,
    eye_like,
    pd_status,
    stability_status,
    validate_errors,
)
from ._domain import stop_gradient as _stop
from .api import batch
from .api import results as execute_results
from .api.registry import default_rules
from .backends import backend_of, canonical_dtype, register_kinds
from .fields import Structured, array_leaves, map_leaves, static
from .limits import Limits
from .operators import Operator, block_diag, dense, inv
from .properties import positive_definite
from .queries import dense_entries, logdet, sample, solve
from .result import Diagnostics, Result, Status
from .structures.block_bands import block_tridiagonal, inverse_blocks
from .structures.lti_state_space.algorithms import (
    bilinear_step,
    time_scan,
    zoh_step,
)
from .structures.lti_state_space.algorithms import (
    van_loan_step as checked_van_loan_step,
)
from .structures.lti_state_space.operators import lti_state_space
from .structures.semiseparable.operators import (
    block_causal_state_space,
    causal_state_space,
    compact_wy_transitions,
    diagonal_low_rank_transitions,
    householder_transitions,
    semiseparable,
    semiseparable_triangular,
    state_response,
)

van_loan_step = domain_function(checked_van_loan_step)

__all__ = [
    "LinearGaussianStateSpace",
    "FilteringState",
    "SmoothingState",
    "BridgeState",
    "lti_state_space",
    "causal_state_space",
    "block_causal_state_space",
    "semiseparable",
    "semiseparable_triangular",
    "diagonal_low_rank_transitions",
    "compact_wy_transitions",
    "householder_transitions",
    "state_response",
    "bilinear_step",
    "zoh_step",
    "van_loan_step",
]


@dataclass(frozen=True)
class SmoothingState(Structured):
    """Smoothed posterior moments of the states given all observations.

    Attributes:
        means: E[x[t] | y], of shape ``(T, d)``.
        covariances: Cov(x[t] | y), of shape ``(T, d, d)``.
        cross_covariances: Cov(x[t], x[t+1] | y), of shape ``(T − 1, d, d)``.
        log_likelihood: The exact marginal log density log p(y).
    """

    means: Any
    covariances: Any
    cross_covariances: Any
    log_likelihood: Any


@dataclass(frozen=True)
class BridgeState(Structured):
    """State moments conditioned on the two endpoint measurements, and optional draws.

    Attributes:
        means: The conditional means, of shape ``(T, d)``.
        covariances: The conditional covariances, of shape ``(T, d, d)``.
        cross_covariances: The lag-one covariances, of shape ``(T − 1, d, d)``.
        samples: Draws of shape ``(num_samples, T, d)`` when a key was given, else None.
    """

    means: Any
    covariances: Any
    cross_covariances: Any
    samples: Any


@dataclass(frozen=True)
class FilteringState(Structured):
    """Filtered moments of each state given the observations up to its time.

    Attributes:
        means: E[x[t] | y[0..t]], of shape ``(T, d)``.
        covariances: Cov(x[t] | y[0..t]), of shape ``(T, d, d)``.
        log_likelihood: The exact marginal log density log p(y) of all observations.
    """

    means: Any
    covariances: Any
    log_likelihood: Any


def _mv(a, b):
    return (a @ b[..., None])[..., 0]


def _asarray(xp, a, like, dtype=None):
    # JAX places traced inputs itself; attaching a concrete device to a batched
    # tracer conflicts with its sharding. Torch needs the reference device.
    options = {"device": like.device} if is_torch_array(like) else {}
    return xp.asarray(a, dtype=dtype, **options)


def _eye(a):
    return eye_like(a.shape[-1], a)


def _field_array(xp, value, like):
    value = _asarray(xp, value, like)
    if canonical_dtype(value).kind == "c" and canonical_dtype(like).kind != "c":
        raise TypeError("complex data requires a complex model")
    return xp.astype(value, like.dtype)


def _sample_key(key, like):
    if key is None:
        raise ValueError("sample requires an explicit random key")
    backend = backend_of(like).name
    if backend == "numpy" and isinstance(key, np.random.Generator):
        key = key.integers(0, 2**63 - 1)
    if backend == "jax":
        import jax.random as random

        key = random.key(key) if isinstance(key, (int, np.integer)) else key
        canonical_dtype(key, key=True)
        return key
    if backend == "torch":
        import torch

        if isinstance(key, torch.Generator):
            key = torch.randint(2**63 - 1, (), generator=key, device=key.device)
    xp = array_namespace(like)
    key = _asarray(xp, key, like)
    canonical_dtype(key, key=True)
    return key


def _discretize(drift, diffusion, intervals):
    step = van_loan_step.results(drift, diffusion, intervals)
    xp = array_namespace(drift)
    if isinstance(step, Result):
        codes = _asarray(xp, step.status, drift, xp.int32)
        if 0 not in codes.shape:
            return step.value, xp.max(codes)
        step = step.value
    return step, _asarray(xp, int(Status.OK), drift, xp.int32)


def _result(value, status, *, diagnostics=None):
    leaves = array_leaves(value)
    xp = array_namespace(leaves[0])
    finite = xp.all(xp.stack(tuple(xp.all(xp.isfinite(x)) for x in leaves)))
    status = xp.astype(status, xp.int32)
    status = xp.where((status == 0) & ~finite, int(Status.UNRESOLVED), status)
    value = map_leaves(value, lambda _, x: xp.where(status == 0, x, float("nan")))
    return Result(value, status, Diagnostics() if diagnostics is None else diagnostics)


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


def _pd(a, rhs, limits, rules, verify_residuals):
    """One checked Cholesky plan for a solve and log determinant, optionally batched."""

    def queries(a, rhs):
        op = dense(a, positive_definite)
        return solve(op, rhs), logdet(op)

    query = batch(queries, a, rhs) if a.ndim == 3 else queries(a, rhs)
    solved, determinant = execute_results(
        query, limits=limits, rules=rules, verify_residuals=verify_residuals
    )
    xp = array_namespace(a)
    status = xp.maximum(xp.max(solved.status), xp.max(determinant.status))
    return solved.value, determinant.value, status


def _posterior_tangent(args, directions, result):
    """Differentiate block inverse identities in O(T d^3), never a factorization.

    E[t] is the inverse forward Schur complement and G[t] its conditional
    transfer. Recover them from selected covariance blocks. Differentiate
    E = S^-1 by dE = -E dS E, then the backward covariance recurrence.
    The transpose of these two recurrences also has linear work and storage.
    """
    diagonal, lower, linear = args
    dd, dl, db = directions
    mean, cov, cross = result[:3]
    xp = array_namespace(diagonal)
    n = diagonal.shape[0]
    if n == 1:
        dc = -cov @ dd @ cov
        dm = _mv(cov, db - _mv(dd, mean))
        return dm, dc, cross, xp.real(xp.sum(cov * dd.swapaxes(-1, -2)))
    gain = _adjoint(xp.linalg.solve(cov[1:], _adjoint(cross)))
    conditional = xp.concat((cov[:-1] - gain @ _adjoint(cross), cov[-1:]), axis=0)

    def forward(previous, row):
        e, ep, below, de, dli = row
        change = (
            de
            - dli @ ep @ _adjoint(below)
            - below @ previous @ _adjoint(below)
            - below @ ep @ _adjoint(dli)
        )
        value = -e @ change @ e
        return value, value

    first = -conditional[0] @ dd[0] @ conditional[0]
    _, tail = time_scan(forward, first, (conditional[1:], conditional[:-1], lower, dd[1:], dl))
    de = xp.concat((first[None], tail), axis=0)
    dg = -de[:-1] @ _adjoint(lower) - conditional[:-1] @ _adjoint(dl)

    def backward(next_change, row):
        e, g, dgi, c = row
        value = e + dgi @ c @ _adjoint(g) + g @ next_change @ _adjoint(g) + g @ c @ _adjoint(dgi)
        return value, value

    _, head = time_scan(backward, de[-1], (de[:-1], gain, dg, cov[1:]), reverse=True)
    dc = xp.concat((head, de[-1:]), axis=0)
    dx = dg @ cov[1:] + gain @ dc[1:]
    zero = xp.zeros_like(linear[:1])
    rhs = db - _mv(dd, mean)
    rhs = rhs - xp.concat((zero, _mv(dl, mean[:-1])), axis=0)
    rhs = rhs - xp.concat((_mv(_adjoint(dl), mean[1:]), zero), axis=0)

    def eliminate(previous, row):
        e, below, b = row
        value = _mv(e, b - _mv(below, previous))
        return value, value

    first = _mv(conditional[0], rhs[0])
    _, tail = time_scan(eliminate, first, (conditional[1:], lower, rhs[1:]))
    load = xp.concat((first[None], tail), axis=0)

    def substitute(next_value, row):
        b, g = row
        value = b + _mv(g, next_value)
        return value, value

    _, head = time_scan(substitute, load[-1], (load[:-1], gain), reverse=True)
    dm = xp.concat((head, load[-1:]), axis=0)
    dlog = xp.real(xp.sum(cov * dd.swapaxes(-1, -2)) + 2 * xp.sum(cross * dl.swapaxes(-1, -2)))
    return dm, dc, dx, dlog


def _posterior(diagonal, lower, linear, limits, rules, verify_residuals):
    backend = backend_of(diagonal)
    xp = array_namespace(diagonal)

    def value(diagonal, lower, linear):
        precision = block_tridiagonal(diagonal, lower, positive_definite)
        queries = (
            solve(precision, linear.reshape(-1)),
            inverse_blocks(precision),
            logdet(precision),
        )
        if diagonal.shape[0] > 1:
            queries += (inverse_blocks(precision, 1),)
        parts = execute_results(
            queries, limits=limits, rules=rules, verify_residuals=verify_residuals
        )
        mean, covariance, determinant = parts[:3]
        cross = parts[3].value if len(parts) > 3 else lower
        status = xp.max(xp.stack(tuple(xp.max(p.status) for p in parts)))
        return (
            mean.value.reshape(linear.shape),
            covariance.value,
            cross,
            determinant.value,
            status,
            xp.max(mean.diagnostics.backward_error),
        )

    def jvp(args, tangents, result):
        tangents = tuple(
            xp.zeros_like(a) if t is None else t for a, t in zip(args, tangents, strict=True)
        )
        return (*_posterior_tangent(args, tangents, result), None, xp.zeros_like(result[-1]))

    def vjp(args, result, cotangents):
        zeros = tuple(xp.zeros_like(a) for a in args)
        seeds = tuple(
            xp.zeros_like(a) if c is None else c
            for a, c in zip(result[:4], cotangents[:4], strict=True)
        )
        return backend.vjp(lambda ds: _posterior_tangent(args, ds, result), zeros, seeds)

    return backend.implicit(value, jvp=jvp, vjp=vjp)(diagonal, lower, linear)


def _associative_scan(combine, elements):
    """Work-efficient balanced prefix scan on all three array backends."""
    if backend_of(elements).name == "jax":
        from jax import lax

        return lax.associative_scan(combine, elements)
    xp = array_namespace(elements[0])
    n = elements[0].shape[0]
    if n < 2:
        return elements
    pairs = combine(tuple(a[: n - 1 : 2] for a in elements), tuple(a[1::2] for a in elements))
    odd = _associative_scan(combine, pairs)
    even_tail = combine(tuple(a[: (n - 1) // 2] for a in odd), tuple(a[2::2] for a in elements))
    out = []
    for original, odd_part, even_part in zip(elements, odd, even_tail, strict=True):
        even = xp.concat((original[:1], even_part), axis=0)
        interleaved = xp.stack((even[: n // 2], odd_part), axis=1).reshape(
            (-1, *original.shape[1:])
        )
        out.append(xp.concat((interleaved, even[-1:]), axis=0) if n % 2 else interleaved)
    return tuple(out)


def _combine(left, right):
    """Särkkä–García-Fernández's five-element Gaussian filtering operator.

    Temporal Parallelization of Bayesian Smoothers, IEEE TAC 66 (2021),
    https://doi.org/10.1109/TAC.2020.2976316, equations (15)–(16).
    """
    ai, bi, ci, ei, ji = left
    aj, bj, cj, ej, jj = right
    xp = array_namespace(ai)
    unit = _eye(ai)
    transfer = _adjoint(xp.linalg.solve(_adjoint(unit + ci @ jj), _adjoint(aj)))
    information = _adjoint(xp.linalg.solve(_adjoint(unit + jj @ ci), ai))
    return (
        transfer @ ai,
        _mv(transfer, bi + _mv(ci, ej)) + bj,
        transfer @ ci @ _adjoint(aj) + cj,
        _mv(information, ej - _mv(jj, bi)) + ei,
        information @ jj @ ai + ji,
    )


@dataclass(frozen=True, eq=False, init=False)
class LinearGaussianStateSpace(Structured):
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
        limits: Resource limits applied to every constituent plan.
        rules: The rules every constituent plan may use.
    """

    _result_tree_leaf = True

    transitions: Any
    process_noise: Any
    observation_matrices: Any
    observation_noise: Any
    initial_mean: Any
    initial_covariance: Any
    limits: Limits = static(default=Limits())
    errors: Literal["nan", "raise"] = static(default="nan")
    verify_residuals: bool = static(default=True)
    rules: Any = static(default=default_rules)
    _length: Any = static(default=None)
    _time_status: Any = 0

    def __init__(
        self,
        transitions,
        process_noise,
        observation_matrices,
        observation_noise,
        initial_mean=None,
        initial_covariance=None,
        *,
        limits=None,
        rules=None,
        errors="nan",
        verify_residuals=True,
    ):
        validate_errors(errors)
        limits = Limits() if limits is None else limits
        rules = default_rules if rules is None else rules
        values = []
        statuses = []
        for a in (transitions, process_noise, observation_matrices, observation_noise):
            if isinstance(a, Operator):
                # The domain constructor explicitly requests these small local
                # matrices. As with to_dense, an explicit caller limit prevails.
                answer = execute_results(
                    dense_entries(a), limits=limits, rules=rules, verify_residuals=verify_residuals
                )
                a = answer.value
                statuses.append(answer.status)
            values.append(a)
        if isinstance(initial_covariance, Operator):
            answer = execute_results(
                dense_entries(initial_covariance),
                limits=limits,
                rules=rules,
                verify_residuals=verify_residuals,
            )
            initial_covariance = answer.value
            statuses.append(answer.status)
        stationary = isinstance(initial_covariance, str)
        if stationary:
            if initial_covariance != "stationary":
                raise ValueError("the only named initial covariance is 'stationary'")
            initial_covariance = None
        backend = backend_of(*values, initial_mean, initial_covariance)
        if backend.name == "jax":
            import jax.numpy as jnp

            values = list(map(jnp.asarray, values))
        xp = array_namespace(*values)
        if any(a.ndim not in (2, 3) or canonical_dtype(a).kind not in "fc" for a in values):
            raise TypeError(
                "model matrices must be floating or complex arrays with two or three axes"
            )
        dtype = xp.result_type(
            *(a.dtype for a in values),
            *(a.dtype for a in (initial_mean, initial_covariance) if a is not None),
        )
        values = [xp.astype(a, dtype) for a in values]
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
            xp.zeros((d,), dtype=f.dtype, device=getattr(f, "device", None))
            if initial_mean is None
            else _asarray(xp, initial_mean, f, dtype)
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
                else _asarray(xp, initial_covariance, f, dtype)
            )
        if mean.shape != (d,) or cov.shape != (d, d):
            raise ValueError("initial_mean and initial_covariance must have shapes (d,) and (d,d)")
        lengths = [a.shape[0] for a in (h, r) if a.ndim == 3]
        length = (
            lengths[0] if lengths else next((a.shape[0] + 1 for a in (f, q) if a.ndim == 3), None)
        )
        if length is not None:
            if length < 1 or any(n != length for n in lengths):
                raise ValueError("inconsistent or empty observation time axes")
            for a in (f, q):
                if a.ndim == 3 and a.shape[0] not in (length - 1, length):
                    raise ValueError("transition time axes must have T-1 or T entries")
        for name, value in zip(
            ("transitions", "process_noise", "observation_matrices", "observation_noise"),
            values,
            strict=True,
        ):
            object.__setattr__(self, name, value)
        for name, value in {
            "initial_mean": mean,
            "initial_covariance": cov,
            "limits": limits,
            "rules": rules,
            "errors": errors,
            "verify_residuals": verify_residuals,
            "_length": length,
            "_time_status": _asarray(
                xp, xp.max(xp.stack(statuses)) if statuses else 0, f, xp.int32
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
        drift,
        diffusion,
        times,
        observation_matrices,
        observation_noise,
        initial_mean=None,
        initial_covariance=None,
        *,
        limits=None,
        rules=None,
        errors="nan",
        verify_residuals=True,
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
            initial_mean: m₀ at the first time. Defaults to zero.
            initial_covariance: P₀ at the first time. Defaults to the identity.
            limits: Resource limits applied to every constituent plan.
            rules: The rules every constituent plan may use.

        Returns:
            A `LinearGaussianStateSpace` on the T observation times.
        """
        validate_errors(errors)
        if backend_of(drift, diffusion, times).name == "jax":
            import jax.numpy as jnp

            drift, diffusion, times = map(jnp.asarray, (drift, diffusion, times))
        if times.ndim != 1 or not times.shape[0] or canonical_dtype(times).kind not in "iuf":
            raise ValueError("times must be a nonempty one-dimensional real array")
        xp = array_namespace(times)
        drift, diffusion = (_asarray(xp, v, times) for v in (drift, diffusion))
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
        )
        status = xp.maximum(status, step_status)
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
        )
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
            size = length - 1 if transition else length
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

    def _prepare(self, y, mask):
        xp = array_namespace(self.transitions)
        y = _field_array(xp, y, self.transitions)
        if y.ndim != 2 or y.shape[0] < 1 or y.shape[1] != self.observation_matrices.shape[-2]:
            raise ValueError("observations must have shape (T,m), with T positive")
        length = y.shape[0]
        f_raw, q_raw, h_raw, r_raw = self._unbroadcast(length)
        has_mask = mask is not None
        if not has_mask:
            mask = xp.ones_like(y, dtype=xp.bool)
        else:
            mask = _asarray(xp, mask, y)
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
                (f_raw, length - 1),
                (q_raw, length - 1),
                (h_raw, length),
                (r_raw, length),
            )
        )
        if has_mask:
            # Missing coordinates become independent unit-variance dummy variables.
            # Their determinant is one and their density dimension is excluded below.
            y = xp.where(mask, y, 0)
            h = xp.where(mask[..., None], h, 0)
            r = (
                xp.where(mask[..., :, None] & mask[..., None, :], r, 0)
                + _eye(r) * xp.astype(~mask, r.dtype)[..., None, :]
            )
        # Invalid models retain their status; safe operands prevent eager LAPACK
        # exceptions. These placeholders can never escape as a successful value.
        good = status == 0
        f, h, y = (xp.where(good, a, xp.zeros_like(a)) for a in (f, h, y))
        q, r, p = (xp.where(good, a, _eye(a)) for a in (q, r, self.initial_covariance))
        mean = xp.where(good, self.initial_mean, xp.zeros_like(self.initial_mean))
        return f, q, h, r, mean, p, y, mask, status

    @domain_function
    def smooth(self, y, *, mask=None) -> Result[SmoothingState]:
        """Exact smoothed moments and log p(y), from one joint precision plan.

        The states' joint precision given y is block tridiagonal, so one planned
        factorization of it gives every marginal, the lag-one covariances and the
        log likelihood. Forward and reverse derivatives use work and storage
        linear in T, through block inverse identities rather than a differentiated
        factorization.

        Args:
            y: Observations of shape ``(T, m)``.
            mask: A boolean array of shape ``(T,)`` or ``(T, m)``, True where
                observed. Missing coordinates are marginalized.

        Returns:
            A `SmoothingState`. Use `smooth.results(...)` for status and diagnostics.
        """
        f, q, h, r, mean, p, y, mask, status = self._prepare(y, mask)
        xp = array_namespace(f)
        n, d = y.shape[0], mean.shape[0]
        pinv, lp, sp = _pd(
            p, _eye(p), self.limits, self.rules, verify_residuals=self.verify_residuals
        )
        rinv_hy, lr, sr = _pd(
            r,
            xp.concat((h, y[..., None]), axis=-1),
            self.limits,
            self.rules,
            verify_residuals=self.verify_residuals,
        )
        diagonal = _adjoint(h) @ rinv_hy[..., :d]
        linear = _mv(_adjoint(h), rinv_hy[..., d])
        first = pinv[None]
        diagonal = diagonal + xp.concat((first, xp.zeros_like(diagonal[1:])), axis=0)
        linear = linear + xp.concat((_mv(pinv, mean)[None], xp.zeros_like(linear[1:])), axis=0)
        constant = xp.real(
            xp.sum(mean.conj() * _mv(pinv, mean)) + xp.sum(y.conj() * rinv_hy[..., d])
        )
        normalization = lp + xp.sum(lr)
        status = xp.maximum(status, xp.maximum(sp, sr))
        if n > 1:
            qinv, lq, sq = _pd(
                q,
                xp.broadcast_to(_eye(q), q.shape),
                self.limits,
                self.rules,
                verify_residuals=self.verify_residuals,
            )
            lower = -qinv @ f
            zero = xp.zeros_like(diagonal[:1])
            diagonal = (
                diagonal
                + xp.concat((_adjoint(f) @ qinv @ f, zero), axis=0)
                + xp.concat((zero, qinv), axis=0)
            )
            normalization = normalization + xp.sum(lq)
            status = xp.maximum(status, sq)
        else:
            lower = q
        mu, cov, cross, ld, ps, error = _posterior(
            diagonal, lower, linear, self.limits, self.rules, verify_residuals=self.verify_residuals
        )
        complex = canonical_dtype(f).kind == "c"
        scale, logbase = (1, log(pi)) if complex else (0.5, log(2 * pi))
        likelihood = -scale * (
            constant
            - xp.real(xp.sum(linear.conj() * mu))
            + normalization
            + ld
            + xp.sum(mask) * logbase
        )
        return _result(
            SmoothingState(mu, cov, cross, likelihood),
            xp.maximum(status, ps),
            diagnostics=Diagnostics(backward_error=error),
        )

    @domain_function
    def log_likelihood(self, y, *, mask=None) -> Result[Any]:
        """The exact marginal log density log p(y), with linear-time derivatives.

        Args:
            y: Observations of shape ``(T, m)``.
            mask: A boolean array of shape ``(T,)`` or ``(T, m)``, True where
                observed. Missing coordinates are marginalized.

        Returns:
            The scalar log density. Use `log_likelihood.results(...)` for diagnostics.
        """
        result = self.filter.results(y, mask=mask)
        return Result(result.value.log_likelihood, result.status, result.diagnostics)

    @domain_function
    def filter(self, y, *, mask=None, parallel=False) -> Result[FilteringState]:
        """Kalman filter moments, by Joseph-form updates or an associative scan.

        The log likelihood is computed from the causal innovations.

        Args:
            y: Observations of shape ``(T, m)``.
            mask: A boolean array of shape ``(T,)`` or ``(T, m)``, True where
                observed. Missing coordinates are marginalized.
            parallel: Use the five-element associative operator of Särkkä and
                García-Fernández, with O(T) work and O(log T) scan depth,
                including on JAX under ``jit`` and ``vmap``. The default is a
                sequential scan.

        Returns:
            A `FilteringState`. Use `filter.results(...)` for status and diagnostics.
        """
        f, q, h, r, mean, p, y, mask, status = self._prepare(y, mask)
        xp = array_namespace(f)
        unit = _eye(p)
        complex = canonical_dtype(f).kind == "c"
        scale, logbase = (1, log(pi)) if complex else (0.5, log(2 * pi))

        def update(mean, p, h, r, y):
            innovation = h @ p @ _adjoint(h) + r
            residual = y - _mv(h, mean)
            rhs = xp.concat((h @ p, residual[..., None]), axis=-1)
            solved, determinant, code = _pd(
                innovation, rhs, self.limits, self.rules, verify_residuals=self.verify_residuals
            )
            gain = _adjoint(solved[..., :-1])
            correction = unit - gain @ h
            mu = mean + _mv(gain, residual)
            cov = correction @ p @ _adjoint(correction) + gain @ r @ _adjoint(gain)
            quadratic = xp.real(xp.sum(residual.conj() * solved[..., -1], axis=-1))
            return mu, cov, determinant + quadratic, code

        if parallel:
            means = xp.concat((mean[None], xp.zeros_like(y[1:, :1]) * mean[None]), axis=0)
            priors = xp.concat((p[None], q), axis=0)
            mu, cov, _, code = update(means, priors, h, r, y)
            status = xp.maximum(status, code)
            transitions = xp.concat((xp.zeros_like(p[None]), f), axis=0)
            innovation = h @ priors @ _adjoint(h) + r
            # Local likelihood information about the preceding state.
            hf = h @ transitions
            solved, _, code = _pd(
                innovation,
                xp.concat((hf, y[..., None]), axis=-1),
                self.limits,
                self.rules,
                verify_residuals=self.verify_residuals,
            )
            eta = _mv(_adjoint(hf), solved[..., -1])
            information = _adjoint(hf) @ solved[..., :-1]
            gain_hf = priors @ _adjoint(h) @ solved[..., :-1]
            elements = (transitions - gain_hf, mu, cov, eta, information)
            _, filtered, covariances, _, _ = _associative_scan(_combine, elements)
            status = xp.maximum(status, code)
            predicted_mean = xp.concat((mean[None], _mv(f, filtered[:-1])), axis=0)
            predicted_cov = xp.concat((p[None], f @ covariances[:-1] @ _adjoint(f) + q), axis=0)
            _, _, terms, code = update(predicted_mean, predicted_cov, h, r, y)
            status = xp.maximum(status, code)
        else:
            transitions = xp.concat((unit[None], f), axis=0)
            noises = xp.concat((xp.zeros_like(p[None]), q), axis=0)

            def step(carry, row):
                m, c = carry
                a, noise, hi, ri, yi = row
                mu, cov, term, code = update(_mv(a, m), a @ c @ _adjoint(a) + noise, hi, ri, yi)
                return (mu, cov), (mu, cov, term, code)

            _, (filtered, covariances, terms, codes) = time_scan(
                step, (mean, p), (transitions, noises, h, r, y)
            )
            status = xp.maximum(status, xp.max(codes))
        likelihood = -scale * (xp.sum(terms) + xp.sum(mask) * logbase)
        return _result(FilteringState(filtered, covariances, likelihood), status)

    @domain_function
    def bridge(
        self, start, end, *, length=None, start_noise=None, end_noise=None, key=None, num_samples=1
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
            num_samples: The number of draws when `key` is given.

        Returns:
            A `BridgeState`. Draws have shape
            ``(num_samples, length, d)``.
        """
        length = self._length if length is None else index(length)
        if length is None or length < 2:
            raise ValueError("bridge requires a time grid with at least two states")
        if (
            isinstance(num_samples, bool)
            or index(num_samples) < 0
            or (key is None and num_samples != 1)
        ):
            raise ValueError("num_samples requires a key and must be a nonnegative integer")
        f, q, _, _ = self._arrays(length)
        xp = array_namespace(f)
        d = f.shape[-1]
        start, end = (_field_array(xp, x, f) for x in (start, end))
        if start.shape != (d,) or end.shape != (d,):
            raise ValueError("endpoints must be state vectors")
        status = xp.maximum(self._time_status, xp.max(pd_status(q)))
        status = xp.maximum(status, pd_status(self.initial_covariance))
        finite = (
            xp.all(xp.isfinite(f))
            & xp.all(xp.isfinite(self.initial_mean))
            & xp.all(xp.isfinite(start))
            & xp.all(xp.isfinite(end))
        )
        status = xp.maximum(status, xp.where(finite, 0, int(Status.UNRESOLVED)))
        q = xp.where(status == 0, q, _eye(q))
        f = xp.where(status == 0, f, 0)
        qinv, _, code = _pd(
            q,
            xp.broadcast_to(_eye(q), q.shape),
            self.limits,
            self.rules,
            verify_residuals=self.verify_residuals,
        )
        status = xp.maximum(status, code)
        lower = -qinv @ f
        zero = xp.zeros_like(q[:1])
        diagonal = xp.concat((zero, qinv)) + xp.concat((-_adjoint(f) @ lower, zero))
        first, stop = int(start_noise is None), length - int(end_noise is None)
        diagonal = diagonal[first:stop]
        linear = xp.zeros_like(diagonal[:, :, 0])
        lower_free = lower[first : stop - 1]

        if first < stop:

            def boundary(cov, x):
                cov = _field_array(xp, cov, f)
                if cov.shape != (d, d):
                    raise ValueError("boundary covariances must be square state matrices")
                code = pd_status(cov)
                prec, _, solve_status = _pd(
                    xp.where(code == 0, cov, _eye(cov)),
                    _eye(cov),
                    self.limits,
                    self.rules,
                    verify_residuals=self.verify_residuals,
                )
                return prec, prec @ x, xp.maximum(code, solve_status)

            if start_noise is None:
                load = -lower[0] @ start
            else:
                prior, prior_load, code = boundary(self.initial_covariance, self.initial_mean)
                prec, load, noise_code = boundary(start_noise, start)
                status = xp.maximum(status, xp.maximum(code, noise_code))
                diagonal = diagonal + xp.concat(((prior + prec)[None], xp.zeros_like(diagonal[1:])))
                load = load + prior_load
            linear = linear + xp.concat((load[None], xp.zeros_like(linear[1:])))
            if end_noise is None:
                load = -_adjoint(lower[-1]) @ end
            else:
                prec, load, code = boundary(end_noise, end)
                status = xp.maximum(status, code)
                diagonal = diagonal + xp.concat((xp.zeros_like(diagonal[:-1]), prec[None]))
            linear = linear + xp.concat((xp.zeros_like(linear[:-1]), load[None]))
            mean, cov, cross, _, code, _ = _posterior(
                diagonal,
                lower_free,
                linear,
                self.limits,
                self.rules,
                verify_residuals=self.verify_residuals,
            )
            status = xp.maximum(status, code)
        else:
            mean, cov, cross = linear, diagonal, lower_free

        draws = None
        if key is not None:
            key = _sample_key(key, f)
            columns = index(num_samples)
            if first < stop and columns:
                precision = block_tridiagonal(diagonal, lower_free, positive_definite)
                result = execute_results(
                    sample(inv(precision), key, num_samples=columns),
                    limits=self.limits,
                    rules=self.rules,
                    verify_residuals=self.verify_residuals,
                )
                draws = mean[..., None] + result.value.reshape(stop - first, d, columns)
                status = xp.maximum(status, xp.max(result.status))
            else:
                draws = xp.broadcast_to(mean[..., None], (stop - first, d, columns))

        # Reinsert deterministic variables. Covariances across their edges vanish.
        for head, fixed in ((True, start), (False, end)):
            if (head and first == 0) or (not head and stop == length):
                continue

            def attach(body, block):
                return xp.concat((block, body) if head else (body, block))

            if mean.shape[0]:
                cross = attach(cross, zero)
            mean, cov = attach(mean, fixed[None]), attach(cov, zero)
            if draws is not None:
                draws = attach(draws, xp.broadcast_to(fixed[None, :, None], (1, d, columns)))
        if draws is not None:
            draws = xp.moveaxis(draws, -1, 0)
        return _result(BridgeState(mean, cov, cross, draws), status)

    @domain_function
    def sample(self, key, *, num_samples=None) -> Result[tuple[Any, Any]]:
        """Draw states and observations from the model.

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
            device=getattr(self.transitions, "device", None),
        )
        f, q, h, r, mean, p, _, _, status = self._prepare(y, None)
        keys = k.split_key(_sample_key(key, f), count=2)
        # A block diagonal of independent innovations keeps every root local.
        innovations = block_diag(*(dense(a, positive_definite) for a in (p, *tuple(q))))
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

            _, rest = time_scan(step, first, (f, z[1:]))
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
        return _result(values, status)


register_kinds(SmoothingState, FilteringState, BridgeState, LinearGaussianStateSpace)
