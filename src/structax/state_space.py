"""Linear Gaussian trajectories, built above the structured linear algebra API.

A transition at index t maps x[t] to x[t+1]. Observation matrices map x[t]
to y[t]. A boolean mask uses True for observed coordinates. Missing coordinates
are marginalized, including when the observation noise has correlations.
"""

from dataclasses import dataclass
from functools import cache
from math import log, pi
from operator import index
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from array_api_compat import array_namespace, is_torch_array

from . import kernels as k
from .answers import Diagnostics, Result, Status
from .api import batch, compute
from .api.registry import default_rules
from .backends import backend_of, canonical_dtype, register_kinds
from .distributions import Gaussian
from .errors import Unsupported
from .fields import Structured, static
from .kernels.scans import semiseparable_scan
from .limits import Limits
from .operators import Operator, dense
from .properties import positive_definite
from .queries import logdet, matrix, sample, solve
from .rules import shapes
from .rules.core import reduction
from .structures.block_banded import (
    BlockBanded,
    BlockBidiagonal,
    InverseBlocks,
    block_tridiagonal,
    inverse_blocks,
)
from .structures.lti_ssm import van_loan_step

__all__ = ["LinearGaussianSSM", "SmoothingState", "FilteringState"]


@dataclass(frozen=True)
class SmoothingState(Structured):
    """Posterior moments; cross_covariances[t] is Cov(x[t], x[t+1] | y)."""

    mean: Any
    covariances: Any
    cross_covariances: Any
    log_likelihood: Any


@dataclass(frozen=True)
class FilteringState(Structured):
    """Causal posterior moments and the marginal log density of all observations."""

    mean: Any
    covariances: Any
    log_likelihood: Any


def _adjoint(a):
    return a.conj().swapaxes(-1, -2)


def _mv(a, b):
    return (a @ b[..., None])[..., 0]


def _stop(a):
    if is_torch_array(a):
        return a.detach()
    return jax.lax.stop_gradient(a) if backend_of(a).name == "jax" else a


def _asarray(xp, a, like, dtype=None):
    # JAX places traced inputs itself; attaching a concrete device to a batched
    # tracer conflicts with its sharding. Torch needs the reference device.
    options = {"device": like.device} if is_torch_array(like) else {}
    return xp.asarray(a, dtype=dtype, **options)


def _eye(a):
    xp = array_namespace(a)
    return xp.eye(a.shape[-1], dtype=a.dtype, device=getattr(a, "device", None))


def _scan(step, initial, arrays, *, reverse=False):
    """One linear-work recurrence, with a compiled loop on JAX."""
    if backend_of(initial).name == "jax":
        return jax.lax.scan(step, initial, arrays, reverse=reverse)
    xp = array_namespace(jax.tree.leaves(initial)[0])
    n = arrays[0].shape[0]
    carry, rows = initial, []
    for i in reversed(range(n)) if reverse else range(n):
        carry, row = step(carry, tuple(a[i] for a in arrays))
        rows.append(row)
    if reverse:
        rows.reverse()
    return carry, jax.tree.map(lambda *xs: xp.stack(xs), *rows)


def _matrix_status(a):
    """Check the stated PD covariance, without projecting or regularizing it."""
    xp = array_namespace(a)
    a = _stop(a)
    finite = xp.all(xp.isfinite(a), axis=(-2, -1))
    norm = xp.max(xp.abs(a), axis=(-2, -1))
    tol = 32 * a.shape[-1] * np.finfo(canonical_dtype(a)).eps * norm
    hermitian = xp.max(xp.abs(a - _adjoint(a)), axis=(-2, -1)) <= tol
    safe = xp.where(finite[..., None, None], a, _eye(a))
    least = xp.min(xp.linalg.eigvalsh(safe), axis=-1)
    status = xp.where(hermitian & (least > 0), 0, int(Status.VIOLATED))
    status = xp.where(hermitian & (least > 0) & (least <= tol), int(Status.UNRESOLVED), status)
    return xp.where(finite, status, int(Status.UNRESOLVED))


def _result(value, status, *, diagnostics=None):
    leaves = jax.tree.leaves(value)
    xp = array_namespace(leaves[0])
    finite = xp.all(xp.stack(tuple(xp.all(xp.isfinite(x)) for x in leaves)))
    status = xp.where((status == 0) & ~finite, int(Status.UNRESOLVED), status)
    value = jax.tree.map(lambda x: xp.where(status == 0, x, float("nan")), value)
    return Result(value, status, Diagnostics() if diagnostics is None else diagnostics)


def _pd(a, rhs, limits, rules):
    """One checked Cholesky plan for a solve and log determinant, optionally batched."""

    def queries(a, rhs):
        op = dense(a, positive_definite)
        return solve(op, rhs), logdet(op)

    query = batch(queries, a, rhs) if a.ndim == 3 else queries(a, rhs)
    solved, determinant = compute(query, limits=limits, rules=rules)
    xp = array_namespace(a)
    status = xp.maximum(xp.max(solved.status), xp.max(determinant.status))
    return solved.value, determinant.value, status


@reduction(
    InverseBlocks,
    when=positive_definite,
    forms=lambda a: (shapes.Request(a, shapes.root),),
    proof="Structax.BlockBanded.selected_inverse",
    reference="A. M. Erisman and W. F. Tinney, Commun. ACM 18 (1975)",
)
def _inverse_blocks_from_root(a: BlockBanded, forms: Any, offset: int):
    """Recover selected covariances from the shared bidiagonal Cholesky root."""
    (root,) = shapes.root.parts(forms[0])
    if not isinstance(root, BlockBidiagonal) or root.structured or offset not in (0, 1):
        raise Unsupported("selected covariance recurrence requires a bidiagonal array root")
    pivots, below = root.diagonal, root.off_diagonal
    width = pivots.shape[-1]
    unit = k.eye(n=width, dtype=pivots.dtype)

    def step(next_cov, pivot, off):
        inverse = k.solve_triangular(pivot, unit, lower=True)
        gain = -k.conj(k.transpose(k.matmul(off, inverse)))
        cross = k.matmul(gain, next_cov)
        covariance = k.matmul(k.conj(k.transpose(inverse)), inverse) + k.matmul(
            cross, k.conj(k.transpose(gain))
        )
        return covariance, covariance, cross

    zero = k.zeros((width, width), dtype=pivots.dtype, like=pivots)
    _, covariance, cross = semiseparable_scan(
        step, zero, k.flip(pivots), k.flip(k.pad(below, after=1))
    )
    return k.flip(covariance) if offset == 0 else k.flip(cross)[:-1]


@cache
def _smoothing_rules(rules):
    # This exact reduction is scoped to this domain's plans. The global registry
    # remains unchanged. Sharing the root avoids a second, less stable cyclic
    # elimination of the precision for selected covariance blocks.
    return rules.without("selected_inverse_blocks").extend(_inverse_blocks_from_root)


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
    _, tail = _scan(forward, first, (conditional[1:], conditional[:-1], lower, dd[1:], dl))
    de = xp.concat((first[None], tail), axis=0)
    dg = -de[:-1] @ _adjoint(lower) - conditional[:-1] @ _adjoint(dl)

    def backward(next_change, row):
        e, g, dgi, c = row
        value = e + dgi @ c @ _adjoint(g) + g @ next_change @ _adjoint(g) + g @ c @ _adjoint(dgi)
        return value, value

    _, head = _scan(backward, de[-1], (de[:-1], gain, dg, cov[1:]), reverse=True)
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
    _, tail = _scan(eliminate, first, (conditional[1:], lower, rhs[1:]))
    load = xp.concat((first[None], tail), axis=0)

    def substitute(next_value, row):
        b, g = row
        value = b + _mv(g, next_value)
        return value, value

    _, head = _scan(substitute, load[-1], (load[:-1], gain), reverse=True)
    dm = xp.concat((head, load[-1:]), axis=0)
    dlog = xp.real(xp.sum(cov * dd.swapaxes(-1, -2)) + 2 * xp.sum(cross * dl.swapaxes(-1, -2)))
    return dm, dc, dx, dlog


def _posterior(diagonal, lower, linear, limits, rules):
    backend = backend_of(diagonal)
    xp = array_namespace(diagonal)
    rules = _smoothing_rules(rules)

    def value(diagonal, lower, linear):
        precision = block_tridiagonal(diagonal, lower, positive_definite)
        gaussian = Gaussian.from_precision(
            precision, linear=linear.reshape(-1), limits=limits, rules=rules
        )
        queries = (
            solve(gaussian.operator, linear.reshape(-1)),
            inverse_blocks(precision),
            logdet(precision),
        )
        if diagonal.shape[0] > 1:
            queries += (inverse_blocks(precision, 1),)
        parts = compute(queries, limits=limits, rules=rules)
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
        return jax.lax.associative_scan(combine, elements)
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
class LinearGaussianSSM(Structured):
    """A discrete or continuous-discrete linear Gaussian state-space model.

    Matrices may be invariant or have leading time axes. Transition/noise arrays
    have T-1 entries; T entries are also accepted, with entry zero unused.
    Observation matrices/noise have T entries. Initial mean/covariance default
    to zero/identity. Covariances must be positive definite; no jitter is added.
    Complex parameters describe proper complex Gaussian variables.

    ``sample`` infers T from time-varying parameters (or ``times``). An entirely
    invariant model has a one-point sampling horizon; inference takes T from y.
    ``count`` requests independent trajectories, with a leading sample axis.
    Limits and rules apply to every constituent structured linear algebra plan.
    """

    transitions: Any
    process_noise: Any
    observations: Any
    obs_noise: Any
    init_mean: Any
    init_cov: Any
    limits: Limits = static(default=Limits())
    rules: Any = static(default=default_rules)
    _length: Any = static(default=None)
    _time_status: Any = 0

    def __init__(
        self,
        transitions,
        process_noise,
        observations,
        obs_noise,
        init_mean=None,
        init_cov=None,
        *,
        limits=None,
        rules=None,
    ):
        supplied_limits = limits
        limits = Limits() if limits is None else limits
        rules = default_rules if rules is None else rules
        values = []
        statuses = []
        for a in (transitions, process_noise, observations, obs_noise):
            if isinstance(a, Operator):
                # The domain constructor explicitly requests these small local
                # matrices. As with to_dense, an explicit caller limit prevails.
                local_limits = supplied_limits or Limits(form=1_000_000)
                answer = compute(matrix(a), limits=local_limits, rules=rules)
                a = answer.value
                statuses.append(answer.status)
            values.append(a)
        if isinstance(init_cov, Operator):
            answer = compute(
                matrix(init_cov), limits=supplied_limits or Limits(form=1_000_000), rules=rules
            )
            init_cov = answer.value
            statuses.append(answer.status)
        backend = backend_of(*values, init_mean, init_cov)
        if backend.name == "jax":
            values = list(map(jnp.asarray, values))
        xp = array_namespace(*values)
        if any(a.ndim not in (2, 3) or canonical_dtype(a).kind not in "fc" for a in values):
            raise TypeError(
                "model matrices must be floating or complex arrays with two or three axes"
            )
        dtype = xp.result_type(
            *(a.dtype for a in values), *(a.dtype for a in (init_mean, init_cov) if a is not None)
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
                "expected transitions/process_noise (d,d), observations (m,d), obs_noise (m,m)"
            )
        mean = (
            xp.zeros((d,), dtype=f.dtype, device=getattr(f, "device", None))
            if init_mean is None
            else _asarray(xp, init_mean, f, dtype)
        )
        cov = _eye(f) if init_cov is None else _asarray(xp, init_cov, f, dtype)
        if mean.shape != (d,) or cov.shape != (d, d):
            raise ValueError("init_mean and init_cov must have shapes (d,) and (d,d)")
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
            ("transitions", "process_noise", "observations", "obs_noise"), values, strict=True
        ):
            object.__setattr__(self, name, value)
        for name, value in {
            "init_mean": mean,
            "init_cov": cov,
            "limits": limits,
            "rules": rules,
            "_length": length,
            "_time_status": xp.max(xp.stack(statuses)) if statuses else _asarray(xp, 0, f),
        }.items():
            object.__setattr__(self, name, value)

    @classmethod
    def from_continuous(
        cls,
        drift,
        diffusion,
        times,
        observations,
        obs_noise,
        init_mean=None,
        init_cov=None,
        *,
        limits=None,
        rules=None,
    ):
        """Discretize a continuous SDE at strictly increasing, finite real times."""
        if backend_of(drift, diffusion, times).name == "jax":
            times = jnp.asarray(times)
        if times.ndim != 1 or not times.shape[0] or canonical_dtype(times).kind == "c":
            raise ValueError("times must be a nonempty one-dimensional real array")
        xp = array_namespace(times)
        intervals = times[1:] - times[:-1]
        f, q = van_loan_step(drift, diffusion, intervals)
        model = cls(f, q, observations, obs_noise, init_mean, init_cov, limits=limits, rules=rules)
        status = xp.where(xp.all(intervals > 0), 0, int(Status.VIOLATED))
        status = xp.where(xp.all(xp.isfinite(times)), status, int(Status.UNRESOLVED))
        object.__setattr__(model, "_time_status", status)
        return model

    def _arrays(self, length):
        xp = array_namespace(self.transitions)
        values = []
        for a, transition in (
            (self.transitions, True),
            (self.process_noise, True),
            (self.observations, False),
            (self.obs_noise, False),
        ):
            size = length - 1 if transition else length
            if a.ndim == 2:
                a = xp.broadcast_to(a, (size, *a.shape))
            elif transition and a.shape[0] == length:
                a = a[1:]
            elif a.shape[0] != size:
                raise ValueError("model time axes must match the observation length")
            values.append(a)
        return tuple(values)

    def _prepare(self, observations, mask):
        xp = array_namespace(self.transitions)
        y = _asarray(xp, observations, self.transitions, self.transitions.dtype)
        if y.ndim != 2 or y.shape[0] < 1 or y.shape[1] != self.observations.shape[-2]:
            raise ValueError("observations must have shape (T,m), with T positive")
        f, q, h, r = self._arrays(y.shape[0])
        if mask is None:
            mask = xp.ones_like(y, dtype=xp.bool)
        else:
            mask = _asarray(xp, mask, y)
            if mask.dtype != xp.bool or mask.shape not in ((y.shape[0],), y.shape):
                raise ValueError("mask must be boolean with shape (T,) or (T,m)")
            if mask.ndim == 1:
                mask = xp.broadcast_to(mask[:, None], y.shape)
        status = self._time_status
        for a in (q, r, self.init_cov):
            if a.shape[0]:
                status = xp.maximum(status, xp.max(_matrix_status(a)))
        finite = (
            xp.all(xp.isfinite(f))
            & xp.all(xp.isfinite(h))
            & xp.all(xp.isfinite(self.init_mean))
            & xp.all(xp.isfinite(xp.where(mask, y, 0)))
        )
        status = xp.maximum(status, xp.where(finite, 0, int(Status.UNRESOLVED)))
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
        q, r, p = (xp.where(good, a, _eye(a)) for a in (q, r, self.init_cov))
        mean = xp.where(good, self.init_mean, xp.zeros_like(self.init_mean))
        return f, q, h, r, mean, p, y, mask, status

    def smooth(self, observations, *, mask=None):
        """Return exact posterior moments and log p(y) in one joint precision plan.

        Both forward and reverse derivatives use linear work/storage in T. The
        public selected-inverse column derivatives are bypassed by the block
        inverse identities in this domain module.
        """
        f, q, h, r, mean, p, y, mask, status = self._prepare(observations, mask)
        xp = array_namespace(f)
        n, d = y.shape[0], mean.shape[0]
        pinv, lp, sp = _pd(p, _eye(p), self.limits, self.rules)
        rinv_hy, lr, sr = _pd(r, xp.concat((h, y[..., None]), axis=-1), self.limits, self.rules)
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
            qinv, lq, sq = _pd(q, xp.broadcast_to(_eye(q), q.shape), self.limits, self.rules)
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
        mu, cov, cross, ld, ps, error = _posterior(diagonal, lower, linear, self.limits, self.rules)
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

    def log_likelihood(self, observations, *, mask=None):
        """Return the exact marginal log density with linear-time derivatives."""
        result = self.filter(observations, mask=mask)
        return Result(result.value.log_likelihood, result.status, result.diagnostics)

    def filter(self, observations, *, mask=None, parallel=False):
        """Return causal Kalman moments using Joseph updates or an associative scan.

        ``parallel=True`` uses the five-element Särkkä–García-Fernández operator
        with O(T) work and O(log T) scan depth, including on JAX under jit/vmap.
        Log densities are computed from the resulting causal innovations.
        """
        f, q, h, r, mean, p, y, mask, status = self._prepare(observations, mask)
        xp = array_namespace(f)
        unit = _eye(p)
        complex = canonical_dtype(f).kind == "c"
        scale, logbase = (1, log(pi)) if complex else (0.5, log(2 * pi))

        def update(mean, p, h, r, y):
            innovation = h @ p @ _adjoint(h) + r
            residual = y - _mv(h, mean)
            rhs = xp.concat((h @ p, residual[..., None]), axis=-1)
            solved, determinant, code = _pd(innovation, rhs, self.limits, self.rules)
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
                innovation, xp.concat((hf, y[..., None]), axis=-1), self.limits, self.rules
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

            _, (filtered, covariances, terms, codes) = _scan(
                step, (mean, p), (transitions, noises, h, r, y)
            )
            status = xp.maximum(status, xp.max(codes))
        likelihood = -scale * (xp.sum(terms) + xp.sum(mask) * logbase)
        return _result(FilteringState(filtered, covariances, likelihood), status)

    def sample(self, key, *, count=None):
        """Draw (states, observations), shapes (T,d)/(T,m) or (count,T,d)/(count,T,m)."""
        if key is None:
            raise ValueError("sample requires an explicit random key")
        if count is not None and (isinstance(count, bool) or index(count) < 0):
            raise ValueError("count must be a nonnegative integer")
        xp = array_namespace(self.transitions)
        length = self._length or 1
        y = xp.zeros(
            (length, self.observations.shape[-2]),
            dtype=self.transitions.dtype,
            device=getattr(self.transitions, "device", None),
        )
        f, q, h, r, mean, p, _, _, status = self._prepare(y, None)
        backend = backend_of(f).name
        if backend == "jax":
            key = jax.random.key(key) if isinstance(key, int) else key
        else:
            key = _asarray(xp, key, f, xp.int64)
        keys = k.split_key(key, count=2)
        # A block diagonal of independent innovations keeps every root local.
        from .operators import block_diag

        innovations = block_diag(*(dense(a, positive_definite) for a in (p, *tuple(q))))
        noise = block_diag(*(dense(a, positive_definite) for a in tuple(r)))
        draws = compute(
            (
                sample(innovations, key=keys[0], count=count),
                sample(noise, key=keys[1], count=count),
            ),
            limits=self.limits,
            rules=self.rules,
        )
        state_noise, obs_noise = draws
        columns = 1 if count is None else count
        z = state_noise.value.reshape(length, mean.shape[0], columns)
        v = obs_noise.value.reshape(length, h.shape[-2], columns)
        first = mean[:, None] + z[0]
        if length > 1:

            def step(previous, row):
                a, increment = row
                value = a @ previous + increment
                return value, value

            _, rest = _scan(step, first, (f, z[1:]))
            states = xp.concat((first[None], rest), axis=0)
        else:
            states = first[None]
        observations = h @ states + v
        values = tuple(
            a[..., 0] if count is None else xp.moveaxis(a, -1, 0) for a in (states, observations)
        )
        for draw in draws:
            status = xp.maximum(status, xp.max(draw.status))
        return _result(values, status)


register_kinds(SmoothingState, FilteringState, LinearGaussianSSM)
