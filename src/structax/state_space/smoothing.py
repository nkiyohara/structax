"""Gaussian smoothing in block precision form."""

from dataclasses import dataclass
from math import log, pi
from typing import Any

from array_api_compat import array_namespace

from .._domain import adjoint as _adjoint
from ..backends import array_dtype, register_kinds
from ..families.lti_state_space.algorithms import time_scan
from ..fields import PyTreeNode
from ..result import Diagnostics
from ._numerics import Observations, _eye, _mv, _pd, _result, observed_count, variance_status
from .filtering import filter_observations
from .posterior import _posterior


@dataclass(frozen=True)
class SmoothingState(PyTreeNode):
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


register_kinds(SmoothingState)


def smooth_observations(data: Observations, *, parallel=False, limits, rules, verify_residuals):
    if parallel or data.offset is not None:
        return _information_smoother(data, limits, rules, verify_residuals, parallel)
    f, q, h, r, mean, p, y, mask, status, _, _ = data
    xp = array_namespace(f)
    n, d = y.shape[0], mean.shape[0]
    pinv, lp, sp = _pd(p, _eye(p), limits, rules, verify_residuals=verify_residuals)
    rinv_hy, lr, sr = _pd(
        r,
        xp.concat((h, y[..., None]), axis=-1),
        limits,
        rules,
        verify_residuals=verify_residuals,
    )
    diagonal = _adjoint(h) @ rinv_hy[..., :d]
    linear = _mv(_adjoint(h), rinv_hy[..., d])
    first = pinv[None]
    diagonal = diagonal + xp.concat((first, xp.zeros_like(diagonal[1:])), axis=0)
    linear = linear + xp.concat((_mv(pinv, mean)[None], xp.zeros_like(linear[1:])), axis=0)
    constant = xp.real(xp.sum(mean.conj() * _mv(pinv, mean)) + xp.sum(y.conj() * rinv_hy[..., d]))
    normalization = lp + xp.sum(lr)
    status = xp.maximum(status, xp.maximum(sp, sr))
    if n > 1:
        qinv, lq, sq = _pd(
            q,
            xp.broadcast_to(_eye(q), q.shape),
            limits,
            rules,
            verify_residuals=verify_residuals,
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
        diagonal, lower, linear, limits, rules, verify_residuals=verify_residuals
    )
    complex = array_dtype(f).kind == "c"
    scale, logbase = (1, log(pi)) if complex else (0.5, log(2 * pi))
    likelihood = -scale * (
        constant
        - xp.real(xp.sum(linear.conj() * mu))
        + normalization
        + ld
        + observed_count(mask, normalization) * logbase
    )
    return _result(
        SmoothingState(mu, cov, cross, likelihood),
        xp.maximum(status, ps),
        diagnostics=Diagnostics(backward_error=error),
    )


def _information_smoother(data, limits, rules, verify_residuals, parallel):
    """Backward innovations recursion, valid even for singular conditional noise."""
    filtered = filter_observations(
        data,
        parallel=parallel,
        return_predictions=True,
        limits=limits,
        rules=rules,
        verify_residuals=verify_residuals,
    )
    state = filtered.value
    f, h = data.transitions, data.matrices
    xp = array_namespace(f)
    p = state.predicted_covariances
    innovation = h @ p @ _adjoint(h) + data.noise
    innovation = (innovation + _adjoint(innovation)) / 2
    residual = data.values - _mv(h, state.predicted_means)
    # The score and negative Hessian of the innovation log density, in
    # predicted state coordinates. No inverse of a state covariance is needed.
    solved, _, code = _pd(
        xp.where(filtered.ok, innovation, _eye(innovation)),
        xp.concat((h, residual[..., None]), axis=-1),
        limits,
        rules,
        verify_residuals,
    )
    local = _adjoint(h) @ solved
    score, info = local[..., -1], local[..., :-1]
    transfer = f @ (_eye(p) - p[:-1] @ info[:-1])

    def backward(carry, row):
        g, n = carry
        a, b, c = row
        return (b + _mv(_adjoint(a), g), c + _adjoint(a) @ n @ a), carry

    _, (g, n) = time_scan(
        backward, (score[-1], info[-1]), (transfer, score[:-1], info[:-1]), reverse=True
    )
    # Messages at t+1 update the time-t filtered law through Cov(x_t,x_{t+1}|y_<=t).
    link = state.covariances[:-1] @ _adjoint(f)
    means = state.means[:-1] + _mv(link, g)
    cov = state.covariances[:-1] - link @ n @ _adjoint(link)
    cross = link @ (_eye(p) - n @ p[1:])
    return _result(
        SmoothingState(
            xp.concat((means, state.means[-1:]), axis=0),
            xp.concat((cov, state.covariances[-1:]), axis=0),
            cross,
            state.log_likelihood,
        ),
        variance_status(xp.maximum(filtered.status, code), cov),
    )
