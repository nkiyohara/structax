"""Kalman updates in Joseph form and the innovations likelihood."""

from dataclasses import dataclass
from math import log, pi
from typing import Any, NamedTuple

from array_api_compat import array_namespace

from .._domain import adjoint as _adjoint
from ..backends import canonical_dtype, register_kinds
from ..families.lti_state_space.algorithms import time_scan
from ..fields import PyTreeNode
from ._numerics import Observations, _eye, _mv, _pd, _result
from .parallel import parallel_filter


@dataclass(frozen=True)
class FilteringState(PyTreeNode):
    """Filtered moments of each state given the observations up to its time.

    Attributes:
        means: E[x[t] | y[0..t]], of shape ``(T, d)``.
        covariances: Cov(x[t] | y[0..t]), of shape ``(T, d, d)``.
        log_likelihood: The exact marginal log density log p(y) of all observations.
    """

    means: Any
    covariances: Any
    log_likelihood: Any


register_kinds(FilteringState)


class _Update(NamedTuple):
    mean: Any
    covariance: Any
    status: Any
    likelihood_term: Any = None
    projection: Any = None


def filter_observations(data: Observations, *, parallel, limits, rules, verify_residuals):
    f, q, h, r, mean, p, y, mask, status = data
    xp = array_namespace(f)
    unit = _eye(p)
    is_complex = canonical_dtype(f).kind == "c"
    scale, logbase = (1, log(pi)) if is_complex else (0.5, log(2 * pi))

    def update(mean, p, h, r, y, *, projected=None):
        hp = h @ p
        innovation = hp @ _adjoint(h) + r
        residual = y - _mv(h, mean)
        # Share one factor with either the local information message or
        # the likelihood evaluation. Only the latter needs a residual solve.
        extra = residual[..., None] if projected is None else projected
        rhs = xp.concat((hp, extra), axis=-1)
        solved, determinant, code = _pd(
            innovation, rhs, limits, rules, verify_residuals=verify_residuals, per_step=True
        )
        d = hp.shape[-1]
        gain = _adjoint(solved[..., :d])
        correction = unit - gain @ h
        mu = mean + _mv(gain, residual)
        cov = correction @ p @ _adjoint(correction) + gain @ r @ _adjoint(gain)
        if projected is not None:
            return _Update(mu, cov, code, projection=solved[..., d:])
        quadratic = xp.real(xp.sum(residual.conj() * solved[..., d], axis=-1))
        return _Update(mu, cov, code, likelihood_term=determinant + quadratic)

    if parallel:
        filtered, covariances, terms, status = parallel_filter(
            data, update, limits=limits, rules=rules, verify_residuals=verify_residuals
        )
    else:
        transitions = xp.concat((unit[None], f), axis=0)
        noises = xp.concat((xp.zeros_like(p[None]), q), axis=0)

        def step(carry, row):
            m, c = carry
            a, noise, hi, ri, yi = row
            posterior = update(_mv(a, m), a @ c @ _adjoint(a) + noise, hi, ri, yi)
            state = posterior.mean, posterior.covariance
            return state, (*state, posterior.likelihood_term, posterior.status)

        _, (filtered, covariances, terms, codes) = time_scan(
            step, (mean, p), (transitions, noises, h, r, y)
        )
        status = xp.maximum(status, xp.max(codes))
    likelihood = -scale * (xp.sum(terms) + xp.sum(mask) * logbase)
    return _result(FilteringState(filtered, covariances, likelihood), status)
