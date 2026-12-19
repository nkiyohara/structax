"""Kalman updates in Joseph form and the innovations likelihood."""

from dataclasses import dataclass
from math import log, pi
from typing import Any, NamedTuple

from array_api_compat import array_namespace

from .._domain import adjoint as _adjoint
from ..backends import array_dtype, register_kinds
from ..families.lti_state_space.algorithms import time_scan
from ..fields import PyTreeNode
from ._numerics import Observations, _eye, _mv, _pd, _result, observed_count, variance_status
from .parallel import parallel_filter


@dataclass(frozen=True)
class FilteringState(PyTreeNode):
    """Filtered moments of each state given the observations up to its time.

    Attributes:
        means: E[x[t] | y[0..t]], of shape ``(T, d)``.
        covariances: Cov(x[t] | y[0..t]), of shape ``(T, d, d)``.
        predicted_means: Optional E[x[t] | y[:t]], including the prior.
        predicted_covariances: Optional Cov(x[t] | y[:t]).
        log_likelihood: The exact marginal log density log p(y) of all observations.
    """

    means: Any
    covariances: Any
    log_likelihood: Any
    predicted_means: Any = None
    predicted_covariances: Any = None


register_kinds(FilteringState)


class _Update(NamedTuple):
    mean: Any
    covariance: Any
    status: Any
    likelihood_term: Any = None
    projection: Any = None


def filter_observations(
    data: Observations, *, parallel, return_predictions, limits, rules, verify_residuals
):
    f, q, h, r, mean, p, y, mask, status, offset, _ = data
    xp = array_namespace(f)
    unit = _eye(p)
    is_complex = array_dtype(f).kind == "c"
    scale, logbase = (1, log(pi)) if is_complex else (0.5, log(2 * pi))

    def update(mean, p, h, r, y, *, projected=None):
        hp = h @ p
        innovation = hp @ _adjoint(h) + r
        innovation = (innovation + _adjoint(innovation)) / 2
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

    predicted_mean = predicted_cov = None
    if parallel:
        filtered, covariances, terms, status, prior_mean, prior_cov = parallel_filter(
            data, update, limits=limits, rules=rules, verify_residuals=verify_residuals
        )
        if return_predictions:
            predicted_mean, predicted_cov = prior_mean, prior_cov
    else:
        transitions = xp.concat((unit[None], f), axis=0)
        noises = xp.concat((xp.zeros_like(p[None]), q), axis=0)

        rows: tuple[Any, ...] = (transitions, noises, h, r, y)
        if offset is not None:
            rows += (xp.concat((xp.zeros_like(mean[None]), offset), axis=0),)

        def step(carry, row):
            m, c = carry
            a, noise, hi, ri, yi = row[:5]
            prior = _mv(a, m)
            if offset is not None:
                prior = prior + row[5]
            variance = a @ c @ _adjoint(a) + noise
            posterior = update(prior, variance, hi, ri, yi)
            state = posterior.mean, posterior.covariance
            outputs = (*state, posterior.likelihood_term, posterior.status)
            return state, (*outputs, prior, variance) if return_predictions else outputs

        _, outputs = time_scan(step, (mean, p), rows)
        filtered, covariances, terms, codes = outputs[:4]
        if return_predictions:
            predicted_mean, predicted_cov = outputs[4:]
        status = xp.maximum(status, xp.max(codes))
    if offset is not None:
        status = variance_status(status, covariances)
        if return_predictions:
            status = variance_status(status, predicted_cov)
    total = xp.sum(terms)
    likelihood = -scale * (total + observed_count(mask, total) * logbase)
    return _result(
        FilteringState(filtered, covariances, likelihood, predicted_mean, predicted_cov), status
    )
