"""Kalman updates in Joseph form and the innovations likelihood."""

from dataclasses import dataclass
from functools import partial
from math import log, pi
from typing import Any, NamedTuple

from array_api_compat import array_namespace

from .._domain import adjoint, stop_gradient
from ..backends import array_dtype, register_kinds
from ..families.lti_state_space.algorithms import time_scan
from ..fields import PyTreeNode
from ..result import Status
from ._numerics import (
    Observations,
    _eye,
    _innovation,
    _mv,
    _result,
    conditional_noise,
    congruence,
    contained,
    observed_count,
    unchecked,
    variance_status,
)
from .parallel import Causal, cancellation_status, parallel_filter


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
    likelihood_term: Any
    projection: Any
    gain: Any
    innovation: Any


def _update(mean, p, h, r, y, *, limits, rules, verify_residuals, projected=None):
    """One Joseph-form posterior, optionally with a local information message."""
    residual, gain, code, term, projection, innovation = _innovation(
        mean,
        p,
        h,
        r,
        y,
        limits=limits,
        rules=rules,
        verify_residuals=verify_residuals,
        projected=projected,
    )
    correction = _eye(p) - gain @ h
    mu = mean + _mv(gain, residual)
    # K R Kᴴ ≼ P bounds |K R| by √(P_ii R_jj), so only the first term can overflow.
    cov = congruence(correction, p) + gain @ r @ adjoint(gain)
    code, mu, cov = contained(code, mu, cov)
    return _Update(mu, cov, code, term, projection, gain, innovation)


def _predict(a, noise, mean, covariance, offset):
    prior = _mv(a, mean)
    if offset is not None:
        prior = prior + offset
    return prior, congruence(a, covariance) + noise


def _likelihood(total, mask, f):
    is_complex = array_dtype(f).kind == "c"
    scale, logbase = (1, log(pi)) if is_complex else (0.5, log(2 * pi))
    return -scale * (total + observed_count(mask, total) * logbase)


def _masked_observation(y, h, r, mask):
    # Independent unit-variance dummies contribute zero log determinant.
    xp = array_namespace(y)
    return (
        xp.where(mask, y, 0),
        xp.where(mask[..., None], h, 0),
        xp.where(mask[..., :, None] & mask[..., None, :], r, 0)
        + _eye(r) * xp.astype(~mask, r.dtype)[..., None, :],
    )


def _condition_noise(q, r, s, status, *, mask, masked_r, **options):
    """Check the full joint noise, then regress on observed coordinates only."""
    xp = array_namespace(q)

    def reduce_noise(noise, cross, code):
        regression, residual, check = conditional_noise(
            q,
            xp.where(code == 0, noise, _eye(noise)),
            xp.where(code == 0, cross, 0),
            **options,
        )
        return regression, residual, xp.maximum(code, check)

    status = xp.maximum(status, xp.where(xp.all(xp.isfinite(s)), 0, int(Status.UNRESOLVED)))
    regression, residual, status = reduce_noise(r, s, status)
    if mask is not None:
        return reduce_noise(masked_r, xp.where(mask[..., None, :], s, 0), status)
    return regression, residual, status


def filter_observations(
    data: Observations, *, parallel, return_predictions, limits, rules, verify_residuals
):
    f, q, h, r, mean, p, y, mask, status, offset, _ = data
    xp = array_namespace(f)
    unit = _eye(p)
    update = partial(_update, limits=limits, rules=rules, verify_residuals=verify_residuals)
    predicted_mean = predicted_cov = None
    if not y.shape[0]:
        filtered, covariances = mean[None][:0], p[None][:0]
        terms = xp.real(y)
        if return_predictions:
            predicted_mean, predicted_cov = filtered, covariances
    elif parallel:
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
            prior, variance = _predict(a, noise, m, c, row[5] if offset is not None else None)
            code, prior, variance = contained(unchecked(c), prior, variance)
            posterior = update(prior, variance, hi, ri, yi)
            state = posterior.mean, posterior.covariance
            evidence = map(stop_gradient, (variance, posterior.gain, posterior.innovation))
            outputs = (*state, posterior.likelihood_term, xp.maximum(code, posterior.status))
            outputs = (*outputs, *evidence)
            return state, (*outputs, prior, variance) if return_predictions else outputs

        _, outputs = time_scan(step, (mean, p), rows)
        filtered, covariances, terms, codes, variances, gains, innovations = outputs[:7]
        if return_predictions:
            predicted_mean, predicted_cov = outputs[7:]
        status = xp.maximum(status, xp.max(codes))
        causal = Causal(variances, gains, innovations, covariances)
        status = cancellation_status(status, data, covariances, causal, parallel=False)
    if offset is not None:
        status = variance_status(status, covariances)
        if return_predictions:
            status = variance_status(status, predicted_cov)
    likelihood = _likelihood(xp.sum(terms), mask, f)
    return _result(
        FilteringState(filtered, covariances, likelihood, predicted_mean, predicted_cov), status
    )
