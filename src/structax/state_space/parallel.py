"""Associative Gaussian filtering with checked status for each prefix."""

from functools import partial

from array_api_compat import array_namespace

from .. import kernels as k
from .._domain import adjoint as _adjoint
from ..api import batch
from ..api import results as execute_results
from ..operators import dense
from ..queries import solve
from ..result import Status
from ._numerics import Observations, _eye, _mv


def _checked_elements(values, status):
    """A failed prefix carries its code and finite placeholders for subsequent solves."""
    xp = array_namespace(values[0])
    valid = status == 0
    for x in values:
        valid = valid & xp.all(xp.isfinite(x), axis=tuple(range(1, x.ndim)))
    status = xp.where((status == 0) & ~valid, int(Status.UNRESOLVED), status)
    safe = tuple(xp.where(valid.reshape((-1,) + (1,) * (x.ndim - 1)), x, 0) for x in values)
    return *safe, status


def _combine(left, right, *, limits, rules, verify_residuals):
    """Särkkä–García-Fernández's five-element Gaussian filtering operator.

    Temporal Parallelization of Bayesian Smoothers, IEEE TAC 66 (2021),
    https://doi.org/10.1109/TAC.2020.2976316, equations (15)–(16).
    """
    ai, bi, ci, ei, ji, left_status = left
    aj, bj, cj, ej, jj, right_status = right
    if not ai.shape[0]:
        return left
    xp = array_namespace(ai)
    unit = _eye(ai)
    status = xp.maximum(left_status, right_status)

    def right_solve(matrix, rhs):
        # The products of covariance and information need not be Hermitian.
        # Preserve each prefix's column failures until both solves are complete.
        query = batch(lambda a, b: solve(dense(a), b), _adjoint(matrix), _adjoint(rhs))
        solved = execute_results(
            query, limits=limits, rules=rules, verify_residuals=verify_residuals
        )
        return _adjoint(solved.value), xp.max(solved.status, axis=-1)

    transfer, transfer_status = right_solve(unit + ci @ jj, aj)
    information, information_status = right_solve(unit + jj @ ci, _adjoint(ai))
    status = xp.maximum(status, xp.maximum(transfer_status, information_status))
    values = (
        transfer @ ai,
        _mv(transfer, bi + _mv(ci, ej)) + bj,
        transfer @ ci @ _adjoint(aj) + cj,
        _mv(information, ej - _mv(jj, bi)) + ei,
        information @ jj @ ai + ji,
    )
    return _checked_elements(values, status)


def parallel_filter(data: Observations, update, *, limits, rules, verify_residuals):
    f, q, h, r, mean, p, y, _, status, offset, _ = data
    xp = array_namespace(f)
    shifts = xp.zeros_like(y[1:, :1]) * mean[None] if offset is None else offset
    means = xp.concat((mean[None], shifts), axis=0)
    priors = xp.concat((p[None], q), axis=0)
    transitions = xp.concat((xp.zeros_like(p[None]), f), axis=0)
    hf = h @ transitions
    local = update(means, priors, h, r, y, projected=hf)
    # With S Hermitian, (S⁻¹ H F)ᴴ y is the local information vector.
    weighted = local.projection
    eta = _mv(_adjoint(weighted), y if offset is None else y - _mv(h, means))
    information = _adjoint(hf) @ weighted
    gain_hf = priors @ _adjoint(h) @ weighted
    combine = partial(_combine, limits=limits, rules=rules, verify_residuals=verify_residuals)
    elements = _checked_elements(
        (transitions - gain_hf, local.mean, local.covariance, eta, information), local.status
    )
    _, filtered, covariances, _, _, codes = k.associative_scan(combine, elements)
    status = xp.maximum(status, xp.max(codes))
    predictions = _mv(f, filtered[:-1])
    if offset is not None:
        predictions = predictions + offset
    predicted_mean = xp.concat((mean[None], predictions), axis=0)
    predicted_cov = xp.concat((p[None], f @ covariances[:-1] @ _adjoint(f) + q), axis=0)
    likelihood = update(predicted_mean, predicted_cov, h, r, y)
    status = xp.maximum(status, xp.max(likelihood.status))
    return filtered, covariances, likelihood.likelihood_term, status, predicted_mean, predicted_cov
