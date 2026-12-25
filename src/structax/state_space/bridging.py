"""Endpoint-conditioned moments, boundary precision and trajectory samples."""

from dataclasses import dataclass
from operator import index
from typing import Any

from array_api_compat import array_namespace

from .._domain import adjoint as _adjoint
from .._domain import pd_status, sample_key
from ..api import results as execute_results
from ..backends import register_kinds
from ..families.block_banded import block_tridiagonal
from ..fields import PyTreeNode
from ..kernels import fold_in, streams
from ..operators import inv
from ..properties import positive_definite
from ..queries import sample
from ..result import Status
from ._numerics import _eye, _field_array, _pd, _result
from .posterior import _posterior


@dataclass(frozen=True)
class BridgeState(PyTreeNode):
    """State moments conditioned on the two endpoint measurements, and optional draws.

    Attributes:
        means: The conditional means, of shape ``(T, d)``.
        covariances: The conditional covariances, of shape ``(T, d, d)``.
        cross_covariances: The lag-one covariances, of shape ``(T − 1, d, d)``.
        samples: One draw of shape ``(T, d)`` or a batch with a leading sample axis, else None.
    """

    means: Any
    covariances: Any
    cross_covariances: Any
    samples: Any


register_kinds(BridgeState)


def condition_endpoints(
    f,
    q,
    initial_mean,
    initial_covariance,
    start,
    end,
    *,
    start_noise,
    end_noise,
    key,
    num_samples,
    time_status,
    limits,
    rules,
    verify_residuals,
):
    length = f.shape[0] + 1
    xp = array_namespace(f)
    d = f.shape[-1]
    start, end = (_field_array(xp, x, f) for x in (start, end))
    if start.shape != (d,) or end.shape != (d,):
        raise ValueError("endpoints must be state vectors")
    status = xp.maximum(time_status, xp.max(pd_status(q)))
    status = xp.maximum(status, pd_status(initial_covariance))
    finite = (
        xp.all(xp.isfinite(f))
        & xp.all(xp.isfinite(initial_mean))
        & xp.all(xp.isfinite(start))
        & xp.all(xp.isfinite(end))
    )
    status = xp.maximum(status, xp.where(finite, 0, int(Status.UNRESOLVED)))
    q = xp.where(status == 0, q, _eye(q))
    f = xp.where(status == 0, f, 0)
    qinv, _, code = _pd(
        q,
        xp.broadcast_to(_eye(q), q.shape),
        limits,
        rules,
        verify_residuals=verify_residuals,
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
                limits,
                rules,
                verify_residuals=verify_residuals,
            )
            return prec, prec @ x, xp.maximum(code, solve_status)

        if start_noise is None:
            load = -lower[0] @ start
        else:
            prior, prior_load, code = boundary(initial_covariance, initial_mean)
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
            limits,
            rules,
            verify_residuals=verify_residuals,
        )
        status = xp.maximum(status, code)
    else:
        mean, cov, cross = linear, diagonal, lower_free

    draws = None
    if key is not None:
        key = fold_in(sample_key(key, f), tag=streams.BRIDGE)
        columns = 1 if num_samples is None else index(num_samples)
        if first < stop and columns:
            precision = block_tridiagonal(diagonal, lower_free, positive_definite, upper=None)
            result = execute_results(
                sample(inv(precision), key, num_samples=columns),
                limits=limits,
                rules=rules,
                verify_residuals=verify_residuals,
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
        draws = draws[..., 0] if num_samples is None else xp.moveaxis(draws, -1, 0)
    return _result(BridgeState(mean, cov, cross, draws), status)
