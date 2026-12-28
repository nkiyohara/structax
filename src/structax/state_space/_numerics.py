"""Normalized observations, local linear solves and checked trajectory results."""

from typing import Any, NamedTuple, cast

from array_api_compat import array_namespace

from .._domain import adjoint, eye_like, pd_status, stop_gradient
from ..api import batch
from ..api import results as execute_results
from ..backends import array_dtype, native_backend_of
from ..fields import array_leaves, map_leaves
from ..operators import dense
from ..properties import positive_definite
from ..queries import logdet, solve
from ..result import Diagnostics, Result, Status


class Observations(NamedTuple):
    transitions: Any
    process_noise: Any
    matrices: Any
    noise: Any
    initial_mean: Any
    initial_covariance: Any
    values: Any
    mask: Any
    status: Any
    offset: Any = None
    regression: Any = None


def _mv(a, b):
    return (a @ b[..., None])[..., 0]


def _eye(a):
    return eye_like(a.shape[-1], a)


def observed_count(mask, like):
    """The number of observed coordinates, in the real dtype of `like`.

    An integer count would widen a float32 likelihood in NumPy, and PyTorch
    would round its product with a Python constant to the default dtype.
    """
    xp = array_namespace(like)
    return xp.sum(xp.astype(mask, like.dtype))


def _field_array(xp, value, like):
    value = native_backend_of(like).asarray(value, like=like)
    if array_dtype(value).kind == "c" and array_dtype(like).kind != "c":
        raise TypeError("complex data requires a complex model")
    return xp.astype(value, like.dtype)


def _result(value, status, *, diagnostics=None):
    leaves = array_leaves(value)
    xp = array_namespace(leaves[0])
    finite = xp.all(xp.stack(tuple(xp.all(xp.isfinite(x)) for x in leaves)))
    status = xp.astype(status, xp.int32)
    status = xp.where((status == 0) & ~finite, int(Status.UNRESOLVED), status)
    value = map_leaves(value, lambda _, x: xp.where(status == 0, x, float("nan")))
    return Result(value, status, Diagnostics() if diagnostics is None else diagnostics)


def _pd(a, rhs, limits, rules, verify_residuals, *, per_step=False):
    """One checked Cholesky plan for a solve and log determinant, optionally batched."""

    def queries(a, rhs):
        op = dense(a, positive_definite)
        return solve(op, rhs), logdet(op)

    query = batch(queries, a, rhs) if a.ndim == 3 else queries(a, rhs)
    pair = execute_results(query, limits=limits, rules=rules, verify_residuals=verify_residuals)
    solved, determinant = cast(tuple[Result, Result], pair)
    xp = array_namespace(a)
    status = xp.maximum(xp.max(solved.status, axis=-1), determinant.status)
    if not per_step:
        status = xp.max(status)
    return solved.value, determinant.value, status


class _Innovation(NamedTuple):
    residual: Any
    gain: Any
    status: Any
    likelihood_term: Any
    projection: Any


def _innovation(mean, p, h, r, y, *, limits, rules, verify_residuals, projected=None):
    """Solve once for the gain and either a projection or the likelihood.

    Keep the gain columns even for likelihood-only calls. Their residual
    checks contribute to the status of every innovation.
    """
    xp = array_namespace(p)
    hp = h @ p
    innovation = hp @ adjoint(h) + r
    innovation = (innovation + adjoint(innovation)) / 2
    residual = y - _mv(h, mean)
    extra = residual[..., None] if projected is None else projected
    rhs = xp.concat((hp, extra), axis=-1)
    solved, determinant, code = _pd(
        innovation, rhs, limits, rules, verify_residuals=verify_residuals, per_step=True
    )
    d = hp.shape[-1]
    term = projection = None
    if projected is None:
        quadratic = xp.real(xp.sum(residual.conj() * solved[..., d], axis=-1))
        term = determinant + quadratic
    else:
        projection = solved[..., d:]
    return _Innovation(residual, adjoint(solved[..., :d]), code, term, projection)


def variance_status(status, covariance):
    """Cancellation in a backward or parallel update must not yield negative variances."""
    xp = array_namespace(covariance)
    valid = xp.all(xp.real(xp.linalg.diagonal(covariance)) >= 0)
    return xp.maximum(status, xp.where(valid, 0, int(Status.UNRESOLVED)))


def conditional_noise(q, r, s, *, limits, rules, verify_residuals):
    """Regress w on v and certify the Schur complement before using it."""
    xp = array_namespace(q)
    solved, _, status = _pd(r, adjoint(s), limits, rules, verify_residuals)
    regression = adjoint(solved)
    residual = q - regression @ adjoint(s)
    # Subtraction can magnify the roundoff skew in the computed product.
    # The input covariances have already passed independent storage checks.
    residual = (residual + adjoint(residual)) / 2
    status = xp.maximum(status, xp.max(pd_status(residual, positive=False)))
    # The general PSD check allows rounding error. Never accept a negative
    # conditional variance, even inside that tolerance.
    safe = xp.where(status == 0, stop_gradient(residual), _eye(q))
    negative = xp.any(xp.linalg.eigvalsh(safe) < 0)
    status = xp.where(negative, int(Status.UNRESOLVED), status)
    return regression, residual, status
