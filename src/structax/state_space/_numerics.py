"""Normalized observations, local linear solves and checked trajectory results."""

from typing import Any, NamedTuple

from array_api_compat import array_namespace

from .._domain import eye_like
from ..api import batch
from ..api import results as execute_results
from ..backends import canonical_dtype, native_backend_of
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


def _mv(a, b):
    return (a @ b[..., None])[..., 0]


def _eye(a):
    return eye_like(a.shape[-1], a)


def _field_array(xp, value, like):
    value = native_backend_of(like).asarray(value, like=like)
    if canonical_dtype(value).kind == "c" and canonical_dtype(like).kind != "c":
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
    solved, determinant = execute_results(
        query, limits=limits, rules=rules, verify_residuals=verify_residuals
    )
    xp = array_namespace(a)
    status = xp.maximum(xp.max(solved.status, axis=-1), determinant.status)
    if not per_step:
        status = xp.max(status)
    return solved.value, determinant.value, status
