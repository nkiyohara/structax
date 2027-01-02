"""Normalized observations, local linear solves and checked trajectory results."""

from math import log, prod
from typing import Any, NamedTuple, cast

import numpy as np
from array_api_compat import array_namespace

from .._domain import adjoint, eye_like, pd_status, stop_gradient
from ..api import batch
from ..api import results as execute_results
from ..backends import array_dtype, canonical_dtype, native_backend_of
from ..fields import array_leaves, map_leaves
from ..operators import dense, diag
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


def contained(status, *values):
    """Record nonfinite values and substitute zeros before they become factors.

    The leading axes of `status` are independent lanes. The pullback of a
    product multiplies its cotangent by the other factor, so a zero cotangent
    is only safe when every stored factor is finite.
    """
    xp = array_namespace(status)
    lanes = status.ndim

    def flat(x):
        return xp.reshape(x, (*status.shape, prod(x.shape[lanes:])))

    # One reduction per call. Each costs a kernel in every step of a scan.
    finite = xp.all(xp.concat([flat(xp.isfinite(x)) for x in values], axis=-1), axis=-1)
    status = xp.where((status == 0) & ~finite, int(Status.UNRESOLVED), status)
    return status, *(selected(status == 0, x, 0) for x in values)


def selected(good, value, fallback):
    """Choose `value` in each good lane and a constant elsewhere."""
    xp = array_namespace(value)
    good = xp.reshape(good, (*good.shape, *(1,) * (value.ndim - good.ndim)))
    return xp.where(good, value, fallback)


def unchecked(a):
    """One zero status for each matrix in a stack."""
    xp = array_namespace(a)
    return xp.zeros_like(xp.real(a[..., 0, 0]), dtype=xp.int32)


def finite_entries(x):
    """Replace nonfinite entries of a factor whose lane a later check rejects."""
    xp = array_namespace(x)
    return xp.where(xp.isfinite(x), x, 0)


def congruence(a, p):
    """A P Aᴴ, with NaN in every lane where a factor or the product is not finite."""
    factor = finite_entries(a)
    status, factor, left = contained(unchecked(p), a, factor @ p)
    return selected(status == 0, left @ adjoint(factor), float("nan"))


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


def _normal_reciprocal(a, rhs, verify_residuals):
    """Scale a x = b so that 1/a is a normal number. Also return the change in log a.

    A compiler may share 1/a between columns. Above 1/tiny that reciprocal is
    subnormal, and a CPU that flushes it to zero returns zero for every column.
    Finite numbers end below 4/tiny, so an exact quarter of both sides suffices.
    """
    xp = array_namespace(rhs)
    ldexp = native_backend_of(rhs).kernels["ldexp"]
    tiny = float(np.finfo(canonical_dtype(rhs.dtype)).tiny)
    large = xp.real(a) > 1 / tiny
    scaled = large[..., None]
    if verify_residuals:
        # A quarter of a smaller entry may be lost. Its solution underflows at either
        # scale, and the residual shows that only while the entry itself is nonzero.
        scaled = scaled & ((rhs == 0) | (xp.abs(rhs) >= 4 * tiny))
    change = log(4) * xp.astype(large[..., 0], xp.real(rhs).dtype)
    return ldexp(a, xp.where(large, -2, 0)), ldexp(rhs, xp.where(scaled, -2, 0)), change


def _pd(a, rhs, limits, rules, verify_residuals, *, per_step=False, scalar=False):
    """One checked plan for a solve and log determinant, optionally batched.

    With `scalar`, plan an exactly Hermitian 1×1 matrix as a diagonal. Division and
    a logarithm replace the factorization and both substitutions. The planner still
    applies the limits, checks positivity and verifies the residual of every column.
    """
    scalar = scalar and a.shape[-1] == 1
    change = 0
    if scalar:
        a, rhs, change = _normal_reciprocal(a[..., 0], rhs, verify_residuals)

    def queries(a, rhs):
        op = diag(a, positive_definite) if scalar else dense(a, positive_definite)
        return solve(op, rhs), logdet(op)

    query = batch(queries, a, rhs) if rhs.ndim == 3 else queries(a, rhs)
    pair = execute_results(query, limits=limits, rules=rules, verify_residuals=verify_residuals)
    solved, determinant = cast(tuple[Result, Result], pair)
    xp = array_namespace(a)
    status = xp.maximum(xp.max(solved.status, axis=-1), determinant.status)
    if not per_step:
        status = xp.max(status)
    return solved.value, determinant.value + change, status


class _Innovation(NamedTuple):
    residual: Any
    gain: Any
    status: Any
    likelihood_term: Any
    projection: Any


def _innovation(mean, p, h, r, y, *, limits, rules, verify_residuals, projected=None):
    """Solve once for the gain and either a projection or the likelihood.

    Keep the gain columns even for likelihood-only calls. Their residual
    checks contribute to the status of every innovation. A failed lane keeps
    its status and returns zeros, so no later product can differentiate a NaN.
    """
    xp = array_namespace(p)
    hp = h @ p
    innovation = finite_entries(hp) @ adjoint(h) + r
    innovation = (innovation + adjoint(innovation)) / 2
    residual = y - _mv(h, mean)
    extra = residual[..., None] if projected is None else projected
    status, hp, innovation, residual, extra = contained(
        unchecked(p), hp, innovation, residual, extra
    )
    good = status == 0
    rhs = xp.concat((hp, extra), axis=-1)
    solved, determinant, code = _pd(
        selected(good, innovation, _eye(r)),
        rhs,
        limits,
        rules,
        verify_residuals=verify_residuals,
        per_step=True,
        scalar=True,
    )
    # Callers validate P₀, Q and R first. An innovation that is not positive here
    # was lost to rounding, so it breaks no promise made about the model.
    code = xp.where(code == int(Status.VIOLATED), int(Status.UNRESOLVED), code)
    status, solved, determinant = contained(xp.maximum(status, code), solved, determinant)
    d = hp.shape[-1]
    term = projection = None
    if projected is None:
        quadratic = xp.real(xp.sum(residual.conj() * solved[..., d], axis=-1))
        term = determinant + quadratic
    else:
        projection = solved[..., d:]
    return _Innovation(residual, adjoint(solved[..., :d]), status, term, projection)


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
