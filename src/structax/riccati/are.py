"""Stabilizing Newton iteration and closed-loop certificates for Riccati equations."""

from __future__ import annotations

from dataclasses import replace
from math import isfinite
from operator import index

from array_api_compat import array_namespace

from .._domain import default_rtol, guard_derivatives, pd_status
from .._domain import equation_operator as _equation_operator
from .._domain import stability_status as _stability_status
from .._domain import stop_gradient as _stop
from ..api.defaults import default_rules
from ..backends import array_dtype, backend_of
from ..errors import Unsupported
from ..limits import Limits
from ..result import Result, Status
from ._numerics import _checked_solve, _norm, _scalar


def _solve(
    a,
    b,
    q,
    r,
    *,
    discrete,
    feedback_system,
    equation,
    rtol,
    x0,
    atol,
    max_iterations,
    stability_margin,
    limits,
    derivative_method,
    rules,
    verify_residuals,
):
    if not isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and nonnegative")
    max_iterations = index(max_iterations)
    if max_iterations < 0 or not isfinite(stability_margin) or stability_margin < 0:
        raise ValueError("iteration count and stability_margin must be nonnegative and finite")
    backend = backend_of(a, b, q, r)
    if not backend.supports_implicit_ad:
        raise Unsupported("Dense Riccati solves use JAX or PyTorch arrays")
    from ..implicit import find_root

    a, b, q, r = map(backend.asarray, (a, b, q, r))
    xp = array_namespace(a, b, q, r)
    if any(x.ndim != 2 or array_dtype(x).kind not in "fc" for x in (a, b, q, r)):
        raise TypeError("a, b, q and r must be inexact matrices on one backend")
    n, m = b.shape
    if not n or not m or a.shape != (n, n) or q.shape != (n, n) or r.shape != (m, m):
        raise ValueError("expected a and q (n,n), b (n,m), r (m,m), with n,m positive")
    dtype = xp.result_type(a.dtype, b.dtype, q.dtype, r.dtype)
    a, b, q, r = (xp.astype(x, dtype) for x in (a, b, q, r))
    x0 = xp.zeros_like(a) if x0 is None else backend.asarray(x0, dtype=dtype, like=a)
    if x0.shape != a.shape:
        raise ValueError("x0 must have the shape of a")
    rtol = default_rtol(dtype, n) if rtol is None else rtol
    if not isfinite(rtol) or rtol < 0:
        raise ValueError("rtol must be finite and nonnegative")
    # find_root takes a static absolute threshold. Scaling the value coordinates
    # and residual by the same factor preserves its closed-loop Jacobian.
    threshold = max(rtol, atol)
    qnorm = _norm(_stop(q))
    scale = (rtol / threshold) * qnorm + atol / threshold if threshold else xp.ones_like(qnorm)
    scale = xp.where((scale > 0) & xp.isfinite(scale), scale, 1)
    # Limits govern the constituent plans. No n² by n² coefficient is materialized.
    limits = Limits(max_dense_entries=0) if limits is None else limits
    rules = default_rules if rules is None else rules

    def feedback(x, a, b, r):
        matrix, rhs = feedback_system(x, a, b, r)
        return _checked_solve(matrix, rhs, limits, rules, verify_residuals)

    def residual(flat, a, b, q, r, scale):
        x = flat.reshape(n, n) * scale
        solved = feedback(x, a, b, r)
        f = equation(x, a, b, q, solved.value)
        return replace(
            solved, value=f.reshape(-1) / scale, status=xp.max(solved.status), status_axes=()
        )

    def jacobian(flat, a, b, q, r, scale):
        x = flat.reshape(n, n) * scale
        return _equation_operator(a - b @ feedback(x, a, b, r).value, discrete)

    a0, b0, q0, r0, initial_x = (_stop(p) for p in (a, b, q, r, x0))
    initial_status = xp.maximum(pd_status(q0, positive=False), pd_status(r0, positive=True))
    initial_status = xp.maximum(initial_status, pd_status(initial_x, positive=False))
    first_gain = feedback(initial_x, a0, b0, r0)
    initial_closed = a0 - b0 @ first_gain.value
    initial_stability, _ = _stability_status(initial_closed, discrete, stability_margin)
    initial_status = xp.where(
        initial_status == 0,
        xp.where(first_gain.ok, initial_stability, xp.max(first_gain.status)),
        initial_status,
    )
    initial = xp.where(initial_status == 0, x0, _scalar(xp, float("nan"), x0))
    answer = find_root.results(
        residual,
        (initial / scale).reshape(-1),
        a,
        b,
        q,
        r,
        scale,
        jacobian=jacobian,
        derivative_method=derivative_method,
        limits=limits,
        verify_residuals=verify_residuals,
        rules=rules,
        atol=threshold,
        max_iterations=max_iterations,
    )
    x = answer.value.reshape(n, n) * scale
    # Validation is metadata, outside the mathematical derivative.
    held = tuple(_stop(p) for p in (x, a, b, q, r))
    xh, ah, bh, qh, rh = held
    final_gain = feedback(xh, ah, bh, rh)
    closed = ah - bh @ final_gain.value
    stability, gap = _stability_status(closed, discrete, stability_margin)
    norm = _norm(residual((xh / scale).reshape(-1), ah, bh, qh, rh, scale).value)
    checked_status = xp.maximum(stability, pd_status(xh, positive=False))
    checked_status = xp.maximum(
        checked_status, xp.where(norm * scale <= rtol * qnorm + atol, 0, int(Status.NOT_CONVERGED))
    )
    checked_status = xp.where(final_gain.ok, checked_status, xp.max(final_gain.status))
    status = xp.where(answer.ok, checked_status, answer.status)
    status = xp.where(initial_status != 0, _stop(initial_status), status)
    # Multiplying by NaN would destroy the zero seed sent by recovery.
    valid = status == int(Status.OK)
    value = guard_derivatives(xp.where(valid, x, float("nan")), valid, (a, b, q, r))
    diagnostics = replace(
        answer.diagnostics,
        residual_norm=xp.where(answer.ok, norm, answer.diagnostics.residual_norm) * scale,
        stability_margin=gap,
        origin="solve_discrete_are" if discrete else "solve_continuous_are",
    )
    return Result(value, status, diagnostics, _masked=True)
