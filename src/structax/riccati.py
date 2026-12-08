"""Newton–Kleinman solves composed from the implicit and matrix-equation layers."""

from __future__ import annotations

from dataclasses import replace
from math import isfinite
from operator import index
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from array_api_compat import array_namespace, is_torch_array

from .answers import Result, Status
from .api import compute
from .api.registry import default_rules
from .backends import backend_of, canonical_dtype
from .errors import Unsupported
from .implicit import find_root
from .limits import Limits
from .methods import Method
from .operators import dense, identity, kron, kron_sum
from .properties import positive_definite
from .queries import solve as linear_solve
from .rules import Rules


def adjoint(x):
    return x.conj().swapaxes(-1, -2)


def equation_operator(closed, discrete):
    """The row-major tangent equation; never form its n² by n² matrix."""
    axis = dense(closed)
    if discrete:
        return identity(closed.shape[0] ** 2, dtype=canonical_dtype(closed)) - kron(axis.H, axis.T)
    return kron_sum(axis.H, axis.T)


def checked_solve(a, b, limits, rules):
    return compute(linear_solve(dense(a, positive_definite), b), limits=limits, rules=rules)


def _stop(x):
    return x.detach() if is_torch_array(x) else jax.lax.stop_gradient(x)


def _norm(x):
    return array_namespace(x).linalg.vector_norm(x.reshape(-1))


def _scalar(xp, value, like, dtype=None):
    return xp.asarray(value, dtype=dtype, device=getattr(like, "device", None))


def _finite_matrix(x, xp):
    # Some eigensolvers raise on NaN rather than returning a failed status.
    return xp.where(xp.all(xp.isfinite(x)), x, xp.zeros_like(x))


def matrix_status(x, *, positive=False):
    """Check Hermiticity and (semi)definiteness without changing the input."""
    xp = array_namespace(x)
    eps = np.finfo(canonical_dtype(x)).eps
    tol = 64 * x.shape[0] * eps * _norm(x)
    finite = xp.all(xp.isfinite(x))
    hermitian = _norm(x - adjoint(x)) <= tol
    least = xp.min(xp.linalg.eigvalsh(_finite_matrix(x, xp)))
    valid = least > tol if positive else least >= -tol
    status = xp.where(hermitian & valid, 0, int(Status.VIOLATED))
    if positive:
        status = xp.where(hermitian & (least > 0) & (least <= tol), int(Status.UNRESOLVED), status)
    return xp.where(finite, status, int(Status.UNRESOLVED))


def stability_status(closed, discrete, margin):
    """Check the whole spectrum and a precision-scaled stability separation."""
    xp = array_namespace(closed)
    finite = xp.all(xp.isfinite(closed))
    values = xp.linalg.eigvals(_finite_matrix(closed, xp))
    gap = 1 - xp.max(xp.abs(values)) if discrete else -xp.max(xp.real(values))
    scale = xp.maximum(_scalar(xp, 1.0, closed), _norm(closed))
    threshold = margin + 64 * closed.shape[0] * np.finfo(canonical_dtype(closed)).eps * scale
    status = xp.where(gap > threshold, 0, int(Status.UNRESOLVED))
    status = xp.where(gap < -threshold, int(Status.VIOLATED), status)
    return xp.where(finite, status, int(Status.UNRESOLVED)), gap


def _solve(
    a,
    b,
    q,
    r,
    *,
    discrete,
    x0,
    atol,
    max_iterations,
    stability_margin,
    limits,
    derivative_method,
    derivative_rtol,
    rules,
):
    if not isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and nonnegative")
    max_iterations = index(max_iterations)
    if max_iterations < 0 or not isfinite(stability_margin) or stability_margin < 0:
        raise ValueError("iteration count and stability_margin must be nonnegative and finite")
    backend = backend_of(a, b, q, r)
    if backend.name == "numpy":
        raise Unsupported("Dense Riccati solves use JAX or PyTorch arrays")
    if backend.name == "jax":
        a, b, q, r = map(jnp.asarray, (a, b, q, r))
    xp = array_namespace(a, b, q, r)
    if any(x.ndim != 2 or canonical_dtype(x).kind not in "fc" for x in (a, b, q, r)):
        raise TypeError("a, b, q and r must be inexact matrices on one backend")
    n, m = b.shape
    if not n or not m or a.shape != (n, n) or q.shape != (n, n) or r.shape != (m, m):
        raise ValueError("expected a and q (n,n), b (n,m), r (m,m), with n,m positive")
    dtype = xp.result_type(a.dtype, b.dtype, q.dtype, r.dtype)
    a, b, q, r = (xp.astype(x, dtype) for x in (a, b, q, r))
    x0 = xp.zeros_like(a) if x0 is None else xp.asarray(x0, dtype=dtype)
    if x0.shape != a.shape:
        raise ValueError("x0 must have the shape of a")
    # Limits govern the constituent plans. No n² by n² coefficient is materialized.
    limits = Limits(form=0) if limits is None else limits
    rules = default_rules if rules is None else rules

    def feedback(x, a, b, r):
        if discrete:
            return checked_solve(r + adjoint(b) @ x @ b, adjoint(b) @ x @ a, limits, rules).value
        return checked_solve(r, adjoint(b) @ x, limits, rules).value

    def residual(flat, a, b, q, r):
        x = flat.reshape(n, n)
        gain = feedback(x, a, b, r)
        if discrete:
            f = x - adjoint(a) @ x @ a + adjoint(a) @ x @ b @ gain - q
        else:
            f = adjoint(a) @ x + x @ a - x @ b @ gain + q
        return f.reshape(-1)

    def jacobian(flat, a, b, q, r):
        x = flat.reshape(n, n)
        return equation_operator(a - b @ feedback(x, a, b, r), discrete)

    a0, b0, q0, r0, initial_x = (_stop(p) for p in (a, b, q, r, x0))
    initial_status = xp.maximum(matrix_status(q0), matrix_status(r0, positive=True))
    initial_status = xp.maximum(initial_status, matrix_status(initial_x))
    initial_closed = a0 - b0 @ feedback(initial_x, a0, b0, r0)
    initial_stability, _ = stability_status(initial_closed, discrete, stability_margin)
    initial_status = xp.maximum(initial_status, initial_stability)
    initial = xp.where(initial_status == 0, x0, _scalar(xp, float("nan"), x0))
    answer = find_root(
        residual,
        initial.reshape(-1),
        a,
        b,
        q,
        r,
        jacobian=jacobian,
        derivative_method=derivative_method,
        derivative_rtol=derivative_rtol,
        limits=limits,
        rules=rules,
        atol=atol,
        max_iterations=max_iterations,
    )
    x = answer.value.reshape(n, n)
    # Validation is metadata, outside the mathematical derivative.
    held = tuple(_stop(p) for p in (x, a, b, q, r))
    xh, ah, bh, qh, rh = held
    closed = ah - bh @ feedback(xh, ah, bh, rh)
    stability, gap = stability_status(closed, discrete, stability_margin)
    norm = _norm(residual(xh.reshape(-1), ah, bh, qh, rh))
    checked_status = xp.maximum(stability, matrix_status(xh))
    checked_status = xp.maximum(
        checked_status, xp.where(norm <= atol, 0, int(Status.NOT_CONVERGED))
    )
    status = xp.where(answer.ok, checked_status, answer.status)
    status = xp.maximum(status, _stop(initial_status))
    value = x * xp.where(status == 0, _scalar(xp, 1.0, x), _scalar(xp, float("nan"), x))
    diagnostics = replace(
        answer.diagnostics,
        residual_norm=xp.where(answer.ok, norm, answer.diagnostics.residual_norm),
        stability_margin=gap,
        origin="dare" if discrete else "care",
    )
    return Result(value, status, diagnostics)


def care(
    a: Any,
    b: Any,
    q: Any,
    r: Any,
    *,
    x0: Any = None,
    atol: float = 1e-10,
    max_iterations: int = 50,
    stability_margin: float = 0.0,
    limits: Limits | None = None,
    derivative_method: Method | Literal["direct"] | None = None,
    derivative_rtol: float | None = None,
    rules: Rules | None = None,
) -> Result[Any]:
    """Solve AᴴX + XA − XBR⁻¹BᴴX + Q = 0 by damped Newton–Kleinman.

    Q must be Hermitian positive semidefinite and R positive definite. ``x0``
    defaults to zero; it must be positive semidefinite with stable A − BR⁻¹Bᴴx0.
    Unstable A therefore needs a stabilizing ``x0``. No automatic shift is added.
    Each Newton correction and each first derivative is one Lyapunov solve.
    JAX jit/jvp/grad and PyTorch autograd use implicit first derivatives, holding
    the initial iterate fixed. Directions must preserve the Hermitian promises.
    ``derivative_method`` and ``derivative_rtol`` select the implicit linear
    solves as in :func:`structax.implicit.find_root`; Newton corrections remain direct.

    Success checks the original absolute Frobenius residual against ``atol`` and
    the closed-loop spectrum against ``stability_margin`` plus rounding tolerance.
    Diagnostics ``stability_margin`` is the stability gap (positive is stable).
    ``limits`` applies to the constituent linear solves, not total iteration cost.
    """
    return _solve(
        a,
        b,
        q,
        r,
        discrete=False,
        x0=x0,
        atol=atol,
        max_iterations=max_iterations,
        stability_margin=stability_margin,
        derivative_method=derivative_method,
        derivative_rtol=derivative_rtol,
        limits=limits,
        rules=rules,
    )


def dare(
    a: Any,
    b: Any,
    q: Any,
    r: Any,
    *,
    x0: Any = None,
    atol: float = 1e-10,
    max_iterations: int = 50,
    stability_margin: float = 0.0,
    limits: Limits | None = None,
    derivative_method: Method | Literal["direct"] | None = None,
    derivative_rtol: float | None = None,
    rules: Rules | None = None,
) -> Result[Any]:
    """Solve X = AᴴXA − AᴴXB(R + BᴴXB)⁻¹BᴴXA + Q by Newton iteration.

    The input, differentiation and residual contracts are those of :func:`care`.
    Stability means every eigenvalue of A − B(R + BᴴXB)⁻¹BᴴXA lies strictly
    inside the unit disk. The Newton and implicit tangent equations are Stein
    equations. A nonzero stabilizing ``x0`` is required when A is unstable.
    """
    return _solve(
        a,
        b,
        q,
        r,
        discrete=True,
        x0=x0,
        atol=atol,
        max_iterations=max_iterations,
        stability_margin=stability_margin,
        derivative_method=derivative_method,
        derivative_rtol=derivative_rtol,
        limits=limits,
        rules=rules,
    )


__all__ = ["care", "dare"]
