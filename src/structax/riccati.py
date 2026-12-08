"""Lyapunov Gramian factors, finite-horizon LQR and algebraic Riccati equations."""

from __future__ import annotations

from dataclasses import replace
from math import isfinite
from operator import index
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from array_api_compat import array_namespace, is_torch_array

from . import kernels
from .answers import Diagnostics, Result, Status
from .api import compute
from .api.registry import default_rules
from .backends import backend_of, canonical_dtype
from .errors import PlanningError, Unsupported
from .implicit import find_root
from .limits import Limits
from .methods import GMRES, Method
from .operators import Dense, Operator, dense, identity, kron, kron_sum
from .properties import positive_definite
from .queries import apply, matrix, working_precision
from .queries import solve as linear_solve
from .rules import Rules
from .structures.lti_ssm.algorithms import time_scan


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
    if is_torch_array(x):
        return x.detach()
    return jax.lax.stop_gradient(x) if backend_of(x).name == "jax" else x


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


def _unit(x):
    return array_namespace(x).eye(x.shape[0], dtype=x.dtype, device=getattr(x, "device", None))


def _hammarling(t, forcing, continuous):
    """Eliminate the last scalar Schur pivot and downdate only the forcing factor."""
    xp = array_namespace(t)
    n = t.shape[0]
    columns = []
    for j in reversed(range(n)):
        a = t[j, j]
        separation = -2 * xp.real(a) if continuous else 1 - xp.abs(a) ** 2
        scale = xp.sqrt(separation)
        norm = _norm(forcing[j])
        beta = norm / scale
        direction = forcing[j] / xp.where(norm > 0, norm, 1)
        top = forcing[:j]
        if j:
            d, u = t[:j, :j], t[:j, j]
            g = top @ direction.conj()
            if continuous:
                z = kernels.solve_triangular(
                    d + a.conj() * _unit(d), -(u * beta + scale * g), lower=False
                )
                forcing = top - (scale * z)[:, None] * direction
            else:
                z = kernels.solve_triangular(
                    _unit(d) - a.conj() * d, a.conj() * u * beta + scale * g, lower=False
                )
                change = scale * (d @ z + u * beta) - (1 + a) * g
                forcing = top + change[:, None] * direction
        else:
            z = t[:0, 0]
        columns.append(xp.concat((z, xp.astype(beta[None], t.dtype), xp.zeros_like(t[j + 1 :, j]))))
    return xp.stack(columns[::-1], axis=1)


def _schur_response(t, basis, forcing, continuous):
    """Solve the differentiated equation by triangular back substitution."""
    xp = array_namespace(t)
    rhs = adjoint(basis) @ xp.astype(forcing, t.dtype) @ basis
    unit = _unit(t)
    columns, images = [], []
    for j in reversed(range(t.shape[0])):
        node = t[j, j].conj()
        load = rhs[:, j]
        if columns:
            load = load + xp.stack(images[::-1], axis=1) @ t[j, j + 1 :].conj()
        system = -(t + node * unit) if continuous else unit - node * t
        column = kernels.solve_triangular(system, load, lower=False)
        columns.append(column)
        images.append(column if continuous else t @ column)
    value = basis @ xp.stack(columns[::-1], axis=1) @ adjoint(basis)
    return xp.real(value) if canonical_dtype(forcing).kind != "c" else value


def _schur_root(a, b, continuous):
    xp = array_namespace(a)
    dtype = xp.complex64 if canonical_dtype(a) in (np.float32, np.complex64) else xp.complex128
    t, basis, status = kernels.schur(xp.astype(a, dtype))
    nodes = xp.linalg.diagonal(t)
    gap = 1 - xp.max(xp.abs(nodes)) if not continuous else -xp.max(xp.real(nodes))
    uncertainty = 16 * a.shape[0] * np.finfo(canonical_dtype(a)).eps * _norm(t)
    status = xp.maximum(status, xp.where(gap > uncertainty, 0, int(Status.UNRESOLVED)))
    status = xp.maximum(status, xp.where(gap <= 0, int(Status.VIOLATED), 0))
    t = xp.where(status == 0, t, -0.5 * _unit(t))
    basis = xp.where(status == 0, basis, _unit(t))
    z = basis @ _hammarling(t, adjoint(basis) @ xp.astype(b, dtype), continuous)
    if canonical_dtype(a).kind != "c":
        z = xp.concat((xp.real(z), xp.imag(z)), axis=1)
    # QR of the adjoint gives the canonical lower root without forming ZZᴴ.
    root = adjoint(xp.linalg.qr(adjoint(z)).R)
    diagonal = xp.linalg.diagonal(root)
    magnitude = xp.abs(diagonal)
    phase = xp.where(magnitude > 0, diagonal.conj(), 1) / xp.where(magnitude > 0, magnitude, 1)
    return root * phase, t, basis, status, gap


def _direct_factor(a, b, continuous):
    xp = array_namespace(a)
    backend = backend_of(a)

    def root_tangent(args, directions, result):
        a, b = args
        factor, t, basis, _, _ = result
        da, db = (
            xp.zeros_like(x) if d is None else d for x, d in zip(args, directions, strict=True)
        )
        change = da @ factor @ adjoint(factor if continuous else a @ factor) + db @ adjoint(b)
        dp = _schur_response(t, basis, change + adjoint(change), continuous)
        # dL = L Phi(L⁻¹ dP L⁻ᴴ), where Phi halves the real diagonal.
        # At a singular Gramian the canonical square root has no unrestricted
        # derivative. Keep LAPACK away from singular pivots and propagate NaN.
        smooth = xp.all(xp.abs(xp.linalg.diagonal(factor)) > 0)
        triangular = xp.where(smooth, factor, _unit(factor))
        whitened = kernels.solve_triangular(triangular, dp, lower=True)
        whitened = adjoint(kernels.solve_triangular(triangular, adjoint(whitened), lower=True))
        return xp.where(smooth, 1.0, float("nan")) * (
            factor
            @ (xp.tril(whitened, k=-1) + _unit(factor) * xp.real(xp.linalg.diagonal(whitened)) / 2)
        )

    def tangent(args, directions, result):
        return (
            root_tangent(args, directions, result),
            xp.zeros_like(result[1]),
            xp.zeros_like(result[2]),
            None,
            xp.zeros_like(result[4]),
        )

    def pullback(args, result, seeds):
        zeros = tuple(xp.zeros_like(x) for x in args)
        seed = xp.zeros_like(result[0]) if seeds[0] is None else seeds[0]
        return backend.vjp(lambda ds: root_tangent(args, ds, result), zeros, seed)

    factor, _, _, status, gap = backend.implicit(
        lambda a, b: _schur_root(a, b, continuous), jvp=tangent, vjp=pullback
    )(a, b)
    return factor, status, gap


def _factor_residual(a, b, z, continuous, limits):
    """Frobenius residual in the thin QR basis of [AZ, Z, B]."""
    xp = array_namespace(b)
    action = compute(apply(a, z), limits=limits)
    az = action.value
    joint = xp.concat((az, z, b), axis=1)
    reduced = xp.linalg.qr(_stop(joint)).R
    r = z.shape[1]
    az, z, b = reduced[:, :r], reduced[:, r : 2 * r], reduced[:, 2 * r :]
    if continuous:
        term = az @ adjoint(z)
        residual = term + adjoint(term)
    else:
        residual = az @ adjoint(az) - z @ adjoint(z)
    return _norm(residual + b @ adjoint(b)), xp.max(action.status)


def _iteration_stability(a, b, continuous):
    """Certify stability of unforced modes from structural bounds."""
    xp = array_namespace(b)
    margins = a.diagonal_margins()
    if margins is not None:
        center, radius = margins
        gap = (
            -xp.max(xp.real(center) + radius) if continuous else 1 - xp.max(xp.abs(center) + radius)
        )
        # An isolated row supplies an exact left eigenvector.
        isolated = (radius == 0) & (xp.real(center) >= 0 if continuous else xp.abs(center) >= 1)
        status = xp.where(gap > 0, 0, int(Status.NOT_CONVERGED))
        return xp.where(xp.any(isolated), int(Status.VIOLATED), status), gap
    bound = None if continuous else a.norm_bound()
    if bound is not None:
        gap = 1 - bound
        return xp.where(gap > 0, 0, int(Status.NOT_CONVERGED)), gap
    return _scalar(xp, int(Status.NOT_CONVERGED), b), _scalar(xp, float("nan"), b)


def _projected_factor(a, b, panel, continuous, limits):
    """Rayleigh–Ritz in the (rational) Krylov space of the factor iterates.

    Use pivoted, reorthogonalized Gram–Schmidt so repeated or unforced modes
    need no regularization. In a trace, zero columns pad a dynamically
    deficient basis. Independent dummy modes disappear on lifting.
    """
    xp = array_namespace(b)
    work = panel
    columns, active = [], []
    norm_sq = xp.sum(xp.abs(work) ** 2, axis=0)
    threshold = (max(panel.shape) * np.finfo(canonical_dtype(panel)).eps) ** 2 * xp.max(norm_sq)
    for _ in range(min(panel.shape)):
        pivot = xp.argmax(norm_sq)
        candidate = work[:, pivot]
        if columns:
            previous = xp.stack(columns, axis=1)
            candidate = candidate - previous @ (adjoint(previous) @ candidate)
        length_sq = xp.real(xp.sum(candidate.conj() * candidate))
        valid = length_sq > threshold
        # Eager execution can return the numerical rank. A static traced width
        # is handled below, including the case of an entirely zero forcing.
        if columns and backend_of(b).is_concrete(valid) and not bool(valid):
            break
        vector = candidate / xp.sqrt(xp.where(valid, length_sq, 1))
        vector = xp.where(valid, vector, xp.zeros_like(vector))
        columns.append(vector)
        active.append(valid)
        for _ in range(2):
            work = work - vector[:, None] * (vector.conj() @ work)
        norm_sq = xp.sum(xp.abs(work) ** 2, axis=0)

    basis = xp.stack(columns, axis=1)
    mask = xp.stack(active)
    image = compute(apply(a, basis), limits=limits)
    reduced = adjoint(basis) @ image.value
    dummy = _unit(reduced) * xp.astype(~mask, reduced.dtype)
    forcing = xp.concat((adjoint(basis) @ xp.astype(b, basis.dtype), dummy), axis=1)
    factor, code, gap = _direct_factor(reduced - dummy / 2, forcing, continuous)
    return (
        basis @ factor,
        xp.maximum(code, xp.max(image.status)),
        gap,
        xp.sum(xp.astype(mask, xp.int32)),
    )


def _iterative_factor(a, b, continuous, max_iterations, tolerance, limits):
    xp = array_namespace(b)
    stability, gap = _iteration_stability(a, b, continuous)
    status = _scalar(xp, 0, b)
    tail = b
    blocks = []
    iterations = 0
    if continuous:
        shifted = a - identity(a.shape[0], dtype=a.dtype)
    for _ in range(max_iterations):
        if continuous:
            try:
                step = compute(linear_solve(shifted, tail), limits=limits)
            except PlanningError:
                step = compute(linear_solve(shifted, tail, method=GMRES()), limits=limits)
            block = 2**0.5 * step.value
            tail = tail + 2 * step.value
        else:
            block = tail
            step = compute(apply(a, tail), limits=limits)
            tail = step.value
        status = xp.maximum(status, xp.max(step.status))
        blocks.append(block)
        iterations += 1
        done = _norm(adjoint(tail) @ tail) <= tolerance
        if backend_of(b).is_concrete(done) and bool(done):
            break
    if not blocks:
        return b[:, :0], xp.maximum(stability, status), gap, iterations
    # Polishing solves the projected Lyapunov equation, so derivatives of the
    # reduced root are implicit. The basis itself depends on A and B.
    z, projected_status, projected_gap, rank = _projected_factor(
        a, b, xp.concat(blocks, axis=1), continuous, limits
    )
    full = rank == a.shape[0]
    # A full orthonormal basis also certifies stability when the original
    # operator supplies no usable spectral enclosure.
    stability = xp.where(
        full & (stability == int(Status.NOT_CONVERGED)), projected_status, stability
    )
    projected_status = xp.where(
        ~full & (projected_status == int(Status.VIOLATED)),
        int(Status.NOT_CONVERGED),
        projected_status,
    )
    gap = xp.where(full, projected_gap, gap)
    return z, xp.maximum(status, xp.maximum(stability, projected_status)), gap, iterations


def lyapunov_factor(
    A: Operator,
    B: Any,
    *,
    continuous: bool = True,
    method: str | None = None,
    rtol: float | None = None,
    max_iterations: int = 100,
    limits: Limits | None = None,
) -> Result:
    """Solve AP+PAᴴ+BBᴴ=0 or P-APAᴴ=BBᴴ and return a factor Z with P=ZZᴴ.

    Stored dense inputs default to a Schur/Hammarling square-root solve. Its
    canonical Cholesky factor has implicit first derivatives at positive definite
    Gramians. Structured inputs default to low-rank CF-ADI (unit negative shift)
    or Smith iteration. Select these explicitly with 'direct', 'adi' or 'smith'.
    Each step adds a block to the Krylov space using only shifted solves or
    actions under the supplied formation limit. The final factor uses a
    rank-revealing orthonormal basis and an implicit Lyapunov solve in that
    space. Derivatives include motion of the basis on a fixed pivot/rank chart.
    A traced rank-deficient basis is padded to a static output width.

    Success requires ||residual||_F <= rtol ||BBᴴ||_F. For a black-box action,
    decay on the forced subspace alone cannot certify stability of unforced
    modes. Without a structural bound or a full basis, stability is unverified
    and the result is NOT_CONVERGED.
    """
    if not isinstance(A, Operator):
        raise TypeError("A must be a Structax operator")
    if backend_of(A, B).name == "jax":
        B = jnp.asarray(B)
    xp = array_namespace(B)
    n = A.shape[0]
    if len(B.shape) != 2 or not n or not B.shape[1] or A.shape != (n, n) or B.shape[0] != n:
        raise ValueError("expected square A and a nonempty matrix B with matching rows")
    if canonical_dtype(B).kind not in "fc":
        raise TypeError("B must have floating or complex entries")
    B = kernels.astype(B, dtype=working_precision(A, B))
    limits = Limits(form=0) if limits is None else limits
    direct = isinstance(A, Dense) if method is None else method == "direct"
    if method not in (None, "direct", "adi" if continuous else "smith"):
        raise ValueError("method must be direct, adi (continuous) or smith (discrete)")
    rtol = 128 * n * np.finfo(canonical_dtype(B)).eps if rtol is None else rtol
    if not isfinite(rtol) or rtol < 0 or index(max_iterations) < 0:
        raise ValueError("rtol and max_iterations must be finite and nonnegative")
    finite_forcing = xp.all(xp.isfinite(B))
    B = xp.where(finite_forcing, B, xp.zeros_like(B))
    rhs = _norm(adjoint(B) @ B)
    tolerance = rtol * rhs
    if direct:
        formed = compute(matrix(A), limits=limits)
        dtype = xp.result_type(formed.value.dtype, B.dtype)
        z, status, gap = _direct_factor(
            xp.astype(formed.value, dtype), xp.astype(B, dtype), continuous
        )
        status = xp.maximum(status, formed.status)
        iterations = 0
    else:
        z, status, gap, iterations = _iterative_factor(
            A, B, continuous, max_iterations, tolerance, limits
        )
    if z.shape[1]:
        residual, code = _factor_residual(A, B, _stop(z), continuous, limits)
        status = xp.maximum(status, code)
    else:
        residual = rhs
    status = xp.maximum(status, xp.where(residual <= tolerance, 0, int(Status.NOT_CONVERGED)))
    finite = finite_forcing & xp.isfinite(residual) & xp.isfinite(rhs) & xp.all(xp.isfinite(z))
    status = xp.maximum(status, xp.where(finite, 0, int(Status.UNRESOLVED)))
    value = xp.where(status == 0, z, float("nan"))
    return Result(
        value,
        status,
        Diagnostics(
            residual_norm=residual,
            rhs_norm=rhs,
            iterations=iterations,
            stability_margin=gap,
            origin="lyapunov_factor",
        ),
    )


class FiniteHorizonLQR(NamedTuple):
    """Value matrices/vectors, feedback gains/offsets, and optional optimal trajectory."""

    P: Any
    p: Any
    K: Any
    k: Any
    x: Any
    u: Any
    cost: Any


def finite_horizon_lqr(
    A, B, Q, R, *, Q_terminal=None, S=None, q=None, r=None, c=None, x0=None, horizon=None
) -> Result:
    """Minimize the sum of xᴴQx+uᴴRu+2 Re(xᴴSu+qᴴx+rᴴu), plus terminal cost.

    Dynamics are x[t+1] = A[t] x[t] + B[t] u[t] + c[t]. Invariant parameters
    broadcast over the time axis. With no time axes, horizon defaults to one.
    Give a (T+1,n) q to include the terminal linear cost, otherwise q_T=0.
    Q_terminal defaults to the last stage Q. If q is the only time-dependent
    input, horizon disambiguates a terminal entry. Returns P,p at all T+1 times,
    and K,k for u=-Kx-k. With x0, x,u and cost contain the optimal rollout.
    Each minimizing step uses `Structax.ControlGramians.bellman_minimum`.
    """
    values = (A, B, Q, R, Q_terminal, S, q, r, c, x0)
    if backend_of(*values).name == "jax":
        values = tuple(None if v is None else jnp.asarray(v) for v in values)
    A, B, Q, R, Q_terminal, S, q, r, c, x0 = values
    xp = array_namespace(*(v for v in values if v is not None))
    if B.ndim not in (2, 3):
        raise ValueError("B must be a matrix or a sequence of matrices")
    n, m = B.shape[-2:]
    if not n or not m or any(canonical_dtype(v).kind not in "fc" for v in values if v is not None):
        raise ValueError("LQR requires nonempty state and control dimensions and inexact arrays")
    dtype = xp.result_type(*(v.dtype for v in values if v is not None))
    specs = ((A, (n, n)), (B, (n, m)), (Q, (n, n)), (R, (m, m)), (S, (n, m)), (r, (m,)), (c, (n,)))
    times = [v.shape[0] for v, shape in specs if v is not None and v.ndim == len(shape) + 1]
    T = (
        index(horizon)
        if horizon is not None
        else next(iter(times), q.shape[0] if q is not None and q.ndim == 2 else 1)
    )
    if T <= 0 or any(t != T for t in times):
        raise ValueError("expected a positive common horizon")

    def stages(v, shape):
        if v is None:
            v = xp.zeros(shape, dtype=dtype, device=getattr(A, "device", None))
        v = xp.astype(v, dtype)
        if v.shape not in (shape, (T, *shape)):
            raise ValueError(f"expected {shape} or {(T, *shape)}, got {v.shape}")
        return xp.broadcast_to(v, (T, *shape))

    a, b, weights, controls, s, r, c = (stages(v, shape) for v, shape in specs)
    terminal_p = xp.zeros_like(c[0])
    if q is not None and q.shape == (T + 1, n):
        terminal_p, q = xp.astype(q[-1], dtype), q[:-1]
    q = stages(q, (n,))
    terminal = weights[-1] if Q_terminal is None else xp.astype(Q_terminal, dtype)
    if terminal.shape != (n, n) or (x0 is not None and x0.shape != (n,)):
        raise ValueError("expected Q_terminal (n,n) and x0 (n,)")
    eps = 64 * max(n, m) * np.finfo(canonical_dtype(terminal)).eps

    def hermitian(v):
        return _norm(v - adjoint(v)) <= eps * _norm(v)

    def backward(carry, row):
        p_next, linear = carry
        at, bt, qt, rt, st, q_linear, r_linear, drift_offset = row
        drift = p_next @ drift_offset + linear
        hessian = rt + adjoint(bt) @ p_next @ bt
        cross = adjoint(bt) @ p_next @ at + adjoint(st)
        load = xp.concat((cross, (adjoint(bt) @ drift + r_linear)[:, None]), axis=1)
        code = matrix_status(_stop(hessian), positive=True)
        safe = xp.where(code == 0, hessian, _unit(hessian))
        policy = xp.linalg.solve(safe, load)
        residual = _norm(hessian @ policy - load)
        scale = _norm(hessian) * _norm(policy) + _norm(load)
        error = residual / xp.where(scale > 0, scale, 1)
        gain, offset = policy[:, :n], policy[:, n]
        closed = at - bt @ gain
        # Substitute the policy into the cost before rounding the Hermitian pair.
        mixed = st @ gain
        value = (
            qt
            - mixed
            - adjoint(mixed)
            + adjoint(gain) @ rt @ gain
            + adjoint(closed) @ p_next @ closed
        )
        value = (value + adjoint(value)) / 2
        linear = q_linear + adjoint(closed) @ drift - adjoint(gain) @ r_linear
        code = xp.maximum(code, xp.where(hermitian(qt) & hermitian(rt), 0, int(Status.VIOLATED)))
        return (value, linear), (value, linear, gain, offset, code, error)

    _, (P, p, K, k, codes, errors) = time_scan(
        backward, (terminal, terminal_p), (a, b, weights, controls, s, q, r, c), reverse=True
    )
    P = xp.concat((P, terminal[None]))
    p = xp.concat((p, terminal_p[None]))
    status = xp.maximum(xp.max(codes), xp.where(hermitian(terminal), 0, int(Status.VIOLATED)))
    error = xp.max(errors)
    x = u = cost = None
    if x0 is not None:

        def forward(state, row):
            at, bt, offset, gain, control_offset = row
            action = -gain @ state - control_offset
            state = at @ state + bt @ action + offset
            return state, (state, action)

        initial = xp.astype(x0, dtype)
        _, (tail, u) = time_scan(forward, initial, (a, b, c, K, k))
        x = xp.concat((initial[None], tail))

        def inner(left, right):
            return xp.real(xp.sum(left.conj() * right))

        def quadratic(left, weight, right):
            return inner(left, (weight @ right[..., None])[..., 0])

        cost = (
            quadratic(x[:-1], weights, x[:-1])
            + quadratic(u, controls, u)
            + 2 * (quadratic(x[:-1], s, u) + inner(q, x[:-1]) + inner(r, u))
            + quadratic(x[-1], terminal, x[-1])
            + 2 * inner(terminal_p, x[-1])
        )
    value = FiniteHorizonLQR(P, p, K, k, x, u, cost)
    finite = xp.all(xp.stack([xp.all(xp.isfinite(v)) for v in value if v is not None]))
    status = xp.maximum(status, xp.where(finite & (error <= eps), 0, int(Status.UNRESOLVED)))
    value = FiniteHorizonLQR(
        *(None if v is None else xp.where(status == 0, v, float("nan")) for v in value)
    )
    return Result(value, status, Diagnostics(backward_error=error, origin="finite_horizon_lqr"))


__all__ = ["care", "dare", "lyapunov_factor", "finite_horizon_lqr", "FiniteHorizonLQR"]
