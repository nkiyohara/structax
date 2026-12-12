"""Lyapunov Gramian factors, finite-horizon LQR and algebraic Riccati equations.

- `solve_continuous_are` and `solve_discrete_are` solve algebraic Riccati equations
  by Newton iteration, with implicit first derivatives.
- `solve_lyapunov_factor` returns a factor Z of the solution P = Z Zᴴ of a Lyapunov or
  Stein equation with low-rank right-hand side.
- `finite_horizon_lqr` solves a finite-horizon linear-quadratic problem with affine
  dynamics and costs, returning a `FiniteHorizonLQR`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from operator import index
from typing import Any, Literal

import numpy as np
from array_api_compat import array_namespace

from . import kernels
from ._domain import adjoint as _adjoint
from ._domain import default_rtol, entry_scale, eye_like, pd_status
from ._domain import equation_operator as _equation_operator
from ._domain import stability_status as _stability_status
from ._domain import stop_gradient as _stop
from .api import results as execute_results
from .api.domain_functions import domain_function
from .api.registry import default_rules
from .backends import backend_of, canonical_dtype, register_kinds
from .errors import Unsupported
from .fields import Structured, array_leaves, map_leaves
from .limits import Limits
from .methods import ADI, Method
from .operators import Dense, Operator, dense, identity
from .properties import positive_definite
from .queries import apply, dense_entries, working_precision
from .queries import solve as linear_solve
from .result import Diagnostics, Result, Status
from .rules import Rules
from .structures.lti_state_space.algorithms import time_scan


def _checked_solve(a, b, limits, rules):
    return execute_results(linear_solve(dense(a, positive_definite), b), limits=limits, rules=rules)


def _norm(x):
    return array_namespace(x).linalg.vector_norm(x.reshape(-1))


def _scalar(xp, value, like, dtype=None):
    return xp.asarray(value, dtype=dtype, device=getattr(like, "device", None))


def _solve(
    a,
    b,
    q,
    r,
    *,
    discrete,
    rtol,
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
    from .implicit import find_root

    if backend.name == "jax":
        import jax.numpy as jnp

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
        if discrete:
            return _checked_solve(r + _adjoint(b) @ x @ b, _adjoint(b) @ x @ a, limits, rules)
        return _checked_solve(r, _adjoint(b) @ x, limits, rules)

    def residual(flat, a, b, q, r, scale):
        x = flat.reshape(n, n) * scale
        solved = feedback(x, a, b, r)
        gain = solved.value
        if discrete:
            f = x - _adjoint(a) @ x @ a + _adjoint(a) @ x @ b @ gain - q
        else:
            f = _adjoint(a) @ x + x @ a - x @ b @ gain + q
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
        derivative_rtol=derivative_rtol,
        limits=limits,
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
    value = x * xp.where(status == 0, _scalar(xp, 1.0, x), _scalar(xp, float("nan"), x))
    diagnostics = replace(
        answer.diagnostics,
        residual_norm=xp.where(answer.ok, norm, answer.diagnostics.residual_norm) * scale,
        stability_margin=gap,
        origin="solve_discrete_are" if discrete else "solve_continuous_are",
    )
    return Result(value, status, diagnostics)


@domain_function
def solve_continuous_are(
    a: Any,
    b: Any,
    q: Any,
    r: Any,
    *,
    x0: Any = None,
    rtol: float | None = None,
    atol: float = 0.0,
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
    solves as in `structax.implicit.find_root`; Newton corrections remain direct.

    Success checks the Frobenius residual against ``atol + rtol * norm(q)`` and
    the closed-loop spectrum against ``stability_margin`` plus rounding tolerance.
    Diagnostics ``stability_margin`` is the stability gap (positive is stable).

    Args:
        a: The n × n state matrix A.
        b: The n × m input matrix B.
        q: The n × n Hermitian positive semidefinite state weight Q.
        r: The m × m Hermitian positive definite control weight R.
        x0: The initial iterate. Defaults to zero.
        rtol: The relative residual tolerance.
        atol: The absolute residual tolerance.
        max_iterations: The largest number of Newton steps.
        stability_margin: The required distance of the closed-loop spectrum from
            the imaginary axis.
        limits: Resource limits for the constituent linear solves, not the total
            iteration cost.
        rules: The rules the constituent plans may use.
        derivative_method: The method for the implicit derivative's solves, or
            ``"direct"``.
        derivative_rtol: The tolerance for an iterative `derivative_method`.

    Returns:
        The stabilizing solution X, or its checked `Result` with `.results(...)`.
    """
    return _solve(
        a,
        b,
        q,
        r,
        discrete=False,
        x0=x0,
        rtol=rtol,
        atol=atol,
        max_iterations=max_iterations,
        stability_margin=stability_margin,
        derivative_method=derivative_method,
        derivative_rtol=derivative_rtol,
        limits=limits,
        rules=rules,
    )


@domain_function
def solve_discrete_are(
    a: Any,
    b: Any,
    q: Any,
    r: Any,
    *,
    x0: Any = None,
    rtol: float | None = None,
    atol: float = 0.0,
    max_iterations: int = 50,
    stability_margin: float = 0.0,
    limits: Limits | None = None,
    derivative_method: Method | Literal["direct"] | None = None,
    derivative_rtol: float | None = None,
    rules: Rules | None = None,
) -> Result[Any]:
    """Solve X = AᴴXA − AᴴXB(R + BᴴXB)⁻¹BᴴXA + Q by Newton iteration.

    The input, differentiation and residual contracts are those of `solve_continuous_are`.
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
        rtol=rtol,
        atol=atol,
        max_iterations=max_iterations,
        stability_margin=stability_margin,
        derivative_method=derivative_method,
        derivative_rtol=derivative_rtol,
        limits=limits,
        rules=rules,
    )


def _unit(x):
    return eye_like(x.shape[0], x)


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
    rhs = _adjoint(basis) @ xp.astype(forcing, t.dtype) @ basis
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
    value = basis @ xp.stack(columns[::-1], axis=1) @ _adjoint(basis)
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
    z = basis @ _hammarling(t, _adjoint(basis) @ xp.astype(b, dtype), continuous)
    if canonical_dtype(a).kind != "c":
        z = xp.concat((xp.real(z), xp.imag(z)), axis=1)
    # QR of the adjoint gives the canonical lower root without forming ZZᴴ.
    root = _adjoint(xp.linalg.qr(_adjoint(z)).R)
    diagonal = xp.linalg.diagonal(root)
    magnitude = xp.abs(diagonal)
    phase = xp.where(magnitude > 0, diagonal.conj(), 1) / xp.where(magnitude > 0, magnitude, 1)
    return root * phase, t, basis, status, gap


def _direct_factor(a, b, continuous):
    xp = array_namespace(a)
    backend = backend_of(a)

    def sqrt_factor_tangent(args, directions, result):
        a, b = args
        factor, t, basis, _, _ = result
        da, db = (
            xp.zeros_like(x) if d is None else d for x, d in zip(args, directions, strict=True)
        )
        change = da @ factor @ _adjoint(factor if continuous else a @ factor) + db @ _adjoint(b)
        dp = _schur_response(t, basis, change + _adjoint(change), continuous)
        # dL = L Phi(L⁻¹ dP L⁻ᴴ), where Phi halves the real diagonal.
        # At a singular Gramian the canonical square root has no unrestricted
        # derivative. Keep LAPACK away from singular pivots and propagate NaN.
        singular_values = xp.linalg.svdvals(factor)
        smooth = (
            singular_values[-1] > default_rtol(factor.dtype, factor.shape[0]) * singular_values[0]
        )
        triangular = xp.where(smooth, factor, _unit(factor))
        whitened = kernels.solve_triangular(triangular, dp, lower=True)
        whitened = _adjoint(kernels.solve_triangular(triangular, _adjoint(whitened), lower=True))
        return xp.where(smooth, 1.0, float("nan")) * (
            factor
            @ (xp.tril(whitened, k=-1) + _unit(factor) * xp.real(xp.linalg.diagonal(whitened)) / 2)
        )

    def tangent(args, directions, result):
        return (
            sqrt_factor_tangent(args, directions, result),
            xp.zeros_like(result[1]),
            xp.zeros_like(result[2]),
            None,
            xp.zeros_like(result[4]),
        )

    def pullback(args, result, seeds):
        zeros = tuple(xp.zeros_like(x) for x in args)
        seed = xp.zeros_like(result[0]) if seeds[0] is None else seeds[0]
        return backend.vjp(lambda ds: sqrt_factor_tangent(args, ds, result), zeros, seed)

    factor, _, _, status, gap = backend.implicit(
        lambda a, b: _schur_root(a, b, continuous), jvp=tangent, vjp=pullback
    )(a, b)
    return factor, status, gap


def _factor_residual(a, b, z, continuous, limits, rules):
    """Frobenius residual in the thin QR basis of [AZ, Z, B]."""
    xp = array_namespace(b)
    action = execute_results(apply(a, z), limits=limits, rules=rules)
    az = action.value
    joint = xp.concat((az, z, b), axis=1)
    reduced = xp.linalg.qr(_stop(joint)).R
    r = z.shape[1]
    az, z, b = reduced[:, :r], reduced[:, r : 2 * r], reduced[:, 2 * r :]
    if continuous:
        term = az @ _adjoint(z)
        residual = term + _adjoint(term)
    else:
        residual = az @ _adjoint(az) - z @ _adjoint(z)
    return _norm(residual + b @ _adjoint(b)), xp.max(action.status)


def _iteration_stability(a, b, continuous):
    """Certify stability of unforced modes from structural bounds."""
    xp = array_namespace(b)
    margins = a._diagonal_margins()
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


def _projected_factor(a, b, panel, continuous, limits, rules):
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
            candidate = candidate - previous @ (_adjoint(previous) @ candidate)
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
    image = execute_results(apply(a, basis), limits=limits, rules=rules)
    reduced = _adjoint(basis) @ image.value
    dummy = _unit(reduced) * xp.astype(~mask, reduced.dtype)
    forcing = xp.concat((_adjoint(basis) @ xp.astype(b, basis.dtype), dummy), axis=1)
    factor, code, gap = _direct_factor(reduced - dummy / 2, forcing, continuous)
    return (
        basis @ factor,
        xp.maximum(code, xp.max(image.status)),
        gap,
        xp.sum(xp.astype(mask, xp.int32)),
    )


def _iterative_factor(a, b, continuous, max_iterations, tolerance, limits, rules, inner_method):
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
            step = execute_results(
                linear_solve(shifted, tail, method=inner_method),
                limits=limits,
                rules=rules,
            )
            block = 2**0.5 * step.value
            tail = tail + 2 * step.value
        else:
            block = tail
            step = execute_results(apply(a, tail), limits=limits, rules=rules)
            tail = step.value
        status = xp.maximum(status, xp.max(step.status))
        blocks.append(block)
        iterations += 1
        done = _norm(_adjoint(tail) @ tail) <= tolerance
        if backend_of(b).is_concrete(done) and bool(done):
            break
    if not blocks:
        return b[:, :0], xp.maximum(stability, status), gap, iterations
    # Polishing solves the projected Lyapunov equation, so derivatives of the
    # reduced root are implicit. The basis itself depends on A and B.
    z, projected_status, projected_gap, rank = _projected_factor(
        a, b, xp.concat(blocks, axis=1), continuous, limits, rules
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


@domain_function
def solve_lyapunov_factor(
    a: Operator,
    b: Any,
    *,
    continuous: bool = True,
    method: ADI | None = None,
    inner_method: Method | None = None,
    rtol: float | None = None,
    max_iterations: int = 100,
    limits: Limits | None = None,
    rules: Rules | None = None,
) -> Result[Any]:
    """A factor Z of the Gramian P = Z Zᴴ of a Lyapunov or Stein equation.

    Solves A P + P Aᴴ + B Bᴴ = 0 for continuous time, or P − A P Aᴴ = B Bᴴ for
    discrete time, without forming P.

    Stored dense inputs default to a Schur/Hammarling square-root solve. Its
    canonical Cholesky factor has implicit first derivatives at positive definite
    Gramians. Structured inputs default to low-rank CF-ADI (unit negative shift)
    or discrete Smith iteration. Pass ADI() to select continuous unit-shift ADI
    for a stored dense input. Its shifted solves use the requested inner_method.
    Each step adds a block to the Krylov space using only shifted solves or
    actions under the supplied formation limit. The final factor uses a
    rank-revealing orthonormal basis and an implicit Lyapunov solve in that
    space. Derivatives include motion of the basis on a fixed pivot/rank chart.
    A traced rank-deficient basis is padded to a static output width.

    Success requires ||residual||_F <= rtol ||BBᴴ||_F. For a black-box action,
    decay on the forced subspace alone cannot certify stability of unforced
    modes. Without a structural bound or a full basis, stability is unverified
    and the result is NOT_CONVERGED.

    Args:
        a: The n × n stable operator A.
        b: The n × m array B.
        continuous: Solve the continuous Lyapunov equation if true, the discrete
            Stein equation otherwise.
        method: ``stx.ADI()`` to select low-rank ADI for a stored dense input.
        inner_method: The method for ADI's shifted solves.
        rtol: The relative residual tolerance.
        max_iterations: The largest number of ADI or Smith steps.
        limits: Resource limits for the constituent linear solves, not the total
            iteration cost.
        rules: The rules the constituent plans may use.

    Returns:
        The n × r factor Z, or its checked `Result` with `.results(...)`.
    """
    if not isinstance(a, Operator):
        raise TypeError("a must be a Structax operator")
    if backend_of(a, b).name == "jax":
        import jax.numpy as jnp

        b = jnp.asarray(b)
    xp = array_namespace(b)
    n = a.shape[0]
    if len(b.shape) != 2 or not n or not b.shape[1] or a.shape != (n, n) or b.shape[0] != n:
        raise ValueError("expected square a and a nonempty matrix b with matching rows")
    if canonical_dtype(b).kind not in "fc":
        raise TypeError("b must have floating or complex entries")
    b = kernels.astype(b, dtype=working_precision(a, b))
    limits = Limits() if limits is None else limits
    rules = default_rules if rules is None else rules
    if method is not None and not isinstance(method, ADI):
        raise TypeError("method must be ADI or None")
    if method is not None:
        if not continuous or method.shifts is not None or method.bounds is not None or method.atol:
            raise ValueError(
                "Gramian ADI requires continuous dynamics, unit shifts and relative tolerance"
            )
        if method.rtol is not None:
            if rtol is not None:
                raise ValueError("specify rtol once")
            rtol = method.rtol
        if method.max_iterations is not None:
            if max_iterations != 100 and max_iterations != method.max_iterations:
                raise ValueError("specify max_iterations once")
            max_iterations = method.max_iterations
    direct = method is None and isinstance(a, Dense)
    if inner_method is not None and (
        not isinstance(inner_method, Method) or direct or not continuous
    ):
        raise ValueError("inner_method must be a Structax method for shifted ADI solves")
    rtol = default_rtol(b.dtype, 2 * n) if rtol is None else rtol
    if not isfinite(rtol) or rtol < 0 or index(max_iterations) < 0:
        raise ValueError("rtol and max_iterations must be finite and nonnegative")
    finite_forcing = xp.all(xp.isfinite(b))
    b = xp.where(finite_forcing, b, xp.zeros_like(b))
    # Scale before any Gram product or squared norm, including Krylov updates.
    # Holding the units fixed in AD preserves the derivative by homogeneity.
    amplitude = _stop(entry_scale(b))
    amplitude = xp.where(amplitude > 0, amplitude, 1)
    b = b / amplitude
    rhs = _norm(_adjoint(b) @ b)
    tolerance = rtol * rhs
    if direct:
        formed = execute_results(dense_entries(a), limits=limits, rules=rules)
        dtype = xp.result_type(formed.value.dtype, b.dtype)
        z, status, gap = _direct_factor(
            xp.astype(formed.value, dtype), xp.astype(b, dtype), continuous
        )
        status = xp.maximum(status, formed.status)
        iterations = 0
    else:
        z, status, gap, iterations = _iterative_factor(
            a, b, continuous, max_iterations, tolerance, limits, rules, inner_method
        )
    if z.shape[1]:
        residual, code = _factor_residual(a, b, _stop(z), continuous, limits, rules)
        status = xp.maximum(status, code)
    else:
        residual = rhs
    status = xp.maximum(status, xp.where(residual <= tolerance, 0, int(Status.NOT_CONVERGED)))
    z = z * amplitude
    finite = finite_forcing & xp.isfinite(residual) & xp.isfinite(rhs) & xp.all(xp.isfinite(z))
    status = xp.maximum(status, xp.where(finite, 0, int(Status.UNRESOLVED)))
    value = xp.where(status == 0, z, float("nan"))

    return Result(
        value,
        status,
        Diagnostics(
            residual_norm=(residual * amplitude) * amplitude,
            rhs_norm=(rhs * amplitude) * amplitude,
            iterations=iterations,
            stability_margin=gap,
            origin="solve_lyapunov_factor",
        ),
    )


@dataclass(frozen=True)
class FiniteHorizonLQR(Structured):
    """The solution of a finite-horizon LQR problem over T stages.

    Attributes:
        value_matrices: The value-function Hessians P[t], of shape ``(T + 1, n, n)``.
        value_vectors: The value-function gradients p[t], of shape ``(T + 1, n)``.
        gains: The feedback gains K[t], of shape ``(T, m, n)``.
        offsets: The feedforward offsets k[t], of shape ``(T, m)``.
        states: The optimal states, of shape ``(T + 1, n)``, when `x0` was given.
        controls: The optimal controls, of shape ``(T, m)``, when `x0` was given.
        cost: The optimal total cost, when `x0` was given.
    """

    value_matrices: Any
    value_vectors: Any
    gains: Any
    offsets: Any
    states: Any
    controls: Any
    cost: Any


register_kinds(FiniteHorizonLQR)


@domain_function
def finite_horizon_lqr(
    a,
    b,
    q,
    r,
    *,
    terminal_q=None,
    cross_cost=None,
    linear_state=None,
    linear_control=None,
    terminal_linear=None,
    offset=None,
    x0=None,
    horizon=None,
    limits=None,
    rules=None,
) -> Result[FiniteHorizonLQR]:
    """Minimize a finite-horizon quadratic cost with affine dynamics and costs.

    The stage cost is xᴴqx + uᴴru + 2 Re(xᴴsu + linear_stateᴴx + linear_controlᴴu).
    Dynamics are x[t+1] = a[t] x[t] + b[t] u[t] + offset[t]. Stage arrays may
    be constant or vary over a common horizon (default one for constant inputs).
    The terminal quadratic defaults to the final q and terminal_linear to zero.
    The optimal policy is u[t] = −K[t] x[t] − k[t]. Each minimizing step uses
    `Structax.ControlGramians.bellman_minimum`.

    Args:
        a: The state matrix, ``(n, n)`` or ``(T, n, n)``.
        b: The input matrix, ``(n, m)`` or ``(T, n, m)``.
        q: The state weight, ``(n, n)`` or ``(T, n, n)``.
        r: The control weight, ``(m, m)`` or ``(T, m, m)``.
        terminal_q: The terminal state weight, ``(n, n)``.
        cross_cost: The cross weight, ``(n, m)`` or ``(T, n, m)``.
        linear_state: The linear state cost, ``(n,)`` or ``(T, n)``.
        linear_control: The linear control cost, ``(m,)`` or ``(T, m)``.
        terminal_linear: The linear terminal cost, ``(n,)``.
        offset: The dynamics offset, ``(n,)`` or ``(T, n)``.
        x0: An initial state, to also return the optimal trajectory and its cost.
        horizon: The number of stages T, when every stage array is constant.
        limits: Resource limits for the constituent plans.
        rules: The rules the constituent plans may use.

    Returns:
        A `FiniteHorizonLQR`, or its checked `Result` with `.results(...)`.
    """
    values = (
        a,
        b,
        q,
        r,
        terminal_q,
        cross_cost,
        linear_state,
        linear_control,
        terminal_linear,
        offset,
        x0,
    )
    if backend_of(*values).name == "jax":
        import jax.numpy as jnp

        values = tuple(None if v is None else jnp.asarray(v) for v in values)
    (
        a,
        b,
        q,
        r,
        terminal_q,
        cross_cost,
        linear_state,
        linear_control,
        terminal_linear,
        offset,
        x0,
    ) = values
    xp = array_namespace(*(v for v in values if v is not None))
    if b.ndim not in (2, 3):
        raise ValueError("b must be a matrix or a sequence of matrices")
    n, m = b.shape[-2:]
    if not n or not m or any(canonical_dtype(v).kind not in "fc" for v in values if v is not None):
        raise ValueError("LQR requires nonempty state and control dimensions and inexact arrays")
    dtype = xp.result_type(*(v.dtype for v in values if v is not None))
    specs = (
        (a, (n, n)),
        (b, (n, m)),
        (q, (n, n)),
        (r, (m, m)),
        (cross_cost, (n, m)),
        (linear_state, (n,)),
        (linear_control, (m,)),
        (offset, (n,)),
    )
    times = [v.shape[0] for v, shape in specs if v is not None and v.ndim == len(shape) + 1]
    T = index(horizon) if horizon is not None else next(iter(times), 1)
    if T <= 0 or any(t != T for t in times):
        raise ValueError("expected a positive common horizon")

    def stages(v, shape):
        if v is None:
            v = xp.zeros(shape, dtype=dtype, device=getattr(a, "device", None))
        v = xp.astype(v, dtype)
        if v.shape not in (shape, (T, *shape)):
            raise ValueError(f"expected {shape} or {(T, *shape)}, got {v.shape}")
        return xp.broadcast_to(v, (T, *shape))

    a, b, weights, controls, cross_cost, linear_state, linear_control, c = (
        stages(v, shape) for v, shape in specs
    )
    terminal_p = (
        xp.zeros_like(c[0]) if terminal_linear is None else xp.astype(terminal_linear, dtype)
    )
    terminal = weights[-1] if terminal_q is None else xp.astype(terminal_q, dtype)
    if (
        terminal.shape != (n, n)
        or terminal_p.shape != (n,)
        or (x0 is not None and x0.shape != (n,))
    ):
        raise ValueError("expected terminal_q (n,n), terminal_linear (n,) and x0 (n,)")
    eps = default_rtol(dtype, max(n, m))
    limits = Limits() if limits is None else limits
    rules = default_rules if rules is None else rules

    def hermitian_status(v):
        close = _norm(v - _adjoint(v)) <= eps * _norm(v)
        return xp.where(
            xp.all(xp.isfinite(v)), xp.where(close, 0, int(Status.VIOLATED)), int(Status.UNRESOLVED)
        )

    def backward(carry, row):
        p_next, linear = carry
        at, bt, qt, rt, st, q_linear, r_linear, drift_offset = row
        drift = p_next @ drift_offset + linear
        hessian = rt + _adjoint(bt) @ p_next @ bt
        cross = _adjoint(bt) @ p_next @ at + _adjoint(st)
        load = xp.concat((cross, (_adjoint(bt) @ drift + r_linear)[:, None]), axis=1)
        code = pd_status(_stop(hessian), positive=True)
        safe = xp.where(code == 0, hessian, _unit(hessian))
        answer = _checked_solve(safe, load, limits, rules)
        policy = answer.value
        code = xp.maximum(code, xp.max(answer.status))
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
            - _adjoint(mixed)
            + _adjoint(gain) @ rt @ gain
            + _adjoint(closed) @ p_next @ closed
        )
        value = (value + _adjoint(value)) / 2
        linear = q_linear + _adjoint(closed) @ drift - _adjoint(gain) @ r_linear
        code = xp.maximum(code, xp.maximum(hermitian_status(qt), hermitian_status(rt)))
        return (value, linear), (value, linear, gain, offset, code, error)

    _, (P, p, K, k, codes, errors) = time_scan(
        backward,
        (terminal, terminal_p),
        (a, b, weights, controls, cross_cost, linear_state, linear_control, c),
        reverse=True,
    )
    P = xp.concat((P, terminal[None]))
    p = xp.concat((p, terminal_p[None]))
    status = xp.maximum(xp.max(codes), hermitian_status(terminal))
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
            + 2
            * (
                quadratic(x[:-1], cross_cost, u)
                + inner(linear_state, x[:-1])
                + inner(linear_control, u)
            )
            + quadratic(x[-1], terminal, x[-1])
            + 2 * inner(terminal_p, x[-1])
        )
    value = FiniteHorizonLQR(P, p, K, k, x, u, cost)
    finite = xp.all(xp.stack([xp.all(xp.isfinite(v)) for v in array_leaves(value)]))
    status = xp.maximum(status, xp.where(finite & (error <= eps), 0, int(Status.UNRESOLVED)))
    value = map_leaves(value, lambda _, v: xp.where(status == 0, v, float("nan")))

    return Result(value, status, Diagnostics(backward_error=error, origin="finite_horizon_lqr"))


__all__ = [
    "solve_continuous_are",
    "solve_discrete_are",
    "solve_lyapunov_factor",
    "finite_horizon_lqr",
    "FiniteHorizonLQR",
]
