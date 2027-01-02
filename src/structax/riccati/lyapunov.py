"""Low-rank Lyapunov and Stein solutions with residual and stability checks."""

from __future__ import annotations

from math import isfinite
from operator import index
from typing import Any

import numpy as np
from array_api_compat import array_namespace

from .. import kernels
from .._domain import adjoint as _adjoint
from .._domain import default_rtol, entry_scale, guard_derivatives
from .._domain import stop_gradient as _stop
from ..api import results as execute_results
from ..api.defaults import default_rules
from ..api.domain_functions import domain_function
from ..backends import array_dtype, backend_of, canonical_dtype
from ..fields import array_leaves
from ..limits import Limits, strict_bool
from ..methods import ADI, Method
from ..operators import Dense, Operator, identity
from ..queries import apply, dense_entries, working_precision
from ..queries import solve as linear_solve
from ..result import Diagnostics, Result, Status
from ..rules import Rules
from ._numerics import _norm, _scalar, _unit
from .schur import _direct_factor


def _valid_columns(result):
    """Keep failed columns out of products and their transposes."""
    xp = array_namespace(result.value)
    return xp.where(result.status == int(Status.OK), result.value, 0)


def _factor_residual(a, b, z, continuous, limits, rules, verify_residuals):
    """Frobenius residual in the thin QR basis of [AZ, Z, B]."""
    xp = array_namespace(b)
    action = execute_results(
        apply(a, z), limits=limits, verify_residuals=verify_residuals, rules=rules
    )
    az = _valid_columns(action)
    joint = xp.concat((az, z, b), axis=1)
    reduced = xp.linalg.qr(_stop(joint)).R
    r = z.shape[1]
    az, z, b = reduced[:, :r], reduced[:, r : 2 * r], reduced[:, 2 * r :]
    if continuous:
        term = az @ _adjoint(z)
        residual = term + _adjoint(term)
    else:
        residual = az @ _adjoint(az) - z @ _adjoint(z)
    code = xp.max(action.status)
    norm = _norm(residual + b @ _adjoint(b))
    return xp.where(code == int(Status.OK), norm, float("nan")), code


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


def _projected_factor(a, b, panel, continuous, limits, rules, verify_residuals):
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
    image = execute_results(
        apply(a, basis), limits=limits, verify_residuals=verify_residuals, rules=rules
    )
    reduced = _adjoint(basis) @ _valid_columns(image)
    dummy = _unit(reduced) * xp.astype(~mask, reduced.dtype)
    forcing = xp.concat((_adjoint(basis) @ xp.astype(b, basis.dtype), dummy), axis=1)
    factor, code, gap = _direct_factor(reduced - dummy / 2, forcing, continuous)
    return (
        basis @ factor,
        xp.maximum(code, xp.max(image.status)),
        gap,
        xp.sum(xp.astype(mask, xp.int32)),
    )


def _iterative_factor(
    a, b, continuous, max_iterations, tolerance, limits, rules, verify_residuals, inner_method
):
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
                verify_residuals=verify_residuals,
                rules=rules,
            )
            # A failed column still contributes its status below. Keep its
            # NaNs out of subsequent solves and the Krylov basis transpose.
            update = _valid_columns(step)
            block = 2**0.5 * update
            tail = tail + 2 * update
        else:
            block = tail
            step = execute_results(
                apply(a, tail), limits=limits, verify_residuals=verify_residuals, rules=rules
            )
            tail = _valid_columns(step)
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
        a, b, xp.concat(blocks, axis=1), continuous, limits, rules, verify_residuals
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
    max_iterations: int | None = None,
    rules: Rules | None = None,
    limits: Limits | None = None,
    verify_residuals: bool = True,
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
        method: ``stx.methods.ADI()`` to select low-rank ADI for a stored dense input.
        inner_method: The method for ADI's shifted solves.
        rtol: The relative residual tolerance.
        max_iterations: The largest number of ADI or Smith steps. Defaults to 100.
            Supply each of ``rtol`` and ``max_iterations`` at most once across
            this function and the ADI method. The Gramian accepts only zero ``atol``.
        limits: Resource limits for the constituent linear solves, not the total
            iteration cost.
        rules: The rules the constituent plans may use.

    Returns:
        The n × r factor Z, or its checked `Result` with `.results(...)`.
    """
    verify_residuals = strict_bool(verify_residuals)
    if not isinstance(a, Operator):
        raise TypeError("a must be a Structax operator")
    b = backend_of(a, b).asarray(b)
    xp = array_namespace(b)
    n = a.shape[0]
    if len(b.shape) != 2 or not n or not b.shape[1] or a.shape != (n, n) or b.shape[0] != n:
        raise ValueError("expected square a and a nonempty matrix b with matching rows")
    if array_dtype(b).kind not in "fc":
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
            if max_iterations is not None:
                raise ValueError("specify max_iterations once")
            max_iterations = method.max_iterations
    if max_iterations is None:
        max_iterations = 100
    direct = method is None and isinstance(a, Dense)
    if inner_method is not None and (
        not isinstance(inner_method, Method) or direct or not continuous
    ):
        raise ValueError("inner_method must be a Structax method for shifted ADI solves")
    rtol = default_rtol(b.dtype, 2 * n) if rtol is None else rtol
    if not isfinite(rtol) or rtol < 0 or index(max_iterations) < 0:
        raise ValueError("rtol and max_iterations must be finite and nonnegative")
    forcing = b
    finite_forcing = xp.all(xp.isfinite(b))
    b = xp.where(finite_forcing, b, xp.zeros_like(b))
    # Scale before any Gram product or squared norm, including Krylov updates.
    # Holding the units fixed in AD preserves the derivative by homogeneity.
    amplitude = _stop(entry_scale(b))
    amplitude = xp.where(amplitude > 0, amplitude, 1)
    b = b / amplitude
    rhs = _norm(_adjoint(b) @ b)
    tolerance = rtol * rhs
    dynamics = None
    if direct:
        formed = execute_results(
            dense_entries(a), limits=limits, verify_residuals=verify_residuals, rules=rules
        )
        dtype = xp.result_type(formed.value.dtype, b.dtype)
        dynamics = xp.astype(formed.value, dtype)
        z, status, gap = _direct_factor(dynamics, xp.astype(b, dtype), continuous)
        status = xp.maximum(status, formed.status)
        iterations = 0
    else:
        z, status, gap, iterations = _iterative_factor(
            a,
            b,
            continuous,
            max_iterations,
            tolerance,
            limits,
            rules,
            verify_residuals,
            inner_method,
        )
    if z.shape[1]:
        residual, code = _factor_residual(
            a, b, _stop(z), continuous, limits, rules, verify_residuals
        )
        status = xp.maximum(status, code)
    else:
        residual = rhs
    status = xp.maximum(status, xp.where(residual <= tolerance, 0, int(Status.NOT_CONVERGED)))
    z = z * amplitude
    finite = finite_forcing & xp.isfinite(residual) & xp.isfinite(rhs) & xp.all(xp.isfinite(z))
    status = xp.maximum(status, xp.where(finite, 0, int(Status.UNRESOLVED)))
    value = xp.where(status == 0, z, float("nan"))
    # The value mask sends zero through the solve even for an active failure.
    # Connect the original forcing and all differentiable operator inputs.
    sources = (dynamics,) if dynamics is not None else array_leaves(a)
    sources = tuple(x for x in sources if array_dtype(x).kind in "fc")
    value = guard_derivatives(value, status == int(Status.OK), (*sources, forcing))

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
        _masked=True,
    )
