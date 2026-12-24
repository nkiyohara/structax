"""Continuous-time algebraic Riccati equation."""

from __future__ import annotations

from typing import Any, Literal

from .._domain import adjoint as _adjoint
from ..api.domain_functions import domain_function
from ..limits import Limits, strict_bool
from ..methods import Method
from ..result import Result
from ..rules import Rules
from .are import _solve


def _feedback_system(x, a, b, r):
    return r, _adjoint(b) @ x


def _equation(x, a, b, q, gain):
    return _adjoint(a) @ x + x @ a - x @ b @ gain + q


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
    derivative_method: Method | Literal["direct"] | None = None,
    derivative_rtol: float | None = None,
    rules: Rules | None = None,
    limits: Limits | None = None,
    verify_residuals: bool = True,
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
    verify_residuals = strict_bool(verify_residuals)
    return _solve(
        a,
        b,
        q,
        r,
        discrete=False,
        feedback_system=_feedback_system,
        equation=_equation,
        x0=x0,
        rtol=rtol,
        atol=atol,
        max_iterations=max_iterations,
        stability_margin=stability_margin,
        derivative_method=derivative_method,
        derivative_rtol=derivative_rtol,
        limits=limits,
        verify_residuals=verify_residuals,
        rules=rules,
    )
