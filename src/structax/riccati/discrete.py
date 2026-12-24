"""Discrete-time algebraic Riccati equation."""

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
    return r + _adjoint(b) @ x @ b, _adjoint(b) @ x @ a


def _equation(x, a, b, q, gain):
    return x - _adjoint(a) @ x @ a + _adjoint(a) @ x @ b @ gain - q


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
    derivative_method: Method | Literal["direct"] | None = None,
    derivative_rtol: float | None = None,
    rules: Rules | None = None,
    limits: Limits | None = None,
    verify_residuals: bool = True,
) -> Result[Any]:
    """Solve X = AᴴXA − AᴴXB(R + BᴴXB)⁻¹BᴴXA + Q by Newton iteration.

    The input, differentiation and residual contracts are those of `solve_continuous_are`.
    Stability means every eigenvalue of A − B(R + BᴴXB)⁻¹BᴴXA lies strictly
    inside the unit disk. The Newton and implicit tangent equations are Stein
    equations. A nonzero stabilizing ``x0`` is required when A is unstable.
    """
    verify_residuals = strict_bool(verify_residuals)
    return _solve(
        a,
        b,
        q,
        r,
        discrete=True,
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
