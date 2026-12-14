"""Lyapunov Gramian factors, finite-horizon LQR and algebraic Riccati equations.

- `solve_continuous_are` and `solve_discrete_are` solve algebraic Riccati equations
  by Newton iteration, with implicit first derivatives.
- `solve_lyapunov_factor` returns a factor Z of the solution P = Z Zᴴ of a Lyapunov or
  Stein equation with low-rank right-hand side.
- `finite_horizon_lqr` solves a finite-horizon linear-quadratic problem with affine
  dynamics and costs, returning a `FiniteHorizonLQR`.
"""

from .continuous import solve_continuous_are
from .discrete import solve_discrete_are
from .lqr import FiniteHorizonLQR, finite_horizon_lqr
from .lyapunov import solve_lyapunov_factor

__all__ = [
    "solve_continuous_are",
    "solve_discrete_are",
    "solve_lyapunov_factor",
    "finite_horizon_lqr",
    "FiniteHorizonLQR",
]
