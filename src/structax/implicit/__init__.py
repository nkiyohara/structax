"""Roots, stationary points and accelerated fixed points with implicit derivatives.

`find_root`, `minimize` and `fixed_point` run an iteration forward and
differentiate its answer by the implicit function theorem: the derivative is one
planned linear solve with the Jacobian at the solution, so no iteration is
differentiated. `BFGS` and `LBFGS` name quasi-Newton solvers for `minimize`.
Call the function’s `.results(...)` method to retain status and diagnostics with the solution.
"""

from .fixed_points import fixed_point
from .minimization import minimize
from .quasi_newton import BFGS, LBFGS
from .roots import find_root

__all__ = ["find_root", "minimize", "fixed_point", "BFGS", "LBFGS"]
