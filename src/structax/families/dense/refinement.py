"""Mixed precision refinement for a stored real SPD coefficient."""

from ... import kernels as k
from ...checks import within_tolerance
from ...errors import Unsupported
from ...ir import guard, require
from ...ir.retained import RetainedInverse
from ...methods import IterativeRefinement, iteration_tolerance
from ...operators import Dense
from ...properties import positive_definite
from ...queries import Apply, promoted_working_dtype, working_precision
from ...result import Status
from ...rules.core import reduction, variation


def _substitute(lower, rhs):
    y = k.solve_triangular(lower, k.astype(rhs, dtype=lower.dtype), lower=True)
    x = k.solve_triangular(lower, y, lower=True, orientation="adjoint")
    return k.astype(x, dtype=rhs.dtype)


_inverse = RetainedInverse(_substitute, ("lower",))


def _correct(solve, matrix, rhs, corrections):
    result = solve(rhs)
    for _ in range(corrections):
        result = result + solve(rhs - matrix @ result)
    return result


@reduction(
    Apply,
    method=IterativeRefinement,
    when=positive_definite,
    batchable=True,
    guarantee="numerical",
    proof="Structax.KrylovSolvers.chebyshev_residual_identity",
    reference="Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., ch. 12",
)
def refine(a: Dense, vector, method: IterativeRefinement):
    """Use widened residuals and one retained Cholesky factor for every correction."""
    if a.dtype.kind != "f" or vector.dtype.kind != "f":
        raise Unsupported("Refinement requires real floating point data")
    matrix = a.in_orientation(a.matrix)
    lower = k.cholesky(k.astype(matrix, dtype=method.factor_dtype))
    solve = _inverse.retain(guard(lower, require(k.all(k.isfinite(lower)))))
    working = working_precision(a, vector)
    dtype = promoted_working_dtype(working, method.residual_dtype)
    matrix = k.astype(matrix, dtype=dtype)
    rhs = k.astype(vector, dtype=dtype)
    x = _correct(solve, matrix, rhs, method.corrections)
    valid = require(
        within_tolerance(matrix @ x, rhs, iteration_tolerance(method, dtype), method.atol),
        Status.NOT_CONVERGED,
        per_column=True,
    )
    return guard(k.astype(x, dtype=working), valid)


@variation(Apply, producers=(refine,), theorem="Structax.Derivatives.apply_variation")
def refinement_change(query, value, delta, *, held):
    """Solve A dx = db - dA x without differentiating rounding or Cholesky."""
    a = query.operator.operand
    da = delta.operator.operand
    dtype = promoted_working_dtype(value.dtype, query.method.residual_dtype)
    matrix = k.astype(a.in_orientation(a.matrix), dtype=dtype)
    change = k.astype(da.in_orientation(da.matrix), dtype=dtype)
    rhs = k.astype(delta.vector, dtype=dtype) - change @ k.astype(value, dtype=dtype)
    return _correct(_inverse.bind(held), matrix, rhs, query.method.corrections)


rules = (refine, refinement_change)
