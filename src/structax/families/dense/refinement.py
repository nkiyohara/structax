"""Mixed precision refinement for a stored real SPD coefficient."""

from ... import kernels as k
from ...calculus.derivatives import apply_pullback
from ...calculus.tangents import apply_tangent
from ...checks import within_tolerance
from ...errors import Unsupported
from ...ir import guard, require
from ...ir.retained import RetainedInverse
from ...methods import IterativeRefinement, iteration_tolerance
from ...operators import Dense
from ...properties import positive_definite
from ...queries import Apply, promoted_working_dtype, working_precision
from ...result import Status
from ...rules.core import Pullback, pullback, reduction, tangent


def _substitute(lower, rhs):
    y = k.solve_triangular(lower, k.astype(rhs, dtype=lower.dtype), lower=True)
    x = k.solve_triangular(lower, y, lower=True, orientation="adjoint")
    return k.astype(x, dtype=rhs.dtype)


_inverse = RetainedInverse(_substitute, ("lower",))


def _checked_solve(solve, matrix, rhs, method):
    """Check each solve against its own equation, including derivative right-hand sides."""
    result = solve(rhs)
    for _ in range(method.corrections):
        result = result + solve(rhs - matrix @ result)
    valid = require(
        within_tolerance(matrix @ result, rhs, iteration_tolerance(method, rhs.dtype), method.atol),
        Status.NOT_CONVERGED,
        per_column=True,
    )
    return guard(result, valid)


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
    return k.astype(_checked_solve(solve, matrix, rhs, method), dtype=working)


@tangent(
    Apply,
    specializes=apply_tangent,
    producers=(refine,),
    proof="Structax.Derivatives.apply_variation",
    derivative_kind="surrogate",
)
def refinement_change(query, value, d, *, held):
    """Solve A dx = db - dA x without differentiating rounding or Cholesky."""
    a = query.operator.operand
    dtype = promoted_working_dtype(value.dtype, query.method.residual_dtype)
    matrix = k.astype(a.in_orientation(a.matrix), dtype=dtype)
    db = d.direction(query.vector)
    rhs = k.zeros(value.shape, dtype=dtype, like=value) if db is None else k.astype(db, dtype=dtype)
    da = d.direction(a.matrix)
    if da is not None:
        change = k.astype(a.in_orientation(da), dtype=dtype)
        rhs = rhs - change @ k.astype(value, dtype=dtype)
    return _checked_solve(_inverse.bind(held), matrix, rhs, query.method)


@pullback(
    Apply,
    specializes=apply_pullback,
    producers=(refine,),
    proof="Structax.Derivatives.apply_pullback",
    derivative_kind="surrogate",
)
def refinement_pullback(query, value, cotangent, *, held):
    """Solve the adjoint equation and check convergence for each cotangent column."""
    a = query.operator.operand
    dtype = promoted_working_dtype(value.dtype, query.method.residual_dtype)
    matrix = k.astype(a.in_orientation(a.matrix), dtype=dtype)
    rhs = k.astype(cotangent, dtype=dtype)
    dual = _checked_solve(_inverse.bind(held), matrix.T, rhs, query.method)

    def scalar(operator):
        da = operator.operand
        change = k.astype(da.in_orientation(da.matrix), dtype=dtype)
        return -k.sum(dual * (change @ k.astype(value, dtype=dtype)))

    return Pullback({"vector": dual}, scalar)


rules = (refine, refinement_change, refinement_pullback)
