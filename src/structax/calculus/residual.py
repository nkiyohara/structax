"""Evaluate the defining operator independently of a candidate solve."""

from typing import Any

from .. import kernels
from ..algebra import TensorNetwork
from ..checks import backward_error, solve_tolerance
from ..errors import Unsupported
from ..ir import ask, guard, require
from ..ir.trace import current
from ..operators import Inverse, Operator
from ..planner.internal_queries import ResidualAction
from ..queries import apply
from ..rules.core import reduction

Array = Any


@reduction(ResidualAction, proof="Structax.Closure.apply_leaf")
def original_action(a: Operator, vector: Array) -> Array:
    """Apply the original expression by definition, solving its inverse parts separately."""

    def image(part, x):
        if isinstance(part, TensorNetwork) and not part._entrywise_operands:
            if part is a:
                raise Unsupported("the original tensor coefficient needs a wire contraction")
            return ask(
                ResidualAction(operator=part, vector=x), per_column=x.shape[1:] == vector.shape[1:]
            )
        if part.composite_action:
            return part.action(x, image)
        try:
            return part.matvec(x)
        except Unsupported:
            pass

        aligned = x.shape[1:] == vector.shape[1:]
        value = ask(apply(part, x), per_column=aligned)
        if isinstance(part, Inverse) and current().verify_residuals:
            inner = part.operand
            restored = image(inner, value)
            error = backward_error(restored, value, x, inner.norm_bounds().lower)
            holds = error <= solve_tolerance(max(inner.shape, key=int), value.dtype)
            status = require(holds if aligned else kernels.all(holds), per_column=aligned)
            value = guard(value, status)
        return value

    # The complete coefficient must be evaluated independently of its factorization.
    if isinstance(a, Inverse) or isinstance(a, TensorNetwork) or a.composite_action:
        return image(a, vector)
    return a.matvec(vector)
