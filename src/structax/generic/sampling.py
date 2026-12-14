"""Sampling from a precision operator through a checked solve."""

from typing import Any

from .. import checks, methods
from ..errors import Unsupported
from ..ir import ask, guard, require
from ..ir.trace import current
from ..methods import Method
from ..operators import Inverse
from ..properties import positive_definite
from ..queries import Sample, apply, sample, solve, working_precision
from ..result import Status
from ..rules.core import reduction
from ..rules.forwarding import as_original


@reduction(
    Sample,
    when=positive_definite,
    method=Method,
    # The reduction is an identity. A delegated iteration carries its own guarantee.
    guarantee="exact",
    proof="Structax.SamplingLsq.perturb_and_map",
    reference="G. Papandreou and A. L. Yuille, Gaussian Sampling by Local Perturbations (2010)",
)
def sample_precision(a: Inverse, key: Any, num_samples: int | None, method: Method | None) -> Any:
    """If b has covariance P, then x = P⁻¹ b has covariance P⁻¹ for positive definite P."""
    if key is None:
        raise Unsupported("a sample needs a random key")
    if method is not None and not (hasattr(method, "rtol") and hasattr(method, "atol")):
        raise Unsupported("a precision sample needs a solve method with a residual tolerance")
    precision = a.operand
    rhs = ask(sample(precision, key, num_samples=num_samples))
    result = ask(solve(precision, rhs, method=method))
    if method is None and not current().verify_residuals:
        return as_original(result, working_precision(a))
    try:
        product = precision.matvec(result)
    except Unsupported:
        product = ask(apply(precision, result))
    if method is None:
        error = checks.backward_error(product, result, rhs, precision.norm_bounds().lower)
        valid = require(error <= checks.solve_tolerance(precision.shape[0], result.dtype))
    else:
        rtol = methods.iteration_tolerance(method, result.dtype)
        valid = require(
            checks.within_tolerance(product, rhs, rtol, method.atol), Status.NOT_CONVERGED
        )
    return guard(as_original(result, working_precision(a)), valid)


rules = (sample_precision,)
