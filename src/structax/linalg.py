"""Matrix functions, subspaces and specialized linear algebra queries."""

# Initialize operators before importing methods or queries.
from .operators import null_space, orth_complement, polar

# isort: split
from .functions.compatible import compatible_solve
from .functions.matrix_functions import (
    PartialFraction,
    chebyshev_action,
    chebyshev_actions,
    coshm,
    cosm,
    fractional_matrix_power,
    inv_sqrtm,
    logm,
    matrix_function,
    phi_action,
    rational_action,
    rational_residuals,
    sinhm,
    sinm,
    sqrtm,
    tanhm,
)
from .functions.pencils import generalized_eigenpairs, generalized_schur
from .functions.singular_values import singular_value_function
from .functions.spectral import krylov_projection, spectral_projector
from .functions.subspaces import principal_angles
from .queries import (
    cond,
    constrained_solve,
    dense_entries,
    det_polynomial,
    entries,
    inertia,
    log_pdet,
    rcond,
    restricted_logdet,
    shifted_solves,
    sqrt_factor,
)

__all__ = [
    "null_space",
    "orth_complement",
    "polar",
    "logm",
    "sqrtm",
    "inv_sqrtm",
    "fractional_matrix_power",
    "sinm",
    "cosm",
    "sinhm",
    "coshm",
    "tanhm",
    "matrix_function",
    "singular_value_function",
    "spectral_projector",
    "compatible_solve",
    "constrained_solve",
    "shifted_solves",
    "dense_entries",
    "entries",
    "cond",
    "rcond",
    "log_pdet",
    "restricted_logdet",
    "det_polynomial",
    "inertia",
    "sqrt_factor",
    "generalized_schur",
    "generalized_eigenpairs",
    "principal_angles",
    "krylov_projection",
    "phi_action",
    "chebyshev_action",
    "chebyshev_actions",
    "rational_action",
    "rational_residuals",
    "PartialFraction",
]


def __dir__() -> list[str]:
    return sorted(__all__)
