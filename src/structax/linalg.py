"""Matrix functions, subspaces and specialized linear algebra queries."""

# Initialize operators before importing methods or queries.
from .operators import null_space, orth_complement, polar

# isort: split
from .functions import (
    PartialFraction,
    chebyshev_action,
    chebyshev_actions,
    compatible_solve,
    coshm,
    cosm,
    fractional_matrix_power,
    generalized_eigenpairs,
    generalized_schur,
    inv_sqrtm,
    krylov_projection,
    logm,
    matrix_function,
    phi_action,
    principal_angles,
    rational_action,
    rational_residuals,
    singular_value_function,
    sinhm,
    sinm,
    spectral_projector,
    sqrtm,
    tanhm,
)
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
