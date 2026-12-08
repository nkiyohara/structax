"""Matrix functions, spectral decompositions and their rule collections."""

from ..methods import Arnoldi, LanczosFunction, TaylorExp
from ..operators import polar
from . import compatible, matrix_functions, pencils, spectral, subspaces
from .compatible import compatible_solve
from .matrix_functions import (
    ChebyshevPolynomial,
    PhiAction,
    chebyshev_poly,
    chebyshev_polys,
    cos,
    cosh,
    inv_sqrt,
    phi_action,
    scalar_function,
    sin,
    sinh,
    tanh,
    taylor_exp_action,
)
from .pencils import generalized_schur, pencil_eigenpairs
from .polar import singular_value_function
from .spectral import (
    Eigenpairs,
    KrylovProjection,
    SingularTriplets,
    eigenpairs,
    krylov_projection,
    singular_triplets,
)
from .subspaces import principal_angles

# The registry imports the spectral query rules as a group.
spectral.rules += subspaces.rules
rules = (*spectral.rules, *matrix_functions.rules, *compatible.rules, *pencils.rules)

__all__ = [
    "polar",
    "singular_value_function",
    "Arnoldi",
    "ChebyshevPolynomial",
    "Eigenpairs",
    "KrylovProjection",
    "LanczosFunction",
    "PhiAction",
    "SingularTriplets",
    "TaylorExp",
    "chebyshev_poly",
    "chebyshev_polys",
    "compatible_solve",
    "cos",
    "cosh",
    "eigenpairs",
    "generalized_schur",
    "inv_sqrt",
    "krylov_projection",
    "matrix_functions",
    "pencil_eigenpairs",
    "phi_action",
    "principal_angles",
    "rules",
    "scalar_function",
    "sin",
    "singular_triplets",
    "sinh",
    "spectral",
    "tanh",
    "taylor_exp_action",
]
