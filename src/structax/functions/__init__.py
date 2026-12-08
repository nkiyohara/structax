"""Matrix functions, spectral decompositions and their rule collections."""

from ..methods import Arnoldi, LanczosFunction, TaylorExp
from . import matrix_functions, spectral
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
from .spectral import (
    Eigenpairs,
    KrylovProjection,
    SingularTriplets,
    eigenpairs,
    krylov_projection,
    singular_triplets,
)

rules = (*matrix_functions.rules, *spectral.rules)

__all__ = [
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
    "cos",
    "cosh",
    "eigenpairs",
    "inv_sqrt",
    "krylov_projection",
    "matrix_functions",
    "phi_action",
    "rules",
    "scalar_function",
    "sin",
    "singular_triplets",
    "sinh",
    "spectral",
    "tanh",
    "taylor_exp_action",
]
