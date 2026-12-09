"""Matrix functions, spectral decompositions and their rule collections."""

from ..methods import Arnoldi as Arnoldi
from ..methods import LanczosFunction as LanczosFunction
from ..methods import TaylorExp as TaylorExp
from . import compatible, matrix_functions, pencils, spectral, subspaces
from .compatible import compatible_solve as compatible_solve
from .matrix_functions import (
    ChebyshevAction,
    PhiAction,
    taylor_exp_action,
)
from .matrix_functions import chebyshev_action as chebyshev_action
from .matrix_functions import chebyshev_actions as chebyshev_actions
from .matrix_functions import coshm as coshm
from .matrix_functions import cosm as cosm
from .matrix_functions import inv_sqrtm as inv_sqrtm
from .matrix_functions import matrix_function as matrix_function
from .matrix_functions import phi_action as phi_action
from .matrix_functions import sinhm as sinhm
from .matrix_functions import sinm as sinm
from .matrix_functions import tanhm as tanhm
from .pencils import generalized_schur as generalized_schur
from .pencils import pencil_eigenpairs as pencil_eigenpairs
from .polar import singular_value_function as singular_value_function
from .spectral import (
    Eigenpairs,
    KrylovProjection,
    SingularTriplets,
)
from .spectral import eigenpairs as eigenpairs
from .spectral import krylov_projection as krylov_projection
from .spectral import singular_triplets as singular_triplets
from .subspaces import principal_angles as principal_angles

# The registry imports the spectral query rules as a group.
spectral.rules += subspaces.rules
rules = (*spectral.rules, *matrix_functions.rules, *compatible.rules, *pencils.rules)

__all__ = [
    "ChebyshevAction",
    "Eigenpairs",
    "KrylovProjection",
    "PhiAction",
    "SingularTriplets",
    "matrix_functions",
    "spectral",
    "taylor_exp_action",
]
