"""Matrix functions, spectral decompositions and their rule collections."""

from ..kernels import Kernels
from ..methods import Arnoldi as Arnoldi
from ..methods import LanczosFunction as LanczosFunction
from ..methods import TaylorExp as TaylorExp
from ..operators.builders import polar as polar
from ..rules.codecs import Codecs
from . import (
    compatible,
    determinant,
    kronecker_exponential,
    matrix_functions,
    pencil_derivatives,
    pencils,
    polar_wy,
    positivity,
    probing,
    spectral,
    subspaces,
)
from .compatible import compatible_solve as compatible_solve
from .matrix_functions import (
    ChebyshevAction,
    PhiAction,
    RationalAction,
    RationalResiduals,
    taylor_exp_action,
)
from .matrix_functions import PartialFraction as PartialFraction
from .matrix_functions import chebyshev_action as chebyshev_action
from .matrix_functions import chebyshev_actions as chebyshev_actions
from .matrix_functions import coshm as coshm
from .matrix_functions import cosm as cosm
from .matrix_functions import expm as expm
from .matrix_functions import fractional_matrix_power as fractional_matrix_power
from .matrix_functions import inv_sqrtm as inv_sqrtm
from .matrix_functions import logm as logm
from .matrix_functions import matrix_function as matrix_function
from .matrix_functions import phi_action as phi_action
from .matrix_functions import rational_action as rational_action
from .matrix_functions import rational_residuals as rational_residuals
from .matrix_functions import sinhm as sinhm
from .matrix_functions import sinm as sinm
from .matrix_functions import sqrtm as sqrtm
from .matrix_functions import tanhm as tanhm
from .matrix_functions.chebyshev import KERNELS as chebyshev_kernels
from .matrix_functions.taylor import KERNELS as taylor_kernels
from .pencils import KERNELS as pencils_kernels
from .pencils import generalized_eigenpairs as generalized_eigenpairs
from .pencils import generalized_schur as generalized_schur
from .singular_values import singular_value_function as singular_value_function
from .spectral import (
    Eigenpairs,
    KrylovProjection,
    MetricEigenvalues,
    PencilEigenpairs,
    PencilEigenvalues,
    SingularTriplets,
)
from .spectral import eigenpairs as eigenpairs
from .spectral import eigvals as eigvals
from .spectral import krylov_projection as krylov_projection
from .spectral import singular_triplets as singular_triplets
from .spectral import spectral_projector as spectral_projector
from .spectral.definite_pencils import KERNELS as definite_pencils_kernels
from .spectral.krylov import KERNELS as spectral_kernels
from .spectral.queries import _Pencil
from .subspaces import principal_angles as principal_angles

rules = (
    *spectral.rules,
    *subspaces.rules,
    *matrix_functions.rules,
    *compatible.rules,
    *pencils.rules,
    *pencil_derivatives.rules,
)

__all__ = [
    "expm",
    "logm",
    "sqrtm",
    "inv_sqrtm",
    "fractional_matrix_power",
    "matrix_function",
    "singular_value_function",
    "polar",
    "ChebyshevAction",
    "Eigenpairs",
    "KrylovProjection",
    "PhiAction",
    "RationalAction",
    "RationalResiduals",
    "SingularTriplets",
    "matrix_functions",
    "spectral",
    "taylor_exp_action",
]


RULES = (
    *rules,
    *probing.rules,
    *polar_wy.rules,
    *kronecker_exponential.rules,
    determinant.logabsdet_exp,
    positivity.positive_hermitian_function,
    positivity.positive_definite_function,
)
KERNELS = Kernels.compose(
    chebyshev_kernels, taylor_kernels, definite_pencils_kernels, spectral_kernels, pencils_kernels
)
CODECS = Codecs(
    plan_types=(
        ChebyshevAction,
        PhiAction,
        RationalAction,
        RationalResiduals,
        Eigenpairs,
        KrylovProjection,
        SingularTriplets,
        compatible.CompatibleSolve,
        pencils.GeneralizedSchur,
        MetricEigenvalues,
        PencilEigenpairs,
        PencilEigenvalues,
        _Pencil,
        spectral.RitzBasis,
        spectral.RitzEvidence,
        subspaces.PrincipalAngles,
    )
)
