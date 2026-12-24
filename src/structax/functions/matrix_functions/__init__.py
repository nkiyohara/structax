"""Scalar matrix functions and their exact, differential and iterative rules.

Submodules depend on scalar definitions and shared Schur–Parlett operations;
this facade assembles the rule registry in its established order."""

from ...backends import register_kinds
from ...methods import ArnoldiFunction, LanczosFunction, TaylorExp
from .arnoldi import exp_action as exp_action
from .arnoldi import phi_actions as phi_actions
from .arnoldi import phi_sum as phi_sum
from .arnoldi import rules as arnoldi_rules
from .chebyshev import (
    ChebyshevAction,
    chebyshev_action,
    chebyshev_actions,
    chebyshev_pullback,
    chebyshev_stream,
    chebyshev_tangent,
    read_chebyshev,
    shared_chebyshev,
)
from .derivatives import (
    DALECKII_KREIN,
    FRECHET,
    _query_differentials,
    apply_function_variation,
    lanczos_function_pullback,
    lanczos_function_tangent,
    matrix_function_pullback,
    matrix_function_tangent,
)
from .exact import (
    matrix_function_eigen,
    matrix_function_of_eigen,
    matrix_function_schur,
    normal_schur_eigen,
)
from .exp_closures import closure_differentials
from .exp_closures import rules as exponential_rules
from .kronecker import rules as kronecker_rules
from .krylov import (
    KRYLOV,
    QUADRATURE,
    apply_function_lanczos,
    lanczos_hermitian_domain,
    lanczos_nonnegative_domain,
    lanczos_nonzero_domain,
    lanczos_positive_domain,
    trace_function_slq,
)
from .log_closures import log_rules
from .rational import (
    PartialFraction,
    RationalAction,
    RationalErrorBounds,
    RationalResiduals,
    rational_action,
    rational_residuals,
)
from .rational import rules as rational_rules
from .scalar import coshm as coshm
from .scalar import cosm as cosm
from .scalar import expm as expm
from .scalar import fractional_matrix_power as fractional_matrix_power
from .scalar import (
    inv_sqrtm,
    matrix_function,
)
from .scalar import logm as logm
from .scalar import sinhm as sinhm
from .scalar import sinm as sinm
from .scalar import sqrtm as sqrtm
from .scalar import tanhm as tanhm
from .schur_parlett import (
    SCHUR_PARLETT,
    atomic_blocks,
    cluster_labels,
    function_result,
    hermite,
    parlett,
    polynomial_action,
    reorder,
    spectrum,
)
from .taylor import (
    PhiAction,
    apply_taylor_exp,
    augmented_phi_action,
    phi_action_pullback,
    phi_action_tangent,
    taylor_exp_action,
)

_entry_differentials = tuple(_query_differentials())

rules = (
    *closure_differentials(_entry_differentials),
    *arnoldi_rules,
    *exponential_rules,
    *kronecker_rules,
    *log_rules(_entry_differentials),
    shared_chebyshev,
    read_chebyshev,
    chebyshev_tangent,
    chebyshev_pullback,
    *rational_rules,
    apply_taylor_exp,
    augmented_phi_action,
    phi_action_pullback,
    phi_action_tangent,
    matrix_function_of_eigen,
    matrix_function_eigen,
    normal_schur_eigen,
    matrix_function_schur,
    apply_function_variation,
    matrix_function_pullback,
    matrix_function_tangent,
    *_entry_differentials,
    lanczos_hermitian_domain,
    lanczos_positive_domain,
    lanczos_nonnegative_domain,
    lanczos_nonzero_domain,
    trace_function_slq,
    apply_function_lanczos,
    lanczos_function_pullback,
    lanczos_function_tangent,
)


register_kinds()

__all__ = [
    "ArnoldiFunction",
    "ChebyshevAction",
    "DALECKII_KREIN",
    "FRECHET",
    "KRYLOV",
    "LanczosFunction",
    "PartialFraction",
    "PhiAction",
    "QUADRATURE",
    "RationalAction",
    "RationalErrorBounds",
    "RationalResiduals",
    "SCHUR_PARLETT",
    "TaylorExp",
    "apply_function_lanczos",
    "apply_function_variation",
    "apply_taylor_exp",
    "atomic_blocks",
    "augmented_phi_action",
    "chebyshev_action",
    "chebyshev_actions",
    "chebyshev_pullback",
    "chebyshev_stream",
    "chebyshev_tangent",
    "cluster_labels",
    "cosm",
    "coshm",
    "function_result",
    "hermite",
    "exp_action",
    "expm",
    "fractional_matrix_power",
    "inv_sqrtm",
    "logm",
    "sqrtm",
    "lanczos_hermitian_domain",
    "lanczos_function_pullback",
    "lanczos_function_tangent",
    "lanczos_nonnegative_domain",
    "lanczos_nonzero_domain",
    "lanczos_positive_domain",
    "matrix_function_eigen",
    "matrix_function_pullback",
    "matrix_function_schur",
    "matrix_function_tangent",
    "normal_schur_eigen",
    "parlett",
    "phi_sum",
    "phi_actions",
    "phi_action_pullback",
    "phi_action_tangent",
    "polynomial_action",
    "rational_action",
    "rational_residuals",
    "read_chebyshev",
    "reorder",
    "rules",
    "matrix_function",
    "matrix_function_of_eigen",
    "shared_chebyshev",
    "sinm",
    "sinhm",
    "spectrum",
    "tanhm",
    "taylor_exp_action",
    "trace_function_slq",
]
