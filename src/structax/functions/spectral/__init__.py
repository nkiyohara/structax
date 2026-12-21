"""Spectral queries: eigenpairs, singular triplets and Krylov projections."""

from ...backends import register_kinds
from ._common import matrix_array as matrix_array
from .definite_pencils import (
    generalized_eigenpairs,
    generalized_lobpcg_eigenpairs,
    hermitian_pencil,
    positive_pencil_metric,
)
from .derivatives import (
    eigenpairs_pullback,
    eigenpairs_tangent,
    metric_eigenpairs_pullback,
    metric_eigenpairs_tangent,
    metric_triplets_pullback,
    metric_triplets_tangent,
    singular_triplets_pullback,
    singular_triplets_tangent,
)
from .eigen import (
    arnoldi_eigenpairs,
    general_eigenpairs,
    hermitian_eigenpairs,
    lanczos_eigenpairs,
    lobpcg_eigenpairs,
)
from .krylov import project_arnoldi, project_lanczos
from .projectors import rules as projector_rules
from .projectors import spectral_projector as spectral_projector
from .queries import (
    Eigenpairs,
    End,
    KrylovProjection,
    MetricEigenvalues,
    PencilEigenpairs,
    PencilEigenvalues,
    SingularTriplets,
)
from .queries import eigenpairs as eigenpairs
from .queries import eigvals as eigvals
from .queries import krylov_projection as krylov_projection
from .queries import singular_triplets as singular_triplets
from .subspace_projectors import RitzBasis, RitzEvidence
from .subspace_projectors import rules as subspace_projector_rules
from .svd import (
    diagonal_metric_triplets,
    exact_singular_triplets,
    metric_singular_triplets,
    positive_singular_metrics,
    randomized_metric_triplets,
    randomized_singular_triplets,
)

rules = (
    hermitian_pencil,
    positive_pencil_metric,
    generalized_eigenpairs,
    generalized_lobpcg_eigenpairs,
    hermitian_eigenpairs,
    general_eigenpairs,
    exact_singular_triplets,
    positive_singular_metrics,
    diagonal_metric_triplets,
    metric_singular_triplets,
    randomized_metric_triplets,
    metric_triplets_tangent,
    metric_triplets_pullback,
    lanczos_eigenpairs,
    lobpcg_eigenpairs,
    arnoldi_eigenpairs,
    randomized_singular_triplets,
    project_arnoldi,
    project_lanczos,
    eigenpairs_tangent,
    eigenpairs_pullback,
    metric_eigenpairs_tangent,
    metric_eigenpairs_pullback,
    singular_triplets_tangent,
    singular_triplets_pullback,
    *projector_rules,
    *subspace_projector_rules,
)

register_kinds()

__all__ = [
    "End",
    "Eigenpairs",
    "SingularTriplets",
    "KrylovProjection",
    "MetricEigenvalues",
    "PencilEigenpairs",
    "PencilEigenvalues",
    "RitzBasis",
    "RitzEvidence",
]
