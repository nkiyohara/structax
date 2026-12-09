"""Eigenpairs, singular triplets, Krylov projections, and their planner rules."""

from ...backends import register_kinds
from ._common import End as End
from ._common import _finite as _finite
from ._common import _phase as _phase
from ._common import _positive_metric as _positive_metric
from ._common import matrix_array as matrix_array
from .derivatives import (
    eigenpairs_pullback,
    eigenpairs_tangent,
    metric_triplets_pullback,
    metric_triplets_tangent,
    singular_triplets_pullback,
    singular_triplets_tangent,
)
from .eigenpairs import (
    Eigenpairs,
    arnoldi_eigenpairs,
    eigenpairs,
    general_eigenpairs,
    hermitian_eigenpairs,
    lanczos_eigenpairs,
    lobpcg_eigenpairs,
)
from .eigenpairs import _Pencil as _Pencil
from .eigenpairs import restarted_arnoldi as restarted_arnoldi
from .generalized import (
    generalized_eigenpairs,
    generalized_lobpcg_eigenpairs,
    hermitian_pencil,
    positive_pencil_metric,
)
from .generalized import generalized_lobpcg as generalized_lobpcg
from .krylov_projection import KrylovProjection, krylov_projection, project_arnoldi, project_lanczos
from .krylov_projection import arnoldi_projection as arnoldi_projection
from .singular_triplets import (
    SingularTriplets,
    diagonal_metric_triplets,
    exact_singular_triplets,
    metric_singular_triplets,
    positive_singular_metrics,
    randomized_metric_triplets,
    randomized_singular_triplets,
    singular_triplets,
)
from .singular_triplets import _MetricMap as _MetricMap

__all__ = [
    "Eigenpairs",
    "SingularTriplets",
    "KrylovProjection",
    "eigenpairs",
    "singular_triplets",
    "krylov_projection",
    "rules",
]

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
    singular_triplets_tangent,
    singular_triplets_pullback,
)

register_kinds()
