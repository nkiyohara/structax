"""Sparse direct methods with a fixed coordinate pattern."""

from ...backends import register_kinds
from ...errors import Unsupported
from .analysis import (
    SparseAnalysis,
    SparseOrdering,
    SparseTriangular,
    StaticSparse,
    analyze_sparse,
    diagonal_static_sparse,
    static_sparse,
)
from .factor import (
    Inertia,
    assemble_sparse_product,
    assemble_sparse_sum,
    inertia,
    inertia_from_congruence,
    slogdet_sparse_triangular,
    solve_sparse_triangular,
    sparse_cholesky,
    sparse_ldlt,
    sparse_ldlt_root,
    sparse_lu,
)
from .kernels import _register_sparse_backend
from .selected_inverse import (
    SelectedInverseEntries,
    SparseInverseBlock,
    diagonal_sparse_inverse_sandwich,
    read_selected_inverse_entries,
    selected_inverse_diagonal,
    selected_inverse_entries,
    selected_inverse_pullback,
    selected_inverse_tangent,
    selected_sparse_inverse_block,
    solved_sparse_inverse_block,
    sparse_factors_with_selected_inverse,
    sparse_inverse_block,
    sparse_inverse_block_pullback,
    sparse_inverse_block_tangent,
)
from .updates import (
    SparseCholeskyUpdate,
    sparse_cholesky_update,
    update_sparse_cholesky,
    update_sparse_cholesky_columns,
)

rules = (
    assemble_sparse_sum,
    assemble_sparse_product,
    sparse_cholesky,
    sparse_ldlt,
    sparse_ldlt_root,
    sparse_lu,
    sparse_factors_with_selected_inverse,
    solve_sparse_triangular,
    diagonal_static_sparse,
    slogdet_sparse_triangular,
    selected_inverse_diagonal,
    read_selected_inverse_entries,
    diagonal_sparse_inverse_sandwich,
    selected_sparse_inverse_block,
    solved_sparse_inverse_block,
    sparse_inverse_block_pullback,
    sparse_inverse_block_tangent,
    selected_inverse_pullback,
    selected_inverse_tangent,
    inertia_from_congruence,
    update_sparse_cholesky,
    update_sparse_cholesky_columns,
)

__all__ = [
    "SparseOrdering",
    "StaticSparse",
    "static_sparse",
    "SparseTriangular",
    "diagonal_static_sparse",
    "SparseAnalysis",
    "analyze_sparse",
    "assemble_sparse_sum",
    "assemble_sparse_product",
    "sparse_cholesky",
    "sparse_ldlt",
    "sparse_ldlt_root",
    "sparse_lu",
    "solve_sparse_triangular",
    "slogdet_sparse_triangular",
    "sparse_factors_with_selected_inverse",
    "selected_inverse_diagonal",
    "SelectedInverseEntries",
    "selected_inverse_entries",
    "read_selected_inverse_entries",
    "diagonal_sparse_inverse_sandwich",
    "SparseInverseBlock",
    "sparse_inverse_block",
    "selected_sparse_inverse_block",
    "solved_sparse_inverse_block",
    "sparse_inverse_block_pullback",
    "sparse_inverse_block_tangent",
    "selected_inverse_pullback",
    "selected_inverse_tangent",
    "Inertia",
    "inertia",
    "inertia_from_congruence",
    "SparseCholeskyUpdate",
    "sparse_cholesky_update",
    "update_sparse_cholesky",
    "update_sparse_cholesky_columns",
    "rules",
]

register_kinds()

try:
    _register_sparse_backend("jax")
except Unsupported:
    pass
