"""Sparse direct methods with a fixed coordinate pattern."""

from ....backends import register_kinds
from ....errors import Unsupported as Unsupported
from .analysis import (
    SparseAnalysis,
    SparseQRAnalysis,
    SparseTriangular,
    StaticSparse,
    diagonal_static_sparse,
)
from .analysis import SparseOrdering as SparseOrdering
from .analysis import analyze_sparse as analyze_sparse
from .analysis import analyze_sparse_qr as analyze_sparse_qr
from .analysis import static_sparse as static_sparse
from .closure import SparseFactorClosure as SparseFactorClosure
from .closure import SparsePatternAssumptions as SparsePatternAssumptions
from .closure import sparse_factor_closure as sparse_factor_closure
from .factor import (
    Inertia,
    SparseQR,
    assemble_sparse_product,
    assemble_sparse_sum,
    inertia_from_congruence,
    lstsq_sparse_qr,
    slogdet_sparse_triangular,
    solve_sparse_qr,
    solve_sparse_triangular,
    sparse_cholesky,
    sparse_ldlt,
    sparse_ldlt_sqrt_factor,
    sparse_lu,
    sparse_pinv_pullback,
    sparse_pinv_tangent,
    sparse_qr,
)
from .factor import inertia as inertia
from .selected_inverse import (
    SelectedInverseEntries,
    SparseInverseBlock,
    diagonal_sparse_inverse_sandwich,
    read_selected_inverse_entries,
    selected_inverse_diagonal,
    selected_inverse_pullback,
    selected_inverse_tangent,
    selected_sparse_inverse_block,
    solved_sparse_inverse_block,
    sparse_factors_with_selected_inverse,
    sparse_inverse_block_pullback,
    sparse_inverse_block_tangent,
)
from .selected_inverse import selected_inverse_entries as selected_inverse_entries
from .selected_inverse import sparse_inverse_block as sparse_inverse_block
from .updates import (
    SparseCholeskyUpdate,
    update_sparse_cholesky,
    update_sparse_cholesky_columns,
)

rules = (
    sparse_qr,
    lstsq_sparse_qr,
    solve_sparse_qr,
    sparse_pinv_pullback,
    sparse_pinv_tangent,
    assemble_sparse_sum,
    assemble_sparse_product,
    sparse_cholesky,
    sparse_ldlt,
    sparse_ldlt_sqrt_factor,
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
    "SparseQR",
    "SparseQRAnalysis",
    "sparse_qr",
    "lstsq_sparse_qr",
    "solve_sparse_qr",
    "sparse_pinv_pullback",
    "sparse_pinv_tangent",
    "StaticSparse",
    "SparseTriangular",
    "diagonal_static_sparse",
    "SparseAnalysis",
    "assemble_sparse_sum",
    "assemble_sparse_product",
    "sparse_cholesky",
    "sparse_ldlt",
    "sparse_ldlt_sqrt_factor",
    "sparse_lu",
    "solve_sparse_triangular",
    "slogdet_sparse_triangular",
    "sparse_factors_with_selected_inverse",
    "selected_inverse_diagonal",
    "SelectedInverseEntries",
    "read_selected_inverse_entries",
    "diagonal_sparse_inverse_sandwich",
    "SparseInverseBlock",
    "selected_sparse_inverse_block",
    "solved_sparse_inverse_block",
    "sparse_inverse_block_pullback",
    "sparse_inverse_block_tangent",
    "selected_inverse_pullback",
    "selected_inverse_tangent",
    "Inertia",
    "inertia_from_congruence",
    "SparseCholeskyUpdate",
    "update_sparse_cholesky_columns",
]

register_kinds()
