"""Static sparsity patterns: static sparse operators, symbolic analysis, sparse direct
queries and pattern probing."""

from .functions.probing import color_graph, probe_sparse
from .methods import GraphProbing
from .structures.sparse_direct.analysis import (
    SparseOrdering,
    analyze_sparse,
    analyze_sparse_qr,
    static_sparse,
)
from .structures.sparse_direct.builders import update_sparse_cholesky
from .structures.sparse_direct.selected_inverse import (
    selected_inverse_entries,
    sparse_inverse_block,
)

__all__ = [
    "static_sparse",
    "SparseOrdering",
    "analyze_sparse",
    "analyze_sparse_qr",
    "selected_inverse_entries",
    "sparse_inverse_block",
    "update_sparse_cholesky",
    "GraphProbing",
    "color_graph",
    "probe_sparse",
]
