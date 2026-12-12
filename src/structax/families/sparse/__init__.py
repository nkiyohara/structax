"""Sparse provider."""

from ...operators import Sparse as Sparse
from ...operators import sparse as sparse
from ...rules.codecs import Codecs
from ...structures import sparse_direct
from ...structures.sparse_direct import Inertia as Inertia
from ...structures.sparse_direct import SelectedInverseEntries as SelectedInverseEntries
from ...structures.sparse_direct import SparseAnalysis as SparseAnalysis
from ...structures.sparse_direct import SparseInverseBlock as SparseInverseBlock
from ...structures.sparse_direct import SparseOrdering as SparseOrdering
from ...structures.sparse_direct import SparseQR as SparseQR
from ...structures.sparse_direct import SparseQRAnalysis as SparseQRAnalysis
from ...structures.sparse_direct import SparseTriangular as SparseTriangular
from ...structures.sparse_direct import StaticSparse as StaticSparse
from ...structures.sparse_direct import analyze_sparse as analyze_sparse
from ...structures.sparse_direct import kernels
from ...structures.sparse_direct import static_sparse as static_sparse
from . import contractions

RULES = sparse_direct.rules + contractions.rules
KERNELS = kernels.KERNELS
CODECS = Codecs(
    builtin=(
        Sparse,
        SparseTriangular,
        StaticSparse,
        SparseAnalysis,
        SparseQRAnalysis,
        SparseOrdering,
        SparseQR,
    ),
    plan_types=(
        SelectedInverseEntries,
        SparseInverseBlock,
        Inertia,
    ),
)
