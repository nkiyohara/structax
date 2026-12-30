"""Sparse provider."""

from ...backends.sparse_schedule import EliminationLevels, SubstitutionLevels
from ...operators import Sparse as Sparse
from ...operators import sparse as sparse
from ...rules.codecs import Codecs
from . import contractions, direct
from .direct import Inertia as Inertia
from .direct import SelectedInverseEntries as SelectedInverseEntries
from .direct import SparseAnalysis as SparseAnalysis
from .direct import SparseFactorClosure as SparseFactorClosure
from .direct import SparseInverseBlock as SparseInverseBlock
from .direct import SparseOrdering as SparseOrdering
from .direct import SparsePatternAssumptions as SparsePatternAssumptions
from .direct import SparseQR as SparseQR
from .direct import SparseQRAnalysis as SparseQRAnalysis
from .direct import SparseTriangular as SparseTriangular
from .direct import StaticSparse as StaticSparse
from .direct import analyze_sparse as analyze_sparse
from .direct import kernels
from .direct import sparse_factor_closure as sparse_factor_closure
from .direct import static_sparse as static_sparse
from .direct.saved import check_saved_patterns

RULES = direct.rules + contractions.rules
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
        direct.factor._SparsePermutation,
        direct.selected_inverse._SelectedSparseTriangular,
        # Only their patterns are fields. A loaded plan builds its tables when it runs.
        EliminationLevels,
        SubstitutionLevels,
    ),
    plan_checks=(check_saved_patterns,),
)
