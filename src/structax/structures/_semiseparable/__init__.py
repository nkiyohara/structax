"""Semiseparable operators, constructors, and planning rules."""

from . import rules as rules
from .algorithms import _chunked as _chunked
from .algorithms import semiseparable_associative_scan as semiseparable_associative_scan
from .algorithms import semiseparable_scan as semiseparable_scan
from .operators import (
    BlockSemiseparable,
    Semiseparable,
    SemiseparableQR,
    SemiseparableTriangular,
    StateResponse,
)
from .operators import block_causal_state_space as block_causal_state_space
from .operators import causal_state_space as causal_state_space
from .operators import compact_wy_transitions as compact_wy_transitions
from .operators import diagonal_low_rank_transitions as diagonal_low_rank_transitions
from .operators import householder_transitions as householder_transitions
from .operators import semiseparable as semiseparable
from .operators import semiseparable_triangular as semiseparable_triangular
from .operators import state_response as state_response
from .rules import (
    apply_semiseparable_diagonal,
    cholesky_semiseparable,
    diagonal_inv_semiseparable,
    diagonal_semiseparable,
    empty_semiseparable,
    factor_semiseparable_general,
    fuse_semiseparable_bands,
    logabsdet_semiseparable_triangular,
    logdet_semiseparable_triangular,
    mirrored_semiseparable_is_hermitian,
    shifted_semiseparable_form,
    slogdet_semiseparable_triangular,
    solve_semiseparable_triangular,
    substitute_semiseparable_triangular,
    sum_semiseparable_diagonal,
    through_shifted_semiseparable,
    trace_semiseparable,
)

__all__ = [
    "BlockSemiseparable",
    "Semiseparable",
    "SemiseparableQR",
    "SemiseparableTriangular",
    "StateResponse",
    "apply_semiseparable_diagonal",
    "solve_semiseparable_triangular",
    "substitute_semiseparable_triangular",
    "mirrored_semiseparable_is_hermitian",
    "cholesky_semiseparable",
    "diagonal_semiseparable",
    "trace_semiseparable",
    "slogdet_semiseparable_triangular",
    "logabsdet_semiseparable_triangular",
    "logdet_semiseparable_triangular",
    "diagonal_inv_semiseparable",
    "fuse_semiseparable_bands",
    "factor_semiseparable_general",
    "empty_semiseparable",
    "sum_semiseparable_diagonal",
    "shifted_semiseparable_form",
    "through_shifted_semiseparable",
]
