"""Semiseparable operators, constructors, and planning rules."""

from .algorithms import (
    _chunked as _chunked,
)
from .algorithms import (
    semiseparable_associative_scan as semiseparable_associative_scan,
)
from .algorithms import (
    semiseparable_scan as semiseparable_scan,
)
from .operators import (
    BlockSemiseparable,
    Semiseparable,
    SemiseparableQR,
    SemiseparableTriangular,
    StateResponse,
    block_causal_ssm,
    causal_ssm,
    compact_wy_transitions,
    diagonal_low_rank,
    householder_transitions,
    semiseparable,
    semiseparable_triangular,
    state_response,
)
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
    rules,
    shifted_semiseparable_form,
    slogdet_semiseparable_triangular,
    solve_semiseparable_triangular,
    substitute_semiseparable_triangular,
    sum_semiseparable_diagonal,
    through_shifted_semiseparable,
    trace_semiseparable,
)


# Keep the legacy callable names aligned with the recorded kernel operation names
# until Batch B2 updates scan-cost tests to import the public kernel declarations.
def _semiseparable_associative_scan(*args, **kwargs):
    return semiseparable_associative_scan(*args, **kwargs)


def _semiseparable_scan(*args, **kwargs):
    return semiseparable_scan(*args, **kwargs)


__all__ = [
    "BlockSemiseparable",
    "block_causal_ssm",
    "Semiseparable",
    "SemiseparableQR",
    "SemiseparableTriangular",
    "StateResponse",
    "state_response",
    "causal_ssm",
    "diagonal_low_rank",
    "compact_wy_transitions",
    "householder_transitions",
    "semiseparable",
    "semiseparable_triangular",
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
    "rules",
]
