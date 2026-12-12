"""Block-banded operators, constructors, and planning rules."""

from typing import TYPE_CHECKING

from ...backends import (
    register_kinds,
)
from ...methods import CyclicReduction as CyclicReduction
from .operators import (
    BandedQ,
    BlockBanded,
    BlockBidiagonal,
    InverseBlocks,
)
from .operators import block_banded as block_banded
from .operators import block_bidiagonal as block_bidiagonal
from .operators import block_tridiagonal as block_tridiagonal
from .operators import bordered_block_banded as bordered_block_banded
from .operators import inverse_blocks as inverse_blocks
from .operators import periodic_block_tridiagonal as periodic_block_tridiagonal

if TYPE_CHECKING:
    from .rules import (
        apply_structured_block_bidiagonal,
        banded_qr,
        block_closure_form,
        block_tridiagonal_cholesky,
        block_tridiagonal_lu,
        combine_block_banded_terms,
        combine_block_diagonal_terms,
        combine_mapped_direct_sum_diagonal,
        diagonal_block_bidiagonal,
        diagonal_inv_block_bidiagonal,
        diagonal_inv_block_tridiagonal,
        empty_block_banded,
        least_squares_banded,
        logdet_structured_block_bidiagonal,
        multiply_aligned_block_diagonal,
        multiply_block_banded,
        projected_inverse_qr,
        slogdet_banded_q,
        slogdet_block_bidiagonal,
        slogdet_structured_block_bidiagonal,
        solvable_banded_qr,
        solve_block_bidiagonal,
        solve_cyclic_reduction,
        solve_dplr_block_bidiagonal,
        solve_structured_block_bidiagonal,
        through_block_closure,
        trace_bidiagonal_inverse_product,
        trace_block_bidiagonal,
    )

__all__ = [
    "BandedQ",
    "BlockBanded",
    "BlockBidiagonal",
    "InverseBlocks",
    "apply_structured_block_bidiagonal",
    "banded_qr",
    "block_closure_form",
    "block_tridiagonal_cholesky",
    "block_tridiagonal_lu",
    "combine_block_banded_terms",
    "combine_block_diagonal_terms",
    "combine_mapped_direct_sum_diagonal",
    "diagonal_block_bidiagonal",
    "diagonal_inv_block_bidiagonal",
    "diagonal_inv_block_tridiagonal",
    "empty_block_banded",
    "least_squares_banded",
    "logdet_structured_block_bidiagonal",
    "multiply_aligned_block_diagonal",
    "multiply_block_banded",
    "projected_inverse_qr",
    "slogdet_banded_q",
    "slogdet_block_bidiagonal",
    "slogdet_structured_block_bidiagonal",
    "solvable_banded_qr",
    "solve_block_bidiagonal",
    "solve_cyclic_reduction",
    "solve_dplr_block_bidiagonal",
    "solve_structured_block_bidiagonal",
    "through_block_closure",
    "trace_bidiagonal_inverse_product",
    "trace_block_bidiagonal",
]

register_kinds()


def __dir__():
    return sorted(set(globals()).union(__all__, {"rules"}))


def __getattr__(name):
    """Load reduction definitions only when requested."""
    if name == "rules" or name in __all__:
        from importlib import import_module

        module = import_module(".rules", __name__)
        return module if name == "rules" else getattr(module, name)
    raise AttributeError(name)
