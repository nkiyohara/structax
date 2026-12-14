"""Structured operator families with factorizations of their own.

Block-banded and block-tridiagonal, semiseparable, multilevel Toeplitz and circulant,
displacement-structured (Cauchy-like, Loewner), hierarchical (HODLR, HSS), tiled
kernels and tensor trains. Each builder returns an ordinary operator, so every query
and combinator applies, and each query costs what the structure allows rather than
the cube of the order.
"""

from .families.block_banded import (
    block_banded,
    block_bidiagonal,
    block_tridiagonal,
    bordered_block_banded,
    inverse_blocks,
    periodic_block_tridiagonal,
)
from .families.displacement import cauchy_like, loewner, toeplitz_to_cauchy_like
from .families.hierarchical import hodlr, hss
from .families.semiseparable import (
    block_causal_state_space,
    causal_state_space,
    compact_wy_transitions,
    diagonal_low_rank_transitions,
    householder_transitions,
    semiseparable,
    semiseparable_triangular,
)
from .families.tensor_train import (
    tensor_train,
    tensor_train_add,
    tensor_train_matmul,
    tensor_train_round,
    tensor_train_vector,
)
from .families.tiled import convolution, tiled_kernel
from .families.toeplitz import bccb, block_circulant, block_toeplitz, bttb
from .methods import CyclicReduction

__all__ = [
    "semiseparable",
    "semiseparable_triangular",
    "causal_state_space",
    "block_causal_state_space",
    "diagonal_low_rank_transitions",
    "compact_wy_transitions",
    "householder_transitions",
    "block_toeplitz",
    "block_circulant",
    "bttb",
    "bccb",
    "cauchy_like",
    "loewner",
    "toeplitz_to_cauchy_like",
    "hodlr",
    "hss",
    "block_banded",
    "block_bidiagonal",
    "block_tridiagonal",
    "bordered_block_banded",
    "periodic_block_tridiagonal",
    "inverse_blocks",
    "CyclicReduction",
    "tiled_kernel",
    "convolution",
    "tensor_train",
    "tensor_train_vector",
    "tensor_train_add",
    "tensor_train_matmul",
    "tensor_train_round",
]


def __dir__() -> list[str]:
    return sorted(__all__)
