"""Structured operator families with factorizations of their own.

Block-banded and block-tridiagonal, semiseparable, multilevel Toeplitz and circulant,
displacement-structured (Cauchy-like, Loewner), hierarchical (HODLR, HSS), tiled
kernels and tensor trains. Each builder returns an ordinary operator, so every query
and combinator applies, and each query costs what the structure allows rather than
the cube of the order.
"""

from .algebra import cyclic_shift, finite_difference, prefix_sum, reversal, zero_padding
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
from .families.lti_state_space.operators import lti_state_space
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
from .families.wavelet import wavelet
from .operators import (
    dct,
    dft,
    dst,
    hankel,
    identity_like,
    mapped_direct_sum,
    multi_dot,
    reflective_tridiagonal,
    symplectic_form,
    tridiagonal_toeplitz,
)

__all__ = [
    "identity_like",
    "reversal",
    "cyclic_shift",
    "zero_padding",
    "finite_difference",
    "prefix_sum",
    "hankel",
    "tridiagonal_toeplitz",
    "reflective_tridiagonal",
    "symplectic_form",
    "dft",
    "dct",
    "dst",
    "wavelet",
    "multi_dot",
    "mapped_direct_sum",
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
    "lti_state_space",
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
