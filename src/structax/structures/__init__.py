"""Structured operator families with factorizations of their own.

Block-banded and block-tridiagonal, semiseparable, multilevel Toeplitz and circulant,
displacement-structured (Cauchy-like, Loewner), hierarchical (HODLR, HSS), tiled
kernels and tensor trains. Each builder returns an ordinary operator, so every query
and combinator applies, and each query costs what the structure allows rather than
the cube of the order.
"""

from importlib import import_module as _import_module

_TOEPLITZ = "structax.families.toeplitz.operators"
_BANDS = "structax.families.block_banded.operators"
_TRAINS = "structax.families.tensor_train.tensor_trains"
_SEMISEPARABLE = "structax.families.semiseparable.operators"
_EXPORTS = {
    "semiseparable": _SEMISEPARABLE,
    "semiseparable_triangular": _SEMISEPARABLE,
    "causal_state_space": _SEMISEPARABLE,
    "block_causal_state_space": _SEMISEPARABLE,
    "diagonal_low_rank_transitions": _SEMISEPARABLE,
    "compact_wy_transitions": _SEMISEPARABLE,
    "householder_transitions": _SEMISEPARABLE,
    "block_toeplitz": _TOEPLITZ,
    "block_circulant": _TOEPLITZ,
    "bttb": _TOEPLITZ,
    "bccb": _TOEPLITZ,
    "cauchy_like": "structax.families.displacement.operators",
    "loewner": "structax.families.displacement.operators",
    "toeplitz_to_cauchy_like": "structax.families.displacement.algorithms",
    "hodlr": "structax.families.hierarchical.operators",
    "hss": "structax.families.hierarchical.operators",
    "block_banded": _BANDS,
    "block_bidiagonal": _BANDS,
    "block_tridiagonal": _BANDS,
    "bordered_block_banded": _BANDS,
    "periodic_block_tridiagonal": _BANDS,
    "inverse_blocks": _BANDS,
    "CyclicReduction": "structax.methods",
    "tiled_kernel": "structax.families.tiled.tiled",
    "convolution": "structax.families.tiled.tiled",
    "tensor_train": _TRAINS,
    "tensor_train_vector": _TRAINS,
    "tensor_train_add": _TRAINS,
    "tensor_train_matmul": _TRAINS,
    "tensor_train_round": _TRAINS,
}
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


def __getattr__(name: str):
    if (module := _EXPORTS.get(name)) is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(_import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
