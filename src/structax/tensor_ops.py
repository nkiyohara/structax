"""Tensor spaces, array operations and network contractions."""

from .algebra import (
    Axis,
    Signature,
    TensorNetwork,
    TensorSpace,
    as_operator,
    broadcast_to,
    concatenate,
    cumsum,
    diff,
    expand_dims,
    flip,
    inner,
    mean,
    moveaxis,
    ones,
    ones_like,
    outer,
    pad,
    repeat,
    reshape,
    roll,
    squeeze,
    stack,
    sum,
    swapaxes,
    tensordot,
    tile,
    zeros,
    zeros_like,
)
from .algebra.builders import axis_permutation, rowwise_kron
from .algebra.numpy_ops import multiply

# Register the triangular prefix-sum kernel even on direct submodule import.
from .families import semiseparable as _semiseparable  # noqa: F401
from .families.tensor_network.tensor_ops import cp_unfold, partial_trace, tucker_unfold

__all__ = [
    "Axis",
    "TensorSpace",
    "Signature",
    "TensorNetwork",
    "as_operator",
    "sum",
    "mean",
    "multiply",
    "tensordot",
    "inner",
    "outer",
    "broadcast_to",
    "concatenate",
    "stack",
    "expand_dims",
    "squeeze",
    "moveaxis",
    "swapaxes",
    "reshape",
    "repeat",
    "tile",
    "flip",
    "roll",
    "pad",
    "diff",
    "cumsum",
    "ones",
    "ones_like",
    "zeros",
    "zeros_like",
    "partial_trace",
    "axis_permutation",
    "rowwise_kron",
    "cp_unfold",
    "tucker_unfold",
]


def __dir__() -> list[str]:
    return sorted(__all__)
