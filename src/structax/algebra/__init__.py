"""Multi-axis linear maps as canonical contractions of typed generators."""

from ..backends import register_kinds
from .autodiff import network_hvp as network_hvp
from .autodiff import network_jvp as network_jvp
from .autodiff import network_vjp as network_vjp
from .autodiff import node_cotangent as node_cotangent
from .autodiff import wire_cotangent as wire_cotangent
from .axis_ops import concatenate, cumsum, diff, flip, pad, roll, stack
from .axis_ops import cyclic_shift as cyclic_shift
from .axis_ops import finite_difference as finite_difference
from .axis_ops import prefix_sum as prefix_sum
from .axis_ops import reversal as reversal
from .axis_ops import zero_padding as zero_padding
from .einsum_ops import as_operator, einsum, mean, sum
from .evaluate import evaluate_dense as evaluate_dense
from .network import TensorNetwork
from .nodes import TensorNode, Wire
from .norms import network_norm_bound as network_norm_bound
from .numpy_ops import (
    broadcast_to,
    expand_dims,
    inner,
    moveaxis,
    ones,
    ones_like,
    outer,
    repeat,
    reshape,
    squeeze,
    swapaxes,
    tensordot,
    tile,
    zeros,
    zeros_like,
)
from .space import Axis, Signature, TensorSpace
from .topology import Bond as Bond
from .topology import ConnectedComponent as ConnectedComponent
from .topology import Connectivity as Connectivity

register_kinds(TensorNode, Wire, TensorNetwork)

__all__ = [
    "Axis",
    "TensorNode",
    "TensorNetwork",
    "Signature",
    "TensorSpace",
    "Wire",
    "broadcast_to",
    "concatenate",
    "cumsum",
    "diff",
    "expand_dims",
    "flip",
    "inner",
    "moveaxis",
    "ones",
    "ones_like",
    "outer",
    "pad",
    "repeat",
    "reshape",
    "roll",
    "squeeze",
    "stack",
    "swapaxes",
    "tensordot",
    "tile",
    "zeros",
    "zeros_like",
    "as_operator",
    "einsum",
    "mean",
    "sum",
]
