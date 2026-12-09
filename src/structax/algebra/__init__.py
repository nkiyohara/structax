"""Multi-axis linear maps as canonical contractions of typed generators."""

from ..backends import register_kinds
from .autodiff import network_hvp, network_jvp, network_vjp, node_cotangent, wire_cotangent
from .axis_ops import concatenate, cumsum, diff, flip, pad, roll, stack
from .einsum_ops import as_operator, einsum, mean, sum
from .evaluate import evaluate_dense
from .network import TensorNetwork
from .nodes import TensorNode, Wire
from .norms import network_norm_bound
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
from .topology import Bond, ConnectedComponent, Connectivity

register_kinds(TensorNode, Wire, TensorNetwork)

__all__ = [
    "Axis",
    "Bond",
    "ConnectedComponent",
    "Connectivity",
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
    "evaluate_dense",
    "network_hvp",
    "network_jvp",
    "network_norm_bound",
    "node_cotangent",
    "mean",
    "sum",
    "network_vjp",
    "wire_cotangent",
]
