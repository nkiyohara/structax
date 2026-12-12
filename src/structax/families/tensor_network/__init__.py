"""Tensor network provider."""

from ...generic import tensor_network, tensor_network_ad, tensor_network_rewrites, tensor_rhs
from ...kernels import Kernels
from ...rules.codecs import Codecs
from ...structures import tensor_ops
from ...structures.tensor_ops import cp_unfold as cp_unfold
from ...structures.tensor_ops import partial_trace as partial_trace
from ...structures.tensor_ops import tucker_unfold as tucker_unfold

RULES = (
    tensor_network.rules
    + tensor_network_rewrites.rules
    + tensor_network_ad.rules
    + tensor_rhs.rules
    + tensor_ops.rules
)
KERNELS = Kernels()
CODECS = Codecs(builtin=(), plan_types=())
