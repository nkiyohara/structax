"""Compatibility exports for ``structax.families.tensor_network.tensor_ops``."""

from ..families.tensor_network.tensor_ops import apply_tucker_normal as apply_tucker_normal
from ..families.tensor_network.tensor_ops import contract_partial_trace as contract_partial_trace
from ..families.tensor_network.tensor_ops import cp_unfold as cp_unfold
from ..families.tensor_network.tensor_ops import partial_trace as partial_trace
from ..families.tensor_network.tensor_ops import rules as rules
from ..families.tensor_network.tensor_ops import trace_partial_trace as trace_partial_trace
from ..families.tensor_network.tensor_ops import tucker_frobenius_norm as tucker_frobenius_norm
from ..families.tensor_network.tensor_ops import tucker_singular_values as tucker_singular_values
from ..families.tensor_network.tensor_ops import (
    tucker_singular_values_pullback as tucker_singular_values_pullback,
)
from ..families.tensor_network.tensor_ops import (
    tucker_singular_values_tangent as tucker_singular_values_tangent,
)
from ..families.tensor_network.tensor_ops import tucker_unfold as tucker_unfold
from ..families.tensor_network.tensor_ops import unfold_tucker_modes as unfold_tucker_modes
