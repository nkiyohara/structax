"""A contraction bound from generator Frobenius norms and wire degrees."""

from collections import Counter
from math import frexp, sqrt

import numpy as np

from .. import kernels
from ..backends import canonical_dtype
from ..operators import Operator
from ..operators.expressions import column_norm_product


def network_norm_bound(network):
    """Bound the spectral norm with one final binary rescaling.

    Apply Cauchy–Schwarz on each summed index. An index present in just one
    tensor needs an additional all-ones vector. Repeated ports on one tensor
    select a diagonal whose Frobenius norm is bounded by that tensor's norm.
    A free wire without a generator contributes the norm of its copy map.
    """
    columns = []
    if isinstance(network.coefficient, int):
        dimension, scale, shift = network.coefficient**2, 1, 0
    else:
        scale, shift = frexp(abs(network.coefficient))
        dimension = 1
    incidence = Counter()
    for f in network.nodes:
        incidence.update(set(f.ports))
        if isinstance(f.value, Operator):
            bound = f.value.norm_bound()
            if bound is None:
                return None
            if not hasattr(bound, "shape"):
                bound = kernels.constant(value=bound, dtype="real")
            columns.append(bound.reshape((-1,)))
            dimension *= min(f.signature.outputs.size, f.signature.inputs.size)
        else:
            columns.append(f.value.reshape((-1,)))
    for i, w in enumerate(network.wires):
        if w.weight is not None:
            columns.append(w.weight)
            incidence[i] += 1
        row, col = i in network.output_ports, i in network.input_ports
        if (not row and not col and incidence[i] == 1) or (not incidence[i] and row != col):
            dimension *= w.axis.size
    # Keep dimension products exact, even when they exceed the working dtype.
    exponent = max(0, (dimension.bit_length() - 1) // 2)
    mantissa = scale * sqrt(dimension / (1 << (2 * exponent)))
    exponent += shift
    if not columns:
        return kernels.ldexp(kernels.constant(value=mantissa, dtype="real"), exponent)
    if mantissa != 1:
        like = columns[0]
        dtype = np.result_type(canonical_dtype(like), np.float32)
        columns.append(kernels.constant(like, value=(mantissa,), dtype=dtype))
    return column_norm_product(columns, exponent=exponent)
