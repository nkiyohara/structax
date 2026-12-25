"""NumPy tensor builders on ordered, codomain-first network boundaries."""

from dataclasses import replace
from operator import index

import numpy as np

from .. import kernels
from ..fields import array_leaves
from ..operators import Operator
from ..operators import multiply as multiply_operators
from ..operators.base import as_tensor_network
from .einsum_ops import _unify_types
from .network import TensorNetwork
from .nodes import Wire
from .space import Axis, normalize_axis_positions


def as_dimension_tuple(value):
    try:
        return (index(value),)
    except TypeError:
        return tuple(map(index, value))


def distinct_axis_positions(axis, rank):
    result = normalize_axis_positions(axis, rank)
    if len(set(result)) != len(result):
        raise ValueError("axes must be distinct")
    return result


def _boundary(g, ports, cut, **changes):
    return replace(
        g, output_ports=ports[:cut], input_ports=ports[cut:], properties=frozenset(), **changes
    )


def tensordot(a, b, axes=2):
    """Contract paired, equal-sized axes, retaining the other axes in operand order."""
    a, b = as_tensor_network(a), as_tensor_network(b)
    left, right = a.signature.axes, b.signature.axes
    try:
        count = index(axes)
    except TypeError:
        ia, ib = axes
        ia, ib = distinct_axis_positions(ia, len(left)), distinct_axis_positions(ib, len(right))
    else:
        if not 0 <= count <= min(len(left), len(right)):
            raise ValueError("contraction axis count exceeds operand rank or is negative")
        ia, ib = tuple(range(len(left) - count, len(left))), tuple(range(count))
    if len(ia) != len(ib) or any(left[i].size != right[j].size for i, j in zip(ia, ib)):
        raise ValueError("contracted axes must have matching lengths and sizes")
    factors, wires, rows, cols = a._union(b)
    pa, pb = a.output_ports + a.input_ports, rows + cols
    joins = tuple((pa[i], pb[j]) for i, j in zip(ia, ib, strict=True))
    factors, wires = _unify_types(factors, wires, joins)
    free = tuple(w for i, w in enumerate(pa) if i not in ia) + tuple(
        w for j, w in enumerate(pb) if j not in ib
    )
    cut = 1 if len(free) == 2 else len(free)
    return TensorNetwork(
        tuple(factors), tuple(wires), free[:cut], free[cut:], a.coefficient * b.coefficient, joins
    )


def inner(a, b):
    """Bilinearly contract the final axes, or multiply by a scalar operand."""
    a, b = as_tensor_network(a), as_tensor_network(b)
    return tensordot(a, b, axes=((-1,), (-1,)) if a.signature.axes and b.signature.axes else 0)


def outer(a, b):
    """Outer product of the two C-order flattened operands."""
    return tensordot(reshape(a, (-1,)), reshape(b, (-1,)), axes=0)


def _constant(shape, value, dtype, cut=None, like=None):
    # Only the scalar carries storage. Each free wire broadcasts its value.
    make = kernels.ones if value else kernels.zeros
    g = as_tensor_network(make((), dtype=dtype if dtype is not None else "real", like=like))
    ports = tuple(range(len(shape)))
    cut = len(shape) if cut is None else cut
    return _boundary(g, ports, cut, wires=tuple(Wire(axis) for axis in shape))


def ones(shape, *, dtype=None):
    """A tensor of ones with a single scalar of storage."""
    return _constant(tuple(Axis(n) for n in as_dimension_tuple(shape)), 1, dtype)


def zeros(shape, *, dtype=None):
    """A tensor of zeros with a single scalar of storage."""
    return _constant(tuple(Axis(n) for n in as_dimension_tuple(shape)), 0, dtype)


def _like(a, value, dtype):
    g = as_tensor_network(a)
    if dtype is None:
        dtype = a.dtype if isinstance(a, Operator) else g.dtype
    return _constant(
        g.signature.axes, value, dtype, len(g.outputs), next(iter(array_leaves(g)), None)
    )


def ones_like(a, *, dtype=None):
    """Ones with the operand's axes, matrix cut and dtype."""
    return _like(a, 1, dtype)


def zeros_like(a, *, dtype=None):
    """Zeros with the operand's axes, matrix cut and dtype."""
    return _like(a, 0, dtype)


def broadcast_to(a, shape):
    """Right-align axes, introducing a free wire for each broadcast coordinate."""
    g, shape = as_tensor_network(a), as_dimension_tuple(shape)
    old = g.signature.axes
    extra = len(shape) - len(old)
    if extra < 0:
        raise ValueError("broadcast target has fewer dimensions than the operand")
    wires, ports = list(g.wires), []
    for i, n in enumerate(shape):
        j = i - extra
        if j >= 0 and old[j].size == n:
            ports.append((g.output_ports + g.input_ports)[j])
        else:
            if j >= 0 and old[j].size != 1:
                raise ValueError(f"cannot broadcast axis of size {old[j].size} to {n}")
            ports.append(len(wires))
            wires.append(Wire(Axis(n)))
    return _boundary(g, tuple(ports), len(g.outputs) + extra, wires=tuple(wires))


def moveaxis(a, source, destination):
    """Move axes simultaneously, preserving the order of all remaining axes."""
    g = as_tensor_network(a)
    rank = len(g.signature.axes)
    src, dst = distinct_axis_positions(source, rank), distinct_axis_positions(destination, rank)
    if len(src) != len(dst):
        raise ValueError("source and destination must have equally many axes")
    order = [i for i in range(rank) if i not in src]
    for j, i in sorted(zip(dst, src, strict=True)):
        order.insert(j, i)
    return g.transpose(order)


def swapaxes(a, axis1, axis2):
    """Exchange two free axes."""
    g = as_tensor_network(a)
    i, j = normalize_axis_positions((axis1, axis2), len(g.signature.axes))
    order = list(range(len(g.signature.axes)))
    order[i], order[j] = j, i
    return g.transpose(order)


def squeeze(a, axis=None):
    """Remove singleton boundary ports without changing generator storage."""
    g = as_tensor_network(a)
    axes = g.signature.axes
    drop = (
        {i for i, x in enumerate(axes) if x.size == 1}
        if axis is None
        else set(distinct_axis_positions(axis, len(axes)))
    )
    if any(axes[i].size != 1 for i in drop):
        raise ValueError("squeeze requires size-one axes")
    ports = tuple(w for i, w in enumerate(g.output_ports + g.input_ports) if i not in drop)
    return _boundary(g, ports, len(g.outputs) - sum(i < len(g.outputs) for i in drop))


def expand_dims(a, axis):
    """Insert singleton axes at the requested positions in the output tensor."""
    g, axes = as_tensor_network(a), as_dimension_tuple(axis)
    rank = len(g.signature.axes) + len(axes)
    added = distinct_axis_positions(axes, rank)
    old = iter(g.output_ports + g.input_ports)
    ports = tuple(len(g.wires) + added.index(i) if i in added else next(old) for i in range(rank))
    cut = len(g.outputs)
    for i in sorted(added):
        if i <= cut:
            cut += 1
    return _boundary(g, ports, cut, wires=g.wires + (Wire(Axis(1)),) * len(added))


def reshape(a, shape):
    """Group or split consecutive axes in C order, preserving factor boundaries."""
    return as_tensor_network(a).reshape(as_dimension_tuple(shape))


def repeat(a, repeats, axis=None):
    """Repeat each entry a uniform, static integer number of times."""
    g = reshape(a, (-1,)) if axis is None else as_tensor_network(a)
    (i,) = distinct_axis_positions(0 if axis is None else axis, len(g.signature.axes))
    try:
        count = index(repeats)
    except TypeError:
        try:
            counts = as_dimension_tuple(repeats)
        except TypeError as error:
            raise TypeError("repeat requires a static uniform integer count") from error
        if len(counts) not in (1, g.signature.axes[i].size) or len(set(counts)) > 1:
            raise ValueError("repeat requires a uniform integer count along the axis")
        count = counts[0] if counts else 0
    if count < 0:
        raise ValueError("repeat count must be nonnegative")
    return _replicate(g, i, count, after=True)


def _replicate(g, i, count, *, after):
    # Insert an independent copy index beside the source index, then fuse the pair.
    shape = list((g.outputs * g.inputs).shape)
    ports = list(g.output_ports + g.input_ports)
    ports.insert(i + after, len(g.wires))
    expanded = _boundary(
        g, tuple(ports), len(g.outputs) + (i < len(g.outputs)), wires=(*g.wires, Wire(Axis(count)))
    )
    shape[i] *= count
    return reshape(expanded, shape)


def tile(a, reps):
    """Tile each axis by its static integer multiplicity."""
    g, reps = as_tensor_network(a), as_dimension_tuple(reps)
    if any(n < 0 for n in reps):
        raise ValueError("tile counts must be nonnegative")
    rank = len(g.signature.axes)
    if len(reps) > rank:
        g = expand_dims(g, tuple(range(len(reps) - rank)))
    for i, count in enumerate((1,) * max(0, rank - len(reps)) + reps):
        if count != 1:
            g = _replicate(g, i, count, after=False)
    return g


def multiply(a, b):
    """Elementwise multiplication, broadcasting tensor axes in NumPy order."""
    if isinstance(a, Operator) and isinstance(b, Operator) and a.shape == b.shape:
        if not isinstance(a, TensorNetwork) and not isinstance(b, TensorNetwork):
            return multiply_operators(a, b)
    left, right = as_tensor_network(a), as_tensor_network(b)
    shape = np.broadcast_shapes(
        left.signature.outputs.shape + left.signature.inputs.shape,
        right.signature.outputs.shape + right.signature.inputs.shape,
    )
    left, right = broadcast_to(left, shape), broadcast_to(right, shape)
    if left.signature != right.signature:
        right = right._recut(range(len(left.outputs)), range(len(left.outputs), len(shape)))
    return left.multiply(right)
