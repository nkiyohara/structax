"""NumPy tensor builders on ordered, codomain-first hypergraph boundaries."""

from dataclasses import replace
from operator import index

import numpy as np

from .. import kernels
from ..fields import array_leaves
from ..operators import Operator
from .einsum import _graph, _unify_types
from .generators import Spider
from .hypergraph import OpenHypergraph, axis_positions
from .space import Axis


def graph(a):
    return _graph(a if isinstance(a, Operator) or hasattr(a, "shape") else np.asarray(a))


def dimensions(value):
    try:
        return (index(value),)
    except TypeError:
        return tuple(map(index, value))


def positions(axis, rank):
    result = axis_positions(axis, rank)
    if len(set(result)) != len(result):
        raise ValueError("axis positions must be distinct")
    return result


def _boundary(g, ports, cut, **changes):
    return replace(
        g, cod_ports=ports[:cut], dom_ports=ports[cut:], properties=frozenset(), **changes
    )


def tensordot(a, b, axes=2):
    """Contract paired, equal-sized axes, retaining the other axes in operand order."""
    a, b = graph(a), graph(b)
    left, right = a.signature.axes, b.signature.axes
    try:
        count = index(axes)
    except TypeError:
        ia, ib = axes
        ia, ib = positions(ia, len(left)), positions(ib, len(right))
    else:
        if not 0 <= count <= min(len(left), len(right)):
            raise ValueError("contraction axis count exceeds operand rank or is negative")
        ia, ib = tuple(range(len(left) - count, len(left))), tuple(range(count))
    if len(ia) != len(ib) or any(left[i].size != right[j].size for i, j in zip(ia, ib)):
        raise ValueError("contracted axes must have matching lengths and sizes")
    factors, wires, rows, cols = a._union(b)
    pa, pb = a.cod_ports + a.dom_ports, rows + cols
    joins = tuple((pa[i], pb[j]) for i, j in zip(ia, ib, strict=True))
    factors, wires = _unify_types(factors, wires, joins)
    free = tuple(w for i, w in enumerate(pa) if i not in ia) + tuple(
        w for j, w in enumerate(pb) if j not in ib
    )
    cut = 1 if len(free) == 2 else len(free)
    return OpenHypergraph(
        tuple(factors), tuple(wires), free[:cut], free[cut:], a.scalar * b.scalar, joins
    )


def inner(a, b):
    """Bilinearly contract the final axes, or multiply by a scalar operand."""
    a, b = graph(a), graph(b)
    return tensordot(a, b, axes=((-1,), (-1,)) if a.signature.axes and b.signature.axes else 0)


def outer(a, b):
    """Outer product of the two C-order flattened operands."""
    return tensordot(reshape(a, (-1,)), reshape(b, (-1,)), axes=0)


def _constant(shape, value, dtype, cut=None, like=None):
    # Only the scalar carries storage. Each free spider broadcasts its value.
    make = kernels.ones if value else kernels.zeros
    g = graph(make((), dtype=dtype if dtype is not None else "real", like=like))
    ports = tuple(range(len(shape)))
    cut = len(shape) if cut is None else cut
    return _boundary(g, ports, cut, wires=tuple(Spider(axis) for axis in shape))


def ones(shape, *, dtype=None):
    """A tensor of ones with a single scalar of storage."""
    return _constant(tuple(Axis(n) for n in dimensions(shape)), 1, dtype)


def zeros(shape, *, dtype=None):
    """A tensor of zeros with a single scalar of storage."""
    return _constant(tuple(Axis(n) for n in dimensions(shape)), 0, dtype)


def _like(a, value):
    g = graph(a)
    dtype = a.dtype if isinstance(a, Operator) else g.dtype
    return _constant(g.signature.axes, value, dtype, len(g.cod), next(iter(array_leaves(g)), None))


def ones_like(a):
    """Ones with the operand's axes, matrix cut and dtype."""
    return _like(a, 1)


def zeros_like(a):
    """Zeros with the operand's axes, matrix cut and dtype."""
    return _like(a, 0)


def broadcast_to(a, shape):
    """Right-align axes, introducing a free spider for each broadcast coordinate."""
    g, shape = graph(a), dimensions(shape)
    old = g.signature.axes
    extra = len(shape) - len(old)
    if extra < 0:
        raise ValueError("broadcast target has fewer dimensions than the operand")
    wires, ports = list(g.wires), []
    for i, n in enumerate(shape):
        j = i - extra
        if j >= 0 and old[j].size == n:
            ports.append((g.cod_ports + g.dom_ports)[j])
        else:
            if j >= 0 and old[j].size != 1:
                raise ValueError(f"cannot broadcast axis of size {old[j].size} to {n}")
            ports.append(len(wires))
            wires.append(Spider(Axis(n)))
    return _boundary(g, tuple(ports), len(g.cod) + extra, wires=tuple(wires))


def moveaxis(a, source, destination):
    """Move axes simultaneously, preserving the order of all remaining axes."""
    g = graph(a)
    rank = len(g.signature.axes)
    src, dst = positions(source, rank), positions(destination, rank)
    if len(src) != len(dst):
        raise ValueError("source and destination must have equally many axes")
    order = [i for i in range(rank) if i not in src]
    for j, i in sorted(zip(dst, src, strict=True)):
        order.insert(j, i)
    return g.transpose(order)


def swapaxes(a, axis1, axis2):
    """Exchange two free axes."""
    g = graph(a)
    i, j = axis_positions((axis1, axis2), len(g.signature.axes))
    order = list(range(len(g.signature.axes)))
    order[i], order[j] = j, i
    return g.transpose(order)


def squeeze(a, axis=None):
    """Remove singleton boundary ports without changing generator storage."""
    g = graph(a)
    axes = g.signature.axes
    drop = (
        {i for i, x in enumerate(axes) if x.size == 1}
        if axis is None
        else set(positions(axis, len(axes)))
    )
    if any(axes[i].size != 1 for i in drop):
        raise ValueError("squeeze requires size-one axes")
    ports = tuple(w for i, w in enumerate(g.cod_ports + g.dom_ports) if i not in drop)
    return _boundary(g, ports, len(g.cod) - sum(i < len(g.cod) for i in drop))


def expand_dims(a, axis):
    """Insert singleton axes at positions in the output tensor."""
    g, axes = graph(a), dimensions(axis)
    rank = len(g.signature.axes) + len(axes)
    added = positions(axes, rank)
    old = iter(g.cod_ports + g.dom_ports)
    ports = tuple(len(g.wires) + added.index(i) if i in added else next(old) for i in range(rank))
    cut = len(g.cod)
    for i in sorted(added):
        if i <= cut:
            cut += 1
    return _boundary(g, ports, cut, wires=g.wires + (Spider(Axis(1)),) * len(added))


def reshape(a, shape):
    """Group or split consecutive axes in C order, preserving factor boundaries."""
    return graph(a).reshape(dimensions(shape))


def repeat(a, repeats, axis=None):
    """Repeat each entry a uniform, static integer number of times."""
    g = reshape(a, (-1,)) if axis is None else graph(a)
    (i,) = positions(0 if axis is None else axis, len(g.signature.axes))
    try:
        count = index(repeats)
    except TypeError:
        try:
            counts = dimensions(repeats)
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
    shape = list((g.cod * g.dom).shape)
    ports = list(g.cod_ports + g.dom_ports)
    ports.insert(i + after, len(g.wires))
    expanded = _boundary(
        g, tuple(ports), len(g.cod) + (i < len(g.cod)), wires=(*g.wires, Spider(Axis(count)))
    )
    shape[i] *= count
    return reshape(expanded, shape)


def tile(a, reps):
    """Tile each axis by its static integer multiplicity."""
    g, reps = graph(a), dimensions(reps)
    if any(n < 0 for n in reps):
        raise ValueError("tile counts must be nonnegative")
    rank = len(g.signature.axes)
    if len(reps) > rank:
        g = expand_dims(g, tuple(range(len(reps) - rank)))
    for i, count in enumerate((1,) * max(0, rank - len(reps)) + reps):
        if count != 1:
            g = _replicate(g, i, count, after=False)
    return g
