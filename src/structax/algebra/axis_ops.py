"""Structured one-dimensional maps and their action on arbitrary tensor axes."""

from functools import partial, singledispatch
from math import comb
from numbers import Integral
from operator import index

import numpy as np

from .. import kernels
from ..backends import backend_of, canonical_dtype, use_backend
from ..fields import array_leaves
from ..operators import Selection, banded, block_diag, identity
from ..operators.builders import permutation_from_bijection
from ..properties import assume, hermitian, isometry, symmetric, unitary
from .hypergraph import OpenHypergraph, axis_positions, spider
from .numpy_ops import dimensions, expand_dims, graph, positions
from .space import Axis, Signature, Space


def _apply_axis(g, axis, make, *args):
    # Expose the selected index as the domain of the small map. The other
    # indices travel as RHS columns, with their original order restored below.
    arrays = array_leaves(g)
    with use_backend(backend_of(*arrays).name):
        op = make(g.signature.axes[axis].size, *args, like=next(iter(arrays), None))
    if op.dtype is None and isinstance(g.dtype, np.dtype):
        op = op.astype(g.dtype)
    axes = g.signature.axes
    other = tuple(i for i in range(len(axes)) if i != axis)
    rhs = g.repartition((axis,), other)
    output = axes[axis] if op.shape[0] == axes[axis].size else Axis(op.shape[0])
    local = OpenHypergraph.atom(op, Signature(rhs.cod, Space((output,))))
    applied = local.compose(rhs)
    order = tuple(0 if i == axis else 1 + other.index(i) for i in range(len(axes)))
    return applied.repartition(order[: len(g.cod)], order[len(g.cod) :])


def _vector_map(a, axis, make, dtype=None):
    if isinstance(a, Integral):
        n = Axis(a).size
        positions(axis, 1)
        return make(n, dtype)
    g = graph(a)
    (i,) = positions(axis, len(g.signature.axes))
    if dtype is not None and canonical_dtype(dtype) != g.dtype:
        g = g.astype(dtype)
    return _apply_axis(g, i, make, g.dtype)


def _indices(n, like):
    return kernels.arange(n=n) if like is None else kernels.arange(like, n=n)


def _flip(n, *, like=None):
    return assume(
        permutation_from_bijection(kernels.flip(_indices(n, like))), hermitian, symmetric, unitary
    )


def flip(n_or_a, axis=None):
    """Reverse a vector space or any subset of the free tensor axes."""
    if isinstance(n_or_a, Integral):
        n = Axis(n_or_a).size
        return _flip(n) if positions(axis, 1) else identity(n)
    g = graph(n_or_a)
    for i in positions(axis, len(g.signature.axes)):
        g = _apply_axis(g, i, _flip)
    return g


def _roll(n, shift, *, like=None):
    indices = _indices(n, like)
    if n:
        indices = (indices - shift % n) % n
    return assume(permutation_from_bijection(indices), unitary)


def roll(n_or_a, shift, axis=None):
    """Cyclic shift, flattening in C order when a tensor has no specified axis."""
    vector = isinstance(n_or_a, Integral)
    g = None if vector else graph(n_or_a)
    shifts = dimensions(shift)
    if axis is None:
        if vector:
            return _roll(Axis(n_or_a).size, sum(shifts))
        shape = (g.cod * g.dom).shape
        flat = _apply_axis(g.reshape((-1,)), 0, _roll, sum(shifts))
        restored = flat.reshape(shape)
        return restored.repartition(range(len(g.cod)), range(len(g.cod), len(shape)))
    axes, shifts = np.broadcast_arrays(dimensions(axis), shifts)
    if vector:
        axis_positions(axes, 1)
        return _roll(Axis(n_or_a).size, sum(map(index, shifts)))
    for i, k in zip(axes, shifts, strict=True):
        (i,) = positions(i, len(g.signature.axes))
        g = _apply_axis(g, i, _roll, index(k))
    return g


def _interval(start, stop, n, like):
    indices = _indices(stop - start, like) + start
    return Selection(indices, n, distinct=True, interval=(start, stop))


def _pad(n, width, *, like=None):
    left, right = map(index, width)
    if min(left, right) < 0:
        raise ValueError("pad widths must be nonnegative")
    return assume(_interval(left, left + n, left + n + right, like).H, isometry)


def pad(n_or_a, pad_width, axis=None):
    """Zero-pad selected axes. A vector-space padding map is a selection adjoint."""
    vector = isinstance(n_or_a, Integral)
    g = None if vector else graph(n_or_a)
    axes = positions(axis, 1 if vector else len(g.signature.axes))
    widths = np.broadcast_to(pad_width, (len(axes), 2))
    if vector:
        return _pad(Axis(n_or_a).size, widths[0]) if axes else identity(n_or_a)
    for i, width in zip(axes, widths, strict=True):
        g = _apply_axis(g, i, _pad, width)
    return g


def concatenate(operators, axis=0):
    """Join tensor slices as a block column on the selected axis."""
    graphs = tuple(map(graph, operators))
    if not graphs:
        raise ValueError("concatenate requires at least one operand")
    if axis is None:
        graphs = tuple(g.reshape((-1,)) for g in graphs)
        axis = 0
    first = graphs[0]
    rank = len(first.signature.axes)
    (i,) = positions(axis, rank)
    rest = tuple(j for j in range(rank) if j != i)
    if any(len(g.signature.axes) != rank for g in graphs):
        raise ValueError("concatenate operands must have equal rank")
    axes = first.signature.axes
    if any(any(g.signature.axes[j] != axes[j] for j in rest) for g in graphs):
        raise ValueError("concatenate needs matching axes outside the concatenation axis")
    if len(graphs) == 1:
        return first
    # Place each tensor state in its own block, then supply every block a unit
    # coefficient. The sum axis leads the C-order flattening within each block.
    column = block_diag(*(g.repartition((i, *rest), ()) for g in graphs))
    joined = Axis(sum(g.signature.axes[i].size for g in graphs))
    batch = Axis(len(graphs))
    sig = Signature(Space((batch,)), Space((joined, *(axes[j] for j in rest))))
    coefficients = kernels.ones(
        (batch.size,), dtype=column.dtype or "real", like=next(iter(array_leaves(column)), None)
    )
    result = OpenHypergraph.atom(column, sig).compose(spider(batch, inputs=0, weight=coefficients))
    order = tuple(0 if j == i else rest.index(j) + 1 for j in range(rank))
    return result.repartition(order[: len(first.cod)], order[len(first.cod) :])


def stack(operators, axis=0):
    """Insert an axis and concatenate equally shaped operands along it."""
    return concatenate((expand_dims(a, axis) for a in operators), axis)


def _difference(n, dtype, order, *, like=None):
    if dtype is not None and dtype not in ("real", "complex"):
        dtype = canonical_dtype(dtype)
    if order == 0:
        return identity(n, dtype=dtype)
    if dtype == np.dtype(bool):
        raise TypeError("Boolean diff requires XOR, which is not a linear difference stencil")
    if order >= n:
        empty = _interval(0, 0, n, like)
        return empty.astype(dtype) if isinstance(dtype, np.dtype) else empty
    dtype = dtype if dtype is not None else "real"
    bands = []
    for i in range(order + 1):
        coefficient = (-1) ** (order - i) * comb(order, i)
        # Fixed-width integer differences use modular arithmetic, including
        # the negative coefficients of an unsigned stencil.
        if isinstance(dtype, np.dtype) and dtype.kind in "iu":
            bounds = np.iinfo(dtype)
            coefficient = (coefficient - int(bounds.min)) % (1 << bounds.bits) + int(bounds.min)
        bands.append(kernels.ones((n - i,), dtype=dtype, like=like) * coefficient)
    return _interval(0, n - order, n, like) @ banded(bands, range(order + 1))


def diff(n_or_a, order=1, *, axis=-1, dtype=None):
    """Forward linear differences on numeric arrays. Boolean XOR differences are unsupported."""
    order = index(order)
    if order < 0:
        raise ValueError("difference order must be nonnegative")
    return _vector_map(n_or_a, axis, partial(_difference, order=order), dtype)


@singledispatch
def cumsum(n_or_a, *, axis=-1, dtype=None):
    """Inclusive prefix sum along a free axis, or the rank-one triangular map on n entries."""
    g = graph(n_or_a)
    if axis is None:
        g, axis = g.reshape((-1,)), 0
    if dtype is None:
        dtype = g.accumulation_dtype()
    return _vector_map(
        g, axis, lambda n, dt, like: cumsum.dispatch(Integral)(n, dtype=dt, like=like), dtype
    )
