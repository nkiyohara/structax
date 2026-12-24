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
from ..operators.base import as_tensor_network
from ..operators.builders import permutation_from_bijection
from ..properties import assume, hermitian, isometric, symmetric, unitary
from .network import TensorNetwork
from .numpy_ops import as_dimension_tuple, distinct_axis_positions, expand_dims
from .space import Axis, Signature, TensorSpace


def _apply_axis(g, axis, make, *args):
    # Expose the selected index as the domain of the small map. The other
    # indices travel as RHS columns, with their original order restored below.
    arrays = array_leaves(g)
    with use_backend(backend_of(*arrays).name):
        op = make(g.signature.axes[axis].size, *args, like=next(iter(arrays), None))
    if op.dtype is None and isinstance(g.dtype, np.dtype) and g.dtype.kind != "b":
        op = op.astype(g.dtype)
    axes = g.signature.axes
    other = tuple(i for i in range(len(axes)) if i != axis)
    rhs = g._recut((axis,), other)
    output = axes[axis] if op.shape[0] == axes[axis].size else Axis(op.shape[0])
    local = TensorNetwork.from_array(
        op, signature=Signature(inputs=rhs.outputs, outputs=TensorSpace((output,)))
    )
    applied = local.compose(rhs)
    order = tuple(0 if i == axis else 1 + other.index(i) for i in range(len(axes)))
    return applied._recut(order[: len(g.outputs)], order[len(g.outputs) :])


def _vector_map(a, axis, make, dtype=None):
    g = as_tensor_network(a)
    (i,) = distinct_axis_positions(axis, len(g.signature.axes))
    if dtype is not None and canonical_dtype(dtype) != g.dtype:
        g = g.astype(dtype)
    return _apply_axis(g, i, make, g.dtype)


def _indices(n, like):
    return kernels.arange(n=n) if like is None else kernels.arange(like, n=n)


def _flip(n, *, like=None):
    return assume(
        permutation_from_bijection(kernels.flip(_indices(n, like))), hermitian, symmetric, unitary
    )


def reversal(n):
    """Permutation that reverses n coordinates."""
    return _flip(Axis(n).size)


def _array_network(a, builder):
    if isinstance(a, Integral):
        raise TypeError(f"use stx.structures.{builder} for a size-based operator")
    return as_tensor_network(a)


def flip(a, axis=None):
    """Reverse the selected tensor axes."""
    g = _array_network(a, "reversal")
    for i in distinct_axis_positions(axis, len(g.signature.axes)):
        g = _apply_axis(g, i, _flip)
    return g


def _roll(n, shift, *, like=None):
    indices = _indices(n, like)
    if n:
        indices = (indices - shift % n) % n
    return assume(permutation_from_bijection(indices), unitary)


def cyclic_shift(n, shift):
    """Permutation that cyclically shifts n coordinates."""
    return _roll(Axis(n).size, index(shift))


def roll(a, shift, axis=None):
    """Cyclic shift, flattening in C order when a tensor has no specified axis."""
    g = _array_network(a, "cyclic_shift")
    shifts = as_dimension_tuple(shift)
    if axis is None:
        shape = (g.outputs * g.inputs).shape
        flat = _apply_axis(g.reshape((-1,)), 0, _roll, sum(shifts))
        restored = flat.reshape(shape)
        return restored._recut(range(len(g.outputs)), range(len(g.outputs), len(shape)))
    axes, shifts = np.broadcast_arrays(as_dimension_tuple(axis), shifts)
    for i, k in zip(axes, shifts, strict=True):
        (i,) = distinct_axis_positions(i, len(g.signature.axes))
        g = _apply_axis(g, i, _roll, index(k))
    return g


def _interval(start, stop, n, like):
    indices = _indices(stop - start, like) + start
    return Selection(indices, n, distinct=True, interval=(start, stop))


def _pad(n, width, *, like=None):
    left, right = map(index, width)
    if min(left, right) < 0:
        raise ValueError("pad widths must be nonnegative")
    return assume(_interval(left, left + n, left + n + right, like).H, isometric)


def zero_padding(n, pad_width):
    """Embed n coordinates between zero-padded margins."""
    return _pad(Axis(n).size, np.broadcast_to(pad_width, (2,)))


def pad(a, pad_width, axis=None):
    """Zero-pad selected axes. A vector-space padding map is a selection adjoint."""
    g = _array_network(a, "zero_padding")
    axes = distinct_axis_positions(axis, len(g.signature.axes))
    widths = np.broadcast_to(pad_width, (len(axes), 2))
    for i, width in zip(axes, widths, strict=True):
        g = _apply_axis(g, i, _pad, width)
    return g


def concatenate(operators, axis=0):
    """Join tensor slices as a block column on the selected axis."""
    graphs = tuple(map(as_tensor_network, operators))
    if not graphs:
        raise ValueError("concatenate requires at least one operand")
    if axis is None:
        graphs = tuple(g.reshape((-1,)) for g in graphs)
        axis = 0
    first = graphs[0]
    rank = len(first.signature.axes)
    (i,) = distinct_axis_positions(axis, rank)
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
    column = block_diag(*(g._recut((i, *rest), ()) for g in graphs))
    joined = Axis(sum(g.signature.axes[i].size for g in graphs))
    batch = Axis(len(graphs))
    sig = Signature(
        inputs=TensorSpace((batch,)), outputs=TensorSpace((joined, *(axes[j] for j in rest)))
    )
    coefficients = kernels.ones(
        (batch.size,), dtype=column.dtype or "real", like=next(iter(array_leaves(column)), None)
    )
    result = TensorNetwork.from_array(column, signature=sig).compose(
        TensorNetwork.from_wire(batch, inputs=0, weight=coefficients)
    )
    order = tuple(0 if j == i else rest.index(j) + 1 for j in range(rank))
    return result._recut(order[: len(first.outputs)], order[len(first.outputs) :])


def stack(operators, axis=0):
    """Insert an axis and concatenate equally shaped operands along it."""
    return concatenate((expand_dims(a, axis) for a in operators), axis)


def _difference(n, dtype, order, *, like=None):
    if order < 0:
        raise ValueError("difference order must be nonnegative")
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


def finite_difference(n, order=1, *, dtype=None):
    """Forward finite-difference stencil on n coordinates."""
    return _difference(Axis(n).size, dtype, index(order))


def diff(a, n=1, axis=-1, *, dtype=None):
    """Forward linear differences along a tensor axis."""
    return _vector_map(
        _array_network(a, "finite_difference"), axis, partial(_difference, order=index(n)), dtype
    )


@singledispatch
def prefix_sum_kernel(n, *, dtype, like=None):
    """Construct a prefix-sum map using the registered triangular structure."""
    raise TypeError("prefix sum size must be an integer")


def prefix_sum(n, *, dtype=None):
    """Inclusive prefix-sum operator on n coordinates."""
    return prefix_sum_kernel(Axis(n).size, dtype=dtype)


def cumsum(a, axis=None, *, dtype=None):
    """Inclusive prefix sums along a tensor axis."""
    g = _array_network(a, "prefix_sum")
    if axis is None:
        g, axis = g.reshape((-1,)), 0
    if dtype is None:
        dtype = g._accumulation_dtype()
    return _vector_map(
        g, axis, lambda n, dt, like: prefix_sum_kernel(int(n), dtype=dt, like=like), dtype
    )
