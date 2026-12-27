"""Graph coloring and sparse probing algorithms and rules."""

from collections import defaultdict
from itertools import chain
from operator import index
from typing import Any

import numpy as np

from .. import kernels
from ..backends import register_kinds
from ..calculus.derivatives import diagonal_pullback
from ..calculus.named import operator_product
from ..calculus.tangents import diagonal_tangent
from ..errors import Unsupported
from ..fields import array_leaves
from ..ir import ask
from ..ir.trace import current
from ..methods import ADI, GraphProbing
from ..operators import (
    Array,
    Inverse,
    Operator,
)
from ..queries import DiagonalEntries, apply, working_precision
from ..rules.core import Pullback, pullback, reduction, tangent


def _builder():
    try:
        return current()
    except LookupError:
        return None


def _action(a, x):
    return ask(apply(a, x)) if _builder() is not None else a.matvec(x)


def _pattern(rows, cols):
    rows, cols = tuple(map(index, rows)), tuple(map(index, cols))
    if len(rows) != len(cols):
        raise ValueError("rows and cols must have the same length")
    return rows, cols


def _check_pattern(rows, cols, m, n):
    if any(i < 0 or i >= m for i in rows) or any(j < 0 or j >= n for j in cols):
        raise ValueError("sparsity indices must be inside the operator's shape")


def _color(rows, cols, n, distance):
    colors = []
    incident = [set() for _ in range(n)]
    if distance == 1:
        used_by_row = defaultdict(set)
        for row, col in zip(rows, cols, strict=True):
            incident[col].add(row)
        for group in incident:
            used = set().union(*(used_by_row[row] for row in group))
            color = _first_unused(used)
            colors.append(color)
            for row in group:
                used_by_row[row].add(color)
    else:
        for row, col in zip(rows, cols, strict=True):
            incident[row].add(col)
            incident[col].add(row)
        for i, group in enumerate(incident):
            neighbours = chain(group, *(incident[j] for j in group))
            colors.append(_first_unused({colors[j] for j in neighbours if j < i}))
    return tuple(colors)


def _first_unused(used):
    color = 0
    while color in used:
        color += 1
    return color


def _distance(distance):
    if distance not in (1, 2):
        raise ValueError("distance must be 1 or 2")


def color_graph(rows, cols, n, *, distance=1) -> tuple[int, ...]:
    """Greedily color static columns in ascending order.

    At distance 1, columns conflict when they share a row. At distance 2,
    vertices conflict within two steps of the symmetrized graph.
    """
    _distance(distance)
    n = index(n)
    if n < 0:
        raise ValueError("n must be nonnegative")
    rows, cols = _pattern(rows, cols)
    _check_pattern(rows, cols, n, n)
    return _color(rows, cols, n, distance)


def _source(a):
    return next(iter(array_leaves(a)), None)


def _select(values, positions, indices):
    picks = kernels.concatenate(tuple(indices[i : i + 1] for i in positions))
    return kernels.gather(values, picks)


def _probes(a, colors, selected_colors):
    like = _source(a)
    n = a.shape[1]
    dtype = a.dtype if isinstance(a.dtype, np.dtype) else working_precision(a)
    groups = defaultdict(list)
    for i, color in enumerate(colors):
        groups[color].append(i)
    indices = kernels.arange(like, n=n)
    for color in selected_colors:
        positions = groups[color]
        picks = kernels.concatenate(tuple(indices[i : i + 1] for i in positions))
        values = kernels.ones((len(positions),), dtype=dtype, like=indices)
        yield kernels.scatter_add(values, picks, n=n)


def _recover(a, colors, rows, cols, action):
    if not rows:
        dtype = a.dtype if isinstance(a.dtype, np.dtype) else working_precision(a)
        return kernels.zeros((0,), dtype=dtype, like=_source(a))
    groups = defaultdict(list)
    for i, col in enumerate(cols):
        groups[colors[col]].append(i)
    indices = kernels.arange(_source(a), n=a.shape[0])
    pieces, order = [], []
    for probe, entries in zip(_probes(a, colors, groups), groups.values(), strict=True):
        image = action(probe)
        pieces.append(_select(image, (rows[k] for k in entries), indices))
        order.extend(entries)
    inverse_order = [0] * len(order)
    for i, index_in_result in enumerate(order):
        inverse_order[index_in_result] = i
    values = kernels.concatenate(pieces)
    return _select(values, inverse_order, kernels.arange(values, n=len(order)))


def probe_sparse(a: Operator, rows, cols) -> Array:
    """Read entries in the supplied sparsity pattern using colored products.

    The pattern must include all possible nonzeros. The returned vector follows
    the input order. This uses the operator's direct action outside a rule.
    """
    rows, cols = _pattern(rows, cols)
    m, n = map(int, a.shape)
    _check_pattern(rows, cols, m, n)
    colors = _color(rows, cols, n, 1)
    return _recover(a, colors, rows, cols, lambda x: _action(a, x))


def _graph_colors(a, method, offset):
    if offset:
        raise Unsupported("GraphProbing needs the main diagonal")
    m, n = map(int, a.shape)
    _check_pattern(method.rows, method.cols, m, n)
    if method.distance == 2 and m != n:
        raise Unsupported("distance-2 GraphProbing needs a square operator; use distance=1")
    indices = tuple(range(min(m, n)))
    colors = _color(method.rows + indices, method.cols + indices, n, method.distance)
    return colors, indices


_GRAPH_COLORING = "A. H. Gebremedhin, F. Manne and A. Pothen, SIAM Rev. 47 (2005)"
_INVERSE_PROBING = "J. M. Tang and Y. Saad, Numer. Linear Algebra Appl. 19 (2012)"


@reduction(
    DiagonalEntries,
    where=lambda a: not isinstance(a, Inverse),
    method=GraphProbing,
    guarantee="exact",
    proof="Structax.Preconditioning.probe_sparse",
    reference=_GRAPH_COLORING,
)
def diagonal_graph(a: Operator, method: GraphProbing, offset: int) -> Array:
    """Exact diagonal under the supplied sparsity promise, with one product per color."""
    colors, indices = _graph_colors(a, method, offset)
    return _recover(a, colors, indices, indices, operator_product(a, method))


@reduction(
    DiagonalEntries,
    method=GraphProbing,
    proof="Structax.Preconditioning.probe_inverse",
    reference=_INVERSE_PROBING,
)
def diagonal_inverse_graph(a: Inverse, method: GraphProbing, offset: int) -> Array:
    """Approximate the inverse diagonal by probing the coefficient's graph."""
    colors, indices = _graph_colors(a, method, offset)
    return _recover(a, colors, indices, indices, operator_product(a, method))


def is_inverse_graph(query):
    return isinstance(query.operator, Inverse) and isinstance(query.method, GraphProbing)


@pullback(
    DiagonalEntries,
    specializes=diagonal_pullback,
    where=is_inverse_graph,
    guarantee="numerical",
    proof="Structax.Preconditioning.probe_inverse_pullback",
)
def inverse_graph_pullback(query: DiagonalEntries, value: Array, cotangent: Array) -> Pullback:
    """Pair the same colored inverse probes with -A⁻¹ dA A⁻¹."""
    a, method = query.operator, query.method
    colors, _ = _graph_colors(a, method, query.offset)
    pairs = []
    adjoint_method = (
        method.inner_method._adjoint()
        if isinstance(method.inner_method, ADI)
        else method.inner_method
    )
    for probe in _probes(a, colors, dict.fromkeys(colors)):
        right = ask(apply(a, probe, method=method.inner_method))
        left = ask(apply(a.H, probe * cotangent, method=adjoint_method))
        pairs.append((kernels.conj(left), right))

    def scalar(operator):
        return (
            -sum(
                kernels.real(kernels.sum(left * ask(apply(operator.operand, right))))
                for left, right in pairs
            )
            if pairs
            else kernels.real(kernels.sum(cotangent))
        )

    return Pullback({}, scalar)


@tangent(
    DiagonalEntries,
    specializes=diagonal_tangent,
    where=is_inverse_graph,
    guarantee="numerical",
    proof="Structax.Preconditioning.probe_inverse_pullback",
)
def inverse_graph_tangent(query: DiagonalEntries, value: Array, d: Any) -> Array:
    """Recover each colored entry of -A⁻¹ dA A⁻¹ using equation-based solves."""
    a, method = query.operator, query.method
    colors, indices = _graph_colors(a, method, query.offset)

    def action(probe):
        right = ask(apply(a, probe, method=method.inner_method))
        change = d(lambda varied: ask(apply(varied.operator.operand, right)))
        return -ask(apply(a, change, method=method.inner_method))

    return _recover(a, colors, indices, indices, action)


register_kinds()

rules = (diagonal_graph, diagonal_inverse_graph, inverse_graph_pullback, inverse_graph_tangent)
__all__ = ["GraphProbing", "color_graph", "probe_sparse"]
