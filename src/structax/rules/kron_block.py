"""Block forms and low-rank updates on one axis of a Kronecker product."""

from collections.abc import Iterator
from functools import reduce
from operator import add, matmul
from typing import Any

from .. import kernels
from ..errors import Unsupported
from ..fields import map_leaves
from ..ir import ask
from ..operators import (
    Diagonal,
    Identity,
    Inverse,
    Kronecker,
    Operator,
    Permutation,
    Product,
    Stack,
    Sum,
    identity,
    inv,
    kron,
)
from ..operators.builders import _permutation_from_bijection
from ..properties import hermitian, positive_definite, positive_semidefinite
from ..queries import Diag, Query, Sample, SLogDet, apply, diagonal, sample, slogdet
from . import core, shapes
from .core import factorization, reduction, rewrite
from .factorizations import _diagonal_values

_DIAGONAL = (Diagonal, Identity)


def _grid(a):
    if not isinstance(a, Sum):
        return None
    terms = a.terms
    products = tuple(term for term in terms if isinstance(term, Kronecker))
    if not products or any(not isinstance(term, (*_DIAGONAL, Kronecker)) for term in terms):
        return None
    factors = products[0].factors
    if len(factors) != 2 or any(
        int(part.shape[0]) != int(part.shape[1]) or not int(part.shape[0]) for part in factors
    ):
        return None
    sizes = tuple(part.shape for part in factors)
    if any(tuple(part.shape for part in term.factors) != sizes for term in products):
        return None
    for axis in (0, 1):
        if all(isinstance(term.factors[axis], _DIAGONAL) for term in products):
            return axis, tuple(rows for rows, _ in sizes)
    return None


def _block_entries(values, widths, axis):
    values = kernels.reshape(values, shape=widths)
    return kernels.transpose(values) if axis else values


def _weighted(left, right):
    if type(left) is int and left == 1:
        return right
    return left if type(right) is int and right == 1 else left * right


def _on_axis(axis, selected, remaining):
    return kron(remaining, selected) if axis else kron(selected, remaining)


@factorization(
    shapes.blockwise,
    where=lambda a: _grid(a) is not None,
    proof="Structax.KronBlock.diagonal_kron_blockwise",
)
def kron_diagonal_to_stack(a: Sum) -> Operator:
    """A diagonal Kronecker axis gives one block per coordinate on that axis.
    A full-grid diagonal contributes its matching entries to each block."""
    axis, widths = _grid(a)
    count = widths[axis]
    weights, terms = (a.weights, a.terms) if isinstance(a, Sum) else ((1,), (a,))
    batched_weights, batched_terms = [], []
    diagonal_weights, diagonal_terms, diagonal_values = [], [], []
    arrays = {}

    def broadcast(value):
        if id(value) not in arrays:
            arrays[id(value)] = kernels.broadcast_to(value, shape=(count, *value.shape))
        return arrays[id(value)]

    def add_diagonal(weight, term, values):
        diagonal_weights.append(weight)
        diagonal_terms.append(term)
        diagonal_values.append(_weighted(weight, values))

    for weight, term in zip(weights, terms, strict=True):
        if isinstance(term, Kronecker):
            selected, remaining = term.factors[axis], term.factors[1 - axis]
            entries = None if isinstance(selected, Identity) else _diagonal_values(selected)
            if isinstance(remaining, Sum) and not remaining.properties:
                parts = zip(remaining.weights, remaining.terms, strict=True)
            else:
                parts = ((1, remaining),)
            for w, part in parts:
                w = _weighted(weight, w)
                if isinstance(part, _DIAGONAL):
                    values = _diagonal_values(part)
                    values = broadcast(values) if entries is None else entries[:, None] * values
                    add_diagonal(w, _on_axis(axis, selected, part), values)
                else:
                    if entries is not None:
                        w = _weighted(w, entries)
                    elif hasattr(w, "shape"):
                        w = broadcast(w)
                    batched_weights.append(w)
                    batched_terms.append(map_leaves(part, lambda _, v: broadcast(v)))
        else:
            add_diagonal(weight, term, _block_entries(_diagonal_values(term), widths, axis))

    definiteness = (hermitian, positive_semidefinite, positive_definite)
    if diagonal_terms:
        original = Sum(tuple(diagonal_weights), tuple(diagonal_terms))
        properties = core.properties_of(original).intersection(definiteness)
        batched_weights.append(1)
        batched_terms.append(Diagonal(reduce(add, diagonal_values), properties=properties))
    properties = core.properties_of(a).intersection(definiteness)
    body = Sum(tuple(batched_weights), tuple(batched_terms), properties=properties)
    if body.dtype != a.dtype:
        batched_terms[0] = identity(widths[1 - axis], a.dtype) @ batched_terms[0]
        body = Sum(tuple(batched_weights), tuple(batched_terms), properties=properties)
    blocks = Stack(body, count)
    if axis == 0:
        return blocks
    size = a.shape[0]
    indices = _block_entries(kernels.arange(n=size), widths, axis)
    basis = _permutation_from_bijection(kernels.reshape(indices, shape=(size,))).H
    return basis @ blocks @ basis.H


def _blockwise_query(query):
    a = query.operator
    if isinstance(query, Diag):
        return query.offset == 0 and isinstance(a, Inverse) and _grid(a.operand) is not None
    return isinstance(query, (SLogDet, Sample)) and _grid(a) is not None


@reduction(
    Query,
    where=_blockwise_query,
    forms=lambda a: (shapes.Request(a.operand if isinstance(a, Inverse) else a, shapes.blockwise),),
    proof="Structax.KronBlock.permute_kron_diagonal_blockwise",
)
def query_kron_blocks(query: Query, forms: Any):
    """A permutation preserves determinants and moves the samples and diagonal entries
    of the direct sum back to the original order."""
    basis, blocks = shapes.blockwise.parts(forms[0])
    if not isinstance(basis, (Identity, Permutation)):
        raise Unsupported("the block basis must be a permutation")
    if isinstance(query, SLogDet):
        return ask(slogdet(blocks))
    if isinstance(query, Sample):
        return ask(apply(basis, ask(sample(blocks, query.key, count=query.count))), columns=True)
    return ask(apply(basis, ask(diagonal(inv(blocks)))))


def _split(factor):
    if not isinstance(factor, Sum) or len(factor.terms) < 2:
        return None
    order = int(factor.shape[0])
    base = None
    rank = 0
    for i, term in enumerate(factor.terms):
        if isinstance(term, _DIAGONAL) and base is None:
            base = i
        elif isinstance(term, Product):
            rows = int(term.factors[-1].shape[0])
            columns = int(term.factors[0].shape[1])
            if max(rows, columns) >= order:
                return None
            rank += min(rows, columns)
        else:
            return None
    return (base, rank) if base is not None else None


def _split_choices(a):
    if not any(isinstance(term, Diagonal) for term in a.terms):
        return
    for index, term in enumerate(a.terms):
        if not isinstance(term, Kronecker) or len(term.factors) != 2:
            continue
        if any(int(part.shape[0]) != int(part.shape[1]) for part in term.factors):
            continue
        for axis, factor in enumerate(term.factors):
            split = _split(factor)
            if split is None:
                continue
            base, rank = split
            if rank * int(term.factors[1 - axis].shape[0]) < int(a.shape[0]):
                yield (f"axis {axis} of", term), (index, axis, base)


@rewrite(choices=_split_choices, proof="Structax.KronBlock.split_axis_lowrank")
def distribute_kron_lowrank_over_diagonal(
    a: Sum, *, choice: tuple[int, int, int]
) -> Iterator[Operator]:
    """Distribute one axis into a diagonal Kronecker term and explicit low-rank products.
    The products cannot be collected back into the Kronecker sum."""
    index, axis, base = choice
    factor, other = a.terms[index].factors[axis], a.terms[index].factors[1 - axis]
    unit = identity(other.shape[0], other.dtype)

    weight = a.weights[index]
    terms, weights = list(a.terms), list(a.weights)
    terms[index] = _on_axis(axis, factor.terms[base], other)
    weights[index] = _weighted(weight, factor.weights[base])
    for i, (inner_weight, update) in enumerate(zip(factor.weights, factor.terms, strict=True)):
        if i == base:
            continue
        left, *center, right = update.factors
        middle = reduce(matmul, center) if center else identity(left.shape[1], update.dtype)
        terms.append(
            _on_axis(axis, left, unit) @ _on_axis(axis, middle, other) @ _on_axis(axis, right, unit)
        )
        weights.append(_weighted(weight, inner_weight))
    yield Sum(tuple(weights), tuple(terms), properties=a.properties)


rules = (
    kron_diagonal_to_stack,
    query_kron_blocks,
    distribute_kron_lowrank_over_diagonal,
)
