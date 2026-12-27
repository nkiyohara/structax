"""Thin products, row-wise contractions and push-through witnesses."""

from math import prod

from .. import kernels as k
from ..algebra import TensorNetwork
from ..fields import literal_one
from ..ir import ask
from ..ir.trace import current
from ..operators import (
    Dense,
    Identity,
    Inverse,
    Kronecker,
    Linear,
    Operator,
    Product,
    Sum,
    block,
    block_diag,
    identity,
    multi_dot,
    same,
)
from ..operators.helpers import weight_value
from ..properties import (
    invertible,
)
from ..queries import (
    apply,
    diagonal,
)
from ..rules import forms as factored_forms
from ..rules.core import factorization, properties_of
from ..rules.forwarding import as_original
from . import update_parts as updates

PROOF = "Structax.SelectionLowRank."


def thin_parts(a: Operator) -> tuple[Operator, Operator] | None:
    """Split a product at its smallest inner dimension, when strictly thin."""
    if not isinstance(a, Product):
        return None
    dimensions = [int(p.shape[1]) for p in a.factors[:-1]]
    rank = min(dimensions)
    if rank >= min(map(int, a.shape)):
        return None
    cut = dimensions.index(rank) + 1
    return multi_dot(a.factors[:cut]), multi_dot(a.factors[cut:])


lowrank = factored_forms.FactoredForm(
    "low-rank", thin_parts, part_names=("left factor", "right factor")
)


def rowwise_layout(a):
    transform = ()
    if isinstance(a, Product) and len(a.factors) == 2:
        a, change = a.factors
        if not isinstance(change, Kronecker):
            return None
        transform = change.factors
    if not isinstance(a, TensorNetwork):
        return None
    layout = a.star_incidence()
    if layout is None or layout.row_labels is not None or len(layout.column_labels) < 2:
        return None
    if transform and tuple(p.shape[0] for p in transform) != a.inputs.shape:
        return None
    return a, layout, transform


def rowwise_gram_entries(a, middle, dtype, *, diagonal_only=False):
    """Contract a rowwise Gram with a diagonal middle in the product of its mode spaces."""
    from ..egraph.contraction import wire_einsum

    layout = rowwise_layout(a)
    if layout is None or not factored_forms.diagonal_expression(middle):
        return None
    a, layout, transform = layout
    _, modes, weight, _ = a._star_factors(layout, dtype)
    if transform:
        modes = tuple(
            as_original(ask(apply(part.T, mode)), dtype)
            for part, mode in zip(transform, modes, strict=True)
        )
    weights = None if isinstance(middle, Identity) else as_original(ask(diagonal(middle)), dtype)
    if weight is not None:
        squares = k.conj(weight) * weight
        weights = squares if weights is None else weights * squares
    rows = tuple(range(1, len(modes) + 1))
    ports = tuple((i, 0) for i in rows)
    if diagonal_only:
        values = tuple(k.conj(m) * m for m in modes)
        output = rows
    else:
        cols = tuple(range(len(modes) + 1, 2 * len(modes) + 1))
        values = (*tuple(k.conj(m) for m in modes), *modes)
        ports += tuple((i, 0) for i in cols)
        output = rows + cols
    if weights is not None:
        values += (weights,)
        ports += ((0,),)
    result = wire_einsum(values, ports, output)
    size = prod(m.shape[0] for m in modes)
    return result.reshape((size,) if diagonal_only else (size, size))


def capacitance_entries(a, dtype):
    """Form a Woodbury core I + w P U from stored or streamed thin columns."""
    if not isinstance(a, Sum) or len(a.terms) != 2:
        return None
    unit, product = a.terms
    shift, weight = a.weights
    if not isinstance(unit, Identity) or not literal_one(shift) or not isinstance(product, Product):
        return None
    basis = product.factors[-1]
    if basis.shape[1] >= basis.shape[0]:
        return None
    if isinstance(basis, Dense):
        columns = as_original(basis.in_orientation(basis.matrix), dtype)
        projected = as_original(ask(apply(multi_dot(product.factors[:-1]), columns)), dtype)
    elif (
        isinstance(basis, Linear)
        and (limit := current().dense_entry_limit) is not None
        and prod(map(int, basis.shape)) > limit
    ):
        # Applying an implicit tall basis to the entire identity would
        # materialize it. Stream the action of the whole product instead.
        rank = basis.shape[1]

        def column(j):
            return ask(apply(product, k.one_hot(j, n=rank, dtype=dtype)))

        projected = k.map(column, k.arange(n=rank), count=rank, column_loop=True).T
    elif len(product.factors) == 3 and updates.adjoint_update_bases(product.factors[0], basis):
        projected = rowwise_gram_entries(basis, product.factors[1], dtype)
        if projected is None:
            return None
    else:
        return None
    if not literal_one(weight):
        projected = weight_value(weight, dtype) * projected
    return k.eye(n=unit.shape[0], dtype=dtype) + projected


def thin_requests(a: Product) -> tuple[factored_forms.FormRequest, factored_forms.FormRequest]:
    """Request stored thin factors, with the right factor represented adjointed."""
    left, right = thin_parts(a)
    return factored_forms.FormRequest(left, factored_forms.dense), factored_forms.FormRequest(
        right.H, factored_forms.dense
    )


@factorization(
    lowrank,
    where=lambda a: (
        len(a.terms) > 1
        and all(thin_parts(p) is not None for p in a.terms)
        and sum(thin_parts(p)[0].shape[1] for p in a.terms) < min(a.shape)
    ),
    proof=PROOF + "concat_lowrank",
)
def concat_lowrank(a: Sum):
    """Concatenate low-rank factors and place their weighted cores on a block diagonal."""
    parts = [thin_parts(p) for p in a.terms]
    left = block((tuple(u for u, _ in parts),))
    core = block_diag(
        *(
            identity(u.shape[1], dtype=a.dtype) * w
            for (u, _), w in zip(parts, a.weights, strict=True)
        )
    )
    right = block(tuple((v,) for _, v in parts))
    return left @ core @ right


def push_through_choices(a):
    """Structurally matched updated inverses immediately followed by their range factor."""
    for i, inverse in enumerate(a.factors[:-1]):
        if not isinstance(inverse, Inverse) or not isinstance(inverse.operand, Sum):
            continue
        coefficient = inverse.operand
        for j, update in enumerate(coefficient.terms):
            parts = factored_forms.congruent_product(update)
            if parts is None:
                continue
            basis, middle = parts
            if basis.shape[1] >= basis.shape[0]:
                continue
            factors = basis.factors if isinstance(basis, Product) else (basis,)
            stop = i + 1 + len(factors)
            if stop > len(a.factors) or not same(multi_dot(a.factors[i + 1 : stop]), basis):
                continue
            weights = tuple(w for k, w in enumerate(coefficient.weights) if k != j)
            terms = tuple(t for k, t in enumerate(coefficient.terms) if k != j)
            if not terms:
                continue
            base = Sum(weights, terms)
            if invertible not in properties_of(base):
                continue
            yield (
                ("update", update),
                (i, stop, base, basis, middle, basis.H, coefficient.weights[j]),
            )
