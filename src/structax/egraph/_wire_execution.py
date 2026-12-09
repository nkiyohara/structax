"""Wire, star and tensor contraction actions."""

from __future__ import annotations

from functools import reduce
from math import prod
from operator import mul

from .. import checks
from .. import kernels as k
from ..algebra.evaluate import permute_action
from ..algebra.star import apply_star, gram_matrix
from ..algebra.topology import permutation_sign
from ..backends import canonical_dtype
from ..operators.helpers import promote_dtypes
from ._linear_map import ExecutableLinearMap, _dense, _inexact, _stack, _status
from .contraction import compile_contraction
from .contraction import wire_einsum as _einsum


def _wire(binding, weights):
    key, conjugated = binding
    a = weights[key]
    return a.conj() if conjugated else a


def _network(node, tree, parts, bindings, like):
    """Lower a selected legacy e-class representation."""
    sources = [p.like for p in parts] + [bindings[w[0]] for w in node.wire_weights if w is not None]
    if sources:
        dtype = promote_dtypes(*(canonical_dtype(s) for s in sources))
        like = (
            sources[0]
            if canonical_dtype(sources[0]) == dtype
            else k.ones((), like=sources[0], dtype=dtype)
        )
    evaluate = compile_contraction(
        node,
        tree,
        lambda i: parts[i].tensor,
        lambda i, x, _: parts[i].action(x),
        tuple(p.sig for p in parts),
        lambda w: _wire(node.wire_weights[w], bindings),
        like,
        canonical_dtype(like),
        contract=_einsum,
    )
    if not tree.action:
        return _dense(node.signature, evaluate(None))

    def action(b):
        if b.shape[1] == 0:
            return k.zeros((node.signature.outputs.size, 0), dtype=canonical_dtype(b), like=b)
        return _stack([evaluate(b[:, j]).reshape((-1,)) for j in range(b.shape[1])], axis=1)

    return ExecutableLinearMap(node.signature, like, action)


def _permutation(node, like):
    axes = node.as_axis_permutation
    sig = node.signature
    inverse = tuple(axes.index(i) for i in range(len(axes)))

    def action(x):
        return permute_action(x, sig.inputs.shape, axes)

    def adjoint(x):
        return permute_action(x, sig.outputs.shape, inverse)

    def determinant():
        return (
            k.constant(value=permutation_sign(sig.inputs.shape, axes), dtype="real"),
            k.constant(value=0, dtype="real"),
        )

    return ExecutableLinearMap(
        sig, like, action, adjoint, determinant, adjoint, permutation=(sig.inputs.shape, axes)
    )


def _wire_map(node, parts, bindings, like):
    sig = node.signature
    layout = node.star_incidence
    entries = [
        p.tensor.conj() if c else p.tensor for p, c in zip(parts, node.conjugated, strict=True)
    ]
    weight = node.wire_weights[layout.rank_wire]
    if weight is not None:
        weight = _wire(weight, bindings)
    dtype = promote_dtypes(
        *(canonical_dtype(a) for a in entries),
        canonical_dtype(weight) if weight is not None else None,
    )
    entries = [k.astype(a, dtype=dtype) for a in entries]
    rows, cols = layout.side_matrices(entries)
    weights = None if weight is None else k.astype(weight, dtype=dtype)
    data = (
        rows,
        cols,
        weights,
        node.wire_axes[layout.rank_wire].size,
        (sig.outputs.size, sig.inputs.size),
    )

    def action(x):
        return apply_star(*data, k.astype(x, dtype=promote_dtypes(dtype, canonical_dtype(x))))

    return ExecutableLinearMap(sig, entries[0], action, star_incidence=data)


def _wire_squared(data):
    rows, cols, weights, rank, shape = data
    factors = (rows or ()) + (cols or ())
    factors = tuple(_inexact(f) for f in factors)
    if weights is not None:
        weights = _inexact(weights)
    if not rank or 0 in shape:
        return k.real(k.zeros((), dtype=canonical_dtype(factors[0]), like=factors[0])), 0
    if rows is None or cols is None:
        norms = reduce(mul, (k.sum(k.real(f.conj() * f), axis=0) for f in factors))
        if weights is not None:
            norms = norms * k.real(weights.conj() * weights)
        return k.sum(norms), 0
    if len(factors) == 1:
        columns = factors[0] if weights is None else factors[0] * weights
        entries = k.sum(columns, axis=1)
        squared = k.sum(k.real(entries.conj() * entries))
        scale = k.max(k.sum(k.abs(columns), axis=1))
        return squared, _status(
            k.eq(scale, 0) | (k.max(k.abs(entries)) > checks.tolerance(rank, entries.dtype) * scale)
        )
    core = gram_matrix(factors)
    if weights is not None:
        core = weights.conj()[:, None] * core * weights
    squared = k.real(k.sum(core))
    magnitude = k.sum(k.abs(core))
    terms = rank**2 + sum(f.shape[0] for f in factors)
    return squared, _status(
        (k.eq(magnitude, 0) | (squared > checks.tolerance(terms, core.dtype) * magnitude))
        & k.isfinite(magnitude)
    )


def _wire_variance(parts, identity_weight):
    rows, cols, weights, rank, shape = parts[0].star_incidence
    d = parts[1].diagonal
    if rows is None:
        factors = cols
        if parts[2:]:
            factors = tuple(
                q.apply_h(f.conj()).conj() for q, f in zip(parts[2:], factors, strict=True)
            )
        if weights is not None:
            d = d * k.real(weights.conj() * weights)
        squares = tuple(k.real(f.conj() * f) for f in factors)
        return apply_star(squares, None, None, rank, (prod(f.shape[0] for f in factors), rank), d)
    squares = tuple(k.real(f.conj() * f) for f in rows)
    if identity_weight:
        values = reduce(mul, (k.sum(s, axis=0) for s in squares))
    else:
        values = apply_star(None, squares, None, rank, (rank, shape[0]), d)
    return values if weights is None else values * k.real(weights.conj() * weights)
