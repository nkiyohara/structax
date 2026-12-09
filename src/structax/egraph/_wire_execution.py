"""Wire, star and tensor contraction actions."""

from __future__ import annotations

from functools import reduce
from math import prod
from operator import mul
from string import ascii_letters

from array_api_compat import array_namespace

from .. import checks
from .. import kernels as k
from ..algebra.evaluate import permute_action
from ..algebra.star import apply_star, gram_matrix
from ..algebra.topology import permutation_sign
from ..backends import canonical_dtype
from ..operators.helpers import promote_dtypes
from ._linear_map import ExecutableLinearMap, _dense, _inexact, _stack, _status


def _einsum(values, labels, output):
    # Renumber at each step, so total network size does not exhaust einsum labels.
    wires = dict.fromkeys(w for p in labels for w in p)
    symbols = dict(zip(wires, ascii_letters))

    def fmt(p):
        return "".join(symbols[w] for w in p)

    equation = ",".join(fmt(p) for p in labels) + "->" + fmt(output)
    xp = array_namespace(*values)
    dtype = xp.result_type(*(v.dtype for v in values))
    return xp.einsum(equation, *(xp.astype(v, dtype, copy=False) for v in values))


def _wire(binding, weights, xp):
    key, conjugated = binding
    a = xp.asarray(weights[key])
    return a.conj() if conjugated else a


def _network(node, tree, parts, bindings, like):
    """Reconstruct the planner's leaf order and surviving wires at every binary step."""
    sources = [p.like for p in parts] + [bindings[w[0]] for w in node.wire_weights if w is not None]
    if sources:
        dtype = promote_dtypes(*(canonical_dtype(s) for s in sources))
        like = (
            sources[0]
            if canonical_dtype(sources[0]) == dtype
            else k.ones((), like=sources[0], dtype=dtype)
        )
    xp = array_namespace(like)
    ports = list(node.ports)
    used = set(sum(node.ports, ()))
    if tree.action:
        used.update(node.input_ports)
    constants = []
    for i, weight in enumerate(node.wire_weights):
        if weight is not None or i not in used:
            ports.append((i,))
            constants.append(
                _wire(weight, bindings, xp)
                if weight is not None
                else k.ones((node.wire_axes[i].size,), dtype=canonical_dtype(like), like=like)
            )
    if tree.action:
        ports.append(node.input_ports)
    if not ports:
        ports.append(())
        constants.append(k.ones((), dtype=canonical_dtype(like), like=like))
    outputs = node.output_ports if tree.action else node.output_ports + node.input_ports
    unique = tuple(dict.fromkeys(outputs))

    def lower(t):
        inside = frozenset(t.factors)
        outside = set(outputs).union(*(p for i, p in enumerate(ports) if i not in inside))
        boundary = tuple(sorted(outside.intersection(w for i in inside for w in ports[i])))
        if t.left is None:
            (i,) = t.factors
            p = ports[i]

            def project(a):
                return a if p == boundary else _einsum((a,), (p,), boundary)

            if tree.action and i == len(ports) - 1:
                return lambda x: project(x.reshape(node.signature.inputs.shape)), boundary
            if i < len(parts):
                a = parts[i].tensor
                if node.conjugated[i]:
                    a = a.conj()
            else:
                a = constants[i - len(parts)]
            value = project(a)
            return lambda x: value, boundary
        if t.kernel == "factor action":
            i = t.acting_factor
            other, labels = lower(t.right if i in t.left.factors else t.left)
            part = parts[i]
            cut = len(part.sig.outputs)
            rows, cols = ports[i][:cut], ports[i][cut:]
            extra = tuple(w for w in labels if w not in cols)
            after = rows + extra
            extra_shape = tuple(node.wire_axes[w].size for w in extra)

            def apply_factor(x):
                b = _einsum((other(x),), (labels,), cols + extra)
                b = b.reshape((part.sig.inputs.size, prod(extra_shape)))
                a = part.action(b.conj()).conj() if node.conjugated[i] else part.action(b)
                return _einsum(
                    (a.reshape(part.sig.outputs.shape + extra_shape),), (after,), boundary
                )

            return apply_factor, boundary
        left, lp = lower(t.left)
        right, rp = lower(t.right)
        return lambda x: _einsum((left(x), right(x)), (lp, rp), boundary), boundary

    run, labels = lower(tree)

    def evaluate(x):
        value = run(x)
        if labels != unique:
            value = _einsum((value,), (labels,), unique)
        # Diagonal embedding only at an explicitly repeated output port.
        current = list(unique)
        for pos, w in enumerate(outputs):
            if w in outputs[:pos]:
                size = node.wire_axes[w].size
                grid = k.arange(value, n=size)
                shape = [1] * (len(current) + 1)
                shape[current.index(w)] = shape[pos] = size
                mask = (grid[:, None] == grid).reshape(tuple(shape))
                value = xp.expand_dims(value, axis=pos) * mask
                current.insert(pos, w)
        if node.coefficient == 0:
            return xp.zeros_like(value)
        return value if node.coefficient == 1 else value * node.coefficient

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
        weight = _wire(weight, bindings, array_namespace(like))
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
            (scale == 0) | (k.max(k.abs(entries)) > checks.tolerance(rank, entries.dtype) * scale)
        )
    core = gram_matrix(factors)
    if weights is not None:
        core = weights.conj()[:, None] * core * weights
    squared = k.real(k.sum(core))
    magnitude = k.sum(k.abs(core))
    terms = rank**2 + sum(f.shape[0] for f in factors)
    return squared, _status(
        ((magnitude == 0) | (squared > checks.tolerance(terms, core.dtype) * magnitude))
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
