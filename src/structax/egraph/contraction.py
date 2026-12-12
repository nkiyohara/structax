"""Pairwise elimination of tensor indices, including copy wires and ordered outputs."""

from __future__ import annotations

from math import prod
from string import ascii_letters

import numpy as np

from .. import kernels as k
from ..backends import canonical_dtype
from ..errors import Unsupported
from ..fields import array_leaves
from ..ir import ask, guard
from ..ir.trace import current
from ..operators import (
    Operator,
    operators_in,
)

# compat(v0.4) Contraction-tree selection lives with the other priced passes.
from ..planner.contraction import (
    ContractionTree as ContractionTree,
)
from ..planner.contraction import (
    contraction_node,
    contraction_ports,
)
from ..planner.contraction import (
    contraction_paths as contraction_paths,
)
from ..planner.contraction import (
    optimize_contraction as optimize_contraction,
)
from ..planner.contraction import (
    price as price,
)
from ..queries import action_dtype, apply, dense_entries, entry_dtype


def wire_einsum(values, labels, output):
    """Record one contraction with locally numbered incidence labels."""
    if len(values) == 1:
        (ports,) = labels
        if ports == output:
            return values[0]
        if len(ports) == len(output) == len(set(ports)) and set(ports) == set(output):
            order = tuple(ports.index(w) for w in output)
            return k.moveaxis(values[0], source=order, destination=tuple(range(len(ports))))
    wires = dict.fromkeys(w for p in labels for w in p)
    if len(wires) > len(ascii_letters):
        # Axes occurring in the same operands with the same multiplicity can
        # be one Cartesian index. This also works for repeated (diagonal) legs.
        groups = {}
        for w in wires:
            incidence = tuple(p.count(w) for p in (*labels, output))
            groups.setdefault(incidence, []).append(w)

        def axes_for(p, operand):
            order, packed = [], []
            for group, (incidence, members) in enumerate(groups.items()):
                positions = [[i for i, wire in enumerate(p) if wire == w] for w in members]
                for occurrence in range(incidence[operand]):
                    order.extend(index[occurrence] for index in positions)
                    packed.append(group)
            return order, tuple(packed)

        sizes = {w: n for p, a in zip(labels, values, strict=True) for w, n in zip(p, a.shape)}
        group_sizes = tuple(prod(sizes[w] for w in members) for members in groups.values())
        operands, subscripts = [], []
        for i, (p, a) in enumerate(zip(labels, values, strict=True)):
            axes, packed = axes_for(p, i)
            a = k.moveaxis(a, source=tuple(axes), destination=tuple(range(len(p))))
            operands.append(a.reshape(tuple(group_sizes[g] for g in packed)))
            subscripts.append(packed)
        axes, packed = axes_for(output, -1)
        value = wire_einsum(operands, subscripts, packed)
        value = value.reshape(tuple(sizes[output[i]] for i in axes))
        return k.moveaxis(value, source=tuple(range(len(axes))), destination=tuple(axes))
    symbols = dict(zip(wires, ascii_letters))

    def fmt(p):
        return "".join(symbols[w] for w in p)

    equation = ",".join(fmt(p) for p in labels) + "->" + fmt(output)
    if all(canonical_dtype(v).kind == "b" for v in values):
        # Backends differ in Boolean einsum support. With 0/1 operands the
        # result is true exactly when at least one product is true.
        terms = (k.astype(v, dtype=np.float32) for v in values)
        return k.astype(k.einsum(*terms, subscripts=equation), dtype=np.bool_)
    return k.einsum(*values, subscripts=equation)


def wire_output(value, labels, outputs, axes, *, contract=wire_einsum):
    """Order the free indices and embed explicitly repeated ports."""
    unique = tuple(dict.fromkeys(outputs))
    value = contract((value,), (labels,), unique)
    current = list(unique)
    for pos, w in enumerate(outputs):
        if w in outputs[:pos]:
            size = axes[w].size
            grid = k.arange(value, n=size)
            shape = [1] * (len(current) + 1)
            shape[current.index(w)] = shape[pos] = size
            mask = k.eq(grid[:, None], grid).reshape(tuple(shape))
            zero = k.constant(value=0, dtype=value.dtype)
            value = k.where(mask, k.expand_dims(value, axis=pos), zero)
            current.insert(pos, w)
    return value


def compile_contraction(
    node, tree, tensor_at, apply_at, signatures, wire_at, like, dtype, *, contract=wire_einsum
):
    """Translate the tree to kernels, using the caller's storage and action providers."""
    ports, wires, outputs = contraction_ports(node, tree.action)
    output_labels = tuple(dict.fromkeys(outputs))
    unit = not node.ports and not wires and not tree.action
    input_shape = tuple(node.wire_axes[w].size for w in node.input_ports)

    def lower(t):
        inside = frozenset(t.factors)
        outside = set(outputs).union(*(p for i, p in enumerate(ports) if i not in inside))
        boundary = (
            output_labels
            if t is tree
            else tuple(sorted(outside.intersection(w for i in inside for w in ports[i])))
        )
        if t.left is None:
            (i,) = t.factors
            p = ports[i]
            if len(p) == len(boundary) and set(p) == set(boundary):
                boundary = p

            def project(a):
                return contract((a,), (p,), boundary)

            if tree.action and i == len(ports) - 1:
                return lambda x: project(x.reshape(input_shape)), boundary
            if i < len(node.ports):
                a = tensor_at(i)
                if node.conjugated[i]:
                    a = a.conj()
            elif unit:
                a = k.ones((), dtype=dtype, like=like)
            else:
                w = wires[i - len(node.ports)]
                a = (
                    wire_at(w)
                    if node.weighted[w]
                    else k.ones((node.wire_axes[w].size,), dtype=dtype, like=like)
                )
            value = project(a)
            return lambda x: value, boundary
        if t.kernel == "factor action":
            i = t.acting_factor
            other, labels = lower(t.right if i in t.left.factors else t.left)
            sig = signatures[i]
            cut = len(sig.outputs)
            rows, cols = ports[i][:cut], ports[i][cut:]
            if t.transpose_factor:
                rows, cols, sig = cols, rows, sig.T
            extra = tuple(w for w in labels if w not in cols)
            extra_shape = tuple(node.wire_axes[w].size for w in extra)

            def apply_factor(x):
                b = contract((other(x),), (labels,), cols + extra)
                b = b.reshape((sig.inputs.size, prod(extra_shape)))
                a = (
                    apply_at(i, b.conj(), extra, t.transpose_factor).conj()
                    if node.conjugated[i]
                    else apply_at(i, b, extra, t.transpose_factor)
                )
                return contract(
                    (a.reshape(sig.outputs.shape + extra_shape),), (rows + extra,), boundary
                )

            return apply_factor, boundary
        left, lp = lower(t.left)
        right, rp = lower(t.right)
        return lambda x: contract((left(x), right(x)), (lp, rp), boundary), boundary

    run, labels = lower(tree)

    def evaluate(x):
        value = wire_output(run(x), labels, outputs, node.wire_axes, contract=contract)
        if node.coefficient == 0:
            return k.zeros(value.shape, like=value, dtype=value.dtype)
        if node.coefficient == 1:
            return value
        scale = (
            k.constant(value=node.coefficient, dtype=dtype) if like is None else node.coefficient
        )
        return value * scale

    return evaluate


def _action_columns(vector):
    return vector.shape[1] if vector is not None and vector.ndim == 2 else None


def _zero_contraction(network, vector):
    return (
        network.coefficient == 0
        or any(w.axis.size == 0 for w in network.wires)
        or _action_columns(vector) == 0
    )


def _formation_limit(network, builder):
    if builder.dense_entry_limit is not None:
        return builder.dense_entry_limit
    return builder.limits.dense_entry_limit(array_leaves(network), dimension=max(network.shape))


def wire_contraction_paths(network, vector=None, *, allow_output=False):
    """Feasible formation policies for a GoalGraph contraction."""
    if _zero_contraction(network, vector):
        return (None,)
    builder = current()
    return contraction_paths(
        network,
        builder.limits,
        action=vector is not None,
        columns=_action_columns(vector),
        dense_entry_limit=_formation_limit(network, builder),
        ssa=True,
        allow_output=allow_output,
    )


def emit_contraction(network, tree, *, vector=None, allow_output=False):
    """Record a contraction policy using ordinary SSA kernels and child queries."""
    builder = current()
    shape = network.tensor_shape if vector is None else (network.outputs.size, *vector.shape[1:])
    dtype = builder.dtype(entry_dtype(network) if vector is None else action_dtype(network, vector))
    statuses = tuple(
        dict.fromkeys(code for op in operators_in(network) for code in op.stored_statuses)
    )
    if _zero_contraction(network, vector):
        limit = _formation_limit(network, builder)
        if vector is None and not allow_output and (entries := prod(shape)) > max(limit, 1):
            raise Unsupported(
                f"the tensor has {entries:,} entries; Limits.max_dense_entries is {limit:,}"
            )
        like = vector if vector is not None else next(iter(array_leaves(network)), None)
        result = k.zeros(shape, dtype=dtype, like=like)
        if vector is not None:
            statuses += vector.guards
        return guard(result, *statuses) if statuses else result
    if tree is None:
        limit = _formation_limit(network, builder)
        raise Unsupported(
            f"no feasible contraction path under Limits.max_dense_entries = {limit:,}"
        )

    factors = network.generators
    columns = _action_columns(vector)
    node = contraction_node(network, columns)

    def cast(value):
        return value if value.dtype == dtype else k.astype(value, dtype=dtype)

    def tensor_at(i):
        f = factors[i]
        a = f.value
        if isinstance(a, Operator) and a.stored_matrix is not None:
            a = a.oriented(a.stored_matrix)
        elif isinstance(a, Operator):
            a = ask(dense_entries(a))
        return cast(a).reshape(f.signature.outputs.shape + f.signature.inputs.shape)

    def apply_at(i, x, extra, transpose):
        aligned = columns is not None and extra == node.input_ports[-1:]
        if x.dtype.kind == "b":
            x = k.astype(x, dtype=np.float32)
        value = factors[i].value
        return cast(ask(apply(value.T if transpose else value, x), per_column=aligned))

    result = compile_contraction(
        node,
        tree,
        tensor_at,
        apply_at,
        tuple(f.signature for f in factors),
        lambda w: cast(network.wires[w].entries()),
        None,
        dtype,
    )(None if vector is None else cast(vector))
    if result.shape != shape:
        result = result.reshape(shape)
    return guard(result, *statuses) if statuses else result


def lower_contraction(network, vector=None):
    """Plan and lower a tensor value or a flat vector/matrix action."""
    paths = wire_contraction_paths(network, vector)
    return emit_contraction(network, paths[0] if paths else None, vector=vector)
