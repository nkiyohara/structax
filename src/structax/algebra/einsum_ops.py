"""Einstein notation for contractions of arrays, operators, and open hypergraphs."""

from collections import defaultdict
from dataclasses import replace
from functools import reduce
from string import ascii_letters

from ..operators import (
    AppliedFunction,
    Dense,
    Diagonal,
    ImagPart,
    Inverse,
    Kronecker,
    Operator,
    Product,
    Pseudoinverse,
    RealPart,
    Sum,
)
from ..operators.base import as_tensor_network
from ..properties import hermitian
from .canonical import merge_axis, sum_space
from .network import TensorNetwork
from .nodes import TensorNode, Wire
from .space import Axis, Signature, TensorSpace, normalize_axis_positions
from .topology import Partition


def tensor_signature(op):
    """Preserve tensor coordinates across ordinary operator arithmetic."""
    if isinstance(op, TensorNetwork):
        return op.signature
    if isinstance(op, (AppliedFunction, RealPart, ImagPart, Inverse, Pseudoinverse)):
        sig = tensor_signature(op.operand)
        return sig.T if isinstance(op, (Inverse, Pseudoinverse)) else sig
    if isinstance(op, Sum):
        signatures = [tensor_signature(term) for term in op.terms]
        return Signature(
            inputs=sum_space([s.inputs for s in signatures]),
            outputs=sum_space([s.outputs for s in signatures]),
        )
    if isinstance(op, Kronecker):
        signatures = [tensor_signature(part) for part in op.factors]
        return Signature(
            inputs=TensorSpace(tuple(a for s in signatures for a in s.inputs.axes)),
            outputs=TensorSpace(tuple(a for s in signatures for a in s.outputs.axes)),
        )
    if isinstance(op, Product):
        return Signature(
            inputs=tensor_signature(op.factors[-1]).inputs,
            outputs=tensor_signature(op.factors[0]).outputs,
        )
    m, n = op.shape
    return Signature(inputs=TensorSpace((Axis(n),)), outputs=TensorSpace((Axis(m),)))


@as_tensor_network.register(object)
def _array_as_network(x):
    import numpy as np

    return TensorNetwork.from_array(x if hasattr(x, "shape") else np.asarray(x))


@as_tensor_network.register(Operator)
def _operator_as_network(x):
    if isinstance(x, TensorNetwork):
        return x
    if isinstance(x, Dense) and not x.properties:
        g = TensorNetwork.from_array(x.matrix)._recut((0,), (1,))
        if x.orientation == "adjoint":
            return g.H
        if x.orientation == "transpose":
            return g.T
        return g.conj() if x.orientation == "conjugate" else g
    if isinstance(x, Diagonal):
        if x.properties:
            return TensorNetwork.from_array(x)
        g = TensorNetwork.from_diagonal(x.values)
        return g.H if x.orientation in ("adjoint", "conjugate") else g
    if x.basis_matrix is not None and x.orientation != "plain":
        # Keep Q and its views on the same stored generator for isometric cancellation.
        if x.orientation == "adjoint":
            return TensorNetwork.from_array(x.H).H
        if x.orientation == "transpose":
            return TensorNetwork.from_array(x.T).T
        return TensorNetwork.from_array(replace(x, orientation="plain")).H.T
    sig = tensor_signature(x)
    if hermitian in x.properties and sig.inputs != sig.outputs:
        # A flat Hermitian operator can have tensorized sides with different cuts.
        return TensorNetwork.from_array(x)
    return TensorNetwork.from_array(x, signature=sig)


def as_operator(x, *, out_axes, in_axes) -> TensorNetwork:
    """View x with the specified codomain and domain positions, sharing its storage."""
    graph = as_tensor_network(x)
    rank = len(graph.signature.axes)
    return graph._recut(
        normalize_axis_positions(out_axes, rank), normalize_axis_positions(in_axes, rank)
    )


def _expose_factors(a):
    """Keep independent tensor factors visible to boundary contractions."""
    if isinstance(a, Kronecker) and not a.properties:
        return reduce(TensorNetwork.tensor_product, map(as_tensor_network, a.factors))
    return as_tensor_network(a)


def sum(a, axis=None) -> TensorNetwork:
    """Sum the specified boundary positions in codomain-first order."""
    return _expose_factors(a).sum(axis)


def mean(a, axis=None) -> TensorNetwork:
    """Average over the specified free axes, or over all axes by default."""
    return _expose_factors(a).mean(axis)


def _labels(term, *, rank=None, batch=()):
    """Right-align ellipses using negative integers disjoint from the explicit labels."""
    left, ellipsis, right = term.partition("...")
    if any(c not in ascii_letters for c in left + right):
        raise ValueError(f"invalid subscript {term!r}: expected letters and at most one ellipsis")
    if rank is not None:
        width = rank - len(left + right)
        if width < 0 or (width and not ellipsis):
            raise ValueError(f"subscript {term!r} does not match operand rank {rank}")
        batch = range(-width, 0)
    return (*left, *(batch if ellipsis else ()), *right)


def _cut(output, batch, out_axes, in_axes):
    def position(label):
        if output.count(label) != 1:
            raise ValueError(f"output label {label!r} must occur once to select it by name")
        return output.index(label)

    def positions(axes):
        if axes is None:
            return None
        if isinstance(axes, str):
            return tuple(position(label) for label in _labels(axes, batch=batch))
        try:
            items = tuple(axes)
        except TypeError:
            items = (axes,)
        return normalize_axis_positions(
            (position(a) if isinstance(a, str) else a for a in items), len(output)
        )

    try:
        rows, cols = positions(out_axes), positions(in_axes)
    except ValueError as e:
        raise ValueError(f"invalid output cut {out_axes!r}, {in_axes!r} for {output}") from e
    all_axes = range(len(output))
    if rows is None:
        rows = tuple(i for i in all_axes if i not in cols)
    if cols is None:
        cols = tuple(i for i in all_axes if i not in rows)
    if sorted(rows + cols) != list(all_axes):
        raise ValueError("out_axes and in_axes must partition the output indices")
    return tuple(output[i] for i in rows), tuple(output[i] for i in cols)


def _output(rhs, occurrences, out_axes, in_axes):
    batch = sorted(k for k in occurrences if isinstance(k, int))
    if rhs is None:
        singles = sorted(k for k, ws in occurrences.items() if isinstance(k, str) and len(ws) == 1)
        output = (*batch, *singles)
    else:
        if rhs.count("|") > 1:
            raise ValueError(f"invalid output subscript {rhs!r}")
        left, cut, right = rhs.partition("|")
        rows, cols = _labels(left, batch=batch), _labels(right, batch=batch)
        output = rows + cols
        if unknown := set(output).difference(occurrences):
            raise ValueError(f"output indices absent from inputs: {unknown}")
        if cut:
            if out_axes is not None or in_axes is not None:
                raise ValueError("specify the output cut only once")
            return rows, cols
    if out_axes is not None or in_axes is not None:
        return _cut(output, batch, out_axes, in_axes)
    return (output[:1], output[1:]) if len(output) == 2 else (output, ())


def _unify_types(factors, wires, joins):
    """Infer anonymous axis types from the typed boundaries they are joined to."""
    if all(wires[a].axis == wires[b].axis for a, b in joins):
        return factors, wires
    types = Partition(len(wires))
    for a, b in joins:
        types.join(a, b)
    for f in factors:
        if hermitian in f.known_properties:
            for a, b in zip(f.output_ports, f.input_ports, strict=True):
                types.join(a, b)
    axes = {}
    for i, w in enumerate(wires):
        root = types.root(i)
        axis = w.axis
        axes[root] = merge_axis(axes.get(root, axis), axis)
    wires = [replace(w, axis=axes[types.root(i)]) for i, w in enumerate(wires)]
    typed = []
    for f in factors:
        outputs = TensorSpace(tuple(wires[i].axis for i in f.output_ports))
        inputs = TensorSpace(tuple(wires[i].axis for i in f.input_ports))
        typed.append(replace(f, signature=Signature(inputs=inputs, outputs=outputs)))
    return typed, wires


def einsum(subscripts, *operands, out_axes=None, in_axes=None) -> TensorNetwork:
    """Build a canonical contraction, splicing graph operands at their open ports.

    Explicit outputs may separate rows and columns with `|` (e.g. `ia,jb->ij|ab`).
    Alternatively, out_axes and in_axes select labels or positions of the output.
    An omitted side is the complement in output order. By default two free indices
    form a matrix, and every other rank forms a tensor state. Ellipses broadcast
    from the right and lead the alphabetically ordered implicit output. Repeating
    a label in the output copies its coordinate and fills off-diagonal entries
    with zero. Use positions or `|` to place repeated labels at a matrix cut.
    """
    if not isinstance(subscripts, str):
        raise ValueError("einsum subscripts must be a string")
    lhs, arrow, rhs = "".join(subscripts.split()).partition("->")
    terms = lhs.split(",")
    if not operands or len(terms) != len(operands):
        raise ValueError(f"expected {len(terms)} operands for {lhs!r}, got {len(operands)}")

    factors: list[TensorNode] = []
    wires: list[Wire] = []
    occurrences: defaultdict[str | int, list[int]] = defaultdict(list)
    scalar = 1
    for term, operand in zip(terms, operands, strict=True):
        width = len(term.replace("...", ""))
        if isinstance(operand, Kronecker) and width <= 2:
            g = TensorNetwork.from_array(operand)
        else:
            g = _expose_factors(operand)
        ports = g.output_ports + g.input_ports
        labels = _labels(term, rank=len(ports))
        offset = len(wires)
        local_sizes: dict[str | int, int] = {}
        for label, w in zip(labels, ports, strict=True):
            size = g.wires[w].axis.size
            if local_sizes.setdefault(label, size) != size:
                raise ValueError(f"repeated index {label!r} has different axis sizes in {term!r}")
            occurrences[label].append(offset + w)
        wires.extend(g.wires)
        factors.extend(f.rewire(range(offset, len(wires))) for f in g.generators)
        scalar *= g.coefficient

    rows, cols = _output(rhs if arrow else None, occurrences, out_axes, in_axes)
    ports, joins = {}, []
    for label, ws in occurrences.items():
        # A singleton broadcasts independently of the large index: summing its
        # private size-one leg selects its only entry, without expanding storage.
        nonunit = [w for w in ws if wires[w].axis.size != 1]
        active = nonunit or ws
        first = active[0]
        size = wires[first].axis.size
        for w in active[1:]:
            if wires[w].axis.size != size:
                raise ValueError(
                    f"index {label!r} has incompatible axis sizes {size}, {wires[w].axis.size}"
                )
            joins.append((first, w))
        ports[label] = first

    factors, wires = _unify_types(factors, wires, joins)
    return TensorNetwork(
        tuple(factors),
        tuple(wires),
        tuple(ports[k] for k in rows),
        tuple(ports[k] for k in cols),
        scalar,
        tuple(joins),
    )
