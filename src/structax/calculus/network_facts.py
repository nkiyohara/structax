"""Recognize matrix cuts in canonical tensor incidence without inspecting entries."""

from dataclasses import dataclass

from ..algebra import TensorNetwork, TensorNode
from ..algebra.topology import Partition, components
from ..backends import canonical_dtype
from ..fields import static
from ..operators import Diagonal, Operator, same
from ..operators.expressions import is_real
from ..rules.forms import diagonal_expression


@dataclass(frozen=True, eq=False)
class _FactGenerator(TensorNode):
    """A projection node whose antecedents still refer to the source occurrence."""

    source: TensorNode = static(kw_only=True)


def source_node(node):
    return node.source if isinstance(node, _FactGenerator) else node


def _has_untracked_cancellation(a):
    # Canonicalization records the law but no longer retains the erased premise subject.
    return any(coefficient.cancellations for coefficient in a._coefficients)


def axis_permutation(a):
    return not _has_untracked_cancellation(a) and a.as_axis_permutation() is not None


def identity_wiring(a):
    return a.output_ports == a.input_ports and axis_permutation(a)


def positive_scaled_identity(a):
    c = a.coefficient
    return (
        0 < c.real < float("inf")
        and c.imag == 0
        and not a.nodes
        and not _has_untracked_cancellation(a)
        and a.output_ports == a.input_ports
        and len(set(a.output_ports)) == len(a.output_ports)
        and all(w.weight is None for w in a.wires)
    )


def diagonal_wiring(a):
    if _has_untracked_cancellation(a):
        return False
    node = single_node(a) or single_node(a, transpose=True)
    return (
        not a.nodes
        and a.output_ports == a.input_ports
        and len(set(a.output_ports)) == len(a.output_ports)
    ) or isinstance(getattr(node, "value", None), Diagonal)


def diagonal_network(a):
    """Whether diagonal nodes tie the row wire of every axis to its own column wire.

    An entry of a diagonal node is zero unless its paired indices agree, so every entry
    of such a network off the diagonal is zero. Any other node only scales the rest. A
    swapped pair of axes, or a pair joined through a stored array, is not tied."""
    ties = Partition(len(a.wires))
    for node in a.nodes:
        if (
            isinstance(node.value, Operator)
            and diagonal_expression(node.value)
            and node.signature.outputs.shape == node.signature.inputs.shape
        ):
            for row, column in zip(node.output_ports, node.input_ports, strict=True):
                ties.join(row, column)
    return a.outputs.shape == a.inputs.shape and all(
        ties.root(row) == ties.root(column)
        for row, column in zip(a.output_ports, a.input_ports, strict=True)
    )


def single_node(a, *, transpose=False):
    if (
        a.coefficient != 1
        or _has_untracked_cancellation(a)
        or len(a.nodes) != 1
        or any(w.weight is not None for w in a.wires)
    ):
        return None
    (node,) = a.nodes
    if len(set(node.ports)) != len(node.ports):
        return None
    rows, cols = (
        (node.input_ports, node.output_ports)
        if transpose
        else (node.output_ports, node.input_ports)
    )
    return node if (a.output_ports, a.input_ports) == (rows, cols) else None


def unchanged_single_node(a):
    node = single_node(a)
    return node is not None and not node.conjugated


def conjugated_single_node(a):
    node = single_node(a)
    return node is not None and node.conjugated


def congruence_sides(a, *, adjoint):
    """Peel a matched pair of generators from the two boundaries of a congruence."""
    if (
        a.coefficient != 1
        or _has_untracked_cancellation(a)
        or a.outputs != a.inputs
        or len(a.nodes) < 2
    ):
        return None
    outer = a.output_ports + a.input_ports
    boundary = set(outer)
    if len(boundary) != len(outer) or any(a.wires[w].weight is not None for w in boundary):
        return None
    left = [f for f in a.nodes if f.output_ports == a.output_ports]
    right = [f for f in a.nodes if f.output_ports == a.input_ports]
    if len(left) != 1 or len(right) != 1:
        return None
    (left,), (right,) = left, right
    inner = left.input_ports + right.input_ports
    if (
        left is right
        or left.signature != right.signature
        or not same(left.value, right.value)
        or boundary.intersection(inner)
        or any(len(set(f.input_ports)) != len(f.input_ports) for f in (left, right))
    ):
        return None

    if not node_is_real(left) and (left.conjugated != right.conjugated) != adjoint:
        return None
    middle_nodes = tuple(f for f in a.nodes if f is not left and f is not right)
    if any(boundary.intersection(f.ports) for f in middle_nodes):
        return None
    if len(middle_nodes) == 1:
        (middle,) = middle_nodes
        if (
            middle.output_ports == left.input_ports
            and middle.input_ports == right.input_ports
            and len(set(middle.ports)) == len(middle.ports)
            and all(a.wires[w].weight is None for w in middle.ports)
        ):
            return source_node(left), source_node(middle)
    return source_node(left), _subnetwork(a, middle_nodes, left.input_ports, right.input_ports)


def _subnetwork(a, nodes, rows, cols):
    wires = tuple(dict.fromkeys(rows + cols + tuple(w for f in nodes for w in f.ports)))
    labels = {w: i for i, w in enumerate(wires)}
    return TensorNetwork(
        tuple(
            _FactGenerator(
                f.value,
                f.signature,
                tuple(labels[w] for w in f.ports),
                f.properties,
                f.conjugated,
                source=source_node(f),
            )
            for f in nodes
        ),
        tuple(a.wires[w] for w in wires),
        tuple(labels[w] for w in rows),
        tuple(labels[w] for w in cols),
    )


def kronecker_parts(a, *, matched):
    """Separate a matrix cut with the same component order on both sides if requested."""
    if a.coefficient != 1 or _has_untracked_cancellation(a):
        return ()
    groups = components(a.nodes, len(a.wires), a.output_ports, a.input_ports)
    if len(groups) < 2 or any(not c.output_ports or not c.input_ports for c in groups):
        return ()
    if matched and any(c.output_ports != c.input_ports for c in groups):
        return ()
    parts = []
    for c in groups:
        rows = tuple(a.output_ports[i] for i in c.output_ports)
        cols = tuple(a.input_ports[i] for i in c.input_ports)
        nodes = tuple(a.nodes[i] for i in c.nodes)
        if len(nodes) == 1:
            (node,) = nodes
            if (
                node.output_ports == rows
                and node.input_ports == cols
                and len(set(node.ports)) == len(node.ports)
                and all(a.wires[w].weight is None for w in c.wires)
            ):
                parts.append(source_node(node))
                continue
        parts.append(_subnetwork(a, nodes, rows, cols))
    return tuple(parts)


def node_is_real(node):
    dtype = node.value.dtype if isinstance(node.value, Operator) else canonical_dtype(node.value)
    return is_real(dtype)


def operator_generator(node):
    return isinstance(node.value, Operator)
