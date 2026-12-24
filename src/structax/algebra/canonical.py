"""Canonical representatives of typed, port-colored open hypergraphs."""

from collections import Counter, defaultdict
from itertools import chain

from .. import kernels
from ..backends import canonical_dtype
from ..fields import array_leaves
from ..kernels.declare import SymbolicValue, active_builder
from ..operators import Identity, Operator, Zero, operators_in, requires_index_check, same
from ..operators.helpers import promote_dtypes
from ..properties import isometric, unitary
from .nodes import TensorNode, Wire, _Coefficient, _operator_symbol
from .space import Axis, Signature, TensorSpace
from .topology import Partition, components


def merge_axis(left, right):
    if (
        left.size != right.size
        or (left.name is not None and right.name is not None and left.name != right.name)
        or (left.blocks is not None and right.blocks is not None and left.blocks != right.blocks)
    ):
        raise ValueError(f"incompatible typed axes {left} and {right}")
    return Axis(
        left.size,
        left.name if left.name is not None else right.name,
        left.blocks if left.blocks is not None else right.blocks,
    )


def sum_space(spaces):
    # Flat matrix operands can participate in a sum with a tensor coordinate
    # system. Merge type information only across aligned coordinate axes.
    space = next((part for part in spaces if len(part) != 1), spaces[0])
    for part in spaces:
        if part.shape == space.shape:
            space = TensorSpace(tuple(map(merge_axis, space.axes, part.axes)))
        elif len(part) != 1 or part.size != space.size or part.axes[0] != Axis(part.size):
            raise ValueError(f"incompatible tensor shapes {space.shape} and {part.shape} in sum")
    return space


def _fuse(nodes, wires, output_ports, input_ports, joins):
    if not joins:
        return nodes, wires, output_ports, input_ports
    partition = Partition(len(wires))
    for a, b in joins:
        partition.join(a, b)
    labels, fused, weights = [], {}, defaultdict(list)
    for i, wire in enumerate(wires):
        root = partition.root(i)
        fused.setdefault(root, wire)
        if wire.weight is not None:
            weights[root].append(wire)
        labels.append(root)
    positions = {root: i for i, root in enumerate(fused)}
    labels = [positions[root] for root in labels]
    generators = [f.rewire(labels) for f in nodes]
    for root, weighted in weights.items():
        # Keep a canonical wire weight and retain the other weights as unary
        # factors. The evaluator can promote all operands before multiplying.
        first = min(weighted, key=lambda w: (_storage_order(w.weight), w.conjugated))
        fused[root] = first
        weighted.remove(first)
        generators.extend(_weight_node(w, positions[root]) for w in weighted)
    return (
        tuple(generators),
        tuple(fused.values()),
        tuple(labels[i] for i in output_ports),
        tuple(labels[i] for i in input_ports),
    )


def _weight_node(wire, port):
    return TensorNode(
        wire.weight,
        Signature(outputs=TensorSpace((wire.axis,))),
        (port,),
        conjugated=wire.conjugated,
    )


def _cancellation(nodes, wires, boundary):
    """A contracted orthonormal leg must be private, summed, and unweighted."""
    degree = Counter(chain(boundary, *(f.ports for f in nodes)))
    candidates = defaultdict(list)
    for i, f in enumerate(nodes):
        if isometric not in f.known_properties:
            continue
        legs = [(f.output_ports, f.input_ports, "columns")]
        if unitary in f.known_properties:
            legs.append((f.input_ports, f.output_ports, "rows"))
        for inner, outer, side in legs:
            if len(set(inner)) != len(inner) or any(
                degree[w] != 2 or wires[w].weight is not None for w in inner
            ):
                continue
            key = f.signature, side, inner
            for j, other in candidates[key, not f.conjugated]:
                if same(f.value, nodes[j].value):
                    premise = unitary if side == "rows" else isometric
                    if unitary in getattr(f.value, "properties", ()) or (
                        unitary in f.known_properties
                        and isometric not in getattr(f.value, "properties", ())
                    ):
                        premise = unitary
                    return (i, j), inner, tuple(zip(outer, other, strict=True)), (premise, side)
            candidates[key, f.conjugated].append((i, outer))
    return None


def _sort_keys(values):
    palette = {key: i for i, key in enumerate(sorted(set(values)))}
    return tuple(palette[v] for v in values)


def _storage_order(value):
    # Expression objects are rebuilt during each trace. Distinguish their
    # nested symbols and storage occurrences, including repeated children.
    if isinstance(value, Operator):
        return (
            2,
            _operator_symbol(value),
            tuple(map(_storage_order, value.operands())),
            tuple(map(_storage_order, value.own_storage())),
        )
    # A rebuilt plan has fresh SSA objects, but defines them in the same order.
    if isinstance(value, SymbolicValue) and (builder := active_builder.get(None)) is not None:
        if (position := builder.definition_order(value)) is not None:
            return (0, *position)
    return (1, id(value))


def _orbit_order(labeling, nodes, wires):
    # Equal encodings are genuine automorphisms. Keep existing storage slots
    # stable under permutations of the same operands without coloring by value.
    encoding, fs, ws = labeling
    return (
        encoding,
        tuple(_storage_order(nodes[i].value) for i in fs),
        tuple(_storage_order(wires[i].weight) for i in ws),
    )


def _label_component(
    fs, ws, nodes, wires, output_ports, input_ports, *, node_colors=None, wire_colors=None
):
    """Individualize unresolved factor colors until incidence has an exact encoding."""
    fn = {i: n for n, i in enumerate(fs)}
    wn = {i: n for n, i in enumerate(ws)}
    ports = [tuple(wn[w] for w in nodes[i].ports) for i in fs]
    neighbors = [[] for _ in ws]
    for i, legs in enumerate(ports):
        for p, w in enumerate(legs):
            neighbors[w].append((p, i))
    boundary = [[] for _ in ws]
    for p, w in enumerate(output_ports + input_ports):
        if w in wn:
            boundary[wn[w]].append(p)
    node_keys = [nodes[i].sort_key if node_colors is None else node_colors[i] for i in fs]
    wire_keys = [
        (wires[i].sort_key if wire_colors is None else wire_colors[i], tuple(b))
        for i, b in zip(ws, boundary, strict=True)
    ]
    f0 = _sort_keys(node_keys)
    w0 = _sort_keys(wire_keys)

    def search(fc, wc):
        while True:
            fc1 = _sort_keys(
                [(c, tuple(wc[w] for w in legs)) for c, legs in zip(fc, ports, strict=True)]
            )
            wc1 = _sort_keys(
                [
                    (c, tuple(sorted((p, fc1[f]) for p, f in ns)))
                    for c, ns in zip(wc, neighbors, strict=True)
                ]
            )
            if fc == fc1 and wc == wc1:
                break
            fc, wc = fc1, wc1
        cells = defaultdict(list)
        for i, sort_key in enumerate(fc):
            cells[sort_key].append(i)
        # Permuting twins with identical ordered incident wires changes no encoding.
        unresolved = [g for g in cells.values() if len({ports[i] for i in g}) > 1]
        if unresolved:
            # Choose a cell by invariant sort_key, independent of input traversal.
            cell = min(unresolved, key=lambda g: (len(g), fc[g[0]]))
            representatives = {}
            for i in sorted(cell, key=lambda i: _storage_order(nodes[fs[i]].value)):
                representatives.setdefault(ports[i], i)
            return min(
                (
                    search(_sort_keys([(c, i == pivot) for i, c in enumerate(fc)]), wc)
                    for pivot in representatives.values()
                ),
                key=lambda r: _orbit_order(r, nodes, wires),
            )
        order = sorted(fs, key=lambda i: (fc[fn[i]], _storage_order(nodes[i].value)))
        ordered_wires = tuple(
            dict.fromkeys(
                chain(
                    (w for w in output_ports + input_ports if w in wn),
                    *(nodes[i].ports for i in order),
                )
            )
        )
        labels = {w: i for i, w in enumerate(ordered_wires)}
        key = (
            tuple(wire_keys[wn[w]] for w in ordered_wires),
            tuple((node_keys[fn[i]], tuple(labels[w] for w in nodes[i].ports)) for i in order),
        )
        return key, order, ordered_wires

    return search(f0, w0)


def incidence_order(network, node_colors, wire_colors):
    """Return the colored incidence encoding and its order of generator indices."""
    nodes, wires = network.generators, network.wires
    output_ports, input_ports = network.output_ports, network.input_ports
    parts = [
        _label_component(
            c.nodes,
            c.wires,
            nodes,
            wires,
            output_ports,
            input_ports,
            node_colors=node_colors,
            wire_colors=wire_colors,
        )
        for c in components(nodes, len(wires), output_ports, input_ports)
    ]
    parts.sort(key=lambda result: _orbit_order(result, nodes, wires))
    return tuple(key for key, _, _ in parts), tuple(i for _, fs, _ in parts for i in fs)


def _index_checked(nodes):
    """The operators whose index checks outlive these generators, once per stored operator."""
    kept = []
    for f in nodes:
        for a in (f.value, *getattr(f, "_checked", ())):
            if requires_index_check(a) and not any(same(a, other) for other in kept):
                kept.append(a)
    return tuple(kept)


def _coefficient(nodes, weights=(), retained=(), *, zero=False, cancellations=()):
    values = [v for v in (*(f.value for f in nodes), *weights) if hasattr(v, "dtype")]
    dtype = promote_dtypes(
        *(v.dtype if isinstance(v, Operator) else canonical_dtype(v) for v in values)
    )
    statuses = {id(code): code for op in operators_in(values) for code in op.stored_statuses}
    for f in nodes:
        if isinstance(f, _Coefficient):
            statuses.update((id(code), code) for code in f._statuses)
    checked = _index_checked(nodes)
    cancellations = (
        *cancellations,
        *(c for f in nodes if isinstance(f, _Coefficient) for c in f.cancellations),
    )
    if dtype is None and not statuses and not cancellations and not checked:
        return ()
    if retained and not statuses and not cancellations and not checked:
        remaining = [f.value for f in retained]
        existing = promote_dtypes(
            *(v.dtype if isinstance(v, Operator) else canonical_dtype(v) for v in remaining)
        )
        if existing is not None and promote_dtypes(dtype, existing) == existing:
            return ()
    like = next(iter(array_leaves(values)), None)
    unit = (kernels.zeros if zero else kernels.ones)((), dtype=dtype or "real", like=like)
    return (
        _Coefficient(
            unit,
            Signature(),
            (),
            _statuses=tuple(statuses.values()),
            _checked=checked,
            cancellations=cancellations,
        ),
    )


def canonicalize(nodes, wires, output_ports, input_ports, joins, coefficient):
    """Validate the incidence table, simplify it, and return canonical field values."""
    for w in chain(output_ports, input_ports, *(f.ports for f in nodes), *joins):
        if not 0 <= w < len(wires):
            raise ValueError("wire index outside the incidence table")
    for f in nodes:
        if tuple(wires[w].axis for w in f.ports) != f.signature.axes:
            raise ValueError("generator port disagrees with wire type")
    for a, b in joins:
        if wires[a].axis != wires[b].axis:
            raise ValueError("cannot fuse different typed axes")
    if coefficient == 0 or any(isinstance(f.value, Zero) for f in nodes):
        boundary = tuple(Wire(wires[w].axis) for w in output_ports + input_ports)
        units = _coefficient(nodes, [w.weight for w in wires if w.weight is not None], zero=True)
        return (
            units,
            boundary,
            tuple(range(len(output_ports))),
            tuple(range(len(output_ports), len(boundary))),
            0,
        )

    identities = [f for f in nodes if isinstance(f.value, Identity)]
    joins = tuple(
        chain(joins, *(zip(f.output_ports, f.input_ports, strict=True) for f in identities))
    )
    nodes = tuple(f for f in nodes if not isinstance(f.value, Identity))
    nodes += _coefficient(identities, retained=nodes) if identities else ()
    nodes, wires, output_ports, input_ports = _fuse(nodes, wires, output_ports, input_ports, joins)
    while match := _cancellation(nodes, wires, output_ports + input_ports):
        removed, consumed, joins, law = match
        cancelled = tuple(nodes[i] for i in removed)
        nodes = tuple(f for i, f in enumerate(nodes) if i not in removed)
        nodes += _coefficient(cancelled, retained=nodes, cancellations=(law,))
        # Each consumed index has already been summed by the isometric law.
        keep = [w for w in range(len(wires)) if w not in consumed]
        labels = {w: i for i, w in enumerate(keep)}
        nodes, wires, output_ports, input_ports = _fuse(
            tuple(f.rewire(labels) for f in nodes),
            tuple(wires[i] for i in keep),
            tuple(labels[i] for i in output_ports),
            tuple(labels[i] for i in input_ports),
            tuple((labels[a], labels[b]) for a, b in joins),
        )
    used = set(chain(output_ports, input_ports, *(f.ports for f in nodes)))
    for i, wire in enumerate(wires):
        if i not in used:
            if wire.weight is None:
                coefficient *= wire.axis.size
            else:
                # Keep the reduction in the incidence table so planning and
                # differentiation see the original vector rather than its sum.
                nodes += (_weight_node(wire, i),)
                wires = (*wires[:i], Wire(wire.axis), *wires[i + 1 :])
                used.add(i)
    if coefficient == 0:
        return canonicalize(nodes, wires, output_ports, input_ports, (), coefficient)
    parts = [
        _label_component(c.nodes, c.wires, nodes, wires, output_ports, input_ports)
        for c in components(nodes, len(wires), output_ports, input_ports)
        if c.nodes or set(c.wires) & used
    ]
    parts.sort(key=lambda result: _orbit_order(result, nodes, wires))
    order = tuple(w for _, _, ws in parts for w in ws)
    labels = {w: i for i, w in enumerate(order)}
    return (
        tuple(nodes[i].rewire(labels) for _, fs, _ in parts for i in fs),
        tuple(wires[i] for i in order),
        tuple(labels[i] for i in output_ports),
        tuple(labels[i] for i in input_ports),
        coefficient,
    )
