"""Connectivity of the bipartite factor–wire incidence graph."""

from collections import defaultdict
from dataclasses import dataclass
from math import prod

from .space import TensorSpace


class Partition:
    def __init__(self, size):
        self.parent = list(range(size))

    def root(self, i):
        while i != self.parent[i]:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, i, j):
        self.parent[self.root(i)] = self.root(j)


@dataclass(frozen=True)
class ConnectedComponent:
    nodes: tuple[int, ...]
    wires: tuple[int, ...]
    output_ports: tuple[int, ...]
    input_ports: tuple[int, ...]


@dataclass(frozen=True)
class Bond:
    """Internal wires whose joint removal separates two sets of nodes."""

    wires: tuple[int, ...]
    space: TensorSpace
    sides: tuple[tuple[int, ...], tuple[int, ...]]


@dataclass(frozen=True)
class Connectivity:
    components: tuple[ConnectedComponent, ...]
    bonds: tuple[Bond, ...]


def components(nodes, size, outputs, inputs, omit=()):
    partition = Partition(size + len(nodes))
    for i, factor in enumerate(nodes, size):
        for w in factor.ports:
            if w not in omit:
                partition.join(i, w)

    def group(items):
        groups = defaultdict(list)
        for i, v in enumerate(items):
            groups[partition.root(v)].append(i)
        return groups

    fs, ws = group(range(size, size + len(nodes))), group(range(size))
    rows, cols = group(outputs), group(inputs)
    return tuple(
        ConnectedComponent(tuple(fs[k]), tuple(ws[k]), tuple(rows[k]), tuple(cols[k]))
        for k in sorted(fs.keys() | ws.keys())
    )


def connectivity(graph):
    nodes, wires = graph.nodes, graph.wires
    args = nodes, len(wires), graph.output_ports, graph.input_ports
    groups = components(*args)
    owners = defaultdict(set)
    for i, factor in enumerate(nodes):
        for w in factor.ports:
            owners[w].add(i)
    bundles = defaultdict(list)
    boundary = set(graph.output_ports + graph.input_ports)
    for w in range(len(wires)):
        if w not in boundary and len(owners[w]) == 2:
            bundles[tuple(sorted(owners[w]))].append(w)
    bonds = []
    for (a, b), bundle in bundles.items():
        cut = components(*args, omit=bundle)
        left = next(c.nodes for c in cut if a in c.nodes)
        if b not in left:
            right = next(c.nodes for c in cut if b in c.nodes)
            # Use the first endpoint's declared port order for the product space.
            order = tuple(dict.fromkeys(w for w in nodes[a].ports if w in bundle))
            bonds.append(
                Bond(order, TensorSpace(tuple(wires[w].axis for w in order)), (left, right))
            )
    # A Khatri–Rao update has multiple cut wires with different endpoints:
    # each mode joins its own pair of generators across the same matrix cut.
    if len(groups) == 1 and graph.output_ports and graph.input_ports:
        left = set().union(*(owners[w] for w in graph.output_ports))
        right = set().union(*(owners[w] for w in graph.input_ports))
        if left.isdisjoint(right) and len(left | right) == len(nodes):
            cut = tuple(w for w in owners if owners[w] & left and owners[w] & right)
            if cut and not any(set(b.wires) == set(cut) for b in bonds):
                sides = tuple(sorted(left)), tuple(sorted(right))
                bonds.append(Bond(cut, TensorSpace(tuple(wires[w].axis for w in cut)), sides))
    return Connectivity(groups, tuple(bonds))


def boundary_order(outputs, inputs):
    """Output-axis positions of a bijective wiring, or None for a copy or reduction."""
    if len(set(inputs)) == len(inputs) == len(outputs) and set(outputs) == set(inputs):
        return tuple(inputs.index(w) for w in outputs)
    return None


def permutation_sign(dims, axes):
    size = prod(dims)
    if not size:
        return 1
    parity = sum(
        (dims[i] * (dims[i] - 1) // 2)
        * (dims[j] * (dims[j] - 1) // 2)
        * (size // (dims[i] * dims[j]))
        for k, i in enumerate(axes)
        for j in axes[k + 1 :]
        if i > j
    )
    return (-1) ** (parity % 2)
