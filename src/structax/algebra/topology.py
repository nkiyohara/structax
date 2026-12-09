"""Connectivity of the bipartite factor–wire incidence graph."""

from collections import defaultdict
from dataclasses import dataclass

from .space import Space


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
class Component:
    factors: tuple[int, ...]
    wires: tuple[int, ...]
    rows: tuple[int, ...]
    cols: tuple[int, ...]


@dataclass(frozen=True)
class Bond:
    """Internal wires whose joint removal separates two sets of factors."""

    wires: tuple[int, ...]
    space: Space
    sides: tuple[tuple[int, ...], tuple[int, ...]]


@dataclass(frozen=True)
class Connectivity:
    components: tuple[Component, ...]
    bonds: tuple[Bond, ...]


def components(factors, size, cod, dom, omit=()):
    partition = Partition(size + len(factors))
    for i, factor in enumerate(factors, size):
        for w in factor.ports:
            if w not in omit:
                partition.join(i, w)

    def group(items):
        groups = defaultdict(list)
        for i, v in enumerate(items):
            groups[partition.root(v)].append(i)
        return groups

    fs, ws = group(range(size, size + len(factors))), group(range(size))
    rows, cols = group(cod), group(dom)
    return tuple(
        Component(tuple(fs[k]), tuple(ws[k]), tuple(rows[k]), tuple(cols[k]))
        for k in sorted(fs.keys() | ws.keys())
    )


def connectivity(graph):
    factors, wires = graph.factors, graph.wires
    args = factors, len(wires), graph.cod_ports, graph.dom_ports
    groups = components(*args)
    owners = defaultdict(set)
    for i, factor in enumerate(factors):
        for w in factor.ports:
            owners[w].add(i)
    bundles = defaultdict(list)
    boundary = set(graph.cod_ports + graph.dom_ports)
    for w in range(len(wires)):
        if w not in boundary and len(owners[w]) == 2:
            bundles[tuple(sorted(owners[w]))].append(w)
    bonds = []
    for (a, b), bundle in bundles.items():
        cut = components(*args, omit=bundle)
        left = next(c.factors for c in cut if a in c.factors)
        if b not in left:
            right = next(c.factors for c in cut if b in c.factors)
            # Use the first endpoint's declared port order for the product space.
            order = tuple(dict.fromkeys(w for w in factors[a].ports if w in bundle))
            bonds.append(Bond(order, Space(tuple(wires[w].axis for w in order)), (left, right)))
    return Connectivity(groups, tuple(bonds))
