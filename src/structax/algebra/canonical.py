"""Canonical representatives of typed, port-colored open hypergraphs."""

from collections import Counter, defaultdict
from itertools import chain

from .. import kernels
from ..backends import canonical_dtype
from ..fields import array_leaves
from ..operators import Operator, operators_in, same
from ..operators.helpers import promote_dtypes
from .generators import Factor, Spider, _Coefficient
from .space import Signature, Space
from .topology import Partition, components


def _fuse(factors, wires, cod, dom, joins):
    partition = Partition(len(wires))
    for a, b in joins:
        partition.join(a, b)
    labels, fused = [], {}
    for i, wire in enumerate(wires):
        root = partition.root(i)
        if root not in fused:
            fused[root] = wire
        elif wire.weight is not None:
            old = fused[root]
            fused[root] = (
                wire if old.weight is None else Spider(wire.axis, old.entries() * wire.entries())
            )
        labels.append(root)
    positions = {root: i for i, root in enumerate(fused)}
    labels = [positions[root] for root in labels]
    return (
        tuple(f.rewire(labels) for f in factors),
        tuple(fused.values()),
        tuple(labels[i] for i in cod),
        tuple(labels[i] for i in dom),
    )


def _cancellation(factors, wires, boundary):
    """A contracted orthonormal leg must be private, summed, and unweighted."""
    degree = Counter(chain(boundary, *(f.ports for f in factors)))
    candidates = defaultdict(list)
    for i, f in enumerate(factors):
        if "isometry" not in f.properties:
            continue
        legs = [(f.cod_ports, f.dom_ports, "columns")]
        if "unitary" in f.properties:
            legs.append((f.dom_ports, f.cod_ports, "rows"))
        for inner, outer, side in legs:
            if len(set(inner)) != len(inner) or any(
                degree[w] != 2 or wires[w].weight is not None for w in inner
            ):
                continue
            key = f.signature, side, inner
            for j, other in candidates[key, not f.conjugated]:
                if same(f.value, factors[j].value):
                    return (i, j), inner, tuple(zip(outer, other, strict=True))
            candidates[key, f.conjugated].append((i, outer))
    return None


def _colors(values):
    palette = {key: i for i, key in enumerate(sorted(set(values)))}
    return tuple(palette[v] for v in values)


def _orbit_order(labeling, factors, wires):
    # Equal encodings are genuine automorphisms. Keep existing storage slots
    # stable under permutations of the same operands without coloring by value.
    encoding, fs, ws = labeling
    return encoding, tuple(id(factors[i].value) for i in fs), tuple(id(wires[i].weight) for i in ws)


def _label_component(fs, ws, factors, wires, cod, dom):
    """Individualize unresolved factor colors until incidence has an exact encoding."""
    fn = {i: n for n, i in enumerate(fs)}
    wn = {i: n for n, i in enumerate(ws)}
    ports = [tuple(wn[w] for w in factors[i].ports) for i in fs]
    neighbors = [[] for _ in ws]
    for i, legs in enumerate(ports):
        for p, w in enumerate(legs):
            neighbors[w].append((p, i))
    boundary = [[] for _ in ws]
    for p, w in enumerate(cod + dom):
        if w in wn:
            boundary[wn[w]].append(p)
    f0 = _colors([factors[i].color for i in fs])
    w0 = _colors([(wires[i].color, tuple(b)) for i, b in zip(ws, boundary, strict=True)])

    def search(fc, wc):
        while True:
            fc1 = _colors(
                [(c, tuple(wc[w] for w in legs)) for c, legs in zip(fc, ports, strict=True)]
            )
            wc1 = _colors(
                [
                    (c, tuple(sorted((p, fc1[f]) for p, f in ns)))
                    for c, ns in zip(wc, neighbors, strict=True)
                ]
            )
            if fc == fc1 and wc == wc1:
                break
            fc, wc = fc1, wc1
        cells = defaultdict(list)
        for i, color in enumerate(fc):
            cells[color].append(i)
        # Permuting twins with identical ordered incident wires changes no encoding.
        unresolved = [g for g in cells.values() if len({ports[i] for i in g}) > 1]
        if unresolved:
            # Choose a cell by invariant color, independent of input traversal.
            cell = min(unresolved, key=lambda g: (len(g), fc[g[0]]))
            representatives = {}
            for i in sorted(cell, key=lambda i: id(factors[fs[i]].value)):
                representatives.setdefault(ports[i], i)
            return min(
                (
                    search(_colors([(c, i == pivot) for i, c in enumerate(fc)]), wc)
                    for pivot in representatives.values()
                ),
                key=lambda r: _orbit_order(r, factors, wires),
            )
        order = sorted(fs, key=lambda i: (fc[fn[i]], id(factors[i].value)))
        ordered_wires = tuple(
            dict.fromkeys(
                chain((w for w in cod + dom if w in wn), *(factors[i].ports for i in order))
            )
        )
        labels = {w: i for i, w in enumerate(ordered_wires)}
        key = (
            tuple((wires[w].color, tuple(boundary[wn[w]])) for w in ordered_wires),
            tuple((factors[i].color, tuple(labels[w] for w in factors[i].ports)) for i in order),
        )
        return key, order, ordered_wires

    return search(f0, w0)


def _coefficient(factors, weights=(), retained=(), *, zero=False):
    values = [v for v in (*(f.value for f in factors), *weights) if hasattr(v, "dtype")]
    dtype = promote_dtypes(
        *(v.dtype if isinstance(v, Operator) else canonical_dtype(v) for v in values)
    )
    statuses = {id(code): code for op in operators_in(values) for code in op._stored_statuses}
    for f in factors:
        if isinstance(f, _Coefficient):
            statuses.update((id(code), code) for code in f._statuses)
    if dtype is None and not statuses:
        return ()
    if retained and not statuses:
        remaining = [f.value for f in retained]
        existing = promote_dtypes(
            *(v.dtype if isinstance(v, Operator) else canonical_dtype(v) for v in remaining)
        )
        if existing is not None and promote_dtypes(dtype, existing) == existing:
            return ()
    like = next(iter(array_leaves(values)), None)
    unit = (kernels.zeros if zero else kernels.ones)((), dtype=dtype or "real", like=like)
    return (_Coefficient(unit, Signature(), (), _statuses=tuple(statuses.values())),)


def canonicalize(factors, wires, cod, dom, joins, scalar):
    """Validate the incidence table, simplify it, and return canonical field values."""
    for w in chain(cod, dom, *(f.ports for f in factors), *joins):
        if not 0 <= w < len(wires):
            raise ValueError("wire index outside the incidence table")
    for f in factors:
        if tuple(wires[w].axis for w in f.ports) != f.signature.axes:
            raise ValueError("generator port disagrees with wire type")
    for a, b in joins:
        if wires[a].axis != wires[b].axis:
            raise ValueError("cannot fuse different typed axes")
    if scalar == 0 or any("zero" in f.properties for f in factors):
        boundary = tuple(Spider(wires[w].axis) for w in cod + dom)
        units = _coefficient(factors, [w.weight for w in wires if w.weight is not None], zero=True)
        return units, boundary, tuple(range(len(cod))), tuple(range(len(cod), len(boundary))), 0

    identities = [f for f in factors if "identity" in f.properties]
    joins = tuple(chain(joins, *(zip(f.cod_ports, f.dom_ports, strict=True) for f in identities)))
    factors = tuple(f for f in factors if "identity" not in f.properties)
    factors += _coefficient(identities, retained=factors) if identities else ()
    factors, wires, cod, dom = _fuse(factors, wires, cod, dom, joins)
    while match := _cancellation(factors, wires, cod + dom):
        removed, consumed, joins = match
        cancelled = tuple(factors[i] for i in removed)
        factors = tuple(f for i, f in enumerate(factors) if i not in removed)
        factors += _coefficient(cancelled, retained=factors)
        # Each consumed index has already been summed by the isometry law.
        keep = [w for w in range(len(wires)) if w not in consumed]
        labels = {w: i for i, w in enumerate(keep)}
        factors, wires, cod, dom = _fuse(
            tuple(f.rewire(labels) for f in factors),
            tuple(wires[i] for i in keep),
            tuple(labels[i] for i in cod),
            tuple(labels[i] for i in dom),
            tuple((labels[a], labels[b]) for a, b in joins),
        )
    used = set(chain(cod, dom, *(f.ports for f in factors)))
    for i, wire in enumerate(wires):
        if i not in used:
            if wire.weight is None:
                scalar *= wire.axis.size
            else:
                # Keep the reduction in the incidence table so planning and
                # differentiation see the original vector rather than its sum.
                factors += (
                    Factor(
                        wire.weight,
                        Signature(cod=Space((wire.axis,))),
                        (i,),
                        conjugated=wire.conjugated,
                    ),
                )
                wires = (*wires[:i], Spider(wire.axis), *wires[i + 1 :])
                used.add(i)
    if scalar == 0:
        return canonicalize(factors, wires, cod, dom, (), scalar)
    parts = [
        _label_component(c.factors, c.wires, factors, wires, cod, dom)
        for c in components(factors, len(wires), cod, dom)
        if c.factors or set(c.wires) & used
    ]
    parts.sort(key=lambda result: _orbit_order(result, factors, wires))
    order = tuple(w for _, _, ws in parts for w in ws)
    labels = {w: i for i, w in enumerate(order)}
    return (
        tuple(factors[i].rewire(labels) for _, fs, _ in parts for i in fs),
        tuple(wires[i] for i in order),
        tuple(labels[i] for i in cod),
        tuple(labels[i] for i in dom),
        scalar,
    )
