"""Forward and reverse differentiation of storage-backed tensor contractions.

Cotangents use the real Frobenius pairing Re sum(conj(seed) * tangent), as in
PyTorch. For JAX's bilinear cotangent encoding, conjugate the seed on entry
and the result on exit. Factor ports always follow the stored tensor's axes.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from operator import index
from typing import Any

import numpy as np
from array_api_compat import array_namespace

from .. import kernels
from ..backends import canonical_dtype
from ..fields import array_leaves
from .generators import Factor, Spider
from .hypergraph import OpenHypergraph
from .space import Axis, Signature, Space


def _slots(graph):
    """Occurrences of differentiable storage, in the canonical graph's numbering."""
    return {
        **{("factor", i): f for i, f in enumerate(graph.factors)},
        **{("wire", i): w for i, w in enumerate(graph.wires) if w.weight is not None},
    }


def _storage(slot):
    return slot.value if isinstance(slot, Factor) else slot.weight


def _slot(slots, kind, i):
    key = kind, index(i)
    if key not in slots:
        raise ValueError(f"no differentiable {kind} at index {i}")
    return key


def _directions(slots, factors, wires):
    by_storage = {}
    for kind, mapping in (("factor", factors), ("wire", wires)):
        for i, tangent in (mapping or {}).items():
            value = _storage(slots[_slot(slots, kind, i)])
            if tuple(tangent.shape) != tuple(value.shape):
                raise ValueError(f"tangent shape for {kind} {i} must be {value.shape}")
            if by_storage.setdefault(id(value), tangent) is not tangent:
                raise ValueError("shared storage received distinct tangent directions")
    return by_storage


def jvp_hypergraph(
    graph: OpenHypergraph,
    factor_tangents: dict[int, Any],
    wire_tangents: dict[int, Any] | None = None,
) -> tuple[OpenHypergraph, ...]:
    """One product-rule term per occurrence of a perturbed storage object.

    Supply a direction at any occurrence of a shared array. An empty tuple
    denotes zero. Tangents inherit conjugation but have no primal certificates.
    """
    slots = _slots(graph)
    directions = _directions(slots, factor_tangents, wire_tangents)
    terms = []
    for (kind, i), slot in slots.items():
        tangent = directions.get(id(_storage(slot)))
        if tangent is None:
            continue
        if kind == "factor":
            factors = list(graph.factors)
            factors[i] = replace(slot, value=tangent, properties=frozenset())
            terms.append(replace(graph, factors=tuple(factors), properties=frozenset()))
        else:
            wires = list(graph.wires)
            wires[i] = replace(slot, weight=tangent)
            terms.append(replace(graph, wires=tuple(wires), properties=frozenset()))
    return tuple(terms)


def _seed(graph, cotangent):
    if isinstance(cotangent, OpenHypergraph):
        if cotangent.signature.axes != graph.signature.axes:
            raise ValueError("cotangent axes must match the ordered primal boundary")
        return cotangent
    if not hasattr(cotangent, "shape"):
        like = next(iter(array_leaves(graph)), None)
        if like is None:
            like = kernels.constant(value=1, dtype="real")
        cotangent = array_namespace(like).asarray(cotangent, device=getattr(like, "device", None))
    return OpenHypergraph.atom(cotangent, graph.signature)


def _as_factor(slot, i):
    if isinstance(slot, Factor):
        return slot
    return Factor(slot.weight, Signature(cod=Space((slot.axis,))), (i,), conjugated=slot.conjugated)


def _open_hole(graph, key, slot):
    """Keep the seed boundary open so a subsequent JVP holds the seed fixed."""
    kind, i = key
    f = _as_factor(slot, i)
    factors, wires = graph.factors, graph.wires
    if kind == "factor":
        factors = factors[:i] + factors[i + 1 :]
    else:
        wires = wires[:i] + (Spider(slot.axis),) + wires[i + 1 :]
    return OpenHypergraph(
        factors,
        wires,
        f.ports,
        graph.cod_ports + graph.dom_ports,
        graph.scalar,
        _coefficients=graph._coefficients,
    )


def _attach(hole, seed, f):
    if f.conjugated:
        seed = seed.H.T
    else:
        hole = hole.H.T
    factors, wires, rows, cols = hole._union(seed)
    cut = len(f.signature.cod)
    return OpenHypergraph(
        factors,
        wires,
        hole.cod_ports[:cut],
        hole.cod_ports[cut:],
        hole.scalar * seed.scalar,
        tuple(zip(hole.dom_ports, rows + cols, strict=True)),
    )


def _tensor(value, ports, wires):
    return Factor(value, Signature(cod=Space(tuple(wires[w].axis for w in ports))), ports)


def _complex(value):
    dtype = value.dtype
    if isinstance(dtype, str) and dtype in ("real", "complex"):
        return dtype == "complex"
    return canonical_dtype(dtype).kind == "c"


def _project(graph, target):
    """Project a complex environment onto real storage using a two-state contraction."""
    if _complex(target):
        return graph
    factors = list(graph.factors)
    wires = list(graph.wires)
    for i, w in enumerate(wires):
        if w.weight is not None and _complex(w.weight):
            factors.append(_as_factor(w, i))
            wires[i] = Spider(w.axis)
    scalar = graph.scalar
    if isinstance(scalar, (complex, np.complexfloating)):
        like = next(iter(array_leaves(target)), target)
        xp = array_namespace(like)
        coefficient = xp.asarray(scalar, device=getattr(like, "device", None))
        factors.append(_tensor(coefficient, (), wires))
        scalar = 1
    positions = [i for i, f in enumerate(factors) if _complex(f.value)]
    if not positions:
        return graph
    # Real and imaginary coordinates of the running product. Only state zero
    # enters and leaves the chain, giving Re(product) before summing indices.
    previous = ()
    for i in positions:
        f = factors[i]
        z = f.entries()
        xp = array_namespace(z)
        r, s = xp.real(z), xp.imag(z)
        following = () if i == positions[-1] else (len(wires),)
        if following:
            wires.append(Spider(Axis(2)))
        column = xp.stack((r, s)) if following else r
        if previous:
            column = xp.stack((column, xp.stack((-s, r)) if following else -s))
        factors[i] = _tensor(column, previous + following + f.ports, wires)
        previous = following
    return replace(graph, factors=tuple(factors), wires=tuple(wires), scalar=scalar)


def _single(graph, seed, key, slot):
    f = _as_factor(slot, key[1])
    return _project(_attach(_open_hole(graph, key, slot), seed, f), f.value)


def punch_hole(graph: OpenHypergraph, factor_index: int, cotangent) -> OpenHypergraph:
    """Pull back one factor occurrence, retaining its stored port order and cut."""
    slots = _slots(graph)
    key = _slot(slots, "factor", factor_index)
    return _single(graph, _seed(graph, cotangent), key, slots[key])


def wire_vjp(graph: OpenHypergraph, wire_index: int, cotangent) -> OpenHypergraph:
    """Pull back one weighted spider to its stored diagonal vector."""
    slots = _slots(graph)
    key = _slot(slots, "wire", wire_index)
    return _single(graph, _seed(graph, cotangent), key, slots[key])


def _shared(graph, seed, keys, slots):
    """Sum tied holes with one selector wire, retaining the other primal storage.

    At selector value k, occurrence k becomes equality legs to the output.
    Other occurrences keep their values and their output legs are unconstrained.
    """
    factors, wires, rows, cols = graph._union(seed)
    joins = tuple(zip(graph.cod_ports + graph.dom_ports, rows + cols, strict=True))
    wires = list(wires)
    result = []
    target = _as_factor(slots[keys[0]], keys[0][1])
    selector = len(wires)
    wires.append(Spider(Axis(len(keys))))
    outputs = tuple(range(len(wires), len(wires) + len(target.ports)))
    wires.extend(Spider(a) for a in target.signature.axes)
    choices = {key: j for j, key in enumerate(keys)}
    flips = tuple(not slots[key].conjugated for key in keys)

    def conditional(f, branch, conjugate):
        # Uniform orientation on an unaffected generator preserves its storage
        # and certificates for cancellation and e-class interning.
        if branch is None and (len(set(conjugate)) == 1 or not _complex(f.value)):
            return replace(f, conjugated=f.conjugated != conjugate[0])
        value = f.entries()
        xp = array_namespace(value)
        options = dict(dtype=value.dtype, device=getattr(value, "device", None))
        entries = [value.conj() if c else value for c in conjugate]
        if branch is not None:
            entries[branch] = xp.ones_like(value)
            for w, out in zip(f.ports, outputs, strict=True):
                eye = xp.eye(wires[w].axis.size, **options)
                legs = [xp.ones_like(eye)] * len(keys)
                legs[branch] = eye
                result.append(_tensor(xp.stack(legs), (selector, w, out), wires))
        return _tensor(xp.stack(entries), (selector, *f.ports), wires)

    seed_flips = tuple(not c for c in flips)
    for i, f in enumerate(factors):
        orientation = flips if i < len(graph.factors) else seed_flips
        result.append(conditional(f, choices.get(("factor", i)), orientation))
    for i, w in enumerate(wires[:selector]):
        if w.weight is None:
            continue
        orientation = flips if i < len(graph.wires) else seed_flips
        branch = choices.get(("wire", i))
        if branch is None and len(set(orientation)) == 1:
            wires[i] = w.conj() if orientation[0] else w
        else:
            result.append(conditional(_as_factor(w, i), branch, orientation))
            wires[i] = Spider(w.axis)
    cut = len(target.signature.cod)
    coefficient = graph.scalar.conjugate() * seed.scalar
    scalars = tuple(coefficient if flip else coefficient.conjugate() for flip in flips)
    if all(s == scalars[0] for s in scalars):
        coefficient = scalars[0]
    else:
        like = next(iter(array_leaves(target.value)), target.value)
        xp = array_namespace(like)
        weights = xp.asarray(scalars, device=getattr(like, "device", None))
        result.append(_tensor(weights, (selector,), wires))
        coefficient = 1
    total = OpenHypergraph(
        tuple(result), tuple(wires), outputs[:cut], outputs[cut:], coefficient, joins
    )
    return _project(total, target.value)


def _groups(slots):
    groups = defaultdict(list)
    for key, slot in slots.items():
        groups[id(_storage(slot))].append(key)
    return groups.values()


def vjp_hypergraph(
    graph: OpenHypergraph, cotangent, *, factors=None, wires=None
) -> tuple[dict[int, OpenHypergraph], dict[int, OpenHypergraph]]:
    """Return storage gradients at the requested factor and weighted-wire indices.

    Each requested occurrence includes all aliases, even outside the requested
    indices. Aliases with the same typed cut share the returned graph object.
    """
    slots = _slots(graph)
    requested = set()
    for kind, indices in (("factor", factors), ("wire", wires)):
        if indices is None:
            requested.update(key for key in slots if key[0] == kind)
        else:
            requested.update(_slot(slots, kind, i) for i in indices)
    fs, ws = {}, {}
    if not requested:
        return fs, ws
    seed = _seed(graph, cotangent)
    for keys in _groups(slots):
        if requested.isdisjoint(keys):
            continue
        first = keys[0]
        gradient = (
            _single(graph, seed, first, slots[first])
            if len(keys) == 1
            else _shared(graph, seed, keys, slots)
        )
        views = {gradient.signature: gradient}
        for key in keys:
            if key in requested:
                f = _as_factor(slots[key], key[1])
                if f.signature not in views:
                    views[f.signature] = _alias_boundary(gradient, f)
                (fs if key[0] == "factor" else ws)[key[1]] = views[f.signature]
    return fs, ws


def _alias_boundary(graph, f):
    """Present one storage gradient at the typed boundary of another occurrence."""
    if graph.signature == f.signature:
        return graph
    ports = list(graph.cod_ports + graph.dom_ports)
    factors, wires = list(graph.factors), list(graph.wires)
    for i, (w, axis) in enumerate(zip(ports, f.signature.axes, strict=True)):
        if wires[w].axis != axis:
            # A typed identity transports equal coordinates across different names.
            like = next(iter(array_leaves(f)), None)
            if like is None:
                like = f.entries()
            identity = array_namespace(like).eye(
                axis.size, dtype=like.dtype, device=getattr(like, "device", None)
            )
            ports[i] = len(wires)
            wires.append(Spider(axis))
            factors.append(_tensor(identity, (w, ports[i]), wires))
    cut = len(f.signature.cod)
    return OpenHypergraph(
        tuple(factors),
        tuple(wires),
        tuple(ports[:cut]),
        tuple(ports[cut:]),
        graph.scalar,
        _coefficients=graph._coefficients,
    )


def hvp_hypergraph(
    graph: OpenHypergraph,
    cotangent,
    factor_tangents: dict[int, Any],
    wire_tangents: dict[int, Any] | None = None,
) -> tuple[dict[int, tuple[OpenHypergraph, ...]], dict[int, tuple[OpenHypergraph, ...]]]:
    """JVP of the storage pullback with fixed cotangent, as tuples of additive terms.

    Differentiate each open hole before attaching the constant seed. This also
    preserves derivatives when attaching a structured seed would fuse weights
    or cancel an isometry against a primal operand.
    """
    slots = _slots(graph)
    directions = _directions(slots, factor_tangents, wire_tangents)
    fs, ws = {}, {}
    if not slots:
        return fs, ws
    seed = _seed(graph, cotangent)
    for keys in _groups(slots):
        terms = []
        for key in keys:
            f = _as_factor(slots[key], key[1])
            hole = _open_hole(graph, key, slots[key])
            df, dw = {}, {}
            for (kind, i), slot in _slots(hole).items():
                storage_id = id(_storage(slot))
                if storage_id in directions:
                    (df if kind == "factor" else dw)[i] = directions[storage_id]
            terms.extend(
                _project(_attach(term, seed, f), f.value) for term in jvp_hypergraph(hole, df, dw)
            )
        for key in keys:
            f = _as_factor(slots[key], key[1])
            group = fs if key[0] == "factor" else ws
            group[key[1]] = tuple(_alias_boundary(term, f) for term in terms)
    return fs, ws
