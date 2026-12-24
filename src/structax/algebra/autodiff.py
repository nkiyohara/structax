"""Forward and reverse differentiation of storage-backed tensor contractions.

Cotangents use the real Frobenius pairing Re sum(conj(seed) * tangent), as in
PyTorch. For JAX's bilinear cotangent encoding, conjugate the seed on entry
and the result on exit. TensorNode ports always follow the stored tensor's axes.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from operator import index
from typing import Any

import numpy as np
from array_api_compat import array_namespace

from .. import kernels
from ..backends import array_dtype
from ..fields import array_leaves
from .network import TensorNetwork
from .nodes import TensorNode, Wire
from .space import Axis, Signature, TensorSpace


def network_slots(network):
    """Occurrences of differentiable storage, in the canonical network's numbering."""
    return {
        **{("factor", i): f for i, f in enumerate(network.nodes)},
        **{("wire", i): w for i, w in enumerate(network.wires) if w.weight is not None},
    }


def slot_storage(slot):
    return slot.value if isinstance(slot, TensorNode) else slot.weight


def _slot(slots, kind, i):
    key = kind, index(i)
    if key not in slots:
        raise ValueError(f"no differentiable {kind} at index {i}")
    return key


def _directions(slots, nodes, wires):
    by_storage = {}
    for kind, mapping in (("factor", nodes), ("wire", wires)):
        for i, tangent in (mapping or {}).items():
            value = slot_storage(slots[_slot(slots, kind, i)])
            if tuple(tangent.shape) != tuple(value.shape):
                raise ValueError(f"tangent shape for {kind} {i} must be {value.shape}")
            if by_storage.setdefault(id(value), tangent) is not tangent:
                raise ValueError("shared storage received distinct tangent directions")
    return by_storage


def insert_direction(network, key, direction):
    """Replace one generator or weighted wire while preserving its port orientation."""
    kind, i = key
    if kind == "factor":
        nodes = list(network.nodes)
        nodes[i] = replace(nodes[i], value=direction, properties=frozenset())
        return replace(network, nodes=tuple(nodes), properties=frozenset())
    wires = list(network.wires)
    wires[i] = replace(wires[i], weight=direction)
    return replace(network, wires=tuple(wires), properties=frozenset())


def network_jvp(
    network: TensorNetwork,
    node_tangents: dict[int, Any],
    wire_tangents: dict[int, Any] | None = None,
) -> tuple[TensorNetwork, ...]:
    """One product-rule term per occurrence of a perturbed storage object.

    Supply a direction at any occurrence of a shared array. An empty tuple
    denotes zero. Tangents inherit conjugation but have no primal certificates.
    """
    slots = network_slots(network)
    directions = _directions(slots, node_tangents, wire_tangents)
    terms = []
    for key, slot in slots.items():
        tangent = directions.get(id(slot_storage(slot)))
        if tangent is not None:
            terms.append(insert_direction(network, key, tangent))
    return tuple(terms)


def _seed(network, cotangent):
    if isinstance(cotangent, TensorNetwork):
        if cotangent.signature.axes != network.signature.axes:
            raise ValueError("cotangent axes must match the ordered primal boundary")
        return cotangent
    if not hasattr(cotangent, "shape"):
        like = next(iter(array_leaves(network)), None)
        if like is None:
            like = kernels.constant(value=1, dtype="real")
        cotangent = array_namespace(like).asarray(cotangent, device=getattr(like, "device", None))
    return TensorNetwork.from_array(cotangent, signature=network.signature)


def _as_factor(slot, i):
    if isinstance(slot, TensorNode):
        return slot
    return TensorNode(
        slot.weight, Signature(outputs=TensorSpace((slot.axis,))), (i,), conjugated=slot.conjugated
    )


def _open_hole(network, key, slot):
    """Keep the seed boundary open so a subsequent JVP holds the seed fixed."""
    kind, i = key
    f = _as_factor(slot, i)
    nodes, wires = network.nodes, network.wires
    if kind == "factor":
        nodes = nodes[:i] + nodes[i + 1 :]
    else:
        wires = wires[:i] + (Wire(slot.axis),) + wires[i + 1 :]
    return TensorNetwork(
        nodes,
        wires,
        f.ports,
        network.output_ports + network.input_ports,
        network.coefficient,
        _coefficients=network._coefficients,
    )


def _attach(hole, seed, f):
    if f.conjugated:
        seed = seed.H.T
    else:
        hole = hole.H.T
    nodes, wires, rows, cols = hole._union(seed)
    cut = len(f.signature.outputs)
    return TensorNetwork(
        nodes,
        wires,
        hole.output_ports[:cut],
        hole.output_ports[cut:],
        hole.coefficient * seed.coefficient,
        tuple(zip(hole.input_ports, rows + cols, strict=True)),
    )


def occurrence_environment(network, seed, key, slot):
    """The entrywise cotangent of one occurrence, in its original port order."""
    return _attach(_open_hole(network, key, slot), seed, _as_factor(slot, key[1]))


def pair_networks(left, right):
    """Close matching tensor boundaries to compute the complex Frobenius pairing."""
    if left.signature.axes != right.signature.axes:
        raise ValueError("pairing needs matching ordered axes")
    left = left.H.T
    nodes, wires, rows, cols = left._union(right)
    return TensorNetwork(
        nodes,
        wires,
        (),
        (),
        left.coefficient * right.coefficient,
        tuple(zip(left.output_ports + left.input_ports, rows + cols, strict=True)),
    )


def inline_generators(network, replacements):
    """Splice entry-equivalent networks into the indicated generator occurrences."""
    if not replacements:
        return network
    nodes, wires, joins = [], list(network.wires), []
    coefficient = network.coefficient
    for i, node in enumerate(network.nodes):
        replacement = replacements.get(i)
        if replacement is None:
            nodes.append(node)
            continue
        if node.conjugated:
            replacement = replacement.H.T
        start = len(wires)
        labels = range(start, start + len(replacement.wires))
        wires.extend(replacement.wires)
        nodes.extend(f.rewire(labels) for f in replacement.generators)
        joins.extend(
            zip(
                node.ports,
                (labels[w] for w in replacement.output_ports + replacement.input_ports),
                strict=True,
            )
        )
        coefficient *= replacement.coefficient
    return TensorNetwork(
        tuple(nodes),
        tuple(wires),
        network.output_ports,
        network.input_ports,
        coefficient,
        tuple(joins),
        _coefficients=network._coefficients,
    )


def _tensor(value, ports, wires):
    return TensorNode(
        value, Signature(outputs=TensorSpace(tuple(wires[w].axis for w in ports))), ports
    )


def _complex(value):
    dtype = value.dtype
    if isinstance(dtype, str) and dtype in ("real", "complex"):
        return dtype == "complex"
    return array_dtype(dtype).kind == "c"


def _project(network, target):
    """Project a complex environment onto real storage using a two-state contraction."""
    if _complex(target):
        return network
    nodes = list(network.nodes)
    wires = list(network.wires)
    for i, w in enumerate(wires):
        if w.weight is not None and _complex(w.weight):
            nodes.append(_as_factor(w, i))
            wires[i] = Wire(w.axis)
    coefficient = network.coefficient
    if isinstance(coefficient, (complex, np.complexfloating)):
        like = next(iter(array_leaves(target)), target)
        xp = array_namespace(like)
        coefficient = xp.asarray(coefficient, device=getattr(like, "device", None))
        nodes.append(_tensor(coefficient, (), wires))
        coefficient = 1
    positions = [i for i, f in enumerate(nodes) if _complex(f.value)]
    if not positions:
        return network
    # Real and imaginary coordinates of the running product. Only state zero
    # enters and leaves the chain, giving Re(product) before summing indices.
    previous = ()
    for i in positions:
        f = nodes[i]
        z = f.entries()
        xp = array_namespace(z)
        r, s = xp.real(z), xp.imag(z)
        following = () if i == positions[-1] else (len(wires),)
        if following:
            wires.append(Wire(Axis(2)))
        column = xp.stack((r, s)) if following else r
        if previous:
            column = xp.stack((column, xp.stack((-s, r)) if following else -s))
        nodes[i] = _tensor(column, previous + following + f.ports, wires)
        previous = following
    return replace(network, nodes=tuple(nodes), wires=tuple(wires), coefficient=coefficient)


def _single(network, seed, key, slot):
    return _project(occurrence_environment(network, seed, key, slot), slot_storage(slot))


def node_cotangent(network: TensorNetwork, node_index: int, cotangent) -> TensorNetwork:
    """Pull back one factor occurrence, retaining its stored port order and cut."""
    slots = network_slots(network)
    key = _slot(slots, "factor", node_index)
    return _single(network, _seed(network, cotangent), key, slots[key])


def wire_cotangent(network: TensorNetwork, wire_index: int, cotangent) -> TensorNetwork:
    """Pull back one weighted wire to its stored diagonal vector."""
    slots = network_slots(network)
    key = _slot(slots, "wire", wire_index)
    return _single(network, _seed(network, cotangent), key, slots[key])


def _shared(network, seed, keys, slots):
    """Sum tied holes with one selector wire, retaining the other primal storage.

    At selector value k, occurrence k becomes equality legs to the output.
    Other occurrences keep their values and their output legs are unconstrained.
    """
    nodes, wires, rows, cols = network._union(seed)
    joins = tuple(zip(network.output_ports + network.input_ports, rows + cols, strict=True))
    wires = list(wires)
    result = []
    target = _as_factor(slots[keys[0]], keys[0][1])
    selector = len(wires)
    wires.append(Wire(Axis(len(keys))))
    outputs = tuple(range(len(wires), len(wires) + len(target.ports)))
    wires.extend(Wire(a) for a in target.signature.axes)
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
    for i, f in enumerate(nodes):
        orientation = flips if i < len(network.nodes) else seed_flips
        result.append(conditional(f, choices.get(("factor", i)), orientation))
    for i, w in enumerate(wires[:selector]):
        if w.weight is None:
            continue
        orientation = flips if i < len(network.wires) else seed_flips
        branch = choices.get(("wire", i))
        if branch is None and len(set(orientation)) == 1:
            wires[i] = w.conj() if orientation[0] else w
        else:
            result.append(conditional(_as_factor(w, i), branch, orientation))
            wires[i] = Wire(w.axis)
    cut = len(target.signature.outputs)
    coefficient = network.coefficient.conjugate() * seed.coefficient
    scalars = tuple(coefficient if flip else coefficient.conjugate() for flip in flips)
    if all(s == scalars[0] for s in scalars):
        coefficient = scalars[0]
    else:
        like = next(iter(array_leaves(target.value)), target.value)
        xp = array_namespace(like)
        weights = xp.asarray(scalars, device=getattr(like, "device", None))
        result.append(_tensor(weights, (selector,), wires))
        coefficient = 1
    total = TensorNetwork(
        tuple(result), tuple(wires), outputs[:cut], outputs[cut:], coefficient, joins
    )
    return _project(total, target.value)


def _groups(slots):
    groups = defaultdict(list)
    for key, slot in slots.items():
        groups[id(slot_storage(slot))].append(key)
    return groups.values()


def network_vjp(
    network: TensorNetwork, cotangent, *, nodes=None, wires=None
) -> tuple[dict[int, TensorNetwork], dict[int, TensorNetwork]]:
    """Return storage gradients at the requested factor and weighted-wire indices.

    Each requested occurrence includes all aliases, even outside the requested
    indices. Aliases with the same typed cut share the returned network object.
    """
    slots = network_slots(network)
    requested: set[tuple[str, int]] = set()
    for kind, indices in (("factor", nodes), ("wire", wires)):
        if indices is None:
            requested.update(key for key in slots if key[0] == kind)
        else:
            requested.update(_slot(slots, kind, i) for i in indices)
    fs: dict[int, TensorNetwork] = {}
    ws: dict[int, TensorNetwork] = {}
    if not requested:
        return fs, ws
    seed = _seed(network, cotangent)
    for keys in _groups(slots):
        if requested.isdisjoint(keys):
            continue
        first = keys[0]
        gradient = (
            _single(network, seed, first, slots[first])
            if len(keys) == 1
            else _shared(network, seed, keys, slots)
        )
        views = {gradient.signature: gradient}
        for key in keys:
            if key in requested:
                f = _as_factor(slots[key], key[1])
                if f.signature not in views:
                    views[f.signature] = _alias_boundary(gradient, f)
                (fs if key[0] == "factor" else ws)[key[1]] = views[f.signature]
    return fs, ws


def _alias_boundary(network, f):
    """Present one storage gradient at the typed boundary of another occurrence."""
    if network.signature == f.signature:
        return network
    ports = list(network.output_ports + network.input_ports)
    nodes, wires = list(network.nodes), list(network.wires)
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
            wires.append(Wire(axis))
            nodes.append(_tensor(identity, (w, ports[i]), wires))
    cut = len(f.signature.outputs)
    return TensorNetwork(
        tuple(nodes),
        tuple(wires),
        tuple(ports[:cut]),
        tuple(ports[cut:]),
        network.coefficient,
        _coefficients=network._coefficients,
    )


def network_hvp(
    network: TensorNetwork,
    cotangent,
    node_tangents: dict[int, Any],
    wire_tangents: dict[int, Any] | None = None,
) -> tuple[dict[int, tuple[TensorNetwork, ...]], dict[int, tuple[TensorNetwork, ...]]]:
    """JVP of the storage pullback with fixed cotangent, as tuples of additive terms.

    Differentiate each open hole before attaching the constant seed. This also
    preserves derivatives when attaching a structured seed would fuse weights
    or cancel an isometry against a primal operand.
    """
    slots = network_slots(network)
    directions = _directions(slots, node_tangents, wire_tangents)
    fs: dict[int, tuple[TensorNetwork, ...]] = {}
    ws: dict[int, tuple[TensorNetwork, ...]] = {}
    if not slots:
        return fs, ws
    seed = _seed(network, cotangent)
    for keys in _groups(slots):
        terms: list[TensorNetwork] = []
        for key in keys:
            f = _as_factor(slots[key], key[1])
            hole = _open_hole(network, key, slots[key])
            df: dict[int, Any] = {}
            dw: dict[int, Any] = {}
            for (kind, i), slot in network_slots(hole).items():
                storage_id = id(slot_storage(slot))
                if storage_id in directions:
                    (df if kind == "factor" else dw)[i] = directions[storage_id]
            terms.extend(
                _project(_attach(term, seed, f), f.value) for term in network_jvp(hole, df, dw)
            )
        for key in keys:
            f = _as_factor(slots[key], key[1])
            group = fs if key[0] == "factor" else ws
            group[key[1]] = tuple(_alias_boundary(term, f) for term in terms)
    return fs, ws
