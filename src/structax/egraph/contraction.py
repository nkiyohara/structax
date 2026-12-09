"""Pairwise elimination of tensor indices, including copy wires and ordered outputs."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cache
from itertools import combinations
from math import ceil, log2, prod

import numpy as np

from ..algebra import TensorNetwork
from ..errors import PlanningError
from ..kernels.cost import Work
from ..limits import Limits
from .graph import EGraph, _network_node, add_leaf


@dataclass(frozen=True)
class _Cost:
    flops: int = 0
    memory: int = 0
    depth: int = 0
    traffic: int = 0
    form: int = 0
    contraction: int = 0

    def __add__(self, other):
        return _Cost(
            self.flops + other.flops,
            self.memory + other.memory,
            self.depth + other.depth,
            self.traffic + other.traffic,
            max(self.form, other.form),
            self.contraction + other.contraction,
        )

    def repeat(self, n):
        return _Cost(
            self.flops * n,
            self.memory * n,
            self.depth * n,
            self.traffic * n,
            self.form if n else 0,
            self.contraction * n,
        )

    @property
    def work(self):
        return Work(self.flops, self.memory, self.depth, (("contraction", self.contraction),))


def _step(flops, out, read, *, form=0):
    return _Cost(flops, out, 1, out + read, form)


@dataclass(frozen=True)
class RepresentationCost:
    """Costs per use of this representation, separate from its one-time setup."""

    apply: _Cost
    solve: _Cost | None = None
    determinant: _Cost | None = None
    dense: bool = False
    diagonal: bool = False
    star_incidence: bool = False
    formation: _Cost | None = None
    bound: _Cost | None = None
    forward: _Cost | None = None
    equation: bool = False
    permutation: bool = False


def _dense(m, n):
    return RepresentationCost(
        _step(m * n, m, m * n + n), dense=True, bound=_step(4 * m * n, m * n, m * n)
    )


def _diagonal(n):
    step = _step(n, n, 2 * n)
    return RepresentationCost(step, step, _step(n, 2, n), diagonal=True, bound=_step(2 * n, n, n))


def _leaf_value(node):
    k = node.kind
    m, n = node.signature.outputs.size, node.signature.inputs.size
    if k in ("identity", "zero", "diagonal") or dict(node.meta).get("bandwidth") == (
        0,
        0,
    ):
        return _diagonal(n)
    elif k in ("fourier", "fourier_adjoint", "circulant"):
        fft = _step(3 * n * max(1, ceil(log2(max(n, 1)))), n, 2 * n)
        return RepresentationCost(fft)
    elif k == "banded" and "bandwidth" in dict(node.meta):
        b = min(n, sum(dict(node.meta)["bandwidth"]) + 1)
        return RepresentationCost(_step(b * n, m, b * n + n))
    elif k == "semiseparabletriangular":
        # One scan carries the generator state; even dense transitions cost
        # linear work in their stored entries over the sequence.
        entries = dict(node.meta).get("storage_entries", n * n)
        return RepresentationCost(_step(4 * max(n, entries), m, entries + n))
    elif k == "triangular":
        step = _step(n * n // 2, n, n * n + n)
        return RepresentationCost(step, step, _step(n, 2, n))
    elif k in (
        "dense",
        "scalar",
        "axis_order",
        "circulant_column",
        "unitary",
        "orthonormal",
    ):
        return _dense(m, n)
    else:
        return RepresentationCost(_step(m * n, m, m * n + n))


def _materialize(value, s, limits):
    if value.dense:
        return _Cost()
    if value.formation is not None:
        return value.formation
    n, m = s.inputs.size, s.outputs.size
    if limits.max_column_loops is not None and n > limits.max_column_loops:
        return None
    return value.apply.repeat(n) + _step(
        0, n * m, n * m, form=n * m if s.inputs.axes and s.outputs.axes else 0
    )


@dataclass(frozen=True)
class ContractionTree:
    """Leaves number factors first, then wire vectors and an optional input vector."""

    factors: tuple[int, ...]
    left: ContractionTree | None
    right: ContractionTree | None
    flops: int
    memory: int
    depth: int
    traffic: int
    peak: int
    formed: int
    entries: int
    action: bool = False
    kernel: str = "contract"
    acting_factor: int | None = None

    @property
    def work(self):
        return Work(self.flops, self.memory, self.depth, (("contraction", self.flops),))

    def explain(self):
        if self.left is None:
            return str(self.factors[0])
        return f"({self.left.explain()} × {self.right.explain()})"


def price(flops, traffic, steps, limits, target=None, *, kernel_flops=()):
    target = target or limits.cost_model
    if target is None:
        return flops, traffic, steps
    width = np.dtype(limits.working_dtype or getattr(target, "dtype", None) or "float64").itemsize
    return target.estimate(flops, traffic * width, steps, depth=steps, kernel_flops=kernel_flops)


def _dominates(a, b):
    return (
        a.flops <= b.flops
        and a.traffic <= b.traffic
        and a.depth <= b.depth
        and a.memory <= b.memory
    )


def contraction_paths(
    network, limits=Limits(), target=None, *, action=False, dense_entry_limit=None, operands=()
):
    """Pareto frontier for joint extraction. Memory counts stored intermediate entries.

    Each binary step reads its two operands, writes the surviving indices and sums
    all newly private indices. An action attaches an input tensor to the domain
    ports: the intermediate carrying that input can be a vector at form=0.

    A bare NetworkNode describes incidence only and assumes stored dense
    factors. An TensorNetwork supplies the actual storage and compact actions.
    Joint extraction supplies the selected representation for each child class.
    Up to ten tensor operands (including wire weights), use exact subset DP.
    Larger contractions choose the cheapest feasible step, breaking ties by size.
    """
    if isinstance(network, TensorNetwork):
        g = EGraph()
        atoms = [next(iter(g[add_leaf(g, f)].nodes)) for f in network._generators]
        operands = tuple((a.signature, _leaf_value(a)) for a in atoms)
        if dense_entry_limit is None and limits.max_dense_entries is None:
            dense_entry_limit = max(
                [
                    network.inputs.size,
                    network.outputs.size,
                    *(dict(a.meta)["storage_entries"] for a in atoms),
                    *(w.axis.size for w in network.wires if w.weight is not None),
                ]
            )
        network = _network_node(network, tuple(range(len(network._generators))), id)
    h = network
    axes = h.wire_axes

    def size(wires):
        return prod(axes[w].size for w in wires)

    ports = list(h.ports)
    stored = [size(p) for p in ports]
    used = set(sum(h.ports, ()))
    if action:
        used.update(h.input_ports)
    for i, w in enumerate(h.wire_weights):
        if w is not None or i not in used:
            ports.append((i,))
            stored.append(axes[i].size if w is not None else 0)
    if action:
        ports.append(h.input_ports)
        stored.append(h.signature.inputs.size)
    outputs = h.output_ports if action else h.output_ports + h.input_ports
    output_size = size(outputs)
    if dense_entry_limit is None:
        dense_entry_limit = (
            limits.max_dense_entries
            if limits.max_dense_entries is not None
            else max(*stored, h.signature.outputs.size, h.signature.inputs.size)
        )
    vector_limit = max(h.signature.outputs.size, h.signature.inputs.size)
    if not ports:
        ports, stored = [()], [0]
    count = len(ports)
    full = (1 << count) - 1
    memberships = [sum(1 << i for i, p in enumerate(ports) if w in p) for w in range(len(axes))]

    @cache
    def boundary(mask):
        return frozenset(
            w
            for w, owners in enumerate(memberships)
            if owners & mask and (owners & ~mask or w in outputs)
        )

    @cache
    def entries(mask):
        return size(boundary(mask))

    def formed(mask, n):
        if n <= 1 or (
            action and mask & (1 << (count - 1)) and (n <= vector_limit or len(boundary(mask)) <= 1)
        ):
            return 0
        return n

    def feasible(t):
        return (
            t.formed <= dense_entry_limit
            and (limits.max_flops is None or t.flops <= limits.max_flops)
            and (
                limits.max_memory_entries is None
                or max(t.memory, t.peak) <= limits.max_memory_entries
            )
        )

    def score(t):
        return price(
            t.flops, t.traffic, t.depth, limits, target, kernel_flops=(("contraction", t.flops),)
        )

    # A compact leaf is either formed once at its first use, or acts on the
    # neighboring tensor's columns. The latter never constructs the leaf matrix.
    compact = {1 << i: (v, sig) for i, (sig, v) in enumerate(operands) if not v.dense}

    def join(a, b, left, right):
        mask = a | b
        n = entries(mask)
        costs = []
        for operand, other in ((a, b), (b, a)):
            if operand not in compact:
                continue
            v, sig = compact[operand]
            p = ports[operand.bit_length() - 1]
            rows, cols = set(p[: len(sig.outputs)]), set(p[len(sig.outputs) :])
            if (
                len(set(p)) != len(p)
                or not cols
                or cols & boundary(mask)
                or not cols <= boundary(other)
                or rows & boundary(other)
                or not rows <= boundary(mask)
            ):
                continue
            columns = size(boundary(other) - cols)
            setup = _materialize(*compact[other], limits) if other in compact else _Cost()
            if setup is not None:
                costs.append(
                    ("factor action", setup + v.apply.repeat(columns), operand.bit_length() - 1)
                )
        prep = [_materialize(*compact[o], limits) for o in (a, b) if o in compact]
        if None not in prep:
            step = _step(size(boundary(a) | boundary(b)), n, left.entries + right.entries)
            costs.append(("contract", sum(prep, step), None))
        for kernel, c, acting in costs:
            yield ContractionTree(
                left.factors + right.factors,
                left,
                right,
                left.flops + right.flops + c.flops,
                left.memory + right.memory + c.memory,
                left.depth + right.depth + c.depth,
                left.traffic + right.traffic + c.traffic,
                max(left.peak, right.peak, n, c.form),
                max(left.formed, right.formed, formed(mask, n), c.form),
                n,
                action,
                kernel,
                acting,
            )

    states = {}
    for i, p in enumerate(ports):
        mask = 1 << i
        n = entries(mask)
        # Repeated indices are a diagonal view. Private indices require a reduction.
        reduce = set(p) != boundary(mask)
        synthetic = i >= len(h.ports) and stored[i] == 0
        alloc = n if reduce or synthetic else 0
        t = ContractionTree(
            (i,),
            None,
            None,
            size(set(p)) if reduce else 0,
            alloc,
            int(reduce or synthetic),
            stored[i] + alloc if alloc else 0,
            alloc,
            formed(mask, alloc),
            n,
            action,
        )
        if mask in compact and (reduce or len(set(p)) != len(p) or mask == full):
            cost = _materialize(*compact.pop(mask), limits)
            if cost is None:
                return ()
            t = replace(
                t,
                flops=t.flops + cost.flops,
                memory=t.memory + cost.memory,
                depth=t.depth + cost.depth,
                traffic=t.traffic + cost.traffic,
                peak=max(t.peak, cost.form),
                formed=max(t.formed, cost.form),
                kernel="form",
            )
        if not feasible(t):
            return ()
        states[mask] = [t]
    if count - int(action) <= 10:
        for mask in range(1, full + 1):
            if mask in states:
                continue
            frontier = []
            a = (mask - 1) & mask
            while a:
                b = mask ^ a
                if a < b:
                    for left in states.get(a, ()):
                        for r in states.get(b, ()):
                            for t in join(a, b, left, r):
                                if feasible(t) and not any(_dominates(s, t) for s in frontier):
                                    frontier = [s for s in frontier if not _dominates(t, s)]
                                    frontier.append(t)
                a = (a - 1) & mask
            states[mask] = frontier
    else:
        while len(states) > 1:
            best = None
            for a, b in combinations(states, 2):
                for t in join(a, b, states[a][0], states[b][0]):
                    if not feasible(t):
                        continue
                    left, right = states[a][0], states[b][0]
                    delta = t.flops - left.flops - right.flops
                    cost = price(
                        delta,
                        t.traffic - left.traffic - right.traffic,
                        t.depth - left.depth - right.depth,
                        limits,
                        target,
                        kernel_flops=(("contraction", delta),),
                    )
                    key = (cost, t.entries, a, b)
                    if best is None or key < best[0]:
                        best = key, a, b, t
            if best is None:
                return ()
            _, a, b, t = best
            del states[a], states[b]
            states[a | b] = [t]
    results = []
    for t in states[full]:
        # Equality on repeated boundary ports expands at the boundary only. A
        # final scalar multiply can be fused into the last contraction's write.
        expand = len(outputs) != len(set(outputs))
        scale = h.coefficient != 1
        if expand or scale:
            alloc = output_size if expand or not t.memory else 0
            t = replace(
                t,
                flops=t.flops + int(scale) * output_size,
                memory=t.memory + alloc,
                depth=t.depth + int(bool(alloc)),
                traffic=t.traffic + alloc + int(scale) * t.entries,
                peak=max(t.peak, output_size),
                formed=max(t.formed, formed(full, output_size)),
                entries=output_size,
            )
        if feasible(t):
            results.append(t)
    return tuple(sorted(results, key=score))


def optimize_contraction(network, limits=Limits(), target=None, *, action=False):
    paths = contraction_paths(network, limits, target, action=action)
    if not paths:
        raise PlanningError(
            "contract",
            "contraction path",
            ("no feasible intermediate",),
            ("Raise formation or work limits, or request a matrix-free action.",),
        )
    return paths[0]
