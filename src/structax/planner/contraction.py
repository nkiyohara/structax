"""Pairwise elimination of tensor indices, including copy wires and ordered outputs."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cache
from itertools import combinations
from math import prod
from numbers import Number

import numpy as np

from ..algebra import Axis
from ..errors import PlanningError, SearchBudgetExceeded
from ..fields import array_leaves
from ..kernels.cost import Work
from ..limits import ExecutionCost, Limits, price_cost
from ..operators import Operator
from ..operators.traversal import ActionCost


@dataclass(frozen=True)
class _Cost:
    flops: int = 0
    memory: int = 0
    depth: int = 0
    traffic: int = 0
    form: int = 0

    def __add__(self, other):
        return _Cost(
            self.flops + other.flops,
            self.memory + other.memory,
            self.depth + other.depth,
            self.traffic + other.traffic,
            max(self.form, other.form),
        )

    def repeat(self, n):
        return _Cost(
            self.flops * n,
            self.memory * n,
            self.depth * n,
            self.traffic * n,
            self.form if n else 0,
        )


def _step(flops, out, read, *, form=0):
    return _Cost(flops, out, 1, out + read, form)


@dataclass(frozen=True)
class _OperandCost:
    """Estimated action and formation work for one generator at its stored cut."""

    apply: _Cost
    dense: bool = False
    formation: _Cost | None = None


def _operand_cost(value, m, n, *, ssa):
    declared = (
        value.direct_cost("apply")
        if isinstance(value, Operator)
        else ActionCost(m * n, m, m * n + n, True)
    )
    if isinstance(declared, ActionCost):
        action = _step(declared.flops, declared.stored_entries, declared.read_entries)
        if declared.matrix_available:
            return _OperandCost(action, dense=True)
    elif declared is not None:
        work = (declared.factor, *declared.queries.values(), declared.checks)
        action = _step(
            sum(int(w.flops) for w in work), sum(int(w.stored_entries) for w in work), m + n
        )
    else:
        action = _step(m * n, m, m * n + n)
    formation = _step(0, m * n, 0, form=m * n) if ssa else None
    return _OperandCost(action, formation=formation)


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
    transpose_factor: bool = False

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
    return price_cost(
        target, ExecutionCost(flops, traffic * width, steps, depth=steps, kernel_flops=kernel_flops)
    )


def _dominates(a, b):
    return (
        a.flops <= b.flops
        and a.traffic <= b.traffic
        and a.depth <= b.depth
        and a.memory <= b.memory
        and a.peak <= b.peak
        and a.formed <= b.formed
    )


@dataclass(frozen=True)
class _Incidence:
    ports: tuple[tuple[int, ...], ...]
    conjugated: tuple[bool, ...]
    wire_axes: tuple[Axis, ...]
    weighted: tuple[bool, ...]
    output_ports: tuple[int, ...]
    input_ports: tuple[int, ...]
    coefficient: Number


def contraction_node(network, columns=None):
    """The original incidence, with a free RHS column index for a matrix action."""
    axes = tuple(w.axis for w in network.wires)
    weighted = tuple(w.weight is not None for w in network.wires)
    rows, cols = network.output_ports, network.input_ports
    if columns is not None:
        wire = len(axes)
        axes += (Axis(columns),)
        weighted += (False,)
        rows += (wire,)
        cols += (wire,)
    return _Incidence(
        tuple(f.ports for f in network.generators),
        tuple(f.conjugated for f in network.generators),
        axes,
        weighted,
        rows,
        cols,
        network.coefficient,
    )


def contraction_ports(node, action):
    """The ordered operands, including implicit unit weights and any action input."""
    ports = node.ports
    used = set().union(*ports)
    if action:
        used.update(node.input_ports)
    wires = tuple(i for i, w in enumerate(node.weighted) if w or i not in used)
    ports += tuple((i,) for i in wires)
    if action:
        ports += (node.input_ports,)
    outputs = node.output_ports if action else node.output_ports + node.input_ports
    return ports or ((),), wires, outputs


def contraction_paths(
    network,
    limits=Limits(),
    target=None,
    *,
    action=False,
    dense_entry_limit=None,
    columns=None,
    ssa=False,
    preserve_alternatives=False,
    allow_output=False,
):
    """Pareto frontier for joint extraction. Memory counts stored intermediate entries.

    Each binary step reads its two operands, writes the surviving indices and sums
    all newly private indices. An action attaches an input tensor to the domain
    ports: the intermediate carrying that input can be a vector at form=0.

    Up to ten tensor operands (including wire weights), use exact subset DP.
    A joint or verified search keeps feasible orders through final scoring
    within the search budget. Ordinary forward search prunes dominated orders.
    Larger contractions choose the cheapest feasible step, breaking ties by size.
    SSA clients delegate matrix formation to child goals and enforce their work
    limits on the assembled program. `allow_output` exempts the final result from
    the formation limit when the caller needs the entries as RHS data.
    """
    generators = network.generators
    operands = tuple(
        (
            f.signature,
            _operand_cost(f.value, f.signature.outputs.size, f.signature.inputs.size, ssa=ssa),
        )
        for f in generators
    )
    vector_limit = max(network.inputs.size, network.outputs.size)
    if dense_entry_limit is None:
        dense_entry_limit = limits.max_dense_entries
        if dense_entry_limit is None:
            dense_entry_limit = max(
                vector_limit, max((prod(a.shape) for a in array_leaves(network)), default=0)
            )
    h = contraction_node(network, columns)
    axes = h.wire_axes

    def size(wires):
        return prod(axes[w].size for w in wires)

    ports, wires, outputs = contraction_ports(h, action)
    stored = [size(p) for p in h.ports]
    stored.extend(axes[w].size if h.weighted[w] else 0 for w in wires)
    if action:
        stored.append(size(h.input_ports))
    if not stored:
        stored.append(0)
    output_size = size(outputs)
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
        if (
            n <= 1
            or (allow_output and mask == full)
            or (
                action
                and mask & (1 << (count - 1))
                and (
                    n <= vector_limit * (columns if columns is not None else 1)
                    or len(boundary(mask)) <= (2 if columns is not None else 1)
                )
            )
        ):
            return 0
        return n

    def feasible(t):
        return t.formed <= dense_entry_limit and (
            ssa
            or (limits.max_flops is None or t.flops <= limits.max_flops)
            and (
                limits.max_stored_entries is None
                or max(t.memory, t.peak) <= limits.max_stored_entries
            )
        )

    def score(t):
        return price(
            t.flops, t.traffic, t.depth, limits, target, kernel_flops=(("contraction", t.flops),)
        )

    # A compact leaf is either formed once at its first use, or acts on the
    # neighboring tensor's columns. The latter never constructs the leaf matrix.
    compact = {1 << i: (v, sig) for i, (sig, v) in enumerate(operands) if not v.dense}
    projections = {}

    def materialize(mask):
        if mask not in compact:
            return _Cost()
        cost = _materialize(*compact[mask], limits)
        return None if cost is None else cost + projections.get(mask, _Cost())

    def join(a, b, left, right):
        mask = a | b
        n = entries(mask)
        costs = []
        for operand, other in ((a, b), (b, a)):
            if operand not in compact:
                continue
            v, sig = compact[operand]
            index = operand.bit_length() - 1
            p = ports[index]
            if len(set(p)) != len(p) or (setup := materialize(other)) is None:
                continue
            outputs, inputs = set(p[: len(sig.outputs)]), set(p[len(sig.outputs) :])
            for transpose in (False, True):
                rows, cols = (inputs, outputs) if transpose else (outputs, inputs)
                if (
                    not cols
                    or cols & boundary(mask)
                    or not cols <= boundary(other)
                    or rows & boundary(other)
                ):
                    continue
                width = size(boundary(other) - cols)
                applied = (
                    _operand_cost(
                        generators[index].value, sig.inputs.size, sig.outputs.size, ssa=ssa
                    )
                    if transpose
                    else v
                )
                cost = setup + applied.apply.repeat(width)
                if not rows <= boundary(mask):
                    image = size(rows) * width
                    cost += _step(image - n if ssa else image, n, image)
                costs.append(("factor action", cost, index, transpose))
        prep = [materialize(o) for o in (a, b)]
        if None not in prep:
            step = _step(size(boundary(a) | boundary(b)), n, left.entries + right.entries)
            costs.append(("contract", sum(prep, step), None, False))
        for kernel, c, acting, transpose in costs:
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
                transpose,
            )

    states = {}
    for i, p in enumerate(ports):
        mask = 1 << i
        n = entries(mask)
        # Repeated indices are a diagonal view. Private indices require a reduction.
        reduce = set(p) != boundary(mask)
        synthetic = i >= len(h.ports) and stored[i] == 0
        alloc = n if reduce or synthetic else 0
        unary_flops = size(set(p)) if reduce else 0
        if ssa:
            unary_flops = max(0, unary_flops - n)
        defer_projection = reduce and mask in compact and len(set(p)) == len(p) and mask != full
        if defer_projection:
            # A factor action can reduce private output wires after the apply.
            # Only a path that forms the factor pays for its leaf projection.
            projections[mask] = _step(unary_flops, alloc, stored[i], form=formed(mask, alloc))
            reduce, unary_flops, alloc = False, 0, 0
        t = ContractionTree(
            (i,),
            None,
            None,
            unary_flops,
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
        remaining = limits.search_budget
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
                                if not feasible(t):
                                    continue
                                if preserve_alternatives:
                                    # Local forward dominance says nothing about reuse in
                                    # the pullback or evidence for the final program.
                                    if remaining == 0:
                                        raise SearchBudgetExceeded(
                                            "plan",
                                            "preserving contraction paths",
                                            (f"search budget {limits.search_budget} exhausted",),
                                            ("increase Limits.search_budget",),
                                        )
                                    remaining -= 1
                                else:
                                    if any(_dominates(s, t) for s in frontier):
                                        continue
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
