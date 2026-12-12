"""Pairwise elimination of tensor indices, including copy wires and ordered outputs."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cache
from itertools import combinations
from math import ceil, log2, prod
from numbers import Number
from string import ascii_letters

import numpy as np

from .. import kernels as k
from ..algebra import Axis
from ..backends import canonical_dtype
from ..errors import PlanningError, Unsupported
from ..fields import array_leaves
from ..ir import ask, guard
from ..ir.trace import current
from ..kernels.cost import Work
from ..limits import ExecutionCost, Limits, price_cost
from ..operators import (
    DFT,
    Banded,
    Circulant,
    Dense,
    Diagonal,
    Identity,
    Operator,
    Orthonormal,
    Triangular,
    Zero,
    operators_in,
)
from ..queries import action_dtype, apply, dense_entries, entry_dtype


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
    if not isinstance(value, Operator) or isinstance(value, (Dense, Orthonormal)):
        return _OperandCost(_step(m * n, m, m * n + n), dense=True)
    if isinstance(value, (Identity, Zero, Diagonal)):
        action = _step(n, m, 2 * n)
    elif isinstance(value, (DFT, Circulant)):
        action = _step(3 * n * max(1, ceil(log2(max(n, 1)))), n, 2 * n)
    elif isinstance(value, Banded):
        bands = len(value.offsets)
        action = _step(bands * n, m, bands * n + n)
    elif isinstance(value, Triangular):
        action = _step(n * n // 2, n, 2 * n)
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
        tuple(f.ports for f in network._generators),
        tuple(f.conjugated for f in network._generators),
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
    allow_output=False,
):
    """Pareto frontier for joint extraction. Memory counts stored intermediate entries.

    Each binary step reads its two operands, writes the surviving indices and sums
    all newly private indices. An action attaches an input tensor to the domain
    ports: the intermediate carrying that input can be a vector at form=0.

    Up to ten tensor operands (including wire weights), use exact subset DP.
    Larger contractions choose the cheapest feasible step, breaking ties by size.
    SSA clients delegate matrix formation to child goals and enforce their work
    limits on the assembled program. `allow_output` exempts the final result from
    the formation limit when the caller needs the entries as RHS data.
    """
    generators = network._generators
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


def wire_einsum(values, labels, output):
    """Record one contraction with locally numbered incidence labels."""
    if len(values) == 1:
        (ports,) = labels
        if ports == output:
            return values[0]
        if len(ports) == len(output) == len(set(ports)) and set(ports) == set(output):
            order = tuple(ports.index(w) for w in output)
            return k.moveaxis(values[0], source=order, destination=tuple(range(len(ports))))
    wires = dict.fromkeys(w for p in labels for w in p)
    if len(wires) > len(ascii_letters):
        # Axes occurring in the same operands with the same multiplicity can
        # be one Cartesian index. This also works for repeated (diagonal) legs.
        groups = {}
        for w in wires:
            incidence = tuple(p.count(w) for p in (*labels, output))
            groups.setdefault(incidence, []).append(w)

        def axes_for(p, operand):
            order, packed = [], []
            for group, (incidence, members) in enumerate(groups.items()):
                positions = [[i for i, wire in enumerate(p) if wire == w] for w in members]
                for occurrence in range(incidence[operand]):
                    order.extend(index[occurrence] for index in positions)
                    packed.append(group)
            return order, tuple(packed)

        sizes = {w: n for p, a in zip(labels, values, strict=True) for w, n in zip(p, a.shape)}
        group_sizes = tuple(prod(sizes[w] for w in members) for members in groups.values())
        operands, subscripts = [], []
        for i, (p, a) in enumerate(zip(labels, values, strict=True)):
            axes, packed = axes_for(p, i)
            a = k.moveaxis(a, source=tuple(axes), destination=tuple(range(len(p))))
            operands.append(a.reshape(tuple(group_sizes[g] for g in packed)))
            subscripts.append(packed)
        axes, packed = axes_for(output, -1)
        value = wire_einsum(operands, subscripts, packed)
        value = value.reshape(tuple(sizes[output[i]] for i in axes))
        return k.moveaxis(value, source=tuple(range(len(axes))), destination=tuple(axes))
    symbols = dict(zip(wires, ascii_letters))

    def fmt(p):
        return "".join(symbols[w] for w in p)

    equation = ",".join(fmt(p) for p in labels) + "->" + fmt(output)
    if all(canonical_dtype(v).kind == "b" for v in values):
        # Backends differ in Boolean einsum support. With 0/1 operands the
        # result is true exactly when at least one product is true.
        terms = (k.astype(v, dtype=np.float32) for v in values)
        return k.astype(k.einsum(*terms, subscripts=equation), dtype=np.bool_)
    return k.einsum(*values, subscripts=equation)


def wire_output(value, labels, outputs, axes, *, contract=wire_einsum):
    """Order the free indices and embed explicitly repeated ports."""
    unique = tuple(dict.fromkeys(outputs))
    value = contract((value,), (labels,), unique)
    current = list(unique)
    for pos, w in enumerate(outputs):
        if w in outputs[:pos]:
            size = axes[w].size
            grid = k.arange(value, n=size)
            shape = [1] * (len(current) + 1)
            shape[current.index(w)] = shape[pos] = size
            mask = k.eq(grid[:, None], grid).reshape(tuple(shape))
            zero = k.constant(value=0, dtype=value.dtype)
            value = k.where(mask, k.expand_dims(value, axis=pos), zero)
            current.insert(pos, w)
    return value


def compile_contraction(
    node, tree, tensor_at, apply_at, signatures, wire_at, like, dtype, *, contract=wire_einsum
):
    """Translate the tree to kernels, using the caller's storage and action providers."""
    ports, wires, outputs = contraction_ports(node, tree.action)
    output_labels = tuple(dict.fromkeys(outputs))
    unit = not node.ports and not wires and not tree.action
    input_shape = tuple(node.wire_axes[w].size for w in node.input_ports)

    def lower(t):
        inside = frozenset(t.factors)
        outside = set(outputs).union(*(p for i, p in enumerate(ports) if i not in inside))
        boundary = (
            output_labels
            if t is tree
            else tuple(sorted(outside.intersection(w for i in inside for w in ports[i])))
        )
        if t.left is None:
            (i,) = t.factors
            p = ports[i]
            if len(p) == len(boundary) and set(p) == set(boundary):
                boundary = p

            def project(a):
                return contract((a,), (p,), boundary)

            if tree.action and i == len(ports) - 1:
                return lambda x: project(x.reshape(input_shape)), boundary
            if i < len(node.ports):
                a = tensor_at(i)
                if node.conjugated[i]:
                    a = a.conj()
            elif unit:
                a = k.ones((), dtype=dtype, like=like)
            else:
                w = wires[i - len(node.ports)]
                a = (
                    wire_at(w)
                    if node.weighted[w]
                    else k.ones((node.wire_axes[w].size,), dtype=dtype, like=like)
                )
            value = project(a)
            return lambda x: value, boundary
        if t.kernel == "factor action":
            i = t.acting_factor
            other, labels = lower(t.right if i in t.left.factors else t.left)
            sig = signatures[i]
            cut = len(sig.outputs)
            rows, cols = ports[i][:cut], ports[i][cut:]
            if t.transpose_factor:
                rows, cols, sig = cols, rows, sig.T
            extra = tuple(w for w in labels if w not in cols)
            extra_shape = tuple(node.wire_axes[w].size for w in extra)

            def apply_factor(x):
                b = contract((other(x),), (labels,), cols + extra)
                b = b.reshape((sig.inputs.size, prod(extra_shape)))
                a = (
                    apply_at(i, b.conj(), extra, t.transpose_factor).conj()
                    if node.conjugated[i]
                    else apply_at(i, b, extra, t.transpose_factor)
                )
                return contract(
                    (a.reshape(sig.outputs.shape + extra_shape),), (rows + extra,), boundary
                )

            return apply_factor, boundary
        left, lp = lower(t.left)
        right, rp = lower(t.right)
        return lambda x: contract((left(x), right(x)), (lp, rp), boundary), boundary

    run, labels = lower(tree)

    def evaluate(x):
        value = wire_output(run(x), labels, outputs, node.wire_axes, contract=contract)
        if node.coefficient == 0:
            return k.zeros(value.shape, like=value, dtype=value.dtype)
        if node.coefficient == 1:
            return value
        scale = (
            k.constant(value=node.coefficient, dtype=dtype) if like is None else node.coefficient
        )
        return value * scale

    return evaluate


def _action_columns(vector):
    return vector.shape[1] if vector is not None and vector.ndim == 2 else None


def _zero_contraction(network, vector):
    return (
        network.coefficient == 0
        or any(w.axis.size == 0 for w in network.wires)
        or _action_columns(vector) == 0
    )


def _formation_limit(network, builder):
    if builder.dense_entry_limit is not None:
        return builder.dense_entry_limit
    return builder.limits.dense_entry_limit(array_leaves(network), dimension=max(network.shape))


def wire_contraction_paths(network, vector=None, *, allow_output=False):
    """Feasible formation policies for a GoalGraph contraction."""
    if _zero_contraction(network, vector):
        return (None,)
    builder = current()
    return contraction_paths(
        network,
        builder.limits,
        action=vector is not None,
        columns=_action_columns(vector),
        dense_entry_limit=_formation_limit(network, builder),
        ssa=True,
        allow_output=allow_output,
    )


def emit_contraction(network, tree, *, vector=None, allow_output=False):
    """Record a contraction policy using ordinary SSA kernels and child queries."""
    builder = current()
    shape = network.tensor_shape if vector is None else (network.outputs.size, *vector.shape[1:])
    dtype = builder.dtype(entry_dtype(network) if vector is None else action_dtype(network, vector))
    statuses = tuple(
        dict.fromkeys(code for op in operators_in(network) for code in op._stored_statuses)
    )
    if _zero_contraction(network, vector):
        limit = _formation_limit(network, builder)
        if vector is None and not allow_output and (entries := prod(shape)) > max(limit, 1):
            raise Unsupported(
                f"the tensor has {entries:,} entries; Limits.max_dense_entries is {limit:,}"
            )
        like = vector if vector is not None else next(iter(array_leaves(network)), None)
        result = k.zeros(shape, dtype=dtype, like=like)
        if vector is not None:
            statuses += vector.guards
        return guard(result, *statuses) if statuses else result
    if tree is None:
        limit = _formation_limit(network, builder)
        raise Unsupported(
            f"no feasible contraction path under Limits.max_dense_entries = {limit:,}"
        )

    factors = network._generators
    columns = _action_columns(vector)
    node = contraction_node(network, columns)

    def cast(value):
        return value if value.dtype == dtype else k.astype(value, dtype=dtype)

    def tensor_at(i):
        f = factors[i]
        a = f.value
        if isinstance(a, Dense):
            a = a.oriented(a.matrix)
        elif isinstance(a, Operator):
            a = ask(dense_entries(a))
        return cast(a).reshape(f.signature.outputs.shape + f.signature.inputs.shape)

    def apply_at(i, x, extra, transpose):
        aligned = columns is not None and extra == node.input_ports[-1:]
        if x.dtype.kind == "b":
            x = k.astype(x, dtype=np.float32)
        value = factors[i].value
        return cast(ask(apply(value.T if transpose else value, x), per_column=aligned))

    result = compile_contraction(
        node,
        tree,
        tensor_at,
        apply_at,
        tuple(f.signature for f in factors),
        lambda w: cast(network.wires[w].entries()),
        None,
        dtype,
    )(None if vector is None else cast(vector))
    if result.shape != shape:
        result = result.reshape(shape)
    return guard(result, *statuses) if statuses else result


def lower_contraction(network, vector=None):
    """Plan and lower a tensor value or a flat vector/matrix action."""
    paths = wire_contraction_paths(network, vector)
    return emit_contraction(network, paths[0] if paths else None, vector=vector)
