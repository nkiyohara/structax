"""Forward and joint pricing. Selected slots affect costs, never gradient semantics."""

from dataclasses import dataclass, replace
from fractions import Fraction
from numbers import Integral
from typing import Any

from ..backends import canonical_dtype
from ..errors import PlanningError, SearchBudgetExceeded, Unsupported
from ..fields import array_leaves, map_leaves
from ..ir.layout import InputSlot, input_slots
from ..ir.program import column_loops
from ..ir.trace import target_time
from ..kernels.cost import JointCost
from .assemble import Assembled, exceeds_work_limits, resource_limit_error
from .differential import differentiable
from .extract import assemble_feasible, exact_number, extract, feasible_candidates, scalar_proposals
from .pullback import Reverse


@dataclass(frozen=True, order=True)
class ArgumentPath:
    index: int
    path: str

    def __str__(self):
        return f"args[{self.index}]{self.path}"


@dataclass(frozen=True)
class Dependencies:
    """Opacity widens selection without erasing the paths that are known."""

    paths: frozenset[ArgumentPath] = frozenset()
    opaque: bool = False

    def union(self, other):
        return Dependencies(self.paths | other.paths, self.opaque or other.opaque)


_UNKNOWN = Dependencies(opaque=True)


@dataclass(frozen=True)
class Origin:
    slot: InputSlot
    dependencies: Dependencies

    @property
    def arguments(self):
        return frozenset(path.index for path in self.dependencies.paths)

    def selected(self, wrt):
        if self.dependencies.opaque:
            return wrt is None or bool(wrt)
        if wrt is None:
            return bool(self.dependencies.paths)
        return not self.arguments.isdisjoint(wrt)

    def describe(self, wrt, names=()):
        terms = [
            f"{names[path.index]}{path.path}" if names else str(path)
            for path in sorted(self.dependencies.paths)
        ]
        if self.dependencies.opaque:
            widened = wrt and self.arguments.isdisjoint(wrt)
            terms.append("opaque (widened), missing input dependency" if widened else "opaque")
        return ", ".join(terms) or "constant"


@dataclass(frozen=True)
class Objective:
    optimize: str
    origins: tuple[Origin, ...]
    requested: frozenset[int] | None
    names: tuple[str, ...] | None = None

    @property
    def argnums(self) -> tuple[int, ...] | None:
        """Declared parameter positions for a builder, or None for all."""
        if self.names is None or self.requested is None:
            return None
        return tuple(sorted(self.requested))

    @property
    def wrt(self) -> frozenset[int] | None:
        """Bound query slots for an operand request."""
        return self.requested if self.names is None else None

    @property
    def mask(self) -> tuple[int, ...] | None:
        """The policy key. An empty joint mask is distinct from forward."""
        return self.selected if self.optimize == "joint" else None

    @property
    def widened(self) -> bool:
        return bool(self.requested) and any(
            o.dependencies.opaque and o.arguments.isdisjoint(self.requested) for o in self.origins
        )

    @property
    def selected(self):
        return tuple(o.slot.index for o in self.origins if o.selected(self.requested))

    def explain(self):
        if self.optimize == "forward":
            return "optimize=forward"
        if self.names is None:
            request = "wrt=all" if self.requested is None else f"wrt={sorted(self.requested)}"
        elif self.argnums is None:
            request = "argnums=all"
        else:
            labels = [self.names[i] for i in self.argnums]
            request = f"argnums={self.argnums}, parameters={labels}"
        slots = ", ".join(
            f"slot {o.slot.index} ← {o.describe(self.requested, self.names)}" for o in self.origins
        )
        return f"optimize=joint, {request}, slots={list(self.selected)}\n{slots}"


FORWARD = Objective("forward", (), None)


def check_request(optimize, selection, *, option="wrt"):
    if optimize not in ("forward", "joint"):
        raise ValueError("optimize must be forward or joint")
    if optimize == "forward" and selection is not None:
        raise ValueError(f"{option} requires joint optimization")


def slot_objective(layout, mask):
    """Canonical input paths for a query whose operands are already bound."""
    if mask is None:
        return FORWARD
    slots = tuple(s for s in input_slots(layout) if differentiable(s))
    paths: dict[int, set[ArgumentPath]] = {s.index: set() for s in slots}

    def record(path, value):
        if isinstance(value, InputSlot) and value.index in paths:
            paths[value.index].add(ArgumentPath(value.index, path))
        return value

    map_leaves(layout.tree, record)
    origins = tuple(Origin(s, Dependencies(frozenset(paths[s.index]))) for s in slots)
    return Objective("joint", origins, frozenset(mask))


def operands(layout, arrays, optimize, wrt):
    """Match direct requests at the query boundary, by reference only."""
    check_request(optimize, wrt)
    if optimize == "forward":
        return FORWARD
    slots = {
        id(value): slot.index
        for slot, value in zip(input_slots(layout), arrays, strict=True)
        if differentiable(slot)
    }
    if wrt is None:
        return Objective("joint", slot_objective(layout, slots.values()).origins, None)
    if not isinstance(wrt, (tuple, list)):
        raise ValueError("wrt must be a tuple of bound query operands, for example wrt=(b,)")
    chosen = set()
    for item in wrt:
        leaves = [value for value in array_leaves(item) if inexact(value)]
        if not leaves:
            raise ValueError(
                "wrt expects bound operands with differentiable arrays. Use argnums on @compute"
            )
        for value in leaves:
            if id(value) not in slots:
                raise ValueError("wrt operand is not a bound differentiable input of these queries")
            chosen.add(slots[id(value)])
    return slot_objective(layout, chosen)


def inexact(leaf):
    """Return None for an opaque object, distinct from a known discrete input."""
    if not hasattr(leaf, "dtype") or not hasattr(leaf, "shape"):
        return None
    return getattr(canonical_dtype(leaf), "kind", None) in ("f", "c")


def _argument_paths(arguments):
    # Visit before deduplication. A shared leaf can occur at several paths
    # both within a single argument and across distinct arguments.
    inputs = {}
    sources: dict[int, set[ArgumentPath]] = {}
    for i, arg in enumerate(arguments):

        def visit(path, leaf):
            if inexact(leaf):
                inputs[id(leaf)] = leaf
                sources.setdefault(id(leaf), set()).add(ArgumentPath(i, path))
            return leaf

        map_leaves(arg, visit)
    paths = {key: Dependencies(frozenset(group)) for key, group in sources.items()}
    return tuple(inputs.values()), paths


def argument_indices(request, count: int, option: str) -> frozenset[int]:
    """Validate each index before deduplication. True, 1 and 1.0 compare equal."""
    try:
        items = tuple(request)
    except TypeError as exc:
        raise ValueError(f"{option} must be an iterable of argument indices") from exc
    chosen = set()
    for i in items:
        if isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= int(i) < count:
            raise ValueError(
                f"{option} expects zero-based integer argument indices below {count}, got {i!r}"
            )
        chosen.add(int(i))
    return frozenset(chosen)


def _check_active(chosen, sources, names=None):
    if not chosen:
        return
    active = {p.index for deps in sources.values() for p in deps.paths}
    missing = chosen - active
    if missing:
        i = min(missing)
        if names is not None and i >= len(names):
            raise ValueError(f"argnums index {i} is outside the bound signature")
        label = f"wrt argument {i}" if names is None else f"argnums parameter {names[i]!r}"
        raise ValueError(f"{label} has no differentiable array leaves")


def _dependencies(inputs, sources):
    known = Dependencies()
    for leaf in array_leaves(inputs):
        if inexact(leaf) is not False:
            known = known.union(sources.get(id(leaf), _UNKNOWN))
    return known


def objective(layout, arrays, *, arguments, derived=(), optimize="forward", wrt=None):
    """Resolve origins before cache lookup. Pass (output, inputs) in dataflow order."""
    check_request(optimize, wrt)
    if optimize == "forward":
        return FORWARD
    # Keep every intermediate alive until all identity lookups are complete.
    # Only immutable paths and slots survive in the report.
    arguments, derived = tuple(arguments), tuple(derived)
    _, sources = _argument_paths(arguments)
    chosen = None if wrt is None else argument_indices(wrt, len(arguments), "wrt")
    _check_active(chosen, sources)
    for output, inputs in derived:
        deps = _dependencies(inputs, sources)
        for leaf in array_leaves(output):
            if inexact(leaf):
                previous = sources.get(id(leaf))
                sources[id(leaf)] = deps if previous is None else previous.union(deps)
    origins = tuple(
        Origin(slot, sources.get(id(a), _UNKNOWN))
        for slot, a in zip(input_slots(layout), arrays, strict=True)
        if differentiable(slot)
    )
    return Objective(optimize, origins, chosen)


def builder_inputs(arguments, names, argnums):
    """Snapshot paths and validate each selected parameter before running user code."""
    inputs, paths = _argument_paths(arguments)
    selected = None if argnums is None else frozenset(argnums)
    _check_active(selected, paths, names)
    return inputs, tuple(paths[id(x)] for x in inputs), selected


def builder_objective(layout, names, selected, paths, dependencies):
    """Translate native dataflow edges back to all aliased parameter paths."""
    origins = []
    for slot, sources in zip(input_slots(layout), dependencies, strict=True):
        if not differentiable(slot):
            continue
        deps = Dependencies(opaque=sources.opaque)
        for i in sources.indices:
            deps = deps.union(paths[i])
        origins.append(Origin(slot, deps))
    return Objective("joint", tuple(origins), selected, names)


def joint_cost(candidate: Assembled, backend: Any, selected: tuple[int, ...]) -> JointCost:
    """Charge one selected reverse pass and the retained forward program together."""
    graph = candidate.graph
    limits = graph.limits
    forward = candidate.program
    reverse = Reverse(candidate, backend, wrt=selected) if selected else None
    backward = reverse.work if reverse is not None else None
    combined = forward.work if backward is None else forward.work + backward
    if exceeds_work_limits(limits, combined):
        raise resource_limit_error(graph, work=combined)
    if reverse is not None and limits.max_column_loops is not None:
        count = column_loops(candidate.program) + column_loops(reverse.scalar_program)
        if count > limits.max_column_loops:
            raise resource_limit_error(graph, column_loops=count)
    seconds = None
    if limits.cost_model is not None:
        seconds = Fraction(target_time(limits.cost_model, forward.body, forward.work))
        if reverse is not None:
            seconds += Fraction(reverse.estimated_seconds(limits.cost_model))
    return JointCost(selected, forward.work, backward, seconds)


def joint_score(cost: JointCost) -> int | Fraction:
    return cost.seconds if cost.seconds is not None else exact_number(cost.total.flops)


def _joint_candidates(graph):
    # Price a shared policy for each route through a scalar identity. Keep
    # ordinary exhaustive selection for contraction orders and resource caps.
    limits = graph.limits
    if (
        len(graph.roots) == 1
        and limits.max_flops is None
        and limits.max_stored_entries is None
        and limits.max_column_loops is None
    ):
        proposals = scalar_proposals(graph)
        if proposals and all(graph.roots[0][0] in p for p in proposals):
            for options in proposals:
                region = replace(graph, candidates=graph.candidates | options)
                yield replace(assemble_feasible(region, extract(region)), graph=graph)
            return
    yield from feasible_candidates(graph)


def joint(graph, backend, selected):
    """Price feasible final programs plus the requested reverse work under one cost model."""
    best = refusal = None
    for candidate in _joint_candidates(graph):
        try:
            cost = joint_cost(candidate, backend, selected)
        except SearchBudgetExceeded:
            raise
        except (Unsupported, PlanningError) as error:
            if refusal is None:
                refusal = error
            continue
        score = joint_score(cost)
        if best is None or score < best[0]:
            best = (score, candidate, cost)
    if best is None:
        raise PlanningError(
            "plan",
            "joint optimization",
            (f"No feasible joint plan for slots {list(selected)}. {refusal}",),
            ("check derivative support and the combined forward and reverse limits",),
        ) from refusal
    return best[1:]
