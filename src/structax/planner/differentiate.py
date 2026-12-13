"""Experimental joint pricing. The selected slots affect cost, never gradient semantics."""

from dataclasses import dataclass
from numbers import Integral

from ..backends import canonical_dtype
from ..errors import PlanningError, SearchBudgetExceeded, Unsupported
from ..fields import array_leaves, map_leaves
from ..ir.layout import InputSlot, input_slots
from .differential import differentiable
from .extract import _number, feasible_candidates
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

    def describe(self, wrt):
        terms = [str(path) for path in sorted(self.dependencies.paths)]
        if self.dependencies.opaque:
            terms.append("opaque (widened), missing input dependency" if wrt else "opaque")
        return ", ".join(terms) or "constant"


@dataclass(frozen=True)
class Objective:
    optimize: str
    origins: tuple[Origin, ...]
    wrt: frozenset[int] | None

    @property
    def selected(self):
        return tuple(o.slot.index for o in self.origins if o.selected(self.wrt))

    def explain(self):
        if self.optimize == "forward":
            return "optimize=forward"
        requested = "all" if self.wrt is None else sorted(self.wrt)
        slots = ", ".join(f"slot {o.slot.index} ← {o.describe(self.wrt)}" for o in self.origins)
        return f"optimize=joint, wrt={requested}, slots={list(self.selected)}\n{slots}"


def _inexact(leaf):
    """Return None for an opaque object, distinct from a known discrete input."""
    if not hasattr(leaf, "dtype") or not hasattr(leaf, "shape"):
        return None
    return getattr(canonical_dtype(leaf), "kind", None) in ("f", "c")


def _argument_paths(arguments):
    # Visit before deduplication. A shared leaf can occur at several paths
    # both within a single argument and across distinct arguments.
    sources = {}
    for i, arg in enumerate(arguments):

        def visit(path, leaf):
            if _inexact(leaf):
                sources.setdefault(id(leaf), set()).add(ArgumentPath(i, path))
            return leaf

        map_leaves(arg, visit)
    return {key: Dependencies(frozenset(paths)) for key, paths in sources.items()}


def _selection(wrt, count, sources):
    if wrt is None:
        return None
    active = {p.index for deps in sources.values() for p in deps.paths}
    try:
        requested = tuple(wrt)
    except TypeError as exc:
        raise ValueError("wrt must be an iterable of argument indices") from exc
    chosen = set()
    for i in requested:
        # True, 1.0 and 1 compare equal. Check each item before set insertion.
        if isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < count:
            raise ValueError(f"wrt must contain valid integer argument indices, got {i!r}")
        if i not in active:
            raise ValueError(f"wrt argument {i} has no differentiable array leaves")
        chosen.add(int(i))
    return frozenset(chosen)


def _dependencies(inputs, sources):
    known = Dependencies()
    for leaf in array_leaves(inputs):
        if _inexact(leaf) is not False:
            known = known.union(sources.get(id(leaf), _UNKNOWN))
    return known


def objective(layout, arrays, *, arguments, derived=(), optimize="forward", wrt=None):
    """Resolve origins before cache lookup. Pass (output, inputs) in dataflow order."""
    if optimize not in ("forward", "joint"):
        raise ValueError("optimize must be forward or joint")
    if optimize == "forward":
        if wrt is not None:
            raise ValueError("wrt requires joint optimization")
        return Objective(optimize, (), None)
    # Keep every intermediate alive until all identity lookups are complete.
    # Only immutable paths and slots survive in the report.
    arguments, derived = tuple(arguments), tuple(derived)
    sources = _argument_paths(arguments)
    chosen = _selection(wrt, len(arguments), sources)
    for output, inputs in derived:
        deps = _dependencies(inputs, sources)
        for leaf in array_leaves(output):
            if _inexact(leaf):
                previous = sources.get(id(leaf))
                sources[id(leaf)] = deps if previous is None else previous.union(deps)
    origins = tuple(
        Origin(slot, sources.get(id(a), _UNKNOWN))
        for slot, a in zip(input_slots(layout), arrays, strict=True)
        if differentiable(slot)
    )
    return Objective(optimize, origins, chosen)


def reverse_cost(candidate, backend, selected):
    """Price the selected reverse work for a fixed forward policy."""
    backward = Reverse(candidate, backend, wrt=selected).work if selected else None
    return (0 if backward is None else _number(backward.flops)), backward


def joint(graph, backend, selected):
    """Price feasible checked programs plus their requested reverse work in FLOPs."""
    best = None
    for candidate in feasible_candidates(graph):
        try:
            reverse, backward = reverse_cost(candidate, backend, selected)
        except SearchBudgetExceeded:
            raise
        except (Unsupported, PlanningError):
            continue
        score = _number(candidate.program.work.flops) + reverse
        if best is None or score < best[0]:
            best = (score, candidate, backward)
    if best is None:
        raise Unsupported("No feasible joint plan for the requested inputs")
    return best[1:]
