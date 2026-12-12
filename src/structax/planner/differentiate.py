"""Experimental joint pricing. The selected slots affect cost, never gradient semantics."""

from dataclasses import dataclass

from ..errors import PlanningError, SearchBudgetExceeded, Unsupported
from ..fields import array_leaves
from ..ir.layout import InputSlot, input_slots
from .differential import differentiable
from .extract import _number, feasible_candidates
from .pullback import Reverse


@dataclass(frozen=True)
class Origin:
    """Independent of storage identity. None is opaque and the empty set is constant."""

    slot: InputSlot
    arguments: frozenset[int] | None


@dataclass(frozen=True)
class Objective:
    optimize: str
    origins: tuple[Origin, ...]
    wrt: frozenset[int]

    @property
    def selected(self):
        return tuple(
            o.slot.index for o in self.origins if o.arguments is None or o.arguments & self.wrt
        )

    def explain(self):
        slots = ", ".join(
            f"slot {o.slot.index} ← "
            + (
                "opaque (widened)"
                if o.arguments is None
                else str(sorted(o.arguments))
                if o.arguments
                else "constant"
            )
            for o in self.origins
        )
        return (
            f"optimize={self.optimize}, wrt={sorted(self.wrt)}, "
            f"slots={list(self.selected)}\n{slots}"
        )


def objective(layout, arrays, *, arguments, derived=(), optimize="forward", wrt=None):
    """Resolve origins before cache lookup. Pass (output, inputs) in dataflow order."""
    if optimize not in ("forward", "joint"):
        raise ValueError("optimize must be forward or joint")
    if wrt is not None and optimize != "joint":
        raise ValueError("wrt requires joint optimization")
    sources = {}
    for i, arg in enumerate(arguments):
        for leaf in array_leaves(arg):
            sources.setdefault(id(leaf), set()).add(i)
    for output, inputs in derived:
        deps = [sources.get(id(x)) for x in array_leaves(inputs)]
        known = None if any(d is None for d in deps) else set().union(*deps)
        for leaf in array_leaves(output):
            previous = sources.get(id(leaf), set())
            sources[id(leaf)] = None if previous is None or known is None else previous | known
    origins = []
    for slot, a in zip(input_slots(layout), arrays, strict=True):
        if differentiable(slot):
            origin = sources.get(id(a))
            origins.append(Origin(slot, None if origin is None else frozenset(origin)))
    chosen = frozenset(range(len(arguments)) if wrt is None else wrt)
    if not chosen <= set(range(len(arguments))):
        raise ValueError("wrt indices must identify arguments")
    return Objective(optimize, tuple(origins), chosen)


def joint(graph, backend, selected):
    """Price feasible checked programs plus their requested reverse work in FLOPs."""
    best = None
    for candidate in feasible_candidates(graph):
        try:
            reverse = Reverse(candidate, backend, wrt=selected)
            backward = reverse.work if selected else None
        except SearchBudgetExceeded:
            raise
        except (Unsupported, PlanningError):
            continue
        score = _number(candidate.program.work.flops) + (
            0 if backward is None else _number(backward.flops)
        )
        if best is None or score < best[0]:
            best = (score, candidate, backward)
    if best is None:
        raise Unsupported("No feasible joint plan for the requested inputs")
    return best[1:]
