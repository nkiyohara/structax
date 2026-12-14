"""Opt-in mathematical extensions and experimental planning objectives."""

from dataclasses import dataclass
from functools import lru_cache

from ..backends import by_name
from ..functions.extensions import (
    PROVIDER,
)
from ..functions.extensions import (
    IterativeRefinement as IterativeRefinement,
)
from ..functions.extensions import (
    exp_action as exp_action,
)
from ..functions.extensions import (
    log_pdet as log_pdet,
)
from ..functions.extensions import (
    spectral_projector as spectral_projector,
)
from ..limits import Limits
from ..planner.differentiate import Objective, joint, objective
from ..planner.search import search
from ..planner.structure import separate_inputs
from ..rules.library import Library, select
from .defaults import default_library, default_rules
from .entry import plan as forward_plan
from .plans import Plan


@dataclass(frozen=True)
class Trial:
    plan: Plan
    objective: Objective
    backward: object = None

    def explain(self):
        return self.objective.explain() + "\n" + self.plan.explain()


@lru_cache(maxsize=32)
def _joint(layout, rules, limits, binding, dtype, selected):
    with binding.use():
        graph = search(layout, rules, limits, verify_residuals=True, default_dtype=dtype)
        chosen, backward = joint(graph, by_name(layout.backend), selected)
        return Plan(layout, chosen, rules, limits), backward


def plan(
    query,
    *,
    arguments,
    derived=(),
    optimize="forward",
    wrt=None,
    rules=None,
    library=None,
    limits=Limits(),
):
    """Compare forward and joint FLOP estimates with explicit dataflow for transformed leaves."""
    rules, _ = select(library, rules, None, default_rules)
    layout, arrays = separate_inputs(query)
    target = objective(
        layout, arrays, arguments=arguments, derived=derived, optimize=optimize, wrt=wrt
    )
    if optimize == "forward":
        return Trial(forward_plan(query, rules=rules, limits=limits), target)
    if limits.cost_model is not None:
        raise ValueError("The joint prototype only prices FLOPs")
    backend = by_name(layout.backend)
    chosen, work = _joint(
        layout, rules, limits, rules.bind(backend), backend.default_dtype, target.selected
    )
    return Trial(chosen, target, work)


library = Library.compose(default_library, PROVIDER)
