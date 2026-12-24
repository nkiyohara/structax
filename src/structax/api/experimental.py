"""Opt-in mathematical extensions and experimental planning objectives."""

from dataclasses import dataclass

from ..functions.extensions import (
    PROVIDER,
)
from ..functions.extensions import (
    exp_action as exp_action,
)
from ..functions.extensions import (
    spectral_projector as spectral_projector,
)
from ..limits import Limits, strict_bool
from ..methods import IterativeRefinement as IterativeRefinement
from ..planner.differentiate import Objective, objective
from ..planner.structure import separate_inputs
from ..queries import log_pdet as log_pdet
from ..rules import Rules
from .defaults import default_rules
from .entry import _static_plan
from .plans import Plan, _requested_plan


@dataclass(frozen=True)
class Trial:
    plan: Plan
    objective: Objective
    backward: object = None

    def explain(self):
        return _requested_plan(self.plan, self.objective).explain()


def plan(
    query,
    *,
    arguments,
    derived=(),
    optimize="forward",
    wrt=None,
    rules: Rules | None = None,
    limits: Limits | None = None,
    verify_residuals: bool = True,
):
    """Compare forward and joint FLOP estimates using explicit input dependencies.

    In this experimental entry point, ``wrt`` contains zero-based indices into
    ``arguments``. Each selected argument must contain a real or complex array.
    Omit ``wrt`` for all differentiable inputs, or pass ``()`` for no reverse
    work. A selection affects pricing only. Every supported gradient remains
    available on the returned plan.

    Supply ``derived`` as (output, inputs) pairs in dataflow order. Empty inputs
    declare a constant. An unknown dependency widens a nonempty selection to
    include its output. ``Trial.explain()`` shows paths before storage sharing
    and the effective input slots. This does not infer arbitrary Python dataflow.
    """
    rules = default_rules if rules is None else rules
    limits = Limits() if limits is None else limits
    layout, arrays = separate_inputs(query)
    target = objective(
        layout, arrays, arguments=arguments, derived=derived, optimize=optimize, wrt=wrt
    )
    chosen = _static_plan(layout, rules, limits, strict_bool(verify_residuals), target.mask)
    return Trial(chosen, target, chosen.joint_cost.reverse if chosen.joint_cost else None)


rules = Rules.compose(default_rules, PROVIDER)
