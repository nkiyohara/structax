"""Independent traces and repeated application prices for preconditioner trials."""

from dataclasses import dataclass
from inspect import signature

from .. import kernels
from ..errors import Unsupported
from ..ir.trace import target_time, variation
from ..operators import Operator
from ..properties import Property


@dataclass(frozen=True)
class PreconditionerChoice:
    name: str | None
    skipped: tuple[str, ...] = ()
    requires: Property | None = None
    reference: str | None = None

    @property
    def factory(self):
        return f"{self.name}, {self.reference}" if self.reference else self.name


def proposals(engine, a, inputs):
    """Trace every eligible proposal in isolation, including each structural choice."""
    if a.shape[0] != a.shape[1]:
        return
    properties = engine.properties(a)
    for rule in engine.rules.of_kind("preconditioner"):
        if not rule.matches(a, budget=engine.limits.search_budget):
            continue
        required = (rule.when,) if isinstance(rule.when, Property) else rule.when
        if not properties.issuperset(required):
            continue
        for label, value in engine._choices(rule, a):
            options = {}
            if "source_properties" in signature(rule.body).parameters:
                options["source_properties"] = properties
            if label is not None:
                options["choice"] = value
            try:
                with engine.builder(inputs) as factory:
                    matrix = rule.invoke(a, **options)
            except Unsupported:
                continue
            if matrix is not None:
                if not isinstance(matrix, Operator) or matrix.shape != a.shape:
                    raise TypeError(f"{rule.name} must return an operator of shape {a.shape}")
                yield rule, matrix, factory


def repeated_cost(setup, program, rhs, iterations, model):
    """Price independent setup once and the RHS-dependent inverse per iteration."""
    moving, _ = variation(program.body, (rhs,))
    fixed = list(setup)
    step = []
    for instruction in program.body:
        (fixed if moving.isdisjoint(instruction.outputs) else step).append(instruction)

    def price(body):
        if not body:
            return 0
        work = sum((i.work for i in body), kernels.Work())
        if model is None:
            return kernels.Poly.constant(work.flops).value
        return target_time(model, body, work)

    return price(fixed) + max(iterations, 1) * price(step)
