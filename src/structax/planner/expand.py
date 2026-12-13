"""Expand admissible answer, form and original-system check goals."""

from collections.abc import Callable
from dataclasses import dataclass, field, replace

from ..egraph.operator_egraph import OperatorEGraph
from ..ir import Value
from ..kernels import Poly
from ..operators import Operator
from .goals import Answer, Candidate, Form, Goal, Operand, Refusal


@dataclass(slots=True)
class Expansion:
    """All mutable search results and budgets owned by one expansion branch."""

    egraph: OperatorEGraph
    rewrite_budget: int
    varied: set[Value]
    placeholders: dict[Form, Operator] = field(default_factory=dict)
    saved_forms: dict[
        tuple[bool, tuple[int, ...]],
        dict[
            tuple[Operand, Value | None],
            tuple[Operator | tuple[Operator, ...], Value | None, Callable],
        ],
    ] = field(default_factory=dict)
    saved_inputs: set[Value] = field(default_factory=set)
    slices: dict[Operand, Operator] = field(default_factory=dict)
    mapped_values: dict[tuple[Operand, Value], Value] = field(default_factory=dict)
    schemas: dict[Answer, tuple[tuple[tuple[int | Poly, ...], object], ...]] = field(
        default_factory=dict
    )
    readout_limits: dict[Operand, int] = field(default_factory=dict)
    candidates: dict[Goal, tuple[Candidate, ...]] = field(default_factory=dict)
    refusals: dict[Goal, tuple[Refusal, ...]] = field(default_factory=dict)
    active: dict[Goal, list[Refusal]] = field(default_factory=dict)
    skipped_column_loops: bool = False
    deferred_forms: bool = False
    complete: bool = True

    def fork(self):
        """Share immutable candidates and completed refusals, isolating all writes."""
        return replace(
            self,
            egraph=self.egraph.fork(),
            varied=self.varied.copy(),
            placeholders=self.placeholders.copy(),
            saved_forms={key: forms.copy() for key, forms in self.saved_forms.items()},
            saved_inputs=self.saved_inputs.copy(),
            slices=self.slices.copy(),
            mapped_values=self.mapped_values.copy(),
            schemas=self.schemas.copy(),
            readout_limits=self.readout_limits.copy(),
            candidates=self.candidates.copy(),
            refusals=self.refusals.copy(),
            active={goal: errors.copy() for goal, errors in self.active.items()},
        )

    def publish(self, graph):
        """Bind the selected expansion to the roots before projecting fused calls."""
        return replace(
            graph,
            candidates=self.candidates,
            refusals=self.refusals,
            complete=self.complete and self.egraph.complete,
            placeholders=self.placeholders,
            saved_inputs=frozenset(self.saved_inputs),
            operator_egraph=self.egraph,
        )


def expand(engine, roots, held, *, verify_residuals):
    for source, form in held:
        engine.retain_form(source, form)
    engine.state.complete = engine.state.egraph.complete
    for goal, _ in roots:
        engine.expand(goal)
    return engine.residuals(roots) if verify_residuals else {}
