"""Expand admissible answer, form and original-system check goals."""

from collections.abc import Callable
from dataclasses import dataclass, field, replace

from ..egraph.operator_egraph import OperatorEGraph
from ..errors import SearchBudgetExceeded
from ..ir import Value
from ..kernels import Poly
from ..operators import Operator
from ..queries import query_name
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

    def allow_readout(self, subject, entries):
        self.readout_limits[subject] = entries

    def start_expansion(self):
        self.complete = self.egraph.complete

    def needs_retry(self, roots):
        deferred = self.skipped_column_loops or self.egraph.deferred_rewrites or self.deferred_forms
        return (
            deferred
            and self.complete
            and self.egraph.complete
            and any(not self.candidates.get(goal) for goal, _ in roots)
        )

    def defer_forms(self):
        self.deferred_forms = True

    def skip_column_loop(self):
        self.skipped_column_loops = True

    def charge_rewrite(self, rule):
        if not self.rewrite_budget:
            raise SearchBudgetExceeded(
                "plan",
                rule.name,
                ("directed rewrite budget exhausted",),
                ("increase Limits.search_budget",),
            )
        self.rewrite_budget -= 1

    def begin_goal(self, goal, limit):
        """Return known candidates, or reserve a new goal and return None."""
        if goal in self.active:
            return ()
        if not self.egraph.complete:
            self.complete = False
            return ()
        if goal in self.candidates:
            return self.candidates[goal]
        if len(self.candidates) + len(self.active) >= limit:
            self.complete = False
            return ()
        # Preserve discovery order even though children finish first.
        self.refusals[goal] = ()
        self.active[goal] = []
        return None

    def cancel_goal(self, goal):
        del self.refusals[goal]
        del self.active[goal]

    def publish_goal(self, goal, subject, found):
        reasons = self.active.pop(goal)
        if not found:
            # Include saturation refusals unless directed search already explained them.
            for rule, reason in self.egraph.declines(subject):
                if not any(r.rule is rule and r.reason == reason for r in reasons):
                    reasons.append(Refusal(goal, rule, reason))
        self.candidates[goal] = found
        self.refusals[goal] = tuple(reasons)

    def publish_joint(self, shared, joint):
        self.candidates[shared] = (joint,)

    def refuse(self, goal, rule, reason, **details):
        self.active[goal].append(Refusal(goal, rule, reason, **details))

    def refusal_count(self, goal):
        return len(self.active[goal])

    def label_choice(self, goal, start, label):
        reasons = self.active[goal]
        reasons[start:] = [replace(r, choice_label=label) for r in reasons[start:]]

    def refuse_rewrite(self, goal, rule, label, start):
        reasons = self.active[goal]
        if len(reasons) > start:
            reasons.append(replace(reasons[start], rule=rule, choice_label=label))
        else:
            target = goal.shape.description if isinstance(goal, Form) else query_name(goal.query)
            reason = f"no further rule supplies {target} on the rewritten expression"
            self.refuse(goal, rule, reason, choice_label=label)

    def set_placeholder(self, goal, template):
        self.placeholders[goal] = template

    def trace(self, match, builder, inputs, requests, choice):
        template = self.placeholders.get(match.goal) if isinstance(match.goal, Form) else None
        return match.trace(builder, inputs, requests, choice, template, self.schemas)

    def index_form(self, joint, ids, stored, status, form, orient):
        self.saved_forms.setdefault((joint, ids), {})[stored, status] = (form, status, orient)

    def save_inputs(self, values):
        self.saved_inputs.update(values)

    def bind_slice(self, subject, block, varied):
        self.varied.update(varied)
        self.slices[subject] = block

    def mapped_value(self, subject, value, count, repeats):
        key = subject, value
        if key not in self.mapped_values:
            self.mapped_values[key] = Value((count, *value.shape), value.dtype, repeats=repeats)
        return self.mapped_values[key]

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
