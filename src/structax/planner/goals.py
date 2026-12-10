"""The graph of answer and form goals, and their bindings to symbolic operands."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal

from ..algebra import TensorNetwork
from ..fields import LiteralFields, dataclass_fields
from ..ir import Instruction, Region, Value
from ..ir.layout import Operand as Operand
from ..kernels import Poly, Work
from ..limits import Limits
from ..methods import Auto, Method
from ..operators import Operator
from ..properties import Property
from ..queries import Apply, QuadraticForm, Query, TensorEntries
from ..rules import Rule, Rules
from ..rules.core import RewriteStep as RewriteStep
from ..rules.forms import FactoredForm
from .preconditioners import PreconditionerChoice
from .structure import InputLayout, InputSlot, bind_inputs, separate_inputs

if TYPE_CHECKING:
    from ..egraph.operator_egraph import OperatorEGraph
    from .fusion import ColumnAgreement


class _CachedGoal:
    """Dataclass equality with cached keys for repeatedly visited graph goals."""

    @cached_property
    def _comparison_key(self):
        return tuple(getattr(self, f.name) for f in dataclass_fields(type(self)) if f.compare)

    @cached_property
    def _hash(self):
        return hash(self._comparison_key)

    def __hash__(self):
        return self._hash

    def __eq__(self, other):
        if self is other:
            return True
        if type(self) is not type(other):
            return NotImplemented
        return self._hash == other._hash and self._comparison_key == other._comparison_key


@dataclass(frozen=True, eq=False)
class Answer(LiteralFields):
    """The goal of answering one kind of query on an operator. `operator` is the
    operator's structure, and `arguments` the shapes of the query's own arrays.
    A root can carry its selected candidate for checks and derivatives without changing
    the identity of the goal. A shared batch and each of its root projections have
    distinct variants so ordinary subqueries can still use the unbatched goals."""

    query: type[Query]
    operator: Any
    method: "Operand | None"
    arguments: tuple[tuple[str, Any], ...]
    selected: "Candidate | None" = field(default=None, compare=False, repr=False)
    variant: int | None = None

    @cached_property
    def _hash(self):
        return self._comparison_hash

    __hash__ = _CachedGoal.__hash__
    __eq__ = _CachedGoal.__eq__


@dataclass(frozen=True, eq=False)
class Form(_CachedGoal):
    """The goal of giving operators in a shape: one operator, or several jointly."""

    operators: Any
    shape: FactoredForm


Goal = Answer | Form


@dataclass(frozen=True)
class CandidateCost:
    """Local numerical work and the tie breakers used when selecting a plan."""

    work: Work = field(default_factory=Work)
    size: int = 0
    seconds: Any = 0
    action_calls: int = 0


@dataclass(frozen=True)
class Candidate:
    """One way to meet a goal: a rule applied to an operator equal to the goal's.

    `rewrites` are the rewrite rules that led from the goal's operator to `operator`,
    and `forms` pairs each request with its producer, or None for interchangeable
    producers. `params` stand for the operator's arrays and the query's own. Each
    entry in `holes` gives the goal asked, its arguments, its answer placeholder,
    whether its columns coincide with the caller's, and how many times it is asked.
    `body` holds the instructions, and `result` is an Output or a form's operator. A candidate
    without a rule reads a requested form or projects an answer from a joint producer.
    `cost` counts its own instructions that compute its value, not its checks;
    what it asks is counted where it is answered.
    `held` names the values kept for the derivative, and `preconditioner`
    names the factory chosen for an iteration. `settings` holds the concrete method,
    if any, chosen for an `Auto` goal.
    """

    goal: Goal
    rule: Rule | None
    operator: Any
    rewrites: tuple[RewriteStep, ...]
    forms: tuple[tuple[Form, "Candidate | None"], ...]
    params: tuple[Value, ...] = field(compare=False)
    holes: tuple[
        tuple[Goal, tuple[Value, ...], Value | tuple[Value, ...], bool, Poly | int], ...
    ] = field(compare=False)
    body: tuple[Instruction, ...] = field(compare=False)
    result: Any = field(compare=False)
    verified: tuple = field(default=(), compare=False)
    relied_on: tuple = field(default=(), compare=False)

    cost: CandidateCost = field(default_factory=CandidateCost, compare=False)
    preconditioner: PreconditionerChoice | None = field(default=None, compare=False)
    held: Mapping[str, Value] = field(default_factory=dict, compare=False)

    intermediate_forms: tuple = field(default=(), compare=False)
    choice_label: tuple[str, "Operand"] | None = None
    settings: "Operand | None" = None
    choice_index: int = field(default=0, compare=False)
    norm_direction: Value | None = field(default=None, compare=False)

    column_agreement: "ColumnAgreement | None" = field(default=None, compare=False)

    @property
    def needs(self) -> tuple[Goal, ...]:
        """Every goal this candidate requires: its forms, then what it asks."""
        return tuple(goal for goal, _ in self.forms) + tuple(hole[0] for hole in self.holes)

    @property
    def forwarded_call(self):
        """A method delegated to one ordinary call on the same columns."""
        if self.rule is None or self.rule.method is not Method or len(self.holes) != 1:
            return None
        (hole,) = self.holes
        goal, _, output, aligned, times = hole
        if not aligned or times != 1 or goal.method is None:
            return None
        if self.goal.method is not None and goal.method != self.goal.method:
            return None
        if any(isinstance(v, Region) for ins in self.body for v in ins.inputs):
            return None
        outputs = output if isinstance(output, tuple) else (output,)
        value = self.result.value
        used = value if isinstance(value, tuple) else (value,)
        used += (self.result.status, *(v for _, v in self.result.diagnostics))
        if any(v in outputs for v in used) or any(
            v in outputs for ins in self.body for v in ins.inputs
        ):
            return hole
        return None


@dataclass(frozen=True)
class Refusal:
    """Why a rule that matched a goal's operator is not a candidate: the promises it
    lacked on the operands it matched, the size of a matrix it would have had to form,
    or a need that nothing meets, given as `need`. `option` names a missing input
    the caller can supply."""

    goal: Goal
    rule: Rule | None
    reason: str
    missing: tuple[tuple["Operand", tuple[Property, ...]], ...] = ()
    entries: int | None = None
    missing_kernel: str | None = None
    need: Goal | None = None
    choice_label: tuple[str, "Operand"] | None = None
    option: str | None = None


@dataclass(frozen=True)
class GoalGraph:
    """Every goal reached from the queries, with its candidates and refusals.
    `roots` gives each query's goal and the input values it is asked on.
    `inputs` are the program's input values, in slot order.
    It also keeps the question it answers: the structure, the rules, the limits and
    whether solves are checked, and the placeholder operator each interchangeable
    form was traced on."""

    inputs: tuple[Value, ...]
    roots: tuple[tuple[Goal, tuple[Value, ...]], ...]
    candidates: dict[Goal, tuple[Candidate, ...]]
    refusals: dict[Goal, tuple[Refusal, ...]]
    complete: bool
    structure: InputLayout
    rules: Rules
    limits: Limits
    verify_residuals: bool
    placeholders: dict[Form, Operator]
    default_dtype: Any
    saved_inputs: frozenset[Value] = frozenset()
    residuals: dict[tuple[int, bool | None | Literal["rhs"]], Answer] = field(default_factory=dict)
    operator_egraph: "OperatorEGraph | None" = field(default=None, repr=False, compare=False)


def operand(operator, backend):
    """Identify an operator relative to its input or intermediate SSA values."""
    return Operand(*separate_inputs(operator, backend=backend))


def require_query(tree):
    """Return a query, interpreting a bare tensor network as a contraction."""
    if isinstance(tree, TensorNetwork):
        return TensorEntries(operator=tree)
    if not isinstance(tree, Query):
        array = not isinstance(tree, Operator) and hasattr(tree, "shape") and hasattr(tree, "dtype")
        given = "an array" if array else type(tree).__name__
        raise TypeError(
            f"Expected a query, got {given}. Pass K @ b, stx.solve(K, b), or stx.logdet(K) "
            "to stx.compute or stx.plan."
        )
    return tree


def query_leaves(tree):
    """The queries of a container in traversal order."""
    if isinstance(tree, Mapping):
        for child in tree.values():
            yield from query_leaves(child)
    elif isinstance(tree, (tuple, list)):
        for child in tree:
            yield from query_leaves(child)
    else:
        yield require_query(tree)


def answer_call(query, backend):
    """A reusable answer goal and the actual SSA operands of this call."""
    query = require_query(query)
    subject = operand(query.operator, backend)
    inputs = list(subject.values)
    method = operand(query.method, backend) if query.method is not None else None
    if method is not None:
        inputs.extend(method.values)
    arguments = []
    for f in dataclass_fields(type(query)):
        if f.name in ("operator", "method"):
            continue
        value = getattr(query, f.name)
        if isinstance(value, Value):
            index = len(inputs)
            inputs.append(value)
            value = InputSlot(index, value.shape, value.dtype, value.repeats)
        elif (
            f.name == "vector"
            and isinstance(query, (Apply, QuadraticForm))
            and isinstance(value, Operator)
        ):
            layout, leaves = separate_inputs(value, backend=backend)
            slots = tuple(
                InputSlot(len(inputs) + i, v.shape, v.dtype, v.repeats)
                for i, v in enumerate(leaves)
            )
            value = InputLayout(bind_inputs(layout, slots), backend)
            inputs.extend(leaves)
        arguments.append((f.name, value))
    return Answer(type(query), subject, method, tuple(arguments)), tuple(inputs)


def make_query(goal, values, *, selected=True):
    """Instantiate an answer goal on its arguments, using its selected method if known."""
    operator = bind_inputs(goal.operator.structure, values)
    args = {}
    for name, value in goal.arguments:
        if isinstance(value, InputSlot):
            value = values[value.index]
        elif isinstance(value, InputLayout):
            value = bind_inputs(value, values)
        args[name] = value
    method = goal.method
    if selected and goal.selected is not None:
        settings = goal.selected.settings
        method = None
        if settings is not None:
            bound = dict(zip(goal.selected.params, values, strict=True))
            method = bind_inputs(settings.structure, tuple(bound[v] for v in settings.values))
    elif method is not None:
        start = len(goal.operator.values)
        method = bind_inputs(method.structure, values[start : start + len(method.values)])
    return goal.query(operator=operator, method=method, **args)


def uses_auto_method(goal):
    """Whether this goal asks the planner to choose a method."""
    if not isinstance(goal, Answer):
        return False
    return goal.method is not None and isinstance(goal.method.structure.tree, Auto)


def concrete_method(candidate):
    """The named algorithm of a reduction or the query projected from a joint producer."""
    if candidate.rule is None:
        if isinstance(candidate.goal, Form):
            return None
        setting = candidate.goal.method
        return type(setting.structure.tree) if setting is not None else None
    method = candidate.rule.method
    return method if method is not Method else None


def with_selected_methods(graph, choice):
    """Give checks and derivatives the chosen root methods, keeping the original goal keys."""
    roots = tuple(
        (replace(goal, selected=choice[goal]) if uses_auto_method(goal) else goal, args)
        for goal, args in graph.roots
    )
    return replace(graph, roots=roots)
