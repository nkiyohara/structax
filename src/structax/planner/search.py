"""Expand answer and form goals over the rules that can supply them.

Each candidate holds the live instructions of one rule and its required subgoals.
Rewrites are directed and apply at the root or beneath its inverse. Stronger forms
may meet a requested form, letting a solve and an eigenvalue query share a spectrum.
A goal on the current path cannot meet itself. The graph records refusals and whether
expansion finished within the budget.
"""

from collections import deque
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, fields, replace
from functools import lru_cache
from inspect import Parameter, signature
from itertools import chain, product
from math import prod
from typing import Literal, get_args, get_origin

from .. import kernels, operators
from ..algebra import TensorNetwork
from ..backends import by_name
from ..backends.table import CapabilityRefusal, describe_target
from ..calculus.literal_sums import without_zero_terms
from ..calculus.preconditioners import nystrom, pivoted_cholesky
from ..calculus.residual import original_action
from ..egraph.operator_egraph import OperatorEGraph
from ..errors import Declined, MissingQueryKey, PlanningError, SearchBudgetExceeded, Unsupported
from ..fields import array_leaves, map_nodes
from ..ir import Builder, Instruction, Output, Region, Value, ask, guard
from ..ir.layout import bind_tree_occurrences
from ..ir.program import deepest_repeats, instructions
from ..ir.trace import current, estimated_seconds, fragment, live, operand_bytes, variation
from ..kernels import Poly, Work
from ..limits import Limits
from ..methods import (
    Auto,
    Method,
    Nystrom,
    PivotedCholesky,
)
from ..operators import Operator, inv
from ..operators.capabilities import supports, wider_storage_dtype
from ..properties import implied, positive_definite, positive_semidefinite
from ..queries import (
    Apply,
    DenseEntries,
    LeastSquares,
    LogDet,
    Norm,
    QuadraticForm,
    Query,
    ScalarExpression,
    TensorEntries,
    action_shape,
    action_signature,
    promoted_working_dtype,
    query_name,
    scalar_terms,
    working_precision,
)
from ..rules import Rules, forms
from ..rules.forms import FormRequest, in_entry_template, working_dense
from .expand import Expansion, expand
from .extract import assemble_feasible, choice_score, extract
from .formation import forms_coefficient
from .fuse import fuse
from .fusion import ColumnAgreement
from .goals import (
    Answer,
    Candidate,
    CandidateCost,
    Form,
    GoalGraph,
    Operand,
    Refusal,
    RewriteStep,
    answer_call,
    make_query,
    operand,
    query_leaves,
    uses_auto_method,
)
from .internal_queries import ResidualAction, RightHandSideEntries
from .matching import AnswerBoundary, RuleMatch, rule_signature
from .preconditioners import PreconditionerChoice
from .saturate import saturate
from .scalar import scalar_arithmetic
from .share import SharedInputs, discover
from .structure import InputLayout, InputSlot, bind_inputs, input_slots, separate_inputs
from .trials import automatic_preconditioner


def _wider_storage(a, query):
    if isinstance(query, (Apply, LeastSquares)) and supports(a, wider_storage_dtype):
        return wider_storage_dtype(a, working_precision(a, query.vector))
    return None


def split_guards(query):
    """Keep status checks at the answer boundary so primal and AD share operand identities."""
    rhs = getattr(query, "vector", None)
    parts = (query.operator, rhs) if isinstance(rhs, Operator) else query.operator
    codes = {}
    erased = False
    for op in operators.operators_in(parts):
        if op.guarded_source is not None:
            codes[op.status] = None
        if op.erased_source is not None:
            erased = True
    statuses = tuple(codes)
    if not statuses and not erased:
        return query, ()

    def unwrap(node):
        # Assembly checks the original indices. Keep them out of both the
        # arithmetic and the forms shared with its derivative.
        while isinstance(node, Operator):
            if node.guarded_source is not None:
                node = node.operator
            elif erased and node.weighted_terms is not None and not node.properties:
                reduced = without_zero_terms(node)
                if reduced is None:
                    break
                node = reduced
            else:
                break
        return node

    updates = {"operator": map_nodes(query.operator, unwrap)}
    if isinstance(rhs, Operator):
        updates["vector"] = map_nodes(rhs, unwrap)
    return replace(query, **updates), statuses


def search(
    structure: InputLayout,
    rules: Rules,
    limits: Limits,
    *,
    varied=None,
    default_dtype=None,
    held_forms=False,
    alternatives: Literal["defer", "expand", "preserve"] = "defer",
    verify_residuals: bool,
) -> GoalGraph:
    """Expand candidate rules on structure. In a derivative, `varied` gives the input
    slots being differentiated, and each asked query keeps its independent inputs.
    An incomplete graph exhausted its expansion budget. The default defers
    alternatives until a goal is missing. An ordinary retry expands them.
    Joint and verification requests also preserve locally dominated choices."""
    inputs = tuple(
        Value(
            tuple(Poly.symbol(f"${s.index}.{axis}", int(n)) for axis, n in enumerate(s.shape)),
            promoted_working_dtype(s.dtype, limits.working_dtype)
            if getattr(s.dtype, "kind", None) in ("f", "c")
            else s.dtype,
        )
        for s in input_slots(structure)
    )
    if default_dtype is None:
        default_dtype = by_name(structure.backend).default_dtype
    if limits.working_dtype is not None:
        default_dtype = promoted_working_dtype(default_dtype, limits.working_dtype)
        dtypes = (default_dtype, *(v.dtype for v in inputs))
        refusal = by_name(structure.backend).precision_requirement(dtypes)
        if refusal:
            reason, remedy = refusal
            raise PlanningError("plan", "working_dtype", (reason,), (remedy,))
    # An explicitly requested tensor supplies space for its own entries, including
    # a contraction requested as a root of a separately planned derivative.
    bound = bind_inputs(structure, inputs)
    questions, held = bound if held_forms else (bound, ())
    queries = tuple(query_leaves(questions))
    terms = queries
    if any(isinstance(q, ScalarExpression) for q in queries):
        terms = tuple(t for q in queries for t in scalar_terms(q))
    for query in terms:
        method = getattr(query, "method", None)
        if method is not None and method.required_dtypes:
            refusal = by_name(structure.backend).precision_requirement(method.required_dtypes)
            if refusal:
                reason, remedy = refusal
                raise PlanningError("plan", type(method).__name__, (reason,), (remedy,))
    dimension = max((max(map(int, q.operator.shape)) for q in terms), default=0)
    engine = _Search(
        rules,
        limits,
        inputs,
        structure.backend,
        {inputs[i] for i in varied or ()},
        default_dtype,
        verify_residuals=verify_residuals,
        dense_entry_limit=limits.dense_entry_limit(inputs, dimension=dimension),
    )
    engine.defer_rewrites = alternatives == "defer"
    engine.prune_column_loops = engine.defer_rewrites and limits.max_column_loops == 0
    engine.preserve_alternatives = alternatives == "preserve"
    roots = tuple(answer_call(q, structure.backend) for q in queries)
    engine.shared = discover(
        roots if terms is queries else (answer_call(q, structure.backend) for q in terms)
    )
    with engine.builder(engine.inputs):
        saturate(engine, terms, split_guards)
        residuals = expand(engine, roots, held, verify_residuals=verify_residuals)
    if (
        (
            engine.state.skipped_column_loops
            or engine.state.egraph.deferred_rewrites
            or engine.state.deferred_forms
        )
        and engine.state.complete
        and engine.state.egraph.complete
        and any(not engine.state.candidates.get(goal) for goal, _ in roots)
    ):
        # A parent can require a particular named child strategy. Allow all
        # lifts when ordinary subgoals could not supply a root. Column-loop
        # alternatives also preserve the eventual resource-limit diagnostic.
        return search(
            structure,
            rules,
            limits,
            verify_residuals=verify_residuals,
            varied=varied,
            default_dtype=default_dtype,
            held_forms=held_forms,
            alternatives="expand",
        )
    graph = GoalGraph(
        inputs,
        roots,
        engine.state.candidates,
        engine.state.refusals,
        engine.state.complete and engine.state.egraph.complete,
        structure,
        rules,
        limits,
        verify_residuals,
        engine.state.placeholders,
        default_dtype,
        frozenset(engine.state.saved_inputs),
        residuals,
        engine.state.egraph,
    )
    if varied is None and graph.complete and len(roots) > 1:
        graph = fuse(engine, graph, premises)
    if verify_residuals and graph.complete:
        with engine.builder(engine.inputs):
            graph = engine.coefficient_norms(graph)
    return graph


@lru_cache(maxsize=256)
def _forms_use_independence(rule):
    try:
        parameter = signature(rule.forms).parameters.get("independent")
    except (TypeError, ValueError):
        return False
    return parameter is not None and parameter.kind == Parameter.KEYWORD_ONLY


@lru_cache(maxsize=256)
def _choices_use_query(rule):
    parameter = signature(rule.choices).parameters.get("query")
    return parameter is not None and parameter.kind == Parameter.KEYWORD_ONLY


def premises(rule, operator):
    """The properties this rule requires on each of its operands."""
    if not rule.when:
        return ()
    groups = rule.when if isinstance(operator, tuple) else (rule.when,)
    operators = operator if isinstance(operator, tuple) else (operator,)
    return tuple(
        (a, p)
        for a, ps in zip(operators, groups, strict=True)
        for p in (ps if isinstance(ps, tuple) else (ps,))
    )


def _gives(rule):
    return rule.gives if isinstance(rule.gives, tuple) else (rule.gives,)


def _numeric_holes(body, values, holes):
    """Exclude diagnostic-only calls from the numerical work used to rank a candidate."""
    inputs = {}
    for instruction in body:
        if any(isinstance(v, Region) for v in instruction.inputs):
            return holes
        guarded = instruction.guarded_value
        args = (guarded,) if guarded is not None else instruction.inputs
        inputs.update(dict.fromkeys(instruction.outputs, args))
    for _, args, outputs, _, _ in holes:
        outputs = outputs if isinstance(outputs, tuple) else (outputs,)
        inputs.update(dict.fromkeys(outputs, args))

    needed = set()
    pending = list(values)
    while pending:
        value = pending.pop()
        if value not in needed:
            needed.add(value)
            pending.extend(inputs.get(value, ()))
    scored = []
    for goal, args, outputs, columns, times in holes:
        parts = outputs if isinstance(outputs, tuple) else (outputs,)
        scored.append((goal, args, outputs, columns, 0 if needed.isdisjoint(parts) else times))
    return tuple(scored)


def _kernel_requirement(body, binding):
    """Refuse a candidate whose instructions the requested target cannot execute.

    The whole request propagates through kernel dependencies: an ordered mode
    combination, the device, TF32 and the operand dtypes. Unverified is refused.
    """
    backend = binding.backend
    for instruction in instructions(body):
        dtypes = tuple(v.dtype for v in instruction.inputs if isinstance(v, Value))
        reason = backend.kernel_requirement(instruction.op, dtypes)
        if reason:
            return reason
        if binding.mode != "eager" or binding.device is not None or binding.tf32:
            support = binding.supports(instruction.op, dtypes=dtypes)
            if support is not True:
                why = binding.table.refusal(
                    instruction.op,
                    mode=binding.mode,
                    device=binding.device,
                    dtypes=dtypes,
                    tf32=binding.tf32,
                )
                target = describe_target(binding.mode, binding.device, binding.tf32)
                return str(CapabilityRefusal(instruction.op, support, target, why))
    return None


_STABILITY_OPTION = "limits=stx.Limits(stability='any') admits κ² routes"


def _stability_refusal(rule, limits):
    """Exclude a route whose error grows with κ² when the request forbids it."""
    if rule is not None and not limits.admits(rule):
        return (
            f"{rule.name} squares the condition number (κ²), which "
            "Limits(stability='unsquared') excludes"
        )
    return None


def _joint_answers(builder, rule, queries, answers):
    """Record each answer with the diagnostics measured before its yield."""
    records = []
    answers = iter(answers)
    for query, value in zip(queries, answers):
        expected = builder.descriptions(query)
        parts = value if isinstance(value, tuple) else (value,)
        if (
            not all(isinstance(v, Value) for v in parts)
            or tuple((v.shape, v.dtype) for v in parts) != expected
        ):
            raise ValueError(f"{rule.name} returned an answer outside the query's schema")
        records.append(builder.result(value, tuple(builder.diagnostics.items())))
        builder.diagnostics.clear()
    end = object()
    if len(records) != len(queries) or next(answers, end) is not end:
        raise ValueError(
            f"{rule.name} must return one answer for each of its {len(queries)} queries"
        )
    if builder.held:
        raise ValueError(f"{rule.name}: a fusion must preserve independent derivatives")
    return records


@dataclass(frozen=True, slots=True)
class _FormationBudget:
    dense_entry_limit: int

    def allowing(self, entries: int):
        return self if entries <= self.dense_entry_limit else _FormationBudget(entries)


@dataclass(frozen=True, slots=True)
class _AnswerRoute:
    """Inputs and instructions needed to answer one representation of a goal."""

    goal: Answer
    params: tuple[Value, ...]
    query: Query
    statuses: tuple[Value, ...]
    settings: Operand | None
    prefix: tuple[Instruction, ...] = ()
    holes: tuple = ()
    flat_shape: tuple | None = None
    factory: PreconditionerChoice | None = None


def _shared_template(candidates, backend):
    """Share consumers only if every producer can supply the same formal slots."""
    # Start with the least sharing. A producer may alias slots, but cannot
    # split a repeated slot that consumers already know to be identical.
    template = max((c.result for c in candidates), key=lambda tree: len(array_leaves(tree)))
    for candidate in candidates:
        try:
            bindings = bind_tree_occurrences(template, candidate.result)
        except ValueError:
            return None
        if any(x.repeats != y.repeats for x, y in bindings.items()):
            return None
    structure, values = separate_inputs(template, backend=backend)
    return bind_inputs(structure, tuple(Value(v.shape, v.dtype, repeats=v.repeats) for v in values))


class _Search:
    def __init__(
        self,
        rules,
        limits,
        inputs,
        backend,
        varied,
        default_dtype,
        *,
        dense_entry_limit: int,
        verify_residuals: bool,
    ):
        self.backend = backend
        self.rules = rules
        self.limits = limits
        self.verify_residuals = verify_residuals
        self.shared: SharedInputs
        self.state = Expansion(
            OperatorEGraph(rules, backend=backend), limits.search_budget, set(varied)
        )
        self.default_budget = self.budget = _FormationBudget(dense_entry_limit)
        self.prune_column_loops = False
        self.defer_rewrites = True
        self.preserve_alternatives = False
        self.binding = rules.bind(by_name(backend))
        self.available = self.binding.table.keys()
        self.default_dtype = default_dtype
        self.inputs = tuple(inputs)

    @property
    def dense_entry_limit(self):
        return self.budget.dense_entry_limit

    def _with_budget(self, budget: _FormationBudget):
        """Share the expansion, including rewrite charges, across formation scopes."""
        if budget is self.budget:
            return self
        scoped = copy(self)
        scoped.budget = budget
        return scoped

    def properties(self, operator):
        # Builders can span several fusion proposals. Resolve the accepted
        # branch on each lookup instead of retaining a stale bound method.
        return self.state.egraph.properties(operator)

    def builder(self, inputs=(), *, properties=None):
        return Builder(
            inputs,
            properties=self.properties if properties is None else properties,
            binding=self.binding,
            default_dtype=self.default_dtype,
            verify_residuals=self.verify_residuals,
            limits=self.limits,
            dense_entry_limit=self.dense_entry_limit,
            preserve_alternatives=self.preserve_alternatives,
        )

    def _fusion_options(self, rule, queries, identify):
        # A grouping callback can query properties of a freshly built operand.
        # Such queries must not enqueue work in the search being inspected.
        index = self.state.egraph.lookup_index()
        enumeration = self.builder(self.inputs, properties=index.properties)
        message = f"{rule.name}: groups must read structure only"
        end = object()
        try:
            with enumeration:
                groups = iter(rule.groups(queries, identify))
            while True:
                with enumeration:
                    proposal = next(groups, end)
                    if proposal is not end:
                        operator, group = proposal
                        group = tuple(group)
                if enumeration.body or enumeration.holes:
                    raise ValueError(message)
                if proposal is end:
                    return
                yield operator, group
        except Unsupported as exc:
            raise ValueError(message) from exc

    def _branch(self):
        trial = copy(self)
        trial.state = self.state.fork()
        return trial

    def _fusion_trial(self, calls, rule, shared, *, requirements=()):
        # Configuration and input slots are shared. Only an accepted expansion
        # can publish new classes, refusals or budget charges.
        if not self.state.egraph.complete or _stability_refusal(rule, self.limits):
            return None
        trial = self._branch()
        try:
            with trial.builder(trial.inputs):
                if any(p not in trial.properties(a) for a, p in requirements):
                    return None
                result = trial._fusion_group(calls, rule, shared)
        except SearchBudgetExceeded:
            raise
        except (Unsupported, PlanningError):
            result = None
        if not trial.state.complete or not trial.state.egraph.complete:
            raise SearchBudgetExceeded(
                "plan",
                rule.name,
                ("fusion goal budget exhausted",),
                ("increase Limits.search_budget",),
            )
        if result is not None:
            self.state = trial.state
        return result

    def _fusion_group(self, calls, rule, shared):
        group = tuple(call.query for call in calls)
        subject = shared.operator
        params = tuple(dict.fromkeys(v for call in calls for v in call.args))
        operator = subject.read()
        builder = self.builder(params)
        factory = None

        def precondition(method):
            nonlocal factory
            prepared, factory = self._preconditioner(operator, method, builder)
            return prepared

        if not set(subject.values).issubset(params):
            raise ValueError(f"{rule.name}: the group's operator must use only its inputs")
        with builder:
            kwargs = (
                {"precondition": precondition} if "precondition" in rule_signature(rule)[0] else {}
            )
            records = _joint_answers(builder, rule, group, rule.invoke(operator, group, **kwargs))
            values = tuple(
                v for r in records for v in (r.value if isinstance(r.value, tuple) else (r.value,))
            )
            diagnostics = tuple(v for r in records for _, v in r.diagnostics)
            # A bundle has no shared success condition. Each projected answer
            # retains its component guards, including statuses of different widths.
            output = Output(
                tuple(dict.fromkeys((*values, *diagnostics))), builder.result(()).status
            )
        holes = []
        for smaller, value, aligned, times in builder.holes:
            need, args = answer_call(smaller, self.backend)
            if not self.expand(need):
                raise Unsupported(f"{rule.name} has no plan for {need.query.__name__}")
            holes.append((need, args, value, aligned, times))
        arguments = tuple(v for _, args, *_ in holes for v in args)
        body, work, size, seconds = fragment(
            builder.body,
            values,
            arguments,
            (*diagnostics, output.status),
            self.default_dtype,
            self.limits.cost_model,
        )
        if forms_coefficient(
            operator,
            body,
            holes,
            self.dense_entry_limit,
            rhs=tuple(getattr(q, "vector", None) for q in group),
        ):
            raise Unsupported(f"{rule.name} exceeds Limits.max_dense_entries")
        if any(ins.op not in self.available for ins in instructions(body)):
            raise Unsupported(f"{rule.name} has an unavailable kernel")
        if reason := _kernel_requirement(body, self.binding):
            raise Unsupported(reason)
        verified = self._verified((), builder.certificates, body)
        relied_on = self._assumptions((), premises(rule, operator))
        joint = Candidate(
            shared,
            rule,
            subject,
            (),
            (),
            params,
            tuple(holes),
            body,
            output,
            verified=verified,
            relied_on=tuple(p for p in relied_on if p not in verified),
            cost=CandidateCost(work, size, seconds),
            preconditioner=factory,
        )
        producers = (site.producers(rule) for site in calls)
        agreement = ColumnAgreement.for_group(
            joint, producers, self.state.candidates, self.limits.search_budget
        )
        if agreement is not None:
            joint = replace(joint, column_agreement=agreement)
        # Reading one result is a dependency edge. The producer owns all its work.
        call = shared, params, output.value, True, 1
        projections = []
        for site, result in zip(calls, records, strict=True):
            goal = site.goal
            projections.append(
                Candidate(
                    goal,
                    None,
                    goal.operator,
                    (),
                    (),
                    params,
                    (call,),
                    (),
                    result,
                )
            )
        return joint, projections

    def expand(self, goal):
        if goal in self.state.active:
            return ()
        if not self.state.egraph.complete:
            self.state.complete = False
            return ()
        if goal in self.state.candidates:
            return self.state.candidates[goal]
        if len(self.state.candidates) + len(self.state.active) >= self.limits.search_budget:
            self.state.complete = False
            return ()
        # Diagnostics visit goals in discovery order, even when a child
        # finishes before its parent. Publish the reasons when expansion ends.
        self.state.refusals[goal] = ()
        self.state.active[goal] = []
        # A child starts from the default, never its parent's readout allowance.
        subject = goal.operators if isinstance(goal, Form) else goal.operator
        budget = self.default_budget.allowing(self.state.readout_limits.get(subject, 0))
        scoped = self._with_budget(budget)
        try:
            found = tuple(scoped._form(goal) if isinstance(goal, Form) else scoped._answer(goal))
        except Exception:
            del self.state.refusals[goal]
            raise
        finally:
            reasons = self.state.active.pop(goal)
        if (
            isinstance(goal, Form)
            and goal.shape in (forms.sqrt_factor, forms.eigen)
            and goal not in self.state.placeholders
            and len(found) > 1
            and any(c.rule is not None for c in found)
        ):
            # Producers with the same representation differ only in how they compute
            # its arrays. Bind consumers once, leaving every producer available to
            # global selection. In particular, equivalent eigen forms of inverse
            # blocks must not multiply the consumers into a Cartesian product.
            # Weaker forms retain the stronger form's identity and names.
            placeholder = _shared_template(found, self.backend)
            if placeholder is not None:
                self.state.placeholders[goal] = placeholder
        if not found:
            # A goal without reductions never visits directed rewrites. Include
            # saturation refusals unless directed search already explained them.
            for rule, reason in self.state.egraph.declines(subject):
                if not any(r.rule is rule and r.reason == reason for r in reasons):
                    reasons.append(Refusal(goal, rule, reason))
        self.state.candidates[goal] = found
        self.state.refusals[goal] = tuple(reasons)
        return found

    @contextmanager
    def _structural(self, description):
        message = f"{description} must read structure only. Compute values in the body."
        with self.builder() as trace:
            try:
                yield
            except Unsupported as exc:
                raise ValueError(message) from exc
        if trace.body or trace.holes:
            raise ValueError(message)

    def _charge_rewrite(self, rule):
        if not self.state.rewrite_budget:
            raise SearchBudgetExceeded(
                "plan",
                rule.name,
                ("directed rewrite budget exhausted",),
                ("increase Limits.search_budget",),
            )
        self.state.rewrite_budget -= 1

    def _choices(self, rule, subject, *, query=None):
        if rule.choices is None:
            return ((None, None),)
        choices = []
        with self._structural(f"{rule.name}: choices"):
            args = {"query": query} if _choices_use_query(rule) else {}
            for label, value in rule.choices(subject, **args):
                if rule.kind == "rewrite":
                    self._charge_rewrite(rule)
                if not (
                    isinstance(label, tuple)
                    and len(label) == 2
                    and isinstance(label[0], str)
                    and isinstance(label[1], Operator)
                ):
                    raise TypeError(f"{rule.name}: a choice label must be a (role, operator) pair")
                role, part = label
                choices.append(((role, operand(part, self.backend)), value))
        return choices

    def _equivalents(self, operator):
        """Representations of a single operand or of the operands of a joint form."""
        if isinstance(operator, tuple):
            alternatives = product(*(self._equivalents(op) for op in operator))
            for index, parts in enumerate(alternatives):
                if index >= self.limits.search_budget:
                    raise SearchBudgetExceeded(
                        "plan",
                        "joint form",
                        ("equivalent operand combinations exceed the budget",),
                        ("increase Limits.search_budget",),
                    )
                yield (
                    tuple(op for op, _ in parts),
                    tuple(step for _, path in parts for step in path),
                )
        else:
            for other, path in self.state.egraph.equivalents(
                operator, defer_rewrites=self.defer_rewrites
            ):
                if not any(_stability_refusal(step.rule, self.limits) for step in path):
                    yield other, path

    def _expressions(self, goal, operator, *, original=False):
        with self.builder() as initial:
            start = self._saved_form(operator, original=original)
        queue = deque([(start, (), tuple(initial.body), start is not operator)])
        seen = None

        def enqueue(expression, rewrites, prefix, saved):
            nonlocal seen
            if seen is None:
                seen = {operand(start, self.backend)}
            key = operand(expression, self.backend)
            if key not in seen:
                seen.add(key)
                queue.append((expression, rewrites, prefix, saved))

        if self.state.saved_forms:
            inverse = getattr(start, "inverse_source", None) is not None
            source = start.operand if inverse else start
            for form, status, orient in self._stored_forms(source):
                with self.builder() as stored:
                    form = orient(form)
                    other = self._guarded_form(form, status)
                    if inverse:
                        other = inv(other)
                enqueue(other, (), tuple(stored.body), True)
        while queue:
            current, rewrites, prefix, from_saved_form = queue.popleft()
            equivalents = sorted(self._equivalents(current), key=lambda pair: len(pair[1]))
            yield current, rewrites, prefix, from_saved_form
            for other, path in equivalents:
                if other is not current:
                    enqueue(other, rewrites + path, prefix, from_saved_form)
            targets = [(current, False)]
            if getattr(current, "inverse_source", None) is not None:
                targets.append((current.operand, True))
            for rule in self.rules.rewrites_for(*(type(subject) for subject, _ in targets)):
                for subject, put_back in targets:
                    if isinstance(subject, Operator) and self.state.egraph.handles(
                        subject, rule, defer_rewrites=self.defer_rewrites
                    ):
                        continue
                    if not self._matches(rule, subject) or not self._promises(goal, rule, subject):
                        continue
                    if reason := _stability_refusal(rule, self.limits):
                        self.state.active[goal].append(
                            Refusal(goal, rule, reason, option=_STABILITY_OPTION)
                        )
                        continue
                    self._charge_rewrite(rule)
                    for index, (label, value) in enumerate(self._choices(rule, subject)):
                        args = {"choice": value} if label is not None else {}
                        produced = False
                        with self.builder() as branch:
                            try:
                                for other in rule.invoke(subject, **args):
                                    produced = True
                                    self._charge_rewrite(rule)
                                    rewritten = inv(other) if put_back else other
                                    arrays = operand(rewritten, self.backend).values
                                    body, _ = live((*prefix, *branch.body), arrays)
                                    step = RewriteStep(
                                        rule,
                                        label,
                                        value,
                                        subject,
                                        other,
                                        index,
                                        certificates=tuple(branch.certificates),
                                    )
                                    enqueue(rewritten, (*rewrites, step), body, from_saved_form)
                            except Declined as exc:
                                self.state.active[goal].append(
                                    Refusal(goal, rule, exc.reason, choice_label=label)
                                )
                            else:
                                if label is not None and not produced:
                                    reason = "the choice supplied no rewritten expression"
                                    self.state.active[goal].append(
                                        Refusal(goal, rule, reason, choice_label=label)
                                    )

    def _after_rewrites(self, goal, rewrites, candidates):
        if not rewrites or rewrites[-1].label is None:
            yield from candidates
            return
        step = rewrites[-1]
        rule, label = step.rule, step.label
        refusals = self.state.active[goal]
        start = len(refusals)
        found = False
        for candidate in candidates:
            found = True
            yield candidate
        if not found:
            if len(refusals) > start:
                failure = refusals[start]
                refusals.append(replace(failure, rule=rule, choice_label=label))
            else:
                target = (
                    goal.shape.description if isinstance(goal, Form) else query_name(goal.query)
                )
                reason = f"no further rule supplies {target} on the rewritten expression"
                refusals.append(Refusal(goal, rule, reason, choice_label=label))

    def _stored_forms(self, source):
        """Read retained forms after the latest class merges, including joint forms."""
        joint = isinstance(source, tuple)
        parts = source if joint else (source,)
        for op in parts:
            self.state.egraph.equivalents(op, defer_rewrites=self.defer_rewrites)
        roots = tuple(map(self.state.egraph.add, parts))
        for (grouped, ids), options in self.state.saved_forms.items():
            if grouped == joint and tuple(map(self.state.egraph.find, ids)) == roots:
                yield from options.values()

    def retain_form(self, source, form, status=None):
        """Index the form and its structural orientations once, on their source classes."""
        stored = operand(form, self.backend)
        oriented = [lambda a: a]
        if isinstance(source, Operator) and isinstance(form, Operator):
            oriented += [lambda a: a.T, lambda a: a.H, lambda a: a.T.H]
        seen = set()
        for orient in oriented:
            with self.builder() as builder:
                view = orient(source)
            if builder.body or builder.holes:
                continue
            joint = isinstance(view, tuple)
            ids = tuple(map(self.state.egraph.add, view if joint else (view,)))
            if ids not in seen:
                seen.add(ids)
                self.state.saved_forms.setdefault((joint, ids), {})[stored, status] = (
                    form,
                    status,
                    orient,
                )
        self.state.saved_inputs.update(stored.values)
        if status is not None:
            self.state.saved_inputs.add(status)

    def _guarded_form(self, form, status):
        if status is None:
            return form
        structure, values = separate_inputs(form, backend=self.backend)
        return bind_inputs(structure, tuple(guard(v, status) for v in values))

    def _saved_form(self, operator, *, original=False):
        if getattr(operator, "guarded_source", None) is not None:
            self.state.saved_inputs.add(operator.status)
            inner = self._saved_form(operator.operator, original=original)
            return self._guarded_form(inner, operator.status)
        if getattr(operator, "retained_factor", None) is not None:
            # Primary forms need their guard bindings even without extra saved forms.
            self.state.saved_inputs.add(operator.status)
            if original:
                return self._guarded_form(
                    self._saved_form(operator.operator, original=True), operator.status
                )
            self.state.saved_inputs.update(operand(operator.factorization, self.backend).values)
            primary = self._guarded_form(operator.factorization, operator.status)
            for source, form in operator.cached_factorizations:
                # The status guard scopes each operand to its own snapshot.
                if operators.same(source, operator.operator):
                    representation = primary
                else:
                    representation = self._guarded_form(source, operator.status)
                self.retain_form(representation, form, operator.status)
            return primary
        if isinstance(operator, tuple):
            return tuple(self._saved_form(v, original=original) for v in operator)
        if (
            not isinstance(operator, Operator)
            or getattr(operator, "mapped_blocks", None) is not None
        ):
            return operator
        updates = {}
        for f in fields(operator):
            if not f.metadata.get("static"):
                part = getattr(operator, f.name)
                new = self._saved_form(part, original=original)
                if new is not part:
                    updates[f.name] = new
        if getattr(operator, "inverse_source", None) is not None and "operand" in updates:
            return inv(updates["operand"])
        return replace(operator, **updates) if updates else operator

    def _matches(self, rule, subject):
        _, kind = rule_signature(rule)
        if get_origin(kind) is tuple:
            types = get_args(kind)
            if len(types) == 2 and types[1] is Ellipsis and isinstance(subject, tuple):
                types = (types[0],) * len(subject)
            matches = (
                isinstance(subject, tuple)
                and len(types) == len(subject)
                and all(isinstance(a, t) for a, t in zip(subject, types))
            )
        else:
            matches = isinstance(subject, kind)
        return matches and rule.matches(subject, budget=self.limits.search_budget)

    def _promises(self, goal, rule, operator):
        groups = {}
        for a, p in premises(rule, operator):
            if p not in self.properties(a):
                groups.setdefault(a, set()).add(p)
        if not groups:
            return True
        missing = []
        for a, props in groups.items():
            inherited = {q for p in props for q in implied((p,)) if q != p}
            required = tuple(sorted(props - inherited, key=lambda p: p.name))
            missing.append((operand(a, self.backend), required))
        names = sorted({p.name for _, props in missing for p in props})
        reason = "requires " + ", ".join(names)
        self.state.active[goal].append(Refusal(goal, rule, reason, missing=tuple(missing)))
        return False

    def _form(self, goal):
        original = goal.operators.read()
        params = goal.operators.values
        form = goal.shape
        template = self._entry_template(goal, original)
        if template is not None:
            self.state.placeholders[goal] = template
        if self.rules.recognize(form, original) is not None and not any(
            other is not original and operand(other, self.backend) != goal.operators
            for other, _ in self._equivalents(original)
        ):
            yield Candidate(goal, None, goal.operators, (), (), params, (), (), original)
            return
        if form.element is not None:
            yield from self._mapped_form(goal, original)
            for other, path in self._equivalents(original):
                if (
                    getattr(other, "mapped_blocks", None) is not None
                    and operand(other, self.backend) != goal.operators
                ):
                    subject = operand(other, self.backend)
                    need = Form(subject, form)
                    for pair in self._form_options(need, self.expand(need)):
                        yield Candidate(
                            goal,
                            None,
                            subject,
                            path,
                            (pair,),
                            params,
                            (),
                            (),
                            self._form_template(pair),
                            relied_on=self._assumptions(path, ()),
                        )
            return
        for operator, rewrites, prefix, _ in self._expressions(goal, original):
            if self.rules.recognize(form, operator) is not None:
                with self.builder() as stored:
                    result = operator
                    if template is not None and not operators.same(original, operator):
                        result = in_entry_template(operator, template, "stored form")
                # A rewrite can produce the requested form while emitting kernels.
                body, work, size, seconds = fragment(
                    (*prefix, *stored.body),
                    operand(result, self.backend).values,
                    (),
                    (),
                    self.default_dtype,
                    self.limits.cost_model,
                )
                if reason := _kernel_requirement(body, self.binding):
                    self.state.active[goal].append(Refusal(goal, None, reason, option=reason))
                    continue
                verified = self._verified(rewrites, (), body)
                yield Candidate(
                    goal,
                    None,
                    operand(operator, self.backend),
                    rewrites,
                    (),
                    params,
                    (),
                    body,
                    result,
                    verified=verified,
                    relied_on=tuple(
                        p for p in self._assumptions(rewrites, ()) if p not in verified
                    ),
                    cost=CandidateCost(work, size, seconds),
                )
                continue
            matching = {}

            def available(preferred):
                if preferred is None or preferred not in self.rules:
                    return False
                if self.limits.max_flops is not None or self.limits.max_stored_entries is not None:
                    return False
                for shape in _gives(preferred):
                    if shape == form:
                        if candidates(preferred):
                            return True
                    elif any(c.rule is preferred for c in self.expand(Form(goal.operators, shape))):
                        return True
                return False

            def candidates(rule):
                if rule not in matching:
                    matching[rule] = ()
                    if (
                        (not rule.shares or self.shared.covers(goal.operators.values))
                        and self._matches(rule, operator)
                        and not (
                            rule.materializes_dense
                            and self._oversized(goal, rule, operator, forms.dense)
                        )
                        and self._promises(goal, rule, operator)
                        and not available(rule.fallback_for)
                    ):
                        matching[rule] = tuple(
                            self._trials(RuleMatch(goal, rule, operator, rewrites, params, prefix))
                        )
                return matching[rule]

            routes = (
                candidate
                for rule in self.rules.factorizations_for(form, type(operator))
                for candidate in candidates(rule)
            )
            yield from self._after_rewrites(goal, rewrites, routes)
        for stronger in (*forms.implied_by(form, original), *self.rules.stronger_forms(form)):
            dependency = Form(goal.operators, stronger)
            producers = self.expand(dependency)
            if not producers:
                reason = f"needs {stronger.description}"
                self.state.active[goal].append(Refusal(goal, None, reason, need=dependency))
            for pair in self._form_options(dependency, producers):
                result = self._form_template(pair)
                if self.rules.recognize(form, result) is None:
                    continue
                yield Candidate(
                    goal,
                    None,
                    goal.operators,
                    (),
                    (pair,),
                    params,
                    (),
                    (),
                    result,
                )

    def _mapped_form(self, goal, stack):
        if getattr(stack, "mapped_blocks", None) is None:
            return
        arrays = stack.arrays()
        repeats = deepest_repeats(arrays)
        if goal.operators not in self.state.slices:
            slices = tuple(
                Value(v.shape[1:], v.dtype, repeats=(*repeats, stack.num_blocks)) for v in arrays
            )
            with self.builder(slices) as builder:
                block = stack.bind_block(slices)
            moving = tuple(s for v, s in zip(arrays, slices, strict=True) if v in self.state.varied)
            self.state.varied.update(variation(builder.body, moving)[0])
            self.state.slices[goal.operators] = block
        block = self.state.slices[goal.operators]
        if self._oversized(goal, None, block, goal.shape.element):
            return
        need = Form(operand(block, self.backend), goal.shape.element)
        producers = self.expand(need)
        if not producers:
            self.state.active[goal].append(
                Refusal(goal, None, f"needs {need.shape.description} for the block", need=need)
            )
        for pair in self._form_options(need, producers):
            structure, values = separate_inputs(self._form_template(pair), backend=self.backend)
            outputs = []
            for value in values:
                key = goal.operators, value
                if key not in self.state.mapped_values:
                    self.state.mapped_values[key] = Value(
                        (stack.num_blocks, *value.shape), value.dtype, repeats=repeats
                    )
                outputs.append(self.state.mapped_values[key])
            result = stack.with_block(bind_inputs(structure, outputs))
            yield Candidate(
                goal,
                None,
                goal.operators,
                (),
                (pair,),
                arrays,
                (),
                (),
                result,
                cost=CandidateCost(
                    work=Work(stored_entries=sum(prod(v.shape) for v in outputs)),
                    size=1,
                    seconds=(
                        estimated_seconds(
                            self.limits.cost_model, 0, sum(map(operand_bytes, outputs)), 1, depth=1
                        )
                        if self.limits.cost_model is not None
                        else 0
                    ),
                ),
            )

    def _norm_trial(self, graph, index, query):
        goal, _ = answer_call(query, self.backend)
        branch = self._branch()
        try:
            with branch.builder(branch.inputs):
                if not branch.expand(goal):
                    return None
            trial = branch.state.publish(graph)
            if not trial.complete:
                return None
            # None designates the norm shared by the forward and adjoint checks.
            trial = replace(trial, residuals={**graph.residuals, (index, None): goal})
            choice = extract(trial)
            limits = graph.limits
            if any(
                cap is not None
                for cap in (limits.max_flops, limits.max_stored_entries, limits.max_column_loops)
            ):
                assemble_feasible(trial, choice)
        except PlanningError:
            # A helper may exceed the search or the combined execution budget.
            return None
        score = choice_score(trial, choice)
        return None if score is None else (branch.state, trial, score)

    def coefficient_norms(self, graph):
        """Try norm helpers only after all mandatory expansion and fusion is complete."""
        for index, (root, values) in enumerate(graph.roots):
            if root.query not in (Apply, LeastSquares):
                continue
            query = make_query(root, values)
            if isinstance(query, LeastSquares):
                if query.rtol is not None:
                    continue
                coefficient = query.operator
            else:
                coefficient = operators.coefficient(query.operator)
            if coefficient is None:
                continue
            refused = False
            try:
                if coefficient.norm_bound() is not None:
                    continue
            except CapabilityRefusal:
                # The target cannot execute the static bound. The helper below
                # competes under the same capability filter, and assembly uses it.
                refused = True
            helper = self._norm_trial(graph, index, Norm(operator=coefficient))
            if root.query is Apply and not refused:
                # Assembly divides by √rank_bound. A Frobenius lower bound is
                # conservative here, but cannot replace a least-squares norm.
                # Compare complete DAGs so forward eigen and square-root forms
                # are charged once, including any use by original_action.
                lower = self._norm_trial(graph, index, Norm(operator=coefficient, ord="fro_lower"))
                if lower is not None and (helper is None or lower[2] < helper[2]):
                    helper = lower
            if helper is not None:
                self.state, graph, _ = helper
        return graph

    def residuals(self, roots):
        """Plan missing component actions in the same graph as the checked solve."""
        checks = {}
        for index, (root, values) in enumerate(roots):
            if root.query not in (Apply, LeastSquares) or not self.state.candidates.get(root):
                continue
            query = make_query(root, values)
            lsq = isinstance(query, LeastSquares)
            a = query.operator if lsq else operators.coefficient(query.operator)
            if a is None:
                continue
            if isinstance(query.vector, Operator):
                goal, _ = answer_call(RightHandSideEntries(operator=query.vector), self.backend)
                if not self.expand(goal):
                    if not self.state.complete:
                        raise SearchBudgetExceeded(
                            "plan",
                            "residual verification",
                            ("search budget exhausted",),
                            ("increase Limits.search_budget",),
                        )
                    raise PlanningError(
                        "solve(K, b)",
                        "b",
                        ("cannot contract the original right-hand side for the backward error",),
                        ("increase Limits.max_dense_entries or pass verify_residuals=False",),
                    )
                checks[index, "rhs"] = goal
            if not any(
                (type(part).matvec is Operator.matvec and not part.composite_action)
                or isinstance(part, TensorNetwork)
                for part in operators.operators_in(a)
            ):
                continue
            dtype = current().descriptions(query)[0][1]
            columns = (
                action_shape(query.operator, query.vector)[1] if not lsq else query.vector.shape[1:]
            )
            for adjoint in (False, True) if lsq and query.rtol is None else (False,):
                coeff = a.H if adjoint else a
                rhs = Value((coeff.shape[1], *columns), dtype)
                goal, _ = answer_call(ResidualAction(operator=coeff, vector=rhs), self.backend)
                if not self.expand(goal):
                    if not self.state.complete:
                        raise SearchBudgetExceeded(
                            "plan",
                            "residual verification",
                            ("search budget exhausted",),
                            ("increase Limits.search_budget",),
                        )
                    raise PlanningError(
                        "lstsq(K, b)" if lsq else "solve(K, b)",
                        "K",
                        (
                            "cannot independently apply the original coefficient "
                            "for the backward error",
                        ),
                        (
                            "provide a coefficient with a direct action, "
                            "or pass verify_residuals=False",
                        ),
                    )
                checks[index, adjoint] = goal
        return checks

    def _answer(self, goal):
        params = list(goal.operator.values)
        if goal.method is not None:
            params.extend(goal.method.values)
        for _, argument in goal.arguments:
            if isinstance(argument, Operand):
                params = list(argument.values)
            elif isinstance(argument, InputSlot):
                params.append(Value(argument.shape, argument.dtype, repeats=argument.repeats))
            elif isinstance(argument, InputLayout):
                # Slots shared with the operator are already in params.
                start = len(params)
                params.extend(
                    Value(s.shape, s.dtype, repeats=s.repeats)
                    for s in input_slots(argument)
                    if s.index >= start
                )
        params = tuple(params)
        query = make_query(goal, params)

        def answers(query):
            # A retained factor cannot recover precision lost during assembly.
            # Keep its status and use the original storage for a wider request.
            source = query.operator.inverse_source or query.operator
            if (
                getattr(source, "retained_factor", None) is not None
                and _wider_storage(source.operator, query) is not None
            ):
                yield from self._answer_with_method(goal, params, query, original=True)
                return
            candidates = tuple(self._answer_with_method(goal, params, query))
            if (
                not candidates
                and query.method is None
                and any(
                    getattr(part, "retained_factor", None) is not None
                    for part in operators.operators_in(query.operator)
                )
            ):
                # Compact solve forms can lack forward actions. Only fall back to
                # the guarded original when the saved representations cannot for_queries
                # this query, preserving factor reuse and cancellation otherwise.
                yield from self._answer_with_method(goal, params, query, original=True)
            else:
                yield from candidates

        if not isinstance(query.method, Auto):
            yield from answers(query)
            return

        yield from answers(replace(query, method=None))
        with self._structural("Auto method offers"):
            methods = self.rules.approximate_methods(query)
        for method in methods:
            yield from answers(replace(query, method=method))

    def _answer_with_method(self, goal, params, query, *, original=False):
        structured_query, statuses = split_guards(query)
        route = self._answer_layout(goal, params, structured_query, statuses)
        query = route.query
        if isinstance(query, ScalarExpression):
            # Scalar syntax is fixed. Only its individual operands admit rewrites.
            yield from self._answer_trials(route, scalar_arithmetic)
            for rule in self.rules.reductions_for(type(query)):
                if ScalarExpression in rule.query_types:
                    yield from self._answer_trials(route, rule)
            return
        if isinstance(query, ResidualAction):
            yield from self._answer_trials(route, original_action)
            for rule in self.rules.reductions_for(ResidualAction):
                if ResidualAction in rule.query_types:
                    yield from self._answer_trials(route, rule)
            return

        # Try structured RHS and method-independent rules in registration
        # order before expanding the matrix reductions together.
        method_kind = type(query.method) if query.method is not None else None
        reductions = []
        for rule in self.rules.reductions_for(type(query)):
            if rule.structured_rhs:
                if (
                    isinstance(structured_query, (Apply, QuadraticForm))
                    and isinstance(structured_query.vector, Operator)
                    and rule.method in (Method, method_kind)
                ):
                    structured = replace(
                        route, query=structured_query, prefix=(), holes=(), flat_shape=None
                    )
                    yield from self._answer_trials(structured, rule, structured_rhs=True)
            elif rule.method is Method and query.method is not None:
                for op, path in self._equivalents(query.operator):
                    current = route
                    if op is not query.operator:
                        rewritten, codes = split_guards(replace(query, operator=op))
                        current = replace(
                            route, query=rewritten, statuses=(*route.statuses, *codes)
                        )
                    yield from self._answer_trials(current, rule, path)
            elif rule.method in (Method, method_kind):
                reductions.append(rule)
        if reductions:
            yield from self._matrix_answers(route, reductions, original=original)

    def _answer_layout(self, goal, params, query, statuses):
        # Rules and equivalent matrix operators consume flat matrix coordinates.
        # Keep the tensor layout at the public boundary of this goal.
        layout, layout_holes = (), ()
        flat_shape = None
        signature = action_signature(query.operator)
        if isinstance(query, (Apply, QuadraticForm)) and (
            isinstance(query.vector, Operator) or signature is not None
        ):
            rhs = query.vector
            with self.builder(params) as boundary:
                if isinstance(rhs, Operator):
                    statuses += tuple(
                        code for op in operators.operators_in(rhs) for code in op.stored_statuses
                    )
                    if (
                        isinstance(query, Apply)
                        and operators.coefficient(query.operator) is not None
                    ):
                        # The solve and its residual check share the RHS readout.
                        rhs = ask(RightHandSideEntries(operator=rhs))
                    else:
                        rhs = ask(TensorEntries(operator=rhs))
                if (
                    signature is not None
                    and len(signature.inputs) > 1
                    and rhs.shape[: len(signature.inputs)] == signature.inputs.shape
                ):
                    _, columns = action_shape(query.operator, rhs)
                    # A single flat column (n, 1) can itself name the tensor domain.
                    flat = (signature.inputs.size, *columns)
                    if flat == signature.inputs.shape:
                        flat, columns = (signature.inputs.size,), ()
                    rhs = kernels.reshape(rhs, shape=flat)
                    flat_shape = (
                        (signature.outputs.size, *columns) if isinstance(query, Apply) else columns
                    )
            query = replace(query, vector=rhs)
            layout, layout_holes = tuple(boundary.body), tuple(boundary.holes)
        settings = (
            operand(query.method, self.backend)
            if query.method is not None and uses_auto_method(goal)
            else None
        )
        return _AnswerRoute(
            goal, params, query, statuses, settings, layout, layout_holes, flat_shape
        )

    def _align_column(self, route: _AnswerRoute):
        """Disambiguate a flat RHS column from an (n, 1) tensor domain after rewriting."""
        query = route.query
        if not isinstance(query, (Apply, QuadraticForm)):
            return route
        sig = action_signature(query.operator)
        rhs = query.vector
        if (
            sig is not None
            and len(sig.inputs) > 1
            and rhs.shape == sig.inputs.shape
            and rhs.shape == (query.operator.shape[1], 1)
        ):
            with self.builder(route.params) as align:
                query = replace(query, vector=rhs.reshape((rhs.shape[0],)))
            return replace(
                route,
                query=query,
                prefix=(*route.prefix, *align.body),
                flat_shape=(query.operator.shape[0],) if isinstance(query, Apply) else (),
            )
        return route

    def _answer_trials(
        self, route: _AnswerRoute, rule, rewrites=(), *, from_saved_form=False, structured_rhs=False
    ):
        if not structured_rhs:
            route = self._align_column(route)
        query = route.query
        _, domain = rule_signature(rule)
        subject = query if isinstance(query, domain) else query.operator
        if rule.shares and not self.shared.values:
            return ()
        if not self._matches(rule, subject):
            return ()
        match = RuleMatch(
            route.goal,
            rule,
            subject,
            rewrites,
            route.params,
            route.prefix,
            route.holes,
            boundary=AnswerBoundary(query, route.statuses, route.flat_shape, from_saved_form),
            factory=route.factory,
            settings=route.settings,
        )
        return self._answer_choices(match)

    def _answer_choices(self, match: RuleMatch):
        """Check promises per choice and label only that choice's refusals."""
        goal, rule, operator = match.goal, match.rule, match.operator
        if rule.choices is None:
            if self._promises(goal, rule, operator):
                yield from self._trials(match)
            return
        assert match.boundary is not None
        refusals = self.state.active[goal]
        for index, (label, value) in enumerate(
            self._choices(rule, operator, query=match.boundary.query)
        ):
            start = len(refusals)
            if self._promises(goal, rule, operator):
                yield from self._trials(match, choice_label=label, choice_index=index, choice=value)
            refusals[start:] = [replace(r, choice_label=label) for r in refusals[start:]]

    def _prepare_method(self, route: _AnswerRoute):
        """Resolve the coefficient and any preconditioner once before rewriting."""
        goal, query = route.goal, route.query
        prefix_builder = self.builder(route.params)
        factory_choice = None
        matrix = query.operator
        system = (
            isinstance(query, Apply) and query.method is not None and query.method._solves_system
        )
        if system:
            with prefix_builder:
                matrix = operators.coefficient(query.operator)
                if matrix is None:
                    rows, cols = query.operator.shape
                    exact = int(rows) == int(cols) and not any(
                        getattr(part, "inverse_source", None) is not None
                        for part in operators.operators_in(inv(query.operator))
                    )
                    reason = (
                        "the inverse is exact here; the named method has nothing to solve"
                        if exact
                        else "the method requires a solve"
                    )
                    self.state.active[goal].append(Refusal(goal, None, reason))
                    return None
        method = query.method
        setting = getattr(method, "preconditioner", None)
        if method is not None and setting is not None and not isinstance(setting, Operator):
            try:
                with prefix_builder:
                    target = _wider_storage(matrix, query)
                    source = matrix if target is None else matrix.astype(target)
                    prepared, factory_choice = self._preconditioner(source, method, prefix_builder)
                # The concrete method supplies this field, including external methods.
                updates = {"preconditioner": prepared}
                query = replace(query, method=replace(method, **updates))
            except Unsupported as exc:
                self.state.active[goal].append(Refusal(goal, None, str(exc)))
                return None
        return matrix, replace(
            route,
            query=query,
            prefix=(*route.prefix, *prefix_builder.body),
            holes=(*route.holes, *prefix_builder.holes),
            factory=factory_choice,
        )

    def _matrix_answers(self, route: _AnswerRoute, reductions, *, original):
        prepared = self._prepare_method(route)
        if prepared is None:
            return
        matrix, route = prepared
        goal, query = route.goal, route.query
        # The cancellation check needs the original diagonal scales.
        # Factor requests and signed probes still explore rewrites.
        preserve_grid = (
            isinstance(query, LogDet)
            and getattr(matrix, "preserve_logdet_operand", False)
            and positive_definite in matrix.properties
        )
        # A numerical rewrite could assemble entries before the action or
        # solve rule has widened them for this right-hand side.
        source = matrix.inverse_source or matrix
        preserve_storage = query.method is None and _wider_storage(source, query) is not None
        if query.method is None and not (preserve_grid or preserve_storage):
            expressions = self._expressions(goal, matrix, original=original)
        elif preserve_grid or preserve_storage:
            expressions = ((matrix, (), (), False),)
        else:
            expressions = ((op, path, (), False) for op, path in self._equivalents(matrix))
        for operator, rewrites, prefix, from_saved_form in expressions:
            rewritten, codes = split_guards(replace(query, operator=operator))
            operator = rewritten.operator
            # A reduction may take either the operator or the whole query.
            matching = frozenset(self.rules.reductions_for(type(query), type(operator)))
            matching |= frozenset(self.rules.reductions_for(type(query), type(query)))
            current = replace(
                route,
                query=rewritten,
                statuses=(*route.statuses, *codes),
                prefix=(*route.prefix, *prefix),
            )
            scoped = self._with_budget(self._readout_budget(rewritten, rewrites))
            # Return trial iterators directly and flatten them without keeping
            # a Python delegation frame alive for every recursive subgoal.
            routes = chain.from_iterable(
                scoped._answer_trials(current, rule, rewrites, from_saved_form=from_saved_form)
                for rule in reductions
                if rule in matching
            )
            yield from self._after_rewrites(goal, rewrites, routes)

    def _readout_budget(self, query, rewrites) -> _FormationBudget:
        """Only the rewritten operand may recover its requested readout allowance."""
        if (
            rewrites
            and self.state.readout_limits
            and isinstance(query, (DenseEntries, TensorEntries))
        ):
            allowance = self.state.readout_limits.get(operand(query.operator, self.backend), 0)
            return self.budget.allowing(allowance)
        return self.budget

    def _preconditioner(self, a, method, builder):
        setting = method.preconditioner
        if setting is None or isinstance(setting, Operator):
            return setting, None
        if isinstance(setting, (Nystrom, PivotedCholesky)):
            if not method._supports_preconditioner:
                raise Unsupported(f"use {type(setting).__name__} with CG, MINRES, GMRES or LOBPCG")
            return self._named_preconditioner(a, setting)
        if callable(setting):
            matrix = setting(a)
            if not isinstance(matrix, Operator):
                raise Unsupported("the explicit preconditioner factory must return an operator")
            name = getattr(setting, "__name__", type(setting).__name__)
            return matrix, PreconditionerChoice(name)
        if setting != "auto":
            raise Unsupported(f"unknown preconditioner {setting!r}")

        return automatic_preconditioner(self, a, method, builder, expand=search)

    def _named_preconditioner(self, a, setting):
        if isinstance(setting, Nystrom):
            build, reference = nystrom, "Frangella, Tropp and Udell (2023)"
        else:
            build, reference = pivoted_cholesky, "Harbrecht, Peters and Schneider (2012)"
        return build(a, setting, source_properties=self.properties(a)), PreconditionerChoice(
            type(setting).__name__, requires=positive_semidefinite, reference=reference
        )

    def _form_template(self, pair):
        goal, producer = pair
        return self.state.placeholders[goal] if producer is None else producer.result

    def _entry_template(self, goal, a):
        """The one symbolic form that every consumer of a dense or diagonal goal is
        traced against, or `None` for other shapes. Such a form is defined by its
        entries alone, so any producer of the goal can be bound to it, and extraction
        chooses one for all consumers. A consumer that uses the specific factors of a
        form, such as a Cholesky root for a sample, pins its producer instead."""
        if goal.shape not in (forms.dense, working_dense, forms.diagonal):
            return None
        repeats = deepest_repeats(goal.operators.values)
        if goal.shape.parts(a) is not None:
            # Retain the storage orientation of an existing leaf, including a
            # literal identity, whose template has no array to bind.
            arrays = tuple(Value(v.shape, v.dtype, repeats=repeats) for v in goal.operators.values)
            return bind_inputs(goal.operators.structure, arrays)
        return forms.entry_template(goal.shape, a, current().dtype, repeats)

    def _form_options(self, goal, producers):
        if not producers:
            return
        if goal in self.state.placeholders:
            yield goal, None
        else:
            for producer in producers:
                yield goal, producer

    def _oversized(self, owner, rule, a, shape):
        if shape not in (forms.dense, working_dense) or a.stored_matrix is not None:
            return False
        n = prod(map(int, a.shape))
        if n <= self.dense_entry_limit:
            return False
        self._refuse_formation(owner, rule, n)
        return True

    def _refuse_formation(self, owner, rule, n):
        why = (
            f"forming the matrix needs {n:,} entries; "
            f"Limits.max_dense_entries is {self.dense_entry_limit:,}"
        )
        self.state.active[owner].append(Refusal(owner, rule, why, entries=n))

    def _request(self, owner, rule, request):
        if isinstance(request.operators, FormRequest):
            for inner in self._request(owner, rule, request.operators):
                outer = FormRequest(self._form_template(inner[-1]), request.shape)
                for result in self._request(owner, rule, outer):
                    yield (*inner, *result)
            return
        a = request.operators
        if self._oversized(owner, rule, a, request.shape):
            return
        source = operand(a, self.backend)
        if rule.shares and not self.shared.covers(source.values):
            return
        goal = Form(source, request.shape)
        producers = self.expand(goal)
        if not producers:
            reason = f"needs {request.shape.description}"
            self.state.active[owner].append(Refusal(owner, rule, reason, need=goal))
            return
        for pair in self._form_options(goal, producers):
            yield (pair,)

    def _producers(self, owner, rule, operator):
        if rule.forms is None:
            yield (), ()
            return
        kwargs = {"shape": owner.shape} if isinstance(rule.gives, tuple) else {}
        if _forms_use_independence(rule):
            kwargs["independent"] = (
                self.defer_rewrites
                and not self.shared.values
                and self.limits.cost_model is None
                and self.limits.max_flops is None
                and self.limits.max_stored_entries is None
                and self.limits.max_column_loops is None
            )
            # If an extension cannot provide the grouped operands, retry
            # ordinary splits before rejecting the root.
            self.state.deferred_forms |= kwargs["independent"]
        groups = tuple(rule.forms(operator, **kwargs))
        options = (groups,) if not groups or isinstance(groups[0], FormRequest) else groups
        for option in options:
            chains = []
            for request in option:
                ways = tuple(self._request(owner, rule, request))
                if not ways:
                    break
                chains.append(ways)
            else:
                for chosen in product(*chains):
                    yield tuple(option), chosen

    def _trials(self, match: RuleMatch, *, choice_label=None, choice_index=0, choice=None):
        goal, rule, operator = match.goal, match.rule, match.operator
        if reason := _stability_refusal(rule, self.limits):
            self.state.active[goal].append(Refusal(goal, rule, reason, option=_STABILITY_OPTION))
            return
        factory, prefix, rewrites = match.factory, match.prefix, match.rewrites
        source = None
        for requests, chains in self._producers(goal, rule, operator):
            forms = tuple(pair for chain in chains for pair in chain)
            inputs = tuple(self._form_template(chain[-1]) for chain in chains)
            builder = self.builder(match.params)
            try:
                with builder:
                    result = match.trace(
                        builder,
                        inputs,
                        requests,
                        choice,
                        self.state.placeholders.get(goal) if isinstance(goal, Form) else None,
                        self.state.schemas,
                    )
            except Unsupported as exc:
                reason = str(exc)
                option = (
                    f"pass key=... for approximate {match.goal.query.__name__} ({reason})"
                    if isinstance(match.goal, Answer)
                    and match.settings is not None
                    and isinstance(exc, MissingQueryKey)
                    else None
                )
                self.state.active[goal].append(
                    Refusal(
                        goal,
                        rule,
                        option or reason,
                        option=option,
                        missing_key=isinstance(exc, MissingQueryKey),
                    )
                )
                continue
            if match.boundary is None:
                values = operand(result, self.backend).values
                checks = ()
            else:
                values, checks = match.boundary.roots(builder, rule.name, result)
            holes = tuple(
                (*answer_call(smaller, self.backend), output, columns, times)
                for smaller, output, columns, times in (*match.prefix_holes, *builder.holes)
            )
            args = tuple(v for _, actuals, *_ in holes for v in actuals)
            args += tuple(v for form, _ in forms for v in form.operators.values)
            traced = (*prefix, *builder.body)
            if self.prune_column_loops and any(
                ins.op == "map" and dict(ins.static).get("column_loop", False)
                for ins in instructions(traced)
            ):
                body, *_ = fragment(
                    traced, values, args, checks, self.default_dtype, self.limits.cost_model
                )
                if any(
                    ins.op == "map" and dict(ins.static).get("column_loop", False)
                    for ins in instructions(body)
                ):
                    self.state.skipped_column_loops = True
                    continue
            for need, *_ in holes:
                if not self.expand(need):
                    self.state.active[goal].append(
                        Refusal(goal, rule, f"needs {query_name(need.query)}(…)", need=need)
                    )
                    break
            else:
                body, work, size, seconds = fragment(
                    traced, values, args, checks, self.default_dtype, self.limits.cost_model
                )
                if forms_coefficient(
                    operator,
                    body,
                    holes,
                    self.dense_entry_limit,
                    result=result if match.boundary is None else None,
                    rhs=getattr(match.boundary.query, "vector", None) if match.boundary else (),
                ):
                    assert isinstance(operator, Operator)
                    self._refuse_formation(goal, rule, prod(map(int, operator.shape)))
                    continue
                unavailable = next(
                    (ins.op for ins in instructions(body) if ins.op not in self.available), None
                )
                if unavailable:
                    reason = f"missing kernel {unavailable} on the {self.backend} backend"
                    self.state.active[goal].append(
                        Refusal(goal, rule, reason, missing_kernel=unavailable)
                    )
                    continue
                if reason := _kernel_requirement(body, self.binding):
                    self.state.active[goal].append(Refusal(goal, rule, reason, option=reason))
                    continue
                if self.state.varied:
                    moving, _ = variation(prefix, self.state.varied)
                    for form, producer in forms:
                        if not moving.isdisjoint(form.operators.values):
                            template = (
                                producer.result if producer else self.state.placeholders[form]
                            )
                            moving.update(operand(template, self.backend).values)
                    _, forbidden = variation(body, moving)
                    if forbidden:
                        why = "varied inputs reach " + ", ".join(sorted(forbidden))
                        self.state.active[goal].append(Refusal(goal, rule, why))
                        continue
                verified = self._verified(rewrites, builder.certificates, body)
                assumptions = premises(rule, operator)
                requirement = factory.requires if factory else None
                if requirement is not None and requirement not in implied(
                    p for _, p in assumptions
                ):
                    assumptions += ((operator, requirement),)
                assumed = self._assumptions(rewrites, assumptions)
                if source is None:
                    source = operand(operator, self.backend)
                # A direct answer's diagnostics measure the requested operator.
                # Rewritten routes can depend on checks of alternative pivots.
                scored_holes = (
                    _numeric_holes(body, values, holes)
                    if isinstance(goal, Answer)
                    and self.verify_residuals
                    and isinstance(result, Output)
                    and result.diagnostics
                    and source == goal.operator
                    else holes
                )
                yield Candidate(
                    goal,
                    rule,
                    source,
                    rewrites,
                    forms,
                    match.params,
                    scored_holes,
                    body,
                    result,
                    verified=verified,
                    relied_on=tuple(premise for premise in assumed if premise not in verified),
                    cost=CandidateCost(work, size, seconds),
                    preconditioner=factory,
                    held=dict(builder.held),
                    intermediate_forms=tuple(
                        g
                        for chain in chains
                        for g, _ in chain[:-1]
                        if all(g != final[-1][0] for final in chains)
                    ),
                    choice_label=choice_label,
                    choice_index=choice_index,
                    settings=match.settings,
                    norm_direction=builder.norm_direction,
                )

    def _assumptions(self, rewrites, premises_used):
        """Retain the source of each conditional equality and each reduction premise."""
        required = [pair for step in rewrites for pair in premises(step.rule, step.premise_subject)]
        required.extend(premises_used)
        records = {}
        seen = set()
        for op, prop in required:
            if (op, prop) in seen:
                continue
            seen.add((op, prop))
            path, intrinsic = self.state.egraph.property_evidence(op, prop)
            required.extend(
                pair for step in path for pair in premises(step.rule, step.premise_subject)
            )
            for source, needed in intrinsic:
                records[operand(source, self.backend), needed] = None
        return tuple(records)

    def _verified(self, rewrites, certificates, body):
        if not certificates and not any(step.certificates for step in rewrites):
            return ()
        live_statuses = {
            out for ins in instructions(body) if ins.op == "verify" for out in ins.outputs
        }
        prior = chain.from_iterable(step.certificates for step in rewrites)
        return tuple(
            dict.fromkeys(
                (operand(a, self.backend), p)
                for a, p, status in chain(prior, certificates)
                if status in live_statuses
            )
        )
