"""Expand answer and form goals over the rules that can supply them.

Each candidate holds the live instructions of one rule and its required subgoals.
Rewrites are directed and apply at the root or beneath its inverse. Stronger forms
may meet a requested form, letting a solve and an eigenvalue query share a spectrum.
A goal on the current path cannot meet itself. The graph records refusals and whether
expansion finished within the budget.
"""

from collections import deque
from contextlib import contextmanager
from dataclasses import fields, replace
from functools import lru_cache
from inspect import Parameter, signature
from itertools import chain, product
from math import prod
from typing import get_args, get_origin, get_type_hints

from .. import kernels, operators
from ..algebra import TensorNetwork
from ..backends import by_name
from ..egraph.operator_egraph import OperatorEGraph
from ..errors import PlanningError, SearchBudgetExceeded, Unsupported
from ..fields import map_nodes
from ..ir import Builder, Output, Region, Value, ask, guard
from ..ir.program import deepest_repeats
from ..ir.trace import estimated_seconds, fragment, live, operand_bytes, variation
from ..kernels import Poly, Work, astype
from ..limits import Limits
from ..methods import (
    Auto,
    Method,
    Nystrom,
    PivotedCholesky,
)
from ..operators import Dense, Factored, Guarded, Inverse, Operator, inv
from ..properties import implied, positive_semidefinite
from ..queries import (
    Apply,
    DenseEntries,
    LeastSquares,
    Norm,
    QuadraticForm,
    Query,
    TensorEntries,
    action_shape,
    action_signature,
    diagonal,
    promoted_working_dtype,
    query_name,
    working_precision,
)
from ..rules import Rules, forms
from ..rules.closure import as_original, original_action
from ..rules.factorizations import working_dense
from ..rules.forms import FormRequest
from ..rules.soundness import verify_promises
from .extract import assemble_feasible, extract
from .fusion import ColumnAgreement, bind_projections, delegated_calls
from .goals import (
    Answer,
    Candidate,
    CandidateCost,
    Form,
    GoalGraph,
    Refusal,
    RewriteStep,
    answer_call,
    make_query,
    operand,
    query_leaves,
    uses_auto_method,
)
from .internal_queries import JointQuery, ResidualAction, RightHandSideEntries
from .preconditioners import (
    PreconditionerChoice,
    nystrom,
    pivoted_cholesky,
)
from .structure import InputLayout, InputSlot, bind_inputs, input_slots, separate_inputs
from .trials import automatic_preconditioner


def split_guards(query):
    """Keep status checks at the answer boundary so primal and AD share operand identities."""
    rhs = getattr(query, "vector", None)
    parts = (query.operator, rhs) if isinstance(rhs, Operator) else query.operator
    statuses = tuple(
        dict.fromkeys(op.status for op in operators.operators_in(parts) if isinstance(op, Guarded))
    )
    if not statuses:
        return query, ()

    def unwrap(node):
        while isinstance(node, Guarded):
            node = node.operator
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
    verify_residuals: bool,
    varied=None,
    default_dtype=None,
    held_forms=False,
    _defer_alternatives=True,
) -> GoalGraph:
    """Expand candidate rules on structure. In a derivative, `varied` gives the input
    slots being differentiated, and each asked query keeps its independent inputs.
    An incomplete graph exhausted its expansion budget."""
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
        if structure.backend == "jax":
            import jax

            dtypes = (default_dtype, *(v.dtype for v in inputs))
            if not jax.config.x64_enabled and any(
                str(dtype) in ("float64", "complex128") for dtype in dtypes
            ):
                raise PlanningError(
                    "plan",
                    "working_dtype",
                    ("requested working precision requires jax_enable_x64",),
                    ("enable jax_enable_x64 before planning",),
                )
    # An explicitly requested tensor supplies space for its own entries, including
    # a contraction requested as a root of a separately planned derivative.
    bound = bind_inputs(structure, inputs)
    questions, held = bound if held_forms else (bound, ())
    queries = tuple(query_leaves(questions))
    dimension = max((max(map(int, q.operator.shape)) for q in queries), default=0)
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
    engine.prune_column_loops = _defer_alternatives and limits.max_column_loops == 0
    engine.defer_rewrites = _defer_alternatives
    roots = tuple(answer_call(q, structure.backend) for q in queries)
    with engine.context:
        for op in operators.operators_in(queries, nested=False):
            engine.egraph.add(op)
        # Answer expansion separates guards from the operators matched by reductions.
        for query in queries:
            unguarded, statuses = split_guards(query)
            if statuses:
                engine.egraph.add(unguarded.operator)
            if limits.max_dense_entries is None and isinstance(
                query, (DenseEntries, TensorEntries)
            ):
                allowance = min(prod(map(int, query.operator.shape)), 1_000_000)
                for op in (query.operator, unguarded.operator):
                    engine.readout_limits[operand(op, structure.backend)] = allowance
        engine.egraph.saturate(rules, limits)
        for source, form in held:
            engine.retain_form(source, form)
        engine.complete = engine.egraph.complete
        for goal, _ in roots:
            engine.expand(goal)
        residuals = engine.residuals(roots) if verify_residuals else {}
    if (
        (engine.skipped_column_loops or engine.egraph.deferred_rewrites)
        and engine.complete
        and engine.egraph.complete
        and any(not engine.candidates.get(goal) for goal, _ in roots)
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
            _defer_alternatives=False,
        )
    graph = GoalGraph(
        inputs,
        roots,
        engine.candidates,
        engine.refusals,
        engine.complete and engine.egraph.complete,
        structure,
        rules,
        limits,
        verify_residuals,
        engine.placeholders,
        default_dtype,
        frozenset(engine.saved_inputs),
        residuals,
        engine.egraph,
    )
    if varied is None and graph.complete and len(roots) > 1:
        graph = engine.fuse(graph)
    if verify_residuals and graph.complete:
        with engine.context:
            graph = engine.coefficient_norms(graph)
    return graph


@lru_cache(maxsize=256)
def _signature(rule):
    params = tuple(signature(rule.body).parameters)
    return params, get_type_hints(rule.body).get(params[0], Operator)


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


def _in_entry_template(result, template, producer):
    if result.shape != template.shape:
        raise ValueError(f"{producer} returned shape {result.shape}; expected {template.shape}")
    if isinstance(result, operators.Identity) and isinstance(template, operators.Diagonal):
        return replace(template, values=kernels.ones(template.values.shape, dtype=template.dtype))
    if not isinstance(result, type(template)):
        raise ValueError(f"{producer} must return an operator in its declared form")
    field_name = "matrix" if isinstance(template, Dense) else "values"
    entries = getattr(result, field_name)
    if result.orientation != template.orientation:
        entries = template.oriented(result.oriented(entries))
    return replace(template, **{field_name: as_original(entries, template.dtype)})


def _gives(rule):
    return rule.gives if isinstance(rule.gives, tuple) else (rule.gives,)


def _instructions(body):
    for instruction in body:
        yield instruction
        for argument in instruction.inputs:
            if isinstance(argument, Region):
                yield from _instructions(argument.body)


def _numeric_holes(body, values, holes):
    """Exclude diagnostic-only calls from the numerical work used to rank a candidate."""
    inputs = {}
    for instruction in body:
        if any(isinstance(v, Region) for v in instruction.inputs):
            return holes
        args = instruction.inputs[:1] if instruction.op == "guard" else instruction.inputs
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


def _kernel_requirement(body, backend):
    for instruction in body:
        reason = backend.kernel_requirement(
            instruction.op, tuple(v.dtype for v in instruction.inputs if isinstance(v, Value))
        )
        if reason:
            return reason
        for argument in instruction.inputs:
            if isinstance(argument, Region):
                reason = _kernel_requirement(argument.body, backend)
                if reason:
                    return reason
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
        verify_residuals: bool,
        dense_entry_limit: int,
    ):
        self.backend = backend
        self.rules = rules
        self.limits = limits
        self.varied = varied
        self.verify_residuals = verify_residuals
        self.placeholders = {}
        self.saved_forms = {}
        self.saved_inputs = set()
        self.slices = {}
        self.mapped_values = {}
        self.schemas = {}
        self.dense_entry_limit = dense_entry_limit
        self.default_dense_entry_limit = dense_entry_limit
        self.readout_limits = {}
        self.rewrite_budget = limits.search_budget
        self.prune_column_loops = False
        self.defer_rewrites = True
        self.skipped_column_loops = False
        self.candidates = {}
        self.refusals = {}
        self.active = set()
        self.complete = True
        self.egraph = OperatorEGraph(rules, backend=backend)
        self.available = by_name(backend).kernels
        self.properties = self.egraph.properties
        self.default_dtype = default_dtype
        self.context = self.builder(inputs)

    def builder(self, inputs=()):
        return Builder(
            inputs,
            properties=self.properties,
            default_dtype=self.default_dtype,
            verify_residuals=self.verify_residuals,
            limits=self.limits,
            dense_entry_limit=self.dense_entry_limit,
        )

    def fuse(self, graph):
        rules = self.rules.fusion_rules
        if not rules:
            return graph

        def identify(tree):
            return operand(tree, self.backend)

        projections = {}
        seen = set()
        proposals = 0
        inputs = set(graph.inputs)
        with self.context:
            calls, sites_at_roots = delegated_calls(graph, rules)
            for rule in rules:
                eligible = {id(call.query): call for call in calls if call.producers(rule)}
                if len(eligible) < 2:
                    continue
                queries = tuple(call.query for call in eligible.values())
                for operator, group in self._fusion_options(rule, queries, identify):
                    proposals += 1
                    if proposals > self.limits.search_budget:
                        raise SearchBudgetExceeded(
                            "plan",
                            rule.name,
                            ("fusion group budget exhausted",),
                            ("increase Limits.search_budget",),
                        )
                    members = tuple(map(id, group))
                    distinct = set(members)
                    if (
                        len(group) < 2
                        or len(distinct) != len(group)
                        or not distinct <= eligible.keys()
                    ):
                        raise ValueError(
                            f"{rule.name}: expected a group of distinct eligible queries"
                        )
                    subject = identify(operator)
                    if not inputs.issuperset(subject.values) or any(
                        p not in self.properties(a) for a, p in premises(rule, operator)
                    ):
                        continue
                    sites = tuple(eligible[q] for q in members)
                    key = rule, subject, sites
                    if key in seen:
                        continue
                    seen.add(key)
                    shared = Answer(JointQuery, subject, None, (), variant=len(seen))
                    alternative = self._fusion_trial(sites, rule, shared)
                    if alternative is None:
                        continue
                    joint, options = alternative
                    self.candidates[shared] = (joint,)
                    for site, option in zip(sites, options, strict=True):
                        projections.setdefault(site, []).append(option)
        if not projections:
            return graph
        return bind_projections(graph, sites_at_roots, projections)

    def _fusion_options(self, rule, queries, identify):
        enumeration = self.builder(self.context.inputs)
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

    def _fusion_trial(self, calls, rule, shared):
        # Expanding subqueries only appends cache entries. Restore those on a
        # failed trial so an unavailable fusion cannot consume another goal's budget.
        caches = (
            self.candidates,
            self.refusals,
            self.placeholders,
            self.slices,
            self.mapped_values,
            self.schemas,
        )
        sizes = tuple(map(len, caches))
        try:
            return self._fusion_group(calls, rule, shared)
        except SearchBudgetExceeded:
            raise
        except (Unsupported, PlanningError):
            if not self.complete:
                raise SearchBudgetExceeded(
                    "plan",
                    rule.name,
                    ("fusion goal budget exhausted",),
                    ("increase Limits.search_budget",),
                )
            for cache, size in zip(caches, sizes, strict=True):
                while len(cache) > size:
                    cache.popitem()
            return None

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
            kwargs = {"precondition": precondition} if "precondition" in _signature(rule)[0] else {}
            records = _joint_answers(builder, rule, group, rule.body(operator, group, **kwargs))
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
        if any(ins.op not in self.available for ins in _instructions(body)):
            raise Unsupported(f"{rule.name} has an unavailable kernel")
        if reason := _kernel_requirement(body, by_name(self.backend)):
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
            joint, producers, self.candidates, self.limits.search_budget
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
        if goal in self.active:
            return ()
        if not self.egraph.complete:
            self.complete = False
            return ()
        if goal in self.candidates:
            return self.candidates[goal]
        if len(self.candidates) + len(self.active) >= self.limits.search_budget:
            self.complete = False
            return ()
        self.active.add(goal)
        self.refusals[goal] = []
        previous_limit = self.dense_entry_limit
        subject = goal.operators if isinstance(goal, Form) else goal.operator
        self.dense_entry_limit = max(
            self.default_dense_entry_limit, self.readout_limits.get(subject, 0)
        )
        try:
            found = tuple(self._form(goal) if isinstance(goal, Form) else self._answer(goal))
        finally:
            self.dense_entry_limit = previous_limit
            self.active.remove(goal)
        if (
            isinstance(goal, Form)
            and goal.shape in (forms.sqrt_factor, forms.eigen)
            and goal not in self.placeholders
            and len(found) > 1
            and any(c.rule is not None for c in found)
        ):
            # Producers with the same representation differ only in how they compute
            # its arrays. Bind consumers once, leaving every producer available to
            # global selection. In particular, equivalent eigen forms of inverse
            # blocks must not multiply the consumers into a Cartesian product.
            # Weaker forms retain the stronger form's identity and names.
            structure, values = separate_inputs(found[0].result, backend=self.backend)
            alternatives = (separate_inputs(c.result, backend=self.backend) for c in found[1:])
            if all(
                s == structure
                and tuple(v.repeats for v in leaves) == tuple(v.repeats for v in values)
                for s, leaves in alternatives
            ):
                self.placeholders[goal] = bind_inputs(
                    structure, tuple(Value(v.shape, v.dtype, repeats=v.repeats) for v in values)
                )
        self.candidates[goal] = found
        self.refusals[goal] = tuple(self.refusals[goal])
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
        if not self.rewrite_budget:
            raise SearchBudgetExceeded(
                "plan",
                rule.name,
                ("directed rewrite budget exhausted",),
                ("increase Limits.search_budget",),
            )
        self.rewrite_budget -= 1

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
            yield from self.egraph.equivalents(operator, defer_rewrites=self.defer_rewrites)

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

        if self.saved_forms:
            inverse = isinstance(start, Inverse)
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
            if isinstance(current, Inverse):
                targets.append((current.operand, True))
            for rule in self.rules.rewrites_for(*(type(subject) for subject, _ in targets)):
                for subject, put_back in targets:
                    if isinstance(subject, Operator) and self.egraph.handles(
                        subject, rule, defer_rewrites=self.defer_rewrites
                    ):
                        continue
                    if not self._matches(rule, subject) or not self._promises(goal, rule, subject):
                        continue
                    self._charge_rewrite(rule)
                    for index, (label, value) in enumerate(self._choices(rule, subject)):
                        args = {"choice": value} if label is not None else {}
                        produced = False
                        with self.builder() as branch:
                            try:
                                for other in rule.body(subject, **args):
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
                            except Unsupported as exc:
                                if label is None:
                                    raise
                                self.refusals[goal].append(
                                    Refusal(goal, rule, str(exc), choice_label=label)
                                )
                            else:
                                if label is not None and not produced:
                                    reason = "the choice supplied no rewritten expression"
                                    self.refusals[goal].append(
                                        Refusal(goal, rule, reason, choice_label=label)
                                    )

    def _after_rewrites(self, goal, rewrites, candidates):
        if not rewrites or rewrites[-1].label is None:
            yield from candidates
            return
        step = rewrites[-1]
        rule, label = step.rule, step.label
        refusals = self.refusals[goal]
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
            self.egraph.equivalents(op, defer_rewrites=self.defer_rewrites)
        roots = tuple(map(self.egraph.add, parts))
        for (grouped, ids), options in self.saved_forms.items():
            if grouped == joint and tuple(map(self.egraph.find, ids)) == roots:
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
            ids = tuple(map(self.egraph.add, view if joint else (view,)))
            if ids not in seen:
                seen.add(ids)
                self.saved_forms.setdefault((joint, ids), {})[stored, status] = form, status, orient
        self.saved_inputs.update(stored.values)
        if status is not None:
            self.saved_inputs.add(status)

    def _guarded_form(self, form, status):
        if status is None:
            return form
        structure, values = separate_inputs(form, backend=self.backend)
        return bind_inputs(structure, tuple(guard(v, status) for v in values))

    def _saved_form(self, operator, *, original=False):
        if isinstance(operator, Guarded):
            self.saved_inputs.add(operator.status)
            inner = self._saved_form(operator.operator, original=original)
            return self._guarded_form(inner, operator.status)
        if isinstance(operator, Factored):
            # Primary forms need their guard bindings even without extra saved forms.
            self.saved_inputs.add(operator.status)
            if original:
                return self._guarded_form(
                    self._saved_form(operator.operator, original=True), operator.status
                )
            self.saved_inputs.update(operand(operator.factorization, self.backend).values)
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
        if not isinstance(operator, Operator) or isinstance(operator, operators.MappedDirectSum):
            return operator
        updates = {}
        for f in fields(operator):
            if not f.metadata.get("static"):
                part = getattr(operator, f.name)
                new = self._saved_form(part, original=original)
                if new is not part:
                    updates[f.name] = new
        if isinstance(operator, Inverse) and "operand" in updates:
            return inv(updates["operand"])
        return replace(operator, **updates) if updates else operator

    def _matches(self, rule, subject):
        _, kind = _signature(rule)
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
        return matches and (rule.where is None or rule.where(subject))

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
        self.refusals[goal].append(Refusal(goal, rule, reason, missing=tuple(missing)))
        return False

    def _form(self, goal):
        original = goal.operators.read()
        params = goal.operators.values
        form = goal.shape
        template = self._entry_template(goal, original)
        if template is not None:
            self.placeholders[goal] = template
        if form.parts(original) is not None and not any(
            other is not original and operand(other, self.backend) != goal.operators
            for other, _ in self._equivalents(original)
        ):
            yield Candidate(goal, None, goal.operators, (), (), params, (), (), original)
            return
        if form.element is not None:
            yield from self._mapped_form(goal, original)
            for other, path in self._equivalents(original):
                if (
                    isinstance(other, operators.MappedDirectSum)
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
            if form.parts(operator) is not None:
                with self.builder() as stored:
                    result = operator
                    if template is not None and not operators.same(original, operator):
                        result = _in_entry_template(operator, template, "stored form")
                # A rewrite can produce the requested form while emitting kernels.
                body, work, size, seconds = fragment(
                    (*prefix, *stored.body),
                    operand(result, self.backend).values,
                    (),
                    (),
                    self.default_dtype,
                    self.limits.cost_model,
                )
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
                        self._matches(rule, operator)
                        and not (
                            rule.materializes_dense
                            and self._oversized(goal, rule, operator, forms.dense)
                        )
                        and self._promises(goal, rule, operator)
                        and not available(rule.fallback_for)
                    ):
                        matching[rule] = tuple(
                            self._trials(goal, rule, operator, None, rewrites, params, prefix)
                        )
                return matching[rule]

            routes = (
                candidate
                for rule in self.rules.factorizations_for(form, type(operator))
                for candidate in candidates(rule)
            )
            yield from self._after_rewrites(goal, rewrites, routes)
        for stronger in forms.implied_by(form, original):
            dependency = Form(goal.operators, stronger)
            producers = self.expand(dependency)
            if not producers:
                reason = f"needs {stronger.description}"
                self.refusals[goal].append(Refusal(goal, None, reason, need=dependency))
            for pair in self._form_options(dependency, producers):
                result = self._form_template(pair)
                if form.parts(result) is None:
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
        if not isinstance(stack, operators.MappedDirectSum):
            return
        arrays = stack.arrays()
        repeats = deepest_repeats(arrays)
        if goal.operators not in self.slices:
            slices = tuple(
                Value(v.shape[1:], v.dtype, repeats=(*repeats, stack.num_blocks)) for v in arrays
            )
            with self.builder(slices) as builder:
                block = stack.bind_block(slices)
            moving = tuple(s for v, s in zip(arrays, slices, strict=True) if v in self.varied)
            self.varied.update(variation(builder.body, moving)[0])
            self.slices[goal.operators] = block
        block = self.slices[goal.operators]
        if self._oversized(goal, None, block, goal.shape.element):
            return
        need = Form(operand(block, self.backend), goal.shape.element)
        producers = self.expand(need)
        if not producers:
            self.refusals[goal].append(
                Refusal(goal, None, f"needs {need.shape.description} for the block", need=need)
            )
        for pair in self._form_options(need, producers):
            structure, values = separate_inputs(self._form_template(pair), backend=self.backend)
            outputs = []
            for value in values:
                key = goal.operators, value
                if key not in self.mapped_values:
                    self.mapped_values[key] = Value(
                        (stack.num_blocks, *value.shape), value.dtype, repeats=repeats
                    )
                outputs.append(self.mapped_values[key])
            result = operators.MappedDirectSum(bind_inputs(structure, outputs), stack.num_blocks)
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
            if coefficient is None or coefficient.norm_bound() is not None:
                continue
            goal, _ = answer_call(Norm(operator=coefficient), self.backend)
            # None designates the norm shared by the forward and adjoint checks.
            try:
                if not self.expand(goal) or not self.complete:
                    continue
                trial = replace(graph, residuals={**graph.residuals, (index, None): goal})
                choice = extract(trial)
                limits = graph.limits
                if any(
                    cap is not None
                    for cap in (
                        limits.max_flops,
                        limits.max_stored_entries,
                        limits.max_column_loops,
                    )
                ):
                    assemble_feasible(trial, choice)
            except PlanningError:
                # A helper may exceed the search or the combined execution budget.
                continue
            graph = trial
        return graph

    def residuals(self, roots):
        """Plan missing component actions in the same graph as the checked solve."""
        checks = {}
        for index, (root, values) in enumerate(roots):
            if root.query not in (Apply, LeastSquares) or not self.candidates.get(root):
                continue
            query = make_query(root, values)
            lsq = isinstance(query, LeastSquares)
            a = query.operator if lsq else operators.coefficient(query.operator)
            if a is None:
                continue
            if isinstance(query.vector, Operator):
                goal, _ = answer_call(RightHandSideEntries(operator=query.vector), self.backend)
                if not self.expand(goal):
                    if not self.complete:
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
                (
                    type(part).matvec is Operator.matvec
                    and type(part)._apply_parts is Operator._apply_parts
                )
                or isinstance(part, TensorNetwork)
                for part in operators.operators_in(a)
            ):
                continue
            dtype = self.context.descriptions(query)[0][1]
            columns = (
                action_shape(query.operator, query.vector)[1] if not lsq else query.vector.shape[1:]
            )
            for adjoint in (False, True) if lsq and query.rtol is None else (False,):
                coeff = a.H if adjoint else a
                rhs = Value((coeff.shape[1], *columns), dtype)
                goal, _ = answer_call(ResidualAction(operator=coeff, vector=rhs), self.backend)
                if not self.expand(goal):
                    if not self.complete:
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
            if isinstance(argument, InputSlot):
                params.append(Value(argument.shape, argument.dtype, repeats=argument.repeats))
            elif isinstance(argument, InputLayout):
                params.extend(
                    Value(s.shape, s.dtype, repeats=s.repeats) for s in input_slots(argument)
                )
        params = tuple(params)
        query = make_query(goal, params)

        def answers(query):
            candidates = tuple(self._answer_with_method(goal, params, query))
            if (
                not candidates
                and query.method is None
                and any(
                    isinstance(part, Factored) for part in operators.operators_in(query.operator)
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
        query, statuses = split_guards(query)
        structured_query = query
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
                        code for op in operators.operators_in(rhs) for code in op._stored_statuses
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

        def trials(
            rule,
            current,
            rewrites=(),
            prefix=(),
            holes=(),
            factory=None,
            *,
            from_saved_form=False,
            rewrite_statuses=(),
            structured_rhs=False,
        ):
            result_shape = None if structured_rhs else flat_shape
            if not structured_rhs and isinstance(current, (Apply, QuadraticForm)):
                # A matrix rewrite can expose a tensor cut whose (n, 1)
                # domain coincides with a single flat RHS column. Trace the
                # column as a vector and restore the caller's axes at the goal.
                sig = action_signature(current.operator)
                rhs = current.vector
                if (
                    sig is not None
                    and len(sig.inputs) > 1
                    and rhs.shape == sig.inputs.shape
                    and rhs.shape == (current.operator.shape[1], 1)
                ):
                    with self.builder(params) as align:
                        current = replace(current, vector=rhs.reshape((rhs.shape[0],)))
                    prefix = (*prefix, *align.body)
                    result_shape = (
                        (current.operator.shape[0],) if isinstance(current, Apply) else ()
                    )
            _, domain = _signature(rule)
            subject = current if isinstance(current, domain) else current.operator
            if not self._matches(rule, subject):
                return
            args = (
                goal,
                rule,
                subject,
                current,
                rewrites,
                params,
                prefix if structured_rhs else (*layout, *prefix),
                holes if structured_rhs else (*layout_holes, *holes),
                factory,
            )
            if rule.choices is None:
                if self._promises(goal, rule, current.operator):
                    yield from self._trials(
                        *args,
                        settings=settings,
                        from_saved_form=from_saved_form,
                        statuses=(*statuses, *rewrite_statuses),
                        flat_shape=result_shape,
                    )
                return
            refusals = self.refusals[goal]
            for index, (label, value) in enumerate(
                self._choices(rule, current.operator, query=current)
            ):
                start = len(refusals)
                if self._promises(goal, rule, current.operator):
                    yield from self._trials(
                        *args,
                        choice_label=label,
                        choice_index=index,
                        choice=value,
                        settings=settings,
                        from_saved_form=from_saved_form,
                        statuses=(*statuses, *rewrite_statuses),
                        flat_shape=result_shape,
                    )
                refusals[start:] = [replace(r, choice_label=label) for r in refusals[start:]]

        if isinstance(query, ResidualAction):
            yield from trials(original_action, query)
            for rule in self.rules.reductions_for(ResidualAction):
                if ResidualAction in rule.query_types:
                    yield from trials(rule, query)
            return

        method_kind = type(query.method) if query.method is not None else None
        reductions = []
        for rule in self.rules.reductions_for(type(query)):
            if rule.structured_rhs:
                if (
                    isinstance(structured_query, (Apply, QuadraticForm))
                    and isinstance(structured_query.vector, Operator)
                    and rule.method in (Method, method_kind)
                ):
                    yield from trials(rule, structured_query, structured_rhs=True)
            elif rule.method is Method and query.method is not None:
                for op, path in self._equivalents(query.operator):
                    current, codes = (
                        split_guards(replace(query, operator=op))
                        if op is not query.operator
                        else (query, ())
                    )
                    yield from trials(rule, current, path, rewrite_statuses=codes)
            elif rule.method in (Method, method_kind):
                reductions.append(rule)
        if not reductions:
            return
        prefix_builder = self.builder(params)
        factory_choice = None
        matrix = query.operator
        system = isinstance(query, Apply) and getattr(query.method, "_solves_system", False)
        if system:
            with prefix_builder:
                matrix = operators.coefficient(query.operator)
                if matrix is None:
                    rows, cols = query.operator.shape
                    exact = int(rows) == int(cols) and not any(
                        isinstance(part, Inverse)
                        for part in operators.operators_in(inv(query.operator))
                    )
                    reason = (
                        "the inverse is exact here; the named method has nothing to solve"
                        if exact
                        else "the method requires a solve"
                    )
                    self.refusals[goal].append(Refusal(goal, None, reason))
                    return
        setting = getattr(query.method, "preconditioner", None)
        if setting is not None and not isinstance(setting, Operator):
            try:
                with prefix_builder:
                    prepared, factory_choice = self._preconditioner(
                        matrix, query.method, prefix_builder
                    )
                query = replace(query, method=replace(query.method, preconditioner=prepared))
            except Unsupported as exc:
                self.refusals[goal].append(Refusal(goal, None, str(exc)))
                return
        expressions = (
            self._expressions(goal, matrix, original=original)
            if query.method is None
            else ((op, path, (), False) for op, path in self._equivalents(matrix))
        )
        for operator, rewrites, prefix, from_saved_form in expressions:
            rewritten, codes = split_guards(replace(query, operator=operator))
            operator = rewritten.operator
            # A reduction may take either the operator or the whole query.
            matching = frozenset(self.rules.reductions_for(type(query), type(operator)))
            matching |= frozenset(self.rules.reductions_for(type(query), type(query)))
            routes = (
                candidate
                for rule in reductions
                if rule in matching
                for candidate in trials(
                    rule,
                    rewritten,
                    rewrites,
                    (*prefix_builder.body, *prefix),
                    prefix_builder.holes,
                    factory_choice,
                    from_saved_form=from_saved_form,
                    rewrite_statuses=codes,
                )
            )
            yield from self._after_rewrites(goal, rewrites, routes)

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
        return self.placeholders[goal] if producer is None else producer.result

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
        size, dtype = diagonal(a).output_spec(frozenset())
        leaf = operators.Diagonal if goal.shape == forms.diagonal else Dense
        if goal.shape == working_dense:
            dtype = working_precision(a)
        entries = Value(
            a.shape if leaf is Dense else size, self.context.dtype(dtype), repeats=repeats
        )
        return leaf(entries, properties=a.properties)

    def _form_options(self, goal, producers):
        if not producers:
            return
        if goal in self.placeholders:
            yield goal, None
        else:
            for producer in producers:
                yield goal, producer

    def _oversized(self, owner, rule, a, shape):
        if shape not in (forms.dense, working_dense) or isinstance(a, Dense):
            return False
        n = prod(map(int, a.shape))
        if n <= self.dense_entry_limit:
            return False
        why = (
            f"forming the matrix needs {n:,} entries; "
            f"Limits.max_dense_entries is {self.dense_entry_limit:,}"
        )
        self.refusals[owner].append(Refusal(owner, rule, why, entries=n))
        return True

    def _request(self, owner, rule, request):
        if isinstance(request.operators, FormRequest):
            for chain in self._request(owner, rule, request.operators):
                outer = FormRequest(self._form_template(chain[-1]), request.shape)
                for result in self._request(owner, rule, outer):
                    yield (*chain, *result)
            return
        a = request.operators
        if self._oversized(owner, rule, a, request.shape):
            return
        source = operand(a, self.backend)
        goal = Form(source, request.shape)
        producers = self.expand(goal)
        if not producers:
            reason = f"needs {request.shape.description}"
            self.refusals[owner].append(Refusal(owner, rule, reason, need=goal))
            return
        for pair in self._form_options(goal, producers):
            yield (pair,)

    def _producers(self, owner, rule, operator):
        if rule.forms is None:
            yield (), ()
            return
        kwargs = {"shape": owner.shape} if isinstance(rule.gives, tuple) else {}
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

    def _trials(
        self,
        goal,
        rule,
        subject,
        query,
        rewrites,
        params,
        prefix,
        prefix_holes=(),
        factory=None,
        *,
        choice_label=None,
        choice_index=0,
        choice=None,
        settings=None,
        from_saved_form=False,
        statuses=(),
        flat_shape=None,
    ):
        operator = query.operator if query is not None else subject
        source = None
        names, _ = _signature(rule)
        for requests, chains in self._producers(goal, rule, operator):
            forms = tuple(pair for chain in chains for pair in chain)
            inputs = [subject]
            if rule.forms is not None:
                inputs.append(tuple(self._form_template(chain[-1]) for chain in chains))
            args = {}
            if query is not None and not isinstance(subject, Query):
                supplied = ("requests", "choice") if rule.choices is not None else ("requests",)
                args = {n: getattr(query, n) for n in names[len(inputs) :] if n not in supplied}
            if rule.choices is not None:
                args["choice"] = choice
            if "requests" in names:
                args["requests"] = requests
            builder = self.builder(params)
            try:
                with builder:
                    result = verify_promises(operator, rule.body(*inputs, **args))
                    if (template := self.placeholders.get(goal)) is not None:
                        result = _in_entry_template(result, template, rule.name)
                    if query is not None:
                        if goal not in self.schemas:
                            self.schemas[goal] = builder.descriptions(make_query(goal, params))
                        expected = self.schemas[goal]
                        parts = result if isinstance(result, tuple) else (result,)
                        # An exact integral answer is cast to the floating or complex
                        # dtype its query declares; any other mismatch is a faulty rule.
                        if from_saved_form:
                            rewritten_expected = builder.descriptions(query)
                            if len(parts) == len(rewritten_expected):
                                parts = tuple(
                                    astype(v, dtype=dtype)
                                    if v.dtype.kind in "biu" and dtype.kind in "fc"
                                    else v
                                    for v, (_, dtype) in zip(parts, rewritten_expected, strict=True)
                                )
                            actual_rewritten = tuple((v.shape, v.dtype) for v in parts)
                            if actual_rewritten != rewritten_expected:
                                raise ValueError(
                                    f"{rule.name} returned {actual_rewritten}; "
                                    f"expected {rewritten_expected}"
                                )
                            if len(parts) == len(expected):
                                parts = tuple(
                                    as_original(v, dtype)
                                    for v, (_, dtype) in zip(parts, expected, strict=True)
                                )
                                result = parts if isinstance(result, tuple) else parts[0]
                        elif len(parts) == len(expected):
                            parts = tuple(
                                astype(v, dtype=dtype)
                                if v.dtype.kind in "biu" and dtype.kind in "fc"
                                else v
                                for v, (_, dtype) in zip(parts, expected, strict=True)
                            )
                            result = parts if isinstance(result, tuple) else parts[0]
                        source_shape = flat_shape
                        if rewrites and isinstance(query, TensorEntries):
                            source_shape = operator.tensor_shape
                        elif rewrites and isinstance(query, (Apply, QuadraticForm)):
                            source_shape = builder.descriptions(query)[0][0]
                        if (
                            source_shape is not None
                            and len(parts) == 1
                            and parts[0].shape == source_shape
                            and parts[0].shape != expected[0][0]
                        ):
                            result = kernels.reshape(parts[0], shape=expected[0][0])
                            parts = (result,)
                        actual = tuple((v.shape, v.dtype) for v in parts)
                        if actual != expected:
                            raise ValueError(f"{rule.name} returned {actual}; expected {expected}")
                        if statuses:
                            parts = tuple(guard(v, *statuses) for v in parts)
                            result = parts if isinstance(result, tuple) else parts[0]
                        result = builder.result(result, tuple(builder.diagnostics.items()))
            except Unsupported as exc:
                reason = str(exc)
                option = (
                    f"pass key=... for approximate {type(query).__name__} ({reason})"
                    if settings is not None and reason.startswith("pass key=")
                    else None
                )
                self.refusals[goal].append(Refusal(goal, rule, option or reason, option=option))
                continue
            if query is None:
                values = operand(result, self.backend).values
                checks = ()
            else:
                values = result.value if isinstance(result.value, tuple) else (result.value,)
                checks = (
                    result.status,
                    *(v for _, v in result.diagnostics),
                    *builder.held.values(),
                )
                if builder.norm_direction is not None:
                    direction = builder.norm_direction
                    if not isinstance(query, LeastSquares) or (
                        direction.shape,
                        direction.dtype,
                    ) != (values[0].shape, values[0].dtype):
                        raise ValueError(
                            f"{rule.name}: a norm witness must match the least-squares "
                            "solution shape and dtype"
                        )
                    checks += (direction,)
            holes = tuple(
                (*answer_call(smaller, self.backend), output, columns, times)
                for smaller, output, columns, times in (*prefix_holes, *builder.holes)
            )
            args = tuple(v for _, actuals, *_ in holes for v in actuals)
            args += tuple(v for form, _ in forms for v in form.operators.values)
            traced = (*prefix, *builder.body)
            if self.prune_column_loops and any(
                ins.op == "map" and dict(ins.static).get("column_loop", False)
                for ins in _instructions(traced)
            ):
                body, *_ = fragment(
                    traced, values, args, checks, self.default_dtype, self.limits.cost_model
                )
                if any(
                    ins.op == "map" and dict(ins.static).get("column_loop", False)
                    for ins in _instructions(body)
                ):
                    self.skipped_column_loops = True
                    continue
            for need, *_ in holes:
                if not self.expand(need):
                    self.refusals[goal].append(
                        Refusal(goal, rule, f"needs {query_name(need.query)}(…)", need=need)
                    )
                    break
            else:
                body, work, size, seconds = fragment(
                    traced, values, args, checks, self.default_dtype, self.limits.cost_model
                )
                unavailable = next(
                    (ins.op for ins in _instructions(body) if ins.op not in self.available), None
                )
                if unavailable:
                    reason = f"missing kernel {unavailable} on the {self.backend} backend"
                    self.refusals[goal].append(
                        Refusal(goal, rule, reason, missing_kernel=unavailable)
                    )
                    continue
                if reason := _kernel_requirement(body, by_name(self.backend)):
                    self.refusals[goal].append(Refusal(goal, rule, reason, option=reason))
                    continue
                if self.varied:
                    moving, _ = variation(prefix, self.varied)
                    for form, producer in forms:
                        if not moving.isdisjoint(form.operators.values):
                            template = producer.result if producer else self.placeholders[form]
                            moving.update(operand(template, self.backend).values)
                    _, forbidden = variation(body, moving)
                    if forbidden:
                        why = "varied inputs reach " + ", ".join(sorted(forbidden))
                        self.refusals[goal].append(Refusal(goal, rule, why))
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
                    if query is not None
                    and self.verify_residuals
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
                    params,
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
                    settings=settings,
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
            path, intrinsic = self.egraph.property_evidence(op, prop)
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
            out for ins in _instructions(body) if ins.op == "verify" for out in ins.outputs
        }
        prior = chain.from_iterable(step.certificates for step in rewrites)
        return tuple(
            dict.fromkeys(
                (operand(a, self.backend), p)
                for a, p, status in chain(prior, certificates)
                if status in live_statuses
            )
        )
