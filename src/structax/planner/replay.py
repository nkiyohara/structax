"""Trace the rules of selected candidates again and compare their instructions.

A saved plan stores the body of each candidate next to the operator that its rule was
applied to. The rule itself is installed code. A new trace gives every static option,
index vector and operand order that the body must have, without reading the saved body.
"""

from contextlib import suppress
from dataclasses import replace

from ..errors import Declined, PlanningError, Unsupported
from ..fields import literal_key
from ..ir import Output, Region, Value
from ..ir.layout import bind_tree_occurrences
from ..methods import Method
from ..operators import operators_in, same
from ..queries import Apply, QuadraticForm, promoted_working_dtype
from ..rules import forms, infer
from ..rules.forms import FormRequest, working_dense
from .goals import Answer, Form, answer_call, make_query, operand, query_leaves, uses_auto_method
from .internal_queries import JointQuery
from .matching import AnswerBoundary, RuleMatch, rule_signature
from .search import SearchPolicy, _forms_use_independence, _Search, split_guards
from .share import discover
from .structure import bind_inputs


def _parts(value):
    return value if isinstance(value, tuple) else (value,)


def _question(goal):
    """The fields of an answer goal that do not name arrays."""
    method = None if goal.method is None else goal.method.structure
    return goal.query, goal.operator.structure, method, goal.arguments


def _definitions(body):
    """The instruction and output position of every value, also inside regions."""
    table, pending = {}, [body]
    while pending:
        for ins in pending.pop():
            table.update((v, (ins, i)) for i, v in enumerate(ins.outputs))
            pending.extend(part.body for part in ins.inputs if isinstance(part, Region))
    return table


def _same_trace(saved, traced):
    """Compare two fragments from their results, up to the names of their values."""
    (body, holes, result), (new_body, new_holes, new_result) = saved, traced
    if len(holes) != len(new_holes):
        return False
    names: dict[Value, Value] = {}
    pending: list[tuple[Value, Value]] = []

    def pair(left, right):
        pending.extend(zip(left, right))
        return len(left) == len(right)

    for (goal, args, answer, *_), (new_goal, new_args, new_answer, *_) in zip(holes, new_holes):
        # The arguments hold the arrays of the operator and of the method. A call that
        # a shared batch answers also passes the arguments of the other queries.
        own = args if goal.variant is None else args[: len(new_args)]
        if _question(goal) != _question(new_goal) or not pair(own, new_args):
            return False
        names.update(zip(_parts(new_answer), _parts(answer), strict=True))

    if isinstance(new_result, Output):
        shape, new_shape = (
            (isinstance(r.value, tuple), [name for name, _ in r.diagnostics])
            for r in (result, new_result)
        )
        leaves, new_leaves = tuple(result.leaves()), tuple(new_result.leaves())
        if shape != new_shape or not pair(leaves, new_leaves):
            return False
    else:
        try:
            bindings = bind_tree_occurrences(new_result, result)
        except ValueError:
            return False
        pending.extend((value, formal) for formal, value in bindings.items())

    left, right = _definitions(body), _definitions(new_body)
    while pending:
        value, new_value = pending.pop()
        if new_value in names:
            if names[new_value] is not value:
                return False
            continue
        names[new_value] = value
        if new_value not in right:
            # An array of the operator, of a form or of the query is the same saved value.
            if value is not new_value:
                return False
            continue
        if value not in left:
            return False
        (ins, i), (new, j) = left[value], right[new_value]
        if (
            (ins.op, i) != (new.op, j)
            or literal_key(ins.static) != literal_key(new.static)
            or len(ins.inputs) != len(new.inputs)
        ):
            return False
        for part, new_part in zip(ins.inputs, new.inputs):
            if type(part) is not type(new_part):
                return False
            if isinstance(part, Value):
                pending.append((part, new_part))
                continue
            names.update(zip(new_part.params, part.params, strict=True))
            if not pair((*part.results, part.status), (*new_part.results, new_part.status)):
                return False
    return True


class Replay(_Search):
    """The tracing half of a search. Properties follow from the operators alone."""

    __slots__ = ("graph", "memo")

    def __init__(self, graph):
        sizes = (max(map(int, goal.operator.read().shape)) for goal, _ in graph.roots)
        super().__init__(
            graph.rules,
            graph.limits,
            graph.inputs,
            graph.structure.backend,
            (),
            graph.default_dtype,
            policy=SearchPolicy(graph.verify_residuals, defer_rewrites=True),
            shared=discover(graph.roots),
            dense_entry_limit=graph.limits.dense_entry_limit(
                graph.inputs, dimension=max(sizes, default=0)
            ),
        )
        self.graph = graph
        self.memo: dict = {}

    def properties(self, operator):
        return infer(operator, self.rules, memo=self.memo)

    def asks(self, structure):
        """Whether the roots of the graph are the queries of this structure."""
        # Goals use the working precision, and the arguments of a root the public inputs.
        public = {}
        for v in self.graph.inputs:
            dtype = v.dtype
            if getattr(dtype, "kind", None) in ("f", "c"):
                dtype = promoted_working_dtype(dtype, self.limits.working_dtype)
            public[replace(v, dtype=dtype)] = v
        queries = tuple(query_leaves(bind_inputs(structure, tuple(public))))
        if len(queries) != len(self.graph.roots):
            return False
        for query, (goal, args) in zip(queries, self.graph.roots):
            expected, values = answer_call(query, self.backend)
            # A shared batch appends its own arguments to those of the query.
            given = tuple(public[v] for v in values)
            if _question(goal) != _question(expected) or args[: len(given)] != given:
                return False
        return True

    def gives(self, candidate):
        """Whether the rule of a candidate gives its saved body on its saved operator.

        Return None for a body that no single trace defines: a joint answer to several
        queries, or an iteration whose preconditioner was chosen by trial plans.
        """
        goal = candidate.goal
        if isinstance(goal, Answer):
            tried = goal.method is not None and candidate.preconditioner is not None
            if tried or goal.query is JointQuery:
                return None
        if candidate.rule is None:
            return self._reads(candidate)
        saved = candidate.body, candidate.holes, candidate.result
        traces = self._answers if isinstance(goal, Answer) else self._factors
        try:
            with self.builder(self.inputs):
                return self._rewrites(candidate) and any(
                    _same_trace(saved, traced) for traced in traces(candidate)
                )
        except (PlanningError, Unsupported):
            return False

    def _reads(self, candidate):
        """A candidate without a rule only passes on a form or an operator."""
        goal = candidate.goal
        if isinstance(goal, Answer):
            return None if not candidate.body else False
        if goal.shape.element is not None:
            return None if not candidate.body else False
        if candidate.forms:
            ((need, _),) = candidate.forms
            if candidate.body or need.operators != candidate.operator:
                return False
            source = self._form_template(candidate.forms[0])
        elif goal in self.graph.placeholders and candidate.rewrites:
            return None if not candidate.body else False
        else:
            source = candidate.operator.read()
        return same(candidate.result, source) and self._rewrites(candidate)

    def _form_template(self, pair):
        goal, producer = pair
        return self.graph.placeholders[goal] if producer is None else producer.result

    def _rewrites(self, candidate):
        """Whether the rewrites that built new arrays give the instructions before the rule."""
        subject = candidate.operator
        given = candidate.goal.operators if isinstance(candidate.goal, Form) else None
        if not candidate.rewrites:
            return given is None or subject == given
        left = _definitions(candidate.body)
        derived = set()
        for step in candidate.rewrites:
            arrays = operand(step.result, self.backend).values
            if derived.issuperset(v for v in arrays if v in left):
                continue
            args = {}
            if step.label is not None:
                args["choice"] = self._choices(step.rule, step.source)[step.choice_index][1]
            # A later decline leaves earlier yielded alternatives available.
            results: list = []
            with self.builder() as builder, suppress(Declined):
                results.extend(step.rule.invoke(step.source, **args))
            saved = candidate.body, (), step.result
            if not any(_same_trace(saved, (tuple(builder.body), (), result)) for result in results):
                return False
            derived.update(arrays)
        return derived.issuperset(v for v in subject.values if v in left)

    def _factors(self, candidate):
        goal = candidate.goal
        shared = goal.shape in (forms.dense, working_dense, forms.diagonal)
        match = RuleMatch(
            goal,
            candidate.rule,
            candidate.operator.read(),
            candidate.rewrites,
            candidate.params,
            (),
        )
        template = self.graph.placeholders.get(goal) if shared else None
        yield from self._traces(candidate, match, template)

    def _answers(self, candidate):
        """One trace for each layout in which the search can present the query."""
        goal, rule, params = candidate.goal, candidate.rule, candidate.params
        query = make_query(goal, params, selected=False)
        if uses_auto_method(goal):
            settings = candidate.settings
            query = replace(query, method=None if settings is None else settings.read())
        structured, statuses = split_guards(query)
        route = self._answer_layout(goal, params, structured, statuses)
        if rule.structured_rhs and isinstance(structured, (Apply, QuadraticForm)):
            route = replace(route, query=structured, prefix=(), holes=(), flat_shape=None)
        elif rule.method is not Method and query.method is not None:
            prepared = self._prepare_method(route)
            if prepared is None:
                return
            matrix, route = prepared
            route = replace(route, query=replace(route.query, operator=matrix))
        operator = candidate.operator.read()
        held = any(
            getattr(part, "retained_factor", None) is not None
            for part in operators_in(query.operator)
        )
        # An iteration can apply an equal sum with its literal weights collected.
        if not candidate.rewrites and not held and query.method is None:
            if not same(route.query.operator, operator):
                return
        route = replace(route, query=replace(route.query, operator=operator))
        if not rule.structured_rhs:
            route = self._align_column(route)
        _, domain = rule_signature(rule)
        subject = route.query if isinstance(route.query, domain) else operator
        for from_saved_form in (False, True) if held else (False,):
            boundary = AnswerBoundary(
                route.query, route.statuses, route.flat_shape, from_saved_form
            )
            match = RuleMatch(
                goal,
                rule,
                subject,
                candidate.rewrites,
                params,
                route.prefix,
                route.holes,
                boundary=boundary,
            )
            yield from self._traces(candidate, match, None)

    def _traces(self, candidate, match, template):
        rule, operator = match.rule, match.operator
        choice = None
        if rule.choices is not None:
            query = match.boundary.query if match.boundary else None
            choice = self._choices(rule, operator, query=query)[candidate.choice_index][1]
        for requests, inputs in self._inputs(candidate, operator):
            builder = self.builder(match.params)
            with builder:
                result = match.trace(builder, inputs, requests, choice, template, {})
            holes = tuple(
                (*answer_call(smaller, self.backend), *rest)
                for smaller, *rest in (*match.prefix_holes, *builder.holes)
            )
            yield (*match.prefix, *builder.body), holes, result

    def _inputs(self, candidate, operator):
        """The requests of the rule for exactly the forms of this candidate."""
        rule = candidate.rule
        if rule.forms is None:
            yield (), ()
            return
        kwargs = {"shape": candidate.goal.shape} if isinstance(rule.gives, tuple) else {}
        settings = [kwargs]
        if _forms_use_independence(rule):
            settings = [{**kwargs, "independent": flag} for flag in (True, False)]
        for kwargs in settings:
            groups = tuple(rule.forms(operator, **kwargs))
            single = not groups or isinstance(groups[0], FormRequest)
            for option in (groups,) if single else groups:
                pairs = list(candidate.forms)
                inputs = tuple(self._take(request, pairs) for request in option)
                if not pairs and None not in inputs:
                    yield tuple(option), inputs

    def _take(self, request, pairs):
        """The form that answers a request, after the forms that its operand comes from."""
        source = request.operators
        if isinstance(source, FormRequest):
            source = self._take(source, pairs)
            if source is None:
                return None
        if not pairs or pairs[0][0] != Form(operand(source, self.backend), request.shape):
            return None
        return self._form_template(pairs.pop(0))
