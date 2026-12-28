"""What the two directions of differentiation share.

A derivative or tangent rule runs with the forms of the forward plan held fixed, so
that it reuses the plan's factors and never differentiates them; a rule declared with
`differentiates_forms=True` instead recomputes its forms from the varied inputs, through the
same producer the forward plan selected. `Held` gives those forms.

What a rule asks is then planned by the same search, extraction and assembly as any
query, with the varied inputs marked so that no factorization or iteration is chosen
on them; `plan_asked` does that. `pullback` and `forward` both use this module, and
neither depends on the other.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from inspect import signature
from threading import RLock
from types import MappingProxyType

from .. import kernels
from ..algebra import TensorNetwork, TensorNode
from ..calculus.derivatives import (
    has_nested_action,
    operator_variation,
    preserves_whole_factor,
)
from ..errors import SearchBudgetExceeded, Unsupported
from ..fields import (
    PyTreeNode,
    array_leaves,
    dataclass_fields,
    map_container,
    map_leaves,
    map_nodes,
)
from ..ir import ask
from ..ir.trace import live, variation
from ..operators import (
    Operator,
    inv,
    inverse_operand,
    operators_in,
)
from ..operators.expressions import raw_inverse, retain_factor
from ..queries import (
    Eigenvalues,
    LeastSquares,
    LogPDet,
    ScalarExpression,
    SingularValues,
    dense_entries,
    entry_dtype,
)
from ..rules import forms
from .assemble import Fragments, components
from .extract import select
from .goals import Form, Operand, answer_call, make_query, operand, uses_auto_method
from .internal_queries import RightHandSideEntries
from .scalar import combine, cotangents
from .search import search, split_guards
from .structure import bind_inputs, separate_inputs


def differentiable(value):
    """Whether this input or result component has a floating or complex tangent space;
    an integer or bool one is held fixed and gets no tangent or cotangent."""
    return getattr(value.dtype, "kind", None) in ("f", "c")


def _rebuild(node, updates):
    """Rebind a structural node without running constructor simplifications."""
    if all(getattr(node, name) is value for name, value in updates.items()):
        return node
    result = object.__new__(type(node))
    for field in dataclass_fields(type(node)):
        object.__setattr__(result, field.name, updates.get(field.name, getattr(node, field.name)))
    return result


def without_promises(expression):
    """Keep the expression and its occurrence order while clearing its primal promises."""
    if isinstance(expression, Operator) and (
        expression.retained_factor is not None or expression.guarded_source is not None
    ):
        return without_promises(expression.operator)
    if isinstance(expression, PyTreeNode):
        updates = {
            field.name: without_promises(getattr(expression, field.name))
            for field in dataclass_fields(type(expression))
            if not field.metadata.get("static")
        }
        if isinstance(expression, (Operator, TensorNode)) and expression.properties:
            updates["properties"] = frozenset()
        return _rebuild(expression, updates)
    if isinstance(expression, (tuple, list, Mapping)):
        return map_container(expression, lambda _, value: without_promises(value))
    return expression


def rhs_entries(vector):
    """Read a structured right-hand side in the coordinates of an array argument."""
    if isinstance(vector, Operator):
        return ask(RightHandSideEntries(operator=vector))
    return vector


def rhs_entry_variation(fixed, varied):
    """Read the linearized matrix entries of an operator-valued RHS."""
    if has_nested_action(varied):
        basis = kernels.eye(n=varied.shape[1], dtype=entry_dtype(varied))
        return operator_variation(fixed, varied, basis)
    return ask(dense_entries(varied))


def finish_derivatives(builder, values, primals):
    """A derivative has the primal query's status scope, including after a change of basis."""
    outputs = []
    for value, primal in zip(values, primals, strict=True):
        parts = tuple(builder.boundary(v, bool(primal.status.shape)) for v in components(value))
        outputs.append(parts if isinstance(value, tuple) else parts[0])
    return builder.finish(outputs)


class Held:
    """The forms selected by the forward plan, held fixed in derivative queries or
    recomputed from the same selected producer."""

    def __init__(self, assembled):
        self.graph = assembled.graph
        self.choice = assembled.choice
        self._lock = RLock()
        count = len(self.graph.roots)
        self.forms = {
            form: (structure, tuple(i - count for i in positions))
            for form, (structure, positions) in assembled.forms.items()
        }
        self.retained = tuple(
            {
                path: (candidate, {name: i - count for name, i in indices.items()})
                for path, (candidate, indices) in group.items()
            }
            for group in assembled.held
        )

    def expression(self, root, held, leaf, value, bar=None):
        """Apply the chain rule to the written query, independent of primal pricing."""

        def visit(goal, args, path, primal, seed):
            if goal.query is not ScalarExpression:
                return leaf(goal, args, path, primal, seed)
            query = make_query(goal, args)
            _, indices = self.retained[root][path]
            seeds = (None,) * len(query.children) if seed is None else cotangents(query, seed)
            terms = []
            for i, child in enumerate(query.children):
                subgoal, actuals = answer_call(child, self.graph.structure.backend)
                if subgoal in self.choice and uses_auto_method(subgoal):
                    subgoal = replace(subgoal, selected=self.choice[subgoal])
                # The determinant identity omits both magnitudes. Jacobi's
                # formula depends only on the operators, never the magnitudes.
                child_value = held[indices[str(i)]] if indices else None
                terms.append(visit(subgoal, actuals, (*path, i), child_value, seeds[i]))
            if seed is None:
                return combine(query, terms, tangent=True)
            return sum(terms[1:], terms[0])

        return visit(*self.graph.roots[root], (), value, bar)

    def differential(self, kind, query, root, path=()):
        candidate, _ = self.retained[root].get(path, (None, {}))
        return self.graph.rules.differential(
            kind, query, producer=candidate.rule if candidate else None
        )

    def invoke(
        self, rule, query, fixed, arguments, held, root, path=(), *, rules_used=None, direction=None
    ):
        """Run the selected differential with the residuals of this call on these inputs."""
        if rules_used is not None:
            rules_used[root, path] = rule
        parameters = signature(rule.body).parameters
        extra = {}
        if direction is not None:
            if query.method is not None:
                # Plans refuse a non-exact estimator before reaching a rule. An exact
                # named method has no mixed variation of its own either.
                raise Unsupported(
                    f"second derivatives of a plan are unsupported for {rule.name} with "
                    f"{query.method.describe()}: a named method has no mixed variation"
                )
            if "direction" not in parameters or rule.via:
                raise Unsupported(
                    f"second derivatives of a plan require a mixed variation for {rule.name}"
                )
            extra["direction"] = direction
        if "original" in parameters:
            # InputLayout-specific differentials need the defining storage even
            # when another root has retained a whole-operator factorization.
            extra["original"] = query
        if "rules" in parameters:
            extra["rules"] = self.graph.rules
        if "held" in parameters:
            _, indices = self.retained[root].get(path, (None, {}))
            extra["held"] = MappingProxyType({name: held[i] for name, i in indices.items()})
        if rule.via is not None:

            def delegate(*args):
                child = rule.via(query)
                if child is None:
                    raise Unsupported(f"{rule.name} did not declare a child for this query")
                child_path = (*path, rule)
                selected = self.differential(rule.kind, child, root, child_path)
                if selected.differentiates_forms:
                    raise Unsupported(f"{selected.name} must recompute its own forward forms")
                producer, _ = self.retained[root].get(child_path, (None, {}))
                # A whole-operator form created by the parent is not an input to its child.
                uses_whole = producer is not None and any(
                    form.operators == producer.goal.operator for form, _ in producer.forms
                )
                view = child if fixed is query else rule.via(fixed)
                fixed_child = (
                    view if selected.via else self.query(view, held, uses_whole=uses_whole)
                )
                return self.invoke(
                    selected,
                    child,
                    fixed_child,
                    args,
                    held,
                    root,
                    child_path,
                    rules_used=rules_used,
                )

            extra["delegate"] = delegate
        return rule.body(fixed, *arguments, **extra)

    @cached_property
    def egraph(self):
        """Derivative views never intern terms in a cached forward plan."""
        original = self.graph.operator_egraph
        return original.lookup_index() if original is not None and self.forms else None

    @cached_property
    def _exact_forms(self):
        return {form.operators: saved for form, saved in self.forms.items()}

    @cached_property
    def _class_forms(self):
        """Index the primal's final retained form for each class and requested shape."""
        entries = tuple(
            (self.egraph.add(form.operators.read()), form.shape, saved)
            for form, saved in self.forms.items()
            if isinstance(form.operators.structure.tree, Operator)
        )
        classes = {}
        for root, shape, saved in entries:
            root = self.egraph.find(root)
            classes.setdefault(shape, {})[root] = saved
            classes.setdefault(None, {})[root] = saved
        return classes

    def _saved(self, operator, shape):
        subject = operand(operator, self.graph.structure.backend)
        if shape is None:
            return self._exact_forms.get(subject)
        saved = self.forms.get(Form(subject, shape))
        return saved if saved is not None else self._class_saved(operator, shape)

    def _class_saved(self, operator, shape=None):
        with self._lock:
            return self._lookup_class(operator, shape)

    def _lookup_class(self, operator, shape):
        if self.egraph is None or not self.forms:
            return None
        classes = self._class_forms.get(shape)
        if not classes:
            return None
        root = self.egraph.add(operator)
        saved = classes.get(root)
        if saved is not None:
            return saved
        # Interning the requested view can merge previously indexed classes.
        return next(
            (
                value
                for source, value in reversed(classes.items())
                if self.egraph.find(source) == root
            ),
            None,
        )

    def _fixed(self, operator, held, shape=None, *, preserve=False):
        """Bind primal leaves and the selected factors without varying those factors.

        A shape request normally returns that form directly for spectral rules.
        Composed variations additionally need the defining expression, so their
        shape requests set ``preserve`` and carry both through ``Factored``.
        """
        if isinstance(operator, tuple):
            return tuple(self._fixed(v, held) for v in operator)
        if not isinstance(operator, Operator):
            return self._fixed_parts(operator, held)
        if getattr(operator, "variation_basis", None) == "spectral" and shape is None:
            base = operator.operand
            fixed = self._fixed(base, held, forms.eigen, preserve=True)
            source = (
                fixed.factorization
                if getattr(fixed, "retained_factor", None) is not None
                else fixed
            )
            if forms.eigen.parts(source) is None:
                fixed = self._fixed(base, held, forms.schur, preserve=True)
            return replace(operator, operand=fixed)
        if operator.variation_basis == "singular" and shape is None:
            return replace(
                operator,
                operand=self._fixed(operator.operand, held, forms.isometric, preserve=True),
            )
        if shape is None and has_nested_action(operator):
            return self._fixed_parts(operator, held)
        # Prefer the final form over matrices formed only to build it.
        saved = self._saved(operator, shape)
        orientation = None
        if saved is None and shape in (forms.eigen, forms.schur, forms.isometric):
            # A cyclic contraction may have retained the factors of Aᴴ instead
            # of A. These describe the same fixed coefficient after orientation.
            for orient in (lambda a: a.H, lambda a: a.T, lambda a: a.T.H):
                saved = self._saved(orient(operator), shape)
                if saved is not None:
                    orientation = orient
                    break
        if saved is not None:
            structure, positions = saved
            form = bind_inputs(structure, tuple(held[i] for i in positions))
            if orientation is not None:
                form = orientation(form)
            if preserve and has_nested_action(operator):
                # Keep the defining expression for its variation, and its held form
                # for solves. Replacing the whole expression loses inner coefficients.
                return retain_factor(
                    self._fixed(operator, held),
                    form,
                    kernels.constant(value=0, dtype="int32"),
                    properties=operator.properties,
                )
            if shape is None and preserves_whole_factor(operator):
                # A saved form replacing a whole Product (e.g. LU of A @ B @ C)
                # stays wrapped in Factored so callers do not mistake the
                # factorization's factors for the defining product factors.
                return retain_factor(
                    self._fixed_parts(operator, held),
                    form,
                    kernels.constant(value=0, dtype="int32"),
                    properties=operator.properties,
                )
            return form
        return self._fixed_parts(operator, held)

    def _fixed_parts(self, operator, held):
        if isinstance(operator, tuple):
            return tuple(self._fixed(part, held) for part in operator)
        if not isinstance(operator, PyTreeNode):
            return operator
        updates = {
            f.name: self._fixed(getattr(operator, f.name), held)
            for f in dataclass_fields(type(operator))
            if not f.metadata.get("static")
        }
        return _rebuild(operator, updates)

    def query(self, query, held, *, uses_whole=True):
        a = query.operator
        coefficient = inverse_operand(a)
        if query.method is not None:
            # Named iterations apply the original coefficient, including in a joint plan.
            return (
                replace(query, operator=raw_inverse(coefficient))
                if coefficient is not None
                else query
            )
        if isinstance(query, Eigenvalues):
            a = self._fixed(a, held, forms.eigen)
        elif coefficient is not None:
            # The differential uses the whole inverse identity with the held coefficient.
            if not isinstance(coefficient, TensorNetwork) or has_nested_action(coefficient):
                coefficient = self._fixed(coefficient, held)
            a = raw_inverse(coefficient)
        elif isinstance(query, (LeastSquares, LogPDet, SingularValues)):
            composed = isinstance(query, (LeastSquares, LogPDet))
            a = self._fixed(a, held, forms.isometric, preserve=composed)
        elif isinstance(a, TensorNetwork):
            a = self._fixed_parts(a, held)
        elif uses_whole or getattr(a, "variation_basis", None) == "spectral":
            a = self._fixed(a, held)
        else:
            a = self._fixed_parts(a, held)
        return replace(query, operator=a)

    def bindings(self, held):
        """Bind the selected representations on the primal input slots of derivative search."""
        inputs = set(self.graph.inputs)
        factors = tuple(
            (form.operators.read(), bind_inputs(structure, tuple(held[i] for i in positions)))
            for form, (structure, positions) in self.forms.items()
            if isinstance(form.operators.structure.tree, Operator)
            and isinstance(structure.tree, Operator)
            and inputs.issuperset(form.operators.values)
        )
        backend = self.graph.structure.backend
        inverses = {}
        for source, (view, coefficients) in self._inverse_representations.items():

            def substitute(part):
                if getattr(part, "inverse_source", None) is not None:
                    saved = coefficients.get(operand(part.operand, backend))
                    if saved is not None:
                        structure, positions = saved
                        return inv(bind_inputs(structure, tuple(held[i] for i in positions)))
                return part

            inverses[source] = map_nodes(view, substitute)
        return _Bindings((*factors, *self._representation_bindings), inverses)

    @cached_property
    def _inverse_representations(self):
        """Recover selected inverse rewrites that can use a retained inner factor."""
        with self._lock:
            return self._index_inverses()

    def _index_inverses(self):
        if self.egraph is None or not self.forms:
            return {}
        inputs = set(self.graph.inputs)
        backend = self.graph.structure.backend
        representations = {}
        for candidate in self.choice.values():
            for step in candidate.rewrites:
                source, view = step.source, step.result
                if (
                    step.backwards
                    or getattr(source, "inverse_source", None) is None
                    or not isinstance(view, Operator)
                    or not inputs.issuperset(array_leaves((source, view)))
                ):
                    continue
                left, right = self.egraph.add(source), self.egraph.add(view)
                if self.egraph.find(left) != self.egraph.find(right):
                    continue
                coefficients = {
                    operand(part.operand, backend): saved
                    for part in operators_in(view)
                    if getattr(part, "inverse_source", None) is not None
                    and (saved := self._class_saved(part.operand)) is not None
                    and isinstance(saved[0].tree, Operator)
                }
                if coefficients:
                    representations[operand(source, backend)] = view, coefficients
        return representations

    @cached_property
    def _representation_bindings(self):
        """Transport the selected structural equality witnesses to derivative search."""
        inputs = set(self.graph.inputs)
        backend = self.graph.structure.backend
        representations = {}
        for candidate in self.choice.values():
            for step in candidate.rewrites:
                if step.rule.kind != "equivalence":
                    continue
                source, view = step.source, step.result
                if (
                    isinstance(source, Operator)
                    and isinstance(view, Operator)
                    and inputs.issuperset(array_leaves((source, view)))
                ):
                    key = operand(source, backend), operand(view, backend)
                    if key[0] != key[1]:
                        representations[key] = source, view
        return tuple(representations.values())

    def recompute(self, builder, goal, args):
        forward = self.choice[goal]
        fragments = Fragments(builder, self.graph, self.choice)
        answer = fragments.instantiate(forward, args)
        # A root may delegate its factorization to a smaller query. Sampling
        # differentiates every form in that selected producer chain.
        outputs = {
            value
            for operator in fragments.forms.values()
            for value in operand(operator, self.graph.structure.backend).values
        }
        return answer.value, outputs


@dataclass(frozen=True)
class _Bindings:
    forms: tuple[tuple[Operator, Operator], ...]
    inverses: dict[Operand, Operator]


def primal_query(goal, args):
    """The differentiable map. Its enclosing primal result supplies the status mask."""
    return split_guards(make_query(goal, args))[0]


def linearize_nested(query, primal_slots, rules):
    """Substitute registered first variations while retaining the root derivative."""
    hooks = rules.nested_linearizations
    if (
        not hooks
        or type(query.operator) in hooks
        or not any(type(part) in hooks for part in operators_in(query.operator))
    ):
        return query

    def linearize(node):
        hook = hooks.get(type(node))
        if hook is None or all(slot not in primal_slots for slot in array_leaves(node)):
            return node
        fixed = map_leaves(node, lambda _, slot: primal_slots.get(slot, slot))
        return hook(node, fixed)

    return replace(query, operator=map_nodes(query.operator, linearize))


def varied_query(goal, args):
    """The query of `goal` on `args` as a derivative rule differentiates it: its
    operator with every promise cleared, so that no operation inside `d`, an adjoint
    included, applies a promise; and a distributed inverse made one inverse again.
    Simplifications the promises made before planning stay, as part of the expression
    the plan was given."""
    query = primal_query(goal, args)
    a = without_promises(query.operator)
    coefficient = inverse_operand(a)
    if coefficient is not None:
        a = raw_inverse(without_promises(coefficient))

    updates = {"operator": a}
    if isinstance(getattr(query, "vector", None), Operator):
        updates["vector"] = without_promises(query.vector)
    return replace(query, **updates)


def plan_asked(parent, trace, target, outputs, *, varied=(), bound=None, holes=None, held=()):
    """Plan the queries asked while `trace` was recorded, with the slots of `varied`
    marked, and return the resolver that replays a value of `trace`, such as one of
    `outputs`, into `target`. `bound` gives values already known in `target`; `holes`
    restricts which asked queries are planned here. `held` supplies retained
    representations on the same storage slots as the derivative queries."""
    holes = trace.holes if holes is None else holes
    bound = {} if bound is None else bound
    graph, choice, calls, saved = parent, {}, (), {}
    if holes:
        queries = tuple(q for q, *_ in holes)
        moving, _ = variation(trace.body, varied)
        backend = parent.structure.backend

        def plan(queries):
            visible = set(array_leaves(queries))
            # Keep primal classes whose storage is present in the derivative queries.
            forms = (
                tuple(pair for pair in held.forms if visible.issuperset(array_leaves(pair[0])))
                if held
                else ()
            )
            structure, leaves = separate_inputs(
                (queries, forms) if forms else queries, backend=backend
            )
            slots = tuple(i for i, v in enumerate(leaves) if v in moving)
            graph = search(
                structure,
                parent.rules,
                parent.limits,
                verify_residuals=False,
                varied=slots,
                default_dtype=parent.default_dtype,
                held_forms=bool(forms),
            )
            return graph, leaves, select(graph)

        choice = None
        if held and held.inverses:
            changed = False

            def substitute(part):
                nonlocal changed
                if getattr(part, "inverse_source", None) is not None:
                    view = held.inverses.get(operand(part, backend))
                    if view is not None:
                        changed = True
                        return view
                return part

            fixed = tuple(
                replace(q, operator=map_nodes(q.operator, substitute)) if q.method is None else q
                for q in queries
            )
            if changed:
                # Start from the primal's certified inverse when it already has the
                # necessary factors. The original expression remains a planning fallback.
                try:
                    graph, leaves, choice = plan(fixed)
                except (SearchBudgetExceeded, Unsupported):
                    pass
                if choice is not None:
                    holes = tuple((q, *hole[1:]) for q, hole in zip(fixed, holes, strict=True))
        if choice is None:
            graph, leaves, choice = plan(queries)
        if choice is None:
            reasons = {
                r.reason for rs in graph.refusals.values() for r in rs if "varied" in r.reason
            }
            raise Unsupported(
                ", ".join(sorted(reasons)) or "no feasible plan for the derivative rule's queries"
            )
        mapping = dict(zip(graph.inputs, leaves, strict=True))
        saved = {value: mapping[value] for value in graph.saved_inputs if value in mapping}
        calls = tuple(
            (goal, tuple(mapping[v] for v in args), out, columns, times)
            for (goal, args), (_, out, columns, times) in zip(graph.roots, holes, strict=True)
        )
        # Replanning a hole inside a loop can introduce a held factor after
        # that region's captures were recorded. Bind enclosing values directly
        # so the nested resolver can use them when replaying the new call.
        for _, arguments, *_ in calls:
            for value in arguments:
                if target.visible(value):
                    bound.setdefault(value, value)
    arguments = (
        x
        for q, result, _, _ in holes
        if trace.visible(components(result)[0])
        for x in array_leaves(q)
    )
    _, captures = live(trace.body, (*outputs, *arguments))
    supplied = {v for _, out, _, _ in holes for v in components(out)}
    for v in captures:
        if v in bound or v in supplied:
            continue
        if not target.visible(v):
            raise RuntimeError(f"derivative capture {v!r} is outside the target builder's scope")
        bound[v] = v
    return Fragments(target, graph, choice).resolver(trace.body, bound, calls, saved=saved)
