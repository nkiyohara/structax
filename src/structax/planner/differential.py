"""What the two directions of differentiation share.

A derivative or tangent rule runs with the forms of the forward plan held fixed, so
that it reuses the plan's factors and never differentiates them; a rule declared with
`holds_forms=False` instead recomputes its forms from the varied inputs, through the
same producer the forward plan selected. `Held` gives those forms.

What a rule asks is then planned by the same search, extraction and assembly as any
query, with the varied inputs marked so that no factorization or iteration is chosen
on them; `plan_asked` does that. `pullback` and `forward` both use this module, and
neither depends on the other.
"""

from dataclasses import fields, replace
from inspect import signature
from types import MappingProxyType

from .. import kernels
from ..algebra import TensorNetwork, TensorNode
from ..errors import Unsupported
from ..fields import array_leaves, copy_structure, map_nodes
from ..ir import ask
from ..ir.trace import live, variation
from ..operators import (
    Applied,
    Factored,
    Inverse,
    NullSpace,
    Operator,
    Pseudoinverse,
    inverse_operand,
    operators_in,
)
from ..queries import (
    Eigenvalues,
    LeastSquares,
    LogAbsDet,
    LogDet,
    SingularValues,
    SLogDet,
    dense_entries,
    entry_dtype,
)
from ..rules import shapes
from ..rules.derivatives import has_nested_action, operator_variation
from .assemble import Fragments, components
from .extract import select
from .goals import make_query, operand
from .internal_queries import RHSValues
from .search import search, split_guards
from .structure import bind_inputs, separate_inputs


def differentiable(value):
    """Whether this input or result component has a floating or complex tangent space;
    an integer or bool one is held fixed and gets no tangent or cotangent."""
    return getattr(value.dtype, "kind", None) in ("f", "c")


def rhs_entries(vector):
    """Read a structured right-hand side in the coordinates of an array argument."""
    if isinstance(vector, Operator):
        return ask(RHSValues(vector))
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

    def differential(self, kind, query, root, path=()):
        candidate, _ = self.retained[root].get(path, (None, {}))
        return self.graph.rules.differential(
            kind, query, producer=candidate.rule if candidate else None
        )

    def invoke(self, rule, query, fixed, arguments, held, root, path=()):
        """Run the selected differential with the residuals of this call on these inputs."""
        parameters = signature(rule.body).parameters
        extra = {}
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
                if not selected.holds_forms:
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
                return self.invoke(selected, child, fixed_child, args, held, root, child_path)

            extra["delegate"] = delegate
        return rule.body(fixed, *arguments, **extra)

    def _fixed(self, operator, held, shape=None, *, preserve=False):
        """Bind primal leaves and the selected factors without varying those factors.

        A shape request normally returns that form directly for spectral rules.
        Composed variations additionally need the defining expression, so their
        shape requests set ``preserve`` and carry both through ``Factored``.
        """
        if isinstance(operator, tuple):
            return tuple(self._fixed(v, held) for v in operator)
        if not isinstance(operator, Operator):
            return operator
        if isinstance(operator, Applied) and shape is None:
            base = operator.operand
            fixed = self._fixed(base, held, shapes.eigen, preserve=True)
            source = fixed.factorization if isinstance(fixed, Factored) else fixed
            if shapes.eigen.parts(source) is None:
                fixed = self._fixed(base, held, shapes.schur, preserve=True)
            return replace(operator, operand=fixed)
        if isinstance(operator, (Pseudoinverse, NullSpace)) and shape is None:
            return replace(
                operator,
                operand=self._fixed(operator.operand, held, shapes.isometric, preserve=True),
            )
        subject = operand(operator, self.graph.structure.backend)
        # Prefer the final form over matrices formed only to build it.
        saved = next(
            (
                v
                for f, v in reversed(self.forms.items())
                if f.operators == subject and (shape is None or f.shape == shape)
            ),
            None,
        )
        orientation = None
        if saved is None and shape in (shapes.eigen, shapes.schur, shapes.isometric):
            # A cyclic contraction may have retained the factors of Aᴴ instead
            # of A. These describe the same fixed coefficient after orientation.
            for orient in (lambda a: a.H, lambda a: a.T, lambda a: a.T.H):
                view = operand(orient(operator), self.graph.structure.backend)
                saved = next(
                    (
                        v
                        for f, v in reversed(self.forms.items())
                        if f.operators == view and f.shape == shape
                    ),
                    None,
                )
                if saved is not None:
                    orientation = orient
                    break
        if saved is not None:
            structure, positions = saved
            form = bind_inputs(structure, tuple(held[i] for i in positions))
            if orientation is not None:
                form = orientation(form)
            if (shape is None or preserve) and any(
                isinstance(part, (Inverse, Applied, Pseudoinverse, NullSpace))
                for part in operators_in(operator)
            ):
                # Keep the defining expression for its variation, and its held form
                # for solves. Replacing the whole expression loses inner coefficients.
                return Factored(
                    self._fixed_parts(operator, held),
                    form,
                    kernels.constant(value=0, dtype="int32"),
                    properties=operator.properties,
                )
            return form
        return self._fixed_parts(operator, held)

    def _fixed_parts(self, operator, held):
        if isinstance(operator, tuple):
            return tuple(self._fixed_parts(part, held) for part in operator)
        updates = {
            f.name: self._fixed(getattr(operator, f.name), held)
            for f in fields(operator)
            if not f.metadata.get("static")
        }
        result = copy_structure(operator)
        for name, value in updates.items():
            object.__setattr__(result, name, value)
        return result

    def query(self, query, held, *, uses_whole=True):
        a = query.operator
        coefficient = inverse_operand(a)
        if query.method is not None:
            # Named iterations apply the original coefficient, including in a joint plan.
            return (
                replace(query, operator=Inverse(coefficient)) if coefficient is not None else query
            )
        if isinstance(query, Eigenvalues):
            a = self._fixed(a, held, shapes.eigen)
        elif coefficient is not None:
            # The differential uses the whole inverse identity with the held coefficient.
            a = Inverse(self._fixed(coefficient, held))
        elif isinstance(query, (LeastSquares, SingularValues)):
            a = self._fixed(a, held, shapes.isometric, preserve=isinstance(query, LeastSquares))
        elif uses_whole or isinstance(a, Applied):
            a = self._fixed(a, held)
        else:
            a = self._fixed_parts(a, held)
        return replace(query, operator=self._keep_auxiliary(query, a, held))

    def _keep_auxiliary(self, query, a, held):
        """Make forms introduced by primal rewrites available to derivative solves."""
        subjects = {
            operand(part, self.graph.structure.backend) for part in operators_in(query.operator)
        }
        inputs = operand(query.operator, self.graph.structure.backend).values
        auxiliary = {
            form: saved
            for form, saved in self.forms.items()
            if form.operators not in subjects
            and all(value in inputs for value in form.operators.values)
        }
        determinant = isinstance(query, (LogDet, LogAbsDet, SLogDet))
        if auxiliary and (
            determinant or any(isinstance(part, Inverse) for part in operators_in(query.operator))
        ):
            # Saved forms can belong to a coefficient exposed by a structural
            # rewrite, such as the separating bond of a tensor update.
            backend = self.graph.structure.backend
            representations = {
                operand(step.source, backend): step.result
                for candidate in self.choice.values()
                for step in candidate.rewrites
                if step.rule.kind == "equivalence"
                and not step.backwards
                and isinstance(step.source, TensorNetwork)
                and all(value in inputs for value in operand(step.result, backend).values)
            }

            def representation(operator):
                return map_nodes(
                    operator,
                    lambda part: (
                        representations.get(operand(part, backend), part)
                        if isinstance(part, TensorNetwork)
                        else part
                    ),
                )

            # Rewrites can factor auxiliary expressions, such as Woodbury's small
            # core. Carry those forms into the derivative's search as well.
            saved = tuple(
                (
                    source,
                    bind_inputs(structure, tuple(held[i] for i in positions)),
                )
                for form, (structure, positions) in auxiliary.items()
                for original in (bind_inputs(form.operators.structure, form.operators.values),)
                for source in (original, self._fixed_parts(original, held))
            )

            def retain(operator):
                if isinstance(operator, tuple):
                    return tuple(retain(part) for part in operator)
                if not isinstance(operator, Operator):
                    return operator
                fixed = replace(
                    operator,
                    **{
                        f.name: retain(getattr(operator, f.name))
                        for f in fields(operator)
                        if not f.metadata.get("static")
                    },
                )
                if isinstance(fixed, Inverse):
                    coefficient = fixed.operand
                    return Inverse(
                        Factored(
                            coefficient,
                            representation(coefficient),
                            kernels.constant(value=0, dtype="int32"),
                            cached_factorizations=saved,
                            properties=coefficient.properties,
                        )
                    )
                return fixed

            a = retain(a)
            if determinant and not isinstance(a, Inverse):
                a = Factored(
                    a,
                    representation(a),
                    kernels.constant(value=0, dtype="int32"),
                    cached_factorizations=saved,
                    properties=a.properties,
                )
        return a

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


def primal_query(goal, args):
    """The differentiable map. Its enclosing primal result supplies the status mask."""
    return split_guards(make_query(goal, args))[0]


def varied_query(goal, args):
    """The query of `goal` on `args` as a derivative rule differentiates it: its
    operator with every promise cleared, so that no operation inside `d`, an adjoint
    included, applies a promise; and a distributed inverse made one inverse again.
    Simplifications the promises made before planning stay, as part of the expression
    the plan was given."""
    query = primal_query(goal, args)
    a = query.operator
    coefficient = inverse_operand(a)
    if coefficient is not None:
        a = Inverse(coefficient)

    def clear(node):
        # The operator varies through its original data; its cached factors are held.
        while isinstance(node, Factored):
            node = node.operator
        if isinstance(node, TensorNode):
            # A generator can carry an isometry promise separately from its operator.
            # Recompute its inherited promises after the varied storage is rebound.
            node = copy_structure(node)
            object.__setattr__(node, "properties", frozenset())
            node.__dict__.pop("known_properties", None)
        elif isinstance(node, Operator) and node.properties:
            node = copy_structure(node)
            object.__setattr__(node, "properties", frozenset())
        return node

    updates = {"operator": map_nodes(a, clear)}
    if isinstance(getattr(query, "vector", None), Operator):
        updates["vector"] = map_nodes(query.vector, clear)
    return replace(query, **updates)


def plan_asked(parent, trace, target, outputs, *, varied=(), bound=None, holes=None):
    """Plan the queries asked while `trace` was recorded, with the slots of `varied`
    marked, and return the resolver that replays a value of `trace`, such as one of
    `outputs`, into `target`. `bound` gives values already known in `target`; `holes`
    restricts which asked queries are planned here."""
    holes = trace.holes if holes is None else holes
    bound = {} if bound is None else bound
    graph, choice, calls = parent, {}, ()
    if holes:
        structure, leaves = separate_inputs(
            tuple(q for q, *_ in holes), backend=parent.structure.backend
        )
        moving, _ = variation(trace.body, varied)
        slots = tuple(i for i, v in enumerate(leaves) if v in moving)
        graph = search(
            structure,
            parent.rules,
            parent.limits,
            verify_residuals=False,
            varied=slots,
            default_dtype=parent.default_dtype,
        )
        choice = select(graph)
        if choice is None:
            reasons = {
                r.reason for rs in graph.refusals.values() for r in rs if "varied" in r.reason
            }
            raise Unsupported(
                ", ".join(sorted(reasons)) or "no feasible plan for the derivative rule's queries"
            )
        mapping = dict(zip(graph.inputs, leaves, strict=True))
        calls = tuple(
            (goal, tuple(mapping[v] for v in args), out, columns, times)
            for (goal, args), (_, out, columns, times) in zip(graph.roots, holes, strict=True)
        )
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
    return Fragments(target, graph, choice).resolver(trace.body, bound, calls)
