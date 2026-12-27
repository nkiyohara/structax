"""What the derivative of each plan output computes.

Each derivative, tangent or variation rule declares a `derivative_kind`. One rule can
serve an exact query and an estimated one, as Jacobi's formula serves `logdet(K)` and
`logdet(K, method=stx.methods.SLQ(..., derivative="logdet"))`, so the kind of an output joins
what its selected method reports with what its selected rules declare. Only the held
sketch rules of XTrace and XDiag defer to their method, which makes them exact for a
complete sweep. A method without `exact` that reports nothing, and whose rules all claim
an exact derivative, fails closed as `"surrogate"`.

An output that combines several queries in a scalar expression joins their kinds: an
exact part never changes the kind, and parts of different non-exact kinds give
`"surrogate"`, since the result is then neither the derivative of the estimate nor of
the target.

Only an output whose kind is `"exact"` can have a second derivative.
"""

from dataclasses import dataclass, replace

from ..calculus.derivatives import sketch_diagonal_pullback, sketch_trace_pullback
from ..calculus.tangents import sketch_diagonal_tangent, sketch_trace_tangent
from ..errors import Unsupported
from ..ir import Builder
from ..queries import ScalarExpression
from .goals import Answer, answer_call, make_query, uses_auto_method
from .search import split_guards

NOTES = {
    "approximation": "the derivative of the returned approximation, with its key fixed",
    "target": "the derivative of the target, not of the returned approximation",
    "surrogate": "a surrogate gradient: the derivative of the target only up to the "
    "tolerance of {method}",
}
NONLINEAR = (
    "the gradient of a nonlinear function of the returned estimate, such as "
    "0.5 * logdet(K, method=stx.methods.SLQ(..., derivative='logdet'))**2, multiplies this "
    "derivative by the estimate itself and can be a nonconservative field. It is "
    "consistent, and unbiased for a stochastic target, only for an affine consumer such as "
    "the log marginal likelihood of a Gaussian process"
)


@dataclass(frozen=True)
class DerivativeSemantics:
    """What the first derivative of one plan output computes.

    `kind` is `"exact"`, `"approximation"`, `"target"` or `"surrogate"`, as
    `structax.rules.core.derivative` defines them. `order` is 1 when the output has only
    a first derivative, and None when no estimator limits its order. `parts` gives, for
    each query the output reads, its description, kind and note.
    """

    kind: str
    order: int | None
    parts: tuple[tuple[str, str, str], ...] = ()

    @property
    def exact(self) -> bool:
        return self.kind == "exact"

    def describe(self) -> str:
        """One line per query with a non-exact derivative."""
        lines = [f"{label}: {kind}, {note}" for label, kind, note in self.parts if kind != "exact"]
        if self.kind in ("target", "surrogate"):
            lines.append(f"warning: {NONLINEAR}")
        if self.order == 1:
            lines.append("first derivatives only: second derivatives are refused")
        return "\n".join(lines)


def join(kinds):
    """The kind of a combination of derivatives of the given kinds."""
    found = set(kinds) - {"exact"}
    if not found:
        return "exact"
    return found.pop() if len(found) == 1 else "surrogate"


# The held sketch rules of XTrace and XDiag declare `"target"` for a sketch that misses
# coordinates. Their method reports them, and a complete sweep makes them exact. Every
# other rule keeps its declared kind, whatever its method reports.
DEFERRING = (
    sketch_trace_pullback,
    sketch_trace_tangent,
    sketch_diagonal_pullback,
    sketch_diagonal_tangent,
)


def resolve(query, rules, limits):
    """The kind of the derivative of `query` by its selected differential `rules`, and a
    note explaining it.

    A named method's report joins the kinds its selected rules declare, so neither can
    make the other more exact. A method without `exact` that reports nothing, and whose
    rules all claim an exact derivative, fails closed as `"surrogate"`.
    """
    method = query.method
    found = []
    if method is not None:
        columns = int(query.operator.shape[-1])
        if (semantics := method._derivative_semantics(columns, limits)) is not None:
            found.append(semantics)
    declared = join(
        rule.derivative_kind
        for rule in rules
        if rule is not None and not (found and any(rule is d for d in DEFERRING))
    )
    if not found and method is not None and not type(method).exact and declared == "exact":
        declared = "surrogate"
    if not found or declared not in ("exact", found[0][0]):
        name = method.describe() if method is not None else "an inner iteration"
        found.append((declared, NOTES[declared].format(method=name) if declared != "exact" else ""))
    kind = join(k for k, _ in found)
    return kind, "; ".join(note for k, note in found if k != "exact")


def _selected_method(goal, candidate):
    if not isinstance(goal, Answer) or goal.method is None:
        return None
    if uses_auto_method(goal):
        settings = candidate.settings
        return settings.read() if settings is not None else None
    return goal.method.read()


def _contribution(goal, candidate, limits):
    """What a selected sub-goal adds to the derivative of an output that reads it, as
    `(source, description)`, or None when it is exact.

    A named method or a rule without an exact guarantee below the output makes its value
    approximate whatever the output's own differential computes, so it fails closed.
    """
    method = _selected_method(goal, candidate)
    if method is not None:
        columns = int(goal.operator.read().shape[-1])
        if (semantics := method._derivative_semantics(columns, limits)) is not None:
            kind = semantics[0]
        else:
            kind = "exact" if type(method).exact else "surrogate"
        if kind == "exact":
            return None
        return method.describe(), f"a method whose own derivative is {kind!r}"
    rule = candidate.rule
    if rule is not None and rule.guarantee not in ("exact", "definitional"):
        return rule.name, f"a rule with a {rule.guarantee} guarantee"
    return None


def selected_parts(choice, goal, limits, *, own):
    """Non-exact contributions of the selected candidates reachable from `goal`. `own`
    includes the goal's own candidate, which a query with a named method resolves itself."""
    parts = []
    stack, seen = [goal], set()
    while stack:
        current = stack.pop()
        if current in seen or current not in choice:
            continue
        seen.add(current)
        candidate = choice[current]
        if current != goal or own:
            if (found := _contribution(current, candidate, limits)) is not None:
                source, description = found
                note = (
                    f"a surrogate: the output reads {description}, selected below it, and "
                    "its derivative does not differentiate that approximation"
                )
                parts.append((source, "surrogate", note))
        # An exact method with no derivative report cannot vouch for a fusion.
        # A complete sketch sweep, however, explicitly reports an exact derivative.
        method = _selected_method(current, candidate) if candidate.rule is None else None
        projected = method is not None and (
            not type(method).exact
            or method._derivative_semantics(int(current.operator.read().shape[-1]), limits)
            is not None
        )
        for need in candidate.needs:
            producer = choice.get(need)
            if (
                projected
                and producer is not None
                and producer.rule is not None
                and producer.rule.groups is not None
            ):
                stack.extend(producer.needs)
            else:
                stack.append(need)
    return parts


def label(query):
    name = type(query).__name__
    return f"{name}({query.method.describe()})" if query.method is not None else name


def output_semantics(graph, choice, held, index):
    """The derivative semantics of root `index`, through scalar expressions and every
    selected sub-goal, with the selected derivative and tangent rules."""
    parts = []

    def visit(goal, args, path):
        query = make_query(goal, args)
        if goal.query is not ScalarExpression:
            query = split_guards(query)[0]
            candidate, _ = held[index].get(path, (None, {})) if index < len(held) else (None, {})
            rules = []
            for kind in ("pullback", "tangent"):
                try:
                    rules.append(
                        graph.rules.differential(
                            kind, query, producer=candidate.rule if candidate else None
                        )
                    )
                except Unsupported:
                    rules.append(None)
            kind, note = resolve(query, rules, graph.limits)
            parts.append((label(query), kind, note))
            parts.extend(selected_parts(choice, goal, graph.limits, own=query.method is None))
            return
        for i, child in enumerate(query.children):
            subgoal, actuals = answer_call(child, graph.structure.backend)
            if subgoal in choice and uses_auto_method(subgoal):
                subgoal = replace(subgoal, selected=choice[subgoal])
            visit(subgoal, actuals, (*path, i))

    goal, args = graph.roots[index]
    if uses_auto_method(goal) and goal.selected is None and goal in choice:
        goal = replace(goal, selected=choice[goal])
    with Builder(graph.inputs, default_dtype=graph.default_dtype):
        visit(goal, args, ())
    kind = join(kind for _, kind, _ in parts)
    return DerivativeSemantics(kind, None if kind == "exact" else 1, tuple(parts))


def derivative_semantics(assembled):
    """The derivative semantics of each public output of an assembled plan."""
    assembled = assembled.working or assembled
    graph = assembled.graph
    return tuple(
        output_semantics(graph, assembled.choice, assembled.held, i)
        for i in range(len(graph.roots))
    )


def _through(semantics):
    return ", ".join(f"{label} ({kind})" for label, kind, _ in semantics.parts if kind != "exact")


def second_order_refusal(outputs):
    """The refusal of second derivatives through non-exact first derivatives, for
    `(semantics, name)` pairs of the differentiated outputs."""
    if len(outputs) == 1:
        ((semantics, name),) = outputs
        reason = (
            f"second derivatives of {name} are unsupported: its first derivative is "
            f"{semantics.kind!r}, not exact, through {_through(semantics)}"
        )
    else:
        reason = (
            "second derivatives of "
            + " and ".join(name for _, name in outputs)
            + " are unsupported: their first derivatives are not exact: "
            + "; ".join(f"{name} is {s.kind!r} through {_through(s)}" for s, name in outputs)
        )
    return Unsupported(
        f"{reason}. Differentiating an estimator's derivative again would differentiate a "
        "fixed-key approximation, a sampled target or an inner tolerance, so a Hessian or "
        "Hessian-vector product would have no stated meaning. Use an exact method for "
        "second derivatives"
    )
