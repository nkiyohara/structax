"""What the derivative of each plan output computes.

Each derivative, tangent or variation rule declares a `derivative_kind`. One rule can
serve an exact query and an estimated one, as Jacobi's formula serves `logdet(K)` and
`logdet(K, method=stx.SLQ(..., derivative="logdet"))`, so the kind of an output is
resolved from its selected method first and from the selected rule otherwise. A method
without `exact` whose rule still claims an exact derivative fails closed as
`"surrogate"`. An output that combines several queries in a scalar expression joins
their kinds: an exact part never changes the kind, and parts of different non-exact
kinds give `"surrogate"`, since the result is then neither the derivative of the
estimate nor of the target.

Only an output whose kind is `"exact"` can have a second derivative.
"""

from dataclasses import dataclass, replace

from ..errors import Unsupported
from ..ir import Builder
from ..queries import ScalarExpression
from .goals import answer_call, make_query, uses_auto_method
from .search import split_guards

NOTES = {
    "approximation": "the derivative of the returned approximation, with its key fixed",
    "target": "the derivative of the target, not of the returned approximation",
    "surrogate": "a surrogate gradient: the derivative of the target only up to the "
    "tolerance of {method}",
}
NONLINEAR = (
    "the gradient of a nonlinear function of the returned estimate, such as "
    "0.5 * logdet(K, method=stx.SLQ(..., derivative='logdet'))**2, multiplies this "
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


def resolve(query, rule, limits):
    """The kind of the derivative of `query` by `rule`, and a note explaining it."""
    method = query.method
    if method is not None:
        columns = int(query.operator.shape[-1])
        semantics = method._derivative_semantics(columns, limits)
        if semantics is not None:
            return semantics
    declared = rule.derivative_kind if rule is not None else "exact"
    if method is not None and not type(method).exact and declared == "exact":
        declared = "surrogate"
    if declared == "exact":
        return declared, ""
    name = method.describe() if method is not None else "its inner iteration"
    return declared, NOTES[declared].format(method=name)


def label(query):
    name = type(query).__name__
    return f"{name}({query.method.describe()})" if query.method is not None else name


def output_semantics(graph, choice, held, index):
    """The derivative semantics of root `index`, through scalar expressions."""
    parts = []

    def visit(goal, args, path):
        query = make_query(goal, args)
        if goal.query is not ScalarExpression:
            query = split_guards(query)[0]
            candidate, _ = held[index].get(path, (None, {})) if index < len(held) else (None, {})
            try:
                rule = graph.rules.differential(
                    "derivative", query, producer=candidate.rule if candidate else None
                )
            except Unsupported:
                rule = None
            kind, note = resolve(query, rule, graph.limits)
            parts.append((label(query), kind, note))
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


def second_order_refusal(semantics, name):
    """The refusal of a second derivative through a non-exact first derivative."""
    estimators = ", ".join(
        f"{label} ({kind})" for label, kind, _ in semantics.parts if kind != "exact"
    )
    return Unsupported(
        f"second derivatives of {name} are unsupported: its first derivative is "
        f"{semantics.kind!r}, not exact, through {estimators}. Differentiating an "
        "estimator's derivative again would differentiate a fixed-key approximation, a "
        "sampled target or an inner tolerance, so a Hessian or Hessian-vector product "
        "would have no stated meaning. Use an exact method for second derivatives"
    )
