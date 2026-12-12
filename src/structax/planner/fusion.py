"""Joint answers and the independent calls they may replace in a query graph."""

from dataclasses import dataclass, field, replace

from .. import kernels
from ..errors import SearchBudgetExceeded, Unsupported
from ..ir import Region, Value
from ..ir.trace import dependencies
from ..queries import Apply, Query
from .goals import Answer, Candidate, Form, make_query, uses_auto_method


def _regions(body):
    for instruction in body:
        kernel = kernels.declaration(instruction.op)
        for spec in kernel.regions(*instruction.inputs, **dict(instruction.static)):
            if spec.position < len(instruction.inputs):
                region = instruction.inputs[spec.position]
                if isinstance(region, Region):
                    yield kernel, spec, region


def _action_calls(body):
    calls = 0
    for kernel, spec, region in _regions(body):
        own = int(kernel.kind == "iteration" and spec.name == "action")
        calls += int(spec.times) * (own + _action_calls(region.body))
    return calls


def _column_calls(candidate, roles=None):
    """Subqueries that feed each independent-column callback, in argument order."""

    def reads(region):
        yield region.status
        yield from region.results
        for instruction in region.body:
            yield from dependencies(instruction.inputs)
        for _, _, child in _regions(region.body):
            yield from reads(child)

    def collect(body):
        for _, spec, region in _regions(body):
            if spec.independent_columns and (roles is None or spec.name in roles):
                used = set(reads(region))
                goals = tuple(
                    need
                    for need, _, values, _, _ in candidate.holes
                    if not used.isdisjoint(values if isinstance(values, tuple) else (values,))
                )
                if goals:
                    yield spec.name, goals
            yield from collect(region.body)

    return tuple(collect(candidate.body))


@dataclass
class ColumnAgreement:
    """Packed callbacks must admit the very same reduction tree at each independent width.

    Only the packed calls execute. Independent calls are witnesses, so checking their
    possible producers adds no numerical work to the plan.
    """

    packed: tuple
    independent: tuple
    domains: dict

    @classmethod
    def for_group(cls, joint, producers, candidates, budget):
        packed = _column_calls(joint)
        if not packed:
            return None
        roles = {name for name, _ in packed}
        independent = tuple(
            tuple(dict.fromkeys(_column_calls(c, roles) for c in group)) for group in producers
        )
        domains = {}
        pending = [g for name, goals in packed for g in goals]
        for options in independent:
            pending.extend(g for option in options for name, goals in option for g in goals)
        while pending:
            goal = pending.pop()
            if goal not in domains:
                domains[goal] = candidates[goal]
                pending.extend(child for c in domains[goal] for child in c.needs)
        agreement = cls(packed, independent, domains)
        if any(len(options) > 1 for options in domains.values()):
            return agreement
        if not agreement.compatible(lambda _: None, budget):
            raise Unsupported("the packed and independent calls use different reductions")
        return None

    def compatible(self, selected, budget):
        """Prove equal rule sequences under the selected plan and one shared witness map."""
        return _ColumnProof(self.domains, selected, budget).covers(self.packed, self.independent)


def _reduction_label(candidate):
    """The width-independent identity of a reduction, including its ordered form requests."""
    goal = candidate.goal
    if isinstance(goal, Answer) and goal.query is Apply:
        if candidate.rule is None or not candidate.rule.batchable:
            return None
    kind = goal.shape if isinstance(goal, Form) else goal.query
    path = tuple((r.rule, r.label, r.choice_index) for r in candidate.rewrites)
    return (
        kind,
        candidate.rule,
        path,
        candidate.choice_index,
        candidate.choice_label,
        len(candidate.forms),
    )


def _children(candidate):
    return (*candidate.forms, *((goal, None) for goal, *_ in candidate.holes))


class _ColumnProof:
    """Match two producer DAGs without expanding shared subtrees.

    Each obligation pairs a fixed packed producer with an independent goal and its
    optional pin. A witness assigns one producer to each independent goal across
    all callbacks. A matched pair needs checking only once on a search branch.
    """

    def __init__(self, domains, selected, budget):
        self.domains, self.selected, self.budget = domains, selected, budget
        self.attempts = 0
        self.witnesses = {}
        self.matched = set()

    def alternatives(self, options):
        for index, option in enumerate(options):
            if index:
                self.attempts += 1
                if self.attempts > self.budget:
                    raise SearchBudgetExceeded(
                        "plan",
                        "matching independent columns",
                        (f"search budget {self.budget} exhausted before proving compatibility",),
                        ("increase Limits.search_budget",),
                    )
            yield option

    def producers(self, goal, pin=None):
        chosen = self.selected(goal)
        fixed = self.witnesses.get(goal, chosen)
        if pin is not None:
            return (pin,) if fixed is None or fixed is pin else ()
        return (fixed,) if fixed is not None else self.domains[goal]

    def obligations(self, packed, independent):
        if len(packed) != len(independent):
            return None
        requests = []
        for (goal, pin), (other, other_pin) in zip(packed, independent, strict=True):
            # Packed descendants are selected, or unique during the early check.
            options = self.producers(goal, pin)
            if len(options) != 1:
                return None
            requests.append((options[0], other, other_pin))
        return tuple(requests)

    def prove(self, requests):
        if not requests:
            yield None
            return
        expected, goal, pin = requests[-1]
        rest = requests[:-1]
        label = _reduction_label(expected)
        if label is None:
            return
        candidates = (c for c in self.producers(goal, pin) if _reduction_label(c) == label)
        for candidate in self.alternatives(candidates):
            pair = id(expected), id(candidate)
            if pair in self.matched:
                yield from self.prove(rest)
                continue
            needs = self.obligations(_children(expected), _children(candidate))
            if needs is None:
                continue
            assigned = goal not in self.witnesses
            self.witnesses[goal] = candidate
            self.matched.add(pair)
            try:
                yield from self.prove(rest + needs)
            finally:
                self.matched.remove(pair)
                if assigned:
                    del self.witnesses[goal]

    def covers(self, packed, independent):
        required, repeated = {}, ()
        for role, goals in packed:
            first = required.setdefault(role, goals)
            requests = self.obligations(
                tuple((g, None) for g in first), tuple((g, None) for g in goals)
            )
            if requests is None:
                return False
            repeated += requests
        sites = tuple(dict.fromkeys(independent))

        def cover(index, roles):
            if index == len(sites):
                return required.keys() == roles
            for option in self.alternatives(sites[index]):
                requests = ()
                for role, goals in option:
                    needs = self.obligations(
                        tuple((g, None) for g in required[role]), tuple((g, None) for g in goals)
                    )
                    if needs is None:
                        break
                    requests += needs
                else:
                    for _ in self.prove(requests):
                        if cover(index + 1, roles.union(role for role, _ in option)):
                            return True
            return False

        return any(cover(0, frozenset()) for _ in self.prove(repeated))


@dataclass(eq=False)
class _FusionCall:
    """One invocation in a root's delegation DAG, across its ordinary candidates."""

    goal: Answer
    query: Query
    args: tuple[Value, ...]
    root: bool
    candidates: tuple[Candidate, ...]
    children: dict[int, "_FusionCall"] = field(default_factory=dict)

    def producers(self, rule):
        return tuple(
            c
            for c in self.candidates
            if not c.held
            and c.norm_direction is None
            and (c.rule in rule.producers if rule.producers else self.root)
        )


def delegated_calls(graph, rules):
    """Bind eligible calls to their inputs, retaining each delegating caller."""
    recompute = {}
    for rule in graph.rules:
        if rule.kind in ("derivative", "tangent") and rule.differentiates_forms:
            for query_type in rule.query_types:
                recompute.setdefault(query_type, []).append(rule)
    calls = []
    descend = any(rule.producers for rule in rules)

    def visit(goal, args, sites, *, root=False):
        key = goal, args
        if key in sites:
            return sites[key]
        query = make_query(goal, args)
        candidates = graph.candidates[goal]
        if uses_auto_method(goal) or any(
            r.where is None or r.where(query) for r in recompute.get(goal.query, ())
        ):
            candidates = ()
        site = _FusionCall(goal, query, args, root, candidates)
        sites[key] = site
        calls.append(site)
        if descend:
            for candidate in candidates:
                hole = candidate.forwarded_call
                if candidate.held or candidate.norm_direction is not None or hole is None:
                    continue
                child, inputs, *_ = hole
                bound = dict(zip(candidate.params, args, strict=True))
                if all(v in bound for v in inputs):
                    actuals = tuple(bound[v] for v in inputs)
                    site.children[id(candidate)] = visit(child, actuals, sites)
        return site

    roots = tuple(visit(goal, args, {}, root=True) for goal, args in graph.roots)
    return calls, roots


def bind_projections(graph, roots, projections):
    """Bind the batch inputs along each delegating alternative, retaining the others."""
    bound = {}

    def bind(site):
        if site in bound:
            return bound[site]
        goal, args = site.goal, site.args
        children = {}
        for key, child in site.children.items():
            child_goal, extra = bind(child)
            if child_goal != child.goal:
                children[key] = child_goal, extra
        options = projections.get(site, ())
        if not options and not children:
            bound[site] = goal, ()
            return bound[site]
        if len(graph.candidates) >= graph.limits.search_budget:
            raise SearchBudgetExceeded(
                "plan",
                "fusion",
                ("fusion goal budget exhausted",),
                ("increase Limits.search_budget",),
            )

        variant = replace(goal, variant=len(bound))
        needed = [v for option in options for v in option.params]
        needed.extend(v for _, extra in children.values() for v in extra)
        extras = tuple(dict.fromkeys(v for v in needed if v not in args))
        alternatives = []
        for candidate in site.candidates:
            holes = candidate.holes
            if id(candidate) in children:
                child_goal, extra = children[id(candidate)]
                _, inputs, result, columns, times = candidate.forwarded_call
                formal = dict(zip(args, candidate.params, strict=True))
                inputs += tuple(formal.get(v, v) for v in extra)
                holes = ((child_goal, inputs, result, columns, times),)
            alternatives.append(
                replace(candidate, goal=variant, params=(*candidate.params, *extras), holes=holes)
            )
        alternatives.extend(
            replace(option, goal=variant, params=(*args, *extras)) for option in options
        )
        graph.candidates[variant] = tuple(alternatives)
        graph.refusals[variant] = graph.refusals[goal]
        bound[site] = variant, extras
        return bound[site]

    result = []
    for site in roots:
        goal, extras = bind(site)
        result.append((goal, site.args + extras))
    roots = tuple(result)
    # Coefficient passes compare independent and shared recurrences only where
    # these alternatives compete. Other roots retain their usual cost objective.
    pending = [goal for goal, _ in roots if goal.variant is not None]
    visited = set()
    while pending:
        goal = pending.pop()
        if goal in visited:
            continue
        visited.add(goal)
        candidates = graph.candidates[goal]
        pending.extend(need for c in candidates for need in c.needs)
        if isinstance(goal, Answer):
            graph.candidates[goal] = tuple(
                replace(c, cost=replace(c.cost, action_calls=n))
                if (n := _action_calls(c.body))
                else c
                for c in candidates
            )
    return replace(graph, roots=roots)
