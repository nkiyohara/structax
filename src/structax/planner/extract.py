"""Choosing one candidate per goal, for the plan as a whole."""

from collections import Counter
from collections.abc import Callable, Iterator
from copy import copy
from dataclasses import dataclass, replace
from fractions import Fraction
from heapq import heappop, heappush
from math import prod
from typing import Any, NamedTuple

from ..errors import PlanningError, SearchBudgetExceeded
from ..ir.program import column_loops, deepest_repeats
from ..ir.trace import target_time
from ..kernels import Work
from ..queries import ScalarExpression
from .assemble import Assembled, FormationError, assemble, exceeds_work_limits, resource_limit_error
from .goals import Candidate, Form, Goal, GoalGraph, with_selected_methods
from .internal_queries import JointQuery
from .share import repeated_fragments


def _no_policy():
    return PlanningError(
        "plan",
        "goals",
        ("no candidate policy answers every root",),
        (),
        details={"no_policy": True},
    )


def extract(graph: GoalGraph) -> dict[Goal, Candidate]:
    """The choice of candidates that answers every root with the least total work.

    Selection minimizes the declared coefficient-action calls when a shared method
    competes with independent calls, then numerical work. An explicit target instead
    minimizes estimated seconds.
    A form is counted once for each pass of the regions its operator depends on, and
    once if it depends on none. Projections of a joint call share its one evaluation.
    Other answers are counted each time they are asked. Goals that several
    others may need are decided together, each as unused or as one of its candidates,
    within the budget; given those, every other goal is chosen on its own, bottom-up.
    Roots that can reach no such goal in common are decided apart.
    Instructions that two different goals happen to share are merged when the program
    is assembled, which selection does not anticipate.

    Ties go to less memory, then to fewer instructions. Raises `PlanningError` when a root
    has no solution, and `SearchBudgetExceeded` when
    either expansion or extraction exhausts the budget before proving optimality.
    """
    choice = select(graph)
    if choice is None:
        raise _no_policy()
    return choice


def _unbounded(graph):
    return replace(
        graph,
        limits=replace(
            graph.limits, max_flops=None, max_stored_entries=None, max_column_loops=None
        ),
    )


def _fits(limits, program):
    return not exceeds_work_limits(limits, program.work) and (
        limits.max_column_loops is None or column_loops(program) <= limits.max_column_loops
    )


def _assembled_cost(graph, trial):
    program = trial.program
    work = program.work
    target = graph.limits.cost_model
    weight = (
        target_time(target, program.body, work) if target else choice_score(graph, trial.choice)[0]
    )
    return weight, exact_number(work.flops), exact_number(work.stored_entries)


def _sharing_choices(graph, choice, proposals):
    """Pin the users of one fragment together, leaving unrelated goals free."""
    yield choice
    seen = {frozenset(map(id, choice.values()))}
    for index, options in enumerate(proposals):
        if index >= graph.limits.search_budget:
            raise _exhausted(graph.limits.search_budget, "pricing shared expressions")
        region = replace(graph, candidates=graph.candidates | options)
        alternate = select(region)
        if alternate is not None:
            key = frozenset(map(id, alternate.values()))
            if key not in seen:
                seen.add(key)
                yield alternate


def scalar_proposals(graph):
    # A scalar identity can remove entire subtrees or lose to work already
    # shared with sibling roots. Compare the assembled alternatives with all
    # checks, masks, workspace, and any other user of the same factors.
    return tuple(
        {goal: (step,)}
        for goal, steps in graph.candidates.items()
        if not isinstance(goal, Form) and goal.query is ScalarExpression and len(steps) > 1
        for step in steps
    )


def assemble_feasible(graph, choice):
    """Compare the ordinary policy with one joint proposal per repeated expression.

    Keep the ordinary choice on a tie. Only explicit select_dag proves
    optimality over all reachable policies.
    """
    limits = graph.limits
    proposals = repeated_fragments(graph) + scalar_proposals(graph)
    if proposals:
        uncapped = _unbounded(graph)
        best = score = None
        for alternative in _sharing_choices(graph, choice, proposals):
            try:
                trial = assemble(with_selected_methods(uncapped, alternative), alternative)
            except FormationError:
                continue
            if not _fits(limits, trial.program):
                continue
            cost = _assembled_cost(graph, trial)
            if score is None or cost < score:
                best = replace(trial, graph=with_selected_methods(graph, alternative))
                score = cost
        if best is not None:
            return best
    elif (
        limits.max_flops is None
        and limits.max_stored_entries is None
        and limits.max_column_loops is None
    ):
        try:
            return assemble(with_selected_methods(graph, choice), choice)
        except FormationError:
            pass  # Another choice can still fit after replay.

    # Local proposals need not cover every feasible policy. Exhaust ordinary
    # alternatives before reporting that an explicit resource cap cannot fit.
    return next(feasible_candidates(graph, choice))


def feasible_candidates(
    graph: GoalGraph,
    choice: dict[Goal, Candidate] | None = None,
    *,
    checkpoint: Callable[[], object] | None = None,
) -> Iterator[Assembled]:
    """Yield policies in static cost order, enforcing limits before exposing a program.

    Prefix partitions are disjoint. Enumeration is bounded by the same search budget
    as extraction; callers can stop after their desired number of feasible policies.
    """
    limits = graph.limits
    choice = extract(graph) if choice is None else choice
    # Work limits apply to the final instructions, including independent checks and
    # shared calls. Enumerate candidate policies in the same order as extraction.
    uncapped = _unbounded(graph)
    pending = [((), 0, uncapped, choice)]
    partitions = 1
    first = refusal = None
    feasible = False
    while pending:
        if checkpoint is not None:
            checkpoint()
        _, _, region, choice = heappop(pending)
        try:
            assembled = assemble(with_selected_methods(uncapped, choice), choice)
        except FormationError as error:
            if refusal is None:
                refusal = error
        else:
            if first is None:
                first = assembled
            if _fits(limits, assembled.program):
                feasible = True
                yield replace(assembled, graph=with_selected_methods(graph, choice))

        prefix = dict(region.candidates)
        for goal, step in choice.items():
            group = prefix[goal]
            if len(group) < 2:
                continue
            remainder = tuple(candidate for candidate in group if candidate is not step)
            if checkpoint is not None:
                checkpoint()
            branch = replace(region, candidates={**prefix, goal: remainder})
            prefix[goal] = (step,)
            partitions += 1
            if partitions > limits.search_budget:
                raise SearchBudgetExceeded(
                    "plan",
                    "enumerating feasible policies",
                    (f"search budget {limits.search_budget} exhausted",),
                    ("increase Limits.search_budget or reduce tune_candidates",),
                )
            if (alternate := select(branch)) is not None:
                heappush(pending, (choice_score(graph, alternate), partitions, branch, alternate))
    if not feasible:
        if first is None:
            assert refusal is not None
            raise refusal
        if (
            limits.max_column_loops is not None
            and column_loops(first.program) > limits.max_column_loops
        ):
            raise resource_limit_error(graph, column_loops=column_loops(first.program))
        raise resource_limit_error(graph, work=first.program.work)


def total(graph: GoalGraph, choice: dict[Goal, Candidate]) -> Work:
    """The work of a choice in the graph: the sum over the distinct instructions of the candidates
    reachable from the roots."""
    return assemble(graph, choice).program.work


def choice_score(graph, choice):
    """Score a fixed choice with the same repeat and sharing accounting as extraction."""
    fixed = replace(graph, candidates={goal: (candidate,) for goal, candidate in choice.items()})
    return _Trial(_Selection(fixed), {}).policy()[1]


def exact_number(amount: object) -> int | Fraction:
    """An amount of work as an exact number, reading the value of a size formula."""
    value: Any = getattr(amount, "value", amount)
    if isinstance(value, float):
        return int(value) if value.is_integer() else Fraction(value)
    return value


def _add(left, right):
    return left[0] + right[0], left[1] + right[1], left[2] + right[2], left[3] + right[3]


def _scale(score, n):
    if n == 1:
        return score
    return score[0] * n, score[1] * n, score[2] * n, score[3] * n


def _divide(score, n):
    return score if n == 1 else tuple(_quotient(x, n) for x in score)


def _quotient(amount, n):
    """`amount / n` exactly. A whole quotient is an int, so that the sums of the
    scores built from it stay in integer arithmetic."""
    if type(amount) is int and not amount % n:
        return amount // n
    quotient = Fraction(amount, n)
    return quotient.numerator if quotient.denominator == 1 else quotient


_ZERO = (0, 0, 0, 0)


class _Selection:
    """The goal DAG, with small integer indices for repeated bottom-up evaluations."""

    def __init__(self, graph):
        self.limit = graph.limits.search_budget
        self.assignments = 0
        self.best = None
        self.score = None
        self.max_uses = None
        self.goals = []
        self.original = {}
        self.groups = []
        self.shared = []
        self.cost = {}
        self.needs = {}
        goals = {}

        def visit(goal):
            if goal not in goals:
                repeats = deepest_repeats(goal.operators.values) if isinstance(goal, Form) else ()
                passes = prod(map(int, repeats))
                group = []
                for candidate in graph.candidates.get(goal, ()):
                    edges = [
                        (visit(f), None if p is None else id(p), 1) for f, p in candidate.forms
                    ]
                    edges.extend(
                        (visit(h), None, passes * int(times))
                        for h, _, _, _, times in candidate.holes
                    )
                    key = id(candidate)
                    group.append(key)
                    self.original[key] = candidate
                    self.needs[key] = edges
                    cost = candidate.cost
                    work = cost.work
                    primary = cost.action_calls if graph.limits.cost_model is None else cost.seconds
                    score = (
                        primary,
                        exact_number(work.flops),
                        exact_number(work.stored_entries),
                        cost.size,
                    )
                    self.cost[key] = _scale(score, passes)
                goals[goal] = len(self.goals)
                self.goals.append(goal)
                self.groups.append(tuple(group))
                self.shared.append(isinstance(goal, Form) or goal.query is JointQuery)
            return goals[goal]

        self.indices = goals
        # How often each root is asked. The counts stay compressed, however large.
        self.roots = Counter(
            (*(visit(g) for g, _ in graph.roots), *map(visit, graph.residuals.values()))
        )

        self.agreements = {
            key: c.column_agreement for key, c in self.original.items() if c.column_agreement
        }

    def run(self):
        parts = None if self.agreements else self._independent()
        if parts is not None:
            fixed, components = parts
            best, consistent = dict(fixed), True
            for roots in components:
                part = copy(self)
                part.roots, part.best, part.score, part.max_uses = roots, None, None, None
                part._explore({})
                self.assignments = part.assignments
                if part.best is None:
                    return None
                consistent = consistent and all(
                    best.setdefault(goal, candidate) is candidate
                    for goal, candidate in part.best.items()
                )
            if consistent:
                self.best = best
                return best
            # Subproblems meet only where every choice agrees. Otherwise search jointly.
        self._explore({})
        return self.best

    def _independent(self):
        """Split the roots into subproblems that decide nothing in common.

        A goal that is not shared and has one candidate is evaluated as often as it is
        asked, so its children are asked that many times more, whatever else is chosen.
        Below those goals, two subproblems interact only through a goal that both may
        reach where a decision is made or a shared cost is paid. Every other goal has
        the same cheapest choice and price wherever it is used, and the lexicographic
        sum of independent minima is the minimum of the sum. Returns None unless there
        are at least two subproblems.
        """
        fixed: dict[Goal, Candidate] = {}
        frontier: Counter[int] = Counter()
        pending = Counter(self.roots)
        while pending:
            goal, uses = pending.popitem()
            group = self.groups[goal]
            if self.shared[goal] or len(group) != 1:
                frontier[goal] += uses
                continue
            (candidate,) = group
            needs = self.needs[candidate]
            if any(pin is not None or times < 1 for _, pin, times in needs):
                return None
            fixed[self.goals[goal]] = self.original[candidate]
            for child, _, times in needs:
                pending[child] += uses * times
        # Children have smaller indices, since each goal is numbered after its needs. A
        # shared goal is paid once for all of its uses, with everything below it, so it
        # links them unless it has one candidate and nothing below it costs anything.
        free: list[bool] = []
        trivial: list[bool] = []
        for goal, group in enumerate(self.groups):
            children = [h for c in group for h, _, _ in self.needs[c]]
            free.append(
                all(self.cost[c] == _ZERO for c in group) and all(free[h] for h in children)
            )
            if self.shared[goal]:
                trivial.append(len(group) == 1 and free[goal])
            else:
                trivial.append(all(trivial[h] for h in children))
        owner: dict[int, int] = {}
        links = list(range(len(frontier)))

        def find(i):
            while links[i] != i:
                links[i] = links[links[i]]
                i = links[i]
            return i

        for i, goal in enumerate(frontier):
            stack, seen = [goal], {goal}
            while stack:
                g = stack.pop()
                if not trivial[g]:
                    j = owner.setdefault(g, i)
                    links[find(j)] = find(i)
                for c in self.groups[g]:
                    for h, _, _ in self.needs[c]:
                        if h not in seen:
                            seen.add(h)
                            stack.append(h)
        components: dict[int, Counter[int]] = {}
        for i, (goal, uses) in enumerate(frontier.items()):
            components.setdefault(find(i), Counter())[goal] = uses
        if len(components) < 2:
            return None
        return fixed, list(components.values())

    def _alternative_demand(self, demand):
        """Bound uses of each shared goal by summing child uses within a candidate and
        taking the maximum over competing candidates. Dividing a shared goal's nonnegative
        cost by this upper bound gives a lower bound on its price per use, for both forms
        and joint calls."""
        below = []
        for goal, group in enumerate(self.groups):
            maximum = {}
            for candidate in group:
                uses = Counter()
                for child, _, count in self.needs[candidate]:
                    for form, n in below[child].items():
                        uses[form] += max(1, count) * n
                for form, n in uses.items():
                    maximum[form] = max(maximum.get(form, 0), n)
            if self.shared[goal] and demand[goal] > 1:
                maximum[goal] = 1
            below.append(maximum)
        total: Counter[int] = Counter()
        for root, asked in self.roots.items():
            for form, n in below[root].items():
                total[form] += asked * n
        return total

    def _explore(self, assigned):
        self.assignments += 1
        if self.assignments > self.limit:
            raise _exhausted(self.limit, "choosing shared goals")
        trial = _Trial(self, assigned)
        relaxed = trial.bound()
        if relaxed is None or (self.score is not None and relaxed >= self.score):
            return
        chosen, score, branch = trial.policy()
        if chosen is not None and (self.score is None or score < self.score):
            self.best = {self.goals[g]: self.original[c] for g, c in chosen.items()}
            self.score = score
        if self.score is not None and relaxed >= self.score:
            return
        # A consistent relaxation with no fractional form is already exact.
        if branch is None:
            return
        if self.max_uses is None:
            self.max_uses = self._alternative_demand(trial.demand)
            self._explore(assigned)
            return
        for candidate in (None, *trial.allowed[branch]):
            self._explore({**assigned, branch: candidate})


class _Trial:
    """Fix some shared goals and solve the remaining independent subproblems bottom-up."""

    def __init__(self, selection, assigned):
        self.selection = selection
        self.assigned = assigned
        self.allowed = []
        feasible = set()
        for g, group in enumerate(selection.groups):
            valid = tuple(
                c
                for c in group
                if (g not in assigned or assigned[g] == c)
                and all(
                    self.allowed[h] if p is None else p in feasible
                    for h, p, _ in selection.needs[c]
                )
            )
            self.allowed.append(valid)
            feasible.update(valid)
        # An optimistic price for an undecided shared goal: split its work among the maximum
        # possible number of uses. No consistent policy can be charged more than once.
        demand = Counter(selection.roots)
        for g, c in assigned.items():
            if c is not None and selection.shared[g]:
                demand[g] = max(demand[g], 1)
        for g in reversed(range(len(self.allowed))):
            if g not in demand:
                continue
            # Even a zero-trip region must have a compilable body. Any chosen form
            # is paid once, since its arrays may be hoisted and saved by the plan.
            if selection.shared[g]:
                demand[g] = max(demand[g], 1)
            n = 1 if selection.shared[g] else demand[g]
            maximum = Counter()
            for c in self.allowed[g]:
                calls = Counter()
                for h, _, times in selection.needs[c]:
                    calls[h] += times
                for h, uses in calls.items():
                    maximum[h] = max(maximum[h], uses)
            for h, uses in maximum.items():
                demand[h] += n * uses
        if selection.max_uses is not None:
            for g, uses in selection.max_uses.items():
                if g in demand:
                    demand[g] = min(demand[g], uses)
        self.demand = demand
        self.cheapest = {}
        self.work = {}
        self.price = {}
        for g, group in enumerate(self.allowed):
            if not group or g not in demand:
                continue
            divisor = demand[g] if selection.shared[g] else 1
            for c in group:
                score = selection.cost[c]
                for h, pin, times in selection.needs[c]:
                    producer = self.cheapest[h] if pin is None else pin
                    score = _add(score, _scale(self.price[producer], times))
                self.work[c] = score
                paid_once = selection.shared[g] and g in assigned
                self.price[c] = _ZERO if paid_once else _divide(score, divisor)
            self.cheapest[g] = min(group, key=self.work.__getitem__)

    def bound(self):
        score = _ZERO
        for g, asked in self.selection.roots.items():
            if g not in self.cheapest:
                return None
            score = _add(score, _scale(self.price[self.cheapest[g]], asked))
        for g, c in self.assigned.items():
            if c is not None and self.selection.shared[g]:
                if c not in self.work:
                    return None
                score = _add(score, self.work[c])
        return score

    def policy(self):
        # Charge forms and joint calls once, other answers at each use.
        # Different pins on one form need a decision.
        chosen = {}
        uses = Counter()
        conflict = None

        def require(g, pin, n):
            nonlocal conflict
            c = self.cheapest[g] if pin is None else pin
            if chosen.setdefault(g, c) != c:
                conflict = g
            uses[g] += n

        for g, asked in self.selection.roots.items():
            require(g, None, asked)
        score = _ZERO
        for g in reversed(range(len(self.allowed))):
            if g not in chosen:
                continue
            c = chosen[g]
            n = 1 if self.selection.shared[g] else uses[g]
            score = _add(score, _scale(self.selection.cost[c], n))
            for h, pin, times in self.selection.needs[c]:
                require(h, pin, times * n)
        if conflict is not None:
            return None, None, conflict
        if self.selection.agreements:
            for c in chosen.values():
                agreement = self.selection.agreements.get(c)
                if agreement is None:
                    continue
                consulted = []

                def selected(goal):
                    g = self.selection.indices.get(goal)
                    if g in chosen:
                        consulted.append(g)
                        return self.selection.original[chosen[g]]
                    return None

                if not agreement.compatible(selected, self.selection.limit):
                    # Try another producer in the incompatible recipes, or retire this
                    # joint alternative. Unrelated decisions cannot resolve this conflict.
                    joint = self.selection.indices[self.selection.original[c].goal]
                    branch = next(
                        (
                            g
                            for g in consulted
                            if g not in self.assigned and len(self.selection.groups[g]) > 1
                        ),
                        None,
                    )
                    if branch is None and joint not in self.assigned:
                        branch = joint
                    return None, None, branch
        underpaid = [
            g
            for g in chosen
            if self.selection.shared[g] and g not in self.assigned and uses[g] < self.demand[g]
        ]
        # Decide the largest discrepancy first; other choices remain implicit if the
        # lower bound meets the feasible score without ever needing them.
        branch = max(
            underpaid,
            default=None,
            key=lambda g: _scale(
                self.work[chosen[g]], Fraction(self.demand[g] - uses[g], self.demand[g])
            ),
        )
        return chosen, score, branch


def _exhausted(limit, stage):
    return SearchBudgetExceeded(
        "plan",
        stage,
        (f"search budget {limit} exhausted before proving optimality",),
        ("increase Limits.search_budget",),
    )


def select(graph: GoalGraph) -> dict[Goal, Candidate] | None:
    """Find the additive optimum, returning None when no candidate policy answers all roots."""
    if not graph.complete:
        raise _exhausted(graph.limits.search_budget, "expanding the goals")
    return _Selection(graph).run()


@dataclass(frozen=True)
class DAGSelection:
    """The feasible incumbent and the scope of its optimality claim."""

    assembled: Assembled
    policies: int
    proved: bool
    exhausted: bool


class DAGScore(NamedTuple):
    """Lexicographic forward cost of a shared program."""

    primary: int | Fraction
    flops: int | Fraction
    stored_entries: int | Fraction
    instructions: int


def dag_score(graph: GoalGraph, trial: Assembled) -> DAGScore:
    """Price the final program, including shared work, checks and deterministic ties."""
    primary, flops, stored = _assembled_cost(graph, trial)
    return DAGScore(primary, flops, stored, len(trial.program.body))


def select_dag(graph, choice=None, *, mode="proved", max_policies=None):
    """Jointly replace users and price the merged program, including residuals.

    Exhaustion is distinct from infeasibility. Only complete enumeration
    certifies the least expensive reachable program for this candidate graph.
    """
    if mode not in ("proved", "incumbent"):
        raise ValueError("Expected proved or incumbent")
    if max_policies is not None and max_policies < 1:
        raise ValueError("Expected at least one policy")
    best = score = None
    seen = 0
    try:
        for trial in feasible_candidates(graph, choice):
            if max_policies is not None and seen >= max_policies:
                raise _exhausted(max_policies, "scoring assembled policies")
            seen += 1
            current = dag_score(graph, trial)
            if score is None or current < score:
                best, score = trial, current
    except SearchBudgetExceeded:
        if mode == "proved" or best is None:
            raise
        return DAGSelection(best, seen, False, True)
    if best is None:
        raise _no_policy()
    return DAGSelection(best, seen, True, False)
