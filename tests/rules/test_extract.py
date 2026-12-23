from dataclasses import replace
from functools import reduce
from itertools import product
from math import prod
from operator import add, matmul
from random import Random

import numpy as np
import pytest

import structax as stx
from structax import kernels
from structax.families.block import algebra as structured
from structax.generic import closure
from structax.ir import Value
from structax.ir.program import deepest_repeats
from structax.operators import Diagonal, Product, Sum, mapped_direct_sum
from structax.planner.assemble import assemble
from structax.planner.extract import choice_score, extract, select, total
from structax.planner.fusion import ColumnAgreement
from structax.planner.goals import Answer, Candidate, CandidateCost, Form, GoalGraph, operand
from structax.planner.internal_queries import JointQuery
from structax.planner.search import search
from structax.planner.structure import separate_inputs
from structax.queries import Apply, DiagonalEntries, Trace
from structax.rules import Rules, ask, factorization, guard, reduction, require
from structax.rules import (
    forms as factored_forms,
)


@reduction(Trace)
def trace_diagonal(a: Diagonal):
    return kernels.sum(a.values)


@reduction(Trace)
def trace_negated_diagonal(a: Diagonal):
    return -kernels.sum(-a.values)


def _graph(queries, rules, **limits):
    return search(
        separate_inputs(queries)[0], Rules(rules), stx.Limits(**limits), verify_residuals=True
    )


def _numeric_flops(graph, choice):
    """Compare the value algorithms separately from mandatory output validation."""
    assembled = assemble(graph, choice)
    checks = set(assembled.checks)
    return float(sum(ins.work.flops for ins in assembled.program.body if ins not in checks))


def test_part_names_preserve_joint_form_order_and_sharing():
    axes = tuple(stx.diag(Value((2,), np.float64)) for _ in range(3))
    shape = factored_forms.separated
    common, *diagonals = zip(
        (shape.part_names[0],) + (shape.part_names[1],) * len(axes), shape.parts(axes), strict=True
    )
    assert common[0] == "common basis"
    for (role, part), axis in zip(diagonals, axes, strict=True):
        assert role == "diagonal factor" and part is axis

    without_labels = factored_forms.FactoredForm(shape.name, shape.parts)
    source = operand(axes, "jax")
    assert without_labels.part_names == ()
    assert len({Form(source, shape), Form(source, without_labels)}) == 1


def test_independent_alternatives_fit_a_linear_extraction_budget():
    count = 24
    queries = tuple(stx.trace(stx.diag(np.arange(4.0) + i)) for i in range(count))
    graph = _graph(queries, (trace_negated_diagonal, trace_diagonal), search_budget=3 * count)
    choice = extract(graph)
    assert [choice[root].rule for root, _ in graph.roots] == [trace_diagonal] * count
    assert _numeric_flops(graph, choice) == 4 * count


def test_extraction_budget_exhaustion_even_after_a_feasible_choice():
    rules = (apply_in_sequence, form_product, apply_form, contract_trace, trace_form)
    graph = _graph(_quantities(3), rules)
    graph = replace(graph, limits=replace(graph.limits, search_budget=1))
    assert graph.complete
    with pytest.raises(stx.SearchBudgetExceeded, match="budget 1"):
        extract(graph)
    with pytest.raises(stx.SearchBudgetExceeded, match="expanding the goals"):
        extract(replace(graph, complete=False))


def test_one_root_with_many_independent_subqueries_fits_a_linear_budget():
    @reduction(Trace)
    def trace_unweighted_sum(a: Sum):
        return reduce(add, (ask(stx.trace(part)) for part in a.terms))

    count = 22
    matrix = reduce(add, (stx.diag(np.arange(4.0) + i) for i in range(count)))
    rules = (trace_unweighted_sum, trace_negated_diagonal, trace_diagonal)
    graph = _graph(stx.trace(matrix), rules, search_budget=4 * count)
    choice = extract(graph)
    assert len(choice) == count + 1
    assert _numeric_flops(graph, choice) == count * 4 + count - 1


@reduction(Apply)
def apply_in_sequence(a: Product, vector):
    left, right = a.factors
    return left.matrix @ (right.matrix @ vector)


@reduction(Apply)
def apply_stored_product(a: Product, vector):
    left, right = a.factors
    return (left.matrix @ right.matrix) @ vector


@reduction(Trace)
def contract_trace(a: Product):
    left, right = a.factors
    return kernels.sum(left.matrix * right.matrix.T)


@reduction(Trace)
def trace_stored_product(a: Product):
    left, right = a.factors
    return kernels.sum(kernels.diagonal(left.matrix @ right.matrix))


@factorization(factored_forms.dense)
def form_product(a: Product):
    left, right = a.factors
    return stx.dense(left.matrix @ right.matrix)


def stored(a):
    return (factored_forms.FormRequest(a, factored_forms.dense),)


@reduction(Apply, forms=stored)
def apply_form(a: Product, forms, vector):
    return forms[0].matvec(vector)


@reduction(Trace, forms=stored)
def trace_form(a: Product, forms):
    value = kernels.sum(kernels.diagonal(forms[0].matrix))
    for _ in range(6):
        value = -value
    return value


def _quantities(inner):
    left = np.arange(2 * inner, dtype=float).reshape(2, inner)
    right = np.arange(2 * inner, dtype=float).reshape(inner, 2)
    matrix = stx.dense(left) @ stx.dense(right)
    return stx.apply(matrix, np.array([-1.0, 2.0])), stx.trace(matrix)


def test_selection_counts_intersections_only_when_the_rules_request_a_form():
    rules = (apply_in_sequence, apply_stored_product, contract_trace, trace_stored_product)
    graph = _graph(_quantities(3), rules)
    assert all(not c.needs for cs in graph.candidates.values() for c in cs)
    selected = extract(graph)
    assert tuple(selected[g].rule for g, _ in graph.roots) == (
        apply_in_sequence,
        contract_trace,
    )
    assert _numeric_flops(graph, selected) == 24
    # With the stored-product rules forced, assembly still merges their matmul.
    forced = _graph(_quantities(3), (apply_stored_product, trace_stored_product))
    assert _numeric_flops(forced, extract(forced)) == 18


def test_a_memory_limit_checks_the_winner():
    apply, _ = _quantities(8)
    rules = (apply_in_sequence, apply_stored_product)
    graph = _graph(apply, rules, max_stored_entries=7)
    choice = extract(graph)
    assert choice[graph.roots[0][0]].rule is apply_in_sequence
    with pytest.raises(stx.PlanningError, match="stored_entries"):
        total(graph, choice)


def test_an_answer_costs_per_use_and_its_form_only_once():
    first, _ = _quantities(3)
    second = stx.apply(first.operator, np.array([4.0, -1.0]))
    graph = _graph((first, second), (apply_in_sequence, form_product, apply_form))
    assert graph.roots[0][0] == graph.roots[1][0]
    selected = extract(graph)
    assert selected[graph.roots[0][0]].rule is apply_form
    assert _numeric_flops(graph, selected) == 20


def test_checks_are_executed_but_do_not_choose_the_value_algorithm():
    @reduction(Trace)
    def trace_finite_diagonal(a: Diagonal):
        finite = require(kernels.all(kernels.isfinite(a.values)))
        return guard(kernels.sum(a.values), finite)

    query = stx.trace(stx.diag(np.arange(7.0)))
    graph = _graph(query, (trace_negated_diagonal, trace_finite_diagonal))
    choice = extract(graph)
    selected = choice[graph.roots[0][0]]
    assert selected.rule is trace_finite_diagonal
    assert selected.cost.work.flops == 7
    assert total(graph, choice).flops > selected.cost.work.flops


def test_each_dense_request_can_use_the_cheapest_producer():
    @factorization(factored_forms.dense)
    def form_negated_product(a: Product):
        left, right = a.factors
        return stx.dense(-((-left.matrix) @ right.matrix))

    graph = _graph(_quantities(3), (form_negated_product, form_product, apply_form, trace_form))
    choice = extract(graph)
    for root, _ in graph.roots:
        (candidate,) = graph.candidates[root]
        ((form, pinned),) = candidate.forms
        assert pinned is None
        assert choice[form].rule is form_product


def test_diagonal_by_columns_pays_for_one_product_per_column():
    @reduction(DiagonalEntries)
    def diagonal_product(a: Product):
        left, middle, right = a.factors
        return kernels.sum((left.matrix @ middle.matrix) * right.matrix.T, axis=1)

    n, r = 6, 5
    factors = (np.ones((n, r)), np.eye(r), np.ones((r, n)))
    operator = reduce(matmul, map(stx.dense, factors))
    rules = (
        diagonal_product,
        closure.diagonal_by_columns,
        closure.apply_product,
        closure.apply_leaf,
    )
    graph = _graph(stx.diagonal(operator), rules)
    ((root, _),) = graph.roots
    direct, by_columns = graph.candidates[root]
    assert extract(graph)[root] is direct

    ((apply, args, value, columns, times),) = by_columns.holes
    assert int(times) == n
    assert dict(apply.arguments)["vector"].repeats == (n,)
    assert graph.candidates[apply][0].params[-1].repeats == (n,)

    def with_fallback(candidate, alternatives=()):
        return replace(graph, candidates={**graph.candidates, root: (*alternatives, candidate)})

    forced = with_fallback(by_columns)
    inner_flops = 2 * n * r + r**2
    assert _policy_cost(forced, extract(forced))[1] == by_columns.cost.work.flops + n * inner_flops

    # With the same kernels, charging only one column would choose the other algorithm.
    one = replace(by_columns, holes=((apply, args, value, columns, 1),))
    assert extract(with_fallback(one, (direct,)))[root] is one


def test_a_form_of_each_slice_is_paid_per_block():
    count, rows, inner = 4, 2, 3
    rng = np.random.default_rng(6)
    left = rng.integers(-3, 4, size=(count, rows, inner)).astype(np.float32)
    right = rng.integers(-3, 4, size=(count, inner, rows)).astype(np.float32)
    rhs = rng.integers(-3, 4, size=(count, rows)).astype(np.float32)
    operator = mapped_direct_sum(lambda a, b: stx.dense(a) @ stx.dense(b), left, right)
    query = stx.apply(operator, rhs.reshape(-1))
    base = Rules((structured.blockwise, form_product))
    direct, formed, both = (
        stx.plan(query, rules=rules, verify_residuals=False)
        for rules in (
            base.extend(apply_in_sequence),
            base.extend(apply_form),
            base.extend(apply_in_sequence, apply_form),
        )
    )
    answer = both.results(query)
    expected = (left @ (right @ rhs[..., None])).reshape(-1)
    np.testing.assert_allclose(answer.value, expected)
    assert answer.ok
    assert apply_in_sequence in [step.rule for step in both._choice.values()]
    assert both._program.work == direct._program.work
    assert formed._program.work.flops - direct._program.work.flops == count * rows**2
    (chosen_form,) = [g for g in formed._choice if isinstance(g, Form)]
    assert deepest_repeats(chosen_form.operators.values) == (count,)
    assert (
        _policy_cost(formed._graph, formed._choice)[1]
        - _policy_cost(direct._graph, direct._choice)[1]
        == count * rows**2
    )


def _random_graph(seed, with_joint):
    rng = Random(seed)
    groups = {}
    for index in range(7):
        repeats = rng.choice(((), (0,), (2,), (2, 3)))
        values = Value((index + 1,), np.dtype("float64"), repeats=repeats)
        subject = operand(stx.diag(values), "jax")
        goal = (
            Form(subject, factored_forms.dense)
            if index in (0, 2, 4)
            else Answer(Trace, subject, None, ())
        )
        if with_joint and index == 3:
            goal = Answer(JointQuery, subject, None, (), variant=0)
        candidates = []
        for _ in range(rng.randint(1, 3)):
            forms, holes = [], []
            children = rng.choices(tuple(groups), k=rng.randrange(4)) if groups else ()
            for child in children:
                if isinstance(child, Form):
                    forms.append((child, rng.choice((None, *groups[child]))))
                else:
                    times = rng.randrange(4)
                    holes.append((child, (), (), False, kernels.Poly.symbol("k", times)))
            candidates.append(
                Candidate(
                    goal=goal,
                    rule=None,
                    operator=subject,
                    rewrites=(),
                    forms=tuple(forms),
                    params=(),
                    holes=tuple(holes),
                    body=(),
                    result=None,
                    cost=CandidateCost(
                        work=kernels.Work(rng.randrange(9), rng.randrange(5)),
                        size=rng.randrange(4),
                        seconds=(index + len(candidates)) % 5,
                        action_calls=(seed + index + len(candidates)) % 4 if with_joint else 0,
                    ),
                )
            )
        groups[goal] = tuple(candidates)
    first, second = tuple(groups)[-2:]
    roots = tuple((goal, ()) for goal in (first, second, first))
    return GoalGraph(
        (), roots, groups, {}, True, None, Rules(()), stx.Limits(), False, {}, np.dtype("float64")
    )


def _policy_cost(graph, policy):
    charged = set()
    work = []

    def visit(goal, calls):
        choice = policy[goal]
        if isinstance(goal, Form) or goal.query is JointQuery:
            if goal in charged:
                return True
            charged.add(goal)
            calls = (
                prod(map(int, deepest_repeats(goal.operators.values)))
                if isinstance(goal, Form)
                else 1
            )
        first = choice.cost.action_calls if graph.limits.cost_model is None else choice.cost.seconds
        # At fixed sizes the exact values add linearly. Avoid expanding the
        # same symbolic polynomials for every policy in the exhaustive oracle.
        amount = choice.cost.work
        work.append(
            (
                calls * first,
                calls * amount.flops.value,
                calls * amount.stored_entries.value,
                calls * choice.cost.size,
            )
        )
        if any(pin is not None and pin is not policy[form] for form, pin in choice.forms):
            return False
        return all(visit(form, 1) for form, _ in choice.forms) and all(
            visit(child, calls * int(times)) for child, _, _, _, times in choice.holes
        )

    if all(visit(goal, 1) for goal, _ in graph.roots):
        return tuple(map(sum, zip(*work, strict=True)))
    return None


@pytest.mark.parametrize(
    "target", [None, stx.api.HardwareProfile("oracle", flops_per_second=100, bytes_per_second=10)]
)
@pytest.mark.parametrize("with_joint", [False, True])
def test_shared_and_repeated_goals_match_exhaustive_selection(target, with_joint):
    for seed in range(64):
        graph = _random_graph(seed, with_joint)
        graph = replace(graph, limits=replace(graph.limits, cost_model=target))
        scores = (
            _policy_cost(graph, dict(zip(graph.candidates, choices, strict=True)))
            for choices in product(*graph.candidates.values())
        )
        optimum = min((score for score in scores if score is not None), default=None)
        choice = select(graph)
        assert (choice is None) == (optimum is None), seed
        if choice is not None:
            assert _policy_cost(graph, choice) == optimum, seed


def _reachable_policies(graph):
    def visit(pending, chosen):
        if not pending:
            yield chosen
            return
        (goal, pin), *rest = pending
        if goal in chosen:
            if pin is None or chosen[goal] is pin:
                yield from visit(rest, chosen)
            return
        for candidate in graph.candidates[goal] if pin is None else (pin,):
            children = [*candidate.forms, *((hole[0], None) for hole in candidate.holes)]
            yield from visit(children + rest, {**chosen, goal: candidate})

    return visit([(goal, None) for goal, _ in graph.roots], {})


def test_cost_matches_exhaustive_policies_on_gram_chains_and_ordinary_workloads():
    matrix = 2 * np.eye(5) + 0.2
    a, b = (stx.dense(x, stx.positive_definite) for x in (matrix, 2 * matrix))
    y = np.ones(5)
    plans = [
        stx.plan(stx.apply(a @ b, y), rules=Rules((closure.apply_leaf, closure.apply_product))),
        stx.plan((stx.solve(a, y), stx.logdet(a))),
        stx.plan(stx.solve(stx.kron(a, b), np.ones(25))),
    ]
    factors = []
    for i in range(6):
        r = stx.selection((i + np.arange(4, dtype=np.int32)) % 3, 3)
        factors.append(r.H @ r)
        if len(factors) >= 2:
            query = stx.diagonal(reduce(matmul, factors))
            plans.append(stx.plan(query, limits=stx.Limits(max_dense_entries=0)))
    for plan in plans:
        graph = plan._graph
        optimum = min(_policy_cost(graph, policy) for policy in _reachable_policies(graph))
        assert _policy_cost(graph, plan._choice) == optimum


@pytest.mark.parametrize(
    "profile", [None, stx.api.HardwareProfile("oracle", flops_per_second=100, bytes_per_second=10)]
)
def test_overlapping_joint_proposals_compete_globally_with_independent_calls(profile):
    operator = operand(stx.diag(Value((3,), np.dtype("float64"))), "jax")
    roots = [Answer(Trace, operator, None, (), variant=i) for i in range(4)]
    proposals = [(0, 1), (1, 2), (1, 2, 3)]
    joint = [Answer(JointQuery, operator, None, (), variant=i) for i in range(len(proposals))]

    def candidate(goal, action_calls, seconds, needs=()):
        return Candidate(
            goal,
            None,
            operator,
            (),
            (),
            (),
            needs,
            (),
            None,
            cost=CandidateCost(kernels.Work(flops=1), seconds=seconds, action_calls=action_calls),
        )

    candidates = {g: [candidate(g, 8, 3)] for g in roots}
    for g, indices, calls, seconds in zip(joint, proposals, (13, 15, 12), (1, 5, 15), strict=True):
        candidates[g] = [candidate(g, calls, seconds)]
        for i in indices:
            candidates[roots[i]].append(candidate(roots[i], 0, 0, ((g, (), (), True, 1),)))
    graph = GoalGraph(
        (),
        tuple((g, ()) for g in roots),
        candidates,
        {},
        True,
        None,
        Rules(()),
        stx.Limits(cost_model=profile),
        False,
        {},
        np.dtype("float64"),
    )
    chosen = select(graph)
    expected = joint[-1] if profile is None else joint[0]
    assert [g for g in chosen if g.query is JointQuery] == [expected]
    score = choice_score(graph, chosen)
    assert score[0] == (20 if profile is None else 7)
    assert score == min(_policy_cost(graph, p) for p in _reachable_policies(graph))


def test_compatible_packed_actions_match_exhaustive_selection():
    operator = operand(stx.diag(Value((3,), np.dtype("float64"))), "jax")
    x, y, first, second = (Answer(Trace, operator, None, (), variant=i) for i in range(4))
    joint = Answer(JointQuery, operator, None, ())

    def candidate(goal, cost, *uses, index=0, agreement=None):
        holes = tuple((child, (), (), True, n) for child, n in uses)
        return Candidate(
            goal,
            None,
            operator,
            (),
            (),
            (),
            holes,
            (),
            None,
            cost=CandidateCost(kernels.Work(flops=cost)),
            choice_index=index,
            column_agreement=agreement,
        )

    # The independent second answer may call x many times. Pinning its implementation
    # to match the joint callback must keep paying for each use of x.
    for seed in range(32):
        rng = np.random.default_rng(seed)
        costs = rng.integers(1, 20, 6).tolist()
        groups = {
            x: [candidate(x, costs[0]), candidate(x, costs[1], index=1)],
            y: [candidate(y, costs[2]), candidate(y, costs[3], index=1)],
            first: [candidate(first, costs[4]), candidate(first, 0, (joint, 1))],
            second: [candidate(second, costs[5], (x, 3)), candidate(second, 0, (joint, 1))],
        }
        packed = (("action", (x,)), ("action", (y,)))
        independent = (((("action", (x,)),),),)
        agreement = ColumnAgreement(packed, independent, groups)
        groups[joint] = [candidate(joint, 0, (x, 1), (y, 1), agreement=agreement)]
        graph = GoalGraph(
            (),
            ((first, ()), (second, ())),
            groups,
            {},
            True,
            None,
            Rules(()),
            stx.Limits(),
            False,
            {},
            np.dtype("float64"),
        )
        candidates = (
            _policy_cost(graph, policy)
            for policy in _reachable_policies(graph)
            if joint not in policy or policy[x].choice_index == policy[y].choice_index
        )
        assert _policy_cost(graph, select(graph)) == min(candidates), seed


def test_one_independent_goal_cannot_use_different_producers_in_two_callbacks():
    operator = operand(stx.diag(Value((3,), np.dtype("float64"))), "jax")
    x, y, scalar = (Answer(Trace, operator, None, (), variant=i) for i in range(3))
    domains = {
        g: [Candidate(g, None, operator, (), (), (), (), (), None, choice_index=i) for i in (0, 1)]
        for g in (x, y, scalar)
    }
    roles = ("action", "precondition")
    packed = tuple((name, (g,)) for name, g in zip(roles, (x, y), strict=True))
    independent = ((tuple((name, (scalar,)) for name in roles),),)
    agreement = ColumnAgreement(packed, independent, domains)
    selected = {x: domains[x][0], y: domains[y][1]}
    assert not agreement.compatible(selected.get, budget=10)
    selected[y] = domains[y][0]
    assert agreement.compatible(selected.get, budget=10)


@pytest.mark.parametrize("resource", ["flops", "stored_entries"])
def test_a_work_cap_can_select_independent_cg_calls_instead_of_one_batch(resource):
    n = 5
    diagonal = np.arange(1.0, n + 1)
    matrix = stx.dense(np.diag(diagonal), stx.positive_definite)
    method = stx.methods.CG(max_iterations=n + 1, preconditioner=None)
    questions = tuple(stx.solve(matrix, b, method=method) for b in (diagonal, np.ones(n)))
    independent = stx.plan(questions, rules=stx.api.default_rules.without("shared_krylov"))
    batched = stx.plan(questions)
    assert any(step.op == "batched_conjugate_gradient" for step in batched._program.body)
    cap = int(getattr(independent._program.work, resource))
    assert getattr(batched._program.work, resource) > cap
    limited = stx.plan(
        questions,
        limits=stx.Limits(
            **{{"flops": "max_flops", "stored_entries": "max_stored_entries"}[resource]: cap}
        ),
    )
    assert getattr(limited._program.work, resource) <= cap
    assert all(step.op != "batched_conjugate_gradient" for step in limited._program.body)
    for answer, expected in zip(
        limited.results(questions), (np.ones(n), 1 / diagonal), strict=True
    ):
        assert answer.ok
        np.testing.assert_allclose(answer.value, expected, rtol=1e-5)


def test_column_agreement_keeps_shared_subtrees_as_a_dag():
    operator = operand(stx.diag(Value((3,), np.dtype("float64"))), "jax")
    domains, selected = {}, {}
    roots = []
    for width in range(2):
        previous = None
        for depth in range(28):
            goal = Answer(Trace, operator, None, (), variant=width * 28 + depth)
            holes = () if previous is None else ((previous, (), (), True, 1),) * 2
            candidate = Candidate(goal, None, operator, (), (), (), holes, (), None)
            domains[goal] = (candidate,)
            if width == 0:
                selected[goal] = candidate
            previous = goal
        roots.append(previous)
    packed = (("action", (roots[0],)),)
    independent = (((("action", (roots[1],)),),),)
    assert ColumnAgreement(packed, independent, domains).compatible(selected.get, budget=0)


def test_column_agreement_budget_bounds_backtracking_over_pinned_forms():
    from structax.rules import forms as factored_forms

    operator = operand(stx.diag(Value((3,), np.dtype("float64"))), "jax")
    packed, independent = (Answer(Trace, operator, None, (), variant=i) for i in (0, 1))
    form = Form(operator, factored_forms.diagonal)
    first, second = (
        Candidate(form, None, operator, (), (), (), (), (), None, choice_index=i) for i in (0, 1)
    )
    expected = Candidate(packed, None, operator, (), ((form, first),), (), (), (), None)
    choices = tuple(
        Candidate(independent, None, operator, (), ((form, producer),), (), (), (), None)
        for producer in (second, first)
    )
    domains = {packed: (expected,), independent: choices, form: (first, second)}
    agreement = ColumnAgreement(
        (("action", (packed,)),), (((("action", (independent,)),),),), domains
    )
    selected = {packed: expected, form: first}
    with pytest.raises(stx.SearchBudgetExceeded, match="matching independent columns"):
        agreement.compatible(selected.get, budget=0)
    assert agreement.compatible(selected.get, budget=1)
