"""Captured factory storage, independent blocks and axis-sized formation limits."""

from dataclasses import dataclass, field, replace
from math import ceil
from time import perf_counter
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases

import structax as stx
from structax import kernels
from structax.errors import Unsupported
from structax.generic import closure, factorizations
from structax.ir import Region, ask
from structax.operators import Dense, Diagonal, Product, mapped_direct_sum
from structax.planner.goals import Form
from structax.planner.structure import bind_inputs, input_slots, separate_inputs
from structax.queries import Apply, LeastSquares, LogDet, Trace, lstsq
from structax.rules import Rules, derivative, factorization, reduction, rewrite
from structax.rules import (
    forms as factored_forms,
)


def _numeric_work(plan):
    """Compare algorithm work independently of each answer's output validation."""
    cost = plan.cost()
    return cost.factor + sum(cost.queries.values(), kernels.Work())


def test_deep_recursive_reduction():
    @reduction(Trace)
    def peel(a: Diagonal):
        head = a.values[0]
        if a.shape[0] == 1:
            return head
        return head + ask(stx.trace(stx.diag(a.values[1:])))

    with stx.use_backend("numpy"):
        values = np.arange(1.0, 106.0)
        query = stx.trace(stx.diag(values))
        plan = stx.plan(query, rules=Rules((peel,)))
        np.testing.assert_array_equal(plan(query), values.sum())


def test_reduction_choices_have_their_own_subqueries_cost_and_refusals():
    @reduction(
        Trace, choices=lambda a: ((("unit columns", a), True), (("stored diagonal", a), False))
    )
    def trace_by(a: Diagonal, *, choice):
        if choice:
            matrix = ask(a @ kernels.eye(n=a.shape[0], dtype=a.dtype))
            return kernels.sum(kernels.diagonal(matrix))
        return kernels.sum(ask(stx.diagonal(a)))

    query = stx.trace(stx.diag(np.array([3.0, 4.0])))
    # Applying a structured operator to all unit columns really does
    # materialize it. The cheaper diagonal choice needs no such allowance.
    with pytest.raises(stx.PlanningError, match="max_dense_entries"):
        stx.plan(query, rules=Rules((trace_by, closure.apply_leaf)))
    diagonal = Rules((trace_by, closure.apply_leaf, closure.diagonal_stored))
    assert stx.compute(query, rules=diagonal, limits=stx.Limits(max_dense_entries=0)) == 7
    permitted = stx.Limits(max_dense_entries=4)
    for routes, label in (
        ((closure.apply_leaf, closure.diagonal_stored), "stored diagonal"),
        ((closure.apply_leaf,), "unit columns"),
    ):
        plan = stx.plan(query, rules=Rules((trace_by, *routes)), limits=permitted)
        assert f"trace_by  (K)  [{label}: K]" in plan.explain()
        assert plan(query) == 7

    with pytest.raises(stx.PlanningError) as failed:
        stx.plan(query, rules=Rules((trace_by,)), limits=permitted)
    assert "trace_by [unit columns: K]: needs apply(…)" in str(failed.value)
    assert "trace_by [stored diagonal: K]: needs diagonal(…)" in str(failed.value)


def test_distinct_reduction_choices_share_a_diagonal_subquery_with_another_root():
    @reduction(Trace, choices=lambda a: ((("row sum", a), True), (("sum", a), False)))
    def trace_by(a: Dense, *, choice):
        d = ask(stx.diagonal(a))
        if choice:
            d = kernels.eye(n=a.shape[0], dtype=a.dtype) @ d
        return kernels.sum(d)

    @reduction(Trace)
    def ordinary(a: Dense):
        return kernels.sum(ask(stx.diagonal(a)))

    a = stx.dense(np.eye(4))
    workload = stx.trace(a), stx.diagonal(a)
    plan = stx.plan(workload, rules=Rules((trace_by, closure.diagonal_stored)))
    (trace_goal, _), (diagonal_goal, _) = plan._graph.roots
    alternatives = plan._graph.candidates[trace_goal]
    assert [c.choice_label[0] for c in alternatives] == ["row sum", "sum"]
    assert len(set(alternatives)) == 2
    assert all(c.needs == (diagonal_goal,) for c in alternatives)
    assert plan._choice[trace_goal].choice_label[0] == "sum"
    assert sum(i.op == "diagonal" for i in plan._program.body) == 1
    baseline = stx.plan(workload[0], rules=Rules((ordinary, closure.diagonal_stored)))
    assert _numeric_work(plan) == _numeric_work(baseline)


def test_a_reduction_cannot_compute_a_weight_while_enumerating_choices():
    def options(a):
        yield ("doubled", a), a.values * 2

    @reduction(Trace, choices=options)
    def bad_trace(a: Diagonal, *, choice):
        return kernels.sum(choice) / 2

    with pytest.raises(ValueError, match="bad_trace: choices must read structure only"):
        stx.plan(stx.trace(stx.diag(np.array([3.0]))), rules=Rules((bad_trace,)))


def test_rewrite_choice_labels_name_the_chosen_factor_and_each_failed_choice():
    def choices(a):
        return ((("factor", part), i) for i, part in enumerate(a.factors))

    @rewrite(choices=choices)
    def diagonal_product(a: Product, *, choice):
        if choice == 0:
            raise Unsupported("use the second factor")
        yield stx.diag(a.factors[choice].values * a.factors[1 - choice].values)

    a = stx.diag(np.array([2.0, 3.0])) @ stx.diag(np.array([4.0, 5.0]))
    query = a @ np.ones(2)
    plan = stx.plan(query, rules=Rules((diagonal_product, closure.apply_leaf)))
    assert "diagonal_product  (K)  [factor: K.factors[1]]" in plan.explain()
    np.testing.assert_array_equal(plan(query), [8, 15])
    nested = stx.block_diag(stx.identity(1), a) @ np.ones(3)
    rules = Rules((diagonal_product, closure.apply_leaf, closure.apply_block_diagonal))
    joint = stx.plan((stx.identity(1) @ np.ones(1), nested), rules=rules)
    assert "[factor: K[1].blocks[1].factors[1]]" in joint.explain()
    with pytest.raises(stx.PlanningError) as refused:
        stx.plan(query, rules=Rules((diagonal_product, closure.apply_sum)))
    assert "[factor: K.factors[0]]: use the second factor" in str(refused.value)
    assert "[factor: K.factors[1]]: no further rule supplies apply" in str(refused.value)


def test_a_shared_update_lists_both_paths_and_keeps_the_positive_base():
    u1 = np.arange(1.0, 6.0)[:, None] / 5
    u2 = np.arange(5.0, 0.0, -1.0)[:, None] / 5
    matrix = stx.identity(5) + 2 * stx.low_rank(u1) - 0.1 * stx.low_rank(u2)
    query = stx.logdet(matrix)
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=1))
    root, _ = plan._graph.roots[0]
    step = plan._choice[root]
    assert step.rule is closure.logdet_lowrank_update
    assert "logdet_lowrank_update  (K)  [update: K.terms[2]]" in plan.explain()
    base, core = step.needs
    assert base.query is LogDet and core.query is LogDet
    assert base.operator.read().weights == (1, 2)
    assert core.operator.read().shape == (1, 1)
    result = plan.results(query)
    assert result.ok
    np.testing.assert_allclose(
        result.value, np.linalg.slogdet(np.eye(5) + 2 * u1 @ u1.T - 0.1 * u2 @ u2.T)[1]
    )


def test_truncation_checks_small_kept_directions_in_the_original_residual():
    @reduction(LeastSquares)
    def candidate(a: Diagonal, vector, rtol):
        return a.matvec(vector)

    operator = stx.diag(np.array([1.0, 1e-9, 1e-12]))
    b = np.array([[1.0, 1.0], [1e-6, 0.0], [10.0, 10.0]])
    answer = stx.results(lstsq(operator, b, rtol=1e-10), rules=Rules((candidate,)))
    x = operator.values[:, None] * b
    residual = (b - operator.values[:, None] * x)[:2]
    expected = np.linalg.norm(residual, axis=0) / (
        np.linalg.norm(x, axis=0) + np.linalg.norm(b, axis=0)
    )
    np.testing.assert_allclose(answer.diagnostics.backward_error, expected, atol=0)
    np.testing.assert_array_equal(answer.status, [stx.Status.UNRESOLVED, stx.Status.OK])


def test_two_matching_pullbacks_are_reported_before_either_is_traced():
    @derivative(Apply, where=lambda query: isinstance(query.operator, Dense))
    def extra(query, value, cotangent):
        raise AssertionError("an ambiguous rule was traced")

    query = stx.apply(stx.dense(np.eye(2)), np.ones(2))
    plan = stx.plan(query, rules=stx.api.default_rules.extend(extra))
    with pytest.raises(stx.Unsupported, match="ambiguous derivative rules.*extra"):
        _ = plan._reverse.scalar_program


@pytest.mark.parametrize("method", [stx.methods.Lanczos(), stx.methods.LOBPCG()])
def test_a_named_eigenvalue_iteration_requires_an_explicit_random_key(method):
    a = stx.diag(np.arange(1.0, 5.0), stx.hermitian)
    with pytest.raises(stx.PlanningError, match="pass key="):
        stx.plan(stx.eigvals(a, k=1, method=method))


def test_lsmr_refuses_a_user_specified_rank_cutoff():
    a = stx.dense(np.arange(12.0).reshape(4, 3))
    query = lstsq(a, np.ones(4), rtol=1e-3, method=stx.methods.LSMR())
    with pytest.raises(stx.PlanningError, match="cannot truncate"):
        stx.plan(query)


@pytest.mark.slow
@pytest.mark.parametrize("build", (lambda a, b: a @ b, stx.kron, stx.block_diag))
def test_named_solve_uses_the_original_composite_coefficient(build):
    a = stx.dense(np.array([[3.0, -1.0], [0.2, 2.0]]))
    b = stx.dense(np.array([[1.2, 0.4], [0.1, 2.0]]))
    operator = build(a, b)
    matrix = operator.matvec(np.eye(operator.shape[1]))
    rhs = np.arange(operator.shape[0], dtype=float) + 1
    called = []

    def factory(coefficient):
        called.append(type(coefficient))
        return stx.identity(coefficient.shape[0])

    query = stx.solve(operator, rhs, method=stx.methods.GMRES(preconditioner=factory, rtol=1e-12))
    answer = stx.results(query)
    assert called == [type(operator)]
    assert answer.ok
    np.testing.assert_allclose(answer.value, np.linalg.solve(matrix, rhs))


def test_partial_separation_serves_when_full_separation_is_removed():
    a, b, c, d = (
        stx.dense(np.diag(np.arange(1.0, n + 1)) + shift * np.eye(n), stx.positive_definite)
        for n, shift in ((4, 0), (3, 1), (4, 2), (3, 3))
    )
    matrix = stx.kron(a, b) + stx.kron(c, d)
    rhs = np.ones(12)
    query = stx.solve(matrix, rhs)
    full = stx.plan(query)
    assert "separate_axes" in full.explain()
    plan = stx.plan(query, rules=stx.api.default_rules.without("separate_axes"))
    assert "separate_one_axis" in plan.explain()
    result = plan.results(query)
    assert result.ok
    np.testing.assert_allclose(result.value, np.linalg.solve(matrix.matvec(np.eye(12)), rhs))
    limit = ceil(plan._program.work.flops.value)
    assert limit < full._program.work.flops.value
    capped = stx.plan(query, limits=stx.Limits(max_flops=limit))
    assert "separate_one_axis" in capped.explain()
    assert capped._program.work.flops.value <= limit


def test_rule_receives_the_requests_of_its_chosen_alternative():
    def options(a):
        left, right = a.factors
        return (
            (
                factored_forms.FormRequest(left, factored_forms.sqrt_factor),
                factored_forms.FormRequest(right, factored_forms.sqrt_factor),
            ),
            (
                factored_forms.FormRequest(right, factored_forms.dense),
                factored_forms.FormRequest(left, factored_forms.dense),
            ),
        )

    @reduction(Apply, forms=options)
    def apply_product(a: Product, forms, vector, *, requests):
        assert requests == options(a)[1]
        right, left = forms
        return left.matvec(right.matvec(vector))

    left = np.array([[1.0, 2.0], [3.0, 4.0]])
    right = np.array([[2.0, 0.0], [0.0, 3.0]])
    vector = np.array([2.0, 1.0])
    query = stx.apply(stx.dense(left) @ stx.dense(right), vector)
    answer = stx.results(query, rules=Rules((apply_product,)))
    assert answer.ok
    np.testing.assert_allclose(answer.value, left @ right @ vector)


def test_joint_choice_reuses_a_product_that_neither_query_would_form_alone():
    @factorization(factored_forms.dense)
    def form_product(a: Product):
        left, right = a.factors
        return stx.dense(left.matrix @ right.matrix)

    def stored(a):
        return (factored_forms.FormRequest(a, factored_forms.dense),)

    @reduction(Apply, forms=stored)
    def apply_stored(a: Product, forms, vector):
        (matrix,) = forms
        return matrix.matvec(vector)

    @reduction(Trace, forms=stored)
    def trace_stored(a: Product, forms):
        (matrix,) = forms
        return kernels.sum(kernels.diagonal(matrix.matrix))

    rules = Rules(
        (
            closure.apply_leaf,
            closure.apply_product,
            closure.trace_of_stored_product,
            form_product,
            apply_stored,
            trace_stored,
        )
    )
    left = np.arange(6.0).reshape(2, 3)
    right = np.arange(1.0, 7.0).reshape(3, 2)
    vector = np.array([2.0, -1.0])
    product = stx.dense(left) @ stx.dense(right)
    queries = (stx.apply(product, vector), stx.trace(product))

    def root_rules(plan):
        return tuple(plan._choice[root].rule for root, _ in plan._graph.roots)

    separate = [stx.plan(query, rules=rules) for query in queries]
    assert root_rules(separate[0]) == (closure.apply_product,)
    assert root_rules(separate[1]) == (closure.trace_of_stored_product,)
    together = stx.plan(queries, rules=rules)
    assert root_rules(together) == (apply_stored, trace_stored)
    assert sum(step.rule is form_product for step in together._choice.values()) == 1
    assert float(_numeric_work(together).flops) == 18
    assert sum(float(_numeric_work(plan).flops) for plan in separate) == 24

    applied, traced = together(queries)
    expected = left @ right
    np.testing.assert_allclose(applied, expected @ vector)
    np.testing.assert_allclose(traced, np.trace(expected))


def test_assembly_repeats_the_same_instruction_order_and_guard_dependencies():
    from structax.planner.assemble import assemble

    a = stx.dense(np.array([[3.0, 0.5], [0.5, 2.0]]), stx.positive_definite)
    b = np.array([1.0, -1.0])
    plan = stx.plan((stx.solve(a, b), stx.logdet(a)))

    def listing(program):
        positions = {v: i for i, v in enumerate(program.inputs)}
        operations = []
        for ins in program.body:
            args = tuple(positions[v] for v in ins.inputs)
            options = tuple((k, repr(v)) for k, v in ins.static)
            for out in ins.outputs:
                positions[out] = len(positions)
            guards = tuple(tuple(positions[g] for g in v.guards) for v in ins.outputs)
            operations.append((ins.op, args, options, guards))
        return operations

    expected = listing(plan._program)
    for _ in range(3):
        rebuilt = assemble(plan._graph, plan._choice)
        assert listing(rebuilt.program) == expected


def test_a_missing_property_of_a_joint_form_names_the_operand_to_change():
    @reduction(
        Trace, forms=lambda a: (factored_forms.FormRequest(a.factors, factored_forms.separated),)
    )
    def joint_trace(a: Product, forms):
        left, right = forms[0]
        identity = kernels.eye(n=a.shape[0], dtype=a.dtype)
        return kernels.sum(kernels.diagonal(left.matvec(right.matvec(identity))))

    a = stx.dense(np.eye(2), stx.positive_definite)
    b = stx.dense(np.diag([1.0, 2.0]))
    rules = Rules((joint_trace, factorizations.pencil))
    with pytest.raises(stx.PlanningError) as failed:
        stx.plan(stx.trace(a @ b), rules=rules)
    assert failed.value.options == ("stx.assume(K.factors[1], stx.hermitian)",)
    with pytest.raises(stx.PlanningError) as missing_both:
        stx.plan(stx.trace(stx.dense(np.eye(2)) @ b), rules=rules)
    assert missing_both.value.options == (
        "stx.assume(K.factors[0], stx.positive_definite) and "
        "stx.assume(K.factors[1], stx.hermitian)",
    )


def test_a_missing_backend_kernel_inside_a_region_is_refused_during_planning():
    @kernels.kernel(result=lambda x: (x.shape, x.dtype), flops=lambda x: 0)
    def unimplemented_copy(x): ...

    @reduction(Trace)
    def mapped_trace(a: Dense):
        diagonal = kernels.diagonal(a.matrix)
        return kernels.sum(kernels.map(unimplemented_copy, diagonal, count=a.shape[0]))

    query = stx.trace(stx.dense(np.eye(3)))
    with pytest.raises(
        stx.PlanningError, match="missing kernel unimplemented_copy on the jax backend"
    ):
        stx.plan(query, rules=Rules((mapped_trace,)))


@pytest.mark.torch
def test_directional_rule_runs_on_torch_and_respects_limits():
    torch = pytest.importorskip("torch")

    @reduction(Apply)
    def directional_apply(a: Dense, vector):
        return kernels.directional(a.matvec, (vector,), (vector,))

    query = stx.apply(stx.dense(torch.eye(2)), torch.ones(2))
    rules = Rules((directional_apply,))
    answer = stx.results(query, rules=rules)
    assert answer.ok
    torch.testing.assert_close(answer.value, torch.ones(2))
    with pytest.raises(stx.PlanningError) as limited:
        stx.plan(query, rules=rules, limits=stx.Limits(max_flops=0))
    assert limited.value.options == ("limits=stx.Limits(max_flops=25)",)


def test_nested_mapped_subqueries_keep_their_parameters_out_of_the_outer_captures():
    @reduction(Trace)
    def mapped_trace(a: Dense):
        rows = kernels.reshape(kernels.diagonal(a.matrix), shape=(2, 3, 4))

        def subtotal(block):
            def row_sum(row):
                return stx.rules.ask(stx.trace(stx.diag(row)))

            return kernels.sum(kernels.map(row_sum, block, count=3))

        return kernels.sum(kernels.map(subtotal, rows, count=2))

    @reduction(Trace)
    def sum_diagonal(a: Diagonal):
        return kernels.sum(a.values)

    matrix = np.diag(np.arange(24.0))
    query = stx.trace(stx.dense(matrix))
    plan = stx.plan(query, rules=Rules((mapped_trace, sum_diagonal)))
    step = plan._choice[plan._graph.roots[0][0]]
    (outer,) = (arg for ins in step.body for arg in ins.inputs if isinstance(arg, Region))
    (inner,) = (arg for ins in outer.body for arg in ins.inputs if isinstance(arg, Region))
    assert step.result.value.repeats == ()
    assert all(not v.repeats for v in outer.captures)
    assert all(len(v.repeats) <= 1 for v in inner.captures)
    np.testing.assert_allclose(plan(query), np.trace(matrix))


@pytest.mark.torch
def test_factor_and_its_status_use_the_operator_backend_with_or_without_a_factorization():
    torch = pytest.importorskip("torch")
    diagonal = torch.tensor([2.0, 3.0], dtype=torch.float64)
    rhs = torch.tensor([1.0, -2.0], dtype=torch.float64)
    for operator in (stx.diag(diagonal), stx.dense(diagonal.diag(), stx.positive_definite)):
        saved = stx.factor(operator, for_queries=(stx.solve,))
        assert isinstance(saved.status, torch.Tensor)
        result = stx.results(stx.solve(saved, rhs))
        assert result.ok
        torch.testing.assert_close(result.value, rhs / diagonal)


@pytest.mark.parametrize("reverse", [False, True])
def test_factor_keeps_all_requested_forms_in_either_order(reverse, tmp_path):
    matrix = np.array([[3.0, 1.0], [1.0, 4.0]])
    operator = stx.dense(matrix, stx.positive_definite)
    for_queries = (stx.logdet, stx.svdvals)
    factor = stx.factor(operator, for_queries=for_queries[::-1] if reverse else for_queries)
    path = tmp_path / "factor.npz"
    stx.serialization.save_operator(factor, path)
    for saved in (factor, stx.serialization.load_operator(path)):
        queries = tuple(function(saved) for function in for_queries)
        plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=0))
        assert not any(i.op in {"cholesky", "svd", "eigh"} for i in plan._program.body)
        det, values = plan.results(queries)
        assert det.ok and values.ok
        np.testing.assert_allclose(det.value, np.log(11))
        np.testing.assert_allclose(values.value, np.linalg.svd(matrix, compute_uv=False))


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_factor_snapshots_mutable_inputs_for_planned_and_immediate_actions(backend):
    from structax.backends import use_backend

    matrix = np.diag([2.0, 3.0])
    rhs = np.ones(2)
    if backend == "torch":
        torch = pytest.importorskip("torch")
        matrix, rhs = torch.from_numpy(matrix), torch.from_numpy(rhs)
    with use_backend(backend):
        operator = stx.dense(matrix, stx.positive_definite)
        factor = stx.factor(
            operator, for_queries=lambda coefficient, rhs: stx.solve(coefficient, rhs)
        )
        matrix[0, 0] = 8
        applied, solved = stx.results((factor @ rhs, stx.solve(factor, rhs)))
        assert applied.ok and solved.ok
        np.testing.assert_array_equal(factor.matvec(rhs), [2, 3])
        np.testing.assert_allclose(applied.value, [2, 3])
        np.testing.assert_allclose(solved.value, [0.5, 1 / 3])
        np.testing.assert_array_equal(operator.matvec(rhs), [8, 3])


def test_factor_reuses_forms_of_operands_introduced_by_rules():
    diagonal = np.arange(2.0, 8.0)
    update = np.ones((6, 1))
    operator = stx.diag(diagonal, stx.positive_definite) + stx.low_rank(update)
    rhs = np.arange(6.0)
    limits = stx.Limits(max_dense_entries=1)

    def queries(a):
        return stx.solve(a, rhs), stx.logdet(a)

    initial = stx.plan(queries(operator), limits=limits)
    assert "cholesky" in {step.op for step in initial._program.body}
    factor = stx.factor(operator, for_queries=(stx.solve, stx.logdet), limits=limits)
    served = queries(factor)
    plan = stx.plan(served, limits=limits)
    assert not any(step.op == "cholesky" for step in plan._program.body)
    solved, det = plan.results(served)
    assert solved.ok and det.ok
    matrix = np.diag(diagonal) + update @ update.T
    np.testing.assert_allclose(solved.value, np.linalg.solve(matrix, rhs))
    np.testing.assert_allclose(det.value, np.linalg.slogdet(matrix)[1])


def test_factor_pytrees_preserve_shared_arrays_and_differentiate_the_original():
    matrix = jax.numpy.array([[3.0, 1.0], [1.0, 4.0]])
    rhs = jax.numpy.array([1.0, 2.0])
    for_queries = (stx.logdet, stx.svdvals)

    def prepared(matrix):
        return stx.factor(stx.dense(matrix, stx.positive_definite), for_queries=for_queries)

    @jax.jit
    def values(factor):
        queries = tuple(f(factor) for f in for_queries)
        plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=0))
        assert not any(i.op in {"cholesky", "svd", "eigh"} for i in plan._program.body)
        return plan(queries)

    det, singular = values(prepared(matrix))
    np.testing.assert_allclose(det, np.log(11))
    np.testing.assert_allclose(singular, np.linalg.svd(matrix, compute_uv=False))

    def loss(matrix, rhs):
        return stx.compute(stx.solve(prepared(matrix), rhs)).sum()

    gradient = jax.jit(jax.grad(loss, argnums=(0, 1)))(matrix, rhs)
    expected_rhs = np.linalg.solve(matrix.T, np.ones(2))
    expected_matrix = -np.outer(expected_rhs, np.linalg.solve(matrix, rhs))
    np.testing.assert_allclose(gradient[0], expected_matrix)
    np.testing.assert_allclose(gradient[1], expected_rhs)


@pytest.mark.torch
def test_torch_factor_pytree_keeps_shared_storage_when_leaves_are_transformed():
    torch = pytest.importorskip("torch")
    from torch.utils._pytree import tree_flatten, tree_unflatten

    matrix = torch.tensor([[3.0, 1.0], [1.0, 4.0]], dtype=torch.float64)
    for_queries = (stx.logdet, stx.svdvals)
    saved = stx.factor(stx.dense(matrix, stx.positive_definite), for_queries=for_queries)
    arrays, tree = tree_flatten(saved)
    assert len(arrays) == len({id(v) for v in arrays})
    copied = tree_unflatten([v.clone() for v in arrays], tree)
    queries = tuple(query(copied) for query in for_queries)
    plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=0))
    assert not any(i.op in {"cholesky", "svd", "eigh"} for i in plan._program.body)
    det, singular = plan.results(queries)
    assert det.ok and singular.ok
    torch.testing.assert_close(det.value, torch.linalg.slogdet(matrix).logabsdet)
    torch.testing.assert_close(singular.value, torch.linalg.svdvals(matrix))


def test_repeated_queries_respect_each_saved_operator_while_sharing_the_same_arrays():
    from dataclasses import replace

    matrix = jax.numpy.array([[3.0, 1.0], [1.0, 4.0]])
    factor = stx.factor(
        stx.dense(matrix, stx.positive_definite), for_queries=(stx.logdet, stx.svdvals)
    )
    failed = replace(factor, status=jax.numpy.int32(stx.Status.VIOLATED))
    queries = stx.logdet(factor), stx.logdet(failed), stx.svdvals(factor), stx.logdet(factor)
    plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=0))
    answers = plan.results(queries)
    assert [int(r.status) for r in answers] == [
        stx.Status.OK,
        stx.Status.VIOLATED,
        stx.Status.OK,
        stx.Status.OK,
    ]
    assert np.isnan(answers[1].value)
    np.testing.assert_allclose(answers[0].value, answers[3].value)
    assert not any(i.op in {"cholesky", "svd", "eigh"} for i in plan._program.body)


def test_factor_runs_the_logdet_verification_when_no_form_is_needed():
    operator = stx.diag(jax.numpy.array([-1.0, 2.0]), stx.positive_definite)
    factor = stx.factor(operator, for_queries=stx.logdet)
    assert factor.factorization is factor.operator
    assert factor.verified == (("K", stx.positive_definite),)
    assert factor.status == stx.Status.VIOLATED
    assert stx.results(stx.logdet(operator)).status == stx.Status.VIOLATED
    result = stx.results(stx.trace(factor))
    assert result.status == stx.Status.VIOLATED and np.isnan(result.value)


@pytest.mark.parametrize("valid", [False, True])
def test_factor_retains_both_block_cholesky_factors_and_their_status(valid):
    entries = jax.numpy.array([1.0, 2.0 if valid else -1.0])
    operator = stx.block_diag(
        stx.dense(jax.numpy.diag(entries), stx.positive_definite),
        stx.dense(jax.numpy.eye(2), stx.positive_definite),
    )
    rhs = jax.numpy.ones(4)
    original = stx.plan(stx.solve(operator, rhs))
    assert sum(step.op == "cholesky" for step in original._program.body) == 2
    factor = stx.factor(operator)
    assert factor.factorization is not factor.operator
    assert factor.verified == tuple(
        (f"K.blocks[{i}]", prop)
        for i in range(2)
        for prop in (stx.hermitian, stx.positive_definite)
    )
    query = stx.solve(factor, rhs)
    planned = stx.plan(query)
    assert all(step.op != "cholesky" for step in planned._program.body)
    solved, traced = (
        planned.results(query),
        stx.results(stx.trace(factor)),
    )
    expected_status = stx.Status.OK if valid else stx.Status.VIOLATED
    assert factor.status == solved.status == traced.status == expected_status
    if valid:
        np.testing.assert_allclose(solved.value, [1, 0.5, 1, 1])
        assert traced.value == 5
    else:
        assert np.isnan(solved.value).all() and np.isnan(traced.value)


@pytest.mark.parametrize("shape", [(2, 3), (3, 2)])
def test_factor_builds_conforming_rhs_for_rectangular_queries(shape):
    matrix = jax.numpy.ones(shape)
    operator = stx.dense(matrix)
    x, y = map(jax.numpy.ones, reversed(shape))
    assert stx.results(operator @ x).ok
    applied = stx.factor(operator, for_queries=stx.apply)
    full_rank = matrix.at[0, 0].set(2.0)
    fitted = stx.factor(stx.dense(full_rank), for_queries=stx.lstsq)
    assert applied.ok and fitted.ok
    np.testing.assert_allclose(stx.compute(applied @ x), matrix @ x)
    np.testing.assert_allclose(
        stx.compute(stx.lstsq(fitted, y)), np.linalg.lstsq(full_rank, y)[0], atol=1e-14
    )
    with pytest.raises(ValueError, match="at least one query function in for_queries"):
        stx.factor(operator, for_queries=())


@pytest.mark.parametrize("via_lineax", [False, True])
def test_to_dense_checks_limits_before_allocating_and_counts_the_basis(via_lineax):
    operator = stx.diag(jax.numpy.ones(6))

    if via_lineax:
        pytest.importorskip("lineax")
        from structax.interop.lineax import to_lineax

        def materialize(limits):
            return to_lineax(operator, limits=limits).as_matrix()
    else:

        def materialize(limits):
            return stx.to_dense(operator, limits=limits)

    assembly = stx.plan(
        stx.linalg.dense_entries(operator), limits=stx.Limits(max_dense_entries=36)
    )._program.work
    memory = int(assembly.stored_entries)
    with patch("jax.numpy.eye", wraps=jax.numpy.eye) as eye:
        for limits in (
            stx.Limits(max_dense_entries=36, max_stored_entries=1),
            stx.Limits(max_dense_entries=36, max_flops=0),
            stx.Limits(max_dense_entries=36, max_stored_entries=memory - 1),
        ):
            with pytest.raises(stx.PlanningError):
                materialize(limits)
        eye.assert_not_called()
        matrix = materialize(
            stx.Limits(
                max_dense_entries=36, max_stored_entries=memory, max_flops=int(assembly.flops)
            )
        )
        eye.assert_called_once()
        assert eye.call_args.args[0] == 6
    np.testing.assert_array_equal(matrix, np.eye(6))


def test_stack_slices_both_operator_inputs_and_rhs_and_checks_the_original_action():
    rng = np.random.default_rng(9)
    blocks = rng.normal(size=(4, 3, 3))
    blocks = blocks @ blocks.swapaxes(-1, -2) + 3 * np.eye(3)
    scales = 1 + rng.random((4, 3))
    rhs = rng.normal(size=(4, 3, 2))
    operator = mapped_direct_sum(
        lambda a, d: stx.dense(a, stx.positive_definite) @ stx.diag(d), blocks, scales
    )
    query = stx.solve(operator, rhs.reshape(-1, 2))
    answer = stx.results(query)
    expected = np.linalg.solve(blocks * scales[:, None, :], rhs).reshape(-1, 2)
    np.testing.assert_allclose(answer.value, expected)
    np.testing.assert_array_equal(answer.ok, [True, True])
    error = answer.diagnostics.backward_error
    assert error.shape == (2,) and np.all(error < 1e-14)


@pytest.mark.parametrize("kind", ["lti", "semiseparable"])
def test_stack_uses_per_block_shapes_for_validated_operators(kind):
    from structax.families.lti_state_space import lti_state_space

    diagonal = jax.numpy.ones((2, 3))
    generators = jax.numpy.ones((2, 3, 1))
    if kind == "lti":

        def make(x):
            return lti_state_space(stx.diag(x), x, x, length=2)

        arrays = (diagonal,)
        with pytest.raises(ValueError, match="input and output vectors"):
            stx.structures.mapped_direct_sum(
                lambda x, b: lti_state_space(stx.diag(x), b, b, length=2), diagonal, diagonal[:, :2]
            )
    else:

        def make(x, g):
            return stx.state_space.semiseparable(x, g, g)

        arrays = (diagonal, generators)
        with pytest.raises(ValueError, match="matching shape"):
            stx.structures.mapped_direct_sum(make, diagonal, generators[:, :2])

    stacked = stx.structures.mapped_direct_sum(make, *arrays)
    explicit = stx.block_diag(*(make(*parts) for parts in zip(*arrays, strict=True)))
    assert stacked.shape == explicit.shape
    rhs = jax.numpy.arange(1.0, stacked.shape[1] + 1)
    actual = jax.jit(lambda operator, b: stx.results(operator @ b))(stacked, rhs)
    expected = stx.results(explicit @ rhs)
    assert actual.ok and expected.ok
    np.testing.assert_allclose(actual.value, expected.value)


def test_separate_with_identity_avoids_forming_identity():
    import jax

    with jax.enable_x64():
        rng = np.random.default_rng(12)
        n = 12
        x = rng.normal(size=(n, n))
        matrix = x @ x.T + np.eye(n)
        t = stx.dense(matrix, stx.positive_definite)
        k = stx.kron(t, stx.identity(n)) + stx.kron(stx.identity(n), t)
        plan = stx.plan(stx.logdet(k), limits=stx.Limits(max_dense_entries=0))
        explanation = plan.explain()
        assert "separate_with_identity" in explanation
        assert "materialize_dense" not in explanation
        result = plan.results(stx.logdet(k))
        assert result.ok
        eig = np.linalg.eigvalsh(matrix)
        expected = np.sum(np.log(eig[:, None] + eig[None, :]))
        np.testing.assert_allclose(result.value, expected, rtol=1e-13)


def test_direct_solve_checks_the_original_action_of_inverse_parts():
    a = np.array([[1.0, 2.0], [3.0, 6.0 + 1e-8]])
    cancellation = np.eye(2) - np.linalg.inv(a)
    coefficient = stx.inv(stx.dense(a)) + stx.dense(cancellation)
    query = stx.solve(coefficient, np.ones(2))
    checked = stx.results(query, limits=stx.Limits(max_dense_entries=4))
    assert checked.status == stx.Status.UNRESOLVED
    assert np.isnan(checked.value).all()
    assert checked.diagnostics.backward_error > 1e-12
    assert stx.results(query, limits=stx.Limits(max_dense_entries=4), verify_residuals=False).ok


@pytest.mark.parametrize("inverse", [False, True])
def test_matrix_derivatives_follow_the_structured_action_under_jit(inverse):
    import jax.numpy as jnp

    a = jnp.array([[1 + 1j, 2], [-1j, 3], [2, 1j]])
    d = jnp.array([1.5, 2.0])

    def form(d):
        diagonal = stx.diag(d)
        operator = stx.inv(diagonal) if inverse else (stx.dense(a) @ diagonal).H
        return stx.compute(
            stx.linalg.dense_entries(operator), limits=stx.Limits(max_dense_entries=6)
        )

    def reference(d):
        return jnp.diag(1 / d) if inverse else (a * d).conj().T

    direction = jnp.array([0.3, -0.7])
    for actual, expected in zip(
        jax.jvp(jax.jit(form), (d,), (direction,)),
        jax.jvp(reference, (d,), (direction,)),
        strict=True,
    ):
        np.testing.assert_allclose(actual, expected)
    seed = jnp.ones_like(reference(d))
    out = jax.vjp(jax.jit(form), d)[1](seed)
    expected = jax.vjp(reference, d)[1](seed)
    np.testing.assert_allclose(out, expected)


def test_named_solver_checks_the_residual_even_for_a_user_reduction():
    @reduction(Apply, method=stx.methods.CG)
    def inaccurate_solver(a: stx.Operator, vector):
        return vector

    k = stx.assume(
        stx.dense(np.eye(2)) + stx.inv(stx.diag(np.array([2.0, 3.0]))), stx.positive_definite
    )
    query = stx.solve(k, np.ones(2), method=stx.methods.CG(preconditioner=None))
    rules = stx.api.default_rules.extend(inaccurate_solver)
    result = stx.results(query, rules=rules)
    assert "inaccurate_solver" in stx.explain(query, rules=rules)
    assert result.status == stx.Status.NOT_CONVERGED
    assert np.isnan(result.value).all()


@pytest.mark.parametrize("first_sign", [-1.0, 1.0])
def test_plans_distinguish_signed_zero_weights(first_sign):
    from structax.backends import use_backend

    with use_backend("numpy"):
        a = stx.diag(np.array([2.0]))
        x = np.ones(1)
        for sign in (first_sign, -first_sign):
            query = ((sign * 0.0) * a) @ x
            np.testing.assert_array_equal(np.signbit(stx.compute(query)), [sign < 0])
            fresh = ((sign * 0.0) * stx.diag(np.array([3.0]))) @ x
            assert stx.plan(query) is stx.plan(fresh)


def test_compiled_static_fields_keep_the_sign_of_zero():
    import jax.numpy as jnp

    sign = jax.jit(lambda method: jnp.signbit(method.atol))
    assert not sign(stx.methods.CG(atol=0.0))
    assert sign(stx.methods.CG(atol=-0.0))


def test_a_matrix_function_descriptor_preserves_signed_zero_in_plans_and_jit():
    import jax.numpy as jnp

    a = stx.diag(jnp.array([2.0]))
    x = jnp.ones(1)
    signbit = jax.jit(lambda k: jnp.signbit(k.function.exponent))
    positive, negative = (
        stx.linalg.fractional_matrix_power(a, 0.0),
        stx.linalg.fractional_matrix_power(a, -0.0),
    )
    assert not signbit(positive)
    assert signbit(negative)
    assert stx.plan(positive @ x) is not stx.plan(negative @ x)
    assert stx.plan(negative @ x) is stx.plan(stx.linalg.fractional_matrix_power(a, -0.0) @ x)


def test_scalar_function_descriptors_respect_the_equality_of_their_callbacks():
    @dataclass(frozen=True, eq=False)
    class IdentityCallback:
        def __call__(self, x):
            return x

    @dataclass(frozen=True)
    class Shift:
        offset: float
        label: str = field(compare=False)

        def __call__(self, x):
            return x + self.offset

    a = stx.diag(np.array([2.0]))
    x = np.ones(1)

    def plan(fn):
        return stx.plan(stx.linalg.matrix_function("custom", fn)(a) @ x)

    identity = IdentityCallback()
    assert plan(identity) is plan(identity)
    assert plan(identity) is not plan(IdentityCallback())
    assert plan(Shift(2.0, "first")) is plan(Shift(2.0, "second"))


@pytest.mark.parametrize("first", [0.0, -0.0], ids=["positive-first", "negative-first"])
def test_joint_queries_keep_distinct_literal_arguments_and_kernel_options(first):
    from structax.backends import use_backend

    a = stx.diag(np.arange(1.0, 3.0))
    x = np.ones(2)
    with use_backend("numpy"):
        for extra in ([], [1.0]):
            queries = tuple(
                stx.linalg.chebyshev_action(a, x, [c, *extra], interval=(-1.0, 1.0))
                for c in (first, -first)
            )
            plan = stx.plan(queries)
            for result, query in zip(plan(queries), queries, strict=True):
                np.testing.assert_array_equal(np.signbit(result), np.signbit(stx.compute(query)))
            if extra:
                assert sum(ins.op == "chebyshev_stream" for ins in plan._program.body) == 2


def test_lsmr_norm_witness_belongs_to_the_computation():
    from structax.backends import use_backend
    from structax.generic.named import least_squares_minimal_residual

    rng = np.random.default_rng(51)
    a = stx.dense(rng.normal(size=(5, 3)) * [1, 10, 100])
    b = rng.normal(size=5)
    query = stx.lstsq(a, b, method=stx.methods.LSMR(rtol=1e-4, max_iterations=2))
    native = least_squares_minimal_residual
    alternative = stx.api.default_rules.without(native.name).extend(replace(native, name="fit"))
    with use_backend("numpy"):
        reference = stx.results(query)
        renamed = stx.results(query, rules=alternative)
    assert reference.ok and renamed.ok
    np.testing.assert_array_equal(reference.value, renamed.value)
    assert reference.diagnostics.iterations == renamed.diagnostics.iterations == 2


@pytest.mark.parametrize("overflowing_witness", [False, True])
def test_a_custom_lsmr_reduction_must_meet_a_least_squares_stopping_test(overflowing_witness):
    @reduction(LeastSquares, method=stx.methods.LSMR)
    def inaccurate_fit(a: stx.Operator, vector):
        if overflowing_witness:
            stx.rules.norm_witness(vector * float(np.finfo(np.float64).max))
        return vector

    rules = stx.api.default_rules.extend(inaccurate_fit)
    k = stx.diag(np.array([2.0, 3.0]))
    query = stx.lstsq(k, np.ones(2), method=stx.methods.LSMR())
    result = stx.results(query, rules=rules)
    assert "inaccurate_fit" in stx.explain(query, rules=rules)
    assert result.status == stx.Status.NOT_CONVERGED
    assert np.isnan(result.value).all()


@pytest.mark.parametrize("shape", [(2, 3), (0, 3), (3, 0)])
def test_stored_matrix_and_its_derivatives_need_no_identity_basis(shape):
    import jax.numpy as jnp

    a = jnp.arange(np.prod(shape), dtype=float).reshape(shape)
    limits = stx.Limits(max_dense_entries=0)

    def form(x):
        return stx.compute(stx.linalg.dense_entries(stx.dense(x).T), limits=limits)

    p = stx.plan(stx.linalg.dense_entries(stx.dense(a).T), limits=limits)
    for program in (p._program, p._forward.program, p._reverse.scalar_program):
        assert all(instruction.op != "eye" for instruction in program.body)
    np.testing.assert_array_equal(jax.jvp(jax.jit(form), (a,), (a,))[1], a.T)
    np.testing.assert_array_equal(jax.vjp(jax.jit(form), a)[1](a.T)[0], a)


@pytest.mark.parametrize("name", ["pinv", "null_space"])
def test_matrix_reuses_the_spectral_action_derivatives(name):
    import jax.numpy as jnp

    a = jnp.array([[3.0, 0.2], [0.2, 6.0], [0.1, 2.0]])

    def formed(x):
        op = getattr(stx if name == "pinv" else stx.linalg, name)(stx.dense(x))
        return stx.compute(stx.linalg.dense_entries(op), limits=stx.Limits(max_dense_entries=9))

    def reference(x):
        inverse = jnp.linalg.pinv(x)
        return inverse if name == "pinv" else jnp.eye(x.shape[1]) - inverse @ x

    direction = jnp.ones_like(a)
    expected, tangent = jax.jvp(reference, (a,), (direction,))
    actual, observed = jax.jvp(jax.jit(formed), (a,), (direction,))
    np.testing.assert_allclose(actual, expected, atol=1e-13)
    np.testing.assert_allclose(observed, tangent, atol=1e-13)
    seed = jnp.ones_like(expected)
    np.testing.assert_allclose(
        jax.vjp(jax.jit(formed), a)[1](seed), jax.vjp(reference, a)[1](seed), atol=1e-13
    )


def test_approx_uses_the_methods_offered_by_installed_reductions():
    @reduction(
        Trace,
        method=stx.methods.Hutchinson,
        offer=lambda q: stx.methods.Hutchinson(num_probes=q.method.num_probes),
    )
    def diagonal_trace(a: Diagonal, method):
        return kernels.sum(a.values)

    a = stx.diag(np.array([1.0, 4.0]))
    rules = Rules((diagonal_trace,))
    query = stx.trace(a, method=stx.methods.Auto(num_probes=5))
    plan = stx.plan(query, rules=rules)
    assert plan.methods == (stx.methods.Hutchinson,)
    assert plan(query) == 5
    with pytest.raises(stx.PlanningError):
        stx.plan(stx.trace(a), rules=rules)

    def value_dependent(q):
        kernels.sum(q.operator.values)
        return stx.methods.Hutchinson(num_probes=1)

    with pytest.raises(ValueError, match="offers must read structure only"):
        stx.plan(query, rules=Rules((replace(diagonal_trace, offer=value_dependent),)))


def test_differential_specializations_are_order_independent():
    @reduction(Trace)
    def trace_diagonal(a: Diagonal):
        return kernels.sum(a.values)

    @derivative(Trace)
    def general(query, value, cotangent):
        raise AssertionError

    special = replace(
        general,
        name="diagonal_trace",
        where=lambda q: isinstance(q.operator, Diagonal),
        specializes=general,
    )
    particular = replace(
        special, name="one_entry", where=lambda q: q.operator.shape == (1, 1), specializes=special
    )
    query = stx.trace(stx.diag(np.ones(1)))
    for rules in (Rules((general, special, particular)), Rules((particular, special, general))):
        assert rules.differential("derivative", query) is particular
        assert rules.without(particular.name).differential("derivative", query) is special
        assert rules.differential("derivative", stx.trace(stx.dense(np.eye(2)))) is general
        scoped = replace(
            particular, name="held_diagonal", specializes=particular, producers=(trace_diagonal,)
        )
        assert rules.extend(scoped).differential("derivative", query) is particular
        assert (
            rules.extend(scoped).differential("derivative", query, producer=trace_diagonal)
            is scoped
        )
        independent = replace(particular, name="independent", specializes=None)
        with pytest.raises(Unsupported, match="ambiguous"):
            rules.extend(independent).differential("derivative", query)


_captured_diagonal = None


def global_preconditioner(_):
    return stx.diag(_captured_diagonal, stx.positive_definite)


def factory_query(entries, rhs, kind):
    coefficient = stx.diag(entries, stx.positive_definite)
    if kind == "operator":

        def preconditioner(_):
            return coefficient
    elif kind == "array":

        def preconditioner(_):
            return stx.diag(entries, stx.positive_definite)
    elif kind == "default":

        def preconditioner(_, diagonal=entries):
            return stx.diag(diagonal, stx.positive_definite)
    else:

        def preconditioner(a):
            return a

    return stx.solve(
        coefficient,
        rhs,
        method=stx.methods.CG(preconditioner=preconditioner, max_iterations=2, rtol=1e-12),
    )


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["operator", "array", "default", "coefficient"])
def test_captured_preconditioners_compute_plan_jit_and_grad(kind):
    entries = jnp.linspace(2.0, 3.0, 12)
    rhs = jnp.linspace(0.5, 1.5, 12)
    query = factory_query(entries, rhs, kind)
    plan = stx.plan(query)
    structure, values = separate_inputs(query)
    assert len(input_slots(structure)) == 2
    assert separate_inputs(bind_inputs(structure, values))[0] == structure
    expected = np.asarray(rhs) / np.asarray(entries)
    np.testing.assert_allclose(plan(query), expected, rtol=1e-12)
    np.testing.assert_allclose(stx.compute(query), expected, rtol=1e-12)

    def solve(diagonal, vector):
        return stx.compute(factory_query(diagonal, vector, kind))

    np.testing.assert_allclose(jax.jit(solve)(entries, rhs), expected, rtol=1e-12)
    gradient = jax.jit(jax.grad(lambda d: solve(d, rhs).sum()))(entries)
    np.testing.assert_allclose(gradient, -np.asarray(rhs) / np.asarray(entries) ** 2, rtol=1e-12)


def test_factory_plan_rebinds_changed_capture_without_replanning():
    entries = jnp.linspace(2.0, 3.0, 12)
    captured = stx.diag(entries, stx.positive_definite)
    coefficient = stx.diag(jnp.linspace(3.0, 4.0, 12), stx.positive_definite)
    method = stx.methods.CG(preconditioner=lambda _: captured, rtol=1e-12)
    query = stx.solve(coefficient, jnp.ones(12), method=method)
    plan = stx.plan(query)
    captured = stx.diag(entries + 1, stx.positive_definite)
    assert separate_inputs(query)[0] == plan._layout
    np.testing.assert_allclose(plan(query), 1 / np.linspace(3.0, 4.0, 12), rtol=1e-12)


def test_factory_globals_are_inputs_and_rebound(monkeypatch):
    entries = jnp.linspace(2.0, 3.0, 12)
    monkeypatch.setitem(globals(), "_captured_diagonal", entries)
    coefficient = stx.diag(entries + 1, stx.positive_definite)
    query = stx.solve(
        coefficient,
        jnp.ones(12),
        method=stx.methods.CG(preconditioner=global_preconditioner, rtol=1e-12),
    )
    plan = stx.plan(query)
    assert len(input_slots(plan._layout)) == 3
    monkeypatch.setitem(globals(), "_captured_diagonal", entries + 1)
    assert separate_inputs(query)[0] == plan._layout
    np.testing.assert_allclose(plan(query), 1 / np.asarray(entries + 1), rtol=1e-12)


def test_factory_array_namespace_is_static():
    # NumPy and JAX namespaces expose shape and dtype functions, but are not arrays.
    def preconditioner(a):
        assert np.dtype(a.dtype).kind == "f"
        assert jnp.float64 is not None
        return a

    entries = jnp.linspace(2.0, 3.0, 12)
    query = stx.solve(
        stx.diag(entries, stx.positive_definite),
        jnp.ones(12),
        method=stx.methods.CG(preconditioner=preconditioner, max_iterations=1),
    )
    np.testing.assert_allclose(stx.compute(query), 1 / np.asarray(entries), rtol=1e-12)


@pytest.mark.torch
@pytest.mark.parametrize("kind", ["operator", "array", "default", "coefficient"])
def test_torch_captured_preconditioners(kind):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        entries = torch.linspace(2.0, 3.0, 12, dtype=torch.float64, requires_grad=True)
        rhs = torch.ones(12, dtype=torch.float64)
        query = factory_query(entries, rhs, kind)
        plan = stx.plan(query)
        answer = plan(query)
        np.testing.assert_allclose(answer.detach().numpy(), 1 / entries.detach().numpy())
        gradient = torch.autograd.grad(answer.sum(), entries)[0]
        np.testing.assert_allclose(gradient.numpy(), -1 / entries.detach().numpy() ** 2, rtol=1e-12)
        np.testing.assert_allclose(stx.compute(query).detach().numpy(), answer.detach())


def block_problem():
    rng = np.random.default_rng(408)
    matrices = []
    for _ in range(4):
        factor = rng.normal(size=(9, 9))
        matrices.append(factor @ factor.T + 2 * np.eye(9))
    block = stx.block_diag(*(stx.dense(jnp.asarray(a), stx.positive_definite) for a in matrices))
    dense = np.zeros((36, 36))
    for i, matrix in enumerate(matrices):
        dense[9 * i : 9 * (i + 1), 9 * i : 9 * (i + 1)] = matrix
    update = jnp.asarray(rng.normal(size=(36, 2)) * 0.1)
    return block, dense, update


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["diagonal", "update", "scale"])
def test_block_queries_match_dense_and_bound_search(kind):
    block, dense, update = block_problem()
    if kind == "diagonal":
        diagonal = jnp.linspace(0.2, 0.5, 36)
        query = stx.trace(stx.inv(block + stx.diag(diagonal, stx.positive_definite)))
        expected = np.trace(np.linalg.inv(dense + np.diag(diagonal)))
    elif kind == "update":
        matrix = (
            block + stx.positive_scalar(jnp.array(0.3)) * stx.identity(36) + stx.low_rank(update)
        )
        query = stx.trace(stx.inv(matrix))
        expected = np.trace(np.linalg.inv(dense + 0.3 * np.eye(36) + update @ update.T))
    else:
        query = stx.diagonal(stx.inv(stx.positive_scalar(jnp.array(0.3)) * block))
        expected = np.diag(np.linalg.inv(0.3 * dense))
    start = perf_counter()
    plan = stx.plan(query)
    elapsed = perf_counter() - start
    np.testing.assert_allclose(plan(query), expected, rtol=2e-12, atol=2e-12)
    assert plan._graph.complete
    # Bound graph growth independently of CPU load and JAX compilation time.
    assert len(plan._graph.candidates) < 1200, (elapsed, len(plan._graph.candidates))
    if kind == "scale":
        independent = stx.plan(query, limits=stx.Limits(search_budget=10_001))
        assert independent.explain() == plan.explain()
        assert independent._program.work == plan._program.work


# Full composition sweep; individual families and AD have default representatives.
@pytest.mark.slow
def test_block_shift_update_logdet_gradient_with_default_budget():
    block, dense, update = block_problem()

    def value(shift):
        matrix = block + stx.positive_scalar(shift) * stx.identity(36) + stx.low_rank(update)
        return stx.compute(stx.logdet(matrix))

    def reference(shift):
        return jnp.linalg.slogdet(jnp.asarray(dense) + shift * jnp.eye(36) + update @ update.T)[1]

    shift = jnp.array(0.3)
    np.testing.assert_allclose(value(shift), reference(shift), rtol=2e-13)
    np.testing.assert_allclose(jax.grad(value)(shift), jax.grad(reference)(shift), rtol=2e-13)


def kron_problem(kind):
    columns = [0.4 ** np.arange(6), 0.6 ** np.arange(6)]
    factors = [stx.toeplitz(jnp.asarray(c), stx.positive_definite) for c in columns]
    matrices = [c[np.abs(np.arange(6)[:, None] - np.arange(6))] for c in columns]
    if kind == "product":
        operator = stx.kron(*factors) + 0.1 * stx.identity(36)
        matrix = np.kron(*matrices) + 0.1 * np.eye(36)
    else:
        operator = stx.kron_sum(*factors)
        matrix = np.kron(matrices[0], np.eye(6)) + np.kron(np.eye(6), matrices[1])
        if kind == "shifted_sum":
            operator = operator + 0.1 * stx.identity(36)
            matrix = matrix + 0.1 * np.eye(36)
    return operator, matrix


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["product", "sum", "shifted_sum"])
@pytest.mark.parametrize("quantity", ["solve", "logdet", "diagonal", "trace", "sample"])
def test_kronecker_axis_factors_fit_default_limit(kind, quantity):
    operator, matrix = kron_problem(kind)
    if quantity == "solve":
        query = stx.solve(operator, jnp.ones(36))
        expected = np.linalg.solve(matrix, np.ones(36))
    elif quantity == "logdet":
        query = stx.logdet(operator)
        expected = np.linalg.slogdet(matrix)[1]
    elif quantity == "diagonal":
        query = stx.diagonal(stx.inv(operator))
        expected = np.diag(np.linalg.inv(matrix))
    elif quantity == "trace":
        query = stx.trace(stx.inv(operator))
        expected = np.trace(np.linalg.inv(matrix))
    else:
        query = stx.sample(operator, jax.random.key(22), num_samples=3)
        expected = None
    plan = stx.plan(query)
    result = plan.results(query)
    assert np.all(result.ok)
    if expected is not None:
        np.testing.assert_allclose(result.value, expected, rtol=2e-12, atol=2e-12)
    else:
        assert result.value.shape == (36, 3)
        assert np.all(np.isfinite(result.value))
    assert not any(
        isinstance(goal, Form)
        and goal.shape.name == "dense"
        and tuple(map(int, goal.operators.structure.tree.shape)) == (36, 36)
        and candidates
        for goal, candidates in plan._graph.candidates.items()
    )


@pytest.mark.parametrize("kind", ["product", "sum", "shifted_sum"])
@pytest.mark.parametrize("limit", [0, 6, 35])
def test_explicit_kronecker_factor_limits_are_strict(kind, limit):
    operator, _ = kron_problem(kind)
    with pytest.raises(stx.PlanningError, match="limit"):
        stx.plan(stx.logdet(operator), limits=stx.Limits(max_dense_entries=limit))


@pytest.mark.parametrize("size", [2, 3, 6])
def test_explicit_toeplitz_readout_gets_its_output_allowance(size):
    operator = stx.toeplitz(jnp.asarray(0.4 ** np.arange(size)), stx.positive_definite)
    query = stx.linalg.dense_entries(operator)
    expected = 0.4 ** np.abs(np.arange(size)[:, None] - np.arange(size))
    np.testing.assert_allclose(stx.compute(query), expected)
    with pytest.raises(stx.PlanningError, match="limit"):
        stx.plan(query, limits=stx.Limits(max_dense_entries=size))


@pytest.mark.parametrize(
    *representative_cases(
        ("quantity", ["solve", "logdet", "diagonal", "trace", "sample"]),
        ("kind", ["product", "sum", "shifted_sum"]),
    )
)
def test_kronecker_axis_factors_fit_default_limit_smoke(kind, quantity):
    test_kronecker_axis_factors_fit_default_limit(kind, quantity)


@pytest.mark.parametrize(
    *representative_cases(("build", (lambda a, b: a @ b, stx.kron, stx.block_diag)))
)
def test_named_solve_uses_the_original_composite_coefficient_smoke(build):
    test_named_solve_uses_the_original_composite_coefficient(build)


@pytest.mark.parametrize(
    *representative_cases(("kind", ["operator", "array", "default", "coefficient"]))
)
def test_captured_preconditioners_compute_plan_jit_and_grad_smoke(kind):
    test_captured_preconditioners_compute_plan_jit_and_grad(kind)


@pytest.mark.parametrize(*representative_cases(("kind", ["diagonal", "update", "scale"])))
def test_block_queries_match_dense_and_bound_search_smoke(kind):
    test_block_queries_match_dense_and_bound_search(kind)


@pytest.mark.parametrize("kind", ["array", "operator", "default"])
def test_compiled_preconditioner_does_not_retain_tracers(kind):
    with jax.checking_leaks():

        @jax.jit
        def solve(d):
            return stx.compute(factory_query(d, jnp.ones_like(d), kind))

        for size in (2, 3):
            d = jnp.arange(size, dtype=float) + 2
            np.testing.assert_allclose(solve(d), 1 / d, rtol=1e-6)
