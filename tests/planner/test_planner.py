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

import structax as sx
from structax import kernels
from structax.errors import Unsupported
from structax.ir import Region, ask
from structax.operators import Dense, Diagonal, Product, direct_sum
from structax.planner.goals import Form
from structax.planner.structure import join, slots, split
from structax.queries import Apply, LeastSquares, LogDet, Trace, lstsq
from structax.rules import (
    Rules,
    closure,
    derivative,
    factorization,
    factorizations,
    reduction,
    rewrite,
    shapes,
)

jax.config.update("jax_enable_x64", True)


def _numeric_work(plan):
    """Compare algorithm work independently of each answer's output validation."""
    cost = plan.cost()
    return cost.factor + sum(cost.queries.values(), kernels.Work())


def test_reduction_choices_have_their_own_subqueries_cost_and_refusals():
    @reduction(
        Trace, choices=lambda a: ((("unit columns", a), True), (("stored diagonal", a), False))
    )
    def trace_by(a: Diagonal, *, choice):
        if choice:
            matrix = ask(a @ kernels.eye(n=a.shape[0], dtype=a.dtype))
            return kernels.sum(kernels.diagonal(matrix))
        return kernels.sum(ask(sx.diagonal(a)))

    query = sx.trace(sx.diag(np.array([3.0, 4.0])))
    for routes, label in (
        ((closure.apply_leaf, closure.diagonal_stored), "stored diagonal"),
        ((closure.apply_leaf,), "unit columns"),
    ):
        plan = sx.plan(query, rules=Rules((trace_by, *routes)))
        assert f"trace_by  (K)  [{label} K]" in plan.explain()
        assert plan(query).value == 7

    with pytest.raises(sx.PlanningError) as failed:
        sx.plan(query, rules=Rules((trace_by,)))
    assert "trace_by [unit columns K]: unmet Apply" in str(failed.value)
    assert "trace_by [stored diagonal K]: unmet Diag" in str(failed.value)


def test_distinct_reduction_choices_share_a_diagonal_subquery_with_another_root():
    @reduction(Trace, choices=lambda a: ((("row sum", a), True), (("sum", a), False)))
    def trace_by(a: Dense, *, choice):
        d = ask(sx.diagonal(a))
        if choice:
            d = kernels.eye(n=a.shape[0], dtype=a.dtype) @ d
        return kernels.sum(d)

    @reduction(Trace)
    def ordinary(a: Dense):
        return kernels.sum(ask(sx.diagonal(a)))

    a = sx.dense(np.eye(4))
    workload = sx.trace(a), sx.diagonal(a)
    plan = sx.plan(workload, rules=Rules((trace_by, closure.diagonal_stored)))
    (trace_goal, _), (diagonal_goal, _) = plan.graph.roots
    alternatives = plan.graph.candidates[trace_goal]
    assert [c.choice_label[0] for c in alternatives] == ["row sum", "sum"]
    assert len(set(alternatives)) == 2
    assert all(c.needs == (diagonal_goal,) for c in alternatives)
    assert plan.choice[trace_goal].choice_label[0] == "sum"
    assert sum(i.op == "diagonal" for i in plan.program.body) == 1
    baseline = sx.plan(workload[0], rules=Rules((ordinary, closure.diagonal_stored)))
    assert _numeric_work(plan) == _numeric_work(baseline)


def test_a_reduction_cannot_compute_a_weight_while_enumerating_choices():
    def options(a):
        yield ("doubled", a), a.values * 2

    @reduction(Trace, choices=options)
    def bad_trace(a: Diagonal, *, choice):
        return kernels.sum(choice) / 2

    with pytest.raises(ValueError, match="bad_trace: choices must read structure only"):
        sx.plan(sx.trace(sx.diag(np.array([3.0]))), rules=Rules((bad_trace,)))


def test_rewrite_choice_labels_name_the_chosen_factor_and_each_failed_choice():
    def choices(a):
        return ((("factor", part), i) for i, part in enumerate(a.factors))

    @rewrite(choices=choices)
    def diagonal_product(a: Product, *, choice):
        if choice == 0:
            raise Unsupported("use the second factor")
        yield sx.diag(a.factors[choice].values * a.factors[1 - choice].values)

    a = sx.diag(np.array([2.0, 3.0])) @ sx.diag(np.array([4.0, 5.0]))
    query = a @ np.ones(2)
    plan = sx.plan(query, rules=Rules((diagonal_product, closure.apply_leaf)))
    assert "diagonal_product  (K)  [factor K.factors[1]]" in plan.explain()
    np.testing.assert_array_equal(plan(query).value, [8, 15])
    nested = sx.block_diag(sx.identity(1), a) @ np.ones(3)
    rules = Rules((diagonal_product, closure.apply_leaf, closure.apply_block_diagonal))
    joint = sx.plan((sx.identity(1) @ np.ones(1), nested), rules=rules)
    assert "[factor K[1].blocks[1].factors[1]]" in joint.explain()
    with pytest.raises(sx.PlanningError) as refused:
        sx.plan(query, rules=Rules((diagonal_product, closure.apply_sum)))
    assert "[factor K.factors[0]]: use the second factor" in str(refused.value)
    assert "[factor K.factors[1]]: no further rule supplies Apply" in str(refused.value)


def test_a_shared_update_lists_both_paths_and_keeps_the_positive_base():
    u1 = np.arange(1.0, 6.0)[:, None] / 5
    u2 = np.arange(5.0, 0.0, -1.0)[:, None] / 5
    matrix = sx.identity(5) + 2 * sx.low_rank(u1) - 0.1 * sx.low_rank(u2)
    query = sx.logdet(matrix)
    plan = sx.plan(query, limits=sx.Limits(form=1))
    root, _ = plan.graph.roots[0]
    step = plan.choice[root]
    assert step.rule is closure.logdet_lowrank_update
    assert "logdet_lowrank_update  (K)  [update K.terms[2]]" in plan.explain()
    base, core = step.needs
    assert base.query is LogDet and core.query is LogDet
    assert base.operator.read().weights == (1, 2)
    assert core.operator.read().shape == (1, 1)
    result = plan(query)
    assert result.ok
    np.testing.assert_allclose(
        result.value, np.linalg.slogdet(np.eye(5) + 2 * u1 @ u1.T - 0.1 * u2 @ u2.T)[1]
    )


def test_truncation_checks_small_kept_directions_in_the_original_residual():
    @reduction(LeastSquares)
    def candidate(a: Diagonal, vector, rtol):
        return a.matvec(vector)

    operator = sx.diag(np.array([1.0, 1e-9, 1e-12]))
    b = np.array([[1.0, 1.0], [1e-6, 0.0], [10.0, 10.0]])
    answer = sx.compute(lstsq(operator, b, rtol=1e-10), rules=Rules((candidate,)))
    x = operator.values[:, None] * b
    residual = (b - operator.values[:, None] * x)[:2]
    expected = np.linalg.norm(residual, axis=0) / (
        np.linalg.norm(x, axis=0) + np.linalg.norm(b, axis=0)
    )
    np.testing.assert_allclose(answer.diagnostics.backward_error, expected, atol=0)
    np.testing.assert_array_equal(answer.status, [sx.Status.UNRESOLVED, sx.Status.OK])


def test_two_matching_pullbacks_are_reported_before_either_is_traced():
    @derivative(Apply, where=lambda query: isinstance(query.operator, Dense))
    def extra(query, value, cotangent):
        raise AssertionError("an ambiguous rule was traced")

    query = sx.apply(sx.dense(np.eye(2)), np.ones(2))
    plan = sx.plan(query, rules=sx.rules.default_rules.extend(extra))
    with pytest.raises(sx.Unsupported, match="ambiguous derivative rules.*extra"):
        _ = plan.reverse.scalar_program


@pytest.mark.parametrize("method", [sx.Lanczos(), sx.LOBPCG()])
def test_a_named_eigenvalue_iteration_requires_an_explicit_random_key(method):
    a = sx.diag(np.arange(1.0, 5.0), sx.hermitian)
    with pytest.raises(sx.PlanningError, match="pass key="):
        sx.plan(sx.eigvals(a, k=1, method=method))


def test_lsmr_refuses_a_user_specified_rank_cutoff():
    a = sx.dense(np.arange(12.0).reshape(4, 3))
    query = lstsq(a, np.ones(4), rtol=1e-3, method=sx.LSMR())
    with pytest.raises(sx.PlanningError, match="cannot truncate"):
        sx.plan(query)


@pytest.mark.slow
@pytest.mark.parametrize("build", (lambda a, b: a @ b, sx.kron, sx.block_diag))
def test_named_solve_uses_the_original_composite_coefficient(build):
    a = sx.dense(np.array([[3.0, -1.0], [0.2, 2.0]]))
    b = sx.dense(np.array([[1.2, 0.4], [0.1, 2.0]]))
    operator = build(a, b)
    matrix = operator.matvec(np.eye(operator.shape[1]))
    rhs = np.arange(operator.shape[0], dtype=float) + 1
    called = []

    def factory(coefficient):
        called.append(type(coefficient))
        return sx.identity(coefficient.shape[0])

    query = sx.solve(operator, rhs, method=sx.GMRES(preconditioner=factory, rtol=1e-12))
    answer = sx.compute(query)
    assert called == [type(operator)]
    assert answer.ok
    np.testing.assert_allclose(answer.value, np.linalg.solve(matrix, rhs))


def test_partial_separation_serves_when_full_separation_is_removed():
    a, b, c, d = (
        sx.dense(np.diag(np.arange(1.0, n + 1)) + shift * np.eye(n), sx.positive_definite)
        for n, shift in ((4, 0), (3, 1), (4, 2), (3, 3))
    )
    matrix = sx.kron(a, b) + sx.kron(c, d)
    rhs = np.ones(12)
    query = sx.solve(matrix, rhs)
    full = sx.plan(query)
    assert "separate_axes" in full.explain()
    plan = sx.plan(query, rules=sx.rules.default_rules.without("separate_axes"))
    assert "separate_one_axis" in plan.explain()
    result = plan(query)
    assert result.ok
    np.testing.assert_allclose(result.value, np.linalg.solve(matrix.matvec(np.eye(12)), rhs))
    limit = ceil(plan.program.work.flops.value)
    assert limit < full.program.work.flops.value
    capped = sx.plan(query, limits=sx.Limits(flops=limit))
    assert "separate_one_axis" in capped.explain()
    assert capped.program.work.flops.value <= limit


def test_rule_receives_the_requests_of_its_chosen_alternative():
    def options(a):
        left, right = a.factors
        return (
            (shapes.Request(left, shapes.root), shapes.Request(right, shapes.root)),
            (shapes.Request(right, shapes.dense), shapes.Request(left, shapes.dense)),
        )

    @reduction(Apply, forms=options)
    def apply_product(a: Product, forms, vector, *, requests):
        assert requests == options(a)[1]
        right, left = forms
        return left.matvec(right.matvec(vector))

    left = np.array([[1.0, 2.0], [3.0, 4.0]])
    right = np.array([[2.0, 0.0], [0.0, 3.0]])
    vector = np.array([2.0, 1.0])
    query = sx.apply(sx.dense(left) @ sx.dense(right), vector)
    answer = sx.compute(query, rules=Rules((apply_product,)))
    assert answer.ok
    np.testing.assert_allclose(answer.value, left @ right @ vector)


def test_joint_choice_reuses_a_product_that_neither_query_would_form_alone():
    @factorization(shapes.dense)
    def form_product(a: Product):
        left, right = a.factors
        return sx.dense(left.matrix @ right.matrix)

    def stored(a):
        return (shapes.Request(a, shapes.dense),)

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
    product = sx.dense(left) @ sx.dense(right)
    queries = (sx.apply(product, vector), sx.trace(product))

    def root_rules(plan):
        return tuple(plan.choice[root].rule for root, _ in plan.graph.roots)

    separate = [sx.plan(query, rules=rules) for query in queries]
    assert root_rules(separate[0]) == (closure.apply_product,)
    assert root_rules(separate[1]) == (closure.trace_of_stored_product,)
    together = sx.plan(queries, rules=rules)
    assert root_rules(together) == (apply_stored, trace_stored)
    assert sum(step.rule is form_product for step in together.choice.values()) == 1
    assert float(_numeric_work(together).flops) == 18
    assert sum(float(_numeric_work(plan).flops) for plan in separate) == 24

    applied, traced = together(queries)
    expected = left @ right
    np.testing.assert_allclose(applied.value, expected @ vector)
    np.testing.assert_allclose(traced.value, np.trace(expected))


def test_assembly_repeats_the_same_instruction_order_and_guard_dependencies():
    from structax.planner.assemble import assemble

    a = sx.dense(np.array([[3.0, 0.5], [0.5, 2.0]]), sx.positive_definite)
    b = np.array([1.0, -1.0])
    plan = sx.plan((sx.solve(a, b), sx.logdet(a)))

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

    expected = listing(plan.program)
    for _ in range(3):
        rebuilt = assemble(plan.graph, plan.choice)
        assert listing(rebuilt.program) == expected


def test_a_missing_property_of_a_joint_form_names_the_operand_to_change():
    @reduction(Trace, forms=lambda a: (shapes.Request(a.factors, shapes.separated),))
    def joint_trace(a: Product, forms):
        left, right = forms[0]
        identity = kernels.eye(n=a.shape[0], dtype=a.dtype)
        return kernels.sum(kernels.diagonal(left.matvec(right.matvec(identity))))

    a = sx.dense(np.eye(2), sx.positive_definite)
    b = sx.dense(np.diag([1.0, 2.0]))
    rules = Rules((joint_trace, factorizations.pencil))
    with pytest.raises(sx.PlanningError) as failed:
        sx.plan(sx.trace(a @ b), rules=rules)
    assert failed.value.options == ("sx.assume(K.factors[1], sx.hermitian)",)
    with pytest.raises(sx.PlanningError) as missing_both:
        sx.plan(sx.trace(sx.dense(np.eye(2)) @ b), rules=rules)
    assert missing_both.value.options == (
        "sx.assume(K.factors[0], sx.positive_definite) and sx.assume(K.factors[1], sx.hermitian)",
    )


def test_a_missing_backend_kernel_inside_a_region_is_refused_during_planning():
    @kernels.kernel(result=lambda x: (x.shape, x.dtype), flops=lambda x: 0)
    def unimplemented_copy(x): ...

    @reduction(Trace)
    def mapped_trace(a: Dense):
        diagonal = kernels.diagonal(a.matrix)
        return kernels.sum(kernels.map(unimplemented_copy, diagonal, count=a.shape[0]))

    query = sx.trace(sx.dense(np.eye(3)))
    with pytest.raises(
        sx.PlanningError, match="missing kernel unimplemented_copy on the jax backend"
    ):
        sx.plan(query, rules=Rules((mapped_trace,)))


def test_directional_rule_runs_on_torch_and_respects_limits():
    torch = pytest.importorskip("torch")

    @reduction(Apply)
    def directional_apply(a: Dense, vector):
        return kernels.directional(a.matvec, (vector,), (vector,))

    query = sx.apply(sx.dense(torch.eye(2)), torch.ones(2))
    rules = Rules((directional_apply,))
    answer = sx.compute(query, rules=rules)
    assert answer.ok
    torch.testing.assert_close(answer.value, torch.ones(2))
    with pytest.raises(sx.PlanningError) as limited:
        sx.plan(query, rules=rules, limits=sx.Limits(flops=0))
    assert limited.value.options == ("limits=sx.Limits(flops=25)",)


def test_nested_mapped_subqueries_keep_their_parameters_out_of_the_outer_captures():
    @reduction(Trace)
    def mapped_trace(a: Dense):
        rows = kernels.reshape(kernels.diagonal(a.matrix), shape=(2, 3, 4))

        def subtotal(block):
            def row_sum(row):
                return sx.rules.ask(sx.trace(sx.diag(row)))

            return kernels.sum(kernels.map(row_sum, block, count=3))

        return kernels.sum(kernels.map(subtotal, rows, count=2))

    @reduction(Trace)
    def sum_diagonal(a: Diagonal):
        return kernels.sum(a.values)

    matrix = np.diag(np.arange(24.0))
    query = sx.trace(sx.dense(matrix))
    plan = sx.plan(query, rules=Rules((mapped_trace, sum_diagonal)))
    step = plan.choice[plan.graph.roots[0][0]]
    (outer,) = (arg for ins in step.body for arg in ins.inputs if isinstance(arg, Region))
    (inner,) = (arg for ins in outer.body for arg in ins.inputs if isinstance(arg, Region))
    assert step.result.value.repeats == ()
    assert all(not v.repeats for v in outer.captures)
    assert all(len(v.repeats) <= 1 for v in inner.captures)
    np.testing.assert_allclose(plan(query).value, np.trace(matrix))


def test_factor_and_its_status_use_the_operator_backend_with_or_without_a_factorization():
    torch = pytest.importorskip("torch")
    diagonal = torch.tensor([2.0, 3.0], dtype=torch.float64)
    rhs = torch.tensor([1.0, -2.0], dtype=torch.float64)
    for operator in (sx.diag(diagonal), sx.dense(diagonal.diag(), sx.positive_definite)):
        saved = sx.factor(operator, (sx.solve,))
        assert isinstance(saved.status, torch.Tensor)
        result = sx.compute(sx.solve(saved, rhs))
        assert result.ok
        torch.testing.assert_close(result.value, rhs / diagonal)


@pytest.mark.parametrize("reverse", [False, True])
def test_factor_keeps_all_requested_forms_in_either_order(reverse, tmp_path):
    matrix = np.array([[3.0, 1.0], [1.0, 4.0]])
    operator = sx.dense(matrix, sx.positive_definite)
    serve = (sx.logdet, sx.svdvals)
    factor = sx.factor(operator, serve[::-1] if reverse else serve)
    path = tmp_path / "factor.npz"
    sx.save_operator(factor, path)
    for saved in (factor, sx.load_operator(path)):
        queries = tuple(function(saved) for function in serve)
        plan = sx.plan(queries, limits=sx.Limits(form=0))
        assert not any(i.op in {"cholesky", "svd", "eigh"} for i in plan.program.body)
        det, values = plan(queries)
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
        operator = sx.dense(matrix, sx.positive_definite)
        factor = sx.factor(operator, serve=lambda coefficient, rhs: sx.solve(coefficient, rhs))
        matrix[0, 0] = 8
        applied, solved = sx.compute((factor @ rhs, sx.solve(factor, rhs)))
        assert applied.ok and solved.ok
        np.testing.assert_array_equal(factor.matvec(rhs), [2, 3])
        np.testing.assert_allclose(applied.value, [2, 3])
        np.testing.assert_allclose(solved.value, [0.5, 1 / 3])
        np.testing.assert_array_equal(operator.matvec(rhs), [8, 3])


def test_factor_reuses_forms_of_operands_introduced_by_rules():
    diagonal = np.arange(2.0, 8.0)
    update = np.ones((6, 1))
    operator = sx.diag(diagonal, sx.positive_definite) + sx.low_rank(update)
    rhs = np.arange(6.0)
    limits = sx.Limits(form=1)

    def queries(a):
        return sx.solve(a, rhs), sx.logdet(a)

    initial = sx.plan(queries(operator), limits=limits)
    assert "cholesky" in {step.op for step in initial.program.body}
    factor = sx.factor(operator, (sx.solve, sx.logdet), limits=limits)
    served = queries(factor)
    plan = sx.plan(served, limits=limits)
    assert not any(step.op == "cholesky" for step in plan.program.body)
    solved, det = plan(served)
    assert solved.ok and det.ok
    matrix = np.diag(diagonal) + update @ update.T
    np.testing.assert_allclose(solved.value, np.linalg.solve(matrix, rhs))
    np.testing.assert_allclose(det.value, np.linalg.slogdet(matrix)[1])


def test_factor_pytrees_preserve_shared_arrays_and_differentiate_the_original():
    matrix = jax.numpy.array([[3.0, 1.0], [1.0, 4.0]])
    rhs = jax.numpy.array([1.0, 2.0])
    serve = (sx.logdet, sx.svdvals)

    def prepared(matrix):
        return sx.factor(sx.dense(matrix, sx.positive_definite), serve)

    @jax.jit
    def values(factor):
        queries = tuple(f(factor) for f in serve)
        plan = sx.plan(queries, limits=sx.Limits(form=0))
        assert not any(i.op in {"cholesky", "svd", "eigh"} for i in plan.program.body)
        return tuple(r.value for r in plan(queries))

    det, singular = values(prepared(matrix))
    np.testing.assert_allclose(det, np.log(11))
    np.testing.assert_allclose(singular, np.linalg.svd(matrix, compute_uv=False))

    def loss(matrix, rhs):
        return sx.compute(sx.solve(prepared(matrix), rhs)).value.sum()

    gradient = jax.jit(jax.grad(loss, argnums=(0, 1)))(matrix, rhs)
    expected_rhs = np.linalg.solve(matrix.T, np.ones(2))
    expected_matrix = -np.outer(expected_rhs, np.linalg.solve(matrix, rhs))
    np.testing.assert_allclose(gradient[0], expected_matrix)
    np.testing.assert_allclose(gradient[1], expected_rhs)


def test_torch_factor_pytree_keeps_shared_storage_when_leaves_are_transformed():
    torch = pytest.importorskip("torch")
    from torch.utils._pytree import tree_flatten, tree_unflatten

    matrix = torch.tensor([[3.0, 1.0], [1.0, 4.0]], dtype=torch.float64)
    serve = (sx.logdet, sx.svdvals)
    saved = sx.factor(sx.dense(matrix, sx.positive_definite), serve)
    arrays, tree = tree_flatten(saved)
    assert len(arrays) == len({id(v) for v in arrays})
    copied = tree_unflatten([v.clone() for v in arrays], tree)
    queries = tuple(query(copied) for query in serve)
    plan = sx.plan(queries, limits=sx.Limits(form=0))
    assert not any(i.op in {"cholesky", "svd", "eigh"} for i in plan.program.body)
    det, singular = plan(queries)
    assert det.ok and singular.ok
    torch.testing.assert_close(det.value, torch.linalg.slogdet(matrix).logabsdet)
    torch.testing.assert_close(singular.value, torch.linalg.svdvals(matrix))


def test_repeated_queries_respect_each_saved_operator_while_sharing_the_same_arrays():
    from dataclasses import replace

    matrix = jax.numpy.array([[3.0, 1.0], [1.0, 4.0]])
    factor = sx.factor(sx.dense(matrix, sx.positive_definite), (sx.logdet, sx.svdvals))
    failed = replace(factor, status=jax.numpy.int32(sx.Status.VIOLATED))
    queries = sx.logdet(factor), sx.logdet(failed), sx.svdvals(factor), sx.logdet(factor)
    plan = sx.plan(queries, limits=sx.Limits(form=0))
    answers = plan(queries)
    assert [int(r.status) for r in answers] == [
        sx.Status.OK,
        sx.Status.VIOLATED,
        sx.Status.OK,
        sx.Status.OK,
    ]
    assert np.isnan(answers[1].value)
    np.testing.assert_allclose(answers[0].value, answers[3].value)
    assert not any(i.op in {"cholesky", "svd", "eigh"} for i in plan.program.body)


def test_factor_runs_the_logdet_verification_when_no_form_is_needed():
    operator = sx.diag(jax.numpy.array([-1.0, 2.0]), sx.positive_definite)
    factor = sx.factor(operator, serve=sx.logdet)
    assert factor.form is factor.original
    assert factor.verified == (("K", sx.positive_definite),)
    assert factor.status == sx.Status.VIOLATED
    assert sx.compute(sx.logdet(operator)).status == sx.Status.VIOLATED
    result = sx.compute(sx.trace(factor))
    assert result.status == sx.Status.VIOLATED and np.isnan(result.value)


@pytest.mark.parametrize("valid", [False, True])
def test_factor_retains_both_block_cholesky_factors_and_their_status(valid):
    entries = jax.numpy.array([1.0, 2.0 if valid else -1.0])
    operator = sx.block_diag(
        sx.dense(jax.numpy.diag(entries), sx.positive_definite),
        sx.dense(jax.numpy.eye(2), sx.positive_definite),
    )
    rhs = jax.numpy.ones(4)
    original = sx.plan(sx.solve(operator, rhs))
    assert sum(step.op == "cholesky" for step in original.program.body) == 2
    factor = sx.factor(operator)
    assert factor.form is not factor.original
    assert factor.verified == tuple((f"K.blocks[{i}]", sx.positive_definite) for i in range(2))
    query = sx.solve(factor, rhs)
    planned = sx.plan(query)
    assert all(step.op != "cholesky" for step in planned.program.body)
    solved, traced = planned(query), sx.compute(sx.trace(factor))
    expected_status = sx.Status.OK if valid else sx.Status.VIOLATED
    assert factor.status == solved.status == traced.status == expected_status
    if valid:
        np.testing.assert_allclose(solved.value, [1, 0.5, 1, 1])
        assert traced.value == 5
    else:
        assert np.isnan(solved.value).all() and np.isnan(traced.value)


@pytest.mark.parametrize("shape", [(2, 3), (3, 2)])
def test_factor_builds_conforming_rhs_for_rectangular_queries(shape):
    matrix = jax.numpy.ones(shape)
    operator = sx.dense(matrix)
    x, y = map(jax.numpy.ones, reversed(shape))
    assert sx.compute(operator @ x).ok
    applied = sx.factor(operator, serve=sx.apply)
    full_rank = matrix.at[0, 0].set(2.0)
    fitted = sx.factor(sx.dense(full_rank), serve=sx.lstsq)
    assert applied.ok and fitted.ok
    np.testing.assert_allclose(sx.compute(applied @ x).value, matrix @ x)
    np.testing.assert_allclose(
        sx.compute(sx.lstsq(fitted, y)).value, np.linalg.lstsq(full_rank, y)[0], atol=1e-14
    )
    with pytest.raises(ValueError, match="at least one query function in serve"):
        sx.factor(operator, serve=())


@pytest.mark.parametrize("via_lineax", [False, True])
def test_to_dense_checks_limits_before_allocating_and_counts_the_basis(via_lineax):
    operator = sx.diag(jax.numpy.ones(6))

    if via_lineax:
        pytest.importorskip("lineax")
        from structax.interop.lineax import to_lineax

        def materialize(limits):
            return to_lineax(operator, limits=limits).as_matrix()
    else:

        def materialize(limits):
            return sx.to_dense(operator, limits=limits)

    assembly = sx.plan(sx.matrix(operator), limits=sx.Limits(form=36)).program.work
    memory = int(assembly.memory)
    with patch("jax.numpy.eye", wraps=jax.numpy.eye) as eye:
        for limits in (
            sx.Limits(form=36, memory=1),
            sx.Limits(form=36, flops=0),
            sx.Limits(form=36, memory=memory - 1),
        ):
            with pytest.raises(sx.PlanningError):
                materialize(limits)
        eye.assert_not_called()
        matrix = materialize(sx.Limits(form=36, memory=memory, flops=int(assembly.flops)))
        eye.assert_called_once()
        assert eye.call_args.args[0] == 6
    np.testing.assert_array_equal(matrix, np.eye(6))


def test_stack_slices_both_operator_inputs_and_rhs_and_checks_the_original_action():
    rng = np.random.default_rng(9)
    blocks = rng.normal(size=(4, 3, 3))
    blocks = blocks @ blocks.swapaxes(-1, -2) + 3 * np.eye(3)
    scales = 1 + rng.random((4, 3))
    rhs = rng.normal(size=(4, 3, 2))
    operator = direct_sum(
        lambda a, d: sx.dense(a, sx.positive_definite) @ sx.diag(d), blocks, scales
    )
    query = sx.solve(operator, rhs.reshape(-1, 2))
    answer = sx.compute(query)
    expected = np.linalg.solve(blocks * scales[:, None, :], rhs).reshape(-1, 2)
    np.testing.assert_allclose(answer.value, expected)
    np.testing.assert_array_equal(answer.ok, [True, True])
    error = answer.diagnostics.backward_error
    assert error.shape == (2,) and np.all(error < 1e-14)


@pytest.mark.parametrize("kind", ["lti", "semiseparable"])
def test_stack_uses_per_block_shapes_for_validated_operators(kind):
    from structax.structures.lti_ssm import lti_ssm

    diagonal = jax.numpy.ones((2, 3))
    generators = jax.numpy.ones((2, 3, 1))
    if kind == "lti":

        def make(x):
            return lti_ssm(sx.diag(x), x, x, length=2)

        arrays = (diagonal,)
        with pytest.raises(ValueError, match="input and output vectors"):
            sx.direct_sum(
                lambda x, b: lti_ssm(sx.diag(x), b, b, length=2), diagonal, diagonal[:, :2]
            )
    else:

        def make(x, g):
            return sx.semiseparable(x, g, g)

        arrays = (diagonal, generators)
        with pytest.raises(ValueError, match="matching shape"):
            sx.direct_sum(make, diagonal, generators[:, :2])

    stacked = sx.direct_sum(make, *arrays)
    explicit = sx.block_diag(*(make(*parts) for parts in zip(*arrays, strict=True)))
    assert stacked.shape == explicit.shape
    rhs = jax.numpy.arange(1.0, stacked.shape[1] + 1)
    actual = jax.jit(lambda operator, b: sx.compute(operator @ b))(stacked, rhs)
    expected = sx.compute(explicit @ rhs)
    assert actual.ok and expected.ok
    np.testing.assert_allclose(actual.value, expected.value)


def test_separate_with_identity_avoids_forming_identity():
    import jax

    with jax.enable_x64():
        rng = np.random.default_rng(12)
        n = 12
        x = rng.normal(size=(n, n))
        matrix = x @ x.T + np.eye(n)
        t = sx.dense(matrix, sx.positive_definite)
        k = sx.kron(t, sx.identity(n)) + sx.kron(sx.identity(n), t)
        plan = sx.plan(sx.logdet(k), limits=sx.Limits(form=0))
        explanation = plan.explain()
        assert "separate_with_identity" in explanation
        assert "form_matrix" not in explanation
        result = plan(sx.logdet(k))
        assert result.ok
        eig = np.linalg.eigvalsh(matrix)
        expected = np.sum(np.log(eig[:, None] + eig[None, :]))
        np.testing.assert_allclose(result.value, expected, rtol=1e-13)


def test_direct_solve_checks_the_original_action_of_inverse_parts():
    a = np.array([[1.0, 2.0], [3.0, 6.0 + 1e-8]])
    cancellation = np.eye(2) - np.linalg.inv(a)
    coefficient = sx.inv(sx.dense(a)) + sx.dense(cancellation)
    query = sx.solve(coefficient, np.ones(2))
    checked = sx.compute(query, limits=sx.Limits(form=4))
    assert checked.status == sx.Status.UNRESOLVED
    assert np.isnan(checked.value).all()
    assert checked.diagnostics.backward_error > 1e-12
    assert sx.compute(query, limits=sx.Limits(form=4), check=False).ok


@pytest.mark.parametrize("inverse", [False, True])
def test_matrix_derivatives_follow_the_structured_action_under_jit(inverse):
    import jax.numpy as jnp

    a = jnp.array([[1 + 1j, 2], [-1j, 3], [2, 1j]])
    d = jnp.array([1.5, 2.0])

    def form(d):
        diagonal = sx.diag(d)
        operator = sx.inv(diagonal) if inverse else (sx.dense(a) @ diagonal).H
        return sx.compute(sx.matrix(operator), limits=sx.Limits(form=6)).value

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
    @reduction(Apply, method=sx.CG)
    def inaccurate_solver(a: sx.Operator, vector):
        return vector

    k = sx.assume(sx.dense(np.eye(2)) + sx.inv(sx.diag(np.array([2.0, 3.0]))), sx.positive_definite)
    query = sx.solve(k, np.ones(2), method=sx.CG(preconditioner=None))
    rules = sx.rules.default_rules.extend(inaccurate_solver)
    result = sx.compute(query, rules=rules)
    assert "inaccurate_solver" in sx.explain(query, rules=rules)
    assert result.status == sx.Status.NOT_CONVERGED
    assert np.isnan(result.value).all()


@pytest.mark.parametrize("first_sign", [-1.0, 1.0])
def test_plans_distinguish_signed_zero_weights(first_sign):
    from structax.backends import use_backend

    with use_backend("numpy"):
        a = sx.diag(np.array([2.0]))
        x = np.ones(1)
        for sign in (first_sign, -first_sign):
            query = ((sign * 0.0) * a) @ x
            np.testing.assert_array_equal(np.signbit(sx.compute(query).value), [sign < 0])
            fresh = ((sign * 0.0) * sx.diag(np.array([3.0]))) @ x
            assert sx.plan(query) is sx.plan(fresh)


def test_compiled_static_fields_keep_the_sign_of_zero():
    import jax.numpy as jnp

    sign = jax.jit(lambda method: jnp.signbit(method.atol))
    assert not sign(sx.CG(atol=0.0))
    assert sign(sx.CG(atol=-0.0))


def test_a_matrix_function_descriptor_preserves_signed_zero_in_plans_and_jit():
    import jax.numpy as jnp

    a = sx.diag(jnp.array([2.0]))
    x = jnp.ones(1)
    signbit = jax.jit(lambda k: jnp.signbit(k.function.exponent))
    positive, negative = sx.power(a, 0.0), sx.power(a, -0.0)
    assert not signbit(positive)
    assert signbit(negative)
    assert sx.plan(positive @ x) is not sx.plan(negative @ x)
    assert sx.plan(negative @ x) is sx.plan(sx.power(a, -0.0) @ x)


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

    a = sx.diag(np.array([2.0]))
    x = np.ones(1)

    def plan(fn):
        return sx.plan(sx.scalar_function("custom", fn)(a) @ x)

    identity = IdentityCallback()
    assert plan(identity) is plan(identity)
    assert plan(identity) is not plan(IdentityCallback())
    assert plan(Shift(2.0, "first")) is plan(Shift(2.0, "second"))


@pytest.mark.parametrize("first", [0.0, -0.0], ids=["positive-first", "negative-first"])
def test_joint_queries_keep_distinct_literal_arguments_and_kernel_options(first):
    from structax.backends import use_backend

    a = sx.diag(np.arange(1.0, 3.0))
    x = np.ones(2)
    with use_backend("numpy"):
        for extra in ([], [1.0]):
            queries = tuple(
                sx.chebyshev_poly(a, x, [c, *extra], interval=(-1.0, 1.0)) for c in (first, -first)
            )
            plan = sx.plan(queries)
            for result, query in zip(plan(queries), queries, strict=True):
                np.testing.assert_array_equal(
                    np.signbit(result.value), np.signbit(sx.compute(query).value)
                )
            if extra:
                assert sum(ins.op == "chebyshev_stream" for ins in plan.program.body) == 2


def test_lsmr_norm_witness_belongs_to_the_computation():
    from structax.backends import use_backend
    from structax.rules.named import least_squares_minimal_residual

    rng = np.random.default_rng(51)
    a = sx.dense(rng.normal(size=(5, 3)) * [1, 10, 100])
    b = rng.normal(size=5)
    query = sx.lstsq(a, b, method=sx.LSMR(rtol=1e-4, max_iterations=2))
    native = least_squares_minimal_residual
    alternative = sx.rules.default_rules.without(native.name).extend(replace(native, name="fit"))
    with use_backend("numpy"):
        reference = sx.compute(query)
        renamed = sx.compute(query, rules=alternative)
    assert reference.ok and renamed.ok
    np.testing.assert_array_equal(reference.value, renamed.value)
    assert reference.diagnostics.iterations == renamed.diagnostics.iterations == 2


@pytest.mark.parametrize("overflowing_witness", [False, True])
def test_a_custom_lsmr_reduction_must_meet_a_least_squares_stopping_test(overflowing_witness):
    @reduction(LeastSquares, method=sx.LSMR)
    def inaccurate_fit(a: sx.Operator, vector):
        if overflowing_witness:
            sx.rules.norm_witness(vector * float(np.finfo(np.float64).max))
        return vector

    rules = sx.rules.default_rules.extend(inaccurate_fit)
    k = sx.diag(np.array([2.0, 3.0]))
    query = sx.lstsq(k, np.ones(2), method=sx.LSMR())
    result = sx.compute(query, rules=rules)
    assert "inaccurate_fit" in sx.explain(query, rules=rules)
    assert result.status == sx.Status.NOT_CONVERGED
    assert np.isnan(result.value).all()


@pytest.mark.parametrize("shape", [(2, 3), (0, 3), (3, 0)])
def test_stored_matrix_and_its_derivatives_need_no_identity_basis(shape):
    import jax.numpy as jnp

    a = jnp.arange(np.prod(shape), dtype=float).reshape(shape)
    limits = sx.Limits(form=0)

    def form(x):
        return sx.compute(sx.matrix(sx.dense(x).T), limits=limits).value

    p = sx.plan(sx.matrix(sx.dense(a).T), limits=limits)
    for program in (p.program, p.forward.program, p.reverse.scalar_program):
        assert all(instruction.op != "eye" for instruction in program.body)
    np.testing.assert_array_equal(jax.jvp(jax.jit(form), (a,), (a,))[1], a.T)
    np.testing.assert_array_equal(jax.vjp(jax.jit(form), a)[1](a.T)[0], a)


@pytest.mark.parametrize("name", ["pinv", "null_space"])
def test_matrix_reuses_the_spectral_action_derivatives(name):
    import jax.numpy as jnp

    a = jnp.array([[3.0, 0.2], [0.2, 6.0], [0.1, 2.0]])

    def formed(x):
        op = getattr(sx, name)(sx.dense(x))
        return sx.compute(sx.matrix(op), limits=sx.Limits(form=9)).value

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
    @reduction(Trace, method=sx.Hutchinson, offer=lambda q: sx.Hutchinson(probes=q.method.probes))
    def diagonal_trace(a: Diagonal, method):
        return kernels.sum(a.values)

    a = sx.diag(np.array([1.0, 4.0]))
    rules = Rules((diagonal_trace,))
    query = sx.trace(a, method=sx.Approx(probes=5))
    plan = sx.plan(query, rules=rules)
    assert plan.methods == (sx.Hutchinson,)
    assert plan(query).value == 5
    with pytest.raises(sx.PlanningError):
        sx.plan(sx.trace(a), rules=rules)

    def value_dependent(q):
        kernels.sum(q.operator.values)
        return sx.Hutchinson(probes=1)

    with pytest.raises(ValueError, match="offers must read structure only"):
        sx.plan(query, rules=Rules((replace(diagonal_trace, offer=value_dependent),)))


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
    query = sx.trace(sx.diag(np.ones(1)))
    for rules in (Rules((general, special, particular)), Rules((particular, special, general))):
        assert rules.differential("derivative", query) is particular
        assert rules.without(particular.name).differential("derivative", query) is special
        assert rules.differential("derivative", sx.trace(sx.dense(np.eye(2)))) is general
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
    return sx.diag(_captured_diagonal, sx.positive_definite)


@pytest.fixture(autouse=False)
def double_precision():
    with jax.enable_x64():
        yield


def factory_query(entries, rhs, kind):
    coefficient = sx.diag(entries, sx.positive_definite)
    if kind == "operator":

        def preconditioner(_):
            return coefficient
    elif kind == "array":

        def preconditioner(_):
            return sx.diag(entries, sx.positive_definite)
    elif kind == "default":

        def preconditioner(_, diagonal=entries):
            return sx.diag(diagonal, sx.positive_definite)
    else:

        def preconditioner(a):
            return a

    return sx.solve(
        coefficient,
        rhs,
        method=sx.CG(preconditioner=preconditioner, max_iterations=2, rtol=1e-12),
    )


@pytest.mark.slow
@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize("kind", ["operator", "array", "default", "coefficient"])
def test_captured_preconditioners_compute_plan_jit_and_grad(kind):
    entries = jnp.linspace(2.0, 3.0, 12)
    rhs = jnp.linspace(0.5, 1.5, 12)
    query = factory_query(entries, rhs, kind)
    plan = sx.plan(query)
    structure, values = split(query)
    assert len(slots(structure)) == 2
    assert split(join(structure, values))[0] == structure
    expected = np.asarray(rhs) / np.asarray(entries)
    np.testing.assert_allclose(plan(query).value, expected, rtol=1e-12)
    np.testing.assert_allclose(sx.compute(query).value, expected, rtol=1e-12)

    def solve(diagonal, vector):
        return sx.compute(factory_query(diagonal, vector, kind)).value

    np.testing.assert_allclose(jax.jit(solve)(entries, rhs), expected, rtol=1e-12)
    gradient = jax.jit(jax.grad(lambda d: solve(d, rhs).sum()))(entries)
    np.testing.assert_allclose(gradient, -np.asarray(rhs) / np.asarray(entries) ** 2, rtol=1e-12)


@pytest.mark.usefixtures("double_precision")
def test_factory_plan_rebinds_changed_capture_without_replanning():
    entries = jnp.linspace(2.0, 3.0, 12)
    captured = sx.diag(entries, sx.positive_definite)
    coefficient = sx.diag(jnp.linspace(3.0, 4.0, 12), sx.positive_definite)
    method = sx.CG(preconditioner=lambda _: captured, rtol=1e-12)
    query = sx.solve(coefficient, jnp.ones(12), method=method)
    plan = sx.plan(query)
    captured = sx.diag(entries + 1, sx.positive_definite)
    assert split(query)[0] == plan.structure
    np.testing.assert_allclose(plan(query).value, 1 / np.linspace(3.0, 4.0, 12), rtol=1e-12)


@pytest.mark.usefixtures("double_precision")
def test_factory_globals_are_inputs_and_rebound(monkeypatch):
    entries = jnp.linspace(2.0, 3.0, 12)
    monkeypatch.setitem(globals(), "_captured_diagonal", entries)
    coefficient = sx.diag(entries + 1, sx.positive_definite)
    query = sx.solve(
        coefficient, jnp.ones(12), method=sx.CG(preconditioner=global_preconditioner, rtol=1e-12)
    )
    plan = sx.plan(query)
    assert len(slots(plan.structure)) == 3
    monkeypatch.setitem(globals(), "_captured_diagonal", entries + 1)
    assert split(query)[0] == plan.structure
    np.testing.assert_allclose(plan(query).value, 1 / np.asarray(entries + 1), rtol=1e-12)


@pytest.mark.usefixtures("double_precision")
def test_factory_array_namespace_is_static():
    # NumPy and JAX namespaces expose shape and dtype functions, but are not arrays.
    def preconditioner(a):
        assert np.dtype(a.dtype).kind == "f"
        assert jnp.float64 is not None
        return a

    entries = jnp.linspace(2.0, 3.0, 12)
    query = sx.solve(
        sx.diag(entries, sx.positive_definite),
        jnp.ones(12),
        method=sx.CG(preconditioner=preconditioner, max_iterations=1),
    )
    np.testing.assert_allclose(sx.compute(query).value, 1 / np.asarray(entries), rtol=1e-12)


@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize("kind", ["operator", "array", "default", "coefficient"])
def test_torch_captured_preconditioners(kind):
    torch = pytest.importorskip("torch")
    with sx.use_backend("torch"):
        entries = torch.linspace(2.0, 3.0, 12, dtype=torch.float64, requires_grad=True)
        rhs = torch.ones(12, dtype=torch.float64)
        query = factory_query(entries, rhs, kind)
        plan = sx.plan(query)
        answer = plan(query)
        np.testing.assert_allclose(answer.value.detach().numpy(), 1 / entries.detach().numpy())
        gradient = torch.autograd.grad(answer.value.sum(), entries)[0]
        np.testing.assert_allclose(gradient.numpy(), -1 / entries.detach().numpy() ** 2, rtol=1e-12)
        np.testing.assert_allclose(sx.compute(query).value.detach().numpy(), answer.value.detach())


def block_problem():
    rng = np.random.default_rng(408)
    matrices = []
    for _ in range(4):
        factor = rng.normal(size=(9, 9))
        matrices.append(factor @ factor.T + 2 * np.eye(9))
    block = sx.block_diag(*(sx.dense(jnp.asarray(a), sx.positive_definite) for a in matrices))
    dense = np.zeros((36, 36))
    for i, matrix in enumerate(matrices):
        dense[9 * i : 9 * (i + 1), 9 * i : 9 * (i + 1)] = matrix
    update = jnp.asarray(rng.normal(size=(36, 2)) * 0.1)
    return block, dense, update


@pytest.mark.slow
@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize("kind", ["diagonal", "update", "scale"])
def test_block_queries_match_dense_and_bound_search(kind):
    block, dense, update = block_problem()
    if kind == "diagonal":
        diagonal = jnp.linspace(0.2, 0.5, 36)
        query = sx.trace(sx.inv(block + sx.diag(diagonal, sx.positive_definite)))
        expected = np.trace(np.linalg.inv(dense + np.diag(diagonal)))
    elif kind == "update":
        matrix = block + sx.positive(jnp.array(0.3)) * sx.identity(36) + sx.low_rank(update)
        query = sx.trace(sx.inv(matrix))
        expected = np.trace(np.linalg.inv(dense + 0.3 * np.eye(36) + update @ update.T))
    else:
        query = sx.diagonal(sx.inv(sx.positive(jnp.array(0.3)) * block))
        expected = np.diag(np.linalg.inv(0.3 * dense))
    start = perf_counter()
    plan = sx.plan(query)
    elapsed = perf_counter() - start
    np.testing.assert_allclose(plan(query).value, expected, rtol=2e-12, atol=2e-12)
    assert plan.graph.complete
    # Bound graph growth independently of CPU load and JAX compilation time.
    assert len(plan.graph.candidates) < 1200, (elapsed, len(plan.graph.candidates))
    if kind == "scale":
        independent = sx.plan(query, limits=sx.Limits(budget=10_001))
        assert independent.explain() == plan.explain()
        assert independent.program.work == plan.program.work


@pytest.mark.usefixtures("double_precision")
# Full composition sweep; individual families and AD have default representatives.
@pytest.mark.slow
def test_block_shift_update_logdet_gradient_with_default_budget():
    block, dense, update = block_problem()

    def value(shift):
        matrix = block + sx.positive(shift) * sx.identity(36) + sx.low_rank(update)
        return sx.compute(sx.logdet(matrix)).value

    def reference(shift):
        return jnp.linalg.slogdet(jnp.asarray(dense) + shift * jnp.eye(36) + update @ update.T)[1]

    shift = jnp.array(0.3)
    np.testing.assert_allclose(value(shift), reference(shift), rtol=2e-13)
    np.testing.assert_allclose(jax.grad(value)(shift), jax.grad(reference)(shift), rtol=2e-13)


def kron_problem(kind):
    columns = [0.4 ** np.arange(6), 0.6 ** np.arange(6)]
    factors = [sx.toeplitz(jnp.asarray(c), sx.positive_definite) for c in columns]
    matrices = [c[np.abs(np.arange(6)[:, None] - np.arange(6))] for c in columns]
    if kind == "product":
        operator = sx.kron(*factors) + 0.1 * sx.identity(36)
        matrix = np.kron(*matrices) + 0.1 * np.eye(36)
    else:
        operator = sx.kron_sum(*factors)
        matrix = np.kron(matrices[0], np.eye(6)) + np.kron(np.eye(6), matrices[1])
        if kind == "shifted_sum":
            operator = operator + 0.1 * sx.identity(36)
            matrix = matrix + 0.1 * np.eye(36)
    return operator, matrix


@pytest.mark.slow
@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize("kind", ["product", "sum", "shifted_sum"])
@pytest.mark.parametrize("quantity", ["solve", "logdet", "diagonal", "trace", "sample"])
def test_kronecker_axis_factors_fit_default_limit(kind, quantity):
    operator, matrix = kron_problem(kind)
    if quantity == "solve":
        query = sx.solve(operator, jnp.ones(36))
        expected = np.linalg.solve(matrix, np.ones(36))
    elif quantity == "logdet":
        query = sx.logdet(operator)
        expected = np.linalg.slogdet(matrix)[1]
    elif quantity == "diagonal":
        query = sx.diagonal(sx.inv(operator))
        expected = np.diag(np.linalg.inv(matrix))
    elif quantity == "trace":
        query = sx.trace(sx.inv(operator))
        expected = np.trace(np.linalg.inv(matrix))
    else:
        query = sx.sample(operator, jax.random.key(22), count=3)
        expected = None
    plan = sx.plan(query)
    result = plan(query)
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
        for goal, candidates in plan.graph.candidates.items()
    )


@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize("kind", ["product", "sum", "shifted_sum"])
@pytest.mark.parametrize("limit", [0, 6, 35])
def test_explicit_kronecker_factor_limits_are_strict(kind, limit):
    operator, _ = kron_problem(kind)
    with pytest.raises(sx.PlanningError, match="limit"):
        sx.plan(sx.logdet(operator), limits=sx.Limits(form=limit))


@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize("size", [2, 3, 6])
def test_default_limit_does_not_form_full_toeplitz(size):
    operator = sx.toeplitz(jnp.asarray(0.4 ** np.arange(size)), sx.positive_definite)
    with pytest.raises(sx.PlanningError, match="limit"):
        sx.plan(sx.matrix(operator))


@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize(
    *representative_cases(
        ("quantity", ["solve", "logdet", "diagonal", "trace", "sample"]),
        ("kind", ["product", "sum", "shifted_sum"]),
    )
)
def test_kronecker_axis_factors_fit_default_limit_smoke(kind, quantity):
    test_kronecker_axis_factors_fit_default_limit(kind, quantity)


@pytest.mark.parametrize(
    *representative_cases(("build", (lambda a, b: a @ b, sx.kron, sx.block_diag)))
)
def test_named_solve_uses_the_original_composite_coefficient_smoke(build):
    test_named_solve_uses_the_original_composite_coefficient(build)


@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize(
    *representative_cases(("kind", ["operator", "array", "default", "coefficient"]))
)
def test_captured_preconditioners_compute_plan_jit_and_grad_smoke(kind):
    test_captured_preconditioners_compute_plan_jit_and_grad(kind)


@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize(*representative_cases(("kind", ["diagonal", "update", "scale"])))
def test_block_queries_match_dense_and_bound_search_smoke(kind):
    test_block_queries_match_dense_and_bound_search(kind)
