"""A user rule can batch independent products with the same matrix."""

from dataclasses import dataclass, replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as sx
from structax import kernels
from structax.errors import Unsupported
from structax.operators import BlockDiagonal, Dense, Product
from structax.queries import Apply, SVDvals, Trace


def _dense_products(queries, identify):
    groups = {}
    for q in queries:
        if (
            isinstance(q, Apply)
            and q.method is None
            and isinstance(q.operator, Dense)
            and q.vector.ndim == 1
        ):
            groups.setdefault((identify(q.operator), q.vector.dtype), []).append(q)
    for group in groups.values():
        if len(group) > 1:
            yield group[0].operator, group


@sx.rules.fusion(_dense_products, proof="Matrix.mul_apply")
def batched_dense_products(a, queries):
    """Stack right-hand sides to compute several products in one matrix multiply."""
    rhs = kernels.concatenate(tuple(q.vector[:, None] for q in queries), axis=1)
    products = a.matvec(rhs)
    return tuple(products[:, i] for i in range(len(queries)))


def test_external_dense_batch_uses_one_multiply_and_preserves_derivatives():
    matrix = jnp.arange(32.0 * 48).reshape(32, 48)
    x, y = jnp.arange(48.0), jnp.ones(48)
    # This target values reading the same matrix once over packing two RHS columns.
    target = sx.TargetProfile("bandwidth", flops_per_second=1e12, bytes_per_second=1.0)
    limits = sx.Limits(target=target)
    rules = sx.rules.default_rules.extend(batched_dense_products)

    def queries(matrix):
        a = sx.dense(matrix)
        return a @ x, a @ y

    questions = queries(matrix)
    joint = sx.plan(questions, rules=rules, limits=limits)
    serial = sx.plan(questions, limits=limits)

    def count(plan):
        return sum(ins.op == "matmul" for ins in plan.program.body)

    assert count(joint) == 1 and count(serial) == 2
    assert batched_dense_products in joint.rules_used
    assert "[shared by" in joint.explain()
    # The selected batch runs once and is charged once across the two roots.
    assert joint.program.work.flops == serial.program.work.flops
    assert int(joint.program.work.flops - joint.cost().checks.flops) == 2 * matrix.size
    rows = [int(work.flops) for work in joint.cost().queries.values()]
    assert sorted(rows) == [0, 2 * matrix.size]
    # Packing both columns requires more storage than the independent actions.
    memory_cap = int(serial.program.work.memory)
    assert int(joint.program.work.memory) > memory_cap
    capped = sx.plan(questions, rules=rules, limits=sx.Limits(target=target, memory=memory_cap))
    assert count(capped) == 2 and int(capped.program.work.memory) <= memory_cap
    for answer, vector in zip(joint(questions), (x, y), strict=True):
        assert answer.ok
        np.testing.assert_allclose(answer.value, matrix @ vector)

    def loss(matrix):
        first, second = sx.compute(queries(matrix), rules=rules, limits=limits)
        return first.value.sum() + 2 * second.value.sum()

    expected = np.broadcast_to(x + 2 * y, matrix.shape)
    np.testing.assert_allclose(jax.jit(jax.grad(loss))(matrix), expected)


def test_adding_an_independent_producer_preserves_the_available_joint_plan():
    from structax.rules.closure import apply_leaf

    a = sx.dense(np.arange(32.0 * 48).reshape(32, 48))
    qs = a @ np.ones(48), a @ np.arange(48.0)
    limits = sx.Limits(
        target=sx.TargetProfile("bandwidth", flops_per_second=1e12, bytes_per_second=1)
    )
    registered = sx.rules.default_rules.extend(batched_dense_products)
    original = sx.plan(qs, rules=registered, limits=limits)
    extended = sx.plan(
        qs, rules=registered.extend(replace(apply_leaf, name="also_apply")), limits=limits
    )
    assert sum(ins.op == "matmul" for ins in extended.program.body) == 1
    assert extended.program.work == original.program.work
    assert batched_dense_products in extended.rules_used


def test_joint_answers_can_share_one_component_of_a_tuple():
    from structax.rules.closure import logabsdet_leaf, slogdet_leaf

    def paired(queries, identify):
        signed, magnitude = queries
        if identify(signed.operator) == identify(magnitude.operator):
            yield signed.operator, queries

    @sx.rules.fusion(paired)
    def signed_and_magnitude(a, queries):
        phase, magnitude = slogdet_leaf.body(a)
        return (phase, magnitude), magnitude

    a = sx.diag(np.array([-2.0, 3.0]))
    queries = sx.slogdet(a), sx.logabsdet(a)
    rules = sx.rules.Rules((slogdet_leaf, logabsdet_leaf, signed_and_magnitude))
    plan = sx.plan(queries, rules=rules)
    assert plan.rules_used == (signed_and_magnitude,)
    signed, magnitude = plan(queries)
    assert signed.ok and magnitude.ok
    np.testing.assert_allclose(signed.value, (-1.0, np.log(6)))
    np.testing.assert_allclose(magnitude.value, signed.value[1])


@pytest.mark.parametrize("count", [1, 3])
def test_fusion_requires_one_answer_per_query(count):
    @sx.rules.fusion(_dense_products)
    def wrong_count(a, queries):
        return (a.matvec(queries[0].vector),) * count

    a = sx.dense(np.eye(2))
    queries = a @ np.ones(2), a @ np.zeros(2)
    with pytest.raises(ValueError, match="wrong_count must return one answer for each of its 2"):
        sx.plan(queries, rules=sx.rules.default_rules.extend(wrong_count))


def test_fusion_matcher_must_read_structure_only():
    def groups(queries, identify):
        kernels.sum(queries[0].vector)
        yield from _dense_products(queries, identify)

    invalid = sx.rules.fusion(groups)(batched_dense_products.body)
    matrix = sx.dense(np.eye(2))
    with pytest.raises(ValueError, match="groups must read structure only"):
        sx.plan(
            (matrix @ np.ones(2), matrix @ np.zeros(2)),
            rules=sx.rules.default_rules.extend(invalid),
        )


def test_expensive_fusion_is_skipped_under_portable_and_launch_bound_costs():
    a = sx.dense(np.eye(3))
    questions = a @ np.ones(3), a @ np.zeros(3)
    # The independent matvecs avoid packing and unpacking the batch.
    rules = sx.rules.default_rules.extend(batched_dense_products)
    assert batched_dense_products not in sx.plan(questions, rules=rules).rules_used

    target = sx.TargetProfile(
        "launch-bound", flops_per_second=1e12, bytes_per_second=1e12, instruction_seconds=1.0
    )
    plan = sx.plan(questions, limits=sx.Limits(target=target), rules=rules)
    assert batched_dense_products not in plan.rules_used


@pytest.mark.parametrize("determinant", [sx.slogdet, sx.logabsdet])
def test_slq_with_a_different_output_schema_keeps_its_own_reduction(determinant):
    matrix = sx.diag(jnp.array([2.0, 2.0]), sx.positive_definite)
    questions = (
        sx.solve(matrix, jnp.ones(2), method=sx.CG(preconditioner=None)),
        determinant(matrix, method=sx.SLQ(probes=3, steps=2), key=jax.random.key(3)),
    )
    plan = sx.plan(questions)
    assert "shared_krylov" not in {rule.name for rule in plan.rules_used}
    x, det = plan(questions)
    assert x.ok and det.ok
    np.testing.assert_allclose(x.value, 0.5)
    np.testing.assert_allclose(
        det.value, (1.0, np.log(4)) if determinant is sx.slogdet else np.log(4)
    )


def test_dynamic_weight_in_distributed_inverse_keeps_independent_cg():
    a = sx.dense(np.eye(2), sx.positive_definite)
    inverse = sx.assume(sx.kron(np.array(2.0) * sx.inv(a), sx.inv(a)), sx.positive_definite)
    vectors = (np.ones(4), np.arange(4.0))
    method = sx.CG(preconditioner=None)
    queries = tuple(sx.apply(inverse, b, method=method) for b in vectors)
    plan = sx.plan(queries)
    assert "shared_krylov" not in {rule.name for rule in plan.rules_used}
    for b, answer in zip(vectors, plan(queries), strict=True):
        assert answer.ok
        np.testing.assert_allclose(answer.value, 2 * b)


def test_budget_bounds_the_number_of_fusion_proposals():
    def proposals(queries, identify):
        while True:
            yield queries[0].operator, queries

    # This premise is unavailable, so each proposal is rejected without changing the graph.
    rule = sx.rules.fusion(proposals, when=sx.unitary)(batched_dense_products.body)
    a = sx.dense(np.eye(3))
    queries = a @ np.ones(3), a @ np.zeros(3)
    with pytest.raises(sx.SearchBudgetExceeded, match="fusion group budget"):
        sx.plan(queries, rules=sx.rules.default_rules.extend(rule), limits=sx.Limits(budget=20))


def test_batched_quadratics_still_report_the_requested_iterative_method():
    a = sx.inv(sx.diag(np.arange(1.0, 5.0), sx.positive_definite))
    method = sx.CG(preconditioner=None)
    queries = tuple(sx.quad(a, b, method=method) for b in (np.ones(4), np.arange(4.0)))
    plan = sx.plan(queries)
    assert "shared_krylov" in plan.explain(brief=True)
    assert plan.methods == (sx.CG,) and not plan.exact


def test_renaming_the_quadratic_reduction_preserves_cg_sharing_and_derivatives():
    from structax.rules.closure import quad_from_apply

    renamed = replace(quad_from_apply, name="quadratic_from_solve")
    rules = sx.rules.default_rules.without(quad_from_apply.name).extend(renamed)
    diagonal = jnp.array([2.0, 3.0, 5.0])
    inverse = sx.inv(sx.diag(diagonal, sx.positive_definite))
    method = sx.CG(preconditioner=None)

    def questions(b):
        return tuple(sx.quad(inverse, rhs, method=method) for rhs in (b, 2 * b))

    b = jnp.array([1.0, -0.5, 2.0])
    plan = sx.plan(questions(b), rules=rules)
    assert renamed in plan.rules_used
    recurrences = [i.op for i in plan.program.body if "conjugate_gradient" in i.op]
    assert recurrences == ["batched_conjugate_gradient"]

    def objective(b):
        first, second = plan(questions(b))
        return first.value + second.value

    expected = 10 * b / diagonal
    np.testing.assert_allclose(jax.jit(jax.grad(objective))(b), expected, rtol=1e-5)
    _, tangent = jax.jvp(objective, (b,), (jnp.ones_like(b),))
    np.testing.assert_allclose(tangent, expected.sum(), rtol=1e-5)


def test_shared_solve_keeps_the_wrappers_column_guards_and_diagnostics():
    from structax.queries import Quad, Query
    from structax.rules.closure import quad_from_apply

    @dataclass(frozen=True, kw_only=True)
    class Energy(Query):
        vector: object

        def result(self, properties):
            return sx.quad(self.operator, self.vector).result(properties)

    @sx.rules.reduction(Energy, method=sx.Method)
    def half_quadratic(a, vector, method, key):
        sx.rules.measure("error_indicator", kernels.sum(kernels.abs(vector), axis=0))
        return 0.5 * sx.rules.ask(sx.quad(a, vector, method=method, key=key), columns=True)

    @sx.rules.reduction(Quad, method=sx.Method)
    def checked_quadratic(a, vector, method, key):
        value = quad_from_apply.body(a, vector, method, key)
        sx.rules.measure("error_indicator", kernels.abs(vector[0]))
        return sx.rules.guard(value, sx.rules.check(vector[0] >= 0, per_column=True))

    rules = sx.rules.default_rules.without(quad_from_apply.name).extend(
        checked_quadratic, half_quadratic
    )
    a = sx.diag(np.array([2.0, 3.0, 5.0]), sx.positive_definite)
    b = np.array([[0.0, 1.0, -1.0, 1.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])
    method = sx.CG(max_iterations=1, preconditioner=None)
    questions = (
        sx.quad(sx.inv(a), b, method=method),
        Energy(operator=sx.inv(a), vector=np.array([0.0, 1.0, 0.0]), method=method),
    )
    plan = sx.plan(questions, rules=rules)
    assert {checked_quadratic, half_quadratic} <= set(plan.rules_used)
    assert [i.op for i in plan.program.body if "conjugate_gradient" in i.op] == [
        "batched_conjugate_gradient"
    ]
    quad, energy = plan(questions)
    np.testing.assert_array_equal(
        quad.status, [sx.Status.OK, sx.Status.OK, sx.Status.UNRESOLVED, sx.Status.NOT_CONVERGED]
    )
    np.testing.assert_allclose(quad.value, [0.0, 0.5, np.nan, np.nan])
    np.testing.assert_array_equal(quad.diagnostics.iterations, [0, 1, 1, 1])
    np.testing.assert_array_equal(quad.diagnostics.error_indicator, [0, 1, 1, 1])
    assert energy.ok and energy.diagnostics.iterations == 1
    assert energy.diagnostics.error_indicator == 1  # The inner rule measured zero.
    np.testing.assert_allclose(energy.value, 1 / 6)


def test_replacing_the_cg_implementation_keeps_its_own_guard():
    from structax.rules.named import conjugate_gradients

    def checked_solve(a, vector, method):
        value = conjugate_gradients.body(a, vector, method)
        return sx.rules.guard(value, sx.rules.check(vector[0] >= 0, per_column=True))

    custom_cg = replace(conjugate_gradients, body=checked_solve)
    rules = sx.rules.default_rules.without(conjugate_gradients.name).extend(custom_cg)
    a = sx.diag(np.array([2.0, 3.0]), sx.positive_definite)
    method = sx.CG(preconditioner=None)
    queries = tuple(sx.quad(sx.inv(a), b, method=method) for b in (np.ones(2), -np.ones(2)))
    plan = sx.plan(queries, rules=rules)
    assert custom_cg in plan.rules_used and "shared_krylov" not in plan.explain(brief=True)
    good, bad = plan(queries)
    assert good.ok and bad.status == sx.Status.UNRESOLVED
    np.testing.assert_allclose(good.value, 1 / 2 + 1 / 3)
    assert np.isnan(bad.value)


def test_one_trip_map_keeps_its_solve_in_its_own_scope():
    from structax.queries import Quad
    from structax.rules.closure import quad_from_apply

    @sx.rules.reduction(Quad, method=sx.Method)
    def mapped_quadratic(a, vector, method, key):
        def quadratic(scale):
            return scale * quad_from_apply.body(a, vector, method, key)

        return kernels.map(quadratic, kernels.ones((1,), dtype=vector.dtype), count=1)[0]

    rules = sx.rules.default_rules.without(quad_from_apply.name).extend(mapped_quadratic)
    a = sx.diag(np.array([2.0, 3.0]), sx.positive_definite)
    method = sx.CG(preconditioner=None)
    queries = (
        sx.quad(sx.inv(a), np.ones(2), method=method),
        sx.solve(a, np.eye(2)[0], method=method),
    )
    plan = sx.plan(queries, rules=rules)
    assert "shared_krylov" not in {rule.name for rule in plan.rules_used}
    quad, solved = plan(queries)
    assert quad.ok and solved.ok
    np.testing.assert_allclose(quad.value, 1 / 2 + 1 / 3)
    np.testing.assert_allclose(solved.value, [0.5, 0.0])


def test_joint_randomized_svd_preserves_the_estimator_derivative_policy():
    def duplicates(queries, identify):
        first, second = queries
        if isinstance(first, SVDvals) and identify(first) == identify(second):
            yield first.operator, queries

    @sx.rules.fusion(duplicates)
    def shared_estimate(a, queries):
        value = sx.rules.ask(queries[0])
        return value, value

    def questions(entries):
        key = jax.random.key(0)
        method = sx.RandomizedSVD(oversampling=0, power_iterations=0)
        query = sx.svdvals(sx.diag(entries), k=1, method=method, key=key)
        return query, query

    rules = sx.rules.default_rules.extend(shared_estimate)
    entries = jnp.array([3.0, 2.0, 1.0])
    plan = sx.plan(questions(entries), rules=rules)
    assert shared_estimate in plan.rules_used and plan.methods == (sx.RandomizedSVD,)

    def estimate(d):
        first, _ = sx.compute(questions(d), rules=rules)
        return first.value[0]

    independent = sx.compute(questions(entries)[0]).unwrap()[0]
    np.testing.assert_allclose(estimate(entries), independent)
    with pytest.raises(Unsupported, match="no derivative rule for SVDvals"):
        jax.grad(estimate)(entries)
    with pytest.raises(Unsupported, match="no tangent rule for SVDvals"):
        jax.jvp(estimate, (entries,), (jnp.ones_like(entries),))


def _contract_trace(a):
    left, right = a.factors
    total = kernels.sum(left.matrix * right.matrix.T)
    return sx.rules.guard(total, sx.rules.check(kernels.isfinite(total)))


@sx.rules.reduction(Trace)
def trace_by_contraction(a: Product):
    return _contract_trace(a)


@sx.rules.reduction(Trace)
def trace_by_multiplication(a: Product):
    left, right = a.factors
    return kernels.sum(kernels.diagonal(left.matrix @ right.matrix))


@sx.rules.reduction(Trace)
def trace_both_products(a: BlockDiagonal):
    return _contract_trace(a.blocks[0]) + _contract_trace(a.blocks[1])


def _block_and_trace(index, queries, identify):
    for whole in queries:
        if isinstance(whole, Trace) and isinstance(whole.operator, BlockDiagonal):
            block = whole.operator.blocks[index]
            for part in queries:
                if isinstance(part, Trace) and identify(part.operator) == identify(block):
                    yield whole.operator, (part, whole)


@sx.rules.fusion(partial(_block_and_trace, 0))
def left_trace_and_total(a, queries):
    left, right = map(_contract_trace, a.blocks)
    return left, left + right


@sx.rules.fusion(partial(_block_and_trace, 1))
def right_trace_and_total(a, queries):
    left, right = map(_contract_trace, a.blocks)
    return right, left + right


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("cheap_contraction", [False, True])
def test_overlapping_trace_fusions_are_selected_for_the_whole_plan(reverse, cheap_contraction):
    # Query A needs the trace of an 8×8 product, C that of a 12×12 product,
    # and B the sum of those traces. The AB and BC producers overlap on B.
    rng = np.random.default_rng(8)
    factors = [(rng.normal(size=(n, n)), rng.normal(size=(n, n))) for n in (8, 12)]
    left, right = (sx.dense(f) @ sx.dense(g) for f, g in factors)
    queries = (sx.trace(left), sx.trace(sx.block_diag(left, right)), sx.trace(right))
    independent = trace_by_contraction if cheap_contraction else trace_by_multiplication
    options = (left_trace_and_total, right_trace_and_total)
    if reverse:
        options = options[::-1]
    rules = sx.rules.Rules((independent, trace_both_products, *options))
    plan = sx.plan(queries, rules=rules)
    chosen = set(plan.rules_used)

    if cheap_contraction:
        # Either pair saves work. Sharing the larger contraction saves more.
        assert right_trace_and_total in chosen and left_trace_and_total not in chosen
        assert independent in chosen
    else:
        # Each producer is cheaper than materializing even one product. Taking
        # both requires using just one projection of one of them.
        assert all(rule in chosen for rule in options)
        assert independent not in chosen
        assert "trace_by_multiplication" not in plan.explain()
    assert not any(ins.op == "matmul" for ins in plan.program.body)
    answers = plan(queries)
    assert all(answer.ok for answer in answers)
    t, u = (np.trace(f @ g) for f, g in factors)
    np.testing.assert_allclose([r.value for r in answers], [t, t + u, u], rtol=1e-5)

    if not cheap_contraction:
        # The producer serving A also computes A+C. C's failed guard belongs to
        # the sum and to C, even when A is the only output read from that producer.
        f, g = factors[1]
        invalid = sx.dense(np.full_like(f, np.nan)) @ sx.dense(g)
        a, b, c = plan((sx.trace(left), sx.trace(sx.block_diag(left, invalid)), sx.trace(invalid)))
        assert a.ok and np.isclose(a.value, t, rtol=1e-5)
        assert b.status == c.status == sx.Status.UNRESOLVED
        assert np.isnan(b.value) and np.isnan(c.value)


def test_pathwise_sample_derivatives_keep_the_independent_root():
    from structax.queries import Sample

    def paired(queries, identify):
        if len(queries) == 2 and all(isinstance(q, Sample) for q in queries):
            if identify(queries[0].operator) == identify(queries[1].operator):
                yield queries[0].operator, queries

    @sx.rules.fusion(paired, when=sx.positive_definite)
    def sample_pair(a, queries):
        lower = kernels.cholesky(a.matrix)
        valid = sx.rules.verify(sx.positive_definite, a, kernels.all(kernels.isfinite(lower)))
        lower = sx.rules.guard(lower, valid)
        for query in queries:
            yield lower @ kernels.normal(query.key, shape=(a.shape[0],), dtype=a.dtype)

    keys = tuple(jax.random.split(jax.random.key(4)))
    base = jnp.array([[2.0, 0.3], [0.3, 2.5]])
    direction = jnp.array([[0.2, 0.4], [0.4, -0.1]])

    def queries(t):
        a = sx.dense(base + t * direction, sx.positive_definite)
        return tuple(sx.sample(a, key) for key in keys)

    rules = sx.rules.default_rules.extend(sample_pair)
    assert sample_pair not in sx.plan(queries(0.0), rules=rules).rules_used
    primal_only = rules.without("sample_tangent", "sample_pullback")
    assert sample_pair in sx.plan(queries(0.0), rules=primal_only).rules_used

    def loss(t):
        first, second = sx.compute(queries(t), rules=rules)
        return first.value.sum() + 2 * second.value.sum()

    left, right = (jax.random.normal(key, (2,), dtype=base.dtype) for key in keys)

    def reference(t):
        return (jnp.linalg.cholesky(base + t * direction) @ (left + 2 * right)).sum()

    expected = jax.grad(reference)(0.0)
    _, forward = jax.jit(lambda t: jax.jvp(loss, (t,), (jnp.ones_like(t),)))(0.0)
    reverse = jax.jit(jax.grad(loss))(0.0)
    np.testing.assert_allclose([forward, reverse], expected, rtol=1e-5)
