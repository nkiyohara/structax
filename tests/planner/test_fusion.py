"""A user rule can batch independent products with the same matrix."""

from dataclasses import dataclass, replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax import kernels
from structax.errors import Unsupported
from structax.operators import BlockDiagonal, Dense, Product
from structax.queries import Apply, SingularValues, Trace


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


@stx.rules.fusion(_dense_products, proof="Matrix.mul_apply")
def batched_dense_products(a, queries):
    """MappedDirectSum right-hand sides to compute several products in one matrix multiply."""
    rhs = kernels.concatenate(tuple(q.vector[:, None] for q in queries), axis=1)
    products = a.matvec(rhs)
    return tuple(products[:, i] for i in range(len(queries)))


def test_external_dense_batch_uses_one_multiply_and_preserves_derivatives():
    matrix = jnp.arange(32.0 * 48).reshape(32, 48)
    x, y = jnp.arange(48.0), jnp.ones(48)
    # This target values reading the same matrix once over packing two RHS columns.
    target = stx.api.HardwareProfile("bandwidth", flops_per_second=1e12, bytes_per_second=1.0)
    limits = stx.Limits(cost_model=target)
    rules = stx.api.default_rules.extend(batched_dense_products)

    def queries(matrix):
        a = stx.dense(matrix)
        return a @ x, a @ y

    questions = queries(matrix)
    joint = stx.plan(questions, rules=rules, limits=limits)
    serial = stx.plan(questions, limits=limits)

    def count(plan):
        return sum(ins.op == "matmul" for ins in plan._program.body)

    assert count(joint) == 1 and count(serial) == 2
    assert batched_dense_products in joint.rules_used
    assert "[shared by" in joint.explain()
    # The selected batch runs once and is charged once across the two roots.
    assert joint._program.work.flops == serial._program.work.flops
    assert int(joint._program.work.flops - joint.cost().checks.flops) == 2 * matrix.size
    rows = [int(work.flops) for work in joint.cost().queries.values()]
    assert sorted(rows) == [0, 2 * matrix.size]
    # Packing both columns requires more storage than the independent actions.
    memory_cap = int(serial._program.work.stored_entries)
    assert int(joint._program.work.stored_entries) > memory_cap
    capped = stx.plan(
        questions, rules=rules, limits=stx.Limits(cost_model=target, max_stored_entries=memory_cap)
    )
    assert count(capped) == 2 and int(capped._program.work.stored_entries) <= memory_cap
    for answer, vector in zip(joint.results(questions), (x, y), strict=True):
        assert answer.ok
        np.testing.assert_allclose(answer.value, matrix @ vector)

    def loss(matrix):
        first, second = stx.compute(queries(matrix), rules=rules, limits=limits)
        return first.sum() + 2 * second.sum()

    expected = np.broadcast_to(x + 2 * y, matrix.shape)
    np.testing.assert_allclose(jax.jit(jax.grad(loss))(matrix), expected)


def test_adding_an_independent_producer_preserves_the_available_joint_plan():
    from structax.generic.closure import apply_leaf

    a = stx.dense(np.arange(32.0 * 48).reshape(32, 48))
    qs = a @ np.ones(48), a @ np.arange(48.0)
    limits = stx.Limits(
        cost_model=stx.api.HardwareProfile("bandwidth", flops_per_second=1e12, bytes_per_second=1)
    )
    registered = stx.api.default_rules.extend(batched_dense_products)
    original = stx.plan(qs, rules=registered, limits=limits)
    extended = stx.plan(
        qs, rules=registered.extend(replace(apply_leaf, name="also_apply")), limits=limits
    )
    assert sum(ins.op == "matmul" for ins in extended._program.body) == 1
    assert extended._program.work == original._program.work
    assert batched_dense_products in extended.rules_used


def test_joint_answers_can_share_one_component_of_a_tuple():
    from structax.generic.closure import logabsdet_leaf, slogdet_leaf

    def paired(queries, identify):
        signed, magnitude = queries
        if identify(signed.operator) == identify(magnitude.operator):
            yield signed.operator, queries

    @stx.rules.fusion(paired)
    def signed_and_magnitude(a, queries):
        phase, magnitude = slogdet_leaf.body(a)
        return (phase, magnitude), magnitude

    a = stx.diag(np.array([-2.0, 3.0]))
    queries = stx.slogdet(a), stx.logabsdet(a)
    rules = stx.rules.Rules((slogdet_leaf, logabsdet_leaf, signed_and_magnitude))
    plan = stx.plan(queries, rules=rules)
    assert plan.rules_used == (signed_and_magnitude,)
    signed, magnitude = plan.results(queries)
    assert signed.ok and magnitude.ok
    np.testing.assert_allclose(signed.value, (-1.0, np.log(6)))
    np.testing.assert_allclose(magnitude.value, signed.value[1])


@pytest.mark.parametrize("count", [1, 3])
def test_fusion_requires_one_answer_per_query(count):
    @stx.rules.fusion(_dense_products)
    def wrong_count(a, queries):
        return (a.matvec(queries[0].vector),) * count

    a = stx.dense(np.eye(2))
    queries = a @ np.ones(2), a @ np.zeros(2)
    with pytest.raises(ValueError, match="wrong_count must return one answer for each of its 2"):
        stx.plan(queries, rules=stx.api.default_rules.extend(wrong_count))


def test_fusion_matcher_must_read_structure_only():
    def groups(queries, identify):
        kernels.sum(queries[0].vector)
        yield from _dense_products(queries, identify)

    invalid = stx.rules.fusion(groups)(batched_dense_products.body)
    matrix = stx.dense(np.eye(2))
    with pytest.raises(ValueError, match="groups must read structure only"):
        stx.plan(
            (matrix @ np.ones(2), matrix @ np.zeros(2)),
            rules=stx.api.default_rules.extend(invalid),
        )


def test_expensive_fusion_is_skipped_under_portable_and_launch_bound_costs():
    a = stx.dense(np.eye(3))
    questions = a @ np.ones(3), a @ np.zeros(3)
    # The independent matvecs avoid packing and unpacking the batch.
    rules = stx.api.default_rules.extend(batched_dense_products)
    assert batched_dense_products not in stx.plan(questions, rules=rules).rules_used

    target = stx.api.HardwareProfile(
        "launch-bound", flops_per_second=1e12, bytes_per_second=1e12, instruction_seconds=1.0
    )
    plan = stx.plan(questions, limits=stx.Limits(cost_model=target), rules=rules)
    assert batched_dense_products not in plan.rules_used


@pytest.mark.parametrize("determinant", [stx.slogdet, stx.logabsdet])
def test_slq_with_a_different_output_schema_keeps_its_own_reduction(determinant):
    matrix = stx.diag(jnp.array([2.0, 2.0]), stx.positive_definite)
    questions = (
        stx.solve(matrix, jnp.ones(2), method=stx.methods.CG(preconditioner=None)),
        determinant(
            matrix, method=stx.methods.SLQ(num_probes=3, num_steps=2), key=jax.random.key(3)
        ),
    )
    plan = stx.plan(questions)
    assert "shared_krylov" not in {rule.name for rule in plan.rules_used}
    x, det = plan.results(questions)
    assert x.ok and det.ok
    np.testing.assert_allclose(x.value, 0.5)
    np.testing.assert_allclose(
        det.value, (1.0, np.log(4)) if determinant is stx.slogdet else np.log(4)
    )


def test_dynamic_weight_in_distributed_inverse_keeps_independent_cg():
    a = stx.dense(np.eye(2), stx.positive_definite)
    inverse = stx.assume(stx.kron(np.array(2.0) * stx.inv(a), stx.inv(a)), stx.positive_definite)
    vectors = (np.ones(4), np.arange(4.0))
    method = stx.methods.CG(preconditioner=None)
    queries = tuple(stx.apply(inverse, b, method=method) for b in vectors)
    plan = stx.plan(queries)
    assert "shared_krylov" not in {rule.name for rule in plan.rules_used}
    for b, answer in zip(vectors, plan.results(queries), strict=True):
        assert answer.ok
        np.testing.assert_allclose(answer.value, 2 * b)


def test_budget_bounds_the_number_of_fusion_proposals():
    def proposals(queries, identify):
        while True:
            yield queries[0].operator, queries

    # This premise is unavailable, so each proposal is rejected without changing the graph.
    rule = stx.rules.fusion(proposals, when=stx.properties.unitary)(batched_dense_products.body)
    a = stx.dense(np.eye(3))
    queries = a @ np.ones(3), a @ np.zeros(3)
    with pytest.raises(stx.SearchBudgetExceeded, match="fusion group budget"):
        stx.plan(
            queries, rules=stx.api.default_rules.extend(rule), limits=stx.Limits(search_budget=20)
        )


def test_batched_quadratics_still_report_the_requested_iterative_method():
    a = stx.inv(stx.diag(np.arange(1.0, 5.0), stx.positive_definite))
    method = stx.methods.CG(preconditioner=None)
    queries = tuple(stx.quadratic_form(a, b, method=method) for b in (np.ones(4), np.arange(4.0)))
    plan = stx.plan(queries)
    assert "shared_krylov" in plan.explain(brief=True)
    assert plan.methods == (stx.methods.CG,) and not plan.exact


def test_renaming_the_quadratic_reduction_preserves_cg_sharing_and_derivatives():
    from structax.generic.closure import quadratic_form_from_apply

    renamed = replace(quadratic_form_from_apply, name="quadratic_from_solve")
    rules = stx.api.default_rules.without(quadratic_form_from_apply.name).extend(renamed)
    diagonal = jnp.array([2.0, 3.0, 5.0])
    inverse = stx.inv(stx.diag(diagonal, stx.positive_definite))
    method = stx.methods.CG(preconditioner=None)

    def questions(b):
        return tuple(stx.quadratic_form(inverse, rhs, method=method) for rhs in (b, 2 * b))

    b = jnp.array([1.0, -0.5, 2.0])
    plan = stx.plan(questions(b), rules=rules)
    assert renamed in plan.rules_used
    recurrences = [i.op for i in plan._program.body if "conjugate_gradient" in i.op]
    assert recurrences == ["batched_conjugate_gradient"]

    def objective(b):
        first, second = plan(questions(b))
        return first + second

    expected = 10 * b / diagonal
    np.testing.assert_allclose(jax.jit(jax.grad(objective))(b), expected, rtol=1e-5)
    _, tangent = jax.jvp(objective, (b,), (jnp.ones_like(b),))
    np.testing.assert_allclose(tangent, expected.sum(), rtol=1e-5)


def test_shared_solve_keeps_the_wrappers_column_guards_and_diagnostics():
    from structax.generic.closure import quadratic_form_from_apply
    from structax.queries import QuadraticForm, Query

    @dataclass(frozen=True, kw_only=True)
    class Energy(Query):
        vector: object

        def output_spec(self, properties):
            return stx.quadratic_form(self.operator, self.vector).output_spec(properties)

    @stx.rules.reduction(Energy, method=stx.methods.Method)
    def half_quadratic(a, vector, method, key):
        stx.rules.measure("error_indicator", kernels.sum(kernels.abs(vector), axis=0))
        return 0.5 * stx.rules.ask(
            stx.quadratic_form(a, vector, method=method, key=key), per_column=True
        )

    @stx.rules.reduction(QuadraticForm, method=stx.methods.Method)
    def checked_quadratic(a, vector, method, key):
        value = quadratic_form_from_apply.body(a, vector, method, key)
        stx.rules.measure("error_indicator", kernels.abs(vector[0]))
        return stx.rules.guard(value, stx.rules.require(vector[0] >= 0, per_column=True))

    rules = stx.api.default_rules.without(quadratic_form_from_apply.name).extend(
        checked_quadratic, half_quadratic
    )
    a = stx.diag(np.array([2.0, 3.0, 5.0]), stx.positive_definite)
    b = np.array([[0.0, 1.0, -1.0, 1.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])
    method = stx.methods.CG(max_iterations=1, preconditioner=None)
    questions = (
        stx.quadratic_form(stx.inv(a), b, method=method),
        Energy(operator=stx.inv(a), vector=np.array([0.0, 1.0, 0.0]), method=method),
    )
    plan = stx.plan(questions, rules=rules)
    assert {checked_quadratic, half_quadratic} <= set(plan.rules_used)
    assert [i.op for i in plan._program.body if "conjugate_gradient" in i.op] == [
        "batched_conjugate_gradient"
    ]
    quad, energy = plan.results(questions)
    np.testing.assert_array_equal(
        quad.status, [stx.Status.OK, stx.Status.OK, stx.Status.UNRESOLVED, stx.Status.NOT_CONVERGED]
    )
    np.testing.assert_allclose(quad.value, [0.0, 0.5, np.nan, np.nan])
    np.testing.assert_array_equal(quad.diagnostics.iterations, [0, 1, 1, 1])
    np.testing.assert_array_equal(quad.diagnostics.error_indicator, [0, 1, 1, 1])
    assert energy.ok and energy.diagnostics.iterations == 1
    assert energy.diagnostics.error_indicator == 1  # The inner rule measured zero.
    np.testing.assert_allclose(energy.value, 1 / 6)


def test_replacing_the_cg_implementation_keeps_its_own_guard():
    from structax.generic.named import conjugate_gradients

    def checked_solve(a, vector, method):
        value = conjugate_gradients.body(a, vector, method)
        return stx.rules.guard(value, stx.rules.require(vector[0] >= 0, per_column=True))

    custom_cg = replace(conjugate_gradients, body=checked_solve)
    rules = stx.api.default_rules.without(conjugate_gradients.name).extend(custom_cg)
    a = stx.diag(np.array([2.0, 3.0]), stx.positive_definite)
    method = stx.methods.CG(preconditioner=None)
    queries = tuple(
        stx.quadratic_form(stx.inv(a), b, method=method) for b in (np.ones(2), -np.ones(2))
    )
    plan = stx.plan(queries, rules=rules)
    assert custom_cg in plan.rules_used and "shared_krylov" not in plan.explain(brief=True)
    good, bad = plan.results(queries)
    assert good.ok and bad.status == stx.Status.UNRESOLVED
    np.testing.assert_allclose(good.value, 1 / 2 + 1 / 3)
    assert np.isnan(bad.value)


def test_one_trip_map_keeps_its_solve_in_its_own_scope():
    from structax.generic.closure import quadratic_form_from_apply
    from structax.queries import QuadraticForm

    @stx.rules.reduction(QuadraticForm, method=stx.methods.Method)
    def mapped_quadratic(a, vector, method, key):
        def quadratic(scale):
            return scale * quadratic_form_from_apply.body(a, vector, method, key)

        return kernels.map(quadratic, kernels.ones((1,), dtype=vector.dtype), count=1)[0]

    rules = stx.api.default_rules.without(quadratic_form_from_apply.name).extend(mapped_quadratic)
    a = stx.diag(np.array([2.0, 3.0]), stx.positive_definite)
    method = stx.methods.CG(preconditioner=None)
    queries = (
        stx.quadratic_form(stx.inv(a), np.ones(2), method=method),
        stx.solve(a, np.eye(2)[0], method=method),
    )
    plan = stx.plan(queries, rules=rules)
    assert "shared_krylov" not in {rule.name for rule in plan.rules_used}
    quad, solved = plan.results(queries)
    assert quad.ok and solved.ok
    np.testing.assert_allclose(quad.value, 1 / 2 + 1 / 3)
    np.testing.assert_allclose(solved.value, [0.5, 0.0])


def test_joint_randomized_svd_preserves_the_estimator_derivative_policy():
    def duplicates(queries, identify):
        first, second = queries
        if isinstance(first, SingularValues) and identify(first) == identify(second):
            yield first.operator, queries

    @stx.rules.fusion(duplicates)
    def shared_estimate(a, queries):
        value = stx.rules.ask(queries[0])
        return value, value

    def questions(entries):
        key = jax.random.key(0)
        method = stx.methods.RandomizedSVD(oversampling=0, power_iterations=0)
        query = stx.svdvals(stx.diag(entries), k=1, method=method, key=key)
        return query, query

    rules = stx.api.default_rules.extend(shared_estimate)
    entries = jnp.array([3.0, 2.0, 1.0])
    plan = stx.plan(questions(entries), rules=rules)
    assert shared_estimate in plan.rules_used and plan.methods == (stx.methods.RandomizedSVD,)

    def estimate(d):
        first, _ = stx.compute(questions(d), rules=rules)
        return first[0]

    independent = stx.compute(questions(entries)[0], errors="raise")[0]
    np.testing.assert_allclose(estimate(entries), independent)
    with pytest.raises(Unsupported, match="no derivative rule for SingularValues"):
        jax.grad(estimate)(entries)
    with pytest.raises(Unsupported, match="no tangent rule for SingularValues"):
        jax.jvp(estimate, (entries,), (jnp.ones_like(entries),))


def _contract_trace(a):
    left, right = a.factors
    total = kernels.sum(left.matrix * right.matrix.T)
    return stx.rules.guard(total, stx.rules.require(kernels.isfinite(total)))


@stx.rules.reduction(Trace)
def trace_by_contraction(a: Product):
    return _contract_trace(a)


@stx.rules.reduction(Trace)
def trace_by_multiplication(a: Product):
    left, right = a.factors
    return kernels.sum(kernels.diagonal(left.matrix @ right.matrix))


@stx.rules.reduction(Trace)
def trace_both_products(a: BlockDiagonal):
    return _contract_trace(a.blocks[0]) + _contract_trace(a.blocks[1])


def _block_and_trace(index, queries, identify):
    for whole in queries:
        if isinstance(whole, Trace) and isinstance(whole.operator, BlockDiagonal):
            block = whole.operator.blocks[index]
            for part in queries:
                if isinstance(part, Trace) and identify(part.operator) == identify(block):
                    yield whole.operator, (part, whole)


@stx.rules.fusion(partial(_block_and_trace, 0))
def left_trace_and_total(a, queries):
    left, right = map(_contract_trace, a.blocks)
    return left, left + right


@stx.rules.fusion(partial(_block_and_trace, 1))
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
    left, right = (stx.dense(f) @ stx.dense(g) for f, g in factors)
    queries = (stx.trace(left), stx.trace(stx.block_diag(left, right)), stx.trace(right))
    independent = trace_by_contraction if cheap_contraction else trace_by_multiplication
    options = (left_trace_and_total, right_trace_and_total)
    if reverse:
        options = options[::-1]
    rules = stx.rules.Rules((independent, trace_both_products, *options))
    plan = stx.plan(queries, rules=rules)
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
    assert not any(ins.op == "matmul" for ins in plan._program.body)
    answers = plan.results(queries)
    assert all(answer.ok for answer in answers)
    t, u = (np.trace(f @ g) for f, g in factors)
    np.testing.assert_allclose([r.value for r in answers], [t, t + u, u], rtol=1e-5)

    if not cheap_contraction:
        # The producer serving A also computes A+C. C's failed guard belongs to
        # the sum and to C, even when A is the only output read from that producer.
        f, g = factors[1]
        invalid = stx.dense(np.full_like(f, np.nan)) @ stx.dense(g)
        a, b, c = plan.results(
            (stx.trace(left), stx.trace(stx.block_diag(left, invalid)), stx.trace(invalid)),
        )
        assert a.ok and np.isclose(a.value, t, rtol=1e-5)
        assert b.status == c.status == stx.Status.UNRESOLVED
        assert np.isnan(b.value) and np.isnan(c.value)


def test_pathwise_sample_derivatives_keep_the_independent_root():
    from structax.queries import Sample

    def paired(queries, identify):
        if len(queries) == 2 and all(isinstance(q, Sample) for q in queries):
            if identify(queries[0].operator) == identify(queries[1].operator):
                yield queries[0].operator, queries

    @stx.rules.fusion(paired, when=stx.positive_definite)
    def sample_pair(a, queries):
        lower = kernels.cholesky(a.matrix)
        valid = stx.rules.verify_promise(
            stx.positive_definite, a, kernels.all(kernels.isfinite(lower))
        )
        lower = stx.rules.guard(lower, valid)
        for query in queries:
            yield lower @ kernels.normal(query.key, shape=(a.shape[0],), dtype=a.dtype)

    keys = tuple(jax.random.split(jax.random.key(4)))
    base = jnp.array([[2.0, 0.3], [0.3, 2.5]])
    direction = jnp.array([[0.2, 0.4], [0.4, -0.1]])

    def queries(t):
        a = stx.dense(base + t * direction, stx.positive_definite)
        return tuple(stx.sample(a, key) for key in keys)

    rules = stx.api.default_rules.extend(sample_pair)
    assert sample_pair not in stx.plan(queries(0.0), rules=rules).rules_used
    primal_only = rules.without("sample_tangent", "sample_pullback")
    assert sample_pair in stx.plan(queries(0.0), rules=primal_only).rules_used

    def loss(t):
        first, second = stx.compute(queries(t), rules=rules)
        return first.sum() + 2 * second.sum()

    left, right = (jax.random.normal(key, (2,), dtype=base.dtype) for key in keys)

    def reference(t):
        return (jnp.linalg.cholesky(base + t * direction) @ (left + 2 * right)).sum()

    expected = jax.grad(reference)(0.0)
    _, forward = jax.jit(lambda t: jax.jvp(loss, (t,), (jnp.ones_like(t),)))(0.0)
    reverse = jax.jit(jax.grad(loss))(0.0)
    np.testing.assert_allclose([forward, reverse], expected, rtol=1e-5)


@pytest.fixture
def fusion_search():
    from structax.ir import Value
    from structax.planner.search import SearchPolicy, _Search
    from structax.planner.share import discover

    slot = Value((2, 2), np.dtype("float64"))
    limits = stx.Limits()
    engine = _Search(
        stx.api.default_rules,
        limits,
        (slot,),
        "numpy",
        set(),
        slot.dtype,
        policy=SearchPolicy(verify_residuals=True, defer_rewrites=True),
        shared=discover(()),
        dense_entry_limit=4,
    )
    source = stx.dense(slot)
    engine.state.egraph.add(source)
    engine.state.refusals["finished"] = ()
    return engine, source, slot


def test_failed_group_cannot_change_existing_goals_or_rewrite_budget(monkeypatch, fusion_search):
    engine, source, slot = fusion_search
    limits = engine.limits
    engine.state.active["existing"] = []
    engine.state.saved_forms["retained"] = {}
    before = tuple(engine.state.egraph._terms)

    def reject(trial, calls, rule, shared):
        trial.state.charge_rewrite(rule)
        trial.state.active["existing"].append("temporary")
        trial.state.refusals["finished"] = ("replaced",)
        trial.state.saved_forms["retained"]["temporary"] = slot
        trial.state.varied.add(slot)
        trial.state.saved_inputs.add(slot)
        trial.state.readout_limits["temporary"] = 7
        trial.state.egraph.add(stx.inv(source))
        raise Unsupported("rejected after expansion")

    monkeypatch.setattr(type(engine), "_fusion_group", reject)
    assert engine._fusion_trial((), batched_dense_products, None) is None
    assert engine.state.active == {"existing": []}
    assert engine.state.refusals == {"finished": ()}
    assert engine.state.saved_forms == {"retained": {}}
    assert not engine.state.varied
    assert engine.state.rewrite_budget == limits.search_budget
    assert not engine.state.saved_inputs and not engine.state.readout_limits
    assert tuple(engine.state.egraph._terms) == before


def test_accepted_group_publishes_only_finished_state(monkeypatch, fusion_search):
    engine, source, slot = fusion_search
    limits = engine.limits
    lookup = engine.builder().properties
    original = engine.state.egraph
    sentinel = object()

    def accept(trial, calls, rule, shared):
        trial.state.charge_rewrite(rule)
        trial.state.egraph.add(stx.inv(source))
        trial.state.saved_inputs.add(slot)
        return sentinel

    monkeypatch.setattr(type(engine), "_fusion_group", accept)
    assert engine._fusion_trial((), batched_dense_products, None) is sentinel
    assert engine.state.refusals["finished"] == ()
    assert engine.state.rewrite_budget == limits.search_budget - 1
    assert engine.state.saved_inputs == {slot}
    assert engine.state.egraph is not original
    assert len(original._terms) == 1
    assert len(engine.state.egraph._terms) == 2
    # A builder created before the commit must consult the accepted graph.
    lookup(stx.identity(2))
    assert len(engine.state.egraph._terms) == 3
    assert len(original._terms) == 1

    def exhaust(trial, calls, rule, shared):
        trial.state.complete = False
        trial.state.rewrite_budget = 0
        return sentinel

    monkeypatch.setattr(type(engine), "_fusion_group", exhaust)
    with pytest.raises(stx.SearchBudgetExceeded):
        engine._fusion_trial((), batched_dense_products, None)
    assert engine.state.rewrite_budget == limits.search_budget - 1
    assert engine.state.complete


def test_group_probes_and_failed_requirements_leave_no_new_terms(fusion_search):
    from structax.rules.core import properties_of

    engine, source, _ = fusion_search
    original = engine.state.egraph
    before = tuple(original._terms)

    def groups(queries, identify):
        properties_of(stx.inv(source))
        return ()

    probe = replace(batched_dense_products, groups=groups)
    assert not tuple(engine._fusion_options(probe, (), None))
    assert tuple(original._terms) == before
    required = ((stx.inv(source), stx.positive_definite),)
    assert engine._fusion_trial((), probe, None, requirements=required) is None
    assert engine.state.egraph is original
    assert tuple(original._terms) == before


def test_verification_can_reject_a_cheaper_fusion_without_losing_independent_calls():
    from structax.backends import by_name
    from structax.ir import run
    from structax.planner.differentiate import objective
    from structax.planner.structure import separate_inputs
    from structax.planner.verification import select_verified

    def require_vector_products(assembled, allowance):
        products = [i for i in assembled.program.body if i.op == "matmul"]
        if any(len(i.inputs[1].shape) != 1 for i in products):
            raise Unsupported("only matrix-vector products have a witness")
        assert len(products) == 2
        return assembled.program

    with stx.use_backend("numpy"):
        matrix = np.arange(32.0 * 48).reshape(32, 48)
        x, y = np.arange(48.0), np.ones(48)
        a = stx.dense(matrix)
        layout, arrays = separate_inputs((a @ x, a @ y))
        hardware = stx.api.HardwareProfile("bandwidth", flops_per_second=1e12, bytes_per_second=1.0)
        program, report = select_verified(
            layout,
            stx.api.default_rules.extend(batched_dense_products),
            stx.Limits(cost_model=hardware),
            objective(layout, arrays, arguments=()),
            require_vector_products,
            timeout=30,
            max_attempts=8,
        )
        rejected, accepted = report.attempts
        assert rejected.outcome == "unsupported" and accepted.outcome == "accepted"
        assert batched_dense_products.name in rejected.rules
        assert batched_dense_products.name not in accepted.rules
        assert rejected.estimated_seconds < accepted.estimated_seconds
        for answer, rhs in zip(run(program, arrays, by_name("numpy")), (x, y), strict=True):
            np.testing.assert_array_equal(answer.value, matrix @ rhs)


def _assert_graph_fields(graph):
    # Every per-graph write must belong to one of the two copy policies.
    assert not hasattr(graph, "__dict__")
    slots = {name for cls in type(graph).__mro__ for name in vars(cls).get("__slots__", ())}
    assert slots == {"rules", "backend", "_lookup", "_trial"}
    assert all(hasattr(graph, name) for name in slots)


def test_graph_field_guard_rejects_unowned_state(fusion_search):
    from structax.egraph import OperatorEGraph

    engine, _, _ = fusion_search
    graph = engine.state.egraph
    _assert_graph_fields(graph)

    class ExtraState(OperatorEGraph):
        __slots__ = ("_stray",)

    extra = ExtraState(graph.rules)
    extra._stray = []
    with pytest.raises(AssertionError, match="_stray"):
        _assert_graph_fields(extra)


@pytest.mark.parametrize("accept", [False, True])
def test_fusion_publishes_all_graph_state_once_or_none(monkeypatch, fusion_search, accept):
    engine, source, _ = fusion_search
    parent = engine.state
    graph = parent.egraph
    _assert_graph_fields(graph)
    graph.saturate(engine.rules, engine.limits)
    _assert_graph_fields(graph)
    _assert_graph_fields(graph.lookup_index())
    snapshot = graph.fork()
    _assert_graph_fields(snapshot)
    parent.candidates["existing"] = ()
    commits = []
    proposals = []
    assign = type(engine).__setattr__

    def record(search, name, value):
        if search is engine and name == "state":
            commits.append(value)
        assign(search, name, value)

    def propose(trial, calls, rule, shared):
        state = trial.state
        proposals.append(state)
        state.charge_rewrite(rule)
        state.candidates["new"] = (rule,)
        state.refusals["finished"] = ("declined",)
        state.egraph.add(stx.inv(source))
        state.egraph._trial.incidence.charge(1)
        state.egraph._trial.incidence.layouts["new"] = ()
        _assert_graph_fields(state.egraph)
        return rule if accept else None

    monkeypatch.setattr(type(engine), "__setattr__", record)
    monkeypatch.setattr(type(engine), "_fusion_group", propose)
    result = engine._fusion_trial((), batched_dense_products, None)
    (proposal,) = proposals
    assert result is (batched_dense_products if accept else None)
    assert len(commits) == int(accept)
    assert all(commit is proposal for commit in commits)
    assert ("new" in engine.state.candidates) is accept
    assert engine.state.refusals["finished"] == (("declined",) if accept else ())
    assert engine.state is (proposal if accept else parent)
    _assert_graph_fields(engine.state.egraph)
    assert parent.rewrite_budget == engine.limits.search_budget
    assert parent.candidates == {"existing": ()}
    assert parent.refusals == {"finished": ()}
    assert graph._lookup == snapshot._lookup
    assert graph._trial == snapshot._trial
    assert proposal.rewrite_budget == parent.rewrite_budget - 1
    assert proposal.egraph._trial.incidence.remaining == graph._trial.incidence.remaining - 1
