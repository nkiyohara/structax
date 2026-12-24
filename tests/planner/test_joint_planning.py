"""Public objective binding, independent reverse work and actual gradient semantics."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx


def _system():
    d = np.array([2.0, 4.0, 8.0])
    b = np.array([6.0, 8.0, 4.0])
    return d, b, stx.solve(stx.diag(d), b)


def _product_inputs():
    rng = np.random.default_rng(12)
    return tuple(rng.normal(size=s) for s in [(4, 8), (8, 4), (4,), (4,)])


def _products(a, b, xs, tensor):
    op = stx.einsum("ij,jk->i|k", a, b) if tensor else stx.dense(a) @ stx.dense(b)
    return tuple(op @ x for x in xs)


def test_forward_default_does_not_trace_sources_or_price_derivatives(monkeypatch):
    from structax.planner import differentiate

    def forbidden(*args, **kwargs):
        pytest.fail("inference started a joint search")

    with stx.use_backend("numpy"):
        d, b, query = _system()
        stx.api.clear_plan_caches()
        monkeypatch.setattr(differentiate, "Reverse", forbidden)
        monkeypatch.setattr(differentiate, "_argument_paths", forbidden)
        p = stx.plan(query)
        assert p is stx.plan(query, optimize="forward")
        assert p.objective.optimize == p.cost().optimize == "forward"
        assert p.joint_cost is p.cost().joint is None

        @stx.compute
        def solve(d, b):
            return stx.solve(stx.diag(d), b)

        named = solve.plan(d, b)
        assert named is solve.plan(d, b)
        assert named._assembled is p._assembled
        assert named.explain() == solve.explain(d, b)
        np.testing.assert_array_equal(solve(d, b), b / d)


def test_bound_operands_select_by_identity_and_share_only_the_priced_assembly():
    with stx.use_backend("numpy"):
        d, b, _ = _system()
        matrix = stx.diag(d)
        query = stx.solve(matrix, b)

        def choose(*args):
            return stx.plan(query, optimize="joint", wrt=args)

        all_inputs = stx.plan(query, optimize="joint")
        assert all_inputs.objective.selected == (0, 1)
        assert all_inputs._assembled is choose(matrix, b)._assembled
        assert all_inputs.objective.wrt is None and choose(matrix, b).objective.wrt == {0, 1}
        assert choose(matrix) is choose(d, d)
        assert choose(d).objective.selected == (0,)
        assert choose(b).objective.selected == (1,)
        assert choose(d)._assembled is not choose(b)._assembled
        assert choose().objective.selected == () and choose().joint_cost.reverse is None
        assert choose()._assembled is not stx.plan(query)._assembled
        for selector in (b.copy(), "b", False, np.ones(2, dtype=int), stx.diag(d.copy())):
            with pytest.raises(ValueError, match="wrt"):
                choose(selector)
        with pytest.raises(ValueError, match="wrt"):
            stx.plan(query, optimize="joint", wrt=b)
        with pytest.raises(ValueError, match="wrt requires joint"):
            stx.compute(query, wrt=(b,))
        with pytest.raises(ValueError, match="optimize"):
            stx.results(query, optimize="auto")
        with pytest.raises(ValueError, match="tune"):
            stx.plan(query, optimize="joint", tune=stx.api.Tuning())


def test_request_reports_are_separate_from_derivative_reports():
    with stx.use_backend("numpy"):
        d, b, q = _system()
        opts = dict(optimize="joint", wrt=(b,))
        plan = stx.plan(q, **opts)
        np.testing.assert_array_equal(stx.results(q, **opts).value, b / d)
        np.testing.assert_array_equal(stx.compute(q, **opts), b / d)
        assert stx.explain(q, **opts) == plan.explain()
        cost = stx.cost(q, **opts)
        assert cost.optimize == "joint" and cost.joint == plan.joint_cost
        assert cost.joint.selected == (1,)
        assert "Joint objective for slots [1]" in str(cost)
        assert "Joint objective for slots [1]" in cost._repr_html_()
        full = stx.cost(q, **opts, derivative="reverse")
        assert full.joint == cost.joint
        assert int(full.queries["reverse derivative (estimate)"].flops) > int(
            cost.joint.reverse.flops
        )
        assert "Forward mode" in stx.explain(q, **opts, derivative="forward")
        assert "optimize=joint" in plan.diagram().to_mermaid()
        assert "slots=[1]" in plan.diagram(format="dot", derivative="reverse").source


@pytest.mark.parametrize("wrt", [("missing",), (1,), ("b", None), "b"])
def test_invalid_builder_selectors_fail_at_decoration(wrt):
    with pytest.raises(ValueError, match="wrt"):
        stx.compute(lambda theta, b: stx.solve(stx.diag(theta), b), optimize="joint", wrt=wrt)


def test_discrete_parameter_and_untracked_numpy_derivation():
    with stx.use_backend("numpy"):
        t, b, _ = _system()

        def build(theta, b, *, shift=1):
            return stx.solve(stx.diag(np.exp(theta) + shift), b)

        f = stx.compute(build, optimize="joint", argnums=1)
        target = f.plan(t, b=b).objective
        assert target.widened and target.selected == (0, 1)
        assert "opaque (widened)" in f.explain(t, b=b)
        empty = stx.compute(build, optimize="joint", argnums=()).plan(t, b)
        assert empty.objective.selected == () and not empty.objective.widened
        invalid = stx.compute(build, optimize="joint", argnums=2)
        with pytest.raises(ValueError, match="shift.*differentiable"):
            invalid(t, b)


@pytest.mark.parametrize("tensor", [False, True])
def test_combined_budget_and_joint_choice(tensor):
    with stx.use_backend("numpy"):
        a, b, x, y = _product_inputs()
        q = _products(a, b, (x, y), tensor)
        opts = dict(optimize="joint", wrt=(x, y))
        direct = stx.plan(q)
        assert int(direct._program.work.flops) == 163
        assert all(r.name != "form_dense_product" for r in direct.rules_used)
        selected = stx.plan(q, **opts, limits=stx.Limits(max_flops=299))
        assert any(r.name == "form_dense_product" for r in selected.rules_used)
        price = selected.joint_cost
        assert (int(price.forward.flops), int(price.reverse.flops)) == (195, 104)
        expected = (a @ b @ np.stack([x, y]).T).T
        np.testing.assert_allclose(np.stack(selected(q)), expected)
        with pytest.raises(stx.PlanningError, match="limit 298"):
            stx.plan(q, **opts, limits=stx.Limits(max_flops=298))
        with pytest.raises(stx.PlanningError, match="stored_entries"):
            stx.plan(
                q,
                **opts,
                limits=stx.Limits(
                    max_stored_entries=int(price.total.stored_entries) - 1, max_flops=299
                ),
            )
        capped = stx.plan(q, **opts, limits=stx.Limits(max_dense_entries=15))
        assert int(capped.joint_cost.total.flops) == 363
        assert all(r.name != "form_dense_product" for r in capped.rules_used)
        np.testing.assert_allclose(np.stack(capped(q)), expected)


def test_joint_hardware_pricing_includes_boolean_traffic_and_vjp():
    from structax.ir.trace import target_time

    with stx.use_backend("numpy"):
        a, b, x, y = _product_inputs()
        q = _products(a, b, (x, y), False)
        target = stx.api.HardwareProfile("cpu", flops_per_second=1e9, bytes_per_second=1e9)
        p = stx.plan(q, optimize="joint", wrt=(x, y), limits=stx.Limits(cost_model=target))
        price = p.joint_cost
        assert price.seconds > target_time(target, p._program.body, p._program.work)
        assert "estimated" in p.explain()
        np.testing.assert_allclose(np.stack(p(q)), (a @ b @ np.stack((x, y)).T).T)


def test_traced_builder_tracks_aliases_and_many_to_one_edges(autodiff_backend):
    case = autodiff_backend
    xp = jnp if case.name == "jax" else pytest.importorskip("torch")
    theta, x, b = map(case.array, (np.arange(3.0), np.ones(3), np.arange(3.0) + 2))

    def build(config, x, *, b):
        return stx.solve(stx.diag(xp.exp(config["theta"][0] + x)), b)

    config = {"theta": [theta, theta], "steps": 3}
    views = [stx.compute(build, optimize="joint", argnums=i) for i in range(3)]
    first, second, third = [fn.plan(config, x, b=b) for fn in views]
    assert first.objective.origins[0].arguments == {0, 1}
    assert first.objective.selected == second.objective.selected == (0,)
    assert third.objective.selected == (1,)
    assert first._assembled is second._assembled
    assert (
        "argnums=(0,), parameters=['config']" in first.explain()
        and "argnums=(1,), parameters=['x']" in second.explain()
    )
    assert "config['theta'][0]" in first.explain() and "config['theta'][1]" in first.explain()
    assert not first.objective.widened
    tied = views[-1].plan(config, b, b=b)
    assert tied.objective.selected == (0, 1)
    assert tied.objective.origins[0].arguments == {0, 1, 2}
    assert views[-1].plan(config, x, b=b).objective.selected == (1,)


def test_known_constant_is_distinct_from_opaque_storage():
    @stx.compute(optimize="joint", argnums=0)
    def build(b):
        return stx.solve(stx.diag(jnp.ones(b.shape)), b)

    target = build.plan(jnp.arange(3.0)).objective
    assert not target.widened and target.selected == (1,)
    assert "slot 0 ← constant" in target.explain()


@pytest.mark.parametrize("compiled", [False, True])
def test_scaled_solve_prices_theta_and_differentiates_both_inputs(autodiff_backend, compiled):
    case = autodiff_backend
    xp = jnp if case.name == "jax" else pytest.importorskip("torch")
    t, rhs = np.linspace(-1.0, 1.0, 4), np.arange(1.0, 5.0)
    theta, b = case.array(t), case.array(rhs)

    @stx.compute(optimize="joint", argnums=0)
    def solve(theta, b):
        return stx.solve(stx.diag(xp.exp(theta)), b)

    plan = solve.plan(theta, b)
    assert "slot 0 ← theta" in solve.explain(theta, b)
    assert solve.cost(theta, b).joint.selected == plan.objective.selected == (0,)
    assert "argnums=(0,)" in solve.diagram(theta, b).to_mermaid()
    assert not plan.objective.widened
    np.testing.assert_allclose(to_host_array(solve.results(theta, b).value), rhs * np.exp(-t))
    if case.name == "jax":
        build = jax.jit(solve) if compiled else solve
        dt, db = jax.grad(lambda t, b: build(t, b).sum(), (0, 1))(theta, b)
    else:
        build = xp.compile(solve, fullgraph=True, backend="aot_eager") if compiled else solve
        theta.requires_grad_()
        b.requires_grad_()
        dt, db = xp.autograd.grad(build(theta, b).sum(), (theta, b))
    np.testing.assert_allclose(to_host_array(dt), -rhs * np.exp(-t), rtol=1e-12)
    np.testing.assert_allclose(to_host_array(db), np.exp(-t), rtol=1e-12)


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
def test_public_joint_product_keeps_unselected_matrix_gradients(autodiff_backend, tensor, compiled):
    case = autodiff_backend
    a, b, x, y = _product_inputs()
    arrays = tuple(map(case.array, (a, b, x, y)))

    @stx.compute(
        optimize="joint",
        argnums=(2, 3),
        limits=stx.Limits(max_dense_entries=16, max_column_loops=0),
    )
    def pair(a, b, x, y):
        return _products(a, b, (x, y), tensor)

    p = pair.plan(*arrays)
    assert p.objective.selected == (2, 3)
    assert int(p.joint_cost.total.flops) == 299
    assert any(rule.name == "form_dense_product" for rule in p.rules_used)

    def loss(*inputs):
        left, right = pair(*inputs)
        return (left + 2 * right).sum()

    if case.name == "jax":
        grad = jax.grad(loss, argnums=(0, 1, 2, 3))
        actual = (jax.jit(grad) if compiled else grad)(*arrays)
    else:
        import torch

        for value in arrays:
            value.requires_grad_()
        call = torch.compile(loss, backend="aot_eager", fullgraph=True) if compiled else loss
        actual = torch.autograd.grad(call(*arrays), arrays)
    ones = np.ones(a.shape[0])
    w = x + 2 * y
    dx = b.T @ a.T @ ones
    expected = (np.outer(ones, b @ w), np.outer(a.T @ ones, w), dx, 2 * dx)
    for derivative, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(to_host_array(derivative), reference, rtol=1e-12, atol=1e-12)


def test_jax_nesting_and_tied_inputs_keep_independent_tangent_slots():
    @stx.compute(optimize="joint", argnums=0)
    def f(d, b):
        return stx.solve(stx.diag(d), b)

    d = jnp.arange(1.0, 5.0)
    x = jnp.stack((d, d + 1))
    grad = jax.grad(lambda a, b: f(a, b).sum(), (0, 1))
    for fn in (jax.jit(jax.vmap(grad)), jax.vmap(jax.jit(grad))):
        left, right = fn(x, x)
        np.testing.assert_allclose(left, -1 / x)
        np.testing.assert_allclose(right, 1 / x)
    np.testing.assert_allclose(jax.grad(lambda a: f(a, a).sum())(d), 0.0, atol=1e-14)
    _, tangent = jax.jvp(f, (d, d), (jnp.zeros_like(d), jnp.ones_like(d)))
    np.testing.assert_allclose(tangent, 1 / d)


def test_joint_keeps_contraction_orders_until_pricing_and_reports_exhaustion():
    from structax.planner.contraction import contraction_paths

    with stx.use_backend("numpy"):
        rng = np.random.default_rng(45)
        a, b, c, x = (rng.normal(size=s) for s in [(4, 8), (8, 4), (4, 2), (2,)])
        op = stx.einsum("ij,jk,kl->i|l", a, b, c)
        local = contraction_paths(op)
        preserved = contraction_paths(op, preserve_alternatives=True)
        assert {int(t.flops) for t in local} == {128}
        assert {int(t.flops) for t in preserved} == {128, 160}
        with pytest.raises(stx.SearchBudgetExceeded, match="preserving contraction paths"):
            contraction_paths(op, limits=stx.Limits(search_budget=1), preserve_alternatives=True)

        q = op @ x
        forward = stx.plan(q)
        selected = stx.plan(q, optimize="joint", wrt=(x,))

        def count(plan):
            return len(plan._graph.candidates[plan._graph.roots[0][0]])

        assert count(selected) > count(forward) > 0
        np.testing.assert_allclose(selected(q), a @ b @ c @ x)


def test_joint_refuses_when_no_reverse_is_available_for_requested_slots():
    with stx.use_backend("numpy"):
        d, b, q = _system()
        rules = stx.api.default_rules.without(
            *(r.name for r in stx.api.default_rules.of_kind("pullback"))
        )
        with pytest.raises(stx.PlanningError, match="No feasible joint plan"):
            stx.plan(q, rules=rules, optimize="joint", wrt=(b,))
        empty = stx.plan(q, rules=rules, optimize="joint", wrt=())
        np.testing.assert_array_equal(empty(q), b / d)


def test_host_conversion_widens_even_when_the_other_operand_is_known(autodiff_backend):
    theta = autodiff_backend.array(np.arange(1.0, 4.0))
    b = autodiff_backend.array(np.ones(3))

    @stx.compute(optimize="joint", argnums=0)
    def solve(theta, b):
        return stx.solve(stx.diag(b + float(theta[0])), b)

    target = solve.plan(theta, b).objective
    assert target.widened and target.selected == (0, 1)
    assert "opaque (widened)" in target.explain()
    assert target.origins[1].arguments == {1}
    np.testing.assert_array_equal(to_host_array(solve(theta, b)), np.full(3, 0.5))


def test_compiled_builder_helper_keeps_independent_dependencies():
    @jax.jit
    def inputs(t, b):
        return jnp.exp(t), 2 * b

    @stx.compute(optimize="joint", argnums=0)
    def solve(t, b):
        d, rhs = inputs(t, b)
        return stx.solve(stx.diag(d), rhs)

    t, b = jnp.arange(3.0), jnp.ones(3)
    target = solve.plan(t, b).objective
    assert target.selected == (0,)
    assert target.origins[1].arguments == {1}
    assert jnp.allclose(jax.jit(solve)(t, b), 2 * jnp.exp(-t))


def test_batch_charges_every_lane_for_both_passes():
    def solve(d, b):
        return stx.solve(stx.diag(d), b)

    @stx.compute(optimize="joint", argnums=1)
    def mapped(t, b):
        return stx.batch(solve, jnp.exp(t), b)

    t = jnp.arange(6.0).reshape(2, 3)
    b = jnp.ones((2, 3))
    single = stx.plan(solve(jnp.exp(t[0]), b[0]), optimize="joint")
    plan = mapped.plan(t, b)
    assert plan.objective.selected == (1,)
    cost = mapped.cost(t, b).joint
    assert cost.reverse.flops == 2 * plan.joint_cost.reverse.flops
    assert cost.forward.flops == 2 * single.joint_cost.forward.flops
    assert jnp.allclose(mapped(t, b), jnp.exp(-t))
    q = stx.batch(solve, jnp.exp(t), b)
    with pytest.raises(stx.PlanningError, match="max_flops"):
        stx.plan(
            q, optimize="joint", wrt=(b,), limits=stx.Limits(max_flops=int(cost.total.flops) - 1)
        )


def test_rng_keys_cannot_be_selected_or_silently_forwarded():
    @stx.compute(optimize="joint", argnums=1)
    def sample(d, key):
        return stx.diag(d) @ jax.random.normal(key, d.shape)

    d = jnp.ones(3)
    key = jax.random.key(7)
    with pytest.raises(ValueError, match="key.*no differentiable"):
        sample.plan(d, key)
    q = stx.diag(d) @ jnp.arange(3.0)
    with pytest.raises(ValueError, match="wrt.*differentiable"):
        stx.plan(q, optimize="joint", wrt=(key,))


@pytest.mark.parametrize("bad", [-1, 2, 1.0, True, (1, True), (0, "b"), "theta", [0]])
def test_argnums_invalid_positions_fail_before_calling_the_builder(bad):
    def build(theta, b):
        pytest.fail("invalid selection reached the builder")

    with pytest.raises(ValueError, match="argnums"):
        stx.compute(build, optimize="joint", argnums=bad)


def test_argnums_bind_signature_positions_before_arrays_and_canonicalize_order():
    @stx.compute(optimize="joint", argnums=(2, 0, 2))
    def scale(x, y, *, z):
        return stx.diag(x * y) @ z

    x, y, z = jnp.ones(3), jnp.arange(3.0), jnp.full(3, 2.0)
    plan = scale.plan(z=z, y=y, x=x)
    assert scale.plan(x, y, z=z) is plan
    assert scale.argnums == plan.objective.argnums == (0, 2)
    assert plan.objective.selected == (0, 1)
    assert plan.objective.origins[0].arguments == {0, 1}
    assert "parameters=['x', 'z']" in plan.explain()
    assert jnp.allclose(scale(y=y, x=x, z=z), 2 * y)
    with pytest.raises(ValueError, match="argnums requires joint"):
        stx.compute(scale.build_queries, argnums=0)
    with pytest.raises(ValueError, match="argnums.*builder"):
        stx.compute(stx.diag(x) @ y, optimize="joint", argnums=0)
    with pytest.raises(ValueError, match="wrt.*argnums"):
        stx.compute(scale.build_queries, optimize="joint", argnums=0, wrt=(x,))


def _stops(case):
    """Every spelling that a builder can use to hold an array constant."""
    if case.name == "jax":
        return {
            "structax": stx.stop_gradient,
            "native": jax.lax.stop_gradient,
            "jit": jax.jit(jax.lax.stop_gradient),
            "nested-jit": jax.jit(lambda x: jax.jit(jax.lax.stop_gradient)(2 * x) / 2),
        }
    torch = pytest.importorskip("torch")
    return {
        "structax": stx.stop_gradient,
        "native": torch.Tensor.detach,
        "function": torch.detach,
        "derived": lambda x: 2 * (x / 2).detach(),
    }


def _work(plan):
    cost = plan.joint_cost
    return cost.reverse and (int(cost.reverse.flops), int(cost.reverse.stored_entries))


def test_an_explicit_stop_prices_only_the_right_hand_side(autodiff_backend):
    case = autodiff_backend
    d, b = case.array(np.arange(2.0, 6.0)), case.array(np.ones(4))

    def build(stop):
        return lambda d, b: stx.solve(stx.diag(stop(d)), b)

    live = stx.compute(build(lambda d: d), optimize="joint").plan(d, b)
    assert live.objective.selected == (0, 1) and _work(live) == (103, 65)
    for name, stop in _stops(case).items():
        run = stx.compute(build(stop), optimize="joint")
        plan = run.plan(d, b)
        assert plan.objective.selected == (1,) and not plan.objective.widened, name
        assert _work(plan) == (61, 43), name
        assert "slot 0 ← constant" in run.explain(d, b)
        only = stx.compute(build(stop), optimize="joint", argnums=0).plan(d, b)
        assert only.objective.selected == () and _work(only) is None, name
    # An unrequested input still names its origin, and keeps its gradient.
    unrequested = stx.compute(build(lambda d: d), optimize="joint", argnums=1)
    assert _work(unrequested.plan(d, b)) == (61, 43)
    assert "slot 0 ← d" in unrequested.explain(d, b)


def test_an_operator_stopped_as_a_whole_is_constant(autodiff_backend):
    case = autodiff_backend
    d, b = case.array(np.arange(2.0, 6.0)), case.array(np.ones(4))

    @stx.compute(optimize="joint")
    def run(d, b):
        return stx.solve(stx.stop_gradient(stx.diag(d)), b)

    assert _work(run.plan(d, b)) == (61, 43)


@pytest.mark.parametrize("compiled", [False, True])
def test_a_tied_right_hand_side_stays_live_beside_its_stopped_matrix(autodiff_backend, compiled):
    case = autodiff_backend
    values = np.arange(2.0, 6.0)
    d = case.array(values)

    @stx.compute(optimize="joint", argnums=0)
    def run(d):
        return stx.solve(stx.stop_gradient(stx.diag(d)), d)

    plan = run.plan(d)
    assert plan.objective.selected == (1,) and _work(plan) == (61, 43)
    assert "slot 0 ← constant" in plan.explain() and "slot 1 ← d" in plan.explain()
    np.testing.assert_allclose(to_host_array(run(d)), np.ones(4))
    if case.name == "jax":
        call = jax.jit(run) if compiled else run
        gradient = jax.grad(lambda d: call(d).sum())(d)
        tangent = jax.jvp(call, (d,), (jnp.ones(4),))[1]
        np.testing.assert_allclose(to_host_array(tangent), 1 / values, rtol=1e-12)
    else:
        torch = pytest.importorskip("torch")
        # Every compute function shares the code object that Dynamo would count.
        options = dict(backend="aot_eager", fullgraph=True, isolate_recompiles=True)
        call = torch.compile(run, **options) if compiled else run
        d.requires_grad_()
        (gradient,) = torch.autograd.grad(call(d).sum(), d)
    np.testing.assert_allclose(to_host_array(gradient), 1 / values, rtol=1e-12)


def test_a_stop_cuts_only_its_own_path(autodiff_backend):
    case = autodiff_backend
    d, b = case.array(np.arange(2.0, 6.0)), case.array(np.ones(4))
    for stop in _stops(case).values():

        def build(d, b, stop=stop):
            return stx.solve(stx.diag(stop(d) + d), b * stop(d))

        origins = stx.compute(build, optimize="joint").plan(d, b).objective.origins
        assert [o.arguments for o in origins] == [{0}, {1}]
        assert not any(o.dependencies.opaque for o in origins)


@pytest.mark.torch
def test_a_tensor_without_a_recorded_gradient_is_still_priced():
    torch = pytest.importorskip("torch")
    d, b = torch.arange(2.0, 6.0, dtype=torch.float64), torch.ones(4, dtype=torch.float64)
    assert not d.requires_grad

    def quiet(d, b):
        with torch.no_grad():
            scaled = 2 * d
        return stx.solve(stx.diag(scaled), b)

    def zero(d, b):
        return stx.solve(stx.diag(0 * d + 1), b)

    def overwritten(d, b):
        held = d.detach()
        return stx.solve(stx.diag(held.clone().mul_(d)), b)

    for build in (quiet, zero, overwritten):
        plan = stx.compute(build, optimize="joint").plan(d, b)
        assert plan.objective.selected == (0, 1)
