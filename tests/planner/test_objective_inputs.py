"""Argument provenance and selected cost slots at the experimental planner boundary."""

import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx
from structax.api.experimental import plan


def _solve(d, b, arguments, wrt, *, derived=()):
    return plan(
        stx.solve(stx.diag(d, stx.positive_definite), b),
        arguments=arguments,
        derived=derived,
        optimize="joint",
        wrt=wrt,
        limits=stx.Limits(max_dense_entries=0, max_column_loops=0),
    )


@pytest.mark.parametrize("selector", [True, False, 0.0, 1.0, np.bool_(True), "1", -1, 2])
def test_invalid_indices_are_rejected_before_set_deduplication(selector):
    d, b = np.arange(1.0, 5.0), np.ones(4)
    with stx.use_backend("numpy"), pytest.raises(ValueError, match="wrt"):
        _solve(d, b, (d, b), (0, 1, selector))


@pytest.mark.parametrize("constant", [None, 3, False, np.array([1, 2]), {"mask": np.array(True)}])
def test_nondifferentiable_arguments_cannot_be_cost_targets(constant):
    d, b = np.arange(1.0, 5.0), np.ones(4)
    with stx.use_backend("numpy"), pytest.raises(ValueError, match=r"wrt.*2.*differentiable"):
        _solve(d, b, (d, b, constant), (2,))


def test_slot_provenance_retains_nested_paths_after_aliasing_and_cache_hits(backend):
    t, b = backend.array(np.arange(4.0)), backend.array(np.ones(4))
    d = t + 1.0
    source = {"theta": [t, t], "epochs": 3}
    left = _solve(d, b, (source, t, b), (np.int64(0),), derived=((d, (t,)),))
    right = _solve(d, b, (source, t, b), (1, 1), derived=((d, (t,)),))
    assert left.plan is right.plan
    assert left.objective.selected == right.objective.selected == (0,)
    assert left.objective.wrt == {0} and right.objective.wrt == {1}
    assert left.objective.origins[0].arguments == {0, 1}
    for path in ("args[0]['theta'][0]", "args[0]['theta'][1]", "args[1]"):
        assert path in left.explain()
    other = _solve(d, b, ({"beta": t}, b), (0,), derived=((d, (t,)),))
    assert other.plan is left.plan
    assert "args[0]['beta']" in other.explain() and "theta" not in other.explain()
    query = stx.solve(stx.diag(d, stx.positive_definite), b)
    np.testing.assert_allclose(to_host_array(other.plan(query)), 1 / np.arange(1.0, 5.0))


def test_explicit_constant_unknown_and_nondifferentiable_data_are_distinct():
    t, b = np.arange(4.0), np.ones(4)
    index = np.arange(4)
    d = np.exp(t)
    with stx.use_backend("numpy"):
        inputs = t, b, index
        known = _solve(d, b, inputs, (1,), derived=((d, (t, index)),))
        constant = _solve(d, b, inputs, (0,), derived=((d, (index,)),))
        opaque = _solve(d, b, inputs, (1,))
        assert known.objective.origins[0].arguments == {0}
        assert known.objective.selected == (1,)
        assert constant.objective.selected == ()
        assert "constant" in constant.explain()
        assert opaque.objective.selected == (0, 1)
        assert "opaque (widened)" in opaque.explain()


def test_opaque_input_does_not_turn_into_a_known_constant():
    d, b = np.arange(1.0, 5.0), np.ones(4)
    with stx.use_backend("numpy"):
        trial = _solve(d, b, (b,), (0,), derived=((d, (object(),)),))
        assert trial.objective.origins[0].dependencies.opaque
        assert trial.objective.selected == (0, 1)
        empty = _solve(d, b, (b,), ())
        assert empty.objective.selected == ()
        assert empty.backward is None
        assert "widened" not in empty.explain()


def test_keys_and_indices_are_held_fixed(backend):
    d, b = backend.array(np.arange(1.0, 5.0)), backend.array(np.ones(4))
    key = backend.key(17)
    with pytest.raises(ValueError, match=r"wrt.*2.*differentiable"):
        _solve(d, b, (d, b, key), (2,))
    trial = _solve(d, b, ((d, key), b), (0,))
    assert trial.objective.selected == (0,)
    assert "args[0][0]" in trial.explain()
    assert "args[0][1]" not in trial.explain()


@pytest.mark.parametrize("compiled", [False, True])
def test_selected_cost_does_not_change_either_gradient(autodiff_backend, compiled):
    array = autodiff_backend.array
    theta = np.linspace(-1.0, 1.0, 4)
    b = np.arange(1.0, 5.0)
    t, rhs = array(theta), array(b)
    if autodiff_backend.name == "jax":
        import jax
        import jax.numpy as xp

        options = {}
    else:
        import torch as xp

        options = {"backend": "aot_eager", "fullgraph": True}
    d = xp.exp(t)
    trial = _solve(d, rhs, (t, rhs), (0,), derived=((d, (t,)),))
    assert trial.objective.selected == (0,)
    execute = trial.plan.compile(**options) if compiled else trial.plan

    def loss(t, rhs):
        query = stx.solve(stx.diag(xp.exp(t), stx.positive_definite), rhs)
        return execute(query).sum()

    if autodiff_backend.name == "jax":
        dt, db = jax.grad(loss, (0, 1))(t, rhs)
    else:
        dt, db = xp.autograd.grad(loss(t.requires_grad_(), rhs.requires_grad_()), (t, rhs))
    np.testing.assert_allclose(to_host_array(dt), -b * np.exp(-theta), atol=1e-12)
    np.testing.assert_allclose(to_host_array(db), np.exp(-theta), atol=1e-12)


def test_partial_provenance_keeps_known_aliases_while_widening():
    d, b = np.arange(1.0, 5.0), np.ones(4)
    with stx.use_backend("numpy"):
        result = _solve(d, b, (d, b), (1,), derived=((d, (object(),)),))
    assert result.objective.selected == (0, 1)
    assert result.objective.origins[0].arguments == {0}
    assert "args[0]" in result.explain() and "opaque (widened)" in result.explain()


def test_forward_never_reads_dependency_hints():
    class Unused:
        def __iter__(self):
            raise AssertionError("forward evaluated a derivative hint")

    d, b = np.arange(1.0, 5.0), np.ones(4)
    with stx.use_backend("numpy"):
        query = stx.solve(stx.diag(d, stx.positive_definite), b)
        result = plan(query, arguments=Unused(), derived=Unused())
        assert result.objective.selected == ()
        np.testing.assert_allclose(result.plan(query), b / d)
        with pytest.raises(ValueError, match="wrt requires joint"):
            plan(query, arguments=Unused(), wrt=(0,))
        with pytest.raises(ValueError, match="iterable"):
            _solve(d, b, (d, b), 0)


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("cap", [16, 15])
def test_pricing_both_rhs_gradients_can_pay_for_a_shared_product(tensor, cap):
    from structax.planner.pullback import Reverse

    rng = np.random.default_rng(12)
    a = rng.normal(size=(4, 8))
    b = rng.normal(size=(8, 4))
    xs = tuple(rng.normal(size=4) for _ in range(2))
    limits = stx.Limits(max_dense_entries=cap, max_column_loops=0)
    with stx.use_backend("numpy"):
        op = stx.einsum("ij,jk->i|k", a, b) if tensor else stx.dense(a) @ stx.dense(b)
        queries = tuple(op @ x for x in xs)
        forward = stx.plan(queries, limits=limits)
        trial = plan(queries, arguments=(a, b, xs), optimize="joint", wrt=(2,), limits=limits)
        assert trial.objective.selected == (2, 3)
        reverse = Reverse(forward._assembled, forward.backend, wrt=trial.objective.selected)
        direct = int(forward._program.work.flops)
        joint = int(trial.plan._program.work.flops)
        if cap == 16:
            assert joint > direct
            assert joint + int(trial.backward.flops) < direct + int(reverse.work.flops)
        else:
            # A 4 x 4 intermediate exceeds the limit by one entry.
            assert joint == direct
            assert int(trial.backward.flops) == int(reverse.work.flops)
        shared = any(rule.name == "form_dense_product" for rule in trial.plan.rules_used)
        assert shared == (cap == 16)
        np.testing.assert_allclose(np.stack(trial.plan(queries)), (a @ b @ np.stack(xs).T).T)
        xs[0][0] = np.nan
        failed, valid = trial.plan.results(queries)
        assert not failed.ok and valid.ok
        np.testing.assert_allclose(valid.value, a @ b @ xs[1])


def test_verification_ranking_changes_with_the_requested_reverse_work():
    from structax.backends import by_name
    from structax.ir import run
    from structax.planner.differentiate import objective
    from structax.planner.structure import separate_inputs
    from structax.planner.verification import select_verified

    def check_products(assembled, allowance):
        answers = run(assembled.program, arrays, by_name("numpy"))
        np.testing.assert_allclose(np.stack([r.value for r in answers[:2]]), expected)
        return assembled.program

    rng = np.random.default_rng(12)
    a, b = rng.normal(size=(4, 8)), rng.normal(size=(8, 4))
    xs = tuple(rng.normal(size=4) for _ in range(2))
    expected = (a @ b @ np.stack(xs).T).T
    with stx.use_backend("numpy"):
        op = stx.dense(a) @ stx.dense(b)
        queries = tuple(op @ x for x in xs)
        layout, arrays = separate_inputs(queries)
        limits = stx.Limits(max_dense_entries=16, max_column_loops=0)
        attempts = []
        for optimize, wrt in (("forward", None), ("joint", (2,))):
            target = objective(layout, arrays, arguments=(a, b, xs), optimize=optimize, wrt=wrt)
            program, report = select_verified(
                layout,
                stx.api.default_rules,
                limits,
                target,
                check_products,
                timeout=30,
                max_attempts=1,
            )
            assert report.optimal and report.priced > 1
            (attempt,) = report.attempts
            assert attempt.forward_flops == int(program.work.flops)
            attempts.append(attempt)
        forward, joint = attempts
        assert "form_dense_product" not in forward.rules
        assert "form_dense_product" in joint.rules
        assert forward.forward_flops < joint.forward_flops
        assert forward.reverse_flops == 0 < joint.reverse_flops
        reference = plan(queries, arguments=(a, b, xs), optimize="joint", wrt=(2,), limits=limits)
        assert joint.forward_flops == int(reference.plan._program.work.flops)
        assert joint.reverse_flops == int(reference.backward.flops)
