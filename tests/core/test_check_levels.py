"""Static residual policy, cache identity and display."""

import pickle
from copy import deepcopy

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_ok_value, to_host_array

import structax as stx
from structax.api import ComputeFunction
from structax.errors import Unsupported
from structax.interop import lean
from structax.kernels import Cost, Poly, Work
from structax.serialization import plan_summary
from structax.serialization.plans import plan_cache_key


@stx.compute
def solve(d, b):
    return stx.solve(stx.diag(d), b)


class Model:
    def __init__(self, d):
        self.d = d

    @stx.compute(errors="warn", optimize="joint", argnums=0, limits=stx.Limits(max_dense_entries=0))
    def run(self, b):
        return stx.solve(stx.diag(self.d), b)


@pytest.mark.parametrize(
    "entry", [stx.compute, stx.plan, stx.results, stx.cost, stx.explain, ComputeFunction]
)
def test_policy_validation(entry):
    arg = (
        solve.build_queries
        if entry is ComputeFunction
        else solve.build_queries(np.ones(2), np.ones(2))
    )
    for level, flag in (("full", True), ("fast", False), ("other", 2)):
        with pytest.raises(TypeError, match="checks"):
            entry(arg, checks=level, verify_residuals=flag)
    for level in ("none", False, 1):
        with pytest.raises(TypeError, match="checks"):
            entry(arg, checks=level)
    for invalid in (0, 1, None, "fast", "yes", np.array(True)):
        with pytest.raises(TypeError, match="verify_residuals"):
            entry(arg, verify_residuals=invalid)


def test_cache_identity(tmp_path):
    with stx.use_backend("numpy"):
        q = solve.build_queries(np.ones(2), np.ones(2))
        keys = set()
        for level, enabled in (("full", True), ("fast", False)):
            plan = stx.plan(q, verify_residuals=level == "full")
            summary = plan_summary(plan)
            assert summary["version"] == 3 and summary["verify_residuals"] is enabled
            key = plan_cache_key(plan._layout, plan.limits, enabled, plan.rules)
            keys.add(key)
            for opts in (
                dict(verify_residuals=level == "full"),
                dict(verify_residuals=enabled),
                dict(verify_residuals=np.bool_(enabled)),
                {} if enabled else dict(verify_residuals=False),
            ):
                other = stx.plan(q, **opts)
                assert other is plan
                assert plan_summary(other) == summary
                assert (
                    plan_cache_key(
                        other._layout,
                        other.limits,
                        other._assembled.graph.verify_residuals,
                        other.rules,
                    )
                    == key
                )
                assert plan_summary(stx.plan(q, cache=tmp_path, **opts)) == summary
        assert len(keys) == 2
        assert len(list(tmp_path.glob("*.json"))) == 2


def test_variants_have_independent_traces():
    fast = solve.with_options(verify_residuals=False)
    assert solve.verify_residuals is True and fast.verify_residuals is False
    with pytest.raises(AttributeError):
        fast.verify_residuals = True
    with pytest.raises(TypeError):
        fast.with_options(verify_residuals="other")
    d, b = jnp.arange(2.0) + 1, jnp.ones(2)
    q = solve.build_queries(d, b)
    full_plan, fast_plan = solve.plan(d, b), fast.plan(d, b)
    assert full_plan is not fast_plan
    with stx.api.record_plans() as observed:
        for fn in (jax.jit(fast), jax.jit(solve)):
            np.testing.assert_allclose(fn(d, b), b / d)
            np.testing.assert_allclose(fn(d, 2 * b), 2 * b / d)
    assert tuple(p._assembled for p in observed.plans) == (
        fast_plan._assembled,
        full_plan._assembled,
    )
    assert fast_plan._assembled is stx.plan(q, verify_residuals=False)._assembled
    assert (
        stx.explain(q, verify_residuals=False)
        == stx.plan(q, verify_residuals=False).explain()
        == fast_plan._explain()
    )
    assert stx.cost(q, verify_residuals=False) == fast_plan.cost()
    assert np.isnan(fast.results(d, b).diagnostics.backward_error)
    assert pickle.loads(pickle.dumps(fast)).verify_residuals is False


def test_bound_variant_keeps_receiver_and_options():
    model = Model(jnp.array([1.0, 2.0]))
    fast = model.run.with_options(verify_residuals=False)
    assert model.run.verify_residuals is True
    assert fast.rules is model.run.rules and fast.limits is model.run.limits
    for fn in (fast, deepcopy(fast), pickle.loads(pickle.dumps(fast))):
        assert (fn.errors, fn.optimize, fn.argnums, fn.verify_residuals) == (
            "warn",
            "joint",
            (0,),
            False,
        )
        np.testing.assert_allclose(fn(jnp.ones(2)), [1.0, 0.5])
        assert fn.with_options(verify_residuals=True).verify_residuals is True


def test_fast_retains_breakdown_promise_and_finite_guards():
    with stx.use_backend("numpy"):
        b = np.ones(2)
        for matrix in (
            stx.diag(np.array([0.0, 1.0])),
            stx.dense(np.diag([1.0, 0.0])),
            stx.dense(np.diag([-1.0, 1.0]), stx.positive_definite),
        ):
            result = stx.results(stx.solve(matrix, b), verify_residuals=False)
            assert result.status in (stx.Status.UNRESOLVED, stx.Status.VIOLATED)
            assert np.isnan(result.value).all()
        metric = stx.dense(np.array([[1.0, 2.0], [0.0, 1.0]]), stx.positive_definite)
        a = stx.dense(np.array([[3.0, 1.0], [0.0, 1.0]]))
        assert (
            stx.results(stx.eigenpairs(a, metric=metric, k=1), verify_residuals=False).status
            == stx.Status.VIOLATED
        )
        q = stx.solve(stx.diag(b), np.array([[1.0, np.nan], [2.0, 3.0]]))
        answer = stx.results(q, verify_residuals=False)
        np.testing.assert_array_equal(answer.status, [0, stx.Status.UNRESOLVED])
        np.testing.assert_array_equal(answer.value, [[1.0, np.nan], [2.0, np.nan]])


def test_verified_execution_requires_full_checks(tmp_path):
    with stx.use_backend("numpy"):
        q = solve.build_queries(np.ones(2), np.ones((2, 1)))
        with pytest.raises(Unsupported):
            lean.check(stx.plan(q, verify_residuals=False), lean_root=tmp_path)
        with pytest.raises(TypeError):
            lean.check(stx.plan(q), verify_residuals=False, lean_root=tmp_path)
        with pytest.raises(TypeError):
            lean.plan(q, verify_residuals=False, lean_root=tmp_path)
        with pytest.raises(Unsupported):
            lean.check(
                stx.plan(stx.dense(np.eye(2)) @ np.ones((2, 1)), verify_residuals=False),
                require="exact",
                lean_root=tmp_path,
            )


def test_symbolic_totals_and_explanations():
    n = Poly.symbol("n", 4)
    stages = Cost(Work(n**2), {"x": Work(n), "y": Work(2 * n)}, Work(n + 1), {"n": 4})
    assert str(stages.compute.flops) == "n^2 + 3 n"
    assert str(stages.total.flops) == "n^2 + 4 n + 1"
    assert stages.total == stages.compute + stages.checks
    q = solve.build_queries(np.ones(2), np.ones(2))
    cost = stx.cost(q)
    assert cost.checks.flops > cost.compute.flops > 0
    assert stx.explain(q).splitlines()[-1] == (
        f"checks: full (verify_residuals=True) — compute {cost.compute.flops} flops "
        f"vs checks {cost.checks.flops} flops; pass verify_residuals=False to skip residual checks"
    )
    assert stx.explain(q, verify_residuals=False).splitlines()[-1] == (
        "checks: fast (verify_residuals=False; residual verification omitted)"
    )
    assert "pass verify_residuals=False" not in stx.explain(stx.dense(np.eye(32)) @ np.ones(32))


def _solve(self, b):
    return stx.solve(stx.diag(self.d), b)


class AliasedModel(Model):
    solve = stx.compute(_solve)
    var = stx.compute(lambda self: stx.trace(stx.diag(self.d)))


class Override(AliasedModel):
    @stx.compute
    def solve(self, b):
        return stx.diag(self.d) @ b


@pytest.mark.parametrize("level", ["full", "fast"])
def test_pickle_aliased_and_lambda_methods(level):
    with stx.use_backend("numpy"):
        model = AliasedModel(np.array([2.0, 4.0]))
        for method, args, expected in (
            (model.solve, (np.ones(2),), [0.5, 0.25]),
            (model.var, (), 6.0),
        ):
            restored = pickle.loads(
                pickle.dumps(method.with_options(verify_residuals=level == "full"))
            )
            assert restored.verify_residuals == (level == "full")
            np.testing.assert_allclose(restored(*args), expected)


def test_pickle_hidden_base_definition():
    with stx.use_backend("numpy"):
        model = Override(np.array([2.0, 4.0]))
        base = super(Override, model).solve
        for method in (base, base.with_options(verify_residuals=False)):
            restored = pickle.loads(pickle.dumps(method))
            assert restored.verify_residuals == method.verify_residuals
            np.testing.assert_allclose(restored(np.ones(2)), [0.5, 0.25])
        np.testing.assert_allclose(model.solve(np.ones(2)), [2.0, 4.0])


@pytest.mark.parametrize("level", ["full", "fast"])
def test_stored_dense_cholesky_checks_both_triangles(level):
    with stx.use_backend("numpy"):
        matrix = stx.dense(np.array([[1.0, 2.0], [0.0, 1.0]]), stx.positive_definite)
        q = stx.solve(matrix, np.ones(2))
        plan = stx.plan(q, verify_residuals=level == "full")
        assert ("K", stx.hermitian) in plan.verified
        assert plan.cost().total == plan._program.work
        result = plan.results(q)
        assert result.status == stx.Status.VIOLATED
        assert np.isnan(result.value).all()


@pytest.mark.parametrize("level", ["full", "fast"])
@pytest.mark.parametrize("off_diagonal", [1.0, 1.0j])
def test_compiled_dense_cholesky_checks_both_triangles(backend, level, off_diagonal):
    a = np.array([[4.0, off_diagonal], [off_diagonal.conjugate(), 3.0]])
    b = np.ones(2, dtype=a.dtype)

    def queries(matrix):
        op = stx.dense(backend.array(matrix), stx.positive_definite)
        return stx.solve(op, backend.array(b)), stx.logdet(op)

    options = dict(backend="eager", fullgraph=True) if backend.name == "torch" else {}
    with jax.enable_x64():
        q = queries(a)
        compiled = stx.plan(q, verify_residuals=level == "full").compile(**options)
        solution, logdet = compiled.results(q)
        assert_ok_value(solution, np.linalg.solve(a, b), rtol=1e-12, atol=1e-12)
        assert_ok_value(logdet, np.linalg.slogdet(a)[1], rtol=1e-12, atol=1e-12)

        asymmetric = a.copy()
        asymmetric[0, 1] = 0
        for result in compiled.results(queries(asymmetric)):
            assert result.status == stx.Status.VIOLATED
            assert np.isnan(to_host_array(result.value)).all()


@pytest.mark.parametrize("invalid", ["bogus", True])
def test_verified_execution_rejects_invalid_check_levels(tmp_path, invalid):
    with stx.use_backend("numpy"):
        q = solve.build_queries(np.ones(2), np.ones((2, 1)))
        with pytest.raises(TypeError, match="checks"):
            lean.check(stx.plan(q), checks=invalid, lean_root=tmp_path)
        with pytest.raises(TypeError, match="checks"):
            lean.plan(q, checks=invalid, lean_root=tmp_path)


def test_policy_overrides_preserve_binding_and_omissions():
    d = jnp.array([2.0, 4.0])
    model = Model(d)
    variant = model.run.with_options(
        verify_residuals=np.bool_(False),
        errors="raise",
        limits=None,
        rules=None,
        optimize="forward",
        argnums=None,
    )
    assert variant.rules is stx.api.default_rules
    assert variant.limits == stx.Limits()
    assert variant.errors == "raise" and variant.verify_residuals is False
    assert variant.argnums is None and variant.optimize == "forward"
    for f in (variant, pickle.loads(pickle.dumps(variant))):
        b = jnp.ones(2)
        assert f.plan(b).explain() == f.explain(b)
        np.testing.assert_allclose(jax.jit(f)(b), [0.5, 0.25])
    with pytest.raises(TypeError, match="verify_residuals"):
        variant.with_options(verify_residuals=None)
    with pytest.raises(ValueError, match="errors"):
        variant.with_options(errors=None)


def test_tuning_and_persistent_cache_are_exclusive(tmp_path):
    q = solve.build_queries(np.ones(2), np.ones(2))
    with pytest.raises(ValueError, match="cache"):
        stx.plan(q, tune=stx.api.Tuning(), cache=tmp_path)
    with pytest.raises(TypeError, match="Tuning"):
        stx.plan(q, tune=True)


@pytest.mark.parametrize(
    "builder",
    [
        stx.structures.reflective_tridiagonal,
        stx.structures.tridiagonal_toeplitz,
        stx.structures.block_tridiagonal,
        stx.structures.bordered_block_banded,
        stx.structures.semiseparable,
        stx.structures.tiled_kernel,
        stx.structures.hss,
        stx.tensor_ops.TensorNetwork.from_array,
    ],
)
def test_positional_promises_and_keyword_data(builder):
    import inspect

    parameters = inspect.signature(builder).parameters
    required = [p.name for p in parameters.values() if p.kind == p.POSITIONAL_OR_KEYWORD]
    args = [None] * len(required)
    bound = inspect.signature(builder).bind(*args, stx.hermitian)
    assert bound.arguments["properties"] == (stx.hermitian,)
    for p in parameters.values():
        if p.name == "properties":
            continue
        data = dict.fromkeys(required)
        data[p.name] = stx.hermitian
        with pytest.raises(TypeError, match="Property"):
            builder(**data)
    with pytest.raises(TypeError, match="Property"):
        builder(*args, np.ones(2))


def test_normalized_options_reuse_callable_identity():
    assert solve.with_options(rules=None) is solve
    assert solve.with_options(limits=None) is solve
    assert solve.with_options(verify_residuals=np.bool_(True)) is solve
    joint = solve.with_options(optimize="joint", argnums=0)
    assert joint.with_options(argnums=0) is joint
    variant = solve.with_options(limits=stx.Limits(max_dense_entries=0))
    assert variant.with_options(limits=None) is solve
    bound = Model(np.ones(2)).run
    assert bound.with_options(argnums=0) is bound


@pytest.mark.parametrize(
    "builder",
    [
        stx.dense,
        stx.diag,
        stx.toeplitz,
        stx.circulant,
        stx.low_rank,
        stx.triangular,
        stx.structures.hankel,
        lambda prop: stx.banded((prop,), (0,)),
        lambda prop: stx.toeplitz(np.ones(2), row=prop),
        lambda prop: stx.low_rank(np.ones((2, 1)), prop),
        lambda prop: stx.curvature.factored_kfac(prop, np.eye(2)),
        lambda prop: stx.curvature.factored_kfac(np.eye(2), np.eye(2), damping_g=prop),
    ],
)
def test_array_and_scalar_slots_reject_promises(builder):
    with pytest.raises(TypeError, match="Property"):
        builder(stx.hermitian)
