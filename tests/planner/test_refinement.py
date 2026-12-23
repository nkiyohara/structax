"""Mixed precision across planning, implicit derivatives and frozen programs."""

import json
from dataclasses import replace
from math import ceil

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax import kernels as k
from structax.api.experimental import IterativeRefinement
from structax.serialization import load_plan, save_plan


def _solve(a, b, **options):
    return stx.solve(
        stx.dense(a, stx.positive_definite), b, method=stx.methods.IterativeRefinement(**options)
    )


@pytest.mark.parametrize(
    "data,floor,residual,working",
    [
        ("float32", None, "float64", "float32"),
        ("float32", "float64", "float32", "float64"),
        ("float64", "float32", "float32", "float64"),
    ],
)
def test_precision_inventory(data, floor, residual, working):
    assert stx.methods.IterativeRefinement is IterativeRefinement
    with stx.use_backend("numpy"):
        a = np.array([[2, 0.25], [0.25, 3]], dtype=data)
        b = np.eye(2, dtype=data)
        q = _solve(a, b, residual_dtype=residual, factor_dtype=np.float32)
        plan = stx.plan(q, limits=stx.Limits(max_dense_entries=0, working_dtype=floor))
        (entry,) = plan.precision
        assert entry.factor_dtype == "float32"
        assert entry.working_dtype == working
        assert entry.residual_dtype == "float64"
        assert entry.output_dtype == data
        assert entry.original_operator_checked
        assert any("factor alone gives no bound" in text for text in entry.assumptions)
        assert not plan.exact
        answer = plan(q)
        assert answer.dtype == a.dtype
        np.testing.assert_allclose(answer, np.linalg.inv(a), rtol=1e-7)
        products = [i for i in plan._program.body if i.op == "matmul"]
        assert products and all(i.outputs[0].dtype == np.float64 for i in products)
        assert not stx.plan(q, verify_residuals=False).precision[0].original_operator_checked


def test_shared_factor_cost_and_limits():
    with stx.use_backend("numpy"):
        a = np.array([[2, 0.25], [0.25, 3]])
        b = np.ones(2)
        q = (_solve(a, b), _solve(a, 2 * b))
        plan = stx.plan(q)
        cost = plan.cost()
        assert sum(i.op == "cholesky" for i in plan._program.body) == 1
        assert cost.factor == stx.plan(q[0]).cost().factor
        assert cost.factor.flops > 0 and cost.checks.flops > 0
        assert cost.factor.stored_entries >= 2 * a.size
        total = sum(cost.queries.values(), cost.factor) + cost.checks
        assert int(total.flops) == int(plan._program.work.flops)
        assert int(total.stored_entries) == int(plan._program.work.stored_entries)
        for field in ("flops", "stored_entries"):
            limit = ceil(float(getattr(total, field)))
            stx.plan(q, limits=stx.Limits(**{"max_" + field: limit}))
            with pytest.raises(stx.PlanningError):
                stx.plan(q, limits=stx.Limits(**{"max_" + field: limit - 1}))


def test_shared_coefficient_equation_ad():
    with jax.enable_x64(), stx.use_backend("jax"):
        a = jnp.array([[2.0, 0.1], [0.1, 3.0]])
        b = jnp.array([[1.0, 0.5], [-1.0, 2.0]])
        plan = stx.plan(_solve(a, b[0]))
        for stage in ("forward", "reverse"):
            assert all(i.op != "cholesky" for i in plan._derivative_program(stage).body)

        def loss(a, b):
            return stx.compute(stx.batch(_solve, a, b, ndims=(0, 1))).sum()

        def dense(a, b):
            return jnp.linalg.solve(a, b.T).sum()

        for x in (a, 2 * a):
            grads = jax.jit(jax.grad(loss, (0, 1)))(x, b)
            expected = jax.grad(dense, (0, 1))(x, b)
            for actual, ref in zip(grads, expected, strict=True):
                np.testing.assert_allclose(actual, ref, rtol=1e-10)
            tangent = jax.jvp(loss, (x, b), (x, 2 * b))[1]
            np.testing.assert_allclose(tangent, dense(x, b), rtol=1e-10)


def _library(version):
    @k.composite_kernel(
        kernel_id="test.precision.scale",
        version=version,
        result=lambda x: (x.shape, x.dtype),
        flops=lambda x: x.shape[0],
        requires=("mul",),
    )
    def scale_precision(x):
        return 2 * x

    return k.Kernels.compose(stx.api.default_rules.kernels, k.Kernels(scale_precision))


def test_frozen_checkpoint(tmp_path):
    path = tmp_path / "compiled.json"
    with jax.enable_x64(), stx.use_backend("jax"):
        q = _solve(jnp.eye(2, dtype=jnp.float32), jnp.ones(2, dtype=jnp.float32))
        rules = stx.api.default_rules.with_kernels(_library(1), mode="compiled")
        plan = stx.plan(q, rules=rules)
        save_plan(plan, path)
        assert json.loads(path.read_text())["version"] >= 3
        restored = load_plan(path, rules=rules)
        assert restored.precision == plan.precision
        assert str(restored.cost()) == str(plan.cost())
        np.testing.assert_array_equal(restored.compile()(q), np.ones(2))
        for changed in (
            replace(rules, mode="eager"),
            replace(rules, providers=rules.providers[:-1]),
            replace(rules, kernels=_library(2)),
        ):
            with pytest.raises(ValueError, match="fingerprint"):
                load_plan(path, rules=changed)
        with jax.enable_x64(False), pytest.raises(ValueError, match="jax_enable_x64"):
            load_plan(path, rules=rules)


@pytest.mark.parametrize("name", ["jax", "torch"])
def test_cached_factors_preserve_aliases(name):
    from structax.backends import by_name
    from structax.backends.base import CachedFactors

    if name == "torch":
        torch = pytest.importorskip("torch")
        x = torch.eye(2)
    else:
        x = jnp.eye(2)
    backend = by_name(name)
    state = CachedFactors.capture(backend, (x, {"again": x}, x + 1))
    assert len(state.arrays) == 2
    a, aliases, b = backend.tree_map(lambda leaf: 2 * leaf, state).restore()
    assert aliases["again"] is a
    np.testing.assert_array_equal(a, 2 * np.eye(2))
    np.testing.assert_array_equal(b, 2 * (np.eye(2) + 1))


@pytest.mark.parametrize("verify", [True, False])
def test_refinement_derivatives_check_their_own_rhs(verify):
    with jax.enable_x64(), stx.use_backend("jax"):
        b = jnp.ones(2)
        g = jnp.array([1.0, -1.0])

        def solve(a, rhs):
            return stx.compute(_solve(a, rhs), verify_residuals=verify)

        def gradients(a):
            return jax.grad(lambda a, rhs: g @ solve(a, rhs), (0, 1))(a, b)

        d = 3e-8
        hard = jnp.array([[1.0, 1 - d], [1 - d, 1.0]])
        assert stx.results(_solve(hard, b), verify_residuals=verify).ok
        da, db = gradients(hard)
        _, dx = jax.jvp(lambda rhs: solve(hard, rhs), (b,), (g,))
        assert jnp.isnan(db).all()
        assert jnp.isnan(da).all()
        assert jnp.isnan(dx).all()

        easy = jnp.array([[2.0, 0.25], [0.25, 3.0]])
        da, db = gradients(easy)
        _, dx = jax.jvp(lambda rhs: solve(easy, rhs), (b,), (g,))
        dual = jnp.linalg.solve(easy.T, g)
        np.testing.assert_allclose(db, dual, rtol=1e-10)
        np.testing.assert_allclose(da, -jnp.outer(dual, jnp.linalg.solve(easy, b)), rtol=1e-10)
        np.testing.assert_allclose(dx, jnp.linalg.solve(easy, g), rtol=1e-10)


def test_refinement_derivative_column_isolation():
    with jax.enable_x64(), stx.use_backend("jax"):
        d = 3e-8
        # The first seed lies entirely in an exactly solvable diagonal block.
        a = jnp.array([[1.0, 1 - d, 0.0], [1 - d, 1.0, 0.0], [0.0, 0.0, 4.0]])
        b = jnp.ones((3, 2))
        seeds = jnp.array([[0.0, 1.0], [0.0, -1.0], [1.0, 0.0]])

        def solve(rhs):
            return stx.compute(_solve(a, rhs))

        answer, pullback = jax.vjp(solve, b)
        assert jnp.isfinite(answer).all()
        (db,) = pullback(seeds)
        _, dx = jax.jvp(solve, (b,), (seeds,))
        for change in (db, dx):
            assert jnp.isnan(change[:, 1]).all()
            np.testing.assert_array_equal(change[:, 0], [0.0, 0.0, 0.25])


def test_equal_precision_factor_evidence():
    with stx.use_backend("numpy"):
        plan = stx.plan(_solve(np.eye(2), np.ones(2), factor_dtype="float64"))
        (entry,) = plan.precision
        assert entry.factor_dtype == entry.residual_dtype == "float64"
        assert not any("low-precision factor" in text for text in entry.assumptions)
        assert any("residual test" in text for text in entry.assumptions)
