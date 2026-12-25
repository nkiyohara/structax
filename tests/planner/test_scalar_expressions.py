"""Scalar query syntax, shared work, determinant domains and linearizations."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx
from structax.distributions import Gaussian
from structax.serialization import load_plan, save_plan


def gaussian(x, y):
    b = stx.dense(x, stx.positive_definite)
    return 0.5 * (stx.logdet(b) + stx.quadratic_form(stx.inv(b), y))


def ratio(b, u):
    basis = stx.dense(u)
    return stx.logdet(b + basis @ basis.H) - stx.logdet(b)


def test_gaussian_shared_factor_and_tree():
    with stx.use_backend("numpy"):
        x = np.array([[3.0, 0.3], [0.3, 2.0]])
        y = np.array([1.0, 2.0])
        q = gaussian(x, y)
        p = stx.plan(q)
        assert len(p.factorizations) == 1
        assert sum(ins.op == "cholesky" for ins in p._program.body) == 1
        assert p.explain().count("cholesky  (K)") == 1
        expected = (np.linalg.slogdet(x)[1] + y @ np.linalg.solve(x, y)) / 2
        tree = stx.compute({"loss": q, "pair": (-q, (3 - q) / 2)})
        np.testing.assert_allclose(tree["loss"], expected)
        np.testing.assert_allclose(tree["pair"], [-expected, (3 - expected) / 2])


def test_float32_rbf_logdet_and_log_prob():
    with stx.use_backend("numpy"):
        n = 300
        x = np.linspace(0, 1, n)
        distances = (x[:, None] - x[None, :]) / 0.2
        matrix = (np.exp(-0.5 * distances**2) + 1e-4 * np.eye(n)).astype(np.float32)
        expected = np.linalg.slogdet(matrix.astype(np.float64))[1]
        covariance = stx.dense(matrix, stx.positive_definite)
        for operator in (covariance, stx.dense(matrix)):
            result = stx.results(stx.logdet(operator))
            assert result.status_name == "OK"
            np.testing.assert_allclose(result.value, expected, rtol=1e-4)
        mean = np.zeros(n, np.float32)
        density = Gaussian.from_covariance(covariance, mean=mean).log_prob.results(mean)
        assert density.status_name == "OK"
        expected_density = -0.5 * (expected + n * np.log(2 * np.pi))
        np.testing.assert_allclose(density.value, expected_density, rtol=1e-4)


def test_dense_logdet_and_ratio_check_symmetry_once():
    with stx.use_backend("numpy"):
        b = stx.dense(2 * np.eye(40), stx.positive_definite)
        for query in (stx.logdet(b), ratio(b, np.ones((40, 1)))):
            body = stx.plan(query)._program.body
            # Each pairwise check measures the entries and the skew residual.
            assert sum(ins.op == "component_abs" for ins in body) == 2


def test_dtype_and_batch_failure_scope():
    with stx.use_backend("numpy"):
        x = np.array([[2.0, 3.0], [-1.0, 3.0]], np.float32)
        y = np.array([2.0, 3.0], np.float64)

        def build(d, shared):
            q = stx.logdet(stx.diag(d, stx.positive_definite))
            return q / 2, q + stx.trace(stx.diag(shared)), stx.trace(stx.diag(shared))

        a, b, c = stx.results(stx.batch(build, x, y, ndims=(1, 0)))
        assert a.value.dtype == np.float32 and b.value.dtype == np.float64
        assert a.value.shape == (2,) and a.status_axes == ("batch",)
        np.testing.assert_allclose(b.value[0], np.log(6) + 5)
        assert a.status[1] and b.status[1] and np.isnan(b.value[1])
        np.testing.assert_array_equal(c.status, [0, 0])


def test_out_of_scope():
    a = stx.diag(np.ones(3))
    q = stx.trace(a)
    for f in (
        lambda: q * q,
        lambda: q / q,
        lambda: 1 / q,
        lambda: q + np.ones(1),
        lambda: np.ones(3) * q,
        lambda: q * np.array(2.0),
        lambda: -stx.slogdet(a),
        lambda: q + stx.solve(a, np.ones(3)),
        lambda: stx.quadratic_form(a, np.ones((3, 1))) * 2,
    ):
        with pytest.raises(TypeError, match="scalar queries"):
            f()
    with pytest.raises(ZeroDivisionError):
        q / 0


@pytest.mark.parametrize("complex_values", [False, True])
def test_ratio_pricing(complex_values):
    with stx.use_backend("numpy"):
        d = np.linspace(1.0, 3.0, 32)
        u = np.random.default_rng(3).normal(size=(32, 1))
        if complex_values:
            u = u + 1j * u[::-1]
        q = ratio(stx.diag(d, stx.positive_definite), u)
        p = stx.plan(q)
        assert "logdet_ratio" in p.explain()
        assert "Structax.Updates.logdet_update" in p.explain()
        separate = stx.plan(q, rules=stx.api.default_rules.without("logdet_ratio"))
        assert int(p._program.work.flops) < int(separate._program.work.flops)
        assert int(p._program.work.stored_entries) > 0
        assert not any(v.shape == (32, 32) for ins in p._program.body for v in ins.outputs)
        expected = np.linalg.slogdet(np.diag(d) + u @ u.conj().T)[1] - np.log(d).sum()
        np.testing.assert_allclose(p(q), expected, rtol=1e-12)
        np.testing.assert_allclose(separate(q), expected, rtol=1e-12)


def test_ratio_loses_and_rejects_invalid_patterns():
    with stx.use_backend("numpy"):
        d = np.ones(32) * 2
        b = stx.diag(d, stx.positive_definite)
        u = np.ones((32, 4))
        p = stx.plan(ratio(b, u))
        graph = p._assembled.graph
        assert any(c.rule.name == "logdet_ratio" for c in graph.candidates[graph.roots[0][0]])
        assert "logdet_ratio" not in p.explain()
        a = stx.dense(u[:, :1])
        for q in (
            stx.logdet(b + a @ a.H) - stx.logdet(stx.diag(d.copy(), stx.positive_definite)),
            stx.logdet(b - a @ a.H) - stx.logdet(b),
            ratio(stx.diag(d), u[:, :1]),
        ):
            assert (
                "logdet_ratio"
                not in stx.plan(q, limits=stx.Limits(max_dense_entries=1024)).explain()
            )


@pytest.mark.parametrize("bad", [-1.0, 0.0, np.nan])
def test_bad_base_is_never_cancelled(bad):
    with stx.use_backend("numpy"):
        d = np.ones(32) * 2
        d[0] = bad
        b = stx.diag(d, stx.positive_definite)
        q = stx.logdet(b)
        results = stx.results(
            (q - q, 0 * q, ratio(b, np.ones((32, 1))), stx.trace(stx.identity(3)))
        )
        for result in results[:-1]:
            assert result.status_name in ("UNRESOLVED", "VIOLATED") and np.isnan(result.value)
        assert results[-1].status_name == "OK"


def test_unresolved_rounding_and_invalid_update():
    with stx.use_backend("numpy"):
        b = stx.diag(np.ones(32) * 2, stx.positive_definite)
        for scale in [np.nan, 1e-15]:
            result = stx.results(ratio(b, np.full((32, 1), scale)))
            assert result.status_name in ("UNRESOLVED", "VIOLATED") and np.isnan(result.value)
        x = stx.diag(np.array([2.0, 3.0]))
        y = stx.diag(np.array([2.0, 3.0 + 1.0e-15]))
        same = stx.results(stx.trace(x) - stx.trace(x))
        assert same.status_name == "OK" and same.value == 0
        result = stx.results(stx.trace(x) - stx.trace(y))
        assert result.status_name == "UNRESOLVED" and np.isnan(result.value)


def test_estimators_keep_keys_and_measurements():
    with stx.use_backend("numpy"):
        b = stx.dense(np.array([[2.0, 0.25], [0.25, 1.5]]), stx.positive_definite)
        u = stx.dense(np.ones((2, 1)))
        x, y = (
            stx.logdet(a, method=stx.methods.SLQ(6, num_steps=2), key=np.array(i))
            for i, a in enumerate((b + u @ u.H, b))
        )
        assert "logdet_ratio" not in stx.plan(x - y).explain()
        left, right = stx.results((x, y))
        result = stx.results((x - y) / 2)
        np.testing.assert_allclose(result.value, (left.value - right.value) / 2)
        np.testing.assert_allclose(
            result.diagnostics.standard_error,
            [left.diagnostics.standard_error, right.diagnostics.standard_error],
        )


@pytest.mark.parametrize("loss", [False, True])
def test_dense_linearizations(loss):
    x = jnp.eye(6) * 2 + 0.1
    y = jnp.arange(6, dtype=x.dtype) / 10
    if not loss:
        y = y[:, None]

    def compute(x, y):
        q = gaussian(x, y) if loss else ratio(stx.dense(x, stx.positive_definite), y)
        return stx.compute(q)

    def reference(x, y):
        logdet = jnp.linalg.slogdet(x)[1]
        if loss:
            return (logdet + y @ jnp.linalg.solve(x, y)) / 2
        return jnp.linalg.slogdet(x + y @ y.T)[1] - logdet

    for f in (lambda g: jax.jvp(g, (x, y), (x, y)), lambda g: jax.grad(g, (0, 1))(x, y)):
        for actual, expected in zip(f(compute), f(reference), strict=True):
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=2e-6)


def test_joint_prices_only_selected_slot_but_all_gradients_work():
    @stx.compute(optimize="joint", argnums=(1,))
    def loss(d, y):
        b = stx.diag(d, stx.positive_definite)
        return 0.5 * (stx.logdet(b) + stx.quadratic_form(stx.inv(b), y))

    d = jnp.array([2.0, 3.0, 4.0])
    y = jnp.array([1.0, 2.0, 1.0])
    plan = loss.plan(d, y)
    assert plan.objective.selected == (1,)
    assert plan.joint_cost.total == plan.joint_cost.forward + plan.joint_cost.reverse
    assert int(plan.joint_cost.reverse.flops) > 0
    full = stx.plan(loss.build_queries(d, y), optimize="joint")
    assert int(plan.joint_cost.reverse.flops) < int(full.joint_cost.reverse.flops)
    gd, gy = jax.grad(loss, (0, 1))(d, y)
    np.testing.assert_allclose(gd, 0.5 * (1 / d - (y / d) ** 2), atol=1e-6)
    np.testing.assert_allclose(gy, y / d)


def test_dense_ratio_joint_reuse_and_domain():
    with stx.use_backend("numpy"):
        x = 2 * np.eye(8)
        u = np.full((8, 1), 0.25)

        def build(matrix):
            return ratio(stx.dense(matrix, stx.positive_definite), u)

        q = build(x)
        p = stx.plan(q, optimize="joint", wrt=(u,))
        assert p.joint_cost.selected == (1,)
        assert int(p.joint_cost.reverse.flops) > 0
        np.testing.assert_allclose(p(q), np.log1p(0.25))
        for corner in [
            np.array([[1.0, 1.0], [1.0, 1.0]]),
            np.array([[1.0, 2.0], [0.0, 1.0]]),
            -np.eye(2),
        ]:
            bad = x.copy()
            bad[:2, :2] = corner
            result = p.results(build(bad))
            assert result.status_name in ("UNRESOLVED", "VIOLATED") and np.isnan(result.value)


def test_ratio_separate_results_share_the_same_calls(tmp_path):
    with stx.use_backend("numpy"):
        d = np.linspace(1.0, 2.0, 32)
        b = stx.diag(d, stx.positive_definite)
        basis = stx.dense(np.ones((32, 1)))
        x, y = stx.logdet(b + basis @ basis.H), stx.logdet(b)
        tree = x, y, x - y
        plan = stx.plan(tree)
        assert "logdet_ratio" not in plan.explain()
        path = tmp_path / "expression.json"
        save_plan(plan, path)
        a, c, difference = load_plan(path)(tree)
        np.testing.assert_allclose(difference, a - c)


def test_ratio_respects_core_formation_cap():
    with stx.use_backend("numpy"):
        b = stx.diag(np.ones(32), stx.positive_definite)
        query = ratio(b, np.ones((32, 2)))
        with pytest.raises(stx.PlanningError):
            stx.plan(query, limits=stx.Limits(max_dense_entries=3))


def test_jax_ratio_multiple_roots_and_persistence(tmp_path):
    b = stx.dense(2 * jnp.eye(40), stx.positive_definite)
    query = ratio(b, jnp.ones((40, 1)))
    expected = np.log1p(20)
    np.testing.assert_allclose(stx.compute((query, stx.trace(b))), (expected, 80), rtol=1e-6)
    plan = stx.plan(query)
    assert "logdet_ratio" in plan.explain()
    path = tmp_path / "ratio.json"
    save_plan(plan, path)
    np.testing.assert_allclose(load_plan(path)(query), expected, rtol=1e-6)


def test_compiled_dense_expressions(autodiff_backend):
    array = autodiff_backend.array
    options = {} if autodiff_backend.name == "jax" else {"backend": "aot_eager", "fullgraph": True}
    x = array(2 * np.eye(6))
    y = array(np.ones(6))
    b = stx.dense(x, stx.positive_definite)
    for query, expected in (
        (gaussian(x, y), (6 * np.log(2) + 3) / 2),
        (2 * stx.logdet(b), 12 * np.log(2)),
        (ratio(b, y[:, None]), np.log1p(3)),
    ):
        execute = stx.plan(query).compile(**options)
        np.testing.assert_allclose(to_host_array(execute(query)), expected, rtol=1e-6)


def test_constants_must_survive_conversion_to_working_dtype():
    with stx.use_backend("numpy"):
        q = stx.trace(stx.diag(np.array([2e30], dtype=np.float32)))
        for expr in (q * 1e-50, q / 1e50, q * 1e-44):
            with pytest.raises(ValueError, match="finite normal"):
                stx.compute(expr)
        np.testing.assert_allclose(stx.compute(q * 1e-30), 2, rtol=1e-6)


def test_exact_zeros_and_gaussian_kl():
    with stx.use_backend("numpy"):
        a = stx.dense(np.eye(3), stx.positive_definite)
        b = stx.dense(np.eye(3), stx.positive_definite)
        for q in (
            stx.trace(a) - 3.0,
            stx.trace(stx.diag(np.array([2.0]))) + stx.trace(stx.diag(np.array([-2.0]))),
            stx.logdet(a) - stx.logdet(b),
            0.5 * (stx.trace(stx.inv(b) @ a) - 3 + stx.logdet(b) - stx.logdet(a)),
        ):
            result = stx.results(q)
            assert result.status_name == "OK" and result.value == 0


def test_gradient_at_zero_crossing():
    def centered(d):
        return stx.compute(stx.trace(stx.diag(d)) - 5.0)

    value, grad = jax.value_and_grad(centered)(jnp.array([2.0, 3.0]))
    assert value == 0
    np.testing.assert_array_equal(grad, [1, 1])


@pytest.mark.parametrize(("n", "rank", "reduced"), [(3, 1, True), (32, 4, False)])
def test_zero_and_lost_updates(n, rank, reduced):
    with stx.use_backend("numpy"):
        b = stx.diag(2 * np.ones(n), stx.positive_definite)
        q = ratio(b, np.zeros((n, rank)))
        p = stx.plan(q)
        assert ("logdet_ratio" in p.explain()) == reduced
        result = p.results(q)
        assert result.status_name == "OK" and result.value == 0
        lost = p.results(ratio(b, np.full((n, rank), 1e-15)))
        assert lost.status_name == "UNRESOLVED" and np.isnan(lost.value)
        invalid = stx.diag(np.zeros(n), stx.positive_definite)
        failed = p.results(ratio(invalid, np.zeros((n, rank))))
        assert failed.status_name in ("VIOLATED", "UNRESOLVED") and np.isnan(failed.value)


def test_reversed_logdet_difference_detects_lost_update():
    with stx.use_backend("numpy"):
        b = stx.diag(2 * np.ones(32), stx.positive_definite)

        def difference(scale):
            u = stx.dense(np.full((32, 1), scale))
            return stx.logdet(b) - stx.logdet(b + u @ u.H)

        plan = stx.plan(difference(1.0))
        np.testing.assert_allclose(plan(difference(1.0)), -np.log1p(16))
        zero = plan.results(difference(0.0))
        assert zero.status_name == "OK" and zero.value == 0
        lost = plan.results(difference(1e-15))
        assert lost.status_name == "UNRESOLVED" and np.isnan(lost.value)


def test_logdet_shares_eigh_and_checks_the_original_matrix():
    with stx.use_backend("numpy"):

        def queries(matrix):
            b = stx.dense(matrix, stx.positive_definite)
            q = stx.logdet(b)
            return q, q + 0, q + stx.trace(stx.expm(b))

        matrix = 2 * np.eye(4)
        *_, total = queries(matrix)
        p = stx.plan(total)
        ops = [ins.op for ins in p._program.body]
        assert ops.count("eigh") == 1 and "cholesky" not in ops
        np.testing.assert_allclose(p(total), 4 * (np.log(2) + np.exp(2)))
        asymmetric = matrix.copy()
        asymmetric[0, 1] = 1
        for bad in (asymmetric, -matrix, np.ones_like(matrix)):
            for q in queries(bad):
                result = stx.results(q)
                assert result.status_name in ("VIOLATED", "UNRESOLVED") and np.isnan(result.value)
