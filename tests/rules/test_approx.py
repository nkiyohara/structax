from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases

import structax as sx

jax.config.update("jax_enable_x64", True)

no_form = sx.Limits(form=0)

a = np.array([[2.0, 0.3], [0.3, 4.0]])

b = np.array([[3.0, 0.5], [0.5, 2.0]])

c = np.array([[3.0, -0.9], [-0.9, 2.0]])

rhs = np.array([1.0, -2.0, 3.0, 0.5])


def kron_sum(a, b, c, *, extra):
    left, middle, right = (sx.dense(x, sx.positive_definite) for x in (a, b, c))
    pair = sx.kron(left, middle) + sx.kron(middle, right)
    return pair + sx.kron(right, left) if extra else pair


def dense_sum(a, b, c, *, extra, kron=np.kron):
    pair = kron(a, b) + kron(b, c)
    return pair + kron(c, a) if extra else pair


def linear(matrix, *properties):
    return sx.linear(lambda x, m: m @ x, matrix.shape, matrix.dtype, *properties, inputs=(matrix,))


@pytest.mark.parametrize(
    "settings",
    [
        {"rtol": -1.0},
        {"atol": float("nan")},
        {"max_iterations": 0},
        {"probes": 0},
        {"steps": 1.5},
        {"restart": 0},
        {"preconditioner": "unknown"},
    ],
)
def test_policy_validates_settings(settings):
    with pytest.raises(ValueError, match=next(iter(settings))):
        sx.Approx(**settings)


def test_structured_exact_solve_wins_and_can_be_factored():
    operator = kron_sum(a, b, c, extra=False)
    method = sx.Approx(rtol=1e-4)
    query = sx.solve(operator, rhs, method=method)
    plan = sx.plan(query, limits=no_form)
    assert plan.exact is True
    assert plan.methods == ()
    assert "separate_axes" in sx.explain(query, limits=no_form)
    assert sx.cost(query, limits=no_form) == plan.cost()
    answer = plan(query)
    expected = np.linalg.solve(dense_sum(a, b, c, extra=False), rhs)
    assert answer.ok
    np.testing.assert_allclose(answer.value, expected, atol=1e-15, rtol=1e-14)

    factored = sx.factor(operator, serve=partial(sx.solve, method=method), limits=no_form)
    np.testing.assert_allclose(
        sx.compute(sx.solve(factored, rhs), limits=no_form).value, expected, rtol=1e-14
    )


def test_opt_in_cg_uses_automatic_preconditioner_and_reports_it():
    operator = kron_sum(a, b, c, extra=True)
    with pytest.raises(sx.PlanningError, match=r"method=sx.CG\(\)"):
        sx.plan(sx.solve(operator, rhs), limits=no_form)

    method = sx.Approx(rtol=1e-6)
    query = sx.solve(operator, rhs, method=method)
    plan = sx.plan(query, limits=no_form)
    assert plan.exact is False
    assert plan.methods == (sx.CG,)
    explained = plan.explain()
    assert "conjugate_gradients" in explained
    assert "sx.CG(rtol=1e-06)" in explained
    assert "preconditioner: Kronecker (leading_terms)" in explained
    with sx.inspect() as report:
        answer = sx.compute(query, limits=no_form)
    assert report.plans == (plan,)
    assert answer.ok
    assert np.isfinite(answer.diagnostics.iterations)
    residual = dense_sum(a, b, c, extra=True) @ answer.value - rhs
    assert np.linalg.norm(residual) <= method.rtol * np.linalg.norm(rhs)


def test_general_sparse_solve_uses_gmres():
    matrix = np.array([[4.0, 1.0, 0.0], [0.0, 3.0, -0.5], [2.0, 0.0, 2.5]])
    rows, columns = matrix.nonzero()
    operator = sx.sparse(matrix[rows, columns], rows, columns, matrix.shape)
    query = sx.solve(operator, rhs[:3], method=sx.Approx(rtol=1e-10, restart=3))
    plan = sx.plan(query, limits=no_form)
    assert plan.methods == (sx.GMRES,)
    answer = plan(query)
    assert answer.ok
    np.testing.assert_allclose(answer.value, np.linalg.solve(matrix, rhs[:3]), rtol=1e-10)


def test_iteration_failure_keeps_status_and_masks_the_value():
    operator = kron_sum(a, b, c, extra=True)
    policy = sx.Approx(rtol=1e-10, max_iterations=1, preconditioner=None)
    answer = sx.compute(sx.solve(operator, rhs, method=policy), limits=no_form)
    assert answer.status == sx.Status.NOT_CONVERGED
    assert np.isnan(answer.value).all()


def test_rectangular_least_squares_uses_lsmr():
    matrix = np.array([[2.0, 0.5], [0.2, 1.0], [1.0, 0.4], [-1.0, 1.0]])
    query = sx.lstsq(linear(matrix), rhs, method=sx.Approx(rtol=1e-10))
    plan = sx.plan(query, limits=no_form)
    assert plan.methods == (sx.LSMR,)
    answer = plan(query)
    assert answer.ok
    np.testing.assert_allclose(
        answer.value, np.linalg.lstsq(matrix, rhs, rcond=None)[0], rtol=1e-10
    )


@pytest.mark.slow
@pytest.mark.parametrize("query,estimator", [(sx.trace, sx.HutchPP), (sx.diagonal, sx.Hutchinson)])
def test_keyed_estimators_select_a_nested_solve_and_report_standard_error(query, estimator):
    operator = sx.inv(kron_sum(a, b, c, extra=True))
    policy = sx.Approx(probes=12, rtol=1e-10)

    def estimate(key):
        return query(operator, method=policy, key=key)

    key = jax.random.key(21)
    plan = sx.plan(estimate(key), limits=no_form)
    assert plan.methods == (estimator, sx.CG)
    first = plan(estimate(key))
    second = plan(estimate(jax.random.key(21)))
    expected = sx.compute(
        query(operator, method=estimator(12, solve=policy), key=key), limits=no_form
    )
    assert first.ok
    assert np.all(np.isfinite(first.diagnostics.standard_error))
    np.testing.assert_array_equal(first.value, second.value)
    np.testing.assert_array_equal(first.value, expected.value)
    np.testing.assert_array_equal(
        first.diagnostics.standard_error, expected.diagnostics.standard_error
    )
    assert first.value.shape == first.diagnostics.standard_error.shape


def test_small_trace_probe_budget_uses_hutchinson():
    operator = sx.inv(kron_sum(a, b, c, extra=True))
    query = sx.trace(operator, method=sx.Approx(probes=2), key=jax.random.key(3))
    assert sx.plan(query, limits=no_form).methods == (sx.Hutchinson, sx.CG)


@pytest.mark.parametrize("query", [sx.trace, sx.diagonal, sx.logdet])
def test_missing_key_is_actionable_when_exact_planning_fails(query):
    operator = kron_sum(a, b, c, extra=True)
    if query is not sx.logdet:
        operator = sx.inv(operator)
    with pytest.raises(sx.PlanningError, match=r"pass key=\.\.\. for .*approximate") as caught:
        sx.plan(query(operator, method=sx.Approx()), limits=no_form)
    assert any(option.startswith("pass key=") for option in caught.value.options)


def test_exact_trace_needs_no_key():
    query = sx.trace(sx.diag(a.diagonal()), method=sx.Approx())
    plan = sx.plan(query, limits=no_form)
    assert plan.exact
    np.testing.assert_allclose(plan(query).value, np.trace(a))


def test_memory_cap_selects_the_cheapest_feasible_method():
    matrix = np.diag(np.arange(1.0, 41.0)) + np.ones((40, 40))
    operator = linear(matrix)
    query = sx.trace(operator, method=sx.Approx(probes=6), key=jax.random.key(17))
    approximate = sx.plan(query, limits=no_form)
    assert approximate.methods == (sx.HutchPP,)

    exact = sx.plan(sx.trace(operator), limits=no_form)
    memory = int(exact.program.work.memory)
    assert approximate.program.work.memory > memory
    assert approximate.program.work.flops < exact.program.work.flops
    constrained = sx.plan(query, limits=sx.Limits(form=0, memory=memory))
    assert constrained.exact
    np.testing.assert_allclose(constrained(query).value, np.trace(matrix))


def test_joint_solve_and_log_determinants_use_cg_and_slq():
    operator = kron_sum(a, b, c, extra=True)
    policy = sx.Approx(probes=32)
    key = jax.random.key(43)
    queries = (
        sx.solve(operator, rhs, method=policy),
        sx.logdet(operator, method=policy, key=key),
        sx.logabsdet(operator, method=policy, key=key),
        sx.slogdet(operator, method=policy, key=key),
    )
    plan = sx.plan(queries, limits=no_form)
    assert plan.methods == (sx.CG, sx.SLQ)
    assert "logdet_slq" in plan.explain()
    assert "sx.SLQ(probes=32" in plan.explain()
    solution, logdet, magnitude, signed = sx.compute(queries, limits=no_form)
    assert all(answer.ok for answer in (solution, logdet, magnitude, signed))
    phase, signed_magnitude = signed.value
    dense = dense_sum(a, b, c, extra=True)
    assert phase == 1
    np.testing.assert_allclose(solution.value, np.linalg.solve(dense, rhs), rtol=policy.rtol)
    np.testing.assert_array_equal(logdet.value, magnitude.value)
    np.testing.assert_array_equal(logdet.value, signed_magnitude)
    np.testing.assert_array_equal(
        logdet.diagnostics.standard_error, signed.diagnostics.standard_error
    )
    repeated = sx.compute(
        sx.logdet(operator, method=policy, key=jax.random.key(43)), limits=no_form
    )
    np.testing.assert_array_equal(logdet.value, repeated.value)
    assert abs(logdet.value - np.linalg.slogdet(dense)[1]) <= 5 * logdet.diagnostics.standard_error


def test_eigenvalue_candidates_and_exact_full_spectrum():
    entries = np.array([8.0, 5.0, 3.0, 1.0])
    exact = sx.eigvals(sx.diag(entries, sx.hermitian), method=sx.Approx())
    plan = sx.plan(exact, limits=no_form)
    assert plan.exact
    np.testing.assert_allclose(plan(exact).value, entries[::-1])

    operator = linear(np.diag(entries), sx.hermitian)
    key = jax.random.key(19)
    query = sx.eigvals(operator, k=2, method=sx.Approx(), key=key)
    plan = sx.plan(query, limits=no_form)
    assert plan.methods in ((sx.Lanczos,), (sx.LOBPCG,))
    assert {step.rule.method for step in plan.graph.candidates[plan.graph.roots[0][0]]} == {
        sx.Lanczos,
        sx.LOBPCG,
    }
    answer = plan(query)
    assert answer.ok
    np.testing.assert_allclose(answer.value, entries[:2], rtol=1e-6)


@pytest.mark.slow
@pytest.mark.parametrize("extra", [False, True])
def test_solve_survives_jit_grad_and_jvp(extra):
    matrix, left, right, vector = map(jnp.asarray, (a, b, c, rhs))
    direction = jnp.array([[1.0, -0.3], [-0.3, 2.0]])
    method = sx.Approx(rtol=1e-10)

    def solve(x):
        operator = kron_sum(x, left, right, extra=extra)
        return jnp.sum(sx.compute(sx.solve(operator, vector, method=method), limits=no_form).value)

    def reference(x):
        dense = dense_sum(x, left, right, extra=extra, kron=jnp.kron)
        return jnp.sum(jnp.linalg.solve(dense, vector))

    got_value, got_tangent = jax.jvp(jax.jit(solve), (matrix,), (direction,))
    expected_value, expected_tangent = jax.jvp(reference, (matrix,), (direction,))
    np.testing.assert_allclose(got_value, expected_value, atol=1e-11)
    np.testing.assert_allclose(got_tangent, expected_tangent, atol=1e-11)
    np.testing.assert_allclose(jax.grad(solve)(matrix), jax.grad(reference)(matrix), atol=1e-11)


def test_slq_derivatives_estimate_the_exact_derivative_on_the_same_probes():
    matrix, left, right = map(jnp.asarray, (a, b, c))
    key = jax.random.key(11)
    method = sx.Approx(rtol=1e-10, probes=12)
    direction = jnp.array([[2.0, -0.1], [-0.1, 1.0]])

    def value(x):
        operator = kron_sum(x, left, right, extra=True)
        query = sx.logdet(operator, method=method, key=key)
        return sx.compute(query, limits=no_form).value

    z = jax.random.rademacher(key, (4, method.probes), dtype=matrix.dtype)
    variation = jnp.kron(direction, left) + jnp.kron(right, direction)
    dense = dense_sum(matrix, left, right, extra=True, kron=jnp.kron)
    expected = jnp.mean(jnp.sum(z * jnp.linalg.solve(dense, variation @ z), axis=0))
    tangent = jax.jvp(value, (matrix,), (direction,))[1]
    cotangent = jnp.vdot(jax.grad(value)(matrix), direction)
    np.testing.assert_allclose(tangent, expected, atol=1e-11)
    np.testing.assert_allclose(cotangent, expected, atol=1e-11)


@pytest.mark.parametrize("extra", [False, True])
def test_pytorch_executes_exact_and_approximate_choices(extra):
    torch = pytest.importorskip("torch")
    left, middle, right, vector = map(torch.as_tensor, (a, b, c, rhs))
    operator = kron_sum(left, middle, right, extra=extra)
    query = sx.solve(operator, vector, method=sx.Approx(rtol=1e-8))
    plan = sx.plan(query, limits=no_form)
    assert plan.exact is (not extra)
    answer = plan(query)
    assert answer.ok
    expected = torch.linalg.solve(
        dense_sum(left, middle, right, extra=extra, kron=torch.kron), vector
    )
    torch.testing.assert_close(answer.value, expected, rtol=1e-8, atol=1e-12)


def test_cg_budget_from_spectrum_satisfies_relative_residual_and_reuses_plan():
    entries = jnp.linspace(1.0, 4.0, 30)
    rhs = jnp.ones(30)
    rtol = 1e-6

    def query(d, b):
        operator = sx.diag(d, sx.positive_definite)
        method = sx.CG.from_spectrum(operator, (1, 4), rtol=rtol)
        return sx.solve(operator, b, method=method)

    q = query(entries, rhs)
    # 2√κ qᵏ = 4 (1/3)ᵏ first meets 1e-6 at k=14.
    assert q.method == sx.CG(rtol=rtol, max_iterations=14, preconditioner=None)
    plan = sx.plan(q, limits=no_form)
    assert plan is sx.plan(query(entries[::-1], -rhs), limits=no_form)
    answer = plan(q)
    assert answer.ok and answer.diagnostics.iterations <= 14
    assert np.linalg.norm(entries * answer.value - rhs) <= rtol * np.linalg.norm(rhs)

    def loss(b):
        return sx.compute(query(entries, b), limits=no_form).value.sum()

    np.testing.assert_allclose(jax.jit(jax.grad(loss))(rhs), 1 / entries, atol=2e-6)


def test_cg_spectral_bound_rejects_insufficient_budget_and_checks_actual_residual():
    entries = jnp.arange(1.0, 31.0)
    operator = sx.diag(entries, sx.positive_definite)
    with pytest.raises(ValueError, match="a priori.*14.*max_iterations=13"):
        sx.CG.from_spectrum(operator, (1, 4), rtol=1e-6, max_iterations=13)
    # An incorrect spectral promise produces an optimistic budget, then the
    # solve checks the original matrix and refuses to report convergence.
    method = sx.CG.from_spectrum(operator, (1, 1), rtol=1e-6)
    answer = sx.compute(sx.solve(operator, jnp.ones_like(entries), method=method), limits=no_form)
    assert method.max_iterations == 1
    assert answer.status == sx.Status.NOT_CONVERGED and np.isnan(answer.value).all()


@pytest.mark.parametrize(
    "interval,rtol,steps",
    [
        ((1.0, np.nextafter(1.0, 2.0)), 1e-14, 1),
        ((1e-320, 1e308), 1e-6, 10),
        ((2**55, 2**55 + 1), 1e-14, 1),
        # The binary float 4/9 is just below the two-step bound.
        ((1, 4), 4 / 9, 3),
        ((1, 4), 0, 10),
        ((2, 2), 0, 1),
        ((1, 4), 1, 0),
    ],
)
def test_cg_spectral_budget_including_exact_arithmetic_termination(interval, rtol, steps):
    assert sx.CG.from_spectrum(sx.identity(10), interval, rtol=rtol).max_iterations == steps


@pytest.mark.parametrize("interval", [(0, 2), (3, 2), (1, np.inf), (np.nan, 1)])
def test_cg_spectral_budget_requires_positive_finite_bounds(interval):
    with pytest.raises(ValueError, match="spectral interval"):
        sx.CG.from_spectrum(sx.identity(10), interval, rtol=0.1)


def test_slq_standard_error_excludes_quadrature_bias():
    operator = sx.diag(jnp.array([1.0, 9.0]), sx.positive_definite)
    query = sx.logdet(operator, method=sx.SLQ(probes=32, steps=1), key=jax.random.key(0))
    answer = sx.compute(query)
    # Every sign probe has Rayleigh quotient 5. Additional probes cannot
    # resolve the quadrature bias of the one-step Lanczos approximation.
    assert answer.ok
    np.testing.assert_allclose(answer.value, 2 * np.log(5.0))
    assert answer.diagnostics.standard_error < 1e-14
    assert abs(answer.value - np.log(9.0)) > 1.0


@pytest.mark.parametrize(
    *representative_cases(
        ("query,estimator", [(sx.trace, sx.HutchPP), (sx.diagonal, sx.Hutchinson)])
    )
)
def test_keyed_estimators_select_a_nested_solve_and_report_standard_error_smoke(query, estimator):
    test_keyed_estimators_select_a_nested_solve_and_report_standard_error(query, estimator)


@pytest.mark.parametrize(*representative_cases(("extra", [False, True])))
def test_solve_survives_jit_grad_and_jvp_smoke(extra):
    test_solve_survives_jit_grad_and_jvp(extra)
