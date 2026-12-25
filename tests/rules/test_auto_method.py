from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases

import structax as stx
from structax.kernels import streams

no_form = stx.Limits(max_dense_entries=0)

a = np.array([[2.0, 0.3], [0.3, 4.0]])

b = np.array([[3.0, 0.5], [0.5, 2.0]])

c = np.array([[3.0, -0.9], [-0.9, 2.0]])

rhs = np.array([1.0, -2.0, 3.0, 0.5])


def kron_sum(a, b, c, *, extra):
    left, middle, right = (stx.dense(x, stx.positive_definite) for x in (a, b, c))
    pair = stx.kron(left, middle) + stx.kron(middle, right)
    return pair + stx.kron(right, left) if extra else pair


def dense_sum(a, b, c, *, extra, kron=np.kron):
    pair = kron(a, b) + kron(b, c)
    return pair + kron(c, a) if extra else pair


def linear(matrix, *properties):
    return stx.linear(lambda x, m: m @ x, matrix.shape, matrix.dtype, *properties, inputs=(matrix,))


@pytest.mark.parametrize(
    "settings",
    [
        {"rtol": -1.0},
        {"atol": float("nan")},
        {"max_iterations": 0},
        {"num_probes": 0},
        {"num_steps": 1.5},
        {"restart": 0},
        {"preconditioner": "unknown"},
    ],
)
def test_policy_validates_settings(settings):
    with pytest.raises(ValueError, match=next(iter(settings))):
        stx.methods.Auto(**settings)


def test_structured_exact_solve_wins_and_can_be_factored():
    operator = kron_sum(a, b, c, extra=False)
    method = stx.methods.Auto(rtol=1e-4)
    query = stx.solve(operator, rhs, method=method)
    plan = stx.plan(query, limits=no_form)
    assert plan.exact is True
    assert plan.methods == ()
    assert "separate_axes" in stx.explain(query, limits=no_form)
    assert stx.cost(query, limits=no_form) == plan.cost()
    answer = plan.results(query)
    expected = np.linalg.solve(dense_sum(a, b, c, extra=False), rhs)
    assert answer.ok
    np.testing.assert_allclose(answer.value, expected, atol=1e-15, rtol=1e-14)

    factored = stx.factor(operator, for_queries=partial(stx.solve, method=method), limits=no_form)
    np.testing.assert_allclose(
        stx.compute(stx.solve(factored, rhs), limits=no_form), expected, rtol=1e-14
    )


@pytest.mark.parametrize(
    ("tail_property", "factory"),
    [(stx.positive_semidefinite, "leading_terms"), (stx.positive_definite, "nearest_kronecker")],
)
def test_opt_in_cg_uses_automatic_preconditioner_and_reports_it(tail_property, factory):
    # All three terms tie structurally when they have the same declared properties.
    first = stx.kron(stx.dense(a, stx.positive_definite), stx.dense(b, stx.positive_definite))
    left, middle, right = (stx.dense(x, tail_property) for x in (a, b, c))
    operator = first + stx.kron(middle, right) + stx.kron(right, left)
    with pytest.raises(stx.PlanningError, match=r"method=stx.methods.CG\(\)"):
        stx.plan(stx.solve(operator, rhs), limits=no_form)

    method = stx.methods.Auto(rtol=1e-6)
    query = stx.solve(operator, rhs, method=method)
    rules = stx.api.default_rules.without("jacobi")
    plan = stx.plan(query, rules=rules, limits=no_form)
    assert plan.exact is False
    assert plan.methods == (stx.methods.CG,)
    explained = plan.explain()
    assert "conjugate_gradients" in explained
    assert "stx.methods.CG(rtol=1e-06)" in explained
    assert f"preconditioner: Kronecker ({factory})" in explained
    with stx.api.record_plans() as report:
        answer = stx.results(query, rules=rules, limits=no_form)
    assert report.plans == (plan,)
    assert answer.ok
    assert np.isfinite(answer.diagnostics.iterations)
    residual = dense_sum(a, b, c, extra=True) @ answer.value - rhs
    assert np.linalg.norm(residual) <= method.rtol * np.linalg.norm(rhs)


def test_general_sparse_solve_uses_gmres():
    matrix = np.array([[4.0, 1.0, 0.0], [0.0, 3.0, -0.5], [2.0, 0.0, 2.5]])
    rows, columns = matrix.nonzero()
    operator = stx.sparse(matrix[rows, columns], rows, columns, matrix.shape)
    query = stx.solve(operator, rhs[:3], method=stx.methods.Auto(rtol=1e-10, restart=3))
    plan = stx.plan(query, limits=no_form)
    assert plan.methods == (stx.methods.GMRES,)
    answer = plan.results(query)
    assert answer.ok
    np.testing.assert_allclose(answer.value, np.linalg.solve(matrix, rhs[:3]), rtol=1e-10)


def test_iteration_failure_keeps_status_and_masks_the_value():
    operator = kron_sum(a, b, c, extra=True)
    policy = stx.methods.Auto(rtol=1e-10, max_iterations=1, preconditioner=None)
    answer = stx.results(stx.solve(operator, rhs, method=policy), limits=no_form)
    assert answer.status == stx.Status.NOT_CONVERGED
    assert np.isnan(answer.value).all()


def test_rectangular_least_squares_uses_lsmr():
    matrix = np.array([[2.0, 0.5], [0.2, 1.0], [1.0, 0.4], [-1.0, 1.0]])
    query = stx.lstsq(linear(matrix), rhs, method=stx.methods.Auto(rtol=1e-10))
    plan = stx.plan(query, limits=no_form)
    assert plan.methods == (stx.methods.LSMR,)
    answer = plan.results(query)
    assert answer.ok
    np.testing.assert_allclose(
        answer.value, np.linalg.lstsq(matrix, rhs, rcond=None)[0], rtol=1e-10
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "query,estimator", [(stx.trace, stx.methods.HutchPP), (stx.diagonal, stx.methods.Hutchinson)]
)
def test_keyed_estimators_select_a_nested_solve_and_report_standard_error(query, estimator):
    operator = stx.inv(kron_sum(a, b, c, extra=True))
    policy = stx.methods.Auto(num_probes=12, rtol=1e-10)

    def estimate(key):
        return query(operator, method=policy, key=key)

    key = jax.random.key(21)
    plan = stx.plan(estimate(key), limits=no_form)
    assert plan.methods == (estimator, stx.methods.CG)
    first = plan.results(estimate(key))
    second = plan(estimate(jax.random.key(21)))
    expected = stx.results(
        query(operator, method=estimator(12, inner_method=policy), key=key),
        limits=no_form,
    )
    assert first.ok
    assert np.all(np.isfinite(first.diagnostics.standard_error))
    np.testing.assert_array_equal(first.value, second)
    np.testing.assert_array_equal(first.value, expected.value)
    np.testing.assert_array_equal(
        first.diagnostics.standard_error, expected.diagnostics.standard_error
    )
    assert first.value.shape == first.diagnostics.standard_error.shape


def test_small_trace_probe_budget_uses_hutchinson():
    operator = stx.inv(kron_sum(a, b, c, extra=True))
    query = stx.trace(operator, method=stx.methods.Auto(num_probes=2), key=jax.random.key(3))
    assert stx.plan(query, limits=no_form).methods == (stx.methods.Hutchinson, stx.methods.CG)


@pytest.mark.parametrize("query", [stx.trace, stx.diagonal, stx.logdet])
def test_missing_key_is_actionable_when_exact_planning_fails(query):
    operator = kron_sum(a, b, c, extra=True)
    if query is not stx.logdet:
        operator = stx.inv(operator)
    with pytest.raises(stx.PlanningError, match=r"pass key=\.\.\. for .*approximate") as caught:
        stx.plan(query(operator, method=stx.methods.Auto()), limits=no_form)
    assert any(option.startswith("pass key=") for option in caught.value.options)


def test_exact_trace_needs_no_key():
    query = stx.trace(stx.diag(a.diagonal()), method=stx.methods.Auto())
    plan = stx.plan(query, limits=no_form)
    assert plan.exact
    np.testing.assert_allclose(plan(query), np.trace(a))


def test_memory_cap_selects_the_cheapest_feasible_method():
    matrix = np.diag(np.arange(1.0, 41.0)) + np.ones((40, 40))
    operator = linear(matrix)
    query = stx.trace(operator, method=stx.methods.Auto(num_probes=6), key=jax.random.key(17))
    approximate = stx.plan(query, limits=no_form)
    assert approximate.methods == (stx.methods.HutchPP,)

    exact = stx.plan(stx.trace(operator), limits=no_form)
    memory = int(exact._program.work.stored_entries)
    assert approximate._program.work.stored_entries > memory
    assert approximate._program.work.flops < exact._program.work.flops
    constrained = stx.plan(query, limits=stx.Limits(max_dense_entries=0, max_stored_entries=memory))
    assert constrained.exact
    np.testing.assert_allclose(constrained(query), np.trace(matrix))


def test_joint_solve_and_log_determinants_use_cg_and_slq():
    operator = kron_sum(a, b, c, extra=True)
    policy = stx.methods.Auto(num_probes=32)
    key = jax.random.key(43)
    queries = (
        stx.solve(operator, rhs, method=policy),
        stx.logdet(operator, method=policy, key=key),
        stx.logabsdet(operator, method=policy, key=key),
        stx.slogdet(operator, method=policy, key=key),
    )
    plan = stx.plan(queries, limits=no_form)
    assert plan.methods == (stx.methods.CG, stx.methods.SLQ)
    assert "logdet_slq" in plan.explain()
    assert "stx.methods.SLQ(num_probes=32" in plan.explain()
    solution, logdet, magnitude, signed = stx.results(queries, limits=no_form)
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
    repeated = stx.compute(
        stx.logdet(operator, method=policy, key=jax.random.key(43)), limits=no_form
    )
    np.testing.assert_array_equal(logdet.value, repeated)
    assert abs(logdet.value - np.linalg.slogdet(dense)[1]) <= 5 * logdet.diagnostics.standard_error


def test_auto_lanczos_uses_the_iteration_budget_not_the_slq_width():
    entries = np.arange(1.0, 61.0)
    operator = linear(np.diag(entries), stx.hermitian)
    for policy in (stx.methods.Auto(), stx.methods.Auto(max_iterations=200, num_steps=2)):
        query = stx.eigvals(operator, k=2, method=policy, key=jax.random.key(19))
        result = stx.results(query, limits=no_form)
        assert result.status == stx.Status.OK
        np.testing.assert_allclose(result.value, entries[:-3:-1], rtol=1e-10)


def test_eigenvalue_candidates_and_exact_full_spectrum():
    entries = np.array([8.0, 5.0, 3.0, 1.0])
    exact = stx.eigvals(stx.diag(entries, stx.hermitian), method=stx.methods.Auto())
    plan = stx.plan(exact, limits=no_form)
    assert plan.exact
    np.testing.assert_allclose(plan(exact), entries[::-1])

    operator = linear(np.diag(entries), stx.hermitian)
    key = jax.random.key(19)
    query = stx.eigvals(operator, k=2, method=stx.methods.Auto(), key=key)
    plan = stx.plan(query, limits=no_form)
    assert plan.methods in ((stx.methods.Lanczos,), (stx.methods.LOBPCG,))
    assert {step.rule.method for step in plan._graph.candidates[plan._graph.roots[0][0]]} == {
        stx.methods.Lanczos,
        stx.methods.LOBPCG,
    }
    answer = plan.results(query)
    assert answer.ok
    np.testing.assert_allclose(answer.value, entries[:2], rtol=1e-6)


@pytest.mark.slow
@pytest.mark.parametrize("extra", [False, True])
def test_solve_survives_jit_grad_and_jvp(extra):
    matrix, left, right, vector = map(jnp.asarray, (a, b, c, rhs))
    direction = jnp.array([[1.0, -0.3], [-0.3, 2.0]])
    method = stx.methods.Auto(rtol=1e-10)

    def solve(x):
        operator = kron_sum(x, left, right, extra=extra)
        return jnp.sum(stx.compute(stx.solve(operator, vector, method=method), limits=no_form))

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
    method = stx.methods.Auto(rtol=1e-10, num_probes=12)
    direction = jnp.array([[2.0, -0.1], [-0.1, 1.0]])

    def value(x):
        operator = kron_sum(x, left, right, extra=True)
        query = stx.logdet(operator, method=method, key=key)
        return stx.compute(query, limits=no_form)

    z = jax.random.rademacher(
        jax.random.fold_in(key, streams.SLQ), (4, method.num_probes), dtype=matrix.dtype
    )
    variation = jnp.kron(direction, left) + jnp.kron(right, direction)
    dense = dense_sum(matrix, left, right, extra=True, kron=jnp.kron)
    expected = jnp.mean(jnp.sum(z * jnp.linalg.solve(dense, variation @ z), axis=0))
    tangent = jax.jvp(value, (matrix,), (direction,))[1]
    cotangent = jnp.vdot(jax.grad(value)(matrix), direction)
    np.testing.assert_allclose(tangent, expected, atol=1e-11)
    np.testing.assert_allclose(cotangent, expected, atol=1e-11)


@pytest.mark.torch
@pytest.mark.parametrize("extra", [False, True])
def test_pytorch_executes_exact_and_approximate_choices(extra):
    torch = pytest.importorskip("torch")
    left, middle, right, vector = map(torch.as_tensor, (a, b, c, rhs))
    operator = kron_sum(left, middle, right, extra=extra)
    query = stx.solve(operator, vector, method=stx.methods.Auto(rtol=1e-8))
    plan = stx.plan(query, limits=no_form)
    assert plan.exact is (not extra)
    answer = plan.results(query)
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
        operator = stx.diag(d, stx.positive_definite)
        method = stx.methods.CG.from_spectrum(operator, (1, 4), rtol=rtol)
        return stx.solve(operator, b, method=method)

    q = query(entries, rhs)
    # 2√κ qᵏ = 4 (1/3)ᵏ first meets 1e-6 at k=14.
    assert q.method == stx.methods.CG(rtol=rtol, max_iterations=14, preconditioner=None)
    plan = stx.plan(q, limits=no_form)
    assert plan is stx.plan(query(entries[::-1], -rhs), limits=no_form)
    answer = plan.results(q)
    assert answer.ok and answer.diagnostics.iterations <= 14
    assert np.linalg.norm(entries * answer.value - rhs) <= rtol * np.linalg.norm(rhs)

    def loss(b):
        return stx.compute(query(entries, b), limits=no_form).sum()

    np.testing.assert_allclose(jax.jit(jax.grad(loss))(rhs), 1 / entries, atol=2e-6)


def test_cg_spectral_bound_rejects_insufficient_budget_and_checks_actual_residual():
    entries = jnp.arange(1.0, 31.0)
    operator = stx.diag(entries, stx.positive_definite)
    with pytest.raises(ValueError, match="a priori.*14.*max_iterations=13"):
        stx.methods.CG.from_spectrum(operator, (1, 4), rtol=1e-6, max_iterations=13)
    # An incorrect spectral promise produces an optimistic budget, then the
    # solve checks the original matrix and refuses to report convergence.
    method = stx.methods.CG.from_spectrum(operator, (1, 1), rtol=1e-6)
    answer = stx.results(
        stx.solve(operator, jnp.ones_like(entries), method=method),
        limits=no_form,
    )
    assert method.max_iterations == 1
    assert answer.status == stx.Status.NOT_CONVERGED and np.isnan(answer.value).all()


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
    assert (
        stx.methods.CG.from_spectrum(stx.identity(10), interval, rtol=rtol).max_iterations == steps
    )


@pytest.mark.parametrize("interval", [(0, 2), (3, 2), (1, np.inf), (np.nan, 1)])
def test_cg_spectral_budget_requires_positive_finite_bounds(interval):
    with pytest.raises(ValueError, match="spectral interval"):
        stx.methods.CG.from_spectrum(stx.identity(10), interval, rtol=0.1)


def test_slq_standard_error_excludes_quadrature_bias():
    operator = stx.diag(jnp.array([1.0, 9.0]), stx.positive_definite)
    query = stx.logdet(
        operator, method=stx.methods.SLQ(num_probes=32, num_steps=1), key=jax.random.key(0)
    )
    answer = stx.results(query)
    # Every sign probe has Rayleigh quotient 5. Additional probes cannot
    # resolve the quadrature bias of the one-step Lanczos approximation.
    assert answer.ok
    np.testing.assert_allclose(answer.value, 2 * np.log(5.0))
    assert answer.diagnostics.standard_error < 1e-14
    assert abs(answer.value - np.log(9.0)) > 1.0


@pytest.mark.parametrize(
    *representative_cases(
        (
            "query,estimator",
            [(stx.trace, stx.methods.HutchPP), (stx.diagonal, stx.methods.Hutchinson)],
        )
    )
)
def test_keyed_estimators_select_a_nested_solve_and_report_standard_error_smoke(query, estimator):
    test_keyed_estimators_select_a_nested_solve_and_report_standard_error(query, estimator)


@pytest.mark.parametrize(*representative_cases(("extra", [False, True])))
def test_solve_survives_jit_grad_and_jvp_smoke(extra):
    test_solve_survives_jit_grad_and_jvp(extra)
