"""Square-root Lyapunov solvers, affine optimal control, and conditioned trajectories."""

from math import factorial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import block_diag, solve_continuous_lyapunov, solve_discrete_lyapunov

import structax as stx
from structax.riccati import finite_horizon_lqr, solve_lyapunov_factor
from structax.state_space import LinearGaussianStateSpace


def arrays(backend):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        return torch.as_tensor
    return jnp.asarray if backend == "jax" else np.asarray


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("continuous", [True, False])
def test_complex_square_root_and_implicit_derivatives(backend, continuous):
    array = arrays(backend)
    a = np.array([[-0.6 + 0.1j, 0.25], [-0.12j, -0.5 - 0.2j]])
    b = np.array([[0.2j], [1.0]])
    da = np.array([[0.1, 0.07j], [-0.2j, 0.3]])
    db = np.array([[0.3], [0.1j]])
    solve = solve_continuous_lyapunov if continuous else solve_discrete_lyapunov

    def expected(a, b):
        p = solve(a, (-1 if continuous else 1) * b @ b.conj().T)
        return np.linalg.cholesky(p)

    with stx.use_backend(backend):
        a0, b0 = array(a), array(b)

        def run(a, b):
            return solve_lyapunov_factor.results(stx.dense(a), b, continuous=continuous)

        result = run(a0, b0)
        assert result.ok
        np.testing.assert_allclose(result.value, expected(a, b), atol=5e-14)
        assert float(result.diagnostics.residual_norm) < 5e-14
        step = 1e-5
        fd = (expected(a + step * da, b + step * db) - expected(a - step * da, b - step * db)) / (
            2 * step
        )
        if backend == "jax":
            fn = jax.jit(lambda a, b: run(a, b).value)
            _, dz = jax.jvp(fn, (a0, b0), (array(da), array(db)))
            np.testing.assert_allclose(dz, fd, atol=2e-10)
            ga, gb = jax.grad(lambda a, b: fn(a, b).real.sum(), (0, 1))(a0, b0)
            np.testing.assert_allclose(
                (ga * da).sum().real + (gb * db).sum().real, fd.real.sum(), atol=2e-10
            )
        if backend == "torch":
            import torch

            _, dz = torch.func.jvp(lambda a, b: run(a, b).value, (a0, b0), (array(da), array(db)))
            np.testing.assert_allclose(dz, fd, atol=2e-10)
            a0.requires_grad_()
            b0.requires_grad_()
            ga, gb = torch.autograd.grad(run(a0, b0).value.real.sum(), (a0, b0))
            derivative = ((ga.conj() * array(da)).sum() + (gb.conj() * array(db)).sum()).real
            np.testing.assert_allclose(derivative, fd.real.sum(), atol=2e-10)


@pytest.mark.parametrize("continuous", [True, False])
def test_matrix_free_low_rank_residual_and_stability(continuous):
    n = 256
    d = -np.linspace(0.7, 1.3, n) if continuous else np.linspace(0.1, 0.55, n)
    b = np.linspace(0.1, 1, n)[:, None]
    method = stx.methods.ADI() if continuous else None
    with stx.use_backend("numpy"):

        def run(d, **kw):
            return solve_lyapunov_factor.results(
                stx.diag(d),
                b,
                method=method,
                continuous=continuous,
                rtol=1e-11,
                limits=stx.Limits(max_dense_entries=0),
                **kw,
            )

        result = run(d)
        assert result.ok
        z = result.value
        assert z.shape[1] < n // 4
        p = z @ z.T
        ref = b @ b.T / (-(d[:, None] + d) if continuous else 1 - d[:, None] * d)
        np.testing.assert_allclose(p, ref, atol=2e-10)
        lhs = d[:, None] * p
        residual = lhs + lhs.T + b @ b.T if continuous else lhs * d - p + b @ b.T
        assert abs(np.linalg.norm(residual) - result.diagnostics.residual_norm) < 1e-12
        unfinished = run(d, max_iterations=1)
        assert unfinished.status == stx.Status.NOT_CONVERGED
        assert np.isnan(unfinished.value).all()
        bad = d.copy()
        bad[0] = 0 if continuous else 1.0
        b[0] = 0  # The forcing alone cannot reveal this marginal mode.
        assert run(bad).status == stx.Status.VIOLATED


def test_square_root_preserves_unforced_subspace_and_small_pivots():
    with stx.use_backend("numpy"):
        a = -np.eye(3)
        for epsilon in (0.0, 1e-14):
            b = np.diag([1.0, epsilon, 0.0])
            result = solve_lyapunov_factor.results(stx.dense(a), b)
            assert result.ok
            np.testing.assert_allclose(
                result.value @ result.value.T, b @ b.T / 2, atol=0, rtol=4e-15
            )


def lqr_problem():
    rng = np.random.default_rng(21)
    T, n, m = 4, 2, 1
    a = rng.normal(size=(T, n, n)) * 0.3 + np.eye(n) * 0.5
    b = rng.normal(size=(T, n, m))
    Q = np.diag([1.2, 0.9])
    R = np.eye(m) * 0.9
    S = rng.normal(size=(T, n, m)) * 0.2
    q, r, c = (rng.normal(size=s) * 0.2 for s in ((T + 1, n), (T, m), (T, n)))
    return (
        a,
        b,
        Q,
        R,
        dict(
            terminal_q=2 * Q,
            cross_cost=S,
            linear_state=q[:-1],
            terminal_linear=q[-1],
            linear_control=r,
            offset=c,
            initial_state=np.array([0.2, -0.65]),
        ),
    )


def optimal_trajectory(a, b, Q, R, terms):
    """Solve the equality-constrained quadratic program with states and controls as variables."""
    T, n, m = b.shape
    states = (T + 1) * n
    w = block_diag(*([Q] * T), terms["terminal_q"], *([R] * T))
    constraints = np.zeros((states, len(w)))
    constraints[:n, :n] = np.eye(n)
    for t in range(T):
        x = slice(t * n, (t + 1) * n)
        y = slice((t + 1) * n, (t + 2) * n)
        u = slice(states + t * m, states + (t + 1) * m)
        constraints[y, x], constraints[y, y], constraints[y, u] = -a[t], np.eye(n), -b[t]
        w[x, u] = terms["cross_cost"][t]
        w[u, x] = terms["cross_cost"][t].T
    linear = np.r_[
        terms["linear_state"].ravel(), terms["terminal_linear"], terms["linear_control"].ravel()
    ]
    loads = np.r_[terms["initial_state"], terms["offset"].ravel()]
    kkt = np.block([[w, constraints.T], [constraints, np.zeros((states, states))]])
    v = np.linalg.solve(kkt, np.r_[-linear, loads])[: len(w)]
    return v[:states].reshape(-1, n), v[states:].reshape(-1, m), v @ w @ v + 2 * linear @ v


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_time_varying_lqr_against_kkt_and_derivatives(backend):
    array = arrays(backend)
    a, b, Q, R, terms = lqr_problem()
    direction = np.sin(np.arange(a.size)).reshape(a.shape)
    with stx.use_backend(backend):

        def run(a):
            return finite_horizon_lqr.results(
                a,
                array(b),
                array(Q),
                array(R),
                **{k: array(v) for k, v in terms.items()},
            )

        ans = run(array(a))
        assert ans.ok
        value = ans.value
        for actual, expected in zip(
            (value.states, value.controls, value.cost),
            optimal_trajectory(a, b, Q, R, terms),
            strict=True,
        ):
            np.testing.assert_allclose(actual, expected, atol=1e-13)
        step = 1e-5
        dcost = (
            optimal_trajectory(a + step * direction, b, Q, R, terms)[-1]
            - optimal_trajectory(a - step * direction, b, Q, R, terms)[-1]
        ) / (2 * step)
        if backend == "jax":
            fn = jax.jit(lambda a: run(a).value.cost)
            tangent = jax.jvp(fn, (array(a),), (array(direction),))[1]
            np.testing.assert_allclose(tangent, dcost, atol=3e-10)
            np.testing.assert_allclose(
                (jax.grad(fn)(array(a)) * direction).sum(), dcost, atol=3e-10
            )
        if backend == "torch":
            import torch

            _, tangent = torch.func.jvp(
                lambda a: run(a).value.cost, (array(a),), (array(direction),)
            )
            np.testing.assert_allclose(tangent, dcost, atol=3e-10)
            aa = array(a).requires_grad_()
            g = torch.autograd.grad(run(aa).value.cost, aa)[0]
            np.testing.assert_allclose((g * array(direction)).sum(), dcost, atol=3e-10)


def test_invariant_policy_and_indefinite_pivot():
    with stx.use_backend("numpy"):
        a, b, Q, R, _ = lqr_problem()
        sol = finite_horizon_lqr.results(a[0], b[0], Q, R, horizon=3)
        assert sol.ok and sol.value.states is None and sol.value.value_matrices.shape == (4, 2, 2)
        bad = finite_horizon_lqr.results(a[0], b[0] * 0, Q, -R)
        assert bad.status == stx.Status.VIOLATED and np.isnan(bad.value.gains).all()


@pytest.mark.parametrize("discrete", [True, False])
def test_stationary_covariance_and_marginal_mode(discrete):
    drift = np.array([[-0.75, 0.3], [-0.2, -0.6]])
    q = np.array([[1.0, 0.2], [0.2, 0.4]])
    with stx.use_backend("numpy"):

        def model(a):
            if discrete:
                return LinearGaussianStateSpace(
                    a, q, np.eye(2), np.eye(2), initial_covariance="stationary"
                )
            return LinearGaussianStateSpace.from_continuous(
                a,
                q,
                np.array([0.0, 0.1, 0.45]),
                np.eye(2),
                np.eye(2),
                initial_covariance="stationary",
            )

        p = model(drift).initial_covariance
        rhs = (drift @ p @ drift.T - p if discrete else drift @ p + p @ drift.T) + q
        np.testing.assert_allclose(rhs, 0, atol=3e-15)
        unstable = model(np.array([[1.0 if discrete else 0.0, 1.0], [0.0, 0.0]]))
        assert unstable.filter.results(np.zeros((3, 2))).status == stx.Status.VIOLATED


@pytest.mark.parametrize(
    "exact_start, exact_end", [(True, True), (True, False), (False, True), (False, False)]
)
def test_bridge_moments_and_samples_match_joint_conditioning(exact_start, exact_end):
    f = np.array([[0.85, 0.15], [-0.1, 0.9]])
    q = np.array([[0.25, 0.05], [0.05, 0.4]])
    p = np.array([[1.0, 0.2], [0.2, 0.8]])
    m = np.array([0.3, -0.2])
    T = 5
    start, end = np.array([0.8, 0.65]), np.array([-0.3, 0.4])
    noise = block_diag(q * int(not exact_start), q * int(not exact_end))
    transfer = np.eye(T * 2)
    for t in range(1, T):
        transfer[2 * t : 2 * t + 2, : 2 * t] = f @ transfer[2 * t - 2 : 2 * t, : 2 * t]
    prior = transfer @ block_diag(p, *([q] * (T - 1))) @ transfer.T
    mu = transfer[:, :2] @ m
    ends = [0, 1, 2 * T - 2, 2 * T - 1]
    gain = np.linalg.solve(prior[np.ix_(ends, ends)] + noise, prior[ends]).T
    expected = mu + gain @ (np.r_[start, end] - mu[ends])
    cov = prior - gain @ prior[ends]
    with stx.use_backend("numpy"):
        model = LinearGaussianStateSpace(
            f, q, np.eye(2), q, m, p, limits=stx.Limits(max_dense_entries=0)
        )
        result = model.bridge.results(
            start,
            end,
            length=T,
            start_noise=None if exact_start else q,
            end_noise=None if exact_end else q,
            key=12,
            num_samples=6000,
        )
    assert result.ok
    bridge = result.value
    np.testing.assert_allclose(bridge.means.ravel(), expected, atol=1e-13)
    for t in range(T):
        np.testing.assert_allclose(
            bridge.covariances[t], cov[2 * t : 2 * t + 2, 2 * t : 2 * t + 2], atol=2e-15
        )
        if t + 1 < T:
            np.testing.assert_allclose(
                bridge.cross_covariances[t],
                cov[2 * t : 2 * t + 2, 2 * t + 2 : 2 * t + 4],
                atol=2e-15,
            )
    sample = bridge.samples.reshape(-1, 2 * T)
    np.testing.assert_allclose(sample.mean(0), expected, atol=0.027)
    np.testing.assert_allclose(np.cov(sample, rowvar=False), cov, atol=0.032)


def _van_loan_value(*args, **kwargs):
    step = stx.state_space.van_loan_step.results(*args, **kwargs)
    return step.value if isinstance(step, stx.Result) else step


def test_stiff_and_integrated_wiener_covariance_doubling():
    with stx.use_backend("numpy"):
        stiff = np.diag([-1000.0, -0.5])
        q = np.array([[1.0, 0.1], [0.1, 1.0]])
        a, cov = _van_loan_value(stiff, q, 2.0, scaling="auto")
        rates = stiff.diagonal()[:, None] + stiff.diagonal()
        np.testing.assert_allclose(cov, q * np.expm1(2 * rates) / rates, rtol=3e-13)
        np.testing.assert_allclose(a, np.diag(np.exp(2 * stiff.diagonal())), atol=3e-14)
        n, dt = 7, 50.0
        drift = np.diag(np.ones(n - 1), 1)
        q = np.zeros_like(drift)
        q[-1, -1] = 1.0
        a, cov = _van_loan_value(drift, q, dt)
        order = np.arange(n - 1, -1, -1)
        coeff = np.array([dt**k / factorial(k) for k in order])
        expected = dt * np.outer(coeff, coeff) / (1 + order[:, None] + order)
        np.testing.assert_allclose(cov, expected, rtol=5e-13)
        np.testing.assert_allclose(a[:, -1], coeff, rtol=2e-14)
        np.linalg.cholesky(cov)


def test_scaled_van_loan_step_derivatives():
    a = jnp.diag(jnp.array([-800.0, -1.0]))
    q = jnp.eye(2)
    fn = jax.jit(lambda dt: _van_loan_value(a, q, dt))
    (f, _), (df, dq) = jax.jvp(fn, (jnp.array(2.0),), (jnp.array(1.0),))
    np.testing.assert_allclose(df, a @ f, atol=1e-15)
    np.testing.assert_allclose(dq, f @ q @ f.T, atol=3e-15)
    np.testing.assert_allclose(jax.grad(lambda t: fn(t)[1].sum())(2.0), dq.sum(), atol=3e-15)


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("continuous", [True, False])
def test_projected_factor_derivatives_under_formation_limit(backend, continuous):
    array = arrays(backend)
    d = np.array([-0.2, -0.55, -0.83])
    b = np.array([[0.4], [1.0], [-0.2]])
    direction = np.array([0.1, -0.2, 0.05])

    def reference(d):
        denominator = -(d[:, None] + d) if continuous else 1 - d[:, None] * d
        return np.sum((b @ b.T) / denominator)

    step = 1e-5
    fd = (reference(d + step * direction) - reference(d - step * direction)) / (2 * step)
    with stx.use_backend(backend):

        def objective(d):
            z = solve_lyapunov_factor(
                stx.diag(d),
                array(b),
                continuous=continuous,
                limits=stx.Limits(max_dense_entries=0),
                max_iterations=4,
            )
            return (z @ z.T).sum()

        d = array(d)
        if backend == "jax":
            fn = jax.jit(objective)
            value, tangent = jax.jvp(fn, (d,), (array(direction),))
            np.testing.assert_allclose(value, reference(np.asarray(d)), rtol=1e-13)
            np.testing.assert_allclose(tangent, fd, rtol=2e-9)
            np.testing.assert_allclose((jax.grad(fn)(d) * direction).sum(), fd, rtol=2e-9)
        else:
            import torch

            d.requires_grad_()
            gradient = torch.autograd.grad(objective(d), d)[0]
            np.testing.assert_allclose((gradient * array(direction)).sum(), fd, rtol=2e-9)


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_integrated_brownian_bridge_grid_and_two_fixed_endpoints(backend):
    array = arrays(backend)
    times = np.array([0.1, 0.3, 0.45, 1.1])
    with stx.use_backend(backend):
        unit = array(np.eye(1))
        zero = unit * 0
        start, end = array(np.array([-0.4])), array(np.array([0.6]))
        model = LinearGaussianStateSpace.from_continuous(zero, unit, array(times), unit, unit)
        bridge = model.bridge.results(start, end)
        assert bridge.ok
        t = times - times[0]
        np.testing.assert_allclose(bridge.value.means[:, 0], t - 0.4, atol=2e-14)
        np.testing.assert_allclose(bridge.value.covariances[:, 0, 0], t * (1 - t), atol=2e-14)
        pair = LinearGaussianStateSpace(unit, unit, unit, unit).bridge.results(
            start, end, length=2, key=3
        )
        assert pair.ok
        np.testing.assert_array_equal(pair.value.samples[:, 0], [-0.4, 0.6])
        np.testing.assert_array_equal(pair.value.cross_covariances, np.zeros((1, 1, 1)))


def test_stationary_status_under_jit_and_long_weak_drift_step():
    unit = jnp.eye(1)

    @jax.jit
    def status(drift):
        model = LinearGaussianStateSpace.from_continuous(
            drift, unit, jnp.array([0.0, 0.25]), unit, unit, initial_covariance="stationary"
        )
        return model.filter.results(jnp.zeros((2, 1))).status

    assert status(unit * 0) == stx.Status.VIOLATED
    assert status(-unit) == stx.Status.OK
    f, q = jax.jit(_van_loan_value)(-1e-16 * unit, unit, jnp.array(1e16))
    np.testing.assert_allclose(f, np.exp(-1), rtol=5e-15)
    np.testing.assert_allclose(q, -np.expm1(-2) / (2e-16), rtol=5e-15)


@pytest.mark.parametrize("scale", [1e-100, 1.0, 1e100])
def test_zero_iteration_status_is_independent_of_forcing_scale(scale):
    with stx.use_backend("numpy"):
        a = stx.diag(np.array([-1.0]))
        b = np.array([[scale]])
        result = solve_lyapunov_factor.results(a, b, max_iterations=0)
        assert result.status == stx.Status.NOT_CONVERGED
        np.testing.assert_allclose(result.diagnostics.residual_norm / (scale * scale), 1)
        root = solve_lyapunov_factor.results(a, b)
        assert root.ok
        np.testing.assert_allclose(np.abs(root.value / scale), [[2**-0.5]])


def test_singular_gramian_rejects_unrestricted_jvp_and_vjp():
    a = stx.dense(-jnp.eye(2))
    b, db = jnp.ones((2, 1)), jnp.array([[1.0], [0.0]])

    def pivot(b):
        return solve_lyapunov_factor(a, b)[1, 1]

    primal, tangent = jax.jvp(pivot, (b,), (db,))
    assert abs(primal) < 1e-14
    assert jnp.isnan(tangent)
    assert jnp.isnan(jax.grad(pivot)(b)).all()


def test_adi_requires_explicit_iterative_inner_method():
    with stx.use_backend("numpy"):
        a = stx.linear(lambda x: -x, (2, 2), np.float64, adjoint=lambda x: -x)
        b = np.eye(2)
        options = dict(
            method=stx.methods.ADI(), max_iterations=1, limits=stx.Limits(max_dense_entries=0)
        )
        with pytest.raises(stx.PlanningError):
            solve_lyapunov_factor(a, b, **options)
        result = solve_lyapunov_factor.results(
            a, b, inner_method=stx.methods.GMRES(preconditioner=None), **options
        )
        assert result.ok
        np.testing.assert_allclose(result.value @ result.value.T, b / 2, atol=1e-14)


def test_lqr_requires_separate_terminal_linear_term_and_respects_rules():
    with stx.use_backend("numpy"):
        unit = np.eye(1)
        with pytest.raises(ValueError):
            finite_horizon_lqr(unit, unit, unit, unit, horizon=2, linear_state=np.zeros((3, 1)))
        with pytest.raises(stx.PlanningError):
            finite_horizon_lqr(unit, unit, unit, unit, rules=stx.rules.Rules(()))


def test_gramian_adi_settings_are_resolved_independently():
    with stx.use_backend("numpy"):
        a = stx.diag(np.array([-2.0]))
        b = np.ones((1, 1))

        def solve(method, **options):
            return solve_lyapunov_factor.results(a, b, method=method, **options)

        adi = stx.methods.ADI
        for count in (50, 100):
            with pytest.raises(ValueError, match="max_iterations"):
                solve(adi(max_iterations=count), max_iterations=100)
        with pytest.raises(ValueError, match="rtol"):
            solve(adi(rtol=1e-6), rtol=1e-6)
        with pytest.raises(ValueError, match="relative tolerance"):
            solve(adi(atol=1e-6))

        for result in (
            solve(adi(rtol=0.0), max_iterations=2),
            solve(adi(max_iterations=2), rtol=0.0),
            solve(adi(max_iterations=2, rtol=0.0)),
        ):
            assert result.ok
            assert result.diagnostics.iterations == 2
            np.testing.assert_allclose(result.value @ result.value.T, b / 4, atol=1e-14)
        assert solve(adi(rtol=0.2)).diagnostics.iterations == 1
        assert solve(adi(rtol=0.0)).diagnostics.iterations == 100
        assert solve(adi(), max_iterations=0).diagnostics.iterations == 0
