"""Independent joint Gaussian conditioning, filtering, and trajectory derivatives."""

from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import block_diag, solve_continuous_lyapunov
from support.arrays import to_host_array

import structax as stx
from structax.state_space import FilteringState, LinearGaussianStateSpace, SmoothingState


def problem(n=5, *, complex=False):
    rng = np.random.default_rng(67)
    f = np.tile(np.array([[0.7, 0.2], [-0.1, 0.8]]), (n - 1, 1, 1))
    f += rng.normal(size=f.shape) * 0.03
    h = rng.normal(size=(n, 2, 2)) * 0.4 + np.eye(2)
    q = np.tile(np.array([[0.3, 0.05], [0.05, 0.2]]), (n - 1, 1, 1))
    r = np.tile(np.array([[0.4, 0.12], [0.12, 0.3]]), (n, 1, 1))
    mean, p = np.array([0.2, -0.1]), np.array([[0.8, 0.15], [0.15, 0.7]])
    y = rng.normal(size=(n, 2)) * 0.4
    if complex:
        f = f + 0.1j * rng.normal(size=f.shape)
        h = h + 0.1j * rng.normal(size=h.shape)
        q = q + np.array([[0, 0.02j], [-0.02j, 0]])
        r = r + np.array([[0, 0.03j], [-0.03j, 0]])
        mean = mean + np.array([0.1j, -0.2j])
        p = p + np.array([[0, 0.04j], [-0.04j, 0]])
        y = y + 0.1j * rng.normal(size=y.shape)
    return (f, q, h, r, mean, p), y


def dense_reference(args, y, mask=None):
    f, q, h, r, mean, p = args
    n, m = y.shape
    d = mean.shape[0]
    transfer = np.eye(n * d, dtype=f.dtype)
    means = [mean]
    for t in range(1, n):
        transfer[t * d : (t + 1) * d, : t * d] = f[t - 1] @ transfer[(t - 1) * d : t * d, : t * d]
        means.append(f[t - 1] @ means[-1])
    prior = transfer @ block_diag(p, *q) @ transfer.conj().T
    prior_mean = np.concatenate(means)
    observation = block_diag(*h)
    noise = block_diag(*r)
    observed = (
        np.ones(n * m, dtype=bool)
        if mask is None
        else np.broadcast_to(np.asarray(mask).reshape(n, -1), (n, m)).reshape(-1)
    )
    hh = observation[observed]
    yy = y.reshape(-1)[observed]
    innovation = hh @ prior @ hh.conj().T + noise[np.ix_(observed, observed)]
    residual = yy - hh @ prior_mean
    gain = np.linalg.solve(innovation, hh @ prior).conj().T
    mu = prior_mean + gain @ residual
    cov = prior - gain @ hh @ prior
    complex = np.iscomplexobj(prior)
    scale, base = (1, np.pi) if complex else (0.5, 2 * np.pi)
    likelihood = -scale * (
        residual.size * np.log(base)
        + np.linalg.slogdet(innovation)[1]
        + np.vdot(residual, np.linalg.solve(innovation, residual)).real
    )
    blocks = np.stack([cov[t * d : (t + 1) * d, t * d : (t + 1) * d] for t in range(n)])
    cross = (
        np.stack([cov[t * d : (t + 1) * d, (t + 1) * d : (t + 2) * d] for t in range(n - 1)])
        if n > 1
        else np.empty((0, d, d))
    )
    return mu.reshape(n, d), blocks, cross, likelihood, prior, prior_mean


def rts_reference(args, y):
    f, q, h, r, mean, p = args
    predicted, filtered = [], []
    for t in range(len(y)):
        if t:
            mean, p = f[t - 1] @ mean, f[t - 1] @ p @ f[t - 1].conj().T + q[t - 1]
        predicted.append((mean, p))
        gain = np.linalg.solve(h[t] @ p @ h[t].conj().T + r[t], h[t] @ p).conj().T
        mean = mean + gain @ (y[t] - h[t] @ mean)
        p = p - gain @ h[t] @ p
        filtered.append((mean, p))
    means, covs = [mean], [p]
    for t in reversed(range(len(y) - 1)):
        gain = np.linalg.solve(predicted[t + 1][1], f[t] @ filtered[t][1]).conj().T
        mean = filtered[t][0] + gain @ (mean - predicted[t + 1][0])
        p = filtered[t][1] + gain @ (p - predicted[t + 1][1]) @ gain.conj().T
        means.insert(0, mean)
        covs.insert(0, p)
    return np.stack(means), np.stack(covs)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("complex", [False, True])
@pytest.mark.parametrize("missing", [False, True])
def test_dense_conditioning_and_causal_prefixes(backend, complex, missing):
    args, y = problem(complex=complex)
    mask = np.array([[1, 0], [0, 0], [1, 1], [0, 1], [1, 0]], bool) if missing else None
    if missing:
        y = np.where(mask, y, np.nan)
    reference = dense_reference(args, y, mask)
    array = jnp.asarray if backend == "jax" else np.asarray
    with stx.use_backend(backend):
        model = LinearGaussianStateSpace(*map(array, args), limits=stx.Limits(max_dense_entries=0))
        smooth = model.smooth.results(array(y), mask=None if mask is None else array(mask))
        assert smooth.status.dtype == np.int32
        assert smooth.ok, smooth
        for actual, expected in zip(jax.tree.leaves(smooth.value), reference[:4], strict=True):
            np.testing.assert_allclose(actual, expected, rtol=0, atol=8e-13)
        for parallel in (False, True):
            result = model.filter.results(
                array(y), mask=None if mask is None else array(mask), parallel=parallel
            )
            assert result.status.dtype == np.int32
            assert result.ok, result
            np.testing.assert_allclose(
                result.value.log_likelihood, reference[3], atol=8e-13, rtol=0
            )
            for t in range(len(y)):
                prefix = tuple(
                    a[:t] if i < 2 else a[: t + 1] if i < 4 else a for i, a in enumerate(args)
                )
                expected = dense_reference(
                    prefix, y[: t + 1], None if mask is None else mask[: t + 1]
                )
                np.testing.assert_allclose(
                    result.value.means[t], expected[0][-1], atol=8e-13, rtol=0
                )
                np.testing.assert_allclose(
                    result.value.covariances[t], expected[1][-1], atol=8e-13, rtol=0
                )
        ll = model.log_likelihood.results(array(y), mask=None if mask is None else array(mask))
        assert ll.status.dtype == np.int32
        assert ll.ok
        np.testing.assert_allclose(ll.value, reference[3], atol=8e-13, rtol=0)
        if not missing:
            rts = rts_reference(args, y)
            np.testing.assert_allclose(smooth.value.means, rts[0], atol=8e-13, rtol=0)
            np.testing.assert_allclose(smooth.value.covariances, rts[1], atol=8e-13, rtol=0)


def objective(state):
    leaves = jax.tree.leaves(state)
    return sum(x.real.sum() for x in leaves)


@pytest.mark.parametrize("method", ["smooth", "filter", "parallel"])
def test_jax_jit_vmap_and_derivatives(method):
    args, y = problem(n=3)
    rng = np.random.default_rng(12)
    directions = [rng.normal(size=a.shape) * 0.1 for a in (*args, y)]
    for i in (1, 3, 5):
        directions[i] = (directions[i] + directions[i].swapaxes(-1, -2)) / 2

    def run(*arrays):
        model = LinearGaussianStateSpace(*arrays[:-1])
        return (
            model.filter.results(arrays[-1], parallel=True)
            if method == "parallel"
            else getattr(model, method).results(arrays[-1])
        )

    inputs, tangents = tuple(map(jnp.asarray, (*args, y))), tuple(map(jnp.asarray, directions))
    value = jax.jit(run)(*inputs)
    assert value.ok

    def fn(*a):
        return objective(run(*a).value)

    _, tangent = jax.jit(lambda *a: jax.jvp(fn, a, tangents))(*inputs)
    gradients = jax.jit(jax.grad(fn, tuple(range(7))))(*inputs)
    reverse = sum(jnp.sum(g * d) for g, d in zip(gradients, tangents, strict=True))
    np.testing.assert_allclose(tangent, reverse, rtol=2e-12, atol=2e-12)
    step = 1e-5
    with stx.use_backend("numpy"):
        plus = fn(*(a + step * d for a, d in zip((*args, y), directions, strict=True)))
        minus = fn(*(a - step * d for a, d in zip((*args, y), directions, strict=True)))
    np.testing.assert_allclose(tangent, (plus - minus) / (2 * step), rtol=2e-7, atol=2e-9)
    batched = jax.jit(jax.vmap(lambda yy: run(*inputs[:-1], yy)))(
        jnp.stack((inputs[-1], inputs[-1] * 1.1))
    )
    assert np.asarray(batched.ok).all()
    np.testing.assert_allclose(batched.value.means[0], value.value.means, atol=2e-14)


@pytest.mark.torch
@pytest.mark.parametrize("method", ["smooth", "filter", "parallel"])
def test_torch_autograd(method):
    torch = pytest.importorskip("torch")
    args, y = problem(n=3)
    tensors = tuple(torch.tensor(a, requires_grad=True) for a in (*args, y))

    def run(arrays):
        model = LinearGaussianStateSpace(*arrays[:-1])
        return (
            model.filter.results(arrays[-1], parallel=True)
            if method == "parallel"
            else getattr(model, method).results(arrays[-1])
        )

    with stx.use_backend("torch"):
        result = run(tensors)
        assert result.ok, result
        gradients = torch.autograd.grad(objective(result.value), tensors)
    with stx.use_backend("numpy"):
        reference = run((*args, y))
        for actual, expected in zip(
            jax.tree.leaves(result.value), jax.tree.leaves(reference.value), strict=True
        ):
            np.testing.assert_allclose(actual.detach().numpy(), expected, atol=5e-13)
        directions = [np.ones_like(a) * 0.1 for a in (*args, y)]
        step = 1e-5
        plus = objective(
            run(tuple(a + step * d for a, d in zip((*args, y), directions, strict=True))).value
        )
        minus = objective(
            run(tuple(a - step * d for a, d in zip((*args, y), directions, strict=True))).value
        )
    actual = sum(np.sum(g.detach().numpy() * d) for g, d in zip(gradients, directions, strict=True))
    np.testing.assert_allclose(actual, (plus - minus) / (2 * step), atol=2e-8, rtol=2e-7)


def test_mask_all_missing_and_row_mask():
    args, y = problem()
    with stx.use_backend("numpy"):
        model = LinearGaussianStateSpace(*args)
        for mask in (np.zeros(len(y), bool), np.array([1, 0, 1, 1, 0], bool)):
            expected = dense_reference(args, y, mask)
            for result in (
                model.smooth.results(y, mask=mask),
                model.filter.results(y, mask=mask),
                model.filter.results(y, mask=mask, parallel=True),
            ):
                assert result.ok
                np.testing.assert_allclose(result.value.log_likelihood, expected[3], atol=3e-14)
        assert abs(model.smooth(y, mask=np.zeros(len(y), bool)).log_likelihood) < 1e-14


@pytest.mark.parametrize("order", [2, 3])
def test_continuous_irregular_matern_covariance(order):
    lam = 0.9
    a = np.zeros((order, order))
    a[:-1, 1:] = np.eye(order - 1)
    a[-1] = -np.poly([-lam] * order)[:0:-1]
    q = np.zeros_like(a)
    q[-1, -1] = 1.4
    p = solve_continuous_lyapunov(a, -q)
    times = np.array([0.0, 0.31, 0.72, 1.05, 1.6])
    h = np.eye(order)[:1]
    y = np.array([[0.3], [-0.2], [0.4], [0.1], [-0.1]])
    distance = np.abs(times[:, None] - times[None, :]) * lam
    covariance = (
        p[0, 0] * np.exp(-distance) * (1 + distance + (distance**2 / 3 if order == 3 else 0))
    )
    observation_cov = covariance + np.eye(len(times)) * 0.2
    expected = -0.5 * (
        len(times) * np.log(2 * np.pi)
        + np.linalg.slogdet(observation_cov)[1]
        + (y.T @ np.linalg.solve(observation_cov, y)).item()
    )
    with stx.use_backend("numpy"):
        model = LinearGaussianStateSpace.from_continuous(
            a, q, times, h, np.array([[0.2]]), initial_covariance=p
        )
        for result in (
            model.smooth.results(y),
            model.filter.results(y),
            model.filter.results(y, parallel=True),
        ):
            assert result.ok, result
            # The third-order precision has a much larger condition number than
            # the covariance innovations; allow the corresponding roundoff.
            tolerance = 5e-12 if order == 3 else 7e-13
            np.testing.assert_allclose(
                result.value.log_likelihood, expected, atol=tolerance, rtol=0
            )
        expected_mean = covariance @ np.linalg.solve(observation_cov, y)
        np.testing.assert_allclose(
            model.smooth(y).means[:, :1], expected_mean, atol=tolerance, rtol=0
        )


def test_sampling_keys_moments_and_shapes(backend):
    args, y = problem(n=3)
    reference = dense_reference(args, y)
    model = LinearGaussianStateSpace(*map(backend.array, args))
    draw = model.sample.results(14, num_samples=16000)
    repeated = model.sample(14, num_samples=16000)
    assert draw.ok, draw
    for a, b in zip(draw.value, repeated, strict=True):
        np.testing.assert_array_equal(to_host_array(a), to_host_array(b))
    states, ys = map(to_host_array, draw.value)
    assert states.shape == ys.shape == (16000, 3, 2)
    np.testing.assert_allclose(states.mean(0).reshape(-1), reference[-1], atol=0.025)
    np.testing.assert_allclose(np.cov(states.reshape(16000, -1).T), reference[-2], atol=0.035)
    residual = ys - np.einsum("tmd,ntd->ntm", args[2], states)
    np.testing.assert_allclose(
        np.cov(residual.reshape(16000, -1).T), block_diag(*args[3]), atol=0.02
    )
    assert model.sample(15)[0].shape == (3, 2)
    with pytest.raises(ValueError, match="key"):
        model.sample.results(None)


@pytest.mark.parametrize("method", ["smooth", "filter", "parallel", "log_likelihood", "sample"])
def test_invalid_inputs_return_status_and_nan(method):
    args, y = problem(n=3)

    def run(model, obs):
        if method == "sample":
            return model.sample.results(7)
        if method == "parallel":
            return model.filter.results(obs, parallel=True)
        return getattr(model, method).results(obs)

    with stx.use_backend("numpy"):
        for position in (1, 3, 5):
            bad = list(args)
            bad[position] = -bad[position]
            result = run(LinearGaussianStateSpace(*bad), y)
            assert result.status == stx.Status.VIOLATED, result
            assert all(np.isnan(a).all() for a in jax.tree.leaves(result.value))
        if method != "sample":
            result = run(LinearGaussianStateSpace(*args), np.full_like(y, np.nan))
            assert result.status == stx.Status.UNRESOLVED, result
            assert all(np.isnan(a).all() for a in jax.tree.leaves(result.value))
        bad = list(args)
        bad[3] = np.tile(np.diag([1.0, 1e-18]), (3, 1, 1))
        result = run(LinearGaussianStateSpace(*bad), y)
        assert result.status == stx.Status.UNRESOLVED, result


def test_singleton_invariant_operators_and_validation():
    with stx.use_backend("numpy"):
        args, y = problem(n=1)
        with pytest.raises(ValueError, match="errors"):
            LinearGaussianStateSpace(*args, errors="typo")
        model = LinearGaussianStateSpace(*args)
        assert "state_dim=2" in repr(model) and "array(" not in repr(model)
        for result in (
            model.smooth.results(y),
            model.filter.results(y),
            model.filter.results(y, parallel=True),
        ):
            assert result.ok, result
        assert model.smooth(y).cross_covariances.shape == (0, 2, 2)
        invariant = LinearGaussianStateSpace(
            stx.dense(np.eye(2) * 0.7),
            stx.diag(np.array([0.3, 0.2])),
            stx.identity(2),
            stx.diag(np.array([0.4, 0.3])),
            limits=stx.Limits(max_dense_entries=4),
        )
        assert invariant.smooth.results(np.zeros((4, 2))).ok
        assert invariant.sample(1)[0].shape == (1, 2)
        one = LinearGaussianStateSpace.from_continuous(
            -np.eye(2), np.eye(2), np.array([0.0]), np.eye(2), np.eye(2)
        )
        assert one.smooth.results(y).ok
        assert one.sample.results(3).ok
        with pytest.raises(ValueError):
            model.smooth.results(np.zeros((0, 2)))
        with pytest.raises(ValueError):
            model.smooth.results(y, mask=np.ones_like(y))
        with pytest.raises(FrozenInstanceError):
            model.smooth(y).means = 0
    assert stx.state_space.LinearGaussianStateSpace is LinearGaussianStateSpace
    assert FilteringState.__dataclass_params__.frozen
    assert SmoothingState.__dataclass_params__.frozen


@pytest.mark.parametrize("complex", [False, True])
def test_masked_jax_likelihood_gradients(complex):
    args, y = problem(n=3, complex=complex)
    mask = jnp.array([[True, False], [False, False], [True, True]])
    y = jnp.where(mask, jnp.asarray(y), jnp.nan)
    inputs = tuple(map(jnp.asarray, args))

    def run(f, yy, method):
        model = LinearGaussianStateSpace(f, *inputs[1:])
        if method == "smooth":
            result = model.smooth(yy, mask=mask)
        else:
            result = model.filter(yy, mask=mask, parallel=method == "parallel")
        return result.log_likelihood

    answers = []
    for method in ("smooth", "filter", "parallel"):
        answers.append(
            jax.jit(jax.value_and_grad(lambda f, yy: run(f, yy, method), (0, 1)))(inputs[0], y)
        )
    for value, gradients in answers:
        np.testing.assert_allclose(value, answers[0][0], atol=2e-13)
        for actual, expected in zip(gradients, answers[0][1], strict=True):
            np.testing.assert_allclose(actual, expected, atol=2e-12)
        np.testing.assert_array_equal(np.asarray(gradients[1])[~np.asarray(mask)], 0)


def test_transition_time_conventions_and_invalid_times():
    args, y = problem(n=3)
    with stx.use_backend("numpy"):
        model = LinearGaussianStateSpace(*args)
        extended = tuple(
            np.concatenate((np.zeros_like(a[:1]), a)) if i < 2 else a for i, a in enumerate(args)
        )
        equivalent = LinearGaussianStateSpace(*extended)
        np.testing.assert_allclose(model.smooth(y).means, equivalent.smooth(y).means, atol=0)
        for times, expected in (
            (np.array([0.0, 0.0, 1.0]), stx.Status.VIOLATED),
            (np.array([0.0, -1.0, 1.0]), stx.Status.VIOLATED),
            (np.array([0.0, np.nan, 1.0]), stx.Status.UNRESOLVED),
        ):
            continuous = LinearGaussianStateSpace.from_continuous(
                -np.eye(2), np.eye(2), times, np.eye(2), np.eye(2)
            )
            assert continuous.filter.results(y).status == expected
        for code, covariance in (
            (stx.Status.VIOLATED, np.zeros((2, 2))),
            (stx.Status.VIOLATED, np.array([[1.0, 0.5], [0.0, 1.0]])),
            (stx.Status.UNRESOLVED, np.full((2, 2), np.nan)),
        ):
            result = LinearGaussianStateSpace(args[0], covariance, *args[2:]).smooth.results(y)
            assert result.status == code
        with pytest.raises(stx.PlanningError):
            LinearGaussianStateSpace(*args, limits=stx.Limits(max_stored_entries=1)).smooth.results(
                y
            )
        with pytest.raises(stx.PlanningError):
            LinearGaussianStateSpace(*args, rules=stx.rules.Rules(())).smooth.results(y)


def test_continuous_jax_parameter_and_time_derivatives():
    times = jnp.array([0.0, 0.2, 0.5, 1.0])
    y = jnp.array([[0.2], [0.1], [-0.1], [0.3]])

    def run(rate, times):
        model = LinearGaussianStateSpace.from_continuous(
            -rate.reshape(1, 1), jnp.ones((1, 1)), times, jnp.ones((1, 1)), jnp.ones((1, 1)) * 0.3
        )
        return model.smooth(y).log_likelihood

    gradients = jax.jit(jax.grad(run, (0, 1)))(jnp.array(0.8), times)
    assert all(np.isfinite(g).all() for g in gradients)
    np.testing.assert_allclose(gradients[1].sum(), 0, atol=3e-14)
    step = 1e-5
    finite = (run(jnp.array(0.8 + step), times) - run(jnp.array(0.8 - step), times)) / (2 * step)
    np.testing.assert_allclose(gradients[0], finite, atol=1e-10)


def _program_volume(program):
    """Count scalar array operations, including scan iterations and custom tangents."""
    from math import prod

    if not hasattr(program, "eqns"):
        return _program_volume(program.jaxpr) if hasattr(program, "jaxpr") else 0
    total = 0
    for equation in program.eqns:
        own = sum(prod(getattr(v.aval, "shape", ())) for v in equation.outvars)
        children = 0
        for parameter in equation.params.values():
            if isinstance(parameter, (tuple, list)):
                children += sum(_program_volume(p) for p in parameter)
            else:
                children += _program_volume(parameter)
        if equation.primitive.name == "structax_linear":
            count = equation.params["residual_count"]
            abstract = tuple(
                jax.ShapeDtypeStruct(v.aval.shape, v.aval.dtype) for v in equation.invars
            )
            nested = jax.make_jaxpr(equation.params["tangent"])(abstract[:count], abstract[count:])
            children += _program_volume(nested)
        repeats = equation.params["length"] if equation.primitive.name == "scan" else 1
        total += own + children * repeats
    return total


def test_linear_primal_forward_and_reverse_work():
    volumes = []
    for n in (8, 16, 32):
        f = jnp.array([[0.7, 0.1], [-0.1, 0.8]])
        y = jnp.zeros((n, 2))

        def run(a):
            model = LinearGaussianStateSpace(
                a,
                jnp.eye(2) * 0.3,
                jnp.eye(2),
                jnp.eye(2) * 0.4,
                limits=stx.Limits(max_dense_entries=0),
            )
            return objective(model.smooth(y))

        def forward(a):
            return jax.jvp(run, (a,), (jnp.ones_like(a),))

        volumes.append(
            [_program_volume(jax.make_jaxpr(fn)(f)) for fn in (run, forward, jax.grad(run))]
        )
    ratios = np.asarray(volumes[1:]) / np.asarray(volumes[:-1])
    assert np.all((ratios > 1.8) & (ratios < 2.2)), volumes


def test_smoothing_shares_one_root_in_default_rules(monkeypatch):
    from structax.families.block_banded import InverseBlocks
    from structax.state_space import posterior

    original, seen = posterior.execute_results, []
    global_rules = stx.api.default_rules

    def record(queries, **options):
        if isinstance(queries, tuple) and any(isinstance(q, InverseBlocks) for q in queries):
            seen.append((queries, options))
        return original(queries, **options)

    monkeypatch.setattr(posterior, "execute_results", record)
    args, y = problem(n=3)
    with stx.use_backend("numpy"):
        assert LinearGaussianStateSpace(*args).smooth.results(y).ok
        assert len(seen) == 1
        queries, options = seen[0]
        assert len(queries) == 4
        explanation = str(stx.explain(queries, **options))
        assert options["rules"] is global_rules
        assert "inverse_blocks_from_sqrt_factor" in explanation
        assert "block_tridiagonal_cholesky" in explanation
    assert sum(rule.name == "inverse_blocks_from_sqrt_factor" for rule in global_rules) == 1


def test_tightly_spaced_matern_precision_roundoff():
    # Q has condition number 5.6e5 here: precision assembly loses more digits
    # than covariance filtering. Keep this stress case with an absolute bound.
    a = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-(0.9**3), -3 * 0.9**2, -2.7]])
    q = np.diag([0.0, 0.0, 1.4])
    p = solve_continuous_lyapunov(a, -q)
    times = np.array([0.0, 0.17, 0.48, 0.71, 1.2])
    y = np.array([[0.3], [-0.2], [0.4], [0.1], [-0.1]])
    with stx.use_backend("numpy"):
        model = LinearGaussianStateSpace.from_continuous(
            a, q, times, np.array([[1.0, 0.0, 0.0]]), np.array([[0.2]]), initial_covariance=p
        )
        smooth = model.smooth.results(y)
        sequential = model.filter.results(y)
        parallel = model.filter.results(y, parallel=True)
        assert smooth.ok and sequential.ok and parallel.ok
        np.testing.assert_allclose(
            smooth.value.log_likelihood, sequential.value.log_likelihood, rtol=0, atol=1e-10
        )
        np.testing.assert_allclose(
            parallel.value.log_likelihood, sequential.value.log_likelihood, rtol=0, atol=1e-14
        )


@pytest.mark.parametrize(
    "method", ["filter", "smooth", "log_likelihood", "start", "end", "start_noise", "end_noise"]
)
def test_real_model_rejects_complex_observations_and_boundaries(method):
    with stx.use_backend("numpy"):
        unit = np.eye(1)
        model = LinearGaussianStateSpace(unit, unit, unit, unit)
        with pytest.raises(TypeError, match="complex"):
            if method in ("filter", "smooth", "log_likelihood"):
                getattr(model, method)(1j * unit)
            else:
                boundary = dict(start=unit[0], end=unit[0])
                boundary[method] = 1j * (unit if "noise" in method else unit[0])
                model.bridge.results(**boundary, length=2)


@pytest.mark.parametrize(
    "times,diffusion,status",
    [
        (np.array([2, 1], dtype=np.uint8), np.eye(2), stx.Status.VIOLATED),
        (np.array([1, 2], dtype=np.uint8), np.eye(2), stx.Status.OK),
        (np.array([0.0, 1.0]), np.array([[1.0, 0.9], [-0.9, 1.0]]), stx.Status.VIOLATED),
        (np.array([0.0, 1.0]), np.diag([1.0, -1.0]), stx.Status.VIOLATED),
        (np.array([0.0, 1.0]), np.diag([1.0, np.nan]), stx.Status.UNRESOLVED),
    ],
)
def test_continuous_input_status_precedes_discretization(times, diffusion, status):
    with stx.use_backend("numpy"):
        unit = np.eye(2)
        model = LinearGaussianStateSpace.from_continuous(-16 * unit, diffusion, times, unit, unit)
        assert model.filter.results(np.zeros((2, 2))).status == status


@pytest.mark.parametrize("position", [0, 5])
def test_formation_requires_explicit_caller_budget(position):
    with stx.use_backend("numpy"):
        args = [np.eye(4)] * 4 + [np.zeros(4), np.eye(4)]
        args[position] = stx.diag(np.ones(4))
        for options in ({}, {"limits": stx.Limits()}):
            with pytest.raises(stx.PlanningError):
                LinearGaussianStateSpace(*args, **options)
        assert LinearGaussianStateSpace(
            *args, limits=stx.Limits(max_dense_entries=16)
        ).transitions.shape == (4, 4)


def test_checked_discretization_propagates_status(monkeypatch):
    from structax.state_space import discretize

    with stx.use_backend("numpy"):
        unit = np.eye(1)

        def checked_step(drift, diffusion, intervals, *, verify_residuals):
            assert verify_residuals is True
            pair = np.broadcast_to(unit, (len(intervals), 1, 1))
            return stx.Result((pair, pair), stx.Status.UNRESOLVED, stx.Diagnostics())

        monkeypatch.setattr(discretize, "van_loan_step", SimpleNamespace(results=checked_step))
        model = LinearGaussianStateSpace.from_continuous(unit, unit, np.arange(2), unit, unit)
        assert model.filter.results(np.ones((2, 1))).status == stx.Status.UNRESOLVED


def test_numpy_generator_supplies_reproducible_independent_draws():
    with stx.use_backend("numpy"):
        unit = np.eye(1)
        model = LinearGaussianStateSpace(unit, unit, unit, unit)
        key = np.random.default_rng(1234)
        first = model.sample(key)[0]
        np.testing.assert_array_equal(first, model.sample(np.random.default_rng(1234))[0])
        assert not np.array_equal(first, model.sample(key)[0])


def test_continuous_matern_smoother_scales_block_hermitian_check():
    lam = np.sqrt(3.0)
    drift = np.array([[0.0, 1.0], [-(lam**2), -2.0 * lam]])
    diffusion = np.array([[0.0, 0.0], [0.0, 4.0 * lam**3]])
    obs = np.array([[1.0, 0.0]])
    noise = np.array([[0.04]])
    p0 = np.diag([1.0, lam**2])
    grids = (
        np.linspace(0.0, 1.6, 5),
        np.cumsum(np.random.default_rng(3).uniform(0.1, 0.3, 40)),
    )
    for times in grids:
        y = np.sin(times)[:, None]
        with stx.use_backend("numpy"):
            model = LinearGaussianStateSpace.from_continuous(
                drift, diffusion, times, obs, noise, initial_covariance=p0
            )
            smoothed = model.smooth.results(y)
            filtered = model.filter.results(y)
            assert smoothed.ok and filtered.ok
            np.testing.assert_allclose(
                smoothed.value.log_likelihood, filtered.value.log_likelihood, rtol=1e-10, atol=1e-10
            )
        jax_model = LinearGaussianStateSpace.from_continuous(
            jnp.asarray(drift),
            jnp.asarray(diffusion),
            jnp.asarray(times),
            jnp.asarray(obs),
            jnp.asarray(noise),
            initial_covariance=jnp.asarray(p0),
        )
        jax_smoothed = jax_model.smooth.results(jnp.asarray(y))
        assert jax_smoothed.ok
        np.testing.assert_allclose(
            np.asarray(jax_smoothed.value.means), smoothed.value.means, rtol=1e-10, atol=1e-10
        )


def _continuous_problem():
    """Drift, diffusion, times, H, R and m₀ of a stable two-state SDE, with y."""
    return (
        np.array([[-0.9, 0.3], [-0.2, -0.6]]),
        np.array([[0.5, 0.1], [0.1, 0.4]]),
        np.array([0.0, 0.3, 0.7, 1.2]),
        np.array([[1.0, 0.2]]),
        np.array([[0.3]]),
        np.array([0.1, -0.2]),
    ), np.array([[0.2], [0.1], [-0.1], [0.3]])


def _replace(args, position, value):
    return tuple(value if i == position else a for i, a in enumerate(args))


_UNSTABLE = np.array([[0.4, 0.3], [-0.2, -0.6]])
FAILED_DISCRETIZATIONS = {
    # name: (argument position, replacement, keyword options, status)
    "indefinite diffusion": (1, -np.eye(2), {}, stx.Status.VIOLATED),
    "nonfinite drift": (0, np.array([[-0.9, np.nan], [-0.2, -0.6]]), {}, stx.Status.UNRESOLVED),
    "nonfinite diffusion": (1, np.array([[np.nan, 0.1], [0.1, 0.4]]), {}, stx.Status.UNRESOLVED),
    "repeated time": (2, np.array([0.0, 0.3, 0.3, 1.2]), {}, stx.Status.VIOLATED),
    "decreasing time": (2, np.array([0.0, 0.7, 0.3, 1.2]), {}, stx.Status.VIOLATED),
    "nonfinite time": (2, np.array([0.0, np.nan, 0.7, 1.2]), {}, stx.Status.UNRESOLVED),
    "overflowing step": (0, 2000 * np.eye(2), {}, stx.Status.UNRESOLVED),
    "unstable stationary prior": (
        0,
        _UNSTABLE,
        {"initial_covariance": "stationary"},
        stx.Status.VIOLATED,
    ),
}


def _continuous_likelihood(y, options):
    def run(drift, diffusion, times, h, r, mean):
        model = LinearGaussianStateSpace.from_continuous(
            drift, diffusion, times, h, r, mean, **options
        )
        return model.log_likelihood.results(y)

    return run


@pytest.mark.parametrize("case", list(FAILED_DISCRETIZATIONS))
def test_failed_discretization_has_no_finite_jax_derivative(case):
    position, value, options, status = FAILED_DISCRETIZATIONS[case]
    healthy, y = _continuous_problem()
    failed = _replace(healthy, position, value)
    run = _continuous_likelihood(jnp.asarray(y), options)

    def fn(*args):
        return run(*args).value

    inputs = tuple(map(jnp.asarray, failed))
    argnums = tuple(range(len(inputs)))
    result = run(*inputs)
    assert result.status == status, result
    assert np.isnan(result.value)
    for gradients in (
        jax.grad(fn, argnums)(*inputs),
        jax.jit(jax.grad(fn, argnums))(*inputs),
    ):
        for name, gradient in zip(("A", "Q", "times", "H", "R", "m0"), gradients, strict=True):
            assert np.isnan(gradient).all(), (name, gradient)
    # A tangent in any one argument, including a time, has no finite derivative.
    _, tangent = jax.jvp(fn, inputs, (jnp.ones_like(inputs[0]), *map(jnp.zeros_like, inputs[1:])))
    assert np.isnan(tangent)
    count = len(inputs)
    directions = tuple(
        jnp.stack([jnp.full_like(a, float(i == j)) for j in range(count)])
        for i, a in enumerate(inputs)
    )
    _, tangents = jax.jit(jax.vmap(lambda d: jax.jvp(fn, inputs, d)))(directions)
    assert np.isnan(tangents).all(), tangents


@pytest.mark.parametrize("case", list(FAILED_DISCRETIZATIONS))
def test_failed_discretization_lane_leaves_healthy_lane_derivatives(case):
    position, value, options, _ = FAILED_DISCRETIZATIONS[case]
    healthy, y = _continuous_problem()
    run = _continuous_likelihood(jnp.asarray(y), options)

    def fn(*args):
        return run(*args).value

    argnums = tuple(range(len(healthy)))
    lanes = tuple(
        jnp.stack((jnp.asarray(a), jnp.asarray(b)))
        for a, b in zip(healthy, _replace(healthy, position, value), strict=True)
    )
    values, gradients = jax.jit(jax.vmap(jax.value_and_grad(fn, argnums)))(*lanes)
    expected_value, expected = jax.value_and_grad(fn, argnums)(*map(jnp.asarray, healthy))
    assert np.isfinite(expected_value)
    np.testing.assert_allclose(values[0], expected_value, rtol=1e-13, atol=0)
    assert np.isnan(values[1])
    for actual, reference in zip(gradients, expected, strict=True):
        assert np.isfinite(reference).all()
        np.testing.assert_allclose(actual[0], reference, rtol=1e-12, atol=1e-14)
        assert np.isnan(actual[1]).all()
    directions = tuple(jnp.stack((jnp.ones_like(a[0]), jnp.ones_like(a[0]))) for a in lanes)
    _, tangents = jax.jit(jax.vmap(lambda a, d: jax.jvp(fn, a, d)))(lanes, directions)
    reverse = sum(jnp.sum(g) for g in expected)
    np.testing.assert_allclose(tangents[0], reverse, rtol=1e-12)
    assert np.isnan(tangents[1])


def test_healthy_continuous_derivatives_match_finite_differences():
    healthy, y = _continuous_problem()
    run = _continuous_likelihood(jnp.asarray(y), {})

    def fn(*args):
        return run(*args).value

    inputs = tuple(map(jnp.asarray, healthy))
    rng = np.random.default_rng(136)
    directions = [rng.normal(size=a.shape) * 0.1 for a in healthy]
    directions[1] = (directions[1] + directions[1].T) / 2
    gradients = jax.jit(jax.grad(fn, tuple(range(len(inputs)))))(*inputs)
    _, tangent = jax.jit(jax.jvp, static_argnums=0)(fn, inputs, tuple(map(jnp.asarray, directions)))
    reverse = sum(np.sum(g * d) for g, d in zip(gradients, directions, strict=True))
    np.testing.assert_allclose(tangent, reverse, rtol=1e-12)
    step = 1e-6
    with stx.use_backend("numpy"):
        numpy_run = _continuous_likelihood(y, {})
        plus = numpy_run(*(a + step * d for a, d in zip(healthy, directions, strict=True)))
        minus = numpy_run(*(a - step * d for a, d in zip(healthy, directions, strict=True)))
    np.testing.assert_allclose(tangent, (plus.value - minus.value) / (2 * step), rtol=1e-7)


@pytest.mark.torch
@pytest.mark.parametrize("case", [None, *FAILED_DISCRETIZATIONS])
def test_failed_discretization_has_no_finite_torch_gradient(case):
    torch = pytest.importorskip("torch")
    healthy, y = _continuous_problem()
    options: dict[str, Any] = {}
    args = healthy
    if case is not None:
        position, value, options, status = FAILED_DISCRETIZATIONS[case]
        args = _replace(healthy, position, value)
    tensors = tuple(torch.tensor(a, requires_grad=True) for a in args)
    with stx.use_backend("torch"):
        result = _continuous_likelihood(torch.tensor(y), options)(*tensors)
        gradients = torch.autograd.grad(result.value, tensors)
    if case is not None:
        assert result.status == status, result
        assert torch.isnan(result.value)
        for gradient in gradients:
            assert torch.isnan(gradient).all(), (case, gradient)
        return
    assert result.ok
    run = _continuous_likelihood(jnp.asarray(y), {})
    expected = jax.grad(lambda *a: run(*a).value, tuple(range(len(args))))(*map(jnp.asarray, args))
    for actual, reference in zip(gradients, expected, strict=True):
        np.testing.assert_allclose(actual.numpy(), reference, rtol=1e-12, atol=1e-14)


SINGLE_TIME_FAILURES = {
    # name: (argument position, replacement, keyword options)
    "indefinite diffusion": (1, -np.eye(2), {}),
    "nonfinite drift": (0, np.array([[-0.9, np.nan], [-0.2, -0.6]]), {}),
    "nonfinite time": (2, np.array([np.nan]), {}),
    "unstable stationary prior": (0, _UNSTABLE, {"initial_covariance": "stationary"}),
}
SINGLE_TIME_QUERIES = ["log_likelihood", "filter", "parallel", "smooth", "sample"]


def _single_time_problem(case=None):
    """One observation time, where the sampled transitions are empty."""
    args, y = _continuous_problem()
    args = _replace(args, 2, args[2][:1])
    options: dict[str, Any] = {}
    if case is not None:
        position, value, options = SINGLE_TIME_FAILURES[case]
        args = _replace(args, position, value)
    return args, y[:1], options


def _single_time_query(query, y, options):
    def run(*args):
        model = LinearGaussianStateSpace.from_continuous(*args, **options)
        if query == "sample":
            result = model.sample.results(3)
            return sum(x.sum() for x in result.value), result.status
        if query == "log_likelihood":
            result = model.log_likelihood.results(y)
            return result.value, result.status
        if query == "smooth":
            result = model.smooth.results(y)
        else:
            result = model.filter.results(y, parallel=query == "parallel")
        return result.value.log_likelihood + result.value.means.sum(), result.status

    return run


@pytest.mark.parametrize("query", SINGLE_TIME_QUERIES)
@pytest.mark.parametrize("case", list(SINGLE_TIME_FAILURES))
def test_failed_single_time_discretization_has_no_finite_jax_derivative(case, query):
    healthy, y, _ = _single_time_problem()
    failed, _, options = _single_time_problem(case)
    run = _single_time_query(query, jnp.asarray(y), options)

    def fn(*args):
        return run(*args)[0]

    argnums = tuple(range(len(failed)))
    inputs = tuple(map(jnp.asarray, failed))
    value, status = run(*inputs)
    assert status != stx.Status.OK
    assert np.isnan(value)
    for gradients in (jax.grad(fn, argnums)(*inputs), jax.jit(jax.grad(fn, argnums))(*inputs)):
        for name, gradient in zip(("A", "Q", "times", "H", "R", "m0"), gradients, strict=True):
            assert np.isnan(gradient).all(), (name, gradient)
    lanes = tuple(
        jnp.stack((jnp.asarray(a), jnp.asarray(b))) for a, b in zip(healthy, failed, strict=True)
    )
    values, gradients = jax.jit(jax.vmap(jax.value_and_grad(fn, argnums)))(*lanes)
    expected_value, expected = jax.value_and_grad(fn, argnums)(*map(jnp.asarray, healthy))
    np.testing.assert_allclose(values[0], expected_value, rtol=1e-13, atol=0)
    assert np.isnan(values[1])
    for actual, reference in zip(gradients, expected, strict=True):
        assert np.isfinite(reference).all()
        np.testing.assert_allclose(actual[0], reference, rtol=1e-12, atol=1e-14)
        assert np.isnan(actual[1]).all()


@pytest.mark.parametrize("query", SINGLE_TIME_QUERIES)
def test_healthy_single_time_derivatives_ignore_the_dynamics(query):
    args, y, _ = _single_time_problem()
    run = _single_time_query(query, jnp.asarray(y), {})

    def fn(*a):
        return run(*a)[0]

    inputs = tuple(map(jnp.asarray, args))
    value, status = run(*inputs)
    assert status == stx.Status.OK
    gradients = jax.jit(jax.grad(fn, tuple(range(len(inputs)))))(*inputs)
    # One time has no interval, so the density never reads A, Q or the time.
    for gradient in gradients[:3]:
        np.testing.assert_array_equal(gradient, 0)
    assert all(np.isfinite(g).all() and np.any(g != 0) for g in gradients[3:])
    rng = np.random.default_rng(1)
    directions = [rng.normal(size=a.shape) * 0.1 for a in args]
    directions[1] = (directions[1] + directions[1].T) / 2
    _, tangent = jax.jvp(fn, inputs, tuple(map(jnp.asarray, directions)))
    reverse = sum(np.sum(g * d) for g, d in zip(gradients, directions, strict=True))
    np.testing.assert_allclose(tangent, reverse, rtol=1e-12)
    if query == "sample":
        return  # NumPy draws a different trajectory from the same key.
    step = 1e-6
    with stx.use_backend("numpy"):
        numpy_run = _single_time_query(query, y, {})
        plus = numpy_run(*(a + step * d for a, d in zip(args, directions, strict=True)))[0]
        minus = numpy_run(*(a - step * d for a, d in zip(args, directions, strict=True)))[0]
    np.testing.assert_allclose(tangent, (plus - minus) / (2 * step), rtol=1e-7)


@pytest.mark.torch
@pytest.mark.parametrize("query", SINGLE_TIME_QUERIES)
@pytest.mark.parametrize("case", [None, *SINGLE_TIME_FAILURES])
def test_failed_single_time_discretization_has_no_finite_torch_gradient(case, query):
    torch = pytest.importorskip("torch")
    args, y, options = _single_time_problem(case)
    tensors = tuple(torch.tensor(a, requires_grad=True) for a in args)
    with stx.use_backend("torch"):
        value, status = _single_time_query(query, torch.tensor(y), options)(*tensors)
        gradients = torch.autograd.grad(value, tensors)
    if case is not None:
        assert status != stx.Status.OK
        assert torch.isnan(value)
        for gradient in gradients:
            assert torch.isnan(gradient).all(), (case, gradient)
        return
    assert status == stx.Status.OK
    for gradient in gradients[:3]:
        assert (gradient == 0).all()
    if query == "sample":
        assert all(torch.isfinite(g).all() for g in gradients)
        return  # JAX draws a different trajectory from the same key.
    run = _single_time_query(query, jnp.asarray(y), {})
    expected = jax.grad(lambda *a: run(*a)[0], tuple(range(len(args))))(*map(jnp.asarray, args))
    for actual, reference in zip(gradients, expected, strict=True):
        np.testing.assert_allclose(actual.numpy(), reference, rtol=1e-12, atol=1e-14)


@pytest.fixture
def torch_default_single():
    """PyTorch's own default dtype, under which Python constants become float32."""
    torch = pytest.importorskip("torch")
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def _likelihoods(model, y, mask):
    return {
        "log_likelihood": model.log_likelihood.results(y, mask=mask),
        "filter": model.filter.results(y, mask=mask),
        "parallel": model.filter.results(y, mask=mask, parallel=True),
        "smooth": model.smooth.results(y, mask=mask),
    }


@pytest.mark.torch
@pytest.mark.usefixtures("torch_default_single")
@pytest.mark.parametrize("complex", [False, True])
@pytest.mark.parametrize("missing", [False, True])
def test_torch_double_likelihood_matches_exact_density(complex, missing):
    torch = pytest.importorskip("torch")
    args, y = problem(n=7, complex=complex)
    mask = np.random.default_rng(7).random(y.shape) > 0.35 if missing else None
    expected = dense_reference(args, y, mask)[3]
    with stx.use_backend("torch"):
        model = LinearGaussianStateSpace(*map(torch.tensor, args))
        answers = _likelihoods(model, torch.tensor(y), None if mask is None else torch.tensor(mask))
    jax_model = LinearGaussianStateSpace(*map(jnp.asarray, args))
    jax_answers = _likelihoods(
        jax_model, jnp.asarray(y), None if mask is None else jnp.asarray(mask)
    )
    for name, result in answers.items():
        assert result.ok, (name, result)
        value = result.value if name == "log_likelihood" else result.value.log_likelihood
        assert value.dtype == torch.float64, name
        np.testing.assert_allclose(value.numpy(), expected, rtol=1e-12, atol=0, err_msg=name)
        jax_value = jax_answers[name].value
        jax_value = jax_value if name == "log_likelihood" else jax_value.log_likelihood
        np.testing.assert_allclose(value.numpy(), jax_value, rtol=1e-13, atol=0, err_msg=name)


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_single_precision_likelihood_keeps_its_dtype(backend, dtype):
    complex = np.dtype(dtype).kind == "c"
    args, y = problem(n=5, complex=complex)
    mask = np.array([[1, 0], [0, 0], [1, 1], [0, 1], [1, 0]], bool)
    expected = dense_reference(args, y, mask)[3]
    model = LinearGaussianStateSpace(*(backend.array(a.astype(dtype)) for a in args))
    answers = _likelihoods(model, backend.array(y.astype(dtype)), backend.array(mask))
    for name, result in answers.items():
        assert result.ok, (name, result)
        value = to_host_array(
            result.value if name == "log_likelihood" else result.value.log_likelihood
        )
        assert value.dtype == np.float32, (name, value.dtype)
        np.testing.assert_allclose(value, expected, rtol=2e-5, err_msg=name)


def _hermitian(a):
    return (a + a.conj().swapaxes(-1, -2)) / 2


@pytest.mark.torch
@pytest.mark.usefixtures("torch_default_single")
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 8, 16])
@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
@pytest.mark.parametrize("missing", [False, True])
def test_torch_complex_parallel_filter_matches_sequential_and_exact(n, dtype, missing):
    torch = pytest.importorskip("torch")
    args, y = problem(n=n, complex=True)
    mask = np.random.default_rng(n).random(y.shape) > 0.35 if missing else None
    reference = dense_reference(args, y, mask)
    single = dtype == "complex64"
    tolerance = 2e-5 if single else 1e-12
    tensors = tuple(
        torch.tensor(a).to(getattr(torch, dtype)).requires_grad_(True) for a in (*args, y)
    )
    answers = []
    with stx.use_backend("torch"):
        model = LinearGaussianStateSpace(*tensors[:-1])
        for parallel in (True, False):
            result = model.filter.results(
                tensors[-1], mask=None if mask is None else torch.tensor(mask), parallel=parallel
            )
            assert result.ok, (parallel, result)
            assert result.value.log_likelihood.dtype == (torch.float32 if single else torch.float64)
            gradients = torch.autograd.grad(result.value.log_likelihood, tensors)
            answers.append((result.value, gradients))
    (parallel, parallel_gradients), (sequential, sequential_gradients) = answers
    for state in (parallel, sequential):
        np.testing.assert_allclose(
            state.log_likelihood.detach(), reference[3], rtol=tolerance, atol=tolerance
        )
        np.testing.assert_allclose(
            state.means[-1].detach(), reference[0][-1], rtol=tolerance, atol=tolerance
        )
        np.testing.assert_allclose(
            state.covariances[-1].detach(), reference[1][-1], rtol=tolerance, atol=tolerance
        )
    for a, b in zip(jax.tree.leaves(parallel), jax.tree.leaves(sequential), strict=True):
        np.testing.assert_allclose(a.detach(), b.detach(), rtol=tolerance, atol=tolerance)
    # Both methods agree on Hermitian covariances, so compare those gradients' Hermitian parts.
    for i, (a, b) in enumerate(zip(parallel_gradients, sequential_gradients, strict=True)):
        a, b = a.numpy(), b.numpy()
        if i in (1, 3, 5):
            a, b = _hermitian(a), _hermitian(b)
        scale = max(1.0, np.abs(b).max(initial=0))
        np.testing.assert_allclose(a, b, rtol=0, atol=(5e-4 if single else 1e-10) * scale)


@pytest.mark.parametrize("name", ["bilinear_step", "zoh_step"])
def test_step_checks_both_outputs(name):
    step = getattr(stx.state_space, name)
    with stx.use_backend("numpy"), np.errstate(all="ignore"):
        a = stx.diag(np.array([-1.0]))
        result = step.results(a, np.ones(1), 1.0)
        assert result.ok
        expected = 1 / 3 if name == "bilinear_step" else np.exp(-1.0)
        np.testing.assert_allclose(stx.to_dense(result.value[0]), [[expected]], rtol=1e-14)
        np.testing.assert_allclose(result.value[1], [1 - expected], rtol=1e-14)
        failure = step.results(a, np.array([np.inf]), 1.0)
        assert failure.status == stx.Status.UNRESOLVED
        assert np.isnan(failure.value[0].values).all()
        pole = 2.0 if name == "bilinear_step" else 1000.0
        failure = step.results(stx.diag(np.array([pole])), np.zeros(1), 1.0)
        assert not failure.ok
        assert np.isnan(failure.value[1]).all()


def test_parallel_smoothing_and_likelihood():
    with stx.use_backend("numpy"):
        unit = np.eye(1)
        model = LinearGaussianStateSpace(0.5 * unit, unit, unit, unit)
        y = np.array([[1.0], [-0.5], [0.2]])
        expected = model.smooth(y)
        actual = model.smooth(y, parallel=True)
        for name in ("means", "covariances", "cross_covariances", "log_likelihood"):
            np.testing.assert_allclose(
                getattr(actual, name), getattr(expected, name), atol=1e-13, rtol=1e-13
            )
        np.testing.assert_allclose(
            model.log_likelihood(y, parallel=True), expected.log_likelihood, rtol=1e-13
        )


@pytest.mark.parametrize("name", ["bilinear_step", "zoh_step"])
def test_failed_step_masks_reverse_derivatives(name):
    step = getattr(stx.state_space, name)

    def transition(rate):
        a, _ = step(stx.diag(rate), jnp.array([jnp.inf]), 1.0)
        return a.values.sum()

    def forcing(b):
        _, value = step(stx.diag(jnp.array([-1.0])), b, 1.0)
        return value.sum()

    assert jnp.isnan(jax.grad(transition)(jnp.array([-1.0]))).all()
    assert jnp.isnan(jax.grad(forcing)(jnp.array([jnp.inf]))).all()
    assert jnp.isfinite(jax.grad(forcing)(jnp.ones(1))).all()
