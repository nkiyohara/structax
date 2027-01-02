"""Scalar innovations are divided, with every check of the general factorization."""

from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx
from structax.api.defaults import default_rules
from structax.errors import PlanningError
from structax.state_space import LinearGaussianStateSpace, _numerics

LENGTH = 6
MASK = np.array([True, True, False, True, False, True])[:, None]


@pytest.fixture
def factored(monkeypatch):
    """Evaluate a function on the general route, which factors even a 1×1 innovation."""
    original = _numerics._pd

    def general(*args, scalar=False, **options):
        return original(*args, **options)

    def evaluate(function, *args):
        with monkeypatch.context() as patch:
            patch.setattr(_numerics, "_pd", general)
            return function(*args)

    return evaluate


def problem(d, dtype=np.float64, varying=True):
    """Seeded F, Q, H, R, P₀ and y. Each time step has its own matrices if `varying`."""
    rng = np.random.default_rng(257 + d)
    steps = (LENGTH - 1, LENGTH) if varying else (1, 1)

    def spd(count, n):
        a = rng.normal(size=(count, n, n))
        return a @ a.swapaxes(-1, -2) / n + 0.3 * np.eye(n)

    f = 0.8 * np.eye(d) + 0.1 * rng.normal(size=(steps[0], d, d))
    q, r = spd(steps[0], d), spd(steps[1], 1)
    h = rng.normal(size=(steps[1], 1, d))
    if not varying:
        f, q, h, r = f[0], q[0], h[0], r[0]
    values = f, q, h, r, spd(1, d)[0], rng.normal(size=(LENGTH, 1))
    return tuple(x.astype(dtype) for x in values)


def run(args, mask=None, *, parallel=False, **options):
    f, q, h, r, p, y = args
    model = LinearGaussianStateSpace(f, q, h, r, initial_covariance=p, **options)
    return model.filter.results(y, mask=mask, parallel=parallel, return_predictions=True)


def textbook(args, mask=MASK, xp=np):
    """P − P hᴴ h P / s without a solver, a Joseph update or a status."""
    f, q, h, r, p, y = args
    d = p.shape[-1]
    f, q = (xp.broadcast_to(x, (LENGTH - 1, d, d)) for x in (f, q))
    h, r = xp.broadcast_to(h, (LENGTH, 1, d)), xp.broadcast_to(r, (LENGTH, 1, 1))
    mean, total, means, covariances = xp.zeros_like(p[0]), 0.0, [], []
    for t in range(LENGTH):
        if t:
            mean, p = f[t - 1] @ mean, f[t - 1] @ p @ f[t - 1].T + q[t - 1]
        if mask[t, 0]:
            row = h[t, 0]
            cross = p @ row
            s = row @ cross + r[t, 0, 0]
            e = y[t, 0] - row @ mean
            mean, p = mean + cross * e / s, p - xp.outer(cross, cross) / s
            total = total - (xp.log(2 * np.pi * s) + e * e / s) / 2
        means.append(mean)
        covariances.append(p)
    return xp.stack(means), xp.stack(covariances), total


def check_states(result, expected, truth, dtype):
    assert result.status == expected.status == stx.Status.OK
    tolerance = 400 * np.finfo(dtype).eps
    for a, b in zip(jax.tree.leaves(result.value), jax.tree.leaves(expected.value), strict=True):
        a, b = to_host_array(a), to_host_array(b)
        assert a.dtype == b.dtype == dtype
        np.testing.assert_allclose(a, b, rtol=tolerance, atol=tolerance)
    state = result.value
    for a, b in zip((state.means, state.covariances, state.log_likelihood), truth, strict=True):
        np.testing.assert_allclose(to_host_array(a), b, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("d", range(1, 9))
def test_every_state_dimension_matches_the_factored_route(factored, d, dtype, parallel):
    args = problem(d, dtype)
    with stx.use_backend("numpy"):
        result = run(args, MASK, parallel=parallel)
        expected = factored(lambda: run(args, MASK, parallel=parallel))
    check_states(result, expected, textbook(problem(d)), dtype)


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize(("dtype", "varying"), [(np.float32, True), (np.float64, False)])
def test_backends_match_the_factored_route(backend, factored, varying, dtype, parallel):
    args = tuple(map(backend.array, problem(3, dtype, varying)))
    mask = backend.array(MASK)
    result = run(args, mask, parallel=parallel)
    expected = factored(lambda: run(args, mask, parallel=parallel))
    check_states(result, expected, textbook(problem(3, varying=varying)), dtype)


def loss(state):
    return state.log_likelihood + jnp.sum(jnp.sin(state.means)) + jnp.sum(state.covariances**2)


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize(("d", "dtype"), [(1, np.float32), (8, np.float64)])
def test_mapped_derivatives_match_the_factored_route(factored, d, dtype, parallel):
    args = tuple(map(jnp.asarray, problem(d, dtype)))
    lanes = jax.tree.map(lambda x: jnp.stack((x, 0.9 * x)), args)

    def derivatives(args):
        def value(args):
            return loss(run(args, MASK, parallel=parallel).value)

        reverse = jax.value_and_grad(value)(args)
        return reverse, jax.jvp(value, (args,), (jax.tree.map(jnp.cos, args),))[1]

    def evaluate():
        return jax.jit(jax.vmap(derivatives))(lanes)

    (values, gradients), tangents = actual = evaluate()
    tolerance = 4000 * np.finfo(dtype).eps
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(factored(evaluate)), strict=True):
        assert a.dtype == b.dtype == dtype
        np.testing.assert_allclose(a, b, rtol=tolerance, atol=tolerance)

    def reference(args):
        means, covariances, likelihood = textbook(args, xp=jnp)
        return likelihood + jnp.sum(jnp.sin(means)) + jnp.sum(covariances**2)

    exact = tuple(map(jnp.asarray, problem(d)))
    value, gradient = jax.value_and_grad(reference)(exact)
    np.testing.assert_allclose(values[0], value, rtol=tolerance)
    # Symmetric inputs are projected before use, so compare the symmetric parts.
    for i, (a, b) in enumerate(zip(gradients, gradient, strict=True)):
        a = a[0]
        if i in (1, 3, 4):
            a, b = (x + x.swapaxes(-1, -2) for x in (a, b))
        np.testing.assert_allclose(a, b, rtol=tolerance, atol=tolerance)
    directions = jax.tree.map(jnp.cos, exact)
    _, tangent = jax.jvp(reference, (exact,), (directions,))
    np.testing.assert_allclose(tangents[0], tangent, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("parallel", [False, True])
def test_complex_models_match_the_factored_route(backend, factored, parallel):
    rng = np.random.default_rng(257)
    phase = np.exp(1j * rng.normal(size=(1, 3)))
    f, q, h, r, p, y = problem(3, varying=False)
    q = q + 0.1j * (np.tri(3) - np.tri(3).T)
    args = (f + 0.1j * np.eye(3), q, h * phase, r + 0j, p + 0j, y * 1j)
    args = tuple(map(backend.array, args))
    result = run(args, parallel=parallel)
    expected = factored(lambda: run(args, parallel=parallel))
    assert result.status == expected.status == stx.Status.OK
    for a, b in zip(jax.tree.leaves(result.value), jax.tree.leaves(expected.value), strict=True):
        a, b = to_host_array(a), to_host_array(b)
        assert a.dtype == b.dtype
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)


def innovations(array, variance, r=0.0, *, limits=None, verify=True):
    """Innovations S = P + r of one-state models with h = y = 1, one lane per variance."""
    variance = np.asarray(variance)

    def lanes(x, *shape):
        x = np.broadcast_to(np.asarray(x, dtype=variance.dtype), variance.shape)
        return array(x.reshape(-1, *shape).copy())

    return _numerics._innovation(
        lanes(0, 1),
        lanes(variance, 1, 1),
        lanes(1, 1, 1),
        lanes(r, 1, 1),
        lanes(1, 1),
        limits=stx.Limits() if limits is None else limits,
        rules=default_rules,
        verify_residuals=verify,
    )


@pytest.mark.parametrize("verify", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_extreme_innovations_fail_like_the_factored_route(backend, factored, dtype, verify):
    info = np.finfo(dtype)
    bad = [0, -0.0, -1, -info.tiny, -info.smallest_subnormal, np.inf, -np.inf, np.nan, info.max]
    good = [info.tiny * 8, info.eps, 1 / 3, 1, info.max**0.5]
    # A subnormal innovation may be flushed to zero, but never yields a wrong success.
    subnormal = [info.smallest_subnormal, info.tiny / 4]
    variance = np.array(bad + good + subnormal, dtype=dtype)
    # Doubling the largest variance overflows. Other products here are exact.
    noise = np.where(variance == info.max, variance, 0)

    def evaluate():
        with np.errstate(all="ignore"):
            return innovations(backend.array, variance, r=noise, verify=verify)

    result, expected = evaluate(), factored(evaluate)
    status = to_host_array(result.status)
    np.testing.assert_array_equal(status, to_host_array(expected.status))
    np.testing.assert_array_equal(status[: len(bad)], int(stx.Status.UNRESOLVED))
    np.testing.assert_array_equal(status[len(bad) : -len(subnormal)], int(stx.Status.OK))
    gain, term = to_host_array(result.gain)[:, 0, 0], to_host_array(result.likelihood_term)
    np.testing.assert_array_equal(gain[status != 0], 0)
    np.testing.assert_array_equal(term[status != 0], 0)
    ok = status == 0
    # Without noise the gain is P / S = 1.
    np.testing.assert_allclose(gain[ok], 1, rtol=4 * info.eps)
    s = variance[ok].astype(np.longdouble)
    np.testing.assert_allclose(term[ok], np.log(s) + 1 / s, rtol=8 * info.eps)


def test_residual_check_still_rejects_a_lost_quotient(backend, factored):
    # P h = 1e-160 and S = 1e200. The gain underflows, which only the residual shows.
    lanes = np.array([1.0, 1e-160])

    def status(verify):
        noise = np.array([1.0, 1e200])
        return to_host_array(innovations(backend.array, lanes, r=noise, verify=verify).status)

    np.testing.assert_array_equal(status(True), [0, 2])
    np.testing.assert_array_equal(factored(status, True), [0, 2])
    np.testing.assert_array_equal(status(False), [0, 0])


LARGE = {
    "float32": (np.float32, 1.0, 8e18, 8e18**2),
    "float64": (np.float64, 1.0, 6e153, 6e153**2),
    "precise sensor": (np.float32, 1.5 * 2.0**40, 2.0**43, 2.0**40),
}


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("verify", [False, True])
@pytest.mark.parametrize("case", LARGE)
def test_innovation_above_the_reciprocal_range(backend, case, verify, parallel):
    # 1/S is subnormal here. JAX 0.10 on CPUs flushed it, which lost the whole gain.
    dtype, prior, h, noise = LARGE[case]
    values = (1, 1, h, noise, prior, h)
    f, q, h, r, p, y = (np.array([[v]], dtype=dtype) for v in values)
    assert h[0, 0] ** 2 * p[0, 0] + r[0, 0] > 1 / np.finfo(dtype).tiny

    def states(f, q, h, r, p, y):
        result = run((f, q, h, r, p, y), parallel=parallel, verify_residuals=verify)
        state = result.value
        return state.means, state.covariances, state.log_likelihood, result.status

    args = tuple(map(backend.array, (f, q, h, r, p, y)))
    outputs = [states(*args)]
    if backend.name == "jax":
        # The compiler sees the model as arguments, then as constants.
        outputs += [jax.jit(states)(*args), jax.jit(lambda y: states(*args[:-1], y))(args[-1])]

    hx, rx, px, yx = (Fraction(float(x[0, 0])) for x in (h, r, p, y))
    s = hx * hx * px + rx
    likelihood = -(np.log(2 * np.pi) + np.log(float(s)) + float(yx * yx / s)) / 2
    eps = float(np.finfo(dtype).eps)
    for mean, covariance, term, status in outputs:
        assert int(status) == stx.Status.OK
        np.testing.assert_allclose(to_host_array(mean), float(px * hx * yx / s), rtol=8 * eps)
        # A rounding error in K enters the Joseph form squared, in units of P.
        np.testing.assert_allclose(
            to_host_array(covariance),
            float(px * rx / s),
            rtol=8 * eps,
            atol=8 * eps**2 * float(px),
        )
        np.testing.assert_allclose(to_host_array(term), likelihood, rtol=8 * eps)


@pytest.mark.parametrize("verify", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_columns_share_a_large_divisor(backend, dtype, verify):
    info = np.finfo(dtype)
    tiny, top = float(info.tiny), 1 / float(info.tiny)
    divisors = np.array([1, 0.5 * top, top, 1.001 * top, 1.7 * top, 2 * top, 3.99 * top], dtype)
    rhs = np.stack([divisors, divisors / 3, -divisors * 1e-3, 0 * divisors, divisors / 7], -1)

    def solve(s, b):
        return _numerics._pd(s, b, stx.Limits(), default_rules, verify, per_step=True, scalar=True)

    if backend.name == "jax":
        solve = jax.jit(solve)
    s = backend.array(divisors[:, None, None])
    solution, logdet, status = solve(s, backend.array(rhs[:, None, :]))
    np.testing.assert_array_equal(to_host_array(status), 0)
    exact = rhs.astype(np.longdouble) / divisors[:, None]
    np.testing.assert_allclose(to_host_array(solution)[:, 0], exact, rtol=4 * info.eps)
    np.testing.assert_allclose(to_host_array(logdet), np.log(divisors), rtol=4 * info.eps)
    assert to_host_array(solution).dtype == to_host_array(logdet).dtype == dtype

    # A quotient below the range is lost at any scale. Scaling must not hide that by
    # losing the right-hand side as well.
    lost = np.broadcast_to(np.array([1, 2 * tiny], dtype), (len(divisors), 1, 2)) * 1
    lost[:, 0, 0] = divisors
    _, _, status = solve(s, backend.array(lost))
    np.testing.assert_array_equal(to_host_array(status)[1:], 2 if verify else 0)


def test_gradients_keep_a_large_divisor():
    # Scaling changes neither dx = (db − x dS) / S nor d log S = dS / S.
    top = 1 / float(np.finfo(np.float32).tiny)
    s = jnp.array([1.5 * top, 3.9 * top], dtype=jnp.float32)
    weights = jnp.array([3.0, -5.0, 7.0], dtype=jnp.float32) * 2**20
    b = jnp.stack([s, s / 3, 0 * s], -1)

    def loss(s, b):
        solution, logdet, _ = _numerics._pd(
            s[None, None], b[None], stx.Limits(), default_rules, True, per_step=True, scalar=True
        )
        return jnp.sum(solution * weights) + logdet

    ds, db = jax.jit(jax.vmap(jax.grad(loss, argnums=(0, 1))))(s, b)
    exact = np.asarray(s, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    x = np.asarray(b, dtype=np.float64) / exact[:, None]
    np.testing.assert_allclose(db, w / exact[:, None], rtol=1e-6)
    np.testing.assert_allclose(ds, (1 - x @ w) / exact, rtol=1e-6)


def test_scalar_plans_respect_the_limits(backend):
    one = np.ones(1)
    assert innovations(backend.array, one, limits=stx.Limits(max_dense_entries=0)).status[0] == 0
    with pytest.raises(PlanningError):
        innovations(backend.array, one, limits=stx.Limits(max_flops=1))


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("index", [1, 3, 4], ids=["process", "observation", "prior"])
def test_invalid_scalar_covariance_is_a_violation(backend, index, parallel):
    args = list(problem(1, varying=False))
    args[index] = -args[index]
    result = run(tuple(map(backend.array, args)), parallel=parallel)
    assert result.status == stx.Status.VIOLATED


@pytest.mark.parametrize("lanes", [(), (5,)], ids=["step", "batch"])
def test_only_matrix_innovations_are_factored(lanes):
    def solvers(m):
        d = 3
        unit = jnp.eye(m)
        mean, y = jnp.ones((*lanes, d)), jnp.ones((*lanes, m))
        p, h, r = (jnp.broadcast_to(x, (*lanes, *x.shape)) for x in (jnp.eye(d), unit[:, :1], unit))
        h = h * jnp.ones(d)

        def value(mean, p, h, r, y):
            result = _numerics._innovation(
                mean, p, h, r, y, limits=stx.Limits(), rules=default_rules, verify_residuals=True
            )
            return jnp.sum(result.likelihood_term) + jnp.sum(result.gain)

        derivative = jax.value_and_grad(value, argnums=(0, 1, 2, 3, 4))
        graph = str(jax.make_jaxpr(derivative)(mean, p, h, r, y))
        return {name for name in ("cholesky", "triangular_solve") if f"= {name}" in graph}

    assert solvers(1) == set()
    assert solvers(2) == {"cholesky", "triangular_solve"}


@pytest.mark.parametrize("parallel", [False, True])
def test_single_precision_overflow_recovers_exact_gradients(parallel):
    args = tuple(map(jnp.asarray, problem(2, np.float32, varying=False)))

    def results(h):
        return run((*args[:2], h, *args[3:]), parallel=parallel)

    def recovered(h, scale):
        fallback = results(scale * args[2])
        return loss(stx.recover(results(h), fallback).value)

    @jax.jit
    def evaluate(h, one):
        return (
            results(h).status,
            jax.grad(lambda s: loss(results(s * args[2]).value))(one),
            jax.grad(recovered, argnums=(0, 1))(h, one),
            jax.grad(lambda s: recovered(s * h, s))(one),
            jax.grad(lambda h: results(h).value.log_likelihood)(h),
        )

    # h P hᴴ leaves float32, as h of 1e160 does in float64.
    h = jnp.full((1, 2), 1e25, dtype=jnp.float32)
    status, expected, (rejected, kept), shared, active = evaluate(h, jnp.float32(1))
    assert status == stx.Status.UNRESOLVED
    np.testing.assert_array_equal(rejected, 0)
    np.testing.assert_allclose(kept, expected, rtol=1e-6)
    np.testing.assert_allclose(shared, expected, rtol=1e-6)
    assert np.isnan(active).all()


@pytest.mark.torch
@pytest.mark.parametrize("parallel", [False, True])
def test_torch_fullgraph_matches_the_factored_route(factored, parallel):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        args = tuple(torch.tensor(x, requires_grad=True) for x in problem(2, varying=False))

        def value(*args):
            state = run(args, parallel=parallel).value
            return state.log_likelihood + state.means.sin().sum() + state.covariances.sum()

        compiled = torch.compile(value, backend="eager", fullgraph=True, isolate_recompiles=True)
        expected = factored(value, *args)
        expected_grads = torch.autograd.grad(expected, args)
        for function in (value, compiled):
            actual = function(*args)
            torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
            for a, b in zip(torch.autograd.grad(actual, args), expected_grads, strict=True):
                torch.testing.assert_close(a, b, rtol=1e-11, atol=1e-11)
