"""Acceptance workloads for the fixed-shape Gaussian stream."""

import warnings
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_close, to_host_array

import structax as stx
from structax import kernels
from structax.backends import scaled_mul3
from structax.distributions import Gaussian, OnlineGaussian, _online_rows, _online_update
from structax.distributions._online_noise import prepare_whitener
from structax.distributions._online_rows import block_resolution
from structax.distributions._online_update import (
    BandedGramUpdate,
    Buffer,
    Slot,
    Storage,
    plan_update,
)
from structax.kernels.factor_updates import cholesky_update
from structax.result import worst_status

pytestmark = pytest.mark.parametrize("dtype", [np.float32, np.float64])


def arrays(backend, dtype):
    return lambda x: backend.array(np.asarray(x, dtype=dtype))


def check(actual, expected):
    assert_close(actual, expected, rtol=5e-5, atol=3e-6)


def grad(backend, function, x):
    if backend.name == "jax":
        return jax.jit(jax.grad(function))(x)
    import torch

    return torch.func.grad(function)(x)


def test_dense_regression(backend, dtype):
    a = arrays(backend, dtype)
    prior = Gaussian.from_covariance(stx.dense(a([[1, 0.25], [0.25, 2]])), mean=a([0.1, 0.3]))
    initial = prior.online()
    assert isinstance(initial, OnlineGaussian)
    h = a([[1.0, 2.0], [0.3, -1.0], [0.4, 0.2]])
    y = a([1.0, 2.0, 3.0])
    noise = a([[1.0, 0.0, 0.0], [0.0, 0.8, 0.2], [0.0, 0.2, 0.4]])

    def run(y):
        first = initial.condition(stx.dense(h[:1]), y[:1], noise=1.0)
        return first.condition(stx.dense(h[1:]), y[1:], noise=stx.dense(noise[1:, 1:]))

    def batch(y):
        return prior.condition(stx.dense(h), y, noise=stx.dense(noise))

    state, reference = run(y), batch(y)
    assert state.status == stx.Status.OK
    event = a([0.2, 0.4])
    for law in (state, state.as_gaussian()):
        check(law.mean(), reference.mean())
        check(law.variance(), reference.variance())
        check(law.log_prob(event), reference.log_prob(event))
        prediction = law.predict(stx.dense(h[:1]), noise=0.2, offset=a([0.1]))
        expected = reference.predict(stx.dense(h[:1]), noise=0.2, offset=a([0.1]))
        check(prediction.mean(), expected.mean())
        check(prediction.variance(), expected.variance())
    draws = state.sample(backend.key(11), num_samples=4096)
    assert draws.shape == (2, 4096)
    assert_close(to_host_array(draws).mean(axis=1), reference.mean(), rtol=0, atol=0.06)
    assert_close(to_host_array(draws).var(axis=1), reference.variance(), rtol=0, atol=0.06)
    s = to_host_array(state._factor)
    covariance = stx.compute(stx.linalg.dense_entries(reference.covariance))
    assert_close(s @ s.T, covariance, rtol=5e-5, atol=3e-6)
    check(state.variance(), np.sum(np.abs(s) ** 2, axis=1))
    if backend.name != "numpy":
        check(
            grad(backend, lambda y: run(y).mean().sum(), y),
            grad(backend, lambda y: batch(y).mean().sum(), y),
        )


@pytest.mark.parametrize("complex_data", [False, True])
def test_dense_stream_accuracy(dtype, complex_data):
    rng = np.random.default_rng(42)
    n, steps = 32, 64

    def draw(shape):
        value = rng.normal(size=shape).astype(dtype)
        if complex_data:
            value = value + 1j * rng.normal(size=shape).astype(dtype)
        return value

    root = draw((n, n)) / 8
    precision = root @ root.conj().T + np.eye(n, dtype=dtype)
    linear = draw((n, 2))
    prior = Gaussian.from_precision(stx.dense(precision), linear=linear)
    h, y = draw((steps, n)) / 8, draw((steps, 2))
    state = prior.online()
    tol = 100 * np.finfo(dtype).eps
    assert_close(state.mean(), np.linalg.solve(precision, linear), rtol=tol, atol=tol)
    for i in range(steps):
        state = state.condition(stx.dense(h[i : i + 1]), y[i : i + 1], noise=1.0)
    reference = prior.condition(stx.dense(h), y, noise=1.0)
    assert state.status == stx.Status.OK
    assert_close(state.mean(), reference.mean(), rtol=tol, atol=tol)
    assert_close(state.variance(), reference.variance(), rtol=tol, atol=tol)
    s = state._factor
    covariance = stx.compute(stx.linalg.dense_entries(reference.covariance))
    assert_close(s @ s.conj().T, covariance, rtol=tol, atol=tol)


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize(
    "p,h,w",
    [
        (1e-12, 1.0, 1e-12),
        (1e-12, 1e-24, 1e36),
        (1e12, 1e24, 1e-36),
        (1.0, 1e-19, 1e38),
        (1.0, 1e-20, 1e38),
        (1.0, 2e19, 2e-38),
    ],
)
def test_observation_units(backend, dtype, local, p, h, w):
    a = arrays(backend, dtype)
    prior = Gaussian.from_precision(stx.diag(a([p])))
    design = stx.diag(a([h]))
    initial = prior.online(observation_like=design if local else None)

    def update(t):
        return initial.condition(design, t * a([h]), noise_precision=a([w]))

    def mean(t):
        return update(t).mean()[0]

    # With y = t h, the posterior mean is t times the relative information gain.
    delta = h * h * w
    slope = delta / (p + delta)
    t = a(1)
    state = update(t)
    assert state.status == stx.Status.OK
    check(state.mean(), [slope])
    assert_close(state.variance(), [1 / (p + delta)], rtol=5e-5, atol=0)
    if backend.name == "jax":
        check(jax.jit(mean)(t), slope)
        check(jax.jvp(mean, (t,), (t,))[1], slope)
    if backend.name != "numpy":
        check(grad(backend, mean, t), slope)


@pytest.mark.parametrize("local", [False, True])
def test_complex_observation_units(backend, dtype, local):
    a = arrays(backend, np.result_type(dtype, 1j))
    p, h, w = (1e-12, 1e-24, 1e36) if dtype == np.float32 else (1e-40, 1e-170, 1e300)
    design = stx.diag(a([(1 + 2j) * h])).H
    prior = Gaussian.from_precision(stx.diag(a([p])))
    initial = prior.online(observation_like=design if local else None)
    state = initial.condition(design, a([h]), noise_precision=arrays(backend, dtype)([w]))
    assert state.status == stx.Status.OK
    check(state.mean(), [(1 + 2j) / 6])
    check(state.variance() * p, [1 / 6])


@pytest.mark.parametrize("channels", [False, True])
def test_single_row_whitening(backend, dtype, channels):
    a = arrays(backend, dtype)
    # The whitening root is normal in float32, but its square is subnormal.
    noise = stx.dense(a([[3e38]]))
    h = stx.diag(a([2e19]))
    target = a([[1, -2]]) if channels else a([1])
    prior = Gaussian.from_precision(stx.diag(a([1])), mean=0 * target)
    for hint in (None, h):
        state = prior.online(observation_like=hint).condition(h, 2e19 * target, noise=noise)
        assert state.status == stx.Status.OK
        check(state.mean(), (4 / 7) * target)
        check(state.variance(), [3 / 7])


def test_dense_high_gain(dtype):
    eye = np.eye(2, dtype=dtype)
    diffuse, noise = (1e4, 1e-8) if dtype == np.float32 else (1e8, 1e-14)
    h, y = stx.dense(eye[:1]), eye[0, :1]
    prior = Gaussian.from_covariance(stx.dense(diffuse * eye))
    accepted = prior.online().condition(h, y, noise=1.0)
    assert accepted.status == stx.Status.OK
    v = diffuse / (1 + diffuse)
    check(accepted.mean(), [v, 0])
    check(accepted.variance(), [v, diffuse])
    log_density = -np.log(2 * np.pi) - (np.log(v * diffuse) + (1 - v) ** 2 / v) / 2
    check(accepted.log_prob(eye[0]), log_density)

    state = Gaussian.from_covariance(stx.dense(eye)).online()
    failed = state.condition(h, y, noise=noise)
    assert failed.status == stx.Status.UNRESOLVED
    assert np.isnan(failed.mean()).all()
    assert np.isnan(failed.variance()).all()


@pytest.mark.parametrize("rows", [2, 10])
def test_diffuse_block(backend, dtype, rows):
    # Also cross the float64 cancellation threshold on the first row.
    a = arrays(backend, dtype)
    diffuse = 1e4 if dtype == np.float32 else (1e8 if rows == 2 else 1e10)
    initial = Gaussian.from_covariance(stx.dense(a(diffuse * np.eye(2)))).online()
    h = np.column_stack((np.ones(rows), np.linspace(1, -1, rows)))
    y = h @ np.array([0.5, -0.25])
    posterior = initial.condition(stx.dense(a(h)), a(y), noise=1.0)
    assert posterior.status == stx.Status.OK
    precision = h.T @ h + np.eye(2) / diffuse
    mean = np.linalg.solve(precision, h.T @ y)
    check(posterior.mean(), mean)
    check(posterior.variance(), np.diag(np.linalg.inv(precision)))
    check(posterior.log_prob(a(mean)), 0.5 * np.linalg.slogdet(precision)[1] - np.log(2 * np.pi))
    rejected = initial.condition(stx.dense(a(h[:1])), a(y[:1]), noise=1e-10)
    assert rejected.status == stx.Status.UNRESOLVED


def test_recover_overflowing_projection(autodiff_backend, dtype):
    a = arrays(autodiff_backend, dtype)
    initial = Gaussian.from_covariance(stx.dense(a(1e4 * np.eye(2)))).online()
    huge = 7e36 if dtype == np.float32 else 4e306
    h = stx.dense(a([[0.01, 0]]))
    bad = stx.dense(a([[0, huge]]))
    y = a([1])

    def healthy(noise):
        return initial.condition(h, y, noise=noise)

    def recovered(noise):
        state = healthy(noise)
        candidate = state.condition(bad, y, noise=noise)
        return stx.recover(candidate, state).mean().sum()

    noise = a(1.0)
    state = healthy(noise)
    assert state.condition(bad, y, noise=noise).status == stx.Status.UNRESOLVED
    check(recovered(noise), state.mean().sum())
    expected = grad(autodiff_backend, lambda r: healthy(r).mean().sum(), noise)
    check(grad(autodiff_backend, recovered, noise), expected)


@pytest.mark.parametrize("missing", [True, False])
def test_recover_overflowing_column(autodiff_backend, dtype, missing):
    backend = autodiff_backend
    a = arrays(backend, dtype)
    if dtype == np.float32:
        variance, h, w = (1e30, 1e9, 0) if missing else (1e36, 1e3, 1e-38)
    else:
        variance, h, w = (1e200, 1e150, 0) if missing else (1e305, 1e4, 1e-305)
    initial = Gaussian.from_covariance(stx.dense(a([[variance]]))).online()
    rows = a([[[1 / np.sqrt(variance)]], [[h]]])
    weights = a([1, w])
    if backend.name == "jax":
        vmap = jax.vmap
    else:
        import torch

        vmap = torch.func.vmap

    def lane(row, weight):
        candidate = initial.condition(stx.dense(row), row[0], noise_precision=weight)
        return stx.recover(candidate, initial).mean()[0], candidate.status

    def loss(theta):
        means, _ = vmap(lane)(rows, weights + theta)
        return means.sum()

    # The first lane contributes (1 + theta) / (2 + theta). In the second
    # lane the projection is finite but multiplying by the root overflows.
    means, codes = vmap(lane)(rows, weights)
    check(codes, [stx.Status.OK, stx.Status.UNRESOLVED])
    check(means, [0.5, 0])
    check(grad(backend, loss, a(0)), 0.25)


def test_dense_toeplitz_prior(backend, dtype):
    rho = 1 - (1e-3 if dtype == np.float32 else 1e-7)
    column = np.array([rho**i for i in range(4)], dtype=dtype)
    indices = np.arange(4)
    a = arrays(backend, dtype)
    dense = stx.dense(a(column[np.abs(indices[:, None] - indices)]))
    structured = stx.toeplitz(a(column), stx.positive_definite)
    limits = stx.Limits(max_dense_entries=16)
    actual = Gaussian.from_covariance(structured, limits=limits).online()
    reference = Gaussian.from_covariance(dense).online()
    assert actual.status == stx.Status.OK
    assert_close(actual.variance(), reference.variance(), rtol=5 * np.finfo(dtype).eps, atol=0)


@pytest.mark.parametrize("std, location", [(100, 100), (100, 1000), (1, 1000)])
@pytest.mark.parametrize("block", [False, True])
def test_recover_overflowing_mean(autodiff_backend, dtype, std, location, block):
    a = arrays(autodiff_backend, dtype)
    prior = Gaussian.from_covariance(stx.dense(a(std**2 * np.eye(2))), mean=a([location, location]))
    initial = prior.online()
    if std == 1:
        huge = 1e36 if dtype == np.float32 else 1e306
    else:
        huge = 7e36 if dtype == np.float32 else 4e306
    bad = [[huge, huge], [1, 0]] if block else [[0, huge]]
    design = a([[1 / std, 0], *bad])
    y = a(np.ones(len(bad) + 1))
    noise = a(1.0)

    def healthy(h, r):
        return initial.condition(stx.dense(h[:1]), y[:1], noise=r)

    def recovered(h, r):
        state = healthy(h, r)
        candidate = state.condition(stx.dense(h[1:]), y[1:], noise=r)
        return stx.recover(candidate, state).mean().sum()

    state = healthy(design, noise)
    failed = state.condition(stx.dense(design[1:]), y[1:], noise=noise)
    assert failed.status == stx.Status.UNRESOLVED
    check(recovered(design, noise), state.mean().sum())
    check(
        grad(autodiff_backend, lambda r: recovered(design, r), noise),
        grad(autodiff_backend, lambda r: healthy(design, r).mean().sum(), noise),
    )
    check(
        grad(autodiff_backend, lambda h: recovered(h, noise), design),
        grad(autodiff_backend, lambda h: healthy(h, noise).mean().sum(), design),
    )


def test_recover_overflowing_innovation(autodiff_backend, dtype):
    # Both the prediction and observation are finite, but their difference overflows.
    a = arrays(autodiff_backend, dtype)
    large = np.finfo(dtype).max * 0.75
    initial = Gaussian.from_covariance(stx.dense(a([[1]])), mean=a([large])).online()

    def update(noise):
        return initial.condition(stx.dense(a([[1]])), a([-large]), noise=noise)

    noise = a(1.0)
    assert update(noise).status == stx.Status.UNRESOLVED
    slope = grad(autodiff_backend, lambda r: stx.recover(update(r), initial).mean().sum(), noise)
    check(slope, 0)


def test_recover_overflowing_spread(dtype):
    initial = Gaussian.from_covariance(stx.dense(jnp.eye(2, dtype=dtype))).online()
    huge = 1e23 if dtype == np.float32 else 1e185
    rows = jnp.array([[1, 0], [huge, 1], [1, 1]], dtype=dtype)
    y = jnp.ones(1, dtype=dtype)

    def loss(noise, rows):
        def step(state, row):
            update = state.condition(stx.dense(row[None, :]), y, noise=noise)
            return stx.recover(update, state), update.status

        final, codes = jax.lax.scan(step, initial, rows)
        return final.mean().sum(), codes

    evaluate = jax.jit(jax.value_and_grad(loss, has_aux=True))
    noise = jnp.array(1, dtype=dtype)
    (value, codes), slope = evaluate(noise, rows)
    (expected, _), reference = evaluate(noise, rows[::2])
    check(codes, [0, 2, 0])
    check(value, expected)
    check(slope, reference)


def test_recover_high_gain_block(dtype):
    eye = jnp.eye(2, dtype=dtype)
    initial = Gaussian.from_covariance(stx.dense(eye)).online()
    huge = 1e20 if dtype == np.float32 else 1e150
    rows = jnp.stack((eye, jnp.ones_like(eye)))
    y = jnp.ones((2, 2), dtype=dtype)
    weights = jnp.array([1, huge], dtype=dtype)

    def loss(h, y, weights):
        def step(state, data):
            block, obs, w = data
            update = state.condition(stx.dense(block), obs, noise_precision=w)
            return stx.recover(update, state), update.status

        final, codes = jax.lax.scan(step, initial, (h, y, weights))
        return final.mean().sum(), codes

    evaluate = jax.jit(jax.grad(loss, argnums=(0, 1, 2), has_aux=True))
    actual, codes = evaluate(rows, y, weights)
    expected, _ = evaluate(rows[:1], y[:1], weights[:1])
    check(codes, [0, 2])
    for full, healthy in zip(actual, expected, strict=True):
        check(full[:1], healthy)
        check(full[1], 0)


@pytest.mark.parametrize("mode", ["single", "block", "scan"])
def test_complex_variance_hessian(dtype, mode):
    h = jnp.array([[1, 1j], [1j, 2]], dtype=np.result_type(dtype, 1j))
    if mode == "single":
        h = h[:1]
    eye = jnp.eye(2, dtype=h.dtype)
    initial = Gaussian.from_covariance(stx.dense(eye)).online()
    y = jnp.ones(h.shape[0], dtype=h.dtype)

    def variance(w):
        def step(state, data):
            row, obs, weight = data
            return state.condition(stx.dense(row[None]), obs[None], noise_precision=weight), None

        if mode == "scan":
            final, _ = jax.lax.scan(step, initial, (h, y, w))
        else:
            final = initial.condition(stx.dense(h), y, noise_precision=stx.diag(w))
        return final.variance()

    def reference(w):
        return jnp.diag(jnp.linalg.inv(eye + (h.conj().T * w) @ h)).real

    w = jnp.zeros(h.shape[0], dtype=dtype)
    check(jax.jit(jax.hessian(variance))(w), jax.hessian(reference)(w))


def test_dense_missing_design(dtype):
    initial = Gaussian.from_covariance(stx.dense(jnp.eye(2, dtype=dtype))).online()

    def update(h, y, w):
        return initial.condition(stx.dense(h), y, noise_precision=w)

    def loss(h, y, w):
        state = update(h, y, w)
        return state.mean().sum() + state.variance().sum()

    h = jnp.array([[jnp.nan, 1]], dtype=dtype)
    y = jnp.array([jnp.nan], dtype=dtype)
    w = jnp.array(0, dtype=dtype)
    assert update(h, y, w).status == stx.Status.OK
    dh, dy = jax.jit(jax.grad(loss, (0, 1)))(h, y, w)
    check(dh, [[0, 0]])
    check(dy, [0])

    # For finite [0, 1] and y = 3, the loss is 2 + 2w / (1 + w).
    def finite(weight):
        return loss(jnp.nan_to_num(h), jnp.full_like(y, 3), weight)

    check(jax.grad(finite)(w), 2)
    check(jax.hessian(finite)(w), -4)


@pytest.mark.parametrize("kind", ["diagonal", "dense", "scaled_selection", "mixed_selection"])
def test_dense_missing_local_row(backend, dtype, kind):
    a = arrays(backend, dtype)
    prior = Gaussian.from_precision(
        stx.diag(a([1, 1])), mean=a([1, 2]), limits=stx.Limits(max_dense_entries=4)
    )
    initial = prior.online()
    y, w = a([np.nan, 3]), a([0, 2])

    def design(h):
        if kind == "diagonal":
            return stx.diag(h)
        if kind == "dense":
            return stx.dense(h)
        if kind == "scaled_selection":
            return stx.diag(h) @ stx.selection(backend.array([1, 1]), 2)
        return stx.dense(h) @ stx.selection(backend.array([1, 1]), 2)

    def update(h):
        return initial.condition(design(h), y, noise_precision=w)

    h = a([np.nan, 1])
    if kind == "dense":
        h = a([[np.nan, 0], [0, 1]])
    elif kind == "mixed_selection":
        h = a([[np.nan, 0], [0.25, 0.75]])
    state = update(h)
    assert state.status == stx.Status.OK
    check(state.mean(), [1, 8 / 3])
    check(state.variance(), [1, 1 / 3])
    if backend.name == "jax":
        check(jax.jit(update)(h).mean(), [1, 8 / 3])
    if backend.name != "numpy":
        dh = grad(backend, lambda x: update(x).mean().sum(), h)
        check(dh[0], 0)
    failed = initial.condition(design(h), a([1, 3]), noise=1.0)
    assert failed.status == stx.Status.UNRESOLVED
    assert failed.condition(design(h), y, noise_precision=w).status == stx.Status.UNRESOLVED


def test_missing_row_preserves_operator_failure(backend, dtype):
    a = arrays(backend, dtype)
    initial = Gaussian.from_covariance(stx.dense(a(np.eye(2)))).online()
    y, w = a([np.nan, 3]), a([0, 2])
    invalid = stx.selection(backend.array([2, 1]), 2)
    assert initial.condition(invalid, y, noise_precision=w).status == stx.Status.VIOLATED
    for op in (2 * stx.diag(a([np.nan, 1])), stx.inv(stx.dense(a([[0, 0], [0, 1]])))):
        failed = initial.condition(op, y, noise_precision=w)
        assert failed.status != stx.Status.OK
        assert np.isnan(to_host_array(failed.mean())).all()


def test_dense_missing_row_workspace(dtype):
    prior = stx.dense(np.eye(2, dtype=dtype))
    mix = stx.dense(np.array([[np.nan, 0, 0], [1, 1, 1]], dtype=dtype))
    design = mix @ stx.selection(np.array([1, 1, 1]), 2)

    def update(limits):
        initial = Gaussian.from_covariance(prior, limits=limits).online()
        return initial.condition(
            design,
            np.array([np.nan, 3], dtype=dtype),
            noise_precision=np.array([0, 2], dtype=dtype),
        )

    for limits in (stx.Limits(max_dense_entries=4), stx.Limits(max_stored_entries=20)):
        with pytest.raises(stx.PlanningError, match="6 dense entries and 22 stored entries"):
            update(limits)
    state = update(stx.Limits(max_dense_entries=6, max_stored_entries=22))
    assert state.status == stx.Status.OK
    check(state.mean(), [0, 18 / 19])


def test_exact_fit_and_channels(backend, dtype):
    a = arrays(backend, dtype)
    h = stx.dense(a([[1, 1]]))

    def initial(mean):
        return Gaussian.from_precision(stx.dense(a(np.eye(2))), mean=mean).online()

    state = initial(a(np.zeros((2, 3))))
    check(state.condition(h, a([[0, 3, 6]]), noise=1.0).mean(), [[0, 1, 2], [0, 1, 2]])
    with pytest.raises(ValueError, match="channel"):
        state.condition(h, a([0]), noise=1.0)
    if backend.name != "numpy":
        single = initial(a([0, 0]))
        check(
            grad(backend, lambda y: single.condition(h, y, noise=1.0).mean().sum(), a([0])), [2 / 3]
        )


def band_prior(a, n, *, max_dense_entries=0):
    off = a(-0.2 * np.ones(n - 1))
    return Gaussian.from_precision(
        stx.banded((a(2 * np.ones(n)), off, off), (0, -1, 1)),
        limits=stx.Limits(max_dense_entries=max_dense_entries),
    )


def test_local(backend, dtype):
    a = arrays(backend, dtype)

    def select(i, n):
        return stx.selection(backend.array(i), n)

    n = 256
    prior = Gaussian.from_covariance(
        stx.diag(a(np.ones(n))), limits=stx.Limits(max_dense_entries=0)
    )
    state = prior.online(observation_like=stx.diag(a([np.nan] * n)))
    assert state.status == stx.Status.OK
    check(state.mean(), np.zeros(n))
    template = stx.dense(a([[np.nan]])) @ select([0], n)
    scaled = prior.online(observation_like=template)
    assert scaled.status == stx.Status.OK
    row = stx.dense(a([[2.0]])) @ select([7], n)
    check(scaled.condition(row, a([1]), noise=1.0).mean()[7], 0.4)
    for i in (0, 17):
        state = state.condition(select([i, i], n), a([1, 2]), noise=1.0)
        check(state.mean()[i], 1.0)
        check(state.variance()[i], 1 / 3)
    assert state.condition(select([n], n), a([1]), noise=1.0).status == stx.Status.VIOLATED
    with pytest.raises(ValueError):
        state.condition(select([0, 1], n), a([1, 1]), noise=stx.dense(a(np.eye(2))))
    n = 12

    def local(indices):
        return stx.dense(a([[1, 2]])) @ stx.selection(indices, n)

    state = band_prior(a, n, max_dense_entries=4).online(
        observation_like=local(backend.array([0, 1]))
    )

    def update(state, indices):
        return state.condition(local(indices), a([1]), noise=1.0)

    if backend.name == "jax":
        update = jax.jit(update)
    valid = update(state, backend.array([1, 2]))
    assert valid.status == stx.Status.OK
    h = np.eye(n)[1] + 2 * np.eye(n)[2]
    precision = 2 * np.eye(n) - 0.2 * (np.eye(n, k=1) + np.eye(n, k=-1)) + np.outer(h, h)
    check(valid.mean(), np.linalg.solve(precision, h))
    check(valid.variance(), np.diag(np.linalg.inv(precision)))
    failed = update(valid, backend.array([1, 3]))
    assert failed.status == stx.Status.VIOLATED
    assert np.isnan(to_host_array(failed.mean())).all()
    assert update(failed, backend.array([2, 3])).status == stx.Status.VIOLATED
    remote = select([0, 10], n)
    assert (
        valid.condition(remote, a([1, 1]), noise_precision=stx.diag(a([1, 2]))).status
        == stx.Status.OK
    )
    coupled = valid.condition(remote, a([1, 1]), noise_precision=stx.dense(a([[1, 0.2], [0.2, 1]])))
    assert coupled.status == stx.Status.VIOLATED
    assert np.isnan(to_host_array(coupled._factor)).all()
    if backend.name == "jax":
        assert jax.tree.structure(valid) == jax.tree.structure(failed) == jax.tree.structure(state)


@pytest.mark.parametrize("local", [False, True])
def test_missing(backend, dtype, local):
    a = arrays(backend, dtype)
    h = stx.diag(a([1, 1]))
    prior = Gaussian.from_precision(
        stx.diag(a([1, 1])), mean=a([1, 2]), limits=stx.Limits(max_dense_entries=4)
    )
    state = prior.online(observation_like=h if local else None)
    for zero in (0, 0.0, a(0.0)):
        skipped = state.condition(h, a([np.nan, np.nan]), noise_precision=zero)
        assert skipped.status == stx.Status.OK
        check(skipped.mean(), state.mean())
        check(skipped.variance(), state.variance())
    y, w = a([np.nan, 3]), a([0, 2])

    def step(y, w):
        return state.condition(h, y, noise_precision=stx.diag(w))

    assert step(y, w).status == stx.Status.OK
    check(step(y, w).mean(), [1, 8 / 3])
    if backend.name != "numpy":
        slope = grad(backend, lambda y: step(y, w).mean().sum(), y)
        assert slope[0] == 0
        check(slope, [0, 2 / 3])
        assert np.isfinite(
            to_host_array(grad(backend, lambda w: step(a([1, 3]), w).mean().sum(), w))
        ).all()


@pytest.mark.parametrize("kind", ["dense", "diagonal", "banded"])
def test_recover_stream(backend, dtype, kind):
    a = arrays(backend, dtype)
    n = 4

    def observation(indices):
        selected = stx.selection(indices, n)
        if kind == "banded":
            return stx.dense(a([[1, 2]])) @ selected
        return selected

    indices = backend.array(
        [[0, 1], [1, 2], [1, 2], [1, 3], [2, 3]] if kind == "banded" else [[0], [1], [1], [5], [2]]
    )
    h = observation(indices[0])
    if kind == "banded":
        prior = band_prior(a, n, max_dense_entries=4)
    elif kind == "diagonal":
        prior = Gaussian.from_precision(stx.diag(a(np.ones(n))))
    else:
        prior = Gaussian.from_precision(stx.dense(a(np.eye(n))))
    initial = prior.online(observation_like=None if kind == "dense" else h)
    y = a([[1], [2], [np.nan], [4], [5]])
    noise = a([1, -1, 1, 1, 1])

    def step(state, inputs):
        i, v, r = inputs
        candidate = state.condition(observation(i), v, noise=r)
        return stx.recover(candidate, state), candidate.status

    def run(values):
        inputs = (indices, values, noise)
        if backend.name == "jax":
            return jax.lax.scan(step, initial, inputs)
        current = initial
        statuses = []
        for row in zip(*inputs, strict=True):
            current, code = step(current, row)
            statuses.append(code)
        return current, statuses

    def accepted(values):
        first = initial.condition(h, values[0], noise=noise[0])
        return first.condition(observation(indices[-1]), values[-1], noise=noise[-1])

    result, codes = (jax.jit(run) if backend.name == "jax" else run)(y)
    assert list(map(int, codes)) == [0, 3, 2, 3, 0]
    assert worst_status(result) == stx.Status.OK
    expected = accepted(y)
    check(result.mean(), expected.mean())
    check(result.variance(), expected.variance())
    failed = initial.condition(h, y[2], noise=1.0)
    assert failed.condition(h, y[0], noise=1.0).status == stx.Status.UNRESOLVED
    assert failed.condition(h, y[0], noise=-1.0).status == stx.Status.VIOLATED
    for before, after in zip(
        (initial._factor, initial._rhs, initial.status),
        (result._factor, result._rhs, result.status),
        strict=True,
    ):
        assert before.shape == after.shape and before.dtype == after.dtype
    if backend.name != "numpy":
        gradient = grad(backend, lambda y: run(y)[0].mean().sum(), y)
        check(gradient, grad(backend, lambda y: accepted(y).mean().sum(), y))
        assert np.all(to_host_array(gradient)[1:4] == 0)
        assert np.isnan(
            to_host_array(
                grad(backend, lambda y: initial.condition(h, y, noise=-1.0).mean().sum(), y[0])
            )
        ).all()


def test_contract_and_factorization(dtype):
    assert not hasattr(Gaussian, "precision_update")
    assert not hasattr(Gaussian, "to_dense_precision")
    assert not hasattr(OnlineGaussian, "discount")
    eye = jnp.eye(2, dtype=dtype)
    h = stx.dense(eye[:1])
    state = Gaussian.from_covariance(stx.dense(eye)).online()
    y = jnp.ones(1, dtype=dtype)
    with pytest.raises(ValueError):
        Gaussian.from_low_rank(eye[:, :1]).online()
    with pytest.raises(ValueError):
        state.condition(h, y)
    with pytest.raises(ValueError):
        state.condition(h, y, noise=1.0, noise_precision=1.0)
    with pytest.raises(TypeError):
        state.condition(h, y, rank=1)
    with pytest.raises(ValueError):
        state.predict(h, noise_precision=0)
    for limits in (stx.Limits(max_dense_entries=3), stx.Limits(max_stored_entries=3)):
        with pytest.raises(stx.PlanningError, match="observation_like="):
            Gaussian.from_covariance(stx.dense(eye), limits=limits).online()
    for w in (1.0, stx.diag(y)):
        trace = jax.make_jaxpr(lambda s: s.condition(h, y, noise_precision=w))(state)
        names = [eqn.primitive.name for eqn in trace.jaxpr.eqns]
        assert " = qr[" not in str(trace) and "cholesky" not in str(trace)
        assert "triangular_solve" not in str(trace)
        assert "scan" not in names
        assert "svd" not in names

    def lane(r):
        return stx.recover(state.condition(h, y, noise=r), state).mean()

    check(jax.jit(jax.vmap(lane))(jnp.array([1.0, -1.0], dtype=dtype)), [[0.5, 0], [0, 0]])


def test_prediction_and_failure_contract(dtype):
    eye = jnp.eye(2, dtype=dtype)
    h = stx.dense(eye[:1])
    prior = Gaussian.from_precision(
        stx.dense(eye), errors="raise", event_axis=-1, verify_residuals=False
    )
    state = prior.online()
    assert state.status.shape == () and state.status.dtype == jnp.int32
    assert len(jax.tree.leaves(state)) == 3
    law = state.as_gaussian()
    assert law.limits == prior.limits and law.event_axis == -1
    assert law.errors == "raise" and not law.verify_residuals
    check(state.predict(h).variance(), [1.0])
    check(state.predict(h, noise_precision=2.0).variance(), [1.5])
    status = jax.jit(lambda p: state.predict(h, noise_precision=p).mean.results().status)
    assert status(jnp.array(0.0, dtype=dtype)) == stx.Status.VIOLATED
    failed = state.condition(h, eye[0, :1], noise=-1.0)
    assert failed.as_gaussian().mean.results().status == stx.Status.VIOLATED
    assert jnp.isnan(failed.mean(errors="nan")).all()
    assert failed.variance.results().status == stx.Status.VIOLATED
    limited = Gaussian.from_precision(stx.dense(eye), limits=stx.Limits(max_stored_entries=12))
    with pytest.raises(stx.PlanningError, match="observation_like="):
        limited.online().condition(h, eye[0, :1], noise=1.0)


def test_scan_rejects_invalid_arithmetic(dtype):
    state = Gaussian.from_precision(stx.dense(jnp.eye(2, dtype=dtype))).online()
    rows = jnp.array([[1, 0], [1, 1], [jnp.nan, 1], [1, 0]], dtype=dtype)
    noise = jnp.array([1, -1, 1, 2], dtype=dtype)
    y = jnp.ones((4, 1), dtype=dtype)

    def loss(rows, noise):
        def step(s, data):
            row, r, v = data
            candidate = s.condition(stx.dense(row[None, :]), v, noise=r)
            return stx.recover(candidate, s), candidate.status

        final, _ = jax.lax.scan(step, state, (rows, noise, y[: rows.shape[0]]))
        return final.mean().sum()

    derivative = jax.jit(jax.grad(loss, argnums=(0, 1)))
    keep = jnp.array([0, 3])
    actual = derivative(rows, noise)
    expected = derivative(rows[keep], noise[keep])
    for full, accepted in zip(actual, expected, strict=True):
        check(full[keep], accepted)
        assert jnp.all(full[1:3] == 0)


def _identity_prior(a, kind, mean):
    if kind == "banded":
        precision = stx.banded((a([1, 1]), a([0]), a([0])), (0, -1, 1))
    elif kind == "diagonal":
        precision = stx.diag(a([1, 1]))
    else:
        precision = stx.dense(a(np.eye(2)))
    return Gaussian.from_precision(precision, mean=mean)


@pytest.mark.parametrize("kind", ["dense", "diagonal", "banded"])
def test_zero_precision_derivative(autodiff_backend, dtype, kind):
    backend = autodiff_backend
    a = arrays(backend, dtype)
    h = stx.diag(a([1, 1]))
    state = _identity_prior(a, kind, a([1, 2])).online(observation_like=h)
    w, y = a([0, 2]), a([5, 3])

    def update(weights):
        return state.condition(h, y, noise_precision=stx.diag(weights))

    def mean(weights):
        return update(weights).mean()

    # mu_i = (prior_i + w_i y_i)/(1+w_i), var_i = 1/(1+w_i).
    check(grad(backend, lambda w: mean(w).sum(), w), [4, 1 / 9])
    check(grad(backend, lambda w: update(w).variance().sum(), w), [-1, -1 / 9])
    if backend.name == "jax":
        check(jax.grad(lambda w: mean(w).sum())(w), [4, 1 / 9])
        jvp, vjp = jax.jvp, jax.vjp
    else:
        import torch

        leaf = w.clone().requires_grad_()
        check(torch.autograd.grad(mean(leaf).sum(), leaf)[0], [4, 1 / 9])
        jvp, vjp = torch.func.jvp, torch.func.vjp
    _, forward = jvp(mean, (w,), (a([2, -3]),))
    _, pullback = vjp(mean, w)
    check(forward, [8, -1 / 3])
    check(pullback(a([2, -3]))[0], forward)
    missing = a([np.nan, 3])
    slope = grad(
        backend,
        lambda v: state.condition(h, v, noise_precision=stx.diag(w)).mean().sum(),
        missing,
    )
    assert slope[0] == 0
    check(slope, [0, 2 / 3])


@pytest.mark.parametrize("kind", ["dense", "banded"])
def test_zero_precision_local_row(autodiff_backend, dtype, kind):
    backend = autodiff_backend
    a = arrays(backend, dtype)
    row = stx.dense(a([[1, 1]]))
    h = row if kind == "dense" else row @ stx.selection(backend.array([0, 1]), 2)
    state = _identity_prior(a, kind, a([1, 2])).online(observation_like=h)

    def loss(w):
        return state.condition(h, a([4]), noise_precision=w).mean().sum()

    check(grad(backend, loss, a(0)), 2)


def test_zero_precision_scan(dtype):
    state = Gaussian.from_precision(stx.dense(jnp.eye(2, dtype=dtype))).online()
    h = stx.dense(jnp.ones((1, 2), dtype=dtype))
    y = jnp.ones(1, dtype=dtype)

    def loss(w):
        def step(s, weight):
            return s.condition(h, y, noise_precision=weight), None

        final, _ = jax.lax.scan(step, state, w)
        return final.mean().sum()

    # The final sum is 2 sum(w) / (1 + 2 sum(w)).
    weights = jnp.array([[0, 0], [0, 1], [1, 0]], dtype=dtype)
    check(jax.jit(jax.vmap(jax.grad(loss)))(weights), [[2, 2], [2 / 9, 2 / 9], [2 / 9, 2 / 9]])


@pytest.mark.parametrize("kind", ["diagonal", "banded"])
def test_oriented_diagonal(backend, dtype, kind):
    a = arrays(backend, np.complex64 if dtype == np.float32 else np.complex128)
    prior = _identity_prior(a, kind, a([0, 0]))
    selection = stx.selection(backend.array([0]), 2)
    scale = stx.diag(a([1 + 2j]))
    state = prior.online(observation_like=selection)
    for op in (scale.H, scale.conj()):
        posterior = state.condition(op @ selection, a([1]), noise=2.0)
        assert posterior.status == stx.Status.OK
        check(posterior.mean(), [(1 + 2j) / 7, 0])
    check(state.condition(scale.T @ selection, a([1]), noise=2.0).mean(), [(1 - 2j) / 7, 0])
    direct = stx.diag(a([1 + 2j, 1])).H
    state = prior.online(observation_like=direct)
    check(state.condition(direct, a([1, 0]), noise=2.0).mean(), [(1 + 2j) / 7, 0])


def test_indefinite_banded_prior(backend, dtype):
    a = arrays(backend, dtype)

    def initialize(off):
        precision = stx.banded((a([1, 1]), a([off]), a([off])), (0, -1, 1))
        return Gaussian.from_precision(precision).online(observation_like=stx.identity(2))

    invalid = initialize(2)
    assert invalid.status == stx.Status.VIOLATED
    assert np.isnan(to_host_array(invalid.mean())).all()
    assert initialize(np.nan).status == stx.Status.UNRESOLVED
    assert initialize(0.5).status == stx.Status.OK


@pytest.mark.parametrize("complex_data", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_zero_weight_hessian(dtype, complex_data, stream):
    rng = np.random.default_rng(108)

    def draw(shape):
        real = rng.normal(size=shape).astype(dtype)
        if complex_data:
            return jnp.asarray(real + 1j * rng.normal(size=shape).astype(dtype))
        return jnp.asarray(real)

    root, h, y = draw((3, 3)), draw((2, 3)), 3 * draw((2,))
    precision = root.conj().T @ root + jnp.eye(3, dtype=dtype)
    initial = Gaussian.from_precision(stx.dense(precision)).online()

    def online(w):
        def step(state, inputs):
            row, obs, weight = inputs
            return state.condition(stx.dense(row[None, :]), obs[None], noise_precision=weight), None

        if stream:
            final, _ = jax.lax.scan(step, initial, (h, y, w))
        else:
            final = initial.condition(stx.dense(h), y, noise_precision=stx.diag(w))
        return final.mean().real.sum()

    def batch(w):
        # Independent batch information equations, including at zero precision.
        weighted = h.conj().T * w
        return jnp.linalg.solve(precision + weighted @ h, weighted @ y).real.sum()

    hessian = jax.jit(jax.hessian(online))
    reference = jax.jit(jax.hessian(batch))
    tol = 100 * np.finfo(dtype).eps
    for weights in ([0, 0], [0, 0.8], [0.8, 0]):
        w = jnp.array(weights, dtype=dtype)
        actual = hessian(w)
        assert_close(actual, reference(w), rtol=tol, atol=tol)
        assert_close(actual, actual.T, rtol=tol, atol=tol)


def test_banded_weight_boundary(autodiff_backend, dtype):
    backend = autodiff_backend
    a = arrays(backend, dtype)
    n = 6
    off = -0.3 * np.ones(n - 1)
    prior = Gaussian.from_precision(stx.banded((a(2 * np.ones(n)), a(off), a(off)), (0, -1, 1)))
    h = stx.dense(a([[1, 1], [1, 0]])) @ stx.selection(backend.array([0, 4]), n)
    initial = prior.online(observation_like=h)

    def update(weights):
        return initial.condition(h, a([2, 1]), noise_precision=stx.diag(weights))

    w = a([0, 1])
    final = update(w)
    assert final.status == stx.Status.OK
    assert update(a([0.1, 1])).status == stx.Status.VIOLATED
    precision = 2 * np.eye(n) + np.diag(off, 1) + np.diag(off, -1)
    precision[0, 0] += 1
    covariance = np.linalg.inv(precision)
    mean = covariance[:, 0]
    check(final.mean(), mean)
    check(final.variance(), np.diag(covariance))
    expected = mean.sum() * (1 - mean[0])

    def loss(weights):
        return update(weights).mean().sum()

    slope = to_host_array(grad(backend, loss, w))
    assert np.isnan(slope[0])
    check(slope[1], expected)
    variance_slope = to_host_array(grad(backend, lambda w: update(w).variance().sum(), w))
    assert np.isnan(variance_slope[0])
    check(variance_slope[1], -(mean**2).sum())
    if backend.name == "jax":
        jvp = jax.jvp
    else:
        import torch

        jvp = torch.func.jvp
    check(jvp(loss, (w,), (a([0, 1]),))[1], expected)
    assert np.isnan(to_host_array(jvp(loss, (w,), (a([1, 0]),))[1]))


def test_banded_local_workspace(backend, dtype):
    a = arrays(backend, dtype)
    n, m = 256, 32
    limits = stx.Limits(max_dense_entries=0, max_stored_entries=4000)
    prior = Gaussian.from_precision(band_prior(a, n).operator, limits=limits)
    h = stx.selection(backend.array(np.arange(m)), n)
    state = prior.online(observation_like=h)
    y, eye = a(np.ones(m)), stx.dense(a(np.eye(m)))
    single = stx.dense(y[:, None]) @ stx.selection(backend.array([0]), n)
    for observation in (eye @ h, h, stx.diag(y) @ h, single):
        for metric in ("noise", "noise_precision"):
            with pytest.raises(stx.PlanningError, match="12576 stored entries"):
                state.condition(observation, y, **{metric: eye})
    assert state.condition(h, y, noise=1.0).status == stx.Status.OK
    assert state.condition(single, y, noise_precision=stx.diag(y)).status == stx.Status.OK


def _repeated_indices(backend, dtype, rows, channels, *, max_dense_entries=None):
    a = arrays(backend, dtype)
    n, k = 4, 32
    dense_cap = max(k * k, rows * k) if max_dense_entries is None else max_dense_entries
    prior = Gaussian.from_precision(
        band_prior(a, n).operator,
        linear=a(np.zeros((n, *channels))),
        limits=stx.Limits(max_dense_entries=dense_cap, max_stored_entries=4000),
    )
    h = stx.dense(a(np.ones((rows, k)) / k)) @ stx.selection(backend.array(np.arange(k) % 2), n)
    state = prior.online(observation_like=h)
    return state.condition(h, a(np.ones((rows, *channels))), noise=1.0)


@pytest.mark.parametrize(
    "rows, channels, entries", [(1, (512,), 17968), (256, (), 9520)], ids=["channels", "rows"]
)
def test_repeated_index_workspace(backend, dtype, rows, channels, entries):
    with pytest.raises(stx.PlanningError, match=f"{entries} stored entries"):
        _repeated_indices(backend, dtype, rows, channels)


def test_repeated_index_update(backend, dtype):
    state = _repeated_indices(backend, dtype, 2, (3,))
    assert state.status == stx.Status.OK
    h = np.array([[0.5, 0.5, 0, 0]] * 2)
    precision = 2 * np.eye(4) - 0.2 * (np.eye(4, k=1) + np.eye(4, k=-1)) + h.T @ h
    check(state.mean(), np.linalg.solve(precision, h.T @ np.ones((2, 3))))
    check(state.variance(), np.diag(np.linalg.inv(precision)))


@pytest.mark.parametrize("kind, entries", [("diagonal", 72), ("banded", 80)])
def test_zero_channel_workspace(backend, dtype, kind, entries):
    a = arrays(backend, dtype)
    n, m = 4, 64
    precision = band_prior(a, n).operator if kind == "banded" else stx.diag(a(2 * np.ones(n)))
    h = stx.selection(backend.array(np.arange(m) % n), n)

    def update(cap):
        limits = stx.Limits(max_dense_entries=0, max_stored_entries=cap)
        prior = Gaussian.from_precision(precision, linear=a(np.zeros((n, 0))), limits=limits)
        return prior.online(observation_like=h).condition(h, a(np.zeros((m, 0))), noise=1.0)

    for cap in (32, entries - 1):
        with pytest.raises(stx.PlanningError, match=f"{entries} stored entries"):
            update(cap)
    state = update(entries)
    assert state.status == stx.Status.OK
    assert state.mean().shape == (n, 0)
    off = -0.2 if kind == "banded" else 0
    expected = (2 + m / n) * np.eye(n) + off * (np.eye(n, k=1) + np.eye(n, k=-1))
    check(state.variance(), np.diag(np.linalg.inv(expected)))


@pytest.mark.parametrize(
    "kind", ["diagonal", "banded_stream", "banded_mixed", "banded_correlated", "dense"]
)
@pytest.mark.parametrize("complex_data", [False, True])
def test_extreme_scale_linear_update(backend, dtype, kind, complex_data):
    value_dtype = np.result_type(dtype, 1j) if complex_data else dtype
    a = arrays(backend, value_dtype)
    r = arrays(backend, dtype)
    if dtype == np.float32:
        p_val, h_val, w_val, y_val = (
            (1.0, 1e-25, 1e-25, 1e37) if kind == "dense" else (1e-30, 1e-25, 1e-25, 1e37)
        )
    else:
        p_val, h_val, w_val, y_val = (
            (1.0, 1e-180, 1e-180, 1e250) if kind == "dense" else (1e-200, 1e-180, 1e-180, 1e250)
        )
    phase_h = (1 + 2j) if complex_data else 1.0
    phase_y = (3 - 4j) if complex_data else 1.0
    # Compute exact posterior mean in float64/complex128 mantissa + exponent form.
    expected_ratio = np.conj(phase_h) * phase_y * (h_val / p_val) * (w_val * y_val)
    if kind == "diagonal":
        prior = Gaussian.from_precision(stx.diag(a([p_val])))
        obs = stx.diag(a([phase_h * h_val]))
        state = prior.online(observation_like=obs).condition(
            obs, a([phase_y * y_val]), noise_precision=r([w_val])
        )
        expected_mean = np.array([expected_ratio], dtype=value_dtype)
        expected_var = np.array([1 / p_val], dtype=dtype)
    elif kind == "dense":
        prior = Gaussian.from_precision(stx.dense(a([[p_val]])))
        obs = stx.dense(a([[phase_h * h_val]]))
        state = prior.online().condition(obs, a([phase_y * y_val]), noise_precision=r([w_val]))
        expected_mean = np.array([expected_ratio], dtype=value_dtype)
        expected_var = np.array([1 / p_val], dtype=dtype)
    else:
        diag_p = a([p_val, p_val])
        off_p = a([0.0])
        prior = Gaussian.from_precision(
            stx.banded((diag_p, off_p, off_p), (0, -1, 1)),
            limits=stx.Limits(max_dense_entries=4),
        )
        if kind == "banded_stream":
            obs = stx.diag(a([phase_h * h_val])) @ stx.selection(backend.array([0]), 2)
            state = prior.online(observation_like=obs).condition(
                obs, a([phase_y * y_val]), noise_precision=r([w_val])
            )
        elif kind == "banded_mixed":
            obs = stx.dense(a([[phase_h * h_val, 0.0]])) @ stx.selection(backend.array([0, 1]), 2)
            state = prior.online(observation_like=obs).condition(
                obs, a([phase_y * y_val]), noise_precision=r([w_val])
            )
        else:
            obs = stx.diag(a([phase_h * h_val, 0.0])) @ stx.selection(backend.array([0, 1]), 2)
            noise_prec = stx.dense(a([[w_val, 0.0], [0.0, w_val]]))
            state = prior.online(observation_like=obs).condition(
                obs, a([phase_y * y_val, 0.0]), noise_precision=noise_prec
            )
        expected_mean = np.array([expected_ratio, 0.0], dtype=value_dtype)
        expected_var = np.array([1 / p_val, 1 / p_val], dtype=dtype)

    assert state.status == stx.Status.OK
    assert_close(state.mean(), expected_mean, rtol=1e-5, atol=0)
    assert_close(state.variance(), expected_var, rtol=1e-5, atol=0)


@pytest.mark.parametrize("kind", ["diagonal", "banded_stream", "banded_mixed", "banded_correlated"])
def test_extreme_scale_multi_rhs_and_ad(backend, dtype, kind):
    a = arrays(backend, dtype)
    if dtype == np.float32:
        p_val, h_val, w_val, y0, y1 = 1e-10, 1e-25, 1e-25, 1e37, -2e37
    else:
        p_val, h_val, w_val, y0, y1 = 1e-60, 1e-180, 1e-180, 1e250, -2e250

    if kind == "diagonal":
        prior = Gaussian.from_precision(stx.diag(a([p_val])), linear=a([[0.0, 0.0]]))
        initial = prior.online(observation_like=stx.diag(a([1.0])))

        def run(scale):
            obs = stx.diag(scale * a([h_val]))
            return initial.condition(obs, a([[y0, y1]]), noise_precision=a([w_val]))
    else:
        prior = Gaussian.from_precision(
            stx.banded((a([p_val, p_val]), a([0.0]), a([0.0])), (0, -1, 1)),
            linear=a([[0.0, 0.0], [0.0, 0.0]]),
            limits=stx.Limits(max_dense_entries=4),
        )
        if kind == "banded_stream":
            sel = stx.selection(backend.array([0]), 2)
            initial = prior.online(observation_like=stx.diag(a([1.0])) @ sel)

            def run(scale):
                obs = stx.diag(scale * a([h_val])) @ sel
                return initial.condition(obs, a([[y0, y1]]), noise_precision=a([w_val]))
        elif kind == "banded_mixed":
            sel = stx.selection(backend.array([0, 1]), 2)
            initial = prior.online(observation_like=stx.dense(a([[1.0, 0.0]])) @ sel)

            def run(scale):
                obs = stx.dense(scale * a([[h_val, 0.0]])) @ sel
                return initial.condition(obs, a([[y0, y1]]), noise_precision=a([w_val]))
        else:
            sel = stx.selection(backend.array([0, 1]), 2)
            initial = prior.online(observation_like=stx.diag(a([1.0, 1.0])) @ sel)
            noise_prec = stx.dense(a([[w_val, 0.0], [0.0, w_val]]))

            def run(scale):
                obs = stx.diag(scale * a([h_val, 0.0])) @ sel
                return initial.condition(obs, a([[y0, y1], [0.0, 0.0]]), noise_precision=noise_prec)

    state = run(a(1.0))
    assert state.status == stx.Status.OK
    m0 = (h_val / p_val) * (w_val * y0)
    m1 = (h_val / p_val) * (w_val * y1)
    expected = [[m0, m1]] if kind == "diagonal" else [[m0, m1], [0.0, 0.0]]
    assert_close(state.mean(), expected, rtol=1e-5, atol=0)
    if backend.name != "numpy":
        slope = grad(backend, lambda s: run(s).mean().sum(), a(1.0))
        assert_close(slope, m0 + m1, rtol=1e-5, atol=0)


def test_extreme_scale_whitening_and_dense_column_underflow(backend, dtype):
    a = arrays(backend, dtype)
    if dtype == np.float32:
        noise_big, h_small, y_big, p_small = 1e38, 1e-26, 1e38, 1e-35
        noise_small, h_tiny, y_mid = 2e-38, 1e-30, 1e25
        p_col, h_col, w_col, y_col = 1e30, 1e-20, 1e38, 1e20
    else:
        noise_big, h_small, y_big, p_small = 1e300, 1e-200, 1e300, 1e-250
        noise_small, h_tiny, y_mid = 1e-300, 1e-200, 1e160
        p_col, h_col, w_col, y_col = 1e200, 1e-150, 1e300, 1e100

    # Diagonal 2D whitening: small whitening root * tiny design would flush to zero.
    obs_small = stx.diag(a([h_small]))
    st_small = (
        Gaussian.from_precision(stx.diag(a([p_small])))
        .online(observation_like=obs_small)
        .condition(obs_small, a([y_big]), noise=stx.dense(a([[noise_big]])))
    )
    assert st_small.status == stx.Status.OK
    assert_close(st_small.mean(), [(h_small / p_small) * (y_big / noise_big)], rtol=1e-5, atol=0)

    # Diagonal 2D whitening: large whitening root * large y would overflow spuriously.
    obs_tiny = stx.diag(a([h_tiny]))
    st_tiny = (
        Gaussian.from_precision(stx.diag(a([1.0])))
        .online(observation_like=obs_tiny)
        .condition(obs_tiny, a([y_mid]), noise=stx.dense(a([[noise_small]])))
    )
    assert st_tiny.status == stx.Status.OK
    assert_close(st_tiny.mean(), [(h_tiny / noise_small) * y_mid], rtol=1e-5, atol=0)

    # Dense Potter: S^2 h underflows to zero while (S^2 h) * w * y is large.
    st_col = (
        Gaussian.from_precision(stx.dense(a([[p_col]])))
        .online()
        .condition(stx.dense(a([[h_col]])), a([y_col]), noise_precision=a([w_col]))
    )
    assert st_col.status == stx.Status.OK
    assert_close(st_col.mean(), [(w_col / p_col) * (h_col * y_col)], rtol=1e-5, atol=0)

    # Dense Potter with 2D correlated whitening: C @ design would underflow without scaling.
    st_dense_corr = (
        Gaussian.from_precision(stx.dense(a(p_small * np.eye(2))))
        .online()
        .condition(
            stx.dense(a(h_small * np.eye(2))),
            a([y_big, -y_big]),
            noise=stx.dense(a(noise_big * np.eye(2))),
        )
    )
    assert st_dense_corr.status == stx.Status.OK
    expected_corr = (h_small / p_small) * (y_big / noise_big)
    assert_close(st_dense_corr.mean(), [expected_corr, -expected_corr], rtol=1e-5, atol=0)


def test_unrepresentable_underflow_and_overflow_status(backend, dtype):
    a = arrays(backend, dtype)
    if dtype == np.float32:
        p_u, h_u, w_u, y_u = 1e-35, 1e-25, 1e-25, 1e4
        h_over, w_over = 1e20, 1e20
        w_corr, h_corr, y_corr = 1e-37, 1e-27, 1e38
    else:
        p_u, h_u, w_u, y_u = 1e-280, 1e-200, 1e-200, 1e50
        h_over, w_over = 1e160, 1e160
        w_corr, h_corr, y_corr = 1e-300, 1e-200, 1e300

    # Information update flushes to 0 while the exact posterior mean is representable -> UNRESOLVED.
    diag_prior = Gaussian.from_precision(stx.diag(a([p_u])))
    diag_obs = stx.diag(a([h_u]))
    diag_u = diag_prior.online(observation_like=diag_obs).condition(
        diag_obs, a([y_u]), noise_precision=a([w_u])
    )
    assert diag_u.status == stx.Status.UNRESOLVED
    assert np.isnan(to_host_array(diag_u.mean())).all()

    band_p = Gaussian.from_precision(
        stx.banded((a([p_u, p_u]), a([0.0]), a([0.0])), (0, -1, 1)),
        limits=stx.Limits(max_dense_entries=4),
    )
    sel1 = stx.selection(backend.array([0]), 2)
    sel2 = stx.selection(backend.array([0, 1]), 2)
    for obs, y_obs, kw in (
        (stx.diag(a([h_u])) @ sel1, a([y_u]), {"noise_precision": a([w_u])}),
        (stx.dense(a([[h_u, 0.0]])) @ sel2, a([y_u]), {"noise_precision": a([w_u])}),
        (
            stx.diag(a([h_u, 0.0])) @ sel2,
            a([y_u, 0.0]),
            {"noise_precision": stx.dense(a([[w_u, 0.0], [0.0, w_u]]))},
        ),
    ):
        st_u = band_p.online(observation_like=obs).condition(obs, y_obs, **kw)
        assert st_u.status == stx.Status.UNRESOLVED
        assert np.isnan(to_host_array(st_u.mean())).all()

    # Negligible relative to an existing nonzero prior mean stays OK and preserves the mean.
    prior_nonzero = Gaussian.from_precision(stx.diag(a([p_u])), mean=a([1.0]))
    st_negl = prior_nonzero.online(observation_like=diag_obs).condition(
        diag_obs, a([y_u]), noise_precision=a([w_u])
    )
    assert st_negl.status == stx.Status.OK
    check(st_negl.mean(), [1.0])

    # True posterior mean itself genuinely underflows (< tiny) -> OK with 0.0.
    st_gen_zero = (
        Gaussian.from_precision(stx.diag(a([1.0])))
        .online(observation_like=diag_obs)
        .condition(diag_obs, a([1.0]), noise_precision=a([w_u]))
    )
    assert st_gen_zero.status == stx.Status.OK
    check(st_gen_zero.mean(), [0.0])

    # Overflowing precision increment with y = 0 still reports UNRESOLVED.
    for kind in ("diagonal", "banded_stream", "banded_mixed"):
        if kind == "diagonal":
            obs = stx.diag(a([h_over]))
            st_ov = (
                Gaussian.from_precision(stx.diag(a([1.0])))
                .online(observation_like=obs)
                .condition(obs, a([0.0]), noise_precision=a([w_over]))
            )
        else:
            p_b = Gaussian.from_precision(
                stx.banded((a([1.0, 1.0]), a([0.0]), a([0.0])), (0, -1, 1)),
                limits=stx.Limits(max_dense_entries=4),
            )
            obs = (
                stx.diag(a([h_over])) @ sel1
                if kind == "banded_stream"
                else stx.dense(a([[h_over, 0.0]])) @ sel2
            )
            st_ov = p_b.online(observation_like=obs).condition(
                obs, a([0.0]), noise_precision=a([w_over])
            )
        assert st_ov.status == stx.Status.UNRESOLVED

    # Tiny-scale correlated banded observation violating band envelope still returns VIOLATED.
    wide_prior = band_prior(a, 6, max_dense_entries=4)
    wide_obs = stx.diag(a([h_corr, h_corr])) @ stx.selection(backend.array([0, 4]), 6)
    wide_noise = stx.dense(a(w_corr * np.array([[1.0, 0.2], [0.2, 1.0]])))
    wide_st = wide_prior.online(observation_like=wide_obs).condition(
        wide_obs, a([y_corr, y_corr]), noise_precision=wide_noise
    )
    assert wide_st.status == stx.Status.VIOLATED

    # Recovering from an unrepresentable underflow preserves finite AD on healthy steps.
    if backend.name != "numpy":
        healthy_base = Gaussian.from_precision(stx.diag(a([p_u]))).online(observation_like=diag_obs)

        def recovered(y_good):
            good = healthy_base.condition(stx.diag(a([1.0])), y_good, noise_precision=a([1.0]))
            bad = healthy_base.condition(diag_obs, a([y_u]), noise_precision=a([w_u]))
            return stx.recover(bad, good).mean().sum()

        slope = grad(backend, recovered, a([2.0]))
        check(slope, [1.0])


def test_condition_dense_entry_limits(backend, dtype):
    a = arrays(backend, dtype)

    # Banded mixed dense Gram (32 x 32 = 1024 entries) cannot bypass max_dense_entries.
    for cap in (0, 1023):
        with pytest.raises(stx.PlanningError, match="1024 dense entries"):
            _repeated_indices(backend, dtype, 2, (3,), max_dense_entries=cap)

    # Default Limits() also blocks 32 x 32 = 1024 Gram when input leaves have only 64 entries.
    n, k = 4, 32
    default_prior = Gaussian.from_precision(band_prior(a, n).operator)
    h_rep = stx.dense(a(np.ones((2, k)) / k)) @ stx.selection(backend.array(np.arange(k) % 2), n)
    with pytest.raises(stx.PlanningError, match="1024 dense entries"):
        default_prior.online(observation_like=h_rep).condition(h_rep, a(np.ones(2)), noise=1.0)

    # Banded mixed tall rows (m * k = 64 * 4 = 256 > k * k = 16).
    h_tall = stx.dense(a(np.ones((64, 4)) / 4)) @ stx.selection(backend.array([0, 1, 0, 1]), 4)
    for cap in (0, 255):
        with pytest.raises(stx.PlanningError, match="256 dense entries"):
            band_prior(a, 4, max_dense_entries=cap).online(observation_like=h_tall).condition(
                h_tall, a(np.ones(64)), noise=1.0
            )
    assert (
        band_prior(a, 4, max_dense_entries=256)
        .online(observation_like=h_tall)
        .condition(h_tall, a(np.ones(64)), noise=1.0)
        .status
        == stx.Status.OK
    )

    # Banded correlated noise (m = 4 -> 16 dense entries) for both noise and noise_precision.
    h_corr = stx.selection(backend.array([0, 1, 2, 3]), 8)
    eye4 = stx.dense(a(np.eye(4)))
    for metric in ("noise", "noise_precision"):
        for cap in (0, 15):
            with pytest.raises(stx.PlanningError, match="16 dense entries"):
                band_prior(a, 8, max_dense_entries=cap).online(observation_like=h_corr).condition(
                    h_corr, a(np.ones(4)), **{metric: eye4}
                )
        assert (
            band_prior(a, 8, max_dense_entries=16)
            .online(observation_like=h_corr)
            .condition(h_corr, a(np.ones(4)), **{metric: eye4})
            .status
            == stx.Status.OK
        )

    # Diagonal correlated single-row (m = 1 -> 1 dense entry in _noise Cholesky).
    h_diag1 = stx.selection(backend.array([0]), 4)
    diag_zero = Gaussian.from_precision(
        stx.diag(a(np.ones(4))), limits=stx.Limits(max_dense_entries=0)
    )
    with pytest.raises(stx.PlanningError, match="1 dense entries"):
        diag_zero.online(observation_like=h_diag1).condition(
            h_diag1, a([1.0]), noise=stx.dense(a([[2.0]]))
        )
    diag_one = Gaussian.from_precision(
        stx.diag(a(np.ones(4))), limits=stx.Limits(max_dense_entries=1)
    )
    assert (
        diag_one.online(observation_like=h_diag1)
        .condition(h_diag1, a([1.0]), noise=stx.dense(a([[2.0]])))
        .status
        == stx.Status.OK
    )

    # Dense state with correlated noise when m > n charges m * m = 16 > max(n*n, m*n) = 8.
    h_dense4 = stx.dense(a(np.ones((4, 2))))
    for cap in (8, 15):
        dense_cap = Gaussian.from_precision(
            stx.dense(a(np.eye(2))), limits=stx.Limits(max_dense_entries=cap)
        )
        with pytest.raises(stx.PlanningError, match="16 dense entries"):
            dense_cap.online().condition(h_dense4, a(np.ones(4)), noise=eye4)
    dense_ok = Gaussian.from_precision(
        stx.dense(a(np.eye(2))), limits=stx.Limits(max_dense_entries=16)
    )
    assert dense_ok.online().condition(h_dense4, a(np.ones(4)), noise=eye4).status == stx.Status.OK

    # Genuine streaming rank-1 diagonal and banded updates still need 0 dense entries.
    sel_stream = stx.selection(backend.array([0, 1, 2, 3]), 8)
    for obs in (
        sel_stream,
        stx.diag(a(np.ones(4))) @ sel_stream,
        stx.dense(a(np.ones((4, 1)))) @ stx.selection(backend.array([0]), 8),
    ):
        for kw in (
            {"noise": 1.0},
            {"noise_precision": stx.diag(a(np.ones(4)))},
            {"noise": stx.identity(4, dtype=dtype)},
        ):
            st_b = (
                band_prior(a, 8, max_dense_entries=0)
                .online(observation_like=obs)
                .condition(obs, a(np.ones(4)), **kw)
            )
            assert st_b.status == stx.Status.OK
            st_d = (
                Gaussian.from_precision(
                    stx.diag(a(np.ones(8))), limits=stx.Limits(max_dense_entries=0)
                )
                .online(observation_like=obs)
                .condition(obs, a(np.ones(4)), **kw)
            )
            assert st_d.status == stx.Status.OK


@pytest.mark.parametrize("kind", ["diagonal", "banded_stream", "banded_mixed", "dense"])
def test_extreme_scale_reverse_ad_gradients(autodiff_backend, dtype, kind):
    backend = autodiff_backend
    a = arrays(backend, dtype)

    def make_mean_fn(h_val, w_val):
        if kind == "diagonal":
            obs = stx.diag(a([h_val]))
            state = Gaussian.from_precision(stx.diag(a([1.0]))).online(observation_like=obs)
        elif kind == "dense":
            obs = stx.dense(a([[h_val]]))
            state = Gaussian.from_precision(stx.dense(a([[1.0]]))).online()
        else:
            prior = Gaussian.from_precision(
                stx.banded((a([1.0, 1.0]), a([0.0]), a([0.0])), (0, -1, 1)),
                limits=stx.Limits(max_dense_entries=4),
            )
            obs = (
                stx.diag(a([h_val])) @ stx.selection(backend.array([0]), 2)
                if kind == "banded_stream"
                else stx.dense(a([[h_val, 0.0]])) @ stx.selection(backend.array([0, 1]), 2)
            )
            state = prior.online(observation_like=obs)
        w = a([w_val])
        return lambda y: state.condition(obs, y, noise_precision=w).mean()[0]

    # Large y near fmax: reverse-mode cotangent must not overflow or turn NaN at w = 0.
    y_huge = a([1e38 if dtype == np.float32 else 1e300])
    for w_val, expected in ((1.0, 0.5), (0.0, 0.0)):
        slope = grad(backend, make_mean_fn(1.0, w_val), y_huge)
        assert_close(slope, [expected], rtol=1e-5, atol=1e-7)

    # Small factors where reverse-mode ldexp would flush cotangents to zero.
    if dtype == np.float32:
        h_s, w_s, y_s = 1e-5, 1e-5, 1e-30
    else:
        h_s, w_s, y_s = 1e-160, 1.0, 1e-160
    fn = make_mean_fn(h_s, w_s)
    y_small = a([y_s])
    rev = grad(backend, fn, y_small)
    assert_close(rev, [h_s * w_s], rtol=1e-5, atol=0)
    if backend.name == "jax":
        fwd = jax.jvp(fn, (y_small,), (a([1.0]),))[1]
        assert_close(rev, [fwd], rtol=1e-5, atol=0)


def test_mixed_scale_banded_states_and_correlated_updates(backend, dtype):
    a = arrays(backend, dtype)
    z = a([0.0])

    # Mixed-scale banded prior without updates preserves both mean and variance.
    s1 = 20 if dtype == np.float32 else 160
    p1 = Gaussian.from_precision(
        stx.banded((a([10.0**s1, 10.0**-s1]), z, z), (0, -1, 1)),
        linear=a([0.0, 10.0**-s1]),
        limits=stx.Limits(max_dense_entries=4),
    ).online(observation_like=stx.selection(backend.array([1]), 2))
    assert p1.status == stx.Status.OK
    assert_close(p1.mean(), [0.0, 1.0], rtol=1e-5, atol=1e-7)
    assert_close(p1.variance(), [10.0**-s1, 10.0**s1], rtol=1e-5, atol=0)

    s2 = 30 if dtype == np.float32 else 200
    p2 = Gaussian.from_precision(
        stx.banded((a([10.0**s2, 10.0**-s2]), z, z), (0, -1, 1)),
        linear=a([10.0**s2, 10.0**-s2]),
    ).online(observation_like=stx.selection(backend.array([0]), 2))
    assert p2.status == stx.Status.OK
    assert_close(p2.mean(), [1.0, 1.0], rtol=1e-5, atol=0)
    assert_close(p2.variance(), [10.0**-s2, 10.0**s2], rtol=1e-5, atol=0)

    # Identity precision with extreme mixed-scale linear terms keeps the small coordinate.
    hi, lo = (1e32, 1e-15) if dtype == np.float32 else (1e200, 1e-100)
    p3 = Gaussian.from_precision(
        stx.banded((a([1.0, 1.0]), z, z), (0, -1, 1)),
        linear=a([hi, lo]),
    ).online(observation_like=stx.selection(backend.array([0]), 2))
    assert p3.status == stx.Status.OK
    assert_close(p3.mean(), [hi, lo], rtol=1e-5, atol=0)

    # Correlated banded updates with mixed-scale coordinates keep small rows intact.
    exp_a = 10 if dtype == np.float32 else 85
    sel = stx.selection(backend.array([0, 1]), 2)
    h_b2 = stx.diag(a([10.0**-exp_a, 10.0**exp_a])) @ sel
    st_b2 = (
        Gaussian.from_precision(
            stx.banded((a([10.0**-exp_a, 10.0 ** (2 * exp_a)]), z, z), (0, -1, 1)),
            limits=stx.Limits(max_dense_entries=4),
        )
        .online(observation_like=h_b2)
        .condition(h_b2, a([10.0**-exp_a, 10.0**exp_a]), noise=stx.dense(a(np.eye(2))))
    )
    assert st_b2.status == stx.Status.OK
    assert_close(st_b2.mean(), [10.0**-exp_a, 0.5], rtol=1e-5, atol=0)

    p_c2, h_c2, y_hi = (1e-30, 1e-15, 1e32) if dtype == np.float32 else (1e-200, 1e-100, 1e200)
    h_zero_row = stx.diag(a([0.0, h_c2])) @ sel
    st_c2 = (
        Gaussian.from_precision(
            stx.banded((a([p_c2, p_c2]), z, z), (0, -1, 1)),
            limits=stx.Limits(max_dense_entries=4),
        )
        .online(observation_like=h_zero_row)
        .condition(h_zero_row, a([y_hi, h_c2]), noise=stx.dense(a(np.eye(2))))
    )
    assert st_c2.status == stx.Status.OK
    assert_close(st_c2.mean(), [0.0, 0.5], rtol=1e-5, atol=0)


def test_banded_mixed_underflow_sign_overflow_and_dense_extremes(backend, dtype):
    a = arrays(backend, dtype)
    z = a([0.0])
    sel2 = stx.selection(backend.array([0, 1]), 2)

    # Entrywise underflow in a mixed banded row must return UNRESOLVED (never flipped sign or 0).
    if dtype == np.float32:
        p_s, h_s, w_s = 1e-30, 1e-20, 1e-30
        p_o, h_o, w_o = 1e-30, 1e-10, 1e-35
        y_large = 2e38
        h_sub, w_sub, y_sub = 1e-40, 1e30, 1e20
        p_sn, h_sn, w_sn, y_sn = 1e-35, 1e-25, 1e-25, 1e5
        h0_d, h1_d, w_d, y_d = 1e15, 1e-32, 1e-30, 1e37
    else:
        p_s, h_s, w_s = 1e-200, 1e-150, 1e-200
        p_o, h_o, w_o = 1e-200, 1e-100, 1e-220
        y_large = 1e308
        h_sub, w_sub, y_sub = 1e-315, 1e200, 1e150
        p_sn, h_sn, w_sn, y_sn = 1e-280, 1e-160, 1e-160, 1e10
        h0_d, h1_d, w_d, y_d = 1e100, 1e-220, 1e-200, 1e250

    obs_sign = stx.dense(a([[1.0, h_s]])) @ sel2
    st_sign = (
        Gaussian.from_precision(
            stx.banded((a([p_s, p_s]), z, z), (0, -1, 1)),
            limits=stx.Limits(max_dense_entries=4),
        )
        .online(observation_like=obs_sign)
        .condition(obs_sign, a([1.0]), noise_precision=a([w_s]))
    )
    assert st_sign.status == stx.Status.UNRESOLVED

    obs_mixed_u = stx.dense(a([[1.0, h_o]])) @ sel2
    st_mixed_u = (
        Gaussian.from_precision(
            stx.banded((a([1.0, p_o]), z, z), (0, -1, 1)),
            limits=stx.Limits(max_dense_entries=4),
        )
        .online(observation_like=obs_mixed_u)
        .condition(obs_mixed_u, a([1.0]), noise_precision=a([w_o]))
    )
    assert st_mixed_u.status == stx.Status.UNRESOLVED

    # Large finite y near fmax on unit banded row must not spuriously overflow.
    obs_big = stx.dense(a([[1.0, 0.0]])) @ sel2
    st_big = (
        Gaussian.from_precision(
            stx.banded((a([1.0, 1.0]), z, z), (0, -1, 1)),
            limits=stx.Limits(max_dense_entries=4),
        )
        .online(observation_like=obs_big)
        .condition(obs_big, a([y_large]), noise_precision=a([1.0]))
    )
    assert st_big.status == stx.Status.OK
    assert_close(st_big.mean(), [0.5 * y_large, 0.0], rtol=1e-5, atol=0)

    # Subnormal input design must be flagged UNRESOLVED on diagonal and dense (even under FTZ).
    st_sub_d = (
        Gaussian.from_precision(stx.diag(a([1.0])))
        .online(observation_like=stx.diag(a([1.0])))
        .condition(stx.diag(a([h_sub])), a([y_sub]), noise_precision=a([w_sub]))
    )
    st_sub_dense = (
        Gaussian.from_precision(stx.dense(a([[1.0]])))
        .online()
        .condition(stx.dense(a([[h_sub]])), a([y_sub]), noise_precision=a([w_sub]))
    )
    assert st_sub_d.status == stx.Status.UNRESOLVED
    assert st_sub_dense.status == stx.Status.UNRESOLVED

    # Subnormal linear increment (partial underflow losing mantissa bits) must return UNRESOLVED.
    st_sn = (
        Gaussian.from_precision(stx.diag(a([p_sn])))
        .online(observation_like=stx.diag(a([1.0])))
        .condition(stx.diag(a([h_sn])), a([y_sn]), noise_precision=a([w_sn]))
    )
    assert st_sn.status == stx.Status.UNRESOLVED

    # Dense Potter with extreme mixed-scale row keeps both components accurately.
    st_dense_mix = (
        Gaussian.from_precision(stx.dense(a(np.eye(2))))
        .online()
        .condition(stx.dense(a([[h0_d, h1_d]])), a([y_d]), noise_precision=a([w_d]))
    )
    assert st_dense_mix.status == stx.Status.OK
    expected0 = 0.5 * (h0_d * w_d) * y_d
    expected1 = 0.5 * (h1_d * y_d) * w_d
    assert_close(st_dense_mix.mean(), [expected0, expected1], rtol=1e-5, atol=0)


def test_banded_multi_rhs_budget_and_default_correlated_limit(backend, dtype):
    a = arrays(backend, dtype)

    # Banded multi-RHS (n=4, columns=m=d=16) fits its 2D workspace budget without 3D temporaries.
    n, k, m, d = 4, 16, 16, 16
    limits = stx.Limits(max_dense_entries=k * k, max_stored_entries=1040)
    prior = Gaussian.from_precision(
        band_prior(a, n).operator,
        linear=a(np.zeros((n, d))),
        limits=limits,
    )
    h = stx.dense(a(np.ones((m, k)) / k)) @ stx.selection(backend.array(np.arange(k) % 2), n)
    state = prior.online(observation_like=h).condition(h, a(np.ones((m, d))), noise=1.0)
    assert state.status == stx.Status.OK

    # Default Limits() allows an explicitly supplied dense correlated noise matrix with m > n.
    dense_prior = Gaussian.from_precision(stx.dense(a(np.eye(2))))
    h_tall = stx.dense(a(np.ones((3, 2))))
    st_default = dense_prior.online().condition(
        h_tall, a(np.ones(3)), noise=stx.dense(a(np.eye(3)))
    )
    assert st_default.status == stx.Status.OK
    assert_close(st_default.mean(), [3 / 7, 3 / 7], rtol=1e-5, atol=0)

    # Default Limits() still rejects densifying a structured correlated noise operator (m*m > m).
    h_16 = stx.dense(a(np.ones((16, 2))))
    col = a([0.5**i for i in range(16)])
    with pytest.raises(stx.PlanningError, match="256 dense entries"):
        dense_prior.online().condition(
            h_16, a(np.ones(16)), noise=stx.toeplitz(col, stx.positive_definite)
        )


def test_subnormal_relevance_gating_across_structures(backend, dtype):
    a = arrays(backend, dtype)
    tiny = np.finfo(dtype).tiny
    sub = float(np.nextafter(tiny, dtype(0.0)))

    # RBF kernel design with negligible subnormal far-field entries matches batch Gaussian.
    span = 14.0 if dtype == np.float32 else 39.0
    xs = np.linspace(0.0, span, 16, dtype=dtype)
    zs = np.linspace(0.0, span, 12, dtype=dtype)
    design_np = np.exp(-0.5 * (xs[:, None] - zs[None, :]) ** 2).astype(dtype)
    design_np[0, -1] = dtype(sub)
    design_np[-1, 0] = dtype(sub)
    y_np = np.sin(xs).astype(dtype)

    prior = Gaussian.from_precision(stx.dense(a(np.eye(12))))
    obs = stx.dense(a(design_np))
    online = prior.online().condition(obs, a(y_np), noise=0.01)
    batch = prior.condition(obs, a(y_np), noise=0.01)
    tol = 1e-5 if dtype == np.float32 else 1e-11
    assert online.status == stx.Status.OK
    assert_close(online.mean(), batch.mean(), rtol=tol, atol=tol)
    assert_close(online.variance(), batch.variance(), rtol=tol, atol=tol)

    # Sequential single-row updates on the same RBF design also remain OK.
    seq = prior.online()
    for i in range(4):
        seq = seq.condition(stx.dense(a(design_np[i : i + 1])), a(y_np[i : i + 1]), noise=0.01)
    assert seq.status == stx.Status.OK

    # Diagonal and mixed banded updates with negligible subnormal entries remain OK.
    d_obs = stx.diag(a([1.0, sub]))
    d_post = (
        Gaussian.from_precision(stx.diag(a([1.0, 1.0])))
        .online(observation_like=d_obs)
        .condition(d_obs, a([1.0, 1.0]), noise_precision=a([1.0, 1.0]))
    )
    assert d_post.status == stx.Status.OK
    assert_close(d_post.mean(), [0.5, 0.0], rtol=1e-5, atol=1e-7)

    sel2 = stx.selection(backend.array([0, 1]), 2)
    b_obs = stx.dense(a([[1.0, sub]])) @ sel2
    b_post = (
        Gaussian.from_precision(
            stx.banded((a([1.0, 1.0]), a([0.0]), a([0.0])), (0, -1, 1)),
            limits=stx.Limits(max_dense_entries=4),
        )
        .online(observation_like=b_obs)
        .condition(b_obs, a([1.0]), noise_precision=a([1.0]))
    )
    assert b_post.status == stx.Status.OK
    assert_close(b_post.mean(), [0.5, 0.0], rtol=1e-5, atol=1e-7)


def test_dense_design_and_diagonal_extreme_scale_ad(autodiff_backend, dtype):
    backend = autodiff_backend
    a = arrays(backend, dtype)

    # Dense Potter dmean/dh and dvar/dh remain exact at tiny normal design entries.
    if dtype == np.float32:
        mean_cases = [(1e-20, 1.0, 1e-20, 1e-20), (1e-30, 1e-5, 1e-5, 1e-10)]
        var_cases = [1e-20, 1e-25]
        p_d, h_d, w_d, y_d, exp_dy = 1e-30, 1e-20, 1e10, 1e11, 5e19
    else:
        mean_cases = [(1e-160, 1.0, 1e-160, 1e-160), (1e-200, 1e-40, 1e-40, 1e-80)]
        var_cases = [1e-160]
        p_d, h_d, w_d, y_d, exp_dy = 1e-240, 1e-160, 1e80, 1e90, 5e159

    dense_prior = Gaussian.from_precision(stx.dense(a([[1.0]]))).online()
    for h0, w0, y0, expected in mean_cases:
        y_arr, w_arr = a([y0]), a([w0])
        slope = grad(
            backend,
            lambda h, y=y_arr, w=w_arr: dense_prior.condition(
                stx.dense(h), y, noise_precision=w
            ).mean()[0],
            a([[h0]]),
        )
        assert_close(slope, [[expected]], rtol=1e-5, atol=0)

    for h0 in var_cases:
        y_zero, w_one = a([0.0]), a([1.0])
        expected = -2.0 * h0 / ((1.0 + h0 * h0) ** 2)
        slope = grad(
            backend,
            lambda h, y=y_zero, w=w_one: dense_prior.condition(
                stx.dense(h), y, noise_precision=w
            ).variance()[0],
            a([[h0]]),
        )
        assert_close(slope, [[expected]], rtol=1e-5, atol=0)

    # Diagonal reverse-mode dmean/dy avoids overflow when conj(H) * w is already normal.
    diag_obs = stx.diag(a([h_d]))
    diag_prior = Gaussian.from_precision(stx.diag(a([p_d]))).online(observation_like=diag_obs)
    w_diag = a([w_d])
    dy = grad(
        backend,
        lambda y: diag_prior.condition(diag_obs, y, noise_precision=w_diag).mean()[0],
        a([y_d]),
    )
    assert np.all(np.isfinite(to_host_array(dy)))
    assert_close(dy, [exp_dy], rtol=1e-5, atol=0)


def test_dense_partial_column_flush_and_banded_2d_and_correlated_extremes(backend, dtype):
    a = arrays(backend, dtype)
    z = a([0.0])
    sel2 = stx.selection(backend.array([0, 1]), 2)

    if dtype == np.float32:
        p1, h1, y1, w1 = 1e9, [1e-31, 1e-14], 1e30, 1e16
        p2, h2, y2, w2 = 1e30, [1e15, 1e-20], 1e37, 1.0
        hm0, hm1, wm, ym = 1e15, 1e-20, 1e-30, 1e15
        pA, hA, wA, tA = 1e-36, 1e-3, 1e-30, 1e-31
        pB, hB, wB, tB, expB = 1.0, 1e-20, 1e30, 1e25, 1e35
    else:
        p1, h1, y1, w1 = 1e60, [1e-260, 1e-100], 1e200, 1e130
        p2, h2, y2, w2 = 1e200, [1e100, 1e-150], 1e250, 1.0
        hm0, hm1, wm, ym = 1e100, 1e-160, 1e-200, 1e100
        pA, hA, wA, tA = 1e-290, 1e-20, 1e-250, 1e-250
        pB, hB, wB, tB, expB = 1.0, 1e-150, 1e200, 1e180, 1e230

    # Dense Potter: single-component flush in column = S @ u must return UNRESOLVED.
    for p_val, h_vec, y_val, w_val in ((p1, h1, y1, w1), (p2, h2, y2, w2)):
        st = (
            Gaussian.from_precision(stx.dense(a(p_val * np.eye(2))))
            .online()
            .condition(stx.dense(a([h_vec])), a([y_val]), noise_precision=a([w_val]))
        )
        assert st.status == stx.Status.UNRESOLVED
        assert np.isnan(to_host_array(st.mean())).all()

    # Mixed banded with 2D channel axis matches 1D underflow detection (never flipped sign).
    obs_m = stx.dense(a([[hm0, hm1]])) @ sel2
    st_m1 = (
        Gaussian.from_precision(
            stx.banded((a([1.0, 1.0]), z, z), (0, -1, 1)),
            limits=stx.Limits(max_dense_entries=4),
        )
        .online(observation_like=obs_m)
        .condition(obs_m, a([ym]), noise_precision=a([wm]))
    )
    st_m2 = (
        Gaussian.from_precision(
            stx.banded((a([1.0, 1.0]), z, z), (0, -1, 1)),
            linear=a([[0.0], [0.0]]),
            limits=stx.Limits(max_dense_entries=4),
        )
        .online(observation_like=obs_m)
        .condition(obs_m, a([[ym]]), noise_precision=a([wm]))
    )
    assert st_m1.status == stx.Status.UNRESOLVED
    assert st_m2.status == stx.Status.UNRESOLVED

    # Banded correlated with dense precision wI: detect underflow and avoid spurious overflow.
    obs_a = stx.diag(a([hA, 0.0])) @ sel2
    st_a = (
        Gaussian.from_precision(
            stx.banded((a([pA, pA]), z, z), (0, -1, 1)),
            limits=stx.Limits(max_dense_entries=4),
        )
        .online(observation_like=obs_a)
        .condition(obs_a, a([tA, 0.0]), noise_precision=stx.dense(a(wA * np.eye(2))))
    )
    assert st_a.status == stx.Status.UNRESOLVED

    obs_b = stx.diag(a([hB, 0.0])) @ sel2
    st_b = (
        Gaussian.from_precision(
            stx.banded((a([pB, pB]), z, z), (0, -1, 1)),
            limits=stx.Limits(max_dense_entries=4),
        )
        .online(observation_like=obs_b)
        .condition(obs_b, a([tB, 0.0]), noise_precision=stx.dense(a(wB * np.eye(2))))
    )
    assert st_b.status == stx.Status.OK
    assert_close(st_b.mean(), [expB, 0.0], rtol=1e-4, atol=0)


def test_dense_unobserved_coordinates_rbf_wide_grid_and_u_flush(backend, dtype):
    a = arrays(backend, dtype)
    tiny = np.finfo(dtype).tiny
    if dtype == np.float32:
        small_h, c_h, c_y = 1e-25, 1e-20, 1e20
        p_u, h_u, w_u, y_u = 1e30, 1e-25, 1e30, 1e30
        span = 16.0
        tol = 1e-5
    else:
        small_h, c_h, c_y = 1e-160, 1e-160, 1e160
        p_u, h_u, w_u, y_u = 1e200, 1e-160, 1e200, 1e200
        span = 45.0
        tol = 1e-11

    # Ordinary all-normal dense rows with unobserved zero coordinates must stay OK.
    st_unobs = (
        Gaussian.from_precision(stx.dense(a(np.eye(3))))
        .online()
        .condition(stx.dense(a([[1.0, small_h, 0.0]])), a([3.0]), noise=1.0)
    )
    assert st_unobs.status == stx.Status.OK
    assert_close(st_unobs.mean(), [1.5, 1.5 * small_h, 0.0], rtol=1e-5, atol=0)

    st_pair = (
        Gaussian.from_precision(stx.dense(a(np.eye(2))))
        .online()
        .condition(stx.dense(a([[c_h, 0.0]])), a([c_y]), noise_precision=a([1.0]))
    )
    assert st_pair.status == stx.Status.OK
    assert_close(st_pair.mean(), [1.0, 0.0], rtol=1e-5, atol=0)

    # Wide RBF grid (12 rows x 16 cols) matches batch both with and without subnormals.
    xs = np.linspace(0.0, span, 12, dtype=dtype)
    zs = np.linspace(0.0, span, 16, dtype=dtype)
    h_rbf = np.exp(-0.5 * (xs[:, None] - zs[None, :]) ** 2).astype(dtype)
    y_rbf = np.sin(xs).astype(dtype)
    prior_rbf = Gaussian.from_precision(stx.dense(a(np.eye(16))))
    for zero_sub in (False, True):
        h_mat = np.where(np.abs(h_rbf) < tiny, dtype(0.0), h_rbf) if zero_sub else h_rbf
        obs = stx.dense(a(h_mat))
        online = prior_rbf.online().condition(obs, a(y_rbf), noise=0.01)
        batch = prior_rbf.condition(obs, a(y_rbf), noise=0.01)
        assert online.status == stx.Status.OK
        assert_close(online.mean(), batch.mean(), rtol=tol, atol=tol)

    # Genuine single-component flush in u = row @ S must return UNRESOLVED (never 0 + OK).
    st_u_flush = (
        Gaussian.from_precision(stx.dense(a(p_u * np.eye(2))))
        .online()
        .condition(stx.dense(a([[1.0, h_u]])), a([y_u]), noise_precision=a([w_u]))
    )
    assert st_u_flush.status == stx.Status.UNRESOLVED
    assert np.isnan(to_host_array(st_u_flush.mean())).all()

    # Large prior mean on an unrelated channel must not mask a flushed channel's update.
    big_prior = 1e20 if dtype == np.float32 else 1e150
    st_ch_flush = (
        Gaussian.from_precision(
            stx.dense(a(p_u * np.eye(2))),
            mean=a([[0.0, 0.0], [0.0, big_prior]]),
        )
        .online()
        .condition(stx.dense(a([[1.0, h_u]])), a([[y_u, 0.0]]), noise_precision=a([w_u]))
    )
    assert st_ch_flush.status == stx.Status.UNRESOLVED
    assert np.isnan(to_host_array(st_ch_flush.mean())).all()

    # Seeded random RBF designs spanning wide lengthscales stay OK and match batch.
    rng = np.random.default_rng(7)
    for _ in range(12):
        x_pts = rng.uniform(0.0, span, size=(8,)).astype(dtype)
        z_pts = rng.uniform(0.0, span, size=(6,)).astype(dtype)
        h_rand = np.exp(-0.5 * (x_pts[:, None] - z_pts[None, :]) ** 2).astype(dtype)
        y_rand = rng.standard_normal(8).astype(dtype)
        pr_rand = Gaussian.from_precision(stx.dense(a(np.eye(6))))
        on_rand = pr_rand.online().condition(stx.dense(a(h_rand)), a(y_rand), noise=0.01)
        assert on_rand.status == stx.Status.OK


def test_zero_channel_dense_and_correlated_updates(backend, dtype):
    a = arrays(backend, dtype)

    # Dense Potter with zero channels updates variance cleanly without empty-reduction errors.
    st_dense = (
        Gaussian.from_precision(stx.dense(a(np.eye(2))), linear=a(np.zeros((2, 0))))
        .online()
        .condition(stx.dense(a([[1.0, 0.0]])), a(np.zeros((1, 0))), noise=1.0)
    )
    assert st_dense.status == stx.Status.OK
    assert st_dense.mean().shape == (2, 0)
    assert_close(st_dense.variance(), [0.5, 1.0], rtol=1e-5, atol=0)

    # Banded correlated with zero channels updates variance cleanly.
    sel2 = stx.selection(backend.array([0, 1]), 2)
    obs_b = stx.dense(a([[1.0, 0.0]])) @ sel2
    st_band = (
        Gaussian.from_precision(
            stx.banded((a([1.0, 1.0]), a([0.0]), a([0.0])), (0, -1, 1)),
            linear=a(np.zeros((2, 0))),
            limits=stx.Limits(max_dense_entries=4),
        )
        .online(observation_like=obs_b)
        .condition(obs_b, a(np.zeros((1, 0))), noise=stx.dense(a([[1.0]])))
    )
    assert st_band.status == stx.Status.OK
    assert st_band.mean().shape == (2, 0)
    assert_close(st_band.variance(), [0.5, 1.0], rtol=1e-5, atol=0)


def test_diagonal_extreme_scale_weight_and_design_ad(autodiff_backend, dtype):
    backend = autodiff_backend
    a = arrays(backend, dtype)
    if dtype == np.float32:
        p0, h0, w0, y0, exp_dw = 1e-15, 1e-20, 1e-5, 1e25, 1e20
    else:
        p0, h0, w0, y0, exp_dw = 1e-120, 1e-160, 1e-40, 1e200, 1e160

    obs = stx.diag(a([h0]))
    prior = Gaussian.from_precision(stx.diag(a([p0]))).online(observation_like=obs)
    y_arr = a([y0])
    for w_val in (w0, 0.0):
        dw = grad(
            backend,
            lambda w: prior.condition(obs, y_arr, noise_precision=w).mean()[0],
            a([w_val]),
        )
        assert np.all(np.isfinite(to_host_array(dw)))
        assert_close(dw, [exp_dw], rtol=1e-5, atol=0)

    # At zero weight, dmean/dh must be exact zero (never inf * 0 = NaN).
    w_zero = a([0.0])
    dh = grad(
        backend,
        lambda h: (
            Gaussian.from_precision(stx.diag(a([p0])))
            .online(observation_like=stx.diag(h))
            .condition(stx.diag(h), y_arr, noise_precision=w_zero)
            .mean()[0]
        ),
        a([h0]),
    )
    assert np.all(np.isfinite(to_host_array(dh)))
    assert_close(dh, [0.0], rtol=0, atol=0)

    # Normal conj(H) * w below sqrt(tiny) and straddling 1 still avoids reverse-mode overflow.
    if dtype == np.float32:
        p_t, h_t, w_t, y_t, y_t2, exp_dy = 1e-30, 1e-30, 1e10, 1e11, 1e20, 1e10
    else:
        p_t, h_t, w_t, y_t, y_t2, exp_dy = 1e-240, 1e-240, 1e80, 1e90, 1e160, 1e80
    obs_t = stx.diag(a([h_t]))
    prior_t = Gaussian.from_precision(stx.diag(a([p_t]))).online(observation_like=obs_t)
    w_t_arr = a([w_t])
    dy_t = grad(
        backend,
        lambda y: prior_t.condition(obs_t, y, noise_precision=w_t_arr).mean()[0],
        a([y_t]),
    )
    assert np.all(np.isfinite(to_host_array(dy_t)))
    assert_close(dy_t, [exp_dy], rtol=1e-5, atol=0)
    dy_t2 = grad(
        backend,
        lambda y: prior_t.condition(obs_t, y, noise_precision=w_t_arr).mean()[0],
        a([y_t2]),
    )
    assert np.all(np.isfinite(to_host_array(dy_t2)))
    assert_close(dy_t2, [exp_dy], rtol=1e-5, atol=0)

    # Unit factor boundary (|a|=1 or |b|=1) must not trigger straddling when y is huge.
    dw_unit = grad(
        backend,
        lambda w: prior.condition(obs, y_arr, noise_precision=w).mean()[0],
        a([1.0]),
    )
    assert np.all(np.isfinite(to_host_array(dw_unit)))
    assert_close(dw_unit, [exp_dw], rtol=1e-5, atol=0)

    w_small = a([h0])
    dh_unit = grad(
        backend,
        lambda h: (
            Gaussian.from_precision(stx.diag(a([p0])))
            .online(observation_like=stx.diag(h))
            .condition(stx.diag(h), y_arr, noise_precision=w_small)
            .mean()[0]
        ),
        a([1.0]),
    )
    exp_dh_unit = (h0 * y0) * ((p0 - h0) / (p0 + h0)) / (p0 + h0)
    assert np.all(np.isfinite(to_host_array(dh_unit)))
    assert_close(dh_unit, [exp_dh_unit], rtol=1e-5, atol=0)

    # Balanced cube-root scaling keeps dw/dh finite across arbitrary factors above 1.
    next_one = float(np.nextafter(dtype(1.0), dtype(np.inf)))
    for factor_hi in (2.0, next_one):
        dw_hi = grad(
            backend,
            lambda w: prior.condition(obs, y_arr, noise_precision=w).mean()[0],
            a([factor_hi]),
        )
        assert np.all(np.isfinite(to_host_array(dw_hi)))
        assert_close(dw_hi, [exp_dw], rtol=1e-5, atol=0)

        dh_hi = grad(
            backend,
            lambda h: (
                Gaussian.from_precision(stx.diag(a([p0])))
                .online(observation_like=stx.diag(h))
                .condition(stx.diag(h), y_arr, noise_precision=w_small)
                .mean()[0]
            ),
            a([factor_hi]),
        )
        denom_hi = p0 + factor_hi * factor_hi * h0
        exp_dh_hi = (h0 * y0) * ((p0 - factor_hi * factor_hi * h0) / denom_hi) / denom_hi
        assert np.all(np.isfinite(to_host_array(dh_hi)))
        assert_close(dh_hi, [exp_dh_hi], rtol=1e-5, atol=0)

    # Two zero factors paired with an extreme third factor must keep all gradients exact zero.
    y_huge = a([1e35 if dtype == np.float32 else 1e250])
    dh_zz = grad(
        backend,
        lambda h: (
            Gaussian.from_precision(stx.diag(a([p0])))
            .online(observation_like=stx.diag(h))
            .condition(stx.diag(h), y_huge, noise_precision=w_zero)
            .mean()[0]
        ),
        a([0.0]),
    )
    assert np.all(np.isfinite(to_host_array(dh_zz)))
    assert_close(dh_zz, [0.0], rtol=0, atol=0)

    # Small |y| <= 1 with normal conj(H) * w keeps plain (a * b) * c so dy is never flushed.
    p_hi, y_lo = (1e30, 1e-30) if dtype == np.float32 else (1e240, 1e-240)
    obs_one = stx.diag(a([1.0]))
    prior_hi = Gaussian.from_precision(stx.diag(a([p_hi])), mean=a([1.0])).online(
        observation_like=obs_one
    )
    w_one = a([1.0])
    dy_hi_prec = grad(
        backend,
        lambda y: prior_hi.condition(obs_one, y, noise_precision=w_one).mean()[0],
        a([y_lo]),
    )
    assert np.all(np.isfinite(to_host_array(dy_hi_prec)))
    assert_close(dy_hi_prec, [1.0 / p_hi], rtol=1e-5, atol=0)

    h_big, w_big, y_tiny, exp_dy_big = (
        (1e6, 1e24, 1e-36, 1e-6) if dtype == np.float32 else (1e50, 1e180, 1e-270, 1e-50)
    )
    obs_big = stx.diag(a([h_big]))
    prior_unit = Gaussian.from_precision(stx.diag(a([1.0]))).online(observation_like=obs_big)
    w_big_arr = a([w_big])
    dy_big_hw = grad(
        backend,
        lambda y: prior_unit.condition(obs_big, y, noise_precision=w_big_arr).mean()[0],
        a([y_tiny]),
    )
    assert np.all(np.isfinite(to_host_array(dy_big_hw)))
    assert_close(dy_big_hw, [exp_dy_big], rtol=1e-5, atol=0)

    # Opposing-exponent cancellation keeps dh exact on banded streaming and diagonal updates.
    w_opp, y_opp = (1e20, 1e-20) if dtype == np.float32 else (1e160, 1e-160)
    z_band = a([0.0])
    sel1 = stx.selection(backend.array([0]), 2)
    w_opp_arr, y_opp_arr = a([w_opp]), a([y_opp])
    dh_band = grad(
        backend,
        lambda h: (
            Gaussian.from_precision(stx.banded((a([1.0, 1.0]), z_band, z_band), (0, -1, 1)))
            .online(observation_like=stx.diag(h) @ sel1)
            .condition(stx.diag(h) @ sel1, y_opp_arr, noise_precision=w_opp_arr)
            .mean()[0]
        ),
        a([1.0]),
    )
    assert np.all(np.isfinite(to_host_array(dh_band)))
    assert_close(dh_band, [-y_opp], rtol=1e-5, atol=0)

    if dtype == np.float32:
        p_o2, h_o2, w_o2, y_o2, exp_dh_o2 = 1e27, 1e-3, 1e25, 1e-12, 1e-14
        p_c1, h_c1, w_c1, y_c1, exp_dh_c1 = 1e10, 1e-10, 1e29, 1e-36, 9.0e-18 / 1.21
        p_c2, h_c2, exp_dh_c2 = 1e30, 1e-30, 2e-30
    else:
        p_o2, h_o2, w_o2, y_o2, exp_dh_o2 = 1e200, 1e-20, 1e190, 1e-90, 1e-100
        p_c1, h_c1, w_c1, y_c1, exp_dh_c1 = 1e80, 1e-80, 1e239, 1e-280, 9.0e-122 / 1.21
        p_c2, h_c2, exp_dh_c2 = 1e240, 1e-240, 2e-240

    w_o2_arr, y_o2_arr = a([w_o2]), a([y_o2])
    dh_o2 = grad(
        backend,
        lambda h: (
            Gaussian.from_precision(stx.diag(a([p_o2])))
            .online(observation_like=stx.diag(h))
            .condition(stx.diag(h), y_o2_arr, noise_precision=w_o2_arr)
            .mean()[0]
        ),
        a([h_o2]),
    )
    assert np.all(np.isfinite(to_host_array(dh_o2)))
    assert_close(dh_o2, [exp_dh_o2], rtol=1e-5, atol=0)

    w_c1_arr, y_c1_arr = a([w_c1]), a([y_c1])
    dh_c1 = grad(
        backend,
        lambda h: (
            Gaussian.from_precision(stx.diag(a([p_c1])))
            .online(observation_like=stx.diag(h))
            .condition(stx.diag(h), y_c1_arr, noise_precision=w_c1_arr)
            .mean()[0]
        ),
        a([h_c1]),
    )
    assert np.all(np.isfinite(to_host_array(dh_c1)))
    assert_close(dh_c1, [exp_dh_c1], rtol=1e-5, atol=0)

    y_two = a([2.0])
    dh_c2 = grad(
        backend,
        lambda h: (
            Gaussian.from_precision(stx.diag(a([p_c2])), mean=a([1.0]))
            .online(observation_like=stx.diag(h))
            .condition(stx.diag(h), y_two, noise_precision=w_one)
            .mean()[0]
        ),
        a([h_c2]),
    )
    assert np.all(np.isfinite(to_host_array(dh_c2)))
    assert_close(dh_c2, [exp_dh_c2], rtol=1e-5, atol=0)

    # Canceling (e1, e2) before e3 preserves natural conj(H) * w = 1 cancellation in dy.
    if dtype == np.float32:
        p_hw, h_hw, w_hw = float(2.0**110), float(2.0**-100), float(2.0**100)
    else:
        p_hw, h_hw, w_hw = float(2.0**900), float(2.0**-800), float(2.0**800)
    obs_hw = stx.diag(a([h_hw]))
    prior_hw = Gaussian.from_precision(stx.diag(a([p_hw])), mean=a([1.0])).online(
        observation_like=obs_hw
    )
    w_hw_arr = a([w_hw])
    dy_hw = grad(
        backend,
        lambda y: prior_hw.condition(obs_hw, y, noise_precision=w_hw_arr).mean()[0],
        a([h_hw]),
    )
    assert np.all(np.isfinite(to_host_array(dy_hw)))
    assert_close(dy_hw, [1.0 / p_hw], rtol=1e-5, atol=0)

    # Runtime-cotangent-balanced AD keeps both high-P and low-P dual regimes exact.
    if dtype == np.float32:
        p_hi_c, e_c, p_lo_c, p_lo_all = float(2.0**124), 62, float(2.0**-100), float(2.0**-80)
    else:
        p_hi_c, e_c, p_lo_c, p_lo_all = float(2.0**1000), 500, float(2.0**-800), float(2.0**-700)
    h_c, w_c, y_c = float(2.0**-e_c), float(2.0**-e_c), float(2.0**e_c)
    obs_hi_c = stx.diag(a([h_c]))
    prior_hi_c = Gaussian.from_precision(stx.diag(a([p_hi_c])), mean=a([1.0])).online(
        observation_like=obs_hi_c
    )
    y_c_arr = a([y_c])
    w_c_arr = a([w_c])
    dw_hi_c = grad(
        backend,
        lambda w: prior_hi_c.condition(obs_hi_c, y_c_arr, noise_precision=w).mean()[0],
        w_c_arr,
    )
    dh_hi_c = grad(
        backend,
        lambda h: (
            Gaussian.from_precision(stx.diag(a([p_hi_c])), mean=a([1.0]))
            .online(observation_like=stx.diag(h))
            .condition(stx.diag(h), y_c_arr, noise_precision=w_c_arr)
            .mean()[0]
        ),
        a([h_c]),
    )
    assert np.all(np.isfinite(to_host_array(dw_hi_c)))
    assert np.all(np.isfinite(to_host_array(dh_hi_c)))
    assert_close(dw_hi_c, [1.0 / p_hi_c], rtol=1e-5, atol=0)
    assert_close(dh_hi_c, [1.0 / p_hi_c], rtol=1e-5, atol=0)

    prior_lo_c = Gaussian.from_precision(stx.diag(a([p_lo_c]))).online(observation_like=obs_hi_c)
    dy_lo_c = grad(
        backend,
        lambda y: prior_lo_c.condition(obs_hi_c, y, noise_precision=w_c_arr).mean()[0],
        y_c_arr,
    )
    assert np.all(np.isfinite(to_host_array(dy_lo_c)))
    assert_close(dy_lo_c, [float(2.0 ** (-2 * e_c)) / p_lo_c], rtol=1e-5, atol=0)

    prior_lo_all = Gaussian.from_precision(stx.diag(a([p_lo_all]))).online(
        observation_like=obs_hi_c
    )
    dw_lo_all = grad(
        backend,
        lambda w: prior_lo_all.condition(obs_hi_c, y_c_arr, noise_precision=w).mean()[0],
        w_c_arr,
    )
    assert np.all(np.isfinite(to_host_array(dw_lo_all)))
    assert_close(dw_lo_all, [1.0 / p_lo_all], rtol=1e-5, atol=0)

    # Direct scaled_mul3 VJP under both dual cotangents g = 1/p_hi_c and g = 1/p_lo_c.
    for g_val, exp_ab, exp_c in (
        (1.0 / p_hi_c, 1.0 / p_hi_c, 0.0),
        (1.0 / p_lo_c, 1.0 / p_lo_c, float(2.0 ** (-2 * e_c)) / p_lo_c),
    ):
        g_arr = a([g_val])
        ga_s = grad(
            backend, lambda x, g=g_arr: scaled_mul3(x, w_c_arr, y_c_arr)[0] * g[0], a([h_c])
        )
        gb_s = grad(
            backend, lambda x, g=g_arr: scaled_mul3(a([h_c]), x, y_c_arr)[0] * g[0], w_c_arr
        )
        gc_s = grad(
            backend, lambda x, g=g_arr: scaled_mul3(a([h_c]), w_c_arr, x)[0] * g[0], y_c_arr
        )
        assert_close(ga_s, [exp_ab], rtol=1e-5, atol=0)
        assert_close(gb_s, [exp_ab], rtol=1e-5, atol=0)
        assert_close(gc_s, [exp_c], rtol=1e-5, atol=0)


def test_banded_multi_row_2d_and_multi_channel_correlated_underflow(backend, dtype):
    a = arrays(backend, dtype)
    z = a([0.0])
    sel2 = stx.selection(backend.array([0, 1]), 2)
    if dtype == np.float32:
        h00, h01, w0, y0, y1 = 1e15, 1e-20, 1e-30, 1e15, 1e-37
        p_c, h_c, w_c, y_c = 1e-36, 1e-3, 1e-30, 1e-31
    else:
        h00, h01, w0, y0, y1 = 1e100, 1e-160, 1e-200, 1e100, 1e-300
        p_c, h_c, w_c, y_c = 1e-290, 1e-20, 1e-250, 1e-250

    # A second healthy row must not mask a flushed first row on a 2D channel RHS.
    obs_rows = stx.dense(a([[h00, h01], [0.0, 1.0]])) @ sel2
    st_1d = (
        Gaussian.from_precision(
            stx.banded((a([1.0, 1.0]), z, z), (0, -1, 1)),
            limits=stx.Limits(max_dense_entries=4),
        )
        .online(observation_like=obs_rows)
        .condition(obs_rows, a([y0, y1]), noise_precision=a([w0, 1.0]))
    )
    st_2d = (
        Gaussian.from_precision(
            stx.banded((a([1.0, 1.0]), z, z), (0, -1, 1)),
            linear=a([[0.0], [0.0]]),
            limits=stx.Limits(max_dense_entries=4),
        )
        .online(observation_like=obs_rows)
        .condition(obs_rows, a([[y0], [y1]]), noise_precision=a([w0, 1.0]))
    )
    assert st_1d.status == stx.Status.UNRESOLVED
    assert st_2d.status == stx.Status.UNRESOLVED

    # A healthy second channel must not hide an underflowing first channel under dense precision.
    obs_corr = stx.dense(a([[h_c, 0.0]])) @ sel2
    st_corr = (
        Gaussian.from_precision(
            stx.banded((a([p_c, p_c]), z, z), (0, -1, 1)),
            linear=a([[0.0, 0.0], [0.0, 0.0]]),
            limits=stx.Limits(max_dense_entries=4),
        )
        .online(observation_like=obs_corr)
        .condition(obs_corr, a([[y_c, 1.0]]), noise_precision=stx.dense(a([[w_c]])))
    )
    assert st_corr.status == stx.Status.UNRESOLVED

    # Two-channel mixed banded with wide channel spread catches flushed rows in either order.
    y_small = 1e-15 if dtype == np.float32 else 1e-100
    obs_1row = stx.dense(a([[h00, h01]])) @ sel2
    for rhs_pair in ([[y0, y_small]], [[y_small, y0]]):
        st_pair = (
            Gaussian.from_precision(
                stx.banded((a([1.0, 1.0]), z, z), (0, -1, 1)),
                linear=a([[0.0, 0.0], [0.0, 0.0]]),
                limits=stx.Limits(max_dense_entries=4),
            )
            .online(observation_like=obs_1row)
            .condition(obs_1row, a(rhs_pair), noise_precision=a([w0]))
        )
        assert st_pair.status == stx.Status.UNRESOLVED

    st_2row_2ch = (
        Gaussian.from_precision(
            stx.banded((a([1.0, 1.0]), z, z), (0, -1, 1)),
            linear=a([[0.0, 0.0], [0.0, 0.0]]),
            limits=stx.Limits(max_dense_entries=4),
        )
        .online(observation_like=obs_rows)
        .condition(obs_rows, a([[1.0, y0], [1.0, y1]]), noise_precision=a([w0, 1.0]))
    )
    assert st_2row_2ch.status == stx.Status.UNRESOLVED

    # Healthy two-channel banded updates with large inter-channel spread must stay OK.
    h_tiny, y_tiny = (1e-20, 1e-24) if dtype == np.float32 else (1e-160, 1e-170)
    obs_healthy = stx.dense(a([[h_tiny, 1.0], [1.0, 0.0]])) @ sel2
    st_healthy = (
        Gaussian.from_precision(
            stx.banded((a([1.0, 1.0]), z, z), (0, -1, 1)),
            linear=a([[0.0, 0.0], [0.0, 0.0]]),
            limits=stx.Limits(max_dense_entries=4),
        )
        .online(observation_like=obs_healthy)
        .condition(obs_healthy, a([[y_tiny, 1.0], [1.0, 0.0]]), noise_precision=a([1.0, 1.0]))
    )
    assert st_healthy.status == stx.Status.OK
    assert_close(
        st_healthy.mean(),
        [[0.5, 0.25 * h_tiny], [0.5 * y_tiny - 0.25 * h_tiny, 0.5]],
        rtol=1e-5,
        atol=0,
    )

    # Healthy 1-row two-channel update with small design/channel entries stays OK for both metrics.
    h_k, y_k = (1.7e-21, 1.3e-21) if dtype == np.float32 else (1.7e-160, 1.3e-160)
    obs_k = stx.dense(a([[1.0, h_k]])) @ sel2
    p_k = Gaussian.from_precision(
        stx.banded((a([1.0, 1.0]), z, z), (0, -1, 1)),
        linear=a([[0.0, 0.0], [0.0, 0.0]]),
        limits=stx.Limits(max_dense_entries=4),
    ).online(observation_like=obs_k)
    for kw in ({"noise_precision": a([1.0])}, {"noise_precision": stx.dense(a([[1.0]]))}):
        st_k = p_k.condition(obs_k, a([[y_k, 1.0]]), **kw)
        assert st_k.status == stx.Status.OK
        assert_close(st_k.mean(), [[0.5 * y_k, 0.5], [0.0, 0.5 * h_k]], rtol=1e-4, atol=1e-7)

    # Borderline-normal flushed contribution (cw * 2^floor(log2(y)) < tiny while cw * y >= tiny).
    h_b0, h_b1, y_b0 = (1e14, h01, 2e12) if dtype == np.float32 else (1e100, 8e-161, 3.5e52)
    obs_b = stx.dense(a([[h_b0, h_b1]])) @ sel2
    st_border = (
        Gaussian.from_precision(
            stx.banded((a([1.0, 1.0]), z, z), (0, -1, 1)),
            linear=a([[0.0, 0.0], [0.0, 0.0]]),
            limits=stx.Limits(max_dense_entries=4),
        )
        .online(observation_like=obs_b)
        .condition(obs_b, a([[y_b0, y_small]]), noise_precision=a([w0]))
    )
    assert st_border.status == stx.Status.UNRESOLVED

    # Splitting a normal flushed contribution across multiple sub-tiny rows must still be caught.
    y_split0 = 1e12 if dtype == np.float32 else 1.8e52
    obs_split = stx.dense(a([[h_b0, h_b1], [h_b0, h_b1]])) @ sel2
    st_split = (
        Gaussian.from_precision(
            stx.banded((a([1.0, 1.0]), z, z), (0, -1, 1)),
            linear=a([[0.0, 0.0], [0.0, 0.0]]),
            limits=stx.Limits(max_dense_entries=4),
        )
        .online(observation_like=obs_split)
        .condition(
            obs_split, a([[y_split0, y_small], [y_split0, y_small]]), noise_precision=a([w0, w0])
        )
    )
    assert st_split.status == stx.Status.UNRESOLVED

    obs_corr_split = stx.dense(a([[h_c, 0.0], [h_c, 0.0]])) @ sel2
    st_corr_split = (
        Gaussian.from_precision(
            stx.banded((a([p_c, p_c]), z, z), (0, -1, 1)),
            linear=a([[0.0, 0.0], [0.0, 0.0]]),
            limits=stx.Limits(max_dense_entries=4),
        )
        .online(observation_like=obs_corr_split)
        .condition(
            obs_corr_split,
            a([[y_c, 1.0], [y_c, 1.0]]),
            noise_precision=stx.dense(a([[w_c, 0.0], [0.0, w_c]])),
        )
    )
    assert st_corr_split.status == stx.Status.UNRESOLVED


def test_scaled_mul3_complex_and_transforms(autodiff_backend, dtype):
    backend = autodiff_backend
    cdtype = np.complex64 if dtype == np.float32 else np.complex128
    rtol = 1e-5 if dtype == np.float32 else 1e-12
    ac = arrays(backend, cdtype)
    ar = arrays(backend, dtype)

    a_c = ac([1.2 - 0.7j, -0.4 + 1.5j])
    b_c = ac([-0.8 + 0.3j, 2.1 + 0.9j])
    c_c = ac([0.5 + 1.1j, -1.3 - 0.6j])
    da_c = ac([0.3 + 0.2j, -0.5 + 0.1j])
    db_c = ac([-0.1 + 0.4j, 0.7 - 0.2j])
    dc_c = ac([0.6 - 0.3j, 0.2 + 0.8j])
    g_c = ac([0.9 - 0.4j, -0.2 + 1.3j])

    assert_close(scaled_mul3(a_c, b_c, c_c), a_c * b_c * c_c, rtol=rtol, atol=0)

    if backend.name == "jax":
        # Complex JVP, VJP, real-loss grad, holomorphic grad, and mixed-axis vmap.
        y_sm, dy_sm = jax.jvp(scaled_mul3, (a_c, b_c, c_c), (da_c, db_c, dc_c))
        y_rf, dy_rf = jax.jvp(lambda x, y, z: x * y * z, (a_c, b_c, c_c), (da_c, db_c, dc_c))
        assert_close(y_sm, y_rf, rtol=rtol, atol=0)
        assert_close(dy_sm, dy_rf, rtol=rtol, atol=0)

        g_sm = jax.grad(lambda x, y, z: jnp.sum(jnp.real(scaled_mul3(x, y, z) * g_c)), (0, 1, 2))(
            a_c, b_c, c_c
        )
        g_rf = jax.grad(lambda x, y, z: jnp.sum(jnp.real((x * y * z) * g_c)), (0, 1, 2))(
            a_c, b_c, c_c
        )
        for gs, gr in zip(g_sm, g_rf, strict=True):
            assert_close(gs, gr, rtol=rtol, atol=0)

        h_sm = jax.grad(lambda x, y, z: jnp.sum(scaled_mul3(x, y, z)), (0, 1, 2), holomorphic=True)(
            a_c, b_c, c_c
        )
        h_rf = jax.grad(lambda x, y, z: jnp.sum(x * y * z), (0, 1, 2), holomorphic=True)(
            a_c, b_c, c_c
        )
        for gs, gr in zip(h_sm, h_rf, strict=True):
            assert_close(gs, gr, rtol=rtol, atol=0)

        vm_sm = jax.vmap(scaled_mul3, in_axes=(0, None, 0))(a_c, b_c[0], c_c)
        vm_rf = jax.vmap(lambda x, y, z: x * y * z, in_axes=(0, None, 0))(a_c, b_c[0], c_c)
        assert_close(vm_sm, vm_rf, rtol=rtol, atol=0)

        # Real 2nd-order Hessian parity (forward-over-reverse and reverse-over-reverse).
        v0 = ar([1.2, -0.8, 0.5])
        assert_close(
            jax.hessian(lambda v: scaled_mul3(v[0], v[1], v[2]))(v0),
            jax.hessian(lambda v: v[0] * v[1] * v[2])(v0),
            rtol=rtol,
            atol=0,
        )
        assert_close(
            jax.jacrev(jax.jacrev(lambda v: scaled_mul3(v[0], v[1], v[2])))(v0),
            jax.jacrev(jax.jacrev(lambda v: v[0] * v[1] * v[2]))(v0),
            rtol=rtol,
            atol=0,
        )
    else:
        import torch

        a_t = a_c.detach().clone().requires_grad_(True)
        b_t = b_c.detach().clone().requires_grad_(True)
        c_t = c_c.detach().clone().requires_grad_(True)
        gs_t = torch.autograd.grad((scaled_mul3(a_t, b_t, c_t) * g_c).real.sum(), (a_t, b_t, c_t))
        gr_t = torch.autograd.grad(((a_t * b_t * c_t) * g_c).real.sum(), (a_t, b_t, c_t))
        for gs, gr in zip(gs_t, gr_t, strict=True):
            assert_close(gs, gr, rtol=rtol, atol=0)

        y_js, dy_js = torch.func.jvp(scaled_mul3, (a_c, b_c, c_c), (da_c, db_c, dc_c))
        y_jr, dy_jr = torch.func.jvp(lambda x, y, z: x * y * z, (a_c, b_c, c_c), (da_c, db_c, dc_c))
        assert_close(y_js, y_jr, rtol=rtol, atol=0)
        assert_close(dy_js, dy_jr, rtol=rtol, atol=0)

        vm_s = torch.func.vmap(scaled_mul3, in_dims=(0, None, 0))(a_c, b_c[0], c_c)
        vm_r = torch.func.vmap(lambda x, y, z: x * y * z, in_dims=(0, None, 0))(a_c, b_c[0], c_c)
        assert_close(vm_s, vm_r, rtol=rtol, atol=0)

        # Real 2nd-order autograd (create_graph=True) parity.
        ra = ar([1.2, -0.4]).detach().clone().requires_grad_(True)
        rb = ar([-0.8, 2.1]).detach().clone().requires_grad_(True)
        rc = ar([0.5, -1.3]).detach().clone().requires_grad_(True)
        g1_s = torch.autograd.grad(scaled_mul3(ra, rb, rc).sum(), (ra, rb, rc), create_graph=True)
        g1_r = torch.autograd.grad((ra * rb * rc).sum(), (ra, rb, rc), create_graph=True)
        g2_s = torch.autograd.grad(sum(x.sum() for x in g1_s), (ra, rb, rc))
        g2_r = torch.autograd.grad(sum(x.sum() for x in g1_r), (ra, rb, rc))
        for gs, gr in zip(g2_s, g2_r, strict=True):
            assert_close(gs, gr, rtol=rtol, atol=0)

        # Python float scalars promote to the tensor's dtype before conversion.
        if dtype == np.float64:
            res_f64 = scaled_mul3(torch.tensor(1.0, dtype=torch.float64), 1e-200, 1e200)
            assert res_f64.dtype == torch.float64
            assert_close(res_f64, 1.0, rtol=1e-12, atol=0)
            res_c128 = scaled_mul3(torch.tensor(1.0, dtype=torch.float64), 1e-200j, 1e200)
            assert res_c128.dtype == torch.complex128
            assert_close(res_c128, 1.0j, rtol=1e-12, atol=0)

        # Batched reverse-mode gradients (vectorize=True / is_grads_batched=True) stay supported.
        p_b = ar([1.0, 2.0, 3.0])
        h_b = ar([0.5, -1.2, 0.8])
        w_b = ar([2.0, 0.5, 1.5])
        y_b = ar([1.0, -2.0, 0.5]).detach().clone().requires_grad_(True)
        prior_b = Gaussian.from_precision(stx.diag(p_b)).online(observation_like=stx.diag(h_b))

        def cond_mean_b(y_in):
            return prior_b.condition(stx.diag(h_b), y_in, noise_precision=w_b).mean()

        jac_vec = torch.autograd.functional.jacobian(cond_mean_b, y_b, vectorize=True)
        jac_seq = torch.autograd.functional.jacobian(cond_mean_b, y_b, vectorize=False)
        assert_close(jac_vec, jac_seq, rtol=rtol, atol=0)
        (jac_batched,) = torch.autograd.grad(
            cond_mean_b(y_b),
            y_b,
            grad_outputs=torch.eye(3, dtype=y_b.dtype),
            is_grads_batched=True,
        )
        assert_close(jac_batched, jac_seq, rtol=rtol, atol=0)

    # Complex componentwise scaling preserves tiny imaginary parts beside huge real parts.
    pe, hie, ye = (60, -95, 64) if dtype == np.float32 else (400, -700, 500)
    p_cm = ar([float(2.0**pe)])
    h_cm = ac([complex(2.0**pe, 2.0**hie)])
    y_cm = ac([float(2.0**ye)])
    exp_dim_dw = -(2.0 ** (hie + ye - pe))
    dw_cm = grad(
        backend,
        lambda w: (
            Gaussian.from_precision(stx.diag(p_cm), linear=ac([0.0]))
            .online(observation_like=stx.diag(h_cm))
            .condition(stx.diag(h_cm), y_cm, noise_precision=w)
            .mean()[0]
            .imag
        ),
        ar([0.0]),
    )
    assert np.all(np.isfinite(to_host_array(dw_cm)))
    assert_close(dw_cm, [exp_dim_dw], rtol=1e-5, atol=0)

    # Transposed constants folded inside jax.jit keep entries in place for real and complex.
    if backend.name == "jax":
        k_real_np = (2.0 ** np.arange(-2, 4).reshape(3, 2)).astype(dtype)
        h_real_np = np.array([1.5, -0.25, 0.75], dtype=dtype)
        k_real_j, h_real_j = jnp.asarray(k_real_np), jnp.asarray(h_real_np)
        got_real = jax.jit(lambda: scaled_mul3(k_real_j.T, h_real_j, k_real_j.T))()
        assert_close(got_real, k_real_np.T * h_real_np * k_real_np.T, rtol=rtol, atol=0)

        k_cplx_np = (
            2.0 ** np.arange(-2, 4).reshape(3, 2) + 1j * 2.0 ** np.arange(1, 7).reshape(3, 2)
        ).astype(cdtype)
        h_cplx_np = np.array([1.5 - 0.5j, -0.25 + 2.0j, 0.75 + 1.25j], dtype=cdtype)
        k_cplx_j, h_cplx_j = jnp.asarray(k_cplx_np), jnp.asarray(h_cplx_np)
        got_cplx = jax.jit(lambda: scaled_mul3(k_cplx_j.T, h_cplx_j, k_cplx_j.T))()
        assert_close(got_cplx, k_cplx_np.T * h_cplx_np * k_cplx_np.T, rtol=rtol, atol=0)

    # Complex 4-term forward and reverse sums avoid spurious intermediate 3t overflow.
    t_big = float(0.6875 * 2**127) if dtype == np.float32 else float(0.6875 * 2**1023)
    fwd_c = scaled_mul3(ac([1.0 + 1.0j]), ac([1.0 + 1.0j]), ac([complex(t_big, t_big)]))
    assert np.all(np.isfinite(to_host_array(fwd_c)))
    assert_close(fwd_c, [complex(-2.0 * t_big, 2.0 * t_big)], rtol=1e-5, atol=0)

    p_one_c = ar([1.0])
    h_one_c = ac([1.0 + 1.0j])
    y_big_c = ac([complex(t_big, -t_big)])
    dw_big_c = grad(
        backend,
        lambda w: (lambda m: m.real + m.imag)(
            Gaussian.from_precision(stx.diag(p_one_c), linear=ac([0.0]))
            .online(observation_like=stx.diag(h_one_c))
            .condition(stx.diag(h_one_c), y_big_c, noise_precision=w)
            .mean()[0]
        ),
        ar([0.0]),
    )
    assert np.all(np.isfinite(to_host_array(dw_big_c)))
    assert_close(dw_big_c, [-2.0 * t_big], rtol=1e-5, atol=0)

    # Complex pairing cancels orthogonal c terms before adding small components (forward & reverse).
    big_re = float(2.0**30) if dtype == np.float32 else float(2.0**60)
    fwd_pair = scaled_mul3(ac([1.0 + 1.0j]), ac([1.0 - 1.0j]), ac([complex(big_re, 1.0)]))
    assert_close(fwd_pair, [complex(2.0 * big_re, 2.0)], rtol=0, atol=0)

    y_pair = ac([complex(big_re, -1.0)])
    dw_pair = grad(
        backend,
        lambda w: (lambda m: m.real + m.imag)(
            Gaussian.from_precision(stx.diag(p_one_c), linear=ac([0.0]))
            .online(observation_like=stx.diag(h_one_c))
            .condition(stx.diag(h_one_c), y_pair, noise_precision=w)
            .mean()[0]
        ),
        ar([0.0]),
    )
    assert_close(dw_pair, [-2.0], rtol=1e-5, atol=0)

    # Magnitude-sorted 4-term sum also cancels large opposite-sign pairs when h carries big_re.
    h_big_re = ac([complex(big_re, 1.0)])
    y_unit_c = ac([1.0 - 1.0j])
    dw_pair_swapped = grad(
        backend,
        lambda w: (lambda m: m.real + m.imag)(
            Gaussian.from_precision(stx.diag(p_one_c), linear=ac([0.0]))
            .online(observation_like=stx.diag(h_big_re))
            .condition(stx.diag(h_big_re), y_unit_c, noise_precision=w)
            .mean()[0]
        ),
        ar([0.0]),
    )
    assert_close(dw_pair_swapped, [-2.0], rtol=1e-5, atol=0)

    # Near-fmax and min-normal diagonal means stay exact without shifting safe exponents.
    lin_near = float(1.25 * 2**127) if dtype == np.float32 else float(1.25 * 2**1023)
    st_near = Gaussian.from_precision(stx.diag(ar([0.75])), linear=ar([lin_near])).online(
        observation_like=stx.diag(ar([1.0]))
    )
    assert st_near.status == stx.Status.OK
    assert_close(st_near.mean(), [lin_near / 0.75], rtol=1e-5, atol=0)

    lin_tiny = float(np.finfo(dtype).tiny)
    st_tiny = Gaussian.from_precision(stx.diag(ar([1.0])), linear=ar([lin_tiny])).online(
        observation_like=stx.diag(ar([1.0]))
    )
    assert st_tiny.status == stx.Status.OK
    assert_close(st_tiny.mean(), [lin_tiny], rtol=0, atol=0)

    # cholesky_update wide-weight accuracy inside and below the unit-scale band.
    d_w, u_w, wt_w = (
        (float(2.0**-60), float(2.0**-80), float(2.0**40))
        if dtype == np.float32
        else (float(2.0**-500), float(2.0**-550), float(2.0**100))
    )
    r_w, code_w = cholesky_update(
        ar([[d_w, 1.0], [0.0, 0.0]]), ar([[u_w], [0.0]]), ar([wt_w]), bandwidth=1
    )
    assert int(code_w) == 0
    assert_close(r_w[0, 0] / d_w, np.sqrt(2.0), rtol=1e-5, atol=0)

    for d_c, u_c, wt_c in (
        (8.34e-16, 7.79e-20, -2.95e7),
        (1.61e-16, 6.15e-32, 4.74e29),
        (4.86e-19, 8.64e-20, 1.0),
        (0.21331122517585754, 2.228316810556026e-20, 3.177343918821493e37),
    ):
        r_c, code_c = cholesky_update(
            ar([[d_c, 1.0], [0.0, 0.0]]), ar([[u_c], [0.0]]), ar([wt_c]), bandwidth=1
        )
        assert int(code_c) == 0
        expected_r = np.sqrt(np.float64(d_c) ** 2 + np.float64(wt_c) * np.float64(u_c) ** 2)
        assert_close(r_c[0, 0], expected_r, rtol=1e-5, atol=0)

    # Complex cholesky_update near sqrt(tiny) and under extreme weights avoids Re/Im squaring loss.
    u_cw_re, w_cw = (
        (float(0.75 * 2.0**-63), float(2.0**125))
        if dtype == np.float32
        else (float(0.75 * 2.0**-511), float(2.0**1021))
    )
    r_cw, code_cw = cholesky_update(
        ac([[1.0, 1.0], [0.0, 0.0]]),
        ac([[complex(u_cw_re, u_cw_re)], [0.0]]),
        ar([w_cw]),
        bandwidth=1,
    )
    assert int(code_cw) == 0
    assert_close(r_cw[0, 0].real, 1.25, rtol=1e-5, atol=0)

    d_cxw = 0.12216860055923462
    u_cxw = -1.0158807858949036e-20 + 1.3231622275870145e-20j
    w_cxw = 3.250294422033307e37
    r_cxw, code_cxw = cholesky_update(
        ac([[d_cxw, 1.0], [0.0, 0.0]]), ac([[u_cxw], [0.0]]), ar([w_cxw]), bandwidth=1
    )
    assert int(code_cxw) == 0
    expected_cxw = np.sqrt(
        np.float64(d_cxw) ** 2
        + np.float64(w_cxw) * (np.float64(u_cxw.real) ** 2 + np.float64(u_cxw.imag) ** 2)
    )
    assert_close(r_cxw[0, 0].real / expected_cxw, 1.0, rtol=1e-5, atol=0)
    for d_cx, u_re in ((1.115e-19, 1.0265e-19), (4.0e-19, 1.05e-19)):
        u_cx = complex(u_re, u_re)
        r_cx, code_cx = cholesky_update(
            ac([[d_cx, 1.0], [0.0, 0.0]]), ac([[u_cx], [0.0]]), ar([1.0]), bandwidth=1
        )
        assert int(code_cx) == 0
        expected_cx = np.sqrt(np.float64(d_cx) ** 2 + 2.0 * np.float64(u_re) ** 2)
        assert_close(r_cx[0, 0].real / expected_cx, 1.0, rtol=1e-5, atol=0)
        if backend.name == "jax":
            with jax.disable_jit():
                r_eager, code_eager = cholesky_update(
                    ac([[d_cx, 1.0], [0.0, 0.0]]), ac([[u_cx], [0.0]]), ar([1.0]), bandwidth=1
                )
            assert int(code_eager) == 0
            assert_close(r_eager[0, 0].real / expected_cx, 1.0, rtol=1e-5, atol=0)

    # cholesky_update preserves exact dL/dd in VJP (at u == 0 and tiny u under tiny cotangents,
    # and at u == d/2, d/4 under resolvable cotangents where g * scale >= tiny), exact JVP at
    # resolvable tangents across all JAX/Torch versions, exact dL/du for large weights with
    # small u, and exact second derivatives d^2 L / du^2 at u == 0.
    d_id, g_id, g_res = (
        (float(2.0**-60), float(2.0**-100), float(2.0**-60))
        if dtype == np.float32
        else (float(2.0**-500), float(2.0**-600), float(2.0**-300))
    )
    u_tiny_val = float(2.0**-80) if dtype == np.float32 else float(2.0**-550)
    d_edge = float(2.0**-62) if dtype == np.float32 else float(2.0**-510)
    u_edge_q = float(2.0**-64) if dtype == np.float32 else float(2.0**-512)
    u_bigw, w_bigw = (
        (float(2.0**-60), float(2.0**118))
        if dtype == np.float32
        else (float(2.0**-500), float(2.0**998))
    )
    l_id = ar([[d_id, 1.0], [0.0, 0.0]])
    l_edge = ar([[d_edge, 1.0], [0.0, 0.0]])
    l_one = ar([[1.0, 1.0], [0.0, 0.0]])
    u_zero = ar([[0.0], [0.0]])
    u_tiny = ar([[u_tiny_val], [0.0]])
    u_half = ar([[0.5 * d_id], [0.0]])
    u_edge_half = ar([[0.5 * d_edge], [0.0]])
    u_edge_quarter = ar([[u_edge_q], [0.0]])
    u_bw = ar([[u_bigw], [0.0]])
    w_id = ar([1.0])
    w_bw = ar([w_bigw])
    g_mat = ar([[g_id, 0.0], [0.0, 0.0]])
    g_res_mat = ar([[g_res, 0.0], [0.0, 0.0]])
    if backend.name == "jax":
        _, vjp_id = jax.vjp(
            lambda lower: cholesky_update(lower, u_zero, w_id, bandwidth=1)[0], l_id
        )
        grad_d = vjp_id(g_mat)[0][0, 0]
        _, vjp_tiny = jax.vjp(
            lambda lower: cholesky_update(lower, u_tiny, w_id, bandwidth=1)[0], l_id
        )
        grad_d_tiny = vjp_tiny(g_mat)[0][0, 0]
        _, vjp_half = jax.vjp(
            lambda lower: cholesky_update(lower, u_half, w_id, bandwidth=1)[0], l_id
        )
        grad_d_half = vjp_half(g_res_mat)[0][0, 0]
        _, vjp_edge = jax.vjp(
            lambda lower: cholesky_update(lower, u_edge_half, w_id, bandwidth=1)[0], l_edge
        )
        grad_d_edge = vjp_edge(g_res_mat)[0][0, 0]
        _, vjp_edge_q = jax.vjp(
            lambda lower: cholesky_update(lower, u_edge_quarter, w_id, bandwidth=1)[0], l_edge
        )
        grad_d_edge_q = vjp_edge_q(g_res_mat)[0][0, 0]
        _, vjp_u_bw = jax.vjp(lambda u_in: cholesky_update(l_one, u_in, w_bw, bandwidth=1)[0], u_bw)
        grad_u_bw = vjp_u_bw(g_mat)[0][0, 0]
        _, jvp_half = jax.jvp(
            lambda lower: cholesky_update(lower, u_half, w_id, bandwidth=1)[0],
            (l_id,),
            (g_res_mat,),
        )
        tang_d_half = jvp_half[0, 0]
        _, jvp_edge_q = jax.jvp(
            lambda lower: cholesky_update(lower, u_edge_quarter, w_id, bandwidth=1)[0],
            (l_edge,),
            (g_res_mat,),
        )
        tang_d_edge_q = jvp_edge_q[0, 0]

        # Second derivatives at u == 0 (unit pivot, scaled pivot d=2 w=3, and public online stream).
        l_u1 = ar([[1.0, 1.0], [0.0, 0.0]])
        h_u1 = jax.hessian(
            lambda u: cholesky_update(l_u1, u[:, None], ar([1.0]), bandwidth=1)[0][0, 0]
        )(ar([0.0, 0.0]))
        assert_close(h_u1[0, 0], 1.0, rtol=1e-5, atol=0)

        l_d2 = ar([[2.0, 1.0], [0.0, 0.0]])
        h_d2 = jax.hessian(
            lambda u: cholesky_update(l_d2, u[:, None], ar([3.0]), bandwidth=1)[0][0, 0]
        )(ar([0.0, 0.0]))
        assert_close(h_d2[0, 0], 1.5, rtol=1e-5, atol=0)

        sel2 = stx.selection(backend.array([0, 1]), 2)
        b_prior = Gaussian.from_precision(
            stx.banded((ar([2.0, 2.0]), ar([0.5]), ar([0.5])), (0, -1, 1)),
            mean=ar([0.5, -0.3]),
        )
        h_pub = jax.hessian(
            lambda h: (
                b_prior.online(observation_like=stx.diag(h) @ sel2)
                .condition(stx.diag(h) @ sel2, ar([1.0, -2.0]), noise_precision=ar([1.0, 1.0]))
                .mean()[0]
            )
        )(ar([0.0, 1.0]))
        p_post = np.array([[2.0, 0.5], [0.5, 3.0]], dtype=np.float64)
        rhs_post = np.array([2.0 * 0.5 + 0.5 * (-0.3), 0.5 * 0.5 + 2.0 * (-0.3) - 2.0])
        m_post = np.linalg.solve(p_post, rhs_post)
        cov_post = np.linalg.inv(p_post)
        assert_close(h_pub[0, 0], -2.0 * m_post[0] * cov_post[0, 0], rtol=1e-5, atol=0)
    else:
        import torch

        l_req = l_id.detach().clone().requires_grad_(True)
        l_out, _ = cholesky_update(l_req, u_zero, w_id, bandwidth=1)
        grad_d = torch.autograd.grad(l_out, l_req, grad_outputs=g_mat)[0][0, 0]

        l_req_t = l_id.detach().clone().requires_grad_(True)
        l_out_t, _ = cholesky_update(l_req_t, u_tiny, w_id, bandwidth=1)
        grad_d_tiny = torch.autograd.grad(l_out_t, l_req_t, grad_outputs=g_mat)[0][0, 0]

        l_req_h = l_id.detach().clone().requires_grad_(True)
        l_out_h, _ = cholesky_update(l_req_h, u_half, w_id, bandwidth=1)
        grad_d_half = torch.autograd.grad(l_out_h, l_req_h, grad_outputs=g_res_mat)[0][0, 0]

        l_req_e = l_edge.detach().clone().requires_grad_(True)
        l_out_e, _ = cholesky_update(l_req_e, u_edge_half, w_id, bandwidth=1)
        grad_d_edge = torch.autograd.grad(l_out_e, l_req_e, grad_outputs=g_res_mat)[0][0, 0]

        l_req_eq = l_edge.detach().clone().requires_grad_(True)
        l_out_eq, _ = cholesky_update(l_req_eq, u_edge_quarter, w_id, bandwidth=1)
        grad_d_edge_q = torch.autograd.grad(l_out_eq, l_req_eq, grad_outputs=g_res_mat)[0][0, 0]

        u_req_bw = u_bw.detach().clone().requires_grad_(True)
        l_out_bw, _ = cholesky_update(l_one, u_req_bw, w_bw, bandwidth=1)
        grad_u_bw = torch.autograd.grad(l_out_bw, u_req_bw, grad_outputs=g_mat)[0][0, 0]

        _, jvp_half = torch.func.jvp(
            lambda lower: cholesky_update(lower, u_half, w_id, bandwidth=1)[0],
            (l_id,),
            (g_res_mat,),
        )
        tang_d_half = jvp_half[0, 0]
        _, jvp_edge_q = torch.func.jvp(
            lambda lower: cholesky_update(lower, u_edge_quarter, w_id, bandwidth=1)[0],
            (l_edge,),
            (g_res_mat,),
        )
        tang_d_edge_q = jvp_edge_q[0, 0]

        # Second derivative at u == 0 on PyTorch (d=2, w=3 -> 1.5).
        u_req = ar([0.0, 0.0]).detach().clone().requires_grad_(True)
        l_d2 = ar([[2.0, 1.0], [0.0, 0.0]])
        r_d2 = cholesky_update(l_d2, u_req[:, None], ar([3.0]), bandwidth=1)[0][0, 0]
        (g1_d2,) = torch.autograd.grad(r_d2, u_req, create_graph=True)
        (g2_d2,) = torch.autograd.grad(g1_d2[0], u_req)
        assert_close(g2_d2[0], 1.5, rtol=1e-5, atol=0)
    assert_close(grad_d, g_id, rtol=1e-5, atol=0)
    assert_close(grad_d_tiny, g_id, rtol=1e-5, atol=0)
    assert_close(grad_d_half, g_res / np.sqrt(1.25), rtol=1e-5, atol=0)
    assert_close(grad_d_edge, g_res / np.sqrt(1.25), rtol=1e-5, atol=0)
    assert_close(grad_d_edge_q, g_res / np.sqrt(1.0625), rtol=1e-5, atol=0)
    assert_close(grad_u_bw, (g_id * (w_bigw * u_bigw)) / np.sqrt(1.25), rtol=1e-5, atol=0)
    assert_close(tang_d_half, g_res / np.sqrt(1.25), rtol=1e-5, atol=0)
    assert_close(tang_d_edge_q, g_res / np.sqrt(1.0625), rtol=1e-5, atol=0)

    # Tiny d below sqrt(tiny) with u above sqrt(tiny) stays on scaled branch (no d^2 FTZ).
    r_sub_d, code_sub_d = cholesky_update(
        ar([[u_edge_q, 1.0], [0.0, 0.0]]), ar([[d_edge], [0.0]]), w_id, bandwidth=1
    )
    assert int(code_sub_d) == 0
    assert_close(r_sub_d[0, 0] / np.hypot(u_edge_q, d_edge), 1.0, rtol=1e-5, atol=0)

    # Small weights (|w| <= 1) keep root == 1 so dr/dw does not underflow.
    u_sw, w_sw, expected_dw = (
        (float(2.0**-30), float(2.0**-100), float(2.0**-61))
        if dtype == np.float32
        else (float(2.0**-150), float(2.0**-800), float(2.0**-301))
    )
    dw_small = grad(
        backend,
        lambda w: cholesky_update(l_one, ar([[u_sw], [0.0]]), w, bandwidth=1)[0][0, 0],
        ar([w_sw]),
    )
    assert_close(dw_small, [expected_dw], rtol=1e-5, atol=0)

    w_min = float(1.18e-38) if dtype == np.float32 else float(2.3e-308)
    dw_unit = grad(
        backend,
        lambda w: cholesky_update(l_one, ar([[1.0], [0.0]]), w, bandwidth=1)[0][0, 0],
        ar([w_min]),
    )
    assert_close(dw_unit, [0.5], rtol=1e-5, atol=0)

    # Complex hypot |xi_s|^2 avoids Re/Im squaring underflow when d = 2^63 (c64) / 2^511 (c128).
    if backend.name == "jax":
        d_hyp = float(2.0**63) if dtype == np.float32 else float(2.0**511)
        l_hyp = ac([[d_hyp]])
        u_hyp = ac([[0.75 + 0.75j]])
        w_hyp = ar([1.0])
        g_hyp = jax.jit(jax.grad(lambda wi: jnp.real(cholesky_update(l_hyp, u_hyp, wi)[0][0, 0])))(
            w_hyp
        )
        assert_close(g_hyp, [0.5625 / d_hyp], rtol=1e-5, atol=0)
        base_hyp = stx.triangular(l_hyp)
        g_pub_hyp = jax.jit(
            jax.grad(
                lambda wi: jnp.real(
                    stx.factor_updates.update_cholesky(base_hyp, u_hyp, weights=wi)
                    .factorization.factors[0]
                    .matrix[0, 0]
                )
            )
        )(w_hyp)
        assert_close(g_pub_hyp, [0.5625 / d_hyp], rtol=1e-5, atol=0)


def test_scaled_mul3_numpy_complex_safe_sum(dtype):
    cdtype = np.complex64 if dtype == np.float32 else np.complex128
    t_big = float(0.6875 * 2**127) if dtype == np.float32 else float(0.6875 * 2**1023)
    big_re = float(2.0**30) if dtype == np.float32 else float(2.0**60)
    near_max = 0.24 * float(np.finfo(dtype).max)
    lin_near = float(1.25 * 2**127) if dtype == np.float32 else float(1.25 * 2**1023)
    lin_tiny = float(np.finfo(dtype).tiny)
    d_w, u_w, wt_w = (
        (float(2.0**-60), float(2.0**-80), float(2.0**40))
        if dtype == np.float32
        else (float(2.0**-500), float(2.0**-550), float(2.0**100))
    )
    with stx.use_backend("numpy"):
        out = scaled_mul3(
            np.array([1.0 + 1.0j], dtype=cdtype),
            np.array([1.0 + 1.0j], dtype=cdtype),
            np.array([complex(t_big, t_big)], dtype=cdtype),
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            paired = scaled_mul3(
                np.array([1.0 + 1.0j], dtype=cdtype),
                np.array([1.0 - 1.0j], dtype=cdtype),
                np.array([complex(big_re, 1.0)], dtype=cdtype),
            )
            paired_swapped = scaled_mul3(
                np.array([complex(big_re, 1.0)], dtype=cdtype),
                np.array([1.0 + 1.0j], dtype=cdtype),
                np.array([1.0 - 1.0j], dtype=cdtype),
            )
            near = scaled_mul3(
                np.array([1.0 + 1.0j], dtype=cdtype),
                np.array([1.0 + 0.0j], dtype=cdtype),
                np.array([complex(near_max, near_max)], dtype=cdtype),
            )
        st_near = Gaussian.from_precision(
            stx.diag(np.array([0.75], dtype=dtype)), linear=np.array([lin_near], dtype=dtype)
        ).online(observation_like=stx.diag(np.array([1.0], dtype=dtype)))
        st_tiny = Gaussian.from_precision(
            stx.diag(np.array([1.0], dtype=dtype)), linear=np.array([lin_tiny], dtype=dtype)
        ).online(observation_like=stx.diag(np.array([1.0], dtype=dtype)))
        r_w, code_w = cholesky_update(
            np.array([[d_w, 1.0], [0.0, 0.0]], dtype=dtype),
            np.array([[u_w], [0.0]], dtype=dtype),
            np.array([wt_w], dtype=dtype),
            bandwidth=1,
        )
        wide_cases = (
            (8.34e-16, 7.79e-20, -2.95e7),
            (1.61e-16, 6.15e-32, 4.74e29),
            (4.86e-19, 8.64e-20, 1.0),
            (0.21331122517585754, 2.228316810556026e-20, 3.177343918821493e37),
        )
        wide_results = [
            cholesky_update(
                np.array([[d_c, 1.0], [0.0, 0.0]], dtype=dtype),
                np.array([[u_c], [0.0]], dtype=dtype),
                np.array([wt_c], dtype=dtype),
                bandwidth=1,
            )
            for d_c, u_c, wt_c in wide_cases
        ]
        u_cw_re, w_cw = (
            (float(0.75 * 2.0**-63), float(2.0**125))
            if dtype == np.float32
            else (float(0.75 * 2.0**-511), float(2.0**1021))
        )
        r_cw, code_cw = cholesky_update(
            np.array([[1.0, 1.0], [0.0, 0.0]], dtype=cdtype),
            np.array([[complex(u_cw_re, u_cw_re)], [0.0]], dtype=cdtype),
            np.array([w_cw], dtype=dtype),
            bandwidth=1,
        )
        d_cxw = 0.12216860055923462
        u_cxw = -1.0158807858949036e-20 + 1.3231622275870145e-20j
        w_cxw = 3.250294422033307e37
        r_cxw, code_cxw = cholesky_update(
            np.array([[d_cxw, 1.0], [0.0, 0.0]], dtype=cdtype),
            np.array([[u_cxw], [0.0]], dtype=cdtype),
            np.array([w_cxw], dtype=dtype),
            bandwidth=1,
        )
        cx_results = [
            cholesky_update(
                np.array([[d_cx, 1.0], [0.0, 0.0]], dtype=cdtype),
                np.array([[complex(u_re, u_re)], [0.0]], dtype=cdtype),
                np.array([1.0], dtype=dtype),
                bandwidth=1,
            )
            for d_cx, u_re in ((1.115e-19, 1.0265e-19), (4.0e-19, 1.05e-19))
        ]
    assert isinstance(out, np.ndarray)
    assert np.all(np.isfinite(out))
    assert_close(out, [complex(-2.0 * t_big, 2.0 * t_big)], rtol=1e-5, atol=0)
    assert isinstance(paired, np.ndarray)
    assert not [w for w in caught if "overflow" in str(w.message).lower()]
    assert_close(paired, [complex(2.0 * big_re, 2.0)], rtol=0, atol=0)
    assert_close(paired_swapped, [complex(2.0 * big_re, 2.0)], rtol=0, atol=0)
    assert np.all(np.isfinite(near))
    assert st_near.status == stx.Status.OK
    assert_close(st_near.mean(), [lin_near / 0.75], rtol=1e-5, atol=0)
    assert st_tiny.status == stx.Status.OK
    assert_close(st_tiny.mean(), [lin_tiny], rtol=0, atol=0)
    assert int(code_w) == 0
    assert_close(r_w[0, 0] / d_w, np.sqrt(2.0), rtol=1e-5, atol=0)
    for (r_c, code_c), (d_c, u_c, wt_c) in zip(wide_results, wide_cases, strict=True):
        assert int(code_c) == 0
        expected_r = np.sqrt(np.float64(d_c) ** 2 + np.float64(wt_c) * np.float64(u_c) ** 2)
        assert_close(r_c[0, 0], expected_r, rtol=1e-5, atol=0)
    assert int(code_cw) == 0
    assert_close(r_cw[0, 0].real, 1.25, rtol=1e-5, atol=0)
    assert int(code_cxw) == 0
    expected_cxw = np.sqrt(
        np.float64(d_cxw) ** 2
        + np.float64(w_cxw) * (np.float64(u_cxw.real) ** 2 + np.float64(u_cxw.imag) ** 2)
    )
    assert_close(r_cxw[0, 0].real / expected_cxw, 1.0, rtol=1e-5, atol=0)
    for (r_cx, code_cx), (d_cx, u_re) in zip(
        cx_results, ((1.115e-19, 1.0265e-19), (4.0e-19, 1.05e-19)), strict=True
    ):
        assert int(code_cx) == 0
        expected_cx = np.sqrt(np.float64(d_cx) ** 2 + 2.0 * np.float64(u_re) ** 2)
        assert_close(r_cx[0, 0].real / expected_cx, 1.0, rtol=1e-5, atol=0)


def _contrasts(dtype, complex_data):
    """The rows [1, i] and [1, -i], or [1, 1] and [1, -1] for real data."""
    unit = 1j if complex_data else 1.0
    return np.array([[1, unit], [1, -unit]], dtype=np.result_type(dtype, unit))


@pytest.mark.parametrize("complex_data", [False, True])
def test_block_resolution_depends_on_grouping(backend, dtype, complex_data):
    rows = _contrasts(dtype, complex_data)
    a = arrays(backend, rows.dtype)
    initial = Gaussian.from_covariance(stx.dense(a(np.eye(2)))).online()
    data = a(np.ones(2))
    tol = np.finfo(dtype).eps ** 0.5

    def update(state, h, noise):
        return state.condition(stx.dense(a(h)), data[: len(h)], noise=noise)

    # The first row alone leaves both coordinates uncertain. The second resolves them.
    noise = 1e-4 if dtype == np.float32 else 1e-9
    first = update(initial, rows[:1], noise)
    assert first.status == stx.Status.UNRESOLVED
    assert update(first, rows[1:], noise).status == stx.Status.UNRESOLVED
    block = update(initial, rows, noise)
    assert block.status == stx.Status.OK
    assert_close(block.variance(), np.full(2, noise / (noise + 2)), rtol=tol, atol=0)

    # Repeating one row accumulates within a block, but not from one update to the next.
    # The precision 1 / noise is on either side of the limit for one row and for two.
    last = 2e-4 if dtype == np.float32 else 1e-8
    for noise in (1.0, 1e-2, 1e-3, last):
        single = update(update(initial, rows[:1], noise), rows[:1], noise)
        double = update(initial, rows[[0, 0]], noise)
        assert single.status == stx.Status.OK
        assert double.status == (stx.Status.UNRESOLVED if noise == last else stx.Status.OK)
        for state in (single,) if noise == last else (single, double):
            exact = (noise + 2) / (noise + 4)
            assert_close(state.variance(), np.full(2, exact), rtol=tol, atol=0)
            sharp = np.sum(np.abs(rows[0] @ to_host_array(state._factor)) ** 2)
            assert_close(sharp, 2 * noise / (noise + 4), rtol=tol, atol=0)


@pytest.fixture
def full_matmul_precision():
    """Round JAX products as float32. NVIDIA GPUs may use TF32, with 10-bit fractions."""
    with jax.default_matmul_precision("highest"):
        yield


def _long_stream(rows, steps):
    """Repeat one row with observations t, then return the state and its exact law."""
    row = rows[0]
    dtype = np.finfo(row.dtype).dtype
    initial = Gaussian.from_covariance(stx.dense(jnp.eye(2, dtype=row.dtype))).online()

    def final(weight, t):
        def step(state, _):
            y = t * jnp.ones(1, dtype=row.dtype)
            return state.condition(stx.dense(row[None]), y, noise_precision=weight), None

        return jax.lax.scan(step, initial, None, length=steps)[0]

    def exact(noise):
        total = steps * float(dtype.type(1 / noise))
        # Σ = I - total hᴴ h / (1 + 2 total), with variance 1 / (1 + 2 total) along hᴴ.
        return total, 1 / (1 + 2 * total)

    return final, exact


# The bounds below are multiples of the machine epsilon of the stored dtype.
@pytest.mark.usefixtures("full_matmul_precision")
@pytest.mark.parametrize("complex_data", [False, True])
def test_long_repeated_stream(dtype, complex_data):
    rows = _contrasts(dtype, complex_data)
    final, exact = _long_stream(rows, 10_000)
    solve = jax.jit(final)
    single = dtype == np.float32
    one = dtype(1)

    def image(weight, t):
        return jnp.real(rows[0] @ final(weight, t).mean())

    def density(weight, x):
        return final(weight, dtype(0)).log_prob(x)

    image_grad = jax.jit(jax.grad(image, argnums=1))
    density_grad = jax.jit(jax.grad(density))
    # Bounds: the coordinate moments, then the relative error along the observed row,
    # whose variance is known to about eps / least once the covariance is formed.
    moments = 1e-3 if single else 1e-12
    sharp = {1.0: 1e-2, 1e-2: 0.25} if single else {1.0: 1e-11, 1e-6: 1e-5}
    for noise in (1.0, 1e-2, 1e-3) if single else (1.0, 1e-6):
        weight = dtype(1 / noise)
        total, least = exact(noise)
        state = solve(weight, one)
        assert state.status == stx.Status.OK
        assert_close(state.mean(), total * least * rows[0].conj(), rtol=moments, atol=0)
        assert_close(state.variance(), np.full(2, 1 - total * least), rtol=moments, atol=0)
        assert_close(image_grad(weight, one), 2 * total * least, rtol=moments, atol=0)
        predicted = state.predict(stx.dense(rows[:1]), noise=noise).variance()
        rounding = 16 * np.finfo(dtype).eps
        assert_close(predicted, [2 * least + noise], rtol=rounding, atol=rounding)

        root = np.asarray(state._factor)
        smallest = np.linalg.eigvalsh(root @ root.conj().T)[0]
        assert smallest > -4 * np.finfo(dtype).eps
        x = (0.3 * rows[1].conj() + 0.5 * least**0.5 * rows[0].conj()).astype(rows.dtype)
        # Zero observations keep the mean at zero, so only the covariance matters here.
        answer = solve(weight, dtype(0)).log_prob.results(x)
        slope = density_grad(weight, x)
        if noise not in sharp:
            # The coordinate moments above survive after the covariance is singular.
            # Its Cholesky factor can also break down, which reads as VIOLATED.
            assert answer.status != stx.Status.OK
            assert np.isnan(answer.value) and np.isnan(slope)
            continue
        kept = np.sum(np.abs(rows[0] @ root) ** 2) / 2
        assert_close([kept, smallest], [least, least], rtol=sharp[noise], atol=0)
        assert answer.status == stx.Status.OK
        square = np.abs(rows[0].astype(complex) @ x.astype(complex)) ** 2
        scale = 1 if complex_data else 0.5
        quadratic = np.sum(np.abs(x.astype(complex)) ** 2) + total * square
        value = -scale * (quadratic + np.log(least) + 2 * np.log(np.pi / scale))
        assert_close(answer.value, value, rtol=0, atol=sharp[noise])
        # d/dw of the log density, with total = steps w.
        expected = -scale * 10_000 * (square - 2 * least)
        assert_close(slope, expected, rtol=2 * sharp[noise], atol=0)


@pytest.mark.parametrize("complex_data", [False, True])
def test_long_stream_readouts(backend, dtype, complex_data):
    rows = _contrasts(dtype, complex_data)
    a = arrays(backend, rows.dtype)
    noise = 1e-2 if dtype == np.float32 else 1e-6
    with stx.use_backend("jax"):
        final, exact = _long_stream(rows, 10_000)
        long = jax.jit(final)(dtype(1 / noise), dtype(1))
        root, mean = np.asarray(long._factor), np.asarray(long._rhs)
    least = 1 / (1 + 2 * exact(noise)[0] * 10_004 / 10_000)
    initial = Gaussian.from_covariance(stx.dense(a(np.eye(2)))).online()
    state = replace(initial, _factor=a(root), _rhs=a(mean))
    # Each backend continues the stream and reads it without losing the row.
    for _ in range(4):
        state = state.condition(stx.dense(a(rows[:1])), a(np.ones(1)), noise=noise)
    assert state.status == stx.Status.OK
    tol = 1e-3 if dtype == np.float32 else 1e-12
    assert_close(state.variance(), np.full(2, (1 + least) / 2), rtol=tol, atol=0)
    assert state.log_prob.results(state.mean()).status == stx.Status.OK
    sharp = np.sum(np.abs(rows[0] @ to_host_array(state._factor)) ** 2) / 2
    assert_close(sharp, least, rtol=0.25 if dtype == np.float32 else 1e-7, atol=0)


@pytest.mark.parametrize("complex_data", [False, True])
def test_log_prob_refuses_lost_direction(backend, dtype, complex_data):
    # S = I - (1 - s) u uᴴ has variance s² along u and order one elsewhere.
    n = 8
    u = np.cos(np.arange(1.0, n + 1))
    if complex_data:
        u = u + 1j * np.sin(3 * np.arange(1.0, n + 1))
    u = u / np.linalg.norm(u)
    a = arrays(backend, np.result_type(dtype, 1j) if complex_data else dtype)
    units = 2.0 ** np.arange(-n, n, 2)
    initial = Gaussian.from_covariance(stx.dense(a(np.eye(n)))).online()
    eps = np.finfo(dtype).eps

    def state(ratio, scale):
        root = np.eye(n) - (1 - (ratio * eps) ** 0.5) * np.outer(u, u.conj())
        return replace(initial, _factor=a(scale[:, None] * root))

    for scale in (np.ones(n), units):
        kept, lost = state(64, scale), state(1, scale)
        zero = a(np.zeros(n))
        assert kept.log_prob.results(zero).status == stx.Status.OK
        answer = lost.log_prob.results(zero)
        assert answer.status != stx.Status.OK
        assert np.isnan(to_host_array(answer.value))
        # The state itself, its moments and noisy predictions stay available.
        assert lost.status == stx.Status.OK
        variance = scale**2 * (1 - (1 - eps) * np.abs(u) ** 2)
        assert_close(lost.variance(), variance, rtol=16 * eps, atol=0)
        row = stx.dense(a((u.conj() / scale)[None]))
        assert_close(lost.predict(row, noise=1.0).variance(), [1 + eps], rtol=64 * eps, atol=0)
        if backend.name != "numpy":
            slope = grad(
                backend, lambda t, s=lost, z=zero: s.log_prob(t * z), arrays(backend, dtype)(1)
            )
            assert np.isnan(to_host_array(slope))


def _lose_direction(initial, a, u, ratio):
    """The state with root I - (1 - s) u uᴴ, whose variance along u is s² = ratio."""
    u = u / np.linalg.norm(u)
    root = np.eye(len(u)) - (1 - ratio**0.5) * np.outer(u, u.conj())
    return replace(initial, _factor=a(root))


def test_log_prob_probes_several_directions(backend, dtype):
    # Weighed by the coordinate spreads, this row is orthogonal to the first start.
    row = np.array([1, 1, -0.088293806])
    a = arrays(backend, dtype)
    initial = Gaussian.from_covariance(stx.dense(a(np.eye(3)))).online()
    eps = np.finfo(dtype).eps
    zero = a(np.zeros(3))
    assert _lose_direction(initial, a, row, 64 * eps).log_prob.results(zero).status == 0
    lost = _lose_direction(initial, a, row, 0.3 * eps).log_prob.results(zero)
    assert lost.status != stx.Status.OK
    assert np.isnan(to_host_array(lost.value))


@pytest.mark.usefixtures("full_matmul_precision")
def test_long_stream_probes_several_directions(dtype):
    # The same row, observed 10,000 times. In float32 the ratio falls to about 0.3 eps.
    # In float64 one update cannot carry enough precision to come near that.
    row = jnp.array([[1, 1, -0.088293806]], dtype=dtype)
    initial = Gaussian.from_covariance(stx.dense(jnp.eye(3, dtype=dtype))).online()
    single = dtype == np.float32
    precision = dtype(4000 if single else 1e7)

    def step(state, _):
        y = jnp.zeros(1, dtype=dtype)
        return state.condition(stx.dense(row), y, noise_precision=precision), None

    state = jax.jit(lambda s: jax.lax.scan(step, s, None, length=10_000)[0])(initial)
    assert state.status == stx.Status.OK
    answer = state.log_prob.results(jnp.zeros(3, dtype=dtype))
    assert (answer.status == stx.Status.OK) == (not single)


def test_log_prob_status_composes_with_recover(backend, dtype):
    a = arrays(backend, dtype)
    initial = Gaussian.from_covariance(stx.dense(a(np.eye(2)))).online()
    eps = np.finfo(dtype).eps
    x = a([0.5, 0.25])
    fallback = initial.as_gaussian().log_prob.results(x)
    lost = _lose_direction(initial, a, np.array([1.0, 0.75]), eps)
    for state, status in ((initial, stx.Status.OK), (lost, None)):
        answer = state.log_prob.results(x)
        assert answer.status.dtype == fallback.status.dtype
        assert to_host_array(answer.status).dtype == np.int32
        assert (answer.status == stx.Status.OK) == (status is not None)
        assert_close(stx.recover(answer, fallback).value, fallback.value, rtol=4 * eps, atol=0)
    # A failure recorded in the state is reported as it is.
    violated = replace(initial, status=initial.status + int(stx.Status.VIOLATED))
    assert violated.log_prob.results(x).status == stx.Status.VIOLATED
    batch = initial.log_prob.results(a(np.ones((2, 3))))
    assert batch.status.dtype == fallback.status.dtype
    assert batch.status.shape == (3,)


def test_log_prob_shares_one_factorization(dtype):
    eye = jnp.eye(3, dtype=dtype)
    state = Gaussian.from_covariance(stx.dense(eye)).online()
    trace = str(jax.make_jaxpr(lambda s: s.log_prob(eye[0]))(state))
    assert trace.count(" cholesky") == 1


@pytest.mark.parametrize("kind", ["diagonal", "banded", "dense"])
@pytest.mark.parametrize("noise_form", ["scalar", "vector", "diag_op"])
def test_extreme_noise_does_not_flush_reciprocal_to_zero(backend, dtype, kind, noise_form):
    """Extreme noise (> 8.5e37 f32 / > 4.5e307 f64) must not flush 1/noise to zero/subnormal."""
    a = arrays(backend, dtype)
    r_val, h_val = (1e38, 1e20) if dtype == np.float32 else (1e308, 1e155)
    rtol = 1e-5 if dtype == np.float32 else 1e-12
    if kind == "diagonal":
        prior = Gaussian.from_covariance(stx.diag(a([1.0, 2.0])))
        obs_like = stx.identity(2, dtype=dtype)
        H = stx.diag(a([h_val, h_val]))
    elif kind == "banded":
        prior = Gaussian.from_precision(stx.banded((a([1.0, 0.5]),), (0,), stx.positive_definite))
        obs_like = stx.identity(2, dtype=dtype)
        H = stx.diag(a([h_val, h_val]))
    else:
        prior = Gaussian.from_covariance(stx.dense(a(np.diag([1.0, 2.0]))))
        obs_like = None
        H = stx.dense(a(np.diag([h_val, h_val])))

    state = prior.online(observation_like=obs_like)
    y = a([h_val, 2.0 * h_val])
    if noise_form == "scalar":
        noise = a(r_val)
    elif noise_form == "vector":
        noise = a([r_val, r_val])
    else:
        noise = stx.diag(a([r_val, r_val]))

    updated = state.condition(H, y, noise=noise)
    assert updated.status == stx.Status.OK
    assert_close(updated.mean.results().value, [100.0 / 101.0, 200.0 / 100.5], rtol=rtol, atol=0)
    assert_close(updated.variance.results().value, [1.0 / 101.0, 1.0 / 100.5], rtol=rtol, atol=0)


def test_extreme_noise_unit_design_and_ad(autodiff_backend, dtype):
    """H = I, y = [10, 20] at extreme noise yields normal posterior means and finite AD."""
    a = arrays(autodiff_backend, dtype)
    r_val, h_val, scale_val = (1e38, 1e20, 1e20) if dtype == np.float32 else (1e308, 1e155, 1e155)
    rtol = 1e-4 if dtype == np.float32 else 1e-11
    prior = Gaussian.from_covariance(stx.diag(a([1.0, 2.0])))
    state = prior.online(observation_like=stx.identity(2, dtype=dtype))
    updated = state.condition(stx.identity(2, dtype=dtype), a([10.0, 20.0]), noise=a(r_val))
    assert updated.status == stx.Status.OK
    assert_close(updated.mean.results().value, [10.0 / r_val, 40.0 / r_val], rtol=rtol, atol=0)

    def scaled_loss(r):
        p = Gaussian.from_covariance(stx.diag(a([1.0, 2.0])))
        s = p.online(observation_like=stx.identity(2, dtype=dtype))
        u = s.condition(stx.diag(a([h_val, h_val])), a([h_val, 2.0 * h_val]), noise=r)
        return a(scale_val) * (u.mean()[0] + u.mean()[1])

    # d/dr [ (h^2/r)/(1 + h^2/r) + (2 h^2/r)/(0.5 + h^2/r) ] evaluated at h^2 / r = 100
    expected_grad = -(scale_val / r_val) * (100.0 / (101.0**2) + 100.0 / (100.5**2))
    if autodiff_backend.name == "jax":
        grad = jax.grad(scaled_loss)(jnp.asarray(r_val, dtype=dtype))
        np.testing.assert_allclose(float(grad), expected_grad, rtol=rtol)
    else:
        torch = pytest.importorskip("torch")
        tdtype = torch.float32 if dtype == np.float32 else torch.float64
        with stx.use_backend("torch"):
            r = torch.tensor(r_val, dtype=tdtype, requires_grad=True)
            scaled_loss(r).backward()
            np.testing.assert_allclose(float(r.grad), expected_grad, rtol=rtol)


def test_online_pytreedef_invariant_across_whitener_kinds(dtype):
    """Typed DiagonalWhitener / RootWhitener dispatch must keep OnlineGaussian PyTreeDef fixed."""
    for kind in ("diagonal", "banded", "dense"):
        if kind == "diagonal":
            prior = Gaussian.from_covariance(stx.diag(jnp.array([1.0, 2.0], dtype=dtype)))
            state = prior.online(observation_like=stx.identity(2, dtype=dtype))
            H = stx.selection(jnp.array([0]), 2)
            y = jnp.array([1.0], dtype=dtype)
            corr_noise = stx.dense(jnp.array([[2.0]], dtype=dtype))
        elif kind == "banded":
            prior = Gaussian.from_precision(
                stx.banded(
                    (jnp.array([2.0, 2.0], dtype=dtype), jnp.array([0.2], dtype=dtype)),
                    (0, -1),
                )
            )
            state = prior.online(observation_like=stx.identity(2, dtype=dtype))
            H = stx.identity(2, dtype=dtype)
            y = jnp.array([1.0, 2.0], dtype=dtype)
            corr_noise = stx.dense(jnp.array([[2.0, 0.5], [0.5, 2.0]], dtype=dtype))
        else:
            prior = Gaussian.from_covariance(stx.dense(jnp.eye(2, dtype=dtype)))
            state = prior.online()
            H = stx.dense(jnp.eye(2, dtype=dtype))
            y = jnp.array([1.0, 2.0], dtype=dtype)
            corr_noise = stx.dense(jnp.array([[2.0, 0.5], [0.5, 2.0]], dtype=dtype))
        base_def = jax.tree_util.tree_structure(state)
        u_diag = state.condition(H, y, noise=1.0)
        u_prec = state.condition(H, y, noise_precision=0.5)
        u_corr = state.condition(H, y, noise=corr_noise)
        assert jax.tree_util.tree_structure(u_diag) == base_def
        assert jax.tree_util.tree_structure(u_prec) == base_def
        assert jax.tree_util.tree_structure(u_corr) == base_def


def test_dense_extreme_noise_never_shifts_design_or_y_to_zero(backend, dtype):
    """Dense extreme-noise assimilation must not shift small H or y into underflow/zero."""
    a = arrays(backend, dtype)
    if dtype == np.float32:
        cases = (
            (1e30, 1e-25, 5e37, 5e37, 1e5),
            (1e30, 1e4, 1e-29, 5e37, 2.0 / 3.0 * 1e-33),
            (2e30, 1e4, 1e-29, 1e38, 2.0 / 3.0 * 1e-33),
        )
        rtol = 1e-5
    else:
        cases = (
            (1e200, 1e-170, 3e307, 3e307, 1e30),
            (1e200, 1e-170, 1e308, 1e308, 1e30),
        )
        rtol = 1e-12
    for prior_var, h_val, y_val, noise_val, expected_mean in cases:
        state = Gaussian.from_covariance(stx.dense(a([[prior_var]]))).online()
        updated = state.condition(stx.dense(a([[h_val]])), a([y_val]), noise=a(noise_val))
        assert updated.status == stx.Status.OK
        assert_close(updated.mean.results().value, [expected_mean], rtol=rtol, atol=0)


def test_dense_extreme_noise_mixed_magnitude_coordinates(backend, dtype):
    """Elementwise shift avoids flushing small H entries alongside large H at extreme noise."""
    a = arrays(backend, dtype)
    r_val = 5e37 if dtype == np.float32 else 3e307
    rtol = 1e-5 if dtype == np.float32 else 1e-12
    for small_h in (0.01, 1e-10):
        state = Gaussian.from_covariance(stx.dense(a([[1.0, 0.0], [0.0, 1.0]]))).online()
        updated = state.condition(stx.dense(a([[2.0, small_h]])), a([r_val]), noise=a(r_val))
        assert updated.status == stx.Status.OK
        assert_close(updated.mean.results().value, [2.0, small_h], rtol=rtol, atol=0)


def test_dense_extreme_noise_vjp_and_jvp_stay_finite(autodiff_backend, dtype):
    """At y = R = 1e38/1e308, VJP (H=1) and JVP (H=0.01) with seed=8 stay finite and exact."""
    a = arrays(autodiff_backend, dtype)
    r_val = 1e38 if dtype == np.float32 else 1e308
    rtol = 1e-5 if dtype == np.float32 else 1e-12

    def mean_of_h(h):
        state = Gaussian.from_covariance(stx.dense(a([[1.0]]))).online()
        updated = state.condition(stx.dense(h), a([r_val]), noise=a(r_val))
        return updated.mean()[0]

    for h_val in (1.0, 0.01):
        if autodiff_backend.name == "jax":
            h0 = jnp.asarray([[h_val]], dtype=dtype)
            seed = jnp.asarray(8.0, dtype=dtype)
            _, vjp_fn = jax.vjp(mean_of_h, h0)
            (g_vjp,) = vjp_fn(seed)
            _, tang = jax.jvp(mean_of_h, (h0,), (jnp.asarray([[8.0]], dtype=dtype),))
            np.testing.assert_allclose(float(g_vjp[0, 0]), 8.0, rtol=rtol)
            np.testing.assert_allclose(float(tang), 8.0, rtol=rtol)
        else:
            torch = pytest.importorskip("torch")
            tdtype = torch.float32 if dtype == np.float32 else torch.float64
            with stx.use_backend("torch"):
                h0 = torch.tensor([[h_val]], dtype=tdtype, requires_grad=True)
                out = mean_of_h(h0)
                out.backward(torch.tensor(8.0, dtype=tdtype))
                np.testing.assert_allclose(float(h0.grad[0, 0]), 8.0, rtol=rtol)
                _, tang = torch.func.jvp(
                    mean_of_h,
                    (torch.tensor([[h_val]], dtype=tdtype),),
                    (torch.tensor([[8.0]], dtype=tdtype),),
                )
                np.testing.assert_allclose(float(tang), 8.0, rtol=rtol)


# Dense and stored entries of one update with n = 5 states and 3 channels, fixed at 7ba091e9.
# Rows m, mixed columns c, n and the channels all differ, so no two budgeted shapes coincide.
UPDATE_BUDGETS = {
    "dense": (25, 107),
    "dense_single_row": (25, 83),
    "dense_selection": (35, 131),
    "dense_wide_mix": (36, 123),
    "dense_two_row_mix": (34, 115),
    "dense_correlated": (49, 229),
    "diagonal": (0, 46),
    "diagonal_correlated": (1, 30),
    "banded_stream": (0, 56),
    "banded_mixed": (81, 176),
    "banded_mixed_tall": (18, 111),
    "banded_correlated": (49, 258),
    "banded_correlated_mixed": (81, 208),
}


def budget_case(array, dtype, case):
    """A state with loose limits and the observation, data and noise of one update layout."""
    n, channels = 5, 3

    def a(x):
        return array(np.asarray(x, dtype=dtype))

    def select(count):
        return stx.selection(array(np.arange(count) % 2), n)

    def mix(rows, count):
        return stx.dense(a(np.ones((rows, count)) / count)) @ select(count)

    observation = {
        "dense": lambda: stx.dense(a(np.ones((4, n)) / n)),
        "dense_single_row": lambda: stx.dense(a(np.ones((1, n)) / n)),
        "dense_selection": lambda: select(7),
        "dense_wide_mix": lambda: mix(4, 9),
        "dense_two_row_mix": lambda: mix(2, 17),
        "dense_correlated": lambda: stx.dense(a(np.ones((7, n)) / n)),
        "diagonal": lambda: select(7),
        "diagonal_correlated": lambda: select(1),
        "banded_stream": lambda: select(7),
        "banded_mixed": lambda: mix(4, 9),
        "banded_mixed_tall": lambda: mix(9, 2),
        "banded_correlated": lambda: select(7),
        "banded_correlated_mixed": lambda: mix(4, 9),
    }[case]()
    kind = case.partition("_")[0]
    precision = {
        "dense": lambda: stx.dense(a(2 * np.eye(n))),
        "diagonal": lambda: stx.diag(a(2 * np.ones(n))),
        "banded": lambda: band_prior(a, n).operator,
    }[kind]()
    prior = Gaussian.from_precision(
        precision, linear=a(np.zeros((n, channels))), limits=stx.Limits(max_dense_entries=81)
    )
    m = observation.shape[0]
    state = prior.online(observation_like=None if kind == "dense" else select(1))
    noise = stx.dense(a(np.eye(m) + 0.1)) if "correlated" in case else 1.0
    return state, observation, a(np.ones((m, channels))), noise


@pytest.mark.parametrize("case", UPDATE_BUDGETS)
def test_update_budget_boundary(backend, dtype, case):
    """An update runs at its exact budget and is refused one entry below either limit."""
    entries, stored = UPDATE_BUDGETS[case]
    state, observation, y, noise = budget_case(backend.array, dtype, case)

    def update(max_dense_entries, max_stored_entries):
        limits = stx.Limits(
            max_dense_entries=max_dense_entries, max_stored_entries=max_stored_entries
        )
        return replace(state, limits=limits).condition(observation, y, noise=noise)

    need = f"need {entries} dense entries and {stored} stored entries"
    with pytest.raises(stx.PlanningError, match=need):
        update(entries, stored - 1)
    if entries:
        with pytest.raises(stx.PlanningError, match=need):
            update(entries - 1, stored)
    updated = update(entries, stored)
    assert updated.status == stx.Status.OK
    h = to_host_array(stx.to_dense(observation, limits=stx.Limits(max_dense_entries=81)))
    r = np.eye(len(h)) + 0.1 if "correlated" in case else np.eye(len(h))
    prior = 2 * np.eye(5)
    if case.startswith("banded"):
        prior -= 0.2 * (np.eye(5, k=1) + np.eye(5, k=-1))
    precision = prior + h.T @ np.linalg.solve(r, h)
    linear = h.T @ np.linalg.solve(r, np.ones((len(h), 3)))
    check(updated.mean(), np.linalg.solve(precision, linear))
    check(updated.variance(), np.diag(np.linalg.inv(precision)))


@pytest.mark.parametrize(
    "kind, entries, stored", [("dense", 25, 41), ("diagonal", 0, 21), ("banded", 0, 26)]
)
def test_state_budget_boundary(backend, dtype, kind, entries, stored):
    a = arrays(backend, dtype)
    precision = {
        "dense": lambda: stx.dense(a(2 * np.eye(5))),
        "diagonal": lambda: stx.diag(a(2 * np.ones(5))),
        "banded": lambda: band_prior(a, 5).operator,
    }[kind]()
    local = None if kind == "dense" else stx.selection(backend.array([0]), 5)

    def start(dense_cap, stored_cap):
        limits = stx.Limits(max_dense_entries=dense_cap, max_stored_entries=stored_cap)
        prior = Gaussian.from_precision(precision, linear=a(np.zeros((5, 3))), limits=limits)
        return prior.online(observation_like=local)

    need = f"need {entries} dense entries and {stored} stored entries"
    with pytest.raises(stx.PlanningError, match=need):
        start(entries, stored - 1)
    if entries:
        with pytest.raises(stx.PlanningError, match=need):
            start(entries - 1, stored)
    assert start(entries, stored).status == stx.Status.OK


def executed_shapes(jaxpr):
    """Shapes of every array that a traced program computes, including nested programs."""
    shapes = set()
    for equation in jaxpr.eqns:
        shapes.update(tuple(out.aval.shape) for out in equation.outvars)
        for value in equation.params.values():
            for item in value if isinstance(value, (tuple, list)) else (value,):
                program = getattr(item, "jaxpr", item)
                if hasattr(program, "eqns"):
                    shapes |= executed_shapes(program)
    return shapes


def unbudgeted_matrices(executed, planned, pairs=frozenset()):
    """Executed matrices that no budgeted array covers, up to transposition.

    Broadcast vectors have a unit axis. `pairs` names the stacked vectors and
    index pairs that a layout is known to compute without a charge.
    """
    matrices = {shape for shape in executed if len(shape) > 1 and min(shape) > 1}
    return matrices - planned - {shape[::-1] for shape in planned} - pairs


@pytest.mark.parametrize("case", UPDATE_BUDGETS)
def test_update_budget_matches_executed_buffers(dtype, case):
    """The arrays in the traced program are the ones that the budget charges."""
    state, observation, y, noise = budget_case(jnp.asarray, dtype, case)
    kind = case.partition("_")[0]
    storage = plan_update(kind, state._factor, state._rhs, observation, y, noise).storage
    assert (storage.dense_entries, storage.stored_entries) == UPDATE_BUDGETS[case]

    def update(state, observation, y, noise):
        return state.condition(observation, y, noise=noise)

    executed = executed_shapes(jax.make_jaxpr(update)(state, observation, y, noise).jaxpr)
    planned = {buffer.shape for slot in storage.slots for buffer in slot.arrays.values()}
    assert planned <= executed
    m, n = observation.shape
    # The Potter underflow check stacks two n-vectors. The noise diagonal is read
    # through one index pair per row.
    pairs = {(2, n), (n, 2)} if kind == "dense" else set()
    if "correlated" in case:
        pairs.add((m, 2))
    assert unbudgeted_matrices(executed, planned, pairs) == set()

    # Omitting the largest matrix from the budget is a mismatch that the comparison reports.
    largest = max(planned, key=np.prod)
    assert unbudgeted_matrices(executed, planned - {largest, largest[::-1]}, pairs)


def test_update_refuses_to_run_off_budget(dtype, monkeypatch):
    """An update whose arrays differ from its budget fails instead of exceeding it."""
    storage = Storage((Slot({"gram": Buffer((2, 2), formed=True), "row": Buffer((3,))}, copies=2),))
    assert (storage.dense_entries, storage.stored_entries) == (4, 8)
    gram = np.eye(2, dtype=dtype)
    assert storage.hold("gram", gram) is gram
    with pytest.raises(RuntimeError, match="'row'.*budgeted"):
        storage.hold("row", gram)

    budgeted = BandedGramUpdate.storage.fget

    def undercharged(plan):
        slots = budgeted(plan).slots
        return Storage(
            tuple(
                Slot({"gram": Buffer((1, 1), formed=True)}) if "gram" in slot.arrays else slot
                for slot in slots
            )
        )

    state, observation, y, noise = budget_case(np.asarray, dtype, "banded_mixed")
    monkeypatch.setattr(BandedGramUpdate, "storage", property(undercharged))
    with pytest.raises(RuntimeError, match="'gram'.*budgeted"):
        state.condition(observation, y, noise=noise)


def shrink_budget(monkeypatch, plan, name):
    """Charge a plan's class for one entry less along the last axis of the named array."""
    budgeted = type(plan).storage.fget

    def undercharged(plan):
        slots = []
        for slot in budgeted(plan).slots:
            arrays = dict(slot.arrays)
            if name in arrays:
                *leading, last = arrays[name].shape
                arrays[name] = replace(arrays[name], shape=(*leading, last - 1))
            slots.append(replace(slot, arrays=arrays))
        return Storage(tuple(slots))

    monkeypatch.setattr(type(plan), "storage", property(undercharged))


@pytest.mark.parametrize("case", UPDATE_BUDGETS)
def test_every_budgeted_slot_is_held(dtype, case):
    """Shrinking any declared array makes the update fail on that array."""
    state, observation, y, noise = budget_case(np.asarray, dtype, case)
    kind = case.partition("_")[0]
    plan = plan_update(kind, state._factor, state._rhs, observation, y, noise)
    names = [name for slot in plan.storage.slots for name in slot.arrays]
    assert len(names) == len(set(names))
    for name in names:
        with pytest.MonkeyPatch.context() as patch:
            shrink_budget(patch, plan, name)
            with pytest.raises(RuntimeError, match=f"'{name}'.*budgeted"):
                state.condition(observation, y, noise=noise)
    assert state.condition(observation, y, noise=noise).status == stx.Status.OK


@pytest.mark.parametrize(
    "name, case",
    [
        ("mix", "dense_two_row_mix"),
        ("projection", "dense_two_row_mix"),
        ("projection", "dense_single_row"),
    ],
)
def test_dense_update_holds_mix_and_projection(backend, dtype, monkeypatch, name, case):
    """An undercharged mix or projection is caught on every backend, in and out of a scan."""
    state, observation, y, noise = budget_case(backend.array, dtype, case)
    plan = plan_update("dense", state._factor, state._rhs, observation, y, noise)
    stored = plan.storage.stored_entries
    shrink_budget(monkeypatch, plan, name)
    assert plan.storage.stored_entries < stored
    with pytest.raises(RuntimeError, match=f"'{name}'.*budgeted"):
        state.condition(observation, y, noise=noise)


@pytest.mark.parametrize("name", ["factor", "rhs", "status"])
def test_initial_state_budget_is_held(dtype, monkeypatch, name):
    require = Storage.require

    def drift(storage, *args):
        require(storage, *args)
        for slot in storage.slots:
            if name in slot.arrays:
                slot.arrays[name] = Buffer((1, 1, 1))

    monkeypatch.setattr(Storage, "require", drift)
    prior = Gaussian.from_covariance(stx.dense(np.eye(3, dtype=dtype)))
    with pytest.raises(RuntimeError, match=f"'{name}'.*budgeted"):
        prior.online()


def test_repeated_eager_updates_reuse_the_compiled_scan(dtype):
    """Checking projections inside the scan must not give it a new body on each update."""
    state, observation, y, noise = budget_case(jnp.asarray, dtype, "dense")
    compiled = []

    def record(event, duration, **_):
        if "backend_compile" in event:
            compiled.append(event)

    def update():
        jax.block_until_ready(state.condition(observation, y, noise=noise)._rhs)

    jax.monitoring.register_event_duration_secs_listener(record)
    try:
        # Control: a changed body does compile, so the listener sees this backend.
        jax.block_until_ready(jax.jit(lambda x: x + 1)(y))
        assert compiled
        update()
        compiled.clear()
        update()
        assert not compiled
    finally:
        jax.monitoring.unregister_event_duration_listener(record)


def test_block_verdict_reads_the_stored_root(dtype):
    """The resolution check follows the rounded root, not an algebraic variance update."""
    eps = np.finfo(dtype).eps
    limit = eps**-0.5
    h, y, mean = np.ones((1, 2), dtype=dtype), np.ones(1, dtype=dtype), np.zeros(2, dtype=dtype)
    initial = Gaussian.from_covariance(stx.dense(np.eye(2, dtype=dtype))).online()
    whitener, gate = prepare_whitener(1, y, 1.0, None, initial._entries, initial.status)
    verdicts, recurrence = [], []
    # Observing the sum resolves the large shared component s of the two coordinates. The
    # variance left in the second is (s² + d² + s² d²) / (1 + 4 s² + d²), the limit here.
    shared = dtype(0.4 * eps**-0.375)
    square = float(shared) ** 2
    contrast = np.sqrt((limit * (1 + 4 * square) - square) / (1 + square - limit))
    for step in range(-32, 32):
        d = dtype(contrast) * dtype(1 + step * eps)
        root = np.array([[shared, 0], [shared, d]], dtype=dtype)
        plan = plan_update("dense", root, mean, stx.dense(h), y, 1.0)
        factor, _, status = plan.run(root, mean, y, whitener, initial._entries, gate)
        factor = to_host_array(factor)
        verdicts.append(int(status) == stx.Status.OK)
        assert verdicts[-1] == np.all(np.sum(factor * factor, axis=1) <= limit)
        covariance = root @ root.T
        cross = covariance @ h[0]
        variance = np.diag(covariance) - cross**2 / (1 + h[0] @ cross)
        recurrence.append(bool(np.all(variance <= limit)))
    # The sweep crosses the limit. The recurrence cancels s² and drifts from the root.
    assert 0 < sum(verdicts) < len(verdicts)
    assert verdicts != recurrence


def test_resolution_limit_keeps_its_rounding(backend, dtype):
    """The metric is |√w h|², whose last digits differ from those of (h w) h.

    Matrix products and PyTorch's square root round differently between processors, so each
    verdict is compared with the metric of the root that the update stored. The updates run
    eagerly because a compiler may contract the products of the metric.
    """
    a = arrays(backend, dtype)
    initial = Gaussian.from_covariance(stx.dense(a(np.eye(2)))).online()
    y, limit = a([1]), np.finfo(dtype).eps ** -0.5
    reordering_matters = False
    for h in (0.9, 0.7, 1.1, 1.3):
        observation = stx.dense(a([[h, h]]))
        # The variance is (1 + 1 / (1 + 2 w h²)) / 2, which puts the limit at this weight.
        boundary = dtype((2 * float(limit) - 0.5) / h**2)
        verdicts = []
        for step in range(-8, 9):
            weight = boundary * dtype(1 + step * np.finfo(dtype).eps)
            noise = a(weight)
            whitener, gate = prepare_whitener(1, y, None, noise, initial._entries, initial.status)
            plan = plan_update("dense", initial._factor, initial._rhs, observation, y, noise)
            root, _, _ = plan.run(
                initial._factor, initial._rhs, y, whitener, initial._entries, gate
            )
            variance = np.sum(to_host_array(root) ** 2, axis=1)
            (w_root,) = to_host_array(kernels.sqrt(a([weight])))
            resolved = np.all((w_root * dtype(h)) ** 2 * variance <= limit)
            reordered = np.all((dtype(h) * weight) * dtype(h) * variance <= limit)
            reordering_matters |= resolved != reordered
            verdicts.append(resolved)

            updated = initial.condition(observation, y, noise_precision=noise)
            assert updated.status == (stx.Status.OK if resolved else stx.Status.UNRESOLVED)
            if not resolved:
                assert np.isnan(to_host_array(updated._rhs)).all()
                recovered = stx.recover(updated, initial)
                assert recovered.status == stx.Status.OK
                assert np.array_equal(to_host_array(recovered._factor), np.eye(2))
                assert np.array_equal(to_host_array(recovered._rhs), np.zeros(2))
        assert verdicts[0]
        assert not verdicts[-1]
    # Control: weighing the design by w itself changes some of these verdicts.
    assert reordering_matters

    if dtype == np.float64:
        reported = initial.condition(
            stx.dense(a([[0.9, 0.9]])), y, noise_precision=a(165700898.14814815)
        )
        assert reported.status == stx.Status.UNRESOLVED


@pytest.mark.parametrize(
    "h,w,spread,expected",
    [
        (1e24, 1e-36, 1e-6, stx.Status.OK),
        (1e-24, 1e36, 1e16, stx.Status.UNRESOLVED),
    ],
)
def test_compiled_metric_survives_a_constant_weight(dtype, h, w, spread, expected):
    """|h|² overflows or vanishes in float32, though √w h and the metric are ordinary numbers."""
    weight, ok = jnp.asarray([w], dtype), jnp.zeros((), jnp.int32)
    root, design = jnp.asarray([[spread]], dtype), jnp.asarray([[h]], dtype)
    assert block_resolution(root, design, weight, ok) == expected

    @jax.jit
    def verdict(root, design, status):
        return block_resolution(root, design, weight, status)

    assert verdict(root, design, ok) == expected


@pytest.mark.parametrize("bad", [np.inf, -np.inf, np.nan, "large"])
@pytest.mark.parametrize("observed", [True, False])
def test_resolved_root_is_finite(backend, dtype, bad, observed):
    """The row norms refute a nonfinite entry even where nothing was observed."""
    a = arrays(backend, dtype)
    root = np.eye(3, dtype=dtype)
    design = a([[1, 0, 0]])
    ok = backend.array(np.zeros((), dtype=np.int32))
    assert block_resolution(a(root), design, a([1]), ok) == stx.Status.OK
    root[0 if observed else 2, 1] = np.finfo(dtype).max if bad == "large" else bad
    assert block_resolution(a(root), design, a([1]), ok) == stx.Status.UNRESOLVED


@pytest.mark.parametrize(
    "gains, resolved",
    [((0.4, 0.4), True), ((0.6, 0.6), False), ((1.1, 0), False), ((0, np.inf), False)],
)
def test_gain_limit_covers_entries_and_their_sum(autodiff_backend, dtype, gains, resolved):
    """One entry or only the total can exceed the gain limit. Recovery ignores either row."""
    a = arrays(autodiff_backend, dtype)
    info = np.finfo(dtype)
    limit = float(info.eps) ** -0.75
    initial = Gaussian.from_covariance(stx.dense(a(np.eye(2)))).online()
    first, second = (min(np.sqrt(g * limit), float(info.max) / 2) for g in gains)
    # The second row resolves the contrast that the first one leaves uncertain.
    rows = a([[first, second], [first, -second]])

    def update(h):
        return initial.condition(stx.dense(h), a([1, 1]), noise=1.0)

    assert update(rows).status == (stx.Status.OK if resolved else stx.Status.UNRESOLVED)
    if not resolved:
        slope = grad(autodiff_backend, lambda h: stx.recover(update(h), initial).mean().sum(), rows)
        check(slope, np.zeros((2, 2)))


@pytest.mark.parametrize("overflow", ["mean", "root"])
def test_block_recovers_from_an_overflowing_carry(autodiff_backend, dtype, overflow):
    """A row that overflows its result must not poison derivatives through the next row."""
    a = arrays(autodiff_backend, dtype)
    big = 0.9 * float(np.finfo(dtype).max)
    initial = Gaussian.from_covariance(stx.dense(a(np.eye(2)))).online()
    if overflow == "mean":
        # The second mean moves by almost the whole innovation, past the largest number.
        state = replace(initial, _factor=a([[100, 0], [100, 1]]), _rhs=a([0, big]))
        rows, y = a([[1, 0], [1, 1]]), a([big, 1])
    else:
        # Contracting the second row of the root along (-0.38, 0.92) lengthens its first entry.
        big = 0.98 * float(np.finfo(dtype).max)
        state = replace(initial, _factor=a([[-0.38, 0.92], [big, big]]))
        rows, y = a([[1.1, 0], [1, 1]]), a([1, 1])

    def update(h, r):
        return state.condition(stx.dense(h), y, noise=r)

    noise = a(1.0)
    failed = update(rows, noise)
    assert failed.status == stx.Status.UNRESOLVED
    recovered = stx.recover(failed, state)
    assert np.array_equal(to_host_array(recovered._factor), to_host_array(state._factor))
    assert np.array_equal(to_host_array(recovered._rhs), to_host_array(state._rhs))

    def loss(h, r):
        result = stx.recover(update(h, r), state)
        return (result._rhs / big).sum() + (result._factor / big).sum()

    check(grad(autodiff_backend, lambda h: loss(h, noise), rows), np.zeros((2, 2)))
    check(grad(autodiff_backend, lambda r: loss(rows, r), noise), 0)


def test_python_noise_matches_array_noise(backend, dtype):
    """A Python number skips the exponent split only where the split is the identity."""
    a = arrays(backend, dtype)
    prior = Gaussian.from_covariance(stx.dense(a([[2, 0.5], [0.5, 1]])))
    initial = prior.online()
    h, y = stx.dense(a([[1, 2], [0, 1]])), a([1, 3])
    info = np.finfo(dtype)
    threshold = 2.0 ** (info.maxexp // 2 - 4)
    cases = [0.3, 1, threshold, 2 * threshold, float(info.max) / 4, 0.0, -1.0, np.inf, np.nan]
    for noise in cases:
        literal = initial.condition(h, y, noise=noise)
        array = initial.condition(h, y, noise=a(noise))
        assert literal.status == array.status
        assert (literal.status == stx.Status.OK) == (0 < noise < np.inf)
        tol = 8 * info.eps
        assert_close(literal.mean(errors="nan"), array.mean(errors="nan"), rtol=tol, atol=0)
        assert_close(literal._factor, array._factor, rtol=tol, atol=tol)
        if backend.name == "jax":
            expected = jax.tree_util.tree_structure(initial)
            assert jax.tree_util.tree_structure(literal) == expected
            assert jax.tree_util.tree_structure(array) == expected


@pytest.mark.parametrize("exponent", [-30, 0, 20])
def test_scaled_update_derivatives(autodiff_backend, dtype, exponent):
    """Derivatives of θ y / (1 + θ) do not depend on the unit of the state."""
    a = arrays(autodiff_backend, dtype)
    scale = 2.0 ** (exponent if dtype == np.float32 else 8 * exponent)
    prior = Gaussian.from_covariance(stx.dense(a(np.diag([scale, 4 * scale]) * scale)))
    initial = prior.online()

    def mean(theta):
        weight = theta * a(1 / scale) * a(1 / scale)
        state = initial.condition(stx.dense(a([[1, 0]])), a([scale]), noise_precision=weight)
        return state.mean()[0] / scale

    theta = a(1.0)
    check(mean(theta), 0.5)
    check(grad(autodiff_backend, mean, theta), 0.25)
    if autodiff_backend.name == "jax":
        check(jax.jvp(mean, (theta,), (theta,))[1], 0.25)
        check(jax.jit(jax.hessian(mean))(theta), -0.25)


def matrix_operations(jaxpr, shape):
    """Primitives whose result has the given shape, including nested programs."""
    names = []
    for equation in jaxpr.eqns:
        names += [equation.primitive.name for out in equation.outvars if out.aval.shape == shape]
        for value in equation.params.values():
            for item in value if isinstance(value, (tuple, list)) else (value,):
                program = getattr(item, "jaxpr", item)
                if hasattr(program, "eqns"):
                    names += matrix_operations(program, shape)
    return names


def test_single_row_update_scans_the_root_once(dtype):
    """The block verdict covers finiteness, so one row needs no scan or identity of its own."""
    n = 5
    state = Gaussian.from_covariance(stx.dense(jnp.eye(n, dtype=dtype))).online()

    def operations(rows):
        def update(state, h, y):
            return state.condition(stx.dense(h), y, noise=1.0)

        h, y = jnp.ones((rows, n), dtype=dtype), jnp.ones(rows, dtype=dtype)
        return matrix_operations(jax.make_jaxpr(update)(state, h, y).jaxpr, (n, n))

    single = operations(1)
    assert "is_finite" not in single
    # An identity compares a row index with a column index.
    assert not {"eq", "iota", "eye"} & set(single)
    # Control: rows of a block hand on arrays that are scanned in between.
    assert "is_finite" in operations(2)
    assert "eq" in matrix_operations(jax.make_jaxpr(lambda: jnp.eye(n))().jaxpr, (n, n))


@pytest.mark.parametrize("entry", [1.0, 0.0])
def test_repeated_eager_row_updates_do_not_compile(dtype, entry):
    """One eager row takes its underflow branch without compiling a new conditional."""
    state = Gaussian.from_covariance(stx.dense(jnp.eye(3, dtype=dtype))).online()
    # A zero projection entry needs the underflow check, and the other row skips it.
    observation, y = stx.dense(jnp.array([[1, 1, entry]], dtype=dtype)), jnp.ones(1, dtype=dtype)
    compiled = []

    def record(event, duration, **_):
        if "backend_compile" in event:
            compiled.append(event)

    def update():
        updated = state.condition(observation, y, noise=1.0)
        assert updated.status == stx.Status.OK

    jax.monitoring.register_event_duration_secs_listener(record)
    try:
        # Control: a conditional with fresh closures does compile again.
        for _ in range(2):
            compiled.clear()
            jax.lax.cond(y[0] > 0, lambda: y + 1, lambda: y)
        assert compiled
        update()
        compiled.clear()
        update()
        assert not compiled
    finally:
        jax.monitoring.unregister_event_duration_listener(record)


def matrix_maxima(jaxpr, shape, branch=False):
    """Count the maxima over operands of a shape: those that always run, and those in branches."""
    always = taken = 0
    for equation in jaxpr.eqns:
        name = equation.primitive.name
        if name == "reduce_max" and equation.invars[0].aval.shape == shape:
            always, taken = always + (not branch), taken + branch
        for value in equation.params.values():
            for item in value if isinstance(value, (tuple, list)) else (value,):
                program = getattr(item, "jaxpr", item)
                if hasattr(program, "eqns"):
                    inner = matrix_maxima(program, shape, branch or name == "cond")
                    always, taken = always + inner[0], taken + inner[1]
    return always, taken


@pytest.mark.parametrize("m", [1, 2])
def test_ordinary_rows_never_reduce_the_root(dtype, m, monkeypatch):
    """Every row of a scan pays for what runs outside the underflow conditional."""
    n = 5
    state = Gaussian.from_covariance(stx.dense(jnp.eye(n, dtype=dtype) + 0.1)).online()
    # JAX keeps the trace of a scan body that it has seen, so build a fresh one each time.
    monkeypatch.setattr(_online_update, "_potter_step", _online_update._potter_step.__wrapped__)

    def maxima():
        def update(state, h, y):
            return state.condition(stx.dense(h), y, noise=1.0)

        h, y = jnp.ones((m, n), dtype=dtype), jnp.ones(m, dtype=dtype)
        return matrix_maxima(jax.make_jaxpr(update)(state, h, y).jaxpr, (n, n))

    always, in_branches = maxima()
    assert always == 0
    # The full check still reduces the root where a product could have been lost.
    assert in_branches > 0
    # Control: a flag that reads every entry of the root is counted.
    risk = _online_rows._potter_underflow_risk

    def scanning_risk(update, step):
        return risk(update, step) | jnp.any(jnp.max(jnp.abs(update.root), axis=1) < 0)

    monkeypatch.setattr(_online_rows, "_potter_underflow_risk", scanning_risk)
    assert maxima() == (1, in_branches)


ROOT_LAYOUTS = {
    "dense": [[1.0, 0.5], [0.5, 1.0]],
    "sparse": [[1.0, 0.0], [0.0, 1.0]],
    # The same covariance as the sparse root, but every pivot is zero.
    "zero pivots": [[0.0, 1.0], [1.0, 0.0]],
}


def faulty_row(fault, dtype):
    """Row scales of the root, a row, an observation and a weight that must be refused."""
    single, info = dtype == np.float32, np.finfo(dtype)
    large = 1e35 if single else 1e300
    if fault == "flushed column":
        # Both entries of u are normal numbers, but the second entry of S u vanishes.
        scales = (1e-15, 1e-25) if single else (1e-100, 1e-230)
        return scales, [1.0, 1.0], *((1e30, 1e30) if single else (1e200, 1e200))
    return (1.0, 1.0), *{
        "subnormal row": ([0.0, info.tiny / 4], large, 1.0),
        "subnormal weight": ([1.0, 1.0], large, info.tiny / 4),
        "overflow": ([info.max / 4, info.max / 4], 1.0, 1.0),
        "nonfinite": ([1.0, 1.0], np.inf, 1.0),
    }[fault]


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("layout", ROOT_LAYOUTS)
@pytest.mark.parametrize(
    "fault", ["flushed column", "subnormal row", "subnormal weight", "overflow", "nonfinite"]
)
def test_gated_checks_refuse_each_fault(dtype, fault, layout, compiled, monkeypatch):
    def statuses(*cases):
        def status(root, row, y, weight):
            carry = root, jnp.zeros(2, dtype), jnp.zeros((), jnp.int32)
            return _online_rows.potter_row(carry, (row, y, weight), lambda name, value: value)[2]

        run = jax.jit(status) if compiled else status
        return [int(run(*(jnp.asarray(np.asarray(x, dtype)) for x in case))) for case in cases]

    scales, *data = faulty_row(fault, dtype)
    shape = np.array(ROOT_LAYOUTS[layout])
    bad = (np.array(scales)[:, None] * shape, *data)
    healthy = [(shape, row, 1.0, 1.0) for row in ([1.0, 1.0], [0.0, 1.0])]
    assert statuses(bad, *healthy) == [stx.Status.UNRESOLVED, stx.Status.OK, stx.Status.OK]
    # Control: without the risk flag, only the faults that it does not gate are refused.
    monkeypatch.setattr(
        _online_rows, "_potter_underflow_risk", lambda *_: jnp.zeros((), dtype=bool)
    )
    gated = fault not in ("overflow", "nonfinite")
    assert statuses(bad) == [stx.Status.OK if gated else stx.Status.UNRESOLVED]


@pytest.mark.parametrize("compiled", [False, True])
def test_pivots_never_hide_a_lost_product(dtype, compiled, monkeypatch):
    """Small or zero pivots beside large entries give the verdict of the full check."""
    info, count = np.finfo(dtype), 2048 if compiled else 100
    rng = np.random.default_rng(320)
    xp = jnp if compiled else np

    def draw(exponent, *shape):
        power = np.clip(exponent + rng.uniform(-30, 30, (count, *shape)), info.minexp, 0)
        return (np.exp2(power) * rng.choice([-1, 1], power.shape)).astype(dtype)

    size = rng.uniform(0.6 * info.minexp, 0, (count, 1, 1))
    # Small pivots beside large entries, and rows of the root with very different sizes.
    root = draw(size + rng.uniform(0.4 * info.minexp, 0, (count, 4, 1)), 4, 4)
    root = np.where(rng.random(root.shape) < 0.3, dtype(0), root)
    root[:, range(4), range(4)] *= rng.choice([0, info.eps, 1], (count, 4)).astype(dtype)
    row = np.where(rng.random((count, 4)) < 0.3, dtype(0), draw(0, 4))
    with np.errstate(all="ignore"):
        u = np.abs(np.einsum("bi,bij->bj", row, root)).max(axis=1)
        power = -2 * np.log2(np.where(u > 0, u, 1)) + rng.uniform(-20, 5, count)
    weight = np.exp2(np.clip(power, info.minexp, info.maxexp - 2)).astype(dtype)
    y = np.exp2(rng.uniform(0, info.maxexp - 2, count)).astype(dtype)

    def statuses(root):
        def status(root, row, y, weight):
            carry = root, xp.zeros(4, dtype), xp.zeros((), np.int32)
            return _online_rows.potter_row(carry, (row, y, weight), lambda name, value: value)[2]

        cases = root, row, y, weight
        if compiled:
            return np.asarray(jax.jit(lambda a: jax.lax.map(lambda x: status(*x), a))(cases))
        with stx.use_backend("numpy"), np.errstate(all="ignore"):
            return np.array([status(*case) for case in zip(*cases, strict=True)])

    verdict = statuses(root)
    with monkeypatch.context() as patch:
        patch.setattr(_online_rows, "_potter_underflow_risk", lambda *_: xp.ones((), dtype=bool))
        np.testing.assert_array_equal(verdict, statuses(root))
    # Control: the full check refuses some of these rows, which a silent flag would accept.
    with monkeypatch.context() as patch:
        patch.setattr(_online_rows, "_potter_underflow_risk", lambda *_: xp.zeros((), dtype=bool))
        assert np.sum(verdict != statuses(root)) > count // 50
