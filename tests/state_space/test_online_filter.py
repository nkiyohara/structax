"""Streaming moments, checks and derivatives against batch Kalman prefixes."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_close, to_host_array

import structax as stx
from structax.distributions import Gaussian
from structax.state_space import LinearGaussianStateSpace, OnlineFilter


def close(actual, expected):
    assert_close(actual, expected, rtol=2e-11, atol=2e-12)


@pytest.mark.parametrize("complex_model", [False, True])
def test_every_prefix(backend, complex_model):
    array = backend.array
    phase = 1 + 0.3j if complex_model else 1.0
    f, q, h, r, s, y, mask = array(
        (
            np.array([[[0.8]], [[0.6]], [[1.1]]]) * phase,
            np.array([[[0.4]], [[0.6]], [[0.3]]]),
            np.arange(1, 9).reshape(4, 2, 1) * (phase / 5),
            np.array([[[1.0 + i, 0.3], [0.3, 1.1]] for i in range(4)]),
            np.array([[[0.3, -0.2]], [[0.1, 0.2]], [[0.2, 0.05]]]) * phase,
            np.array([[0.2, 0.7], [np.nan, 1.4], [np.nan, np.nan], [0.5, -0.3]]) * phase,
            np.array([[True, True], [False, True], [False, False], [True, True]]),
        )
    )
    model = LinearGaussianStateSpace(f, q, h, r, cross_covariance=s)
    scheduled = model.online()
    fixed = LinearGaussianStateSpace(f[0], q[0], h[0], r[0]).online()
    split = fixed
    assert isinstance(scheduled, OnlineFilter)
    layout = jax.tree.structure(fixed)
    for t in range(4):
        n = t + 1
        prefix = LinearGaussianStateSpace(f[:t], q[:t], h[:n], r[:n], cross_covariance=s[:t])
        result = prefix.filter.results(y[:n], mask=mask[:n], return_predictions=True)
        assert result.ok
        ref = result.value
        dynamics = {}
        if t:
            dynamics = dict(transitions=f[t - 1], process_noise=q[t - 1], cross_covariance=s[t - 1])
        data = dict(mask=mask[t], observation=h[t], noise=r[t])
        scheduled = scheduled.step(y[t], mask=mask[t])
        fixed = fixed.step(y[t], **data, **dynamics)
        if t:
            split = split.predict(**dynamics)
            assert jax.tree.structure(split) == layout
        close(
            (split.mean(), split.covariance), (ref.predicted_means[t], ref.predicted_covariances[t])
        )
        split = split.update(y[t], **data)
        assert jax.tree.structure(split) == jax.tree.structure(fixed) == layout
        for state in (scheduled, fixed, split):
            assert state.status == result.status
            close(
                (state.mean(), state.covariance, state.log_likelihood),
                (ref.means[t], ref.covariances[t], ref.log_likelihood),
            )
    law = scheduled.as_gaussian()
    assert isinstance(law, Gaussian)
    close(law.mean(), scheduled.mean())
    close(stx.compute(law.covariance @ array(np.ones(1))), scheduled.covariance[:, 0])


def test_recover_and_discount(backend):
    eye = backend.array(np.eye(2, dtype=np.float32))
    y = eye[0]
    model = LinearGaussianStateSpace(eye, eye, eye, eye)
    state = model.online().step(y)
    assert state.log_likelihood.dtype == y.dtype
    for bad, ref in (
        (state.step(y, noise=0 * eye), LinearGaussianStateSpace(eye, eye, eye, 0 * eye)),
        (state.step(y, process_noise=0 * eye), LinearGaussianStateSpace(eye, 0 * eye, eye, eye)),
        (
            state.step(y, cross_covariance=2 * eye),
            LinearGaussianStateSpace(eye, eye, eye, eye, cross_covariance=2 * eye),
        ),
    ):
        assert bad.status == ref.filter.results(eye).status == stx.Status.VIOLATED
        assert np.isnan(to_host_array(bad.mean())).all()
        assert bad.as_gaussian().mean.results().status != 0
        restored = stx.recover(bad, state)
        close(restored.step(y).mean(), state.step(y).mean())
    predicted = state.predict(process_noise=state.covariance, offset=y)
    close(predicted.covariance, 2 * state.covariance)
    close(predicted.mean(), state.mean() + y)
    skipped = predicted.step(y, mask=backend.array(False))
    close(skipped.mean(), predicted.mean())
    close(skipped.log_likelihood, state.log_likelihood)


def test_transition_timing_and_joint_checks(backend):
    f, q, s, h, y, mask = backend.array(
        (
            np.array([[[np.nan]], [[0.7]]]),
            np.array([[[np.nan]], [[0.4]]]),
            np.array([[[np.nan]], [[1.2]]]),
            np.ones((2, 1, 1)),
            np.array([[np.nan], [0.1]]),
            np.array([False, True]),
        )
    )
    model = LinearGaussianStateSpace(f, q, h, h, cross_covariance=s)
    first = model.online().step(y[0], mask=mask[0])
    assert first.status == stx.Status.OK
    # The missing measurement cannot hide an invalid Schur complement.
    bad = first.step(y[1])
    assert bad.status == model.filter.results(y, mask=mask).status == stx.Status.VIOLATED
    restored = stx.recover(bad, first)
    predicted = restored.predict(cross_covariance=0 * h[0])
    close(predicted.covariance, 0.89 * h[0])
    assert predicted.update(y[1]).status == stx.Status.OK
    assert predicted.predict().status == stx.Status.UNRESOLVED
    with pytest.raises(ValueError, match="mask"):
        first.update(y[1], mask=y[1])
    with pytest.raises(ValueError, match="offset"):
        first.predict(offset=h[0])


def problem(eye):
    return LinearGaussianStateSpace(0.7 * eye, 0.4 * eye, eye, eye, cross_covariance=0.2 * eye)


def test_jax_scan_and_derivatives():
    model = problem(jnp.eye(1))
    y = jnp.array([[0.4], [0.1], [-0.2]])

    def stream(rows):
        state, _ = jax.lax.scan(lambda c, row: (c.step(row), None), model.online(), rows)
        return state.log_likelihood, state.mean()[0]

    def batch(rows):
        ans = model.filter(rows)
        return ans.log_likelihood, ans.means[-1, 0]

    close(jax.jit(jax.vmap(stream))(jnp.stack([y, -y])), jax.vmap(batch)(jnp.stack([y, -y])))
    close(jax.jvp(stream, (y,), (y,)), jax.jvp(batch, (y,), (y,)))
    for i in (0, 1):
        close(jax.grad(lambda a: stream(a)[i])(y), jax.grad(lambda a: batch(a)[i])(y))
    state = model.online()
    step = jax.jit(jax.vmap(lambda row: stx.recover(state.step(row), state)))
    close(step(jnp.array([[0.4], [jnp.nan]])).mean(), jnp.array([[0.2], [0.0]]))


@pytest.mark.torch
def test_torch_compile_and_autograd():
    torch = pytest.importorskip("torch")
    model = problem(torch.eye(1, dtype=torch.float64))
    y = torch.tensor([[0.4], [0.1]], dtype=torch.float64, requires_grad=True)
    step = torch.compile(OnlineFilter.step, backend="eager")
    state = step(step(model.online(), y[0]), y[1])
    ref = model.filter(y)
    for a, b in ((state.log_likelihood, ref.log_likelihood), (state.mean()[0], ref.means[-1, 0])):
        close(a, b)
        close(
            torch.autograd.grad(a, y, retain_graph=True),
            torch.autograd.grad(b, y, retain_graph=True),
        )


@pytest.mark.parametrize("padded", [True, False])
def test_transition_only_schedules_require_length(backend, padded):
    f, q, s, eye, y = backend.array(
        (
            np.array([np.nan, 0.7, 0.9])[:, None, None],
            np.array([np.nan, 0.2, 0.5])[:, None, None],
            np.array([np.nan, 0.1, -0.2])[:, None, None],
            np.eye(1),
            np.array([[0.3], [1.2], [-0.1]]),
        )
    )
    if not padded:
        f, q, s = f[1:], q[1:], s[1:]
    model = LinearGaussianStateSpace(f, q, eye, eye, cross_covariance=s)
    with pytest.raises(ValueError, match="length"):
        model.online()
    with pytest.raises(ValueError, match="length"):
        model.online(length=5)
    state = model.online(length=len(y))
    batch = model.filter(y)
    for t, row in enumerate(y):
        state = state.step(row)
        assert state.status == stx.Status.OK
        close((state.mean(), state.covariance), (batch.means[t], batch.covariances[t]))
    close(state.log_likelihood, batch.log_likelihood)


def test_mean_inherits_error_policy(backend):
    eye = backend.array(np.eye(1))
    for errors in ("raise", "warn"):
        state = LinearGaussianStateSpace(eye, eye, eye, eye, errors=errors).online()
        assert state.errors == errors
        close(state.mean.results().value, state.mean())
        bad = state.update(eye[0], noise=0 * eye)
        result = bad.mean.results()
        assert result.status == bad.status == stx.Status.VIOLATED
        assert np.isnan(to_host_array(result.value)).all()
        if errors == "raise":
            with pytest.raises(stx.NumericalError, match="VIOLATED"):
                bad.mean()
        else:
            with pytest.warns(RuntimeWarning, match="VIOLATED"):
                bad.mean()
        assert np.isnan(to_host_array(bad.mean(errors="nan"))).all()


def test_recover_reuses_unchanged_schedule(backend):
    schedule = backend.array(np.ones((3, 1, 1)))
    eye = schedule[0]
    state = LinearGaussianStateSpace(schedule, eye, eye, eye).online(length=4)
    bad = state.step(eye[0], noise=0 * eye)
    saved = stx.recover(bad, state)
    assert saved.status == stx.Status.OK
    assert saved._model.transitions is state._model.transitions


def gradients(backend, objective, f, h):
    if backend.name == "jax":
        return jax.grad(objective, argnums=(0, 1))(f, h)
    import torch

    f, h = f.requires_grad_(), h.requires_grad_()
    return torch.autograd.grad(objective(f, h), (f, h))


@pytest.mark.parametrize("correlated", [False, True])
def test_rejected_predictions_have_zero_pullback(autodiff_backend, correlated):
    backend = autodiff_backend
    eye = backend.array(np.eye(1))
    nan = backend.array(np.full((1, 1), np.nan))
    s = 0.2 * eye if correlated else None
    y = eye[0]

    def objective(f, h):
        model = LinearGaussianStateSpace(f, eye, h, eye, cross_covariance=s)
        initial = model.online()
        good = initial.step(y)
        bad_prior = LinearGaussianStateSpace(
            f, eye, h, eye, initial_mean=nan[0], cross_covariance=s
        ).online()
        rejected = (
            good.step(y, transitions=nan),
            good.update(nan[0]).predict(transitions=f),
            bad_prior.predict(transitions=f),
            good.update(y, observation=nan).predict(),
        )
        return sum(stx.recover(trial, good).mean().sum() for trial in rejected)

    # Each fallback mean is h / (1 + h**2), independent of f.
    f, h = 0.7 * eye, 0.5 * eye
    df, dh = gradients(backend, objective, f, h)
    close(df, 0 * eye)
    close(dh, 4 * (1 - h**2) / (1 + h**2) ** 2)


@pytest.mark.parametrize("correlated", [False, True])
def test_recover_after_failed_stream(autodiff_backend, correlated):
    backend = autodiff_backend
    eye = backend.array(np.eye(1))
    rows = backend.array(np.array([[0.2], [np.nan], [0.7]]))
    s = 0.2 * eye if correlated else None

    def objective(f, h):
        initial = LinearGaussianStateSpace(f, eye, h, eye, cross_covariance=s).online()
        if backend.name == "jax":
            final, _ = jax.lax.scan(lambda c, row: (c.step(row), None), initial, rows)
        else:
            final = initial
            for row in rows:
                final = final.step(row)
        saved = stx.recover(final, initial)
        return saved.mean().sum() + saved.covariance.sum() + saved.log_likelihood

    df, dh = gradients(backend, objective, 0.7 * eye, 0.5 * eye)
    close((df, dh), (0 * eye, 0 * eye))
