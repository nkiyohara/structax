"""Condition a single dense Gaussian built from the original correlated innovations."""

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jl
import numpy as np
import pytest

import structax as stx
from structax.state_space import LinearGaussianStateSpace


def problem():
    rng = np.random.default_rng(531)
    f = rng.normal(size=(2, 2, 2)) * 0.4
    h = rng.normal(size=(3, 2, 2))
    q = np.tile([[0.8, 0.1], [0.1, 0.6]], (2, 1, 1))
    r = np.tile([[0.5, -0.1], [-0.1, 0.7]], (3, 1, 1))
    return f, q, h, r, rng.normal(size=h[:-1].shape) * 0.13, rng.normal(size=(3, 2))


def dense(f, q, h, r, s, y, mask=None):
    t, m = y.shape
    d = f.shape[-1]
    eye = jnp.eye(t * d)
    propagation = jnp.linalg.inv(eye - jnp.pad(jl.block_diag(*f), ((d, 0), (0, d))))
    xs = propagation @ jl.block_diag(jnp.eye(d), *q) @ propagation.conj().T
    xv = propagation @ jnp.pad(jl.block_diag(*s), ((d, 0), (0, m)))
    obs = jl.block_diag(*h)
    xy = xs @ obs.conj().T + xv
    yy = obs @ xy + xv.conj().T @ obs.conj().T + jl.block_diag(*r)
    keep = np.arange(t * m) if mask is None else np.flatnonzero(mask)

    def condition(end):
        indices = keep[keep < end * m]
        b = xy[:, indices]
        cov = yy[np.ix_(indices, indices)]
        data = y.ravel()[indices]
        gain = jnp.linalg.solve(cov, b.conj().T).conj().T
        return gain @ data, xs - gain @ b.conj().T

    def moments(offset):
        rows = []
        for i in range(t):
            sel = slice(i * d, (i + 1) * d)
            mu, cov = condition(t if offset is None else i + offset)
            rows.append((mu[sel], cov[sel, sel]))
        return tuple(map(jnp.stack, zip(*rows, strict=True)))

    _, cov = condition(t)
    cross = jnp.stack([cov[i : i + d, i + d : i + 2 * d] for i in range(0, (t - 1) * d, d)])
    data, innovation = y.ravel()[keep], yy[np.ix_(keep, keep)]
    scale, base = (1, jnp.pi) if jnp.iscomplexobj(y) else (0.5, 2 * jnp.pi)
    ll = -scale * (
        data.size * jnp.log(base)
        + jnp.linalg.slogdet(innovation)[1]
        + jnp.vdot(data, jnp.linalg.solve(innovation, data)).real
    )
    return *moments(0), *moments(1), *moments(None), cross, ll


def actual(f, q, h, r, s, y, mask=None, parallel=False):
    model = LinearGaussianStateSpace(
        f, q, h, r, cross_covariance=s, limits=stx.Limits(max_dense_entries=0)
    )
    filt = model.filter(y, mask=mask, parallel=parallel, return_predictions=True)
    smooth = model.smooth(y, mask=mask)
    return (
        filt.predicted_means,
        filt.predicted_covariances,
        filt.means,
        filt.covariances,
        smooth.means,
        smooth.covariances,
        smooth.cross_covariances,
        filt.log_likelihood,
    )


@pytest.mark.parametrize("missing", [False, True])
def test_complex_joint(missing):
    f, q, h, r, s, y = problem()
    args = (f + 0.1j, q, h - 0.1j, r, s + 0.05j, y - 0.3j)
    mask = np.array([[True, False], [False, False], [True, True]]) if missing else None
    expected = dense(*map(jnp.asarray, args), mask)
    with stx.use_backend("numpy"):
        for parallel in (False, True):
            for a, b in zip(actual(*args, mask, parallel), expected, strict=True):
                np.testing.assert_allclose(a, b, atol=2e-12, rtol=0)
        model = LinearGaussianStateSpace(*args[:4], cross_covariance=args[4])
        np.testing.assert_allclose(model.smooth(args[-1], mask=mask).log_likelihood, expected[-1])
        np.testing.assert_allclose(model.log_likelihood(args[-1], mask=mask), expected[-1])


def test_joint_derivatives():
    args = tuple(map(jnp.asarray, problem()))
    rng = np.random.default_rng(551)
    directions = tuple(jnp.asarray(rng.normal(size=x.shape)) for x in args)
    weights = tuple(jnp.asarray(rng.normal(size=x.shape)) for x in dense(*args))

    def check(fn):
        def objective(*xs):
            xs = tuple((x + x.mT) / 2 if i in (1, 3) else x for i, x in enumerate(xs))
            return sum(jnp.vdot(a, b) for a, b in zip(fn(*xs), weights, strict=True))

        value, tangent = jax.jit(lambda *xs: jax.jvp(objective, xs, directions))(*args)
        return value, tangent, *jax.jit(jax.grad(objective, tuple(range(6))))(*args)

    expected = check(dense)
    for fn in (actual, lambda *xs: actual(*xs, parallel=True)):
        for got, ref in zip(check(fn), expected, strict=True):
            np.testing.assert_allclose(got, ref, atol=2e-11, rtol=0)


def test_joint_noise_boundary_and_masks():
    with stx.use_backend("numpy"):
        a = np.eye(1)
        y = np.ones((3, 1))
        for s in (1.01, np.inf, np.nan):
            model = LinearGaussianStateSpace(a, a, a, a, cross_covariance=s * a)
            for method in (model.filter, model.smooth, model.log_likelihood):
                ans = method.results(y, mask=np.zeros_like(y, bool))
                assert ans.status in (stx.Status.VIOLATED, stx.Status.UNRESOLVED)
                assert all(np.isnan(x).all() for x in jax.tree.leaves(ans.value))
        exact = LinearGaussianStateSpace(a, a, a, a, cross_covariance=a)
        np.testing.assert_allclose(exact.smooth(y).covariances.ravel(), [0.5, 0, 0])
        independent = LinearGaussianStateSpace(a, a, a, a)
        zero = LinearGaussianStateSpace(a, a, a, a, cross_covariance=0 * a)
        for method in ("filter", "smooth"):
            for left, right in zip(
                jax.tree.leaves(getattr(independent, method)(y)),
                jax.tree.leaves(getattr(zero, method)(y)),
                strict=True,
            ):
                np.testing.assert_allclose(left, right, atol=1e-14)
        with pytest.raises(ValueError, match="cross_covariance"):
            LinearGaussianStateSpace(a, a, a, a, cross_covariance=np.eye(2))


def test_sampling_rectangular_and_deterministic_noise():
    with stx.use_backend("numpy"):
        f = np.zeros((2, 2))
        h = np.array([[0.25, 0.1]])
        s = np.array([[[0.4], [0.1]], [[1.0], [0.0]]])
        model = LinearGaussianStateSpace(f, np.eye(2), h, np.eye(1), cross_covariance=s)
        x, y = model.sample(52, num_samples=12000)
        v = y - x @ h.T
        np.testing.assert_allclose(x[:, 2, 0], v[:, 1, 0], atol=1e-13)
        np.testing.assert_allclose(x[:, 1].T @ v[:, 0] / len(x), s[0], atol=0.03)
        bad = LinearGaussianStateSpace(f, np.eye(2), h, np.eye(1), cross_covariance=s * 2)
        assert not bad.sample.results(52).ok
        assert not bad.bridge.results(np.zeros(2), np.zeros(2)).ok


def test_zero_literal_and_padded_transition_convention():
    with stx.use_backend("numpy"):
        f, q, h, r, s, y = problem()
        assert LinearGaussianStateSpace(f, q, h, r, cross_covariance=0).cross_covariance is None
        padded = np.concatenate([np.full_like(s[:1], np.nan), s])
        model = LinearGaussianStateSpace(f, q, h, r, cross_covariance=padded)
        expected = LinearGaussianStateSpace(f, q, h, r, cross_covariance=s)
        np.testing.assert_allclose(model.filter(y).means, expected.filter(y).means)
