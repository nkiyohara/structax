"""Covariance cancellation against exact rational filtering in both Kalman filters."""

from fractions import Fraction
from math import log, pi

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx
from structax.state_space import LinearGaussianStateSpace

UNIT = np.eye(2)
VELOCITY = np.array([[1.0, 1.0], [0.0, 1.0]])


def scalar_model(prior, process, noise, length=8):
    one = np.ones((1, 1))
    return one, process * one, one, noise * one, prior * one, length


def model(f, process, h, noise, prior, length=8):
    n = len(f)
    q = process if np.ndim(process) else process * np.eye(n)
    p = prior if np.ndim(prior) else prior * np.eye(n)
    h = np.atleast_2d(np.asarray(h, dtype=float))
    r = noise if np.ndim(noise) else noise * np.eye(h.shape[-2])
    return f, q, h, r, p, length


HEALTHY = {
    **{f"scalar sensor {r}": scalar_model(1.0, 0.01, r) for r in (1e-6, 1e-12, 1e-18)},
    **{f"velocity sensor {r}": model(VELOCITY, 0.01, [1, 0], r, 1.0) for r in (1e-6, 1e-12, 1e-18)},
    **{f"scalar prior {p}": scalar_model(p, 0.01, 1.0) for p in (1e6, 1e12)},
    **{f"static prior {p}": model(UNIT, 0.01, [1, 0], 1.0, p) for p in (1e6, 1e12)},
    **{f"velocity prior {p}": model(VELOCITY, 0.01, [1, 0], 1.0, p) for p in (1e6, 1e12)},
    **{f"oblique prior {p}": model(UNIT, 0.01, [1, 1], 1.0, p) for p in (1e6, 1e12)},
    "planar velocity": model(np.kron(UNIT, VELOCITY), 0.01, np.kron(UNIT, [[1.0, 0.0]]), 1.0, 1e12),
    "aligned": model(UNIT, 1e-8, [1, 0], 1e-8, 1e8),
    "scalar ratio": scalar_model(1e8, 1e-8, 1e-8),
    "almost static": model(UNIT, 1e-300, [1, 1], 1.0, 1e6),
    "large unobserved": model(np.diag([1.0, 1e20]), 1.0, [1, 0], 1.0, 1.0, 6),
    "mixed units": model(UNIT, np.diag([1e-6, 1e6]), [1e3, 1e-3], 1.0, np.diag([1e-6, 1e6])),
}

# An update at the first step loses a direction that only the last step observes.
DELAYED = model(
    UNIT,
    1e-300,
    [[[1, 1]], [[0, 0]], [[0, 0]], [[1, 1]]],
    np.array([1e-8, 1.0, 1.0, 1e-8])[:, None, None],
    1e8,
    4,
)
ADVERSARIAL = {
    "oblique": model(UNIT, 1e-8, [1, 1], 1e-8, 1e8),
    "skewed": model(UNIT, 1e-8, [1, 0.3], 1e-8, 1e8),
    "diffuse": model(UNIT, 1.0, [1, 1], 1.0, 1e17),
    "diffuse pair": model(UNIT, 1.0, [1, 1], 1.0, 1e17, 2),
    "extreme oblique": model(UNIT, 1.0, [1e100, 1e100], 1.0, 1e100),
    "extreme aligned": model(UNIT, 1.0, [1e100, 0], 1.0, 1e100),
    "extreme single": model(UNIT, 1.0, [1e100, 0], 1.0, 1e100, 1),
    "delayed probe": DELAYED,
}


def exact_filter(f, q, h, r, p, length):
    """Rational covariances and the log likelihood of unit observations.

    Independent sensors enter one at a time, so no step inverts a matrix.
    """

    def rational(a):
        return np.vectorize(Fraction, otypes=[object])(np.asarray(a, dtype=float))

    def logarithm(x):
        return log(x.numerator) - log(x.denominator)

    f, q, p = map(rational, (f, q, p))
    h = rational(np.broadcast_to(h, (length, *np.shape(h)[-2:])))
    r = rational(np.broadcast_to(r, (length, *np.shape(r)[-2:])))
    mean = rational(np.zeros(len(f)))
    likelihood, covariances = 0.0, []
    for t in range(length):
        if t:
            mean, p = f @ mean, f @ p @ f.T + q
        for row, noise in zip(h[t], r[t].diagonal(), strict=True):
            column = p @ row
            variance = row @ column + noise
            residual = 1 - row @ mean
            likelihood -= (logarithm(variance) + float(residual**2 / variance) + log(2 * pi)) / 2
            mean = mean + column * (residual / variance)
            p = p - np.outer(column, column) / variance
        covariances.append(p)
    return likelihood, covariances


def run(problem, array, parallel, **options):
    f, q, h, r, p, length = problem
    f, q, h, r, p = (a if isinstance(a, jax.Array) else array(np.array(a)) for a in (f, q, h, r, p))
    y = options.pop("y", np.ones((length, h.shape[-2])))
    system = LinearGaussianStateSpace(f, q, h, r, initial_covariance=p)
    return system.filter.results(array(y), parallel=parallel, **options)


def assert_accurate(result, problem, likelihood_rtol=1e-4, variance_rtol=1e-3):
    likelihood, covariances = exact_filter(*problem)
    np.testing.assert_allclose(float(result.value.log_likelihood), likelihood, likelihood_rtol)
    computed = np.diagonal(to_host_array(result.value.covariances), axis1=1, axis2=2)
    for row, p in zip(computed, covariances, strict=True):
        for x, expected in zip(row, p.diagonal(), strict=True):
            assert abs(Fraction(float(x)) / expected - 1) < variance_rtol


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("name", HEALTHY)
def test_accurate_filters_stay_resolved(backend, name, parallel):
    result = run(HEALTHY[name], backend.array, parallel)
    assert result.status == stx.Status.OK
    assert_accurate(result, HEALTHY[name])


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("name", ADVERSARIAL)
def test_cancelled_covariances_are_never_silently_wrong(backend, name, parallel):
    result = run(ADVERSARIAL[name], backend.array, parallel)
    if result.status == stx.Status.OK:
        assert_accurate(result, ADVERSARIAL[name])
    else:
        assert result.status == stx.Status.UNRESOLVED
        assert all(np.isnan(to_host_array(x)).all() for x in jax.tree.leaves(result.value))


@pytest.mark.parametrize("parallel", [False, True])
def test_bound_detects_the_lost_likelihood(monkeypatch, parallel):
    # Without the bound the same arithmetic reports success with a wrong answer.
    from structax.state_space import parallel as filters

    problem = ADVERSARIAL["oblique"]
    assert run(problem, jnp.asarray, parallel).status == stx.Status.UNRESOLVED
    monkeypatch.setattr(filters, "_CANCELLATION", float("inf"))
    silent = run(problem, jnp.asarray, parallel)
    assert silent.status == stx.Status.OK
    with pytest.raises(AssertionError):
        assert_accurate(silent, problem)


@pytest.mark.parametrize("parallel", [False, True])
def test_aligned_update_matches_the_scalar_reference(parallel):
    result = run(HEALTHY["aligned"], jnp.asarray, parallel)
    p, q, r = 1e8, 1e-8, 1e-8
    for t, computed in enumerate(result.value.covariances[:, 0, 0]):
        p = p + q if t else p
        p = p * r / (p + r)
        np.testing.assert_allclose(computed, p, rtol=1e-12)


@pytest.mark.parametrize("parallel", [False, True])
def test_masked_entries_do_not_enter_the_bound(parallel):
    f, q, h, r, p, length = HEALTHY["velocity prior 1000000000000.0"]
    mask = np.ones((length, 1), dtype=bool)
    mask[2:5] = False
    h = np.where(mask[..., None], h, 1e200)
    y = np.where(mask, 1.0, np.nan)
    noise = np.where(mask[..., None], r, 1e-200)
    extreme = run((f, q, h, noise, p, length), jnp.asarray, parallel, y=y, mask=jnp.asarray(mask))
    plain = run(
        HEALTHY["velocity prior 1000000000000.0"], jnp.asarray, parallel, mask=jnp.asarray(mask)
    )
    assert extreme.ok and plain.ok
    for a, b in zip(jax.tree.leaves(extreme.value), jax.tree.leaves(plain.value), strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("parallel", [False, True])
def test_mapped_refusal_recovers_its_own_lane(parallel):
    y = jnp.ones((4, 1))

    def evaluate(p):
        system = LinearGaussianStateSpace(
            UNIT, 1e-8 * UNIT, jnp.ones((1, 2)), 1e-8 * jnp.eye(1), initial_covariance=p * UNIT
        )
        return system.filter.results(y, parallel=parallel)

    fallback = evaluate(1.0)

    def recovered(p):
        return stx.recover(evaluate(p), fallback).value.log_likelihood

    priors = jnp.array([1.0, 1e8, 2.0])
    codes, active, gradients = jax.jit(
        jax.vmap(
            lambda p: (
                evaluate(p).status,
                jax.grad(lambda p: evaluate(p).value.log_likelihood)(p),
                jax.grad(recovered)(p),
            )
        )
    )(priors)
    np.testing.assert_array_equal(codes, [0, 2, 0])
    assert np.isnan(active[1])
    np.testing.assert_array_equal(gradients[1], 0)
    np.testing.assert_array_equal(gradients[::2], active[::2])


@pytest.mark.parametrize("parallel", [False, True])
def test_bound_does_not_grow_on_a_long_stable_problem(parallel):
    # |I − K H| |F| has spectral radius above one here, unlike the filter.
    f, q, h, r, p, _ = HEALTHY["velocity prior 1000000000000.0"]
    result = jax.jit(lambda q: run((f, q, h, r, p, 4096), jnp.asarray, parallel).status)(q)
    assert result == stx.Status.OK


@pytest.mark.parametrize("parallel", [False, True])
def test_signed_merge_defects_cancel_on_a_long_static_problem(parallel):
    # Adding the magnitudes of these defects refuses an accurate parallel answer.
    problem = model(UNIT, 1e-300, [1, 1], 1.0, 1e12, 128)
    result = run(problem, jnp.asarray, parallel)
    assert result.status == stx.Status.OK
    assert_accurate(result, problem, likelihood_rtol=1e-2)


@pytest.mark.parametrize("parallel", [False, True])
def test_singular_innovation_is_reported_on_every_backend(backend, parallel):
    # Two equal sensors make the computed S exactly singular.
    problem = model(UNIT, 1.0, np.ones((2, 2)), 1.0, 1e20, 3)
    assert run(problem, backend.array, parallel).status == stx.Status.UNRESOLVED


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize(
    "problem",
    [HEALTHY["velocity prior 1000000000000.0"], HEALTHY["planar velocity"], ADVERSARIAL["skewed"]],
    ids=["velocity", "planar", "cancelled"],
)
def test_complex_coordinates_keep_the_verdict(backend, problem, parallel):
    # A phase on each state coordinate changes no variance.
    f, q, h, r, p, length = problem
    phase = np.exp(1j * np.arange(1, len(f) + 1))
    turned = phase[:, None] * f * phase.conj(), q.astype(complex), h * phase.conj(), r, p, length
    expected = run(problem, backend.array, parallel)
    result = run(turned, backend.array, parallel)
    assert result.status == expected.status
    if result.ok:
        for a, b in zip(
            to_host_array(result.value.covariances),
            to_host_array(expected.value.covariances),
            strict=True,
        ):
            np.testing.assert_allclose(a.diagonal(), b.diagonal(), rtol=1e-3)
