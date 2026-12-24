"""Samples must remain independent of probes built from the very same key."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx
from structax import kernels
from structax.distributions import Gaussian, StudentT


def _ratios(key, ones, eye, rank):
    # A random projector P has trace r and logdet(I + P) = r log 2.
    # Matching the normal and sign shapes exposes any shared random bits.
    draw = stx.results(stx.sample(stx.diag(ones, stx.positive_definite), key, num_samples=rank))
    q, _ = kernels.qr(draw.value)
    p = q @ q.T
    a = stx.dense(p)
    trace, logdet, exchangeable, diagonal = stx.results(
        (
            stx.trace(a, method=stx.methods.Hutchinson(rank), key=key),
            stx.logdet(
                stx.dense(eye + p, stx.positive_definite),
                method=stx.methods.SLQ(rank, num_steps=2),
                key=key,
            ),
            stx.trace(a, method=stx.methods.XTrace(2 * rank), key=key),
            stx.diagonal(a, method=stx.methods.XDiag(2 * rank), key=key),
        )
    )
    return (
        draw.ok.all() & trace.ok & logdet.ok & exchangeable.ok & diagonal.ok.all(),
        trace.value / rank,
        logdet.value / (rank * np.log(2.0)),
        exchangeable.value / rank,
        diagonal.value.sum() / rank,
    )


def _check_ratios(results):
    ok, *estimates = results
    assert np.all(ok)
    # The relative SD of the mean Hutchinson estimate is at most
    # sqrt(2 / trials) / rank. The seeds are fixed across runs.
    np.testing.assert_allclose(np.mean(estimates, axis=1), np.ones(4), atol=0.25)


@pytest.mark.parametrize("make_key", [jax.random.key, jax.random.PRNGKey])
def test_sample_then_estimate_jax(make_key):
    def ratios(key):
        return _ratios(key, jnp.ones(48), jnp.eye(48), 2)

    keys = jax.vmap(make_key)(jnp.arange(1024))
    batch = jax.jit(jax.vmap(ratios))(keys)
    eager = ratios(keys[0])
    np.testing.assert_allclose(jax.jit(ratios)(keys[0]), eager, rtol=1e-10)
    np.testing.assert_allclose([x[0] for x in batch], eager, rtol=1e-10)
    _check_ratios(batch)


@pytest.mark.parametrize("backend", ["numpy", "torch"], indirect=True)
def test_sample_then_estimate_eager(backend):
    ones, eye = backend.array(np.ones(144)), backend.array(np.eye(144))
    rows = [_ratios(backend.key(i), ones, eye, 6) for i in range(24)]
    _check_ratios(
        [np.stack(list(map(to_host_array, column))) for column in zip(*rows, strict=True)]
    )


def test_probe_families_do_not_replay_the_raw_key(backend):
    # On a projector these statistics coincide exactly if they use the same signs,
    # even on backends where normals and signs happen to be weakly correlated.
    key = backend.key(17)
    ones, eye = backend.array(np.ones(48)), backend.array(np.eye(48))
    first = _ratios(key, ones, eye, 2)
    again = _ratios(key, ones, eye, 2)
    for x, y in zip(first, again, strict=True):
        np.testing.assert_array_equal(to_host_array(x), to_host_array(y))
    q, _ = kernels.qr(kernels.normal(key, shape=(48, 2), dtype=np.float64))
    signs = kernels.rademacher(key, shape=(48, 2), dtype=np.float64)
    raw = float(((q.T @ signs) ** 2).sum()) / 4
    _, trace, logdet, *_ = first
    assert not np.isclose(float(trace), raw)
    assert not np.isclose(float(logdet), raw)
    assert not np.isclose(float(trace), float(logdet))


def test_fold_in_reproducible_and_separate_from_split(backend):
    from structax.kernels import streams

    key = backend.key(27)
    tags = [tag for name, tag in vars(streams).items() if name.isupper()]

    def words(seed):
        if backend.name == "jax":
            seed = jax.random.key_data(seed)
        return to_host_array(seed).tobytes()

    seeds = [key, *kernels.split_key(key, count=2)]
    for tag in tags:
        derived = kernels.fold_in(key, tag=tag)
        assert words(derived) == words(kernels.fold_in(key, tag=tag))
        if backend.name == "jax":
            assert words(derived) == words(jax.random.fold_in(key, tag))
        seeds.append(derived)
    assert len(set(map(words, seeds))) == len(seeds)


@pytest.mark.parametrize("backend", ["numpy", "torch"], indirect=True)
def test_distribution_seed_forms(backend):
    if backend.name == "numpy":
        rng, replay = np.random.default_rng(23), np.random.default_rng(23)
        seeds = [23, np.uint32(23), np.random.SeedSequence(23)]
    else:
        torch = pytest.importorskip("torch")
        rng, replay = torch.Generator().manual_seed(23), torch.Generator().manual_seed(23)
        seeds = [23, torch.tensor(23)]
    covariance = stx.diag(backend.array(np.ones(32)), stx.positive_definite)
    gaussian = Gaussian.from_covariance(covariance)
    student = StudentT.from_scale(5.0, covariance)
    for seed in seeds:
        sample = to_host_array(gaussian.sample(seed))
        assert not np.array_equal(sample, to_host_array(student.sample(seed)))
        np.testing.assert_array_equal(sample, to_host_array(gaussian.sample(seed)))
    first = to_host_array(student.sample(rng))
    np.testing.assert_array_equal(first, to_host_array(student.sample(replay)))
    assert not np.array_equal(first, to_host_array(student.sample(rng)))
