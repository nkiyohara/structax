"""Gaussian laws on an affine support, given by a low-rank covariance factor."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_close, assert_ok_value, to_host_array

import structax as stx
from structax import Status
from structax.distributions import Gaussian


def factor_of_rank(rows, columns, rank, *, complex_=False, seed=0):
    rng = np.random.default_rng(seed)
    b = rng.normal(size=(rows, rank)) @ rng.normal(size=(rank, columns))
    if complex_:
        b = b * np.exp(1j * np.arange(columns)) + 1j * b
    return b


def density(b, mean, x, rank):
    """The density in an orthonormal basis of the support, where the law is regular."""
    basis = np.linalg.svd(b, full_matrices=False)[0][:, :rank]
    coordinates = basis.conj().T @ (x - mean)
    covariance = basis.conj().T @ b @ b.conj().T @ basis
    quadratic = np.vdot(coordinates, np.linalg.solve(covariance, coordinates)).real
    volume = np.linalg.slogdet(covariance)[1]
    if np.iscomplexobj(b):
        return -(quadratic + volume + rank * np.log(np.pi))
    return -0.5 * (quadratic + volume + rank * np.log(2 * np.pi))


def gradient(backend, function, argument):
    if backend.name == "jax":
        return jax.grad(function)(argument)
    import torch

    return torch.func.grad(function)(argument)


CASES = [((6, 2), 2, False), ((6, 4), 2, False), ((6, 3), 2, True), ((5, 7), 3, False)]


@pytest.mark.parametrize("shape,rank,complex_", CASES)
def test_density_on_the_support(backend, shape, rank, complex_):
    b, mean = factor_of_rank(*shape, rank, complex_=complex_), np.arange(shape[0]) / 3
    law = Gaussian.from_low_rank(backend.array(b), mean=backend.array(mean), rank=rank)
    draws = law.sample(backend.key(4), num_samples=3)
    expected = [density(b, mean, x, rank) for x in to_host_array(draws).T]
    assert_ok_value(law.log_prob.results(draws), expected, rtol=1e-11, atol=1e-11)
    single = law.log_prob.results(draws[:, 0])
    assert single.value.shape == ()
    assert_ok_value(single, expected[0], rtol=1e-11, atol=1e-11)


def test_density_matches_a_regular_gaussian_at_full_rank(backend):
    b = factor_of_rank(4, 4, 4)
    x = backend.array(np.arange(8.0).reshape(4, 2))
    full = Gaussian.from_covariance(stx.dense(backend.array(b @ b.T), stx.positive_definite))
    law = Gaussian.from_low_rank(backend.array(b))
    assert_close(law.log_prob(x), full.log_prob(x), rtol=1e-10, atol=0)
    assert_close(law.kl_divergence(full), 0.0, rtol=0, atol=1e-11)


def test_events_outside_the_support_fail_independently(backend):
    b = factor_of_rank(5, 3, 2)
    law = Gaussian.from_low_rank(backend.array(b), rank=2)
    events = np.stack([b @ np.ones(3)] * 4, axis=1)
    events[0, 1] += 1e-6
    events[1, 2] = np.nan
    events[:, 3] = 0
    answer = law.log_prob.results(backend.array(events))
    assert to_host_array(answer.status).tolist() == [
        Status.OK,
        Status.VIOLATED,
        Status.UNRESOLVED,
        Status.OK,
    ]
    assert np.isnan(to_host_array(answer.value)).tolist() == [False, True, True, False]
    assert "affine support membership" in answer.diagnostics.origin


def test_rounding_of_an_ill_conditioned_support_is_not_a_violation():
    """A residual between the two rounding bounds decides nothing."""
    with stx.use_backend("numpy"):
        b = np.diag([1.0, 1e-9])[[0, 1, 0]] + np.array([[0, 0], [0, 0], [0, 1e-9]])
        law = Gaussian.from_low_rank(b)
        normal = np.linalg.svd(b)[0][:, 2]
        x = b @ np.array([0.0, 1.0])
        assert law.log_prob.results(x).status == Status.OK
        # Coordinates of size one scale rounding by ‖B‖, far above the event itself.
        assert law.log_prob.results(x + 1e-16 * normal).status == Status.UNRESOLVED
        assert law.log_prob.results(x + 1e-12 * normal).status == Status.VIOLATED


@pytest.mark.parametrize("rank", [1, 3])
def test_a_false_rank_promise_fails_every_query(backend, rank):
    b = factor_of_rank(5, 3, 2)
    law = Gaussian.from_low_rank(backend.array(b), rank=rank)
    assert law.status != Status.OK
    for answer in (
        law.log_prob.results(backend.array(np.zeros(5))),
        law.kl_divergence.results(law),
    ):
        assert answer.status != Status.OK
        assert np.isnan(to_host_array(answer.value))


def test_point_mass(backend):
    mean = backend.array(np.arange(3.0))
    law = Gaussian.from_low_rank(backend.array(np.zeros((3, 0))), mean=mean)
    assert law.rank == 0
    assert_ok_value(law.log_prob.results(mean), 0.0, rtol=0, atol=0)
    assert law.log_prob.results(mean + 1).status == Status.VIOLATED
    assert_ok_value(law.kl_divergence.results(law), 0.0, rtol=0, atol=0)
    observation = stx.dense(backend.array(np.ones((2, 3))))
    posterior = law.condition(observation, backend.array(np.zeros(2)), noise=1.0)
    assert posterior.rank == 0 and posterior.status == Status.OK
    assert_close(posterior.mean(), mean, rtol=0, atol=0)


def test_density_shares_one_thin_svd_and_forms_no_square():
    with stx.use_backend("numpy"):
        n, k = 40, 3
        b = factor_of_rank(n, k, 2)
        law = Gaussian.from_low_rank(b, rank=2, limits=stx.Limits(max_dense_entries=n * k))
        x = b @ np.ones(k)
        plan = stx.plan(law.log_prob_terms(x), limits=law.limits)
        assert sum(i.op == "svd" for i in plan._program.body) == 1
        assert max(np.prod(o.shape) for i in plan._program.body for o in i.outputs) <= n * k
        observation = stx.dense(np.ones((1, n)))
        assert law.log_prob.results(x).status == Status.OK
        assert law.kl_divergence.results(law).status == Status.OK
        posterior = law.condition(observation, np.ones(1), noise=0.5)
        assert posterior.status == Status.OK
        assert posterior.support_factor.shape == (n, 2)


@pytest.mark.parametrize("noise", ["scalar", "covariance", "precision"])
@pytest.mark.parametrize("shape,rank,complex_", CASES)
def test_noisy_conditioning_keeps_the_support(backend, shape, rank, complex_, noise):
    n, m = shape[0], 4
    rng = np.random.default_rng(9)
    b, mean = factor_of_rank(*shape, rank, complex_=complex_), rng.normal(size=n)
    h, y = rng.normal(size=(m, n)), rng.normal(size=(m, 2))
    levels = np.full(m, 0.3) if noise == "scalar" else np.linspace(0.2, 0.9, m)
    option = {
        "scalar": lambda: {"noise": 0.3},
        "covariance": lambda: {"noise": stx.diag(backend.array(levels), stx.positive_definite)},
        "precision": lambda: {
            "noise_precision": stx.diag(backend.array(1 / levels), stx.positive_definite)
        },
    }[noise]()
    law = Gaussian.from_low_rank(backend.array(b), mean=backend.array(mean), rank=rank)
    posterior = law.condition(stx.dense(backend.array(h)), backend.array(y), **option)
    covariance = b @ b.conj().T
    gain = covariance @ h.T @ np.linalg.inv(h @ covariance @ h.T + np.diag(levels))
    expected = mean[:, None] + gain @ (y - (h @ mean)[:, None])
    assert posterior.rank == rank and (to_host_array(posterior.status) == Status.OK).all()
    assert_close(posterior.mean(), expected, rtol=0, atol=1e-10)
    spread = stx.compute(stx.dense_entries(posterior.covariance), errors="raise")
    assert_close(spread, covariance - gain @ h @ covariance, rtol=0, atol=1e-10)
    # The posterior is again a law on the prior support.
    assert_close(law.log_prob.results(posterior.mean()).ok, [True, True], rtol=0, atol=0)


def test_exact_conditioning_has_a_density_on_the_constraint(backend):
    rng = np.random.default_rng(6)
    root = rng.normal(size=(5, 5))
    h, y = rng.normal(size=(2, 5)), np.array([0.5, -1.0])
    prior = Gaussian.from_covariance(stx.dense(backend.array(root @ root.T), stx.positive_definite))
    posterior = prior.condition(stx.dense(backend.array(h)), backend.array(y))
    gain = root @ np.linalg.pinv(h @ root)
    factor = root - gain @ h @ root
    draw = posterior.sample(backend.key(2))
    expected = density(factor, gain @ y, to_host_array(draw), 3)
    assert_ok_value(posterior.log_prob.results(draw), expected, rtol=1e-9, atol=1e-9)
    assert posterior.log_prob.results(draw + 1e-3).status == Status.VIOLATED


def test_precise_observations_of_a_redundant_factor(backend):
    """The posterior spread is far below the rounding error of the redundant columns."""
    b = factor_of_rank(6, 9, 3, seed=2)
    h = np.random.default_rng(1).normal(size=(4, 6))
    target = h @ b @ np.ones(9)
    law = Gaussian.from_low_rank(backend.array(b), rank=3)
    posterior = law.condition(stx.dense(backend.array(h)), backend.array(target), noise=1e-8)
    assert posterior.status == Status.OK
    assert_close(posterior.mean(), b @ np.ones(9), rtol=0, atol=1e-5)
    assert posterior.log_prob.results(posterior.mean()).status == Status.OK


def test_invalid_noise_reaches_the_posterior(backend):
    law = Gaussian.from_low_rank(backend.array(factor_of_rank(4, 2, 2)))
    observation = stx.dense(backend.array(np.ones((1, 4))))
    posterior = law.condition(
        observation, backend.array(np.ones(1)), noise=backend.array(np.array(-1.0))
    )
    assert posterior.status == Status.VIOLATED
    assert np.isnan(to_host_array(posterior.mean())).all()


@pytest.mark.parametrize("complex_", [False, True])
def test_divergence_on_an_equal_support(backend, complex_):
    b = factor_of_rank(6, 4, 2, complex_=complex_)
    change = np.random.default_rng(5).normal(size=(4, 3))
    other, shift = b @ change, b @ np.ones(4)
    first = Gaussian.from_low_rank(backend.array(b), rank=2)
    second = Gaussian.from_low_rank(backend.array(other), mean=backend.array(shift), rank=2)
    basis = np.linalg.svd(b, full_matrices=False)[0][:, :2].conj().T
    left, right = (basis @ x @ x.conj().T @ basis.conj().T for x in (b, other))
    moved = basis @ shift
    expected = (
        np.trace(np.linalg.solve(right, left)).real
        + np.vdot(moved, np.linalg.solve(right, moved)).real
        - 2
        + np.linalg.slogdet(right)[1]
        - np.linalg.slogdet(left)[1]
    ) * (1 if complex_ else 0.5)
    assert_ok_value(first.kl_divergence.results(second), expected, rtol=1e-10, atol=0)
    assert_ok_value(first.kl_divergence.results(first), 0.0, rtol=0, atol=1e-12)


def test_divergence_refuses_unequal_supports(backend):
    b = np.eye(5, 2)
    law = Gaussian.from_low_rank(backend.array(b))
    with pytest.raises(ValueError, match="equal affine supports"):
        law.kl_divergence(Gaussian.from_low_rank(backend.array(np.eye(5, 3))))
    with pytest.raises(ValueError, match="equal affine supports"):
        law.kl_divergence(Gaussian.from_covariance(stx.identity(5, dtype=np.float64)))
    for tilt in (1.0, 1e-4, 1e-12):
        turned = b.copy()
        turned[4, 1] = tilt
        for pair in ((b, turned), (turned, b)):
            first, second = (Gaussian.from_low_rank(backend.array(x)) for x in pair)
            answer = first.kl_divergence.results(second)
            assert answer.status == Status.VIOLATED
            assert np.isnan(to_host_array(answer.value))
            assert "equal affine supports" in answer.diagnostics.origin
    moved = Gaussian.from_low_rank(backend.array(b), mean=backend.array(np.ones(5)))
    assert law.kl_divergence.results(moved).status == Status.VIOLATED


def test_divergence_does_not_guess_about_ill_conditioned_supports():
    """Rotating this factor turns its span by about κ ε, which hides a tilt of that size."""
    with stx.use_backend("numpy"):
        rng = np.random.default_rng(3)
        basis, rotation = (np.linalg.qr(rng.normal(size=s))[0] for s in ((30, 4), (4, 4)))
        b = basis * np.geomspace(1, 1e-6, 4)
        answer = Gaussian.from_low_rank(b).kl_divergence.results(
            Gaussian.from_low_rank(b @ rotation)
        )
        assert answer.status == Status.UNRESOLVED
        assert np.isnan(answer.value)


def test_derivatives_with_repeated_singular_values(autodiff_backend):
    b = np.eye(5, 2) * 2.0
    coordinates, mean = autodiff_backend.array(np.array([0.3, -0.2])), np.ones(5)
    location = autodiff_backend.array(mean)

    def moving(x):
        # The event moves with the factor, so only the volume depends on B.
        return Gaussian.from_low_rank(x, mean=location).log_prob(location + x @ coordinates)

    start = autodiff_backend.array(b)
    assert_close(
        gradient(autodiff_backend, moving, start), -np.linalg.pinv(b).T, rtol=0, atol=1e-13
    )
    law = Gaussian.from_low_rank(start, mean=location)
    score = gradient(autodiff_backend, law.log_prob, location + start @ coordinates)
    assert_close(score, [-0.15, 0.1, 0, 0, 0], rtol=0, atol=1e-13)
    unit = Gaussian.from_low_rank(autodiff_backend.array(np.eye(5, 2)))

    def divergence(x):
        return Gaussian.from_low_rank(x).kl_divergence(unit)

    # KL = ½ (‖B‖² − 2 − log pdet(B Bᴴ)) has the gradient B − B⁺ᴴ.
    exact = b - np.linalg.pinv(b).T
    assert_close(gradient(autodiff_backend, divergence, start), exact, rtol=0, atol=1e-13)


def test_second_derivatives_are_refused():
    law = Gaussian.from_low_rank(jnp.asarray(factor_of_rank(5, 2, 2)))
    with pytest.raises(stx.Unsupported, match="second derivatives"):
        jax.hessian(law.log_prob)(jnp.zeros(5))


def test_derivatives_through_noisy_conditioning():
    redundant = jnp.asarray(factor_of_rank(5, 4, 2))
    h, y = jnp.asarray(np.random.default_rng(1).normal(size=(3, 5))), jnp.arange(3.0)

    def evaluate(t):
        # Every column scale keeps the rank and the support of the prior.
        law = Gaussian.from_low_rank(redundant * jnp.exp(t * jnp.arange(4.0)), rank=2)
        posterior = law.condition(stx.dense(h), y, noise=jnp.exp(t))
        return jnp.sum(posterior.mean() ** 2) + jnp.sum(posterior.variance())

    step = 1e-4
    finite = (evaluate(0.2 + step) - evaluate(0.2 - step)) / (2 * step)
    np.testing.assert_allclose(jax.jit(jax.grad(evaluate))(0.2), finite, rtol=1e-6)
    np.testing.assert_allclose(jax.jvp(evaluate, (0.2,), (1.0,))[1], finite, rtol=1e-6)


def test_the_mean_is_a_keyword():
    """Two 2-D arrays in the older (mean, factor) order must not be swapped silently."""
    with stx.use_backend("numpy"), pytest.raises(TypeError):
        Gaussian.from_low_rank(np.zeros((3, 2)), np.eye(3, 2))
