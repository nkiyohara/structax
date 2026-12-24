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


def test_a_large_mean_does_not_hide_an_event_outside_the_support(backend):
    """The tolerance follows x − μ, whatever the length of x and μ."""
    b, mean = np.eye(3, 1), np.array([1e16, 0.0, 0.0])
    x = mean + np.eye(3)[2]
    law = Gaussian.from_low_rank(backend.array(b), mean=backend.array(mean))
    moved = Gaussian.from_low_rank(backend.array(b), mean=backend.array(x))
    centered = Gaussian.from_low_rank(backend.array(b)).log_prob.results(backend.array(x - mean))
    for answer in (
        centered,
        law.log_prob.results(backend.array(x)),
        law.kl_divergence.results(moved),
        moved.kl_divergence.results(law),
    ):
        assert answer.status == Status.VIOLATED
        assert np.isnan(to_host_array(answer.value))
    along = law.log_prob.results(backend.array(mean + np.array([4.0, 0.0, 0.0])))
    assert_ok_value(along, -8 - 0.5 * np.log(2 * np.pi), rtol=1e-12, atol=0)


def test_rounding_of_a_large_mean_is_unresolved():
    """Storing μ + B z rounds each entry, which is neither membership nor a violation."""
    with stx.use_backend("numpy"):
        b = factor_of_rank(5, 2, 2)
        mean = 1e9 * np.arange(1.0, 6.0)
        law = Gaussian.from_low_rank(b, mean=mean)
        answer = law.log_prob.results(mean + b @ np.ones(2))
        assert answer.status == Status.UNRESOLVED
        assert np.isnan(answer.value)


def test_failed_events_have_nan_derivatives(autodiff_backend):
    """A zero gradient outside the support would read as a stationary point."""
    array = autodiff_backend.array
    b, mean = np.eye(3, 2), np.zeros(3)
    law = Gaussian.from_low_rank(array(b))
    inside, outside = np.array([1.0, 2.0, 0.0]), np.array([1.0, 2.0, 3.0])
    assert_close(gradient(autodiff_backend, law.log_prob, array(inside)), -inside, rtol=0, atol=0)
    for function, argument in (
        (law.log_prob, outside),
        (lambda m: Gaussian.from_low_rank(array(b), mean=m).log_prob(array(outside)), mean),
        (lambda f: Gaussian.from_low_rank(f).log_prob(array(outside)), b),
        (Gaussian.from_low_rank(array(np.zeros((3, 0)))).log_prob, outside),
    ):
        assert np.isnan(to_host_array(gradient(autodiff_backend, function, array(argument)))).all()

    # In a batch the failure stays with its own event, and a zero weight removes it.
    events, weights = array(np.stack([inside, outside], axis=1)), array(np.array([1.0, 0.0]))
    batch = to_host_array(gradient(autodiff_backend, lambda x: law.log_prob(x).sum(), events))
    np.testing.assert_array_equal(batch[:, 0], -inside)
    assert np.isnan(batch[:, 1]).all()

    def weighted(factor):
        return (weights * Gaussian.from_low_rank(factor).log_prob(events)).sum()

    factor_bar = gradient(autodiff_backend, weighted, array(b))
    assert_close(factor_bar, [[0, 2], [2, 3], [0, 0]], rtol=0, atol=1e-14)


def test_failed_events_have_nan_tangents():
    b = jnp.eye(3, 2)
    law = Gaussian.from_low_rank(b)
    events = jnp.array([[1.0, 1.0], [2.0, 2.0], [0.0, 3.0]])
    for evaluate in (law.log_prob, jax.jit(law.log_prob)):
        _, tangent = jax.jvp(evaluate, (events,), (jnp.ones((3, 2)),))
        np.testing.assert_array_equal(tangent, [-3.0, np.nan])
    point = Gaussian.from_low_rank(jnp.zeros((3, 0)))
    assert np.isnan(jax.jvp(point.log_prob, (jnp.ones(3),), (jnp.ones(3),))[1])


def test_divergence_between_unequal_supports_has_nan_derivatives():
    b, mean = jnp.eye(3, 2), jnp.zeros(3)
    tilted = b.at[2, 1].set(1.0)

    def divergence(factor, location, other):
        first = Gaussian.from_low_rank(factor, mean=location)
        return first.kl_divergence(Gaussian.from_low_rank(other))

    for arguments in ((b, mean, tilted), (b, jnp.ones(3), b)):
        gradients = jax.jit(jax.grad(divergence, argnums=(0, 1, 2)))(*arguments)
        assert all(np.isnan(g).all() for g in gradients)
        directions = tuple(jnp.ones_like(x) for x in arguments)
        assert np.isnan(jax.jvp(divergence, arguments, directions)[1])
    gradients = jax.grad(divergence, argnums=(0, 1, 2))(b, mean, b)
    for g in gradients:
        np.testing.assert_allclose(g, 0, atol=1e-14)


@pytest.mark.parametrize("rank", [1, 3])
def test_a_false_rank_promise_fails_every_query(backend, rank):
    b = factor_of_rank(5, 3, 2)
    law = Gaussian.from_low_rank(backend.array(b), rank=rank)
    assert law.mean.results().status != Status.OK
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
    assert posterior.rank == 0 and posterior.mean.results().status == Status.OK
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
        assert posterior.mean.results().status == Status.OK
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
    assert posterior.rank == rank
    assert (to_host_array(posterior.mean.results().status) == Status.OK).all()
    assert_close(posterior.mean(), expected, rtol=0, atol=1e-10)
    spread = stx.compute(stx.linalg.dense_entries(posterior.covariance), errors="raise")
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
    assert posterior.mean.results().status == Status.OK
    assert_close(posterior.mean(), b @ np.ones(9), rtol=0, atol=1e-5)
    assert posterior.log_prob.results(posterior.mean()).status == Status.OK


def observe(b, h, y, noise):
    law = Gaussian.from_low_rank(b)
    posterior = law.condition(stx.dense(h), y, noise=noise)
    mean, variance = posterior.mean.results(), posterior.variance.results()
    return mean.value, variance.value, mean.status, variance.status


@pytest.mark.parametrize("compiled", [False, True])
def test_nearly_exact_observations_keep_the_prior_variance(compiled):
    """The observation says nothing about x₁ − x₂, whose precision 1 is lost in 1 + 1e18."""
    arguments = np.eye(3, 2), np.array([[1.0, 1.0, 0.0]]), np.ones(1)
    evaluate = jax.jit(observe) if compiled else observe
    for noise in (1e-8, 1e-18):
        mean, variance, *statuses = evaluate(*arguments, noise)
        assert [int(s) for s in statuses] == [Status.OK, Status.OK]
        np.testing.assert_allclose(mean, [0.5, 0.5, 0], rtol=0, atol=1e-8)
        np.testing.assert_allclose(variance, [0.5, 0.5, 0], rtol=0, atol=1e-8)
    # At this noise the rounding of H B itself would be a resolved observation.
    mean, variance, *statuses = evaluate(*arguments, 1e-30)
    assert [int(s) for s in statuses] == [Status.UNRESOLVED, Status.UNRESOLVED]
    assert np.isnan(mean).all() and np.isnan(variance).all()


def test_rounded_observations_that_disagree_are_unresolved():
    """Two readings of one direction that differ move the mean along the free direction."""
    with stx.use_backend("numpy"):
        h, y = np.array([[0.1, 0.3, 0.0], [0.7, 2.1, 0.0]]), np.array([1.0, -1.0])
        b = np.eye(3, 2)
        mean, _, *statuses = observe(b, h, y, 1e-6)
        assert statuses == [Status.OK, Status.OK]
        np.testing.assert_allclose(mean[1], 3 * mean[0], rtol=1e-6)
        mean, variance, *statuses = observe(b, h, y, 1e-14)
        assert statuses == [Status.UNRESOLVED, Status.UNRESOLVED]
        assert np.isnan(mean).all() and np.isnan(variance).all()


CANCELLED = {
    "factor": (np.ones((3, 1)), [[2.0**56, 1.0, -(2.0**56)]], 1.0, np.zeros(3), 1.0),
    "precise factor": (np.ones((3, 1)), [[1e8, 1e-9, -1e8]], 1e-9, np.zeros(3), 1e-18),
    "mean": (np.eye(3)[:, 1:2], [[2.0**56, 1.0, -(2.0**56)]], 1.0, np.ones(3), 1.0),
    "product": (
        stx.dense(np.array([[2.0**56, 2.0**56], [0.0, 1.0]]))
        @ stx.dense(np.array([[1.0], [-1.0]])),
        [[1.0, 1.0]],
        1.0,
        np.zeros(2),
        1.0,
    ),
}


def cancelled(b, h, y, mean, noise):
    law = Gaussian.from_low_rank(b, mean=mean)
    return law.condition(stx.dense(h), y, noise=noise)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("case", CANCELLED)
def test_cancellation_in_an_observation_is_unresolved(case, compiled):
    """H B = 1 or H μ = 1 exactly, but the terms 2⁵⁶ − 2⁵⁶ absorb it in floating point."""
    b, h, y, mean, noise = CANCELLED[case]

    def evaluate(h, y, mean, noise):
        posterior = cancelled(b, h, y, mean, noise)
        answers = posterior.mean.results(), posterior.variance.results()
        return tuple((answer.value, answer.status) for answer in answers)

    evaluate = jax.jit(evaluate) if compiled else evaluate
    for value, status in evaluate(np.array(h), np.array([y]), mean, noise):
        assert status == Status.UNRESOLVED
        assert np.isnan(value).all()


def test_exact_zeros_do_not_count_as_cancellation(backend):
    """Large entries of H and μ that meet only zeros leave the posterior resolved."""
    h = np.array([[2.0**56, 1.0, 0.0]])
    for b, mean, expected, variance in (
        (np.eye(3)[:, 1:2], [0.0, 0.0, 2.0**56], [0, 0.5, 2.0**56], [0, 0.5, 0]),
        (np.eye(3)[:, 2:], [0.0, 0.0, 0.0], [0, 0, 0], [0, 0, 1]),
    ):
        posterior = cancelled(
            backend.array(b),
            backend.array(h),
            backend.array(np.ones(1)),
            backend.array(np.array(mean)),
            1.0,
        )
        assert_ok_value(posterior.mean.results(), expected, rtol=0, atol=1e-15)
        assert_ok_value(posterior.variance.results(), variance, rtol=0, atol=1e-15)
    # Here H B cancels exactly to zero, and its rounding error is far below the noise.
    balanced = cancelled(
        backend.array(np.ones((2, 1))),
        backend.array(np.array([[1.0, -1.0]])),
        backend.array(np.ones(1)),
        backend.array(np.zeros(2)),
        1.0,
    )
    assert_ok_value(balanced.mean.results(), [0, 0], rtol=0, atol=0)
    assert_ok_value(balanced.variance.results(), [1, 1], rtol=0, atol=0)


@pytest.mark.parametrize(
    "observation",
    [
        lambda h: stx.dense(h.T).H,
        lambda h: stx.sparse(h[0], np.zeros(3, int), np.arange(3), shape=(1, 3)),
        lambda h: stx.dense(np.ones((1, 3))) @ stx.diag(h[0]),
        lambda h: stx.dense(h * [1, 1, 0]) + stx.dense(h * [0, 0, 1]),
        lambda h: stx.linear(lambda x: h @ x, (1, 3), np.float64, adjoint=lambda y: h.T @ y),
    ],
    ids=["adjoint", "sparse", "product", "sum", "action"],
)
def test_structured_observations_report_cancellation(observation):
    with stx.use_backend("numpy"):
        for scale, expected in ((2.0**56, Status.UNRESOLVED), (2.0, Status.OK)):
            h = observation(np.array([[scale, 1.0, -scale]]))
            posterior = Gaussian.from_low_rank(np.ones((3, 1))).condition(h, np.ones(1), noise=1.0)
            answer = posterior.mean.results()
            assert answer.status == expected
            if expected == Status.OK:
                np.testing.assert_allclose(answer.value, np.full(3, 0.5), rtol=1e-14)


def posterior_moments(law, observation, y, noise):
    posterior = law.condition(observation, y, **noise)
    answers = posterior.mean.results(), posterior.variance.results()
    return tuple((answer.value, answer.status) for answer in answers)


def assert_moments(evaluate, arguments, expected, *, rtol=1e-13):
    """Compare both moments, or require that both are unresolved when None is expected."""
    for run in (evaluate, jax.jit(evaluate)):
        for index, (value, status) in enumerate(run(*arguments)):
            if expected is None:
                assert status == Status.UNRESOLVED
                assert np.isnan(value).all()
            else:
                assert status == Status.OK
                np.testing.assert_allclose(value, expected[index], rtol=rtol, atol=1e-15)


@pytest.mark.parametrize("wide", ["data", "noise", "factor", "mean", "observation", None])
@pytest.mark.parametrize("large", [2.0**24, 2.0])
@pytest.mark.parametrize("direction", ["factor", "mean"])
def test_each_product_is_bounded_in_its_own_precision(direction, large, wide):
    """Products are formed in the widest precision among the operands, and bounded in it.

    One double-precision operand resolves 2²⁴ + 1 − 2²⁴, which is zero in single.
    """
    b = np.ones((3, 1)) if direction == "factor" else np.eye(3)[:, 1:2]
    mean = np.zeros(3) if direction == "factor" else np.ones(3)
    values = {
        "factor": b,
        "mean": mean,
        "observation": np.array([[large, 1.0, -large]]),
        "data": np.ones(1),
        "noise": np.array(1.0),
    }
    arguments = tuple(
        value.astype(np.float64 if name == wide else np.float32) for name, value in values.items()
    )

    def evaluate(b, mean, h, y, noise):
        law = Gaussian.from_low_rank(b, mean=mean)
        return posterior_moments(law, stx.dense(h), y, {"noise": noise})

    moments = (
        (np.full(3, 0.5), np.full(3, 0.5)) if direction == "factor" else (np.ones(3), [0, 0.5, 0])
    )
    resolved = wide is not None or large == 2.0
    rtol = 1e-14 if wide is not None else 1e-6
    assert_moments(evaluate, arguments, moments if resolved else None, rtol=rtol)


@pytest.mark.parametrize("form", ["noise", "noise_precision"])
def test_a_single_precision_product_does_not_underflow(form):
    """H B = 2⁻¹⁶⁰ is zero in single precision, but its weighted square is one."""

    def evaluate(b, h, y, level):
        return posterior_moments(Gaussian.from_low_rank(b), stx.dense(h), y, {form: level})

    b = np.array([[2.0**-40], [0.0]], dtype=np.float32)
    h = np.array([[2.0**-120, 0.0]], dtype=np.float32)
    level = np.float64(2.0 ** (320 if form == "noise_precision" else -320))
    moments = [2.0**-41, 0], [2.0**-81, 0]
    for run in (evaluate, jax.jit(evaluate)):
        for (value, status), expected in zip(
            run(b, h, np.array([2.0**-160]), level), moments, strict=True
        ):
            assert status == Status.OK
            np.testing.assert_allclose(value, expected, rtol=1e-13, atol=0)


@pytest.mark.parametrize("nested", [False, True])
def test_a_factor_that_cancels_between_its_terms_is_unresolved(nested):
    """p + q − p is q, but 2⁵⁶ + 1 − 2⁵⁶ is zero."""

    def evaluate(p, q, h):
        b = stx.dense(p) + stx.dense(q) + stx.dense(-p)
        if nested:
            b = stx.dense(jnp.eye(2)) @ b @ stx.dense(jnp.eye(1))
        law = Gaussian.from_low_rank(b)
        return posterior_moments(law, stx.dense(h), np.ones(1), {"noise": 1.0})

    q = np.ones((2, 1))
    for h, moments in (([[1.0, 1.0]], ([0.4] * 2, [0.2] * 2)), ([[0.0, 1.0]], ([0.5] * 2,) * 2)):
        for large, expected in ((2.0**56, None), (2.0, moments)):
            assert_moments(evaluate, (np.array([[large], [0.0]]), q, np.array(h)), expected)


@pytest.mark.parametrize("form", ["entries", "sum", "covariance", "inverse"])
def test_noise_that_cancels_is_unresolved(form):
    """W = C (1, −1)ᵀ(1, −1) + I / 8 sees H B = (1.1, 1.1)ᵀ only through I / 8.

    Its inverse R is nearly singular along (1, −1)ᵀ instead, and determines that product.
    """

    def evaluate(scale, b, h, y):
        pair, eye = jnp.array([[1.0, -1.0], [-1.0, 1.0]]), jnp.eye(2)
        covariance = 8 * eye - 8 * scale / (2 * scale + 0.125) * pair
        noise = {
            "entries": lambda: {
                "noise_precision": stx.dense(scale * pair + eye / 8, stx.positive_definite)
            },
            "sum": lambda: {
                "noise_precision": stx.assume(
                    stx.dense(scale * pair) + stx.dense(eye / 8), stx.positive_definite
                )
            },
            "covariance": lambda: {"noise": stx.dense(covariance, stx.positive_definite)},
            "inverse": lambda: {
                "noise_precision": stx.inv(stx.dense(covariance, stx.positive_definite))
            },
        }[form]()
        return posterior_moments(Gaussian.from_low_rank(b), stx.dense(h), y, noise)

    b, h = np.eye(2, 1), np.array([[1.1, 0.0], [1.1, 0.0]])
    moments = [0.275 / 1.3025, 0], [1 / 1.3025, 0]
    opposed, entrywise = h * [[1.0], [-1.0]], form in ("entries", "sum")
    expected = None if entrywise else moments
    assert_moments(evaluate, (1e14, b, h, np.ones(2)), expected, rtol=1e-12)
    assert_moments(evaluate, (3.0, b, h, np.ones(2)), moments, rtol=1e-12)
    if not entrywise:
        assert_moments(evaluate, (1e10, b, opposed, np.array([1.0, -1.0])), None)
    # Along (1, −1)ᵀ this W is large and nothing cancels.
    square = 1.21 * (4e6 + 0.25)
    moments = [1.1 * (4e6 + 0.25) / (1 + square), 0], [1 / (1 + square), 0]
    assert_moments(evaluate, (1e6, b, opposed, np.array([1.0, -1.0])), moments, rtol=1e-8)


def test_a_nan_observation_fails_only_its_own_channel(backend):
    law = Gaussian.from_low_rank(backend.array(np.ones((3, 1))))
    y = backend.array(np.array([[1.0, np.nan, 2.0]]))
    posterior = law.condition(stx.dense(backend.array(np.ones((1, 3)))), y, noise=1.0)
    answer = posterior.mean.results()
    assert to_host_array(answer.status).tolist() == [Status.OK, Status.UNRESOLVED, Status.OK]
    expected = np.tile([0.3, np.nan, 0.6], (3, 1))
    np.testing.assert_allclose(to_host_array(answer.value), expected, rtol=1e-14)


IMAGES = [None, np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])]


@pytest.mark.parametrize("image", IMAGES, ids=["direct", "pushforward"])
@pytest.mark.parametrize("compiled", [False, True])
def test_a_failed_channel_has_nan_derivatives(compiled, image):
    h, y = stx.dense(jnp.ones((1, 3))), jnp.array([[1.0, jnp.nan, 2.0]])

    def mean(y):
        law = Gaussian.from_low_rank(jnp.ones((3, 1))).condition(h, y, noise=1.0)
        return (law if image is None else law.pushforward(stx.dense(image))).mean()

    wrap = jax.jit if compiled else lambda function: function
    slope = 0.3 * (np.ones(3) if image is None else image.sum(axis=1))
    total = wrap(jax.grad(lambda y: mean(y).sum()))(y)
    np.testing.assert_allclose(total, [[slope.sum(), np.nan, slope.sum()]], rtol=1e-13)
    tangent = wrap(lambda y: jax.jvp(mean, (y,), (jnp.ones_like(y),))[1])(y)
    np.testing.assert_allclose(tangent, slope[:, None] * [1, np.nan, 1], rtol=1e-13)
    # A failed channel that does not enter the objective leaves its gradient at zero.
    partial = wrap(jax.grad(lambda y: mean(y)[:, 0].sum()))(y)
    np.testing.assert_allclose(partial, [[slope.sum(), 0, 0]], rtol=1e-13)


@pytest.mark.parametrize("prior", ["support", "covariance", "precision"])
@pytest.mark.parametrize("channels", [2, 3])
def test_variance_does_not_read_channels_as_coordinates(backend, channels, prior):
    """Two or three channels must not be matched to two or three coordinates."""
    eye = stx.dense(backend.array(np.eye(3)), stx.positive_definite)
    law = {
        "support": lambda: Gaussian.from_low_rank(backend.array(np.ones((3, 1)))),
        "covariance": lambda: Gaussian.from_covariance(eye),
        "precision": lambda: Gaussian.from_precision(eye),
    }[prior]()
    h, image = (stx.dense(backend.array(x)) for x in (np.ones((1, 3)), np.eye(2, 3)))
    expected = 0.1 if prior == "support" else 0.75
    for data in ([1.0, 3.0, 2.0], [1.0, np.nan, 2.0]):
        y = backend.array(np.array([data[:channels]]))
        posterior = law.condition(h, y, noise=1.0)
        for model, size in ((posterior, 3), (posterior.pushforward(image), 2)):
            answer = model.variance.results()
            assert answer.status.shape == ()
            if np.isnan(data[1]):
                # As for `covariance`, one failed channel fails the law they share.
                assert answer.status == Status.UNRESOLVED
                assert np.isnan(to_host_array(answer.value)).all()
            else:
                assert_ok_value(answer, np.full(size, expected), rtol=1e-13, atol=0)
            failed = np.isnan(data[:channels])
            assert (to_host_array(model.mean.results().status) != 0).tolist() == failed.tolist()


@pytest.mark.parametrize("scale", [1.0, 1.0 + 1.0j], ids=["real", "complex"])
@pytest.mark.parametrize("compiled", [False, True])
def test_a_failed_channel_stays_alone_when_conditioning_again(compiled, scale):
    h, data = stx.dense(jnp.ones((1, 3))), scale * jnp.array([[1.0, jnp.nan, 2.0]])
    factor = jnp.ones((3, 1), dtype=data.dtype)

    def results(y):
        first = Gaussian.from_low_rank(factor).condition(h, y, noise=1.0)
        answer = first.condition(h, scale * jnp.ones((1, 3)), noise=1.0).mean.results()
        return answer.value, answer.status

    wrap = jax.jit if compiled else lambda function: function
    value, status = wrap(results)(data)
    assert status.tolist() == [Status.OK, Status.UNRESOLVED, Status.OK]
    expected = np.array([[6, np.nan, 9]]) / 19
    np.testing.assert_allclose(value[:, ::2], scale * np.repeat(expected, 3, 0)[:, ::2], rtol=1e-13)
    assert np.isnan(value[:, 1]).all()
    # Every entry of the mean has the slope 3 / 19 in its own column of y.
    gradient = wrap(jax.grad(lambda y: results(y)[0].real.sum()))(data)
    np.testing.assert_allclose(gradient[:, ::2], np.full((1, 2), 9 / 19), rtol=1e-13)
    assert np.isnan(gradient[0, 1])
    tangent = wrap(lambda y: jax.jvp(lambda y: results(y)[0], (y,), (jnp.ones_like(y),))[1])(data)
    np.testing.assert_allclose(tangent[:, ::2], np.full((3, 2), 3 / 19), rtol=1e-13)
    assert np.isnan(tangent[:, 1]).all()


@pytest.mark.parametrize("dtype, large", [(np.float32, 2.0**121), (np.float64, 2.0**1000)])
@pytest.mark.parametrize("structure", ["dense", "sparse", "product", "sum", "action"])
@pytest.mark.parametrize("place", ["mean", "factor"])
def test_an_unobserved_entry_does_not_fail_a_posterior(backend, dtype, large, structure, place):
    """The largest numbers are far from underflow, and H does not read them."""
    h, eye = backend.array(np.eye(1, 3, dtype=dtype)), backend.array(np.eye(3, dtype=dtype))
    first = backend.array(np.zeros(1, int))
    observation = {
        "dense": lambda: stx.dense(h),
        "sparse": lambda: stx.sparse(h[0, :1], first, first, shape=(1, 3)),
        "product": lambda: stx.dense(h) @ stx.dense(eye),
        "sum": lambda: stx.dense(h) + stx.dense(h),
        "action": lambda: stx.linear(lambda x: h @ x, (1, 3), h.dtype, adjoint=lambda y: h.T @ y),
    }[structure]()
    b, mean = np.eye(3, 1, dtype=dtype), np.zeros((3, 2), dtype=dtype)
    (mean if place == "mean" else b)[1, -1] = large
    law = Gaussian.from_low_rank(backend.array(b), mean=backend.array(mean))
    y = backend.array(np.ones((1, 2), dtype=dtype))
    answer = law.condition(observation, y, noise=1.0).mean.results()
    # The sum observes 2 x₀ and the others observe x₀.
    slope = 0.4 if structure == "sum" else 0.5
    assert to_host_array(answer.status).tolist() == [Status.OK, Status.OK]
    np.testing.assert_allclose(to_host_array(answer.value), mean + slope * b, rtol=1e-6)


@pytest.mark.parametrize("place", ["mean", "factor"])
def test_a_large_entry_that_is_scaled_down_is_resolved(backend, place):
    """2⁻¹²¹ · 2¹²¹ is exact, so the size of its factors does not enter the bound."""
    large = np.float32(2.0**121)
    b, mean = np.array([[1], [0]], np.float32), np.array([0, large], np.float32)
    h, y = np.array([[1, 1 / large]], np.float32), np.array([2], np.float32)
    if place == "factor":
        b, mean = np.array([[0], [large]], np.float32), np.zeros(2, np.float32)
    law = Gaussian.from_low_rank(backend.array(b), mean=backend.array(mean))
    posterior = law.condition(stx.dense(backend.array(h)), backend.array(y), noise=1.0)
    expected = [0.5, large] if place == "mean" else [0, large]
    assert_ok_value(posterior.mean.results(), expected, rtol=1e-6, atol=0)


@pytest.mark.parametrize("split", ["observation", "factor"])
def test_a_partial_product_that_underflows_is_unresolved(backend, split):
    """2¹²⁰ · 2⁻⁸⁰ · 2⁻⁸⁰ · 2⁴⁰ is one, but 2⁻¹⁶⁰ is zero in single precision."""
    large, tiny, rest = (
        stx.dense(backend.array(np.array([[2.0**power]], dtype=np.float32)))
        for power in (120, -80, 40)
    )
    observation, factor = {
        "observation": (large @ tiny @ tiny, rest),
        "factor": (large, tiny @ tiny @ rest),
    }[split]
    one = backend.array(np.ones(1, dtype=np.float32))
    answer = Gaussian.from_low_rank(factor).condition(observation, one, noise=1.0).mean.results()
    assert answer.status == Status.UNRESOLVED
    assert np.isnan(to_host_array(answer.value)).all()


def test_cancellation_fails_one_channel_with_nan_derivatives():
    b, h = jnp.eye(3)[:, 1:2], jnp.array([[2.0**56, 1.0, -(2.0**56)]])
    y, mean = jnp.ones((1, 2)), jnp.array([[0.0, 1.0], [1.0, 1.0], [0.0, 1.0]])

    def evaluate(y, mean):
        return cancelled(b, h, y, mean, 1.0).mean()

    def results(y, mean):
        answer = cancelled(b, h, y, mean, 1.0).mean.results()
        return answer.value, answer.status

    for run in (results, jax.jit(results)):
        value, status = run(y, mean)
        assert status.tolist() == [Status.OK, Status.UNRESOLVED]
        np.testing.assert_allclose(value, [[0, np.nan], [1, np.nan], [0, np.nan]], atol=1e-15)
    y_bar, mean_bar = jax.grad(lambda *x: evaluate(*x).sum(), argnums=(0, 1))(y, mean)
    np.testing.assert_allclose(y_bar, [[0.5, np.nan]], rtol=1e-14)
    assert np.isfinite(mean_bar[:, 0]).all() and np.isnan(mean_bar[:, 1]).all()
    _, tangent = jax.jvp(evaluate, (y, mean), (jnp.ones((1, 2)), jnp.zeros((3, 2))))
    np.testing.assert_allclose(tangent, [[0, np.nan], [0.5, np.nan], [0, np.nan]], atol=1e-15)

    def spread(factor):
        return cancelled(factor, h, y[:, 0], jnp.zeros(3), 1.0).variance().sum()

    assert np.isnan(jax.grad(spread)(jnp.ones((3, 1)))).all()
    assert np.isnan(jax.jvp(spread, (jnp.ones((3, 1)),), (jnp.ones((3, 1)),))[1])


def test_invalid_noise_reaches_the_posterior(backend):
    law = Gaussian.from_low_rank(backend.array(factor_of_rank(4, 2, 2)))
    observation = stx.dense(backend.array(np.ones((1, 4))))
    posterior = law.condition(
        observation, backend.array(np.ones(1)), noise=backend.array(np.array(-1.0))
    )
    assert posterior.mean.results().status == Status.VIOLATED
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


def test_divergence_refuses_a_small_tilt_in_single_precision(backend):
    """An allowance of 8 n ε = 1.2e-4 would take these supports for equal."""
    b = np.eye(128, 2, dtype=np.float32)
    turned = b.copy()
    turned[-1, 1] = 1e-4
    first, second = (Gaussian.from_low_rank(backend.array(x)) for x in (b, turned))
    for left, right in ((first, second), (second, first)):
        answer = left.kl_divergence.results(right)
        assert answer.status == Status.VIOLATED
        assert np.isnan(to_host_array(answer.value))
    event = turned @ np.ones(2, dtype=np.float32)
    assert first.log_prob.results(backend.array(event)).status == Status.VIOLATED
    assert second.log_prob.results(backend.array(event)).status == Status.OK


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
