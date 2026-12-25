"""The numerical status of conditioning follows the posterior operator."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax import Status
from structax.distributions import Gaussian
from structax.operators import Guarded


def to_host_array(value):
    """A NumPy copy of a NumPy, JAX or Torch array."""
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def assert_close(actual, expected, *, rtol, atol):
    np.testing.assert_allclose(to_host_array(actual), expected, rtol=rtol, atol=atol)


def assert_ok_value(result, expected, *, rtol, atol):
    assert np.all(to_host_array(result.status) == Status.OK), result.status
    assert_close(result.value, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("invalid", ["prior", "noise", "noise_precision"])
def test_noisy_conditioning_covariance_carries_parameter_failures(invalid):
    with stx.use_backend("numpy"):
        variances = np.array([-2.0, 3.0] if invalid == "prior" else [2.0, 3.0])
        prior = Gaussian.from_covariance(stx.diag(variances))
        observation = stx.dense(np.array([[1.0, 0.0]]))
        options = (
            {"noise_precision": np.array(-1.0)}
            if invalid == "noise_precision"
            else {"noise": np.array(-1.0 if invalid == "noise" else 1.0)}
        )
        posterior = prior.condition(observation, np.array([0.5]), **options)
        answer = stx.results(stx.linalg.dense_entries(posterior.covariance))
        assert posterior.mean.results().status == stx.Status.VIOLATED
        assert answer.status == stx.Status.VIOLATED
        assert np.isnan(answer.value).all()


def test_factored_prior_returns_a_guarded_posterior_covariance():
    with stx.use_backend("numpy"):
        matrix = np.array([[3.0, 1.0], [1.0, 2.0]])
        prior = Gaussian.from_covariance(stx.dense(matrix, stx.positive_definite)).factor()
        design = np.array([[1.0, 0.0]])
        posterior = prior.condition(stx.dense(design), np.array([2.0]), noise=1.0)
        assert isinstance(posterior.operator, Guarded)
        answer = stx.compute(stx.linalg.dense_entries(posterior.covariance))
        np.testing.assert_allclose(answer, np.linalg.inv(np.linalg.inv(matrix) + design.T @ design))


def combination(noise, y=1.0):
    """The posterior of a unit prior on R² that observes x₁ + x₂ = y with this noise."""
    h = np.ones(2)
    return h * y / (2 + noise), np.eye(2) - np.outer(h, h) / (2 + noise)


def observe_combination(array, noise, y=np.ones(1), prior=None):
    prior = Gaussian.from_covariance(stx.dense(array(np.eye(2)))) if prior is None else prior
    return prior.condition(stx.dense(array(np.ones((1, 2)))), array(y), noise=noise)


def answers(law, event):
    return (
        law.mean.results(),
        law.variance.results(),
        law.log_prob.results(event),
        law.sample.results(0),
        stx.results(stx.linalg.dense_entries(law.covariance)),
    )


@pytest.mark.parametrize("noise", [1.0, 1e-3, 1e-6, 1e-8])
def test_an_observed_combination_keeps_the_prior_along_its_free_direction(backend, noise):
    """Below the resolution limit, x₁ − x₂ keeps its prior variance 2 and each marginal 1/2."""
    posterior = observe_combination(backend.array, noise)
    mean, covariance = combination(noise)
    # Rounding 1 + 1/noise changes the variance by about ε / noise relative to itself.
    rtol = 1e-14 + 10 * np.finfo(float).eps / noise
    assert_ok_value(posterior.mean.results(), mean, rtol=rtol, atol=0)
    assert_ok_value(posterior.variance.results(), np.diag(covariance), rtol=rtol, atol=0)
    assert_ok_value(
        stx.results(stx.linalg.dense_entries(posterior.covariance)), covariance, rtol=rtol, atol=0
    )
    event = backend.array(np.array([0.3, 0.2]))
    for answer in answers(posterior, event)[2:4]:
        assert answer.status == Status.OK


@pytest.mark.parametrize("compiled", [False, True])
def test_a_precise_observation_of_a_combination_is_unresolved(compiled):
    """Forming 1 + 1e18 loses the prior precision of x₁ − x₂, so no answer can be checked.

    Issue #120: each marginal variance, which tends to 1/2, came back as 1/128 with status OK.
    """

    def evaluate(noise):
        return answers(observe_combination(jnp.asarray, noise), jnp.zeros(2))

    run = jax.jit(evaluate) if compiled else evaluate
    for noise in (1e-10, 1e-14, 1e-18):
        for answer in run(noise):
            assert int(np.max(to_host_array(answer.status))) == Status.UNRESOLVED
            assert np.isnan(to_host_array(answer.value)).all()


def test_each_channel_of_a_precise_observation_is_unresolved():
    channels = np.array([[1.0, -2.0, 0.5]])
    for noise, status in ((1e-3, Status.OK), (1e-18, Status.UNRESOLVED)):
        mean = observe_combination(jnp.asarray, noise, channels).mean.results()
        assert to_host_array(mean.status).tolist() == [status] * 3
        if status == Status.OK:
            expected = np.ones((2, 1)) * channels / (2 + noise)
            assert_close(mean.value, expected, rtol=1e-12, atol=0)
        else:
            assert np.isnan(to_host_array(mean.value)).all()


def structured(array):
    rng = np.random.default_rng(0)
    left, right, factor = rng.normal(size=(2, 2)), rng.normal(size=(2, 2)), rng.normal(size=(4, 2))
    off = array(np.full(3, 0.4))
    return {
        "dense": stx.dense(array(np.eye(4) + factor @ factor.T), stx.positive_definite),
        "diagonal": stx.diag(array(np.array([1.0, 2.0, 3.0, 4.0]))),
        "banded": stx.assume(
            stx.banded((off, array(np.full(4, 2.0)), off), (-1, 0, 1)), stx.positive_definite
        ),
        "kronecker": stx.kron(
            stx.dense(array(left @ left.T + np.eye(2)), stx.positive_definite),
            stx.dense(array(right @ right.T + np.eye(2)), stx.positive_definite),
        ),
        "low rank": stx.diag(array(np.full(4, 0.5))) + stx.low_rank(array(factor)),
    }


@pytest.mark.parametrize("structure", ["dense", "diagonal", "banded", "kronecker", "low rank"])
def test_structured_priors_refuse_only_a_precise_observation(backend, structure):
    covariance = structured(backend.array)[structure]
    matrix = to_host_array(stx.compute(stx.linalg.dense_entries(covariance)))
    design = np.array([[1.0, 1.0, 0.0, 0.0], [0.5, -1.0, 2.0, 1.0]])
    y = backend.array(np.array([0.4, -1.0]))
    prior = Gaussian.from_covariance(covariance)
    for noise in (1.0, 1e-3, 1e-6):
        posterior = prior.condition(stx.dense(backend.array(design)), y, noise=noise)
        expected = np.linalg.inv(np.linalg.inv(matrix) + design.T @ design / noise)
        assert_ok_value(posterior.variance.results(), np.diag(expected), rtol=1e-8, atol=0)
    posterior = prior.condition(stx.dense(backend.array(design)), y, noise=1e-18)
    # A factorization that breaks down in the rounded precision reports VIOLATED instead.
    for answer in (posterior.mean.results(), posterior.variance.results()):
        assert int(np.max(to_host_array(answer.status))) != Status.OK
        assert np.isnan(to_host_array(answer.value)).all()


@pytest.mark.parametrize("dtype", [np.float32, np.complex128])
def test_the_resolution_limit_follows_the_working_precision(dtype):
    """Half of the digits of a float32 posterior survive noise 1e-2 but not 1e-6."""
    with stx.use_backend("numpy"):
        array = lambda value: np.asarray(value, dtype=dtype)  # noqa: E731
        scale = 1 + 1j if np.dtype(dtype).kind == "c" else 1
        precise = 1e-6 if dtype == np.float32 else 1e-18
        tolerance = 1e-4 if dtype == np.float32 else 1e-12
        healthy = observe_combination(array, 1e-2, scale * np.ones(1))
        mean, covariance = combination(1e-2, scale)
        assert_ok_value(healthy.mean.results(), mean, rtol=tolerance, atol=0)
        assert_ok_value(healthy.variance.results(), np.diag(covariance), rtol=tolerance, atol=0)
        unresolved = observe_combination(array, precise, scale * np.ones(1))
        for answer in (unresolved.mean.results(), unresolved.variance.results()):
            assert answer.status == Status.UNRESOLVED
            assert np.isnan(answer.value).all()


def gradient(backend, function, argument):
    if backend.name == "jax":
        return jax.grad(function)(argument)
    import torch

    return torch.func.grad(function)(argument)


def posterior_of(array, form, y, noise):
    """The posterior of `observe_combination`, by conditioning a dense or a factored prior,
    or by updating its dense precision state."""
    noise = stx.positive_scalar(noise)
    prior = Gaussian.from_covariance(stx.dense(array(np.eye(2))))
    if form == "precision update":
        state = prior.online()
        return state.condition(stx.dense(array(np.ones((1, 2)))), y, noise=noise)
    return observe_combination(array, noise, y, prior.factor() if form == "factored" else prior)


def posterior_mean(form, y, noise):
    return posterior_of(jnp.asarray, form, y, noise).mean()


def posterior_density(form, x, noise):
    return posterior_of(jnp.asarray, form, jnp.ones(1), noise).log_prob(x)


@pytest.mark.parametrize("form", ["condition", "factored", "precision update"])
def test_an_unresolved_posterior_has_nan_derivatives(autodiff_backend, form):
    """A zero derivative of a refused posterior would read as a stationary point.

    A dense precision state once stored the refusal only as a status, and a density gave
    no NaN to its events, so these derivatives came back as zero.
    """
    array = autodiff_backend.array
    event = array(np.array([0.3, 0.2]))
    queries = {
        "mean": lambda law: law.mean().sum(),
        "variance": lambda law: law.variance().sum(),
        "log_prob": lambda law: law.log_prob(event),
        "sample": lambda law: law.sample(autodiff_backend.key(0)).sum(),
    }

    law = partial(posterior_of, array, form)
    for noise in (1e-3, 1e-10, 1e-18):
        level, y = array(np.array(noise)), array(np.ones(1))
        for name, query in queries.items():
            derivatives = (
                gradient(autodiff_backend, lambda y: query(law(y, level)), y),
                gradient(autodiff_backend, lambda noise: query(law(y, noise)), level),
            )
            for derivative in map(to_host_array, derivatives):
                assert np.isfinite(derivative).all() == (noise == 1e-3), name
        density = gradient(autodiff_backend, lambda x: law(y, level).log_prob(x), event)
        assert np.isfinite(to_host_array(density)).all() == (noise == 1e-3)
    slope = gradient(autodiff_backend, lambda y: law(y, array(np.array(1e-3))).mean().sum(), y)
    assert_close(slope, [2 / (2 + 1e-3)], rtol=1e-12, atol=0)
    score = gradient(autodiff_backend, lambda x: law(y, array(np.array(1e-3))).log_prob(x), event)
    assert_close(score, density_gradient(1e-3, np.array([0.3, 0.2])), rtol=1e-12, atol=0)


def density_gradient(noise, event):
    """−P (x − μ) for the posterior precision P = I + 1 1ᵀ / noise of `combination`."""
    mean, _ = combination(noise)
    return -(np.eye(2) + np.ones((2, 2)) / noise) @ (event - mean)


@pytest.mark.parametrize("form", ["condition", "factored", "precision update"])
@pytest.mark.parametrize("compiled", [False, True])
def test_an_unresolved_posterior_has_nan_tangents(compiled, form):
    mean, density = partial(posterior_mean, form), partial(posterior_density, form)
    wrap = jax.jit if compiled else lambda function: function
    y, event = jnp.ones(1), jnp.array([0.3, 0.2])
    for noise in (1e-3, 1e-18):
        tangent = wrap(lambda y: jax.jvp(lambda y: mean(y, noise), (y,), (jnp.ones(1),))[1])(y)
        batched = wrap(jax.vmap(jax.grad(lambda y: mean(y, noise).sum())))(jnp.ones((2, 1)))
        change = wrap(lambda x: jax.jvp(lambda x: density(x, noise), (x,), (jnp.ones(2),))[1])
        score = wrap(jax.grad(lambda x: density(x, noise)))(event)
        if noise == 1e-3:
            assert_close(tangent, np.full(2, 1 / (2 + noise)), rtol=1e-12, atol=0)
            assert_close(batched, np.full((2, 1), 2 / (2 + noise)), rtol=1e-12, atol=0)
            expected = density_gradient(noise, np.asarray(event))
            assert_close(score, expected, rtol=1e-12, atol=0)
            assert_close(change(event), expected.sum(), rtol=1e-12, atol=0)
        else:
            assert np.isnan(tangent).all() and np.isnan(batched).all()
            assert np.isnan(score).all() and np.isnan(change(event))


def test_a_precise_precision_update_is_unresolved():
    state = Gaussian.from_covariance(stx.dense(jnp.eye(2))).online()

    @jax.jit
    def update(noise):
        updated = state.condition(
            stx.dense(jnp.ones((1, 2))), jnp.ones(1), noise=stx.positive_scalar(noise)
        )
        # PyTreeDef comes from the compiled jaxlib extension, which has no stub for mypy.
        assert jax.tree.structure(updated) == jax.tree.structure(state)  # type: ignore[operator]
        return updated.mean.results()

    assert_ok_value(update(jnp.array(1e-3)), combination(1e-3)[0], rtol=1e-12, atol=0)
    answer = update(jnp.array(1e-18))
    assert answer.status == Status.UNRESOLVED and np.isnan(answer.value).all()


SCALES = [
    # The precision, the prior scale a, the noise r relative to a, and whether r is precise.
    (np.float64, 2.0**550, 1e-18, True),
    (np.float64, 2.0**550, 1.0, False),
    (np.float64, 1e-160, 1e-18, True),
    (np.float64, 1e-160, 1.0, False),
    (np.float32, 2.0**80, 1e-7, True),
    (np.float32, 2.0**80, 1.0, False),
    (np.float32, 1e-20, 1e-7, True),
    (np.float32, 1e-20, 1.0, False),
]


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize(("dtype", "scale", "noise", "precise"), SCALES)
def test_the_resolution_limit_does_not_depend_on_the_scale(dtype, scale, noise, precise, verify):
    """The prior a I observed through H / a with noise r / a is the unit problem in x / √a.

    Squaring H before weighting it underflowed at a = 2⁵⁵⁰, which passed the variance
    a / 128 instead of a / 2, and overflowed at a = 1e-20, which refused a 2/3.
    """
    with stx.use_backend("numpy"):
        array = lambda value: np.asarray(value, dtype=dtype)  # noqa: E731
        prior = Gaussian.from_covariance(
            stx.dense(array(scale * np.eye(2))), verify_residuals=verify
        )
        observation = stx.dense(array(np.ones((1, 2)) / scale))
        posterior = prior.condition(observation, array(np.zeros(1)), noise=array(noise / scale))
        variance = posterior.variance.results()
        if precise:
            assert variance.status == Status.UNRESOLVED and np.isnan(variance.value).all()
        else:
            expected = scale * np.diag(combination(noise)[1])
            rtol = 1e-5 if dtype == np.float32 else 1e-12
            assert_ok_value(variance, expected, rtol=rtol, atol=0)


@pytest.mark.parametrize(
    ("dtype", "scale"),
    [(np.float64, 2.0**550), (np.float64, 1e-160), (np.float32, 2.0**80), (np.float32, 1e-20)],
)
def test_an_observed_precision_is_weighted_before_it_is_squared(dtype, scale):
    """diag(Hᴴ W H) = 1 / a for H = 1 / a and W = a, although H ∘ H is out of range."""
    with stx.use_backend("numpy"):
        design = stx.dense(np.full((1, 2), 1 / scale, dtype=dtype))
        weight = stx.diag(np.full(1, scale, dtype=dtype), stx.positive_definite)
        observed = stx.results(stx.diagonal(design.H @ weight @ design))
        rtol = 4 * np.finfo(dtype).eps
        assert_ok_value(observed, np.full(2, 1 / scale), rtol=rtol, atol=0)


def sandwiches(kind, scale, dtype):
    """diag(X D Y) with pairwise products out of range, as factors and its diagonal.

    The Gram sandwich Hᴴ diag(a) H, with no X of its own, has H = (1 + i) / a when
    complex. The others weight a large X and a small Y, or a small X and a large Y, with
    an imaginary Y when complex.
    """
    complex_ = np.dtype(dtype).kind == "c"
    ones, unit, entry = np.ones((2, 2)), 1j if complex_ else 1.0, 1 + 1j if complex_ else 1.0
    if kind == "gram":
        h = np.full((1, 2), entry / scale)
        return None, np.array([scale]), h, np.full(2, abs(entry) ** 2 / scale)
    if kind == "large first":
        return scale * ones, np.array([1 / scale, 0]), unit * ones / scale, np.full(2, unit / scale)
    return ones / scale, np.array([scale, 0]), unit * scale * ones, np.full(2, unit * scale)


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("kind", ["gram", "large first", "small first"])
@pytest.mark.parametrize(
    ("dtype", "scale"),
    [
        (np.float32, 2.0**80),
        (np.float64, 2.0**550),
        (np.complex64, 2.0**80),
        (np.complex128, 2.0**550),
    ],
)
def test_a_sandwich_diagonal_has_every_term_at_any_scale(backend, dtype, scale, kind, verify):
    """Each term Xᵢₖ dₖ Yₖᵢ is formed from mantissas and exponents, never from a pair.

    Weighting Y first gave m J diag(1/m, 0) J / m the diagonal zero with status OK, and
    J / m diag(m, 0) m J an overflow refused as UNRESOLVED.
    """
    left, weights, right, expected = sandwiches(kind, scale, dtype)

    def diagonal(left, weights, right):
        first = stx.dense(right).H if left is None else stx.dense(left)
        product = first @ stx.diag(weights) @ stx.dense(right)
        return stx.results(stx.diagonal(product), verify_residuals=verify)

    arrays = [
        None if a is None else backend.array(np.asarray(a, dtype=dtype))
        for a in (left, weights, right)
    ]
    runs = [diagonal] + ([jax.jit(diagonal)] if backend.name == "jax" else [])
    for run in runs:
        assert_ok_value(run(*arrays), expected, rtol=8 * np.finfo(dtype).eps, atol=0)


def test_a_sandwich_diagonal_differentiates_at_any_scale(autodiff_backend):
    """The derivative of Σᵢ (Hᴴ diag(w) H)ᵢᵢ = Σ wₖ |Hₖᵢ|² is 2 w H, where H ∘ H underflows."""
    scale = 2.0**550
    h = np.array([[1.0, -2.0, 0.5], [3.0, 0.25, -1.0]]) / scale
    w = np.array([2.0, 0.5]) * scale

    def total(h):
        design = stx.dense(h)
        weight = stx.diag(autodiff_backend.array(w), stx.positive_definite)
        return stx.compute(stx.diagonal(design.H @ weight @ design)).sum()

    slope = gradient(autodiff_backend, total, autodiff_backend.array(h))
    assert_close(slope, 2 * w[:, None] * h, rtol=1e-14, atol=0)


@pytest.mark.parametrize(
    ("dtype", "scale", "noise", "precise"),
    [
        (np.float64, 2.0**550, 1e-18, True),
        (np.float64, 1e-160, 1.0, False),
        (np.float32, 2.0**80, 1e-7, True),
        (np.float32, 1e-20, 1.0, False),
    ],
)
def test_every_backend_decides_the_resolution_at_any_scale(backend, dtype, scale, noise, precise):
    """The scaled unit problem of `test_the_resolution_limit_does_not_depend_on_the_scale`."""
    array = lambda value: backend.array(np.asarray(value, dtype=dtype))  # noqa: E731
    prior = Gaussian.from_covariance(stx.dense(array(scale * np.eye(2))))
    observation = stx.dense(array(np.ones((1, 2)) / scale))
    posterior = prior.condition(observation, array(np.zeros(1)), noise=array(noise / scale))
    variance = posterior.variance.results()
    if precise:
        # A factorization that breaks down in the rounded precision reports VIOLATED instead.
        assert int(np.max(to_host_array(variance.status))) != Status.OK
        assert np.isnan(to_host_array(variance.value)).all()
    else:
        expected = scale * np.diag(combination(noise)[1])
        rtol = 1e-5 if dtype == np.float32 else 1e-12
        assert_ok_value(variance, expected, rtol=rtol, atol=0)


@pytest.mark.parametrize("method", [stx.methods.XDiag(8), stx.methods.Hutchinson(8)])
def test_the_resolution_check_is_exact_under_a_stochastic_method(method):
    """The check reads exact diagonals, so conditioning needs no key for the law's estimator."""
    prior = Gaussian.from_covariance(stx.diag(jnp.ones(2)), method=method)
    design = stx.dense(jnp.ones((1, 2)))
    posterior = prior.condition(design, jnp.ones(1), noise=1.0)
    assert_ok_value(posterior.mean.results(), np.full(2, 1 / 3), rtol=1e-12, atol=0)
    # The law's own diagonal estimator still needs one.
    with pytest.raises(ValueError, match="explicit caller key"):
        posterior.variance()
    refused = prior.condition(design, jnp.ones(1), noise=1e-18)
    for answer in (refused.mean.results(), refused.variance.results(key=jax.random.key(0))):
        assert int(np.max(to_host_array(answer.status))) == Status.UNRESOLVED
        assert np.isnan(to_host_array(answer.value)).all()


def matrix_free(form):
    """A prior of dimension 16 or 20 observed twice, by a stored map or by its action."""
    rng = np.random.default_rng(3)
    if form == "kronecker":
        left, right = rng.normal(size=(2, 4, 4))
        covariance = stx.kron(
            stx.dense(jnp.asarray(left @ left.T + 4 * np.eye(4)), stx.positive_definite),
            stx.dense(jnp.asarray(right @ right.T + 4 * np.eye(4)), stx.positive_definite),
        )
        matrix = rng.normal(size=(2, 16))
        return covariance, stx.dense(jnp.asarray(matrix)), matrix
    matrix = rng.normal(size=(2, 20))
    stored = jnp.asarray(matrix)
    design = (
        stx.dense(stored)
        if form == "dense"
        else stx.linear(
            lambda x, h: h @ x,
            (2, 20),
            stored.dtype,
            adjoint=lambda y, h: h.T @ y,
            inputs=(stored,),
        )
    )
    return stx.diag(jnp.ones(20)), design, matrix


@pytest.mark.parametrize("form", ["dense", "action", "kronecker"])
def test_limits_without_the_check_still_condition(form):
    """Limits that forbid the posterior diagonal leave the posterior unchecked, not refused.

    Conditioning planned that diagonal unconditionally, so it failed under limits that
    a solve by conjugate gradients respects.
    """
    covariance, design, matrix = matrix_free(form)
    dense_covariance = to_host_array(stx.compute(stx.linalg.dense_entries(covariance)))
    expected = (
        dense_covariance
        @ matrix.T
        @ np.linalg.solve(matrix @ dense_covariance @ matrix.T + np.eye(2), np.ones(2))
    )
    method = stx.methods.CG(rtol=1e-12)
    limits = stx.Limits(max_dense_entries=0, max_column_loops=0)
    prior = Gaussian.from_covariance(covariance, limits=limits, method=method)
    posterior = prior.condition(design, jnp.ones(2), noise=1.0)
    assert_ok_value(posterior.mean.results(), expected, rtol=1e-9, atol=1e-12)
    # Within the default limits, the same observation is checked and a precise one refused.
    checked = Gaussian.from_covariance(covariance, method=method)
    assert_ok_value(
        checked.condition(design, jnp.ones(2), noise=1.0).mean.results(),
        expected,
        rtol=1e-9,
        atol=1e-12,
    )
    refused = checked.condition(design, jnp.ones(2), noise=1e-18).mean.results()
    assert int(np.max(to_host_array(refused.status))) == Status.UNRESOLVED
