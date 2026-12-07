"""Distributions use core plans and propagate their answers."""

from dataclasses import FrozenInstanceError

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import multivariate_normal, multivariate_t

import structax as sx
from structax.distributions import Gaussian, StudentT
from structax.kernels import kernel_kind

jax.config.update("jax_enable_x64", True)


def _factorizations(report):
    return [
        ins.op
        for call in report.calls
        for ins in call.plan.program.body
        if kernel_kind(ins.op) == "factorization"
    ]


@pytest.mark.parametrize("form", ["covariance", "precision", "canonical"])
def test_gaussian_density_moments_and_batches(form):
    entries = jnp.arange(2.0, 7.0)
    basis = jnp.arange(5.0)[:, None] / 8
    operator = sx.diag(entries, sx.positive_definite) + sx.low_rank(basis)
    matrix = np.diag(entries) + np.asarray(basis @ basis.T)
    mean = jnp.arange(5.0) / 2
    limits = sx.Limits(form=1)
    if form == "covariance":
        distribution = Gaussian.from_covariance(operator, mean, limits=limits)
        covariance = matrix
    else:
        args = {"mean": mean} if form == "precision" else {"linear": matrix @ mean}
        distribution = Gaussian.from_precision(operator, limits=limits, **args)
        covariance = np.linalg.inv(matrix)

    reference = multivariate_normal(mean=mean, cov=covariance)
    positions = jnp.arange(30.0).reshape(2, 3, 5) / 11
    np.testing.assert_allclose(distribution.mean().unwrap(), mean)
    np.testing.assert_allclose(distribution.variance().unwrap(), np.diag(covariance))
    np.testing.assert_allclose(
        distribution.log_prob(positions[0, 0]).unwrap(), reference.logpdf(positions[0, 0])
    )
    np.testing.assert_allclose(
        distribution.log_prob(positions[0].T).unwrap(), reference.logpdf(positions[0])
    )
    np.testing.assert_allclose(
        distribution.log_prob(positions[0]).unwrap(), reference.logpdf(positions[0])
    )

    with sx.inspect() as inspection:
        density = distribution.log_prob(positions)
    np.testing.assert_allclose(density.unwrap(), reference.logpdf(positions))
    assert len(_factorizations(inspection)) == 1
    if form == "canonical":
        assert np.isfinite(density.diagnostics.backward_error)
    queries = distribution.log_prob_queries(positions)
    plan = sx.plan(queries, limits=limits)
    assert plan.cost() and "logdet" in plan.explain()


@pytest.mark.parametrize("form", ["covariance", "precision"])
def test_factor_is_immutable_and_reused_for_all_queries(form):
    matrix = jnp.array([[4.0, 1.0], [1.0, 2.0]])
    operator = sx.dense(matrix)
    linear = jnp.array([1.0, -0.5])
    limits = sx.Limits(form=0)
    distribution = (
        Gaussian.from_covariance(operator, linear, limits=limits)
        if form == "covariance"
        else Gaussian.from_precision(operator, linear, limits=limits)
    )
    with sx.inspect() as initial:
        saved = distribution.factor()
    assert _factorizations(initial) == ["cholesky"]
    assert isinstance(saved.operator, sx.Factored)
    assert not isinstance(distribution.operator, sx.Factored)
    with pytest.raises(FrozenInstanceError):
        saved.limits = sx.Limits()
    key = jax.random.key(23)
    with sx.inspect() as reused:
        mean = saved.mean().unwrap()
        variance = saved.variance().unwrap()
        log_prob = saved.log_prob(linear).unwrap()
        draw = saved.sample(key).unwrap()
        draws = saved.sample(key, count=4).unwrap()
        again = saved.sample(key, count=4).unwrap()
    assert _factorizations(reused) == []
    covariance = matrix if form == "covariance" else np.linalg.inv(matrix)
    np.testing.assert_allclose(variance, np.diag(covariance))
    np.testing.assert_allclose(log_prob, multivariate_normal.logpdf(linear, mean, covariance))
    z = jax.random.normal(key, (2,), dtype=matrix.dtype)
    root = jnp.linalg.cholesky(matrix)
    expected = root @ z if form == "covariance" else jnp.linalg.solve(root.T, z)
    np.testing.assert_allclose(draw, mean + expected)
    np.testing.assert_array_equal(draws, again)
    assert draws.shape == (2, 4)
    assert saved.sample(key, count=0).unwrap().shape == (2, 0)


def test_structured_factor_reuse_under_a_zero_form_limit():
    block = sx.dense(jnp.array([[2.0, 0.5], [0.5, 3.0]]), sx.positive_definite)
    diagonal = sx.diag(jnp.array([1.0, 2.0, 3.0]), sx.positive_definite)
    inverse_scale = sx.kron(block, diagonal)
    limits = sx.Limits(form=0)
    student = StudentT.from_inverse_scale(5.0, inverse_scale, limits=limits)
    with sx.inspect() as initial:
        saved = student.factor()
    assert _factorizations(initial) == ["cholesky"]

    x = jnp.arange(6.0) / 4
    key = jax.random.key(5)
    with sx.inspect() as reused:
        variance = saved.variance().unwrap()
        value = saved.log_prob(x).unwrap()
        draws = saved.sample(key, count=3).unwrap()
        repeated = saved.sample(key, count=3).unwrap()
    scale = np.linalg.inv(np.kron(block.matrix, np.diag(diagonal.values)))
    np.testing.assert_allclose(variance, 5 / 3 * np.diag(scale))
    np.testing.assert_allclose(value, multivariate_t.logpdf(x, shape=scale, df=5.0))
    np.testing.assert_array_equal(draws, repeated)
    assert _factorizations(reused) == []


def test_gaussian_uses_the_selected_numpy_backend():
    with sx.use_backend("numpy"):
        covariance = sx.diag(np.array([2.0, 3.0]), sx.positive_definite)
        mean = np.array([0.5, -1.0])
        model = Gaussian.from_covariance(covariance, mean, limits=sx.Limits(form=0))
        x = np.ones(2)
        answer = model.log_prob(x)
        np.testing.assert_allclose(
            answer.unwrap(), multivariate_normal.logpdf(x, mean, np.diag([2.0, 3.0]))
        )
        assert isinstance(answer.value, (np.ndarray, np.generic))
        assert isinstance(model.sample(np.array(45), count=3).unwrap(), np.ndarray)


def test_gaussian_statuses_and_input_validation():
    bad = sx.dense(jnp.array([[1.0, 2.0], [2.0, 1.0]]))
    distribution = Gaussian.from_covariance(bad, jnp.zeros(2))
    failed_factor = distribution.factor()
    for answer in (
        distribution.log_prob(jnp.ones(2)),
        failed_factor.mean(),
        failed_factor.variance(),
        failed_factor.log_prob(jnp.ones(2)),
        failed_factor.sample(jax.random.key(1)),
    ):
        assert answer.status == sx.Status.VIOLATED
        assert np.isnan(answer.value).all()

    d = jnp.array([1.0, 2.0, 4.0])
    precision = sx.diag(d, sx.positive_definite) + sx.low_rank(jnp.ones((3, 1)))
    distribution = Gaussian.from_precision(precision, limits=sx.Limits(form=0))
    np.testing.assert_array_equal(distribution.mean().unwrap(), np.zeros(3))
    fit = distribution.sample(jax.random.key(1), method=sx.CG(rtol=1e-12, max_iterations=1))
    assert fit.status == sx.Status.NOT_CONVERGED and np.isnan(fit.value).all()

    with pytest.raises(ValueError, match="at most one"):
        Gaussian.from_precision(precision, jnp.ones(3), mean=jnp.ones(3))
    with pytest.raises(ValueError, match="vector of shape"):
        Gaussian.from_covariance(precision, jnp.ones(4))
    with pytest.raises(ValueError, match="event size"):
        distribution.log_prob(jnp.ones((2, 2)))


@pytest.mark.parametrize("form", ["covariance", "precision", "canonical"])
def test_condition_matches_dense_gaussian_posterior_under_a_small_form_limit(form):
    diagonal = jnp.arange(2.0, 7.0)
    mean = jnp.linspace(-1.0, 1.0, 5)
    matrix = np.diag(diagonal)
    coefficients = jnp.array([[1.0, 0.0, 0.25, 0.0, 1.0], [0.0, 1.0, 0.5, 0.0, 0.0]])
    data = jnp.array([0.25, -0.5])
    H = sx.dense(coefficients)
    operator = sx.diag(diagonal, sx.positive_definite)
    limits = sx.Limits(form=4)
    if form == "covariance":
        prior = Gaussian.from_covariance(operator, mean, limits=limits)
        covariance = matrix
        noise = 0.4
        R = 0.4 * np.eye(2)
    else:
        arguments = {"linear": matrix @ mean} if form == "canonical" else {"mean": mean}
        prior = Gaussian.from_precision(operator, limits=limits, **arguments)
        covariance = np.linalg.inv(matrix)
        noise = sx.dense(jnp.array([[0.8, 0.25], [0.25, 0.6]]))
        R = np.asarray(noise.matrix)
    innovation = R + coefficients @ covariance @ coefficients.T
    gain = np.linalg.solve(innovation, coefficients @ covariance).T
    expected_mean = mean + gain @ (data - coefficients @ mean)
    expected_covariance = covariance - gain @ coefficients @ covariance
    posterior = prior.condition(H, data, noise=noise)
    np.testing.assert_allclose(posterior.mean().unwrap(), expected_mean)
    np.testing.assert_allclose(posterior.variance().unwrap(), np.diag(expected_covariance))
    x = jnp.arange(5.0) / 4
    expected = multivariate_normal.logpdf(x, expected_mean, expected_covariance)
    np.testing.assert_allclose(posterior.log_prob(x).unwrap(), expected)
    observed_precision = sx.compute(sx.apply(posterior.operator, x), limits=limits).unwrap()
    np.testing.assert_allclose(observed_precision, np.linalg.solve(expected_covariance, x))


def test_condition_checks_a_dynamic_scalar_noise_variance():
    H = sx.identity(2)
    prior = Gaussian.from_precision(
        sx.diag(jnp.ones(2), sx.positive_definite), limits=sx.Limits(form=0)
    )
    with pytest.raises(ValueError, match="positive and finite"):
        prior.condition(H, jnp.ones(2), noise=-1.0)

    @jax.jit
    def update(noise):
        posterior = prior.condition(H, jnp.ones(2), noise=noise)
        return posterior.mean(), posterior.variance()

    mean, variance = update(jnp.array(2.0))
    np.testing.assert_allclose(mean.unwrap(), [1 / 3, 1 / 3])
    np.testing.assert_allclose(variance.unwrap(), [2 / 3, 2 / 3])
    for answer in update(jnp.array(-2.0)):
        assert answer.status == sx.Status.VIOLATED
        assert np.isnan(answer.value).all()


@pytest.mark.parametrize("form", ["scale", "inverse_scale"])
@pytest.mark.parametrize("shifted", [False, True], ids=["zero", "shifted"])
def test_student_t_matches_dense_density_and_variance(form, shifted):
    first = jnp.array([1.5, 2.5])
    second = jnp.array([1.0, 2.0, 3.0])
    K = sx.kron(sx.diag(first, sx.positive_definite), sx.diag(second, sx.positive_definite))
    scale = np.diag(np.kron(first, second))
    limits = sx.Limits(form=0)
    df = 6.5
    if form == "scale":
        build = StudentT.from_scale
    else:
        build = StudentT.from_inverse_scale
        scale = np.linalg.inv(scale)
    if shifted:
        loc = jnp.arange(6.0) / 7
        student = build(df, K, loc=loc, limits=limits)
    else:
        loc = None
        student = build(df, K, limits=limits)
    reference = multivariate_t(loc=loc, shape=scale, df=df)
    x = jnp.arange(24.0).reshape(4, 6) / 11
    np.testing.assert_allclose(student.log_prob(x).unwrap(), reference.logpdf(x))
    np.testing.assert_allclose(student.mean().unwrap(), reference.loc)
    np.testing.assert_allclose(student.variance().unwrap(), df / (df - 2) * np.diag(scale))
    np.testing.assert_allclose(student.factor().log_prob(x).unwrap(), reference.logpdf(x))


def test_student_t_sample_uses_one_independent_chi_square_per_event():
    K = sx.diag(jnp.asarray([2.0, 3.0]), sx.positive_definite)
    loc = jnp.array([1.0, -0.5])
    df = 6.0
    student = StudentT(df, loc, K)
    key = jax.random.key(12)
    normal, mixing = jax.random.split(key)
    gaussian = Gaussian.from_covariance(K, jnp.zeros(2))
    for count in (None, 4, 0):
        centered = gaussian.sample(normal, count=count).unwrap()
        chi_square = 2 * jax.random.gamma(mixing, df / 2, shape=centered.shape[1:])
        shift = loc if count is None else loc[:, None]
        expected = shift + centered / np.sqrt(chi_square / df)
        value = student.sample(key, count=count).unwrap()
        np.testing.assert_allclose(value, expected)
        np.testing.assert_array_equal(student.sample(key, count=count).unwrap(), value)


def test_student_t_dynamic_degrees_of_freedom_and_undefined_moments():
    scale = sx.diag(jnp.array([1.0, 2.0]), sx.positive_definite)
    x = jnp.ones(2)
    key = jax.random.key(44)
    with pytest.raises(ValueError, match="df must be positive"):
        StudentT.from_scale(-1.0, scale)

    @jax.jit
    def evaluate(df):
        student = StudentT.from_scale(df, scale, loc=jnp.ones(2, dtype=int))
        return student.mean(), student.variance(), student.log_prob(x), student.sample(key)

    for df, expected in ((-1.0, (3, 3, 3, 3)), (1.0, (3, 3, 0, 0)), (2.0, (0, 3, 0, 0))):
        for answer, status in zip(evaluate(df), expected, strict=True):
            assert answer.status == sx.Status(status)
            assert np.isfinite(answer.value).all() if status == 0 else np.isnan(answer.value).all()


@pytest.mark.parametrize("distribution", ["gaussian", "student"])
def test_distributions_are_pytrees_under_jit_grad_and_vmap(distribution):
    mean = jnp.array([0.25, 0.5, -1.0, 0.0])
    x = jnp.arange(4.0) / 4
    limits = sx.Limits(form=0)
    key = jax.random.key(12)

    def build(entries):
        K = sx.kron(
            sx.diag(entries, sx.positive_definite),
            sx.diag(jnp.array([1.0, 2.0]), sx.positive_definite),
        )
        if distribution == "gaussian":
            return Gaussian.from_covariance(K, mean, limits=limits)
        return StudentT.from_scale(5, K, loc=mean, limits=limits)

    def log_prob(model, position):
        return model.log_prob(position).value

    entries = jnp.array([1.25, 1.75])
    model = build(entries)
    np.testing.assert_allclose(jax.jit(log_prob)(model, x), log_prob(model, x))
    gradient = jax.grad(log_prob)(model, x)
    assert all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(gradient))
    positions = jnp.stack((x, x + 0.5, x - 1.0))
    batched = jax.jit(jax.vmap(log_prob, in_axes=(None, 0)))(model, positions)
    np.testing.assert_allclose(batched, log_prob(model, positions))
    keys = jax.random.split(key, 3)
    draws = jax.jit(jax.vmap(lambda k: model.sample(k).value))(keys)
    np.testing.assert_allclose(draws, jnp.stack([model.sample(k).unwrap() for k in keys]))

    def density(entries):
        return log_prob(build(entries), x)

    direction = jnp.array([-0.4, 0.6])
    step = 1e-5
    derivative = (density(entries + step * direction) - density(entries - step * direction)) / (
        2 * step
    )
    np.testing.assert_allclose(jax.grad(density)(entries) @ direction, derivative, atol=1e-8)


@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("student", [False, True])
def test_variance_refutes_nonpositive_marginals(inverse, student):
    def variance(values):
        parameter = sx.diag(values)
        if inverse:
            distribution = (
                StudentT.from_inverse_scale(4.0, parameter)
                if student
                else Gaussian.from_precision(parameter)
            )
        else:
            mean = jnp.zeros_like(values)
            distribution = (
                StudentT.from_scale(4.0, parameter)
                if student
                else Gaussian.from_covariance(parameter, mean)
            )
        return distribution.variance()

    for result in (variance(jnp.array([-1.0, 2.0])), jax.jit(variance)(jnp.array([-1.0, 2.0]))):
        assert result.status == sx.Status.VIOLATED
        assert np.isnan(result.value).all()
