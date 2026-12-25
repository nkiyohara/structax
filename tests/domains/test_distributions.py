"""Distributions use core plans and propagate their answers."""

from dataclasses import FrozenInstanceError
from inspect import signature
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import multivariate_normal, multivariate_t
from support.arrays import assert_close, to_host_array
from support.cases import representative_cases

import structax as stx
from structax.api import default_rules
from structax.distributions import Gaussian, StudentT
from structax.kernels import kernel_kind, streams
from structax.queries import Apply, DiagonalEntries, LogDet


def _factorizations(report):
    return [
        ins.op
        for call in report.calls
        for ins in call.plan._program.body
        if kernel_kind(ins.op) == "factorization"
    ]


@pytest.mark.slow
@pytest.mark.parametrize("form", ["covariance", "precision", "canonical"])
def test_gaussian_density_moments_and_batches(form):
    entries = jnp.arange(2.0, 7.0)
    basis = jnp.arange(5.0)[:, None] / 8
    operator = stx.diag(entries, stx.positive_definite) + stx.low_rank(basis)
    matrix = np.diag(entries) + np.asarray(basis @ basis.T)
    mean = jnp.arange(5.0) / 2
    limits = stx.Limits(max_dense_entries=1)
    if form == "covariance":
        distribution = Gaussian.from_covariance(operator, mean=mean, limits=limits)
        covariance = matrix
    else:
        args = {"mean": mean} if form == "precision" else {"linear": matrix @ mean}
        distribution = Gaussian.from_precision(operator, limits=limits, **args)
        covariance = np.linalg.inv(matrix)

    reference = multivariate_normal(mean=mean, cov=covariance)
    positions = jnp.arange(30.0).reshape(2, 3, 5) / 11
    np.testing.assert_allclose(distribution.mean.results().unwrap(), mean)
    np.testing.assert_allclose(distribution.variance.results().unwrap(), np.diag(covariance))
    np.testing.assert_allclose(
        distribution.log_prob.results(positions[0, 0]).unwrap(),
        reference.logpdf(positions[0, 0]),
    )
    np.testing.assert_allclose(
        distribution.log_prob.results(positions[0].T).unwrap(),
        reference.logpdf(positions[0]),
    )
    np.testing.assert_allclose(
        distribution.log_prob.results(positions[0], event_axis=-1).unwrap(),
        reference.logpdf(positions[0]),
    )

    with stx.api.record_plans() as inspection:
        density = distribution.log_prob.results(positions, event_axis=-1)
    np.testing.assert_allclose(density.unwrap(), reference.logpdf(positions))
    assert len(_factorizations(inspection)) == 1
    if form == "canonical":
        assert np.isfinite(density.diagnostics.backward_error)
    queries = distribution.log_prob_terms(positions, event_axis=-1)
    plan = stx.plan(queries, limits=limits)
    assert plan.cost() and "logdet" in plan.explain()


@pytest.mark.parametrize("form", ["covariance", "precision"])
def test_factor_is_immutable_and_reused_for_all_queries(form):
    matrix = jnp.array([[4.0, 1.0], [1.0, 2.0]])
    operator = stx.dense(matrix)
    linear = jnp.array([1.0, -0.5])
    limits = stx.Limits(max_dense_entries=0)
    distribution = (
        Gaussian.from_covariance(operator, mean=linear, limits=limits)
        if form == "covariance"
        else Gaussian.from_precision(operator, linear=linear, limits=limits)
    )
    with stx.api.record_plans() as initial:
        saved = distribution.factor()
    assert _factorizations(initial) == ["cholesky"]
    assert isinstance(saved.operator, stx.operators.Factored)
    assert not isinstance(distribution.operator, stx.operators.Factored)
    with pytest.raises(FrozenInstanceError):
        saved.limits = stx.Limits()
    key = jax.random.key(23)
    with stx.api.record_plans() as reused:
        mean = saved.mean.results().unwrap()
        variance = saved.variance.results().unwrap()
        log_prob = saved.log_prob.results(linear).unwrap()
        draw = saved.sample.results(key).unwrap()
        draws = saved.sample.results(key, num_samples=4).unwrap()
        again = saved.sample.results(key, num_samples=4).unwrap()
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
    assert saved.sample.results(key, num_samples=0).unwrap().shape == (2, 0)


def test_structured_factor_reuse_under_a_zero_form_limit():
    block = stx.dense(jnp.array([[2.0, 0.5], [0.5, 3.0]]), stx.positive_definite)
    diagonal = stx.diag(jnp.array([1.0, 2.0, 3.0]), stx.positive_definite)
    inverse_scale = stx.kron(block, diagonal)
    limits = stx.Limits(max_dense_entries=0)
    student = StudentT.from_inverse_scale(5.0, inverse_scale, limits=limits)
    with stx.api.record_plans() as initial:
        saved = student.factor()
    assert _factorizations(initial) == ["cholesky"]

    x = jnp.arange(6.0) / 4
    key = jax.random.key(5)
    with stx.api.record_plans() as reused:
        variance = saved.variance.results().unwrap()
        value = saved.log_prob.results(x).unwrap()
        draws = saved.sample.results(key, num_samples=3).unwrap()
        repeated = saved.sample.results(key, num_samples=3).unwrap()
    scale = np.linalg.inv(np.kron(block.matrix, np.diag(diagonal.values)))
    np.testing.assert_allclose(variance, 5 / 3 * np.diag(scale))
    np.testing.assert_allclose(value, multivariate_t.logpdf(x, shape=scale, df=5.0))
    np.testing.assert_array_equal(draws, repeated)
    assert _factorizations(reused) == []


def test_gaussian_uses_the_selected_numpy_backend():
    with stx.use_backend("numpy"):
        covariance = stx.diag(np.array([2.0, 3.0]), stx.positive_definite)
        mean = np.array([0.5, -1.0])
        model = Gaussian.from_covariance(
            covariance, mean=mean, limits=stx.Limits(max_dense_entries=0)
        )
        x = np.ones(2)
        answer = model.log_prob.results(x)
        np.testing.assert_allclose(
            answer.unwrap(), multivariate_normal.logpdf(x, mean, np.diag([2.0, 3.0]))
        )
        assert isinstance(answer.value, (np.ndarray, np.generic))
        assert isinstance(model.sample.results(np.array(45), num_samples=3).unwrap(), np.ndarray)


@pytest.mark.parametrize("family", ["gaussian", "student"])
def test_square_sample_batches_follow_the_configured_event_axis(family):
    with stx.use_backend("numpy"):
        operator = stx.dense(K, stx.positive_definite)
        if family == "gaussian":
            model = Gaussian.from_covariance(operator, mean=MU)
            rows = Gaussian.from_covariance(operator, mean=MU, event_axis=-1)
            reference = multivariate_normal(mean=MU, cov=K)
        else:
            model = StudentT.from_scale(5, operator, loc=MU)
            rows = StudentT.from_scale(5, operator, loc=MU, event_axis=-1)
            reference = multivariate_t(loc=MU, shape=K, df=5)

        draws = model.sample(17, num_samples=len(MU))
        assert draws.shape == (len(MU), len(MU))
        columns = reference.logpdf(draws.T)
        assert not np.allclose(columns, reference.logpdf(draws))
        np.testing.assert_allclose(model.log_prob(draws), columns)
        np.testing.assert_allclose(model.log_prob(draws, event_axis=-1), reference.logpdf(draws))
        np.testing.assert_allclose(rows.log_prob(draws), reference.logpdf(draws))
        np.testing.assert_allclose(rows.log_prob(draws, event_axis=0), columns)
        np.testing.assert_allclose(model.unwhiten(model.whiten(draws)), draws)
        np.testing.assert_allclose(rows.whiten(draws), model.whiten(draws.T).T)
        np.testing.assert_allclose(rows.unwhiten(rows.whiten(draws)), draws)

        for a, b in zip(
            stx.compute(rows.log_prob_terms(draws), errors="raise"),
            stx.compute(model.log_prob_terms(draws.T), errors="raise"),
            strict=True,
        ):
            np.testing.assert_allclose(a, b)

        for method in (model.log_prob, model.log_prob_terms, model.whiten, model.unwhiten):
            with pytest.raises(
                ValueError, match=r"pass event_axis=-1 for \(\.\.\., n\) row events"
            ):
                method(draws[:2])


def _event_axis_model(family, backend, event_axis, loc=None):
    operator = stx.dense(backend.array(K), stx.positive_definite)
    loc = backend.array(MU if loc is None else loc)
    if family == "gaussian":
        return Gaussian.from_covariance(operator, mean=loc, event_axis=event_axis)
    return StudentT.from_scale(5, operator, loc=loc, event_axis=event_axis)


def _event_reference(family, loc=None):
    loc = MU if loc is None else loc
    if family == "gaussian":
        return multivariate_normal(mean=loc, cov=K)
    return multivariate_t(loc=loc, shape=K, df=5)


@pytest.mark.parametrize("family", ["gaussian", "student"])
@pytest.mark.parametrize("event_axis", [0, -1], ids=["columns", "rows"])
@pytest.mark.parametrize("count", [3, 5], ids=["square", "rectangular"])
def test_samples_round_trip_through_log_prob_on_the_event_axis(
    float64_backend, family, event_axis, count
):
    backend = float64_backend
    n = len(MU)
    model = _event_axis_model(family, backend, event_axis)
    draws = model.sample(backend.key(17), num_samples=count)
    host = to_host_array(draws)
    assert host.shape == ((n, count) if event_axis == 0 else (count, n))
    events = host.T if event_axis == 0 else host
    density = to_host_array(model.log_prob(draws))
    assert density.shape == (count,)
    np.testing.assert_allclose(density, _event_reference(family).logpdf(events), rtol=1e-10)
    # The same key draws the same events in either layout.
    columns = _event_axis_model(family, backend, 0).sample(backend.key(17), num_samples=count)
    np.testing.assert_allclose(events, to_host_array(columns).T, rtol=1e-12)
    single = to_host_array(model.sample(backend.key(3)))
    assert single.shape == (n,)


@pytest.mark.parametrize("family", ["gaussian", "student"])
def test_multi_output_samples_follow_the_event_axis(float64_backend, family):
    backend = float64_backend
    n, channels, count = len(MU), 2, 4
    loc = np.stack((MU, MU + 1.5), axis=1)
    rows = _event_axis_model(family, backend, -1, loc)
    draws = rows.sample(backend.key(9), num_samples=count)
    host = to_host_array(draws)
    assert host.shape == (channels, count, n)
    assert to_host_array(rows.sample(backend.key(9))).shape == (channels, n)
    density = to_host_array(rows.log_prob(draws))
    assert density.shape == (channels, count)
    for channel in range(channels):
        reference = _event_reference(family, loc[:, channel])
        np.testing.assert_allclose(density[channel], reference.logpdf(host[channel]), rtol=1e-10)
    middle = _event_axis_model(family, backend, 1, loc)
    placed = middle.sample(backend.key(9), num_samples=count)
    np.testing.assert_allclose(to_host_array(placed), np.moveaxis(host, -1, 1), rtol=1e-12)
    np.testing.assert_allclose(to_host_array(middle.log_prob(placed)), density, rtol=1e-10)


def test_event_axis_errors_name_the_other_layout():
    with stx.use_backend("numpy"):
        operator = stx.dense(K, stx.positive_definite)
        rows = Gaussian.from_covariance(operator, mean=MU, event_axis=-1)
        columns = np.zeros((len(MU), 5))
        for method in (rows.log_prob, rows.log_prob_terms, rows.whiten, rows.unwhiten):
            with pytest.raises(
                ValueError, match=r"pass event_axis=0 for \(n, \.\.\.\) column events"
            ):
                method(columns)
        with pytest.raises(ValueError, match=r"expected event size 3 on axis 1, got \(4, 5\)$"):
            rows.log_prob(np.zeros((4, 5)))
        deep = Gaussian.from_covariance(operator, mean=MU, event_axis=2)
        assert deep.sample(np.array(1)).shape == (len(MU),)
        with pytest.raises(ValueError, match="event axis 2 is out of range for samples"):
            deep.sample(np.array(1), num_samples=4)


def test_whitening_preserves_row_batches_and_failure_lanes():
    with stx.use_backend("numpy"):
        scale = stx.diag(np.array([4.0, 9.0]), stx.positive_definite)
        model = StudentT.from_scale(3, scale, event_axis=-1)
        rows = np.arange(12.0).reshape(2, 3, 2)
        rows[1, 1] = np.nan
        checked = model.whiten.results(rows)
        assert checked.status.dtype == np.int32
        expected_status = np.zeros((2, 3), dtype=np.int32)
        expected_status[1, 1] = stx.Status.UNRESOLVED
        np.testing.assert_array_equal(checked.status, expected_status)
        np.testing.assert_allclose(model.whiten(rows), rows / [2, 3])
        np.testing.assert_allclose(model.unwhiten(checked.value), rows)


@pytest.mark.torch
@pytest.mark.filterwarnings("error:Dynamo detected a call")
def test_compiled_torch_gaussian_density():
    torch = pytest.importorskip("torch")

    def density(matrix, x):
        return Gaussian.from_covariance(stx.dense(matrix, stx.positive_definite)).log_prob(x)

    with stx.use_backend("torch"):
        compiled = torch.compile(density, backend="aot_eager")
        x = torch.tensor([0.25, -1.0], dtype=torch.float64)
        for scale in (1, 2):
            cov = scale * torch.tensor([[2.0, 0.3], [0.3, 1.5]], dtype=x.dtype)
            np.testing.assert_allclose(compiled(cov, x), multivariate_normal.logpdf(x, cov=cov))
        assert torch.isnan(compiled(-cov, x))


def test_domain_signatures_and_error_policy():
    with pytest.raises(TypeError, match="from_scale"):
        StudentT()
    step = stx.state_space.van_loan_step
    assert signature(step).return_annotation == tuple[Any, Any]
    assert signature(step.results).return_annotation == stx.Result[tuple[Any, Any]]
    with stx.use_backend("numpy"):
        op = stx.diag(np.ones(2))
        for factory in (
            lambda **kw: Gaussian.from_covariance(op, **kw),
            lambda **kw: StudentT.from_scale(5, op, **kw),
        ):
            with pytest.raises(ValueError, match="errors"):
                factory(errors="typo")
            model = factory(errors="raise")
            assert signature(model.log_prob).parameters["errors"].default is None
            assert signature(model.log_prob).return_annotation is Any
            assert signature(model.log_prob.results).return_annotation == stx.Result[Any]
            assert "errors" not in signature(model.log_prob.results).parameters
            assert (
                repr(model.log_prob)
                == f"<domain function structax.distributions.{type(model).__name__}"
                ".log_prob(x, *, event_axis=None, key=None)>"
            )
            assert "event_axis=0" in repr(model) and "Rules(" not in repr(model)
            with pytest.raises(ValueError, match="errors"):
                model.log_prob(np.zeros(4), errors="typo")
            bad = np.full(2, np.nan)
            with pytest.raises(stx.NumericalError):
                model.log_prob(bad)
            assert np.isnan(model.log_prob(bad, errors="nan"))
            with pytest.warns(RuntimeWarning):
                assert np.isnan(factory(errors="warn").log_prob(bad))
            with pytest.raises(stx.NumericalError):
                factory().log_prob(bad, errors="raise")
        with pytest.raises(ValueError, match="errors"):
            step(None, None, None, errors="typo")
        with pytest.raises(TypeError, match=r"stx\.dense"):
            Gaussian.from_covariance(np.ones(2))
        with pytest.raises(ValueError, match="2D square operator"):
            Gaussian.from_precision(stx.dense(np.ones((3, 2))))


def test_gaussian_statuses_and_input_validation():
    bad = stx.dense(jnp.array([[1.0, 2.0], [2.0, 1.0]]))
    distribution = Gaussian.from_covariance(bad, mean=jnp.zeros(2))
    failed_factor = distribution.factor()
    for answer in (
        distribution.log_prob.results(jnp.ones(2)),
        failed_factor.mean.results(),
        failed_factor.variance.results(),
        failed_factor.log_prob.results(jnp.ones(2)),
        failed_factor.sample.results(jax.random.key(1)),
    ):
        assert answer.status == stx.Status.VIOLATED
        assert np.isnan(answer.value).all()

    d = jnp.array([1.0, 2.0, 4.0])
    precision = stx.diag(d, stx.positive_definite) + stx.low_rank(jnp.ones((3, 1)))
    distribution = Gaussian.from_precision(precision, limits=stx.Limits(max_dense_entries=0))
    np.testing.assert_array_equal(distribution.mean.results().unwrap(), np.zeros(3))
    fit = distribution.sample.results(
        jax.random.key(1), method=stx.methods.CG(rtol=1e-12, max_iterations=1)
    )
    assert fit.status == stx.Status.NOT_CONVERGED and np.isnan(fit.value).all()

    with pytest.raises(ValueError, match="at most one"):
        Gaussian.from_precision(precision, linear=jnp.ones(3), mean=jnp.ones(3))
    with pytest.raises(ValueError, match="vector of shape"):
        Gaussian.from_covariance(precision, mean=jnp.ones(4))
    with pytest.raises(ValueError, match="event size"):
        distribution.log_prob(jnp.ones((2, 2)))


@pytest.mark.parametrize("form", ["covariance", "precision", "canonical"])
def test_condition_matches_dense_gaussian_posterior_under_a_small_form_limit(form):
    diagonal = jnp.arange(2.0, 7.0)
    mean = jnp.linspace(-1.0, 1.0, 5)
    matrix = np.diag(diagonal)
    coefficients = jnp.array([[1.0, 0.0, 0.25, 0.0, 1.0], [0.0, 1.0, 0.5, 0.0, 0.0]])
    data = jnp.array([0.25, -0.5])
    H = stx.dense(coefficients)
    operator = stx.diag(diagonal, stx.positive_definite)
    limits = stx.Limits(max_dense_entries=4)
    if form == "covariance":
        prior = Gaussian.from_covariance(operator, mean=mean, limits=limits)
        covariance = matrix
        noise = 0.4
        R = 0.4 * np.eye(2)
    else:
        arguments = {"linear": matrix @ mean} if form == "canonical" else {"mean": mean}
        prior = Gaussian.from_precision(operator, limits=limits, **arguments)
        covariance = np.linalg.inv(matrix)
        noise = stx.dense(jnp.array([[0.8, 0.25], [0.25, 0.6]]))
        R = np.asarray(noise.matrix)
    innovation = R + coefficients @ covariance @ coefficients.T
    gain = np.linalg.solve(innovation, coefficients @ covariance).T
    expected_mean = mean + gain @ (data - coefficients @ mean)
    expected_covariance = covariance - gain @ coefficients @ covariance
    posterior = prior.condition(H, data, noise=noise)
    np.testing.assert_allclose(posterior.mean.results().unwrap(), expected_mean)
    np.testing.assert_allclose(posterior.variance.results().unwrap(), np.diag(expected_covariance))
    x = jnp.arange(5.0) / 4
    expected = multivariate_normal.logpdf(x, expected_mean, expected_covariance)
    np.testing.assert_allclose(posterior.log_prob.results(x).unwrap(), expected)
    observed_precision = stx.compute(
        stx.apply(posterior.operator, x), limits=limits, errors="raise"
    )
    np.testing.assert_allclose(observed_precision, np.linalg.solve(expected_covariance, x))


def test_condition_checks_a_dynamic_scalar_noise_variance():
    H = stx.identity(2)
    prior = Gaussian.from_precision(
        stx.diag(jnp.ones(2), stx.positive_definite), limits=stx.Limits(max_dense_entries=0)
    )
    with pytest.raises(ValueError, match="positive and finite"):
        prior.condition(H, jnp.ones(2), noise=-1.0)

    @jax.jit
    def update(noise):
        posterior = prior.condition(H, jnp.ones(2), noise=noise)
        return posterior.mean.results(), posterior.variance.results()

    mean, variance = update(jnp.array(2.0))
    np.testing.assert_allclose(mean.unwrap(), [1 / 3, 1 / 3])
    np.testing.assert_allclose(variance.unwrap(), [2 / 3, 2 / 3])
    for answer in update(jnp.array(-2.0)):
        assert answer.status == stx.Status.VIOLATED
        assert np.isnan(answer.value).all()


@pytest.mark.parametrize("form", ["scale", "inverse_scale"])
@pytest.mark.parametrize("shifted", [False, True], ids=["zero", "shifted"])
def test_student_t_matches_dense_density_and_variance(form, shifted):
    first = jnp.array([1.5, 2.5])
    second = jnp.array([1.0, 2.0, 3.0])
    K = stx.kron(stx.diag(first, stx.positive_definite), stx.diag(second, stx.positive_definite))
    scale = np.diag(np.kron(first, second))
    limits = stx.Limits(max_dense_entries=0)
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
    np.testing.assert_allclose(
        student.log_prob.results(x, event_axis=-1).unwrap(), reference.logpdf(x)
    )
    np.testing.assert_allclose(student.mean.results().unwrap(), reference.loc)
    np.testing.assert_allclose(student.variance.results().unwrap(), df / (df - 2) * np.diag(scale))
    np.testing.assert_allclose(
        student.factor().log_prob.results(x, event_axis=-1).unwrap(), reference.logpdf(x)
    )


def test_student_t_sample_uses_one_independent_chi_square_per_event():
    K = stx.diag(jnp.asarray([2.0, 3.0]), stx.positive_definite)
    loc = jnp.array([1.0, -0.5])
    df = 6.0
    student = StudentT.from_scale(df, K, loc=loc)
    key = jax.random.key(12)
    normal, mixing = jax.random.split(jax.random.fold_in(key, streams.STUDENT_T))
    gaussian = Gaussian.from_covariance(K, mean=jnp.zeros(2))
    for count in (None, 4, 0):
        centered = gaussian.sample.results(normal, num_samples=count).unwrap()
        chi_square = 2 * jax.random.gamma(mixing, df / 2, shape=centered.shape[1:])
        shift = loc if count is None else loc[:, None]
        expected = shift + centered / np.sqrt(chi_square / df)
        value = student.sample.results(key, num_samples=count).unwrap()
        np.testing.assert_allclose(value, expected)
        np.testing.assert_array_equal(
            student.sample.results(key, num_samples=count).unwrap(), value
        )


def test_student_t_dynamic_degrees_of_freedom_and_undefined_moments():
    scale = stx.diag(jnp.array([1.0, 2.0]), stx.positive_definite)
    x = jnp.ones(2)
    key = jax.random.key(44)
    with pytest.raises(ValueError, match="df must be positive"):
        StudentT.from_scale(-1.0, scale)

    @jax.jit
    def evaluate(df):
        student = StudentT.from_scale(df, scale, loc=jnp.ones(2, dtype=int))
        return (
            student.mean.results(),
            student.variance.results(),
            student.log_prob.results(x),
            student.sample.results(key),
        )

    for df, expected in ((-1.0, (3, 3, 3, 3)), (1.0, (3, 3, 0, 0)), (2.0, (0, 3, 0, 0))):
        for answer, status in zip(evaluate(df), expected, strict=True):
            assert answer.status == stx.Status(status)
            assert np.isfinite(answer.value).all() if status == 0 else np.isnan(answer.value).all()


@pytest.mark.slow
@pytest.mark.parametrize("distribution", ["gaussian", "student"])
def test_distributions_are_pytrees_under_jit_grad_and_vmap(distribution):
    mean = jnp.array([0.25, 0.5, -1.0, 0.0])
    x = jnp.arange(4.0) / 4
    limits = stx.Limits(max_dense_entries=0)
    key = jax.random.key(12)

    def build(entries):
        K = stx.kron(
            stx.diag(entries, stx.positive_definite),
            stx.diag(jnp.array([1.0, 2.0]), stx.positive_definite),
        )
        if distribution == "gaussian":
            return Gaussian.from_covariance(K, mean=mean, limits=limits)
        return StudentT.from_scale(5, K, loc=mean, limits=limits)

    def log_prob(model, position):
        return model.log_prob(position)

    entries = jnp.array([1.25, 1.75])
    model = build(entries)
    np.testing.assert_allclose(jax.jit(log_prob)(model, x), log_prob(model, x))
    gradient = jax.grad(log_prob)(model, x)
    assert all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(gradient))
    positions = jnp.stack((x, x + 0.5, x - 1.0))
    batched = jax.jit(jax.vmap(log_prob, in_axes=(None, 0)))(model, positions)
    np.testing.assert_allclose(batched, model.log_prob(positions, event_axis=-1))
    keys = jax.random.split(key, 3)
    draws = jax.jit(jax.vmap(lambda k: model.sample(k)))(keys)
    np.testing.assert_allclose(draws, jnp.stack([model.sample.results(k).unwrap() for k in keys]))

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
        parameter = stx.diag(values)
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
                else Gaussian.from_covariance(parameter, mean=mean)
            )
        return distribution.variance.results()

    for result in (variance(jnp.array([-1.0, 2.0])), jax.jit(variance)(jnp.array([-1.0, 2.0]))):
        assert result.status == stx.Status.VIOLATED
        assert np.isnan(result.value).all()


K = np.array([[2.0, 0.3, -0.1], [0.3, 1.4, 0.2], [-0.1, 0.2, 1.8]])

MU = np.array([0.4, -0.2, 0.1])

H = np.array([[1.0, 0.2, -0.4], [0.0, 0.6, 1.0]])


@pytest.mark.slow
@pytest.mark.parametrize("precision", [False, True])
def test_algebra_three_backends(backend, precision):
    a = backend.array
    g = (
        Gaussian.from_precision(stx.dense(a(np.linalg.inv(K))), mean=a(MU))
        if precision
        else Gaussian.from_covariance(stx.dense(a(K)), mean=a(MU))
    )
    x = a(np.array([0.2, 0.7, -0.5]))
    assert_close(g.mean.results().unwrap(), MU, rtol=2e-9, atol=2e-9)
    assert_close(g.variance.results().unwrap(), np.diag(K), rtol=2e-9, atol=2e-9)
    assert_close(
        g.log_prob.results(x).unwrap(),
        multivariate_normal.logpdf(to_host_array(x), MU, K),
        rtol=2e-9,
        atol=2e-9,
    )
    A = stx.dense(a(H))
    mapped = g.pushforward(A, a([0.2, -0.3]))
    assert_close(mapped.mean.results().unwrap(), H @ MU + [0.2, -0.3], rtol=2e-9, atol=2e-9)
    assert_close(mapped.variance.results().unwrap(), np.diag(H @ K @ H.T), rtol=2e-9, atol=2e-9)
    marginal = g.marginal([2, 0])
    assert_close(marginal.mean.results().unwrap(), MU[[2, 0]], rtol=2e-9, atol=2e-9)
    assert_close(marginal.variance.results().unwrap(), np.diag(K)[[2, 0]], rtol=2e-9, atol=2e-9)
    assert_close(
        stx.compute(stx.linalg.dense_entries(g.cross_covariance(A)), errors="raise"),
        H @ K,
        rtol=2e-9,
        atol=2e-9,
    )
    assert_close(
        stx.compute(stx.linalg.dense_entries(g.cross_covariance(A, A)), errors="raise"),
        H @ K @ H.T,
        rtol=2e-9,
        atol=2e-9,
    )
    for kw in ({"noise": stx.positive_scalar(a(0.4))}, {"noise_precision": a(2.5)}):
        prediction = g.predict(A, offset=a([0.1, 0.2]), **kw)
        assert_close(prediction.mean.results().unwrap(), H @ MU + [0.1, 0.2], rtol=2e-9, atol=2e-9)
        assert_close(
            prediction.variance.results().unwrap(),
            np.diag(H @ K @ H.T) + 0.4,
            rtol=2e-9,
            atol=2e-9,
        )
        posterior = g.condition(A, a([0.8, -0.1]), **kw)
        covariance = np.linalg.inv(np.linalg.inv(K) + H.T @ H / 0.4)
        mean = covariance @ (np.linalg.solve(K, MU) + H.T @ np.array([0.8, -0.1]) / 0.4)
        assert_close(posterior.mean.results().unwrap(), mean, rtol=2e-9, atol=2e-9)
        assert_close(
            posterior.variance.results().unwrap(),
            np.diag(covariance),
            rtol=2e-9,
            atol=2e-9,
        )
        assert_close(
            posterior.log_prob.results(x).unwrap(),
            multivariate_normal.logpdf(to_host_array(x), mean, covariance),
            rtol=2e-9,
            atol=2e-9,
        )
    z = g.whiten.results(x).unwrap()
    assert_close(g.unwhiten.results(z).unwrap(), to_host_array(x), rtol=2e-9, atol=2e-9)
    assert_close(
        np.vdot(to_host_array(z), to_host_array(z)),
        (to_host_array(x) - MU) @ np.linalg.solve(K, to_host_array(x) - MU),
        rtol=2e-9,
        atol=2e-9,
    )
    other = Gaussian.from_covariance(stx.diag(a([1.1, 2.2, 1.7])), mean=a(-MU))
    C = np.diag([1.1, 2.2, 1.7])
    expected_kl = 0.5 * (
        np.trace(np.linalg.solve(C, K))
        - 3
        + (2 * MU) @ np.linalg.solve(C, 2 * MU)
        + np.linalg.slogdet(C)[1]
        - np.linalg.slogdet(K)[1]
    )
    assert_close(g.kl_divergence.results(other).unwrap(), expected_kl, rtol=2e-9, atol=2e-9)
    fused, log_z = g.density_product.results(other).unwrap()
    cov = np.linalg.inv(np.linalg.inv(K) + np.linalg.inv(C))
    assert_close(
        fused.mean.results().unwrap(),
        cov @ (np.linalg.solve(K, MU) - np.linalg.solve(C, MU)),
        rtol=2e-9,
        atol=2e-9,
    )
    assert_close(fused.variance.results().unwrap(), np.diag(cov), rtol=2e-9, atol=2e-9)
    assert_close(log_z, multivariate_normal.logpdf(MU, -MU, K + C), rtol=2e-9, atol=2e-9)
    assert_close(
        g.log_prob.results(x).unwrap() + other.log_prob.results(x).unwrap(),
        log_z + fused.log_prob.results(x).unwrap(),
        rtol=2e-9,
        atol=2e-9,
    )


@pytest.mark.slow
@pytest.mark.parametrize("canonical", [False, True])
def test_multioutput_and_event_axes(backend, canonical):
    a = backend.array
    mu = np.stack([MU, -MU], axis=1)
    g = (
        Gaussian.from_precision(stx.dense(a(np.linalg.inv(K))), linear=a(np.linalg.solve(K, mu)))
        if canonical
        else Gaussian.from_covariance(stx.dense(a(K)), mean=a(mu))
    )
    assert_close(g.mean.results().unwrap(), mu, rtol=2e-9, atol=2e-9)
    x = a(mu + 0.3)
    assert_close(
        g.log_prob.results(x).unwrap(),
        [multivariate_normal.logpdf(to_host_array(x)[:, i], mu[:, i], K) for i in range(2)],
        rtol=2e-9,
        atol=2e-9,
    )
    draws = g.sample.results(32, num_samples=4).unwrap()
    assert draws.shape == (3, 2, 4)
    assert g.sample.results(32).unwrap().shape == (3, 2)
    assert g.sample.results(32, num_samples=0).unwrap().shape == (3, 2, 0)
    density = g.log_prob.results(draws).unwrap()
    assert density.shape == (2, 4)
    assert_close(
        g.unwhiten.results(g.whiten.results(draws).unwrap()).unwrap(),
        to_host_array(draws),
        rtol=2e-9,
        atol=2e-9,
    )
    observed = np.array([[0.5, 0.8], [-0.4, 0.2]])
    posterior = g.condition(stx.dense(a(H)), a(observed), noise=0.3)
    cov = np.linalg.inv(np.linalg.inv(K) + H.T @ H / 0.3)
    assert_close(
        posterior.mean.results().unwrap(),
        cov @ (np.linalg.solve(K, mu) + H.T @ observed / 0.3),
        rtol=2e-9,
        atol=2e-9,
    )
    square = np.arange(9.0).reshape(3, 3) / 10
    single = Gaussian.from_covariance(stx.dense(a(K)), mean=a(MU), event_axis=1)
    assert_close(
        single.log_prob.results(a(square)).unwrap(),
        multivariate_normal.logpdf(square, MU, K),
        rtol=2e-9,
        atol=2e-9,
    )
    assert_close(
        single.log_prob.results(a(square), event_axis=0).unwrap(),
        multivariate_normal.logpdf(square.T, MU, K),
        rtol=2e-9,
        atol=2e-9,
    )
    assert_close(
        single.unwhiten.results(single.whiten.results(a(square)).unwrap()).unwrap(),
        square,
        rtol=2e-9,
        atol=2e-9,
    )


@pytest.mark.slow
@pytest.mark.parametrize("real_covariance", [False, True])
def test_complex_circular_normal(backend, real_covariance):
    a = backend.array
    C = K.astype(complex)
    if not real_covariance:
        C[0, 1] += 0.2j
        C[1, 0] -= 0.2j
    else:
        C = K
    mu = MU + 0.3j
    g = Gaussian.from_covariance(stx.dense(a(C)), mean=a(mu))
    x = MU + np.array([0.2j, -0.3j, 0.4])
    delta = x - mu
    expected = (
        -3 * np.log(np.pi)
        - np.linalg.slogdet(C)[1]
        - np.vdot(delta, np.linalg.solve(C, delta)).real
    )
    assert_close(g.log_prob.results(a(x)).unwrap(), expected, rtol=2e-9, atol=2e-9)
    draws = to_host_array(g.sample.results(42, num_samples=24000).unwrap()) - mu[:, None]
    assert_close(draws @ draws.conj().T / draws.shape[1], C, rtol=0, atol=0.06)
    assert_close(draws @ draws.T / draws.shape[1], np.zeros((3, 3)), rtol=0, atol=0.06)
    assert_close(
        g.unwhiten.results(g.whiten.results(a(x)).unwrap()).unwrap(),
        x,
        rtol=2e-9,
        atol=2e-9,
    )
    other = Gaussian.from_covariance(stx.dense(a(2 * C)), mean=a(-mu))
    expected_kl = 1.5 - 3 + np.vdot(2 * mu, np.linalg.solve(2 * C, 2 * mu)).real + 3 * np.log(2)
    assert_close(g.kl_divergence.results(other).unwrap(), expected_kl, rtol=2e-9, atol=2e-9)
    A = H + 0.1j
    posterior = g.condition(
        stx.dense(a(A)), a([0.4 + 0.2j, -0.2j]), noise_precision=stx.positive_scalar(2.0)
    )
    cov = np.linalg.inv(np.linalg.inv(C) + 2 * A.conj().T @ A)
    mean = cov @ (np.linalg.solve(C, mu) + 2 * A.conj().T @ np.array([0.4 + 0.2j, -0.2j]))
    assert_close(posterior.mean.results().unwrap(), mean, rtol=2e-9, atol=2e-9)
    assert_close(posterior.variance.results().unwrap(), np.diag(cov).real, rtol=2e-9, atol=2e-9)


def test_factored_whitened_conditioning_and_mask(backend):
    a = backend.array
    g = Gaussian.from_covariance(
        stx.dense(a(K)), mean=a(MU), limits=stx.Limits(max_dense_entries=4)
    ).factor()
    weight = stx.diag(a([2.0, 0.0]))
    posterior = g.condition(stx.dense(a(H)), a([0.4, 100.0]), noise_precision=weight)
    C = np.linalg.inv(np.linalg.inv(K) + H.T @ np.diag([2.0, 0.0]) @ H)
    mu = C @ (np.linalg.solve(K, MU) + H.T @ np.array([0.8, 0.0]))
    assert_close(posterior.mean.results().unwrap(), mu, rtol=2e-9, atol=2e-9)
    assert_close(posterior.variance.results().unwrap(), np.diag(C), rtol=2e-9, atol=2e-9)
    assert_close(
        posterior.log_prob.results(a(MU)).unwrap(),
        multivariate_normal.logpdf(MU, mu, C),
        rtol=2e-9,
        atol=2e-9,
    )
    assert_close(
        np.cov(to_host_array(posterior.sample.results(3, num_samples=16000).unwrap())),
        C,
        rtol=0,
        atol=0.07,
    )


def test_fixed_structure_scan_and_grad():
    def run(scale):
        initial = Gaussian.from_covariance(
            stx.diag(jnp.array([1.0, 2.0, 3.0]) * scale),
            mean=jnp.asarray(MU),
            limits=stx.Limits(max_dense_entries=9),
        ).online()
        h = jnp.arange(18.0).reshape(6, 1, 3) / 20
        y = jnp.linspace(-0.2, 0.4, 6)[:, None]

        def step(state, values):
            row, observed = values
            updated = state.condition(
                stx.dense(row), observed, noise=stx.positive_scalar(jnp.array(0.4))
            )
            assert jax.tree.structure(updated) == jax.tree.structure(initial)
            return updated, updated.mean()

        final, means = jax.lax.scan(step, initial, (h, y))
        batch = initial.as_gaussian().condition(stx.dense(h[:, 0]), y[:, 0], noise=0.4)
        return final.mean(), final.variance(), batch.mean(), means

    mean, variance, reference, means = jax.jit(run)(1.0)
    assert_close(mean, reference, rtol=2e-9, atol=2e-9)
    assert means.shape == (6, 3) and np.all(variance > 0)
    assert np.isfinite(jax.grad(lambda v: run(v)[0].sum())(1.0))


@pytest.mark.slow
@pytest.mark.parametrize("inverse", [False, True])
def test_student_density_sampling_marginal_and_conditional(backend, inverse):
    name, a = backend.name, backend.array
    build = StudentT.from_inverse_scale if inverse else StudentT.from_scale
    g = build(
        7.0, stx.dense(a(np.linalg.inv(K) if inverse else K)), loc=a(MU), verify_residuals=False
    )
    x = np.array([0.8, -0.3, 0.2])
    assert_close(
        g.log_prob.results(a(x)).unwrap(),
        multivariate_t.logpdf(x, MU, K, 7),
        rtol=2e-9,
        atol=2e-9,
    )
    assert_close(g.variance.results().unwrap(), 7 / 5 * np.diag(K), rtol=2e-9, atol=2e-9)
    key = np.random.default_rng(31) if name == "numpy" else 31
    if name == "torch":
        torch = pytest.importorskip("torch")

        key = torch.Generator().manual_seed(31)
    draws = to_host_array(g.sample.results(key, num_samples=24000).unwrap())
    assert_close(draws.mean(axis=1), MU, rtol=0, atol=0.04)
    assert_close(np.cov(draws), 7 / 5 * K, rtol=0, atol=0.12)
    marginal = g.marginal([2, 0])
    assert_close(
        marginal.log_prob.results(a(x[[2, 0]])).unwrap(),
        multivariate_t.logpdf(x[[2, 0]], MU[[2, 0]], K[np.ix_([2, 0], [2, 0])], 7),
        rtol=2e-9,
        atol=2e-9,
    )
    conditional = g.condition_on_coordinates([1], a([0.6]))
    remaining = [0, 2]
    expected_mu = MU[remaining] + K[remaining, 1] / K[1, 1] * (0.6 - MU[1])
    schur = K[np.ix_(remaining, remaining)] - np.outer(K[remaining, 1], K[1, remaining]) / K[1, 1]
    expected_scale = (7 + (0.6 - MU[1]) ** 2 / K[1, 1]) / 8 * schur
    assert_close(conditional.df, 8, rtol=2e-9, atol=2e-9)
    assert_close(conditional.mean.results().unwrap(), expected_mu, rtol=2e-9, atol=2e-9)
    assert_close(
        conditional.variance.results().unwrap(),
        8 / 6 * np.diag(expected_scale),
        rtol=2e-9,
        atol=2e-9,
    )
    assert_close(
        conditional.log_prob.results(a(x[remaining])).unwrap(),
        multivariate_t.logpdf(x[remaining], expected_mu, expected_scale, 8),
        rtol=2e-9,
        atol=2e-9,
    )


def test_method_configuration_precision_and_statuses(backend):
    a = backend.array
    operator = stx.diag(a(np.array([1e-5, 1.0, 2.0], dtype=np.float32)))
    model = Gaussian.from_covariance(
        operator, verify_residuals=False, limits=stx.Limits(working_dtype="float64")
    )
    result = model.log_prob.results(a(np.ones(3, dtype=np.float32)))
    assert model.limits.working_dtype == "float64"
    assert to_host_array(result.value).dtype == np.float32
    assert_close(
        result.unwrap(),
        multivariate_normal.logpdf(np.ones(3), cov=np.diag(to_host_array(operator.values))),
        rtol=1e-7,
        atol=2e-9,
    )
    methods = {
        Apply: stx.methods.CG(rtol=1e-10),
        LogDet: stx.methods.SLQ(16, num_steps=3),
        DiagonalEntries: stx.methods.XDiag(8),
    }
    model = Gaussian.from_covariance(
        stx.diag(a([1.0, 2.0, 3.0])), method=methods, verify_residuals=False
    )
    assert_close(
        model.log_prob.results(a([1.0, 1.0, 1.0]), key=0).unwrap(),
        multivariate_normal.logpdf(np.ones(3), cov=np.diag([1.0, 2.0, 3.0])),
        rtol=2e-9,
        atol=1e-7,
    )
    for key in (0, 2, 3):
        estimate = model.variance.results(key=key)
        assert_close(estimate.unwrap(), [1.0, 2.0, 3.0], rtol=2e-9, atol=2e-9)
        np.testing.assert_array_equal(to_host_array(estimate.diagnostics.standard_error), 0)
    cg = Gaussian.from_precision(
        stx.diag(a([1.0, 2.0, 3.0])), linear=a([1.0, 1.0, 1.0]), method=stx.methods.CG(rtol=1e-10)
    )
    assert_close(cg.mean.results().unwrap(), [1.0, 0.5, 1 / 3], rtol=2e-9, atol=2e-9)
    with pytest.raises(ValueError, match="exactly one"):
        model.condition(stx.identity(3), a([1.0, 1.0, 1.0]), noise=1.0, noise_precision=1.0)


def test_jit_promises_and_student_condition_gradient():
    @jax.jit
    def evaluate(weight, df):
        g = Gaussian.from_covariance(stx.diag(jnp.ones(3)), verify_residuals=False)
        p = g.condition(stx.identity(3), jnp.ones(3), noise_precision=stx.positive_scalar(weight))
        t = StudentT.from_scale(df, stx.dense(jnp.asarray(K))).condition_on_coordinates(
            [1], jnp.array([0.3])
        )
        return (
            p.mean.results(),
            p.variance.results(),
            t.log_prob.results(jnp.zeros(2)),
            t.sample.results(4),
        )

    for result in evaluate(-1.0, -1.0):
        assert np.all(result.status == stx.Status.VIOLATED)
        assert np.isnan(result.value).all()
    mean, variance, density, sample = evaluate(1.0, 5.0)
    np.testing.assert_allclose(mean.unwrap(), 0.5)
    np.testing.assert_allclose(variance.unwrap(), 0.5)
    assert np.isfinite(sample.unwrap()).all()

    def log_conditional(df):
        # Conditional density is the ratio of joint and marginal densities.
        joint = multivariate_t.logpdf([0.0, 0.3, 0.0], shape=K, df=df)
        marginal = multivariate_t.logpdf([0.3], shape=K[1:2, 1:2], df=df)
        return joint - marginal

    np.testing.assert_allclose(density.unwrap(), log_conditional(5.0), rtol=1e-12)
    derivative = jax.grad(lambda df: evaluate(1.0, df)[2].value)(5.0)
    h = 1e-4
    expected = (log_conditional(5.0 + h) - log_conditional(5.0 - h)) / (2 * h)
    np.testing.assert_allclose(derivative, expected, rtol=1e-7, atol=1e-10)


@pytest.mark.torch
def test_torch_autograd():
    torch = pytest.importorskip("torch")

    with stx.use_backend("torch"):
        entries = torch.tensor([1.3, 2.1, 1.7], dtype=torch.float64, requires_grad=True)
        x = torch.tensor(MU, dtype=torch.float64)
        gaussian = Gaussian.from_covariance(stx.diag(entries))
        student = StudentT.from_scale(
            torch.tensor(6.0, dtype=torch.float64, requires_grad=True),
            stx.diag(entries),
            limits=stx.Limits(max_dense_entries=9),
        )
        draws = student.sample.results(17, num_samples=2).unwrap()
        value = (
            gaussian.log_prob.results(x).unwrap()
            + student.condition_on_coordinates([1], x[1:2]).log_prob.results(x[[0, 2]]).unwrap()
            + draws.sum()
        )
        value.backward()
        # The conditional score is the joint score minus the marginal
        # score. Each sample coordinate scales with sqrt(entries[i]).
        d = entries.detach()
        squared = x.square() / d
        normal = (squared - 1) / (2 * d)
        conditional = (9 * squared / (6 + squared.sum()) - 1) / (2 * d)
        conditional[1] -= (7 * squared[1] / (6 + squared[1]) - 1) / (2 * d[1])
        expected = normal + conditional + draws.detach().sum(dim=1) / (2 * d)
        torch.testing.assert_close(entries.grad, expected, rtol=1e-12, atol=1e-12)


def test_factored_diagonal_zero_form_and_default_sample_reuse():
    g = Gaussian.from_covariance(
        stx.diag(jnp.array([1.0, 2.0, 3.0])), limits=stx.Limits(max_dense_entries=0)
    ).factor()
    posterior = g.condition(
        stx.identity(3), jnp.ones(3), noise_precision=stx.diag(jnp.array([2.0, 0.0, 1.0]))
    )
    assert_close(posterior.mean.results().unwrap(), [1 / 3 * 2, 0.0, 3 / 4], rtol=2e-9, atol=2e-9)
    assert_close(posterior.variance.results().unwrap(), [1 / 3, 2.0, 3 / 4], rtol=2e-9, atol=2e-9)
    assert posterior.sample.results(3).unwrap().shape == (3,)
    dense = Gaussian.from_covariance(
        stx.dense(jnp.asarray(K)), limits=stx.Limits(max_dense_entries=0)
    ).factor()
    with stx.api.record_plans() as report:
        dense.sample.results(12).unwrap()
        dense.log_prob.results(jnp.ones(3)).unwrap()
    assert not report.duplicate_factorizations


@pytest.mark.slow
@pytest.mark.parametrize("precision", [False, True])
def test_lanczos_sampling_and_whitening(backend, precision):
    a = backend.array
    build = Gaussian.from_precision if precision else Gaussian.from_covariance
    kwargs = {"mean": a(MU)}
    operator = stx.dense(a(np.linalg.inv(K) if precision else K))
    g = build(
        operator,
        **kwargs,
        method=stx.methods.Lanczos(rtol=1e-9, num_steps=3),
        limits=stx.Limits(max_dense_entries=0),
    )
    x = a(np.array([0.5, -0.8, 0.3]))
    assert_close(
        g.unwhiten.results(g.whiten.results(x).unwrap()).unwrap(),
        to_host_array(x),
        rtol=2e-9,
        atol=1e-8,
    )
    draws = g.sample.results(73, num_samples=5).unwrap()
    assert draws.shape == (3, 5) and np.isfinite(to_host_array(draws)).all()
    assert_close(
        g.sample.results(73, num_samples=5).unwrap(),
        to_host_array(draws),
        rtol=2e-9,
        atol=2e-9,
    )
    short = build(
        operator,
        **kwargs,
        method=stx.methods.Lanczos(rtol=1e-14, num_steps=1),
        limits=stx.Limits(max_dense_entries=0),
    )
    failed = short.sample.results(73)
    assert np.all(to_host_array(failed.status) != stx.Status.OK)
    assert np.isnan(to_host_array(failed.value)).all()


def test_masked_condition_jit_gradient_and_fixed_failure_status():
    H = stx.dense(jnp.array([[1.0, 0.2, -0.4], [0.0, 0.6, 1.0]]))

    def loss(variance):
        prior = Gaussian.from_covariance(
            stx.dense(jnp.asarray(K)), limits=stx.Limits(max_dense_entries=4)
        ).factor()
        weight = stx.diag(jnp.array([1.0, 0.0]) / stx.positive_scalar(variance))
        posterior = prior.condition(H, jnp.array([0.4, 8.0]), noise_precision=weight)
        return posterior.log_prob(jnp.asarray(MU))

    derivative = jax.jit(jax.grad(loss))(0.5)
    step = 1e-5
    assert_close(
        derivative, (loss(0.5 + step) - loss(0.5 - step)) / (2 * step), rtol=2e-9, atol=1e-7
    )
    initial = Gaussian.from_covariance(stx.dense(jnp.asarray(K))).online()

    failed = jax.jit(
        lambda noise: initial.condition(
            stx.identity(3), jnp.ones(3), noise=stx.positive_scalar(noise)
        ).mean.results()
    )

    result = failed(-1.0)
    assert np.all(result.status == stx.Status.VIOLATED) and np.isnan(result.value).all()


def test_jit_method_mapping_and_single_estimator():
    method = {Apply: stx.methods.CG(rtol=1e-10), LogDet: stx.methods.SLQ(8, num_steps=3)}

    @jax.jit
    def evaluate(diagonal):
        g = Gaussian.from_precision(
            stx.diag(diagonal), linear=jnp.ones(3), method=method, verify_residuals=False
        )
        return g.log_prob.results(jnp.zeros(3), key=jax.random.key(0))

    assert_close(
        evaluate(jnp.array([1.0, 2.0, 3.0])).unwrap(),
        multivariate_normal.logpdf(np.zeros(3), [1.0, 0.5, 1 / 3], np.diag([1.0, 0.5, 1 / 3])),
        rtol=2e-9,
        atol=2e-9,
    )
    g = Gaussian.from_covariance(
        stx.diag(jnp.array([1.0, 2.0, 3.0])), method=stx.methods.SLQ(8, num_steps=3)
    )
    assert_close(
        g.log_prob.results(jnp.ones(3), key=jax.random.key(0)).unwrap(),
        multivariate_normal.logpdf(np.ones(3), cov=np.diag([1.0, 2.0, 3.0])),
        rtol=2e-9,
        atol=2e-9,
    )


def test_student_multioutput_configuration_and_invalid_solves(backend):
    a = backend.array
    loc = np.stack([MU, -MU], axis=1)
    for build, entries in (
        (StudentT.from_scale, K),
        (StudentT.from_inverse_scale, np.linalg.inv(K)),
    ):
        student = build(
            6.0,
            stx.dense(a(entries)),
            loc=a(loc),
            verify_residuals=False,
            limits=stx.Limits(working_dtype="float64"),
            event_axis=0,
        )
        assert_close(student.mean.results().unwrap(), loc, rtol=2e-9, atol=2e-9)
        assert student.sample.results(9, num_samples=4).unwrap().shape == (3, 2, 4)
        assert_close(
            student.log_prob.results(a(loc)).unwrap(),
            [multivariate_t.logpdf(loc[:, i], loc[:, i], K, 6.0) for i in range(2)],
            rtol=2e-9,
            atol=2e-9,
        )
        assert student.marginal([0, 2]).verify_residuals is False
        assert student.limits.working_dtype == "float64"
    bad = StudentT.from_scale(a(-1.0), stx.dense(a(K)))
    conditional = bad.condition_on_coordinates([1], a([0.2]))
    for answer in (
        conditional.mean.results(),
        conditional.variance.results(),
        conditional.log_prob.results(a([0.0, 0.0])),
        conditional.sample.results(2),
    ):
        assert np.all(to_host_array(answer.status) == stx.Status.VIOLATED)
        assert np.isnan(to_host_array(answer.value)).all()


def test_complex_precision_and_product(backend):
    a = backend.array
    C = K.astype(complex)
    C[0, 1] += 0.2j
    C[1, 0] -= 0.2j
    mu = MU + 0.3j
    covariance = Gaussian.from_covariance(stx.dense(a(C)), mean=a(mu))
    for kwargs in ({"mean": a(mu)}, {"linear": a(np.linalg.solve(C, mu))}):
        precision = Gaussian.from_precision(stx.dense(a(np.linalg.inv(C))), **kwargs)
        assert_close(
            precision.log_prob.results(a(mu + 0.2j)).unwrap(),
            to_host_array(covariance.log_prob.results(a(mu + 0.2j)).unwrap()),
            rtol=2e-9,
            atol=2e-9,
        )
        assert_close(
            precision.unwhiten.results(precision.whiten.results(a(mu + 0.2j)).unwrap()).unwrap(),
            mu + 0.2j,
            rtol=2e-9,
            atol=2e-9,
        )
        fused, normalizer = covariance.density_product.results(precision).unwrap()
        assert_close(fused.mean.results().unwrap(), mu, rtol=2e-9, atol=2e-9)
        assert_close(fused.variance.results().unwrap(), np.diag(C).real / 2, rtol=2e-9, atol=2e-9)
        assert_close(
            normalizer + fused.log_prob.results(a(mu)).unwrap(),
            to_host_array(2 * covariance.log_prob.results(a(mu)).unwrap()),
            rtol=2e-9,
            atol=2e-9,
        )


def test_structured_pushforward_no_dense_formation():
    n = 100
    diagonal = jnp.linspace(1.0, 2.0, n)
    basis = jnp.arange(n, dtype=float)[:, None] / n
    observation = jnp.stack([jnp.linspace(0.0, 0.5, n), jnp.linspace(-0.2, 0.2, n)])
    g = Gaussian.from_covariance(
        stx.diag(diagonal, stx.positive_definite) + stx.low_rank(basis),
        limits=stx.Limits(max_dense_entries=0),
    )
    value = g.pushforward(stx.dense(observation)).variance.results().unwrap()
    expected = np.sum(
        np.asarray(observation) ** 2 * np.asarray(diagonal)[None, :], axis=1
    ) + np.sum(np.asarray(observation @ basis) ** 2, axis=1)
    assert_close(value, expected, rtol=2e-9, atol=2e-9)


def test_fusion_and_kl_monte_carlo():
    with stx.use_backend("numpy"):
        first = Gaussian.from_covariance(stx.dense(K), mean=MU)
        second = Gaussian.from_covariance(stx.diag(np.array([1.1, 2.2, 1.7])), mean=-MU)
        _, log_z = first.density_product.results(second).unwrap()
        draws = first.sample.results(313, num_samples=24000).unwrap()
        log_p, log_q = (
            first.log_prob.results(draws).unwrap(),
            second.log_prob.results(draws).unwrap(),
        )
        assert_close(
            (log_p - log_q).mean(),
            first.kl_divergence.results(second).unwrap(),
            rtol=2e-9,
            atol=0.04,
        )
        assert_close(np.exp(log_q).mean(), np.exp(log_z), rtol=2e-9, atol=0.0004)


def test_large_scale_methods_without_formation():
    with stx.use_backend("numpy"):
        n = 100_000
        methods = {
            Apply: stx.methods.CG(rtol=1e-10),
            LogDet: stx.methods.SLQ(2, num_steps=2),
            DiagonalEntries: stx.methods.XDiag(4),
        }
        model = Gaussian.from_covariance(
            stx.diag(np.full(n, 2.0)), method=methods, limits=stx.Limits(max_dense_entries=0)
        )
        assert_close(
            model.log_prob.results(np.ones(n), key=0).unwrap(),
            -0.5 * n * (0.5 + np.log(4 * np.pi)),
            rtol=1e-9,
            atol=2e-9,
        )
        estimate = model.variance.results(key=0)
        assert np.all(estimate.ok) and estimate.value.shape == (n,)
        assert_close(estimate.value.mean(), 2.0, rtol=2e-9, atol=0.001)


def test_factored_multioutput_with_zero_prior(backend):
    a = backend.array
    prior = Gaussian.from_covariance(
        stx.dense(a(K)), limits=stx.Limits(max_dense_entries=4)
    ).factor()
    y = np.array([[0.2, 0.4], [-0.3, 0.1]])
    posterior = prior.condition(stx.dense(a(H)), a(y), noise=0.4)
    C = np.linalg.inv(np.linalg.inv(K) + H.T @ H / 0.4)
    mu = C @ H.T @ y / 0.4
    assert_close(posterior.mean.results().unwrap(), mu, rtol=2e-9, atol=2e-9)
    assert_close(
        posterior.log_prob.results(a(mu)).unwrap(),
        [multivariate_normal.logpdf(mu[:, i], mu[:, i], C) for i in range(2)],
        rtol=2e-9,
        atol=2e-9,
    )
    assert posterior.sample.results(11, num_samples=3).unwrap().shape == (3, 2, 3)
    independent = Gaussian.from_covariance(stx.dense(a(K)))
    shifted = Gaussian.from_covariance(stx.dense(a(K)), mean=a(mu))
    fused, log_z = independent.density_product.results(shifted).unwrap()
    assert_close(fused.mean.results().unwrap(), mu / 2, rtol=2e-9, atol=2e-9)
    assert_close(
        log_z,
        [multivariate_normal.logpdf(mu[:, i], np.zeros(3), 2 * K) for i in range(2)],
        rtol=2e-9,
        atol=2e-9,
    )
    assert_close(
        independent.kl_divergence.results(shifted).unwrap(),
        np.sum(mu * np.linalg.solve(K, mu), axis=0) / 2,
        rtol=2e-9,
        atol=2e-9,
    )


def test_student_condition_failed_solve_is_not_a_valid_law(backend):
    a = backend.array
    student = StudentT.from_scale(
        6.0, stx.diag(a([1.0, -1.0, 2.0])), limits=stx.Limits(max_dense_entries=4)
    )
    conditional = student.condition_on_coordinates([1], a([0.5]))
    for answer in (
        conditional.mean.results(),
        conditional.variance.results(),
        conditional.log_prob.results(a([0.2, 0.3])),
        conditional.sample.results(7),
    ):
        assert np.all(to_host_array(answer.status) == stx.Status.VIOLATED)
        assert np.isnan(to_host_array(answer.value)).all()


@pytest.mark.parametrize("check", [True, False])
def test_precision_sampling_preserves_the_draw_and_solve(check):
    diagonal, column = jnp.arange(2.0, 6.0), jnp.ones((4, 1))
    precision = stx.diag(diagonal, stx.positive_definite) + stx.low_rank(column)
    key = jax.random.key(7)
    rules = default_rules.without("sqrt_factor_inverse", "sample_inverse_whitened_update")
    query = stx.sample(stx.inv(precision), key, num_samples=2)
    plan = stx.plan(
        query, rules=rules, limits=stx.Limits(max_dense_entries=2), verify_residuals=check
    )
    assert "sample_precision" in plan.explain()
    # This exact draw/solve uses binary scaling only for its independent residual check.
    assert any(ins.op == "frexp" for ins in plan._program.body) == check
    rhs = stx.compute(stx.sample(precision, key, num_samples=2), rules=rules, errors="raise")
    matrix = np.diag(diagonal) + np.ones((4, 4))
    np.testing.assert_allclose(matrix @ plan(query, errors="raise"), rhs, atol=1e-12)


@pytest.mark.parametrize(*representative_cases(("form", ["covariance", "precision", "canonical"])))
def test_gaussian_density_moments_and_batches_smoke(form):
    test_gaussian_density_moments_and_batches(form)


@pytest.mark.parametrize(*representative_cases(("distribution", ["gaussian", "student"])))
def test_distributions_are_pytrees_under_jit_grad_and_vmap_smoke(distribution):
    test_distributions_are_pytrees_under_jit_grad_and_vmap(distribution)


@pytest.mark.parametrize(*representative_cases(("precision", [False, True])))
def test_algebra_three_backends_smoke(backend, precision):
    test_algebra_three_backends(backend, precision)


@pytest.mark.parametrize(*representative_cases(("canonical", [False, True])))
def test_multioutput_and_event_axes_smoke(backend, canonical):
    test_multioutput_and_event_axes(backend, canonical)


@pytest.mark.parametrize(*representative_cases(("real_covariance", [False, True])))
def test_complex_circular_normal_smoke(backend, real_covariance):
    test_complex_circular_normal(backend, real_covariance)


@pytest.mark.parametrize(*representative_cases(("inverse", [False, True])))
def test_student_density_sampling_marginal_and_conditional_smoke(backend, inverse):
    test_student_density_sampling_marginal_and_conditional(backend, inverse)


@pytest.mark.parametrize(*representative_cases(("precision", [False, True])))
def test_lanczos_sampling_and_whitening_smoke(backend, precision):
    test_lanczos_sampling_and_whitening(backend, precision)


@pytest.mark.parametrize(
    "values,status",
    [
        ([1.0, -0.1], stx.Status.VIOLATED),
        ([1.0, np.nan], stx.Status.UNRESOLVED),
        ([[1.0, 2.0], [2.0, 1.0]], stx.Status.VIOLATED),
        ([[1.0, 0.0], [0.2, 1.0]], stx.Status.VIOLATED),
        ([[1.0, 1.0], [1.0, 1.0]], stx.Status.OK),
    ],
)
def test_condition_checks_noise_precision(backend, values, status):
    array = backend.array
    values = array(values)
    precision = stx.diag(values) if values.ndim == 1 else stx.dense(values)
    h = stx.identity(2)
    posterior = Gaussian.from_covariance(h).condition(
        h, array([0.2, -0.4]), noise_precision=precision
    )
    assert posterior.mean.results().status == status


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("working_dtype", [None, "float64"])
def test_factored_condition_implicit_design_padded_and_rectangular(check, working_dtype):
    rng = np.random.default_rng(1)
    a = rng.normal(size=(8, 8))
    k = (0.2 * (a @ a.T) + np.eye(8)).astype(np.float32)
    design = rng.normal(size=(7, 8)) + 15 * np.outer(rng.normal(size=7), rng.normal(size=8))
    design = design.astype(np.float32)
    y = rng.normal(size=(7, 4)).astype(np.float32)
    prior = Gaussian.from_covariance(
        stx.dense(jnp.asarray(k)),
        verify_residuals=check,
        limits=stx.Limits(working_dtype=working_dtype),
    ).factor()
    precision = np.linalg.inv(k.astype(float))
    h = design @ precision
    reference = np.linalg.solve(precision + h.T @ h, h.T @ y)
    for padding in (0, 1, 2):
        cross = jnp.pad(design, ((0, padding), (0, 0)))
        observation = stx.dense(cross) @ stx.inv(prior.operator)
        weights = jnp.pad(jnp.ones(7, dtype=cross.dtype), (0, padding))
        observed = jnp.pad(y, ((0, padding), (0, 0)))
        answer = prior.condition(
            observation, observed, noise_precision=stx.diag(weights)
        ).mean.results()
        assert answer.value.dtype == jnp.float32
        np.testing.assert_array_equal(answer.status, np.zeros(4))
        accuracy = 1e-6 if working_dtype else 1e-3
        np.testing.assert_allclose(answer.value, reference, atol=accuracy, rtol=accuracy)
        if not check:
            assert np.isnan(answer.diagnostics.backward_error).all()
            assert np.isnan(answer.diagnostics.residual_norm).all()
        elif not padding:
            assert np.all(answer.diagnostics.backward_error <= 8 * 8 * np.finfo(np.float32).eps)


@pytest.mark.parametrize("rows", (1, 2, 3))
def test_condition_weight_derivative_at_a_masked_observation(rows):
    prior = Gaussian.from_covariance(stx.identity(2))
    observation = stx.dense(jnp.eye(rows, 2))
    y = jnp.arange(1.0, rows + 1)

    def mean(weight):
        weights = jnp.zeros(rows).at[0].set(weight)
        return prior.condition(observation, y, noise_precision=stx.diag(weights)).mean()[0]

    # The first posterior mean is w / (1 + w), including its right derivative at zero.
    value, derivative = jax.jit(jax.value_and_grad(mean))(0.0)
    np.testing.assert_allclose(value, 0)
    np.testing.assert_allclose(derivative, 1)


def test_nested_vmap_factored_condition_and_distribution_queries():
    scales = jnp.array([0.8, 1.2])
    priors = jax.vmap(
        lambda z: Gaussian.from_covariance(
            stx.dense(z * jnp.asarray(K)), verify_residuals=False
        ).factor()
    )(scales)
    cross = jnp.asarray(H) + jnp.arange(4).reshape(2, 2, 1, 1) * 0.04
    y = jnp.arange(8.0).reshape(2, 2, 2) / 3
    weights = jnp.array([0.6, 1.3])

    def condition(p, c, observed, w):
        return p.condition(stx.dense(c) @ stx.inv(p.operator), observed, noise_precision=w).factor()

    condition_all = jax.vmap(jax.vmap(condition, in_axes=(0, 0, 0, None)), in_axes=(None, 0, 0, 0))
    post = condition_all(priors, cross, y, weights)
    key = jax.random.key(9)
    point = jnp.asarray(MU)

    def queries(g):
        return (
            g.mean(),
            g.variance(),
            g.sample(key),
            g.log_prob(point),
            g.expected_quadratic_form(stx.identity(3)),
        )

    mean, variance, samples, density, quadratic = jax.jit(jax.vmap(jax.vmap(queries)))(post)
    prec = jnp.linalg.inv(scales[:, None, None] * jnp.asarray(K))
    h = cross @ prec
    gain = weights[:, None, None, None] * h.swapaxes(-1, -2)
    cov = jnp.linalg.inv(prec + gain @ h)
    expected = (cov @ gain @ y[..., None])[..., 0]
    assert np.isfinite(samples).all()
    assert_close(mean, expected, rtol=2e-9, atol=2e-9)
    assert_close(variance, jnp.diagonal(cov, axis1=-2, axis2=-1), rtol=2e-9, atol=2e-9)
    assert_close(quadratic, (expected**2).sum(-1) + variance.sum(-1), rtol=2e-9, atol=2e-9)
    for i, j in np.ndindex(2, 2):
        assert_close(
            density[i, j],
            multivariate_normal.logpdf(point, expected[i, j], cov[i, j]),
            rtol=2e-9,
            atol=2e-9,
        )
        prior = jax.tree.map(lambda leaf: leaf[j], priors)
        assert_close(
            samples[i, j],
            condition(prior, cross[i, j], y[i, j], weights[i]).sample(key),
            rtol=2e-9,
            atol=2e-9,
        )

    def loss(observed):
        models = condition_all(priors, cross, observed, weights)
        return jax.vmap(jax.vmap(lambda g: g.mean()))(models).sum()

    assert_close(jax.jit(jax.grad(loss))(y), (cov @ gain).sum(-2), rtol=2e-9, atol=2e-9)


def test_nested_vmap_student_condition_and_factor():
    scales = jnp.array([0.8, 1.2])
    observations = jnp.array([0.4, -0.3])
    priors = jax.vmap(lambda z: StudentT.from_scale(7, stx.dense(z * jnp.asarray(K))).factor())(
        scales
    )

    def condition(p, y):
        return p.condition_on_coordinates([1], y[None]).factor()

    def read(model):
        return (
            model.mean(),
            model.variance(),
            model.sample(7),
            model.log_prob(jnp.ones(2)),
        )

    def score(y):
        models = jax.vmap(jax.vmap(condition, in_axes=(0, None)), in_axes=(None, 0))(priors, y)
        return jax.vmap(jax.vmap(read))(models)

    outputs = jax.jit(score)(observations)
    for i, j in np.ndindex(2, 2):
        prior = jax.tree.map(lambda leaf: leaf[j], priors)
        single = read(condition(prior, observations[i]))
        for values, expected in zip(outputs, single, strict=True):
            np.testing.assert_allclose(values[i, j], expected, equal_nan=False)

    def loss(y):
        return score(y)[-1].sum()

    step = 1e-5
    assert_close(
        jax.jit(jax.grad(loss))(observations).sum(),
        (loss(observations + step) - loss(observations - step)) / (2 * step),
        rtol=2e-9,
        atol=1e-8,
    )


@pytest.mark.torch
def test_torch_nested_vmap_factored_gaussian_tree():
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        entries = torch.arange(1.0, 13.0).reshape(2, 2, 3)

        def build(x):
            return Gaussian.from_covariance(stx.diag(x), mean=x).factor()

        models = torch.vmap(torch.vmap(build))(entries)
        torch.testing.assert_close(torch.vmap(torch.vmap(lambda p: p.mean()))(models), entries)


@pytest.mark.parametrize("check", [False, True])
def test_condition_dense_noise_internal_status_stays_in_working_precision(check):
    k = jnp.asarray(K, dtype=jnp.float32)
    h = jnp.asarray(H, dtype=jnp.float32)
    prior = Gaussian.from_covariance(
        stx.dense(k), verify_residuals=check, limits=stx.Limits(working_dtype="float64")
    ).factor()
    weight = jnp.ones((2, 2), dtype=k.dtype)
    y = jnp.array([0.4, -0.2], dtype=k.dtype)
    precision = np.linalg.inv(np.asarray(k, dtype=float))
    design = np.asarray(h, dtype=float)
    gain = design.T @ np.asarray(weight)
    reference = np.linalg.solve(precision + gain @ design, gain @ np.asarray(y))
    for observed in (y, jnp.stack((y, y * jnp.nan, -y), axis=1)):
        answer = prior.condition(
            stx.dense(h), observed, noise_precision=stx.dense(weight)
        ).mean.results()
        assert answer.value.dtype == k.dtype
        if observed.ndim == 1:
            assert answer.status.shape == () and answer.status == stx.Status.OK
            np.testing.assert_allclose(answer.value, reference, atol=1e-7)
        else:
            np.testing.assert_array_equal(
                answer.status, [stx.Status.OK, stx.Status.UNRESOLVED, stx.Status.OK]
            )
            assert np.isnan(answer.value[:, 1]).all()
            np.testing.assert_allclose(
                answer.value[:, [0, 2]], np.stack((reference, -reference), axis=1), atol=1e-7
            )


@pytest.mark.parametrize("check", [False, True])
def test_singular_precision_preserves_gaussian_update(backend, check):
    array = backend.array
    eye = np.eye(4, dtype=np.float32)
    v = np.ones((3, 1), dtype=np.float32)
    y = np.arange(1, 4, dtype=np.float32)
    prior = Gaussian.from_covariance(stx.dense(array(eye)), verify_residuals=check)
    saved = prior.factor()
    observation = stx.dense(array(eye[:3]))
    gram = stx.low_rank(array(v))
    dense = stx.dense(array(v @ v.T))
    for g in (prior, saved):
        for w in (gram, dense):
            answer = g.condition(observation, array(y), noise_precision=w).mean.results()
            assert_close(answer.unwrap(), [1.5, 1.5, 1.5, 0], rtol=2e-9, atol=2e-6)
    padded = saved.condition(
        stx.dense(array(eye)),
        array(np.append(y, np.float32(4))),
        noise_precision=stx.low_rank(array(np.pad(v, ((0, 1), (0, 0))))),
    )
    assert_close(padded.mean.results().unwrap(), [1.5, 1.5, 1.5, 0], rtol=2e-9, atol=2e-6)
    # The rectangular factor only needs a 1×1 solve even for a complex weight.
    v = np.array([[1], [1j], [-1]], dtype=np.complex64)
    narrow = Gaussian.from_covariance(
        stx.dense(array(eye)), verify_residuals=check, limits=stx.Limits(max_dense_entries=1)
    ).factor()
    answer = narrow.condition(
        observation, array(y), noise_precision=stx.low_rank(array(v))
    ).mean.results()
    gain = eye[:3].T @ v @ v.conj().T
    reference = np.linalg.solve(np.eye(4) + gain @ eye[:3], gain @ y)
    assert_close(answer.unwrap(), reference, rtol=2e-9, atol=2e-6)


@pytest.mark.parametrize("check", [False, True])
def test_scalar_zero_precision_ignores_observation(backend, check):
    array = backend.array
    eye = np.eye(2, dtype=np.float32)
    prior = Gaussian.from_covariance(
        stx.dense(array(eye)), mean=array(eye[1]), verify_residuals=check
    )
    h, y = stx.dense(array(eye[:1])), array(eye[0, :1])
    zero = array(np.float32(0))
    for w in (0.0, zero, stx.diag(array(np.zeros(1, dtype=np.float32)))):
        posterior = prior.condition(h, y, noise_precision=w)
        assert_close(posterior.mean.results().unwrap(), eye[1], rtol=2e-9, atol=2e-9)
        assert_close(posterior.variance.results().unwrap(), [1, 1], rtol=2e-9, atol=2e-9)
    with pytest.raises(ValueError, match="nonnegative"):
        prior.condition(h, y, noise_precision=-1.0)
    assert (
        prior.condition(h, y, noise_precision=array(np.float32(-1))).mean.results().status
        == stx.Status.VIOLATED
    )
    assert (
        prior.condition(h, y, noise_precision=stx.positive_scalar(zero)).mean.results().status
        == stx.Status.VIOLATED
    )
    assert prior.condition(h, y, noise=zero).mean.results().status == stx.Status.VIOLATED


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize(
    "h,mu,y,rank",
    [
        ([[1]], [1e8], [1], 1),
        ([[1, 2], [2, -1]], [1e8, -1e8], [1, 2], 2),
        ([[1, 2, 3], [2, 4, 6]], [1e8, 2e8, 3e8], [1, 2], 1),
        ([[1, 0, 0], [2, 0, 0]], [1e8, 3, -4], [1, 2], 1),
    ],
)
def test_exact_condition_large_prior_mean(backend, check, h, mu, y, rank):
    array = backend.array
    h, mu, y = (np.asarray(x, dtype=np.float32) for x in (h, mu, y))
    prior = Gaussian.from_covariance(
        stx.dense(array(np.eye(mu.size, dtype=np.float32))), mean=array(mu), verify_residuals=check
    )
    answer = prior.condition(stx.dense(array(h)), array(y), rank=rank).mean.results()
    gain = np.linalg.pinv(h.astype(np.float64))
    reference = mu + gain @ (y - h.astype(np.float64) @ mu)
    assert_close(answer.unwrap(), reference, rtol=2e-9, atol=2e-6)
    assert_close(h @ to_host_array(answer.value), y, rtol=2e-9, atol=2e-6)
    assert "exact observation consistency" in answer.diagnostics.origin
    assert ("exact observation mean" in answer.diagnostics.origin) == check
    assert ("exact observation support" in answer.diagnostics.origin) == (check and rank < mu.size)


@pytest.mark.parametrize("check", [False, True])
def test_unattainable_exact_observations_still_violate(backend, check):
    array = backend.array
    prior = Gaussian.from_covariance(
        stx.identity(2, dtype=np.float32),
        mean=array(np.array([1e8, 1], dtype=np.float32)),
        verify_residuals=check,
    )
    h = stx.dense(array(np.array([[1, 0], [1, 0]], dtype=np.float32)))
    y = array(np.array([1, 2], dtype=np.float32))
    posterior = prior.condition(h, y, rank=1)
    assert posterior.mean.results().status == stx.Status.VIOLATED
    assert isinstance(posterior.covariance, stx.operators.Guarded)
    variance = stx.results(
        stx.diagonal(posterior.covariance), limits=stx.Limits(max_dense_entries=4)
    )
    assert np.all(to_host_array(variance.status) == stx.Status.VIOLATED)
    assert np.isnan(to_host_array(variance.value)).all()
    assert prior.condition(h, y * 0, rank=0).mean.results().status == stx.Status.VIOLATED


@pytest.mark.parametrize("check", [False, True])
def test_exact_condition_large_correlated_mean(backend, check):
    array = backend.array
    k = np.array([[2, 1, 0], [1, 4, 1], [0, 1, 3]], dtype=np.float32)
    h = np.eye(3, dtype=np.float32)[:2]
    y = np.array([1, 2], dtype=np.float32)
    cross = k @ h.T
    mu = cross @ (1e8 * y)
    prior = Gaussian.from_covariance(stx.dense(array(k)), mean=array(mu), verify_residuals=check)
    posterior = prior.condition(stx.dense(array(h)), array(y))
    # The prior mean lies in the gain's range, so only the observation contributes.
    reference = cross @ np.linalg.solve((h @ cross).astype(float), y)
    assert_close(posterior.mean.results().unwrap(), reference, rtol=2e-9, atol=2e-6)
    assert posterior.rank == 1


def test_jitted_scalar_precision_accepts_zero_and_rejects_negative():
    prior = Gaussian.from_covariance(stx.identity(2))
    h = stx.dense(jnp.array([[1.0, 0.0]]))

    @jax.jit
    def update(weight):
        return prior.condition(h, jnp.ones(1), noise_precision=weight).mean.results()

    assert_close(update(jnp.array(0.0)).unwrap(), [0, 0], rtol=2e-9, atol=2e-9)
    assert update(jnp.array(-1.0)).status == stx.Status.VIOLATED


def test_dense_root_psd_tolerance_tracks_spectral_scale(backend):
    array = backend.array
    for scale in (1e-12, 1e12):
        for negative, expected in ((1e-8, stx.Status.OK), (1e-3, stx.Status.VIOLATED)):
            values = np.array([-negative, 1], dtype=np.float32) * scale
            root = stx.linalg.sqrtm(stx.dense(array(np.diag(values)), stx.positive_semidefinite))
            answer = stx.results(stx.apply(root, array(np.ones(2, dtype=np.float32))))
            assert answer.status == expected
            if expected == stx.Status.OK:
                assert_close(answer.value, [0, np.sqrt(values[1])], rtol=2e-6, atol=2e-9)


@pytest.mark.parametrize("code", (0, stx.Status.VIOLATED))
def test_gaussian_normalizes_integer_result_mean(code):
    with stx.use_backend("numpy"):
        mean = stx.Result(np.array([1, 2]), code, stx.Diagnostics(origin="input mean"))
        result = Gaussian.from_covariance(stx.identity(2), mean=mean).mean.results()
        assert result.value.dtype.kind == "f" and result.status == code
        assert "input mean" in result.diagnostics.origin
        if code:
            assert np.isnan(result.value).all()
        else:
            np.testing.assert_array_equal(result.value, mean.value)


@pytest.mark.parametrize(
    "method",
    [None, pytest.param(stx.methods.CG(rtol=1e-12, max_iterations=16), marks=pytest.mark.slow)],
)
def test_perturb_and_map_uses_the_same_key_and_original_precision(method):
    d = jnp.arange(2.0, 10.0)
    u = jnp.linspace(0.0, 1.0, 8)[:, None]
    p = stx.diag(d, stx.positive_definite) + stx.low_rank(u)
    matrix = np.diag(d) + np.asarray(u @ u.T)
    key = jax.random.key(5)
    query = stx.sample(stx.inv(p), key, num_samples=3, method=method)
    selected = stx.api.default_rules.without(
        "sqrt_factor_inverse", "sample_inverse_whitened_update"
    )
    plan = stx.plan(query, rules=selected, limits=stx.Limits(max_dense_entries=2))
    assert "sample_precision" in plan.explain(brief=True)
    assert all(tuple(ins.outputs[0].shape) != p.shape for ins in plan._program.body if ins.outputs)
    rhs = stx.compute(stx.sample(p, key, num_samples=3), rules=selected, errors="raise")
    answer = plan(query, errors="raise")
    np.testing.assert_allclose(matrix @ answer, rhs, atol=2e-12, rtol=2e-12)
    np.testing.assert_array_equal(answer, plan(query, errors="raise"))


def test_perturb_and_map_propagates_a_failed_precision_solve():
    d = jnp.array([1.0, 2.0, 4.0])
    p = stx.diag(d, stx.positive_definite) + stx.low_rank(jnp.ones((3, 1)))
    query = stx.sample(
        stx.inv(p),
        jax.random.key(1),
        method=stx.methods.CG(rtol=1e-12, max_iterations=1),
    )
    result = stx.results(query, rules=stx.api.default_rules, limits=stx.Limits(max_dense_entries=0))
    assert result.status == stx.Status.NOT_CONVERGED
    assert np.isnan(result.value).all()
