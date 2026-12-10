"""Wasserstein distances and fixed-rank exact Gaussian conditioning."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_close, to_host_array

import structax as stx
from structax.distributions import Gaussian


def _covariance(law):
    n = law.operator.shape[0]
    return stx.results(
        stx.dense_entries(law.covariance), limits=stx.Limits(max_dense_entries=n * n)
    )


def _sqrt(matrix):
    values, vectors = np.linalg.eigh(matrix)
    return (vectors * np.sqrt(values)) @ vectors.T


def _wasserstein(left, right):
    root = _sqrt(left)
    return np.trace(left + right) - 2 * np.trace(_sqrt(root @ right @ root))


@pytest.mark.parametrize("form", ["covariance", "canonical", "factored"])
def test_wasserstein_dense_and_banded(backend, form):
    array = backend.array
    upper = np.array([0.2, -0.3])
    left = np.diag([1.6, 2.0, 1.2]) + np.diag(upper, 1) + np.diag(upper, -1)
    right = np.array([[2.0, 0.3, -0.1], [0.3, 1.7, 0.2], [-0.1, 0.2, 1.2]])
    m1, m2 = np.arange(6).reshape(3, 2) / 5, np.arange(3) / 4
    first = Gaussian.from_covariance(
        stx.banded(tuple(map(array, (upper, np.diag(left).copy(), upper))), (-1, 0, 1)),
        mean=array(m1),
        limits=stx.Limits(max_dense_entries=9),
    )
    if form == "canonical":
        precision = np.linalg.inv(right)
        second = Gaussian.from_precision(stx.dense(array(precision)), array(precision @ m2))
    else:
        second = Gaussian.from_covariance(stx.dense(array(right)), mean=array(m2))
        if form == "factored":
            first, second = first.factor(), second.factor()
    reference = _wasserstein(left, right) + np.sum((m1 - m2[:, None]) ** 2, axis=0)
    assert_close(
        first.wasserstein2_squared.results(second).unwrap(),
        reference,
        rtol=5e-12,
        atol=5e-12,
    )
    assert_close(
        second.wasserstein2_squared.results(first).unwrap(),
        reference,
        rtol=5e-12,
        atol=5e-12,
    )
    assert_close(
        first.wasserstein2_squared.results(first).unwrap(),
        np.zeros(2),
        rtol=5e-12,
        atol=5e-12,
    )


def test_wasserstein_structured_without_full_formation(backend):
    array = backend.array
    a, b = np.array([[2.0, 0.2], [0.2, 1.0]]), np.array([[1.0, 0.3], [0.3, 1.5]])
    d, e = np.array([1.2, 2.5, 3.0]), np.array([3.5, 1.1, 2.0])
    left = stx.kron(stx.dense(array(a), stx.positive_definite), stx.diag(array(d)))
    right = stx.kron(stx.dense(array(b), stx.positive_definite), stx.diag(array(e)))
    limits = stx.Limits(max_dense_entries=4)
    law = Gaussian.from_covariance(left, limits=limits)
    first = np.kron(a, np.diag(d))
    for op, dense in [(right, np.kron(b, np.diag(e))), (2 * stx.identity(6), 2 * np.eye(6))]:
        other = Gaussian.from_covariance(op, limits=limits)
        assert_close(
            law.wasserstein2_squared.results(other).unwrap(),
            _wasserstein(first, dense),
            rtol=5e-12,
            atol=5e-12,
        )
    diag = Gaussian.from_precision(stx.diag(array(1 / d)), limits=stx.Limits(max_dense_entries=0))
    isotropic = Gaussian.from_covariance(stx.identity(3) * array(np.float64(2)), limits=limits)
    assert_close(
        diag.wasserstein2_squared.results(isotropic).unwrap(),
        np.sum((np.sqrt(d) - np.sqrt(2)) ** 2),
        rtol=5e-12,
        atol=5e-12,
    )


@pytest.mark.parametrize("structure", ["dense", "diagonal", "tensor"])
def test_wasserstein_near_equal(backend, structure):
    array = backend.array
    covariance = np.array([[2.0, 0.3], [0.3, 1.0]])
    scale = 1 + 2e-9

    def op(x):
        if structure == "diagonal":
            return stx.diag(array(np.diag(x).copy()))
        dense = stx.dense(array(x), stx.positive_definite)
        return stx.kron(dense, stx.identity(3)) if structure == "tensor" else dense

    if structure == "diagonal":
        covariance = np.diag(np.diag(covariance))
    first, second = (Gaussian.from_covariance(op(x)) for x in (covariance, scale * covariance))
    expected = ((scale - 1) / (np.sqrt(scale) + 1)) ** 2 * np.trace(covariance)
    expected *= 3 if structure == "tensor" else 1
    assert_close(first.wasserstein2_squared.results(second).unwrap(), expected, rtol=1e-5, atol=0)


def test_wasserstein_status_and_diagnostics(backend):
    array = backend.array
    loc = stx.Result(
        array(np.ones(2)),
        array(np.int32(stx.Status.VIOLATED)),
        stx.Diagnostics(backward_error=array(np.float64(0.25)), origin="input"),
    )
    valid = Gaussian.from_covariance(stx.dense(array(np.eye(2))))
    invalid = Gaussian.from_covariance(stx.dense(array(np.eye(2))), mean=loc)
    answer = valid.wasserstein2_squared.results(invalid)
    assert answer.status == stx.Status.VIOLATED
    assert np.isnan(to_host_array(answer.value))
    assert_close(answer.diagnostics.backward_error, 0.25, rtol=5e-12, atol=5e-12)
    assert answer.diagnostics.origin == "input"
    indefinite = Gaussian.from_covariance(stx.diag(array(np.array([1.0, -1.0]))))
    assert valid.wasserstein2_squared.results(indefinite).status == stx.Status.VIOLATED
    ill_conditioned = Gaussian.from_covariance(stx.dense(array(np.diag([1.0, 1e-40]))))
    assert valid.wasserstein2_squared.results(ill_conditioned).status == stx.Status.UNRESOLVED


@pytest.mark.parametrize("form", ["covariance", "precision", "low_rank", "complex"])
def test_condition_exact_affine_support(backend, form):
    array = backend.array
    factor = np.array([[1.0, 0.2, 0.3], [-0.2, 1.5, 0.2], [0.3, 0.1, 0.8], [1.2, 0.0, 0.1]])
    loc = np.arange(4.0) / 9
    h = np.array([[1.0, 0.2, 0.1, -0.3], [0.5, 0.1, 0.05, -0.15]])
    image = np.array([[0.3, 0.1, 0.2, 1.0], [0.3, -0.4, 0.0, 0.1]])
    if form == "complex":
        factor = factor + 0.3j * np.flip(factor, axis=0)
        h = h * (1 - 0.4j)
    cov = factor @ factor.conj().T
    if form in ("low_rank", "complex"):
        prior = Gaussian.from_low_rank(array(loc), array(factor))
    elif form == "precision":
        cov += np.eye(4)
        prior = Gaussian.from_precision(stx.dense(array(np.linalg.inv(cov))), mean=array(loc))
    else:
        cov += np.eye(4)
        prior = Gaussian.from_covariance(stx.dense(array(cov)), mean=array(loc))

    target = h @ loc + np.array([0.6, 0.3])
    observation = stx.dense(array(h))
    posterior = prior.condition(observation, array(target), rank=1)
    cross = cov @ h.conj().T
    gain = cross @ np.linalg.pinv(h @ cross)
    reference, spread = loc + gain @ (target - h @ loc), cov - gain @ cross.conj().T
    assert posterior.rank == prior.rank - 1
    assert posterior.support_factor is not None
    assert posterior.status == stx.Status.OK
    assert_close(posterior.mean.results().unwrap(), reference, rtol=5e-12, atol=5e-12)
    assert_close(_covariance(posterior).unwrap(), spread, rtol=5e-12, atol=5e-12)
    support = stx.compute(stx.dense_entries(posterior.support_factor), errors="raise")
    assert_close(
        h @ to_host_array(support),
        np.zeros((len(target), support.shape[1])),
        rtol=5e-12,
        atol=5e-12,
    )
    assert_close(
        to_host_array(posterior.sample.results(5, num_samples=0).unwrap()).shape,
        (4, 0),
        rtol=5e-12,
        atol=5e-12,
    )
    draws = to_host_array(posterior.sample.results(5, num_samples=6).unwrap())
    assert_close(
        h @ draws, np.repeat(target[:, None], draws.shape[1], axis=1), rtol=5e-12, atol=5e-12
    )
    observed_prediction = posterior.predict(observation, rank=0)
    assert_close(observed_prediction.mean.results().unwrap(), target, rtol=5e-12, atol=5e-12)
    assert_close(
        _covariance(observed_prediction).unwrap(), np.zeros((2, 2)), rtol=5e-12, atol=5e-12
    )
    assert_close(
        _covariance(posterior.predict(observation, noise=0.3)).unwrap(),
        0.3 * np.eye(2),
        rtol=5e-12,
        atol=5e-12,
    )
    unchanged = posterior.condition(observation, array(target), rank=0)
    assert_close(unchanged.mean.results().unwrap(), reference, rtol=5e-12, atol=5e-12)
    assert unchanged.rank == posterior.rank
    prediction = posterior.predict(stx.dense(array(image)))
    assert_close(prediction.mean.results().unwrap(), image @ reference, rtol=5e-12, atol=5e-12)
    assert_close(
        _covariance(prediction).unwrap(), image @ spread @ image.conj().T, rtol=5e-12, atol=5e-12
    )
    noisy = posterior.predict(stx.dense(array(image)), noise=0.3)
    assert_close(
        _covariance(noisy).unwrap(),
        image @ spread @ image.conj().T + 0.3 * np.eye(2),
        rtol=5e-12,
        atol=5e-12,
    )
    assert_close(
        posterior.expected_quadratic_form.results(
            stx.identity(2), linear=stx.dense(array(image))
        ).unwrap(),
        np.linalg.norm(image @ reference) ** 2 + np.trace(image @ spread @ image.conj().T),
        rtol=5e-12,
        atol=5e-12,
    )


def test_exact_point_mass_and_inconsistent_channels(backend):
    array = backend.array
    h = stx.dense(array(np.array([[1.0, 0.0], [2.0, 0.0]])))
    prior = Gaussian.from_low_rank(array(np.array([0.0, 2.0])), array(np.array([[1.0], [0.0]])))
    replica = prior.condition(h, array(np.array([[1.0, 1.0], [2.0, 3.0]])), rank=1)
    assert replica.rank == 0
    assert_close(replica.status, [stx.Status.OK, stx.Status.VIOLATED], rtol=5e-12, atol=5e-12)
    assert_close(replica.mean(), [[1.0, np.nan], [2.0, np.nan]], rtol=5e-12, atol=5e-12)
    assert replica.mean.results().diagnostics.backward_error[1] > 0
    assert _covariance(replica).status == stx.Status.VIOLATED
    point = prior.condition(h, array(np.array([1.0, 2.0])), rank=1)
    assert_close(_covariance(point).unwrap(), np.zeros((2, 2)), rtol=5e-12, atol=5e-12)
    assert_close(
        point.expected_quadratic_form.results(stx.identity(2)).unwrap(),
        5.0,
        rtol=5e-12,
        atol=5e-12,
    )
    assert_close(
        point.sample.results(4, num_samples=3).unwrap(),
        [[1.0] * 3, [2.0] * 3],
        rtol=5e-12,
        atol=5e-12,
    )
    assert point.condition(h, array(np.array([1.0, 2.0]))).status == stx.Status.OK
    violated = point.condition(h, array(np.array([1.0, 3.0])))
    assert violated.status == stx.Status.VIOLATED
    assert np.isnan(to_host_array(violated.sample(4))).all()


@pytest.mark.parametrize("scale", [1e-140, 1e140])
def test_condition_exact_rescales_observation_checks(backend, scale):
    array = backend.array
    prior = Gaussian.from_covariance(stx.identity(3, dtype=np.float64))
    h = stx.dense(array(np.array([[1.0, 0.3, 0.2], [2.0, 0.6, 0.4]]) * scale))
    good = prior.condition(h, array(np.array([0.3, 0.6]) * scale), rank=1)
    assert good.status == stx.Status.OK
    bad = prior.condition(h, array(np.array([0.3, 0.7]) * scale), rank=1)
    assert bad.status == stx.Status.VIOLATED


def test_exact_condition_banded_under_rectangular_form_limit(backend):
    array = backend.array
    n = 20
    edge = array(np.full(n - 1, 0.2))
    covariance = stx.banded((edge, array(np.ones(n)), edge), (-1, 0, 1))
    prior = Gaussian.from_covariance(covariance, limits=stx.Limits(max_dense_entries=n))
    observation = stx.dense(array(np.ones((1, n))))
    posterior = prior.condition(observation, array(np.array([0.5])))
    assert posterior.rank == n - 1
    assert posterior.status == stx.Status.OK
    assert_close(
        to_host_array(posterior.sample.results(3, num_samples=2).unwrap()).sum(axis=0),
        [0.5, 0.5],
        rtol=5e-12,
        atol=5e-12,
    )


def test_affine_support_rank_promise_and_empty_observation(backend):
    array = backend.array
    factor = array(np.array([[1.0, 2.0], [0.0, 0.0], [1.0, 2.0]]))
    law = Gaussian.from_low_rank(None, factor, rank=1)
    assert law.rank == 1
    assert_close(law.variance.results().unwrap(), [5.0, 0.0, 5.0], rtol=5e-12, atol=5e-12)
    invalid = Gaussian.from_low_rank(None, factor, rank=0)
    assert invalid.status == stx.Status.VIOLATED
    observation = stx.dense(array(np.empty((0, 3))))
    unchanged = law.condition(observation, array(np.empty(0)))
    assert unchanged.rank == law.rank
    assert_close(
        unchanged.variance.results().unwrap(),
        law.variance.results().unwrap(),
        rtol=5e-12,
        atol=5e-12,
    )


def test_affine_support_density_is_projected_onto_the_support(backend):
    array = backend.array
    # Full-rank planar law: the support is the first two coordinates.
    planar = Gaussian.from_low_rank(None, array(np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])))
    inside = planar.log_prob.results(array(np.array([1.0, 1.0, 0.0])))
    assert_close(inside.unwrap(), -0.5 * (2 + 2 * np.log(2 * np.pi)), rtol=5e-12, atol=5e-12)
    # Rank-one line x = 2z with covariance 4: the pseudo-determinant is 4.
    line = Gaussian.from_low_rank(None, array(np.array([[2.0], [0.0], [0.0]])))
    on_line = line.log_prob.results(array(np.array([2.0, 0.0, 0.0])))
    expected = -0.5 * (1 + np.log(4) + np.log(2 * np.pi))
    assert_close(on_line.unwrap(), expected, rtol=5e-12, atol=5e-12)
    off_line = line.log_prob.results(array(np.array([0.0, 1.0, 0.0])))
    assert off_line.status == stx.Status.VIOLATED


def _wasserstein_path(xp, t, structure):
    left = xp.eye(2, dtype=t.dtype) * (1 + t)
    right = xp.eye(2, dtype=t.dtype) * 2
    op = stx.dense(right, stx.positive_definite)
    if structure == "isotropic":
        op = 2 * stx.identity(2)
    elif structure == "tensor":
        op = stx.kron(op, stx.identity(3))
    first = stx.dense(left, stx.positive_definite)
    if structure == "tensor":
        first = stx.kron(first, stx.diag(xp.ones(3, dtype=t.dtype) * (1 + t / 7)))
    return Gaussian.from_covariance(first).wasserstein2_squared(Gaussian.from_covariance(op))


def _exact_path(xp, t):
    # A repeated nonzero singular value and an exact zero observation mode.
    one, zero = 1 + 0 * t, 0 * t
    factor = xp.reshape(
        xp.stack((one, zero, zero, zero, one, zero, zero, zero, one, t, zero, one)), (4, 3)
    )
    row = xp.stack((one, zero, t, zero))
    second = xp.stack((zero, one, zero, zero))
    observation = stx.dense(xp.stack((row, second, row + second)))
    means = xp.stack((t, -t, t / 2, zero))
    target = xp.stack((one / 4, t / 3, one / 4 + t / 3))
    law = Gaussian.from_low_rank(means, factor)
    posterior = law.condition(observation, target, rank=2)
    quadratic = posterior.expected_quadratic_form(stx.identity(4))
    return quadratic + xp.sum(posterior.sample(3))


@pytest.mark.parametrize("structure", ["dense", "isotropic", "tensor", "exact"])
@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_geometry_first_derivatives(backend, structure):
    if backend == "torch":
        xp = pytest.importorskip("torch")
        t = xp.tensor(0.31, dtype=xp.float64, requires_grad=True)
    else:
        xp = jnp
        t = jnp.array(0.31)
    with stx.use_backend(backend):

        def evaluate(t):
            return (
                _exact_path(xp, t) if structure == "exact" else _wasserstein_path(xp, t, structure)
            )

        step = 1e-5
        finite = to_host_array((evaluate(t + step) - evaluate(t - step)) / (2 * step))
        if backend == "torch":
            reverse = xp.autograd.grad(evaluate(t), t)[0]
            forward = xp.func.jvp(evaluate, (t,), (xp.ones_like(t),))[1]
        else:
            reverse = jax.jit(jax.grad(evaluate))(t)
            forward = jax.jvp(evaluate, (t,), (jnp.ones_like(t),))[1]
        assert_close(reverse, finite, rtol=3e-8, atol=3e-8)
        assert_close(forward, finite, rtol=3e-8, atol=3e-8)


def test_negative_kronecker_factors(backend):
    d = stx.diag(backend.array(np.array([-1.0, -2.0])))
    prior = Gaussian.from_covariance(stx.kron(d, d), limits=stx.Limits(max_dense_entries=4))
    other = Gaussian.from_covariance(stx.identity(4, dtype=np.float64))
    assert_close(prior.wasserstein2_squared.results(prior).unwrap(), 0, rtol=5e-12, atol=5e-12)
    assert_close(
        prior.wasserstein2_squared.results(other).unwrap(),
        1 + 2 * (np.sqrt(2) - 1) ** 2,
        rtol=5e-12,
        atol=5e-12,
    )
    posterior = prior.condition(
        stx.dense(backend.array(np.eye(1, 4))), backend.array(np.array([3.0]))
    )
    assert_close(posterior.mean.results().unwrap(), [3.0, 0.0, 0.0, 0.0], rtol=5e-12, atol=5e-12)
    assert_close(
        _covariance(posterior).unwrap(), np.diag([0.0, 2.0, 2.0, 4.0]), rtol=5e-12, atol=5e-12
    )


@pytest.mark.parametrize(
    "entries,status",
    [
        ([np.nan, 1.0], stx.Status.UNRESOLVED),
        ([-1.0, 1.0], stx.Status.VIOLATED),
        ([[np.inf, 0.0], [0.0, 1.0]], stx.Status.UNRESOLVED),
        ([[1.0, 0.1], [0.0, 1.0]], stx.Status.VIOLATED),
    ],
)
def test_covariance_status_in_geometry_and_conditioning(backend, entries, status):
    data = backend.array(np.array(entries))
    operator = stx.diag(data) if data.ndim == 1 else stx.dense(data)
    prior = Gaussian.from_covariance(operator)
    identity = stx.identity(2, dtype=np.float64)
    assert prior.variance.results().status == status
    assert prior.wasserstein2_squared.results(Gaussian.from_covariance(identity)).status == status
    h, y = stx.dense(backend.array(np.eye(1, 2))), backend.array(np.array([0.5]))
    for kwargs in ({}, {"noise": 1.0}):
        assert prior.condition(h, y, **kwargs).status == status


def test_kronecker_whole_root_respects_form_limit():
    with stx.use_backend("numpy"):
        d = stx.dense(np.array([[-2.0, 0.3], [0.3, -1.0]]))
        covariance = stx.kron(d, d)
        prior = Gaussian.from_covariance(covariance, limits=stx.Limits(max_dense_entries=16))
        assert_close(
            prior.wasserstein2_squared.results(prior).unwrap(),
            0.0,
            rtol=5e-12,
            atol=5e-12,
        )
        restricted = Gaussian.from_covariance(covariance, limits=stx.Limits(max_dense_entries=4))
        with pytest.raises(stx.PlanningError):
            restricted.wasserstein2_squared(restricted)
