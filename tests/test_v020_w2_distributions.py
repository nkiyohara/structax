"""Distribution algebra against independent dense formulas on three backends."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import multivariate_normal, multivariate_t

import structax as sx
from structax.distributions import Gaussian, StudentT
from structax.queries import Apply, Diag, LogDet

jax.config.update("jax_enable_x64", True)


@pytest.fixture(params=["numpy", "jax", "torch"])
def backend(request):
    name = request.param
    if name == "torch":
        torch = pytest.importorskip("torch")

        def convert(x):
            return torch.as_tensor(np.asarray(x).copy())
    else:
        convert = np.asarray if name == "numpy" else jnp.asarray
    with sx.use_backend(name):
        yield name, convert


def host(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def equal(value, expected, **kw):
    np.testing.assert_allclose(
        host(value), expected, rtol=kw.pop("rtol", 2e-9), atol=kw.pop("atol", 2e-9), **kw
    )


K = np.array([[2.0, 0.3, -0.1], [0.3, 1.4, 0.2], [-0.1, 0.2, 1.8]])
MU = np.array([0.4, -0.2, 0.1])
H = np.array([[1.0, 0.2, -0.4], [0.0, 0.6, 1.0]])


@pytest.mark.parametrize("precision", [False, True])
def test_algebra_three_backends(backend, precision):
    _, a = backend
    g = (
        Gaussian.from_precision(sx.dense(a(np.linalg.inv(K))), mean=a(MU))
        if precision
        else Gaussian.from_covariance(sx.dense(a(K)), a(MU))
    )
    x = a(np.array([0.2, 0.7, -0.5]))
    equal(g.mean().unwrap(), MU)
    equal(g.variance().unwrap(), np.diag(K))
    equal(g.log_prob(x).unwrap(), multivariate_normal.logpdf(host(x), MU, K))
    A = sx.dense(a(H))
    mapped = g.pushforward(A, a([0.2, -0.3]))
    equal(mapped.mean().unwrap(), H @ MU + [0.2, -0.3])
    equal(mapped.variance().unwrap(), np.diag(H @ K @ H.T))
    marginal = g.marginal([2, 0])
    equal(marginal.mean().unwrap(), MU[[2, 0]])
    equal(marginal.variance().unwrap(), np.diag(K)[[2, 0]])
    equal(sx.compute(sx.matrix(g.cross_covariance(A))).unwrap(), H @ K)
    equal(sx.compute(sx.matrix(g.cross_covariance(A, A))).unwrap(), H @ K @ H.T)
    for kw in ({"noise": sx.positive(a(0.4))}, {"noise_precision": a(2.5)}):
        prediction = g.predict(A, offset=a([0.1, 0.2]), **kw)
        equal(prediction.mean().unwrap(), H @ MU + [0.1, 0.2])
        equal(prediction.variance().unwrap(), np.diag(H @ K @ H.T) + 0.4)
        posterior = g.condition(A, a([0.8, -0.1]), **kw)
        covariance = np.linalg.inv(np.linalg.inv(K) + H.T @ H / 0.4)
        mean = covariance @ (np.linalg.solve(K, MU) + H.T @ np.array([0.8, -0.1]) / 0.4)
        equal(posterior.mean().unwrap(), mean)
        equal(posterior.variance().unwrap(), np.diag(covariance))
        equal(posterior.log_prob(x).unwrap(), multivariate_normal.logpdf(host(x), mean, covariance))
    z = g.whiten(x).unwrap()
    equal(g.unwhiten(z).unwrap(), host(x))
    equal(np.vdot(host(z), host(z)), (host(x) - MU) @ np.linalg.solve(K, host(x) - MU))
    other = Gaussian.from_covariance(sx.diag(a([1.1, 2.2, 1.7])), a(-MU))
    C = np.diag([1.1, 2.2, 1.7])
    expected_kl = 0.5 * (
        np.trace(np.linalg.solve(C, K))
        - 3
        + (2 * MU) @ np.linalg.solve(C, 2 * MU)
        + np.linalg.slogdet(C)[1]
        - np.linalg.slogdet(K)[1]
    )
    equal(g.kl_divergence(other).unwrap(), expected_kl)
    fused, log_z = g.multiply(other)
    cov = np.linalg.inv(np.linalg.inv(K) + np.linalg.inv(C))
    equal(fused.mean().unwrap(), cov @ (np.linalg.solve(K, MU) - np.linalg.solve(C, MU)))
    equal(fused.variance().unwrap(), np.diag(cov))
    equal(log_z.unwrap(), multivariate_normal.logpdf(MU, -MU, K + C))
    equal(
        g.log_prob(x).unwrap() + other.log_prob(x).unwrap(),
        log_z.value + fused.log_prob(x).unwrap(),
    )


@pytest.mark.parametrize("canonical", [False, True])
def test_multioutput_and_event_axes(backend, canonical):
    _, a = backend
    mu = np.stack([MU, -MU], axis=1)
    g = (
        Gaussian.from_precision(sx.dense(a(np.linalg.inv(K))), a(np.linalg.solve(K, mu)))
        if canonical
        else Gaussian.from_covariance(sx.dense(a(K)), a(mu))
    )
    equal(g.mean().unwrap(), mu)
    x = a(mu + 0.3)
    equal(
        g.log_prob(x).unwrap(),
        [multivariate_normal.logpdf(host(x)[:, i], mu[:, i], K) for i in range(2)],
    )
    draws = g.sample(32, count=4).unwrap()
    assert draws.shape == (3, 2, 4)
    assert g.sample(32).unwrap().shape == (3, 2)
    assert g.sample(32, count=0).unwrap().shape == (3, 2, 0)
    density = g.log_prob(draws).unwrap()
    assert density.shape == (2, 4)
    equal(g.unwhiten(g.whiten(draws).unwrap()).unwrap(), host(draws))
    observed = np.array([[0.5, 0.8], [-0.4, 0.2]])
    posterior = g.condition(sx.dense(a(H)), a(observed), noise=0.3)
    cov = np.linalg.inv(np.linalg.inv(K) + H.T @ H / 0.3)
    equal(posterior.mean().unwrap(), cov @ (np.linalg.solve(K, mu) + H.T @ observed / 0.3))
    square = np.arange(9.0).reshape(3, 3) / 10
    single = Gaussian.from_covariance(sx.dense(a(K)), a(MU), event_axis=1)
    equal(single.log_prob(a(square)).unwrap(), multivariate_normal.logpdf(square, MU, K))
    equal(
        single.log_prob(a(square), event_axis=0).unwrap(),
        multivariate_normal.logpdf(square.T, MU, K),
    )
    equal(single.unwhiten(single.whiten(a(square)).unwrap()).unwrap(), square)


@pytest.mark.parametrize("real_covariance", [False, True])
def test_complex_circular_normal(backend, real_covariance):
    _, a = backend
    C = K.astype(complex)
    if not real_covariance:
        C[0, 1] += 0.2j
        C[1, 0] -= 0.2j
    else:
        C = K
    mu = MU + 0.3j
    g = Gaussian.from_covariance(sx.dense(a(C)), a(mu))
    x = MU + np.array([0.2j, -0.3j, 0.4])
    delta = x - mu
    expected = (
        -3 * np.log(np.pi)
        - np.linalg.slogdet(C)[1]
        - np.vdot(delta, np.linalg.solve(C, delta)).real
    )
    equal(g.log_prob(a(x)).unwrap(), expected)
    draws = host(g.sample(42, count=24000).unwrap()) - mu[:, None]
    equal(draws @ draws.conj().T / draws.shape[1], C, atol=0.06, rtol=0)
    equal(draws @ draws.T / draws.shape[1], np.zeros((3, 3)), atol=0.06, rtol=0)
    equal(g.unwhiten(g.whiten(a(x)).unwrap()).unwrap(), x)
    other = Gaussian.from_covariance(sx.dense(a(2 * C)), a(-mu))
    expected_kl = 1.5 - 3 + np.vdot(2 * mu, np.linalg.solve(2 * C, 2 * mu)).real + 3 * np.log(2)
    equal(g.kl_divergence(other).unwrap(), expected_kl)
    A = H + 0.1j
    posterior = g.condition(
        sx.dense(a(A)), a([0.4 + 0.2j, -0.2j]), noise_precision=sx.positive(2.0)
    )
    cov = np.linalg.inv(np.linalg.inv(C) + 2 * A.conj().T @ A)
    mean = cov @ (np.linalg.solve(C, mu) + 2 * A.conj().T @ np.array([0.4 + 0.2j, -0.2j]))
    equal(posterior.mean().unwrap(), mean)
    equal(posterior.variance().unwrap(), np.diag(cov).real)


def test_factored_whitened_conditioning_and_mask(backend):
    _, a = backend
    g = Gaussian.from_covariance(sx.dense(a(K)), a(MU), limits=sx.Limits(form=4)).factor()
    weight = sx.diag(a([2.0, 0.0]))
    posterior = g.condition(sx.dense(a(H)), a([0.4, 100.0]), noise_precision=weight)
    C = np.linalg.inv(np.linalg.inv(K) + H.T @ np.diag([2.0, 0.0]) @ H)
    mu = C @ (np.linalg.solve(K, MU) + H.T @ np.array([0.8, 0.0]))
    equal(posterior.mean().unwrap(), mu)
    equal(posterior.variance().unwrap(), np.diag(C))
    equal(posterior.log_prob(a(MU)).unwrap(), multivariate_normal.logpdf(MU, mu, C))
    equal(np.cov(host(posterior.sample(3, count=16000).unwrap())), C, atol=0.07, rtol=0)


def test_fixed_structure_scan_and_grad():
    def run(scale):
        initial = Gaussian.from_covariance(
            sx.diag(jnp.array([1.0, 2.0, 3.0]) * scale), jnp.asarray(MU), limits=sx.Limits(form=9)
        ).to_precision_dense()
        h = jnp.arange(18.0).reshape(6, 1, 3) / 20
        y = jnp.linspace(-0.2, 0.4, 6)[:, None]

        def step(state, values):
            row, observed = values
            updated = state.condition_step(
                sx.dense(row), observed, noise=sx.positive(jnp.array(0.4))
            )
            assert jax.tree.structure(updated) == jax.tree.structure(initial)
            return updated, updated.mean().value

        final, means = jax.lax.scan(step, initial, (h, y))
        batch = initial.condition(sx.dense(h[:, 0]), y[:, 0], noise=0.4)
        return final.mean().value, final.variance().value, batch.mean().value, means

    mean, variance, reference, means = jax.jit(run)(1.0)
    equal(mean, reference)
    assert means.shape == (6, 3) and np.all(variance > 0)
    assert np.isfinite(jax.grad(lambda v: run(v)[0].sum())(1.0))


@pytest.mark.parametrize("inverse", [False, True])
def test_student_density_sampling_marginal_and_conditional(backend, inverse):
    name, a = backend
    build = StudentT.from_inverse_scale if inverse else StudentT.from_scale
    g = build(7.0, sx.dense(a(np.linalg.inv(K) if inverse else K)), loc=a(MU), check=False)
    x = np.array([0.8, -0.3, 0.2])
    equal(g.log_prob(a(x)).unwrap(), multivariate_t.logpdf(x, MU, K, 7))
    equal(g.variance().unwrap(), 7 / 5 * np.diag(K))
    key = np.random.default_rng(31) if name == "numpy" else 31
    if name == "torch":
        torch = pytest.importorskip("torch")

        key = torch.Generator().manual_seed(31)
    draws = host(g.sample(key, count=24000).unwrap())
    equal(draws.mean(axis=1), MU, atol=0.04, rtol=0)
    equal(np.cov(draws), 7 / 5 * K, atol=0.12, rtol=0)
    marginal = g.marginal([2, 0])
    equal(
        marginal.log_prob(a(x[[2, 0]])).unwrap(),
        multivariate_t.logpdf(x[[2, 0]], MU[[2, 0]], K[np.ix_([2, 0], [2, 0])], 7),
    )
    conditional = g.condition([1], a([0.6]))
    remaining = [0, 2]
    expected_mu = MU[remaining] + K[remaining, 1] / K[1, 1] * (0.6 - MU[1])
    schur = K[np.ix_(remaining, remaining)] - np.outer(K[remaining, 1], K[1, remaining]) / K[1, 1]
    expected_scale = (7 + (0.6 - MU[1]) ** 2 / K[1, 1]) / 8 * schur
    equal(conditional.df, 8)
    equal(conditional.mean().unwrap(), expected_mu)
    equal(conditional.variance().unwrap(), 8 / 6 * np.diag(expected_scale))
    equal(
        conditional.log_prob(a(x[remaining])).unwrap(),
        multivariate_t.logpdf(x[remaining], expected_mu, expected_scale, 8),
    )


def test_method_configuration_precision_and_statuses(backend):
    _, a = backend
    operator = sx.diag(a(np.array([1e-5, 1.0, 2.0], dtype=np.float32)))
    model = Gaussian.from_covariance(operator, check=False, working_dtype="float64")
    result = model.log_prob(a(np.ones(3, dtype=np.float32)))
    assert model.limits.working_dtype == "float64"
    assert host(result.value).dtype == np.float32
    equal(
        result.unwrap(),
        multivariate_normal.logpdf(np.ones(3), cov=np.diag(host(operator.values))),
        rtol=1e-7,
    )
    methods = {Apply: sx.CG(rtol=1e-10), LogDet: sx.SLQ(16, steps=3), Diag: sx.XDiag(8)}
    model = Gaussian.from_covariance(sx.diag(a([1.0, 2.0, 3.0])), method=methods, check=False)
    equal(
        model.log_prob(a([1.0, 1.0, 1.0])).unwrap(),
        multivariate_normal.logpdf(np.ones(3), cov=np.diag([1.0, 2.0, 3.0])),
        atol=1e-7,
    )
    estimate = model.variance()
    assert np.isfinite(host(estimate.diagnostics.standard_error)).all()
    equal(estimate.unwrap(), [1.0, 2.0, 3.0], atol=1.0)
    cg = Gaussian.from_precision(
        sx.diag(a([1.0, 2.0, 3.0])), a([1.0, 1.0, 1.0]), method=sx.CG(rtol=1e-10)
    )
    equal(cg.mean().unwrap(), [1.0, 0.5, 1 / 3])
    with pytest.raises(ValueError, match="exactly one"):
        model.condition(sx.identity(3), a([1.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="exactly one"):
        model.condition(sx.identity(3), a([1.0, 1.0, 1.0]), noise=1.0, noise_precision=1.0)


def test_jit_promises_and_student_condition_gradient():
    @jax.jit
    def evaluate(weight, df):
        g = Gaussian.from_covariance(sx.diag(jnp.ones(3)), check=False)
        p = g.condition(sx.identity(3), jnp.ones(3), noise_precision=sx.positive(weight))
        t = StudentT.from_scale(df, sx.dense(jnp.asarray(K))).condition([1], jnp.array([0.3]))
        return p.mean(), p.variance(), t.log_prob(jnp.zeros(2)), t.sample(4)

    for result in evaluate(-1.0, -1.0):
        assert np.all(result.status == sx.Status.VIOLATED)
        assert np.isnan(result.value).all()
    assert all(np.all(result.ok) for result in evaluate(1.0, 5.0))
    derivative = jax.grad(lambda df: evaluate(1.0, df)[2].value)(5.0)
    assert np.isfinite(derivative)


def test_torch_autograd():
    torch = pytest.importorskip("torch")

    with sx.use_backend("torch"):
        entries = torch.tensor([1.3, 2.1, 1.7], dtype=torch.float64, requires_grad=True)
        x = torch.tensor(MU, dtype=torch.float64)
        gaussian = Gaussian.from_covariance(sx.diag(entries))
        student = StudentT.from_scale(
            torch.tensor(6.0, dtype=torch.float64, requires_grad=True),
            sx.diag(entries),
            limits=sx.Limits(form=9),
        )
        value = (
            gaussian.log_prob(x).unwrap()
            + student.condition([1], x[1:2]).log_prob(x[[0, 2]]).unwrap()
            + student.sample(17, count=2).unwrap().sum()
        )
        value.backward()
        assert torch.isfinite(entries.grad).all()


def test_factored_diagonal_zero_form_and_default_sample_reuse():
    g = Gaussian.from_covariance(
        sx.diag(jnp.array([1.0, 2.0, 3.0])), limits=sx.Limits(form=0)
    ).factor()
    posterior = g.condition(
        sx.identity(3), jnp.ones(3), noise_precision=sx.diag(jnp.array([2.0, 0.0, 1.0]))
    )
    equal(posterior.mean().unwrap(), [1 / 3 * 2, 0.0, 3 / 4])
    equal(posterior.variance().unwrap(), [1 / 3, 2.0, 3 / 4])
    assert posterior.sample(3).unwrap().shape == (3,)
    dense = Gaussian.from_covariance(sx.dense(jnp.asarray(K)), limits=sx.Limits(form=0)).factor()
    with sx.inspect() as report:
        dense.sample(12).unwrap()
        dense.log_prob(jnp.ones(3)).unwrap()
    assert not report.duplicate_factorizations


@pytest.mark.parametrize("precision", [False, True])
def test_lanczos_sampling_and_whitening(backend, precision):
    _, a = backend
    build = Gaussian.from_precision if precision else Gaussian.from_covariance
    kwargs = {"mean": a(MU)}
    operator = sx.dense(a(np.linalg.inv(K) if precision else K))
    g = build(
        operator, **kwargs, method=sx.Lanczos(rtol=1e-9, max_iterations=3), limits=sx.Limits(form=0)
    )
    x = a(np.array([0.5, -0.8, 0.3]))
    equal(g.unwhiten(g.whiten(x).unwrap()).unwrap(), host(x), atol=1e-8)
    draws = g.sample(73, count=5).unwrap()
    assert draws.shape == (3, 5) and np.isfinite(host(draws)).all()
    equal(g.sample(73, count=5).unwrap(), host(draws))
    short = build(
        operator,
        **kwargs,
        method=sx.Lanczos(rtol=1e-14, max_iterations=1),
        limits=sx.Limits(form=0),
    )
    failed = short.sample(73)
    assert np.all(host(failed.status) != sx.Status.OK)
    assert np.isnan(host(failed.value)).all()


def test_masked_condition_jit_gradient_and_fixed_failure_status():
    H = sx.dense(jnp.array([[1.0, 0.2, -0.4], [0.0, 0.6, 1.0]]))

    def loss(variance):
        prior = Gaussian.from_covariance(
            sx.dense(jnp.asarray(K)), limits=sx.Limits(form=4)
        ).factor()
        weight = sx.diag(jnp.array([1.0, 0.0]) / sx.positive(variance))
        posterior = prior.condition(H, jnp.array([0.4, 8.0]), noise_precision=weight)
        return posterior.log_prob(jnp.asarray(MU)).value

    derivative = jax.jit(jax.grad(loss))(0.5)
    step = 1e-5
    equal(derivative, (loss(0.5 + step) - loss(0.5 - step)) / (2 * step), atol=1e-7)
    initial = Gaussian.from_covariance(sx.dense(jnp.asarray(K))).to_precision_dense()

    @jax.jit
    def failed(noise):
        return initial.condition_step(sx.identity(3), jnp.ones(3), noise=sx.positive(noise)).mean()

    result = failed(-1.0)
    assert np.all(result.status == sx.Status.VIOLATED) and np.isnan(result.value).all()


def test_jit_method_mapping_and_single_estimator():
    method = {Apply: sx.CG(rtol=1e-10), LogDet: sx.SLQ(8, steps=3)}

    @jax.jit
    def evaluate(diagonal):
        g = Gaussian.from_precision(sx.diag(diagonal), jnp.ones(3), method=method, check=False)
        return g.log_prob(jnp.zeros(3))

    equal(
        evaluate(jnp.array([1.0, 2.0, 3.0])).unwrap(),
        multivariate_normal.logpdf(np.zeros(3), [1.0, 0.5, 1 / 3], np.diag([1.0, 0.5, 1 / 3])),
    )
    g = Gaussian.from_covariance(sx.diag(jnp.array([1.0, 2.0, 3.0])), method=sx.SLQ(8, steps=3))
    equal(
        g.log_prob(jnp.ones(3)).unwrap(),
        multivariate_normal.logpdf(np.ones(3), cov=np.diag([1.0, 2.0, 3.0])),
    )


def test_student_multioutput_configuration_and_invalid_solves(backend):
    _, a = backend
    loc = np.stack([MU, -MU], axis=1)
    for build, entries in (
        (StudentT.from_scale, K),
        (StudentT.from_inverse_scale, np.linalg.inv(K)),
    ):
        student = build(
            6.0,
            sx.dense(a(entries)),
            loc=a(loc),
            check=False,
            working_dtype="float64",
            event_axis=0,
        )
        equal(student.mean().unwrap(), loc)
        assert student.sample(9, count=4).unwrap().shape == (3, 2, 4)
        equal(
            student.log_prob(a(loc)).unwrap(),
            [multivariate_t.logpdf(loc[:, i], loc[:, i], K, 6.0) for i in range(2)],
        )
        assert student.marginal([0, 2]).check is False
        assert student.limits.working_dtype == "float64"
    bad = StudentT.from_scale(a(-1.0), sx.dense(a(K)))
    conditional = bad.condition([1], a([0.2]))
    for answer in (
        conditional.mean(),
        conditional.variance(),
        conditional.log_prob(a([0.0, 0.0])),
        conditional.sample(2),
    ):
        assert np.all(host(answer.status) == sx.Status.VIOLATED)
        assert np.isnan(host(answer.value)).all()


def test_complex_precision_and_product(backend):
    _, a = backend
    C = K.astype(complex)
    C[0, 1] += 0.2j
    C[1, 0] -= 0.2j
    mu = MU + 0.3j
    covariance = Gaussian.from_covariance(sx.dense(a(C)), a(mu))
    for kwargs in ({"mean": a(mu)}, {"linear": a(np.linalg.solve(C, mu))}):
        precision = Gaussian.from_precision(sx.dense(a(np.linalg.inv(C))), **kwargs)
        equal(
            precision.log_prob(a(mu + 0.2j)).unwrap(),
            host(covariance.log_prob(a(mu + 0.2j)).unwrap()),
        )
        equal(precision.unwhiten(precision.whiten(a(mu + 0.2j)).unwrap()).unwrap(), mu + 0.2j)
        fused, normalizer = covariance.multiply(precision)
        equal(fused.mean().unwrap(), mu)
        equal(fused.variance().unwrap(), np.diag(C).real / 2)
        equal(
            normalizer.unwrap() + fused.log_prob(a(mu)).unwrap(),
            host(2 * covariance.log_prob(a(mu)).unwrap()),
        )


def test_structured_pushforward_no_dense_formation():
    n = 100
    diagonal = jnp.linspace(1.0, 2.0, n)
    basis = jnp.arange(n, dtype=float)[:, None] / n
    observation = jnp.stack([jnp.linspace(0.0, 0.5, n), jnp.linspace(-0.2, 0.2, n)])
    g = Gaussian.from_covariance(
        sx.diag(diagonal, sx.positive_definite) + sx.low_rank(basis), limits=sx.Limits(form=0)
    )
    value = g.pushforward(sx.dense(observation)).variance().unwrap()
    expected = np.sum(
        np.asarray(observation) ** 2 * np.asarray(diagonal)[None, :], axis=1
    ) + np.sum(np.asarray(observation @ basis) ** 2, axis=1)
    equal(value, expected)


def test_fusion_and_kl_monte_carlo():
    with sx.use_backend("numpy"):
        first = Gaussian.from_covariance(sx.dense(K), MU)
        second = Gaussian.from_covariance(sx.diag(np.array([1.1, 2.2, 1.7])), -MU)
        _, log_z = first.multiply(second)
        draws = first.sample(313, count=24000).unwrap()
        log_p, log_q = first.log_prob(draws).unwrap(), second.log_prob(draws).unwrap()
        equal((log_p - log_q).mean(), first.kl_divergence(second).unwrap(), atol=0.04)
        equal(np.exp(log_q).mean(), np.exp(log_z.unwrap()), atol=0.0004)


def test_large_scale_methods_without_formation():
    with sx.use_backend("numpy"):
        n = 100_000
        methods = {Apply: sx.CG(rtol=1e-10), LogDet: sx.SLQ(2, steps=2), Diag: sx.XDiag(4)}
        model = Gaussian.from_covariance(
            sx.diag(np.full(n, 2.0)), method=methods, limits=sx.Limits(form=0)
        )
        equal(model.log_prob(np.ones(n)).unwrap(), -0.5 * n * (0.5 + np.log(4 * np.pi)), rtol=1e-9)
        estimate = model.variance()
        assert np.all(estimate.ok) and estimate.value.shape == (n,)
        equal(estimate.value.mean(), 2.0, atol=0.001)


def test_factored_multioutput_with_zero_prior(backend):
    _, a = backend
    prior = Gaussian.from_covariance(sx.dense(a(K)), limits=sx.Limits(form=4)).factor()
    y = np.array([[0.2, 0.4], [-0.3, 0.1]])
    posterior = prior.condition(sx.dense(a(H)), a(y), noise=0.4)
    C = np.linalg.inv(np.linalg.inv(K) + H.T @ H / 0.4)
    mu = C @ H.T @ y / 0.4
    equal(posterior.mean().unwrap(), mu)
    equal(
        posterior.log_prob(a(mu)).unwrap(),
        [multivariate_normal.logpdf(mu[:, i], mu[:, i], C) for i in range(2)],
    )
    assert posterior.sample(11, count=3).unwrap().shape == (3, 2, 3)
    independent = Gaussian.from_covariance(sx.dense(a(K)))
    shifted = Gaussian.from_covariance(sx.dense(a(K)), a(mu))
    fused, log_z = independent.multiply(shifted)
    equal(fused.mean().unwrap(), mu / 2)
    equal(
        log_z.unwrap(), [multivariate_normal.logpdf(mu[:, i], np.zeros(3), 2 * K) for i in range(2)]
    )
    equal(
        independent.kl_divergence(shifted).unwrap(), np.sum(mu * np.linalg.solve(K, mu), axis=0) / 2
    )


def test_student_condition_failed_solve_is_not_a_valid_law(backend):
    _, a = backend
    student = StudentT.from_scale(6.0, sx.diag(a([1.0, -1.0, 2.0])), limits=sx.Limits(form=4))
    conditional = student.condition([1], a([0.5]))
    for answer in (
        conditional.mean(),
        conditional.variance(),
        conditional.log_prob(a([0.2, 0.3])),
        conditional.sample(7),
    ):
        assert np.all(host(answer.status) == sx.Status.VIOLATED)
        assert np.isnan(host(answer.value)).all()
