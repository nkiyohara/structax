"""Fixed-capacity conditioning, marginal deletion, and transformed recovery."""

import shutil
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_close, to_host_array

import structax as stx
from structax.distributions import Gaussian


def check(actual, expected):
    assert_close(actual, expected, rtol=5e-5, atol=5e-6)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_principal_noise_block_and_slot_reuse(backend, dtype):
    def a(x):
        return backend.array(np.asarray(x, dtype=dtype))

    rng = np.random.default_rng(107)
    rows = rng.normal(size=(4, 12)) / 4
    if np.issubdtype(dtype, np.complexfloating):
        rows = rows + 1j * rng.normal(size=rows.shape) / 4
    h = a(rows)
    y = a([0.2, 1.1, -0.5, 2.5])
    r = a([[2, 0.3, -0.4], [0.3, 1, 0.1], [-0.4, 0.1, 1.3]])
    prior = Gaussian.from_covariance(
        stx.diag(a(np.linspace(1, 2, 12))),
        mean=a(np.linspace(-0.1, 0.2, 12)),
        limits=stx.Limits(max_dense_entries=9),
    )
    state = prior.online(max_observations=3)
    assert state.count == 0
    full = state.condition(stx.dense(h[:3]), y[:3], noise=stx.dense(r))
    partial = full.remove(1)
    np.testing.assert_array_equal(to_host_array(partial.active), [True, False, True])
    reused = partial.condition(stx.dense(h[3:]), y[3:], noise_precision=a([2]))
    assert reused.count == reused.max_observations == 3
    expected = prior.condition(
        stx.dense(h[[0, 2, 3], :]),
        y[[0, 2, 3], ...],
        noise=stx.dense(a([[2, -0.4, 0], [-0.4, 1.3, 0], [0, 0, 0.5]])),
    )
    for law in (reused, reused.as_gaussian()):
        check(law.mean(), expected.mean())
        check(law.variance(), expected.variance())
        check(law.log_prob(h[0]), expected.log_prob(h[0]))
    assert reused.status == expected.mean.results().status == stx.Status.OK
    check(
        stx.compute(stx.apply(reused.covariance, h[0])),
        stx.compute(stx.apply(expected.covariance, h[0])),
    )
    check(reused.remove([0, 2]).mean(), prior.condition(stx.dense(h[3:]), y[3:], noise=0.5).mean())


def test_jax_scan_and_batched_checked_indices():
    prior = Gaussian.from_covariance(stx.diag(jnp.ones(6)))
    initial = prior.online(max_observations=2)
    h = jnp.eye(6)[:3]

    def step(state, row):
        candidate = state.condition(stx.dense(row[None]), jnp.ones(1), noise=1.0)
        return stx.recover(candidate, state), candidate.status

    full, codes = jax.jit(lambda w: jax.lax.scan(step, w, h))(initial)
    np.testing.assert_array_equal(codes, [0, 0, stx.Status.VIOLATED])
    removed = jax.jit(lambda w, i: w.remove(i))(full, jnp.array(0))
    refill, _ = step(removed, h[2])
    for state in (full, removed, refill):
        assert jax.tree.structure(state) == jax.tree.structure(initial)
        for old, new in zip(jax.tree.leaves(initial), jax.tree.leaves(state), strict=True):
            assert (old.shape, old.dtype) == (new.shape, new.dtype)
    check(refill.mean(), jnp.array([0.0, 0.5, 0.5, 0.0, 0.0, 0.0]))

    def lane(i):
        candidate = full.remove(i)
        return candidate.status, stx.recover(candidate, full).count

    codes, counts = jax.jit(jax.vmap(lane))(jnp.array([-1, 0, 1, 2]))
    np.testing.assert_array_equal(codes, [3, 0, 0, 3])
    np.testing.assert_array_equal(counts, [2, 1, 1, 2])


@pytest.mark.torch
@pytest.mark.parametrize("compiler", ["eager", "aot_eager", "inductor"])
def test_fullgraph_window(compiler):
    torch = pytest.importorskip("torch")
    if compiler == "inductor" and not shutil.which("g++"):
        pytest.skip("inductor requires a C++ compiler")

    def run(d, h, y, i):
        state = Gaussian.from_covariance(stx.diag(d)).online(max_observations=2)
        full = state.condition(stx.dense(h), y, noise=1.0)
        fewer = full.remove(i)
        final = fewer.condition(stx.dense(h[:1]), y[:1], noise=1.0)
        return final.mean(), final.variance(), final.status, final.count

    d = torch.ones(5, dtype=torch.float64)
    h = torch.eye(5, dtype=d.dtype)[:2]
    y = torch.tensor([1.0, 2.0], dtype=d.dtype, requires_grad=True)
    compiled = torch.compile(run, fullgraph=True, backend=compiler, isolate_recompiles=True)
    mean, variance, status, count = compiled(d, h, y, torch.tensor(0))
    assert status == stx.Status.OK and count == 2
    check(mean, [0.5, 1, 0, 0, 0])
    check(variance, [0.5, 0.5, 1, 1, 1])
    check(torch.autograd.grad(mean.sum(), y)[0], [0.5, 0.5])


def test_window_limits_and_invalid_requests():
    prior = Gaussian.from_covariance(stx.diag(np.ones(10)), errors="raise")
    for invalid in (True, False, -1, 0, 1.2, "1"):
        with pytest.raises(ValueError, match="positive integer"):
            prior.online(max_observations=invalid)
    with pytest.raises(ValueError, match="max_observations"):
        prior.online(observation_like=stx.identity(10)).remove(0)
    with pytest.raises(stx.PlanningError, match="9 dense entries"):
        Gaussian.from_covariance(prior.covariance, limits=stx.Limits(max_dense_entries=8)).online(
            max_observations=3
        )
    state = prior.online(max_observations=2)
    for invalid in ([], 1.0, True, [1, False]):
        with pytest.raises(ValueError):
            state.remove(invalid)
    with pytest.raises(ValueError):
        state.condition(stx.dense(np.empty((0, 10))), np.empty(0), noise=1.0)
    with pytest.raises(ValueError):
        state.condition(stx.dense(np.ones((1, 10))), np.ones(2), noise=1.0)
    filled = state.condition(stx.dense(np.eye(10)[:2]), np.ones(2), noise=1.0)
    for failed in (
        state.remove(0),
        filled.remove(-1),
        filled.remove(2),
        filled.remove([1, 1]),
        filled.condition(stx.dense(np.ones((1, 10))), np.ones(1), noise=1.0),
        state.condition(stx.dense(np.ones((3, 10))), np.ones(3), noise=1.0),
    ):
        assert failed.status == stx.Status.VIOLATED
        with pytest.raises(stx.NumericalError):
            failed.mean()
        check(stx.recover(failed, filled).mean(), filled.mean())


def test_kronecker_with_strict_cap(backend):
    def a(x):
        return backend.array(np.asarray(x, dtype=np.float64))

    left, right = np.linspace(1, 2, 16), np.linspace(1, 2, 8)
    cov = stx.kron(stx.diag(a(left)), stx.diag(a(right)))
    prior = Gaussian.from_covariance(cov, limits=stx.Limits(max_dense_entries=4))
    h = stx.dense(a(np.eye(2, 128)))
    y = a([1.0, 2.0])
    state = prior.online(max_observations=2).condition(h, y, noise=stx.diag(a([1.0, 2.0])))
    # Use the equivalent diagonal law to make the batch reference independent
    # of the tensor product planner as well as the window implementation.
    reference = Gaussian.from_covariance(stx.diag(a(np.kron(left, right))), limits=prior.limits)
    batch = reference.condition(h, y, noise=stx.diag(a([1.0, 2.0])))
    assert state.ok
    check(state.mean(), batch.mean())
    check(state.variance(), batch.variance())
    check(state.log_prob(a(np.zeros(128))), batch.log_prob(a(np.zeros(128))))


@pytest.mark.parametrize("failure", ["overflow", "singular", "nan"])
def test_recover_derivatives(autodiff_backend, failure):
    def a(x):
        return autodiff_backend.array(np.asarray(x, dtype=np.float64))

    h = stx.dense(a(np.eye(2, 5)))
    state = Gaussian.from_covariance(stx.diag(a(np.ones(5)))).online(max_observations=2)
    if failure == "overflow":
        state = state.condition(h, a([1.0, 1.0]), noise=1.0)
    data = a([np.nan if failure == "nan" else 1.0, 0.0 if failure == "singular" else 1.0])

    def update(x):
        return state.condition(h, x, noise=stx.diag(x))

    assert not update(data).ok

    def loss(x):
        recovered = stx.recover(update(x), state)
        return recovered.mean().sum() + recovered.variance().sum()

    direction = a([1.0, 1.0])
    if autodiff_backend.name == "jax":
        gradient = jax.jit(jax.grad(loss))(data)
        _, tangent = jax.jvp(loss, (data,), (direction,))
    else:
        import torch

        gradient = torch.func.grad(loss)(data)
        _, tangent = torch.func.jvp(loss, (data,), (direction,))
    check(gradient, [0.0, 0.0])
    check(tangent, 0.0)


def test_valid_derivatives_and_resolution():
    prior = Gaussian.from_covariance(stx.diag(jnp.ones(4)))
    initial = prior.online(max_observations=2)
    h = stx.dense(jnp.eye(4)[:2])

    def loss(y):
        return initial.condition(h, y, noise=1.0).remove(0).mean().sum()

    y = jnp.ones(2)
    check(jax.jit(jax.grad(loss))(y), [0.0, 0.5])
    check(jax.jvp(loss, (y,), (y,))[1], 0.5)
    sharp = initial.condition(stx.dense(jnp.ones((1, 4))), y[:1], noise=1e-12)
    assert sharp.status == stx.Status.UNRESOLVED
    check(stx.recover(sharp, initial).variance(), jnp.ones(4))


@pytest.mark.parametrize("dtype,noise,row", [(np.float32, 1e38, 1e20), (np.float64, 1e308, 1e155)])
def test_large_noise_preserves_information(backend, dtype, noise, row):
    def a(x):
        return backend.array(np.asarray(x, dtype=dtype))

    prior = Gaussian.from_precision(stx.diag(a([1, 2])))
    state = prior.online(max_observations=1)
    trial = state.condition(stx.dense(a([[row, 0]])), a([row]), noise=a(noise))
    assert trial.ok
    check(trial.mean(), [100 / 101, 0])
    check(trial.variance(), [1 / 101, 0.5])
    check(trial.remove(0).variance(), [1, 0.5])


def test_correlated_precision_multiple_channels(backend):
    def a(x):
        return backend.array(np.asarray(x, dtype=np.float64))

    mean = a(np.zeros((4, 2)))
    prior = Gaussian.from_precision(stx.dense(a(np.eye(4))), mean=mean)
    h = a(np.eye(2, 4))
    y = a([[1, 2], [3, 4]])
    noise = np.array([[2.0, 0.7], [0.7, 1.0]])
    state = prior.online(max_observations=2).condition(
        stx.dense(h), y, noise_precision=stx.dense(a(np.linalg.inv(noise)))
    )
    batch = prior.condition(stx.dense(h), y, noise=stx.dense(a(noise)))
    check(state.mean(), batch.mean())
    check(state.variance(), batch.variance())
    reduced = state.remove(1)
    check(reduced.mean(), prior.condition(stx.dense(h[:1]), y[:1], noise=2.0).mean())
    assert reduced.ok


def test_recover_tiny_noise(autodiff_backend):
    def a(x):
        return autodiff_backend.array(np.asarray(x, dtype=np.float32))

    state = Gaussian.from_covariance(stx.diag(a(np.ones(4)))).online(max_observations=2)
    h = stx.dense(a(np.ones((1, 4))))

    def loss(noise):
        failed = state.condition(h, a([1.0]), noise=noise)
        return stx.recover(failed, state).mean().sum()

    noise = a(1e-30)
    assert state.condition(h, a([1.0]), noise=noise).status == stx.Status.UNRESOLVED
    if autodiff_backend.name == "jax":
        gradient = jax.jit(jax.grad(loss))(noise)
    else:
        import torch

        gradient = torch.func.grad(loss)(noise)
    check(gradient, 0.0)


@pytest.mark.torch
def test_fullgraph_checked_recovery():
    torch = pytest.importorskip("torch")
    d = torch.ones(5, dtype=torch.float64)
    state = Gaussian.from_covariance(stx.diag(d)).online(max_observations=2)
    h = stx.dense(d[None])
    full = state.condition(h, d[:1], noise=1.0)

    def update(previous, y):
        trial = previous.condition(h, y, noise=1.0)
        kept = stx.recover(trial, previous)
        return kept.mean(), kept.log_prob(d), trial.status

    compiled = torch.compile(update, fullgraph=True, backend="eager", isolate_recompiles=True)
    y = torch.tensor([float("nan")], dtype=d.dtype, requires_grad=True)
    mean, density, code = compiled(full, y)
    assert code == stx.Status.UNRESOLVED
    check(mean, full.mean())
    check(density, full.log_prob(d))
    check(torch.autograd.grad(mean.sum() + density, y)[0], [0.0])


def test_reject_unresolved_variance_subtraction(backend):
    def a(x):
        return backend.array(np.asarray(x, dtype=np.float32))

    state = Gaussian.from_covariance(stx.diag(a([1.3]))).online(max_observations=1)
    trial = state.condition(stx.dense(a([[1]])), a([0.4]), noise=a(2e-7))
    assert trial.status == stx.Status.UNRESOLVED
    check(stx.recover(trial, state).variance(), [1.3])


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_complex_kronecker_fragmented_noise(backend, dtype):
    def a(x):
        return backend.array(np.asarray(x, dtype=dtype))

    rng = np.random.default_rng(2)

    def sample(*shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    def covariance(n):
        z = sample(n, n)
        return 0.5 * np.eye(n) + z @ z.conj().T

    left, right = covariance(3), covariance(4)
    prior = Gaussian.from_covariance(
        stx.kron(
            stx.dense(a(left), stx.positive_definite), stx.dense(a(right), stx.positive_definite)
        ),
        limits=stx.Limits(max_dense_entries=16),
    )
    h, y, x = sample(6, 12) / 2, sample(6), sample(12)
    first, second = covariance(4), covariance(2)
    full = prior.online(max_observations=4).condition(
        stx.dense(a(h[:4])), a(y[:4]), noise=stx.dense(a(first))
    )
    # Retain a principal submatrix and put a new correlated pair in slots 1 and 3.
    reused = full.remove([1, 3]).condition(
        stx.dense(a(h[4:])), a(y[4:]), noise=stx.dense(a(second))
    )
    noise = np.zeros_like(first)
    noise[:2, :2] = first[::2, ::2]
    noise[2:, 2:] = second
    cov = np.kron(left, right)
    for state, indices, r in ((full, [0, 1, 2, 3], first), (reused, [0, 2, 4, 5], noise)):
        # Independent dense conditioning and circular complex log density.
        design = h[indices]
        cross = cov @ design.conj().T
        system = design @ cross + r
        mean = cross @ np.linalg.solve(system, y[indices])
        post = cov - cross @ np.linalg.solve(system, cross.conj().T)
        delta = x - mean
        quadratic = np.vdot(delta, np.linalg.solve(post, delta)).real
        expected = -(quadratic + np.linalg.slogdet(post)[1] + len(x) * np.log(np.pi))
        assert state.ok
        check(state.mean(), mean)
        check(state.variance(), post.diagonal().real)
        density = state.log_prob.results(a(x))
        assert density.status == stx.Status.OK
        check(density.value, expected)


@pytest.mark.parametrize("dtype,value", [(np.float32, 1e-39), (np.float64, 1e-310)])
def test_recover_subnormal_noise(autodiff_backend, dtype, value):
    def a(x):
        return autodiff_backend.array(np.asarray(x, dtype=dtype))

    state = Gaussian.from_covariance(stx.diag(a([1, 1]))).online(max_observations=1)
    h = stx.dense(a([[1, 1]]))
    y = a([1])
    noise = a(value)
    assert not state.condition(h, y, noise=noise).ok

    def loss(v):
        kept = stx.recover(state.condition(h, y, noise=v), state)
        return kept.mean().sum() + kept.variance().sum()

    if autodiff_backend.name == "jax":
        gradient = jax.jit(jax.grad(loss))(noise)
        _, tangent = jax.jvp(loss, (noise,), (a(1),))
    else:
        import torch

        gradient = torch.func.grad(loss)(noise)
        _, tangent = torch.func.jvp(loss, (noise,), (a(1),))
    assert gradient == 0
    assert tangent == 0


def test_window_limit_hint():
    prior = Gaussian.from_covariance(stx.diag(np.ones(10)), limits=stx.Limits(max_dense_entries=8))
    with pytest.raises(stx.PlanningError, match="max_observations=") as exc:
        prior.online(max_observations=3)
    assert "observation_like=" not in str(exc.value)


def test_repeated_row_density(backend):
    def a(x):
        return backend.array(np.asarray(x, dtype=np.float32))

    h = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    y = np.array([1.0, 1.1])
    noise = 0.005
    prior = Gaussian.from_covariance(
        stx.diag(a(np.ones(3))), limits=stx.Limits(max_dense_entries=4)
    )
    state = prior.online(max_observations=2).condition(stx.dense(a(h)), a(y), noise=noise)
    # Dense information equations in float64 avoid subtracting near-equal terms.
    precision = np.eye(3) + h.T @ h / noise
    mean = np.linalg.solve(precision, h.T @ y / noise)
    density = 0.5 * (
        np.linalg.slogdet(precision)[1] - mean @ precision @ mean - 3 * np.log(2 * np.pi)
    )
    assert state.ok
    check(state.mean(), mean)
    check(state.variance(), np.linalg.inv(precision).diagonal())
    answer = state.log_prob.results(a(np.zeros(3)))
    assert answer.status == stx.Status.OK
    assert_close(answer.value, density, rtol=0, atol=0.1)


def test_zero_precision_window_hessian(autodiff_backend):
    def a(x):
        return autodiff_backend.array(np.asarray(x, dtype=np.float64))

    prior = Gaussian.from_covariance(
        stx.diag(a(np.ones(3))), limits=stx.Limits(max_dense_entries=4)
    )
    row = stx.dense(a([[1, 0, 0]]))
    initial = prior.online(max_observations=2).condition(row, a([1]), noise=1.0)
    origin = a(np.zeros(3))

    def update(w):
        return initial.condition(row, a([3]), noise_precision=w)

    def loss(w):
        trial = update(w)
        return trial.mean().sum() + trial.variance().sum() + trial.log_prob(origin)

    # The observed coordinate has precision 2+w and information 1+3w.
    # Its contribution is (b + 1 - b²/2)/p + log(p)/2 up to a constant.
    if autodiff_backend.name == "jax":
        grad = jax.grad
        hessian = jax.hessian(loss)
    else:
        import torch

        grad = torch.func.grad
        hessian = torch.func.hessian(loss)
    check(grad(loss)(a(0)), -0.125)
    check(hessian(a(0)), -4.25)
    check(grad(lambda w: update(w).as_gaussian().variance().sum())(a(0)), -0.25)
    check(grad(loss)(a(1)), -2.5)
    check(hessian(a(1)), -23 / 18)


@pytest.mark.torch
def test_shared_precision_vmap_derivatives():
    torch = pytest.importorskip("torch")
    origin = torch.zeros(3, dtype=torch.float64)
    row = stx.dense(torch.eye(3, dtype=origin.dtype)[:1])
    initial = Gaussian.from_covariance(stx.diag(torch.ones_like(origin))).online(max_observations=1)
    targets = torch.tensor([[1.0], [2.0]], dtype=origin.dtype)

    def batch(w):
        def observe(y):
            state = initial.condition(row, y, noise_precision=w)
            return state.log_prob(origin), state.as_gaussian().variance()[0]

        return torch.vmap(observe)(targets)

    # The first coordinate has precision p = 1 + w and mean w y / p.
    for w in (origin[0], origin.new_tensor(0.5)):
        p = 1 + w
        density = 0.5 / p - 0.5 * targets[:, 0] ** 2 * (1 - 1 / p**2)
        variance = -torch.ones_like(density) / p**2
        check(torch.func.grad(lambda t: batch(t)[0].sum())(w), density.sum())
        check(torch.func.grad(lambda t: batch(t)[1].sum())(w), variance.sum())
        for actual, expected in zip(torch.func.jacfwd(batch)(w), (density, variance), strict=True):
            check(actual, expected)


@pytest.mark.parametrize("dtype,value", [(np.float32, 1e-39), (np.float64, 1e-310)])
def test_subnormal_precision_jvp(autodiff_backend, dtype, value):
    def a(x):
        return autodiff_backend.array(np.asarray(x, dtype=dtype))

    initial = Gaussian.from_covariance(stx.diag(a([1, 1, 1]))).online(max_observations=1)
    row = stx.dense(a([[1, 0, 0]]))

    def moments(w):
        state = initial.condition(row, a([2]), noise_precision=w)
        return state.mean()[0], state.variance()[0]

    if autodiff_backend.name == "jax":
        jvp = jax.jvp
    else:
        import torch

        jvp = torch.func.jvp
    _, (mean, variance) = jvp(moments, (a(value),), (a(1),))
    check(mean, 2.0)
    check(variance, -1.0)


# Prior variance, design, target and noise variance of one scalar observation whose
# standardized row or target leaves the range of the dtype.
EXTREME_SCALES = [
    (np.float64, 1e300, 1e-200, 1e300, 1e300),
    (np.float64, 1e300, 1.0, 1e-300, 1e300),
    (np.float64, 1e-300, 1e200, 1e100, 1e300),
    (np.float64, 1e200, 1e-200, 1e-50, 1e-200),
    (np.float32, 1e30, 1e-32, 1e32, 1e32),
    (np.float32, 1e30, 1.0, 1e-30, 1e30),
    (np.float32, 1e-30, 1e20, 1e10, 1e30),
    (np.float32, 1e20, 1e-20, 1e-5, 1e-20),
]

ROOMY = stx.Limits(max_dense_entries=9)


def scalar_posterior(c, h, y, r):
    """Mean and variance under a zero prior mean, from rationals that cannot underflow."""
    c, h, y, r = (Fraction(float(v)) for v in (c, h, y, r))
    system = h * c * h + r
    return float(c * h * y / system), float(c * r / system)


@pytest.mark.parametrize(
    "metric,dtype,c,h,y,r",
    [("noise", *case) for case in EXTREME_SCALES]
    + [(metric, *case) for metric in ("precision", "correlated") for case in EXTREME_SCALES[::4]],
)
def test_extreme_scales_reach_the_mean(backend, metric, dtype, c, h, y, r):
    def a(x):
        return backend.array(np.asarray(x, dtype=dtype))

    prior = Gaussian.from_covariance(stx.diag(a([c, 1.0])), limits=ROOMY)
    initial = prior.online(max_observations=3)
    noise = {
        "noise": {"noise": a([r])},
        "precision": {"noise_precision": a([1 / r])},
        "correlated": {"noise": stx.dense(a([[r]]))},
    }[metric]
    state = initial.condition(stx.dense(a([[h, 0]])), a([y]), **noise)
    mean, variance = scalar_posterior(*(dtype(v) for v in (c, h, y, r)))
    assert mean != 0 and state.status == stx.Status.OK
    assert_close(state.mean(), [mean, 0], rtol=1e-5, atol=0)
    assert_close(state.variance(), [variance, 1], rtol=1e-5, atol=0)

    # Another slot changes the other coordinate alone, and leaves without a trace.
    both = state.condition(stx.dense(a([[0, 1]])), a([3]), noise=a([2]))
    assert_close(both.mean(), [mean, 1], rtol=1e-5, atol=0)
    back = both.remove(1)
    assert back.status == stx.Status.OK
    assert_close(back.mean(), [mean, 0], rtol=1e-5, atol=0)
    assert_close(both.remove(0).mean(), [0, 1], rtol=1e-5, atol=0)
    assert_close(both.remove([0, 1]).variance(), [c, 1], rtol=1e-5, atol=0)


@pytest.mark.parametrize("dtype,c,h,y,r", EXTREME_SCALES[::4])
def test_extreme_scales_complex_and_channels(backend, dtype, c, h, y, r):
    complex_dtype = np.result_type(dtype, np.complex64)

    def a(x):
        return backend.array(np.asarray(x, dtype=complex_dtype))

    state = (
        Gaussian.from_covariance(stx.diag(a([c])), mean=a(np.zeros((1, 2))), limits=ROOMY)
        .online(max_observations=1)
        .condition(stx.dense(a([[1j * h]])), a([[y, 1j * y]]), noise=a([r]))
    )
    mean, _ = scalar_posterior(*(dtype(v) for v in (c, h, y, r)))
    # The gain carries the conjugate of the design.
    assert state.status == stx.Status.OK
    assert_close(state.mean(), [[-1j * mean, mean]], rtol=1e-5, atol=0)


@pytest.mark.parametrize(
    "dtype,c,h,y,r", [(np.float64, 1e300, 1e-200, 1e200, 1e300), EXTREME_SCALES[4]]
)
def test_extreme_scales_derivatives(autodiff_backend, dtype, c, h, y, r):
    def a(x):
        return autodiff_backend.array(np.asarray(x, dtype=dtype))

    def mean(h, y, r):
        state = Gaussian.from_covariance(stx.diag(a([c])), limits=ROOMY).online(max_observations=2)
        return state.condition(stx.dense(h[None, None]), y[None], noise=r[None]).mean()[0]

    def weighted(w):
        state = Gaussian.from_covariance(stx.diag(a([c])), limits=ROOMY).online(max_observations=2)
        return state.condition(stx.dense(a([[h]])), a([y]), noise_precision=w[None]).mean()[0]

    arguments = (a(h), a(y), a(r))
    if autodiff_backend.name == "jax":
        gradients = jax.jit(jax.grad(mean, argnums=(0, 1, 2)))(*arguments)
        slope = jax.jit(jax.grad(weighted))(a(1 / r))
        batch = jax.jit(jax.vmap(mean, in_axes=(None, 0, None)))(a(h), a([y, -y / 2, 0]), a(r))
    else:
        import torch

        gradients = torch.func.grad(mean, argnums=(0, 1, 2))(*arguments)
        slope = torch.func.grad(weighted)(a(1 / r))
        batch = torch.vmap(mean, in_dims=(None, 0, None))(a(h), a([y, -y / 2, 0]), a(r))
    # The row is uninformative, so the mean is c h y / r to rounding.
    c, h, y, r = (Fraction(float(dtype(v))) for v in (c, h, y, r))
    value = c * h * y / r
    for actual, expected in zip(
        (*gradients, slope), (value / h, value / y, -value / r, c * h * y), strict=True
    ):
        assert_close(actual, float(expected), rtol=1e-5, atol=0)
    assert_close(batch, [float(value), float(-value / 2), 0], rtol=1e-5, atol=0)


@pytest.mark.torch
@pytest.mark.parametrize("compiler", ["eager", "aot_eager"])
def test_extreme_scales_fullgraph(compiler):
    torch = pytest.importorskip("torch")

    def run(c, h, y, r):
        state = Gaussian.from_covariance(stx.diag(c), limits=ROOMY).online(max_observations=2)
        state = state.condition(stx.dense(h), y, noise=r)
        return state.mean(), state.remove(0).variance(), state.status

    c, y, r = (torch.tensor([1e300], dtype=torch.float64, requires_grad=i == 1) for i in range(3))
    compiled = torch.compile(run, fullgraph=True, backend=compiler, isolate_recompiles=True)
    mean, variance, status = compiled(c, torch.tensor([[1e-200]], dtype=c.dtype), y, r)
    assert status == stx.Status.OK
    assert_close(mean, [1e100], rtol=1e-12, atol=0)
    assert_close(variance, [1e300], rtol=1e-12, atol=0)
    assert_close(torch.autograd.grad(mean.sum(), y)[0], [1e-200], rtol=1e-12, atol=0)


@pytest.mark.parametrize(
    "dtype,scale,targets", [(np.float32, 1e30, [1e35, 1e-35]), (np.float64, 1e300, [1e300, 1e-300])]
)
def test_lost_channel_is_unresolved(autodiff_backend, dtype, scale, targets):
    def a(x):
        return autodiff_backend.array(np.asarray(x, dtype=dtype))

    # No power of two brings both channels into range, and half of each target is the mean.
    prior = Gaussian.from_covariance(stx.diag(a([scale])), mean=a(np.zeros((1, 2))), limits=ROOMY)
    initial = prior.online(max_observations=1)
    row = stx.dense(a([[1]]))

    def loss(y, noise):
        trial = initial.condition(row, y, noise=noise)
        kept = stx.recover(trial, initial)
        return kept.mean().sum() + kept.variance().sum()

    y, noise = a([targets]), a([scale])
    assert initial.condition(row, y, noise=noise).status == stx.Status.UNRESOLVED
    if autodiff_backend.name == "jax":
        gradients = jax.jit(jax.grad(loss, argnums=(0, 1)))(y, noise)
    else:
        import torch

        gradients = torch.func.grad(loss, argnums=(0, 1))(y, noise)
    for gradient in gradients:
        assert_close(gradient, np.zeros(gradient.shape), rtol=0, atol=0)

    # Each channel alone fits.
    for target in targets:
        alone = initial.condition(row, a([[target, 0]]), noise=noise)
        assert alone.status == stx.Status.OK
        assert_close(alone.mean(), [[target / 2, 0]], rtol=1e-5, atol=0)


@pytest.mark.parametrize("dtype,c,h,y,r", EXTREME_SCALES[::4])
def test_missing_and_zero_rows_beside_extreme_scales(backend, dtype, c, h, y, r):
    def a(x):
        return backend.array(np.asarray(x, dtype=dtype))

    state = (
        Gaussian.from_covariance(stx.diag(a([c])), limits=ROOMY)
        .online(max_observations=3)
        .condition(
            stx.dense(a([[np.nan], [h], [0]])),
            a([np.nan, y, y]),
            noise_precision=a([0, 1 / r, 1]),
        )
    )
    mean, variance = scalar_posterior(*(dtype(v) for v in (c, h, y, r)))
    assert state.status == stx.Status.OK and state.count == 3
    assert_close(state.mean(), [mean], rtol=1e-5, atol=0)
    assert_close(state.variance(), [variance], rtol=1e-5, atol=0)
    assert_close(state.remove([0, 2]).mean(), [mean], rtol=1e-5, atol=0)
    assert_close(state.remove(1).mean(), [0], rtol=0, atol=0)


@pytest.mark.parametrize("case", ["independent", "correlated"])
def test_small_components_survive_mixed_precisions(backend, case):
    def a(x):
        return backend.array(np.asarray(x, dtype=np.float64))

    if case == "independent":
        # The second row is far sharper than the first, which shares a coordinate with it.
        # Elimination that starts with the sharp row cancels the first mean to rounding.
        c, m = np.array([3.5e-10, 2.1e24, 4.7e-30]), np.zeros(3)
        h = np.array([[-7.3e6, 0.0, 2.8e19], [0.0, 0.0, -5.1e-35]])
        y, r = np.array([-4922.0, 2.6e-13]), np.diag([2.6e41, 1.2e-60])
        noise = a(np.diagonal(r))
    else:
        # Whitening hides the second row behind the first. Its prediction alone moves
        # the first coordinate, through the noise.
        c, m = np.ones(2), np.array([0.0, 1e300])
        h, y = np.array([[1e150, 0.0], [0.0, 1e-180]]), np.zeros(2)
        r = np.array([[1e300, 5e299], [5e299, 1e300]])
        noise = stx.dense(a(r))
    prior = Gaussian.from_covariance(stx.diag(a(c)), mean=a(m), limits=ROOMY)
    state = prior.online(max_observations=2).condition(stx.dense(a(h)), a(y), noise=noise)

    exact = np.vectorize(lambda v: Fraction(float(v)), otypes=[object])
    c, m, h, y, r = map(exact, (c, m, h, y, r))
    (p, q), (_, s) = h @ (c[:, None] * h.T) + r
    y = y - h @ m
    dual = np.array([s * y[0] - q * y[1], p * y[1] - q * y[0]]) / (p * s - q * q)
    assert state.status == stx.Status.OK
    assert_close(state.mean(), (m + c * (dual @ h)).astype(float), rtol=1e-10, atol=0)


def test_repeated_selection_mix_is_budgeted(backend):
    def a(x):
        return backend.array(np.asarray(x, dtype=np.float64))

    wide = 1000
    selection = stx.selection(backend.array(np.zeros(wide, dtype=int)), 1)
    mixed = stx.dense(a(np.full((1, wide), 1 / wide))) @ selection

    def update(observation, **limits):
        prior = Gaussian.from_covariance(
            stx.diag(a([2.0])), mean=a([0.0]), limits=stx.Limits(**limits)
        )
        initial = prior.online(max_observations=1)
        return initial.condition(observation, a([1.0]), noise=a([1.0]))

    for limits in (
        {"max_dense_entries": 1, "max_stored_entries": 64},
        {"max_dense_entries": wide - 1},
        {"max_dense_entries": wide, "max_stored_entries": wide},
    ):
        with pytest.raises(stx.PlanningError, match="1000 dense entries"):
            update(mixed, **limits)
    for state in (
        update(mixed, max_dense_entries=wide, max_stored_entries=wide + 64),
        # Without a dense mix, the tight budget still suffices.
        update(stx.dense(a([[1.0]])), max_dense_entries=1, max_stored_entries=64),
    ):
        assert_close(state.mean(), [2 / 3], rtol=1e-12, atol=0)


@pytest.mark.parametrize("dtype,c,h,y,r", EXTREME_SCALES[::4])
def test_extreme_scales_density(backend, dtype, c, h, y, r):
    def a(x):
        return backend.array(np.asarray(x, dtype=dtype))

    state = Gaussian.from_covariance(stx.diag(a([c])), limits=ROOMY).online(max_observations=1)
    state = state.condition(stx.dense(a([[h]])), a([y]), noise_precision=a([1 / r]))
    # The deviation dwarfs the mean, so only the normalizer remains at the origin.
    for law in (state, state.as_gaussian()):
        assert_close(law.log_prob(a([0])), -0.5 * np.log(2 * np.pi * c), rtol=1e-5, atol=0)


@pytest.mark.parametrize("metric", ["noise", "noise_precision"])
@pytest.mark.parametrize("entries", [(1.0, 16.0, 0.5), (2.0, 5.0, 0.0), (1e-4, 1e4, 0.0)])
def test_derivatives_at_zero_entries(autodiff_backend, metric, entries):
    """A power of two must move a zero input and its derivative alike."""
    if autodiff_backend.name == "jax":
        xp, modes = jnp, (jax.jacfwd, jax.jacrev)
    else:
        import torch as xp

        modes = (xp.func.jacfwd, xp.func.jacrev)

    def a(x):
        return autodiff_backend.array(np.asarray(x, dtype=np.float64))

    first, second, off = entries
    design, target = a([[0, 0], [1.0, 0], [0, 0.75]]), a([1.0, 0, 0])
    center, origin, eye = a([0, 0.3]), a([0.2, -0.4]), a(np.eye(2))
    matrix = a([[first, off, 0], [off, second, 0], [0, 0, 8.0]])
    swap = [a([[0, 1, 0], [1, 0, 0], [0, 0, 0]]), a([[0, 0, 1], [0, 0, 0], [1, 0, 0]])]
    spread, tilt = a(np.diag([0.5, 32.0])), a([[0, 1], [1, 0]])

    def inputs(t):
        # Six design entries, three targets, two noise and one prior covariance, two means.
        return (
            design + xp.reshape(t[:6], (3, 2)),
            target + t[6:9],
            matrix + t[9] * swap[0] + t[10] * swap[1],
            spread + t[11] * tilt,
            center + t[12:],
        )

    def window(t):
        h, y, noise, c, m = inputs(t)
        prior = Gaussian.from_covariance(
            stx.dense(c, stx.positive_definite), mean=m, limits=stx.Limits(max_dense_entries=16)
        )
        state = prior.online(max_observations=4)
        state = state.condition(stx.dense(h), y, **{metric: stx.dense(noise)})
        covariance = stx.compute(stx.apply(state.as_gaussian().covariance, eye))
        return state.mean(), state.variance(), covariance, state.log_prob(origin)

    def dense(t):
        h, y, noise, c, m = inputs(t)
        precision = xp.linalg.inv(noise) if metric == "noise" else noise
        information = xp.linalg.inv(c) + h.T @ precision @ h
        covariance = xp.linalg.inv(information)
        mean = m + covariance @ h.T @ precision @ (y - h @ m)
        error = origin - mean
        density = (xp.linalg.slogdet(information)[1] - error @ information @ error) / 2
        return mean, xp.diagonal(covariance), covariance, density - np.log(2 * np.pi)

    zero = a(np.zeros(14))
    for actual, expected in zip(window(zero), dense(zero), strict=True):
        assert_close(actual, expected, rtol=1e-8, atol=1e-10)
    for mode in modes:
        run = jax.jit(mode(window)) if xp is jnp else mode(window)
        for actual, expected in zip(run(zero), mode(dense)(zero), strict=True):
            expected = to_host_array(expected)
            assert_close(actual, expected, rtol=1e-6, atol=1e-8 * np.abs(expected).max())


# Prior variance, design, target and precision in units of the smallest normal number
# where negative. Some are subnormal, but the mean is not.
SUBNORMAL_INPUTS = [
    (2.0, -0.75, 1.0, 1.0),
    (8.0, 0.5, -0.875, 1.0),
    (2.0, 1.0, 1.0, -0.75),
    (1.0, -0.01, 1e4, 1.0),
    (1e30, 1.0, 1e30, -0.06),
    (1e30, -0.01, 1e10, 1.0),
    (1e30, 1e-10, -0.01, 1e-10),
    (1e30, -0.3, 1e30, -0.3),
]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("case", SUBNORMAL_INPUTS)
def test_subnormal_inputs_reach_the_mean(backend, dtype, case):
    """Processors that read subnormal numbers as zero must not lose them."""

    def a(x):
        return backend.array(np.asarray(x, dtype=dtype))

    def run(c, h, y, w):
        prior = Gaussian.from_covariance(stx.diag(a([c, 1])), limits=ROOMY)
        empty = prior.online(max_observations=2)
        return empty.condition(stx.dense(h), y, noise_precision=w)

    unit = Fraction(float(np.finfo(dtype).tiny))
    c, h, y, w = (float(-Fraction(v) * unit if v < 0 else v) for v in case)
    c, h, y, w = (float(dtype(v)) for v in (c, h, y, w))
    exact = [Fraction(v) for v in (c, h, y, w)]
    mean = exact[0] * exact[1] * exact[2] * exact[3] / (1 + exact[0] * exact[1] ** 2 * exact[3])
    arrays = (a([[h, 0]]), a([y]))
    updates = [lambda h, y, w: run(c, h, y, w)]
    if backend.name == "jax":
        updates.append(jax.jit(updates[0]))
    for update in updates:
        for precision in (a([w]), a(w)):
            state = update(*arrays, precision)
            if mean >= unit:
                assert state.status == stx.Status.OK
                assert_close(state.mean(), [float(mean), 0], rtol=1e-3, atol=0)
            elif state.status == stx.Status.OK:
                assert_close(state.mean(), [0, 0], rtol=0, atol=float(unit))
        # An exact zero in the place of each subnormal number has an exact answer.
        healthy = (a([[max(0, case[1]), 0]]), a([max(0, case[2])]), a([max(0, case[3])]))
        state = update(*healthy)
        assert state.status == stx.Status.OK
        assert_close(state.mean(), [0, 0], rtol=0, atol=0)
    python = run(c, *arrays, w)
    assert python.status == run(c, *arrays, a([w])).status


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_removal_uncovers_a_subnormal_row(backend, dtype):
    def a(x):
        return backend.array(np.asarray(x, dtype=dtype))

    c, tiny = (1e25 if dtype == np.float32 else 1e280), np.finfo(dtype).tiny
    initial = Gaussian.from_covariance(stx.diag(a([c])), limits=ROOMY).online(max_observations=2)
    h, y = float(dtype(tiny / 128)), 1e3
    state = initial.condition(stx.dense(a([[h], [1]])), a([y, 3]), noise=a([1, c]))
    # The second slot hides the first one, which alone holds the whole mean.
    for law, mean in ((state, 1.5), (state.remove(0), 1.5), (state.remove(1), c * h * y)):
        assert law.status == stx.Status.OK
        assert_close(law.mean(), [mean], rtol=1e-3, atol=0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_subnormal_mix_of_a_selection(backend, dtype):
    def a(x):
        return backend.array(np.asarray(x, dtype=dtype))

    c, tiny = (1e25 if dtype == np.float32 else 1e280), np.finfo(dtype).tiny
    h = float(dtype(tiny / 128))
    initial = Gaussian.from_covariance(stx.diag(a([1, 1, c])), limits=ROOMY).online(
        max_observations=2
    )

    def update(mix, picked):
        rows = stx.dense(a([mix])) @ stx.selection(backend.array(np.array(picked)), 3)
        return initial.condition(rows, a([1e3]), noise=a([1]))

    state = update([0, h], [0, 2])
    assert state.status == stx.Status.OK
    assert_close(state.mean(), [0, 0, c * h * 1e3], rtol=1e-3, atol=0)
    # The sum of two entries is out of sight, unless a normal entry hides it.
    assert update([h, h], [2, 2]).status == stx.Status.UNRESOLVED
    assert update([1, h], [0, 0]).status == stx.Status.OK


def test_subnormal_noise_correlation(backend):
    def a(x):
        return backend.array(np.asarray(x, dtype=np.float32))

    # Small variances, whose covariance is subnormal but far from negligible.
    unit = 2.0**-124
    prior = Gaussian.from_covariance(stx.diag(a([unit, unit])), limits=ROOMY)
    noise = np.array([[1, 0.125], [0.125, 1]])
    state = prior.online(max_observations=2).condition(
        stx.dense(a(np.eye(2))), a([1, 0]), noise=stx.dense(a(noise * unit))
    )
    assert state.status == stx.Status.OK
    assert_close(state.mean(), np.linalg.solve(np.eye(2) + noise, [1, 0]), rtol=1e-5, atol=0)


@pytest.mark.torch
def test_subnormal_inputs_fullgraph():
    torch = pytest.importorskip("torch")
    tiny = torch.finfo(torch.float32).tiny

    def run(c, h, y, w):
        state = Gaussian.from_covariance(stx.diag(c), limits=ROOMY).online(max_observations=1)
        state = state.condition(stx.dense(h), y, noise_precision=w)
        return state.mean(), state.status

    c, y = torch.tensor([8.0]), torch.tensor([0.875 * tiny], requires_grad=True)
    compiled = torch.compile(run, fullgraph=True, backend="aot_eager", isolate_recompiles=True)
    mean, status = compiled(c, torch.tensor([[0.5]]), y, torch.ones(1))
    assert status == stx.Status.OK
    assert_close(mean, [0.875 * tiny * 4 / 3], rtol=1e-5, atol=0)
    assert_close(torch.autograd.grad(mean.sum(), y)[0], [4 / 3], rtol=1e-5, atol=0)


@pytest.mark.parametrize(
    "dtype,h,y,r,mean",
    [
        (np.float64, 1.0, 1e308, 1.0, 5e307),
        (np.float64, 1.0, 1.5e308, 2.0, 5e307),
        (np.float64, 2.3e-308, 1e308, 1.0, 2.3),
        (np.float32, 1.0, 2e38, 1.0, 1e38),
        (np.float32, 1.0, 3e38, 2.0, 1e38),
        (np.float32, 1.0, 2.0, 1.0, 1.0),
    ],
)
def test_noise_scaling_keeps_the_ends_of_the_range(backend, dtype, h, y, r, mean):
    def a(x):
        return backend.array(np.asarray(x, dtype=dtype))

    initial = Gaussian.from_covariance(stx.diag(a([1])), limits=ROOMY).online(max_observations=1)
    for noise in ({"noise": a([r])}, {"noise_precision": a([1 / r])}):
        state = initial.condition(stx.dense(a([[h]])), a([y]), **noise)
        assert state.status == stx.Status.OK
        assert_close(state.mean(), [mean], rtol=1e-5, atol=0)


def test_zero_precision_slot_adds_no_rounding(backend):
    def a(x):
        return backend.array(np.asarray(x, dtype=np.float32))

    # Only the slot without precision sees the last coordinate, through a large row.
    prior = Gaussian.from_covariance(
        stx.diag(a([1.5e-3, 2.3e-2, 1.7e-3])), mean=a([-195.0, 0, 0]), limits=ROOMY
    )
    rows = stx.dense(a([[783.0, 116.0, -2069.0], [6.2e-4, -8.2e-3, 0]]))
    state = prior.online(max_observations=3).condition(
        rows, a([0, -6325.0]), noise_precision=a([0, 4.9e6])
    )
    assert state.status == stx.Status.OK
    assert_close(state.mean()[2], 0, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("m,y", [(0.75, 2.25), (0.75, 4.0), (-0.75, 4.0), (0.0, 2.25)])
def test_subnormal_prior_mean_joins_the_sum(backend, dtype, m, y):
    def a(x):
        return backend.array(np.asarray(x, dtype=dtype))

    tiny = float(np.finfo(dtype).tiny)

    def run(m, y):
        prior = Gaussian.from_covariance(stx.diag(a([1])), mean=m, limits=ROOMY)
        state = prior.online(max_observations=1).condition(stx.dense(a([[1]])), y, noise=a([1]))
        return state.mean(), state.status

    # The second channel is large, and must not hide the first one.
    for run_ in (run, jax.jit(run)) if backend.name == "jax" else (run,):
        mean, status = run_(a([m * tiny]), a([y * tiny]))
        assert status == stx.Status.OK
        assert_close(mean, [(m + y) / 2 * tiny], rtol=1e-5, atol=0)
        mean, status = run_(a([[m * tiny, 1]]), a([[y * tiny, 2]]))
        assert status == stx.Status.OK
        assert_close(mean, [[(m + y) / 2 * tiny, 1.5]], rtol=1e-5, atol=0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("correlated", [False, True])
def test_orthogonal_rows_cancel_exactly(backend, dtype, correlated):
    def a(x):
        return backend.array(np.asarray(x, dtype=dtype))

    initial = Gaussian.from_covariance(
        stx.diag(a(np.ones(2))), limits=stx.Limits(max_dense_entries=4)
    ).online(max_observations=2)

    def run(h, y):
        noise = stx.dense(a(np.eye(2))) if correlated else 1.0
        state = initial.condition(stx.dense(h), y, noise=noise)
        fewer = state.remove(1)
        return state.mean(), state.status, fewer.mean(), fewer.status

    # A zero between normal terms is exact, both in the coupling and in the mean.
    h, y = a([[1, 1], [1, -1]]), a([1, 1])
    for run_ in (run, jax.jit(run)) if backend.name == "jax" else (run,):
        mean, status, fewer, fewer_status = run_(h, y)
        assert status == fewer_status == stx.Status.OK
        assert_close(mean, [2 / 3, 0], rtol=1e-5, atol=1e-6)
        assert_close(fewer, [1 / 3, 1 / 3], rtol=1e-5, atol=0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_omitted_subnormal_mix_row(backend, dtype):
    def a(x):
        return backend.array(np.asarray(x, dtype=dtype))

    h = np.finfo(dtype).tiny / 2
    initial = Gaussian.from_covariance(
        stx.diag(a(np.ones(2))), limits=stx.Limits(max_dense_entries=4)
    ).online(max_observations=2)
    rows = stx.dense(a([[h, h], [0.5, 0.5]])) @ stx.selection(backend.array(np.array([0, 0])), 2)
    state = initial.condition(rows, a([0, 1]), noise_precision=a([0, 1]))
    assert state.status == stx.Status.OK
    assert_close(state.mean(), [0.5, 0], rtol=1e-5, atol=0)
    # The same row still matters once it has a precision.
    state = initial.condition(rows, a([1e10, 1]), noise_precision=a([1, 1]))
    assert state.status == stx.Status.UNRESOLVED


@pytest.mark.parametrize(
    "dtype,size", [(np.float32, 1e10), (np.float64, 1e100), (np.float64, 1e140)]
)
@pytest.mark.parametrize("m", [0.0, 0.75])
def test_large_derivative_at_a_tiny_mean(autodiff_backend, dtype, size, m):
    backend = autodiff_backend

    def a(x):
        return backend.array(np.asarray(x, dtype=dtype))

    m = m * float(np.finfo(dtype).tiny)

    prior = Gaussian.from_covariance(stx.diag(a([size])), mean=a([m]), limits=ROOMY)
    initial = prior.online(max_observations=1)

    def update(x):
        return initial.condition(stx.dense(x[None, None]), a([size]), noise=a([1]))

    def mean(x):
        return update(x).mean()[0]

    assert update(a(0)).status == stx.Status.OK
    # The mean is m + size * x * (size - x * m) / (1 + size * x^2).
    if backend.name == "jax":
        _, forward = jax.jit(lambda x: jax.jvp(mean, (x,), (a(1),)))(a(0))
        reverse = jax.jit(jax.grad(mean))(a(0))
    else:
        import torch

        _, forward = torch.func.jvp(mean, (a(0),), (a(1),))
        reverse = torch.func.grad(mean)(a(0))
    assert_close(forward, size**2, rtol=1e-5, atol=0)
    assert_close(reverse, size**2, rtol=1e-5, atol=0)


NAN_MOMENTS = {
    "mean": lambda state, x: state.mean(),
    "variance": lambda state, x: state.variance(),
    "log_prob": lambda state, x: state.log_prob(x),
    "law": lambda state, x: state.as_gaussian().log_prob(x),
}


def _transforms(backend):
    """Reverse mode, forward mode and mapping, compiled where the backend can nest it."""
    if backend.name == "jax":
        return jax.grad, jax.jvp, jax.vmap, (lambda f: f, jax.jit)
    import torch

    return torch.func.grad, torch.func.jvp, torch.vmap, (lambda f: f,)


def _nan_window(a):
    """A window with one occupied slot, and two rows that fill the rest of it."""
    prior = Gaussian.from_covariance(stx.diag(a([1, 2, 3])), mean=a([0.5, 0, -1]), limits=ROOMY)
    state = prior.online(max_observations=3)
    state = state.condition(stx.dense(a([[1, 1, 0]])), a([2]), noise=a([1]))
    return state, a([[1, 0, 1], [0, 2, 1]])


@pytest.mark.parametrize(
    "moment,dtype",
    [
        ("mean", np.float32),
        ("mean", np.complex128),
        ("variance", np.float64),
        ("log_prob", np.float64),
        ("law", np.float64),
    ],
)
def test_raw_nan_target_has_nan_derivatives(autodiff_backend, moment, dtype):
    def a(x):
        return autodiff_backend.array(np.asarray(x, dtype=dtype))

    state, rows = _nan_window(a)
    origin = a([0, 0, 0])
    grad, jvp, vmap, compilers = _transforms(autodiff_backend)

    def update(y):
        return state.condition(stx.dense(rows), y, noise=1.0)

    def loss(y):
        value = NAN_MOMENTS[moment](update(y), origin)
        return (value.real if dtype == np.complex128 else value).sum()

    assert update(a([np.nan, 1])).status == stx.Status.UNRESOLVED
    lanes = a([[np.nan, 1], [1, 2]])
    for compiled in compilers:
        assert np.isnan(to_host_array(compiled(grad(loss))(lanes[0]))).all()
    # A failed lane leaves the other one alone.
    gradient = to_host_array(compiled(vmap(grad(loss)))(lanes))
    assert np.isnan(gradient[0]).all() and np.isfinite(gradient[1]).all()
    check(gradient[1], compiled(grad(loss))(lanes[1]))
    _, tangent = compiled(lambda y: jvp(loss, (y,), (a([0, 1]),)))(lanes[0])
    assert np.isnan(to_host_array(tangent))


def test_nan_failure_survives_later_updates(autodiff_backend):
    def a(x):
        return autodiff_backend.array(np.asarray(x, dtype=np.float64))

    state, rows = _nan_window(a)
    grad, _, _, compilers = _transforms(autodiff_backend)

    def fail(y):
        return state.condition(stx.dense(rows), y, noise=1.0)

    later = {
        "remove": lambda y: fail(y).remove(0),
        "too many slots": lambda y: fail(y).remove([0, 1, 2, 3]),
        "update": lambda y: fail(y).remove(0).condition(stx.dense(rows[:1]), a([1]), noise=1.0),
        "too many rows": lambda y: state.condition(
            stx.dense(a(np.ones((4, 3)))), a([1, 1, 1, 1]) * y[0], noise=1.0
        ),
    }
    for name, update in later.items():
        gradient = compilers[-1](grad(lambda y, update=update: update(y).mean().sum()))
        assert np.isnan(to_host_array(gradient(a([np.nan, 1])))[0]), name


def test_missing_nan_target_keeps_exact_derivatives(autodiff_backend):
    def a(x):
        return autodiff_backend.array(np.asarray(x, dtype=np.float64))

    state, rows = _nan_window(a)
    origin = a([0, 0, 0])
    grad, _, vmap, compilers = _transforms(autodiff_backend)

    def loss(y, rows=rows, precision=(0.0, 1.0)):
        trial = state.condition(stx.dense(rows), y, noise_precision=a(precision))
        # Evict the row that was there first.
        trial = trial.remove(0)
        return trial.mean().sum() + trial.variance().sum() + trial.log_prob(origin)

    expected = to_host_array(compilers[-1](grad(lambda y: loss(y, rows[1:], (1.0,))))(a([1])))[0]
    assert np.isfinite(expected) and expected != 0
    gradients = [
        *(compiled(grad(loss))(a([np.nan, 1])) for compiled in compilers),
        *compilers[-1](vmap(grad(loss)))(a([[np.nan, 1], [5, 1]])),
    ]
    for gradient in map(to_host_array, gradients):
        assert gradient[0] == 0
        check(gradient[1], expected)


def test_recover_raw_nan_target(autodiff_backend):
    def a(x):
        return autodiff_backend.array(np.asarray(x, dtype=np.float64))

    _, rows = _nan_window(a)
    origin = a([0, 0, 0])
    grad, jvp, vmap, compilers = _transforms(autodiff_backend)

    def moments(state):
        return state.mean().sum() + state.variance().sum() + state.log_prob(origin)

    def start(scale):
        prior = Gaussian.from_covariance(
            stx.diag(a([1, 2, 3]) * scale), mean=a([1, 2, 3]) * scale, limits=ROOMY
        )
        state = prior.online(max_observations=3)
        return state.condition(stx.dense(rows[:1]), a([2]) * scale, noise=scale)

    def loss(inputs):
        # The prior, the earlier row and the new one share their scale.
        y, scale = inputs[:2], inputs[2]
        state = start(scale)
        trial = state.condition(stx.dense(rows), y, noise=scale)
        return moments(stx.recover(trial, state))

    expected = to_host_array(compilers[-1](grad(lambda scale: moments(start(scale))))(a(1.5)))
    failed = a([np.nan, 1, 1.5])
    for compiled in compilers:
        gradient = to_host_array(compiled(grad(loss))(failed))
        np.testing.assert_array_equal(gradient[:2], 0)
        check(gradient[2], expected)
    gradient = to_host_array(compiled(vmap(grad(loss)))(a([[np.nan, 1, 1.5], [1, 1, 1.5]])))
    np.testing.assert_array_equal(gradient[0, :2], 0)
    check(gradient[0, 2], expected)
    assert np.isfinite(gradient).all() and (gradient[1, :2] != 0).all()
    forward = compiled(lambda x, dx: jvp(loss, (x,), (dx,))[1])
    np.testing.assert_array_equal(to_host_array(forward(failed, a([1, 1, 0]))), 0)
    check(forward(failed, a([1, 1, 1])), expected)


@pytest.mark.torch
def test_fullgraph_raw_nan_target():
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        state, rows = _nan_window(lambda x: torch.tensor(x, dtype=torch.float64))

        def update(y, precision):
            trial = state.condition(stx.dense(rows), y, noise_precision=precision)
            kept = stx.recover(trial, state)
            return trial.mean().sum() + trial.variance().sum(), kept.mean().sum(), trial.status

        compiled = torch.compile(update, fullgraph=True, backend="aot_eager")
        y = torch.tensor([float("nan"), 1.0], dtype=torch.float64, requires_grad=True)
        for weight, code in ((1.0, stx.Status.UNRESOLVED), (0.0, stx.Status.OK)):
            precision = torch.tensor([weight, 1.0], dtype=torch.float64)
            active, kept, status = compiled(y, precision)
            assert status == code
            (active,) = torch.autograd.grad(active, y, retain_graph=True)
            (kept,) = torch.autograd.grad(kept, y)
            if weight:
                assert active.isnan().all()
                np.testing.assert_array_equal(to_host_array(kept), 0)
            else:
                expected = torch.func.grad(lambda t: update(t, precision)[0])(y.detach())
                assert active[0] == kept[0] == 0
                assert active[1] != 0
                check(active, expected)


@pytest.mark.torch
@pytest.mark.parametrize("shape", [(), (1,)])
@pytest.mark.parametrize("metric", ["noise", "noise_precision"])
@pytest.mark.parametrize("first", [2.0, np.nan], ids=["healthy", "failed"])
def test_numpy_noise_keeps_torch_derivatives(metric, shape, first):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        ones = torch.ones(2, dtype=torch.float64)
        state = Gaussian.from_covariance(stx.diag(ones), limits=ROOMY).online(max_observations=2)
        row = stx.dense(torch.eye(2, dtype=torch.float64)[:1])
        constant = {metric: np.ones(shape)}

        def active(y):
            return state.condition(row, y, **constant).mean().sum()

        def kept(y):
            return stx.recover(state.condition(row, y, **constant), state).mean().sum()

        def removed(y):
            return state.condition(row, y, **constant).remove(0).mean().sum()

        # A failed lane leaves the healthy one beside it alone.
        targets = torch.tensor([[first], [1.0]], dtype=torch.float64)
        failed = np.isnan(first)
        for loss, expected in (
            (active, [[np.nan if failed else 0.5], [0.5]]),
            (kept, [[0.0 if failed else 0.5], [0.5]]),
            (removed, [[np.nan if failed else 0.0], [0.0]]),
        ):
            gradient = torch.func.grad(loss)
            np.testing.assert_array_equal(to_host_array(torch.vmap(gradient)(targets)), expected)
            rows = [to_host_array(gradient(y)) for y in targets]
            np.testing.assert_array_equal(rows, expected)
