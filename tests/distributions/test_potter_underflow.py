"""The full Potter underflow check runs only where a product could have been lost."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_close, to_host_array

import structax as stx
from structax.distributions import Gaussian, _online_rows

pytestmark = pytest.mark.parametrize("dtype", [np.float32, np.float64])


def online(backend, covariance, dtype):
    return Gaussian.from_covariance(stx.dense(backend.array(covariance.astype(dtype)))).online()


@pytest.fixture
def reject(monkeypatch):
    """Make the full check reject, so that a status tells whether it decided the update."""

    def install(array):
        never = array(np.zeros((), dtype=np.bool_))
        monkeypatch.setattr(_online_rows, "_potter_underflow_ok", lambda *_, **__: never)

    return install


def sparse_problem(layout):
    """Rows whose image under the root, or update column, holds exact zeros."""
    if layout == "one-hot":
        return np.diag([1.0, 2.0, 3.0]), np.array([[0.0, 1.0, 0.0]])
    if layout == "block":
        block = np.array([[2.0, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 4.0]])
        return block, np.array([[1.0, -2.0, 0.0]])
    # The root is lower triangular, so u has a zero that the column does not.
    return np.array([[2.0, 0.5], [0.5, 1.0]]), np.array([[1.0, 0.0]])


def posterior(covariance, rows, y, noise=1.0):
    gain = covariance @ rows.T @ np.linalg.inv(rows @ covariance @ rows.T + noise * np.eye(len(y)))
    return gain @ y


@pytest.mark.parametrize("layout", ["one-hot", "block", "triangular"])
def test_exact_zeros_skip_the_full_check(backend, dtype, layout, reject):
    reject(backend.array)
    covariance, rows = sparse_problem(layout)
    y = np.array([3.0])
    state = online(backend, covariance, dtype).condition(
        stx.dense(backend.array(rows.astype(dtype))), backend.array(y.astype(dtype)), noise=1.0
    )
    assert state.status == stx.Status.OK
    assert_close(state.mean(), posterior(covariance, rows, y), rtol=1e-5, atol=0)


@pytest.mark.parametrize("transform", ["jit", "scan", "vmap"])
def test_exact_zeros_skip_the_full_check_in_compiled_code(dtype, transform, reject):
    """A batched conditional evaluates both branches, but still selects the skipped one."""
    reject(jnp.asarray)
    covariance, rows = sparse_problem("block")
    prior = Gaussian.from_covariance(stx.dense(jnp.asarray(covariance, dtype))).online()
    if transform == "scan":
        rows = np.concatenate((rows, [[0.0, 0.0, 1.0]]))
    h = jnp.asarray(rows, dtype)

    def update(y):
        state = prior.condition(stx.dense(h), y, noise=1.0)
        return state.status, state.mean(errors="nan")

    y = np.arange(1.0, 1 + len(rows))
    if transform == "vmap":
        batch = np.stack((y, 2 * y))
        status, mean = jax.jit(jax.vmap(update))(jnp.asarray(batch, dtype))
        expected = np.stack([posterior(covariance, rows, v) for v in batch])
    else:
        status, mean = jax.jit(update)(jnp.asarray(y, dtype))
        expected = posterior(covariance, rows, y)
    assert np.all(to_host_array(status) == stx.Status.OK)
    assert_close(mean, expected, rtol=1e-5, atol=1e-6)


def flushed_problem(cause, dtype):
    """Standard deviations, a row, an observation and a weight that lose a product."""
    single = dtype == np.float32
    tiny = float(np.finfo(dtype).tiny)
    if cause == "u":
        # The first product row * root underflows.
        small, large, weight = (1e-20, 1e20, 1e18) if single else (1e-160, 1e160, 1e150)
        return np.array([small, 1.0]), [small, 1e-3 if single else 1e-10], large, weight
    if cause == "column":
        # Both entries of u are normal numbers, but the second product root * u underflows.
        deviation, small, large = (1e-15, 1e-12, 1e30) if single else (1e-100, 1e-160, 1e200)
        return np.full(2, deviation), [1.0, small], large, large
    if cause == "subnormal row":
        return np.ones(2), [1.0, tiny / 4], 1.0, 1.0
    return np.ones(2), [1.0, 1.0], 1.0, tiny / 4


@pytest.mark.parametrize("cause", ["u", "column", "subnormal row", "subnormal weight"])
@pytest.mark.parametrize("compiled", [False, True])
def test_possible_underflow_still_reaches_the_full_check(dtype, cause, compiled, reject):
    reject(jnp.asarray)
    deviations, row, y, weight = flushed_problem(cause, dtype)
    root = jnp.asarray(np.diag(deviations), dtype)
    data = jnp.asarray(row, dtype), jnp.asarray(y, dtype), jnp.asarray(weight, dtype)

    def status(root, data):
        carry = root, jnp.zeros(2, dtype), jnp.zeros((), jnp.int32)
        return _online_rows.potter_row(carry, data, lambda name, value: value)[2]

    run = jax.jit(status) if compiled else status
    assert run(root, data) == stx.Status.UNRESOLVED
    # Control: the same rejection never touches an ordinary row.
    healthy = jnp.ones(2, dtype), jnp.ones((), dtype), jnp.ones((), dtype)
    assert run(jnp.eye(2, dtype=dtype), healthy) == stx.Status.OK


def extreme_rows(dtype, count, n=4):
    """Roots, rows, observations and weights around the underflow threshold."""
    info = np.finfo(dtype)
    low, high = info.minexp, info.maxexp - 2
    rng = np.random.default_rng(299)

    def draw(exponent, shape, spread):
        power = np.clip(exponent + rng.uniform(-spread, spread, shape), low - info.nmant, high)
        return (np.exp2(power) * rng.choice([-1, 1], shape)).astype(dtype)

    cases = []
    for i in range(count):
        scale = rng.uniform(0.95 * low, 20)
        root = draw(scale, (n, n), 8)
        if i % 3 == 0:
            root = np.diag(np.diag(root))
        elif i % 3 == 1:
            root[rng.integers(n)] = draw(rng.uniform(low, 0), n, 8)
        row_scale = rng.choice([low - scale, low / 2, 0]) + rng.uniform(-40, 40)
        row = np.where(rng.random(n) < 0.3, dtype(0), draw(row_scale, n, 20))
        entries = np.abs(row)[:, None] > 0
        products = np.log2(np.abs(row)[:, None], where=entries, out=np.full((n, 1), -1e5))
        products = products + np.log2(np.abs(root), where=root != 0, out=np.full((n, n), -1e5))
        weight = np.abs(draw(min(high, -2 * products.max() + rng.uniform(-60, 8)), (), 1))
        cases.append((root, row, draw(rng.uniform(-20, high), (), 8), weight))
    return tuple(np.stack(part) for part in zip(*cases, strict=True))


@pytest.mark.parametrize("compiled", [False, True])
def test_skipping_never_changes_the_verdict(dtype, compiled, monkeypatch):
    """Forcing the full check on every row gives the status that the cheap bound gives."""
    count = 4096 if compiled else 200
    xp = jnp if compiled else np

    def true(*_):
        return xp.ones((), dtype=bool)

    def statuses(**patches):
        def status(root, row, y, weight):
            carry = root, xp.zeros(root.shape[0], dtype), xp.zeros((), np.int32)
            return _online_rows.potter_row(carry, (row, y, weight), lambda name, value: value)[2]

        rows = extreme_rows(dtype, count)
        with monkeypatch.context() as patch:
            for name, function in patches.items():
                patch.setattr(_online_rows, name, function)
            if compiled:
                return np.asarray(jax.jit(lambda a: jax.lax.map(lambda x: status(*x), a))(rows))
            with stx.use_backend("numpy"), np.errstate(all="ignore"):
                return np.array([status(*case) for case in zip(*rows, strict=True)])

    verdict = statuses()
    np.testing.assert_array_equal(verdict, statuses(_potter_underflow_risk=true))
    # Control: many of these rows fail only because of the full check.
    rejected = (verdict != 0) & (statuses(_potter_underflow_ok=true) == 0)
    assert rejected.sum() > count // 20


def test_sparse_rows_keep_their_derivatives(autodiff_backend, dtype):
    """The skipped check leaves the derivative of a sparse update alone."""
    covariance, rows = sparse_problem("block")
    state = online(autodiff_backend, covariance, dtype)
    y = autodiff_backend.array(np.array([3.0], dtype=dtype))

    def total(h):
        return state.condition(stx.dense(h), y, noise=1.0).mean().sum()

    h = autodiff_backend.array(rows.astype(dtype))
    if autodiff_backend.name == "jax":
        slope = jax.jit(jax.grad(total))(h)
    else:
        import torch

        slope = torch.func.grad(total)(h)
    step = 1e-6
    expected = [
        (
            posterior(covariance, rows + step * e[None], np.array([3.0])).sum()
            - posterior(covariance, rows - step * e[None], np.array([3.0])).sum()
        )
        / (2 * step)
        for e in np.eye(3)
    ]
    assert_close(slope[0], expected, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("channels", [None, 2])
@pytest.mark.parametrize("row", [[0.0, 0.0], [0.0, 1e-3]])
def test_risk_bound_does_not_overflow(dtype, channels, row):
    """A huge weighted innovation is an ordinary update to callers that trap overflow."""
    # The nonzero row is a control with ordinary data.
    huge = (1e38 if dtype == np.float32 else 5e307) if not any(row) else 1e3
    y = np.full((1,) if channels is None else (1, channels), huge, dtype=dtype)
    with stx.use_backend("numpy"), np.errstate(over="raise", invalid="raise", divide="raise"):
        state = (
            Gaussian.from_covariance(
                stx.dense(np.eye(2, dtype=dtype)), mean=np.zeros((2, *y.shape[1:]), dtype=dtype)
            )
            .online()
            .condition(
                stx.dense(np.array([row], dtype=dtype)),
                y,
                noise_precision=np.array([huge], dtype=dtype),
            )
        )
        assert state.status == stx.Status.OK
        mean, variance = state.mean(), state.variance()
    gain = huge * row[1] / (1 + huge * row[1] ** 2)
    expected = np.broadcast_to(
        np.array([0, gain * huge])[(...,) + (None,) * (y.ndim - 1)], mean.shape
    )
    assert_close(mean, expected, rtol=1e-5, atol=0)
    assert_close(variance, [1, 1 / (1 + huge * row[1] ** 2)], rtol=1e-5, atol=0)
