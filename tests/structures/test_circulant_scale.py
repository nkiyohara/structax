"""Circulant FFT normalization at extreme scales and under native differentiation."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax import kernels
from structax.backends import by_name, fft_scale

BACKENDS = ("numpy", "jax", pytest.param("torch", marks=pytest.mark.torch))


def namespace(backend):
    if backend == "torch":
        return pytest.importorskip("torch")
    return jnp if backend == "jax" else np


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("m", (8, 12, 16, 32, 64, 128, 256, 512))
def test_large_impulse_stays_finite(backend, m):
    xp = namespace(backend)
    with stx.use_backend(backend), stx.api.default_rules.bind(by_name(backend)).use():
        for dtype in ("f4", "f8", "c8", "c16"):
            column = xp.asarray(np.eye(1, m, dtype=dtype)[0])
            x = column * 2.0**125
            y = stx.circulant(column).matvec(x)
            assert y.dtype == x.dtype
            if m == 12:
                # Unitary normalization can round even a single impulse.
                np.testing.assert_allclose(y / 2.0**125, column, atol=4 * np.finfo(dtype).eps)
            else:
                np.testing.assert_array_equal(y, x)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("m", (1, 3, 5, 6, 8, 10, 16))
@pytest.mark.parametrize("complex_data", (False, True))
def test_oriented_circulant_and_derivatives(backend, m, complex_data):
    xp = namespace(backend)
    rng = np.random.default_rng(13)

    def vector():
        a = rng.normal(size=m)
        return xp.asarray(a + 1j * rng.normal(size=m) if complex_data else a)

    i = xp.arange(m)
    indices = (i[:, None] - i) % m
    inputs = vector(), vector()
    directions = vector(), vector()
    seed = vector()
    ad = xp.func if backend == "torch" else jax

    def evaluate(action):
        if backend == "numpy":
            return (action(*inputs),)
        value, tangent = ad.jvp(action, inputs, directions)
        _, pullback = ad.vjp(action, *inputs)
        return value, tangent, *pullback(seed)

    with stx.use_backend(backend), stx.api.default_rules.bind(by_name(backend)).use():
        for turn in (lambda a: a, lambda a: a.T, lambda a: a.conj().T, lambda a: a.conj()):

            def structured(c, x, turn=turn):
                return turn(stx.circulant(c)).matvec(x)

            def dense(c, x, turn=turn):
                return turn(c[indices]) @ x

            for actual, expected in zip(evaluate(structured), evaluate(dense), strict=True):
                if backend == "torch":
                    actual, expected = actual.resolve_conj(), expected.resolve_conj()
                np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("inverse", (False, True))
def test_exact_fft_only_changes_nontrivial_power_of_two_scales(inverse):
    assert fft_scale(0, inverse=inverse) == 1.0
    with stx.use_backend("numpy"), stx.api.default_rules.bind(by_name("numpy")).use():
        for m in (1, 3, 5, 6, 8, 10, 12, 16, 32):
            impulse = np.eye(1, m)[0]
            unitary = kernels.fft(impulse, inverse=inverse)
            exact = kernels.fft(impulse, inverse=inverse, exact=True)
            np.testing.assert_allclose(unitary, 1 / np.sqrt(m))
            if m in (8, 16, 32):
                p = {8: 4, 16: 4, 32: 8}[m]
                np.testing.assert_array_equal(exact, p / m if inverse else 1 / p)
            else:
                np.testing.assert_array_equal(exact, unitary)


def test_inverse_fft_large_cotangent():
    with stx.use_backend("jax"), stx.api.default_rules.bind(by_name("jax")).use():
        x = jnp.zeros(512, dtype=jnp.complex64)
        _, pullback = jax.vjp(lambda a: kernels.fft(a, inverse=True, exact=True), x)
        (gradient,) = pullback(x.at[0].set(2.0**125))
        np.testing.assert_array_equal(gradient, 2.0**121)
