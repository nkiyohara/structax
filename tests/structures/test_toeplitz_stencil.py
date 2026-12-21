"""The short stencil of a Toeplitz matrix agrees with its FFT embedding and its entries."""

import numpy as np
import pytest
from support.arrays import to_host_array
from support.cases import representative_cases

import structax as stx
from structax.operators import leaves

ORIENTATIONS = {
    "plain": (lambda a: a, lambda m: m),
    "transpose": (lambda a: a.T, lambda m: m.T),
    "adjoint": (lambda a: a.H, lambda m: m.conj().T),
    "conjugate": (lambda a: a.H.T, lambda m: m.conj()),
}


def dense_toeplitz(column, row, n):
    upper = np.conj(column) if row is None else row
    result = np.zeros((n, n), dtype=np.result_type(column, upper))
    for lag, value in enumerate(column):
        result += np.diag(np.full(n - lag, value), -lag)
    for lag, value in enumerate(upper[1:], start=1):
        result += np.diag(np.full(n - lag, value), lag)
    return result


def lags(rng, size, dtype):
    value = rng.normal(size=size)
    return value + 1j * rng.normal(size=size) if dtype is complex else value


def check_stencil(backend, n, lengths, dtype, orientation):
    rng = np.random.default_rng(3)
    below, above = lengths
    column = lags(rng, min(below, n), dtype)
    row = None
    if above is not None:
        row = lags(rng, min(above, n), dtype)
        row[0] = column[0]
    convert = backend.array
    operator = stx.toeplitz(convert(column), row=None if row is None else convert(row), n=n)
    turn, turn_dense = ORIENTATIONS[orientation]
    reference = turn_dense(dense_toeplitz(column, row, n))
    for shape in ((n,), (n, 3)):
        x = lags(rng, shape, dtype)
        plan = stx.plan(query := stx.apply(turn(operator), convert(x)))
        assert not any(ins.op == "fft" for ins in plan._program.body)
        actual = to_host_array(plan(query))
        np.testing.assert_allclose(actual, reference @ x, rtol=1e-13, atol=1e-13)


AXES = (
    ("n", (1, 2, 5, 9, 20)),
    ("lengths", ((1, None), (3, None), (8, None), (2, 8), (3, 1), (1, 3))),
    ("dtype", (float, complex)),
    ("orientation", tuple(ORIENTATIONS)),
)


@pytest.mark.slow
@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize("dtype", (float, complex))
@pytest.mark.parametrize("lengths", AXES[1][1])
@pytest.mark.parametrize("n", AXES[0][1])
def test_stencil_matches_entries(float64_backend, n, lengths, dtype, orientation):
    check_stencil(float64_backend, n, lengths, dtype, orientation)


@pytest.mark.parametrize(*representative_cases(*AXES, count=None))
def test_stencil_matches_entries_smoke(float64_backend, n, lengths, dtype, orientation):
    check_stencil(float64_backend, n, lengths, dtype, orientation)


def test_dispatch_reads_lengths_alone():
    """Trailing zeros are stored entries. Their values must not select the stencil."""
    n, width = 32, leaves._STENCIL_ENTRIES
    short = np.r_[4.0, np.ones(width - 1)]
    with stx.use_backend("numpy"):
        for stored, expected in ((width, 0), (width + 1, 3)):
            column = np.pad(short, (0, stored - width))
            plan = stx.plan(query := stx.apply(stx.toeplitz(column, n=n), np.arange(n) * 1.0))
            assert sum(ins.op == "fft" for ins in plan._program.body) == expected
            np.testing.assert_allclose(
                plan(query), dense_toeplitz(short, None, n) @ np.arange(n), atol=1e-11
            )


def test_integer_action_is_exact():
    """No transform rounds an integer stencil through a floating dtype."""
    large = 2**60 + 1
    with stx.use_backend("numpy"):
        operator = stx.toeplitz(np.array([1, -1]), n=4)
        value = stx.compute(stx.apply(operator, np.array([large, 0, 2, 1])))
    assert value.dtype == np.int64
    np.testing.assert_array_equal(value, [large, -large - 2, 1, -1])


@pytest.mark.parametrize("dtype", (float, complex))
def test_stencil_derivatives(dtype):
    import jax
    import jax.numpy as jnp

    rng = np.random.default_rng(5)
    n = 6
    column, x, weight = (jnp.asarray(lags(rng, size, dtype)) for size in (3, n, n))

    def structured(c, v):
        value = stx.compute(stx.apply(stx.toeplitz(c, n=n), v))
        return jnp.real(jnp.vdot(weight, value))

    def reference(c, v):
        full = jnp.concatenate((c, jnp.zeros(n - 3, dtype=c.dtype)))
        lag = np.arange(n)[:, None] - np.arange(n)
        matrix = jnp.where(lag >= 0, full[abs(lag)], jnp.conj(full[abs(lag)]))
        return jnp.real(jnp.vdot(weight, matrix @ v))

    actual = jax.jit(jax.grad(structured, argnums=(0, 1)))(column, x)
    expected = jax.grad(reference, argnums=(0, 1))(column, x)
    for left, right in zip(actual, expected, strict=True):
        np.testing.assert_allclose(left, right, rtol=1e-12, atol=1e-12)
