"""Determinant powers preserve unit magnitude and resolve the phase angle."""

import numpy as np
import pytest

import structax as stx


def _result(weight, n, kron=False):
    eye = stx.identity(n, dtype=weight.dtype)
    op = stx.kron(stx.diag(weight.reshape(1)), eye) if kron else weight * eye
    return stx.results(stx.slogdet(op))


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("kron", [False, True])
def test_phase_power(backend, dtype, kron):
    def evaluate(z, n):
        return _result(backend.array(np.asarray(z, dtype=dtype)), n, kron)

    eps = np.finfo(dtype).eps
    for n in (2**20, 2**23, 2**30, 2**32):
        result = evaluate(1 + 1j, n)
        assert result.ok
        np.testing.assert_allclose(result.value[0], 1, atol=8 * eps, rtol=0)

    z = dtype(np.exp(0.3j))
    result = evaluate(z, 2**32)
    assert result.status == stx.Status.UNRESOLVED
    assert np.isnan(result.value).all()

    # Exact Gaussian integer arithmetic up to the final divisions.
    n = 257
    x, y = 1, 0
    for _ in range(n):
        x, y = 3 * x - 4 * y, 4 * x + 3 * y
    reference = complex(x / 5**n, y / 5**n)
    result = evaluate(3 + 4j, n)
    assert result.ok
    phase = result.value[0]
    assert abs(abs(phase) - 1) <= 8 * eps
    np.testing.assert_allclose(phase, reference, atol=2 * n * eps, rtol=0)


def test_real_sign(backend):
    for z, n, expected in [(-1.0, 2**32, 1), (-1.0, 2**32 + 1, -1)]:
        result = _result(backend.array(np.asarray(z)), n)
        assert result.ok
        assert result.value[0] == expected


def _loss(t):
    phase, _ = stx.compute(
        stx.slogdet((1 + 1j * t) * stx.identity(1024, dtype="complex64")),
        errors="nan",
        limits=stx.Limits(max_dense_entries=0, max_column_loops=0),
    )
    return phase.real + phase.imag


def _native_loss(t):
    # The public slogdet pullback has no mixed variation. Differentiate
    # the phase arithmetic itself twice using the backend's native AD.
    from structax.backends import backend_of
    from structax.generic.closure_det import _phase_power, _unit_phase
    from structax.ir import Builder, Value, run

    z = Value((), np.dtype("complex64"))
    with Builder((z,)) as builder:
        program = builder.finish(_phase_power(_unit_phase(z), 1024, source=z))
    (result,) = run(program, (1 + 1j * t,), backend_of(t))
    return result.value.real + result.value.imag


def test_jax_phase_derivatives():
    import jax
    import jax.numpy as jnp

    with stx.use_backend("jax"):
        x = jnp.asarray(1.0, dtype=jnp.float32)
        n = 1024
        np.testing.assert_allclose(jax.jvp(_loss, (x,), (x,))[1], n / 2)
        np.testing.assert_allclose(jax.vjp(_loss, x)[1](x)[0], n / 2)
        np.testing.assert_allclose(jax.hessian(_native_loss)(x), -n * n / 4 - n / 2, rtol=2e-6)
        for fun, expected in [
            (_loss, 1.0),
            (jax.grad(_loss), n / 2),
        ]:
            actual = jax.jit(jax.vmap(fun))(jnp.array([1.0, 0.3], dtype=jnp.float32))
            np.testing.assert_allclose(actual, [expected, np.nan])


@pytest.mark.torch
def test_torch_phase_derivatives():
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        n = 1024
        for value, first in [(1.0, n / 2), (0.3, np.nan)]:
            x = torch.tensor(value, requires_grad=True, dtype=torch.float32)
            (grad,) = torch.autograd.grad(_loss(x), x)
            np.testing.assert_allclose(grad.item(), first)
        x = torch.tensor(1.0, requires_grad=True)
        (grad,) = torch.autograd.grad(_native_loss(x), x, create_graph=True)
        (hvp,) = torch.autograd.grad(grad, x)
        np.testing.assert_allclose(hvp.item(), -n * n / 4 - n / 2, rtol=2e-6)


def test_singular_phase_before_log_magnitude_mask(backend):
    from structax.backends import backend_of
    from structax.generic.closure_det import _phase_power
    from structax.ir import Builder, Value, run

    # A singular log magnitude is -inf, so the public finite-output check
    # masks the pair. Inspect the phase separately before that check.
    z = Value((), np.dtype("complex128"))
    with Builder((z,)) as builder:
        program = builder.finish(_phase_power(z, 2**32))
    zero = backend.array(np.asarray(0j))
    (result,) = run(program, (zero,), backend_of(zero))
    assert result.status == stx.Status.OK
    assert result.value == 0
    assert _result(zero, 2**32).status == stx.Status.UNRESOLVED


def test_negative_integer_power(backend):
    matrix = stx.triangular(backend.array(np.array([[1 + 1j, 2], [0, 1]])), lower=False)
    op = stx.linalg.fractional_matrix_power(matrix, -(2**32 + 1))
    result = stx.results(stx.slogdet(op))
    assert result.ok
    np.testing.assert_allclose(result.value[0], (1 - 1j) / np.sqrt(2), atol=1e-14, rtol=0)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_only_exact_diagonal_weights_have_period_eight(backend, dtype):
    eye = stx.identity(2**32, dtype=dtype)
    exact = stx.results(stx.slogdet((1 + 1j) * eye))
    assert exact.ok
    np.testing.assert_allclose(exact.value[0], 1, atol=8 * np.finfo(dtype).eps, rtol=0)

    # A one-ulp change breaks periodicity even though the two entries
    # would pass an approximate equality test before exponentiation.
    adjacent = dtype(complex(1, 1 + np.finfo(dtype).eps))
    result = stx.results(stx.slogdet(backend.array(adjacent) * eye))
    assert result.status == stx.Status.UNRESOLVED
    assert np.isnan(result.value).all()
