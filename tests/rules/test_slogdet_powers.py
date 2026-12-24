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


def _assert_unresolved(op):
    result = stx.results(stx.slogdet(op))
    assert result.status == stx.Status.UNRESOLVED
    assert np.isnan(result.value).all()


@pytest.mark.parametrize("power", [False, True])
@pytest.mark.parametrize(
    "dtype, z, n",
    [
        (np.complex64, complex(1, 1 - 2**-24), 2**30),
        (np.complex64, complex(1.7165634632110596, 1.71656334400177), 2**32),
        (np.complex128, complex(1.8111297555112555, 1.8111297555112553), 2**50),
    ],
)
def test_normalization_can_hide_a_phase_error(backend, dtype, z, n, power):
    entries = backend.array(np.array([z], dtype=dtype))
    if power:
        matrix = stx.triangular(entries.reshape(1, 1))
        _assert_unresolved(stx.linalg.fractional_matrix_power(matrix, n))
    else:
        _assert_unresolved(stx.kron(stx.diag(entries), stx.identity(n, dtype=dtype)))


@pytest.mark.parametrize("power", [False, True])
def test_dense_phase_can_round_to_an_axis(backend, power):
    entries = np.array([[1 + 0.5j, 0.2], [0, 1 - (0.5 + 2**-25) * 1j]], dtype=np.complex64)
    matrix = stx.dense(backend.array(entries))
    n = 2**30
    if power:
        _assert_unresolved(stx.linalg.fractional_matrix_power(matrix, n))
    else:
        _assert_unresolved(stx.kron(matrix, stx.identity(n, dtype=np.complex64)))


@pytest.mark.parametrize(
    "order, repeat, depth, dtype",
    [
        (20, 700, 1, np.complex64),
        (2, 700, 2, np.complex64),
        (150, 700, 0, np.complex64),
        (20, 2**23, 1, np.complex128),
    ],
)
def test_cumulative_angle_error(backend, order, repeat, depth, dtype):
    rng = np.random.default_rng(208)
    shape = (order, order)
    entries = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    matrix = stx.dense(backend.array(entries.astype(dtype)))
    op = stx.kron(matrix, stx.identity(repeat, dtype=dtype))
    for _ in range(depth):
        op = stx.linalg.fractional_matrix_power(op, repeat)
    _assert_unresolved(op)


def test_exact_diagonal_product(backend):
    values = backend.array(np.array([1 + 1j, 1 - 1j], dtype=np.complex64))
    matrix = stx.kron(stx.diag(values), stx.identity(2**32, dtype=np.complex64))
    result = stx.results(stx.slogdet(matrix))
    assert result.ok
    assert result.value[0] == 1


@pytest.mark.parametrize("form", ["weighted", "blocks", "power"])
def test_nested_repetitions_exceed_budget_together(backend, form):
    weight = backend.array(np.complex64(0.6 + 0.8j))
    eye = stx.identity(32, dtype=np.complex64)
    scalar = stx.triangular(weight.reshape(1, 1))
    power = stx.linalg.fractional_matrix_power
    if form == "weighted":
        inner = weight * eye
    elif form == "blocks":
        inner = stx.block_diag(power(scalar, 16), power(scalar, 16))
    else:
        inner = power(scalar, 32)
    assert stx.results(stx.slogdet(inner)).ok
    _assert_unresolved(power(inner, 32))


def test_widening_does_not_restore_phase_precision(backend):
    diagonal = stx.diag(backend.array(np.array([3 + 4j], dtype=np.complex64)))
    _assert_unresolved(stx.kron(diagonal, stx.identity(2**20, dtype=np.complex128)))


@pytest.mark.parametrize("form", ["update", "nested", "kron"])
def test_update_keeps_inner_power_error(backend, form):
    def matrix(value):
        return backend.array(np.array([[value]], dtype=np.complex64))

    power = stx.linalg.fractional_matrix_power
    z = np.complex64(np.exp(0.3j))
    update = stx.low_rank(matrix(0.5), matrix(1))
    inner = power(stx.triangular(matrix(z)), 700) + update
    if form != "update":
        # Keep the next power near unit magnitude to isolate angular error.
        radius = abs(complex(z) ** 700 + 0.5)
        inner = power(inner / radius, 600) + update
    if form == "kron":
        outer = stx.kron(inner, stx.identity(700, dtype=np.complex64))
    else:
        outer = power(inner, 700)
    _assert_unresolved(outer)


def test_empty_dense_power_has_no_angle_error(backend):
    empty = stx.dense(backend.array(np.empty((0, 0), dtype=np.complex64)))
    result = stx.results(stx.slogdet(stx.linalg.fractional_matrix_power(empty, 2**32)))
    assert result.ok
    assert result.value[0] == 1
    assert result.value[1] == 0


@pytest.mark.parametrize("form", ["kron", "power", "negative", "blocks", "product", "direct_sum"])
def test_rectangular_factors_in_square_determinant(backend, form):
    def dense(values):
        return stx.dense(backend.array(values))

    rng = np.random.default_rng(208)
    a = rng.normal(size=(2, 3)) + 1j * rng.normal(size=(2, 3))
    b = rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))
    if form == "product":
        a, b = np.tile(a.reshape(6, 1), (1, 2)), np.tile(b.reshape(1, 6), (2, 1))
        part = dense(a) @ dense(b)
        entries = a @ b
    elif form == "direct_sum":
        part = stx.block_diag(dense(a), dense(b))
        entries = np.block([[a, np.zeros((2, 2))], [np.zeros((3, 3)), b]])
    else:
        part = stx.kron(dense(a), dense(b))
        entries = np.kron(a, b)
    c = (12 + 1j) * np.eye(len(entries))
    matrix = part + dense(c)
    entries = entries + c
    if form == "blocks":
        matrix = stx.block_diag(matrix, dense(c))
        zeros = np.zeros_like(c)
        entries = np.block([[entries, zeros], [zeros, c]])
    if form in ("power", "negative"):
        exponent = 3 if form == "power" else -2
        op = stx.linalg.fractional_matrix_power(matrix, exponent)
        expected = np.linalg.matrix_power(entries, exponent)
    else:
        op = stx.kron(matrix, stx.identity(3, dtype=np.complex128))
        expected = np.kron(entries, np.eye(3))
    result = stx.results(stx.slogdet(op))
    assert result.ok
    np.testing.assert_allclose(result.value, np.linalg.slogdet(expected), rtol=1e-12, atol=1e-12)


def test_singular_rectangular_kronecker_block(backend):
    a = stx.dense(backend.array(np.eye(2, 3, dtype=np.complex128)))
    b = stx.dense(backend.array(np.eye(3, 2, dtype=np.complex128)))
    matrix = stx.block_diag(
        stx.kron(a, b), stx.dense(backend.array(np.eye(6, dtype=np.complex128)))
    )
    _assert_unresolved(stx.kron(matrix, stx.identity(3, dtype=np.complex128)))


@pytest.mark.parametrize("weighted", [False, True])
def test_power_inside_rectangular_block(backend, weighted):
    def dense(values):
        return stx.dense(backend.array(np.asarray(values, dtype=np.complex64)))

    z = stx.triangular(backend.array(np.array([[np.exp(0.3j)]], dtype=np.complex64)))
    u = stx.linalg.fractional_matrix_power(z, 700) @ dense([[0.25, 0.5]])
    if weighted:
        u = 0.5 * u
    matrix = stx.block([[dense([[1]]), u], [dense([[1], [0]]), dense(np.eye(2))]])
    _assert_unresolved(stx.linalg.fractional_matrix_power(matrix, 100))
