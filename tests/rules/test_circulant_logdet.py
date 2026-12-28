"""Real spectra of positive circulant expressions after FFT roundoff."""

import numpy as np
import pytest
from support.arrays import assert_ok_value

import structax as stx


def _logdet(backend, column, kind):
    c = stx.circulant(backend.array(column))
    if kind == "tensor":
        op = stx.kron_sum(c, c)
    elif kind == "sum":
        op = 2 * c + 3 * c
    elif kind == "scaled":
        op = 1 * c
    else:
        op = c @ c
    return stx.results(stx.logdet(stx.assume(op, stx.positive_definite)))


@pytest.mark.parametrize("kind,n", [("sum", 24), ("product", 24), ("tensor", 24), ("tensor", 32)])
def test_roundoff_in_circulant_spectrum(backend, kind, n):
    column = np.zeros(n)
    column[0], column[1], column[-1] = 2.5, -0.5, -0.5
    values = 2.5 - np.cos(2 * np.pi * np.arange(n) / n)
    if kind == "tensor":
        values = np.add.outer(values, values)
    elif kind == "sum":
        values = 5 * values
    else:
        values = values**2
    assert_ok_value(_logdet(backend, column, kind), np.log(values).sum(), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("kind", ["sum", "product", "tensor"])
def test_skew_circulant(backend, kind):
    column = np.zeros(24)
    column[0], column[1], column[-1] = 2.5, -0.5, -0.499
    result = _logdet(backend, column, kind)
    assert result.status == stx.Status.VIOLATED
    assert np.isnan(np.asarray(result.value))


def test_indefinite_circulant(backend):
    column = np.zeros(24)
    column[0], column[1], column[-1] = 0.75, -0.5, -0.5
    result = _logdet(backend, column, "sum")
    assert result.status == stx.Status.VIOLATED
    assert np.isnan(np.asarray(result.value))


def _periodic_gaussian(n):
    distance = np.minimum(np.arange(n), n - np.arange(n))
    return np.exp(-0.5 * (distance / 1.5) ** 2)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kind", ["scaled", "sum", "product", "tensor"])
def test_gaussian_spectrum_with_small_positive_modes(backend, dtype, kind):
    column = _periodic_gaussian(24).astype(dtype)
    column[0] += 0.01
    indices = np.arange(len(column))
    matrix = column[(indices[:, None] - indices) % len(column)]
    values = np.linalg.eigvalsh(matrix.astype(np.float64))
    if kind == "tensor":
        values = np.add.outer(values, values)
    elif kind == "sum":
        values *= 5
    elif kind == "product":
        values **= 2
    # For 5C the positive and negative logs nearly cancel. Measure roundoff
    # against the summands before cancellation.
    logs = np.log(values)
    tolerance = 32 * np.finfo(dtype).eps * np.abs(logs).sum()
    assert_ok_value(_logdet(backend, column, kind), logs.sum(), rtol=0, atol=tolerance)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [48, 100])
def test_shifted_periodic_stencil(backend, dtype, n):
    column = np.zeros(n, dtype=dtype)
    column[0], column[1], column[-1] = 2.01, -1, -1
    values = float(column[0]) - 2 * np.cos(2 * np.pi * np.arange(n) / n)
    assert_ok_value(
        _logdet(backend, column, "scaled"),
        np.log(values).sum(),
        rtol=100 * np.finfo(dtype).eps,
        atol=0,
    )


@pytest.mark.parametrize("kind", ["scaled", "sum", "product", "tensor"])
def test_small_relative_skew(backend, kind):
    column = np.zeros(24)
    column[0], column[1], column[-1] = 2.5, -0.5, -0.5 * (1 + 1e-13)
    result = _logdet(backend, column, kind)
    assert result.status == stx.Status.VIOLATED
    assert np.isnan(np.asarray(result.value))


def test_indefinite_periodic_gaussian(backend):
    result = _logdet(backend, _periodic_gaussian(8), "scaled")
    assert result.status == stx.Status.VIOLATED
    assert np.isnan(np.asarray(result.value))


@pytest.mark.parametrize("pivot", [1e-15 + 1e-15j, 1 + 1e-16j])
def test_nonreal_stored_pivot(backend, pivot):
    diagonal = stx.diag(backend.array([1.0, pivot]))
    result = stx.results(stx.logdet(stx.assume(diagonal, stx.positive_definite)))
    assert result.status == stx.Status.VIOLATED
    assert np.isnan(np.asarray(result.value))


@pytest.mark.parametrize("diagonal_first", [False, True])
@pytest.mark.parametrize("pivot", [1e-15, 1e-15 + 1e-15j])
def test_fourier_roundoff_per_diagonal_entry(backend, diagonal_first, pivot):
    column = _periodic_gaussian(24)
    column[0] += 0.01
    c = stx.circulant(backend.array(column))
    d = stx.diag(backend.array([1.0, pivot]))
    product = stx.kron(d, c) if diagonal_first else stx.kron(c, d)
    result = stx.results(stx.logdet(stx.assume(1 * product, stx.positive_definite)))
    if pivot.imag:
        assert result.status == stx.Status.VIOLATED
        assert np.isnan(np.asarray(result.value))
    else:
        indices = np.arange(len(column))
        matrix = column[(indices[:, None] - indices) % len(column)]
        expected = 2 * np.linalg.slogdet(matrix)[1] + len(column) * np.log(pivot)
        assert_ok_value(result, expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("diagonal_first", [False, True])
def test_scaled_kron_circulant_diagonal_logdet_ad_jax(diagonal_first):
    """d logdet(w * kron(C, D)) / d(w, D) stays finite and exact at small diagonal pivots."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    with jax.enable_x64():
        column = _periodic_gaussian(24)
        column[0] += 0.01
        c_arr = jnp.asarray(column, dtype=jnp.float64)
        d_arr = jnp.array([1.0, 1e-15], dtype=jnp.float64)
        n = len(column)

        def f_lit(d_val):
            c = stx.circulant(c_arr)
            d = stx.diag(d_val)
            prod_op = stx.kron(d, c) if diagonal_first else stx.kron(c, d)
            res = stx.results(stx.logdet(stx.assume(1 * prod_op, stx.positive_definite)))
            return res.value, res.status

        val, status = f_lit(d_arr)
        assert int(status) == int(stx.Status.OK)
        grad_d = jax.grad(lambda dv: f_lit(dv)[0])(d_arr)
        _, tang = jax.jvp(lambda dv: f_lit(dv)[0], (d_arr,), (jnp.array([1.0, 1e-15]),))
        np.testing.assert_allclose(np.asarray(grad_d), [n / 1.0, n / 1e-15], rtol=1e-12)
        np.testing.assert_allclose(float(tang), 2.0 * n, rtol=1e-12)

        def f_weighted(w_val, d_val):
            c = stx.circulant(c_arr)
            d = stx.diag(d_val)
            prod_op = stx.kron(d, c) if diagonal_first else stx.kron(c, d)
            return stx.results(stx.logdet(stx.assume(w_val * prod_op, stx.positive_definite))).value

        gw, gd = jax.grad(f_weighted, argnums=(0, 1))(jnp.float64(2.0), d_arr)
        np.testing.assert_allclose(float(gw), (2 * n) / 2.0, rtol=1e-12)
        np.testing.assert_allclose(np.asarray(gd), [n / 1.0, n / 1e-15], rtol=1e-12)


@pytest.mark.torch
@pytest.mark.parametrize("diagonal_first", [False, True])
def test_scaled_kron_circulant_diagonal_logdet_ad_torch(diagonal_first):
    """PyTorch reverse-mode AD of logdet(1 * kron(C, D)) matches exact n / d at 1e-15 pivot."""
    torch = pytest.importorskip("torch")
    column = _periodic_gaussian(24)
    column[0] += 0.01
    n = len(column)
    with stx.use_backend("torch"):
        c_t = torch.tensor(column, dtype=torch.float64)
        d_t = torch.tensor([1.0, 1e-15], dtype=torch.float64, requires_grad=True)
        c = stx.circulant(c_t)
        d = stx.diag(d_t)
        prod_op = stx.kron(d, c) if diagonal_first else stx.kron(c, d)
        res = stx.results(stx.logdet(stx.assume(1 * prod_op, stx.positive_definite)))
        assert int(res.status) == int(stx.Status.OK)
        res.value.backward()
        np.testing.assert_allclose(d_t.grad.numpy(), [n / 1.0, n / 1e-15], rtol=1e-12)
