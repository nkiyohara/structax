"""Square-root factors preserve the operator field through composition."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx

DTYPES = ("complex64", "complex128", "float32", "float64")


def _check_root(operator, matrix, *, method=None):
    query = stx.linalg.sqrt_factor(operator, method=method)
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=matrix.size))
    answer = plan.results(query)
    assert answer.ok, plan.explain()
    root = to_host_array(answer.value)
    assert root.dtype == matrix.dtype
    tol = 16 * np.finfo(matrix.dtype).eps
    np.testing.assert_allclose(root @ root.conj().T, matrix, rtol=tol, atol=tol)
    return plan


def _check_compositions(array, dtype):
    values = np.array([8, 2], dtype=dtype)
    scale = np.asarray(2, dtype=dtype)
    scaled = stx.assume(stx.diag(array(values)) * array(scale), stx.positive_definite)
    matrix = np.diag(values * scale)
    off = 1j if matrix.dtype.kind == "c" else 1
    block = np.array([[3, off], [off.conjugate(), 2]], dtype=dtype)
    product = stx.kron(scaled, stx.dense(array(block), stx.positive_definite))
    for op, expected in ((scaled, matrix), (product, np.kron(matrix, block))):
        _check_root(op, expected)
        _check_root(stx.inv(op), np.linalg.inv(expected))

    _check_root(stx.diag(array(values), stx.positive_definite), np.diag(values))
    singular = np.array([4, 0], dtype=dtype)
    _check_root(stx.diag(array(singular), stx.positive_semidefinite), np.diag(singular))


@pytest.mark.parametrize("dtype", DTYPES)
def test_scaled_diagonal_roots(dtype):
    with stx.use_backend("jax"):
        _check_compositions(jnp.asarray, dtype)


@pytest.mark.torch
@pytest.mark.parametrize("dtype", DTYPES)
def test_scaled_diagonal_roots_torch(dtype):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        _check_compositions(torch.as_tensor, dtype)


def test_unpromised_scaled_inverse_reports_planning_requirements():
    with stx.use_backend("jax"):
        values = jnp.array([8, 2], dtype=jnp.complex128)
        scaled = stx.diag(values) * jnp.asarray(2, dtype=values.dtype)
        with pytest.raises(stx.PlanningError, match="positive_definite"):
            stx.compute(stx.linalg.sqrt_factor(stx.inv(scaled)))
        promised = stx.assume(scaled, stx.positive_definite)
        with pytest.raises(stx.PlanningError, match="max_dense_entries"):
            query = stx.linalg.sqrt_factor(stx.inv(promised))
            stx.compute(query, limits=stx.Limits(max_dense_entries=3))


def _check_qr_and_sparse(array, dtype):
    u = np.array([[1], [1j if dtype.startswith("complex") else 2]], dtype=dtype)
    d = np.array([3, 2], dtype=dtype)
    matrix = np.diag(d) + u @ u.conj().T
    update = stx.diag(array(d), stx.positive_definite) + stx.low_rank(array(u))
    _check_root(update, matrix)
    _check_root(update, matrix, method=stx.methods.QRCholesky())
    sparse = stx.sparsity.static_sparse(
        array(matrix.ravel()), (0, 0, 1, 1), (0, 1, 0, 1), (2, 2), stx.hermitian
    )
    plan = _check_root(sparse, matrix)
    assert "sparse_ldlt_sqrt_factor" in plan.explain()


@pytest.mark.parametrize("backend", ["numpy", "jax"], indirect=True)
@pytest.mark.parametrize("dtype", DTYPES)
def test_qr_and_sparse_roots(backend, dtype):
    _check_qr_and_sparse(backend.array, dtype)


@pytest.mark.torch
@pytest.mark.parametrize("dtype", DTYPES)
def test_qr_and_sparse_roots_torch(dtype):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        _check_qr_and_sparse(torch.as_tensor, dtype)


def _inverse_root(values):
    query = stx.linalg.sqrt_factor(stx.inv(stx.diag(values, stx.positive_definite)))
    return stx.results(query, limits=stx.Limits(max_dense_entries=4))


@pytest.mark.parametrize("bad", [-1, 0, 2 + 1j, np.nan])
def test_invalid_complex_diagonal(bad):
    with stx.use_backend("jax"):
        result = _inverse_root(jnp.array([bad, 2], dtype=jnp.complex64))
        assert result.status == stx.Status.VIOLATED
        assert np.isnan(result.value).all()


def test_failed_root_gradient_and_recovery():
    with stx.use_backend("jax"):
        values = jnp.array([-1, 2], dtype=jnp.complex128)
        fallback = _inverse_root(jnp.ones_like(values))
        active = jax.grad(lambda x: _inverse_root(x).value.real.sum())(values)
        recovered = jax.grad(lambda x: stx.recover(_inverse_root(x), fallback).value.real.sum())(
            values
        )
        assert np.isnan(active).all()
        np.testing.assert_array_equal(recovered, np.zeros_like(values))


@pytest.mark.torch
def test_failed_root_gradient_and_recovery_torch():
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        values = torch.tensor([-1, 2], dtype=torch.complex128, requires_grad=True)
        fallback = _inverse_root(torch.ones_like(values))
        active = _inverse_root(values).value.real.sum()
        recovered = stx.recover(_inverse_root(values), fallback).value.real.sum()
        assert torch.isnan(torch.autograd.grad(active, values)[0]).all()
        assert torch.equal(torch.autograd.grad(recovered, values)[0], torch.zeros_like(values))
