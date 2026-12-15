"""Cancellation in signed determinants of larger block grids."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("size", [1, 2])
@pytest.mark.parametrize("rounded", [False, True])
def test_three_block_singular_schur(backend, dtype, size, rounded):
    xp = jnp if backend == "jax" else np
    pd = stx.positive_definite
    with jax.enable_x64(dtype == np.float64), stx.use_backend(backend):
        pivot = np.nextafter(dtype(0.5), dtype(1)) if rounded else dtype(0.5)
        a = stx.dense(xp.diag(xp.asarray([2, 3][:size], dtype=dtype)), pd)
        middle = stx.dense(xp.asarray([[size + 2]], dtype=dtype), pd)
        c = stx.dense(xp.diag(xp.asarray([pivot, 1][:size], dtype=dtype)), pd)
        b = stx.dense(xp.asarray([[1, 0], [0, 0]], dtype=dtype)[:size, :size])
        op = stx.block([[a, None, b], [None, middle, None], [b.H, None, c]])
        query = stx.logdet(stx.assume(op, pd))
        limits = (1, 4, None) if size == 1 else (4, None)
        for limit in limits:
            result = stx.results(query, limits=stx.Limits(max_dense_entries=limit))
            assert result.status in (stx.Status.VIOLATED, stx.Status.UNRESOLVED)
            assert np.isnan(result.value)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("complex_data", [False, True])
def test_three_block_scaled_logdet(backend, dtype, complex_data):
    xp = jnp if backend == "jax" else np
    scale = np.array([1e-6, 1.0, 1e6])
    matrix = np.diag([2.0, 3.0, 4.0]).astype(complex if complex_data else float)
    matrix[0, 2] = 0.5 + 0.25j if complex_data else 0.5
    matrix[2, 0] = matrix[0, 2].conj()
    matrix = scale[:, None] * matrix * scale
    precision = np.result_type(dtype, np.complex64) if complex_data else dtype
    with jax.enable_x64(dtype == np.float64), stx.use_backend(backend):
        a, middle, c = (
            stx.dense(xp.asarray([[x]], dtype=precision), stx.positive_definite)
            for x in matrix.diagonal()
        )
        b = stx.dense(xp.asarray([[matrix[0, 2]]], dtype=precision))
        op = stx.block([[a, None, b], [None, middle, None], [b.H, None, c]])
        query = stx.logdet(stx.assume(op, stx.positive_definite))
        result = stx.results(query, limits=stx.Limits(max_dense_entries=1))
        np.testing.assert_allclose(
            result.unwrap(), np.linalg.slogdet(matrix)[1], rtol=32 * np.finfo(dtype).eps
        )
