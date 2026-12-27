"""Working precision of shifted tensor Schur equations."""

import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_ok_value, to_host_array

import structax as stx

LIMITS = stx.Limits(max_dense_entries=4)


def _check_tensor(array, product, dtypes, dtype, *, triangular=False):
    entries = [np.array([1.0, 2.0], dtype=t) for t in dtypes]
    factors = [array(np.diag(x)) for x in entries]
    axes = [stx.triangular(x, lower=False) if triangular else stx.dense(x) for x in factors]
    op = stx.kron(*axes) if product else stx.kron_sum(*axes)
    shift = 1.0 + 2.0**-26
    op = op + shift * stx.identity(8, dtype=dtype)
    grid = entries[0].astype(dtype)
    for other in entries[1:]:
        grid = (np.multiply if product else np.add).outer(grid, other).ravel()
    grid = grid + shift
    rhs = array(np.ones(8, dtype=np.float32))
    queries = (
        stx.slogdet(op),
        stx.logdet(stx.assume(op, stx.positive_definite)),
        stx.eigvals(op),
        stx.solve(op, rhs),
        stx.diagonal(stx.inv(op)),
    )
    sign, log, spectrum, solve, diagonal = stx.results(queries, limits=LIMITS)
    tol = 10 * np.finfo(dtype).eps
    total = np.log(grid).sum()
    assert_ok_value(sign, (1.0, total), rtol=tol, atol=0)
    assert_ok_value(log, total, rtol=tol, atol=0)
    assert_ok_value(spectrum, np.sort(grid)[::-1], rtol=tol, atol=0)
    for result in (solve, diagonal):
        assert_ok_value(result, 1 / grid, rtol=tol, atol=0)
    for value in (*sign.value, log.value, solve.value, diagonal.value):
        assert to_host_array(value).dtype == dtype
    assert to_host_array(spectrum.value).dtype == np.promote_types(dtype, np.complex64)
    assert [to_host_array(x).dtype for x in factors] == dtypes


@pytest.mark.parametrize("product", [False, True])
@pytest.mark.parametrize("mixed_axes", [False, True])
def test_tensor_precision(backend, product, mixed_axes):
    dtypes = [np.float32, np.float64 if mixed_axes else np.float32, np.float32]
    _check_tensor(backend.array, product, dtypes, np.float64)


@pytest.mark.parametrize("product", [False, True])
def test_real_schur_spectrum_x32(jax_x64_disabled, product):
    _check_tensor(jnp.asarray, product, [np.float32] * 3, np.float32, triangular=True)


def test_low_precision_pivots_stay_unresolved(backend):
    axis = stx.dense(backend.array(np.eye(2, dtype=np.float32)))
    op = stx.kron_sum(axis, axis, axis) - (3.0 - 2.0**-22) * stx.identity(8, dtype=np.float64)
    for query in (stx.slogdet(op), stx.logdet(stx.assume(op, stx.positive_definite))):
        result = stx.results(query, limits=LIMITS)
        assert result.status == stx.Status.UNRESOLVED
        assert np.isnan(np.asarray(result.value)).all()
