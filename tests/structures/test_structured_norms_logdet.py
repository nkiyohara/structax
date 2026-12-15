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


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("case", ["well_conditioned", "singular", "near_singular"])
def test_large_three_block_logdet(backend, dtype, case):
    xp = jnp if backend == "jax" else np
    pd = stx.positive_definite
    with jax.enable_x64(dtype == np.float64), stx.use_backend(backend):
        a = stx.diag(xp.ones(1024, dtype=dtype), pd)
        middle = stx.dense(xp.ones((1, 1), dtype=dtype), pd)
        c = stx.dense(xp.ones((1, 1), dtype=dtype), pd)
        coupling = dtype(0.25 if case == "well_conditioned" else 1)
        if case == "near_singular":
            coupling = np.nextafter(coupling, dtype(0))
        b = stx.dense(coupling * xp.eye(1024, 1, dtype=dtype))
        op = stx.block([[a, None, b], [None, middle, None], [b.H, None, c]])
        query = stx.logdet(stx.assume(op, pd))
        result = stx.results(query, limits=stx.Limits(max_dense_entries=4))
        if case != "well_conditioned":
            assert result.status in (stx.Status.VIOLATED, stx.Status.UNRESOLVED)
            assert np.isnan(result.value)
        else:
            np.testing.assert_allclose(
                result.unwrap(), np.log(15 / 16), rtol=0, atol=8 * np.finfo(dtype).eps
            )


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_balanced_large_blocks(backend):
    xp = jnp if backend == "jax" else np
    pd = stx.positive_definite
    with jax.enable_x64(False), stx.use_backend(backend):
        n = 1024
        a, middle, c = (stx.diag(xp.ones(n, dtype=np.float32), pd) for _ in range(3))
        b = stx.diag(xp.full(n, 0.25, dtype=np.float32))
        op = stx.block([[a, None, b], [None, middle, None], [b.H, None, c]])
        query = stx.logdet(stx.assume(op, pd))
        result = stx.results(query, limits=stx.Limits(max_dense_entries=4))
        np.testing.assert_allclose(result.unwrap(), n * np.log(15 / 16), rtol=2e-6)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("coupling", [0.75, 0.9, 1.0])
def test_balanced_strong_coupling(backend, dtype, coupling):
    xp = jnp if backend == "jax" else np
    pd = stx.positive_definite
    with jax.enable_x64(dtype == np.float64), stx.use_backend(backend):
        n = 1024
        a, middle, c = (stx.diag(xp.ones(n, dtype=dtype), pd) for _ in range(3))
        b = stx.diag(xp.full(n, coupling, dtype=dtype))
        op = stx.block([[a, None, b], [None, middle, None], [b.H, None, c]])
        query = stx.logdet(stx.assume(op, pd))
        result = stx.results(query, limits=stx.Limits(max_dense_entries=4))
        if coupling == 1:
            assert result.status in (stx.Status.VIOLATED, stx.Status.UNRESOLVED)
            assert np.isnan(result.value)
        else:
            # Reordering gives n independent copies of this coupled pair and a unit.
            pair = np.array([[1, coupling], [coupling, 1]], dtype=dtype)
            expected = n * np.linalg.slogdet(pair)[1]
            np.testing.assert_allclose(result.unwrap(), expected, rtol=16 * np.finfo(dtype).eps)


@pytest.mark.parametrize("corner", [0.5, np.nextafter(0.5, 1), 2.0])
def test_promised_block_congruence(corner):
    with stx.use_backend("numpy"):
        pd = stx.positive_definite
        a = stx.dense(np.diag([2.0, 3.0, 4.0]), pd)
        b = stx.dense(np.array([[1.0], [0.0], [0.0]]))
        c = stx.dense(np.array([[corner]]), pd)
        query = stx.logdet(stx.assume(stx.block([[a, b], [b.T, c]]), pd))
        plan = stx.plan(query, limits=stx.Limits(max_dense_entries=1))
        assert {"logdet_congruent", "eliminate_block", "cholesky"} <= {
            rule.name for rule in plan.rules_used
        }
        result = plan.results(query)
        if corner == 2.0:
            np.testing.assert_allclose(result.unwrap(), np.log(36))
        else:
            assert result.status in (stx.Status.VIOLATED, stx.Status.UNRESOLVED)
            assert np.isnan(result.value)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("direction", [0, -1, 1])
def test_independent_schur_pivots(backend, first, direction):
    xp, dtype = (np, np.float64) if backend == "numpy" else (jnp, np.float32)
    pd = stx.positive_definite
    with jax.enable_x64(False), stx.use_backend(backend):
        corner = dtype(0.5)
        if direction:
            corner = np.nextafter(corner, dtype(direction))
        x, y = (corner, 2) if first else (2, corner)
        a, middle, c = (stx.dense(xp.asarray([[v]], dtype=dtype), pd) for v in (x, 3, y))
        b = stx.dense(xp.ones((1, 1), dtype=dtype))
        lower = stx.dense(xp.ones((1, 1), dtype=dtype))
        op = stx.block([[a, None, b], [None, middle, None], [lower, None, c]])
        query = stx.logdet(stx.assume(op, pd))
        result = stx.results(query, limits=stx.Limits(max_dense_entries=4))
        assert result.status in (stx.Status.VIOLATED, stx.Status.UNRESOLVED)
        assert np.isnan(result.value)


def _grid_result(matrix, limit, *, shared):
    pd = stx.positive_definite
    rows = []
    for i, strip in enumerate(np.split(matrix, 3)):
        row = []
        for j, part in enumerate(np.split(strip, 3, axis=1)):
            if shared and j < i:
                row.append(rows[j][i].H)
            else:
                row.append(stx.dense(part, pd) if i == j else stx.dense(part))
        rows.append(row)
    query = stx.logdet(stx.assume(stx.block(rows), pd))
    return stx.results(query, limits=stx.Limits(max_dense_entries=limit))


@pytest.mark.parametrize("anisotropy", [1.0, 1e6])
@pytest.mark.parametrize("complex_data", [False, True])
@pytest.mark.parametrize("scale", [1e-60, 1e60])
def test_scaled_block_search(anisotropy, complex_data, scale):
    with stx.use_backend("numpy"):
        rng = np.random.default_rng(32)
        z = rng.normal(size=(3, 3))
        if complex_data:
            z = z + 1j * rng.normal(size=z.shape)
        d = np.diag(rng.permutation(np.geomspace(1, anisotropy, 3)))
        matrix = d @ (z @ z.conj().T + 3 * np.eye(3)) @ d * scale
        matrix = (matrix + matrix.conj().T) / 2
        result = _grid_result(matrix, 9, shared=False)
        np.testing.assert_allclose(result.unwrap(), np.linalg.slogdet(matrix)[1])


@pytest.mark.parametrize("complex_data", [False, True])
@pytest.mark.parametrize("smallest", [0.0, -1e-9, 0.5])
def test_shared_block_search(smallest, complex_data):
    with stx.use_backend("numpy"):
        rng = np.random.default_rng(43)
        z = rng.normal(size=(6, 6))
        if complex_data:
            z = z + 1j * rng.normal(size=z.shape)
        q, _ = np.linalg.qr(z)
        matrix = q @ np.diag([smallest, 1, 2, 3, 4, 5]) @ q.conj().T
        matrix = (matrix + matrix.conj().T) / 2
        result = _grid_result(matrix, 4, shared=True)
        if smallest > 0:
            np.testing.assert_allclose(result.unwrap(), np.linalg.slogdet(matrix)[1])
        else:
            assert result.status in (stx.Status.VIOLATED, stx.Status.UNRESOLVED)
            assert np.isnan(result.value)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("corner", [0.5, 2.0])
def test_promised_block_in_direct_sum(reverse, corner):
    with stx.use_backend("numpy"):
        pd = stx.positive_definite
        a = stx.dense(np.array([[2.0]]), pd)
        b = stx.dense(np.array([[1.0]]))
        c = stx.dense(np.array([[corner]]), pd)
        pair = stx.assume(stx.block([[a, b], [b.H, c]]), pd)
        single = stx.dense(np.array([[3.0]]), pd)
        parts = (single, pair) if reverse else (pair, single)
        query = stx.logdet(stx.block_diag(*parts))
        result = stx.results(query, limits=stx.Limits(max_dense_entries=4))
        if corner == 0.5:
            assert result.status in (stx.Status.VIOLATED, stx.Status.UNRESOLVED)
            assert np.isnan(result.value)
        else:
            np.testing.assert_allclose(result.unwrap(), np.log(9))
