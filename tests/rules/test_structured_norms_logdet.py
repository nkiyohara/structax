"""Independent residual actions, structured Frobenius reductions and determinant phases."""

from collections import Counter

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.ir.program import column_loops, instructions


@pytest.fixture(autouse=True)
def numpy_backend():
    with stx.use_backend("numpy"):
        yield


def _pd(a):
    return stx.assume(stx.dense(a), stx.positive_definite)


def _matrix(rng, n):
    a = rng.normal(size=(n, n))
    return a @ a.T + n * np.eye(n)


@pytest.mark.parametrize("case", ["shift", "pencil", "update"])
def test_inverse_kronecker_residual(case):
    rng = np.random.default_rng(123)
    n = 16
    a, b = _matrix(rng, n), _matrix(rng, n)
    base = stx.inv(stx.kron(_pd(a), _pd(b)))
    original = np.kron(np.linalg.inv(a), np.linalg.inv(b))
    if case == "shift":
        op = base + 0.5 * stx.identity(n * n)
        original += 0.5 * np.eye(n * n)
    elif case == "pencil":
        c, d = _matrix(rng, n), _matrix(rng, n)
        op = base + stx.kron(_pd(c), _pd(d))
        original += np.kron(c, d)
    else:
        s, r = rng.normal(size=(5, n * n)), _matrix(rng, 5)
        design = stx.dense(s)
        op = base + design.T @ stx.inv(_pd(r)) @ design
        original += s.T @ np.linalg.solve(r, s)
    rhs = rng.normal(size=(n * n, 1))
    query = stx.solve(op, rhs)
    plan = stx.plan(query)
    result = plan.results(query)
    assert result.ok
    np.testing.assert_allclose(result.value, np.linalg.solve(original, rhs), rtol=1e-8, atol=1e-8)
    # Baseline checks took 4.70M, 6.74M and 5.31M FLOPs respectively.
    assert int(stx.cost(query).checks.flops) < 150_000
    assert not column_loops(plan._program)
    calls = Counter(ins.op for ins in instructions(plan._program.body))
    assert calls["one_hot"] <= int(case == "update")
    assert calls["eigh"] == (0 if case == "update" else 2)
    assert "duplicate factorization" not in plan.explain()
    rules = {rule.name for rule in plan.rules_used}
    assert "original_action" in rules
    if case == "shift":
        assert calls["cholesky"] == 0
        assert "norm_unitary_eigen" in rules
    if case == "pencil":
        assert "norm_kron_sum_gram" in rules
        # G1 pencil_from_root shares one Cholesky per axis between solve and residual.
        assert calls["cholesky"] == 2


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_eigen_length(scale):
    a = _pd(np.diag(np.array([1.0, 2.0, 3.0]) / scale))
    query = stx.norm(stx.inv(a))
    rules = stx.api.default_rules.without("norm_fallback", "norm_by_actions")
    plan = stx.plan(query, rules=rules)
    assert "norm_unitary_eigen" in plan.explain()
    np.testing.assert_allclose(plan(query, errors="raise") / scale, 7 / 6)


def _gram(a, b, c, d, weight):
    op = stx.kron(stx.dense(a), stx.dense(b)) + weight * stx.kron(stx.dense(c), stx.dense(d))
    query = stx.norm(op)
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0, max_column_loops=0))
    assert "norm_kron_sum_gram" in plan.explain()
    return plan.results(query)


def test_complex_scaled_gram():
    rng = np.random.default_rng(7)
    a, b, c, d = (rng.normal(size=(6, 4)) + 1j * rng.normal(size=(6, 4)) for _ in range(4))
    weight = 2 - 3j
    expected = np.linalg.norm(np.kron(a, b) + weight * np.kron(c, d))
    result = _gram(a * 1e250, b * 1e-250, c * 1e-230, d * 1e230, weight)
    np.testing.assert_allclose(result.unwrap(), expected, rtol=1e-13)


@pytest.mark.parametrize("delta", [0.0, 1e-12, -1e-10])
def test_gram_cancellation(delta):
    rng = np.random.default_rng(9)
    a, b = rng.normal(size=(7, 5)), rng.normal(size=(7, 5))
    c = a.copy()
    c[0, 0] += delta
    result = _gram(a, b, c, b.copy(), -1)
    assert result.status == stx.Status.UNRESOLVED
    assert np.isnan(result.value)


def test_gram_cancellation_cannot_relax_residual():
    eye = np.eye(2)
    op = stx.inv(stx.kron(_pd(eye / 5), _pd(eye / 13)))
    op += (-1 + 3e-7) * stx.kron(_pd(5 * eye), _pd(13 * eye))
    rhs = np.array([[1.1560058593750164], [0.0], [0.0], [0.0]])
    query = stx.solve(op, rhs)
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=4, max_column_loops=4))
    assert "norm_kron_sum_gram" in plan.explain()
    assert plan.results(query).status == stx.Status.UNRESOLVED


@pytest.mark.parametrize("sign", [1, -1, 1j, -1j, 0])
def test_block_logdet_needs_unit_phase(sign):
    a = np.diag([2.0, 3.0, 4.0])
    off = np.array([[0.25], [0.5], [0.0]])
    corner = np.array([[sign * 2 + (off.T @ np.linalg.solve(a, off)).item()]])
    op = stx.block([[_pd(a), stx.dense(off)], [stx.dense(off.T), stx.dense(corner)]])
    query = stx.logdet(stx.assume(op, stx.positive_definite))
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=1))
    assert "logdet_from_slogdet" in plan.explain()
    assert ("K", stx.positive_definite) in plan.relied_on
    result = plan.results(query)
    if sign == 1:
        np.testing.assert_allclose(result.unwrap(), np.log(48))
    else:
        assert result.status == stx.Status.VIOLATED
        assert np.isnan(result.value)


@pytest.mark.parametrize(
    ("corner", "det"),
    [(np.array([[2, 1 + 2j], [1 - 2j, 8]]), 11), (np.diag([-2.0, -3.0]), 6)],
)
def test_block_phase_relies_on_positive_definiteness(corner, det):
    # A Hermitian PD block can have a rounded phase just below one.
    # Two negative eigenvalues give the same phase, so PD remains a premise.
    leading = _pd(np.diag([2.0, 3.0, 4.0]))
    off = stx.dense(np.zeros((3, 2)))
    # Independent storage keeps this on the signed route even with block LDLᴴ.
    op = stx.block([[leading, off], [stx.dense(np.zeros((2, 3))), stx.dense(corner)]])
    query = stx.logdet(stx.assume(op, stx.positive_definite))
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=4))
    assert "logdet_from_slogdet" in plan.explain()
    assert ("K", stx.positive_definite) in plan.relied_on
    np.testing.assert_allclose(plan.results(query).unwrap(), np.log(24 * det))


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("storage", ["diagonal", "dense", "rounded"])
def test_singular_schur_roundoff(backend, dtype, storage):
    xp = jnp if backend == "jax" else np
    with jax.enable_x64(dtype == np.float64), stx.use_backend(backend):
        d = xp.asarray([2, 3, 4], dtype=dtype)
        a = _pd(xp.diag(d)) if storage == "dense" else stx.diag(d, stx.positive_definite)
        b = stx.dense(xp.asarray([[1], [0], [0]], dtype=dtype))
        # At 0.5 the exact null vector is [1, 0, 0, -2]. Also force a
        # one-ulp positive remainder on backends where division is exact.
        corner = np.nextafter(dtype(0.5), dtype(1)) if storage == "rounded" else 0.5
        c = stx.dense(xp.asarray([[corner]], dtype=dtype))
        op = stx.assume(stx.block([[a, b], [b.H, c]]), stx.positive_definite)
        result = stx.results(stx.logdet(op), limits=stx.Limits(max_dense_entries=1))
        assert result.status in (stx.Status.VIOLATED, stx.Status.UNRESOLVED)
        assert np.isnan(result.value)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("case", ["singular", "below", "uncoupled", "coupled", "complex"])
def test_matrix_schur_roundoff(backend, dtype, case):
    xp = jnp if backend == "jax" else np
    with jax.enable_x64(dtype == np.float64), stx.use_backend(backend):
        a = stx.dense(xp.diag(xp.asarray([2, 3, 4], dtype=dtype)), stx.positive_definite)
        coupling = np.zeros((3, 2), dtype=dtype)
        if case in ("singular", "below"):
            coupling[0, 0] = 1
            first = dtype(0.5)
            if case == "below":
                first = np.nextafter(first, dtype(0))
            corner = np.diag(np.array([first, 1], dtype=dtype))
            expected = None
        elif case == "complex":
            precision = np.complex128 if dtype == np.float64 else np.complex64
            corner = np.array([[2, 1 + 2j], [1 - 2j, 8]], dtype=precision)
            expected = np.log(264)
        else:
            corner = np.diag(np.array([1, 1e-8], dtype=dtype))
            if case == "coupled":
                coupling[0, 1] = 5e-5
            expected = np.log(24 * (1e-8 - float(coupling[0, 1]) ** 2 / 2))
        b = stx.dense(xp.asarray(coupling))
        c = stx.dense(xp.asarray(corner))
        op = stx.assume(stx.block([[a, b], [b.H, c]]), stx.positive_definite)
        result = stx.results(stx.logdet(op), limits=stx.Limits(max_dense_entries=4))
        if expected is None:
            assert result.status in (stx.Status.VIOLATED, stx.Status.UNRESOLVED)
            assert np.isnan(result.value)
        else:
            np.testing.assert_allclose(result.unwrap(), expected, rtol=16 * np.finfo(dtype).eps)


@pytest.mark.parametrize("reverse", [False, True])
def test_cancelled_schur_direction_with_positive_diagonal(reverse):
    # S = I - vvᴴ/2 has positive diagonal but annihilates v = (1, 1, 0).
    a = _pd(np.diag([2.0, 3.0, 4.0, 5.0]))
    columns = np.zeros((4, 3))
    columns[0, :2] = 1
    b = stx.dense(columns)
    c = stx.dense(np.eye(3))
    rows = [[c, b.H], [b, a]] if reverse else [[a, b], [b.H, c]]
    op = stx.assume(stx.block(rows), stx.positive_definite)
    result = stx.results(stx.logdet(op), limits=stx.Limits(max_dense_entries=9))
    assert result.status in (stx.Status.VIOLATED, stx.Status.UNRESOLVED)
    assert np.isnan(result.value)


@pytest.mark.parametrize("complex_data", [False, True])
@pytest.mark.parametrize("scale", [1e-80, 1.0, 1e80])
def test_resolved_scalar_schur_is_scale_independent(complex_data, scale):
    rng = np.random.default_rng(42)
    d = np.array([2.0, 3.0, 4.0])
    a = stx.diag(d, stx.positive_definite)
    for _ in range(7):
        column = rng.normal(size=(3, 1))
        if complex_data:
            column = column + 1j * rng.normal(size=(3, 1))
        b = stx.dense(scale * column)
        pivot = rng.uniform(0.5, 2)
        corner = pivot + np.sum(np.abs(column[:, 0]) ** 2 / d)
        c = stx.dense(np.array([[scale**2 * corner]]))
        op = stx.assume(stx.block([[a, b], [b.H, c]]), stx.positive_definite)
        result = stx.results(stx.logdet(op), limits=stx.Limits(max_dense_entries=1))
        expected = np.log(24 * pivot) + 2 * np.log(scale)
        np.testing.assert_allclose(result.unwrap(), expected, rtol=1e-12)


def test_dense_logdet_keeps_cholesky():
    query = stx.logdet(_pd(np.array([[2.0, 1.0], [1.0, 3.0]])))
    plan = stx.plan(query)
    assert "logdet_from_slogdet" not in plan.explain()
    factors = [i.op for i in instructions(plan._program.body) if i.op in ("lu", "cholesky")]
    assert factors == ["cholesky"]
    np.testing.assert_allclose(plan.results(query).unwrap(), np.log(5))


def test_inverse_plus_thin_product_checks_one_column():
    rng = np.random.default_rng(31)
    n = 96
    a = _matrix(rng, n)
    u, v = rng.normal(size=(n, 3)), rng.normal(size=(3, n))
    b = rng.normal(size=(n, 2))
    op = stx.inv(_pd(a)) + stx.dense(u) @ stx.dense(v)
    query = stx.solve(op, b)
    plan = stx.plan(query)
    assert "norm_sum_column_lower" in plan.explain()
    assert not column_loops(plan._program)
    assert sum(ins.op == "cholesky" for ins in instructions(plan._program.body)) == 1
    original = np.linalg.inv(a) + u @ v
    result = plan.results(query)
    np.testing.assert_allclose(result.unwrap(), np.linalg.solve(original, b), rtol=1e-8, atol=1e-8)
    lower = np.linalg.norm(original[:, 0]) / np.sqrt(n)
    denominator = lower * np.linalg.norm(result.value, axis=0) + np.linalg.norm(b, axis=0)
    np.testing.assert_allclose(
        result.diagnostics.backward_error, result.diagnostics.residual_norm / denominator
    )
    np.testing.assert_allclose(stx.compute(stx.norm(op)), np.linalg.norm(original))


@pytest.mark.parametrize("chol", [False, True], ids=["lu", "cholesky"])
def test_replay_shared_woodbury_pair(chol):
    d = np.arange(1.0, 9.0)
    b = np.arange(24.0).reshape(8, 3)
    if chol:
        u = np.arange(16.0).reshape(8, 2) % 7 / 8
        w = u.T
        op = stx.diag(d, stx.positive_definite) + stx.low_rank(u)
    else:
        d[0] = -1
        u = np.eye(8, 2)
        w = np.zeros((2, 8))
        w[:, :2] = [[2, 2], [2, 5]]
        op = stx.assume(stx.diag(d) + stx.dense(u) @ stx.dense(w), stx.positive_definite)
    queries = stx.solve(op, b), stx.logdet(op)
    plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=4))
    factors = [i.op for i in instructions(plan._program.body) if i.op in ("lu", "cholesky")]
    assert factors == ["cholesky" if chol else "lu"]
    for shift in (0.0, 0.5):
        d += shift
        b += shift
        a = np.diag(d) + u @ w
        solution, determinant = plan.results(queries)
        np.testing.assert_allclose(solution.unwrap(), np.linalg.solve(a, b), atol=1e-12)
        np.testing.assert_allclose(determinant.unwrap(), np.linalg.slogdet(a)[1])
    b[0, 1] = np.nan
    solution, determinant = plan.results(queries)
    np.testing.assert_array_equal(solution.status, [0, stx.Status.UNRESOLVED, 0])
    assert determinant.ok
