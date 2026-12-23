"""Block elimination and strict positivity from structural witnesses."""

import numpy as np
import pytest

import structax as stx
from structax.generic.identities import partition_block
from structax.rules.core import infer

PD = stx.positive_definite
LIMITS = stx.Limits(max_dense_entries=16, max_column_loops=0)


@pytest.fixture(autouse=True)
def numpy_backend():
    with stx.use_backend("numpy"):
        yield


def _run(query, limits=LIMITS):
    plan = stx.plan(query, limits=limits)
    answer = plan.results(query)
    assert answer.ok, plan.explain()
    return answer.value, {r.name for r in plan.rules_used}


def _blocks(complex_data=False):
    h = np.diag([2.0, 3.0, 4.0, 5.0])
    c = np.array([[1.0, 0.0, 0.0, 0.2], [0.0, 0.5, 0.3, 0.0]])
    if complex_data:
        c = c * (1 + 0.5j)
    return h, c, np.diag([4.0, 3.0])


@pytest.mark.parametrize("promised", [False, True])
def test_joint_covariance(promised):
    h, c, d = _blocks()
    lower = stx.dense(c)
    upper = stx.dense(c.T) if promised else lower.T
    m = stx.block([[stx.dense(h, PD), upper], [lower, stx.dense(d, PD)]])
    if promised:
        m = stx.assume(m, PD)
    else:
        assert stx.hermitian in infer(m, stx.api.default_rules)
        assert PD not in infer(m, stx.api.default_rules)
    full = np.block([[h, c.T], [c, d]])
    value, rules = _run(stx.logdet(m))
    assert {"eliminate_block", "logdet_congruent"} <= rules
    np.testing.assert_allclose(value, np.linalg.slogdet(full)[1])
    value, rules = _run(stx.diagonal(stx.inv(m)))
    assert "diagonal_inverse_block" in rules and "diagonal_by_columns" not in rules
    np.testing.assert_allclose(value, np.diag(np.linalg.inv(full)))
    rhs = np.arange(12.0).reshape(6, 2)
    value, rules = _run(stx.solve(m, rhs), stx.Limits(max_dense_entries=16))
    assert "eliminate_block" in rules
    np.testing.assert_allclose(value, np.linalg.solve(full, rhs), atol=1e-12)
    draws, rules = _run(stx.sample(m, np.array(42), num_samples=8192))
    assert "sample_congruent" in rules
    np.testing.assert_allclose(draws @ draws.T / draws.shape[1], full, atol=0.2)


@pytest.mark.parametrize("complex_data", [False, True])
@pytest.mark.parametrize("regularized", [False, True])
def test_kkt(complex_data, regularized):
    h, c, d = _blocks(complex_data)
    c, d = c[:1], d[:1, :1]
    lower = stx.dense(c, stx.properties.full_row_rank)
    upper = lower.H if complex_data else lower.T
    last = -stx.dense(d, PD) if regularized else None
    m = stx.block([[stx.dense(h, PD), upper], [lower, last]])
    assert stx.hermitian in infer(m, stx.api.default_rules)
    full = np.block([[h, c.conj().T], [c, -d if regularized else d * 0]])
    counts, rules = _run(stx.linalg.inertia(m))
    np.testing.assert_array_equal(counts, [4, 1, 0])
    assert {"inertia_congruence", "inertia_scale"} <= rules
    assert not {"lu", "eigh"} & rules
    rhs = np.arange(5.0)
    value, rules = _run(stx.solve(m, rhs))
    np.testing.assert_allclose(value, np.linalg.solve(full, rhs), atol=1e-12)
    assert "cholesky" in rules and "lu" not in rules
    value, rules = _run(stx.slogdet(m))
    np.testing.assert_allclose(value, np.linalg.slogdet(full))
    assert "lu" not in rules
    query = stx.logdet(m)
    assert not stx.plan(query, limits=LIMITS).results(query).ok


def test_block_requires_adjoint_pairs():
    h, c, d = _blocks(True)
    lower = stx.dense(c)
    for upper in (lower.T, stx.dense(c.conj().T)):
        m = stx.block([[stx.dense(h, PD), upper], [lower, stx.dense(d, PD)]])
        assert stx.hermitian not in infer(m, stx.api.default_rules)


def test_partition_preserves_original_coordinates():
    sizes = (1, 2, 3)
    full = np.arange(36.0).reshape(6, 6)
    rows = [np.split(row, [1, 3], axis=1) for row in np.split(full, [1, 3])]
    m = stx.block([[stx.dense(x) for x in row] for row in rows])
    variants = tuple(partition_block.body(m))
    assert len(variants) == len(sizes)
    for i, variant in enumerate(variants):
        grouped = variant.factors[1] if i else variant
        assert grouped.rows[0][0] is m.rows[i][i]
        np.testing.assert_allclose(stx.compute(variant @ np.eye(6)), full)


@pytest.mark.parametrize("case", ["gram", "congruence", "inverse", "hadamard"])
def test_strict_positivity(case):
    h, c, d = _blocks()
    a = stx.dense(c, stx.properties.full_row_rank)
    x = stx.dense(c.T, stx.properties.full_column_rank)
    base = stx.dense(h, PD)
    op, expected = {
        "gram": (x.T @ x, c @ c.T),
        "congruence": (a @ base @ a.T, c @ h @ c.T),
        "inverse": (a @ stx.inv(base) @ a.T, c @ np.linalg.inv(h) @ c.T),
        "hadamard": (stx.tensor_ops.multiply(stx.dense(d, PD), stx.dense(d + 1, PD)), d * (d + 1)),
    }[case]
    assert PD in infer(op, stx.api.default_rules)
    rhs = np.ones(2)
    for query, reference in (
        (stx.solve(op, rhs), np.linalg.solve(expected, rhs)),
        (stx.logdet(op), np.linalg.slogdet(expected)[1]),
    ):
        value, rules = _run(query)
        assert "cholesky" in rules and not {"lu", "logdet_checked_dense"} & rules
        np.testing.assert_allclose(value, reference)


def test_missing_promises():
    h, c, d = _blocks()
    a = stx.dense(c)
    for op in (
        a @ a.T,
        a @ stx.dense(h, PD) @ a.T,
        stx.dense(c, stx.properties.full_row_rank)
        @ stx.dense(h)
        @ stx.dense(c, stx.properties.full_row_rank).T,
        stx.tensor_ops.multiply(stx.dense(d), stx.dense(d, PD)),
    ):
        assert PD not in infer(op, stx.api.default_rules)


def test_false_promises_fail():
    x = stx.dense(np.array([[1.0, 0.0], [0.0, 0.0], [1.0, 0.0]]), stx.properties.full_column_rank)
    bad = stx.dense(np.diag([1.0, -1.0]), PD)
    for op in (x.T @ x, stx.tensor_ops.multiply(bad, stx.dense(np.eye(2), PD))):
        for query in (stx.solve(op, np.ones(2)), stx.logdet(op)):
            result = stx.plan(query, limits=LIMITS).results(query)
            assert not result.ok
            assert np.isnan(result.value).all()


def test_nonzero_pivot_solve():
    a = stx.dense(np.array([[2.0]]), PD)
    b = stx.dense(np.array([[1.0]]))
    m = stx.block([[None, b, b], [b.T, a, None], [b.T, None, a]])
    rhs = np.arange(3.0)
    value, rules = _run(stx.solve(m, rhs), stx.Limits(max_dense_entries=1))
    assert "partition_block" in rules
    expected = np.linalg.solve([[0.0, 1.0, 1.0], [1.0, 2.0, 0.0], [1.0, 0.0, 2.0]], rhs)
    np.testing.assert_allclose(value, expected, atol=1e-12)


def test_thin_complex_coupling():
    d = np.full(48, 3.0)
    coupling = np.random.default_rng(1).normal(size=(48, 2)) * (0.05 + 0.01j)
    b = stx.dense(coupling)
    small = 4 * np.eye(2)
    m = stx.block([[stx.diag(d, PD), b], [b.H, stx.dense(small, PD)]])
    full = np.block([[np.diag(d), coupling], [coupling.conj().T, small]])
    plan = stx.plan(stx.diagonal(stx.inv(m)))
    assert "column loop" not in plan.explain()
    assert "diagonal_inverse_block" in {rule.name for rule in plan.rules_used}
    result = plan.results(stx.diagonal(stx.inv(m)))
    assert result.ok and result.value.dtype == full.dtype
    np.testing.assert_allclose(result.value, np.diag(np.linalg.inv(full)))


@pytest.mark.parametrize("promise", [True, False])
def test_indefinite_joint_covariance(promise):
    part = stx.dense(np.eye(2), PD)
    link = stx.dense(2 * np.eye(2))
    m = stx.block([[part, link], [link.H, part]])
    query = stx.logdet(stx.assume(m, PD) if promise else m)
    result = stx.plan(query, limits=stx.Limits(max_dense_entries=4)).results(query)
    assert not result.ok and np.isnan(result.value)


@pytest.mark.parametrize("promise", [PD, stx.hermitian])
def test_mismatched_cross_blocks(promise):
    if promise == PD:
        first, last = stx.identity(2), stx.dense(np.array([[2.0]]), PD)
        upper, lower = np.array([[0.0], [1.0]]), np.array([[1.0, 0.0]])
    else:
        h, lower, d = _blocks()
        first, last = stx.dense(h, PD), stx.dense(d, PD)
        upper = lower.T * 2
    m = stx.assume(stx.block([[first, stx.dense(upper)], [stx.dense(lower), last]]), promise)
    limits = stx.Limits(max_dense_entries=first.shape[0] ** 2, max_column_loops=0)
    for query in (stx.diagonal(stx.inv(m)), stx.linalg.inertia(m)):
        plan = stx.plan(query, limits=limits)
        result = plan.results(query)
        assert result.status == stx.Status.VIOLATED, plan.explain()
        assert any(prop == stx.hermitian for _, prop in plan.verified), plan.verified


def test_nonhermitian_schur_product():
    a = stx.dense(np.array([[3.0, 1j], [1j, 2.0]]), PD)
    c = stx.dense(np.array([[3.0, 1.0], [1.0, 2.0]]), PD)
    query = stx.logdet(stx.tensor_ops.multiply(a, c))
    result = stx.plan(query).results(query)
    assert result.status == stx.Status.VIOLATED
    assert np.isnan(result.value)


@pytest.mark.parametrize("backend", ["numpy", "jax"], indirect=True)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_congruence_off_diagonal_cancellation(backend, dtype):
    a = np.array([[1, 1, 0], [1, -2, 0]], dtype=dtype)
    h = np.array([[2.1, 0.1, 0], [0.1, 1, 0], [0, 0, 1]], dtype=dtype)
    basis = stx.dense(backend.array(a), stx.properties.full_row_rank)
    matrix = basis @ stx.dense(backend.array(h), PD) @ basis.T
    expected = a @ h @ a.T
    rhs = np.array([1, -2], dtype=dtype)
    for query, reference in (
        (stx.logdet(matrix), np.linalg.slogdet(expected)[1]),
        (stx.solve(matrix, backend.array(rhs)), np.linalg.solve(expected, rhs)),
        (stx.linalg.inertia(matrix), [2, 0, 0]),
    ):
        value, _ = _run(query)
        np.testing.assert_allclose(value, reference, rtol=16 * np.finfo(dtype).eps)


@pytest.mark.parametrize("backend", ["numpy", "jax"], indirect=True)
def test_rectangular_congruence_symmetry(backend):
    a = stx.dense(backend.array(np.eye(2, 3)), stx.properties.full_row_rank)
    h = stx.dense(backend.array([[3.0, 1j, 0.0], [1j, 2.0, 0.0], [0.0, 0.0, 1.0]]), PD)
    query = stx.logdet(a @ h @ a.T)
    assert stx.plan(query).results(query).status == stx.Status.VIOLATED


@pytest.mark.parametrize("backend", ["numpy", "jax"], indirect=True)
@pytest.mark.parametrize("valid", [True, False])
def test_scaled_schur_product(backend, valid):
    t = float(2**52)
    lower = -1j if valid else 1j
    a = stx.dense(backend.array([[3 * t, 1j], [lower, 2 / t]]), PD)
    c = stx.dense(backend.array([[3.0, 1.0], [1.0, 2.0]]), PD)
    query = stx.logdet(stx.tensor_ops.multiply(a, c))
    result = stx.plan(query).results(query)
    if valid:
        assert result.ok
        np.testing.assert_allclose(result.value, np.log(35.0))
    else:
        assert result.status == stx.Status.VIOLATED


@pytest.mark.parametrize("backend", ["numpy", "jax"], indirect=True)
@pytest.mark.parametrize("cross", [1j, 1.0])
@pytest.mark.parametrize("cap", [4, 16])
def test_nonhermitian_schur_inertia(backend, cross, cap):
    a = stx.dense(backend.array([[3.0, cross], [-np.conj(cross), 2.0]]), PD)
    c = stx.dense(backend.array([[3.0, 1.0], [1.0, 2.0]]), PD)
    query = stx.linalg.inertia(stx.tensor_ops.multiply(a, c))
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=cap))
    assert plan.results(query).status == stx.Status.VIOLATED, plan.explain()


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"], indirect=True)
def test_shifted_sparse_laplacian_inertia(backend):
    edges = np.diff(np.eye(6), axis=0)
    shifted = edges.T @ edges - 0.125 * np.eye(6)
    row, col = np.nonzero(shifted)
    matrix = stx.sparsity.static_sparse(
        backend.array(shifted[row, col]), row, col, shifted.shape, stx.hermitian
    )
    counts, rules = _run(stx.linalg.inertia(matrix), stx.Limits(max_dense_entries=0))
    assert "sparse_ldlt" in rules and "sparse_ldlt_sqrt_factor" not in rules
    np.testing.assert_array_equal(counts, [5, 1, 0])


def test_roundoff_pivot_in_singular_gram():
    x = stx.dense(np.array([[1.0, 1.0], [1.0, 1.0], [0.0, 0.0]]), stx.properties.full_column_rank)
    query = stx.solve(x.T @ x, np.ones(2))
    result = stx.plan(query).results(query)
    assert result.status in (stx.Status.UNRESOLVED, stx.Status.VIOLATED)
    assert np.isnan(result.value).all()


def test_single_available_scalar_pivot():
    a = stx.dense(np.array([[2.0]]), PD)
    b = stx.dense(np.array([[1.0]]), PD)
    m = stx.block([[None, b, b], [b, a, None], [b, None, None]])
    rhs = np.arange(3.0)
    value, rules = _run(stx.solve(m, rhs), stx.Limits(max_dense_entries=1))
    assert "partition_block" in rules
    full = np.array([[0.0, 1.0, 1.0], [1.0, 2.0, 0.0], [1.0, 0.0, 0.0]])
    np.testing.assert_allclose(value, np.linalg.solve(full, rhs), atol=1e-12)
