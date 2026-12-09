"""Sparse QR against independent dense references and implicit derivatives."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases

import structax as stx
from structax.structures.sparse_direct import SparseQR, analyze_sparse_qr, static_sparse

jax.config.update("jax_enable_x64", True)

LIMITS = stx.Limits(form=0)


def design(matrix, **kwargs):
    rows, cols = np.nonzero(matrix)
    return static_sparse(matrix[rows, cols], rows, cols, matrix.shape, **kwargs)


def answer(query):
    return stx.compute(query, limits=LIMITS, return_result=True)


def sample(dtype):
    matrix = np.array([[2, 0, 1], [0, 3, 1], [1, 0, 0], [0, 2, 0], [1, 1, 2]], dtype=dtype)
    if np.dtype(dtype).kind == "c":
        matrix[0, 2] += 0.7j
        matrix[4, 0] -= 0.5j
    return matrix


@pytest.mark.slow
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("columns", [False, True])
def test_backends(dtype, backend, columns):
    matrix = sample(dtype)
    rhs = (
        np.arange(10 if columns else 5, dtype=np.float64)
        .reshape((5, 2) if columns else (5,))
        .astype(dtype)
    )
    rows, cols = np.nonzero(matrix)
    if backend == "torch":
        torch = pytest.importorskip("torch")
        values, b = torch.as_tensor(matrix[rows, cols]), torch.as_tensor(rhs)
    elif backend == "jax":
        values, b = jnp.asarray(matrix[rows, cols]), jnp.asarray(rhs)
    else:
        values, b = matrix[rows, cols], rhs
    with stx.use_backend(backend):
        a = static_sparse(values, rows, cols, matrix.shape)
        q = stx.lstsq(a, b), stx.apply(stx.pinv(a), b)
        p = stx.plan(q, limits=LIMITS)
        assert sum(i.op == "_sparse_qr_factor" for i in p._program.body) == 1
        for result in p(q, return_result=True):
            assert result.ok
            actual = result.value.detach().numpy() if backend == "torch" else result.value
            np.testing.assert_allclose(
                actual, np.linalg.lstsq(matrix, rhs, rcond=None)[0], rtol=3e-6, atol=1e-6
            )


def test_symbolic_orderings_fill_limits_and_value_independence():
    matrix = sample(np.float64)
    for ordering in ("natural", "amd", "nested_dissection"):
        a = design(matrix, ordering=ordering)
        symbolic = analyze_sparse_qr(a)
        assert symbolic == analyze_sparse_qr(
            static_sparse(np.zeros_like(a.values), a.rows, a.cols, a.size, ordering=ordering)
        )
        assert symbolic.nnz <= 6
        assert all(i <= j for i, j in zip(symbolic.rows, symbolic.cols, strict=True))
        with pytest.raises(stx.Unsupported):
            analyze_sparse_qr(design(matrix, ordering=ordering, max_nnz=2))
        with pytest.raises(stx.Unsupported):
            analyze_sparse_qr(a, limits=stx.Limits(memory=1))
        with pytest.raises(stx.PlanningError):
            stx.plan(stx.lstsq(a, np.ones(5)), limits=stx.Limits(form=0, memory=1))


def test_factor_reuse_and_orientations():
    matrix = sample(np.complex128)
    a = design(matrix)
    saved = stx.factor(a, serve=stx.lstsq, limits=LIMITS)
    assert isinstance(saved.factorization, SparseQR)
    for op, expected in (
        (saved, matrix),
        (saved.H, matrix.conj().T),
        (saved.T, matrix.T),
        (saved.conj(), matrix.conj()),
    ):
        b = np.arange(op.shape[0], dtype=np.float64)
        q = stx.lstsq(op, b)
        p = stx.plan(q, limits=LIMITS)
        assert not any(i.op == "_sparse_qr_factor" for i in p._program.body)
        result = p(q, return_result=True)
        assert result.ok
        np.testing.assert_allclose(
            result.value, np.linalg.lstsq(expected, b, rcond=None)[0], atol=1e-12
        )
        x = np.arange(op.shape[1], dtype=np.float64)
        np.testing.assert_allclose(answer(stx.apply(op, x)).value, expected @ x, atol=1e-12)


@pytest.mark.parametrize("bad", [0.0, np.nan, np.inf])
def test_runtime_rank_failure_and_replanning(bad):
    rows, cols = (0, 1, 2, 3), (0, 1, 0, 1)

    def query(values):
        return stx.lstsq(static_sparse(values, rows, cols, (4, 2)), jnp.ones(4))

    good = jnp.array([1.0, 2.0, 3.0, 4.0])
    p = stx.plan(query(good), limits=LIMITS)
    assert p(query(good), return_result=True).ok
    failed = p(query(good.at[1].set(bad).at[3].set(bad)), return_result=True)
    assert failed.status in (stx.Status.UNRESOLVED, stx.Status.VIOLATED)
    assert np.isnan(failed.value).all()


@pytest.mark.slow
@pytest.mark.parametrize("pinv", [False, True])
@pytest.mark.parametrize("complex_values", [False, True])
def test_jax_implicit_derivatives(pinv, complex_values):
    matrix = sample(np.complex128 if complex_values else np.float64)
    rows, cols = np.nonzero(matrix)
    values = jnp.asarray(matrix[rows, cols])
    rhs = jnp.arange(10.0, dtype=jnp.float64).reshape(5, 2).astype(values.dtype)

    def observed(v, b):
        a = static_sparse(v, rows, cols, matrix.shape)
        q = stx.apply(stx.pinv(a), b) if pinv else stx.lstsq(a, b)
        return answer(q).value

    def reference(v, b):
        a = jnp.zeros(matrix.shape, dtype=v.dtype).at[rows, cols].set(v)
        return jnp.linalg.lstsq(a, b, rcond=None)[0]

    delta, db = values * 0.13 + 0.03, rhs * 0.07
    np.testing.assert_allclose(jax.jit(observed)(values, rhs), reference(values, rhs), atol=2e-12)
    actual = jax.jvp(observed, (values, rhs), (delta, db))
    expected = jax.jvp(reference, (values, rhs), (delta, db))
    np.testing.assert_allclose(actual, expected, atol=3e-12)

    def loss(f, v, b):
        return jnp.real(jnp.sum(jnp.conj(f(v, b)) * f(v, b)))

    actual = jax.grad(lambda v, b: loss(observed, v, b), argnums=(0, 1))(values, rhs)
    expected = jax.grad(lambda v, b: loss(reference, v, b), argnums=(0, 1))(values, rhs)
    for x, y in zip(actual, expected, strict=True):
        np.testing.assert_allclose(x, y, atol=5e-11)
    batch = jnp.stack((values, values * 2))
    np.testing.assert_allclose(
        jax.jit(jax.vmap(observed, in_axes=(0, None)))(batch, rhs),
        jax.vmap(reference, in_axes=(0, None))(batch, rhs),
        atol=2e-12,
    )


@pytest.mark.parametrize("complex_values", [False, True])
def test_torch_implicit_backward(complex_values):
    torch = pytest.importorskip("torch")
    matrix = sample(np.complex128 if complex_values else np.float64)
    rows, cols = np.nonzero(matrix)
    v = torch.tensor(matrix[rows, cols], requires_grad=True)
    b = torch.arange(10.0, dtype=torch.float64).reshape(5, 2).to(v.dtype).requires_grad_()
    with stx.use_backend("torch"):
        a = static_sparse(v, rows, cols, matrix.shape)
        actual = answer(stx.lstsq(a, b)).value
        dense = torch.zeros(matrix.shape, dtype=v.dtype).index_put(
            (torch.tensor(rows), torch.tensor(cols)), v
        )
        expected = torch.linalg.lstsq(dense, b).solution
        observed = torch.autograd.grad(torch.sum(torch.abs(actual) ** 2), (v, b))
        wanted = torch.autograd.grad(torch.sum(torch.abs(expected) ** 2), (v, b))
        for x, y in zip(observed, wanted, strict=True):
            torch.testing.assert_close(x, y, rtol=1e-10, atol=1e-11)


def test_ill_conditioned_qr_does_not_form_normal_equations():
    # Nearly parallel columns: the Gram matrix loses the entire small direction.
    eps = 1e-9
    matrix = np.array([[1.0, 1.0], [eps, 0.0], [0.0, eps], [0.0, 0.0]])
    exact = np.array([1.0, -1.0])
    b = matrix @ exact
    with stx.use_backend("numpy"):
        q = stx.lstsq(design(matrix), b)
        p = stx.plan(q, limits=LIMITS)
        result = p(q, return_result=True)
        assert result.ok
        np.testing.assert_allclose(result.value, exact, rtol=5e-15, atol=5e-15)
        assert not any(i.op in ("qr", "cholesky", "matmul") for i in p._program.body)
    assert np.linalg.det(matrix.T @ matrix) == 0


def test_square_empty_duplicate_and_disconnected_patterns():
    for matrix in (
        np.eye(3),
        np.array([[0.0, 2.0], [3.0, 1.0]]),
        np.zeros((4, 0)),
        np.zeros((0, 0)),
    ):
        q = stx.lstsq(design(matrix), np.ones(matrix.shape[0]))
        result = answer(q)
        assert result.ok
        np.testing.assert_allclose(
            result.value,
            np.linalg.lstsq(matrix, np.ones(matrix.shape[0]), rcond=None)[0],
            atol=1e-12,
        )
    a = static_sparse(np.array([1.0, 2.0, 3.0, 4.0]), (0, 0, 1, 3), (0, 0, 1, 1), (5, 2))
    result = answer(stx.lstsq(a, np.arange(5.0)))
    assert result.ok
    np.testing.assert_allclose(result.value, [0.0, 0.6], atol=1e-12)


def test_sparse_fill_nontrivial_permutation_and_joint_sharing():
    n = 8
    matrix = np.vstack((np.eye(n), np.eye(n)[1:]))
    matrix[n:, 0] = 0.3
    a = design(matrix)
    symbolic = analyze_sparse_qr(a)
    assert symbolic.permutation != tuple(range(n))
    assert symbolic.nnz == 2 * n - 1
    rhs = np.arange(matrix.shape[0], dtype=np.float64)
    q = stx.lstsq(a, rhs), stx.lstsq(a, rhs[:, None] * np.array([[1.0, 2.0]]))
    p = stx.plan(q, limits=LIMITS)
    assert sum(i.op == "_sparse_qr_factor" for i in p._program.body) == 1
    for result, target in zip(
        p(q, return_result=True), (rhs, rhs[:, None] * np.array([[1.0, 2.0]])), strict=True
    ):
        assert result.ok
        np.testing.assert_allclose(
            result.value, np.linalg.lstsq(matrix, target, rcond=None)[0], atol=1e-12
        )
    saved = stx.factor(a, serve=stx.lstsq, limits=LIMITS)
    qbasis = saved.factorization.basis(jnp.eye(n), adjoint=False)
    np.testing.assert_allclose(qbasis.conj().T @ qbasis, np.eye(n), atol=1e-12)
    np.testing.assert_allclose(saved.factorization.matvec(jnp.eye(n)), matrix, atol=1e-12)


def test_rank_checks_remain_without_residual_checks():
    matrix = np.ones((5, 2))
    query = stx.lstsq(design(matrix), np.arange(5.0))
    result = stx.compute(query, limits=LIMITS, check=False, return_result=True)
    assert result.status == stx.Status.UNRESOLVED
    assert np.isnan(result.value).all()
    empty = static_sparse(np.zeros(0), (), (), (5, 2))
    result = answer(stx.lstsq(empty, np.ones(5)))
    assert result.status == stx.Status.UNRESOLVED
    assert np.isnan(result.value).all()


def test_constant_ir_size_and_mixed_rhs_precision():
    counts = []
    for n in (4, 20):
        rows, cols = (*range(n), *range(n, 2 * n)), (*range(n), *range(n))
        values = np.linspace(1.0, 3.0, 2 * n).astype(np.float32)
        a = static_sparse(values, rows, cols, (2 * n, n))
        rhs = np.arange(2 * n, dtype=np.float64) * (1 + 2j)
        query = stx.lstsq(a, rhs)
        p = stx.plan(query, limits=LIMITS)
        counts.append(len(p._program.body))
        result = p(query, return_result=True)
        expected = (values[:n] * rhs[:n] + values[n:] * rhs[n:]) / (
            values[:n].astype(np.float64) ** 2 + values[n:].astype(np.float64) ** 2
        )
        assert result.ok
        np.testing.assert_allclose(result.value, expected, rtol=3e-7)
    assert abs(counts[1] - counts[0]) <= 2


def test_pseudoinverse_matrix():
    matrix = sample(np.complex128)
    inverse = stx.to_dense(stx.pinv(design(matrix)), limits=stx.Limits(form=matrix.size))
    np.testing.assert_allclose(inverse, np.linalg.pinv(matrix), atol=1e-12)


@pytest.mark.parametrize(
    *representative_cases(
        ("columns", [False, True]),
        ("backend", ["numpy", "jax", "torch"]),
        ("dtype", [np.float32, np.float64, np.complex64, np.complex128]),
    )
)
def test_backends_smoke(dtype, backend, columns):
    test_backends(dtype, backend, columns)


@pytest.mark.parametrize(
    *representative_cases(("complex_values", [False, True]), ("pinv", [False, True]))
)
def test_jax_implicit_derivatives_smoke(pinv, complex_values):
    test_jax_implicit_derivatives(pinv, complex_values)
