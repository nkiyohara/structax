"""Selection closures, low-rank algebra and stable norms on all three backends."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array
from support.cases import representative_cases

import structax as stx


def answer(query, expected, *, form=0, rtol=2e-11, atol=2e-11):
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=form))
    result = plan.results(query)
    assert result.ok, (result, plan.explain())
    np.testing.assert_allclose(to_host_array(result.value), expected, rtol=rtol, atol=atol)
    return plan


def test_distinct_promise_is_runtime_checked(float64_backend):
    xp = float64_backend.array
    r = stx.selection(xp([4, 1, 3]), 6, distinct=True)
    d = np.arange(1.0, 7.0)
    query = stx.diagonal(r @ stx.diag(xp(d)) @ r.H)
    plan = answer(query, d[[4, 1, 3]])
    assert "select_diagonal" in plan.explain()
    bad = stx.selection(xp([4, 1, 4]), 6, distinct=True)
    result = plan.results(stx.diagonal(bad @ stx.diag(xp(d)) @ bad.H))
    assert result.status == stx.Status.VIOLATED
    assert np.isnan(to_host_array(result.value)).all()
    repeated = stx.selection(xp([4, 1, 4]), 6)
    reference = np.eye(6)[[4, 1, 4]] @ np.diag(d) @ np.eye(6)[[4, 1, 4]].T
    answer(stx.linalg.dense_entries(repeated @ stx.diag(xp(d)) @ repeated.H), reference, form=9)


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["banded", "toeplitz", "block_banded", "semiseparable"])
def test_contiguous_structured_closures(float64_backend, kind):
    xp = float64_backend.array
    n = 8
    d = np.arange(1.0, n + 1)
    off = np.arange(1.0, n)
    if kind == "banded":
        operator = stx.banded((xp(d), xp(off)), (0, 1)).H
        reference = (np.diag(d) + np.diag(off, 1)).T
    elif kind == "toeplitz":
        column = np.arange(1.0, n + 1)
        operator = stx.toeplitz(xp(column))
        reference = column[np.abs(np.arange(n)[:, None] - np.arange(n))]
    elif kind == "block_banded":
        bands = np.arange(1.0, 17).reshape(4, 2, 2)
        operator = stx.structures.block_banded((xp(bands),), (0,))
        reference = np.zeros((n, n))
        for i, b in enumerate(bands):
            reference[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = b
    else:
        u = np.arange(1.0, n + 1)[:, None] / n
        v = np.ones((n, 1))
        transitions = np.full((n - 1, 1), 0.7)
        operator = stx.structures.semiseparable(xp(d), xp(u), xp(v), transitions=xp(transitions))
        reference = np.diag(d)
        for i in range(n):
            for j in range(i):
                reference[i, j] = reference[j, i] = u[i, 0] * 0.7 ** (i - j)
    r = stx.selection(slice(2, 6), n)
    query = stx.norm(r @ operator @ r.H)
    plan = answer(
        query, np.linalg.norm(reference[2:6, 2:6]), form=0 if kind != "semiseparable" else 16
    )
    assert "select_contiguous" in plan.explain()
    wrong = replace(r, indices=xp([1, 3, 4, 5]))
    assert (
        stx.results(
            stx.norm(wrong @ operator @ wrong.H), limits=stx.Limits(max_dense_entries=16)
        ).status
        == stx.Status.VIOLATED
    )


def test_semiseparable_range_apply_uses_contiguous_slice(float64_backend):
    xp = float64_backend.array
    n = 12
    diagonal = np.arange(1.0, n + 1)
    u = diagonal[:, None] / n
    transitions = np.linspace(0.25, 0.75, n - 1)[:, None]
    operator = stx.structures.semiseparable(
        xp(diagonal), xp(u), xp(np.ones_like(u)), transitions=xp(transitions)
    )
    selection = stx.selection(range(3, 6), n)
    x = np.array([1.0, -2.0, 3.0])
    lower = np.zeros((3, 3))
    lower[1, 0] = u[4, 0] * transitions[3, 0]
    lower[2, 0] = u[5, 0] * np.prod(transitions[3:5, 0])
    lower[2, 1] = u[5, 0] * transitions[4, 0]
    expected = (np.diag(diagonal[3:6]) + lower + lower.T) @ x

    plan = answer(stx.apply(selection @ operator @ selection.H, xp(x)), expected)
    assert "select_contiguous" in plan.explain(brief=True)


def test_selection_distribution_and_lowrank(float64_backend):
    xp = float64_backend.array
    rng = np.random.default_rng(31)
    u, v = rng.normal(size=(12, 2)), rng.normal(size=(10, 2))
    c = np.array([[2.0, 0.3], [-0.4, 1.0]])
    left = stx.selection(xp([1, 3, 4, 8, 9]), 12)
    right = stx.selection(xp([2, 5, 7, 8]), 10)
    low = stx.dense(xp(u)) @ stx.dense(xp(c)) @ stx.dense(xp(v)).H
    selected = left @ low @ right.H
    reference = (u @ c @ v.T)[[1, 3, 4, 8, 9]][:, [2, 5, 7, 8]]
    plan = answer(stx.svdvals(selected), np.linalg.svd(reference, compute_uv=False), form=10)
    assert "thin_lowrank_svd" in plan.explain()
    other = stx.low_rank(xp(u), xp(v))
    query = stx.norm(left @ (2 * low - 0.4 * other) @ right.H)
    expected = (2 * u @ c @ v.T - 0.4 * u @ v.T)[[1, 3, 4, 8, 9]][:, [2, 5, 7, 8]]
    answer(query, np.linalg.norm(expected), form=20)


@pytest.mark.slow
@pytest.mark.parametrize("complex_values", [False, True])
def test_thin_lowrank_spectral_queries(float64_backend, complex_values):
    xp = float64_backend.array
    rng = np.random.default_rng(64)
    u, v = rng.normal(size=(13, 3)), rng.normal(size=(11, 3))
    c = rng.normal(size=(3, 3))
    if complex_values:
        u, v, c = u + 0.3j * u[::-1], v + 0.2j * v[::-1], c + 0.1j * c.T
    a = stx.dense(xp(u)) @ stx.dense(xp(c)) @ stx.dense(xp(v)).H
    reference = u @ c @ v.conj().T
    y, x = rng.normal(size=(13, 2)), rng.normal(size=(11, 2))
    pinv = np.linalg.pinv(reference, rcond=1e-12)
    queries = [
        (stx.svdvals(a), np.linalg.svd(reference, compute_uv=False)),
        (stx.lstsq(a, xp(y), rtol=1e-12), pinv @ y),
        (stx.pinv(a, rtol=1e-12) @ xp(y), pinv @ y),
        (stx.linalg.null_space(a, rtol=1e-12) @ xp(x), (np.eye(11) - pinv @ reference) @ x),
        (stx.norm(a), np.linalg.norm(reference)),
        (stx.norm(a, ord=2), np.linalg.norm(reference, ord=2)),
    ]
    for query, expected in queries:
        plan = answer(query, expected, form=39)
        assert "thin_lowrank_svd" in plan.explain()
        assert all(
            tuple(map(int, ins.outputs[0].shape)) != (13, 11)
            for ins in plan._program.body
            if ins.outputs
        )


def test_lowrank_concatenation(float64_backend):
    xp = float64_backend.array
    rng = np.random.default_rng(65)
    u, v = rng.normal(size=(14, 3)), rng.normal(size=(12, 3))
    a = stx.low_rank(xp(u[:, :1]), xp(v[:, :1])) - 0.7 * stx.low_rank(xp(u[:, 1:]), xp(v[:, 1:]))
    reference = u[:, :1] @ v[:, :1].T - 0.7 * u[:, 1:] @ v[:, 1:].T
    plan = answer(stx.svdvals(a), np.linalg.svd(reference, compute_uv=False), form=42)
    assert "concat_lowrank" in plan.explain()


@pytest.mark.parametrize("scaled", [False, True])
def test_ridge_and_right_diagonal_lstsq(float64_backend, scaled):
    xp = float64_backend.array
    rng = np.random.default_rng(70)
    a = rng.normal(size=(9, 4))
    d = np.arange(1.0, 5.0)
    operator = stx.dense(xp(a), stx.properties.full_column_rank)
    if scaled:
        operator = operator @ stx.diag(xp(d), stx.invertible)
        reference, y, form = a @ np.diag(d), rng.normal(size=9), 0
        rule = "lstsq_right_diagonal"
    else:
        operator = stx.block([[operator], [stx.diag(xp(d))]])
        reference, y, form = np.vstack((a, np.diag(d))), rng.normal(size=13), 16
        rule = "lstsq_ridge"
    plan = answer(
        stx.lstsq(operator, xp(y)), np.linalg.lstsq(reference, y, rcond=None)[0], form=form
    )
    assert rule in plan.explain()


@pytest.mark.parametrize("complex_values", [False, True])
def test_qr_root(float64_backend, complex_values):
    xp = float64_backend.array
    rng = np.random.default_rng(72)
    u = rng.normal(size=(8, 2))
    if complex_values:
        u = u + 0.3j * u[::-1]
    d = np.linspace(0.5, 1.0, 8)
    a = stx.diag(xp(d), stx.positive_definite) + stx.low_rank(xp(u))
    query = stx.linalg.sqrt_factor(a, method=stx.methods.QRCholesky())
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=64))
    result = plan.results(query)
    assert result.ok and "qr_lowrank_sqrt_factor" in plan.explain()
    assert plan.exact and plan.methods == (stx.methods.QRCholesky,)
    root = to_host_array(result.value)
    np.testing.assert_allclose(root @ root.conj().T, np.diag(d) + u @ u.conj().T, atol=2e-14)
    assert not any(ins.op == "cholesky" for ins in plan._program.body)
    with pytest.raises(stx.PlanningError):
        stx.plan(query, limits=stx.Limits(max_dense_entries=63))


def test_qr_root_ill_conditioned(float64_backend):
    xp = float64_backend.array
    # Singular values of the stacked root are 1 and 1e-6. Forming its Gram
    # first loses relative information in the small eigenvalue.
    u = np.array([[1.0], [1.0]]) / np.sqrt(2)
    d = np.full(2, 1e-12)
    a = stx.diag(xp(d), stx.positive_definite) + stx.low_rank(xp(u))
    result = stx.results(
        stx.linalg.sqrt_factor(a, method=stx.methods.QRCholesky()),
        limits=stx.Limits(max_dense_entries=4),
    )
    assert result.ok
    root = to_host_array(result.value)
    cholesky = np.linalg.cholesky(u @ u.T + np.diag(d))
    expected = np.sqrt(1e-12)
    qr_error = abs(np.linalg.svd(root, compute_uv=False)[-1] / expected - 1)
    chol_error = abs(np.linalg.svd(cholesky, compute_uv=False)[-1] / expected - 1)
    assert qr_error < 1e-8 and qr_error < chol_error / 10


@pytest.mark.parametrize(
    "kind",
    [
        "dense",
        "diagonal",
        "triangular",
        "banded",
        "toeplitz",
        "circulant",
        "permutation",
        "selection",
        "fourier",
        "kron",
        "block_diag",
        "block",
        "sparse",
        "scaled",
    ],
)
def test_structural_frobenius_norm(float64_backend, kind):
    xp = float64_backend.array
    a = np.array([[1.0 + 2j, 3.0], [-2j, 4.0]])
    if kind == "dense":
        operator, reference = stx.dense(xp(a)), a
    elif kind == "diagonal":
        operator, reference = stx.diag(xp(a[0])), np.diag(a[0])
    elif kind == "triangular":
        operator, reference = stx.triangular(xp(a), unit=True), np.tril(a, -1) + np.eye(2)
    elif kind == "banded":
        operator, reference = stx.banded((xp(a.diagonal()), xp(a[:1, 1])), (0, 1)), np.triu(a)
    elif kind == "toeplitz":
        operator, reference = (
            stx.toeplitz(xp([1.0, 2.0]), row=xp([1.0, 3.0])),
            np.array([[1.0, 3.0], [2.0, 1.0]]),
        )
    elif kind == "circulant":
        operator, reference = stx.circulant(xp([1.0, 2.0])), np.array([[1.0, 2.0], [2.0, 1.0]])
    elif kind == "permutation":
        operator, reference = stx.permutation(xp([1, 0])), np.eye(2)[[1, 0]]
    elif kind == "selection":
        operator, reference = stx.selection(xp([2, 0, 2]), 4), np.eye(4)[[2, 0, 2]]
    elif kind == "fourier":
        operator, reference = stx.structures.dft(3), np.fft.fft(np.eye(3), axis=0, norm="ortho")
    elif kind == "kron":
        operator, reference = stx.kron(stx.dense(xp(a)), stx.dense(xp(a))), np.kron(a, a)
    elif kind == "block_diag":
        operator = stx.block_diag(stx.dense(xp(a)), stx.dense(xp(a)))
        reference = np.kron(np.eye(2), a)
    elif kind == "block":
        operator, reference = stx.block([[stx.dense(xp(a)), stx.dense(xp(a))]]), np.hstack((a, a))
    elif kind == "sparse":
        operator = stx.sparsity.static_sparse(
            xp([3.0, -1.0, 4.0, -4.0, 5.0]), (0, 0, 1, 1, 2), (1, 1, 0, 0, 2), (3, 3)
        )
        reference = np.array([[0.0, 2.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 5.0]])
    else:
        operator, reference = (-2 + 3j) * stx.dense(xp(a)), (-2 + 3j) * a
    answer(stx.norm(operator), np.linalg.norm(reference))
    answer(stx.norm(operator.H), np.linalg.norm(reference))


def test_norm_large_and_tiny_entries(float64_backend):
    xp = float64_backend.array
    for scale in (1e200, 1e-200):
        a = np.array([[3.0, 0.0], [0.0, 4.0]]) * scale
        result = stx.results(stx.norm(stx.dense(xp(a))))
        assert result.ok
        np.testing.assert_allclose(to_host_array(result.value) / scale, 5.0, atol=1e-14)
    with pytest.raises(ValueError, match="supports only"):
        stx.norm(stx.identity(2), ord=1)


def test_norm_limits_and_empty(float64_backend):
    xp = float64_backend.array
    a = stx.dense(xp(np.ones((4, 4)))) + stx.diag(xp(np.ones(4)))
    expected = np.linalg.norm(np.ones((4, 4)) + np.eye(4))
    for operator in (a, stx.einsum("ij->i|j", a)):
        query = stx.norm(operator)
        plan = answer(query, expected)
        assert "norm_by_actions" in plan.explain(brief=True)
        with pytest.raises(stx.PlanningError, match="limit"):
            stx.plan(query, limits=stx.Limits(max_dense_entries=0, max_column_loops=0))
        formed = stx.plan(query, limits=stx.Limits(max_dense_entries=16, max_column_loops=0))
        np.testing.assert_allclose(to_host_array(formed(query)), expected)
    answer(stx.norm(stx.dense(xp(np.empty((0, 3))))), 0.0)
    answer(stx.norm(stx.selection(xp(np.array([], dtype=int)), 0, distinct=True)), 0.0)


def test_psd_zero_mask_values_and_checks(float64_backend):
    xp = float64_backend.array
    a = np.arange(1.0, 13.0).reshape(4, 3) / 12
    w = np.array([0.0, 2.0, 0.0, 3.0])
    A = stx.dense(xp(a))
    operator = A.H @ stx.diag(xp(w), stx.positive_semidefinite) @ A
    answer(operator @ xp(np.ones(3)), a.T @ np.diag(w) @ a @ np.ones(3))
    bad = A.H @ stx.diag(xp([0.0, -2.0, 0.0, 3.0]), stx.positive_semidefinite) @ A
    result = stx.results(bad @ xp(np.ones(3)))
    assert result.status == stx.Status.VIOLATED


def test_psd_zero_mask_analytic_jax_derivatives():
    a = jnp.arange(1.0, 13.0).reshape(4, 3) / 12
    w, dw = jnp.array([0.0, 2.0, 0.0, 3.0]), jnp.array([1.0, -1.0, 2.0, 0.0])

    def f(w):
        A = stx.dense(a)
        K = stx.identity(3) + A.H @ stx.diag(w, stx.positive_semidefinite) @ A
        return stx.compute(stx.logdet(K), limits=stx.Limits(max_dense_entries=9))

    def reference(w):
        return jnp.linalg.slogdet(jnp.eye(3) + a.T @ (w[:, None] * a))[1]

    np.testing.assert_allclose(jax.grad(f)(w), jax.grad(reference)(w), atol=2e-12)
    np.testing.assert_allclose(jax.jvp(f, (w,), (dw,)), jax.jvp(reference, (w,), (dw,)), atol=2e-12)


def test_norm_analytic_jax_derivatives():
    u = jnp.arange(1.0, 13.0).reshape(6, 2) / 12
    v = jnp.arange(1.0, 11.0).reshape(5, 2) / 10

    def f(u):
        return stx.compute(stx.norm(stx.low_rank(u, v)))

    def ref(u):
        return jnp.linalg.norm(u @ v.T)

    np.testing.assert_allclose(jax.grad(f)(u), jax.grad(ref)(u), atol=1e-12)
    np.testing.assert_allclose(jax.jvp(f, (u,), (u / 2,)), jax.jvp(ref, (u,), (u / 2,)), atol=1e-12)


@pytest.mark.torch
def test_psd_zero_mask_torch_derivatives():
    torch = pytest.importorskip("torch")
    a = torch.arange(1.0, 13.0, dtype=torch.float64).reshape(4, 3) / 12
    w = torch.tensor([0.0, 2.0, 0.0, 3.0], dtype=torch.float64, requires_grad=True)
    dw = torch.tensor([1.0, -1.0, 2.0, 0.0], dtype=torch.float64)

    def f(w):
        A = stx.dense(a)
        K = stx.identity(3) + A.H @ stx.diag(w, stx.positive_semidefinite) @ A
        return stx.compute(stx.logdet(K), limits=stx.Limits(max_dense_entries=9))

    def reference(w):
        return torch.linalg.slogdet(torch.eye(3, dtype=w.dtype) + a.T @ (w[:, None] * a))[1]

    actual = torch.autograd.grad(f(w), w)[0]
    expected = torch.autograd.grad(reference(w), w)[0]
    torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)
    actual_pair = torch.func.jvp(f, (w,), (dw,))
    expected_pair = torch.func.jvp(reference, (w,), (dw,))
    for actual, expected in zip(actual_pair, expected_pair, strict=True):
        torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)


def test_psd_sampling_zero_masks_have_finite_derivatives():
    a = jnp.arange(1.0, 13.0).reshape(3, 4) / 12
    w = jnp.array([0.0, 2.0, 0.0, 3.0])
    key = jax.random.key(42)

    def f(w):
        A = stx.dense(a)
        K = A @ stx.diag(w, stx.positive_semidefinite) @ A.H
        return stx.compute(stx.sample(K, key), limits=stx.Limits(max_dense_entries=0)).sum()

    assert np.isfinite(f(w))
    assert np.isfinite(jax.grad(f)(w)).all()
    assert np.isfinite(jax.jvp(f, (w,), (jnp.ones_like(w),))[1])


def test_qr_root_general_core(float64_backend):
    xp = float64_backend.array
    u = np.arange(1.0, 17.0).reshape(8, 2) / 16
    c = np.array([[2.0, 0.2], [0.2, 1.0]])
    U = stx.dense(xp(u))
    operator = 0.3 * stx.identity(8) + U @ stx.dense(xp(c), stx.positive_definite) @ U.H
    query = stx.linalg.sqrt_factor(operator, method=stx.methods.QRCholesky())
    result = stx.results(query, limits=stx.Limits(max_dense_entries=64))
    assert result.ok
    r = to_host_array(result.value)
    np.testing.assert_allclose(r @ r.T, 0.3 * np.eye(8) + u @ c @ u.T, atol=2e-14)


def test_spectral_norm_analytic_derivatives():
    a = jnp.array([[3.0, 0.2], [-0.3, 1.0], [0.1, 0.4]])

    def f(a):
        return stx.compute(stx.norm(stx.dense(a), ord=2))

    def reference(a):
        return jnp.linalg.svd(a, compute_uv=False)[0]

    np.testing.assert_allclose(jax.grad(f)(a), jax.grad(reference)(a), atol=2e-12)
    np.testing.assert_allclose(
        jax.jvp(f, (a,), (a / 2,)), jax.jvp(reference, (a,), (a / 2,)), atol=2e-12
    )


def test_thin_core_respects_formation_limit(float64_backend):
    xp = float64_backend.array
    u = np.arange(1.0, 17.0).reshape(8, 2)
    a = stx.low_rank(xp(u))
    with pytest.raises(stx.PlanningError):
        stx.plan(stx.svdvals(a), limits=stx.Limits(max_dense_entries=3))
    answer(stx.svdvals(a), np.linalg.svd(u @ u.T, compute_uv=False), form=4)


def test_kronecker_norm_rescales_intermediate_products(float64_backend):
    xp = float64_backend.array
    factors = [stx.diag(xp([scale])) for scale in (1e200, 1e200, 1e-200)]
    product = stx.kron(*factors)
    cases = (
        (product, "norm_kronecker"),
        (stx.einsum("ij->i|j", product), "norm_kronecker"),
        (stx.einsum("ia,jb,kc->ijk|abc", *factors), "norm_tensor_network"),
    )
    for operator, rule in cases:
        query = stx.norm(operator)
        for limit in (0, 1):
            plan = stx.plan(query, limits=stx.Limits(max_dense_entries=limit))
            assert rule in plan.explain(brief=True)
            result = plan.results(query)
            assert result.ok
            np.testing.assert_allclose(to_host_array(result.value) / 1e200, 1.0, atol=2e-14)


def test_retained_qr_factor_serves_solves(float64_backend):
    xp = float64_backend.array
    u = np.arange(1.0, 13.0).reshape(6, 2) / 12
    a = stx.diag(xp(np.ones(6)), stx.positive_definite) + stx.low_rank(xp(u))
    retained = stx.factor(
        a,
        for_queries=lambda K: stx.linalg.sqrt_factor(K, method=stx.methods.QRCholesky()),
        limits=stx.Limits(max_dense_entries=36),
    )
    assert retained.status == stx.Status.OK
    query = stx.solve(retained, xp(np.ones(6)))
    answer(query, np.linalg.solve(np.eye(6) + u @ u.T, np.ones(6)))


def test_scalar_ridge(float64_backend):
    xp = float64_backend.array
    a = np.arange(1.0, 13.0).reshape(6, 2) / 12
    design = stx.block([[stx.dense(xp(a))], [0.5 * stx.identity(2)]])
    y = np.arange(1.0, 9.0) / 8
    answer(
        stx.lstsq(design, xp(y)),
        np.linalg.lstsq(np.vstack((a, 0.5 * np.eye(2))), y, rcond=None)[0],
        form=4,
    )


def test_norm_validates_index_promises(float64_backend):
    xp = float64_backend.array
    for operator in (
        stx.selection(xp([1, 1]), 3, distinct=True),
        stx.selection(xp([0, 3]), 3),
        stx.permutation(xp([1, 1])),
    ):
        result = stx.results(stx.norm(operator), limits=stx.Limits(max_dense_entries=0))
        assert result.status == stx.Status.VIOLATED


def test_lane_rules_have_declared_proofs():
    from pathlib import Path

    from structax.families.low_rank import lowrank
    from structax.families.selection import laws as selection
    from structax.generic import norms
    from structax.interop.lean import theorems

    declared = theorems(lean_root=Path(__file__).resolve().parents[2] / "lean")
    assert all(rule.proof in declared for rule in selection.rules + lowrank.rules + norms.rules)


@pytest.mark.parametrize("identity_base", [False, True])
@pytest.mark.parametrize("dynamic", [False, True])
def test_qr_root_positive_term_weights(float64_backend, identity_base, dynamic):
    xp = float64_backend.array
    u = np.arange(1.0, 17.0).reshape(8, 2) / 16
    d = np.linspace(0.4, 0.8, 8)
    base = stx.identity(8) if identity_base else stx.diag(xp(d), stx.positive_definite)
    update = stx.low_rank(xp(u))
    w1, w2 = (xp(0.7), xp(1.3)) if dynamic else (0.7, 1.3)
    query = stx.linalg.sqrt_factor(update * w1 + base * w2, method=stx.methods.QRCholesky())
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=64))
    result = plan.results(query)
    assert result.ok
    r = to_host_array(result.value)
    expected = 0.7 * u @ u.T + 1.3 * (np.eye(8) if identity_base else np.diag(d))
    np.testing.assert_allclose(r @ r.T, expected, atol=3e-14)
    assert "qr_lowrank_sqrt_factor" in plan.explain()
    if dynamic:
        for bad in (-0.7, 0.0, np.nan):
            q = stx.linalg.sqrt_factor(
                update * xp(bad) + base * w2, method=stx.methods.QRCholesky()
            )
            assert plan.results(q).status == stx.Status.VIOLATED


def test_qr_root_dynamic_weight_derivatives():
    u = jnp.arange(1.0, 13.0).reshape(6, 2) / 12

    def f(w):
        a = stx.low_rank(u) * w[0] + stx.identity(6) * w[1]
        r = stx.compute(
            stx.linalg.sqrt_factor(a, method=stx.methods.QRCholesky()),
            limits=stx.Limits(max_dense_entries=36),
        )
        return jnp.sum(r * r)

    w = jnp.array([0.7, 1.3])
    expected = jnp.array([jnp.sum(u * u), 6.0])
    np.testing.assert_allclose(jax.grad(f)(w), expected, atol=3e-13)
    np.testing.assert_allclose(jax.jvp(f, (w,), (jnp.ones(2),))[1], expected.sum(), atol=3e-13)


def test_dense_norm_large_entry_derivatives():
    a = jnp.array([[3e200, 0.0], [0.0, 4e200]])

    def f(a):
        return stx.compute(stx.norm(stx.dense(a)))

    np.testing.assert_allclose(jax.grad(f)(a), np.array([[0.6, 0.0], [0.0, 0.8]]), atol=1e-14)


def test_selection_contractions_do_not_drop_mismatched_promises(float64_backend):
    xp = float64_backend.array
    indices = xp([1, 1, 2])
    promised = stx.selection(indices, 4, distinct=True)
    plain = stx.selection(indices, 4)
    for a in (promised.H @ plain, plain.H @ promised, plain @ promised.H, promised @ plain.H):
        result = stx.results(stx.diagonal(a), limits=stx.Limits(max_dense_entries=0))
        assert result.status == stx.Status.VIOLATED


def test_qr_root_zero_mask_analytic_jax_derivatives():
    u = jnp.arange(1.0, 13.0).reshape(4, 3) / 12
    w = jnp.array([0.0, 2.0, 0.0])

    def f(w):
        U = stx.dense(u)
        a = stx.identity(4) + U @ stx.diag(w, stx.positive_semidefinite) @ U.H
        r = stx.compute(
            stx.linalg.sqrt_factor(a, method=stx.methods.QRCholesky()),
            limits=stx.Limits(max_dense_entries=16),
        )
        return jnp.sum(r)

    def reference(w):
        return jnp.linalg.cholesky(jnp.eye(4) + u @ (w[:, None] * u.T)).sum()

    expected = jax.grad(reference)(w)
    np.testing.assert_allclose(f(w), reference(w), atol=3e-13)
    np.testing.assert_allclose(jax.grad(f)(w), expected, atol=3e-13)
    np.testing.assert_allclose(jax.jvp(f, (w,), (jnp.ones(3),))[1], expected.sum(), atol=3e-13)


@pytest.mark.torch
def test_qr_root_zero_mask_analytic_torch_derivatives():
    torch = pytest.importorskip("torch")
    u = torch.arange(1.0, 13.0, dtype=torch.float64).reshape(4, 3) / 12
    w = torch.tensor([0.0, 2.0, 0.0], dtype=torch.float64, requires_grad=True)

    def f(w):
        U = stx.dense(u)
        a = stx.identity(4) + U @ stx.diag(w, stx.positive_semidefinite) @ U.H
        r = stx.compute(
            stx.linalg.sqrt_factor(a, method=stx.methods.QRCholesky()),
            limits=stx.Limits(max_dense_entries=16),
        )
        return torch.sum(r)

    def reference(w):
        return torch.linalg.cholesky(torch.eye(4, dtype=w.dtype) + u @ (w[:, None] * u.T)).sum()

    expected = torch.autograd.grad(reference(w), w)[0]
    torch.testing.assert_close(f(w), reference(w), atol=3e-13, rtol=3e-13)
    torch.testing.assert_close(torch.autograd.grad(f(w), w)[0], expected, atol=3e-13, rtol=3e-13)
    torch.testing.assert_close(
        torch.func.jvp(f, (w,), (torch.ones_like(w),))[1], expected.sum(), atol=3e-13, rtol=3e-13
    )


def test_qr_root_allows_semidefinite_diagonal_base(float64_backend):
    xp = float64_backend.array
    u = np.array([[1.0], [0.2], [-0.3]])
    d = np.array([0.0, 1.0, 2.0])
    a = stx.diag(xp(d), stx.positive_semidefinite) + stx.low_rank(xp(u))
    result = stx.results(
        stx.linalg.sqrt_factor(a, method=stx.methods.QRCholesky()),
        limits=stx.Limits(max_dense_entries=9),
    )
    assert result.ok
    root = to_host_array(result.value)
    np.testing.assert_allclose(root @ root.T, np.diag(d) + u @ u.T, atol=2e-14)


@pytest.mark.parametrize(
    *representative_cases(("kind", ["banded", "toeplitz", "block_banded", "semiseparable"]))
)
def test_contiguous_structured_closures_smoke(float64_backend, kind):
    test_contiguous_structured_closures(float64_backend, kind)


@pytest.mark.parametrize(*representative_cases(("complex_values", [False, True])))
def test_thin_lowrank_spectral_queries_smoke(float64_backend, complex_values):
    test_thin_lowrank_spectral_queries(float64_backend, complex_values)
