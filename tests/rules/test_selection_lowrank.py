"""Selection closures, low-rank algebra and stable norms on all three backends."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases

import structax as sx

jax.config.update("jax_enable_x64", True)


@pytest.fixture(params=["numpy", "jax", "torch"])
def backend(request):
    name = request.param
    if name == "torch":
        torch = pytest.importorskip("torch")

        previous_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)

        def convert(x):
            return torch.as_tensor(np.array(x, copy=True))
    else:
        convert = np.asarray if name == "numpy" else jnp.asarray
    with sx.use_backend(name):
        yield name, convert
    if name == "torch":
        torch.set_default_dtype(previous_dtype)


def arr(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def answer(query, expected, *, form=0, rtol=2e-11, atol=2e-11):
    plan = sx.plan(query, limits=sx.Limits(form=form))
    result = plan(query)
    assert result.ok, (result, plan.explain())
    np.testing.assert_allclose(arr(result.value), expected, rtol=rtol, atol=atol)
    return plan


def test_distinct_promise_is_runtime_checked(backend):
    _, xp = backend
    r = sx.select(xp([4, 1, 3]), 6, distinct=True)
    d = np.arange(1.0, 7.0)
    query = sx.diagonal(r @ sx.diag(xp(d)) @ r.H)
    plan = answer(query, d[[4, 1, 3]])
    assert "select_diagonal" in plan.explain()
    bad = sx.select(xp([4, 1, 4]), 6, distinct=True)
    result = plan(sx.diagonal(bad @ sx.diag(xp(d)) @ bad.H))
    assert result.status == sx.Status.VIOLATED
    assert np.isnan(arr(result.value)).all()
    repeated = sx.select(xp([4, 1, 4]), 6)
    reference = np.eye(6)[[4, 1, 4]] @ np.diag(d) @ np.eye(6)[[4, 1, 4]].T
    answer(sx.matrix(repeated @ sx.diag(xp(d)) @ repeated.H), reference, form=9)


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["banded", "toeplitz", "block_banded", "semiseparable"])
def test_contiguous_structured_closures(backend, kind):
    _, xp = backend
    n = 8
    d = np.arange(1.0, n + 1)
    off = np.arange(1.0, n)
    if kind == "banded":
        operator = sx.banded((xp(d), xp(off)), (0, 1)).H
        reference = (np.diag(d) + np.diag(off, 1)).T
    elif kind == "toeplitz":
        column = np.arange(1.0, n + 1)
        operator = sx.toeplitz(xp(column))
        reference = column[np.abs(np.arange(n)[:, None] - np.arange(n))]
    elif kind == "block_banded":
        bands = np.arange(1.0, 17).reshape(4, 2, 2)
        operator = sx.block_banded((xp(bands),), (0,))
        reference = np.zeros((n, n))
        for i, b in enumerate(bands):
            reference[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = b
    else:
        u = np.arange(1.0, n + 1)[:, None] / n
        v = np.ones((n, 1))
        transitions = np.full((n - 1, 1), 0.7)
        operator = sx.semiseparable(xp(d), xp(u), xp(v), xp(transitions))
        reference = np.diag(d)
        for i in range(n):
            for j in range(i):
                reference[i, j] = reference[j, i] = u[i, 0] * 0.7 ** (i - j)
    r = sx.select(slice(2, 6), n)
    query = sx.norm(r @ operator @ r.H)
    plan = answer(
        query, np.linalg.norm(reference[2:6, 2:6]), form=0 if kind != "semiseparable" else 16
    )
    assert "select_contiguous" in plan.explain()
    wrong = replace(r, indices=xp([1, 3, 4, 5]))
    assert (
        sx.compute(sx.norm(wrong @ operator @ wrong.H), limits=sx.Limits(form=16)).status
        == sx.Status.VIOLATED
    )


def test_selection_distribution_and_lowrank(backend):
    _, xp = backend
    rng = np.random.default_rng(31)
    u, v = rng.normal(size=(12, 2)), rng.normal(size=(10, 2))
    c = np.array([[2.0, 0.3], [-0.4, 1.0]])
    left = sx.select(xp([1, 3, 4, 8, 9]), 12)
    right = sx.select(xp([2, 5, 7, 8]), 10)
    low = sx.dense(xp(u)) @ sx.dense(xp(c)) @ sx.dense(xp(v)).H
    selected = left @ low @ right.H
    reference = (u @ c @ v.T)[[1, 3, 4, 8, 9]][:, [2, 5, 7, 8]]
    plan = answer(sx.svdvals(selected), np.linalg.svd(reference, compute_uv=False), form=10)
    assert "thin_lowrank_svd" in plan.explain()
    other = sx.low_rank(xp(u), xp(v))
    query = sx.norm(left @ (2 * low - 0.4 * other) @ right.H)
    expected = (2 * u @ c @ v.T - 0.4 * u @ v.T)[[1, 3, 4, 8, 9]][:, [2, 5, 7, 8]]
    answer(query, np.linalg.norm(expected), form=20)


@pytest.mark.slow
@pytest.mark.parametrize("complex_values", [False, True])
def test_thin_lowrank_spectral_queries(backend, complex_values):
    _, xp = backend
    rng = np.random.default_rng(64)
    u, v = rng.normal(size=(13, 3)), rng.normal(size=(11, 3))
    c = rng.normal(size=(3, 3))
    if complex_values:
        u, v, c = u + 0.3j * u[::-1], v + 0.2j * v[::-1], c + 0.1j * c.T
    a = sx.dense(xp(u)) @ sx.dense(xp(c)) @ sx.dense(xp(v)).H
    reference = u @ c @ v.conj().T
    y, x = rng.normal(size=(13, 2)), rng.normal(size=(11, 2))
    pinv = np.linalg.pinv(reference, rcond=1e-12)
    queries = [
        (sx.svdvals(a), np.linalg.svd(reference, compute_uv=False)),
        (sx.lstsq(a, xp(y), rtol=1e-12), pinv @ y),
        (sx.pinv(a, rtol=1e-12) @ xp(y), pinv @ y),
        (sx.null_space(a, rtol=1e-12) @ xp(x), (np.eye(11) - pinv @ reference) @ x),
        (sx.norm(a), np.linalg.norm(reference)),
        (sx.norm(a, ord=2), np.linalg.norm(reference, ord=2)),
    ]
    for query, expected in queries:
        plan = answer(query, expected, form=39)
        assert "thin_lowrank_svd" in plan.explain()
        assert all(
            tuple(map(int, ins.outputs[0].shape)) != (13, 11)
            for ins in plan.program.body
            if ins.outputs
        )


def test_lowrank_concatenation(backend):
    _, xp = backend
    rng = np.random.default_rng(65)
    u, v = rng.normal(size=(14, 3)), rng.normal(size=(12, 3))
    a = sx.low_rank(xp(u[:, :1]), xp(v[:, :1])) - 0.7 * sx.low_rank(xp(u[:, 1:]), xp(v[:, 1:]))
    reference = u[:, :1] @ v[:, :1].T - 0.7 * u[:, 1:] @ v[:, 1:].T
    plan = answer(sx.svdvals(a), np.linalg.svd(reference, compute_uv=False), form=42)
    assert "concat_lowrank" in plan.explain()


@pytest.mark.parametrize("scaled", [False, True])
def test_ridge_and_right_diagonal_lstsq(backend, scaled):
    _, xp = backend
    rng = np.random.default_rng(70)
    a = rng.normal(size=(9, 4))
    d = np.arange(1.0, 5.0)
    operator = sx.dense(xp(a), sx.full_column_rank)
    if scaled:
        operator = operator @ sx.diag(xp(d), sx.invertible)
        reference, y, form = a @ np.diag(d), rng.normal(size=9), 0
        rule = "lstsq_right_diagonal"
    else:
        operator = sx.block([[operator], [sx.diag(xp(d))]])
        reference, y, form = np.vstack((a, np.diag(d))), rng.normal(size=13), 16
        rule = "lstsq_ridge"
    plan = answer(
        sx.lstsq(operator, xp(y)), np.linalg.lstsq(reference, y, rcond=None)[0], form=form
    )
    assert rule in plan.explain()


@pytest.mark.parametrize("complex_values", [False, True])
def test_qr_root(backend, complex_values):
    _, xp = backend
    rng = np.random.default_rng(72)
    u = rng.normal(size=(8, 2))
    if complex_values:
        u = u + 0.3j * u[::-1]
    d = np.linspace(0.5, 1.0, 8)
    a = sx.diag(xp(d), sx.positive_definite) + sx.low_rank(xp(u))
    query = sx.root(a, method=sx.QRCholesky())
    plan = sx.plan(query, limits=sx.Limits(form=64))
    result = plan(query)
    assert result.ok and "qr_lowrank_root" in plan.explain()
    assert plan.exact and plan.methods == (sx.QRCholesky,)
    root = arr(result.value)
    np.testing.assert_allclose(root @ root.conj().T, np.diag(d) + u @ u.conj().T, atol=2e-14)
    assert not any(ins.op == "cholesky" for ins in plan.program.body)
    with pytest.raises(sx.PlanningError):
        sx.plan(query, limits=sx.Limits(form=63))


def test_qr_root_ill_conditioned(backend):
    _, xp = backend
    # Singular values of the stacked root are 1 and 1e-6. Forming its Gram
    # first loses relative information in the small eigenvalue.
    u = np.array([[1.0], [1.0]]) / np.sqrt(2)
    d = np.full(2, 1e-12)
    a = sx.diag(xp(d), sx.positive_definite) + sx.low_rank(xp(u))
    result = sx.compute(sx.root(a, method=sx.QRCholesky()), limits=sx.Limits(form=4))
    assert result.ok
    root = arr(result.value)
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
def test_structural_frobenius_norm(backend, kind):
    _, xp = backend
    a = np.array([[1.0 + 2j, 3.0], [-2j, 4.0]])
    if kind == "dense":
        operator, reference = sx.dense(xp(a)), a
    elif kind == "diagonal":
        operator, reference = sx.diag(xp(a[0])), np.diag(a[0])
    elif kind == "triangular":
        operator, reference = sx.triangular(xp(a), unit=True), np.tril(a, -1) + np.eye(2)
    elif kind == "banded":
        operator, reference = sx.banded((xp(a.diagonal()), xp(a[:1, 1])), (0, 1)), np.triu(a)
    elif kind == "toeplitz":
        operator, reference = (
            sx.toeplitz(xp([1.0, 2.0]), row=xp([1.0, 3.0])),
            np.array([[1.0, 3.0], [2.0, 1.0]]),
        )
    elif kind == "circulant":
        operator, reference = sx.circulant(xp([1.0, 2.0])), np.array([[1.0, 2.0], [2.0, 1.0]])
    elif kind == "permutation":
        operator, reference = sx.permutation(xp([1, 0])), np.eye(2)[[1, 0]]
    elif kind == "selection":
        operator, reference = sx.select(xp([2, 0, 2]), 4), np.eye(4)[[2, 0, 2]]
    elif kind == "fourier":
        operator, reference = sx.fourier(3), np.fft.fft(np.eye(3), axis=0, norm="ortho")
    elif kind == "kron":
        operator, reference = sx.kron(sx.dense(xp(a)), sx.dense(xp(a))), np.kron(a, a)
    elif kind == "block_diag":
        operator = sx.block_diag(sx.dense(xp(a)), sx.dense(xp(a)))
        reference = np.kron(np.eye(2), a)
    elif kind == "block":
        operator, reference = sx.block([[sx.dense(xp(a)), sx.dense(xp(a))]]), np.hstack((a, a))
    elif kind == "sparse":
        operator = sx.static_sparse(
            xp([3.0, -1.0, 4.0, -4.0, 5.0]), (0, 0, 1, 1, 2), (1, 1, 0, 0, 2), (3, 3)
        )
        reference = np.array([[0.0, 2.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 5.0]])
    else:
        operator, reference = (-2 + 3j) * sx.dense(xp(a)), (-2 + 3j) * a
    answer(sx.norm(operator), np.linalg.norm(reference))
    answer(sx.norm(operator.H), np.linalg.norm(reference))


def test_norm_large_and_tiny_entries(backend):
    _, xp = backend
    for scale in (1e200, 1e-200):
        a = np.array([[3.0, 0.0], [0.0, 4.0]]) * scale
        result = sx.compute(sx.norm(sx.dense(xp(a))))
        assert result.ok
        np.testing.assert_allclose(arr(result.value) / scale, 5.0, atol=1e-14)
    with pytest.raises(ValueError, match="supports only"):
        sx.norm(sx.identity(2), ord=1)


def test_norm_limits_and_empty(backend):
    _, xp = backend
    a = sx.dense(xp(np.ones((4, 4)))) + sx.diag(xp(np.ones(4)))
    with pytest.raises(sx.PlanningError):
        sx.plan(sx.norm(a), limits=sx.Limits(form=0))
    answer(sx.norm(a), np.linalg.norm(np.ones((4, 4)) + np.eye(4)), form=16)
    answer(sx.norm(sx.dense(xp(np.empty((0, 3))))), 0.0)
    answer(sx.norm(sx.select(xp(np.array([], dtype=int)), 0, distinct=True)), 0.0)


def test_psd_zero_mask_values_and_checks(backend):
    _, xp = backend
    a = np.arange(1.0, 13.0).reshape(4, 3) / 12
    w = np.array([0.0, 2.0, 0.0, 3.0])
    A = sx.dense(xp(a))
    operator = A.H @ sx.diag(xp(w), sx.positive_semidefinite) @ A
    answer(operator @ xp(np.ones(3)), a.T @ np.diag(w) @ a @ np.ones(3))
    bad = A.H @ sx.diag(xp([0.0, -2.0, 0.0, 3.0]), sx.positive_semidefinite) @ A
    result = sx.compute(bad @ xp(np.ones(3)))
    assert result.status == sx.Status.VIOLATED


def test_psd_zero_mask_analytic_jax_derivatives():
    a = jnp.arange(1.0, 13.0).reshape(4, 3) / 12
    w, dw = jnp.array([0.0, 2.0, 0.0, 3.0]), jnp.array([1.0, -1.0, 2.0, 0.0])

    def f(w):
        A = sx.dense(a)
        K = sx.identity(3) + A.H @ sx.diag(w, sx.positive_semidefinite) @ A
        return sx.compute(sx.logdet(K), limits=sx.Limits(form=9)).value

    def reference(w):
        return jnp.linalg.slogdet(jnp.eye(3) + a.T @ (w[:, None] * a))[1]

    np.testing.assert_allclose(jax.grad(f)(w), jax.grad(reference)(w), atol=2e-12)
    np.testing.assert_allclose(jax.jvp(f, (w,), (dw,)), jax.jvp(reference, (w,), (dw,)), atol=2e-12)


def test_norm_analytic_jax_derivatives():
    u = jnp.arange(1.0, 13.0).reshape(6, 2) / 12
    v = jnp.arange(1.0, 11.0).reshape(5, 2) / 10

    def f(u):
        return sx.compute(sx.norm(sx.low_rank(u, v))).value

    def ref(u):
        return jnp.linalg.norm(u @ v.T)

    np.testing.assert_allclose(jax.grad(f)(u), jax.grad(ref)(u), atol=1e-12)
    np.testing.assert_allclose(jax.jvp(f, (u,), (u / 2,)), jax.jvp(ref, (u,), (u / 2,)), atol=1e-12)


def test_psd_zero_mask_torch_derivatives():
    torch = pytest.importorskip("torch")
    a = torch.arange(1.0, 13.0, dtype=torch.float64).reshape(4, 3) / 12
    w = torch.tensor([0.0, 2.0, 0.0, 3.0], dtype=torch.float64, requires_grad=True)
    dw = torch.tensor([1.0, -1.0, 2.0, 0.0], dtype=torch.float64)

    def f(w):
        A = sx.dense(a)
        K = sx.identity(3) + A.H @ sx.diag(w, sx.positive_semidefinite) @ A
        return sx.compute(sx.logdet(K), limits=sx.Limits(form=9)).value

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
        A = sx.dense(a)
        K = A @ sx.diag(w, sx.positive_semidefinite) @ A.H
        return sx.compute(sx.sample(K, key), limits=sx.Limits(form=0)).value.sum()

    assert np.isfinite(f(w))
    assert np.isfinite(jax.grad(f)(w)).all()
    assert np.isfinite(jax.jvp(f, (w,), (jnp.ones_like(w),))[1])


def test_qr_root_general_core(backend):
    _, xp = backend
    u = np.arange(1.0, 17.0).reshape(8, 2) / 16
    c = np.array([[2.0, 0.2], [0.2, 1.0]])
    U = sx.dense(xp(u))
    operator = 0.3 * sx.identity(8) + U @ sx.dense(xp(c), sx.positive_definite) @ U.H
    query = sx.root(operator, method=sx.QRCholesky())
    result = sx.compute(query, limits=sx.Limits(form=64))
    assert result.ok
    r = arr(result.value)
    np.testing.assert_allclose(r @ r.T, 0.3 * np.eye(8) + u @ c @ u.T, atol=2e-14)


def test_spectral_norm_analytic_derivatives():
    a = jnp.array([[3.0, 0.2], [-0.3, 1.0], [0.1, 0.4]])

    def f(a):
        return sx.compute(sx.norm(sx.dense(a), ord=2)).value

    def reference(a):
        return jnp.linalg.svd(a, compute_uv=False)[0]

    np.testing.assert_allclose(jax.grad(f)(a), jax.grad(reference)(a), atol=2e-12)
    np.testing.assert_allclose(
        jax.jvp(f, (a,), (a / 2,)), jax.jvp(reference, (a,), (a / 2,)), atol=2e-12
    )


def test_thin_core_respects_formation_limit(backend):
    _, xp = backend
    u = np.arange(1.0, 17.0).reshape(8, 2)
    a = sx.low_rank(xp(u))
    with pytest.raises(sx.PlanningError):
        sx.plan(sx.svdvals(a), limits=sx.Limits(form=3))
    answer(sx.svdvals(a), np.linalg.svd(u @ u.T, compute_uv=False), form=4)


def test_kronecker_norm_rescales_intermediate_products(backend):
    _, xp = backend
    factors = [sx.diag(xp([scale])) for scale in (1e200, 1e200, 1e-200)]
    result = sx.compute(sx.norm(sx.kron(*factors)), limits=sx.Limits(form=0))
    assert result.ok
    np.testing.assert_allclose(arr(result.value) / 1e200, 1.0, atol=2e-14)


def test_retained_qr_factor_serves_solves(backend):
    _, xp = backend
    u = np.arange(1.0, 13.0).reshape(6, 2) / 12
    a = sx.diag(xp(np.ones(6)), sx.positive_definite) + sx.low_rank(xp(u))
    retained = sx.factor(
        a, serve=lambda K: sx.root(K, method=sx.QRCholesky()), limits=sx.Limits(form=36)
    )
    assert retained.status == sx.Status.OK
    query = sx.solve(retained, xp(np.ones(6)))
    answer(query, np.linalg.solve(np.eye(6) + u @ u.T, np.ones(6)))


def test_scalar_ridge(backend):
    _, xp = backend
    a = np.arange(1.0, 13.0).reshape(6, 2) / 12
    design = sx.block([[sx.dense(xp(a))], [0.5 * sx.identity(2)]])
    y = np.arange(1.0, 9.0) / 8
    answer(
        sx.lstsq(design, xp(y)),
        np.linalg.lstsq(np.vstack((a, 0.5 * np.eye(2))), y, rcond=None)[0],
        form=4,
    )


def test_norm_validates_index_promises(backend):
    _, xp = backend
    for operator in (
        sx.select(xp([1, 1]), 3, distinct=True),
        sx.select(xp([0, 3]), 3),
        sx.permutation(xp([1, 1])),
    ):
        result = sx.compute(sx.norm(operator), limits=sx.Limits(form=0))
        assert result.status == sx.Status.VIOLATED


def test_lane_rules_have_declared_proofs():
    from pathlib import Path

    from structax.interop.lean import theorems
    from structax.rules import lowrank, norms, selection

    declared = theorems(Path(__file__).resolve().parents[2] / "lean")
    assert all(rule.proof in declared for rule in selection.rules + lowrank.rules + norms.rules)


@pytest.mark.parametrize("identity_base", [False, True])
@pytest.mark.parametrize("dynamic", [False, True])
def test_qr_root_positive_term_weights(backend, identity_base, dynamic):
    _, xp = backend
    u = np.arange(1.0, 17.0).reshape(8, 2) / 16
    d = np.linspace(0.4, 0.8, 8)
    base = sx.identity(8) if identity_base else sx.diag(xp(d), sx.positive_definite)
    update = sx.low_rank(xp(u))
    w1, w2 = (xp(0.7), xp(1.3)) if dynamic else (0.7, 1.3)
    query = sx.root(update * w1 + base * w2, method=sx.QRCholesky())
    plan = sx.plan(query, limits=sx.Limits(form=64))
    result = plan(query)
    assert result.ok
    r = arr(result.value)
    expected = 0.7 * u @ u.T + 1.3 * (np.eye(8) if identity_base else np.diag(d))
    np.testing.assert_allclose(r @ r.T, expected, atol=3e-14)
    assert "qr_lowrank_root" in plan.explain()
    if dynamic:
        for bad in (-0.7, 0.0, np.nan):
            q = sx.root(update * xp(bad) + base * w2, method=sx.QRCholesky())
            assert plan(q).status == sx.Status.VIOLATED


def test_qr_root_dynamic_weight_derivatives():
    u = jnp.arange(1.0, 13.0).reshape(6, 2) / 12

    def f(w):
        a = sx.low_rank(u) * w[0] + sx.identity(6) * w[1]
        r = sx.compute(sx.root(a, method=sx.QRCholesky()), limits=sx.Limits(form=36)).value
        return jnp.sum(r * r)

    w = jnp.array([0.7, 1.3])
    expected = jnp.array([jnp.sum(u * u), 6.0])
    np.testing.assert_allclose(jax.grad(f)(w), expected, atol=3e-13)
    np.testing.assert_allclose(jax.jvp(f, (w,), (jnp.ones(2),))[1], expected.sum(), atol=3e-13)


def test_dense_norm_large_entry_derivatives():
    a = jnp.array([[3e200, 0.0], [0.0, 4e200]])

    def f(a):
        return sx.compute(sx.norm(sx.dense(a))).value

    np.testing.assert_allclose(jax.grad(f)(a), np.array([[0.6, 0.0], [0.0, 0.8]]), atol=1e-14)


def test_selection_contractions_do_not_drop_mismatched_promises(backend):
    _, xp = backend
    indices = xp([1, 1, 2])
    promised = sx.select(indices, 4, distinct=True)
    plain = sx.select(indices, 4)
    for a in (promised.H @ plain, plain.H @ promised, plain @ promised.H, promised @ plain.H):
        result = sx.compute(sx.diagonal(a), limits=sx.Limits(form=0))
        assert result.status == sx.Status.VIOLATED


def test_qr_root_zero_mask_analytic_jax_derivatives():
    u = jnp.arange(1.0, 13.0).reshape(4, 3) / 12
    w = jnp.array([0.0, 2.0, 0.0])

    def f(w):
        U = sx.dense(u)
        a = sx.identity(4) + U @ sx.diag(w, sx.positive_semidefinite) @ U.H
        r = sx.compute(sx.root(a, method=sx.QRCholesky()), limits=sx.Limits(form=16)).value
        return jnp.sum(r)

    def reference(w):
        return jnp.linalg.cholesky(jnp.eye(4) + u @ (w[:, None] * u.T)).sum()

    expected = jax.grad(reference)(w)
    np.testing.assert_allclose(f(w), reference(w), atol=3e-13)
    np.testing.assert_allclose(jax.grad(f)(w), expected, atol=3e-13)
    np.testing.assert_allclose(jax.jvp(f, (w,), (jnp.ones(3),))[1], expected.sum(), atol=3e-13)


def test_qr_root_zero_mask_analytic_torch_derivatives():
    torch = pytest.importorskip("torch")
    u = torch.arange(1.0, 13.0, dtype=torch.float64).reshape(4, 3) / 12
    w = torch.tensor([0.0, 2.0, 0.0], dtype=torch.float64, requires_grad=True)

    def f(w):
        U = sx.dense(u)
        a = sx.identity(4) + U @ sx.diag(w, sx.positive_semidefinite) @ U.H
        r = sx.compute(sx.root(a, method=sx.QRCholesky()), limits=sx.Limits(form=16)).value
        return torch.sum(r)

    def reference(w):
        return torch.linalg.cholesky(torch.eye(4, dtype=w.dtype) + u @ (w[:, None] * u.T)).sum()

    expected = torch.autograd.grad(reference(w), w)[0]
    torch.testing.assert_close(f(w), reference(w), atol=3e-13, rtol=3e-13)
    torch.testing.assert_close(torch.autograd.grad(f(w), w)[0], expected, atol=3e-13, rtol=3e-13)
    torch.testing.assert_close(
        torch.func.jvp(f, (w,), (torch.ones_like(w),))[1], expected.sum(), atol=3e-13, rtol=3e-13
    )


def test_qr_root_allows_semidefinite_diagonal_base(backend):
    _, xp = backend
    u = np.array([[1.0], [0.2], [-0.3]])
    d = np.array([0.0, 1.0, 2.0])
    a = sx.diag(xp(d), sx.positive_semidefinite) + sx.low_rank(xp(u))
    result = sx.compute(sx.root(a, method=sx.QRCholesky()), limits=sx.Limits(form=9))
    assert result.ok
    root = arr(result.value)
    np.testing.assert_allclose(root @ root.T, np.diag(d) + u @ u.T, atol=2e-14)


@pytest.mark.parametrize(
    *representative_cases(("kind", ["banded", "toeplitz", "block_banded", "semiseparable"]))
)
def test_contiguous_structured_closures_smoke(backend, kind):
    test_contiguous_structured_closures(backend, kind)


@pytest.mark.parametrize(*representative_cases(("complex_values", [False, True])))
def test_thin_lowrank_spectral_queries_smoke(backend, complex_values):
    test_thin_lowrank_spectral_queries(backend, complex_values)
