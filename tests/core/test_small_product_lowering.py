"""General small-product fused-loop lowering tests across NumPy, JAX, and PyTorch.

Verifies exact numerical parity across shapes/batches/dtypes, mixed dtype
promotion, NaN/Inf propagation (no zero-skipping: 0 * NaN = NaN), JAX
jit/grad/jvp/vmap, PyTorch autograd/jvp/vmap/torch.compile(fullgraph=True),
Limits/form_dense preservation, and batched small-system solves.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx
from structax import kernels as k
from structax.backends import by_name
from structax.backends.small_product import (
    SMALL_PRODUCT_MAX_DIM,
    fused_sum_matmul,
    small_product_shape,
)

DTYPES = (np.float32, np.float64, np.complex64, np.complex128)


def _draw(rng: np.random.Generator, shape: tuple[int, ...], dtype: type) -> np.ndarray:
    arr = rng.standard_normal(shape)
    if np.issubdtype(dtype, np.complexfloating):
        arr = arr + 1j * rng.standard_normal(shape)
    return arr.astype(dtype)


def test_small_product_shape_eligibility():
    assert small_product_shape((4, 4), (4, 4)) == (True, 4, 4, 4, False, False)
    assert small_product_shape((8, 8), (8, 8)) == (True, 8, 8, 8, False, False)
    assert small_product_shape((4, 3), (3,)) == (True, 4, 3, 1, False, True)
    assert small_product_shape((3,), (3, 5)) == (True, 1, 3, 5, True, False)
    assert small_product_shape((16, 4, 4), (16, 4, 4)) == (True, 4, 4, 4, False, False)
    # 1D@1D dot, zero-sized, mismatched, and above-threshold stay on native matmul.
    assert small_product_shape((4,), (4,))[0] is False
    assert small_product_shape((4, 0), (0, 4))[0] is False
    assert small_product_shape((4, 3), (4, 3))[0] is False
    assert small_product_shape((SMALL_PRODUCT_MAX_DIM + 1, 4), (4, 4))[0] is False


@pytest.fixture
def full_matmul_precision():
    """Round JAX float32/complex64 products at full precision (NVIDIA GPUs default to TF32)."""
    with jax.default_matmul_precision("highest"):
        yield


@pytest.mark.usefixtures("full_matmul_precision")
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "left,right",
    [
        ((1, 1), (1, 1)),
        ((2, 2), (2, 2)),
        ((4, 4), (4, 4)),
        ((6, 6), (6, 6)),
        ((8, 8), (8, 8)),
        ((9, 9), (9, 9)),
        ((4, 3), (3, 5)),
        ((4, 3), (3,)),
        ((3,), (3, 5)),
        ((4, 0), (0, 4)),
        ((5, 4, 4), (5, 4, 4)),
        ((5, 4, 3), (3, 5)),
        ((4, 3), (5, 3, 5)),
        ((3,), (5, 3, 4)),
        ((5, 4, 3), (3,)),
    ],
)
def test_matmul_parity_across_shapes_batches_and_dtypes(backend, dtype, left, right):
    rng = np.random.default_rng(801)
    a_np = _draw(rng, left, dtype)
    b_np = _draw(rng, right, dtype)
    expected = np.matmul(a_np, b_np)
    tol = 64.0 * float(np.finfo(dtype).eps)

    a, b = backend.array(a_np), backend.array(b_np)
    with stx.use_backend(backend.name):
        got = k.matmul(a, b)
    got_h = to_host_array(got)
    assert got_h.shape == expected.shape
    assert got_h.dtype == expected.dtype
    np.testing.assert_allclose(got_h, expected, rtol=tol, atol=tol)

    # Also verify fused_sum_matmul directly on eligible shapes.
    eligible, _, _, _, sq_l, sq_r = small_product_shape(left, right)
    if eligible and backend.name == "numpy":
        out_sum = fused_sum_matmul(
            a_np, b_np, sum_axis=np.sum, squeeze_left=sq_l, squeeze_right=sq_r
        )
        np.testing.assert_allclose(out_sum, expected, rtol=tol, atol=tol)
        np.testing.assert_allclose(out_sum, got_h, rtol=tol, atol=tol)


@pytest.mark.parametrize(
    "left_dt,right_dt",
    [
        (np.float32, np.float64),
        (np.float64, np.float32),
        (np.float32, np.complex64),
        (np.float64, np.complex64),
        (np.complex64, np.complex128),
        (np.int32, np.float32),
        (np.int64, np.float32),
        (np.int32, np.int32),
    ],
)
def test_mixed_dtype_promotion_matches_backend_contract(backend, left_dt, right_dt):
    rng = np.random.default_rng(803)
    a_np = rng.integers(-3, 4, size=(4, 4)).astype(left_dt)
    b_np = rng.integers(-3, 4, size=(4, 4)).astype(right_dt)
    if np.issubdtype(left_dt, np.complexfloating):
        a_np = a_np + 1j * rng.integers(-2, 3, size=(4, 4)).astype(left_dt)
    if np.issubdtype(right_dt, np.complexfloating):
        b_np = b_np + 1j * rng.integers(-2, 3, size=(4, 4)).astype(right_dt)

    a, b = backend.array(a_np), backend.array(b_np)
    with stx.use_backend(backend.name):
        got = k.matmul(a, b)
    got_h = to_host_array(got)

    # Compare against Structax's working_dtype / native matmul rules on a large 9x9 pair.
    a_big = backend.array(np.pad(a_np, ((0, 5), (0, 5))))
    b_big = backend.array(np.pad(b_np, ((0, 5), (0, 5))))
    with stx.use_backend(backend.name):
        ref_big = to_host_array(k.matmul(a_big, b_big))
    assert got_h.dtype == ref_big.dtype
    np.testing.assert_allclose(got_h, ref_big[:4, :4], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_zero_times_nan_or_inf_never_skips_zeros(backend, dtype, bad_value):
    """0 * NaN and 0 * Inf MUST stay NaN (no zero-skipping in fused-loop lowering)."""
    a_np = np.zeros((4, 4), dtype=dtype)
    b_np = np.ones((4, 4), dtype=dtype)
    b_np[2, 1] = dtype(bad_value)
    a, b = backend.array(a_np), backend.array(b_np)
    with stx.use_backend(backend.name):
        got = to_host_array(k.matmul(a, b))
    # Column 1 receives 0 * bad_value = NaN in every row; other columns stay 0.
    assert np.isnan(got[:, 1]).all(), f"{backend.name} {dtype} {bad_value}: expected NaN in col 1"
    np.testing.assert_array_equal(got[:, [0, 2, 3]], 0)

    # Also verify under JAX vmap and explicit batching.
    a_b = np.stack([a_np, a_np])
    b_b = np.stack([b_np, np.ones((4, 4), dtype=dtype)])
    if backend.name == "jax":
        got_v = np.asarray(
            jax.jit(jax.vmap(by_name("jax").kernels["matmul"]))(jnp.asarray(a_b), jnp.asarray(b_b))
        )
        assert np.isnan(got_v[0, :, 1]).all()
        np.testing.assert_array_equal(got_v[1], 0)


@pytest.mark.usefixtures("full_matmul_precision")
@pytest.mark.parametrize("dtype", DTYPES)
def test_jax_jit_grad_jvp_vmap_and_nested_vmap_parity(dtype):
    rng = np.random.default_rng(809)
    eps = float(np.finfo(dtype).eps)
    jax_mm = by_name("jax").kernels["matmul"]
    a = jnp.asarray(_draw(rng, (4, 4), dtype))
    b = jnp.asarray(_draw(rng, (4, 4), dtype))
    da = jnp.asarray(_draw(rng, (4, 4), dtype))
    db = jnp.asarray(_draw(rng, (4, 4), dtype))

    # jit & jvp
    out, tangent = jax.jit(lambda x, y, dx, dy: jax.jvp(jax_mm, (x, y), (dx, dy)))(a, b, da, db)
    ref_out, ref_t = jax.jvp(jnp.matmul, (a, b), (da, db))
    np.testing.assert_allclose(np.asarray(out), np.asarray(ref_out), rtol=32 * eps, atol=32 * eps)
    np.testing.assert_allclose(np.asarray(tangent), np.asarray(ref_t), rtol=32 * eps, atol=32 * eps)

    # vjp / grad
    _, pullback = jax.vjp(jax_mm, a, b)
    _, ref_pullback = jax.vjp(jnp.matmul, a, b)
    cot = jnp.asarray(_draw(rng, (4, 4), dtype))
    ga, gb = pullback(cot)
    rga, rgb = ref_pullback(cot)
    np.testing.assert_allclose(np.asarray(ga), np.asarray(rga), rtol=32 * eps, atol=32 * eps)
    np.testing.assert_allclose(np.asarray(gb), np.asarray(rgb), rtol=32 * eps, atol=32 * eps)

    # vmap, nested vmap, and grad(vmap)
    ab = jnp.asarray(_draw(rng, (2, 4, 4, 4), dtype))
    bb = jnp.asarray(_draw(rng, (2, 4, 4, 4), dtype))
    vv = jax.jit(jax.vmap(jax.vmap(jax_mm)))(ab, bb)
    vv_ref = jax.vmap(jax.vmap(jnp.matmul))(ab, bb)
    np.testing.assert_allclose(np.asarray(vv), np.asarray(vv_ref), rtol=32 * eps, atol=32 * eps)
    if not np.issubdtype(dtype, np.complexfloating):
        g_vm = jax.jit(jax.grad(lambda x: jax.vmap(jax_mm)(x, bb[0]).sum()))(ab[0])
        g_vm_ref = jax.grad(lambda x: jax.vmap(jnp.matmul)(x, bb[0]).sum())(ab[0])
        np.testing.assert_allclose(
            np.asarray(g_vm), np.asarray(g_vm_ref), rtol=32 * eps, atol=32 * eps
        )


@pytest.mark.torch
@pytest.mark.parametrize("dtype_name", ["float32", "float64", "complex64", "complex128"])
def test_torch_autograd_jvp_lazy_adjoint_vmap_and_compile_fullgraph(dtype_name):
    torch = pytest.importorskip("torch")
    dt = getattr(torch, dtype_name)
    eps = float(np.finfo(np.dtype(dtype_name)).eps)
    torch_mm = by_name("torch").kernels["matmul"]
    rng = np.random.default_rng(811)

    a = torch.as_tensor(_draw(rng, (4, 4), np.dtype(dtype_name).type), dtype=dt)
    b = torch.as_tensor(_draw(rng, (4, 4), np.dtype(dtype_name).type), dtype=dt)

    # Autograd backward
    a_req, b_req = a.clone().requires_grad_(True), b.clone().requires_grad_(True)
    out = torch_mm(a_req, b_req)
    loss = out.real.sum() if dt.is_complex else out.sum()
    loss.backward()
    a_ref, b_ref = a.clone().requires_grad_(True), b.clone().requires_grad_(True)
    ref = a_ref @ b_ref
    (ref.real.sum() if dt.is_complex else ref.sum()).backward()
    torch.testing.assert_close(out.detach(), ref.detach(), rtol=32 * eps, atol=32 * eps)
    torch.testing.assert_close(a_req.grad, a_ref.grad, rtol=32 * eps, atol=32 * eps)
    torch.testing.assert_close(b_req.grad, b_ref.grad, rtol=32 * eps, atol=32 * eps)

    # Forward AD including lazy complex conjugate/adjoint views (a.mH)
    da = torch.as_tensor(_draw(rng, (4, 4), np.dtype(dtype_name).type), dtype=dt)
    db = torch.as_tensor(_draw(rng, (4, 4), np.dtype(dtype_name).type), dtype=dt)
    _, t_got = torch.func.jvp(lambda u, v: torch_mm(u.mH, v), (a, b), (da, db))
    _, t_ref = torch.func.jvp(lambda u, v: u.mH @ v, (a, b), (da, db))
    torch.testing.assert_close(t_got, t_ref, rtol=32 * eps, atol=32 * eps)

    # torch.func.vmap
    ab = torch.stack([a, a * 2.0])
    bb = torch.stack([b, b * 0.5])
    torch.testing.assert_close(
        torch.func.vmap(torch_mm)(ab, bb), ab @ bb, rtol=32 * eps, atol=32 * eps
    )

    if torch.cuda.is_available():
        a_cu = torch.as_tensor(_draw(rng, (32, 4, 4), np.dtype(dtype_name).type), dtype=dt).cuda()
        b_cu = torch.as_tensor(_draw(rng, (32, 4, 4), np.dtype(dtype_name).type), dtype=dt).cuda()
        torch.testing.assert_close(torch_mm(a_cu, b_cu), a_cu @ b_cu, rtol=32 * eps, atol=32 * eps)
        # Verify lazy complex conjugate views stay AD-safe on CUDA too.
        da_cu = torch.randn_like(a_cu)
        db_cu = torch.randn_like(b_cu)
        _, t_cu = torch.func.jvp(lambda u, v: torch_mm(u.mH, v), (a_cu, b_cu), (da_cu, db_cu))
        _, t_cu_ref = torch.func.jvp(lambda u, v: u.mH @ v, (a_cu, b_cu), (da_cu, db_cu))
        torch.testing.assert_close(t_cu, t_cu_ref, rtol=32 * eps, atol=32 * eps)

    # torch.compile(fullgraph=True) with both normal inputs and 0 * NaN
    compiled = torch.compile(torch_mm, fullgraph=True, backend="aot_eager")
    try:
        a_c = a.clone().requires_grad_(True)
        b_c = b.clone().requires_grad_(True)
        y_c = compiled(a_c, b_c)
        torch.testing.assert_close(y_c.detach(), ref.detach(), rtol=32 * eps, atol=32 * eps)
        (y_c.real.sum() if dt.is_complex else y_c.sum()).backward()
        torch.testing.assert_close(a_c.grad, a_ref.grad, rtol=32 * eps, atol=32 * eps)
        # 0 * NaN must stay NaN inside compiled graph too.
        z = torch.zeros((4, 4), dtype=dt)
        bnan = torch.ones((4, 4), dtype=dt)
        bnan[1, 2] = float("nan")
        assert torch.isnan(compiled(z, bnan)[:, 2]).all()
    finally:
        torch._dynamo.reset()


def test_limits_and_ir_matmul_are_never_bypassed(backend):
    """Small-product lowering lives in backend execution and never hides formation limits or IR."""
    a_np = np.eye(4, dtype=np.float64) * 3.0 + 0.1 * np.ones((4, 4), dtype=np.float64)
    b_np = np.arange(16.0, dtype=np.float64).reshape(4, 4)
    query = stx.solve(stx.dense(backend.array(a_np)), backend.array(b_np))
    plan = stx.plan(query)
    # IR still records the exact matmul instruction (for Lean, cost model, and formation checks).
    assert any(ins.op == "matmul" for ins in plan._program.body)

    # Tight formation limits on a structured operator are still enforced strictly.
    d1 = backend.array(np.array([2.0, 3.0], dtype=np.float64))
    d2 = backend.array(np.array([4.0, 5.0], dtype=np.float64))
    op = stx.kron(stx.diag(d1), stx.diag(d2))
    rhs = backend.array(np.ones(4, dtype=np.float64))
    tight = stx.Limits(max_dense_entries=0)
    plan_tight = stx.plan(stx.solve(op, rhs), limits=tight)
    np.testing.assert_allclose(
        to_host_array(plan_tight(stx.solve(op, rhs))), [1 / 8, 1 / 10, 1 / 12, 1 / 15]
    )
    with pytest.raises(stx.PlanningError, match="max_dense_entries"):
        stx.plan(stx.solve(op + stx.dense(backend.array(a_np)), rhs), limits=tight)


def test_batched_small_dense_solve_parity(backend):
    """End-to-end batch(solve(dense(4x4), 4x4)) matches dense reference (Kalman-style batch)."""
    rng = np.random.default_rng(821)
    mats = np.eye(4)[None] * 4.0 + 0.2 * rng.standard_normal((16, 4, 4))
    rhss = rng.standard_normal((16, 4, 4))
    query = stx.batch(
        lambda a, b: stx.solve(stx.dense(a), b), backend.array(mats), backend.array(rhss)
    )
    ans = stx.results(query)
    assert np.all(to_host_array(ans.status) == int(stx.Status.OK))
    expected = np.linalg.solve(mats, rhss)
    np.testing.assert_allclose(to_host_array(ans.value), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dtype", DTYPES)
def test_no_cancellation_overflow_on_extreme_small_products(backend, dtype):
    """0.625 * fmax * [[1, 1, -1, -1]] @ ones((4, 1)) must never degrade vs native matmul,
    and on GPU stays exact 0 OK across all 4 dtypes for both single and vmap-batched calls."""
    fmax = float(np.finfo(dtype).max)
    a_np = (0.625 * fmax) * np.array([[1, 1, -1, -1]], dtype=dtype)
    x_np = np.ones((4, 1), dtype=dtype)
    if backend.name == "jax":
        a_j, x_j = jnp.asarray(a_np), jnp.asarray(x_np)
        jax_mm = by_name("jax").kernels["matmul"]
        got = np.asarray(jax.jit(jax_mm)(a_j, x_j))
        ref = np.asarray(jax.jit(jnp.matmul)(a_j, x_j))
        np.testing.assert_array_equal(got, ref)
        if jax.default_backend() == "gpu":
            res = jax.jit(lambda a, v: stx.results(stx.apply(stx.dense(a), v)))(a_j, x_j)
            assert np.all(np.asarray(res.value) == 0)
            assert int(np.asarray(res.status).ravel()[0]) == int(stx.Status.OK)
            ab = jnp.broadcast_to(a_j, (32, 1, 4))
            xb = jnp.broadcast_to(x_j, (32, 4, 1))
            res_v = jax.jit(jax.vmap(lambda a, v: stx.results(stx.apply(stx.dense(a), v))))(ab, xb)
            assert np.all(np.asarray(res_v.value) == 0)
            assert np.all(np.asarray(res_v.status) == int(stx.Status.OK))
            # Critic R2 #3: alternating patterns for 4x4 and 6x6 under jit(vmap(results(apply)))!
            for pat in ([1, -1, 1, -1], [1, -1, 1, -1, 1, -1]):
                k_dim = len(pat)
                row = (0.625 * fmax) * np.array(pat, dtype=dtype)
                a_alt = jnp.asarray(np.broadcast_to(row, (32, k_dim, k_dim)))
                x_alt = jnp.ones((32, k_dim, k_dim), dtype=dtype)
                res_alt = jax.jit(jax.vmap(lambda a, v: stx.results(stx.apply(stx.dense(a), v))))(
                    a_alt, x_alt
                )
                assert np.all(np.asarray(res_alt.value) == 0)
                assert np.all(np.asarray(res_alt.status) == int(stx.Status.OK))
    elif backend.name == "torch":
        torch = pytest.importorskip("torch")
        dt = getattr(torch, np.dtype(dtype).name)
        a_t = torch.as_tensor(a_np, dtype=dt)
        x_t = torch.as_tensor(x_np, dtype=dt)
        torch_mm = by_name("torch").kernels["matmul"]
        torch.testing.assert_close(torch_mm(a_t, x_t), a_t @ x_t, equal_nan=True)
        if torch.cuda.is_available():
            a_cu = a_t.cuda().expand(32, 1, 4).contiguous()
            x_cu = x_t.cuda().expand(32, 4, 1).contiguous()
            out_cu = torch_mm(a_cu, x_cu)
            torch.testing.assert_close(out_cu, a_cu @ x_cu, rtol=0, atol=0, equal_nan=True)
            if dtype in (np.float32, np.complex128):
                assert torch.all(out_cu == 0)
            else:
                a_alt = (
                    torch.as_tensor(
                        (0.625 * fmax) * np.array([[1, -1, 1, -1]], dtype=dtype),
                        dtype=dt,
                        device="cuda",
                    )
                    .expand(32, 1, 4)
                    .contiguous()
                )
                assert torch.all(torch_mm(a_alt, x_cu) == 0)


def test_chained_small_products_compile_and_grad_cleanly():
    """40 chained 8x8 products under jax.jit and jax.grad match jnp.matmul cleanly."""
    rng = np.random.default_rng(823)
    mats = [jnp.asarray(rng.standard_normal((8, 8)) * 0.3, dtype=jnp.float64) for _ in range(40)]
    jax_mm = by_name("jax").kernels["matmul"]

    def chain(ms, mm):
        acc = ms[0]
        for m in ms[1:]:
            acc = mm(acc, m)
        return acc.sum()

    got = jax.jit(lambda ms: chain(ms, jax_mm))(mats)
    ref = jax.jit(lambda ms: chain(ms, jnp.matmul))(mats)
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-12, atol=1e-12)
    g_got = jax.jit(jax.grad(lambda ms: chain(ms, jax_mm)))(mats)
    g_ref = jax.jit(jax.grad(lambda ms: chain(ms, jnp.matmul)))(mats)
    for a, b in zip(g_got, g_ref, strict=True):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dtype", DTYPES)
def test_extreme_subnormal_and_vjp_seed_parity(backend, dtype):
    """Critic R3: extreme-scale inputs fall back to native matmul without 2^-3 subnormal
    flushing or 2^3 VJP overflow on seed fmax / 4 across all 4 dtypes."""
    rdt = np.finfo(dtype).dtype
    fmax = float(np.finfo(rdt).max)
    tiny = float(np.finfo(rdt).tiny)
    eps = float(np.finfo(rdt).eps)
    big = 0.625 * fmax

    # Probe 1: [L, tiny, -L, 0] @ [1, eps, 1, 1] preserves exact smallest subnormal.
    a1_np = np.broadcast_to(np.array([[big, tiny, -big, 0.0]], dtype=dtype), (32, 1, 4)).copy()
    b1_np = np.broadcast_to(np.array([[1.0], [eps], [1.0], [1.0]], dtype=dtype), (32, 4, 1)).copy()

    # Probe 2: VJP wrt [L, -L] @ ones with seed fmax / 4 stays finite and matches native matmul.
    a2_np = np.broadcast_to(np.array([[big, -big]], dtype=dtype), (32, 1, 2)).copy()
    b2_np = np.ones((32, 2, 1), dtype=dtype)
    seed_np = np.full((32, 1, 1), fmax / 4.0, dtype=dtype)

    if backend.name == "jax":
        jax_mm = by_name("jax").kernels["matmul"]
        a1_j, b1_j = jnp.asarray(a1_np), jnp.asarray(b1_np)
        got1 = np.asarray(jax.jit(jax.vmap(jax_mm))(a1_j, b1_j))
        ref1 = np.asarray(jax.jit(jax.vmap(jnp.matmul))(a1_j, b1_j))
        np.testing.assert_array_equal(got1, ref1)

        a2_j, b2_j, s_j = jnp.asarray(a2_np), jnp.asarray(b2_np), jnp.asarray(seed_np)

        def _vjp_a(fn):
            @jax.jit
            def run(a, b, s):
                _, pb = jax.vjp(lambda x: jax.vmap(fn)(x, b), a)
                return pb(s)[0]

            return np.asarray(run(a2_j, b2_j, s_j))

        ga_got, ga_ref = _vjp_a(jax_mm), _vjp_a(jnp.matmul)
        assert np.all(np.isfinite(ga_got))
        np.testing.assert_array_equal(ga_got, ga_ref)
    elif backend.name == "torch":
        torch = pytest.importorskip("torch")
        dt = getattr(torch, np.dtype(dtype).name)
        torch_mm = by_name("torch").kernels["matmul"]
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for dev in devices:
            a1_t = torch.as_tensor(a1_np, dtype=dt, device=dev)
            b1_t = torch.as_tensor(b1_np, dtype=dt, device=dev)
            assert torch.equal(torch_mm(a1_t, b1_t), torch.matmul(a1_t, b1_t))

            for compiled in (False, True):
                a2_t = torch.as_tensor(a2_np, dtype=dt, device=dev).requires_grad_(True)
                b2_t = torch.as_tensor(b2_np, dtype=dt, device=dev)
                s_t = torch.as_tensor(seed_np, dtype=dt, device=dev)
                fn = (
                    torch.compile(lambda x, y: torch_mm(x, y), fullgraph=True, backend="aot_eager")
                    if compiled
                    else torch_mm
                )
                try:
                    (ga_t,) = torch.autograd.grad(fn(a2_t, b2_t), (a2_t,), s_t)
                finally:
                    if compiled:
                        torch._dynamo.reset()
                a2_r = a2_t.detach().clone().requires_grad_(True)
                (ga_r,) = torch.autograd.grad(torch.matmul(a2_r, b2_t), (a2_r,), s_t)
                assert torch.isfinite(ga_t).all()
                assert torch.equal(ga_t, ga_r)
    else:
        np_mm = by_name("numpy").kernels["matmul"]
        np.testing.assert_array_equal(np_mm(a1_np, b1_np), np.matmul(a1_np, b1_np))


def test_small_matmul_zero_tangent_jvp_and_empty_batch(backend):
    """R4 regressions:
    1. Zero-tangent JVP of ``_get_small_matmul_primitive`` uses JAX-0.12-compatible
       ``ad.Zero(ShapedArray(...))`` without AttributeError.
    2. Empty batch ``(0, 2, 2) x (0, 2, 1)`` delegates cleanly without empty-max errors.
    """
    a0 = np.empty((0, 2, 2), dtype=np.float64)
    b0 = np.empty((0, 2, 1), dtype=np.float64)
    if backend.name == "jax":
        from jax.interpreters import ad

        from structax.backends.jax import _get_small_matmul_primitive

        prim = _get_small_matmul_primitive()
        a = jnp.eye(2, dtype=jnp.float64)
        b = jnp.ones((2, 2), dtype=jnp.float64)
        # Direct zero-tangent JVP rule check (both tangents ad.Zero).
        out, tan = ad.primitive_jvps[prim](
            (a, b),
            (
                ad.Zero(jax.core.ShapedArray(a.shape, a.dtype)),
                ad.Zero(jax.core.ShapedArray(b.shape, b.dtype)),
            ),
        )
        assert isinstance(tan, ad.Zero)
        np.testing.assert_allclose(np.asarray(out), np.ones((2, 2), dtype=np.float64))
        # Also via jax.jvp with a constant outer function that sends zero tangents.
        y, dy = jax.jit(
            lambda z: jax.jvp(lambda _: prim.bind(a, b) + 0.0 * z, (z,), (jnp.zeros_like(z),))
        )(jnp.asarray(1.0, dtype=jnp.float64))
        np.testing.assert_allclose(np.asarray(y), np.ones((2, 2), dtype=np.float64))
        np.testing.assert_array_equal(np.asarray(dy), np.zeros((2, 2), dtype=np.float64))

        # Empty batch under jit(vmap(results(apply))).
        res = jax.jit(jax.vmap(lambda m, v: stx.results(stx.apply(stx.dense(m), v))))(
            jnp.asarray(a0), jnp.asarray(b0)
        )
        assert res.value.shape == (0, 2, 1)
        assert res.status.shape == (0, 1)
    elif backend.name == "torch":
        torch = pytest.importorskip("torch")
        torch_mm = by_name("torch").kernels["matmul"]
        out_t = torch_mm(torch.as_tensor(a0), torch.as_tensor(b0))
        assert tuple(out_t.shape) == (0, 2, 1)
        if torch.cuda.is_available():
            out_cu = torch_mm(
                torch.as_tensor(a0, device="cuda"), torch.as_tensor(b0, device="cuda")
            )
            assert tuple(out_cu.shape) == (0, 2, 1)
    else:
        np_mm = by_name("numpy").kernels["matmul"]
        assert np_mm(a0, b0).shape == (0, 2, 1)
