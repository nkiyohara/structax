"""Determinant AD for non-symmetric products under scaling, kron, and block_diag."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx

_A = np.array([[2.0, 1.3], [-0.7, 3.1]], dtype=np.float64)
_B = np.array([[1.5, -0.8], [0.4, 2.2]], dtype=np.float64)
_C = np.array([[3.2, 0.5], [-1.1, 1.7]], dtype=np.float64)
_D = np.array([[0.9, 1.1], [-0.6, 2.4]], dtype=np.float64)


def _build_product_case(name, a, b, c, d):
    A, B, C, D = stx.dense(a), stx.dense(b), stx.dense(c), stx.dense(d)
    if name == "bare_2":
        return A @ B
    if name == "bare_3":
        return A @ B @ C
    if name == "bare_4":
        return A @ B @ C @ D
    if name == "scaled_2":
        return 2.5 * (A @ B)
    if name == "scaled_3":
        return 2.5 * (A @ B @ C)
    if name == "neg_3":
        return (-1.0) * (A @ B @ C)
    if name == "scaled_4":
        return 2.0 * (A @ B @ C @ D)
    if name == "kron_3_eye":
        return stx.kron(A @ B @ C, stx.identity(2, dtype=a.dtype))
    if name == "scaled_kron_3":
        return 2.0 * stx.kron(A @ B @ C, D)
    if name == "block_diag_3":
        return stx.block_diag(A @ B @ C, D)
    if name == "scaled_block_diag_3":
        return 2.0 * stx.block_diag(A @ B @ C, D)
    raise ValueError(name)


def _reference_matrix(name, a, b, c, d, xp, kron_fn, block_diag_fn, eye_fn):
    if name == "bare_2":
        return a @ b
    if name == "bare_3":
        return a @ b @ c
    if name == "bare_4":
        return a @ b @ c @ d
    if name == "scaled_2":
        return 2.5 * (a @ b)
    if name == "scaled_3":
        return 2.5 * (a @ b @ c)
    if name == "neg_3":
        return -(a @ b @ c)
    if name == "scaled_4":
        return 2.0 * (a @ b @ c @ d)
    if name == "kron_3_eye":
        return kron_fn(a @ b @ c, eye_fn())
    if name == "scaled_kron_3":
        return 2.0 * kron_fn(a @ b @ c, d)
    if name == "block_diag_3":
        return block_diag_fn(a @ b @ c, d)
    if name == "scaled_block_diag_3":
        return 2.0 * block_diag_fn(a @ b @ c, d)
    raise ValueError(name)


_CASES = [
    "bare_2",
    "bare_3",
    "bare_4",
    "scaled_2",
    "scaled_3",
    "neg_3",
    "scaled_4",
    "kron_3_eye",
    "scaled_kron_3",
    "block_diag_3",
    "scaled_block_diag_3",
]


@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("query_kind", ["slogdet", "logabsdet"])
def test_product_determinant_gradients_jax(case, query_kind):
    """Non-symmetric 2-, 3-, and 4-factor products preserve exact slogdet/logabsdet gradients."""
    with jax.enable_x64():
        a, b, c, d = (jnp.asarray(m, dtype=jnp.float64) for m in (_A, _B, _C, _D))

        def ref(x, y, z, w):
            mat = _reference_matrix(
                case,
                x,
                y,
                z,
                w,
                jnp,
                jnp.kron,
                jax.scipy.linalg.block_diag,
                lambda: jnp.eye(2, dtype=jnp.float64),
            )
            return jnp.linalg.slogdet(mat)[1]

        def fn(x, y, z, w):
            op = _build_product_case(case, x, y, z, w)
            if query_kind == "slogdet":
                return stx.results(stx.slogdet(op)).value[1]
            return stx.results(stx.logabsdet(op)).value

        ref_grads = jax.grad(ref, argnums=(0, 1, 2, 3))(a, b, c, d)
        grads = jax.grad(fn, argnums=(0, 1, 2, 3))(a, b, c, d)
        for g, rg in zip(grads, ref_grads, strict=True):
            np.testing.assert_allclose(np.asarray(g), np.asarray(rg), rtol=1e-11, atol=1e-11)


@pytest.mark.torch
@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("query_kind", ["slogdet", "logabsdet"])
def test_product_determinant_gradients_torch(case, query_kind):
    """PyTorch reverse-mode slogdet/logabsdet gradients on 2-, 3-, and 4-factor products."""
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        ref_mats = [
            torch.tensor(m, dtype=torch.float64, requires_grad=True) for m in (_A, _B, _C, _D)
        ]
        mat = _reference_matrix(
            case,
            *ref_mats,
            torch,
            torch.kron,
            torch.block_diag,
            lambda: torch.eye(2, dtype=torch.float64),
        )
        torch.linalg.slogdet(mat)[1].backward()
        ref_grads = [
            np.zeros_like(m) if t.grad is None else t.grad.numpy()
            for m, t in zip((_A, _B, _C, _D), ref_mats, strict=True)
        ]

        stx_mats = [
            torch.tensor(m, dtype=torch.float64, requires_grad=True) for m in (_A, _B, _C, _D)
        ]
        op = _build_product_case(case, *stx_mats)
        res = stx.results(stx.slogdet(op) if query_kind == "slogdet" else stx.logabsdet(op))
        assert int(res.status) == int(stx.Status.OK)
        (res.value[1] if query_kind == "slogdet" else res.value).backward()
        for m, t, rg in zip((_A, _B, _C, _D), stx_mats, ref_grads, strict=True):
            g = np.zeros_like(m) if t.grad is None else t.grad.numpy()
            np.testing.assert_allclose(g, rg, rtol=1e-11, atol=1e-11)
