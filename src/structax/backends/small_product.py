"""General small-product fused-sum lowering for matrix multiplication.

On small batched contraction dimensions on GPU, lowering ``a @ b`` into a
broadcast multiply and reduction along axis ``-2`` eliminates small-matrix BLAS
dispatch overhead and lets XLA and TorchInductor fuse the product with
surrounding arithmetic, including under ``vmap`` batching. Every product term is
evaluated unconditionally so ``0 * NaN`` and ``0 * Inf`` remain ``NaN`` and exact
dtype promotion is preserved. Inputs outside the normal-range bound
``|Re(x)|, |Im(x)| <= sqrt(fmax / (4 * c * k))`` fall back to native ``matmul``
so extreme-scale cancellation and subnormal products retain bit-exact parity.
"""

from __future__ import annotations

from collections.abc import Callable
from math import prod, sqrt
from typing import Any

import numpy as np

SMALL_PRODUCT_MAX_DIM = 8
SMALL_PRODUCT_JAX_GPU_MAX_DIM = 6
SMALL_PRODUCT_MAX_OPS = 512
SMALL_PRODUCT_EAGER_CUDA_MIN_BATCH = 16
SMALL_PRODUCT_GPU_MIN_BATCH = 8192


def small_product_max_abs(real_dtype: np.dtype, k: int, *, is_complex: bool) -> float:
    """Upper bound on ``|Re(x)|, |Im(x)|`` guaranteeing zero overflow in ``fused_sum_matmul``.

    When every real/imaginary component of ``a`` and ``b`` satisfies ``|v| <= hi``,
    every product component has magnitude at most ``fmax / (4 * k)`` and any partial
    sum of ``k`` terms has magnitude at most ``fmax / 4 < fmax``, regardless of GPU
    reduction order.
    """
    c_factor = 2 if is_complex else 1
    fmax = float(np.finfo(real_dtype).max)
    return sqrt(fmax / (4.0 * c_factor * int(k)))


def small_product_shape(
    a_shape: tuple[int, ...],
    b_shape: tuple[int, ...],
    *,
    max_dim: int = SMALL_PRODUCT_MAX_DIM,
    max_ops: int = SMALL_PRODUCT_MAX_OPS,
) -> tuple[bool, int, int, int, bool, bool]:
    """Check whether ``a @ b`` qualifies for small-product fused-sum lowering.

    Returns ``(eligible, m, k, n, squeeze_left, squeeze_right)``.
    1D dot products (both operands rank 1) and empty dimensions stay on native
    ``matmul``, as do mismatched shapes so the backend raises its normal error.
    """
    ndim_a, ndim_b = len(a_shape), len(b_shape)
    if ndim_a < 1 or ndim_b < 1 or (ndim_a == 1 and ndim_b == 1):
        return False, 0, 0, 0, False, False
    if 0 in a_shape or 0 in b_shape:
        return False, 0, 0, 0, False, False
    squeeze_left = ndim_a == 1
    squeeze_right = ndim_b == 1
    m = 1 if squeeze_left else int(a_shape[-2])
    k = int(a_shape[-1])
    k_b = int(b_shape[-1] if squeeze_right else b_shape[-2])
    n = 1 if squeeze_right else int(b_shape[-1])
    if k != k_b or m <= 0 or k <= 0 or n <= 0:
        return False, m, k, n, squeeze_left, squeeze_right
    eligible = m <= max_dim and k <= max_dim and n <= max_dim and m * k * n <= max_ops
    return eligible, m, k, n, squeeze_left, squeeze_right


def batch_size_for(a_shape: tuple[int, ...], b_shape: tuple[int, ...]) -> int:
    """Broadcast batch size of the leading axes of ``a`` and ``b``."""
    try:
        batch_shape = np.broadcast_shapes(a_shape[:-2], b_shape[:-2])
    except ValueError:
        return 0
    return int(prod(batch_shape))


def fused_sum_matmul(
    a: Any,
    b: Any,
    *,
    sum_axis: Callable[[Any, int], Any],
    squeeze_left: bool = False,
    squeeze_right: bool = False,
) -> Any:
    """Compute ``a @ b`` via broadcast multiply and reduction along axis ``-2``."""
    if squeeze_left:
        a = a[..., None, :]
    if squeeze_right:
        b = b[..., :, None]
    prod_tensor = a[..., :, :, None] * b[..., None, :, :]
    acc = sum_axis(prod_tensor, -2)
    if squeeze_left:
        acc = acc[..., 0, :]
    if squeeze_right:
        acc = acc[..., 0]
    return acc
