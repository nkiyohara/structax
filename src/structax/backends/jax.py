"""The JAX backend.

Programs run as pure functions of arrays, so they pass through `jit`, `vmap` and
`grad`. `implicit` is `jax.custom_jvp` whose tangent is a linear primitive carrying both
derivative programs (see `jax_linear`), so `jax.jvp` runs the tangent program and
`jax.grad` its transpose, the pullback; loops are `jax.lax.while_loop` and maps are
`jax.lax.map`.
"""

import os
from dataclasses import dataclass, replace
from functools import partial
from operator import index as integer_index

import jax
import jax.numpy as jnp
import jax.scipy.linalg as la
import jax.scipy.special as special
import numpy as np
from jax.core import ShapedArray, Tracer
from jax.custom_batching import custom_vmap
from jax.experimental import io_callback

from ..errors import Unsupported
from . import jax_registration
from .array_api import ArrayAPIBackend
from .base import (
    Backend,
    any_subnormal,
    complex_parts,
    component_abs,
    fft_normalization,
    inexact_routine,
    is_torch_array,
    is_zero,
    sum_squares,
)
from .jax_linear import linear
from .jax_loops import checkpointed_repeat, conjugate_gradient, map_slices
from .jax_parallel import banded_substitution
from .jax_scaling import accuracy, frexp, ldexp, physical_dtype
from .krylov import Krylov
from .registration import initialize_kernels
from .sketches import leave_one_out
from .small_product import (
    SMALL_PRODUCT_GPU_MIN_BATCH,
    SMALL_PRODUCT_JAX_GPU_MAX_DIM,
    batch_size_for,
    small_product_max_abs,
    small_product_shape,
)
from .structured import Recurrences
from .table import HOST_PENCILS, Capability, array_capability

_floating = partial(
    inexact_routine,
    dtype_of=physical_dtype,
    cast=lambda x, dtype, like: jnp.asarray(x, dtype=dtype),
    default=lambda: jnp.result_type(float),
)


def _complex(real, imag):
    return jax.lax.complex(*jnp.broadcast_arrays(*complex_parts(jnp, real, imag)))


def _bits(x):
    return jax.lax.bitcast_convert_type(x, f"uint{8 * x.dtype.itemsize}")


def _is_zero(x):
    """Whether each real entry is stored as zero. LLVM may turn a test for zero bits into a
    comparison with zero, which holds for a flushed subnormal number, but it keeps a test for
    a range of integers."""
    if x.dtype.kind != "f":
        return is_zero(jnp, _bits, x)
    bits = _bits(x)
    unsigned = bits.dtype.type
    normal = int(np.asarray(np.finfo(x.dtype).tiny).view(bits.dtype))
    subnormal = (bits << unsigned(1)) - unsigned(1) < unsigned(2 * normal - 1)
    return (x == 0) & ~subnormal


def _reference_device(like):
    # NumPy 2 exposes "cpu", which is not a JAX device or sharding.
    device = getattr(like, "device", None)
    return None if isinstance(device, str) else device


def _constant(like=None, *, value, dtype):
    """A literal that XLA does not combine with other literals. In JAX 0.10 it replaces
    a (b x) by (a b) x, where a b can underflow, and (x + a) − a by x."""
    literal = jnp.asarray(value, dtype=dtype, device=_reference_device(like))
    if literal.ndim or literal.dtype.kind not in "fc" or value in (-1, 0, 1):
        return literal
    return jax.lax.optimization_barrier(literal)


def _has_batch_tracer(x):
    cur = x
    while isinstance(cur, Tracer):
        if hasattr(cur, "batch_dim"):
            return True
        cur = getattr(cur, "primal", getattr(cur, "val", None))
    return False


_SMALL_MATMUL_PRIMITIVE = None


def _jax_small_matmul_safe(a, b):
    """True when every component of ``a`` and ``b`` is finite and within the no-overflow bound."""
    k = int(a.shape[-1])
    real_dt = np.finfo(np.dtype(a.dtype)).dtype
    hi = small_product_max_abs(real_dt, k, is_complex=bool(jnp.iscomplexobj(a)))

    def _ok(x):
        if jnp.iscomplexobj(x):
            peak = jnp.maximum(jnp.max(jnp.abs(x.real)), jnp.max(jnp.abs(x.imag)))
        else:
            peak = jnp.max(jnp.abs(x))
        # jnp.max propagates NaN, and both NaN <= hi and Inf <= hi are False.
        return peak <= hi

    return _ok(a) & _ok(b)


def _unbroadcast_batch(grad, target_shape):
    if grad.shape == target_shape:
        return grad
    batch_rank = grad.ndim - 2
    target_rank = len(target_shape) - 2
    extra = batch_rank - target_rank
    axes = list(range(extra))
    for i in range(target_rank):
        if target_shape[i] == 1 and grad.shape[extra + i] != 1:
            axes.append(extra + i)
    if axes:
        grad = jnp.sum(grad, axis=tuple(axes), keepdims=True)
    return jnp.reshape(grad, target_shape)


def _get_small_matmul_primitive():
    global _SMALL_MATMUL_PRIMITIVE
    if _SMALL_MATMUL_PRIMITIVE is not None:
        return _SMALL_MATMUL_PRIMITIVE

    from jax.extend.core import Primitive
    from jax.interpreters import ad, batching, mlir

    prim = Primitive("structax_small_matmul")

    def _traced_impl(a, b):
        if (
            0 in a.shape
            or 0 in b.shape
            or batch_size_for(a.shape, b.shape) < SMALL_PRODUCT_GPU_MIN_BATCH
            or a.dtype not in (jnp.float64, jnp.complex64, jnp.complex128)
        ):
            return jnp.matmul(a, b)
        safe = _jax_small_matmul_safe(jax.lax.stop_gradient(a), jax.lax.stop_gradient(b))
        return jax.lax.cond(
            safe,
            lambda ab: jnp.sum(ab[0][..., :, :, None] * ab[1][..., None, :, :], axis=-2),
            lambda ab: jnp.matmul(ab[0], ab[1]),
            (a, b),
        )

    def _eager_impl(a, b):
        if 0 in a.shape or 0 in b.shape:
            return jnp.matmul(a, b)
        if bool(_jax_small_matmul_safe(a, b)):
            return jnp.sum(a[..., :, :, None] * b[..., None, :, :], axis=-2)
        return jnp.matmul(a, b)

    def _abstract(a, b):
        batch = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
        return ShapedArray((*batch, a.shape[-2], b.shape[-1]), a.dtype)

    def _jvp(primals, tangents):
        a, b = primals
        da, db = tangents
        out = prim.bind(a, b)
        t = None
        if type(da) is not ad.Zero:
            t = prim.bind(da, b)
        if type(db) is not ad.Zero:
            tb = prim.bind(a, db)
            t = tb if t is None else t + tb
        return out, ad.Zero(ShapedArray(out.shape, out.dtype)) if t is None else t

    def _transpose(ct, a, b):
        if type(ct) is ad.Zero:
            return (
                ad.Zero(a.aval) if ad.is_undefined_primal(a) else None,
                ad.Zero(b.aval) if ad.is_undefined_primal(b) else None,
            )
        if ad.is_undefined_primal(a):
            ga = prim.bind(ct, jnp.swapaxes(b, -1, -2))
            return _unbroadcast_batch(ga, a.aval.shape), None
        gb = prim.bind(jnp.swapaxes(a, -1, -2), ct)
        return None, _unbroadcast_batch(gb, b.aval.shape)

    def _batch(args, axes):
        a, b = args
        da, db = axes
        a_unb = a.ndim - 2 - (1 if da is not None else 0)
        b_unb = b.ndim - 2 - (1 if db is not None else 0)
        unb = max(a_unb, b_unb)

        def _prep(x, d, x_unb):
            x = jnp.expand_dims(x, 0) if d is None else jnp.moveaxis(x, d, 0)
            if x_unb < unb:
                x = jnp.reshape(x, (x.shape[0], *(1,) * (unb - x_unb), *x.shape[1:]))
            return x

        return prim.bind(_prep(a, da, a_unb), _prep(b, db, b_unb)), 0

    prim.def_impl(_eager_impl)
    prim.def_abstract_eval(_abstract)
    mlir.register_lowering(prim, mlir.lower_fun(_traced_impl, multiple_results=False))
    ad.primitive_jvps[prim] = _jvp
    ad.primitive_transposes[prim] = _transpose
    batching.primitive_batchers[prim] = _batch
    _SMALL_MATMUL_PRIMITIVE = prim
    return prim


def _matmul(a, b):
    a, b = jnp.asarray(a), jnp.asarray(b)
    if isinstance(a, Tracer) or isinstance(b, Tracer):
        dtype = jnp.result_type(a, b)
        if jax.default_backend() == "gpu" and dtype in (jnp.float64, jnp.complex64, jnp.complex128):
            eligible, _, _, _, sq_l, sq_r = small_product_shape(
                a.shape, b.shape, max_dim=SMALL_PRODUCT_JAX_GPU_MAX_DIM, max_ops=216
            )
            if eligible and (
                _has_batch_tracer(a)
                or _has_batch_tracer(b)
                or batch_size_for(a.shape, b.shape) >= SMALL_PRODUCT_GPU_MIN_BATCH
            ):
                a_c = jnp.asarray(a, dtype=dtype)
                b_c = jnp.asarray(b, dtype=dtype)
                if sq_l:
                    a_c = a_c[..., None, :]
                if sq_r:
                    b_c = b_c[..., :, None]
                out = _get_small_matmul_primitive().bind(a_c, b_c)
                if sq_l:
                    out = out[..., 0, :]
                if sq_r:
                    out = out[..., 0]
                return out
    return jnp.matmul(a, b)


def _pivots_to_permutation(pivots):
    return jax.lax.linalg.lu_pivots_to_permutation(pivots, pivots.shape[0])


def _inverse_permutation(indices):
    positions = jnp.arange(indices.shape[0], dtype=indices.dtype)
    return jnp.zeros_like(indices).at[indices].set(positions)


def _scatter_add(x, indices, *, n):
    return jnp.zeros_like(x, shape=(n, *x.shape[1:])).at[indices].add(x)


def _full(value, like=None, *, shape, dtype):
    if like is None:
        return jnp.full(shape, value, dtype=dtype)
    return jnp.full_like(like, value, dtype=dtype, shape=shape)


def _reduce(operation, x, *, axis=None):
    x = jnp.asarray(x)
    return operation(x, axis=axis, dtype=x.dtype if x.dtype.kind in "iu" else None)


def _permutation_sign(indices):
    indices = jnp.asarray(indices)
    n = indices.shape[0]
    if n == 0:
        return jnp.int32(1)

    # A cycle of length k accounts for k - 1 transpositions.
    def visit(i, state):
        seen, cycles = state
        new = ~seen[i]

        def walk(position):
            j, seen = position
            return indices[j], seen.at[j].set(True)

        _, seen = jax.lax.while_loop(
            lambda s: ~s[1][s[0]], walk, (jnp.asarray(i, dtype=indices.dtype), seen)
        )
        return seen, cycles + new.astype(jnp.int32)

    _, cycles = jax.lax.fori_loop(0, n, visit, (jnp.zeros((n,), dtype=bool), jnp.int32(0)))
    return 1 - 2 * ((n % 2 - cycles) % 2)


def _triangular(a, b, *, lower, unit=False, orientation="plain"):
    if orientation == "conjugate":
        a = jnp.conj(a)
        trans = "N"
    else:
        trans = {"plain": "N", "transpose": "T", "adjoint": "C"}[orientation]
    return la.solve_triangular(a, b, lower=lower, unit_diagonal=unit, trans=trans)


def _similarity(factor, a):
    if a.dtype not in (np.float32, np.float64, np.complex64, np.complex128):
        raise Unsupported("Schur and Hessenberg kernels require float32 or higher precision")
    finite = jnp.all(jnp.isfinite(a))
    safe = jnp.where(finite, a, 0)
    core, basis = (safe, jnp.eye(len(a), dtype=a.dtype)) if len(a) < 2 else factor(safe)
    ok = finite & jnp.all(jnp.isfinite(core)) & jnp.all(jnp.isfinite(basis))
    return jnp.where(ok, core, jnp.nan), jnp.where(ok, basis, jnp.nan), _check(ok, otherwise=2)


def _shifted_hessenberg(left, shift, rhs, tolerance, triangular):
    size = len(left)
    matrix = left + shift * jnp.eye(size, dtype=left.dtype)
    rhs = rhs.astype(matrix.dtype)

    def eliminate(i, state):
        upper, values = state
        first, second = upper[i], upper[i + 1]
        swap = jnp.abs(second[i]) > jnp.abs(first[i])
        pivot, below = jnp.where(swap, second, first), jnp.where(swap, first, second)
        top = jnp.where(swap, values[i + 1], values[i])
        bottom = jnp.where(swap, values[i], values[i + 1])
        divisor = pivot[i]
        multiplier = below[i] / jnp.where(divisor == 0, 1, divisor)
        row = (below - multiplier * pivot).at[i].set(0)
        upper = upper.at[i].set(pivot).at[i + 1].set(row)
        values = values.at[i].set(top).at[i + 1].set(bottom - multiplier * top)
        return upper, values

    if not triangular:
        matrix, rhs = jax.lax.fori_loop(0, size - 1, eliminate, (matrix, rhs))
    separated = jnp.all(jnp.abs(jnp.diag(matrix)) > tolerance)
    return la.solve_triangular(matrix, rhs), separated


def _schur_pair(block):
    # An eigenvector and its orthogonal complement triangularize one 2×2 block.
    a, b, c, d = block.astype(jnp.result_type(block, 1j)).ravel()
    half_difference = a / 2 - d / 2
    scale = jnp.maximum(jnp.abs(half_difference), jnp.maximum(jnp.abs(b), jnp.abs(c)))
    safe_scale = jnp.where(scale == 0, 1, scale)
    half_difference, b, c = half_difference / safe_scale, b / safe_scale, c / safe_scale
    root = jnp.sqrt(half_difference**2 + b * c)
    vector = jnp.where(
        jnp.abs(b) >= jnp.abs(c),
        jnp.stack((b, root - half_difference)),
        jnp.stack((root + half_difference, c)),
    )
    norm = jnp.linalg.norm(vector)
    vector = vector / jnp.where(norm == 0, 1, norm)
    complement = jnp.stack((-vector[1].conj(), vector[0].conj()))
    basis = jnp.stack((vector, complement), axis=1)
    return basis, basis.conj().T @ block @ basis


def _sylvester_triangular(left, right, rhs, *, left_triangular=False, factor_roundoff=0.0):
    left, right, rhs = map(jnp.asarray, (left, right, rhs))
    m, n = rhs.shape[:2]
    if not rhs.size:
        return rhs, jnp.zeros(rhs.shape[2:], dtype=jnp.int32)
    single_rhs = rhs.ndim == 2
    if single_rhs:
        rhs = rhs[..., None]

    left = jnp.triu(left, 0 if left_triangular else -1)
    right = jnp.triu(right, -1)
    scale = jnp.max(jnp.abs(left))
    relative = 8 * max(m, n) * max(jnp.finfo(rhs.dtype).eps, factor_roundoff)

    def solve(shift, values):
        return _shifted_hessenberg(
            left, shift, values, relative * jnp.maximum(scale, jnp.abs(shift)), left_triangular
        )

    def step(state):
        j, solution, separated = state

        def single():
            residual = rhs[:, j] - jnp.einsum("ink,n->ik", solution, right[:, j])
            value, ok = solve(right[j, j], residual)
            return j + 1, solution.at[:, j].set(value), separated & ok

        if n == 1:
            return single()

        def pair():
            block = jax.lax.dynamic_slice(right, (j, j), (2, 2))
            basis, upper = _schur_pair(block)
            coefficients = jax.lax.dynamic_slice_in_dim(right, j, 2, axis=1)
            residual = jax.lax.dynamic_slice_in_dim(rhs, j, 2, axis=1)
            residual -= jnp.einsum("ink,nj->ijk", solution, coefficients)
            rotated = jnp.einsum("imk,mn->ink", residual, basis)
            first, ok_first = solve(upper[0, 0], rotated[:, 0])
            second, ok_second = solve(upper[1, 1], rotated[:, 1] - upper[0, 1] * first)
            values = jnp.einsum("imk,mn->ink", jnp.stack((first, second), axis=1), basis.conj().T)
            if not jnp.iscomplexobj(rhs):
                values = values.real
            solution_pair = solution.at[:, j].set(values[:, 0]).at[:, j + 1].set(values[:, 1])
            return j + 2, solution_pair, separated & ok_first & ok_second

        return jax.lax.cond((j < n - 1) & (right[j + 1, j] != 0), pair, single)

    valid = jnp.all(jnp.isfinite(left)) & jnp.all(jnp.isfinite(right))
    _, result, separated = jax.lax.while_loop(
        lambda state: state[0] < n, step, (0, jnp.zeros_like(rhs), valid)
    )
    ok = separated & jnp.all(jnp.isfinite(result), axis=(0, 1))
    result, status = jnp.where(ok, result, jnp.nan), _check(ok, otherwise=2)
    return (result[..., 0], status[0]) if single_rhs else (result, status)


def _hermitian_banded_eigh(ab, *, vectors=False):
    """Compact LDL inertia bisection and reorthogonalized inverse iteration.

    Tridiagonal values use JAX's native Sturm solver. Wider bands use the same
    inertia characterization with a compact band LDL factorization. No dense
    coefficient is assembled; only a requested eigenbasis has quadratic storage.
    """
    n = ab.shape[1]
    width = ab.shape[0] - 1
    rows = jnp.arange(n)
    distances = jnp.arange(1, width + 1)
    eps = jnp.finfo(ab.real.dtype).eps
    if width == 0 or n == 0:
        order = jnp.argsort(ab[0].real, stable=True)
        values = ab[0].real[order]
        return (values, jnp.eye(n, dtype=ab.dtype)[:, order]) if vectors else values
    # Work at unit scale so a Sturm pole has a representable replacement
    # and inverse iteration can safely normalize even at extreme exponents.
    ab = jnp.where(jnp.arange(width + 1)[:, None] + rows < n, ab, 0)
    peak = jnp.max(jnp.abs(ab))
    ab = ab / jnp.where(peak > 0, peak, 1)
    radius = jnp.zeros(n, dtype=ab.real.dtype)
    for offset in range(1, width + 1):
        edge = jnp.abs(ab[offset, : n - offset])
        radius = radius.at[: n - offset].add(edge).at[offset:].add(edge)
    scale = jnp.maximum(jnp.max(jnp.abs(ab[0].real) + radius), 1)

    def factor(shift):
        def step(j, packed):
            previous = j - distances
            valid = previous >= 0
            previous = jnp.maximum(previous, 0)
            links = jnp.where(valid, packed[distances, previous], 0)
            pivots = packed[0, previous].real
            pivot = ab[0, j].real - shift - jnp.sum(jnp.abs(links) ** 2 * pivots)
            # A negative replacement implements the left limit at a Sturm pole.
            pivot = jnp.where(jnp.abs(pivot) < eps**2 * scale, -(eps**2) * scale, pivot)
            packed = packed.at[0, j].set(pivot)
            for offset in range(1, width + 1):
                mask = valid & (distances + offset <= width)
                cross = packed[jnp.minimum(distances + offset, width), previous]
                correction = jnp.sum(jnp.where(mask, cross * pivots * jnp.conj(links), 0))
                value = (ab[offset, j] - correction) / pivot
                packed = packed.at[offset, j].set(jnp.where(j + offset < n, value, 0))
            return packed

        return jax.lax.fori_loop(0, n, step, jnp.zeros_like(ab))

    if width == 1:
        values = la.eigh_tridiagonal(ab[0].real, jnp.abs(ab[1, :-1]), eigvals_only=True)
    else:
        lo = jnp.full(n, jnp.min(ab[0].real - radius) - eps * scale * n)
        hi = jnp.full(n, jnp.max(ab[0].real + radius) + eps * scale * n)

        def bisect(_, bracket):
            low, high = bracket
            mid = low + (high - low) / 2
            negative = jax.lax.map(lambda x: jnp.sum(factor(x)[0].real < 0), mid)
            return jnp.where(negative <= rows, mid, low), jnp.where(negative > rows, mid, high)

        low, high = jax.lax.fori_loop(0, 80, bisect, (lo, hi))
        values = low + (high - low) / 2
    values = jnp.where(peak == 0, 0, values)
    if not vectors:
        return values * peak

    def substitute(packed, rhs):
        def forward(j, value):
            previous = j - distances
            links = packed[distances, jnp.maximum(previous, 0)]
            correction = jnp.sum(
                jnp.where(previous >= 0, links * value[jnp.maximum(previous, 0)], 0)
            )
            return value.at[j].set(rhs[j] - correction)

        value = jax.lax.fori_loop(0, n, forward, jnp.zeros_like(rhs)) / packed[0].real

        def backward(t, result):
            j = n - 1 - t
            following = j + distances
            correction = jnp.sum(
                jnp.where(
                    following < n,
                    jnp.conj(packed[distances, j]) * result[jnp.minimum(following, n - 1)],
                    0,
                )
            )
            return result.at[j].set(value[j] - correction)

        return jax.lax.fori_loop(0, n, backward, jnp.zeros_like(rhs))

    def eigenvector(j, basis):
        packed = factor(values[j] + 4 * eps * scale)
        start = jnp.cos((rows + 1) * (j + 1)) + (rows == j)
        start = start.astype(ab.dtype)

        def iterate(_, vector):
            vector = substitute(packed, vector)
            # Two passes keep clustered and exactly repeated eigenspaces orthogonal.
            for _ in range(2):
                vector = vector - basis @ (jnp.conj(basis).T @ vector)
            return vector / jnp.linalg.norm(vector)

        vector = jax.lax.fori_loop(0, 6, iterate, start)
        return basis.at[:, j].set(vector)

    basis = jax.lax.fori_loop(0, n, eigenvector, jnp.zeros((n, n), dtype=ab.dtype))
    return values * peak, jnp.where(peak == 0, jnp.eye(n, dtype=ab.dtype), basis)


def _fft(a, *, axis=0, inverse=False, exact=False):
    a, norm, scale = fft_normalization(a, axis, inverse, exact)
    if norm == "forward":
        # JAX implements the unnormalized inverse as m * ifft. Its VJP can overflow
        # when multiplying a large cotangent by m. Conjugation avoids that intermediate.
        return _fft_with(a.conj(), axis, False, "backward").conj()
    result = _fft_with(a, axis, inverse, norm)
    return result if scale is None else result * scale


def _fft_with(a, axis, inverse, norm):
    transform = jnp.fft.ifft if inverse else jnp.fft.fft
    if a.ndim > 1 and a.size > 0 and jax.default_backend() == "cpu":
        # Work around XLA:CPU fft_thunk crashing when layout assignment gives a
        # transposed layout to a batched 2D+ FFT under jit(grad(...)).
        moved = jnp.moveaxis(a, axis, -1)
        flat = moved.reshape(-1, moved.shape[-1])
        out = jax.lax.map(lambda row: transform(row, norm=norm), flat)
        return jnp.moveaxis(out.reshape(moved.shape), -1, axis)
    return transform(a, axis=axis, norm=norm)


def _dst(a, *, axis=0):
    x = jnp.moveaxis(a, axis, 0)
    zero = jnp.zeros_like(x[:1])
    extended = jnp.concatenate((zero, x, zero, -x[::-1]))
    result = 1j * _fft(extended)[1 : x.shape[0] + 1]
    return jnp.moveaxis(result if jnp.iscomplexobj(x) else result.real, 0, axis)


def _getitem(x, *, index):
    index = tuple(
        slice(*item[1:]) if isinstance(item, tuple) and item[0] == "slice" else item
        for item in index
    )
    return x[index]


def _typed_output(result, shape, dtype):
    result = jnp.asarray(result)
    expected = jax.dtypes.canonicalize_dtype(dtype)
    if result.shape != tuple(shape) or result.dtype != expected:
        raise ValueError(
            f"Linear action returned {result.shape} {result.dtype}; expected {shape} {expected}"
        )
    return result


def _call(x, *inputs, function, shape, dtype):
    return _typed_output(function(x, *inputs), shape, dtype)


def _conjugate_cotangents(tree):
    # Integer status leaves have float0 cotangents, which admit no array arithmetic.
    return jax.tree.map(lambda x: jnp.conj(x) if jnp.iscomplexobj(x) else x, tree)


def _hilbert_vjp(function, x, cotangent, *, has_aux=False):
    output, pullback, *aux = jax.vjp(function, x, has_aux=has_aux)
    if isinstance(cotangent, (int, float, complex)):
        cotangent = jnp.asarray(cotangent, dtype=jnp.result_type(output))
    (result,) = pullback(_conjugate_cotangents(cotangent))
    bars = _conjugate_cotangents(result)
    return (bars, aux[0]) if has_aux else bars


def _call_if(predicate, x, *inputs, function, shape, dtype):
    def active(*args):
        return _call(*args, function=function, shape=shape, dtype=dtype)

    def zeros():
        return jnp.zeros(shape, dtype=dtype)

    # Avoid staging a fresh conditional on every eager pullback.
    if not isinstance(predicate, Tracer):
        return active(x, *inputs) if predicate else zeros()

    # Make differentiable values captured by the callback explicit to custom_jvp.
    evaluate, captured = jax.closure_convert(active, x, *inputs)

    @jax.custom_jvp
    def value(pending, *args):
        # vmap turns cond into a select. A one-step loop skips the callback
        # when no lane is pending and retains the zeros in inactive lanes.
        def run(state):
            # Tie the inputs to the loop flag so XLA cannot hoist expensive
            # loop-invariant work (such as QR) out of an otherwise empty loop.
            flag, operands = jax.lax.optimization_barrier((state[0], args))
            return jnp.zeros_like(flag), evaluate(*operands)

        return jax.lax.while_loop(lambda state: state[0], run, (pending, zeros()))[1]

    @value.defjvp
    def derivative(primals, tangents):
        # A batched cond would put stop_gradient on linear tangents, which
        # reverse mode cannot transpose. Stop only inactive primal derivatives
        # and mask both sides of the JVP to isolate singular inactive lanes.
        enabled = primals[0]

        def primal(x):
            if jnp.issubdtype(jnp.result_type(x), jnp.inexact):
                return jnp.where(enabled, x, jax.lax.stop_gradient(x))
            return x

        def mask(x):
            if getattr(x, "dtype", None) == jax.dtypes.float0:
                return x
            return jnp.where(enabled, x, jnp.zeros_like(x))

        args = jax.tree.map(primal, primals[1:])
        out, tangent = jax.jvp(evaluate, args, jax.tree.map(mask, tangents[1:]))
        return mask(out), mask(tangent)

    return value(predicate, x, *inputs, *captured)


def _call_adjoint(y, *inputs, function, like, adjoint=None):
    shape, dtype = like
    if adjoint is not None:
        result = adjoint(y, *inputs)
    else:
        zero = jnp.zeros(tuple(map(int, shape)), dtype=dtype)
        cotangent = jnp.asarray(y, dtype=dtype)
        result = _hilbert_vjp(lambda x: function(x, *inputs), zero, cotangent)
    return _typed_output(result, shape, dtype)


def _check(holds, *, otherwise):
    return jnp.where(holds, jnp.int32(0), jnp.int32(otherwise))


def _directional(function, *arrays):
    count = len(arrays) // 2
    _, derivative, status = jax.jvp(function, arrays[:count], arrays[count:], has_aux=True)
    values = derivative if isinstance(derivative, tuple) else (derivative,)
    return (*values, status)


@dataclass(frozen=True)
class _TangentTree:
    structure: jax.tree_util.PyTreeDef
    avals: tuple[ShapedArray, ...]

    @classmethod
    def from_primals(cls, tree):
        leaves, structure = jax.tree.flatten(tree)
        avals = []
        for leaf in leaves:
            dtype = jnp.result_type(leaf)
            if not jax.dtypes.issubdtype(dtype, jnp.inexact):
                dtype = jax.dtypes.float0
            avals.append(ShapedArray(jnp.shape(leaf), dtype))
        return tuple(leaves), cls(structure, tuple(avals))

    def pack(self, tree, *, sparse=False):
        """The inexact leaves. A sparse pack keeps None for a structural zero."""
        leaves = self.structure.flatten_up_to(tree)
        return tuple(
            jnp.zeros(a.shape, a.dtype) if v is None and not sparse else v
            for a, v in zip(self.avals, leaves, strict=True)
            if a.dtype != jax.dtypes.float0
        )

    def unpack(self, active):
        values = iter(active)
        return self.structure.unflatten(
            jnp.zeros(a.shape, a.dtype) if a.dtype == jax.dtypes.float0 else next(values)
            for a in self.avals
        )


_Literal = jax_registration.Literal
_registered = jax_registration.registered
_bands = Recurrences(jnp, jax.lax.scan, asarray=jnp.asarray)
_krylov = Krylov(
    jnp,
    jax.lax.while_loop,
    map_slices,
    lambda a, i, v: a.at[i].set(v),
    jax.lax.cond,
    asarray=jnp.asarray,
    accuracy=accuracy,
)


class JAX(Backend):
    """`Backend` on `jax.numpy`, `jax.scipy.linalg` and `jax.lax`."""

    def __init__(self):
        self.kernels = {**ArrayAPIBackend.elementwise(jnp), **type(self).kernels}
        initialize_kernels(self, _krylov, physical_dtype, scan=jax.lax.scan)

    name = "jax"
    key_shape = (2,)
    key_dtype = np.uint32
    checkpointed_repeat = staticmethod(checkpointed_repeat)
    map_slices = staticmethod(map_slices)
    shared_input_hint = (
        " Under jax.jit, each occurrence of a passed array becomes its own value. "
        "Build the queries from the shared array inside the jitted function, "
        "then call stx.compute(queries) or plan(queries)."
    )

    @staticmethod
    def trace_inputs(build, inputs):
        """Run a pure query builder and report its storage dependencies."""
        from .jax_provenance import trace_inputs

        return trace_inputs(build, inputs)

    @staticmethod
    def sum_dtype(dtype):
        return np.dtype(jax.dtypes.canonicalize_dtype(Backend.sum_dtype(dtype)))

    @staticmethod
    def literal_source(value):
        return value

    execution = Capability("native", True, True, True, True)

    @staticmethod
    def native_capability(name):
        if name == "_semiseparable_associative_scan":
            return Capability("primitive", True, True, None, None)
        if name in HOST_PENCILS:
            # A pure callback moves its operands to the host and its results back.
            return Capability(
                "callback",
                True,
                True,
                True,
                None,
                frozenset({"cpu"}),
                False,
                frozenset({("compiled", "batched")}),
            )
        capability = array_capability(name)
        if name == "sum" or (capability.batched and capability.differentiated):
            return replace(
                capability,
                batched=True,
                differentiated=True,
                combinations=frozenset({("compiled", "batched", "differentiated")}),
            )
        return capability

    compiler = staticmethod(jax.jit)

    @staticmethod
    def bind_host_input(value, dtype):
        return jnp.asarray(value, dtype=value.dtype if dtype == "key" else dtype)

    @staticmethod
    def require_storage_dtype(dtype):
        if jax.dtypes.canonicalize_dtype(dtype) != dtype:
            raise ValueError(f"Enable JAX x64 (jax_enable_x64) for dtype {dtype}")

    def selection_indices(self, indices, largest, *, like):
        if largest > np.iinfo(jax.dtypes.canonicalize_dtype(indices.dtype)).max:
            raise ValueError("JAX needs jax_enable_x64 for indices outside the 32-bit range")
        return self.put_on_device(indices, _reference_device(like))

    @staticmethod
    def put_on_device(value, device):
        if isinstance(device, str):
            platform, _, ordinal = device.partition(":")
            device = jax.devices(platform)[int(ordinal or 0)]
        return jax.device_put(value, device=device)

    @staticmethod
    def synchronize(value):
        value.block_until_ready()

    supports_implicit_ad = True
    stop_gradient = staticmethod(jax.lax.stop_gradient)
    polygamma = staticmethod(special.polygamma)
    gammaln = staticmethod(special.gammaln)

    @staticmethod
    def precision_requirement(dtypes):
        """Return an explicit reason and remedy for unavailable working precision."""
        if not jax.config.x64_enabled and any(
            str(dtype) in ("float64", "complex128") for dtype in dtypes
        ):
            return (
                "requested working precision requires jax_enable_x64",
                "enable jax_enable_x64 before planning",
            )
        return None

    outlines = True
    outline = staticmethod(partial(jax.jit, inline=False))
    fori_loop = staticmethod(jax.lax.fori_loop)
    set_at = staticmethod(lambda array, index, value: array.at[index].set(value))
    linear_solve = staticmethod(jax.lax.custom_linear_solve)
    associative_scan = staticmethod(jax.lax.associative_scan)
    while_loop = staticmethod(jax.lax.while_loop)
    cond = staticmethod(jax.lax.cond)
    grad = staticmethod(jax.grad)

    @staticmethod
    def asarray(x, *, like=None, dtype=None):
        # A concrete device on a transformed input can conflict with batch sharding.
        device = None if isinstance(x, jax.core.Tracer) else _reference_device(like)
        return jnp.asarray(x, dtype=dtype, device=device)

    def accumulation_dtype(self, dtype, *, like):
        return physical_dtype(super().accumulation_dtype(dtype, like=like))

    @staticmethod
    def sample_key(key, *, like):
        return jax.random.key(key) if isinstance(key, (int, np.integer)) else key

    @staticmethod
    def random_gamma(key, concentration, shape, dtype):
        return jax.random.gamma(key, concentration, shape=shape, dtype=dtype)

    tree_flatten = staticmethod(jax.tree.flatten)
    tree_map = staticmethod(jax.tree.map)

    @staticmethod
    def is_differentiated(value):
        return isinstance(value, jax.core.Tracer)

    @staticmethod
    def state_array(value):
        if is_torch_array(value):
            raise TypeError("State leaves must use the same array backend")
        return jnp.asarray(value)

    def map_leading(self, function, arguments, axes, *, count, like):
        return jax.vmap(function, in_axes=axes)(*arguments)

    @staticmethod
    def split_args(tree):
        leaves, structure = jax.tree.flatten(tree)
        return structure.unflatten, tuple(leaves)

    @staticmethod
    def cotangent_fill(tree, fill):
        def leaf(value):
            if jnp.issubdtype(jnp.result_type(value), jnp.inexact):
                return jnp.full_like(value, fill)
            return jnp.zeros(jnp.shape(value), dtype=jax.dtypes.float0)

        return jax.tree.map(leaf, tree)

    @property
    def default_dtype(self):
        return jnp.result_type(float)

    kernels = {
        "levinson": _floating(_bands.levinson),
        "banded_cholesky": _floating(_bands.banded_cholesky),
        "banded_substitution": _floating(partial(banded_substitution, _bands.banded_substitution)),
        "banded_lu": _floating(_bands.banded_lu),
        "banded_lu_solve": _floating(_bands.banded_lu_solve, positions=(0, 2)),
        "banded_inverse_diagonal": _floating(_bands.banded_inverse_diagonal),
        "fft": _floating(_fft),
        "dst": _floating(_dst),
        "conjugate_gradient": conjugate_gradient,
        "batched_conjugate_gradient": _krylov.batched_conjugate_gradient,
        "cg_lanczos": _krylov.cg_lanczos,
        "pivoted_cholesky": _krylov.pivoted_cholesky,
        "gmres": _krylov.gmres,
        "minres": _krylov.minres,
        "leave_one_out": partial(leave_one_out, xp=_krylov.xp, cond=_krylov.cond),
        "lsmr": _krylov.lsmr,
        "lanczos": _krylov.lanczos,
        "lanczos_tridiagonal": _krylov.lanczos_tridiagonal,
        "log_quadrature_factors": _krylov.log_quadrature_factors,
        "gauss_quadrature": _floating(_krylov.gauss_quadrature),
        "lobpcg": _krylov.lobpcg,
        "map": map_slices,
        "directional": _directional,
        "matmul": _matmul,
        "cholesky": _floating(lambda a: jax.lax.linalg.cholesky(a, symmetrize_input=False)),
        "lu": _floating(la.lu_factor),
        "pivots_to_permutation": _pivots_to_permutation,
        "solve_triangular": _floating(_triangular),
        "eigh": _floating(lambda a: jnp.linalg.eigh(a, UPLO="L", symmetrize_input=False)),
        "hermitian_banded_eigh": _floating(_hermitian_banded_eigh),
        "qr": _floating(lambda a: jnp.linalg.qr(a, mode="reduced")),
        "svd": _floating(lambda a: jnp.linalg.svd(a, full_matrices=False)),
        "schur": _floating(partial(_similarity, la.schur)),
        "hessenberg": _floating(partial(_similarity, partial(la.hessenberg, calc_q=True))),
        "sylvester_triangular": _floating(_sylvester_triangular),
        "exp": _floating(jnp.exp),
        "power": _floating(lambda x, *, exponent: x**exponent),
        "sort": jnp.sort,
        "argsort": lambda x: jnp.argsort(x).astype(jnp.int32),
        "add": jnp.add,
        "sub": jnp.subtract,
        "mul": jnp.multiply,
        "div": _floating(jnp.true_divide),
        "neg": jnp.negative,
        "conj": jnp.conj,
        "frexp": _floating(frexp),
        "ldexp": _floating(ldexp, positions=(0,)),
        "complex": _floating(_complex),
        "component_abs": _floating(partial(component_abs, jnp)),
        "is_zero": _is_zero,
        "any_subnormal": partial(any_subnormal, jnp, _bits),
        "sum_squares": _floating(partial(sum_squares, jnp)),
        "backward_error_metrics": lambda a_x, x, b, norm=None: accuracy.backward_error_metrics(
            a_x, x, b, norm
        ),
        "abs": _floating(jnp.abs),
        "imag": jnp.imag,
        "log": _floating(jnp.log),
        "sqrt": _floating(jnp.sqrt),
        "cos": _floating(jnp.cos),
        "lt": jnp.less,
        "le": jnp.less_equal,
        "gt": jnp.greater,
        "ge": jnp.greater_equal,
        "eq": jnp.equal,
        "ne": jnp.not_equal,
        "logical_and": jnp.logical_and,
        "astype": lambda x, *, dtype: jnp.asarray(x, dtype=dtype),
        "where": jnp.where,
        "maximum": jnp.maximum,
        "all": jnp.all,
        "sum": partial(_reduce, jnp.sum),
        "prod": partial(_reduce, jnp.prod),
        "max": jnp.max,
        "reshape": jnp.reshape,
        "broadcast_to": jnp.broadcast_to,
        "moveaxis": jnp.moveaxis,
        "concatenate": lambda *arrays, axis=0: jnp.concatenate(arrays, axis=axis),
        "outer": jnp.outer,
        "call": _call,
        "call_if": _call_if,
        "call_adjoint": _call_adjoint,
        "arange": lambda source=None, *, n: jnp.arange(
            int(n),
            dtype=jnp.int32,
            device=getattr(source, "device", None) if isinstance(source, jax.Array) else None,
        ),
        "one_hot": lambda i, *, n, dtype: jax.nn.one_hot(i, int(n), dtype=dtype),
        "transpose": jnp.transpose,
        "prefix_sum": lambda x: jnp.cumsum(x, axis=0, dtype=x.dtype),
        "flip": lambda x, *, axis=0: jnp.flip(x, axis=axis),
        "pad": lambda x, *, before=0, after=0: jnp.pad(
            x, ((integer_index(before), integer_index(after)),) + ((0, 0),) * (x.ndim - 1)
        ),
        "einsum": lambda *xs, subscripts: jnp.einsum(subscripts, *xs),
        "matrix_power": lambda x, *, exponent: jnp.linalg.matrix_power(x, exponent),
        "pow": jnp.power,
        "expand_dims": jnp.expand_dims,
        "stack": lambda *xs, axis=0: jnp.stack(xs, axis=axis),
        "diag": jnp.diag,
        "diagonal": jnp.diagonal,
        "tril": jnp.tril,
        "triu": jnp.triu,
        "gather": lambda x, indices: jnp.take(x, indices, axis=0),
        "scatter_add": _scatter_add,
        "inverse_permutation": _inverse_permutation,
        "permutation_sign": _permutation_sign,
        "getitem": _getitem,
        "constant": _constant,
        "zeros": partial(_full, 0),
        "ones": partial(_full, 1),
        "random_key": jax.random.key,
        "normal": lambda key, *, shape, dtype: jax.random.normal(
            key, tuple(map(int, shape)), dtype
        ),
        "rademacher": lambda key, *, shape, dtype: jax.random.rademacher(
            key, tuple(map(int, shape)), dtype
        ),
        "fold_in": lambda key, *, tag: jax.random.fold_in(key, tag),
        "split_key": lambda key, *, count: tuple(jax.random.split(key, count)),
        "eye": lambda like=None, *, n, dtype: jnp.eye(
            int(n),
            dtype=dtype,
            device=getattr(like, "device", None) if isinstance(like, jax.Array) else None,
        ),
        "guard": lambda x, *statuses: x,
        "freeze": lambda x: x,
        "check": _check,
        "verify": lambda holds, *, property, otherwise: _check(holds, otherwise=otherwise),
    }

    def apply_jvp(self, value, tangent, *inputs):
        wrapped = jax.custom_jvp(value)

        @wrapped.defjvp
        def derivative(args, directions):
            result = wrapped(*args)
            _, outputs = _TangentTree.from_primals(result)
            changes = tangent(args, directions, result)
            return result, outputs.unpack(outputs.pack(changes))

        return wrapped(*inputs)

    def mixed_guard(self, value, direction, invalid, *, directional_status):
        # A plain where(invalid, NaN, value) transposes to a zero cotangent
        # on failure. Keep the direct dependency on the source direction so
        # even structurally zero entries of a failed Hessian stay invalid.
        aval = ShapedArray(value.shape, value.dtype)
        if directional_status:
            # A predicate computed from the direction is not a residual of
            # the linear map (for example, a selected-inverse scan check).
            def refuse(*args):
                raise Unsupported("reverse-over-reverse with a directional status. Use jax.hessian")

            return linear(
                (),
                (jnp.where(invalid, jnp.nan, value),),
                tangent=lambda _, xs: xs,
                transpose=refuse,
                results=(aval,),
            )[0]

        def mask(residuals, xs):
            return (jnp.where(residuals[0], jnp.nan, xs[0]),)

        def transpose(residuals, seeds):
            if seeds[0] is None:
                return None, None
            (failed,) = residuals
            return (
                jnp.where(failed, 0, seeds[0]),
                jnp.full(aval.shape, jnp.where(failed, jnp.nan, 0), dtype=aval.dtype),
            )

        return linear(
            (invalid,), (value, direction), tangent=mask, transpose=transpose, results=(aval,)
        )[0]

    def implicit(self, value, *, vjp, jvp=None, second=None, linearize_pullback=False):
        wrapped = jax.custom_jvp(value)

        def derivative(args, directions):
            result = wrapped(*args)
            inputs, domain = _TangentTree.from_primals(args)
            outputs, codomain = _TangentTree.from_primals(result)
            count = len(inputs)
            mask = tuple(
                not isinstance(d, jax.custom_derivatives.SymbolicZero)
                for d in domain.structure.flatten_up_to(directions)
            )
            activity = (mask,) if getattr(second, "activity", False) else ()
            directions = domain.structure.unflatten(
                d if keep else jnp.zeros(a.shape, a.dtype)
                for d, keep, a in zip(
                    domain.structure.flatten_up_to(directions), mask, domain.avals, strict=True
                )
            )

            def unpack(residuals):
                return (
                    domain.structure.unflatten(residuals[:count]),
                    codomain.structure.unflatten(residuals[count:]),
                )

            def tangent(residuals, active):
                if jvp is None:
                    raise Unsupported("No tangent rule was supplied for this JAX function")
                args, result = unpack(residuals)
                return codomain.pack(jvp(args, domain.unpack(active), result, *activity))

            def transpose(residuals, active, *, sparse=False):
                args, result = unpack(residuals)
                cotangent = _conjugate_cotangents(codomain.unpack(active))
                bars = _conjugate_cotangents(vjp(args, result, cotangent, *activity))
                return domain.pack(bars, sparse=sparse)

            def cotangents(residuals, active):
                # An input the pullback never reaches gets a symbolic zero, so an
                # outer transform never transposes its storage, such as the
                # factors of a failed factorization that recover set aside.
                return transpose(residuals, active, sparse=True)

            def curvature_along(residuals, direction, seeds):
                # Symmetric in the direction: H(ȳ) applied to an input direction,
                # in the layout of the tangent inputs.
                args, result = unpack(residuals)
                bars = _conjugate_cotangents(codomain.unpack(seeds))
                dx = domain.unpack(direction)
                curvature = _conjugate_cotangents(second(args, result, bars, dx))
                return domain.pack(curvature, sparse=True)

            # Each tangent input varies the input residual at the same position.
            slots = tuple(i for i, a in enumerate(domain.avals) if a.dtype != jax.dtypes.float0)

            def mixed(primals, directions):
                residuals, seeds = primals
                changes, dseeds = directions
                along = tuple(changes[i] for i in slots)
                bars = cotangents(residuals, seeds)
                curvature = curvature_along(residuals, along, seeds)
                # The incoming cotangent can itself vary, even at a zero seed.
                # The seed mask is a numerical zero test. Never transpose
                # that predicate: the transpose of the pullback is the JVP.
                present = tuple(seed is not None for seed in dseeds)
                positions = tuple(i for i, keep in enumerate(present) if keep)

                def propagate(fixed, active):
                    values = iter(active)
                    return transpose(
                        fixed, tuple(next(values) if keep else None for keep in present)
                    )

                def seed_bar(fixed, bars):
                    result = tangent(fixed, domain.pack(domain.unpack(bars)))
                    return tuple(result[i] for i in positions)

                propagated = linear(
                    residuals,
                    tuple(dseeds[i] for i in positions),
                    tangent=propagate,
                    transpose=seed_bar,
                    results=tuple(a for a in domain.avals if a.dtype != jax.dtypes.float0),
                )
                # The varied seeds are among the seeds, so an input the pullback
                # never reaches has neither a propagated change nor a curvature.
                values = tuple(
                    None if bar is None and c is None else b if c is None else c + b
                    for bar, c, b in zip(bars, curvature, propagated, strict=True)
                )
                bars = tuple(
                    jnp.zeros_like(v) if bar is None and v is not None else bar
                    for bar, v in zip(bars, values, strict=True)
                )
                if any(seed is not None and seed.ndim for seed in seeds):
                    # The status masks of a vector pullback cannot themselves
                    # be transposed. Keep forward batching for jax.hessian.
                    def refuse(*args):
                        raise Unsupported(
                            "Unsupported reverse-over-reverse for vector queries. Use jax.hessian"
                        )

                    reached = tuple(v for v in values if v is not None)
                    guarded = iter(
                        linear(
                            (),
                            reached,
                            tangent=lambda _, active: active,
                            transpose=refuse,
                            results=tuple(ShapedArray(v.shape, v.dtype) for v in reached),
                        )
                    )
                    values = tuple(None if v is None else next(guarded) for v in values)
                return bars, values

            tangent.curvature = curvature_along if second is not None else None
            tangent.positions = slots
            tangent.refusal = getattr(second, "refusal", None)
            tangent.estimated = getattr(second, "estimated", False)
            cotangents.linearize_pullback = mixed if second is not None else linearize_pullback
            active = domain.pack(directions)
            avals = tuple(a for a in codomain.avals if a.dtype != jax.dtypes.float0)
            derivatives = (
                linear(
                    (*inputs, *outputs),
                    active,
                    tangent=tangent,
                    transpose=cotangents,
                    results=avals,
                )
                if active and avals
                else tuple(jnp.zeros(a.shape, a.dtype) for a in avals)
            )
            return result, codomain.unpack(derivatives)

        wrapped.defjvp(derivative, symbolic_zeros=True)
        return wrapped

    def vjp(self, function, x, cotangent, *, has_aux=False):
        return _hilbert_vjp(function, x, cotangent, has_aux=has_aux)

    def jvp(self, function, x, tangent, *, like=None):
        if like is not None and not any(
            jnp.issubdtype(jnp.result_type(value), jnp.inexact) for value in jax.tree.leaves(x)
        ):
            return self.cotangent_fill(like, 0)
        return jax.jvp(function, (x,), (tangent,))[1]

    def output_spec(self, function, *arrays, abstract_only=False):
        result = jax.eval_shape(function, *arrays)
        if not isinstance(result, jax.ShapeDtypeStruct):
            raise TypeError("Expected the function to return one array")
        return result.shape, result.dtype

    @staticmethod
    def certification_issue(value):
        if isinstance(value, Tracer):
            return None  # The concrete-storage check refuses transformations.
        if len(value.devices()) != 1 or value.device.platform not in ("cpu", "gpu"):
            return "Unverified device or sharding for HIGHEST precision"
        for token in os.environ.get("XLA_FLAGS", "").split():
            name, _, setting = token.lstrip("-").casefold().partition("=")
            # XLA treats a bare boolean flag as enabled. Fail closed on unknown values.
            if name == "xla_cpu_enable_fast_math" and setting not in ("false", "0"):
                return "Unverified XLA fast math"

        # XLA parses its flags once. CompileOptions inherits those process defaults
        # even if the environment changed before Structax was imported.
        try:
            from jaxlib import xla_client

            options = xla_client.CompileOptions()
            debug = options.executable_build_options.debug_options
            if debug.xla_cpu_enable_fast_math is not False:
                return "Unverified XLA fast math"
        except (ImportError, AttributeError, RuntimeError):
            return "Cannot verify XLA fast math settings"
        return None

    @staticmethod
    def certification_matmul(a, b, like):
        # Override even a reduced jax_default_matmul_precision. Inputs have
        # already been widened exactly, including original host doubles.
        with jax.enable_x64(True):
            x, y = (jax.device_put(v, like.device) for v in (a, b))
            return np.asarray(jnp.matmul(x, y, precision=jax.lax.Precision.HIGHEST))

    @staticmethod
    def is_concrete(value):
        return not isinstance(value, jax.core.Tracer) and isinstance(
            value, (jax.Array, np.ndarray, np.generic, int, float, complex)
        )

    @staticmethod
    def check_traced_status(status, fail):
        @custom_vmap
        def check(codes):
            worst = jnp.max(codes, initial=0)
            jax.lax.cond(worst != 0, lambda s: io_callback(fail, None, s), lambda s: None, worst)
            return ()

        @check.def_vmap
        def check_batch(size, batched, codes):
            # Reduce all mapped lanes before deciding whether to call the host.
            return check(codes), ()

        check(status)

    @staticmethod
    def assert_status(status, message, fail):
        def verify(codes):
            if np.size(codes) and np.max(codes):
                fail(np.max(codes))

        jax.debug.callback(verify, status)

    def register(self, kind, data, static):
        jax_registration.register(kind, data, static)
