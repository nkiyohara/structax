"""Binary scaling and residual checks on JAX arrays, for the kernel table and native loops."""

import jax
import jax.numpy as jnp
from jax.core import ShapedArray
from jax.extend.core import Primitive
from jax.interpreters import ad, batching, mlir

from .accuracy import Accuracy
from .array_api import NativeOperations


def physical_dtype(dtype):
    return jax.dtypes.canonicalize_dtype(dtype)


# XLA 0.12.1 reorders the entries of a transposed constant when it folds their bits, after
# an elementwise operation such as abs or real. A vector has one layout, so the kernels that
# read bits take vectors.
def frexp(x):
    mantissa, exponent = jnp.frexp(x.reshape(-1))
    return mantissa.reshape(x.shape), exponent.reshape(x.shape)


@jax.custom_jvp
def _scale_by_powers(flat, powers):
    if flat.dtype.kind == "c":
        return jax.lax.complex(jnp.ldexp(flat.real, powers), jnp.ldexp(flat.imag, powers))
    return jnp.ldexp(flat, powers)


@_scale_by_powers.defjvp
def _scale_by_powers_jvp(primals, tangents):
    """Scale the tangent by 2ⁿ with up to three normal powers of two.

    JAX 0.10 differentiates jnp.ldexp through its own value, which passes zeros through
    unscaled, so its transpose is wrong wherever the cotangent meets a zero. Each factor
    is a normal power of two written from its exponent bits, so a zero tangent or
    cotangent stays zero for every n. The barrier keeps XLA from multiplying the factors
    together first, which can overflow to infinity and give 0 · ∞. An exponent within
    the normal range takes one exact factor. Three factors move any finite number past
    the whole range, as ldexp does. The parts of a complex tangent scale apart: JAX 0.10
    multiplies it by a real factor as by a complex one, which gives ∞ · 0 in the
    imaginary part once the real part overflows.
    """
    flat, powers = primals
    change = tangents[0]
    real = flat.real.dtype
    info = jnp.finfo(real)
    bits = jnp.dtype(f"int{info.bits}")
    factors = []
    for _ in range(3):
        part = jnp.clip(powers, info.minexp, info.maxexp - 1)
        biased = (part.astype(bits) + (info.maxexp - 1)) << info.nmant
        factors.append(jax.lax.bitcast_convert_type(biased, real))
        powers = powers - part
    parts = (change.real, change.imag) if change.dtype.kind == "c" else (change,)
    for factor in jax.lax.optimization_barrier(factors):
        parts = tuple(x * factor for x in parts)
    change = jax.lax.complex(*parts) if len(parts) == 2 else parts[0]
    return _scale_by_powers(*primals), change


def _exponents(exponent):
    """Signed 32-bit exponents. Those beyond ±2¹² move every finite number past the range
    of its dtype, so they saturate there, in their own dtype, without wrapping."""
    exponent = jnp.asarray(exponent)
    info, bound = jnp.iinfo(exponent.dtype), 1 << 12
    if info.max > bound:
        exponent = jnp.minimum(exponent, bound)
    if info.min < -bound:
        exponent = jnp.maximum(exponent, -bound)
    return exponent.astype(jnp.int32)


def ldexp(x, exponent):
    x, exponent = jnp.broadcast_arrays(x, _exponents(exponent))
    return _scale_by_powers(x.reshape(-1), exponent.reshape(-1)).reshape(x.shape)


def _is_zero_real_jax(x):
    bits = jnp.dtype(f"uint{jnp.finfo(x.dtype).bits}")
    raw = jax.lax.bitcast_convert_type(x.reshape(-1), bits).reshape(x.shape)
    return (raw << 1) == 0


def _exact_nonzero_jax(x):
    if x.dtype.kind == "c":
        return ~_is_zero_real_jax(x.real) | ~_is_zero_real_jax(x.imag)
    return ~_is_zero_real_jax(x)


def _component_abs_jax(x):
    if x.dtype.kind == "c":
        return jnp.maximum(jnp.abs(x.real), jnp.abs(x.imag))
    return jnp.abs(x)


def _floor_exp_jax(x, nz, mag):
    info = jnp.finfo(mag.dtype)
    _, exp = frexp(jnp.where(jnp.isfinite(mag), mag, 0))
    normal_exp = jnp.where(nz, exp - 1, 0)
    is_sub = nz & (mag < float(info.tiny))
    return jnp.where(is_sub, info.minexp - 1, normal_exp).astype(jnp.int32)


def _cancel_opposing3_jax(e1, e2, e3):
    zero = jnp.int32(0)
    one = jnp.int32(1)
    c12 = jnp.minimum(jnp.maximum(e1, zero), jnp.maximum(-e2, zero)) - jnp.minimum(
        jnp.maximum(-e1, zero), jnp.maximum(e2, zero)
    )
    e1 = e1 - c12
    e2 = e2 + c12
    et = e1 + e2 + e3
    pos = et >= zero
    w1 = jnp.where(pos, jnp.maximum(e1, zero), jnp.maximum(-e1, zero))
    w2 = jnp.where(pos, jnp.maximum(e2, zero), jnp.maximum(-e2, zero))
    w3 = jnp.where(pos, jnp.maximum(e3, zero), jnp.maximum(-e3, zero))
    total = jnp.where(pos, et, -et)
    denom = jnp.maximum(w1 + w2 + w3, one)
    r1 = (w1 * total) // denom
    r2 = (w2 * total) // denom
    r3 = (w3 * total) // denom
    rem = total - r1 - r2 - r3
    add1 = jnp.minimum(rem, w1 - r1)
    r1 = r1 + add1
    rem = rem - add1
    add2 = jnp.minimum(rem, w2 - r2)
    r2 = r2 + add2
    r3 = r3 + (rem - add2)
    return jnp.where(pos, r1, -r1), jnp.where(pos, r2, -r2), jnp.where(pos, r3, -r3)


def _scale_pow2_jax(x, shift):
    s1 = shift // 2
    s2 = shift - s1
    if x.dtype.kind == "c":
        r = jnp.ldexp(jnp.ldexp(x.real, s1), s2)
        im = jnp.ldexp(jnp.ldexp(x.imag, s1), s2)
        return jax.lax.complex(r, im)
    return jnp.ldexp(jnp.ldexp(x, s1), s2)


def _balanced_mul3_jax(a, b, c):
    a_det = jax.lax.stop_gradient(a)
    b_det = jax.lax.stop_gradient(b)
    c_det = jax.lax.stop_gradient(c)
    ma = _component_abs_jax(a_det)
    mb = _component_abs_jax(b_det)
    mc = _component_abs_jax(c_det)
    fin_a, fin_b, fin_c = jnp.isfinite(ma), jnp.isfinite(mb), jnp.isfinite(mc)
    all_fin = fin_a & fin_b & fin_c
    nz_a = _exact_nonzero_jax(a_det) & fin_a
    nz_b = _exact_nonzero_jax(b_det) & fin_b
    nz_c = _exact_nonzero_jax(c_det) & fin_c
    zero_i = jnp.int32(0)
    ea = jnp.where(all_fin & nz_a, _floor_exp_jax(a_det, nz_a, ma), zero_i)
    eb = jnp.where(all_fin & nz_b, _floor_exp_jax(b_det, nz_b, mb), zero_i)
    ec = jnp.where(all_fin & nz_c, _floor_exp_jax(c_det, nz_c, mc), zero_i)
    t1, t2, t3 = _cancel_opposing3_jax(ea, eb, ec)
    a_s = _scale_pow2_jax(a, t1 - ea)
    b_s = _scale_pow2_jax(b, t2 - eb)
    c_s = _scale_pow2_jax(c, t3 - ec)
    swap_bc = all_fin & ((nz_a & nz_b & ~nz_c) | (~nz_a & ~nz_b & nz_c))
    p2 = jnp.where(swap_bc, c_s, b_s)
    p3 = jnp.where(swap_bc, b_s, c_s)
    return (a_s * p2) * p3


_scaled_mul3_linear_p = Primitive("structax_scaled_mul3_linear")


def _scaled_mul3_linear_impl(da, db, dc, a, b, c):
    return (
        _balanced_mul3_jax(da, b, c) + _balanced_mul3_jax(a, db, c) + _balanced_mul3_jax(a, b, dc)
    )


def _scaled_mul3_linear_abstract(da, db, dc, a, b, c):
    return ShapedArray(a.shape, a.dtype)


def _scaled_mul3_linear_jvp(primals, tangents):
    da, db, dc, a, b, c = primals
    dda, ddb, ddc, ta, tb, tc = tangents
    out = _scaled_mul3_linear_p.bind(da, db, dc, a, b, c)
    zero = jnp.zeros_like(a)

    def _active(t):
        return t is not None and not isinstance(t, ad.Zero)

    def _val(t):
        return t if _active(t) else zero

    acc = None
    for t_args, p_args in (
        ((dda, ddb, ddc), (a, b, c)),
        ((None, tb, tc), (da, b, c)),
        ((ta, None, tc), (a, db, c)),
        ((ta, tb, None), (a, b, dc)),
    ):
        if any(_active(t) for t in t_args):
            term = _scaled_mul3_linear_p.bind(
                _val(t_args[0]), _val(t_args[1]), _val(t_args[2]), *p_args
            )
            acc = term if acc is None else acc + term
    return out, (jnp.zeros_like(out) if acc is None else acc)


def _scaled_mul3_linear_transpose(g, da, db, dc, a, b, c):
    if isinstance(g, ad.Zero):
        return tuple(
            ad.Zero(x.aval) if ad.is_undefined_primal(x) else None for x in (da, db, dc, a, b, c)
        )
    bar_da = _scaled_mul3_core(g, b, c) if ad.is_undefined_primal(da) else None
    bar_db = _scaled_mul3_core(g, a, c) if ad.is_undefined_primal(db) else None
    bar_dc = _scaled_mul3_core(g, a, b) if ad.is_undefined_primal(dc) else None
    return (bar_da, bar_db, bar_dc, None, None, None)


def _scaled_mul3_linear_batch(args, axes):
    size = next(x.shape[d] for x, d in zip(args, axes, strict=True) if d is not None)
    moved = [
        jnp.broadcast_to(jnp.expand_dims(x, 0), (size, *x.shape))
        if d is None
        else jnp.moveaxis(x, d, 0)
        for x, d in zip(args, axes, strict=True)
    ]
    return _scaled_mul3_linear_p.bind(*moved), 0


_scaled_mul3_linear_p.def_impl(_scaled_mul3_linear_impl)
_scaled_mul3_linear_p.def_abstract_eval(_scaled_mul3_linear_abstract)
mlir.register_lowering(
    _scaled_mul3_linear_p, mlir.lower_fun(_scaled_mul3_linear_impl, multiple_results=False)
)
ad.primitive_jvps[_scaled_mul3_linear_p] = _scaled_mul3_linear_jvp
ad.primitive_transposes[_scaled_mul3_linear_p] = _scaled_mul3_linear_transpose
batching.primitive_batchers[_scaled_mul3_linear_p] = _scaled_mul3_linear_batch


@jax.custom_jvp
def _scaled_mul3_core(a, b, c):
    return _balanced_mul3_jax(a, b, c)


@_scaled_mul3_core.defjvp
def _scaled_mul3_core_jvp(primals, tangents):
    a, b, c = primals
    da, db, dc = tangents
    return _scaled_mul3_core(a, b, c), _scaled_mul3_linear_p.bind(da, db, dc, a, b, c)


def scaled_mul3(a, b, c):
    """Overflow/underflow-safe triple product with runtime-cotangent-balanced AD."""
    dtype = jnp.result_type(a, b, c)
    if not jnp.issubdtype(dtype, jnp.inexact):
        dtype = jnp.result_type(dtype, jnp.float32)
    a, b, c = jnp.broadcast_arrays(
        jnp.asarray(a, dtype=dtype),
        jnp.asarray(b, dtype=dtype),
        jnp.asarray(c, dtype=dtype),
    )
    return _scaled_mul3_core(a, b, c)


accuracy = Accuracy(
    NativeOperations(jnp, frexp=frexp, ldexp=ldexp, complex=jax.lax.complex),
    lambda x: physical_dtype(getattr(x, "dtype", x)),
    lambda: jnp.result_type(float),
)
