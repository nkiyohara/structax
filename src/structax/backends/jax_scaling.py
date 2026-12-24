"""Binary scaling and residual checks on JAX arrays, for the kernel table and native loops."""

import jax
import jax.numpy as jnp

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


accuracy = Accuracy(
    NativeOperations(jnp, frexp=frexp, ldexp=ldexp, complex=jax.lax.complex),
    lambda x: physical_dtype(getattr(x, "dtype", x)),
    lambda: jnp.result_type(float),
)
