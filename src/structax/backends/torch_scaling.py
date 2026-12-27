"""Binary scaling and residual checks on tensors, for the kernel table and native loops."""

from functools import partial

import array_api_compat.torch as xp
import numpy as np
import torch

from .accuracy import Accuracy, residual_format
from .array_api import (
    NativeOperations,
    cancel_opposing3,
    component_abs,
    expand_complex_mul3,
    sum_squares,
)


def numpy_dtype(dtype):
    return np.dtype(str(dtype).removeprefix("torch."))


def reads_parts(function):
    """Resolve a lazy conjugate first. Its imaginary part is a negative view, which
    `torch.func.vmap` cannot batch."""

    def run(x, *args):
        lazy = isinstance(x, torch.Tensor) and x.is_complex()
        return function(x.resolve_conj() if lazy else x, *args)

    return run


@torch.compiler.allow_in_graph
class _Ldexp(torch.autograd.Function):
    """Binary scaling with an explicit batch axis on both operands."""

    @staticmethod
    def forward(x, exponent):
        if x.is_complex():
            return torch.complex(torch.ldexp(x.real, exponent), torch.ldexp(x.imag, exponent))
        return torch.ldexp(x, exponent)

    @staticmethod
    def setup_context(ctx, inputs, output):
        _, exponent = inputs
        ctx.save_for_backward(exponent)
        ctx.save_for_forward(exponent)

    @staticmethod
    def backward(ctx, gradient):
        (exponent,) = ctx.saved_tensors
        return _Ldexp.apply(gradient, exponent), None

    @staticmethod
    def jvp(ctx, tangent, exponent_tangent):
        (exponent,) = ctx.saved_tensors
        return _Ldexp.apply(tangent, exponent)

    @staticmethod
    def vmap(info, in_dims, x, exponent):
        def leading(value, dim):
            return (
                value.expand((info.batch_size, *value.shape))
                if dim is None
                else value.movedim(dim, 0)
            )

        x, exponent = (leading(value, dim) for value, dim in zip((x, exponent), in_dims))
        return _Ldexp.apply(x, exponent), 0


def ldexp(x, exponent):
    if exponent.is_floating_point() or exponent.is_complex():
        raise TypeError("ldexp needs integer exponents")
    # Native ldexp allocates from x, so an exponent-only batch needs its own rule.
    return _Ldexp.apply(*torch.broadcast_tensors(x, exponent))


def frexp(x):
    mantissa, exponent = torch.frexp(x)
    if torch.compiler.is_compiling() and x.dtype == torch.float64:
        # The compiler for CPUs rejects the integer output of a vectorized frexp. These
        # are the exponent bits, after a multiplication that makes subnormal numbers normal.
        small = x.abs() < torch.finfo(x.dtype).tiny
        bits = (x * torch.where(small, 2.0**54, 1.0)).view(torch.int64)
        shift = torch.where(small, 1022 + 54, 1022)
        biased = (bits >> 52) & 2047
        # An infinite or undefined number has no exponent, and neither has zero.
        absent = torch.eq(x, 0) | torch.eq(biased, 2047)
        exponent = torch.where(absent, 0, biased - shift).to(torch.int32)
    return mantissa, exponent


def _floor_exp_torch(nz, mag):
    info = np.finfo(numpy_dtype(mag.dtype))
    _, exp = frexp(torch.where(torch.isfinite(mag), mag, torch.zeros_like(mag)))
    exp = exp.to(torch.int32)
    zero_i = torch.zeros((), dtype=torch.int32, device=mag.device)
    normal_exp = torch.where(nz, exp - 1, zero_i)
    is_sub = nz & (mag < float(info.tiny))
    min_sub = torch.full((), int(info.minexp) - 1, dtype=torch.int32, device=mag.device)
    return torch.where(is_sub, min_sub, normal_exp)


def _torch_floor_div(a, b):
    return torch.div(a, b, rounding_mode="floor")


def _scale_pow2_torch(x, shift):
    s1 = _torch_floor_div(shift, 2)
    s2 = shift - s1
    return torch.ldexp(torch.ldexp(x, s1), s2)


def _balanced_mul3_torch(a, b, c):
    ma, mb, mc = a.abs(), b.abs(), c.abs()
    fin_a, fin_b, fin_c = torch.isfinite(ma), torch.isfinite(mb), torch.isfinite(mc)
    all_fin = fin_a & fin_b & fin_c
    nz_a = (a != 0) & fin_a
    nz_b = (b != 0) & fin_b
    nz_c = (c != 0) & fin_c
    zero_i = torch.zeros((), dtype=torch.int32, device=a.device)
    ea = torch.where(all_fin & nz_a, _floor_exp_torch(nz_a, ma), zero_i)
    eb = torch.where(all_fin & nz_b, _floor_exp_torch(nz_b, mb), zero_i)
    ec = torch.where(all_fin & nz_c, _floor_exp_torch(nz_c, mc), zero_i)
    t1, t2, t3 = cancel_opposing3(torch, ea, eb, ec, floor_div=_torch_floor_div)
    a_s = _scale_pow2_torch(a, t1 - ea)
    b_s = _scale_pow2_torch(b, t2 - eb)
    c_s = _scale_pow2_torch(c, t3 - ec)
    swap_bc = all_fin & ((nz_a & nz_b & ~nz_c) | (~nz_a & ~nz_b & nz_c))
    p2 = torch.where(swap_bc, c_s, b_s)
    p3 = torch.where(swap_bc, b_s, c_s)
    return (a_s * p2) * p3


@torch.compiler.allow_in_graph
class _ScaledMul3(torch.autograd.Function):
    """Overflow/underflow-safe real triple product with runtime-cotangent-balanced AD."""

    @staticmethod
    def forward(a, b, c):
        return _balanced_mul3_torch(a, b, c)

    @staticmethod
    def setup_context(ctx, inputs, output):
        a, b, c = inputs
        ctx.save_for_backward(a, b, c)
        ctx.save_for_forward(a, b, c)

    @staticmethod
    def backward(ctx, grad_output):
        a, b, c = ctx.saved_tensors
        ga = _real_scaled_mul3_torch(grad_output, b, c) if ctx.needs_input_grad[0] else None
        gb = _real_scaled_mul3_torch(grad_output, a, c) if ctx.needs_input_grad[1] else None
        gc = _real_scaled_mul3_torch(grad_output, a, b) if ctx.needs_input_grad[2] else None
        return ga, gb, gc

    @staticmethod
    def jvp(ctx, da, db, dc):
        a, b, c = ctx.saved_tensors
        out = None
        if da is not None:
            term = _real_scaled_mul3_torch(da, b, c)
            out = term if out is None else out + term
        if db is not None:
            term = _real_scaled_mul3_torch(a, db, c)
            out = term if out is None else out + term
        if dc is not None:
            term = _real_scaled_mul3_torch(a, b, dc)
            out = term if out is None else out + term
        if out is None:
            out = torch.zeros_like(a)
        return out

    @staticmethod
    def vmap(info, in_dims, a, b, c):
        def leading(value, dim):
            return (
                value.expand((info.batch_size, *value.shape))
                if dim is None
                else value.movedim(dim, 0)
            )

        a, b, c = (leading(value, dim) for value, dim in zip((a, b, c), in_dims))
        return _ScaledMul3.apply(a, b, c), 0


def _real_scaled_mul3_torch(a, b, c):
    # Use broadcast_shapes + expand so functorch / is_grads_batched=True batching works.
    shape = torch.broadcast_shapes(a.shape, b.shape, c.shape)
    if a.shape != shape:
        a = a.expand(shape)
    if b.shape != shape:
        b = b.expand(shape)
    if c.shape != shape:
        c = c.expand(shape)
    return _ScaledMul3.apply(a, b, c)


def _real_dtype_torch(dt):
    if dt == torch.complex64:
        return torch.float32
    if dt == torch.complex128:
        return torch.float64
    if dt.is_floating_point:
        return dt
    return None


def scaled_mul3(a, b, c):
    """Overflow/underflow-safe triple product with runtime-cotangent-balanced AD."""
    tensors = [x for x in (a, b, c) if isinstance(x, torch.Tensor)]
    device = tensors[0].device
    real_dtypes = [rd for t in tensors if (rd := _real_dtype_torch(t.dtype)) is not None]
    if real_dtypes:
        real_dtype = real_dtypes[0]
        for rd in real_dtypes[1:]:
            real_dtype = torch.promote_types(real_dtype, rd)
    else:
        real_dtype = torch.get_default_dtype()
    any_complex = any(
        (
            x.is_complex()
            if isinstance(x, torch.Tensor)
            else isinstance(x, (complex, np.complexfloating))
        )
        for x in (a, b, c)
    )

    def _to_real(x):
        if isinstance(x, torch.Tensor):
            return x if x.dtype == real_dtype else x.to(real_dtype)
        return torch.tensor(float(x), dtype=real_dtype, device=device)

    if not any_complex:
        return _real_scaled_mul3_torch(_to_real(a), _to_real(b), _to_real(c))

    complex_dtype = torch.complex64 if real_dtype == torch.float32 else torch.complex128

    def _parts(x):
        if isinstance(x, torch.Tensor):
            if x.is_complex():
                z = x if x.dtype == complex_dtype else x.to(complex_dtype)
                z = z.resolve_conj()
                return (z.real, z.imag)
            return (_to_real(x),)
        if isinstance(x, (complex, np.complexfloating)):
            return (
                torch.tensor(float(x.real), dtype=real_dtype, device=device),
                torch.tensor(float(x.imag), dtype=real_dtype, device=device),
            )
        return (_to_real(x),)

    return expand_complex_mul3(
        _real_scaled_mul3_torch, torch.complex, _parts(a), _parts(b), _parts(c)
    )


@torch.compiler.assume_constant_result
def _residual_format(a_dtype, b_dtype):
    # Dynamo replaces np.result_type by a tensor operation, which returns no tensor here.
    return residual_format(numpy_dtype(a_dtype), numpy_dtype(b_dtype))


class _TensorAccuracy(Accuracy):
    def _residual_format(self, a_x, b):
        return _residual_format(a_x.dtype, b.dtype)


accuracy = _TensorAccuracy(
    # The compatible namespace asks for a result type when it meets a scalar tensor,
    # which Dynamo cannot trace. The native functions promote by themselves.
    NativeOperations(
        torch,
        max=torch.amax,
        frexp=frexp,
        ldexp=reads_parts(ldexp),
        real=reads_parts(torch.real),
        imag=reads_parts(torch.imag),
        component_abs=reads_parts(partial(component_abs, xp)),
        sum_squares=reads_parts(partial(sum_squares, xp)),
        astype=lambda x, *, dtype: x.to(getattr(torch, np.dtype(dtype).name)),
    ),
    lambda x: numpy_dtype(getattr(x, "dtype", x)),
    lambda: numpy_dtype(torch.get_default_dtype()),
)
