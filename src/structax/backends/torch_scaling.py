"""Binary scaling and residual checks on tensors, for the kernel table and native loops."""

from functools import partial

import array_api_compat.torch as xp
import numpy as np
import torch

from .accuracy import Accuracy, residual_format
from .array_api import NativeOperations, component_abs, sum_squares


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


def _conj_resolved(x):
    return x.conj().resolve_conj() if x.is_complex() else x


def _exact_nonzero_torch(x):
    if x.is_complex():
        return (x.real != 0) | (x.imag != 0)
    return x != 0


def _component_abs_torch(x):
    if x.is_complex():
        return torch.maximum(x.real.abs(), x.imag.abs())
    return x.abs()


def _floor_exp_torch(x, nz, mag):
    info = np.finfo(numpy_dtype(mag.dtype))
    _, exp = frexp(torch.where(torch.isfinite(mag), mag, torch.zeros_like(mag)))
    exp = exp.to(torch.int32)
    zero_i = torch.zeros((), dtype=torch.int32, device=x.device)
    normal_exp = torch.where(nz, exp - 1, zero_i)
    is_sub = nz & (mag < float(info.tiny))
    min_sub = torch.full((), int(info.minexp) - 1, dtype=torch.int32, device=x.device)
    return torch.where(is_sub, min_sub, normal_exp)


def _cancel_opposing3_torch(e1, e2, e3):
    zero = torch.zeros((), dtype=torch.int32, device=e1.device)
    one = torch.ones((), dtype=torch.int32, device=e1.device)
    c12 = torch.minimum(torch.maximum(e1, zero), torch.maximum(-e2, zero)) - torch.minimum(
        torch.maximum(-e1, zero), torch.maximum(e2, zero)
    )
    e1 = e1 - c12
    e2 = e2 + c12
    et = e1 + e2 + e3
    pos = et >= zero
    w1 = torch.where(pos, torch.maximum(e1, zero), torch.maximum(-e1, zero))
    w2 = torch.where(pos, torch.maximum(e2, zero), torch.maximum(-e2, zero))
    w3 = torch.where(pos, torch.maximum(e3, zero), torch.maximum(-e3, zero))
    total = torch.where(pos, et, -et)
    denom = torch.maximum(w1 + w2 + w3, one)
    r1 = torch.div(w1 * total, denom, rounding_mode="floor")
    r2 = torch.div(w2 * total, denom, rounding_mode="floor")
    r3 = torch.div(w3 * total, denom, rounding_mode="floor")
    rem = total - r1 - r2 - r3
    add1 = torch.minimum(rem, w1 - r1)
    r1 = r1 + add1
    rem = rem - add1
    add2 = torch.minimum(rem, w2 - r2)
    r2 = r2 + add2
    r3 = r3 + (rem - add2)
    return torch.where(pos, r1, -r1), torch.where(pos, r2, -r2), torch.where(pos, r3, -r3)


def _scale_pow2_torch(x, shift):
    s1 = torch.div(shift, 2, rounding_mode="floor")
    s2 = shift - s1
    if x.is_complex():
        r = torch.ldexp(torch.ldexp(x.real, s1), s2)
        im = torch.ldexp(torch.ldexp(x.imag, s1), s2)
        return torch.complex(r, im)
    return torch.ldexp(torch.ldexp(x, s1), s2)


def _balanced_mul3_torch(a, b, c):
    a_det, b_det, c_det = a.detach(), b.detach(), c.detach()
    ma = _component_abs_torch(a_det)
    mb = _component_abs_torch(b_det)
    mc = _component_abs_torch(c_det)
    fin_a, fin_b, fin_c = torch.isfinite(ma), torch.isfinite(mb), torch.isfinite(mc)
    all_fin = fin_a & fin_b & fin_c
    nz_a = _exact_nonzero_torch(a_det) & fin_a
    nz_b = _exact_nonzero_torch(b_det) & fin_b
    nz_c = _exact_nonzero_torch(c_det) & fin_c
    zero_i = torch.zeros((), dtype=torch.int32, device=a.device)
    ea = torch.where(all_fin & nz_a, _floor_exp_torch(a_det, nz_a, ma), zero_i)
    eb = torch.where(all_fin & nz_b, _floor_exp_torch(b_det, nz_b, mb), zero_i)
    ec = torch.where(all_fin & nz_c, _floor_exp_torch(c_det, nz_c, mc), zero_i)
    t1, t2, t3 = _cancel_opposing3_torch(ea, eb, ec)
    a_s = _scale_pow2_torch(a, t1 - ea)
    b_s = _scale_pow2_torch(b, t2 - eb)
    c_s = _scale_pow2_torch(c, t3 - ec)
    swap_bc = all_fin & ((nz_a & nz_b & ~nz_c) | (~nz_a & ~nz_b & nz_c))
    p2 = torch.where(swap_bc, c_s, b_s)
    p3 = torch.where(swap_bc, b_s, c_s)
    return (a_s * p2) * p3


@torch.compiler.allow_in_graph
class _ScaledMul3(torch.autograd.Function):
    """Overflow/underflow-safe triple product with runtime-cotangent-balanced AD."""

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
        ga = (
            scaled_mul3(grad_output, _conj_resolved(b), _conj_resolved(c))
            if ctx.needs_input_grad[0]
            else None
        )
        gb = (
            scaled_mul3(grad_output, _conj_resolved(a), _conj_resolved(c))
            if ctx.needs_input_grad[1]
            else None
        )
        gc = (
            scaled_mul3(grad_output, _conj_resolved(a), _conj_resolved(b))
            if ctx.needs_input_grad[2]
            else None
        )
        return ga, gb, gc

    @staticmethod
    def jvp(ctx, da, db, dc):
        a, b, c = ctx.saved_tensors
        out = None
        if da is not None:
            term = scaled_mul3(da, b, c)
            out = term if out is None else out + term
        if db is not None:
            term = scaled_mul3(a, db, c)
            out = term if out is None else out + term
        if dc is not None:
            term = scaled_mul3(a, b, dc)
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


def scaled_mul3(a, b, c):
    """Overflow/underflow-safe triple product with runtime-cotangent-balanced AD."""
    ref = next(x for x in (a, b, c) if isinstance(x, torch.Tensor))
    a = a if isinstance(a, torch.Tensor) else torch.as_tensor(a, device=ref.device)
    b = b if isinstance(b, torch.Tensor) else torch.as_tensor(b, device=ref.device)
    c = c if isinstance(c, torch.Tensor) else torch.as_tensor(c, device=ref.device)
    dtype = torch.promote_types(torch.promote_types(a.dtype, b.dtype), c.dtype)
    if not (dtype.is_floating_point or dtype.is_complex):
        dtype = torch.get_default_dtype()
    a = a.to(dtype)
    b = b.to(dtype)
    c = c.to(dtype)
    if a.is_complex():
        a = a.resolve_conj()
        b = b.resolve_conj()
        c = c.resolve_conj()
    a, b, c = torch.broadcast_tensors(a, b, c)
    return _ScaledMul3.apply(a, b, c)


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
