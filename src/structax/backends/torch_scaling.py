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
