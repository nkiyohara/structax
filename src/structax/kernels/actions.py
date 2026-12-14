from dataclasses import dataclass
from functools import wraps
from math import prod

import numpy as np
from array_api_compat import array_namespace, is_torch_namespace

from ..backends import canonical_dtype
from ..errors import Unsupported
from .array import arange, eq, where, zeros
from .cost import Poly
from .declare import kernel
from .library import Kernels


def _static_function(operation):
    @wraps(operation)
    def apply(function, vector, *inputs, **options):
        return operation(vector, *inputs, function=function, **options)

    return apply


def _action_work(x, shape):
    columns = x.shape[1] if len(x.shape) == 2 else 1
    rows = int(shape[0]) if shape else 1
    length = int(x.shape[0]) if x.shape else 1
    return Poly.symbol("fn", rows * length) * columns


def _call_work(x, *inputs, function, shape, **options):
    if isinstance(function, _GridCoordinate):
        operations = 26 if function.dtype == np.dtype("uint64") else 4
        return operations * prod(shape)
    return _action_work(x, shape)


def _call_memory(x, *inputs, function, shape, **options):
    if isinstance(function, _GridCoordinate):
        buffers = 8 if function.dtype == np.dtype("uint64") else 3
        return buffers * prod(shape)
    return prod(shape)


@_static_function
@kernel(
    result=lambda x, *inputs, shape, dtype, **_: (shape, dtype),
    flops=_call_work,
    depth=lambda *args, **kwargs: 1,
    kernel_class="other",
    memory=_call_memory,
)
def call(x, *inputs, function, shape, dtype): ...


@kernel(
    name="call_if",
    result=lambda predicate, x, *inputs, shape, dtype, **_: (shape, dtype),
    flops=lambda predicate, x, *inputs, **options: _call_work(x, *inputs, **options),
    memory=lambda predicate, x, *inputs, **options: _call_memory(x, *inputs, **options),
)
def _call_if(predicate, x, *inputs, function, shape, dtype): ...


def call_if(predicate, function, x, *inputs, shape, dtype):
    """Evaluate a callback for a true scalar predicate, otherwise return zeros.

    The result has the declared shape and dtype. Cost is bounded by an active call.
    Both branches must trace under JAX transformations.
    """
    if isinstance(predicate, bool):
        predicate = np.bool_(predicate)
    if getattr(predicate, "shape", None) != () or canonical_dtype(predicate) != np.dtype("bool"):
        raise TypeError("call_if requires a scalar boolean predicate")
    return _call_if(predicate, x, *inputs, function=function, shape=shape, dtype=dtype)


@_static_function
@kernel(
    result=lambda y, *inputs, like, **_: like,
    flops=lambda y, *inputs, like, **_: _action_work(y, like[0]),
)
def call_adjoint(y, *inputs, function, like, adjoint=None): ...


def _unsigned_divide(x, divisor, xp):
    """Unsigned division on the signed representation of a 64-bit word."""
    top = 1 << 63
    if divisor == 1:
        return x
    if divisor >= top:
        return xp.astype((x < 0) & (x >= divisor - 2 * top), x.dtype)
    quotient = 2 * (((x >> 1) & (top - 1)) // divisor)
    remainder = x - quotient * divisor
    return quotient + xp.astype((remainder < 0) | (remainder >= divisor), x.dtype)


@dataclass(frozen=True)
class _GridCoordinate:
    stride: int
    width: int | None
    dtype: np.dtype

    def __call__(self, indices):
        if self.dtype.kind == "u" and is_torch_namespace(xp := array_namespace(indices)):
            values = xp.astype(indices, xp.int64)
            if self.dtype.itemsize == 8:
                coordinate = _unsigned_divide(values, self.stride, xp)
                if self.width is not None:
                    divisor = self.width if self.width < 1 << 63 else self.width - (1 << 64)
                    coordinate = coordinate - _unsigned_divide(coordinate, self.width, xp) * divisor
            else:
                coordinate = values // self.stride
                if self.width is not None:
                    coordinate = coordinate % self.width
            return xp.astype(coordinate, indices.dtype)
        coordinate = indices // self.dtype.type(self.stride)
        return coordinate if self.width is None else coordinate % self.dtype.type(self.width)


def grid_coordinates(indices, widths):
    """Decode flat row-major indices using a static grid shape."""
    dtype = canonical_dtype(indices)
    largest = np.iinfo(dtype).max
    coordinates = []
    stride = 1
    for width in reversed(tuple(map(int, widths))):
        if width <= 1 or stride > largest:
            coordinate = zeros(indices.shape, dtype=dtype, like=indices)
        elif width > largest and stride == 1:
            coordinate = indices
        else:
            coordinate = call(
                _GridCoordinate(stride, width if width <= largest // stride else None, dtype),
                indices,
                shape=indices.shape,
                dtype=dtype,
            )
        coordinates.append(coordinate)
        stride *= width
    return tuple(reversed(coordinates))


def grid_range(widths, *, start, count):
    """Decode a flat range without storing a large starting index in an array."""
    widths = tuple(map(int, widths))
    indices = arange(n=count)
    largest = np.iinfo(canonical_dtype(indices)).max
    if not start or start + int(count) - 1 <= largest:
        return grid_coordinates(indices + start if start else indices, widths)

    coordinates = grid_coordinates(indices, widths)
    result = []
    carry = None
    for base, width in reversed(tuple(zip(coordinates, widths, strict=True))):
        start, digit = divmod(start, width)
        if width - 1 > largest:
            raise Unsupported("a Kronecker axis is too wide for offset coordinate decoding")
        if carry is not None:
            rollover = eq(base, width - 1) & carry
            base = where(rollover, 0, base + carry)
            carry = rollover
        if digit:
            gap = width - digit
            rollover = base >= gap
            base = where(rollover, base - gap, base + digit)
            carry = rollover if carry is None else where(rollover, True, carry)
        result.append(base)
    return tuple(reversed(result))


KERNELS = Kernels(
    _call_if,
    call,
    call_adjoint,
)
