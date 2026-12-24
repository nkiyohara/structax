"""Common Array API operations and arithmetic promotion."""

import math
import operator
from functools import partial, wraps

import numpy as np


class ArrayAPIBackend:
    """Operations with identical names and semantics on the native namespaces."""

    @staticmethod
    def elementwise(xp):
        return {
            "isfinite": xp.isfinite,
            "logical_or": xp.logical_or,
            "logical_not": xp.logical_not,
            "real": xp.real,
            "_lti_expm1": xp.expm1,
            "slogdet": xp.linalg.slogdet,
        }


def working_dtype(*types):
    """The dtype a computation on values of these dtypes works in. Integers alone work
    in float64 when any is 64 bits wide, else in the backend's default real dtype; an
    integer meeting an inexact dtype takes the inexact one; inexact dtypes promote as
    usual, complex kept. With no sized input, the "real" or "complex" token."""
    sized = []
    complex_result = False
    for source in types:
        if source is None or isinstance(source, str) and source in ("real", "complex"):
            complex_result |= source == "complex"
        elif type(source) in (bool, int, float, complex):
            complex_result |= type(source) is complex
        else:
            sized.append(np.dtype(source))
    floating = [dtype for dtype in sized if dtype.kind in "fc"]
    if floating:
        dtype = np.result_type(*floating)
    elif any(dtype.kind in "iu" and dtype.itemsize >= 8 for dtype in sized):
        dtype = np.dtype(np.float64)
    else:
        return "complex" if complex_result else "real"
    return np.promote_types(dtype, np.complex64) if complex_result else dtype


def inexact_routine(function, *, dtype_of, cast, default, positions=None):
    @wraps(function)
    def run(*args, **options):
        positions_to_cast = range(len(args)) if positions is None else positions
        data = [args[i] for i in positions_to_cast]
        types = [dtype_of(x.dtype) if hasattr(x, "dtype") else x for x in data]
        dtype = working_dtype(*types)
        if isinstance(dtype, str):
            dtype = np.promote_types(default(), np.complex64) if dtype == "complex" else default()
        like = next((x for x in data if hasattr(x, "dtype")), None)
        converted = list(args)
        for i, source in zip(positions_to_cast, types, strict=True):
            if not isinstance(source, np.dtype) or source != dtype:
                converted[i] = cast(args[i], dtype, like)
        return function(*converted, **options)

    return run


def complex_parts(xp, real, imag):
    """The parts of a complex array, widened from half precision, which has no complex dtype."""
    if xp.isdtype(real.dtype, "complex floating"):
        raise TypeError("complex needs real parts")
    dtype = xp.promote_types(real.dtype, xp.float32)
    return xp.astype(real, dtype, copy=False), xp.astype(imag, dtype, copy=False)


def component_abs(xp, x):
    real = xp.abs(x.real)
    if xp.isdtype(x.dtype, "complex floating"):
        return xp.maximum(real, xp.abs(x.imag))
    return real


def is_zero(xp, bits, x):
    """Whether each real entry is stored as zero, from its bits without the sign. XLA, or a
    thread that flushes subnormal numbers, reads those as zero in a comparison."""
    if xp.isdtype(x.dtype, "complex floating"):
        raise TypeError("is_zero needs real entries")
    return (bits(x) << 1 if xp.isdtype(x.dtype, "real floating") else x) == 0


def any_subnormal(xp, bits, x, *, axis=None):
    """Whether any real entry is subnormal, from its bits without the sign. They are below
    those of the smallest normal number, which a compiler cannot turn into a comparison with
    zero as it can for a single value. The reduction is over all axes or over the given ones."""
    if not xp.isdtype(x.dtype, "real floating"):
        raise TypeError("any_subnormal needs real floating entries")
    digits = round(-math.log2(float(xp.finfo(x.dtype).eps)))
    magnitude = bits(x) << 1
    return xp.any((magnitude > 0) & (magnitude < 2 << digits), axis=axis)


def sum_squares(xp, x):
    def dot(v):
        return xp.einsum("i...,i...->...", v, v)

    if xp.isdtype(x.dtype, "complex floating"):
        return dot(x.real) + dot(x.imag)
    return dot(x)


class NativeOperations:
    """The operations of `Accuracy` on native inexact arrays, inside a backend's own loops.

    A complete kernel table does not exist yet when these loops are defined.
    """

    add, sub, mul, div = map(
        staticmethod, (operator.add, operator.sub, operator.mul, operator.truediv)
    )
    eq, ne, le = map(staticmethod, (operator.eq, operator.ne, operator.le))

    def __init__(self, xp, **routines):
        self.xp = xp
        self.component_abs = partial(component_abs, xp)
        self.sum_squares = partial(sum_squares, xp)
        self.__dict__.update(routines)

    def __getattr__(self, name):
        return getattr(self.xp, name)

    def maximum(self, a, b):
        # Namespaces disagree on a Python number as the second operand.
        if hasattr(b, "dtype"):
            return self.xp.maximum(a, b)
        return self.xp.where(a > b, a, b)

    def astype(self, x, *, dtype):
        return self.xp.astype(x, dtype)

    def ones(self, shape, *, dtype, like):
        return self.xp.ones(shape, dtype=like.dtype, device=getattr(like, "device", None))
