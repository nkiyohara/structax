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


def cancel_opposing3(xp, e1, e2, e3, *, floor_div=operator.floordiv):
    """Monotonically cancel opposing binary exponents so ``t1 + t2 + t3 == e1 + e2 + e3``.

    Cancels opposing signs in ``(e1, e2)`` first (matching ``(A * B) * C`` order), then
    cancels remaining opposing exponents proportionally toward zero.
    """
    zero = xp.zeros_like(e1)
    one = xp.ones_like(e1)
    c12 = xp.minimum(xp.maximum(e1, zero), xp.maximum(-e2, zero)) - xp.minimum(
        xp.maximum(-e1, zero), xp.maximum(e2, zero)
    )
    e1 = e1 - c12
    e2 = e2 + c12
    et = e1 + e2 + e3
    pos = et >= zero
    w1 = xp.where(pos, xp.maximum(e1, zero), xp.maximum(-e1, zero))
    w2 = xp.where(pos, xp.maximum(e2, zero), xp.maximum(-e2, zero))
    w3 = xp.where(pos, xp.maximum(e3, zero), xp.maximum(-e3, zero))
    total = xp.where(pos, et, -et)
    denom = xp.maximum(w1 + w2 + w3, one)
    r1 = floor_div(w1 * total, denom)
    r2 = floor_div(w2 * total, denom)
    r3 = floor_div(w3 * total, denom)
    rem = total - r1 - r2 - r3
    add1 = xp.minimum(rem, w1 - r1)
    r1 = r1 + add1
    rem = rem - add1
    add2 = xp.minimum(rem, w2 - r2)
    r2 = r2 + add2
    r3 = r3 + (rem - add2)
    return xp.where(pos, r1, -r1), xp.where(pos, r2, -r2), xp.where(pos, r3, -r3)


def _sort2_by_abs(xp, a, b):
    swap = xp.abs(a) > xp.abs(b)
    return xp.where(swap, b, a), xp.where(swap, a, b)


def safe_sum(xp, terms, *, fmax):
    """Sum 1..4 real arrays without spurious intermediate overflow or magnitude absorption."""
    if len(terms) == 1:
        return terms[0]
    thresh = 0.25 * fmax
    big = xp.abs(terms[0]) > thresh
    for term in terms[1:]:
        big = big | (xp.abs(term) > thresh)
    one = xp.ones_like(terms[0])
    down = xp.where(big, one * 0.25, one)
    up = xp.where(big, one * 4.0, one)
    scaled = tuple(term * down for term in terms)
    if len(scaled) == 2:
        total = scaled[0] + scaled[1]
    elif len(scaled) == 3:
        s0, s1 = _sort2_by_abs(xp, scaled[0], scaled[1])
        s1, s2 = _sort2_by_abs(xp, s1, scaled[2])
        s0, s1 = _sort2_by_abs(xp, s0, s1)
        total = s0 + (s1 + s2)
    else:
        # 5-step compare-swap sorting network -> |s0| <= |s1| <= |s2| <= |s3|.
        # Pairing (s0 + s1) + (s2 + s3) cancels large opposite-sign pairs before adding small terms.
        s0, s1 = _sort2_by_abs(xp, scaled[0], scaled[1])
        s2, s3 = _sort2_by_abs(xp, scaled[2], scaled[3])
        s0, s2 = _sort2_by_abs(xp, s0, s2)
        s1, s3 = _sort2_by_abs(xp, s1, s3)
        s1, s2 = _sort2_by_abs(xp, s1, s2)
        total = (s0 + s1) + (s2 + s3)
    return total * up


def combine_complex_mul3(xp, real_mul3, pair_complex, a, b, c, *, fmax):
    """Compute complex ``a * b * c`` via componentwise real ``real_mul3`` and overflow-safe sums.

    Terms sharing the same ``c`` component are paired first so ``(a * b) * c`` cancellations
    happen before adding the orthogonal ``c`` component.
    """
    ar, ai = a.real, a.imag
    br, bi = b.real, b.imag
    cr, ci = c.real, c.imag
    re = safe_sum(
        xp,
        (
            real_mul3(ar, br, cr),
            -real_mul3(ai, bi, cr),
            -real_mul3(ar, bi, ci),
            -real_mul3(ai, br, ci),
        ),
        fmax=fmax,
    )
    im = safe_sum(
        xp,
        (
            real_mul3(ar, br, ci),
            -real_mul3(ai, bi, ci),
            real_mul3(ar, bi, cr),
            real_mul3(ai, br, cr),
        ),
        fmax=fmax,
    )
    return pair_complex(re, im)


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
