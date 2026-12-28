import builtins
from functools import wraps
from math import prod as entries
from operator import index as integer_index

import numpy as np

from ..backends import array_dtype, canonical_dtype
from .cost import Poly
from .declare import broadcast, elementwise, inexact, kernel, real_inexact
from .library import Kernels

add = elementwise("add", 2)
sub = elementwise("sub", 2)
mul = elementwise("mul", 2)
div = elementwise("div", 2)
neg = elementwise("neg", 1)
conj = elementwise("conj", 1)
abs = elementwise("abs", 1)
real = elementwise("real", 1)
imag = elementwise("imag", 1)
log = elementwise("log", 1)
sqrt = elementwise("sqrt", 1)
cos = elementwise("cos", 1)
exp = elementwise("exp", 1)
lt = elementwise("lt", 2)
le = elementwise("le", 2)
gt = elementwise("gt", 2)
ge = elementwise("ge", 2)
eq = elementwise("eq", 2)
ne = elementwise("ne", 2)
logical_or = elementwise("logical_or", 2)
logical_not = elementwise("logical_not", 1)
logical_and = elementwise("logical_and", 2)
isfinite = elementwise("isfinite", 1)
where = elementwise("where", 3)
maximum = elementwise("maximum", 2)


def _frexp_result(x):
    dtype = canonical_dtype(x) if hasattr(x, "dtype") else np.asarray(x).dtype
    if dtype.kind == "c":
        raise TypeError("frexp needs real entries")
    shape = getattr(x, "shape", ())
    return (shape, inexact(x)), (shape, "index")


@kernel(result=_frexp_result, flops=lambda x: entries(getattr(x, "shape", ())))
def frexp(x):
    """The signed mantissa and binary exponent of each real entry."""


def _is_zero_result(x):
    if array_dtype(x).kind == "c":
        raise TypeError("is_zero needs real entries")
    return x.shape, np.dtype(bool)


@kernel(result=_is_zero_result, flops=lambda x: entries(x.shape))
def is_zero(x):
    """Whether each real entry is stored as zero. A comparison with zero can also hold for a
    subnormal number, where the processor flushes those."""


def _any_subnormal_result(x, *, axis=None):
    if array_dtype(x).kind != "f":
        raise TypeError("any_subnormal needs real floating entries")
    return _reduced(x, axis), np.dtype(bool)


@kernel(result=_any_subnormal_result, flops=lambda x, **_: entries(x.shape))
def any_subnormal(x, *, axis=None):
    """Whether a real array, or each of its slices along some axes, stores a subnormal number,
    also where the processor reads it as zero."""


def _ldexp_shape(x, exponent):
    dtype = canonical_dtype(exponent) if hasattr(exponent, "dtype") else np.asarray(exponent).dtype
    if dtype.kind not in "iu":
        raise TypeError("ldexp needs integer exponents")
    return broadcast(getattr(x, "shape", ()), getattr(exponent, "shape", ()))


@kernel(
    result=lambda x, exponent: (_ldexp_shape(x, exponent), inexact(x)),
    flops=lambda x, exponent: entries(_ldexp_shape(x, exponent)),
)
def ldexp(x, exponent):
    """Scale each entry by two to the integer exponent."""


def _complex_result(real, imag):
    dtype = inexact(real, imag)
    if dtype == "complex" or not isinstance(dtype, str) and dtype.kind == "c":
        raise TypeError("complex needs real parts")
    shape = broadcast(getattr(real, "shape", ()), getattr(imag, "shape", ()))
    return shape, "complex" if isinstance(dtype, str) else np.promote_types(dtype, np.complex64)


@kernel(result=_complex_result, flops=lambda real, imag: 0)
def complex(real, imag):
    """Pair real and imaginary parts. No arithmetic is done, so an infinite part leaves the
    other one unchanged, unlike in `real + 1j * imag`."""


@kernel(result=lambda x: (x.shape, real_inexact(x)), flops=lambda x: entries(x.shape))
def component_abs(x):
    """The larger absolute real or imaginary component of each entry."""


@kernel(
    result=lambda x: (x.shape[1:], real_inexact(x)),
    flops=lambda x: entries(x.shape) * (2 if array_dtype(x).kind == "c" else 1),
)
def sum_squares(x):
    """The real dot product of each column's components with themselves."""


def _backward_error_metrics_result(a_x, x, b, norm=None):
    dtype = real_inexact(a_x, b)
    cols = b.shape[1:]
    err_shape = cols if norm is None else broadcast(cols, getattr(norm, "shape", ()))
    return (err_shape, dtype), (cols, dtype), (cols, dtype)


def _backward_error_metrics_flops(a_x, x, b, norm=None):
    c_res = 2 if array_dtype(a_x).kind == "c" or array_dtype(b).kind == "c" else 1
    c_x = 2 if array_dtype(x).kind == "c" else 1
    extra = entries(x.shape) * c_x if norm is not None else entries(a_x.shape) * c_res
    return 3 * entries(b.shape) * c_res + 2 * extra


@kernel(
    result=_backward_error_metrics_result,
    flops=_backward_error_metrics_flops,
    memory=lambda a_x, x, b, norm=None: entries(b.shape),
)
def backward_error_metrics(a_x, x, b, norm=None):
    """Per-column backward error, residual 2-norm and RHS 2-norm."""


@kernel(result=lambda x, **_: (x.shape, inexact(x)), flops=lambda x, **_: entries(x.shape))
def power(x, *, exponent): ...


@kernel(
    result=lambda x: (x.shape, x.dtype),
    flops=lambda x: entries(x.shape) * Poly.log2(builtins.max(x.shape[-1], 1)),
)
def sort(x): ...


@kernel(
    result=lambda x: (x.shape, "index"),
    flops=lambda x: entries(x.shape) * Poly.log2(builtins.max(x.shape[-1], 1)),
)
def argsort(x): ...


@kernel(result=lambda x, *, dtype: (x.shape, dtype), flops=lambda x, *, dtype: 0)
def astype(x, *, dtype): ...


def _reduced(x, axis):
    """The shape of X without some axes, or without any."""
    if axis is None:
        return ()
    axes = axis if isinstance(axis, tuple) else (axis,)
    ndim = len(x.shape)
    if any(i < -ndim or i >= ndim for i in axes):
        raise ValueError(f"Axis {axis} outside shape {x.shape}")
    removed = {i % ndim for i in axes}
    if len(removed) != len(axes):
        raise ValueError(f"Duplicate reduction axis {axis}")
    return tuple(d for i, d in enumerate(x.shape) if i not in removed)


def _reduction(name):
    def output(x, *, axis=None):
        return _reduced(x, axis), np.bool_ if name == "all" else x.dtype

    def declared(x, *, axis=None):
        pass

    declared.__name__ = name
    return kernel(result=output, flops=lambda x, **_: entries(x.shape), kernel_class="elementwise")(
        declared
    )


all = _reduction("all")
sum = _reduction("sum")
prod = _reduction("prod")
max = _reduction("max")


@kernel(result=lambda x: (x.shape[::-1], x.dtype), flops=lambda x: 0, memory=lambda x: 0)
def transpose(x): ...


@kernel(result=lambda x, **_: (x.shape, x.dtype), flops=lambda x, **_: 0)
def flip(x, *, axis=0): ...


@kernel(result=lambda x: (x.shape, x.dtype), flops=lambda x: entries(x.shape))
def prefix_sum(x):
    """Inclusive cumulative sum along the leading axis, preserving the input dtype."""


def _padded(x, *, before=0, after=0):
    if not x.shape or integer_index(before) < 0 or integer_index(after) < 0:
        raise ValueError("pad needs an array with a leading axis and nonnegative widths")
    return (before + x.shape[0] + after, *x.shape[1:]), x.dtype


@kernel(result=_padded, flops=lambda x, **_: 0)
def pad(x, *, before=0, after=0): ...


def _diagonal(x, *, offset=0):
    m, n = x.shape
    length = min(m, n - offset) if offset >= 0 else min(m + offset, n)
    return (builtins.max(length, 0),), x.dtype


@kernel(result=_diagonal, flops=lambda x, **_: 0)
def diagonal(x, *, offset=0): ...


@kernel(result=lambda x: ((x.shape[0], x.shape[0]), x.dtype), flops=lambda x: 0)
def diag(x): ...


@kernel(result=lambda x: (x.shape, x.dtype), flops=lambda x: 0)
def inverse_permutation(x): ...


@kernel(result=lambda x: ((), "index"), flops=lambda x: 3 * x.shape[0], memory=lambda x: x.shape[0])
def permutation_sign(x):
    """The permutation matrix determinant (`Structax.AxisPerm.determinant`)."""


@kernel(
    result=lambda x, indices: ((*indices.shape, *x.shape[1:]), x.dtype), flops=lambda x, indices: 0
)
def gather(x, indices): ...


def _scatter_result(x, indices, *, n):
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer, Poly)):
        raise TypeError("scatter_add needs a static integer n")
    if integer_index(n) < 0:
        raise ValueError("scatter_add needs a nonnegative n")
    shape = getattr(x, "shape", ())
    if not shape or getattr(indices, "shape", None) != shape[:1]:
        raise ValueError("scatter_add needs one index per row of an array with a leading axis")
    dtype = canonical_dtype(indices)
    if not isinstance(dtype, np.dtype) or dtype.kind not in "iu":
        raise TypeError("scatter_add indices must be integers")
    return (n, *shape[1:]), x.dtype


def _check_scatter(operation):
    @wraps(operation)
    def call(x, indices, *, n):
        operation.result(x, indices, n=n)
        return operation(x, indices, n=n)

    return call


@_check_scatter
@kernel(
    result=_scatter_result,
    flops=lambda x, indices, *, n: entries(x.shape),
)
def scatter_add(x, indices, *, n):
    """The array of `n` rows whose row j is the sum of the rows x[i] with indices[i] = j:
    the adjoint of `gather`. Repeated indices add, in an order the backend chooses, so
    floating sums may differ in their last bits between devices."""


@kernel(result=lambda x, **_: (x.shape, x.dtype), flops=lambda x, **_: 0)
def tril(x, *, k=0): ...


@kernel(result=lambda x, **_: (x.shape, x.dtype), flops=lambda x, **_: 0)
def triu(x, *, k=0): ...


@kernel(
    result=lambda like=None, *, value, dtype: (np.shape(value), dtype),
    flops=lambda *args, **_: 0,
    depth=lambda *args, **_: 0,
)
def constant(like=None, *, value, dtype): ...


@kernel(result=lambda like=None, *, n, dtype: ((n, n), dtype), flops=lambda *args, **_: 0)
def eye(like=None, *, n, dtype): ...


@kernel(
    result=lambda key, *, shape, dtype: (shape, dtype),
    flops=lambda key, *, shape, dtype: entries(shape),
)
def normal(key, *, shape, dtype):
    """Standard normal draws from a key, with unit total variance also for complex draws."""


@kernel(
    result=lambda key, *, shape, dtype: (shape, dtype),
    flops=lambda key, *, shape, dtype: entries(shape),
)
def rademacher(key, *, shape, dtype):
    """Independent signs ±1, each with probability one half, as entries of `dtype`."""


@kernel(result=lambda key, *, tag: (key.shape, "key"), flops=lambda key, *, tag: 0)
def fold_in(key, *, tag):
    """Derive a deterministic stream from a key and a static uint32 domain tag."""


def _key_tuple(operation):
    @wraps(operation)
    def split(key, *, count):
        count = integer_index(count)
        if count < 0:
            raise ValueError("The number of keys must be nonnegative")
        keys = operation(key, count=count)
        return keys if isinstance(keys, tuple) else (keys,)

    return split


@_key_tuple
@kernel(
    result=lambda key, *, count: ((key.shape, "key"),) * count,
    flops=lambda key, *, count: 0,
)
def split_key(key, *, count):
    """`count` keys derived from `key`, independent of each other and of `key` itself.

    A rule that draws twice splits its key first, so no two draws share randomness."""


def _creator(name):
    def declared(like=None, *, shape, dtype):
        pass

    declared.__name__ = name
    operation = kernel(
        result=lambda like=None, *, shape, dtype: (shape, dtype), flops=lambda *args, **kwargs: 0
    )(declared)

    def create(shape, *, dtype, like=None):
        inputs = () if like is None else (like,)
        return operation(*inputs, shape=tuple(shape), dtype=dtype)

    create.spec = operation.spec
    return create


ones = _creator("ones")
zeros = _creator("zeros")


def decode_index(index):
    return tuple(
        slice(*item[1:]) if isinstance(item, tuple) and item[0] == "slice" else item
        for item in index
    )


def _indexed(x, *, index):
    parts = decode_index(index)
    used = builtins.sum(p is not None and p is not Ellipsis for p in parts)
    if used > len(x.shape) or parts.count(Ellipsis) > 1:
        raise IndexError(index)
    missing = (slice(None),) * (len(x.shape) - used)
    if Ellipsis in parts:
        i = parts.index(Ellipsis)
        parts = parts[:i] + missing + parts[i + 1 :]
    else:
        parts += missing
    remaining = iter(x.shape)
    shape = []
    for part in parts:
        if part is None:
            shape.append(1)
            continue
        n = next(remaining)
        if isinstance(part, slice):
            shape.append(
                n
                if part in (slice(None), slice(None, None, -1))
                else len(range(*part.indices(int(n))))
            )
        elif not -int(n) <= integer_index(part) < int(n):
            raise IndexError(part)
    return tuple(shape), x.dtype


@kernel(result=_indexed, flops=lambda x, **_: 0, memory=lambda x, **_: 0)
def getitem(x, *, index): ...


@kernel(
    result=lambda x, *statuses: (x.shape, x.dtype), flops=lambda *args: 0, memory=lambda *args: 0
)
def guard(x, *statuses): ...


@kernel(result=lambda x: (x.shape, x.dtype), flops=lambda x: 0, memory=lambda x: 0)
def freeze(x):
    """Give a fixed operand its own SSA identity until search ends.

    This is a differentiable identity, including for higher derivatives.
    """


@kernel(
    result=lambda holds, **_: (holds.shape, "index"), flops=lambda holds, **_: entries(holds.shape)
)
def check(holds, *, otherwise): ...


@kernel(
    result=lambda holds, **_: (holds.shape, "index"), flops=lambda holds, **_: entries(holds.shape)
)
def verify(holds, *, property, otherwise): ...


def _reshape_result(x, *, shape):
    shape = tuple(shape)
    if shape.count(-1) > 1 or any(n < -1 for n in shape):
        raise ValueError(f"Invalid reshape dimensions {shape}")
    size = entries(x.shape)
    if -1 in shape:
        known = entries(n for n in shape if n != -1)
        if known == 0 or int(size) % int(known):
            raise ValueError(f"Cannot reshape {x.shape} to {shape}")
        inferred = Poly.constant(size) / known
        shape = tuple(inferred if n == -1 else n for n in shape)
    if entries(shape) != size:
        raise ValueError(f"Cannot reshape {x.shape} to {shape}")
    return shape, x.dtype


@kernel(result=_reshape_result, flops=lambda x, **_: 0, memory=lambda x, **_: 0)
def reshape(x, *, shape): ...


def _broadcast_result(value, *, shape):
    if not hasattr(value, "dtype"):
        value = np.asarray(value)
    shape = (shape,) if isinstance(shape, (int, np.integer, Poly)) else tuple(shape)
    if any(integer_index(n) < 0 for n in shape) or broadcast(value.shape, shape) != shape:
        raise ValueError(f"Cannot broadcast {value.shape} to {shape}")
    return shape, canonical_dtype(value)


def _check_broadcast(operation):
    @wraps(operation)
    def call(value, *, shape):
        shape, _ = _broadcast_result(value, shape=shape)
        return operation(value, shape=shape)

    return call


@_check_broadcast
@kernel(result=_broadcast_result, flops=lambda value, *, shape: 0)
def broadcast_to(value, *, shape):
    """`value` repeated to `shape` by NumPy's broadcasting rules: new axes on the left,
    axes of length one expanded. It computes nothing, but may store every entry."""


def _axes(axes, ndim):
    axes = (axes,) if isinstance(axes, int) else tuple(axes)
    if any(i < -ndim or i >= ndim for i in axes):
        raise ValueError(f"Axis {axes} outside an array of rank {ndim}")
    normalized = tuple(i % ndim for i in axes)
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"Repeated axis in {axes}")
    return normalized


def _moved(x, *, source, destination):
    ndim = len(x.shape)
    sources = _axes(source, ndim)
    destinations = _axes(destination, ndim)
    order = [i for i in range(ndim) if i not in sources]
    for target, origin in sorted(zip(destinations, sources, strict=True)):
        order.insert(target, origin)
    return tuple(x.shape[i] for i in order), x.dtype


@kernel(result=_moved, flops=lambda x, **_: 0, memory=lambda x, **_: 0)
def moveaxis(x, *, source, destination): ...


def _joined(*xs, axis=0):
    if not xs:
        raise ValueError("concatenate needs at least one array")
    shape = xs[0].shape
    (axis,) = _axes(axis, len(shape))
    other = shape[:axis] + shape[axis + 1 :]
    if any(x.shape[:axis] + x.shape[axis + 1 :] != other or len(x.shape) != len(shape) for x in xs):
        raise ValueError("All dimensions except the concatenation axis must agree")
    length = builtins.sum(x.shape[axis] for x in xs)
    return (*shape[:axis], length, *shape[axis + 1 :]), None


def _sequence_argument(operation):
    @wraps(operation)
    def call(arrays, *, axis=0):
        return operation(*arrays, axis=axis)

    return call


@_sequence_argument
@kernel(result=_joined, flops=lambda *xs, **_: 0)
def concatenate(*xs, axis=0): ...


def split(x, *, sizes, axis=0):
    (axis,) = _axes(axis, len(x.shape))
    if any(n < 0 for n in sizes) or builtins.sum(sizes) != x.shape[axis]:
        raise ValueError(f"Split sizes {sizes} must partition axis {axis} of {x.shape}")
    parts = []
    start = 0
    for size in sizes:
        end = start + size
        index = (slice(None),) * axis + (slice(start, end),)
        parts.append(x[index])
        start = end
    return tuple(parts)


@kernel(
    result=lambda x, y: ((entries(x.shape), entries(y.shape)), None),
    flops=lambda x, y: entries(x.shape) * entries(y.shape),
)
def outer(x, y): ...


def kron(x, y):
    if len(x.shape) != 1 or len(y.shape) != 1:
        raise ValueError("Vector Kronecker products require two vectors")
    return reshape(outer(x, y), shape=(x.shape[0] * y.shape[0],))


@kernel(result=lambda source=None, *, n: ((n,), "index"), flops=lambda source=None, *, n: 0)
def arange(source=None, *, n): ...


@kernel(
    result=lambda i, *, n, dtype: ((*i.shape, n), dtype),
    flops=lambda i, *, n, dtype: entries(i.shape) * n,
)
def one_hot(i, *, n, dtype): ...


def _expanded_shape(x, axis, count):
    (axis,) = _axes(axis, len(x.shape) + 1)
    return (*x.shape[:axis], count, *x.shape[axis:])


@kernel(
    result=lambda x, *, axis: (_expanded_shape(x, axis, 1), x.dtype),
    flops=lambda x, *, axis: 0,
    memory=lambda x, *, axis: 0,
)
def expand_dims(x, *, axis): ...


def _stacked(*xs, axis=0):
    if not xs or any(x.shape != xs[0].shape for x in xs):
        raise ValueError("stack needs at least one array and identical operand shapes")
    return _expanded_shape(xs[0], axis, len(xs)), np.result_type(*(canonical_dtype(x) for x in xs))


@_sequence_argument
@kernel(result=_stacked, flops=lambda *xs, **_: 0)
def stack(*xs, axis=0): ...


@kernel(
    result=lambda x, y: (broadcast(x.shape, y.shape), None),
    flops=lambda x, y: entries(broadcast(x.shape, y.shape)),
)
def pow(x, y): ...


@kernel(result=lambda seed: ((), "key"), flops=lambda seed: 0)
def random_key(seed):
    """Construct the backend's scalar-seed random key."""


KERNELS = Kernels(
    any_subnormal,
    frexp,
    is_zero,
    ldexp,
    complex,
    component_abs,
    sum_squares,
    backward_error_metrics,
    power,
    sort,
    argsort,
    astype,
    all,
    sum,
    prod,
    max,
    transpose,
    flip,
    prefix_sum,
    pad,
    diagonal,
    diag,
    inverse_permutation,
    permutation_sign,
    gather,
    tril,
    triu,
    constant,
    eye,
    normal,
    rademacher,
    getitem,
    guard,
    freeze,
    check,
    verify,
    reshape,
    moveaxis,
    outer,
    arange,
    one_hot,
    expand_dims,
    pow,
    fold_in,
    random_key,
    add,
    sub,
    mul,
    div,
    neg,
    conj,
    abs,
    real,
    imag,
    log,
    sqrt,
    cos,
    exp,
    lt,
    le,
    gt,
    ge,
    eq,
    ne,
    logical_or,
    logical_not,
    logical_and,
    isfinite,
    where,
    maximum,
    scatter_add,
    split_key,
    ones,
    zeros,
    broadcast_to,
    concatenate,
    stack,
)
