"""Eager CPU execution using NumPy and SciPy."""

from functools import partial
from operator import index as integer_index

import numpy as np
from array_api_compat import numpy as xp
from scipy import fft, linalg, special

from ..errors import Unsupported
from . import numpy_banded
from .accuracy import Accuracy
from .array_api import ArrayAPIBackend, NativeOperations
from .base import (
    Backend,
    any_subnormal,
    complex_parts,
    component_abs,
    fft_normalization,
    inexact_routine,
    is_zero,
    sum_squares,
    working_dtype,
)
from .krylov import Krylov
from .lapack import sylvester_triangular
from .numpy_batching import batch_kernel
from .registration import initialize_kernels
from .sketches import leave_one_out
from .structured import Recurrences
from .table import Capability, native_kind

_REAL = np.dtype("float64")
_AD = "The NumPy backend is eager-only and has no automatic differentiation"
_LAPACK_TYPES = (np.float32, np.float64, np.complex64, np.complex128)
_TRANSPOSE = {"plain": "N", "conjugate": "N", "transpose": "T", "adjoint": "C"}
_floating = partial(
    inexact_routine,
    dtype_of=np.dtype,
    cast=lambda x, dtype, like: np.asarray(x, dtype=dtype),
    default=lambda: _REAL,
)


def _bits(x):
    # The dtype string keeps the byte order.
    return x.view(x.dtype.str.replace("f", "u"))


def _ldexp(x, exponent):
    if x.dtype.kind == "c":
        result = np.empty(np.broadcast_shapes(x.shape, np.shape(exponent)), dtype=x.dtype)
        np.ldexp(x.real, exponent, out=result.real)
        np.ldexp(x.imag, exponent, out=result.imag)
        return result
    return np.ldexp(x, exponent)


def _scale_pow2_np(x, shift):
    s1 = shift // 2
    s2 = shift - s1
    return _ldexp(_ldexp(x, s1), s2)


def _cancel_opposing3_np(e1, e2, e3):
    zero = np.int32(0)
    one = np.int32(1)
    c12 = np.minimum(np.maximum(e1, zero), np.maximum(-e2, zero)) - np.minimum(
        np.maximum(-e1, zero), np.maximum(e2, zero)
    )
    e1 = e1 - c12
    e2 = e2 + c12
    et = e1 + e2 + e3
    pos = et >= zero
    w1 = np.where(pos, np.maximum(e1, zero), np.maximum(-e1, zero))
    w2 = np.where(pos, np.maximum(e2, zero), np.maximum(-e2, zero))
    w3 = np.where(pos, np.maximum(e3, zero), np.maximum(-e3, zero))
    total = np.where(pos, et, -et)
    denom = np.maximum(w1 + w2 + w3, one)
    r1 = (w1 * total) // denom
    r2 = (w2 * total) // denom
    r3 = (w3 * total) // denom
    rem = total - r1 - r2 - r3
    add1 = np.minimum(rem, w1 - r1)
    r1 = r1 + add1
    rem = rem - add1
    add2 = np.minimum(rem, w2 - r2)
    r2 = r2 + add2
    r3 = r3 + (rem - add2)
    return np.where(pos, r1, -r1), np.where(pos, r2, -r2), np.where(pos, r3, -r3)


def scaled_mul3(a, b, c):
    """Overflow/underflow-safe triple product using monotonic opposing-exponent cancellation."""
    dtype = np.result_type(a, b, c)
    if dtype.kind not in "fc":
        dtype = np.result_type(dtype, _REAL)
    a, b, c = np.broadcast_arrays(
        np.asarray(a, dtype=dtype),
        np.asarray(b, dtype=dtype),
        np.asarray(c, dtype=dtype),
    )
    ma = component_abs(xp, a)
    mb = component_abs(xp, b)
    mc = component_abs(xp, c)
    fin_a, fin_b, fin_c = np.isfinite(ma), np.isfinite(mb), np.isfinite(mc)
    all_fin = fin_a & fin_b & fin_c

    def _nz(x):
        if x.dtype.kind == "c":
            return ~is_zero(xp, _bits, x.real) | ~is_zero(xp, _bits, x.imag)
        return ~is_zero(xp, _bits, x)

    nz_a = _nz(a) & fin_a
    nz_b = _nz(b) & fin_b
    nz_c = _nz(c) & fin_c
    info = np.finfo(ma.dtype)
    zero_i = np.int32(0)

    def _fexp(nz, mag):
        _, exp = np.frexp(np.where(np.isfinite(mag), mag, 0))
        normal_exp = np.where(nz, exp - 1, zero_i)
        is_sub = nz & (mag < float(info.tiny))
        return np.where(is_sub, np.int32(info.minexp - 1), normal_exp).astype(np.int32)

    ea = np.where(all_fin & nz_a, _fexp(nz_a, ma), zero_i)
    eb = np.where(all_fin & nz_b, _fexp(nz_b, mb), zero_i)
    ec = np.where(all_fin & nz_c, _fexp(nz_c, mc), zero_i)
    t1, t2, t3 = _cancel_opposing3_np(ea, eb, ec)
    a_s = _scale_pow2_np(a, t1 - ea)
    b_s = _scale_pow2_np(b, t2 - eb)
    c_s = _scale_pow2_np(c, t3 - ec)
    swap_bc = all_fin & ((nz_a & nz_b & ~nz_c) | (~nz_a & ~nz_b & nz_c))
    p2 = np.where(swap_bc, c_s, b_s)
    p3 = np.where(swap_bc, b_s, c_s)
    return (a_s * p2) * p3


def _complex(real, imag):
    real, imag = complex_parts(xp, real, imag)
    shape = np.broadcast_shapes(real.shape, imag.shape)
    result = np.empty(shape, dtype=np.promote_types(real.dtype, np.complex64))
    result.real, result.imag = real, imag
    return result


def _lapack(function):
    def run(a, *args, **options):
        if a.dtype not in _LAPACK_TYPES:
            raise Unsupported("NumPy LAPACK kernels need float32 or higher precision")
        return function(a, *args, **options)

    return _floating(run)


def _cholesky(a):
    try:
        return linalg.cholesky(a, lower=True, check_finite=False)
    except np.linalg.LinAlgError:
        return np.full_like(a, np.nan)


def _lu(a):
    if not a.size:
        return a, np.empty(0, dtype=np.int32)
    if not np.isfinite(a).all():
        return np.full_like(a, np.nan), np.arange(len(a), dtype=np.int32)
    getrf = linalg.get_lapack_funcs("getrf", (a,))
    factors, pivots, _ = getrf(a)
    return factors, pivots


def _pivots_to_permutation(pivots):
    order = np.arange(len(pivots), dtype=np.int32)
    for i, j in enumerate(pivots):
        order[i], order[j] = order[j], order[i]
    return order


def _inverse_permutation(indices):
    result = np.zeros_like(indices)
    result[indices] = np.arange(len(indices), dtype=indices.dtype)
    return result


def _permutation_sign(indices):
    seen = np.zeros(len(indices), dtype=bool)
    cycles = 0
    for i in range(len(indices)):
        cycles += not seen[i]
        while not seen[i]:
            seen[i] = True
            i = indices[i]
    return np.int32(1 - 2 * ((len(indices) - cycles) % 2))


def _triangular(a, b, *, lower, unit=False, orientation="plain"):
    if orientation == "conjugate":
        a = a.conj()
    try:
        return linalg.solve_triangular(
            a, b, lower=lower, unit_diagonal=unit, trans=_TRANSPOSE[orientation], check_finite=False
        )
    except np.linalg.LinAlgError:
        return np.full_like(b, np.nan)


def _factor(function, specs, a, *, finite):
    if finite:
        try:
            return function(a)
        except np.linalg.LinAlgError:
            pass
    return tuple(np.full(shape, np.nan, dtype) for shape, dtype in specs(a))


def _eigh(a):
    return _factor(
        lambda a: linalg.eigh(a, lower=True, check_finite=False),
        lambda a: (((len(a),), a.real.dtype), (a.shape, a.dtype)),
        a,
        finite=all(np.isfinite(row[: i + 1]).all() for i, row in enumerate(a)),
    )


def _hermitian_banded_eigh(ab, *, vectors=False):
    """LAPACK band reduction; a tridiagonal band keeps its Sturm solver."""
    n = ab.shape[1]
    if not np.isfinite(ab).all():
        values = np.full(n, np.nan, dtype=ab.real.dtype)
        return (values, np.full((n, n), np.nan, dtype=ab.dtype)) if vectors else values
    if ab.shape[0] > 2:
        return linalg.eig_banded(ab, lower=True, eigvals_only=not vectors, check_finite=False)
    off = ab[1, :-1] if ab.shape[0] == 2 else np.zeros(max(n - 1, 0), dtype=ab.real.dtype)
    size = np.abs(off)
    result = linalg.eigh_tridiagonal(ab[0].real, size, eigvals_only=not vectors, check_finite=False)
    if not vectors:
        return result
    # A diagonal unitary similarity makes the off-diagonal real and nonnegative.
    values, basis = result
    phases = np.concatenate(
        (
            np.ones(min(n, 1), dtype=ab.dtype),
            np.cumprod(np.where(size > 0, off / np.where(size > 0, size, 1), 1)),
        )
    )
    return values, (phases[:, None] * basis).astype(ab.dtype, copy=False)


def _qr(a):
    m, n = a.shape
    k = min(m, n)
    return _factor(
        lambda a: linalg.qr(a, mode="economic", check_finite=False),
        lambda a: (((m, k), a.dtype), ((k, n), a.dtype)),
        a,
        finite=np.isfinite(a).all(),
    )


def _svd(a):
    m, n = a.shape
    k = min(m, n)
    return _factor(
        lambda a: linalg.svd(a, full_matrices=False, check_finite=False),
        lambda a: (((m, k), a.dtype), ((k,), a.real.dtype), ((k, n), a.dtype)),
        a,
        finite=np.isfinite(a).all(),
    )


def _similarity(factor, a):
    if np.isfinite(a).all():
        try:
            core, basis = (a, np.eye(len(a), dtype=a.dtype)) if len(a) < 2 else factor(a)
            if np.isfinite(core).all() and np.isfinite(basis).all():
                return core, basis, np.int32(0)
        except np.linalg.LinAlgError:
            pass
    failed = np.full_like(a, np.nan)
    return failed, failed, np.int32(2)


def _sylvester_triangular(left, right, rhs, *, left_triangular=False, factor_roundoff=0.0):
    if not rhs.size:
        return rhs, np.zeros(rhs.shape[2:], dtype=np.int32)
    return sylvester_triangular(
        linalg,
        left,
        right,
        rhs,
        left_triangular=left_triangular,
        factor_roundoff=factor_roundoff,
        order="K",
    )


def _fft(a, *, axis=0, inverse=False, exact=False):
    a, norm, scale = fft_normalization(a, axis, inverse, exact)
    transform = fft.ifft if inverse else fft.fft
    result = transform(a, axis=axis, norm=norm)
    return result if scale is None else result * scale


def _dst(a, *, axis=0):
    return fft.dst(a, type=1, axis=axis, norm="ortho").astype(a.dtype, copy=False)


def _buffer(value, count):
    if isinstance(value, tuple):
        return tuple(_buffer(part, count) for part in value)
    value = np.asarray(value)
    return np.empty((count, *value.shape), dtype=value.dtype)


def _store(output, i, value):
    if isinstance(output, tuple):
        for array, part in zip(output, value, strict=True):
            _store(array, i, part)
    else:
        output[i] = value


def _map(function, *arrays, count, column_loop=False):
    if not arrays or any(not x.ndim or x.shape[0] != count for x in arrays):
        raise ValueError("Every mapped array must have count entries on its leading axis")
    if not count:
        if hasattr(function, "empty_mapped"):
            return function.empty_mapped(arrays[0])
        raise Unsupported("NumPy cannot infer outputs for an empty map. Use the JAX backend.")
    first = function(*(array[0] for array in arrays))
    result = _buffer(first, count)
    _store(result, 0, first)
    del first
    for i in range(1, count):
        _store(result, i, function(*(array[i] for array in arrays)))
    return result


def _scan(step, state, inputs, *, reverse=False):
    arrays = inputs if isinstance(inputs, tuple) else (inputs,)
    n = arrays[0].shape[0]
    order = range(n - 1, -1, -1) if reverse else range(n)
    outputs = None
    for i in order:
        parts = tuple(array[i] for array in arrays)
        state, value = step(state, parts if isinstance(inputs, tuple) else parts[0])
        if outputs is None:
            outputs = _buffer(value, n)
        _store(outputs, i, value)
    return state, outputs


def _while_loop(condition, step, state):
    while condition(state):
        state = step(state)
    return state


def _set_workspace(array, index, value):
    # The shared Krylov recurrences replace only their own private work arrays.
    array[index] = value
    return array


_bands = Recurrences(xp, _scan, asarray=np.asarray)
_krylov = Krylov(
    xp,
    _while_loop,
    _map,
    _set_workspace,
    lambda test, yes, no: yes() if test else no(),
    asarray=np.asarray,
    accuracy=Accuracy(
        NativeOperations(xp, frexp=np.frexp, ldexp=_ldexp, complex=_complex),
        lambda x: np.dtype(getattr(x, "dtype", x)),
        lambda: _REAL,
    ),
)


def _conjugate_gradient(action, b, precondition=None, *, x0=None, **options):
    if x0 is not None:
        return _krylov.iterative_solve(
            action, b, x0, 1.0, 1.0, precondition, solver="cg", **options
        )

    def column(rhs):
        def block(function):
            def apply(value):
                image, status = function(value[:, 0])
                return image[:, None], status

            return apply

        value, converged, steps, _, _, status = _krylov.batched_conjugate_gradient(
            block(action),
            rhs[:, None],
            None if precondition is None else block(precondition),
            **options,
        )
        return value[:, 0], converged[0], steps[0], status

    return _krylov.columns(column, b, b.shape[0])


def _common(operation, a, b):
    types = tuple(value.dtype if hasattr(value, "dtype") else value for value in (a, b))
    dtype = working_dtype(*types)
    if not any(isinstance(t, np.dtype) and t.kind in "fc" for t in types):
        return operation(a, b)
    return operation(np.asarray(a, dtype=dtype), np.asarray(b, dtype=dtype))


def _reduce(operation, x, *, axis=None):
    x = np.asarray(x)
    return operation(x, axis=axis, dtype=x.dtype if x.dtype.kind in "iu" else None)


def _scatter_add(x, indices, *, n):
    result = np.zeros((n, *x.shape[1:]), dtype=x.dtype)
    np.add.at(result, indices, x)
    return result


def _getitem(x, *, index):
    parts = tuple(
        slice(*item[1:]) if isinstance(item, tuple) and item[0] == "slice" else item
        for item in index
    )
    return x[parts]


def _full(value, like=None, *, shape, dtype):
    return np.full(shape, value, dtype=dtype)


def _check(holds, *, otherwise):
    return np.where(holds, np.int32(0), np.int32(otherwise))


def _no_ad(*args, **options):
    raise Unsupported(_AD + ". Use JAX or PyTorch.")


def _call(x, *inputs, function, shape, dtype):
    result = function(x, *inputs)
    if not isinstance(result, (np.ndarray, np.generic)):
        raise TypeError("A NumPy linear action must return a NumPy array")
    if result.shape != tuple(shape) or result.dtype != dtype:
        raise ValueError(
            f"Linear action returned {result.shape} {result.dtype}; expected {shape} {dtype}"
        )
    return result


def _call_if(predicate, x, *inputs, function, shape, dtype):
    if predicate:
        return _call(x, *inputs, function=function, shape=shape, dtype=dtype)
    return np.zeros(shape, dtype=dtype)


def _call_adjoint(y, *inputs, function, like, adjoint=None):
    if adjoint is None:
        raise Unsupported(_AD + ". Supply an explicit adjoint to linear().")
    shape, dtype = like
    return _call(y, *inputs, function=adjoint, shape=shape, dtype=dtype)


def _seed(key, *, spawn_key=()):
    return np.random.SeedSequence(int(key) % (1 << 64), spawn_key=spawn_key)


def _normal(key, *, shape, dtype):
    generator = np.random.default_rng(_seed(key))
    dtype = np.dtype(dtype)
    real = np.empty((), dtype=dtype).real.dtype
    precision = np.float32 if real.itemsize <= 4 else np.float64
    values = generator.standard_normal(shape, dtype=precision)
    if dtype.kind == "c":
        values = (values + 1j * generator.standard_normal(shape, dtype=precision)) / np.sqrt(
            precision(2)
        )
    return values.astype(dtype, copy=False)


def _rademacher(key, *, shape, dtype):
    bits = np.random.default_rng(_seed(key)).integers(2, size=shape, dtype=np.int8)
    return (2 * bits - 1).astype(dtype)


def _fold_in(key, *, tag):
    # A separate spawn path from the direct children used by split_key.
    seed = _seed(key, spawn_key=(0xFFFFFFFF, tag))
    return seed.generate_state(1, dtype=np.uint64)[0]


def _split_key(key, *, count):
    return tuple(child.generate_state(1, dtype=np.uint64)[0] for child in _seed(key).spawn(count))


class NumPy(Backend):
    """NumPy arrays with SciPy FFT and LAPACK kernels, on eager CPU."""

    def __init__(self):
        self.kernels = {**ArrayAPIBackend.elementwise(np), **type(self).kernels}
        initialize_kernels(self, _krylov, np.dtype, scan=_scan)

    name = "numpy"

    @staticmethod
    def mean_dtype(dtype):
        return np.dtype("float64")

    execution = Capability("native", True, False, True, False, frozenset({"cpu"}), False)

    @staticmethod
    def native_capability(name):
        available = name != "directional"
        return Capability(
            native_kind(name), available, False, available, False, frozenset({"cpu"}), False
        )

    @staticmethod
    def put_on_device(value, device):
        if device not in (None, "cpu"):
            raise ValueError('NumPy supports device="cpu" only')
        return np.asarray(value)

    default_dtype = _REAL
    polygamma = staticmethod(special.polygamma)
    gammaln = staticmethod(special.gammaln)
    while_loop = staticmethod(_while_loop)

    @staticmethod
    def asarray(x, *, like=None, dtype=None):
        return np.asarray(x, dtype=dtype)

    def sample_key(self, key, *, like):
        if isinstance(key, np.random.Generator):
            key = key.integers(0, 2**63 - 1)
        elif isinstance(key, np.random.SeedSequence):
            key = key.generate_state(1, dtype=np.uint64)[0]
        return self.asarray(key, like=like)

    @staticmethod
    def random_gamma(key, concentration, shape, dtype):
        return np.asarray(np.random.default_rng(_seed(key)).gamma(concentration, size=shape), dtype)

    def batch_kernel(self, name, arrays, shapes, options, count):
        return batch_kernel(self.kernels, name, arrays, shapes, options, count)

    kernels = {
        "levinson": _floating(_bands.levinson),
        "banded_cholesky": _floating(numpy_banded.banded_cholesky),
        "banded_substitution": _floating(numpy_banded.banded_substitution),
        "banded_lu": _floating(_bands.banded_lu),
        "banded_lu_solve": _floating(_bands.banded_lu_solve, positions=(0, 2)),
        "banded_inverse_diagonal": _floating(numpy_banded.banded_inverse_diagonal),
        "fft": _floating(_fft),
        "dst": _floating(_dst),
        "conjugate_gradient": _conjugate_gradient,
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
        "map": _map,
        "directional": _no_ad,
        "matmul": partial(_common, np.matmul),
        "cholesky": _lapack(_cholesky),
        "lu": _lapack(_lu),
        "pivots_to_permutation": _pivots_to_permutation,
        "solve_triangular": _lapack(_triangular),
        "eigh": _lapack(_eigh),
        "hermitian_banded_eigh": _lapack(_hermitian_banded_eigh),
        "qr": _lapack(_qr),
        "svd": _lapack(_svd),
        "schur": _lapack(partial(_similarity, partial(linalg.schur, check_finite=False))),
        "hessenberg": _lapack(
            partial(_similarity, partial(linalg.hessenberg, calc_q=True, check_finite=False))
        ),
        "sylvester_triangular": _lapack(_sylvester_triangular),
        "exp": _floating(np.exp),
        "power": _floating(lambda x, *, exponent: x**exponent),
        "sort": np.sort,
        "argsort": lambda x: np.argsort(x, kind="stable").astype(np.int32),
        "add": partial(_common, np.add),
        "sub": partial(_common, np.subtract),
        "mul": partial(_common, np.multiply),
        "div": _floating(np.true_divide),
        "neg": np.negative,
        "conj": lambda x: np.conj(x) if np.iscomplexobj(x) else np.real(x),
        "frexp": _floating(np.frexp),
        "ldexp": _floating(_ldexp, positions=(0,)),
        "complex": _floating(_complex),
        "component_abs": _floating(partial(component_abs, np)),
        "is_zero": partial(is_zero, np, _bits),
        "any_subnormal": partial(any_subnormal, np, _bits),
        "sum_squares": _floating(partial(sum_squares, np)),
        "abs": _floating(np.abs),
        "imag": np.imag,
        "log": _floating(np.log),
        "sqrt": _floating(np.sqrt),
        "cos": _floating(np.cos),
        "lt": np.less,
        "le": np.less_equal,
        "gt": np.greater,
        "ge": np.greater_equal,
        "eq": np.equal,
        "ne": np.not_equal,
        "logical_and": np.logical_and,
        "astype": lambda x, *, dtype: np.asarray(x, dtype=dtype),
        "where": lambda test, a, b: _common(partial(np.where, test), a, b),
        "maximum": partial(_common, np.maximum),
        "all": np.all,
        "sum": partial(_reduce, np.sum),
        "prod": partial(_reduce, np.prod),
        "max": np.max,
        "reshape": lambda x, *, shape: np.reshape(x, tuple(map(int, shape))),
        "broadcast_to": np.broadcast_to,
        "moveaxis": np.moveaxis,
        "concatenate": lambda *arrays, axis=0: np.concatenate(arrays, axis=axis),
        "outer": partial(_common, np.outer),
        "call": _call,
        "call_if": _call_if,
        "call_adjoint": _call_adjoint,
        "arange": lambda source=None, *, n: np.arange(int(n), dtype=np.int32),
        "one_hot": lambda i, *, n, dtype: (i[..., None] == np.arange(int(n))).astype(dtype),
        "transpose": np.transpose,
        "prefix_sum": lambda x: np.cumsum(x, axis=0, dtype=x.dtype),
        "flip": lambda x, *, axis=0: np.flip(x, axis=axis),
        "pad": lambda x, *, before=0, after=0: np.pad(
            x, ((integer_index(before), integer_index(after)),) + ((0, 0),) * (x.ndim - 1)
        ),
        "einsum": lambda *xs, subscripts: np.einsum(subscripts, *xs),
        "matrix_power": lambda x, *, exponent: np.linalg.matrix_power(x, exponent),
        "pow": np.power,
        "expand_dims": np.expand_dims,
        "stack": lambda *xs, axis=0: np.stack(xs, axis=axis),
        "diag": np.diag,
        "diagonal": np.diagonal,
        "tril": np.tril,
        "triu": np.triu,
        "gather": lambda x, indices: np.take(x, indices, axis=0),
        "scatter_add": _scatter_add,
        "inverse_permutation": _inverse_permutation,
        "permutation_sign": _permutation_sign,
        "getitem": _getitem,
        "constant": lambda like=None, *, value, dtype: np.asarray(value, dtype=dtype),
        "zeros": partial(_full, 0),
        "ones": partial(_full, 1),
        "random_key": lambda seed: seed,
        "normal": _normal,
        "rademacher": _rademacher,
        "fold_in": _fold_in,
        "split_key": _split_key,
        "eye": lambda like=None, *, n, dtype: np.eye(int(n), dtype=dtype),
        "guard": lambda x, *statuses: x,
        "check": _check,
        "verify": lambda holds, *, property, otherwise: _check(holds, otherwise=otherwise),
    }

    def implicit(self, value, *, vjp, jvp=None, second=None):
        def run(*args):
            # The IR turns nonfinite results into status codes and masked values.
            with np.errstate(all="ignore"):
                return value(*args)

        return run

    jvp = staticmethod(_no_ad)
    vjp = staticmethod(_no_ad)
    grad = staticmethod(_no_ad)

    def output_spec(self, function, *arrays, abstract_only=False):
        if abstract_only:
            return None
        result = function(*arrays)
        if not isinstance(result, (np.ndarray, np.generic)):
            raise TypeError("Expected the function to return one NumPy array")
        return result.shape, result.dtype

    @staticmethod
    def is_concrete(value):
        return isinstance(value, (np.ndarray, np.generic, int, float, complex))

    def register(self, kind, data, static):
        pass
