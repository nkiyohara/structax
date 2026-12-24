"""Array, dtype, orientation and indexing primitives."""

from __future__ import annotations

from dataclasses import dataclass
from functools import reduce
from operator import add, index, mul
from sys import float_info
from typing import Any

import numpy as np

from .. import kernels
from ..backends import (
    arithmetic_dtype,
    array_dtype,
    backend_of,
    canonical_dtype,
    is_device_array,
    native_backend_of,
    working_dtype,
)
from ..backends.accuracy import stored_norm_lower_bound
from ..fields import (
    array_leaves,
    exact_float,
    exact_fraction,
    is_subnormal,
    literal_one,
    literal_zero,
)
from ..kernels.array import check, guard
from ..properties import (
    Property,
    diagonally_dominant,
    full_column_rank,
    full_row_rank,
    implied,
    isometric,
    positive_semidefinite,
)
from ..result import Status
from .positive_scalars import PositiveScalar, checked_positive

Array = Any


DType = Any


@dataclass(frozen=True, eq=False)
class _Slice:
    shape: tuple
    dtype: DType


def _combine_bounds(parts, combine):
    bounds = tuple(part.norm_bound() for part in parts)
    return None if any(bound is None for bound in bounds) else combine(bounds)


def static_size(n, name):
    """Return a static nonnegative integer, rejecting booleans and array values."""
    if isinstance(n, Property):
        raise TypeError(f"{name} expects an integer, got a Property")
    if isinstance(n, (bool, np.bool_)) or (hasattr(n, "shape") and not isinstance(n, np.integer)):
        raise TypeError(f"{name} must be a static nonnegative integer")
    try:
        n = index(n)
    except TypeError:
        raise TypeError(f"{name} must be a static nonnegative integer") from None
    if n < 0:
        raise ValueError(f"{name} must be nonnegative")
    return n


def _index_array(indices, name):
    if isinstance(indices, (list, tuple, range)) and not indices:
        indices = np.empty(0, dtype=np.intp)
    indices = array_input(indices, 1, entries=False)
    dtype = canonical_dtype(indices)
    if not isinstance(dtype, np.dtype) or dtype.kind not in "iu":
        raise TypeError(f"{name} must be a one-dimensional integer array")
    return indices


def _full_slice(key):
    return (
        isinstance(key, slice)
        and key.start is key.stop is None
        and (key.step is None or index(key.step) == 1)
    )


def _selection_source(operator, *keys):
    """Find a native array to place selection indices alongside."""
    for array in (*array_leaves(operator), *keys):
        if is_device_array(array):
            return array
    return None


def coordinate_input(indices, n):
    """Narrow host coordinates without turning an invalid index into a valid one."""
    if not isinstance(indices, np.ndarray):
        return indices
    dtype = canonical_dtype(indices)
    if indices.dtype == dtype:
        return indices
    bounds = np.iinfo(dtype)
    if n <= bounds.max:
        # n is a representable invalid index; clip before transferring to the device.
        return np.clip(indices, bounds.min, n).astype(dtype)
    if np.any(indices > bounds.max) or np.any(indices < bounds.min):
        raise ValueError("JAX needs jax_enable_x64 for coordinates outside the 32-bit range")
    return indices.astype(dtype)


def _checked_indices(indices, n):
    safe, status = checked_index_data(indices, n)
    return guard(safe, status)


def checked_index_data(indices, n):
    """Safe coordinates and their bounds status, retaining narrow and unsigned ranges."""
    indices = coordinate_input(indices, n)
    dtype = canonical_dtype(indices)
    bounds = np.iinfo(dtype)
    signed = np.int64 if dtype.itemsize == 8 else np.int32
    signed_bounds = np.iinfo(signed)
    wide_unsigned = bounds.max > signed_bounds.max
    keep_unsigned = wide_unsigned and n > signed_bounds.max
    if dtype.kind == "u" and n > bounds.max:
        return (
            kernels.astype(indices, dtype=dtype if keep_unsigned else signed),
            kernels.zeros((), dtype="index", like=indices),
        )
    indices = kernels.astype(indices, dtype=signed)
    if dtype.kind == "u":
        # Moving the sign bit orders unsigned words using signed arithmetic on both backends.
        shift = signed_bounds.min if wide_unsigned else 0
        ordered = kernels.add(indices, shift) if shift else indices
        valid = kernels.lt(ordered, n + shift)
    else:
        valid = kernels.ge(indices, 0)
        if n <= bounds.max:
            valid = kernels.logical_and(valid, kernels.lt(indices, n))
    status = check(kernels.all(valid), otherwise=int(Status.VIOLATED))
    safe = kernels.where(valid, indices, 0)
    return kernels.astype(safe, dtype=dtype) if keep_unsigned else safe, status


def _exact_cast(source, target):
    if source.kind in "iu" and target.kind in "fc":
        digits = 8 * source.itemsize - int(source.kind == "i")
        precision = np.finfo(target)
        return digits <= precision.nmant + 1 and digits < precision.maxexp
    return np.can_cast(source, target, casting="safe")


def _cast_entries(value, dtype):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.astype(dtype, copy=False)
    native_backend_of(value).require_storage_dtype(dtype)
    if canonical_dtype(value.dtype) == dtype:
        return value
    changed = kernels.astype(value, dtype=dtype)
    arithmetic_dtype(changed.dtype)
    return changed


def _put_on_device(value, device):
    return backend_of(value).put_on_device(value, device)


def action_input(operator, x):
    """Cast an action input to the common dtype of its entries and the operator."""
    source = canonical_dtype(x)
    dtype = promote_dtypes(operator.dtype, source)
    return x if dtype == source else kernels.astype(x, dtype=dtype)


def stored_matrix_lower_bound(entries, shape):
    """Use each stored coordinate once, irrespective of the matrix cut."""
    rank_bound = min(map(int, shape))
    if not rank_bound or not all(map(int, entries.shape)):
        return 0
    dtype = array_dtype(entries)
    if dtype.kind in "biu":
        entries = kernels.astype(entries, dtype=working_dtype(dtype))
    magnitude = kernels.abs(entries)
    return stored_norm_lower_bound(
        kernels, magnitude, kernels.max(magnitude), rank_bound, array_dtype(magnitude)
    )


def _matrix_bound(matrix, diagonal=0):
    if any(int(size) == 0 for size in matrix.shape):
        return 0
    absolute = kernels.abs(matrix)
    columns = kernels.max(kernels.sum(absolute, axis=0)) + diagonal
    rows = kernels.max(kernels.sum(absolute, axis=1)) + diagonal
    return kernels.sqrt(columns) * kernels.sqrt(rows)


def _euclidean_bound(bounds):
    scale = reduce(kernels.maximum, bounds)
    divisor = kernels.where(kernels.eq(scale, 0), 1, scale)
    ratios = (bound / divisor for bound in bounds)
    return scale * kernels.sqrt(sum(ratio * ratio for ratio in ratios))


# Compose an orientation with an adjoint (True) or transpose (False).
orientations = {
    True: {
        "plain": "adjoint",
        "adjoint": "plain",
        "transpose": "conjugate",
        "conjugate": "transpose",
    },
    False: {
        "plain": "transpose",
        "transpose": "plain",
        "adjoint": "conjugate",
        "conjugate": "adjoint",
    },
}


def in_orientation(operator, orientation):
    """Apply a plain, transpose, adjoint or conjugate orientation to an operator."""
    if orientation == "adjoint":
        return operator.H
    if orientation == "transpose":
        return operator.T
    if orientation == "conjugate":
        return operator.T.H
    return operator


def transposed_properties(properties):
    """Carry operator promises through transpose or adjoint, swapping row/column rank."""
    swapped = {
        full_column_rank: full_row_rank,
        full_row_rank: full_column_rank,
        isometric: full_row_rank,
    }
    return frozenset(swapped.get(p, p) for p in properties if p != diagonally_dominant)


def _same_dtype(left, right):
    # A weak type (None, "real", "complex") differs from every concrete precision.
    return type(left) is type(right) and left == right


def promote_dtypes(*types):
    """Find a common dtype, preserving weak kinds and ignoring unspecified types."""
    typed = tuple(dtype for dtype in types if dtype is not None)
    if (
        typed
        and isinstance(typed[0], np.dtype)
        and typed[0].isnative
        and all(_same_dtype(typed[0], other) for other in typed[1:])
    ):
        return typed[0]
    if any(isinstance(t, str) or np.result_type(t).kind in "fc" for t in typed):
        return working_dtype(*typed)
    return np.result_type(*typed) if typed else None


def _inexact_kind(dtype):
    return "real" if isinstance(dtype, np.dtype) and dtype.kind in "biu" else dtype


def weight_dtype(weight):
    """The structural dtype of a scalar weight, retaining weak Python literals."""
    if isinstance(weight, PositiveScalar):
        return weight_dtype(weight.value)
    if type(weight) is int:
        return None
    if type(weight) is float:
        return "real"
    if type(weight) is complex:
        return "complex"
    return canonical_dtype(weight)


def weight_value(weight, dtype):
    """Resolve a scalar weight in the surrounding expression's arithmetic dtype."""
    if isinstance(weight, PositiveScalar):
        weight = checked_positive(weight, dtype=dtype)
    if not hasattr(weight, "dtype"):
        return kernels.constant(value=weight, dtype=dtype)
    return weight if weight.dtype == dtype else kernels.astype(weight, dtype=dtype)


def array_input(value, rank, *, entries=True):
    """Validate rank, convert sequences to arrays, and optionally check entry dtypes."""
    if isinstance(value, Property):
        raise TypeError("Expected array data, got a Property")
    if not hasattr(value, "shape"):
        value = np.asarray(value)
    if len(value.shape) != rank:
        raise ValueError(f"expected rank {rank}, got shape {value.shape}")
    if entries:
        arithmetic_dtype(value)
    return value


def _aligned(left, right):
    return tuple(map(int, left)) == tuple(map(int, right))


def _square(a):
    return int(a.shape[0]) == int(a.shape[1])


def exact_weight(weight):
    """The exact real and imaginary parts of a finite literal."""
    return exact_fraction(weight.real), exact_fraction(weight.imag)


def multiply_weight(left, right):
    ar, ai = left
    br, bi = right
    return ar * br - ai * bi, ar * bi + ai * br


def literal_weight(weight, types, *, subnormal=False):
    """The literal of the widest of these types that equals an exact weight, or `None`. A
    subnormal literal has few digits or none, so it has to be asked for."""
    real, imag = weight
    if any(abs(part) > float_info.max for part in weight):
        return None
    if complex not in types and float not in types:
        return int(real)
    left, right = exact_float(real), exact_float(imag)
    if left is None or right is None:
        return None
    value = complex(left, right) if complex in types else left
    return value if subnormal or not is_subnormal(value) else None


def _literals(*weights):
    types = set(map(type, weights))
    return types != {int} and types <= {int, float, complex}


def _exact_literal(operation, exact, weights):
    """The exact result of an operation on literals, or `NotImplemented` where it has to be
    rounded or becomes subnormal. Python gives the sign of a zero, but can flush others."""
    value = literal_weight(
        exact, set(map(type, weights)), subnormal=any(map(is_subnormal, weights))
    )
    if value is None:
        return NotImplemented
    try:
        rounded = operation(*weights)
        return rounded if exact_weight(rounded) == exact else value
    except (ValueError, OverflowError):
        return value


def _weight(weight, value):
    if literal_one(weight):
        return value
    if literal_one(value):
        return weight
    if _literals(weight, value):
        try:
            exact = multiply_weight(exact_weight(weight), exact_weight(value))
        except (ValueError, OverflowError):
            return weight * value  # One of them is infinite or not a number.
        return _exact_literal(mul, exact, (weight, value))
    return weight * value


def _conjugate(weight):
    if isinstance(weight, PositiveScalar):
        return weight
    if isinstance(weight, _Slice):
        return weight  # Conjugation preserves the slice's shape and dtype.
    return weight.conjugate() if type(weight) in (int, float, complex) else kernels.conj(weight)


_bijective_indices = Property("bijective_indices")


def spectral_rank(a, rtol, rank):
    """Validate a spectral tolerance or fixed rank and return the optional rank."""
    if rtol is not None and (not np.isfinite(rtol) or rtol < 0):
        raise ValueError("rtol must be finite and nonnegative")
    if rank is None:
        return None
    if rtol is not None:
        raise ValueError("rank and rtol are mutually exclusive")
    limit = min(map(int, a.shape))
    rank = static_size(rank, "rank")
    if rank > limit:
        raise ValueError(f"rank must be between 0 and {limit}")
    return rank


def checked_psd_diagonal(values, properties):
    """Check a promised PSD diagonal without changing its linear dependence on the entries."""
    if positive_semidefinite not in implied(properties):
        return values
    valid = kernels.all(
        (kernels.real(values) >= 0) & kernels.eq(kernels.imag(values), 0) & kernels.isfinite(values)
    )
    return guard(values, check(valid, otherwise=int(Status.VIOLATED)))


def _combined_weight(left, right):
    if not _literals(left, right):
        return left + right
    # Where the sum is not a literal, the two stay as separate terms. A later cancellation
    # may make their full sum representable without losing a smaller coefficient.
    try:
        parts = zip(exact_weight(left), exact_weight(right), strict=True)
        return _exact_literal(add, tuple(a + b for a, b in parts), (left, right))
    except (ValueError, OverflowError):
        return NotImplemented


def coalesce_terms(weights, terms, equal, keep_zero=None):
    """Combine structurally equal terms, dropping only literal scalar zeros."""
    combined, unique = [], []
    for weight, term in zip(weights, terms, strict=True):
        for i, previous in enumerate(unique):
            if equal(previous, term):
                total = _combined_weight(combined[i], weight)
                if total is NotImplemented:
                    continue
                combined[i] = total
                break
        else:
            unique.append(term)
            combined.append(weight)
    retained = [
        (weight, term)
        for weight, term in zip(combined, unique, strict=True)
        if not literal_zero(weight) or (keep_zero is not None and keep_zero(term))
    ]
    return tuple(zip(*retained, strict=True)) if retained else ((), ())


def adjoint_pair_defect(above, below, left, right):
    """The distance between entries aᵢⱼ and the conjugates of aⱼᵢ, with the scale of each:
    the larger of the two, or the geometric mean of the diagonal entries aᵢᵢ and aⱼⱼ."""
    scale = kernels.maximum(kernels.component_abs(above), kernels.component_abs(below))
    # The roots are taken first, so that the product need not be representable.
    roots = kernels.sqrt(kernels.abs(left)) * kernels.sqrt(kernels.abs(right))
    return kernels.component_abs(above - kernels.conj(below)), kernels.maximum(scale, roots)


def diagonal_defects(values):
    """The imaginary parts of a diagonal, which are zero in a Hermitian matrix."""
    if array_dtype(values).kind != "c":
        return ()
    return ((kernels.abs(kernels.imag(values)), kernels.abs(values)),)
