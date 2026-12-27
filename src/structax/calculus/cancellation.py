"""The size of the terms of a sum before they cancel.

Each term of a sum is factorized, or added, with an error relative to its own size. The
eigenvalues of the sum can be far smaller, and then say nothing about that error."""

from functools import reduce
from operator import add, mul
from typing import Any

import numpy as np

from .. import kernels
from ..backends import working_dtype
from ..checks import pivot_tolerance
from ..fields import array_leaves, magnitude_bits
from ..ir import ask, require
from ..ir.trace import current
from ..operators import (
    Banded,
    BlockDiagonal,
    Circulant,
    Dense,
    Diagonal,
    Factored,
    Identity,
    Inverse,
    Kronecker,
    Leaf,
    Operator,
    Permutation,
    Product,
    Selection,
    Sparse,
    Sum,
    Toeplitz,
    operators_in,
    same,
)
from ..operators.helpers import stored_matrix_lower_bound, weight_value
from ..operators.positive_scalars import PositiveScalar, checked_positive
from ..properties import hermitian, normal, positive_definite, positive_semidefinite
from ..queries import apply, dense_entries, diagonal, eigvals, entries, working_precision
from ..rules.core import properties_of
from ..rules.forms import blockwise, congruence, eigen
from .factorizations import diagonal_values
from .kronecker import aligned_axes

Array = Any


def _weighted(a):
    return [(weight_value(w, a.dtype), term) for w, term in zip(a.weights, a.terms, strict=True)]


def term_scale(a: Operator) -> Array:
    """The size of A, with the sizes of terms added where A is a sum.

    For a stored or formed matrix this is a lower bound on ‖A‖, within the root of its order. The
    tolerances on pivots and eigenvalues leave more room than that, and an upper bound
    would refuse large matrices without any cancellation."""
    if isinstance(a, Factored):
        return term_scale(a.operator)
    if isinstance(a, Sum):
        return reduce(add, (kernels.abs(w) * term_scale(term) for w, term in _weighted(a)))
    if isinstance(a, Kronecker):
        return reduce(mul, map(term_scale, a.factors))
    bounds = a.norm_bounds()
    size = bounds.upper if bounds.lower is None else bounds.lower
    if size is not None:
        return size
    if _reads_as_dense(a):
        # The bound of a stored matrix, without another eigendecomposition.
        return stored_matrix_lower_bound(ask(dense_entries(1 * a)), a.shape)
    return kernels.max(kernels.abs(ask(eigvals(a))))


def _reads_as_dense(a):
    """Whether A may be formed and has as many entries in its dense parts. Its spectrum then
    takes a dense eigendecomposition. Other structures can show theirs for less."""
    limit, count = current().dense_entry_limit, int(a.shape[0]) * int(a.shape[1])
    dense = (part for part in operators_in(a) if isinstance(part, Dense))
    stored = sum(int(part.shape[0]) * int(part.shape[1]) for part in dense)
    return count <= stored and (limit is None or count <= limit)


def main_diagonal(a: Operator) -> Array:
    """The main diagonal of A, read from storage where that shows it."""
    if isinstance(a, Kronecker):
        return reduce(kernels.kron, map(main_diagonal, a.factors))
    if isinstance(a, (Diagonal, Identity)):
        return diagonal_values(a)
    if isinstance(a, Dense):
        return kernels.diagonal(a.in_orientation(a.matrix))
    return ask(diagonal(a))


def _inexact(dtype):
    return current().dtype(working_dtype(dtype))


def axis_tolerance(parts: Any) -> float:
    """The tolerance on the spectra of some matrices, from the least precise of them. Their
    sum can have a wider dtype than the one that was factorized."""
    return max(pivot_tolerance(int(p.shape[0]), _inexact(working_precision(p))) for p in parts)


def survives_cancellation(values: Array, sizes: Array, axes: Any, *, every: bool) -> Array:
    """Whether sums of eigenvalues keep digits beyond the rounding errors of terms of these
    sizes, whose factors on each axis are given. Every entry must where its sign or its
    reciprocal counts, as in a definite matrix. Otherwise entries may vanish, but not all of
    them."""
    tolerance = max(map(axis_tolerance, axes))
    left = kernels.abs(values)
    if not every:
        sizes, left = kernels.max(sizes), kernels.max(left)
    return kernels.all(left >= tolerance * sizes)


def _tolerance(a):
    """The tolerance for a sum, from its least precise part. The sum can have a wider dtype
    than the parts that were rounded."""

    def dtypes(part):
        if isinstance(part, Sum):
            yield from (w.dtype for w in part.weights if hasattr(w, "dtype"))
        children = part.terms if isinstance(part, Sum) else getattr(part, "factors", ())
        for child in children:
            yield from dtypes(child)
        if not children:
            yield part.dtype

    return max(pivot_tolerance(len(a.terms), _inexact(dtype)) for dtype in dtypes(a))


def resolved_diagonal(a: Sum) -> Array:
    """Whether every diagonal entry of a sum exceeds the rounding error of its own terms. No
    eigenvalue of a definite matrix can be resolved if its smallest entry there is not."""
    parts = [w * ask(diagonal(term)) for w, term in _weighted(a)]
    left, sizes = kernels.abs(reduce(add, parts)), reduce(add, map(kernels.abs, parts))
    return kernels.all(left >= _tolerance(a) * sizes)


def resolved_entries(a: Sum) -> Array:
    """Whether the entries of a sum of diagonal matrices are known, where they may be zero.

    An entry is known if it exceeds the rounding error of its terms, or if the error that its
    own products and additions made is far below it. A zero is then known only if they were
    exact, as in 1 − 1. In 3 + M − M a large M takes the digits of the three."""
    parts = _bounded_terms(a)
    total, error = reduce(_bounded_sum, parts)
    left, size = kernels.abs(total), reduce(add, (kernels.abs(part) for part, _ in parts))
    tolerance = _tolerance(a)
    # The tolerances can underflow, so an error has to be below the entry as well.
    large = (left > error) & (left >= tolerance * size)
    return kernels.all(kernels.eq(error, 0) | large | (left > 0) & (error <= tolerance * left))


def resolved_products(a: Operator) -> Array:
    """Whether no product in A, and no number that it stores, was read as zero without being
    zero. Terms are added with their sizes here, so this does not show any cancellation.

    Each row counts with its diagonal entry, or with the sizes of all entries where that is
    zero or where A is a product. A subnormal entry far from the diagonal of a covariance
    matrix is then harmless, but a row that holds nothing else is not. Products are formed in
    some order, so the products from the left count as well. No factor is formed beyond the
    limit on dense entries."""
    if (known := _resolved_congruence(a)) is not None:
        return known
    limit, found = current().dense_entry_limit, []
    room = float("inf") if limit is None else limit
    for size, error in (
        *(_row_sizes(chain, None, room) for chain in _chains(a)),
        _rows(a, None, room),
    ):
        known = kernels.eq(error, 0) | (size > error) | kernels.eq(size, float("inf"))
        found.append(kernels.all(known))
    return reduce(kernels.logical_and, found)


def _chains(a):
    """The leading factors of every product in A whose zero rows are zero rows of A, and its
    single factors where they have another dtype."""
    if isinstance(a, Factored):
        return _chains(a.operator)
    if isinstance(a, Sum):
        return _chains(a.terms[0]) if len(a.terms) == 1 else []
    if isinstance(a, Kronecker):
        return [chain for part in a.factors for chain in _chains(part)]
    if isinstance(a, BlockDiagonal):
        return [chain for part in a.blocks for chain in _chains(part)]
    if not isinstance(a, Product):
        return []
    alone = [
        (part,) for part in a.factors if isinstance(part.dtype, np.dtype) and part.dtype != a.dtype
    ]
    return alone + [a.factors[:stop] for stop in range(2, len(a.factors))]


def _resolved_congruence(a):
    """The same for B K Bᴴ with a stored B and a stored semidefinite K, or nothing for another
    matrix. Its rows are zero where its diagonal is, so each row counts with ∑ⱼ |Bₖⱼ|² Kⱼⱼ.

    As |Kᵢⱼ|² ≤ Kᵢᵢ Kⱼⱼ, a change of Bₖⱼ changes the root of this size by at most its product
    with the root of Kⱼⱼ. The changes below, from what row k itself reads and loses, must be
    within the rounding error of that root. Where every term is a normal number, a product
    with an entry beside the diagonal of K can still be lost. This is not tested."""
    if not isinstance(a, Product) or len(a.factors) != 3:
        return None
    outer, middle, last = a.factors
    if (
        not isinstance(outer, Dense)
        or not isinstance(middle, Dense)
        or outer.dtype != middle.dtype
        or getattr(outer.dtype, "kind", None) not in ("f", "c")
        or positive_semidefinite not in properties_of(middle)
        or not same(outer.H, last)
    ):
        return None
    entries = outer.in_orientation(outer.matrix)
    parts, stored = _real_parts(entries), _real_parts(middle.matrix)
    main = kernels.diagonal(stored[0])
    info, count = np.finfo(main.dtype), int(main.shape[0])
    tiny, eps = float(info.tiny), float(info.eps)

    def number(where):
        return kernels.astype(where, dtype=main.dtype)

    # A subnormal Kⱼⱼ counts with the smallest normal number.
    root = kernels.sqrt(kernels.where(kernels.is_zero(main), main, kernels.maximum(main, tiny)))
    terms = [scaled * scaled for scaled in (part * root for part in parts)]
    size = kernels.sqrt(reduce(add, (kernels.sum(term, axis=1) for term in terms)))
    # Subnormal entries of K change the product by at most the smallest normal number times
    # (∑ⱼ |Bₖⱼ|)², over the columns that hold them.
    rows = (kernels.any_subnormal(part, axis=1) for part in stored)
    reach = kernels.abs(entries) * number(reduce(kernels.logical_or, rows))
    lost = kernels.sum(reach, axis=1) * (len(parts) * tiny / eps) ** 0.5
    for part, term in zip(parts, terms, strict=True):
        # Subnormal entries of B, and products below the smallest normal number. One within a few
        # roundings of it counts as well, since another order of its factors can round it down.
        zero = kernels.is_zero(part)
        small = number((kernels.abs(part) < tiny) & kernels.logical_not(zero)) * root
        normal = kernels.all(zero | kernels.eq(root, 0) | (term >= (1 + 8 * eps) * tiny), axis=1)
        lost = lost + kernels.sum(small, axis=1) * (2 * count**0.5 * tiny / eps)
        lost = lost + number(kernels.logical_not(normal)) * ((2 * count * tiny) ** 0.5 / eps)
    return kernels.all(kernels.eq(lost, 0) | (size > lost))


def _real_parts(x):
    """The real array X, or the real and the imaginary part of a complex one."""
    return (kernels.real(x), kernels.imag(x)) if x.dtype.kind == "c" else (x,)


def _row_sizes(factors, vector, room):
    """The product of |A₁| |A₂| … with nonnegative columns, or with ones, and a bound on the
    error of its products. No factor is formed that is larger than the product."""
    room = min(room, int(factors[0].shape[0]) ** 2)
    if vector is None:
        last = factors[-1]
        dtype = np.finfo(_inexact(last.dtype)).dtype
        whole = getattr(last.dtype, "kind", "f") in "iu"
        shape = int(last.shape[1]), 1
        ones = kernels.ones(shape, dtype=last.dtype if whole else dtype)
        vector = ones, kernels.zeros(shape, dtype=dtype)
    for part in reversed(factors):
        vector = _rows(part, vector, room)
    return vector


def _rows(a, vector, room):
    """The product of |A| with such columns, or the size of each row of A without them."""
    if isinstance(a, Factored):
        return _rows(a.operator, vector, room)
    if isinstance(a, Product):
        return _row_sizes(a.factors, vector, room)
    if isinstance(a, Sum):
        terms = []
        for weight, term in zip(a.weights, a.terms, strict=True):
            rows = _rows(term, vector, room)
            weight, error = _stored_weight(weight, rows[0])
            value, hidden = _size(weight)
            terms.append(_size(*_bounded_product((value, hidden + error), rows)))
        return tuple(reduce(add, parts) for parts in zip(*terms, strict=True))
    if isinstance(a, BlockDiagonal):
        blocks, start = [], 0
        for part in a.blocks:
            stop = start + int(part.shape[1])
            blocks.append(_rows(part, vector and tuple(v[start:stop] for v in vector), room))
            start = stop
        return tuple(kernels.concatenate(parts) for parts in zip(*blocks, strict=True))
    if isinstance(a, Kronecker):
        return _kronecker_rows(a.factors, vector, room)
    if isinstance(a, (Diagonal, Identity)):
        size, error = _size(ask(diagonal(a)))
        rows = size[:, None], error[:, None]
        return rows if vector is None else _size(*_bounded_product(rows, vector))
    if isinstance(a, Dense):
        return _entry_rows(a.in_orientation(a.matrix), vector)
    if (stored := _coordinates(a)) is not None:
        return _coordinate_rows(a, stored, vector)
    # A normal matrix with a root is semidefinite up to its phase, but a factor may not be.
    known = normal if vector is None else positive_semidefinite
    inverted = isinstance(a, Inverse)
    bounded = (inverted or isinstance(a, Leaf)) and (
        known in properties_of(a) or inverted and known in properties_of(a.operand)
    )
    if not bounded and int(a.shape[0]) * int(a.shape[1]) <= room:
        values, error = _formed_entries(a, room)
        return _entry_rows(values, vector, error)
    rows = _inverse_rows(a, room) if inverted else _leaf_rows(a)
    if vector is None:
        return rows
    if not bounded:
        # A map that is too large to form has only a norm.
        vector = tuple(kernels.max(part, axis=0)[None] for part in vector)
    return _size(*_bounded_product(rows, vector))


def _entry_rows(values, vector, error: Any = 0):
    """The row sizes of a matrix from its entries."""
    pair = kernels.abs(values), _size(values, error)[1]
    if vector is not None:
        columns = tuple(part[None] for part in vector)
        pair = _size(*_bounded_product(tuple(part[:, :, None] for part in pair), columns))
        return tuple(kernels.sum(part, axis=1) for part in pair)
    rows = tuple(kernels.sum(part, axis=1) for part in pair)
    if values.shape[0] == values.shape[1]:
        rows = _diagonal_first(tuple(kernels.diagonal(part) for part in pair), rows)
    return tuple(row[:, None] for row in rows)


def _diagonal_first(main, rows):
    """The sizes of the diagonal entries, or those of the rows where they are zero."""
    empty = kernels.eq(main[0], 0) & kernels.eq(main[1], 0)
    return tuple(kernels.where(empty, row, part) for part, row in zip(main, rows, strict=True))


def _coordinates(a):
    """The rows, columns and values that a sparse matrix or a choice of rows stores, and
    whether coordinates can repeat."""
    if isinstance(a, Sparse):
        found = [(*a.checked_coordinates(), a.values, True)]
    elif hasattr(a, "coalesce"):
        places = range(len(a.rows)) if a.coalesce is None else a.coalesce
        rows, cols = (
            kernels.constant(a.values, value=tuple(part[i] for i in places), dtype="index")
            for part in (a.rows, a.cols)
        )
        found = [(rows, cols, a.values, a.coalesce is not None)]
    elif isinstance(a, (Permutation, Selection)):
        indices = a.checked_indices()
        ones = kernels.ones(indices.shape, dtype=np.finfo(_inexact(a.dtype)).dtype, like=indices)
        found = [(kernels.arange(indices, n=int(indices.shape[0])), indices, ones, False)]
    elif isinstance(a, Banded):
        found = []
        for offset, band in zip(a.offsets, a.bands, strict=True):
            along = kernels.arange(band, n=int(band.shape[0]))
            found.append((along + max(-offset, 0), along + max(offset, 0), band, False))
    else:
        return None
    if a.orientation in ("transpose", "adjoint"):
        return [(cols, rows, *rest) for rows, cols, *rest in found]
    return found


def _coordinate_rows(a, stored, vector):
    """The row sizes of a matrix from its stored entries."""
    count, parts, main = int(a.shape[0]), [], []
    for rows, cols, values, repeated in stored:
        error = _size(values)[1]
        if repeated and int(values.shape[0]) > 1:
            rows, cols, values, error = _merged(rows, cols, values)
        pair = kernels.abs(values), error
        if vector is None:
            here = kernels.eq(rows, cols)
            main.append(tuple(_gathered(kernels.where(here, x, 0), rows, count) for x in pair))
        else:
            columns = tuple(kernels.gather(part, cols) for part in vector)
            pair = _size(*_bounded_product(tuple(part[:, None] for part in pair), columns))
        parts.append(tuple(_gathered(part, rows, count) for part in pair))
    total = tuple(reduce(add, part) for part in zip(*parts, strict=True))
    if vector is not None:
        return total
    if count == int(a.shape[1]):
        total = _diagonal_first(tuple(reduce(add, x) for x in zip(*main, strict=True)), total)
    return tuple(part[:, None] for part in total)


def _merged(rows, cols, values):
    """Sorted coordinates, where the first entry at each place has the sum of all entries
    there with a bound on its error, and the others are zero."""
    order = kernels.argsort(cols)
    order = kernels.gather(order, kernels.argsort(kernels.gather(rows, order)))
    rows, cols, values = (kernels.gather(part, order) for part in (rows, cols, values))
    moved = kernels.ne(rows[1:], rows[:-1]) | kernels.ne(cols[1:], cols[:-1])
    places = kernels.pad(kernels.prefix_sum(kernels.astype(moved, dtype=rows.dtype)), before=1)
    first = kernels.eq(kernels.pad(kernels.astype(moved, dtype=rows.dtype), before=1), 1)
    first = first | kernels.eq(kernels.arange(rows, n=int(rows.shape[0])), 0)

    def totals(part):
        """The sum over the entries at the same place, for each entry."""
        return kernels.gather(_gathered(part, places, int(rows.shape[0])), places)

    total, error = totals(values), totals(_size(values)[1])
    whole, split = values.dtype.kind in "iu", values.dtype.kind == "c"
    for part in (kernels.real(values), kernels.imag(values)) if split else (values,):
        x = kernels.astype(part, dtype=_inexact(part.dtype))
        up, down = totals(kernels.maximum(x, 0)), totals(kernels.maximum(-x, 0))
        if whole:
            error = error + _integer_error(up, part.dtype) + _integer_error(-down, part.dtype)
            continue
        # Every partial sum lies between −down and up. It is exact if it is a multiple of the
        # last digit of each entry and has no more digits than the precision.
        limits, size = np.finfo(x.dtype), kernels.abs(x)
        mantissa, _ = kernels.frexp(size)
        power, short = _digits(x)
        zero = kernels.eq(x, 0)
        above = size / kernels.where(zero, size + 1, mantissa)
        spare = kernels.where(short, 2.0 ** ((limits.nmant + 2) // 2), size * 0 + 1)
        spare = kernels.where(power, 2.0**limits.nmant, spare)
        ones = kernels.ones(x.shape, dtype=x.dtype, like=x)
        count = totals(ones)
        rounded = totals(kernels.where(zero | (kernels.maximum(up, down) < above * spare), 0, ones))
        bound = float(limits.eps) * count * (up + down)
        error = error + kernels.where(kernels.eq(rounded, 0), 0, bound)
        # A partial sum can be subnormal between entries of both signs, where the last digit of
        # one is. It is then lost, as in 3/2 m − m + 4 m for the smallest normal number m, but
        # not from the same sum of scaled entries. A larger sum is only rounded.
        scale = 2.0**limits.nmant
        low = totals(kernels.where(zero | (size >= scale * float(limits.tiny)), 0, ones))
        mixed = (up > 0) & (down > 0) & (low > 0)
        near = mixed & (up + down < float(limits.max) / scale)
        plain, scaled = (kernels.where(near, part, 0) * scale for part in (totals(x), x))
        error = kernels.where(kernels.eq(plain, totals(scaled)), error, float("inf"))
    error = _size(total, error)[1]
    return rows, cols, kernels.where(first, total, 0), kernels.where(first, error, 0)


def _gathered(values, rows, count):
    return kernels.scatter_add(values, rows, n=count)


def _formed_entries(a, room):
    """The entries of A, with an error where a stored number or a reciprocal is lost. The
    fast product with a Toeplitz matrix would add rounding errors to its zeros."""
    count = int(a.shape[0])
    if isinstance(a, (Circulant, Toeplitz)):
        along = kernels.arange(a.column, n=count)
        rows, cols = (
            kernels.reshape(kernels.broadcast_to(part, shape=(count, count)), shape=(-1,))
            for part in (along[:, None], along[None])
        )
        values = kernels.reshape(ask(entries(a, rows, cols)), shape=(count, count))
    else:
        # Inside a matrix function, the entries of another one are only planned in a sum.
        values = ask(dense_entries(1 * a))
    error = _unread(a, values)
    return values, error + _inverse_rows(a, room)[1] if isinstance(a, Inverse) else error


def _unread(a, values):
    """The error of entries that were read from the arrays of A. Arithmetic on a subnormal
    number can leave a zero, so a zero is exact only where A stores no such number."""
    error = _size(values)[1]
    for array in array_leaves(a):
        if array is not values and hasattr(array, "dtype") and array.dtype.kind in "fc":
            error = _raised(error, kernels.eq(values, 0) & ~_stored_exactly(array))
    return error


def _inverse_rows(a, room):
    """The reciprocal row sizes of the operand, which are a lower bound where it is definite."""
    size, error = _rows(a.operand, None, room)
    size = kernels.astype(size, dtype=_inexact(size.dtype))
    lost = (error > 0) & (error >= size)
    # A solve reports an operand with a zero row as singular.
    size = 1 / kernels.where(kernels.eq(size, 0), size + 1, size)
    small = size < float(np.finfo(size.dtype).tiny)
    error = _raised(kernels.zeros(size.shape, dtype=size.dtype), small)
    return size, kernels.where(lost, float("inf"), error)


def _kronecker_rows(factors, vector, room):
    if vector is None:
        rows = [tuple(part[:, 0] for part in _rows(factor, None, room)) for factor in factors]
        return tuple(part[:, None] for part in reduce(_bounded_tensor, rows))
    columns = int(vector[0].shape[1])
    shape = [*(int(factor.shape[1]) for factor in factors), columns]
    for axis in reversed(range(len(factors))):
        front = (
            kernels.moveaxis(kernels.reshape(v, shape=tuple(shape)), source=axis, destination=0)
            for v in vector
        )
        moved = tuple(kernels.reshape(v, shape=(shape[axis], -1)) for v in front)
        rest = shape[:axis] + shape[axis + 1 :]
        shape[axis] = int(factors[axis].shape[0])
        vector = tuple(
            kernels.moveaxis(
                kernels.reshape(v, shape=(shape[axis], *rest)), source=0, destination=axis
            )
            for v in _rows(factors[axis], moved, room)
        )
    return tuple(kernels.reshape(v, shape=(-1, columns)) for v in vector)


def _leaf_rows(a):
    """The row sizes of an operator that is not read entry by entry. A semidefinite matrix
    has a zero row where its diagonal is zero, so the diagonal stands for the rows. The norm
    stands for a row of another matrix whose diagonal entry is zero or is not stored."""
    count, norm = int(a.shape[0]), a.norm_bound()
    if not hasattr(norm, "dtype"):
        dtype = np.finfo(_inexact(a.dtype)).dtype
        norm = kernels.constant(value=1 if norm is None else norm, dtype=dtype)
    exact = kernels.constant(value=True, dtype=bool)
    for array in array_leaves(a):
        if hasattr(array, "dtype") and array.dtype.kind in "fc":
            exact = exact & _stored_exactly(array)
    size, stored = kernels.zeros((count,), dtype=norm.dtype), isinstance(a, Leaf)
    if stored and count == int(a.shape[1]):
        size = size + kernels.abs(ask(diagonal(a)))
    if not stored or positive_semidefinite not in properties_of(a):
        size = kernels.where(kernels.eq(size, 0) & exact, norm, size)
    small = size < float(np.finfo(size.dtype).tiny)
    error = _raised(kernels.zeros((count,), dtype=size.dtype), small & ~exact)
    return size[:, None], error[:, None]


def _stored_exactly(x):
    """Whether an array holds no subnormal numbers."""
    found = map(kernels.any_subnormal, _real_parts(x))
    return kernels.logical_not(reduce(kernels.logical_or, found))


def _size(x, error: Any = 0):
    """The size of X, where integers keep their dtype, with an error for hidden numbers."""
    size = kernels.abs(x)
    error = error + kernels.zeros(size.shape, dtype=size.dtype)
    return (x, error) if x.dtype.kind in "iu" else (size, _hidden(error, x))


def _stored_weight(weight, entries):
    """A weight as an array, with the error of a literal in the dtype of its product."""
    if isinstance(weight, PositiveScalar):
        weight = checked_positive(weight)
    if hasattr(weight, "dtype"):
        return weight, 0
    dtype = (weight * entries).dtype
    return kernels.constant(value=weight, dtype=dtype), _literal_error(weight, dtype)


def _bounded_terms(a):
    """The weighted diagonals of a sum, each with a bound on its rounding error."""
    terms = []
    for weight, term in zip(a.weights, a.terms, strict=True):
        entries = _bounded_entries(term)
        if type(weight) is int and weight == 1 and entries[0].dtype.kind == "c":
            terms.append(entries)
            continue
        weight, error = _stored_weight(weight, entries[0])
        terms.append(_bounded_product(_stored_value(weight, error), entries))
    return terms


def _literal_error(weight, dtype):
    """The error of a literal in `dtype`, where a part of it is a whole number or is too small.
    Other literals stand for their rounded values."""
    if dtype.kind in "iu":
        return 0
    limits, error = np.finfo(dtype), 0.0
    tiny = float(limits.tiny)
    for part in (weight.real, weight.imag):
        rounded = float(limits.dtype.type(part))
        small = magnitude_bits(part) and abs(rounded) < tiny
        if small or rounded != part and float(part).is_integer():
            error += max(abs(rounded - part), tiny)
    return error


def _bounded_entries(a):
    """The diagonal of A with a bound on its rounding error, in the dtypes that form it."""
    if isinstance(a, Sum):
        return reduce(_bounded_sum, _bounded_terms(a))
    if isinstance(a, Product):
        return reduce(_bounded_product, map(_bounded_entries, a.factors))
    if isinstance(a, Kronecker):
        return reduce(_bounded_tensor, map(_bounded_entries, a.factors))
    value, error = _stored_value(ask(diagonal(a)))
    if isinstance(a, (Diagonal, Identity)):
        return value, error
    limits = np.finfo(_inexact(value.dtype))
    return value, error + float(limits.eps) * kernels.abs(value) + float(limits.tiny)


def _stored_value(x, error=0):
    """Keep both components. The absolute error is real, including hidden digits in either."""
    return x, _size(x, error)[1]


def _hidden(error, x):
    """The error with the smallest normal number added where X has a subnormal part."""
    for part in (kernels.real(x), kernels.imag(x)):
        tiny = float(np.finfo(part.dtype).tiny)
        error = _raised(error, (kernels.abs(part) < tiny) & ~kernels.is_zero(part))
    return error


def _raised(error, where):
    """The error with the smallest normal number added to some entries. A choice between two
    literals would take the default precision, which can read that number as zero."""
    return kernels.where(where, error + float(np.finfo(error.dtype).tiny), error)


def _converted(pair, dtype):
    """A value in the floating dtype of an operation, where a long integer is rounded."""
    value, error = pair
    if value.dtype == dtype:
        return pair
    rounded = kernels.astype(value, dtype=dtype)
    if value.dtype.kind in "iu":
        limits, size = np.finfo(dtype), kernels.abs(rounded)
        lost = kernels.where(size < 2.0 ** (limits.nmant + 1), 0, float(limits.eps) * size)
        error = kernels.astype(error, dtype=limits.dtype) + lost
    return rounded, error


def _integer_error(estimate, dtype):
    """Zero where an integer operation stays in its range, from a floating estimate of its
    result, and infinity where it can wrap around."""
    limits, margin = np.iinfo(dtype), 1 - 2.0**-20
    inside = (estimate >= limits.min * margin) & (estimate <= limits.max * margin)
    return kernels.where(inside, 0.0, float("inf"))


def _bounded_sum(left, right):
    dtype = (left[0] + right[0]).dtype
    if dtype.kind in "iu":
        x, y = (kernels.astype(part[0], dtype=_inexact(dtype)) for part in (left, right))
        return left[0] + right[0], left[1] + right[1] + _integer_error(x + y, dtype)
    (x, dx), (y, dy) = _converted(left, dtype), _converted(right, dtype)
    value = x + y
    error = dx + dy
    for parts in zip(_real_parts(x), _real_parts(y), _real_parts(value), strict=True):
        error = error + _sum_error(*parts)
    return value, error


def _sum_error(x, y, value):
    # The error of an addition, after D. E. Knuth, The Art of Computer Programming, 4.2.2.
    change = value - x
    error = kernels.abs((x - (value - change)) + (y - change))
    # It can underflow beside an entry whose last digit does.
    limits = np.finfo(value.dtype)
    floor = float(limits.tiny) / float(limits.eps)
    small = (kernels.abs(x) < floor) | (kernels.abs(y) < floor)
    trivial = kernels.eq(x, 0) | kernels.eq(y, 0) | kernels.eq(x, -y)
    return _raised(error, small & ~trivial)


def _bounded_product(left, right):
    """The entrywise product of two such pairs. It is exact for a zero, a power of two, or
    two entries whose digits fill at most half of the precision. Its error is only bounded
    otherwise, since fused operations would hide it."""
    dtype = (left[0] * right[0]).dtype
    if dtype.kind in "iu":
        x, y = (kernels.astype(part[0], dtype=_inexact(dtype)) for part in (left, right))
        return left[0] * right[0], left[1] + right[1] + _integer_error(x * y, dtype)
    (x, dx), (y, dy) = _converted(left, dtype), _converted(right, dtype)
    value, limits = x * y, np.finfo(dtype)
    if dtype.kind == "c":
        # Each input radius bounds either component. Sum the two output radii
        # to bound the modulus, counting cancellation inside the product too.
        a, b = _real_parts(x)
        c, d = _real_parts(y)

        def component(u, v, actual):
            first = _bounded_product((a, dx), (u, dy))
            second = _bounded_product((b, dx), (v, dy))
            estimate, error = _bounded_sum(first, second)
            # Native complex multiplication may fuse a multiply and an add.
            return error + kernels.abs(actual - estimate)

        return value, component(c, -d, kernels.real(value)) + component(d, c, kernels.imag(value))
    size = kernels.abs(value)
    known_x, known_y = kernels.eq(dx, 0), kernels.eq(dy, 0)
    zero = kernels.eq(x, 0) & known_x | kernels.eq(y, 0) & known_y
    (power, short), (other, brief) = _digits(x), _digits(y)
    normal = (size >= float(limits.tiny)) & (power | other | short & brief)
    error = kernels.abs(x) * dy + kernels.abs(y) * dx + dx * dy + float(limits.eps) * size
    exact = zero | known_x & known_y & normal
    return value, kernels.where(exact, 0, kernels.maximum(error, float(limits.tiny)))


def _bounded_tensor(left, right):
    columns = tuple(part[:, None] for part in left), tuple(part[None] for part in right)
    value, error = _bounded_product(*columns)
    return kernels.reshape(value, shape=(-1,)), kernels.reshape(error, shape=(-1,))


def _digits(x):
    """Whether each entry is a power of two, and whether half of the digits hold it."""
    mantissa, _ = kernels.frexp(x)
    stored = np.finfo(x.dtype).nmant
    digits = kernels.ldexp(mantissa, (stored + 1) // 2)
    # Adding this constant rounds to an integer.
    whole = 1.5 * 2.0**stored
    return kernels.eq(kernels.abs(mantissa), 0.5), kernels.eq((digits + whole) - whole, digits)


def sums_within(a: Operator) -> list[Sum]:
    """The sums whose spectra make up that of A."""
    if isinstance(a, Factored):
        return sums_within(a.operator)
    if isinstance(a, Inverse):
        return sums_within(a.operand)
    if isinstance(a, (Kronecker, BlockDiagonal)):
        parts = a.factors if isinstance(a, Kronecker) else a.blocks
        return [found for part in parts for found in sums_within(part)]
    if not isinstance(a, Sum) or not int(a.shape[0]):
        return []
    return [a] if len(a.terms) > 1 else sums_within(a.terms[0])


def _probes(n, dtype):
    """Three vectors without a common zero or symmetry, as columns."""
    rates = kernels.constant(value=(1.0, 2**0.5, 3**0.5), dtype=np.finfo(dtype).dtype)
    return kernels.astype(2 + kernels.cos(kernels.arange(n=n)[:, None] * rates), dtype=dtype)


def _axis_values(parts, *, separated, symmetric):
    """Columns that show the size of every factor on one axis: the eigenvalues, in one order
    for all of them, or products with a few vectors where the factors have no common
    eigenbasis or finding it would form a matrix."""
    if all(isinstance(part, (Diagonal, Identity)) for part in parts):
        return [main_diagonal(part)[:, None] for part in parts]
    (first, *others) = [part for part in parts if not isinstance(part, Identity)]
    values = None
    if all(same(first, part) for part in others):
        limit = current().limits.max_dense_entries
        formed = isinstance(first, Dense) or (
            limit is not None and int(first.shape[0]) ** 2 <= limit
        )
        if hermitian in properties_of(first) and (separated or formed):
            values = ask(eigvals(first))
        elif symmetric and isinstance(first, Dense):
            # The rest of A cancels a skew part, which is then a multiple of the identity.
            values, _ = kernels.eigh(first.in_orientation(first.matrix))
    if values is not None:
        pairs: list[Any] = [
            diagonal_values(p) if isinstance(p, Identity) else values for p in parts
        ]
        return [part[:, None] for part in pairs]
    vectors = _probes(int(first.shape[0]), working_precision(first))
    return [vectors if isinstance(p, Identity) else ask(apply(p, vectors)) for p in parts]


def _tensor_columns(x, y):
    """The Kronecker product of every column of X with the same column of Y."""
    return kernels.reshape(x[:, None] * y[None], shape=(x.shape[0] * y.shape[0], -1))


def resolved_modes(a: Operator, *, separated: bool = False) -> tuple[Array, ...]:
    """Statuses for a solve, sign or determinant of A from the spectra of its axes.

    These need every eigenvalue, so a large one must not stand in for another that the axes
    cancel. On an axis without a known spectrum the rows of A count instead, since A is
    within rounding of a singular matrix if one of them cancels. Definite sums are checked
    where their axes are combined, unless every term is diagonal. `separated` says that each
    axis already has an eigenform, so that its eigenvalues are at hand."""
    statuses = []
    for part in sums_within(a):
        axes = aligned_axes(part)
        factors = part.terms if axes is None else [factor for axis in axes for factor in axis]
        if all(isinstance(factor, (Diagonal, Identity)) for factor in factors):
            statuses.append(require(resolved_entries(part)))
            continue
        if axes is None or positive_definite in properties_of(part):
            continue
        symmetric = hermitian in properties_of(part)
        columns = [_axis_values(axis, separated=separated, symmetric=symmetric) for axis in axes]
        terms = [
            weight * reduce(_tensor_columns, factors)
            for (weight, _), factors in zip(
                _weighted(part), zip(*columns, strict=True), strict=True
            )
        ]
        left = kernels.max(kernels.abs(reduce(add, terms)), axis=1)
        sizes = kernels.max(reduce(add, map(kernels.abs, terms)), axis=1)
        statuses.append(require(survives_cancellation(left, sizes, axes, every=True)))
    return tuple(statuses)


def resolved_form(a: Operator, form: Operator) -> tuple[Array, ...]:
    """The statuses of `resolved_modes` where a form of A comes from its axes, and none where
    A was formed first, since its entries then cancel without the error of an eigensolver."""
    parts = eigen.parts(form) or congruence.parts(form)
    if parts is None:
        return () if blockwise.parts(form) is None else resolved_modes(a)
    basis, middle = parts
    if isinstance(basis, Leaf) and not isinstance(basis, Identity):
        return ()
    return resolved_modes(a, separated=isinstance(middle, Diagonal))
