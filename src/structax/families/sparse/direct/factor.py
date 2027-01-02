"""Sparse assembly, direct factorizations, solves and inertia."""

from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from functools import lru_cache
from math import sqrt
from typing import Any, ClassVar, cast

import numpy as np

from .... import kernels as k
from ....backends import canonical_dtype
from ....calculus.derivatives import pseudoinverse_pullback
from ....calculus.symmetry import assembled_around, entries_match
from ....calculus.tangents import pseudoinverse_tangent
from ....checks import structure_tolerance
from ....errors import Unsupported
from ....fields import static
from ....ir import ask, guard, require, verify_promise
from ....kernels.declare import inexact
from ....operators import (
    Array,
    Banded,
    Block,
    BlockDiagonal,
    Diagonal,
    Identity,
    Inverse,
    Leaf,
    Operator,
    Permutation,
    Product,
    Pseudoinverse,
    Selection,
    Sum,
    Zero,
    diag,
    same,
)
from ....operators.builders import permutation_from_bijection
from ....operators.capabilities import wider_storage_dtype
from ....properties import hermitian, positive_definite
from ....queries import (
    Apply,
    Inertia,
    LeastSquares,
    SLogDet,
    diagonal,
    logabsdet,
    lstsq,
    solve,
    working_precision,
)
from ....queries import inertia as inertia
from ....rules import forms as factored_forms
from ....rules.core import (
    Pullback,
    factorization,
    properties_of,
    pullback,
    reduction,
    rewrite,
    tangent,
)
from .analysis import (
    _AMD,
    _ND,
    SparseOrdering,
    SparseQRAnalysis,
    SparseTriangular,
    StaticSparse,
    _analyze,
    _inverse_order,
    _ordering,
    _pattern,
    _sparse_storage_dtype,
    _stack,
    analyze_sparse,
    analyze_sparse_qr,
    static_sparse,
    stored_values,
)
from .kernels import (
    _elimination_indices,
    _indices,
    _sparse_eliminate,
    _sparse_qr_apply,
    _sparse_qr_factor,
    _sparse_substitute,
    _substitution_indices,
)

_CHOL = "Golub & Van Loan, Matrix Computations, 4th ed., §4.2"


_SQD = "R. J. Vanderbei, Symmetric Quasidefinite Matrices, SIAM J. Optim. 5 (1995)"


def _assembly_children(a):
    if isinstance(a, Block):
        return tuple(part for row in a.rows for part in row)
    if isinstance(a, BlockDiagonal):
        return a.blocks
    return a.factors if isinstance(a, Product) else a.terms


def _has_sparse_parts(a):
    if isinstance(a, StaticSparse):
        return True, True
    if isinstance(a, (Diagonal, Identity, Zero, Banded, Selection, Permutation)):
        return True, False
    if isinstance(a, (Product, Sum, Block, BlockDiagonal)):
        parts = _assembly_children(a)
        supported, sparse_parts = zip(*map(_has_sparse_parts, parts), strict=True)
        return all(supported), any(sparse_parts)
    return False, False


def _can_assemble(a):
    return getattr(a.dtype, "kind", None) in ("f", "c") and all(_has_sparse_parts(a))


@wider_storage_dtype.register
def _assembly_dtype(a: Sum | Product | Block | BlockDiagonal, dtype):
    """Widen an assemblable expression before its sparse rewrite reduces the entries."""
    if a.dtype != dtype and _can_assemble(a):
        return _sparse_storage_dtype(a, dtype)
    return None


def _background(a):
    """Take the first sparse ordering and the strictest explicit fill limit."""
    if isinstance(a, StaticSparse):
        yield a
    elif isinstance(a, (Product, Sum, Block, BlockDiagonal)):
        for part in _assembly_children(a):
            yield from _background(part)


def _accumulate(values, pairs):
    unique = tuple(sorted(set(pairs)))
    if pairs != unique:
        positions = {pair: p for p, pair in enumerate(unique)}
        values = k.scatter_add(
            values, _indices(tuple(positions[pair] for pair in pairs), values), n=len(unique)
        )
    return values, unique


@lru_cache(maxsize=128)
def _product_support(left, right):
    by_row = {}
    for q, (j, i) in enumerate(right):
        by_row.setdefault(j, []).append((q, i))
    pairs, take_left, take_right = [], [], []
    for p, (i, j) in enumerate(left):
        for q, column in by_row.get(j, ()):
            pairs.append((i, column))
            take_left.append(p)
            take_right.append(q)
    return tuple(pairs), tuple(take_left), tuple(take_right)


@dataclass(frozen=True, repr=False, eq=False)
class _AssembledSparse(StaticSparse):
    """A Hermitian assembly with the sum of term magnitudes at each coordinate."""

    _serializable: ClassVar[bool] = False
    magnitudes: Array = field(kw_only=True)


def _term_magnitudes(a, dtype):
    if isinstance(a, _AssembledSparse):
        return a.magnitudes
    terms = k.abs(k.astype(a.values, dtype=dtype))
    if a.coalesce is not None:
        terms = k.scatter_add(terms, _indices(a.coalesce, terms), n=len(a.rows))
    return terms


def _assemble_part(a, dtype, like, *, absolute=False):
    if isinstance(a, StaticSparse):
        if absolute:
            return _term_magnitudes(a, dtype), tuple(zip(*_pattern(a), strict=True))
        a = replace(a, values=guard(a.values, require(k.all(k.isfinite(a.values)))))
    values, pairs = _assemble_values(a, dtype, like, absolute=absolute)
    if absolute:
        return (k.abs(values) if isinstance(a, Leaf) else values), pairs
    # Guard each operand before gathering its participating coordinates: a
    # nonfinite entry outside the product support still invalidates the input.
    return guard(values, require(k.all(k.isfinite(values)))), pairs


def _assemble_values(a, dtype, like, *, absolute=False):
    if isinstance(a, StaticSparse):
        return k.astype(stored_values(a, dtype=dtype), dtype=dtype), tuple(
            zip(*_pattern(a), strict=True)
        )
    if isinstance(a, Diagonal):
        return k.astype(a.in_orientation(a.values), dtype=dtype), tuple(
            (i, i) for i in range(a.shape[0])
        )
    if isinstance(a, Identity):
        return k.ones((a.shape[0],), dtype=dtype, like=like), tuple(
            (i, i) for i in range(a.shape[0])
        )
    if isinstance(a, Zero):
        return k.zeros((0,), dtype=dtype, like=like), ()
    if isinstance(a, Banded):
        values, pairs = [], []
        for offset, band in zip(a.offsets, a.bands, strict=True):
            if a.orientation in ("transpose", "adjoint"):
                offset = -offset
            if a.orientation in ("conjugate", "adjoint"):
                band = k.conj(band)
            values.append(k.astype(band, dtype=dtype))
            pairs.extend((i + max(-offset, 0), i + max(offset, 0)) for i in range(band.shape[0]))
        return _accumulate(k.concatenate(tuple(values)), tuple(pairs))
    if isinstance(a, (Selection, Permutation)):
        # Coordinates are dynamic data. A fixed envelope covers every possible pick,
        # so a compiled plan remains valid when the indices change (including repeats).
        n = a.n if isinstance(a, Selection) else a.shape[0]
        entries = k.one_hot(a.checked_indices(), n=n, dtype=dtype)
        if a.orientation in ("transpose", "adjoint"):
            entries = k.transpose(entries)
        pairs = tuple((i, j) for i in range(a.shape[0]) for j in range(a.shape[1]))
        return k.reshape(entries, shape=(len(pairs),)), pairs
    if isinstance(a, (Block, BlockDiagonal)):
        values, pairs = [], []
        row_start = column_start = 0
        rows = a.rows if isinstance(a, Block) else tuple((part,) for part in a.blocks)
        for row in rows:
            if isinstance(a, Block):
                column_start = 0
            for part in row:
                entries, support = _assemble_part(part, dtype, like, absolute=absolute)
                values.append(entries)
                pairs.extend((i + row_start, j + column_start) for i, j in support)
                column_start += part.shape[1]
            row_start += row[0].shape[0]
        return _accumulate(k.concatenate(tuple(values)), tuple(pairs))
    if isinstance(a, Sum):
        parts = [_assemble_part(part, dtype, like, absolute=absolute) for part in a.terms]
        values = k.concatenate(
            tuple(
                k.mul(values, abs(weight))
                if absolute
                else guard(
                    k.mul(values, weight),
                    require(k.isfinite(k.ones((), dtype=dtype, like=values) * weight)),
                )
                for (values, _), weight in zip(parts, a.weights, strict=True)
            )
        )
        return _accumulate(values, tuple(pair for _, pairs in parts for pair in pairs))

    first, *remaining = a.factors
    values, pairs = _assemble_part(first, dtype, like, absolute=absolute)
    for part in remaining:
        right, support = _assemble_part(part, dtype, like, absolute=absolute)
        pairs, left_slots, right_slots = _product_support(pairs, support)
        terms = k.mul(
            k.gather(values, _indices(left_slots, values)),
            k.gather(right, _indices(right_slots, right)),
        )
        values, pairs = _accumulate(terms, pairs)
    return values, pairs


def _hermitian_block_grid(a):
    if not isinstance(a, Block) or len(a.rows) != len(a.rows[0]):
        return False
    for i, row in enumerate(a.rows):
        diagonal = row[i]
        if not isinstance(diagonal, Zero) and hermitian not in properties_of(diagonal):
            return False
        for j, part in enumerate(row[:i]):
            opposite = a.rows[j][i]
            if not (
                same(part, opposite.H)
                or (
                    part.dtype.kind != "c" and opposite.dtype.kind != "c" and same(part, opposite.T)
                )
            ):
                return False
    return True


def _assembled(a):
    base, *others = _background(a)
    dtype = working_precision(a)
    values, pairs = _assemble_part(a, dtype, base.values)
    limits = [part.max_nnz for part in (base, *others) if part.max_nnz is not None]
    rows, cols = zip(*pairs, strict=True) if pairs else ((), ())
    properties = properties_of(a)
    if _hermitian_block_grid(a):
        properties = properties | {hermitian}
    if hermitian in properties:
        # Traverse the same supports with absolute weights and operands. This
        # retains the size of contributions even through nested cancellations.
        magnitudes, _ = _assemble_part(a, dtype, base.values, absolute=True)
        return _AssembledSparse(
            values,
            rows,
            cols,
            a.shape,
            properties=properties,
            ordering=base.ordering,
            max_nnz=min(limits, default=None),
            magnitudes=magnitudes,
        )
    return static_sparse(
        values,
        rows,
        cols,
        a.shape,
        *properties,
        ordering=base.ordering,
        max_nnz=min(limits, default=None),
    )


@assembled_around.register
def _sparse_around(leaf: StaticSparse, a: Operator) -> Operator | None:
    return _assembled(a) if _can_assemble(a) else None


@rewrite(where=_can_assemble, proof="Structax.Sparse.assemble_structures")
def assemble_sparse_sum(a: Sum | Block | BlockDiagonal) -> Iterator[Operator]:
    """Assemble weighted sums and block grids on their union of static supports."""
    yield _assembled(a)


@rewrite(where=_can_assemble, proof="Structax.Sparse.assemble_product")
def assemble_sparse_product(a: Product) -> Iterator[Operator]:
    """Accumulate each static product along its matching inner coordinates."""
    yield _assembled(a)


def _factor_pattern(a, analysis):
    inverse = _inverse_order(analysis.permutation)
    rows, cols = _pattern(a)
    return {(inverse[i], inverse[j]): p for p, (i, j) in enumerate(zip(rows, cols, strict=True))}


def _factor_values(a, dtype):
    values = k.astype(stored_values(a, dtype=dtype, check_finite=True), dtype=dtype)
    # Coalescing or taking a complex magnitude can overflow even for finite storage.
    resolved = k.all(k.isfinite(k.abs(values)))
    return k.where(resolved, values, 0), resolved


def _cancellation_scale(lower, upper, diagonal, terms, n):
    # As in calculus.symmetry, allow rounding of the terms before they cancel,
    # but retain at least half the digits on the pair's own scale.
    local = k.maximum(diagonal, k.maximum(k.component_abs(lower), k.component_abs(upper)))
    tolerance = structure_tolerance(max(1, n), terms.dtype)
    growth = max(1.0, sqrt(np.finfo(terms.dtype).eps) / tolerance)
    # Cap the allowance without multiplying an already large entry by growth.
    too_large = terms / growth > local
    cap = k.where(too_large, local, 0) * growth
    return k.maximum(local, k.where(too_large, cap, terms))


def _verify_hermitian(a, values, pattern, resolved):
    pairs = sorted({(max(i, j), min(i, j)) for i, j in pattern})
    sentinel = len(pattern)
    padded = k.concatenate((values, k.zeros((1,), dtype=values.dtype, like=values)))

    def gather(coords, entries=padded):
        slots = tuple(pattern.get(pair, sentinel) for pair in coords)
        return k.gather(entries, _indices(slots, entries))

    mirrors = tuple((j, i) for i, j in pairs)
    lower = gather(pairs)
    upper = gather(mirrors)
    # Missing diagonals contribute zero, leaving the pair's own scale intact.
    left = k.sqrt(k.abs(gather((i, i) for i, _ in pairs)))
    right = k.sqrt(k.abs(gather((j, j) for _, j in pairs)))
    scale = left * right
    if isinstance(a, _AssembledSparse) or a.coalesce is not None:
        terms = _term_magnitudes(a, values.dtype)
        terms = k.concatenate((terms, k.zeros((1,), dtype=terms.dtype, like=terms)))
        before = k.maximum(gather(pairs, terms), gather(mirrors, terms))
        scale = _cancellation_scale(lower, upper, scale, before, a.shape[0])
    _, holds = entries_match(lower, upper, scale, a.shape[0])
    status = verify_promise(hermitian, a, k.where(resolved, holds, True))
    return padded, status, resolved & holds


def _elimination_work(ptr):
    return sum((b - a - 1) * (b - a) // 2 for a, b in zip(ptr, ptr[1:]))


def _eliminate(values, analysis, upper, kind):
    ptr = analysis.column_ptr
    rows, pointers, options = _elimination_indices(analysis.rows, ptr, values)
    depth = max((b - a for a, b in zip(ptr, ptr[1:])), default=0).bit_length()
    return _sparse_eliminate(
        values,
        rows,
        pointers,
        upper,
        kind=kind,
        work=_elimination_work(ptr),
        depth=depth,
        **options,
    )


@dataclass(frozen=True, repr=False, eq=False)
class _SparsePermutation(Permutation):
    _serializable: ClassVar[bool] = False
    order: tuple[int, ...] = static()


def _sparse_permutation(order, like):
    permutation = permutation_from_bijection(_indices(order, like))
    return _SparsePermutation(permutation.indices, order, properties=permutation.properties)


def _ldlt_analysis(a):
    """Retain the requested ordering within the pivot and structural-zero groups.

    A KKT constraint has no diagonal entry until its primal neighbors are
    eliminated. Delaying those vertices avoids a guaranteed zero first pivot.
    Numerical zero pivots in the remaining general indefinite case still fail
    the ordinary LDL checks; this does not promise numerical pivoting.
    """
    n = a.size[0]
    diagonal = {i for i, j in zip(a.rows, a.cols, strict=True) if i == j}
    if len(diagonal) == n:
        return analyze_sparse(a)
    order = _ordering(n, a.rows, a.cols, a.ordering)
    order = tuple(i for i in order if i in diagonal) + tuple(i for i in order if i not in diagonal)
    inverse = _inverse_order(order)
    analysis = _analyze(
        n,
        tuple(inverse[i] for i in a.rows),
        tuple(inverse[j] for j in a.cols),
        SparseOrdering.NATURAL,
        a.max_nnz,
    )
    return replace(analysis, permutation=order)


def _factor_columns(a, *, cholesky):
    analysis = analyze_sparse(a) if cholesky else _ldlt_analysis(a)
    dtype = working_precision(a)
    values, resolved = _factor_values(a, dtype)
    pattern = _factor_pattern(a, analysis)
    padded, hermitian_status, can_check_pd = _verify_hermitian(a, values, pattern, resolved)
    padded = k.astype(padded, dtype=dtype)
    mapped = tuple(pattern.get(pair, len(pattern)) for pair in zip(analysis.rows, analysis.cols))
    initial = k.gather(padded, _indices(mapped, padded))
    empty = k.zeros((0,), dtype=dtype, like=values)
    entries, _, holds = _eliminate(initial, analysis, empty, "cholesky" if cholesky else "ldlt")
    if cholesky:
        status = verify_promise(positive_definite, a, k.where(can_check_pd, holds, True))
    else:
        status = require(holds)
    entries = guard(entries, require(resolved), status, hermitian_status)
    triangular = SparseTriangular(entries, analysis.rows, analysis.cols, a.size, unit=not cholesky)
    permutation = _sparse_permutation(analysis.permutation, values)
    pivots = k.real(k.gather(entries, _indices(analysis.column_ptr[:-1], values)))
    if not cholesky:
        # The guarded zeros substituted for unresolved storage say nothing about
        # definiteness. Keep their status without refuting positivity in logdet.
        pivots = k.where(resolved, pivots, 1)
    return permutation, triangular, pivots


@factorization(
    factored_forms.sqrt_factor,
    when=(hermitian, positive_definite),
    proof="Structax.Sparse.cholesky",
    reference=f"{_CHOL}. Orderings: {_AMD}; {_ND}",
)
def sparse_cholesky(a: StaticSparse) -> Operator:
    """Eliminate the permuted Hermitian matrix by sparse Cholesky."""
    permutation, lower, _ = _factor_columns(a, cholesky=True)
    basis = permutation.H @ lower
    return basis @ basis.H


_ldlt_form = factored_forms.FactoredForm(
    "sparse LDL", factored_forms.congruence.parts, part_names=factored_forms.congruence.part_names
)


@factorization(
    (_ldlt_form, factored_forms.congruence),
    when=hermitian,
    where=lambda a: positive_definite not in properties_of(a),
    proof="Structax.Sparse.ldlt",
    reference=f"{_SQD}. Orderings: {_AMD}; {_ND}",
)
def sparse_ldlt(a: StaticSparse) -> Operator:
    """Eliminate a Hermitian matrix by unpivoted sparse LDLᴴ."""
    permutation, lower, pivots = _factor_columns(a, cholesky=False)
    basis = permutation.H @ lower
    return basis @ diag(pivots) @ basis.H


@factorization(
    factored_forms.sqrt_factor,
    when=hermitian,
    where=lambda a: positive_definite not in properties_of(a),
    forms=lambda a: (factored_forms.FormRequest(a, _ldlt_form),),
    proof="Structax.Sparse.ldlt_root",
)
def sparse_ldlt_sqrt_factor(a: StaticSparse, forms: Any) -> Operator:
    """Use X diag(√D) as a root of X D Xᴴ when D is positive."""
    basis, middle = cast(tuple[Operator, Diagonal], factored_forms.congruent_product(forms[0]))
    pivots = middle.values
    positive = pivots > 0
    _, resolved = _factor_values(a, working_precision(a))
    resolved = resolved & k.all(k.isfinite(pivots))
    status = verify_promise(positive_definite, a, k.where(resolved, k.all(positive), True))
    root = basis @ diag(guard(k.sqrt(k.where(positive, pivots, 1)), require(resolved), status))
    return root @ root.H


def _matched_rows(size, rows, cols):
    """Match structural pivots, preserving natural diagonal pairs where possible."""
    supports = [[] for _ in range(size)]
    matching, owner = [-1] * size, [-1] * size
    for row, col in zip(rows, cols, strict=True):
        supports[col].append(row)
        if row == col:
            matching[col] = owner[row] = col
    for start in range(size):
        if matching[start] >= 0:
            continue
        queue, previous = deque([start]), {start: -1}
        while queue:
            col = queue.popleft()
            for row in supports[col]:
                other = owner[row]
                if other < 0:
                    while col >= 0:
                        old_row = matching[col]
                        matching[col] = row
                        owner[row] = col
                        row, col = old_row, previous[col]
                    queue.clear()
                    break
                if other not in previous:
                    previous[other] = col
                    queue.append(other)
        if matching[start] < 0:
            # The structurally singular matrix can still be reported by the numeric sweep.
            return tuple(range(size))
    return tuple(matching)


@lru_cache(maxsize=128)
def _lu_pattern(size, rows, cols, ordering, max_nnz):
    matched = _matched_rows(size, rows, cols)
    col_order = _ordering(size, rows, cols, ordering)
    row_order = tuple(matched[j] for j in col_order)
    row_position, col_position = _inverse_order(row_order), _inverse_order(col_order)
    permutation_rows = tuple(row_position[i] for i in rows)
    permutation_cols = tuple(col_position[j] for j in cols)
    analysis = _analyze(size, permutation_rows, permutation_cols, SparseOrdering.NATURAL, max_nnz)
    return row_order, col_order, analysis


@factorization(
    factored_forms.solvable,
    where=lambda a: a.shape[0] == a.shape[1] and hermitian not in properties_of(a),
    proof="Structax.Sparse.lu",
    reference=_CHOL,
)
def sparse_lu(a: StaticSparse) -> Operator:
    """Eliminate a general matrix using structural matching and fixed permutations."""
    rows, cols = _pattern(a)
    row_order, col_order, analysis = _lu_pattern(a.size[0], rows, cols, a.ordering, a.max_nnz)
    row_position, col_position = _inverse_order(row_order), _inverse_order(col_order)
    dtype = working_precision(a)
    values, resolved = _factor_values(a, dtype)
    padded = k.concatenate((values, k.zeros((1,), dtype=dtype, like=values)))
    positions = {
        (row_position[i], col_position[j]): p
        for p, (i, j) in enumerate(zip(rows, cols, strict=True))
    }
    lower_slots = tuple(
        positions.get(pair, len(positions)) for pair in zip(analysis.rows, analysis.cols)
    )
    upper_slots = tuple(
        positions.get(pair, len(positions)) for pair in zip(analysis.cols, analysis.rows)
    )
    lower = k.gather(padded, _indices(lower_slots, padded))
    upper = k.gather(padded, _indices(upper_slots, padded))
    lower, upper, valid = _eliminate(lower, analysis, upper, "lu")
    status = require(resolved & valid)
    rows, cols = analysis.rows, analysis.cols
    lower_factor = SparseTriangular(guard(lower, status), rows, cols, a.size, unit=True)
    upper_factor = SparseTriangular(guard(upper, status), cols, rows, a.size, lower=False)
    p = _sparse_permutation(row_order, values)
    q = _sparse_permutation(col_order, values)
    return p.H @ lower_factor @ upper_factor @ q


def _rows_of_triangle(rows, cols, n):
    entries = [[] for _ in range(n)]
    for p, (i, j) in enumerate(zip(rows, cols, strict=True)):
        entries[i].append((j, p))
    return entries


@lru_cache(maxsize=128)
def _substitution_pattern(rows, cols, n):
    off, predecessors, diagonal, ptr = [], [], [], [0]
    for i, row in enumerate(_rows_of_triangle(rows, cols, n)):
        diagonal.append(next((p for j, p in row if j == i), len(rows)))
        for j, p in row:
            if i != j:
                off.append(p)
                predecessors.append(j)
        ptr.append(len(off))
    return tuple(off), tuple(predecessors), tuple(diagonal), tuple(ptr)


@reduction(
    Apply,
    batchable=True,
    where=lambda a: isinstance(a.operand, SparseTriangular),
    proof="Structax.Sparse.triangular_solve",
    reference=_CHOL,
)
def solve_sparse_triangular(a: Inverse, vector: Array) -> Array:
    """Substitute once over the stored entries, in the factor's orientation."""
    triangle = cast(SparseTriangular, a.operand)
    n = triangle.shape[0]
    lower = triangle.lower != (triangle.orientation in ("transpose", "adjoint"))
    pattern_rows, pattern_cols = _pattern(triangle)
    off, cols, diagonal, ptr = _substitution_pattern(pattern_rows, pattern_cols, n)
    transpose_off, _, _, transpose_ptr = _substitution_pattern(pattern_cols, pattern_rows, n)
    positions = {p: slot for slot, p in enumerate(off)}
    reverse_slots = tuple(positions[p] for p in transpose_off)
    rows = tuple(pattern_rows[p] for p in off)
    values = stored_values(triangle)
    dtype = inexact(values, vector)
    entries, vector = k.astype(values, dtype=dtype), k.astype(vector, dtype=dtype)
    values = k.gather(entries, _indices(off, entries))
    if triangle.unit:
        pivots = k.ones((n,), dtype=dtype, like=entries)
    else:
        padded = k.concatenate((entries, k.zeros((1,), dtype=dtype, like=entries)))
        pivots = k.gather(padded, _indices(diagonal, padded))
    (rows, cols, ptr, reverse_slots, transpose_ptr), options = _substitution_indices(
        rows, cols, ptr, reverse_slots, transpose_ptr, entries, lower=lower
    )
    answer, holds = _sparse_substitute(
        values,
        vector,
        rows,
        cols,
        ptr,
        pivots,
        reverse_slots,
        transpose_ptr,
        lower=lower,
        unit=triangle.unit,
        **options,
    )
    return guard(answer, require(holds & k.all(k.isfinite(entries))))


@reduction(SLogDet, proof="Structax.Sparse.triangular_det")
def slogdet_sparse_triangular(a: SparseTriangular) -> tuple[Array, Array]:
    """The determinant of a sparse triangular factor is the product of its diagonal."""
    phase_dtype = working_precision(a)
    values = k.astype(ask(diagonal(a)), dtype=phase_dtype)
    absolute = k.abs(values)
    status = require(k.all(k.isfinite(a.values)))
    phase = k.prod(k.div(values, k.where(absolute > 0, absolute, 1)))
    return guard(phase, status), guard(k.sum(k.log(absolute)), status)


def _sparse_congruence(a):
    parts = factored_forms.congruent_product(a)
    if parts is None:
        return None
    basis, middle = parts
    if isinstance(basis, Product) and len(basis.factors) == 2:
        permutation, lower = basis.factors
        if not isinstance(permutation, _SparsePermutation):
            return None
        order = permutation.order
        if permutation.orientation in ("plain", "conjugate"):
            order = tuple(_inverse_order(order))
    elif isinstance(basis, SparseTriangular):
        lower = basis
        order = tuple(range(lower.shape[0]))
    else:
        return None
    if (
        isinstance(lower, SparseTriangular)
        and lower.lower
        and lower.orientation == "plain"
        and (
            isinstance(middle, Identity)
            or isinstance(middle, Diagonal)
            and middle.dtype.kind != "c"
        )
    ):
        return order, lower, middle
    return None


def _sparse_lu_parts(a):
    if not isinstance(a, Product) or len(a.factors) != 4:
        return None
    p, lower, upper, q = a.factors
    if (
        isinstance(p, _SparsePermutation)
        and isinstance(q, _SparsePermutation)
        and isinstance(lower, SparseTriangular)
        and isinstance(upper, SparseTriangular)
        and p.orientation == "adjoint"
        and q.orientation == "plain"
        and lower.lower
        and lower.unit
        and not upper.lower
        and not upper.unit
        and lower.orientation == upper.orientation == "plain"
        and lower.rows == upper.cols
        and lower.cols == upper.rows
    ):
        return q.order, p.order, lower, upper
    return None


def _inverse_storage(a):
    parts = _sparse_congruence(a)
    if parts is not None:
        order, lower, middle = parts
        return order, order, lower, middle
    return _sparse_lu_parts(a)


def _congruence_request(a):
    return (factored_forms.FormRequest(a, factored_forms.congruence),)


@reduction(Inertia, forms=_congruence_request, proof="Structax.Closure.inertia")
def inertia_from_congruence(a: Operator, forms: Any, atol: float) -> Array:
    """A congruence with an invertible basis preserves the signs of the spectrum."""
    if atol > 0:
        raise Unsupported("congruence preserves exact signs, not nonzero eigenvalue cutoffs")
    basis, middle = cast(tuple[Operator, Operator], factored_forms.congruence.parts(forms[0]))
    if (
        isinstance(middle, Identity)
        and _can_assemble(a)
        and positive_definite not in properties_of(a)
    ):
        # Taking square roots of LDLᴴ pivots would require positivity and
        # discard the very signs this query asks for. Use the signed D.
        raise Unsupported("sparse inertia needs the signed LDLᴴ pivots")
    # A directly provided congruence can have a singular basis. Asking for its
    # log-magnitude checks invertibility without forming the matrix.
    valid_basis = k.isfinite(ask(logabsdet(basis)))
    if isinstance(middle, Identity):
        # An implicit identity has no factor entries to carry the basis guards.
        # Derive its positive count from the checked basis instead.
        positive = k.astype(valid_basis, dtype="index") * int(middle.shape[0])
        zero = k.constant(value=0, dtype="index")
        return guard(_stack((positive, zero, zero), positive), require(valid_basis))
    values = ask(diagonal(middle))
    real = k.real(values)
    counts = [k.sum(k.astype(mask, dtype="index")) for mask in (real > 0, real < 0, k.eq(real, 0))]
    status = require(k.all(k.isfinite(values) & k.eq(k.imag(values), 0)))
    return guard(_stack(counts, values), status, require(valid_basis))


@dataclass(frozen=True, repr=False, eq=False)
class SparseQR(Leaf):
    """A full-rank sparse QR, retaining R and rotations rather than a dense Q.

    ``analysis.permutation`` lists the original columns in factor order, so
    A[:, permutation] = Q R. Orientations retain the same numeric factors.
    """

    _serializable: ClassVar[bool] = True

    upper: Array
    cosine: Array
    sine: Array
    analysis: SparseQRAnalysis = static()

    @property
    def shape(self):
        return self._size(self.analysis.size)

    @property
    def dtype(self):
        return canonical_dtype(self.upper)

    def norm_bound(self):
        return self.triangle().norm_bound()

    def triangle(self):
        n = self.analysis.size[1]
        return SparseTriangular(
            self.upper, self.analysis.rows, self.analysis.cols, (n, n), lower=False
        )

    def basis(self, vector, *, adjoint):
        dtype = inexact(self.upper, vector)
        return _sparse_qr_apply(
            k.astype(self.cosine, dtype=dtype),
            k.astype(self.sine, dtype=dtype),
            k.astype(vector, dtype=dtype),
            analysis=self.analysis,
            adjoint=adjoint,
        )

    def permute(self, vector, *, inverse=False):
        order = self.analysis.permutation
        if inverse:
            order = tuple(_inverse_order(order))
        return k.gather(vector, _indices(order, vector))

    def matvec(self, vector):
        conjugate = self.orientation in ("conjugate", "transpose")
        vector = k.conj(vector) if conjugate else vector
        if self.orientation in ("transpose", "adjoint"):
            value = self.triangle().H.matvec(self.basis(vector, adjoint=True))
            value = self.permute(value, inverse=True)
        else:
            value = self.basis(self.triangle().matvec(self.permute(vector)), adjoint=False)
        return k.conj(value) if conjugate else value


_sparse_qr_form = factored_forms.FactoredForm(
    "sparse QR", lambda a: (a,) if isinstance(a, SparseQR) else None, part_names=("factor",)
)


@factorization(
    _sparse_qr_form,
    proof="Structax.SparseQR.factorization",
    reference="Golub & Van Loan, Matrix Computations, 4th ed., §5.1 and §6.5",
)
def sparse_qr(a: StaticSparse) -> Operator:
    """Factor a tall pattern or the adjoint of a wide one by sparse unitary rotations."""
    wide = a.shape[0] < a.shape[1]
    design = cast(StaticSparse, a.H) if wide else a
    analysis = analyze_sparse_qr(design)
    dtype = working_precision(design)
    values = k.astype(stored_values(design, dtype=dtype, check_finite=True), dtype=dtype)
    # Ensure lazy NumPy and Torch registrations precede this private kernel.
    _indices((), values)
    upper, cosine, sine, valid = _sparse_qr_factor(values, analysis=analysis)
    status = require(valid)
    form = SparseQR(guard(upper, status), guard(cosine, status), guard(sine, status), analysis)
    return form.H if wide else form


def _qr_request(a):
    return (factored_forms.FormRequest(a, _sparse_qr_form),)


@reduction(
    LeastSquares,
    batchable=True,
    forms=_qr_request,
    proof="Structax.SparseQR.least_squares",
)
def lstsq_sparse_qr(
    a: StaticSparse | SparseQR, forms: Any, vector: Array, rtol: float | None, rank: int | None
) -> Array:
    """Solve with R and apply Q directly, retaining the same QR for adjoint queries."""
    if rtol is not None or (rank is not None and rank != min(a.shape)):
        raise Unsupported("sparse QR supports full rank without a singular-value cutoff")
    if (target := wider_storage_dtype(a, working_precision(a, vector))) is not None:
        return ask(lstsq(a.astype(target), vector, rank=rank), per_column=True)
    (form,) = forms
    conjugate = form.orientation in ("conjugate", "transpose")
    vector = k.conj(vector) if conjugate else vector
    if form.orientation in ("transpose", "adjoint"):
        coordinates = ask(solve(form.triangle().H, form.permute(vector)), per_column=True)
        value = form.basis(coordinates, adjoint=False)
    else:
        projected = form.basis(vector, adjoint=True)
        coordinates = ask(solve(form.triangle(), projected), per_column=True)
        value = form.permute(coordinates, inverse=True)
    value = k.conj(value) if conjugate else value
    return guard(value, require(k.all(k.isfinite(value))))


@reduction(
    Apply,
    batchable=True,
    where=lambda a: isinstance(a.operand, SparseQR),
    proof="Structax.SparseQR.least_squares",
)
def solve_sparse_qr(a: Inverse, vector: Array) -> Array:
    """A square QR solves through the same checked least-squares route."""
    return ask(lstsq(a.operand, vector), per_column=True)


def _sparse_pinv_query(query):
    a = query.operator
    if isinstance(a, Pseudoinverse) and isinstance(a.operand, (StaticSparse, SparseQR)):
        return lstsq(a.operand, query.vector, rtol=a.rtol, rank=a.rank)
    return None


@pullback(
    Apply,
    where=lambda q: _sparse_pinv_query(q) is not None,
    specializes=pseudoinverse_pullback,
    via=_sparse_pinv_query,
    proof="Structax.SparseQR.optimality_variation",
)
def sparse_pinv_pullback(query: Apply, value: Array, cotangent: Array, *, delegate) -> Pullback:
    """Use the optimality derivative of the checked full-rank least-squares solve."""
    back = delegate(value, cotangent)
    scalar = None if back.scalar is None else lambda op: back.scalar(op.operand)
    return Pullback(back.arguments, scalar)


@tangent(
    Apply,
    where=lambda q: _sparse_pinv_query(q) is not None,
    specializes=pseudoinverse_tangent,
    via=_sparse_pinv_query,
    proof="Structax.SparseQR.optimality_variation",
)
def sparse_pinv_tangent(query: Apply, value: Array, d: Any, *, delegate) -> Array:
    """Differentiate the least-squares equation with the sparse QR held fixed."""
    return delegate(value, lambda f: d(lambda q: f(_sparse_pinv_query(q))))
