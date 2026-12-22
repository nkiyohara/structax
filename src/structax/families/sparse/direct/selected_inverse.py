"""Selected inverse entries and contractions from sparse factors."""

from dataclasses import dataclass, field
from functools import lru_cache
from operator import index
from typing import Any, ClassVar

from .... import kernels as k
from ....errors import Unsupported
from ....fields import array_leaves, static
from ....ir import ask, guard, require
from ....kernels.declare import inexact
from ....operators import (
    Array,
    Diagonal,
    Identity,
    Inverse,
    Operator,
    Product,
    inv,
    inverse_operand,
    same,
)
from ....operators.capabilities import wider_storage_dtype
from ....queries import (
    DiagonalEntries,
    Entries,
    Query,
    apply,
    diagonal,
    entry_dtype,
    working_precision,
)
from ....result import Status
from ....rules import forms
from ....rules.core import (
    Pullback,
    derivative,
    factorization,
    reduction,
    tangent,
)
from ....rules.forwarding import as_original
from .analysis import (
    SparseTriangular,
    StaticSparse,
    _coordinates,
    _inverse_order,
    _pattern,
    stored_values,
)
from .factor import (
    _assemble_values,
    _can_assemble,
    _elimination_work,
    _has_sparse_parts,
    _inverse_storage,
    _rows_of_triangle,
    _sparse_permutation,
)
from .kernels import (
    _elimination_indices,
    _indices,
    _sparse_selected,
    _sparse_selected_adjoint,
    _sparse_selected_tangent,
)

_SELINV = "L. Lin et al., SelInv, ACM Trans. Math. Softw. 37 (2011)"


_LU_SELINV = "M. Jacquelin, L. Lin and C. Yang, PSelInv: the non-symmetric case (2018)"


_CONTRACTION = "A. Zammit-Mangion and J. Rougier, arXiv:1707.00892"


@lru_cache(maxsize=128)
def _selected_pattern(rows, cols, n):
    columns = _rows_of_triangle(cols, rows, n)
    slots = []
    ptr = [0]
    for j, column in enumerate(columns):
        if {i for i, _ in column if i < j} or not any(i == j for i, _ in column):
            raise Unsupported("selected inversion needs a complete lower triangular pattern")
        slots.extend(p for _, p in sorted(column))
        ptr.append(len(slots))
    rows = tuple(rows[p] for p in slots)
    mapping = {(rows[p], j): p for j in range(n) for p in range(ptr[j], ptr[j + 1])}
    # The reverse recurrence requires the clique on the trailing rows of every column.
    for start, stop in zip(ptr, ptr[1:]):
        for p in range(start + 1, stop):
            if any((rows[q], rows[p]) not in mapping for q in range(p, stop)):
                raise Unsupported(
                    "selected inversion needs the filled pattern of the supplied factor"
                )
    return rows, tuple(slots), tuple(ptr), mapping


def _selected_operands(lower, middle):
    """Factor values in filled column order, the middle factor and the recurrence kind."""
    rows, slots, ptr, _ = _selected_pattern(lower.rows, lower.cols, lower.shape[0])
    values = k.gather(lower.values, _indices(slots, lower.values))
    if isinstance(middle, Identity):
        upper = k.zeros((0,), dtype=lower.dtype, like=values)
        kind = "cholesky"
    elif isinstance(middle, Diagonal):
        upper = middle.in_orientation(middle.values)
        kind = "ldlt"
    else:
        upper = k.gather(middle.values, _indices(slots, middle.values))
        kind = "lu"
    dtype = inexact(values, upper)
    options = {
        "kind": kind,
        "unit": lower.unit,
        "work": _elimination_work(ptr),
        "depth": max((b - a for a, b in zip(ptr, ptr[1:])), default=0).bit_length(),
    }
    return k.astype(values, dtype=dtype), k.astype(upper, dtype=dtype), rows, ptr, options


def _selected_inverse(lower, middle):
    values, upper, rows, ptr, options = _selected_operands(lower, middle)
    rows, ptr, levels = _elimination_indices(rows, ptr, values)
    lo, hi = _sparse_selected(values, upper, rows, ptr, **options, **levels)
    valid = k.all(k.isfinite(lo)) & k.all(k.isfinite(hi))
    status = require(valid)
    return guard(lo, status), guard(hi, status)


@dataclass(frozen=True, repr=False, eq=False)
class _SelectedSparseTriangular(SparseTriangular):
    _serializable: ClassVar[bool] = False
    inverse_lower: Array = field(kw_only=True)
    inverse_upper: Array = field(kw_only=True)


def _selected_form_parts(a):
    parts = _inverse_storage(a)
    return (a,) if parts is not None and isinstance(parts[2], _SelectedSparseTriangular) else None


_selected_form = forms.FactoredForm(
    "sparse factors with selected inverse", _selected_form_parts, part_names=("factors",)
)


def _supports_selected_inverse(a):
    return _has_sparse_parts(a)[1] or _inverse_storage(a) is not None


def _inverse_requests(a):
    return (forms.FormRequest(a, forms.congruence),), (forms.FormRequest(a, forms.solvable),)


@factorization(
    _selected_form,
    where=_supports_selected_inverse,
    forms=_inverse_requests,
    proof="Structax.Sparse.selected_inverse_lu",
    reference=f"{_SELINV}; {_LU_SELINV}",
)
def sparse_factors_with_selected_inverse(a: Operator, forms: Any) -> Operator:
    """Attach selected inverse entries to a sparse direct factor for shared use."""
    parts = _inverse_storage(forms[0])
    if parts is None:
        raise Unsupported("selected inversion needs sparse direct factors")
    row_order, col_order, lower, middle = parts
    lo, hi = _selected_inverse(lower, middle)
    selected = _SelectedSparseTriangular(
        lower.values,
        lower.rows,
        lower.cols,
        lower.size,
        lower.lower,
        lower.unit,
        inverse_lower=lo,
        inverse_upper=hi,
    )
    left = _sparse_permutation(col_order, lo).H @ selected
    if isinstance(middle, SparseTriangular):
        return left @ middle @ _sparse_permutation(row_order, lo)
    return left @ middle @ left.H


def _selected_request(a):
    return (forms.FormRequest(a, _selected_form),)


def _selected_coefficient(a):
    # The public inverse distributes over products of square factors.
    if isinstance(a, Inverse):
        coefficient = a.operand
    elif isinstance(a, Product):
        coefficient = inverse_operand(a)
    else:
        return None
    return (
        coefficient if coefficient is not None and _supports_selected_inverse(coefficient) else None
    )


def _read_entries(parts, rows, cols):
    row_order, col_order, lower, middle = parts
    row_position, col_position = _inverse_order(row_order), _inverse_order(col_order)
    _, _, _, pattern = _selected_pattern(lower.rows, lower.cols, lower.shape[0])
    positions, upper = [], []
    for r, c in zip(rows, cols, strict=True):
        i, j = row_position[r], col_position[c]
        slot = pattern.get((max(i, j), min(i, j)))
        if slot is None:
            raise Unsupported(
                f"inverse entry ({r}, {c}) is outside the filled pattern. "
                "Use solve for the requested column"
            )
        positions.append(slot)
        upper.append(int(i < j))
    lo, hi = lower.inverse_lower, lower.inverse_upper
    slots = _indices(tuple(positions), lo)
    entries = k.gather(lo, slots)
    above = k.gather(hi, slots) if isinstance(middle, SparseTriangular) else k.conj(entries)
    return k.where(_indices(tuple(upper), lo) > 0, above, entries)


def _inverse_operand_requests(a):
    return _selected_request(_selected_coefficient(a))


@reduction(
    DiagonalEntries,
    where=lambda a: _selected_coefficient(a) is not None,
    forms=_inverse_operand_requests,
    proof="Structax.Sparse.selected_inverse_diagonal",
    reference=_SELINV,
)
def selected_inverse_diagonal(a: Inverse | Product, forms: Any, offset: int) -> Array:
    """Read a main or supported off-diagonal by sparse selected inversion."""
    parts = _inverse_storage(forms[0])
    if parts is None:
        raise Unsupported("selected inverse diagonal needs sparse direct factors")
    row, col, size = diagonal(a, offset).span()
    values = _read_entries(parts, range(row, row + size), range(col, col + size))
    return as_original(values, entry_dtype(a))


@dataclass(frozen=True, repr=False, kw_only=True)
class SelectedInverseEntries(Query):
    """Paired entries of the inverse, within the filled factor pattern."""

    _query_name = "selected_inverse_entries"

    rows: tuple[int, ...] = static()
    cols: tuple[int, ...] = static()

    def output_spec(self, properties):
        return (len(self.rows),), working_precision(self.operator)


def selected_inverse_entries(a: Operator, rows, cols) -> SelectedInverseEntries:
    """Ask for entries of A⁻¹, in the original coordinate order."""
    if a.shape[0] != a.shape[1]:
        raise ValueError("selected inverse entries require a square operator")
    rows, cols = _coordinates(rows, cols, a.shape)
    return SelectedInverseEntries(operator=a, rows=rows, cols=cols)


def _entry_request(a):
    # The explicit query inverts its argument; generic Entries already names
    # the inverse. Offer both subjects and let the query select the correct one.
    if (coefficient := _selected_coefficient(a)) is not None:
        return _selected_request(a), _selected_request(coefficient)
    return _selected_request(a)


def _selected_entries_query(query):
    if isinstance(query, SelectedInverseEntries):
        return True
    if query.static_coordinates is None or _selected_coefficient(query.operator) is None:
        return False
    rows, cols = query.static_coordinates
    n = query.operator.shape[0]
    return len(rows) == len(cols) == query.rows.shape[0] and all(
        0 <= i < n and 0 <= j < n for i, j in zip(rows, cols, strict=True)
    )


@reduction(
    (SelectedInverseEntries, Entries),
    where=_selected_entries_query,
    forms=_entry_request,
    proof="Structax.Sparse.selected_inverse_entries",
    reference=f"{_SELINV}; {_LU_SELINV}",
)
def read_selected_inverse_entries(
    query: SelectedInverseEntries | Entries, forms: Any, requests: Any
) -> Array:
    """Read entries on the filled pattern of a sparse direct factor."""
    subject = (
        query.operator
        if isinstance(query, SelectedInverseEntries)
        else _selected_coefficient(query.operator)
    )
    if not same(requests[0].operators, subject):
        raise Unsupported("selected inverse factors must belong to the coefficient")
    parts = _inverse_storage(forms[0])
    if parts is None:
        raise Unsupported("selected inverse entries need sparse direct factors")
    if isinstance(query, SelectedInverseEntries):
        rows, cols = query.rows, query.cols
        statuses = ()
        dtype = working_precision(query.operator)
    else:
        rows, cols = query.static_coordinates
        dtype = entry_dtype(query.operator)
        # Metadata describes a static request. A caller rebinding its runtime
        # coordinate arrays must not silently receive values at the old indices.
        statuses = (
            require(
                k.all(k.eq(query.rows, _indices(rows, query.rows)))
                & k.all(k.eq(query.cols, _indices(cols, query.cols))),
                Status.VIOLATED,
            ),
        )
    return guard(as_original(_read_entries(parts, rows, cols), dtype), *statuses)


def _sandwich_parts(a):
    if not isinstance(a, Product) or len(a.factors) < 3:
        return None
    left, *center, last = a.factors
    if not isinstance(left, StaticSparse) or not isinstance(last, StaticSparse):
        return None
    if len(center) == 1 and isinstance(center[0], Inverse):
        coefficient = center[0].operand
    else:
        coefficient = inv(Product(tuple(center)))
        if _inverse_storage(coefficient) is None:
            return None
    return left, coefficient, last.H


def _sandwich_requests(a):
    coefficient = _sandwich_parts(a)[1]
    if wider_storage_dtype(coefficient, working_precision(a)) is not None:
        # The widened operand is built inside the reduction, after tracing starts.
        return ()
    return _selected_request(coefficient)


def _contract_entries(a, forms, output_pairs):
    left, coefficient, right = _sandwich_parts(a)
    left_rows = _rows_of_triangle(*_pattern(left), left.shape[0])
    right_rows = _rows_of_triangle(*_pattern(right), right.shape[0])
    inverse_pairs = {}
    positions, left_slots, right_slots, result_slots = [], [], [], []
    for slot, (i, j) in enumerate(output_pairs):
        for r, p in left_rows[i]:
            for c, q in right_rows[j]:
                positions.append(inverse_pairs.setdefault((r, c), len(inverse_pairs)))
                left_slots.append(p)
                right_slots.append(q)
                result_slots.append(slot)
    dtype = working_precision(a)
    left_values, right_values = stored_values(left, dtype=dtype), stored_values(right, dtype=dtype)
    rows, cols = zip(*inverse_pairs, strict=True) if inverse_pairs else ((), ())
    if forms:
        parts = _inverse_storage(forms[0])
        if parts is None:
            raise Unsupported("the sandwich needs a sparse direct factor for selected inversion")
        selected = _read_entries(parts, rows, cols)
    else:
        wide = coefficient.astype(wider_storage_dtype(coefficient, dtype))
        selected = ask(selected_inverse_entries(wide, rows, cols))
    products = (
        k.gather(left_values, _indices(tuple(left_slots), left_values))
        * k.gather(selected, _indices(tuple(positions), selected))
        * k.conj(k.gather(right_values, _indices(tuple(right_slots), right_values)))
    )
    return k.scatter_add(products, _indices(tuple(result_slots), products), n=len(output_pairs))


@reduction(
    DiagonalEntries,
    where=lambda a: _sandwich_parts(a) is not None,
    forms=_sandwich_requests,
    proof="Structax.Sparse.inverse_contraction",
    reference=_CONTRACTION,
)
def diagonal_sparse_inverse_sandwich(a: Product, forms: Any, offset: int) -> Array:
    """Contract the selected inverse entries needed by each pair of sparse rows."""
    row, col, count = diagonal(a, offset).span()
    pairs = tuple((row + i, col + i) for i in range(count))
    value = _contract_entries(a, forms, pairs)
    return as_original(value, diagonal(a, offset).output_spec(frozenset())[1])


@dataclass(frozen=True, repr=False, kw_only=True)
class SparseInverseBlock(Query):
    """A block of B A⁻¹ Cᴴ for fixed-pattern sparse B and C."""

    rows: tuple[int, ...] = static()
    cols: tuple[int, ...] = static()

    def output_spec(self, properties):
        return (len(self.rows), len(self.cols)), working_precision(self.operator)


def sparse_inverse_block(
    a: Operator, left: StaticSparse, right: StaticSparse | None = None, *, rows, cols
) -> SparseInverseBlock:
    """Ask for a block of B A⁻¹ Cᴴ, with C = B by default."""
    right = left if right is None else right
    if not isinstance(left, StaticSparse) or not isinstance(right, StaticSparse):
        raise TypeError("sparse_inverse_block needs static sparse row operators")
    if left.shape[1] != a.shape[0] or a.shape[0] != a.shape[1] or right.shape[1] != a.shape[1]:
        raise ValueError("sparse inverse block factors have incompatible dimensions")
    rows, cols = tuple(map(index, rows)), tuple(map(index, cols))
    if any(i < 0 or i >= left.shape[0] for i in rows) or any(
        j < 0 or j >= right.shape[0] for j in cols
    ):
        raise ValueError("a sparse inverse block index is outside the sandwich")
    return SparseInverseBlock(operator=left @ Inverse(a) @ right.H, rows=rows, cols=cols)


@reduction(
    SparseInverseBlock,
    where=lambda a: _sandwich_parts(a) is not None,
    forms=_sandwich_requests,
    proof="Structax.Sparse.inverse_contraction",
    reference=_CONTRACTION,
)
def selected_sparse_inverse_block(a: Product, forms: Any, rows: tuple, cols: tuple) -> Array:
    """Contract each row and column pair in the requested block."""
    pairs = tuple((i, j) for i in rows for j in cols)
    entries = _contract_entries(a, forms, pairs)
    return as_original(k.reshape(entries, shape=(len(rows), len(cols))), working_precision(a))


@reduction(
    SparseInverseBlock,
    where=lambda a: _sandwich_parts(a) is not None,
    proof="Structax.Sparse.block_from_columns",
)
def solved_sparse_inverse_block(a: Product, rows: tuple, cols: tuple) -> Array:
    """Apply the sandwich to each requested column and gather the requested rows."""
    left, _, _ = _sandwich_parts(a)
    dtype = working_precision(a)

    def column(j):
        unit = k.one_hot(j, n=a.shape[1], dtype=dtype)
        return ask(apply(a, unit))

    return _block_columns(rows, cols, left.values, dtype, column)


def _block_columns(rows, cols, like, dtype, column):
    if not rows or not cols:
        return k.zeros((len(rows), len(cols)), dtype=dtype, like=like)
    row_indices = _indices(rows, like)
    unique = tuple(dict.fromkeys(cols))

    def read(col):
        return k.gather(column(col), row_indices)

    columns = k.map(read, _indices(unique, like), count=len(unique))
    positions = {col: p for p, col in enumerate(unique)}
    ordered = k.gather(columns, _indices(tuple(positions[col] for col in cols), columns))
    return as_original(k.moveaxis(ordered, source=0, destination=1), dtype)


def _block_variation(query, varied):
    left, a, right = _sandwich_parts(query.operator)
    dleft, da, dright = _sandwich_parts(varied)
    dtype = working_precision(query.operator)
    fixed = inv(a)

    def column(j):
        unit = k.one_hot(j, n=right.shape[0], dtype=dtype)
        x = ask(apply(fixed, ask(apply(right.H, unit))))
        dy = ask(apply(dright.H, unit)) - ask(apply(da, x))
        return ask(apply(dleft, x)) + ask(apply(left, ask(apply(fixed, dy))))

    return _block_columns(query.rows, query.cols, left.values, dtype, column)


@derivative(SparseInverseBlock, proof="Structax.Sparse.inverse_contraction_derivative")
def sparse_inverse_block_pullback(query: SparseInverseBlock, value: Array, cotangent: Array):
    """Pair the block cotangent with the variation of the sandwich."""

    def scalar(operator):
        return k.real(k.sum(k.conj(cotangent) * _block_variation(query, operator)))

    return Pullback({}, scalar)


@tangent(SparseInverseBlock, proof="Structax.Sparse.inverse_contraction_derivative")
def sparse_inverse_block_tangent(query: SparseInverseBlock, value: Array, d: Any) -> Array:
    """Vary the row operators and inverse equation while holding the factor."""
    return d(lambda varied: _block_variation(query, varied.operator))


def _selected_variation(query, varied):
    like = next(iter(array_leaves(varied)), None)
    if not query.rows:
        return k.zeros((0,), dtype=working_precision(varied), like=like)
    fixed_inverse = inv(query.operator)
    dtype = working_precision(varied)
    rows = _indices(query.rows, like)
    cols = _indices(query.cols, like)

    def entry(i, j):
        column = k.one_hot(j, n=varied.shape[1], dtype=dtype)
        x = ask(apply(fixed_inverse, column))
        y = ask(apply(varied, x))
        z = ask(apply(fixed_inverse, y))
        return k.neg(k.gather(z, i))

    return k.map(entry, (rows, cols), count=len(query.rows))


def _filled_targets(order, pattern, size, pairs):
    """Map original coordinates to the two triangles of the filled pattern.

    Entry (i, j) of the permuted matrix with i ≥ j occupies slot p of `pattern`;
    its mirror (j, i) occupies slot `size + p`.
    """
    position = _inverse_order(order)
    targets = []
    for r, c in pairs:
        i, j = position[r], position[c]
        slot = pattern.get((max(i, j), min(i, j)))
        if slot is None:
            raise Unsupported(f"entry ({r}, {c}) is outside the filled factor pattern")
        targets.append(slot if i >= j else size + slot)
    return tuple(targets)


@dataclass(frozen=True)
class _FilledVariation:
    """The fixed Hermitian factor, selected inverse and pattern of a held sparse form."""

    order: tuple[int, ...]
    values: Array
    upper: Array
    inverse: Array
    rows: tuple[int, ...]
    ptr: tuple[int, ...]
    pattern: dict
    options: dict

    @property
    def size(self):
        return len(self.rows)

    def targets(self, pairs):
        return _indices(_filled_targets(self.order, self.pattern, self.size, pairs), self.values)

    def directions(self, operator):
        """Both triangles of the permuted entries of `operator` on the filled pattern."""
        dtype = self.values.dtype
        entries, pairs = _assemble_values(operator, dtype, self.values)
        return k.scatter_add(k.astype(entries, dtype=dtype), self.targets(pairs), n=2 * self.size)

    def pairing(self, weights, operator):
        dtype = self.values.dtype
        entries, pairs = _assemble_values(operator, dtype, self.values)
        selected = k.gather(weights, self.targets(pairs))
        return k.real(k.sum(k.conj(selected) * k.astype(entries, dtype=dtype)))

    def run(self, kernel, combined):
        below, above = combined[: self.size], combined[self.size :]
        rows, ptr, levels = _elimination_indices(self.rows, self.ptr, self.values)
        lo, hi = kernel(
            self.values, self.upper, self.inverse, below, above, rows, ptr, **self.options, **levels
        )
        return k.concatenate((lo, hi))


def _filled_variation(query, original, *, recover=False):
    """The linear-time differential data of a held Hermitian sparse form, or None.

    The direction is read from the stored entries of the original operator, so that
    operator must assemble on a static pattern. Supplied factors such as L Lᴴ and
    pivoted LU, which has no Hermitian recurrence, keep the column route.
    """
    if not query.rows or not _can_assemble(original.operator):
        return None
    parts = _inverse_storage(query.operator)
    if parts is None:
        return None
    row_order, col_order, lower, middle = parts
    if (
        row_order != col_order
        or (not recover and not isinstance(lower, _SelectedSparseTriangular))
        or not isinstance(middle, (Identity, Diagonal))
    ):
        return None
    values, upper, rows, ptr, options = _selected_operands(lower, middle)
    _, _, _, pattern = _selected_pattern(lower.rows, lower.cols, lower.shape[0])
    selected = (
        lower.inverse_lower
        if isinstance(lower, _SelectedSparseTriangular)
        else _selected_inverse(lower, middle)[0]
    )
    inverse = k.astype(selected, dtype=values.dtype)
    return _FilledVariation(row_order, values, upper, inverse, rows, ptr, pattern, options)


@derivative(SelectedInverseEntries, proof="Structax.Sparse.selected_inverse_derivative")
def selected_inverse_pullback(
    query: SelectedInverseEntries, value: Array, cotangent: Array, *, original
):
    """Pair the cotangent with the selected entries of −A⁻¹ dA A⁻¹.

    For a Hermitian factor the transposed elimination and selected-inverse sweeps on
    the filled graph cost O(Σ (1 + dᵢ)²). Otherwise each pair uses two solves.
    """
    filled = _filled_variation(query, original)
    if filled is not None:
        pairs = tuple(zip(query.rows, query.cols, strict=True))
        seeds = k.scatter_add(
            k.astype(cotangent, dtype=filled.values.dtype),
            filled.targets(pairs),
            n=2 * filled.size,
        )
        weights = filled.run(_sparse_selected_adjoint, seeds)
        return Pullback({}, lambda operator: filled.pairing(weights, operator))

    def scalar(operator):
        variation = _selected_variation(query, operator)
        return k.real(k.sum(k.mul(k.conj(cotangent), variation)))

    return Pullback({}, scalar)


@tangent(SelectedInverseEntries, proof="Structax.Sparse.selected_inverse_derivative")
def selected_inverse_tangent(
    query: SelectedInverseEntries, value: Array, d: Any, *, original
) -> Array:
    """Read the selected entries of −A⁻¹ dA A⁻¹, with both factors held.

    For a Hermitian factor this linearizes elimination and the selected-inverse
    recurrence on the filled graph. Otherwise each pair uses two solves.
    """
    filled = _filled_variation(query, original)
    if filled is None:
        return d(lambda varied: _selected_variation(query, varied.operator))
    direction = d(lambda varied: filled.directions(varied.operator))
    change = filled.run(_sparse_selected_tangent, direction)
    pairs = tuple(zip(query.rows, query.cols, strict=True))
    return as_original(k.gather(change, filled.targets(pairs)), working_precision(query.operator))


def selected_jacobi_change(fixed, original, direction):
    """Vary the selected inverse on the filled pattern of the saved root."""
    rows, cols = original.rows, original.cols
    if original.orientation in ("transpose", "adjoint"):
        rows, cols = cols, rows
    query = selected_inverse_entries(fixed, cols, rows)
    source = selected_inverse_entries(original, cols, rows)
    filled = _filled_variation(query, source, recover=True)
    if filled is None:
        raise Unsupported("second derivatives require saved Hermitian sparse factors")
    delta = filled.run(_sparse_selected_tangent, filled.directions(direction))
    return k.gather(delta, filled.targets(zip(cols, rows, strict=True)))
