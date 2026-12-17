"""Selection distribution, principal submatrices and thin selected factors."""

from dataclasses import replace
from math import prod
from typing import Any

from ... import kernels as k
from ...calculus.lowrank import PROOF, lowrank, thin_parts, thin_requests
from ...calculus.protocols import coordinates
from ...calculus.structured import combine_terms
from ...ir import ask, guard
from ...operators import (
    Banded,
    Dense,
    Diagonal,
    Identity,
    Kronecker,
    Operator,
    Product,
    Selection,
    Sum,
    Toeplitz,
    dense,
    diag,
    multi_dot,
    same,
)
from ...operators.capabilities import principal_slice, supports
from ...properties import (
    hermitian,
    positive_definite,
    positive_semidefinite,
    symmetric,
)
from ...queries import (
    Apply,
    Entries,
    Query,
    apply,
    entries,
)
from ...rules import forms as factored_forms
from ...rules.core import factorization, reduction, rewrite
from ...rules.forwarding import forward_query

MATRIX_COMPUTATIONS = (
    "Golub & Van Loan, Matrix Computations, 4th ed., Johns Hopkins University Press 2013, "
    "https://doi.org/10.56021/9781421407944"
)


def _principal(a):
    if len(a.factors) != 3:
        return False
    left, _, right = a.factors
    return (
        isinstance(left, Selection)
        and left.orientation in ("plain", "conjugate")
        and same(left.H, right)
    )


@rewrite(proof=PROOF + "select_distributes")
def select_distributes(a: Product):
    """Selection distributes over weighted sums on either side."""
    if not any(isinstance(p, Selection) for p in (a.factors[0], a.factors[-1])):
        return
    for i, part in enumerate(a.factors):
        if isinstance(part, Sum):
            yield Sum(
                part.weights,
                tuple(
                    multi_dot((*a.factors[:i], term, *a.factors[i + 1 :])) for term in part.terms
                ),
            )
            return


@factorization(
    factored_forms.diagonal,
    where=lambda a: _principal(a) and a.factors[0].distinct and isinstance(a.factors[1], Diagonal),
    proof=PROOF + "select_diagonal",
)
def select_diagonal(a: Product) -> Operator:
    """Distinct principal selection of a diagonal is the selected diagonal."""
    left, middle, _ = a.factors
    return diag(
        k.gather(middle.in_orientation(middle.checked_values()), left.checked_indices()),
        *a.properties,
    )


def _contiguous(a):
    return (
        _principal(a)
        and a.factors[0].contiguous is not None
        and (
            isinstance(a.factors[1], (Banded, Toeplitz)) or supports(a.factors[1], principal_slice)
        )
    )


def _strided(a):
    return (
        _principal(a)
        and a.factors[0].progression is not None
        and a.factors[0].contiguous is None
        and isinstance(a.factors[1], (Banded, Toeplitz))
    )


def _slice(a):
    return _contiguous(a) or _strided(a)


def _selected(a):
    """The middle with the promises every principal submatrix inherits, the selected
    positions, and the check of the stored indices against them."""
    left, middle, _ = a.factors
    inherited = frozenset({hermitian, symmetric, positive_definite, positive_semidefinite})
    middle = replace(middle, properties=middle.properties & inherited)
    return middle, left.progression, left.index_status()


def _picked_lags(middle, steps, valid):
    """The stored diagonals of a Toeplitz or banded matrix on evenly spaced positions.
    Lag k of the result is lag k · step of the source, so it exists only where stored."""
    start, step, size = steps.start, steps.step, len(steps)
    if isinstance(middle, Toeplitz):
        sides = (
            None if side is None else guard(side[: step * size : step], valid)
            for side in (middle.column, middle.row)
        )
        column, row = sides
        return replace(middle, column=column, row=row, n=size)
    bands = {
        offset // step: band
        for offset, band in zip(middle.offsets, middle.bands, strict=True)
        if offset % step == 0 and abs(offset) // step < size
    }
    if not bands:
        return diag(guard(k.zeros((size,), dtype=middle.dtype), valid), *middle.properties)
    return replace(
        middle,
        offsets=tuple(bands),
        bands=tuple(
            guard(band[start : start + step * (size - abs(lag)) : step], valid)
            for lag, band in bands.items()
        ),
    )


@factorization(factored_forms.leaf, where=_contiguous, proof=PROOF + "slice_entries")
def select_contiguous(a: Product) -> Operator:
    """A contiguous principal submatrix retains its bands or displacement generators."""
    middle, steps, valid = _selected(a)
    if isinstance(middle, (Banded, Toeplitz)):
        return _picked_lags(middle, steps, valid)
    return principal_slice(middle, steps.start, steps.stop, valid)


@factorization(
    factored_forms.leaf,
    where=_strided,
    proof="Structax.ToeplitzSelection.strided_toeplitz",
)
def select_strided(a: Product) -> Operator:
    """Every s-th row and column of a Toeplitz matrix form the Toeplitz matrix of every
    s-th lag. A banded matrix keeps the bands whose offset is a multiple of s
    (Structax.ToeplitzSelection.strided_bands)."""
    return _picked_lags(*_selected(a))


@reduction(
    Query,
    forms=lambda a: (factored_forms.FormRequest(a, factored_forms.leaf),),
    where=lambda q: isinstance(q.operator, Product) and _slice(q.operator),
    proof=PROOF + "slice_entries",
)
def query_selected_leaf(query: Query, forms: Any):
    """Queries on an evenly spaced principal submatrix use its structured leaf."""
    return ask(replace(query, operator=forms[0]))


def _selected_sum(a):
    """Whether the leaf forms of these terms, one of them selected, add to one leaf."""
    if not isinstance(a, Sum):
        return False
    parts = tuple(p for p in a.terms if not isinstance(p, Identity))
    selected = tuple(isinstance(p, Product) and _slice(p) for p in parts)
    kinds = tuple(p.factors[1] if s else p for p, s in zip(parts, selected, strict=True))
    return any(selected) and (
        all(isinstance(p, Toeplitz) for p in kinds)
        or all(isinstance(p, (Banded, Diagonal)) for p in kinds)
    )


@factorization(
    factored_forms.leaf,
    where=_selected_sum,
    forms=lambda a: tuple(factored_forms.FormRequest(p, factored_forms.leaf) for p in a.terms),
    proof="Structax.Structured.combine_terms",
)
def combine_selected_leaves(a: Sum, forms: Any) -> Operator:
    """Selected submatrices, leaves of their kind and identity shifts add to one leaf."""
    return combine_terms.body(Sum(a.weights, tuple(forms), properties=a.properties))


@factorization(
    (factored_forms.sqrt_factor, factored_forms.congruence, factored_forms.solvable),
    where=lambda a: _slice(a) if isinstance(a, Product) else _selected_sum(a),
    forms=lambda a, *, shape: (
        factored_forms.FormRequest(factored_forms.FormRequest(a, factored_forms.leaf), shape),
    ),
    proof="Structax.Structured.through_combined_leaf",
)
def through_selected_leaf(a: Product | Sum, forms: Any) -> Operator:
    """A selected principal submatrix, also in a sum, has every form its leaf has."""
    return forms[0]


@factorization(
    lowrank,
    where=lambda a: thin_parts(a) is not None and any(isinstance(p, Selection) for p in a.factors),
    forms=thin_requests,
    proof=PROOF + "select_lowrank",
)
def select_lowrank(a: Product, forms: Any) -> Operator:
    """R U C Vᴴ Sᴴ = (R U) C (S V)ᴴ; only thin selected factors are stored."""
    return forms[0] @ forms[1].H


def _row_selection(a):
    return isinstance(a, Selection) and a.orientation in ("plain", "conjugate")


def _column_selection(a):
    return isinstance(a, Selection) and a.orientation in ("transpose", "adjoint")


def _stored_slices(a):
    return any(
        _row_selection(left)
        and isinstance(right, Dense)
        or isinstance(left, Dense)
        and _column_selection(right)
        for left, right in zip(a.factors, a.factors[1:])
    )


def _slice_stored(a):
    parts = list(a.factors)
    i = 0
    while i + 1 < len(parts):
        left, right = parts[i : i + 2]
        if _row_selection(left) and isinstance(right, Dense):
            values = k.gather(right.in_orientation(right.matrix), left.checked_indices())
        elif isinstance(left, Dense) and _column_selection(right):
            values = k.transpose(
                k.gather(k.transpose(left.in_orientation(left.matrix)), right.checked_indices())
            )
        else:
            i += 1
            continue
        parts[i : i + 2] = [dense(values)]
        i = max(0, i - 1)
    result = multi_dot(parts)
    return replace(result, properties=result.properties | a.properties)


@reduction(
    Query,
    where=lambda q: isinstance(q.operator, Product) and _stored_slices(q.operator),
    proof="Structax.AxisPerm.select_dense",
)
def query_selected_stored(query: Query):
    """Gather stored rows and columns before applying dense or thin low-rank factors."""
    return forward_query(query, _slice_stored(query.operator))


def selected_core(a):
    parts = list(a.factors)
    left = parts.pop(0) if _row_selection(parts[0]) else None
    right = parts.pop() if parts and _column_selection(parts[-1]) else None
    return (left, parts[0], right) if len(parts) == 1 and (left or right) else None


def _selected_dense(a):
    parts = selected_core(a)
    return parts is not None and isinstance(parts[1], (Dense, Kronecker))


def _kronecker_rows(grid, selection):
    indices = selection.checked_indices()
    coords = k.grid_coordinates(indices, tuple(p.shape[0] for p in grid.factors))
    widths = tuple(p.shape[1] for p in grid.factors)
    count = indices.shape[0]
    value = None
    for axis, (part, picks) in enumerate(zip(grid.factors, coords, strict=True)):
        if isinstance(part, Dense):
            rows = k.gather(part.in_orientation(part.matrix), picks)
        else:
            columns = k.arange(picks, n=part.shape[1])
            shape = (count, part.shape[1])
            rr = k.reshape(k.broadcast_to(picks[:, None], shape=shape), shape=(prod(shape),))
            cc = k.reshape(k.broadcast_to(columns[None, :], shape=shape), shape=(prod(shape),))
            rows = k.reshape(ask(entries(part, rr, cc)), shape=shape)
        rows = k.reshape(
            rows, shape=(count, *(width if i == axis else 1 for i, width in enumerate(widths)))
        )
        value = rows if value is None else value * rows
    return guard(k.reshape(value, shape=(count, grid.shape[1])), *indices.guards)


@factorization(factored_forms.dense, where=_selected_dense, proof="Structax.AxisPerm.select_dense")
def selected_dense_form(a: Product) -> Operator:
    """Store only selected rows/columns; a Kronecker slice reads factor entries."""
    left, middle, right = selected_core(a)
    if isinstance(middle, Dense):
        return _slice_stored(a)
    if right is None:
        return dense(_kronecker_rows(middle, left), *a.properties)
    if left is None:
        return dense(k.transpose(_kronecker_rows(middle.T, right)), *a.properties)
    rows = left.checked_indices() if left is not None else k.arange(n=middle.shape[0])
    cols = right.checked_indices() if right is not None else k.arange(n=middle.shape[1])
    shape = (rows.shape[0], cols.shape[0])
    rr = k.reshape(k.broadcast_to(rows[:, None], shape=shape), shape=(prod(shape),))
    cc = k.reshape(k.broadcast_to(cols[None, :], shape=shape), shape=(prod(shape),))
    values = k.reshape(ask(entries(middle, rr, cc)), shape=shape)
    return dense(guard(values, *rows.guards, *cols.guards), *a.properties)


@reduction(
    Query,
    forms=lambda a: (factored_forms.FormRequest(a, factored_forms.dense),),
    where=lambda q: isinstance(q.operator, Product) and _selected_dense(q.operator),
    proof="Structax.AxisPerm.select_dense",
)
def query_selected_dense(query: Query, forms: Any):
    """Use a selected dense form without applying the unsliced source."""
    return forward_query(query, forms[0])


def _selected_kronecker(a):
    parts = selected_core(a)
    return parts is not None and isinstance(parts[1], Kronecker)


@reduction(
    Apply,
    batchable=True,
    where=_selected_kronecker,
    proof="Structax.AxisPerm.select_kronecker",
)
def apply_sliced_kronecker(a: Product, vector: Any):
    """Contract only selected Kronecker entries, with one row of workspace."""
    left, grid, right = selected_core(a)
    rows = left.checked_indices() if left is not None else k.arange(n=grid.shape[0])
    cols = right.checked_indices() if right is not None else k.arange(n=grid.shape[1])
    dtype = apply(a, vector).output_spec(frozenset())[1]
    if not int(rows.shape[0]) or not int(cols.shape[0]):
        value = k.zeros((rows.shape[0], *vector.shape[1:]), dtype=dtype, like=vector)
    else:
        rr = k.grid_coordinates(rows, tuple(p.shape[0] for p in grid.factors))
        cc = k.grid_coordinates(cols, tuple(p.shape[1] for p in grid.factors))

        def row_action(*coords):
            values = grid.selected_row(coords, cc, dtype, lambda p, x: ask(apply(p, x)))
            return k.matmul(values, vector)

        value = k.map(row_action, rr, count=rows.shape[0])
    return guard(value, *rows.guards, *cols.guards)


@reduction(
    Entries,
    where=lambda a: _row_selection(a.factors[0]) or _column_selection(a.factors[-1]),
    proof="Structax.AxisPerm.select_entries",
)
def entries_selected(a: Product, rows: Any, cols: Any):
    """Map requested entries through checked selections before reading the source."""
    rows, cols, statuses = coordinates(a, rows, cols)
    if not all(map(int, a.shape)) or not int(rows.shape[0]):
        checks = tuple(p.index_status() for p in a.factors if isinstance(p, Selection))
        return guard(k.zeros(rows.shape, dtype=a.dtype or "real", like=rows), *statuses, *checks)
    parts = list(a.factors)
    if _row_selection(parts[0]):
        rows = k.gather(parts.pop(0).checked_indices(), rows)
    if parts and _column_selection(parts[-1]):
        cols = k.gather(parts.pop().checked_indices(), cols)
    if not parts:
        return guard(k.astype(k.eq(rows, cols), dtype=a.dtype or "real"), *statuses)
    return guard(ask(entries(multi_dot(parts), rows, cols)), *statuses)


rules = (
    select_distributes,
    select_diagonal,
    select_contiguous,
    select_strided,
    query_selected_leaf,
    combine_selected_leaves,
    through_selected_leaf,
    select_lowrank,
    query_selected_stored,
    selected_dense_form,
    query_selected_dense,
    apply_sliced_kronecker,
    entries_selected,
)
