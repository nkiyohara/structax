"""Diagonals and traces through operator structure."""

from dataclasses import replace
from functools import reduce
from operator import add, matmul, mul
from typing import Any, cast

import numpy as np

from .. import kernels
from ..algebra import TensorNetwork
from ..calculus.blocks import diagonal_block_parts
from ..calculus.cancellation import resolved_modes
from ..calculus.closure_parts import Array, checked_reciprocal
from ..calculus.closure_parts import selected_principal as _selected_principal
from ..calculus.network_facts import diagonal_network
from ..checks import pivot_tolerance, resolved, scaled_length
from ..errors import Unsupported
from ..fields import dataclass_fields, map_leaves
from ..ir import Value, ask, guard, require
from ..ir.trace import can_form_dense, current
from ..operators import (
    BandedLU,
    BlockDiagonal,
    Dense,
    Diagonal,
    Factored,
    Identity,
    Inverse,
    Kronecker,
    Operator,
    Permutation,
    PositiveScalar,
    Product,
    Selection,
    Sparse,
    Sum,
    Triangular,
    Zero,
    dense,
    diag,
    inv,
    inverse_operand,
    kron,
    multi_dot,
    multiply,
    operators_in,
    same,
    selected_kronecker_positions,
)
from ..operators.helpers import weight_value
from ..properties import hermitian, positive_definite
from ..queries import (
    DiagonalEntries,
    Query,
    Trace,
    apply,
    dense_entries,
    diagonal,
    trace,
    working_precision,
)
from ..rules import forms as factored_forms
from ..rules.core import factorization, reduction
from ..rules.forwarding import as_original
from .closure_updates import cholesky_checks


@factorization(
    factored_forms.diagonal,
    where=lambda a: factored_forms.diagonal_expression(a.operand),
    proof="Structax.Closure.diagonal_inverse_diagonal",
)
def inverse_diagonal_form(a: Inverse) -> Operator:
    """A reciprocal diagonal form lets diagonal algebra compose through Schur complements."""
    return diag(_reciprocal_diagonal(a.operand))


def _reciprocal_diagonal(a):
    values = checked_reciprocal(a, ask(diagonal(a)))
    statuses = resolved_modes(a)
    return guard(values, *statuses) if statuses else values


@reduction(
    DiagonalEntries,
    where=lambda a: factored_forms.diagonal_expression(a.operand),
    proof="Structax.Closure.diagonal_inverse_diagonal",
)
def diagonal_inverse_diagonal(a: Inverse, offset: int) -> Array:
    """Reciprocate the checked diagonal, including composite diagonal expressions."""
    values = _reciprocal_diagonal(a.operand)
    if offset:
        shape, dtype = diagonal(a, offset).output_spec(frozenset())
        return guard(kernels.zeros(shape, dtype=dtype), *values.guards)
    return values


@reduction(
    Query,
    where=lambda q: (
        isinstance(q.operator, Product)
        and not q.offset
        and any(
            factored_forms.diagonal_expression(p)
            for p in (q.operator.factors[0], q.operator.factors[-1])
        )
    ),
    proof="Structax.Closure.diagonal_outer",
)
def diagonal_outer(query: DiagonalEntries) -> Array:
    """Diagonal outer factors scale the corresponding entries of the inner diagonal.

    For real diagonal factors, Structax.CheckedProduct.bounds_of_product
    combines observed reciprocal and multiplication errors on the selected
    forward program when checked execution is requested.
    `Structax.IR.MBridge.product_bounds` derives the same statement with the
    exact value taken from the term lowered into `Structax.IR`.
    `Structax.IR.MBridge.compose_product` joins it with the observed transfer,
    and `Structax.IR.MBridge.transfer_alone` shows that the transfer alone
    says nothing about the query value.
    `Structax.TightDiagonalBounds.of_product` compares the returned vector with
    the query on each row. This error never exceeds the propagated one.
    """
    parts = list(cast(Product, query.operator).factors)
    count = query.span()[2]
    scales = []
    while len(parts) > 1 and factored_forms.diagonal_expression(parts[0]):
        scales.append(ask(diagonal(parts.pop(0)))[:count])
    while len(parts) > 1 and factored_forms.diagonal_expression(parts[-1]):
        scales.append(ask(diagonal(parts.pop()))[:count])
    dtype = query.output_spec(frozenset())[1]
    values = (*scales, ask(diagonal(reduce(matmul, parts))))
    return reduce(mul, (as_original(value, dtype) for value in values))


def _thin_product_halves(a: Product) -> tuple[Operator, Operator]:
    cut = min(range(1, len(a.factors)), key=lambda i: int(a.factors[i].shape[0]))
    return reduce(matmul, a.factors[:cut]), reduce(matmul, a.factors[cut:])


def _stored_thin_factor(part: Operator) -> bool:
    """True when `part` is already a `Dense` array or applies to one without growing it."""
    if isinstance(part, Dense):
        return True
    return (
        isinstance(part, Product)
        and isinstance(part.factors[-1], Dense)
        and int(part.shape[0]) * int(part.shape[1])
        <= int(part.factors[-1].shape[0]) * int(part.factors[-1].shape[1])
    )


def _woodbury_projection(a):
    """Recognize G (I + Gᴴ D G)⁻¹ Gᴴ with the same G on both sides.

    The capacitance solve belongs to the Woodbury update. Retain its
    existing checked action and the narrow cut through the feature space.
    """
    if not isinstance(a, Product) or len(a.factors) != 3:
        return False
    left, middle, right = a.factors
    if not isinstance(middle, Inverse) or not isinstance(middle.operand, Sum):
        return False
    core = middle.operand
    if len(core.terms) != 2 or not factored_forms.positive_literal_weights(core):
        return False
    identity, update = core.terms
    if (
        not isinstance(identity, Identity)
        or _has_inverse(left)
        or not factored_forms.adjoint_pair(left, right)
    ):
        return False
    parts = factored_forms.congruent_product(update)
    if parts is None or not same(parts[0], right):
        return False
    metric = parts[1]
    return isinstance(metric, Identity) or (
        isinstance(metric, Inverse)
        and isinstance(metric.operand, Diagonal)
        and positive_definite in metric.operand.properties
    )


def _thin_product_forms(a: Product) -> tuple[factored_forms.FormRequest, ...]:
    left, right = _thin_product_halves(a)
    requests = []
    for part in (left.T, right):
        if not _stored_thin_factor(part):
            requests.append(factored_forms.FormRequest(part, factored_forms.dense))
    return tuple(requests)


def _dense_form_matrix(form: Operator) -> Array:
    parts = factored_forms.dense.parts(form)
    assert parts is not None
    (stored,) = parts
    assert isinstance(stored, Dense)
    return stored.in_orientation(stored.matrix)


@reduction(
    Query,
    where=lambda q: (
        isinstance(q.operator, Product)
        and not q.offset
        and q.operator.shape[0] == q.operator.shape[1]
        and (not _has_inverse(q.operator) or _woodbury_projection(q.operator))
        and any(int(p.shape[0]) < int(q.operator.shape[0]) for p in q.operator.factors[1:])
    ),
    forms=_thin_product_forms,
    proof="Structax.Closure.diagonal_thin_product",
)
def diagonal_thin_product(query: DiagonalEntries, forms: Any) -> Array:
    """Contract at the narrowest cut using thin r-row factors within Limits.max_dense_entries."""
    left, right = _thin_product_halves(cast(Product, query.operator))
    formed = iter(forms)

    def rows(part: Operator) -> Array:
        if isinstance(part, Dense):
            return part.in_orientation(part.matrix)
        if isinstance(part, Product) and _stored_thin_factor(part):
            leaf = part.factors[-1]
            assert isinstance(leaf, Dense)
            return ask(apply(reduce(matmul, part.factors[:-1]), leaf.in_orientation(leaf.matrix)))
        return _dense_form_matrix(next(formed))

    return kernels.sum(rows(left.T) * rows(right), axis=0)


@reduction(
    Query,
    where=lambda q: (
        isinstance(q.operator, Product)
        and not q.offset
        and isinstance(q.operator.factors[0], Permutation)
        and factored_forms.adjoint_pair(q.operator.factors[0], q.operator.factors[-1])
    ),
    proof="Structax.Closure.diagonal_permutation_conjugate",
)
def diagonal_permutation_conjugate(query: DiagonalEntries) -> Array:
    """A permutation conjugation permutes the diagonal in the same orientation."""
    first, *middle, _ = cast(Product, query.operator).factors
    entries = (
        ask(diagonal(reduce(matmul, middle)))
        if middle
        else kernels.ones((first.shape[0],), dtype=query.output_spec(frozenset())[1])
    )
    return ask(apply(first, entries))


@reduction(
    Trace,
    # Factoring a completed projection loses the two solve directions.
    where=lambda a: not contains_projection(a),
    forms=lambda a: (factored_forms.FormRequest(a, factored_forms.eigen),),
    proof="Structax.Closure.trace_from_eigen",
)
def trace_from_eigen(a: Operator, forms: Any) -> Array:
    """Similarity preserves trace, including eigen forms of inverse operators."""
    parts = factored_forms.eigen.parts(forms[0])
    assert parts is not None
    _, middle = parts
    return as_original(kernels.sum(ask(diagonal(middle))), trace(a).output_spec(frozenset())[1])


@reduction(DiagonalEntries, proof="Structax.Closure.diagonal_stored")
def diagonal_stored(a: Dense | Diagonal | Identity | Triangular | Zero, offset: int) -> Array:
    """The diagonal of a stored matrix is read off."""
    if offset or isinstance(a, Zero):
        query = diagonal(a, offset)
        (length,), dtype = query.output_spec(frozenset())
        k = -offset if a.orientation in ("transpose", "adjoint") else offset
        if (
            not int(length)
            or isinstance(a, (Diagonal, Identity, Zero))
            or isinstance(a, Triangular)
            and (k > 0) == a.lower
        ):
            return kernels.zeros((length,), dtype=dtype)
        row, col = max(-k, 0), max(k, 0)
        values = kernels.diagonal(a.matrix[row : row + length, col : col + length])
        return kernels.conj(values) if a.orientation in ("adjoint", "conjugate") else values
    if isinstance(a, Identity) or isinstance(a, Triangular) and a.unit:
        return kernels.ones((a.shape[0],), dtype=a.dtype or "real")
    values = a.values if isinstance(a, Diagonal) else kernels.diagonal(a.matrix)
    return kernels.conj(values) if a.orientation in ("adjoint", "conjugate") else values


@reduction(DiagonalEntries, proof="Structax.Closure.selection_entry")
def diagonal_selection(a: Selection | Permutation, offset: int) -> Array:
    """An entry is 1 when the stored index at its row equals its column."""
    (size,), dtype = diagonal(a, offset).output_spec(frozenset())
    if offset and not int(size):
        return kernels.zeros((size,), dtype=dtype)
    indices = a.checked_indices()
    if offset:
        k = -offset if a.orientation in ("transpose", "adjoint") else offset
        row, col = max(-k, 0), max(k, 0)
        # A narrow index array cannot pick columns above its maximum.
        count = max(0, min(int(size), np.iinfo(indices.dtype).max - col + 1))
        if not count:
            return kernels.zeros((size,), dtype=dtype, like=indices)
        word = np.dtype(f"int{indices.dtype.itemsize * 8}")
        # Index equality can compare the signed words even for unsigned storage.
        picked = kernels.astype(indices[row : row + count], dtype=word)
        columns = kernels.astype(kernels.arange(indices, n=count), dtype=word)
        if col:
            columns = columns + _index_word(col, word)
        values = kernels.astype(kernels.eq(picked, columns), dtype=dtype)
        return kernels.pad(values, after=size - count) if count != size else values
    rows = kernels.arange(indices, n=size)
    if indices.dtype.kind == "u":
        rows = kernels.astype(rows, dtype=indices.dtype)
    return kernels.astype(kernels.eq(indices[:size], rows), dtype=dtype)


@reduction(
    DiagonalEntries, where=_selected_principal, proof="Structax.Closure.selected_principal_entry"
)
def diagonal_selected_principal(a: Product, offset: int) -> Array:
    """Read the paired entries of A at the picks of R A Rᴴ, including repeats."""
    left, *middle, _ = a.factors
    query = diagonal(a, offset)
    (count,), dtype = query.output_spec(frozenset())
    if offset and not int(count):
        return kernels.zeros((count,), dtype=dtype)
    indices = cast(Selection, left).checked_indices()
    if offset:
        if _has_inverse(a) and (chain := _chain_entries(query, stream=True)) is not None:
            return chain
        row, col, _ = query.span()
        rows, cols = indices[row : row + count], indices[col : col + count]
        if not middle:
            return kernels.astype(kernels.eq(rows, cols), dtype=dtype)
        operator = reduce(matmul, middle)

        def entry(i, j):
            return kernels.gather(_product_column(operator, j, dtype), i)

        return as_original(kernels.map(entry, (rows, cols), count=count, column_loop=True), dtype)
    if not middle:
        return kernels.ones(indices.shape, dtype=dtype, like=indices)
    return kernels.gather(ask(diagonal(reduce(matmul, middle))), indices)


def _selected_kron_diagonal(a):
    return len(a.factors) == 3 and next(selected_kronecker_positions(a.factors), None) == 0


@reduction(
    DiagonalEntries, where=_selected_kron_diagonal, proof="Structax.Closure.selected_kron_entry"
)
def diagonal_selected_kronecker(a: Product, offset: int) -> Array:
    """Multiply the axis entries at each paired pick. For a principal selection of
    square axes, gather those entries from the axis diagonals."""
    left, grid, right = cast(tuple[Selection, Kronecker, Selection], a.factors)
    query = diagonal(a, offset)
    (count,), dtype = query.output_spec(frozenset())
    if offset and not int(count):
        return kernels.zeros((count,), dtype=dtype)
    rows = left.checked_indices()
    widths = tuple(part.shape[0] for part in grid.factors)
    if not int(count):
        empty = kernels.zeros((count,), dtype=dtype, like=rows)
        return empty + kernels.zeros((), dtype=dtype, like=right.checked_indices())
    if (
        offset
        or not _selected_principal(a)
        or any(part.shape[0] != part.shape[1] for part in grid.factors)
    ):
        columns = right.checked_indices()
        row, col, _ = query.span()
        rows = rows[row : row + count] if row else rows[:count]
        columns = columns[col : col + count] if col else columns[:count]
        row_coords = kernels.grid_coordinates(rows, widths)
        col_coords = kernels.grid_coordinates(columns, (p.shape[1] for p in grid.factors))
        return _grid_entries(grid, row_coords, col_coords, count, dtype)

    coords = kernels.grid_coordinates(rows, widths)
    entries = (
        kernels.gather(ask(diagonal(part)), i)
        for part, i in zip(grid.factors, coords, strict=True)
        if not isinstance(part, Identity)
    )
    first = next(entries, None)
    if first is None:
        return kernels.ones(rows.shape, dtype=dtype, like=rows)
    return as_original(reduce(mul, entries, first), dtype)


@reduction(DiagonalEntries, proof="Structax.Closure.diagonal_weighted_sum")
def diagonal_sum(a: Sum, offset: int) -> Array:
    """A diagonal of a weighted sum is the weighted sum of those diagonals."""
    dtype = diagonal(a, offset).output_spec(frozenset())[1]
    if not offset and len(a.terms) == 2 and contains_projection(a):
        left, right = a.terms
        if same(left.T, right) or same(left.H, right):
            # Both orientations read the same guarded entries.
            entries = as_original(ask(diagonal(left)), dtype)
            other = entries if same(left.T, right) else kernels.conj(entries)
            x, y = a.weights
            return weight_value(x, dtype) * entries + weight_value(y, dtype) * other
    return reduce(
        add,
        (
            weight_value(w, dtype) * as_original(ask(diagonal(term, offset)), dtype)
            for w, term in zip(a.weights, a.terms, strict=True)
        ),
    )


@reduction(
    DiagonalEntries,
    where=lambda a: isinstance(a.operand, Sum) and len(a.operand.terms) == 1,
    proof="Structax.Closure.solve_weighted",
)
def diagonal_inverse_weighted(a: Inverse, offset: int) -> Array:
    """diag((w A)⁻¹) = diag(A⁻¹) / w, retaining the operand's structured diagonal."""
    operand = cast(Sum, a.operand)
    (weight,), (part,) = operand.weights, operand.terms
    values = ask(diagonal(inv(part), offset))
    if isinstance(weight, PositiveScalar):
        # The scalar's kernel protocol already checks finiteness and positivity.
        return values / weight
    if not hasattr(weight, "dtype"):
        weight = kernels.constant(value=weight, dtype=working_precision(a))
    return guard(
        values / weight,
        require(kernels.isfinite(weight) & kernels.ne(weight, 0)),
    )


@reduction(
    DiagonalEntries, where=lambda a: bool(a._entrywise_operands), proof="Matrix.hadamard_apply"
)
def diagonal_hadamard(a: TensorNetwork, offset: int) -> Array:
    """An entrywise product is the product of the two diagonals at the same offset."""
    left, right = a._entrywise_operands
    return cast(Value, ask(diagonal(left, offset))) * cast(Value, ask(diagonal(right, offset)))


def _main_diagonal_of_square_parts(query):
    a = query.operator
    if query.offset or not isinstance(a, (Kronecker, BlockDiagonal)):
        return False
    parts = a.factors if isinstance(a, Kronecker) else a.blocks
    return all(m == n for m, n in (part.shape for part in parts))


@reduction(Query, where=_main_diagonal_of_square_parts, proof="Structax.Closure.diag_kron")
def diagonal_kron(query: DiagonalEntries) -> Array:
    """For square parts, diag(A ⊗ B) = diag A ⊗ diag B, and diag(A ⊕ B) concatenates."""
    a = cast(Kronecker | BlockDiagonal, query.operator)
    parts = a.factors if isinstance(a, Kronecker) else a.blocks
    values = tuple(ask(diagonal(part)) for part in parts)
    return reduce(kernels.kron, values) if isinstance(a, Kronecker) else kernels.concatenate(values)


@reduction(
    Query,
    where=lambda q: isinstance(q.operator, Kronecker) and not _main_diagonal_of_square_parts(q),
    proof="Matrix.kronecker_apply",
)
def diagonal_kron_entries(query: DiagonalEntries) -> Array:
    """Decode the rows and columns of an offset diagonal on their own Kronecker grids."""
    row, col, count = query.span()
    _, dtype = query.output_spec(frozenset())
    if not int(count):
        return kernels.zeros((count,), dtype=dtype)
    grid = _map_exposed_inverses(query.operator, _checked_inverse)
    rows = kernels.grid_range((part.shape[0] for part in grid.factors), start=row, count=count)
    cols = kernels.grid_range((part.shape[1] for part in grid.factors), start=col, count=count)
    return _grid_entries(grid, rows, cols, count, dtype)


def _grid_entries(grid, rows, cols, count, dtype):
    axes = len(grid.factors)

    def entry(*coords):
        return grid.selected_row(coords[:axes], coords[axes:], dtype, _projected_apply)

    return as_original(kernels.map(entry, (*rows, *cols), count=count), dtype)


@reduction(
    Query,
    where=lambda q: isinstance(q.operator, BlockDiagonal) and not _main_diagonal_of_square_parts(q),
    proof="Matrix.blockDiagonal'_apply",
)
def diagonal_blocks(query: DiagonalEntries) -> Array:
    """Read each intersected diagonal block and fill gaps with zeros."""
    return diagonal_block_parts(query, _blocks_with_origins(query.operator))


def _blocks_with_origins(a):
    row = col = 0
    for block in a.blocks:
        yield row, col, block
        m, n = block.shape
        row, col = row + m, col + n


def _diagonal_factor(a):
    return (
        isinstance(a, (Diagonal, Identity))
        or isinstance(a, Inverse)
        and isinstance(a.operand, Diagonal)
    )


def _sandwich_axes(a):
    """Multiply aligned Kronecker bases before squaring their small factors."""
    if not isinstance(a, Product) or not all(isinstance(p, Kronecker) for p in a.factors):
        return a
    parts = cast(tuple[Kronecker, ...], a.factors)
    count = len(parts[0].factors)
    if any(len(p.factors) != count for p in parts):
        return a
    if any(
        x.shape[1] != y.shape[0]
        for left, right in zip(parts, parts[1:])
        for x, y in zip(left.factors, right.factors, strict=True)
    ):
        return a
    return kron(*(multi_dot(tuple(p.factors[i] for p in parts)) for i in range(count)))


def _sandwich_stored(a):
    if isinstance(a, Dense):
        return a.in_orientation(a.matrix)
    if isinstance(a, Product):
        for i, part in enumerate(a.factors):
            if not isinstance(part, Dense) or int(a.shape[0] * a.shape[1]) > int(
                part.shape[0] * part.shape[1]
            ):
                continue
            if int(a.shape[0] * part.shape[1]) > int(part.shape[0] * part.shape[1]):
                continue
            value = part.in_orientation(part.matrix)
            if i:
                value = ask(apply(multi_dot(a.factors[:i]), value))
            if i + 1 < len(a.factors):
                value = kernels.transpose(
                    ask(apply(multi_dot(a.factors[i + 1 :]).T, kernels.transpose(value)))
                )
            return value
    return None


def _sandwich_hadamard(left, right, weights=None):
    """X ∘ Yᵀ for diag(X D Y), from `left` = X and `right` = Yᵀ, and whether it holds d.

    Pass the weights d only for a Gram sandwich X = Yᴴ. Stored factors then take them
    into Y before the entrywise product: an entry |Yₖᵢ| dₖ is the geometric mean of dₖ
    and the term |Yₖᵢ|² dₖ, so it is representable whenever both are, while Hᴴ W H with
    H = 2⁻⁵⁵⁰ and W = 2⁶¹⁰ has the diagonal 2⁻⁴⁹⁰ and H ∘ H is 2⁻¹¹⁰⁰. Other factors
    may have reciprocal scales instead, as in m J diag(1/m, 0) J / m, whose weighted
    J / m is 2⁻¹¹⁰⁰ for m = 2⁵⁵⁰. There X ∘ Yᵀ comes first.
    """
    left, right = _sandwich_axes(left), _sandwich_axes(right)
    if (
        isinstance(left, Kronecker)
        and isinstance(right, Kronecker)
        and len(left.factors) == len(right.factors)
        and all(x.shape == y.shape for x, y in zip(left.factors, right.factors, strict=True))
    ):
        factors = zip(left.factors, right.factors, strict=True)
        return kron(*(_sandwich_hadamard(x, y)[0] for x, y in factors)), False
    x, y = _sandwich_stored(left), _sandwich_stored(right)
    if x is None or y is None:
        return multiply(left, right), False
    if weights is None:
        return dense(x * y), False
    return dense(x * (y * weights)), True


def _main_square_product(query):
    return (
        isinstance(query.operator, Product)
        and not query.offset
        and query.operator.shape[0] == query.operator.shape[1]
    )


def _held_product(a):
    return any(
        isinstance(p, Factored)
        or isinstance(p, Inverse)
        and isinstance(p.operand, Factored)
        or isinstance(p, Product)
        and not p.properties
        for p in a.factors
    )


@reduction(DiagonalEntries, where=_held_product, proof="Structax.AxisPerm.retained_sandwich")
def diagonal_retained_product(a: Product, offset: int) -> Array:
    """Expose retained factors and normalize nested products, keeping every status."""
    statuses = []

    def expose(part):
        if isinstance(part, Factored):
            statuses.append(part.status)
            form = map_leaves(part.factorization, lambda _, value: guard(value, part.status))
            return expose(form)
        if isinstance(part, Inverse) and isinstance(part.operand, Factored):
            return inv(expose(part.operand))
        if isinstance(part, Product) and not part.properties:
            return multi_dot(tuple(expose(p) for p in part.factors))
        return part

    expanded = multi_dot(tuple(expose(p) for p in a.factors))
    expanded = replace(expanded, properties=expanded.properties | a.properties)
    return guard(cast(Value, ask(diagonal(expanded, offset))), *statuses)


@reduction(Query, where=_main_square_product, proof="Structax.Closure.diag_sandwich")
def diagonal_sandwich(query: DiagonalEntries) -> Array:
    """diag(X D Y) = (X ∘ Yᵀ) d for a diagonal D, the inverse of one, or the identity.

    This one rule gives the diagonal of any factored form and of its inverse. The
    entrywise product passes through Kronecker products and direct sums, so only the
    small factors are ever squared.
    """
    return _checked_product(query)


@reduction(
    Query,
    where=lambda q: isinstance(q.operator, Product) and not _main_square_product(q),
    proof="Matrix.mul_apply",
)
def diagonal_product_entries(query: DiagonalEntries) -> Array:
    """Contract each selected row and column of a product across one shared dimension."""
    return _checked_product(query)


def _checked_product(query):
    row, col, count = query.span()
    _, dtype = query.output_spec(frozenset())
    if not int(count):
        return kernels.zeros((count,), dtype=dtype)
    a = query.operator
    if _has_inverse(a):
        scale = _inverse_scale(a)
        if scale is not None:
            return kernels.diagonal(_checked_inverse(a, scale).matrix, offset=query.offset)
        return _projected_product(query)
    factors = a.factors
    middle_index = next(
        (i for i, part in enumerate(factors[1:-1], 1) if _diagonal_factor(part)), None
    )
    if middle_index is None:
        cut = min(range(1, len(factors)), key=lambda i: int(factors[i].shape[0]))
        left, right = reduce(matmul, factors[:cut]), reduce(matmul, factors[cut:])
        weights = None
    else:
        middle = factors[middle_index]
        left = reduce(matmul, factors[:middle_index])
        right = reduce(matmul, factors[middle_index + 1 :])
        weights = ask(apply(middle, kernels.ones((middle.shape[0],), dtype=dtype)))
    if _main_square_product(query):
        gram = middle_index is not None and factored_forms.adjoint_pair(left, right)
        product, held = _sandwich_hadamard(left, right.T, weights if gram else None)
        if held or weights is None:
            weights = kernels.ones((left.shape[1],), dtype=dtype)
        return ask(apply(product, weights))

    x = cast(Value, ask(dense_entries(left)))[row : row + count]
    y = kernels.transpose(cast(Value, ask(dense_entries(right)))[:, col : col + count])
    return as_original(kernels.sum(x * y if weights is None else x * weights * y, axis=1), dtype)


def _product_column(a, index, dtype):
    if isinstance(a, Dense):
        columns = a.matrix if a.orientation in ("transpose", "adjoint") else a.matrix.T
        values = kernels.gather(columns, index)
        return kernels.conj(values) if a.orientation in ("adjoint", "conjugate") else values
    return _column_by_action(a, index, dtype, 0)


def _column_by_action(a, index, dtype, start):
    unit = kernels.one_hot(index, n=a.shape[1] - start if start else a.shape[1], dtype=dtype)
    rhs = kernels.pad(unit, before=start) if start else unit
    if _woodbury_projection(a) or _retained_tensor_pair(a):
        return ask(apply(a, rhs))
    return _projected_apply(a, rhs)


def _retained_update(a):
    """A retained tensor root plus a low-rank Gram term in a pullback."""
    if (
        not isinstance(a, Sum)
        or len(a.terms) != 2
        or not factored_forms.positive_literal_weights(a)
    ):
        return False
    root, update = map(factored_forms.gram_factor, a.terms)
    return (
        isinstance(root, Kronecker)
        and all(isinstance(part, Triangular) for part in root.factors)
        and isinstance(update, Dense)
        and int(update.shape[1]) < int(update.shape[0])
    )


def _retained_tensor_pair(a):
    # The log determinant pullback pairs the checked, retained tensor
    # factors with a variation of the original Kronecker product.
    if not isinstance(a, Product) or len(a.factors) != 2:
        return False
    fixed, variation = a.factors
    return (
        isinstance(fixed, Inverse)
        and isinstance(variation, Kronecker)
        and _retained_update(fixed.operand)
    )


def _inverse_scale(a):
    """Keep a distributed inverse such as U⁻¹ L⁻¹ P together, but separate
    independent diagonal multipliers, including checked reciprocals."""
    if not int(a.shape[0]) or factored_forms.diagonal_expression(a):
        return None
    if isinstance(a, (Sum, Kronecker, BlockDiagonal)):
        return None
    if isinstance(a, Product) and any(factored_forms.diagonal_expression(p) for p in a.factors):
        return None
    coefficient = a.operand if isinstance(a, Inverse) else inverse_operand(a)
    if coefficient is None:
        return None
    if isinstance(coefficient, BandedLU):
        # U belongs to A / 2**exponent. Exclude the dimensionless multipliers,
        # just as in the pivoted selected-inversion check.
        span = coefficient.lower + coefficient.upper + 1
        scale = kernels.max(kernels.abs(coefficient.factors[:span]))
        return scale, coefficient.exponent, span + coefficient.lower
    scale = coefficient.norm_bound()
    return None if scale is None else (scale, 0, coefficient.shape[0])


def _inverse_resolved(powers, lengths, scale, exponent, width):
    # Normalize to the largest column exponent before summing squares. The
    # product is below one iff its final binary exponent is nonpositive.
    peak = kernels.max(powers)
    norm = kernels.sqrt(kernels.sum_squares(kernels.ldexp(lengths, powers - peak)))
    fraction, shift = kernels.frexp(scale)
    gain = norm * fraction
    shift = peak + shift + exponent
    growth = gain * pivot_tolerance(width, lengths.dtype)
    _, power = kernels.frexp(growth)
    return kernels.all(lengths > 0) & kernels.isfinite(growth) & (growth > 0) & (power + shift <= 0)


def _inverse_growth(powers, lengths, scale, exponent, width):
    return require(_inverse_resolved(powers, lengths, scale, exponent, width))


def _inverse_diagonal_by_columns(a, offset, dtype, scale):
    """Compare the Frobenius norm of the computed inverse with factorization roundoff.

    Even for a shifted diagonal, an error can be amplified by an unrequested column.
    Stream all columns, retaining just one entry and a scaled length from each.
    Combine exponents before restoring the scale so neither norm has to fit on its own.
    """
    order = a.shape[0]

    def entry(i):
        column = ask(apply(a, kernels.one_hot(i, n=order, dtype=dtype)))
        # Discard out-of-diagonal entries after the map.
        row = i
        if offset:
            row = kernels.where((i >= offset) & (i < int(order) + offset), i - offset, 0)
        power, length = scaled_length(column)
        return kernels.gather(column, row), power, length

    values, powers, lengths = kernels.map(
        entry, kernels.arange(n=order), count=order, column_loop=True
    )
    return guard(
        values[max(offset, 0) : order + min(offset, 0)], _inverse_growth(powers, lengths, *scale)
    )


def contains_projection(a: Operator) -> bool:
    """Find projected solves under wrappers, stopping at each coefficient.

    Products inside A describe the coefficient of A⁻¹. They do not
    project its output and must remain eligible for a factored solve.
    """

    def visit(node, projected):
        if isinstance(node, Inverse):
            return projected and not factored_forms.diagonal_expression(node)
        if isinstance(node, Factored):
            return visit(node.operator, projected)
        projected = projected or isinstance(node, Product)
        return any(
            visit(child, projected)
            for field in dataclass_fields(type(node))
            if not field.metadata.get("static")
            for child in operators_in(getattr(node, field.name), nested=False)
        )

    return visit(a, False)


def _has_inverse(a):
    """An inverse whose action needs a growth check, including nested products."""
    if isinstance(a, Inverse):
        return not factored_forms.diagonal_expression(a)
    if isinstance(a, (Product, Kronecker)):
        return any(map(_has_inverse, a.factors))
    if isinstance(a, BlockDiagonal):
        return any(map(_has_inverse, a.blocks))
    if isinstance(a, Sum):
        return any(map(_has_inverse, a.terms))
    return False


def _projected_apply(a, rhs, *, thin=False):
    """Check each solve on the actual input column before contracting its output.

    For z = A⁻¹ y the normwise factorization uncertainty is of order
    w ε ‖A‖ ‖z‖ in y. Compare with ‖y‖ separately for each projection,
    never with a signed trace or a possibly cancelling dot product. Keep
    binary exponents separate so the ratio need not be representable.
    """
    if not _has_inverse(a):
        return ask(apply(a, rhs))
    scale = _inverse_scale(a)
    if scale is None:
        if isinstance(a, Inverse):
            return ask(apply(a, rhs))
        return a.action(rhs, lambda part, x: _projected_apply(part, x, thin=thin))
    result = cast(Value, ask(apply(a, rhs)))
    power, length = scaled_length(result)
    source_power, source = scaled_length(rhs)
    ok = _projection_growth(power, length, scale, source_power, source, thin=thin)
    return guard(result, require(ok))


def _projection_growth(power, length, scale, source_power, source, *, thin):
    bound, exponent, width = scale
    fraction, shift = kernels.frexp(bound)
    tolerance = pivot_tolerance(width, length.dtype)
    if thin:
        # A rank-r cut keeps only r solved directions. Bound the missing
        # dual gain conservatively without expanding to n solves.
        tolerance = max(tolerance, pivot_tolerance(1, length.dtype, c=1) ** 0.5)
    growth = length * fraction * tolerance
    ratio = growth / kernels.where(source > 0, source, 1)
    _, extra = kernels.frexp(ratio)
    ok = (
        (source > 0)
        & kernels.isfinite(source)
        & kernels.isfinite(ratio)
        & (ratio > 0)
        & (extra + power + shift + exponent <= source_power)
    )
    zero = kernels.eq(source, 0) & kernels.eq(length, 0)
    return ok | zero


def _norm_product(x, y):
    power, length = x
    shift, other = y
    return power + shift, length * other


def _resolved_projection(value, scale, sensitivity, source):
    """Bound |δ(uᴴ A⁻¹ v)| by w ε ‖A‖ ‖A⁻ᴴ u‖ ‖A⁻¹ v‖.

    Compare each entry before reducing a trace. The natural absolute scale
    ‖u‖ ‖v‖ / ‖A‖ permits orthogonal projections of well-conditioned solves
    to vanish. Neither the inverse gain nor a sum of absolute dot-product
    terms belongs in this floor. Carry binary exponents outside the products.
    """
    bound, exponent, width = scale
    fraction, shift = kernels.frexp(bound)
    shift = shift + exponent
    sensitivity_power, norm = sensitivity
    source_power, magnitude = source
    growth = norm * fraction * pivot_tolerance(width, norm.dtype)
    power = sensitivity_power + shift

    def below(error, error_power, target, target_power):
        _, extra = kernels.frexp(error / kernels.where(target > 0, target, 1))
        return (target > 0) & (extra + error_power <= target_power)

    output, output_power = kernels.frexp(kernels.abs(value))
    relative = below(growth, power, output, output_power)
    absolute = below(growth * fraction, power + shift, magnitude, source_power)
    # A zero primal or dual direction annihilates the perturbation.
    zero = kernels.eq(norm, 0)
    return zero | (kernels.isfinite(growth) & (growth > 0) & (relative | absolute))


def _pair_check(value, scale, column, solved, multiplier):
    dual = scaled_length(column)
    source = scaled_length(multiplier)
    sensitivity = _norm_product(dual, scaled_length(solved))
    ok = _resolved_projection(value, scale, sensitivity, source)
    return ok, *dual, kernels.eq(source[1], 0)


def _pair_status(scale, checks):
    ok, powers, lengths, inactive = checks
    # A completely zero multiplier still exposes the inverse's domain.
    return require(ok & (~kernels.all(inactive) | _inverse_resolved(powers, lengths, *scale)))


def _hermitian_projection(a):
    """Keep the ordinary product contraction if no scale is available."""
    if not isinstance(a, Product) or len(a.factors) != 3:
        return None
    left, middle, right = a.factors
    if not (
        isinstance(middle, Inverse)
        and isinstance(right, Dense)
        and factored_forms.adjoint_pair(left, right)
    ):
        return None
    coefficient = middle.operand
    if _retained_update(coefficient):
        # As for the tensor term, retain the checked action on the thin
        # variation without differentiating the large coefficient norm.
        return middle, right, None
    if positive_definite in coefficient.properties or hermitian in coefficient.properties:
        if (scale := _inverse_scale(middle)) is not None:
            return middle, right, scale
    return None


def _gram_status(values, scale, solved, rhs):
    # For Hermitian A, the primal and adjoint solution coincide.
    solution = scaled_length(solved)
    source = scaled_length(rhs)
    return require(
        _resolved_projection(
            values, scale, _norm_product(solution, solution), _norm_product(source, source)
        )
    )


def _gram_entries(inverse, rhs, scale):
    solved = cast(Value, ask(apply(inverse, rhs)))
    values = kernels.sum(kernels.conj(rhs) * solved, axis=0)
    return values if scale is None else guard(values, _gram_status(values, scale, solved, rhs))


def _projected_matrix(a, *, thin=False):
    """Use the stored columns as RHS, retaining the planner's formation checks."""
    if isinstance(a, Product) and _has_inverse(a):
        first, *suffix = a.factors
        if isinstance(first, Dense) and int(first.shape[0]) < int(a.shape[1]):
            # Gᵀ A⁻¹ = (A⁻ᵀ G)ᵀ. Keep the solve thin on either side of the cut.
            columns = kernels.transpose(first.in_orientation(first.matrix))
            return kernels.transpose(_projected_apply(reduce(matmul, suffix).T, columns, thin=thin))
        *prefix, last = a.factors
        rhs = ask(dense_entries(_map_exposed_inverses(last, _checked_inverse)))
        return _projected_apply(reduce(matmul, prefix), rhs, thin=thin)
    if isinstance(a, (Sum, BlockDiagonal, Kronecker)) and _has_inverse(a):
        a = _map_exposed_inverses(a, _checked_inverse)
    return ask(dense_entries(a))


def _triangular_gram(a):
    """For Z = T⁻¹ G the variation of ‖z‖² is -2 Re((T⁻ᴴ z)ᴴ δT z).

    An explicit triangular factor is itself the input. Treating it as
    the factorization of a perturbed T Tᴴ would square its conditioning.
    """
    basis = factored_forms.gram_factor(a)
    if not isinstance(basis, Product):
        return None
    *prefix, last = basis.factors
    if not isinstance(last, Inverse) or not isinstance(last.operand, Triangular):
        return None
    source = reduce(matmul, prefix).H
    if _has_inverse(source) or (scale := _inverse_scale(last)) is None:
        return None
    rhs = _projected_matrix(source)
    solved = ask(apply(last.H, rhs))
    dual = ask(apply(last, solved))
    values = kernels.sum_squares(solved)
    solution = scaled_length(solved)
    power, length = _norm_product(scaled_length(dual), solution)
    source_norm = _norm_product(scaled_length(rhs), solution)
    ok = _resolved_projection(values, scale, (power + 1, length), source_norm)
    return guard(values, require(ok))


def _chain_entries(query, *, stream):
    """Bound the first-order variation at every solve in a product.

    At a cut L B R with B = A⁻¹ the two vectors are Bᵀ Lᵀ eᵢ and
    B R eⱼ. Reuse the two sweeps across cuts. For the absolute floor,
    propagate the input norms with inverse gains replaced by 1 / ‖A‖.
    """
    a = query.operator
    row, col, count = query.span()
    _, dtype = query.output_spec(frozenset())
    # A sum in the chain can hide a solve on just one branch. Project
    # each summand with the same outer factors before adding its entries.
    for i, part in enumerate(a.factors):
        if isinstance(part, Sum) and _has_inverse(part):
            terms = tuple(
                reduce(matmul, (*a.factors[:i], term, *a.factors[i + 1 :])) for term in part.terms
            )
            return ask(diagonal(Sum(part.weights, terms), query.offset))
    if len(a.factors) == 2 and not _multiple_solves(a):
        # The pair rules reuse the stored inverse rows or stream both solves.
        return None
    if not stream and not _multiple_solves(a):
        # Keep a thin cut through a low-rank multiplier. An inverse
        # sandwiched between two panels instead uses the panels directly.
        sandwich = len(a.factors) == 3 and isinstance(a.factors[1], Inverse)
        if not sandwich and any(int(p.shape[0]) < int(count) for p in a.factors[1:]):
            return None
    scales = {
        i: scale
        for i, part in enumerate(a.factors)
        if _has_inverse(part) and (scale := _inverse_scale(part)) is not None
    }
    if not scales:
        return None
    first, last = min(scales), max(scales)
    stored = (
        first == last == 1
        and last == len(a.factors) - 2
        and isinstance(a.factors[0], Dense)
        and isinstance(a.factors[-1], Dense)
    )
    if (
        not stream
        and not stored
        and not all(
            can_form_dense((part.shape[0], count), explicit_only=False)
            for part in a.factors[first : last + 1]
        )
    ):
        stream = True

    def contract(x, y, *, projected=False):
        # The portion outside the solves supplies the actual projection
        # vectors. Keep powers separate even for very differently scaled A.
        if not projected:
            for part in a.factors[:first]:
                x = _projected_apply(part.T, x)
            for part in reversed(a.factors[last + 1 :]):
                y = _projected_apply(part, y)
        power, magnitude = _norm_product(scaled_length(x), scaled_length(y))
        primal = {}
        multipliers = {}
        for i in range(last, first - 1, -1):
            part = a.factors[i]
            rhs = y
            y = cast(Value, ask(apply(part, y)))
            if i in scales:
                primal[i] = y
                bound, exponent, _ = scales[i]
                fraction, shift = kernels.frexp(bound)
                power = power - (shift + exponent)
                magnitude = magnitude / fraction
            elif (size := part.norm_bound()) is not None:
                # Rounding in V y perturbs V itself. Retain the input,
                # since V may annihilate the amplified direction in y.
                multipliers[i] = (size, 0, part.shape[1])
                primal[i] = rhs
                fraction, shift = kernels.frexp(size)
                power = power + shift
                magnitude = magnitude * fraction
            else:
                magnitude = magnitude * 0

        value = kernels.sum(cast(Value, x) * y, axis=0)
        # Only norms are needed on the return sweep. For complex data
        # propagate the conjugated dual so the adjoint solves can reuse
        # the primal factors instead of factoring a transposed update.
        conjugate = dtype.kind == "c"
        if conjugate:
            x = kernels.conj(x)
        checks = []
        for i in range(first, last + 1):
            before = x
            part = a.factors[i]
            x = cast(Value, ask(apply(part.H if conjugate else part.T, x)))
            if i in primal:
                # For a solve use the two solutions. For a multiplication
                # xᵀ V y the sensitivity uses both incoming vectors.
                scale = scales[i] if i in scales else multipliers[i]
                dual = x if i in scales else before
                shift, length = _norm_product(scaled_length(dual), scaled_length(primal[i]))
                fraction, exponent = kernels.frexp(scale[0])
                source = (power + exponent + scale[1], magnitude * fraction)
                # Allocate the total error allowance equally across factors.
                sensitivity = (shift, length * len(primal))
                ok = _resolved_projection(value, scale, sensitivity, source)
                if i in multipliers:
                    # An identically zero V also has zero rounding error,
                    # even when both incident directions are nonzero.
                    ok = ok | kernels.eq(scale[0], 0)
                checks.append(require(ok))
        return guard(value, *checks)

    if stream:

        def entry(i):
            x = kernels.one_hot(i + row, n=a.shape[0], dtype=dtype)
            y = kernels.one_hot(i + col, n=a.shape[1], dtype=dtype)
            return contract(x, y)

        return kernels.map(entry, kernels.arange(n=count), count=count, column_loop=True)
    if stored:
        # The two stored panels already supply all requested directions.
        # They need neither a full identity nor a column loop.
        left = cast(Dense, a.factors[0])
        right = cast(Dense, a.factors[-1])
        x = kernels.transpose(left.in_orientation(left.matrix))[:, row : row + count]
        y = right.in_orientation(right.matrix)[:, col : col + count]
        return contract(x, y, projected=True)
    units = kernels.eye(n=count, dtype=dtype)
    x = kernels.pad(units, before=row, after=a.shape[0] - row - count)
    y = kernels.pad(units, before=col, after=a.shape[1] - col - count)
    return contract(x, y)


def _projected_product(query):
    """Contract at the narrow cut and reuse stored inverse rows for dual solves."""
    left, right = _thin_product_halves(query.operator)
    row, col, count = query.span()
    _, dtype = query.output_spec(frozenset())
    if not query.offset and (gram := _triangular_gram(query.operator)) is not None:
        return as_original(gram, dtype)
    if not query.offset and (projection := _hermitian_projection(query.operator)) is not None:
        inverse, basis, scale = projection
        return as_original(_gram_entries(inverse, basis.in_orientation(basis.matrix), scale), dtype)
    factors = query.operator.factors
    if (
        len(factors) == 3
        and isinstance(factors[1], Inverse)
        and not _woodbury_projection(query.operator)
    ):
        outer, inverse, basis = factors
        if (
            not query.offset
            and isinstance(basis, Dense)
            and factored_forms.adjoint_pair(outer, basis)
            and not can_form_dense(basis.shape)
            and current().limits.max_column_loops == 0
            and (scale := _inverse_scale(inverse)) is not None
        ):
            # With neither a second matrix nor a column loop available,
            # reuse the primal only if it also solves the adjoint equation.
            rhs = basis.in_orientation(basis.matrix)
            solved = cast(Value, ask(apply(inverse, rhs)))
            residual = cast(Value, ask(apply(inverse.operand.H, solved))) - rhs
            error = kernels.sqrt(kernels.sum_squares(residual))
            bound = kernels.sqrt(kernels.sum_squares(rhs)) * pivot_tolerance(scale[2], error.dtype)
            entries = kernels.sum(kernels.conj(rhs) * solved, axis=0)
            return guard(
                entries, require(error <= bound), _gram_status(entries, scale, solved, rhs)
            )
    if not query.offset and len(factors) == 3 and _multiple_solves(query.operator):
        first, variation, last = factors
        if (
            isinstance(variation, Dense)
            and same(first, last)
            and (scale := _inverse_scale(first)) is not None
        ):
            matrix = cast(Value, ask(dense_entries(first)))
            entries = variation.in_orientation(variation.matrix)
            return _inverse_variation_entries(matrix, entries, scale)
    if not _woodbury_projection(query.operator):
        if (chain := _chain_entries(query, stream=False)) is not None:
            return chain
    if isinstance(left, Inverse) and int(right.shape[1]) < int(left.shape[1]):
        # The offset selects only count dual coordinates, even for a
        # rectangular product. Never construct the full identity.
        rhs = cast(Value, _projected_matrix(right))[:, col : col + count]
        solved = cast(Value, ask(apply(left, rhs)))
        result = as_original(kernels.diagonal(solved[row : row + count]), dtype)
        if (scale := _inverse_scale(left)) is None:
            return result
        units = kernels.pad(
            kernels.eye(n=count, dtype=dtype), before=row, after=left.shape[0] - row - count
        )
        dual = ask(apply(left.T, units))
        return guard(result, _pair_status(scale, _pair_check(result, scale, dual, solved, rhs)))
    # A stored inverse contributes A⁻ᵀ eᵢ on the left or A⁻¹ eⱼ on the
    # right. Check only the projections participating in the contraction.
    # No transpose solve is needed to read rows of an existing inverse.
    thin = int(left.shape[1]) < int(count)
    x = (
        _projected_matrix(left.T, thin=thin)
        if isinstance(left, Product)
        else kernels.transpose(_projected_matrix(left))
    )
    y = _projected_matrix(right, thin=thin)
    rows, columns = x[:, row : row + count], y[:, col : col + count]
    result = as_original(kernels.sum(rows * columns, axis=0), dtype)
    for part, full, selected, multiplier in ((left, x, rows, columns), (right, y, columns, rows)):
        if isinstance(part, Inverse) and (scale := _inverse_scale(part)) is not None:
            solved = kernels.transpose(full) @ multiplier
            checks = _pair_check(result, scale, selected, solved, multiplier)
            result = guard(result, _pair_status(scale, checks))
    return result


def _map_exposed_inverses(a, visit):
    """Check whole inverse growth where individual inverse entries are formed."""
    scale = _inverse_scale(a)
    if scale is not None:
        return visit(a, scale)

    def descend(part):
        return _map_exposed_inverses(part, visit)

    if isinstance(a, Product) and _has_inverse(a):
        # A nested product must retain its projection. In a column loop
        # _projected_apply already checked it on the incoming vector.
        return visit(a, None)
    if isinstance(a, Sum):
        return replace(a, terms=tuple(map(descend, a.terms)))
    if isinstance(a, Kronecker):
        return replace(a, factors=tuple(map(descend, a.factors)))
    if isinstance(a, BlockDiagonal):
        return replace(a, blocks=tuple(map(descend, a.blocks)))
    return a


def _checked_inverse(a, scale):
    if scale is None:
        return dense(_projected_matrix(a))
    # Reuse the same dense solve for the contraction and the growth check.
    matrix = cast(Value, ask(dense_entries(a)))
    powers, lengths = scaled_length(matrix)
    return dense(guard(matrix, _inverse_growth(powers, lengths, *scale)))


def _streamed_growth(a, scale):
    order = a.shape[0]
    dtype = diagonal(a).output_spec(frozenset())[1]

    def length(i):
        return scaled_length(ask(apply(a, kernels.one_hot(i, n=order, dtype=dtype))))

    powers, lengths = kernels.map(length, kernels.arange(n=order), count=order, column_loop=True)
    return _inverse_growth(powers, lengths, *scale)


def _streamed_pair(a, dtype, row, col, count):
    """Solve on the multiplier and the corresponding dual unit vector.
    Both solves share the coefficient factorization and use vector workspace.
    """
    if not isinstance(a, Product) or len(a.factors) != 2:
        return None
    if _retained_tensor_pair(a):
        return None
    left, right = a.factors
    if isinstance(left, Inverse) and not _has_inverse(right):
        inverse, multiplier = left.T, right
    elif isinstance(right, Inverse) and not _has_inverse(left):
        inverse, multiplier = right, left.T
        row, col = col, row
    else:
        return None
    scale = _inverse_scale(inverse)
    if scale is None:
        return None
    order = inverse.shape[0]

    def entry(i):
        column = ask(apply(inverse, kernels.one_hot(i + row, n=order, dtype=dtype)))
        other = _product_column(multiplier, i + col, dtype)
        solved = ask(apply(inverse.T, other))
        value = kernels.sum(column * other)
        return value, *_pair_check(value, scale, column, solved, other)

    values, *checks = kernels.map(entry, kernels.arange(n=count), count=count, column_loop=True)
    return guard(as_original(values, dtype), _pair_status(scale, checks))


@reduction(
    DiagonalEntries,
    where=lambda a: (
        not factored_forms.diagonal_expression(a)
        and (isinstance(a, Product) or not contains_projection(a))
    ),
    columnwise_diagonal=True,
    proof="Matrix.mulVec_single_one",
)
def diagonal_by_columns(a: Operator, offset: int) -> Array:
    """A[i, j] = eᵢᵀ A eⱼ, with one column of workspace. For an inverse with
    a known coefficient scale, check growth across the entire inverse."""
    query = diagonal(a, offset)
    row, col, n = query.span()
    _, dtype = query.output_spec(frozenset())
    if not int(n):
        return kernels.zeros((n,), dtype=dtype)
    # A failed structured reduction triggers a search with all rewrites.
    # Reject the forbidden loop before that search enumerates every solve
    # policy for both the original inverse and its Woodbury expansion.
    if current().limits.max_column_loops == 0 and _has_inverse(a):
        raise Unsupported("column_loops requires 1, limit 0")
    scale = _inverse_scale(a)
    if scale is not None:
        return _inverse_diagonal_by_columns(a, offset, dtype, scale)
    if not offset and (projection := _hermitian_projection(a)) is not None:
        inverse, basis, scale = projection

        def gram(i):
            return _gram_entries(inverse, _product_column(basis, i, dtype), scale)

        return as_original(kernels.map(gram, kernels.arange(n=n), count=n, column_loop=True), dtype)
    if isinstance(a, Product) and _has_inverse(a) and not _woodbury_projection(a):
        if (chain := _chain_entries(query, stream=True)) is not None:
            return chain
    if (pair := _streamed_pair(a, dtype, row, col, n)) is not None:
        return pair

    def entry(i):
        column = _column_by_action(a, i, dtype, col)
        return kernels.gather(column[row:] if row else column, i)

    values = kernels.map(entry, kernels.arange(n=n), count=n, column_loop=True)
    checks = []

    def check(part, scale):
        if scale is not None:
            checks.append(_streamed_growth(part, scale))
        return part

    _map_exposed_inverses(a, check)
    return guard(values, *checks) if checks else values


def _multiple_solves(a):
    return isinstance(a, Product) and sum(map(_has_inverse, a.factors)) >= 2


def _cyclic_projection(a):
    # tr(B G Gᴴ) must be checked on Gᴴ B G, before summing over the
    # ambient space. A rowwise contraction can hide the Gram error.
    if not isinstance(a, Product) or len(a.factors) != 3:
        return False
    first, middle, last = a.factors
    return (
        isinstance(first, Inverse)
        and factored_forms.adjoint_pair(middle, last)
        or isinstance(last, Inverse)
        and factored_forms.adjoint_pair(first, middle)
    )


def _can_rotate_diagonal(a):
    if not any(map(_diagonal_factor, a.factors)):
        return False
    # Rotating B D B to D B B would check B B as a single inverse
    # of a squared coefficient, losing the two independent solve bounds.
    return not _multiple_solves(a) or inverse_operand(_rotate_diagonal(a)[1]) is None


def _weighted_chain(a):
    # Once trace_at_narrowest has moved a low-rank update to feature
    # space, check the projected solves there. Rotating back to a larger
    # diagonal would turn r directions into n column solves.
    return (
        _multiple_solves(a)
        and _can_rotate_diagonal(a)
        and any(
            _diagonal_factor(part) and int(part.shape[0]) <= int(a.shape[0]) for part in a.factors
        )
    )


@reduction(
    Trace,
    # Check all cyclic orderings at the same diagonal weight. Otherwise
    # the large entries of a different cut can hide cancellation.
    where=lambda a: not _weighted_chain(a) and not _cyclic_projection(a),
    proof="Structax.Closure.trace_from_diagonal",
)
def trace_from_diagonal(a: Operator) -> Array:
    """tr A = Σ diag A."""
    return kernels.sum(ask(diagonal(a)))


@reduction(Trace, proof="Structax.Closure.trace_add")
def trace_sum(a: Sum) -> Array:
    """tr(Σ wₜ Aₜ) = Σ wₜ tr Aₜ."""
    return reduce(add, (w * ask(trace(term)) for w, term in zip(a.weights, a.terms, strict=True)))


@reduction(
    Trace,
    where=lambda a: all(p.shape[0] == p.shape[1] for p in a.factors),
    proof="Structax.Closure.trace_kron",
)
def trace_kron(a: Kronecker) -> Array:
    """tr(A ⊗ B) = tr A · tr B."""
    return reduce(mul, (ask(trace(part)) for part in a.factors))


@reduction(
    Trace,
    where=lambda a: any(isinstance(p, Sum) for p in a.factors),
    proof="Structax.Closure.trace_mul_add",
)
def trace_distribute(a: Product) -> Array:
    """tr(A (B + C)) = tr(A B) + tr(A C), for a sum among the factors."""
    i, term = next((i, part) for i, part in enumerate(a.factors) if isinstance(part, Sum))
    return reduce(
        add,
        (
            w * ask(trace(reduce(matmul, (*a.factors[:i], p, *a.factors[i + 1 :]))))
            for w, p in zip(term.weights, term.terms, strict=True)
        ),
    )


def _rotate_diagonal(a):
    i = next(i for i, part in enumerate(a.factors) if _diagonal_factor(part))
    # Keep nested solve factors intact, in particular the LU or Cholesky
    # products retained by the derivative of an inverse diagonal.
    rest = a.factors[i + 1 :] + a.factors[:i]
    return a.factors[i], rest[0] if len(rest) == 1 else Product(rest)


@reduction(
    Trace,
    where=_can_rotate_diagonal,
    proof="Structax.Closure.trace_diagonal_mul",
)
def trace_with_diagonal(a: Product) -> Array:
    """tr(diag(d) M) = Σ d · diag M, after rotating a diagonal factor to the front."""
    part, remaining = _rotate_diagonal(a)
    dtype = diagonal(a).output_spec(frozenset())[1]
    entries = ask(apply(part, kernels.ones((part.shape[0],), dtype=dtype)))
    return kernels.sum(entries * as_original(ask(diagonal(remaining)), dtype))


def _cuts(a):
    if _has_inverse(a):
        # A dense form of a composite hides the RHS and intermediate solve.
        yield ()
        return
    for cut in range(1, len(a.factors)):
        left = reduce(matmul, a.factors[:cut])
        right = reduce(matmul, a.factors[cut:])
        yield (
            factored_forms.FormRequest(left, factored_forms.dense),
            factored_forms.FormRequest(right, factored_forms.dense),
        )


def _inverse_variation_entries(matrix, entries, scale):
    """For B = K⁻¹, P = V B and F = B P, δF = -B δK F - F δK B.

    Only diag(F) is needed. Bound its two perturbations with column
    and row norms of F, using the triangle inequality on B P to avoid
    another matrix product. In particular P is near I in the pullback
    where V is a copy of K, even when B itself has high gain.
    """
    product = entries @ matrix
    rows = kernels.transpose(matrix)
    values = kernels.sum(rows * product, axis=0)

    def lengths(x):
        return kernels.sqrt(kernels.sum_squares(x))

    # Apply triangle inequalities to the columns and rows of B P.
    columns = lengths(matrix)
    product_rows = lengths(kernels.transpose(product))
    column_bounds = kernels.transpose(kernels.abs(product)) @ columns
    row_bounds = kernels.abs(matrix) @ product_rows
    sensitivity = lengths(rows) * column_bounds + row_bounds * columns
    bound, exponent, _ = scale
    fraction, shift = kernels.frexp(bound)
    # ‖P‖F / ‖B‖F is a lower bound for ‖V‖, without rescanning V.
    v = lengths(product_rows) / lengths(columns)
    source = (-shift - exponent, v / fraction)
    ok = _resolved_projection(values, scale, (0, sensitivity), source)
    return guard(values, require(ok))


@reduction(Trace, forms=_cuts, proof="Structax.Closure.trace_mul")
def trace_of_stored_product(a: Product, forms: Any) -> Array:
    """tr(A B) = Σᵢⱼ Aᵢⱼ Bⱼᵢ for two stored matrices, cut anywhere in the product."""
    if _has_inverse(a):
        # The pullback of diag(K⁻¹) pairs K⁻¹ D K⁻¹ with a variation
        # of K. Reuse the same inverse and contract at D.
        if _weighted_chain(a):
            weight, remaining = _rotate_diagonal(a)
            values = _checked_product(diagonal(remaining))
            return kernels.sum(ask(apply(weight, values)))
        if _cyclic_projection(a):
            left, middle, right = a.factors
            a = Product(
                (right, left, middle) if isinstance(left, Inverse) else (middle, right, left)
            )
        return kernels.sum(_checked_product(diagonal(a)))
    left, right = map(_dense_form_matrix, forms)
    return kernels.sum(left * kernels.transpose(right))


@reduction(
    Trace,
    where=lambda a: any(int(p.shape[0]) < int(a.shape[0]) for p in a.factors),
    proof="Structax.Closure.trace_mul_comm",
)
def trace_at_narrowest(a: Product) -> Array:
    """tr(A B) = tr(B A): rotate the product so that it is cut where it is narrowest.
    A trace through a rank-r factor costs r products, never a matrix of full size."""
    cut = min(range(len(a.factors)), key=lambda i: int(a.factors[i].shape[0]))
    return ask(trace(reduce(matmul, a.factors[cut:] + a.factors[:cut])))


def _inverse_and_rest(a: Operator) -> tuple[Operator, Operator] | None:
    """(A, M) when the product rotates to A⁻¹ M, starting at its first inverse factor."""
    if not isinstance(a, Product):
        return None
    for i, part in enumerate(a.factors):
        if isinstance(part, Inverse):
            return part.operand, reduce(matmul, a.factors[i + 1 :] + a.factors[:i])
    return None


def _inverse_form(shape):
    def requests(a):
        parts = _inverse_and_rest(a)
        return () if parts is None else (factored_forms.FormRequest(parts[0], shape),)

    return requests


def _needs_eigenbasis(a: Operator) -> bool:
    """Whether A⁻¹ M has an A whose eigenbasis is not already at hand. For a diagonal A it
    is the identity, so the rule would repeat the sum over the diagonal of A⁻¹ M, once
    for each eigen form of A."""
    parts = _inverse_and_rest(a)
    if parts is None or _has_inverse(parts[1]):
        return False
    if isinstance(parts[0], TensorNetwork):
        return not diagonal_network(parts[0])
    return not factored_forms.diagonal_expression(parts[0])


@reduction(
    Trace,
    where=_needs_eigenbasis,
    forms=_inverse_form(factored_forms.eigen),
    proof="Structax.ClosureIdentities.trace_in_eigenbasis",
)
def trace_in_eigenbasis(a: Product, forms: Any) -> Array:
    """tr(A⁻¹ M) = Σᵢ dᵢ⁻¹ (X⁻¹ M X)ᵢᵢ for A = X D X⁻¹. A unitary eigenbasis reads
    Σᵢ dᵢ⁻¹ (Qᴴ M Q)ᵢᵢ (Structax.ClosureIdentities.trace_in_unitary_eigenbasis). Only the
    diagonal of the rotated M is formed, never A⁻¹ or a column of it, so a Kronecker
    eigenbasis and a Kronecker M give one small product per axis. An eigenvalue within
    rounding error of the largest leaves A numerically singular, and the trace
    `UNRESOLVED`: a shifted spectrum rarely cancels to exactly zero."""
    parts = _inverse_and_rest(a)
    assert parts is not None
    operand, rest = parts
    eigen = factored_forms.eigen.parts(forms[0])
    assert eigen is not None
    basis, middle = eigen
    values = ask(diagonal(middle))
    reciprocal = checked_reciprocal(operand, values)
    magnitude = kernels.abs(values)
    if int(middle.shape[0]):
        reciprocal = guard(reciprocal, require(resolved(magnitude, kernels.max(magnitude))))
    entries = ask(diagonal(inv(basis) @ rest @ basis))
    terms = reciprocal * entries
    answer = kernels.sum(terms)
    if int(middle.shape[0]):
        # A perturbation of size w ε max|λ| changes term i by up to
        # |term_i| w ε max|λ| / |λ_i|. Accumulate before cancellation.
        # The unamplified contraction scale allows a well-conditioned
        # trace to vanish even when its individual terms are large.
        radius = kernels.max(magnitude)
        tolerance = pivot_tolerance(middle.shape[0], magnitude.dtype)
        error = kernels.sum(kernels.abs(terms) * ((radius * tolerance) / magnitude))
        natural = kernels.sum(kernels.abs(entries)) / radius
        target = kernels.maximum(kernels.abs(answer), natural)
        answer = guard(answer, require(kernels.isfinite(error) & (error <= target)))
    return as_original(answer, trace(a).output_spec(frozenset())[1])


def _cholesky_gram(query):
    a = query.operator
    if isinstance(query, DiagonalEntries):
        # Only traces admit cyclic permutations. For the diagonal the
        # columns of G must index the actual output entries.
        if query.offset or not isinstance(a, Product) or len(a.factors) != 3:
            return None
        left, middle, right = a.factors
        if (
            isinstance(middle, Inverse)
            and isinstance(middle.operand, Dense)
            and isinstance(right, Dense)
            and factored_forms.adjoint_pair(left, right)
        ):
            return right
        return None
    parts = _inverse_and_rest(a)
    return None if parts is None else factored_forms.gram_factor(parts[1])


@reduction(
    (Trace, DiagonalEntries),
    where=lambda query: _cholesky_gram(query) is not None,
    forms=_inverse_form(factored_forms.sqrt_factor),
    proof="Structax.ClosureIdentities.trace_cholesky_gram",
)
def trace_cholesky_gram(query: Trace | DiagonalEntries, forms: Any) -> Array:
    """tr(A⁻¹ R Rᴴ) = ‖L⁻¹ R‖²_F for A = L Lᴴ: one triangular solve per column of R,
    without A⁻¹ or a product of side n × n. This computes the values. The error
    bound uses the same factor for adjoint solves on R or the smaller identity.
    Keep the column squares separate when returning a diagonal."""
    cholesky = factored_forms.sqrt_factor.parts(forms[0])
    assert cholesky is not None
    (root,) = cholesky
    factor = _cholesky_gram(query)
    assert factor is not None
    rhs = cast(Value, ask(dense_entries(factor)))
    whitened = ask(apply(inv(root), rhs))
    values = kernels.sum_squares(whitened)
    parts = _inverse_and_rest(query.operator)
    assert parts is not None
    coefficient = parts[0]
    checks = cholesky_checks(coefficient, root)
    n = coefficient.shape[0]
    if (
        int(n)
        and int(rhs.shape[1]) > int(n)
        # tr(A) tr(A⁻¹) ≥ n². If even the identity would fail the bound,
        # keep the projected solves, especially for large float32 systems.
        and pivot_tolerance(n, values.dtype) * int(n) ** 2 < 1
        and isinstance(coefficient, Dense)
        and isinstance(root, Triangular)
        and can_form_dense(root.shape, explicit_only=False)
    ):
        # For wide R bound every back-solve by ‖L⁻ᴴ‖F ‖L⁻¹ r‖.
        # The second factor squared is exactly the entry being checked.
        # tr(A) bounds ‖A‖ and this product also dominates the squared
        # ratio of largest to smallest Cholesky pivot.
        eye = kernels.eye(n=n, dtype=root.matrix.dtype)
        back = kernels.solve_triangular(
            root.matrix,
            eye,
            lower=root.lower,
            unit=root.unit,
            orientation=cast(Triangular, root.H).orientation,
        )
        norm2 = kernels.sum_squares(kernels.reshape(back, shape=(n * n,)))
        upper = kernels.real(kernels.sum(kernels.diagonal(coefficient.matrix)))
        stable = norm2 * upper * pivot_tolerance(n, values.dtype) < 1
        # Replace only the triangular pivot test. Preserve every stored
        # Hermitian check, including checks on nested leaves.
        _, *hermitian_checks = checks
        values = guard(values, require(stable), *hermitian_checks)
    elif int(n) and (bound := coefficient.norm_bound()) is not None:
        values = guard(values, *checks)
        if isinstance(root, Triangular):
            # The forward solve already checked these same pivots.
            solved = kernels.solve_triangular(
                root.matrix,
                whitened,
                lower=root.lower,
                unit=root.unit,
                orientation=cast(Triangular, root.H).orientation,
            )
        else:
            solved = ask(apply(inv(root.H), whitened))
        scale = (bound, 0, coefficient.shape[0])
        values = guard(values, _gram_status(values, scale, solved, rhs))
    else:
        values = guard(values, *checks)
    answer = kernels.sum(values) if isinstance(query, Trace) else values
    return as_original(answer, query.output_spec(frozenset())[1])


@reduction(DiagonalEntries, proof="Structax.Closure.sparse_entry")
def diagonal_sparse(a: Sparse, offset: int) -> Array:
    """Sum the stored entries whose column minus row equals the offset."""
    if offset:
        (length,), dtype = diagonal(a, offset).output_spec(frozenset())
        if not int(length):
            return kernels.zeros((length,), dtype=dtype)
    rows, cols = a.checked_coordinates()
    values = kernels.conj(a.values) if a.orientation in ("adjoint", "conjugate") else a.values
    if offset:
        k = -offset if a.orientation in ("transpose", "adjoint") else offset
        near, far = (rows, cols) if k > 0 else (cols, rows)
        return _scatter_offset(values, near, far, abs(k), length)
    indices = rows if a.size[0] <= a.size[1] else cols
    # Checked coordinates are nonnegative. Compare equal-width words without losing a high bit.
    if rows.dtype != cols.dtype:
        if cols.dtype.itemsize > rows.dtype.itemsize:
            rows = kernels.astype(rows, dtype=cols.dtype)
        else:
            cols = kernels.astype(cols, dtype=rows.dtype)
    entries = kernels.where(kernels.eq(rows, cols), values, 0)
    return kernels.scatter_add(entries, indices, n=min(a.size))


def _index_word(value, dtype):
    """Represent the bits of a nonnegative index as a signed word."""
    sign = -np.iinfo(dtype).min
    return (value + sign) % (2 * sign) - sign


def _scatter_offset(values, near, far, shift, length):
    # Only positions whose shifted coordinate fits in the far index can match.
    count = min(int(length), np.iinfo(far.dtype).max - shift + 1)
    if count <= 0:
        zero = kernels.zeros((length,), dtype=values.dtype, like=near)
        return zero + kernels.zeros((), dtype=values.dtype, like=far)
    dtype = np.dtype(f"int{8 * max(near.dtype.itemsize, far.dtype.itemsize)}")
    near, far = kernels.astype(near, dtype=dtype), kernels.astype(far, dtype=dtype)
    signed = np.iinfo(dtype)
    if count <= signed.max:
        valid = (near >= 0) & (near < count)
    elif count < -2 * signed.min:
        valid = near + signed.min < count + signed.min
    else:
        valid = True
    match = kernels.eq(far - near, _index_word(shift, dtype))
    match = match & valid if valid is not True else match
    return kernels.scatter_add(
        kernels.where(match, values, 0), kernels.where(match, near, 0), n=length
    )


rules = (
    inverse_diagonal_form,
    diagonal_inverse_diagonal,
    diagonal_outer,
    diagonal_thin_product,
    diagonal_permutation_conjugate,
    trace_from_eigen,
    trace_sum,
    trace_of_stored_product,
    diagonal_stored,
    diagonal_selection,
    diagonal_selected_principal,
    diagonal_selected_kronecker,
    diagonal_sparse,
    diagonal_sum,
    diagonal_inverse_weighted,
    diagonal_hadamard,
    diagonal_kron,
    diagonal_kron_entries,
    diagonal_blocks,
    diagonal_sandwich,
    diagonal_retained_product,
    diagonal_product_entries,
    trace_from_diagonal,
    trace_kron,
    trace_distribute,
    trace_with_diagonal,
    trace_at_narrowest,
    trace_in_eigenbasis,
    trace_cholesky_gram,
    diagonal_by_columns,
)
