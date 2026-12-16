"""Coordinate lookup and the common entry differential."""

from dataclasses import replace
from typing import Any

from .. import kernels as k
from ..ir import ask, guard
from ..operators import (
    BlockDiagonal,
    MappedDirectSum,
)
from ..operators.helpers import checked_index_data
from ..queries import (
    Entries,
    entries,
    entry_dtype,
)
from ..rules.core import Pullback, derivative, reduction, tangent
from .derivatives import has_nested_action, inverse_entries_scalar, operator_variation
from .differentials import inverted_toeplitz

PROOF = "Structax.Protocols."


Array = Any


def coordinates(a, rows, cols):
    rows, rs = checked_index_data(rows, int(a.shape[0]))
    cols, cs = checked_index_data(cols, int(a.shape[1]))
    return rows, cols, (rs, cs)


def zero_entries(a, rows):
    return k.zeros(rows.shape, dtype=entry_dtype(a), like=rows)


def index_divmod(indices, divisor, bound):
    # Integer-only long division: no float precision loss or new backend kernel.
    quotient = k.zeros(indices.shape, dtype="index", like=indices)
    remainder = indices
    for bit in reversed(range(max(int(bound) // int(divisor), 1).bit_length())):
        step = divisor * 2**bit
        take = remainder >= step
        quotient = quotient + k.where(take, 2**bit, 0)
        remainder = remainder - k.where(take, step, 0)
    return quotient, remainder


@reduction(Entries, proof=PROOF + "entries_blocks")
def entries_blocks(a: BlockDiagonal | MappedDirectSum, rows: Array, cols: Array) -> Array:
    """Read diagonal blocks, padding off-block entries with zero."""
    rows, cols, statuses = coordinates(a, rows, cols)
    value = zero_entries(a, rows)
    blocks = (
        a.blocks
        if isinstance(a, BlockDiagonal)
        else (a.bind_block(tuple(x[i] for x in a.arrays())) for i in range(a.num_blocks))
    )
    row_start = col_start = 0
    for part in blocks:
        m, n = map(int, part.shape)
        if int(m) and int(n):
            inside = (
                (rows >= row_start)
                & (rows < row_start + m)
                & (cols >= col_start)
                & (cols < col_start + n)
            )
            r = k.where(inside, rows - row_start, 0)
            c = k.where(inside, cols - col_start, 0)
            value = value + k.where(inside, ask(entries(part, r, c)), 0)
        row_start, col_start = row_start + m, col_start + n
    return guard(value, *statuses)


def _entry_variation(query, varied):
    if not has_nested_action(varied):
        return ask(replace(query, operator=varied))
    rows, cols, statuses = coordinates(query.operator, query.rows, query.cols)
    if not all(map(int, query.operator.shape)) or not int(rows.shape[0]):
        return guard(zero_entries(query.operator, rows), *statuses)

    def evaluate(row, col):
        basis = k.one_hot(col, n=query.operator.shape[1], dtype=entry_dtype(query.operator))
        return k.gather(operator_variation(query.operator, varied, basis), row)

    return guard(k.map(evaluate, (rows, cols), count=rows.shape[0], column_loop=True), *statuses)


@derivative(Entries, proof=PROOF + "entries_pairing")
def entries_pullback(query: Entries, value: Array, cotangent: Array, *, original=None) -> Pullback:
    """Repeated coordinates add cotangents; inverse variations reuse saved forms."""

    if inverted_toeplitz(original or query) is not None and int(value.shape[0]):
        rows, cols, statuses = coordinates(query.operator, query.rows, query.cols)
        return Pullback(
            {}, inverse_entries_scalar(query, original, rows, cols, cotangent, *statuses)
        )
    return Pullback({}, lambda a: k.real(k.sum(k.conj(cotangent) * _entry_variation(query, a))))


@tangent(Entries, proof=PROOF + "entries_pairing")
def entries_tangent(query: Entries, value: Array, d: Any) -> Array:
    """Differentiate the requested entries with their integer coordinates fixed."""
    return d(lambda q: _entry_variation(query, q.operator))
