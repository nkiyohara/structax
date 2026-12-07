"""Indexed entries and Hermitian inertia, independent of structure packages.

Extend a rule collection with ``*rules`` to answer ``Entries`` and ``Inertia``
queries with structured reductions and resource-limited fallbacks.
"""

from dataclasses import dataclass, field, replace
from functools import reduce
from math import isfinite, prod
from operator import add
from typing import Any

from .. import kernels as k
from ..answers import Status
from ..backends import canonical_dtype
from ..errors import Unsupported
from ..fields import static
from ..ir import ask, check, guard
from ..operators import (
    Banded,
    BlockDiagonal,
    Circulant,
    Dense,
    Diagonal,
    Hadamard,
    Identity,
    Kronecker,
    Operator,
    Permutation,
    Product,
    Selection,
    Stack,
    Sum,
    Toeplitz,
    Triangular,
    Zero,
    product,
    same,
)
from ..operators.helpers import array_input, checked_index_data
from ..properties import hermitian, positive_definite, positive_semidefinite
from ..queries import Query, apply, eigvals, entry_dtype, logabsdet
from .core import Pullback, derivative, properties_of, reduction, tangent
from .derivatives import has_nested_action, operator_variation
from .facts import positive_weights

PROOF = "Structax.Protocols."
Array = Any


@dataclass(frozen=True, repr=False, kw_only=True)
class Entries(Query):
    """Paired indexed entries, with runtime bounds checks (no negative indexing)."""

    rows: Array = field(metadata={"coordinate": lambda q: q.operator.shape[0]})
    cols: Array = field(metadata={"coordinate": lambda q: q.operator.shape[1]})

    def result(self, properties):
        return self.rows.shape, entry_dtype(self.operator)


def entries(a: Operator, rows, cols) -> Entries:
    """Ask for ``a[rows[i], cols[i]]`` without forming the full matrix.

    Indices are equally sized integer vectors. Out-of-bounds indices return
    ``VIOLATED`` at execution, including under compilation. Repeats are allowed.
    Structured rules read stored entries; the fallback applies individual selected
    basis vectors and obeys the plan's resource limits.
    """
    rows, cols = (array_input(x, 1, entries=False) for x in (rows, cols))
    if any(canonical_dtype(x).kind not in "iu" for x in (rows, cols)):
        raise TypeError("entries needs integer index vectors")
    if rows.shape != cols.shape:
        raise ValueError("entries needs equally sized row and column vectors")
    return Entries(operator=a, rows=rows, cols=cols)


def _coordinates(a, rows, cols):
    rows, rs = checked_index_data(rows, int(a.shape[0]))
    cols, cs = checked_index_data(cols, int(a.shape[1]))
    return rows, cols, (rs, cs)


def _zeros(a, rows):
    return k.zeros(rows.shape, dtype=entry_dtype(a), like=rows)


def _at(matrix, rows, cols):
    return k.gather(
        k.reshape(matrix, shape=(prod(matrix.shape),)), rows * int(matrix.shape[1]) + cols
    )


def _lookup(values, indices):
    """Read finite support, padding all other coordinates with zero."""
    if not int(values.shape[0]):
        return k.zeros(indices.shape, dtype=values.dtype, like=values)
    valid = (indices >= 0) & (indices < int(values.shape[0]))
    return k.where(valid, k.gather(values, k.where(valid, indices, 0)), 0)


@reduction(Entries, proof=PROOF + "entries_stored")
def entries_stored(
    a: Dense
    | Diagonal
    | Identity
    | Zero
    | Triangular
    | Permutation
    | Selection
    | Banded
    | Toeplitz
    | Circulant,
    rows: Array,
    cols: Array,
) -> Array:
    """Read stored coordinates, accounting for orientation and finite support."""
    rows, cols, statuses = _coordinates(a, rows, cols)
    if not all(map(int, a.shape)) or not int(rows.shape[0]):
        return guard(_zeros(a, rows), *statuses)
    if a.orientation in ("transpose", "adjoint"):
        rows, cols = cols, rows
    if isinstance(a, (Dense, Triangular)):
        value = _at(a.matrix, rows, cols)
        if isinstance(a, Triangular):
            value = k.where(rows >= cols if a.lower else rows <= cols, value, 0)
            if a.unit:
                value = k.where(k.eq(rows, cols), 1, value)
    elif isinstance(a, Diagonal):
        value = k.where(k.eq(rows, cols), k.gather(a.checked_values(), rows), 0)
    elif isinstance(a, Identity):
        value = k.astype(k.eq(rows, cols), dtype=entry_dtype(a))
    elif isinstance(a, Zero):
        value = _zeros(a, rows)
    elif isinstance(a, (Permutation, Selection)):
        value = k.astype(k.eq(k.gather(a.checked_indices(), rows), cols), dtype=entry_dtype(a))
    elif isinstance(a, Banded):
        value = _zeros(a, rows)
        for offset, band in zip(a.offsets, a.bands, strict=True):
            value = value + k.where(
                k.eq(cols - rows, offset), _lookup(band, rows - max(-offset, 0)), 0
            )
    elif isinstance(a, Toeplitz):
        upper = k.conj(a.column) if a.row is None else a.row
        value = k.where(rows >= cols, _lookup(a.column, rows - cols), _lookup(upper, cols - rows))
    else:
        offset = rows - cols
        value = k.gather(a.column, k.where(offset < 0, offset + int(a.shape[0]), offset))
    if a.orientation in ("adjoint", "conjugate"):
        value = k.conj(value)
    return guard(value, *statuses)


@reduction(Entries, proof=PROOF + "entries_sum")
def entries_sum(a: Sum, rows: Array, cols: Array) -> Array:
    """Entry extraction commutes with weighted addition."""
    return reduce(
        add, (w * ask(entries(p, rows, cols)) for w, p in zip(a.weights, a.terms, strict=True))
    )


@reduction(Entries, proof=PROOF + "entries_hadamard")
def entries_hadamard(a: Hadamard, rows: Array, cols: Array) -> Array:
    """Entry extraction commutes with entrywise multiplication."""
    return ask(entries(a.left, rows, cols)) * ask(entries(a.right, rows, cols))


def _divmod(indices, divisor, bound):
    # Integer-only long division: no float precision loss or new backend kernel.
    quotient = k.zeros(indices.shape, dtype="index", like=indices)
    remainder = indices
    for bit in reversed(range(max(int(bound) // int(divisor), 1).bit_length())):
        step = divisor * 2**bit
        take = remainder >= step
        quotient = quotient + k.where(take, 2**bit, 0)
        remainder = remainder - k.where(take, step, 0)
    return quotient, remainder


@reduction(Entries, proof=PROOF + "entries_kronecker")
def entries_kronecker(a: Kronecker, rows: Array, cols: Array) -> Array:
    """Mixed-radix coordinates turn Kronecker entries into factor entries."""
    rows, cols, statuses = _coordinates(a, rows, cols)
    if not all(map(int, a.shape)):
        return guard(_zeros(a, rows), *statuses)
    value = k.ones(rows.shape, dtype=entry_dtype(a), like=rows)
    m, n = map(int, a.shape)
    for part in a.factors:
        m, n = m // int(part.shape[0]), n // int(part.shape[1])
        r, rows = _divmod(rows, m, part.shape[0] * m)
        c, cols = _divmod(cols, n, part.shape[1] * n)
        value = value * ask(entries(part, r, c))
    return guard(value, *statuses)


@reduction(Entries, proof=PROOF + "entries_blocks")
def entries_blocks(a: BlockDiagonal | Stack, rows: Array, cols: Array) -> Array:
    """Read diagonal blocks, padding off-block entries with zero."""
    rows, cols, statuses = _coordinates(a, rows, cols)
    value = _zeros(a, rows)
    blocks = (
        a.blocks
        if isinstance(a, BlockDiagonal)
        else (a.block(tuple(x[i] for x in a.arrays())) for i in range(a.count))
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


@reduction(
    Entries,
    where=lambda a: any(int(p.shape[0]) < min(map(int, a.shape)) for p in a.factors[1:]),
    proof=PROOF + "entries_product",
)
def entries_product(a: Product, rows: Array, cols: Array) -> Array:
    """Contract selected rows and columns at the narrowest internal dimension."""
    rows, cols, statuses = _coordinates(a, rows, cols)
    if not all(map(int, a.shape)):
        return guard(_zeros(a, rows), *statuses)
    cut = min(range(1, len(a.factors)), key=lambda i: int(a.factors[i].shape[0]))
    left, right = product(*a.factors[:cut]), product(*a.factors[cut:])
    rank = int(left.shape[1])
    value = _zeros(a, rows)
    # Each summand is a vector of requested entries; no ambient dense matrix.
    for i in range(rank):
        inner = k.zeros(rows.shape, dtype="index", like=rows) + i
        value = value + ask(entries(left, rows, inner)) * ask(entries(right, inner, cols))
    return guard(value, *statuses)


@reduction(Entries, proof=PROOF + "entries_apply")
def entries_apply(a: Operator, rows: Array, cols: Array) -> Array:
    """Apply one selected basis vector per entry; resource limits still apply."""
    rows, cols, statuses = _coordinates(a, rows, cols)
    if not all(map(int, a.shape)) or not int(rows.shape[0]):
        return guard(_zeros(a, rows), *statuses)

    def evaluate(row, col):
        basis = k.one_hot(col, n=a.shape[1], dtype=entry_dtype(a))
        return k.gather(ask(apply(a, basis)), row)

    return guard(k.map(evaluate, (rows, cols), count=rows.shape[0]), *statuses)


def _entry_variation(query, varied):
    if not has_nested_action(varied):
        return ask(replace(query, operator=varied))
    rows, cols, statuses = _coordinates(query.operator, query.rows, query.cols)
    if not all(map(int, query.operator.shape)) or not int(rows.shape[0]):
        return guard(_zeros(query.operator, rows), *statuses)

    def evaluate(row, col):
        basis = k.one_hot(col, n=query.operator.shape[1], dtype=entry_dtype(query.operator))
        return k.gather(operator_variation(query.operator, varied, basis), row)

    return guard(k.map(evaluate, (rows, cols), count=rows.shape[0]), *statuses)


@derivative(Entries, proof=PROOF + "entries_pairing")
def entries_pullback(query: Entries, value: Array, cotangent: Array) -> Pullback:
    """Repeated coordinates add cotangents; inverse variations reuse saved forms."""
    return Pullback({}, lambda a: k.real(k.sum(k.conj(cotangent) * _entry_variation(query, a))))


@tangent(Entries, proof=PROOF + "entries_pairing")
def entries_tangent(query: Entries, value: Array, d: Any) -> Array:
    """Differentiate the requested entries with their integer coordinates fixed."""
    return d(lambda q: _entry_variation(query, q.operator))


@dataclass(frozen=True, repr=False, kw_only=True)
class Inertia(Query):
    """Counts (positive, negative, zero), using an absolute eigenvalue cutoff."""

    atol: float = static(default=0.0)

    def result(self, properties):
        return (3,), "index"


def inertia(a: Operator, *, atol: float = 0.0) -> Inertia:
    """Count Hermitian eigenvalues above ``atol``, below ``-atol``, and between.

    The default zero cutoff admits congruence, scaling and Kronecker sign rules.
    A positive cutoff uses spectral evaluation where these identities do not
    preserve eigenvalue magnitudes. Dense spectral work remains subject to Limits.
    """
    if a.shape[0] != a.shape[1]:
        raise ValueError("inertia requires a square operator")
    if not isinstance(atol, (int, float)) or not isfinite(atol) or atol < 0:
        raise ValueError("atol must be a finite nonnegative literal")
    return Inertia(operator=a, atol=float(atol))


def _counts(p, n, z):
    return k.concatenate(tuple(k.reshape(x, shape=(1,)) for x in (p, n, z)))


def _constant_counts(p, n, z):
    return _counts(*(k.constant(value=int(x), dtype="index") for x in (p, n, z)))


def _signs(values, atol):
    real = k.real(values)
    status = check(
        k.all(k.isfinite(values) & k.eq(k.imag(values), 0)), otherwise=int(Status.VIOLATED)
    )
    p = k.sum(k.astype(real > atol, dtype="index"))
    n = k.sum(k.astype(real < -atol, dtype="index"))
    return guard(_counts(p, n, int(values.shape[0]) - p - n), status)


@reduction(Inertia, proof=PROOF + "inertia_diagonal")
def inertia_diagonal(a: Diagonal | Identity | Zero, atol: float) -> Array:
    """Diagonal signs are eigenvalue signs; check finite real diagonal entries."""
    if isinstance(a, Diagonal):
        return _signs(a.checked_values(), atol)
    n = int(a.shape[0])
    return (
        _constant_counts(n, 0, 0)
        if isinstance(a, Identity) and atol < 1
        else _constant_counts(0, 0, n)
    )


@reduction(
    Inertia,
    where=lambda a: (
        all(p.shape[0] == p.shape[1] for p in a.blocks)
        if isinstance(a, BlockDiagonal)
        else a.block().shape[0] == a.block().shape[1]
    ),
    proof=PROOF + "inertia_blocks",
)
def inertia_blocks(a: BlockDiagonal | Stack, atol: float) -> Array:
    """A direct sum concatenates spectra and adds their sign counts."""
    if isinstance(a, BlockDiagonal):
        return reduce(
            add, (ask(inertia(p, atol=atol)) for p in a.blocks), _constant_counts(0, 0, 0)
        )
    arrays = a.arrays()

    def evaluate(*parts):
        return ask(inertia(a.block(parts if arrays else ()), atol=atol))

    values = k.map(evaluate, arrays or (k.arange(n=a.count),), count=a.count)
    return k.sum(values, axis=0)


@reduction(Inertia, where=lambda a: len(a.terms) == 1, proof=PROOF + "inertia_scale")
def inertia_scale(a: Sum, atol: float) -> Array:
    """A real nonzero scale preserves or reverses signs, and zero annihilates."""
    if atol:
        raise Unsupported("a nonzero eigenvalue cutoff needs the scaled spectrum")
    weight = a.weights[0]
    if not hasattr(weight, "dtype"):
        weight = k.constant(value=weight, dtype=entry_dtype(a))
    valid = check(k.isfinite(weight) & k.eq(k.imag(weight), 0), otherwise=int(Status.VIOLATED))
    counts = ask(inertia(a.terms[0]))
    real = k.real(weight)
    return guard(
        k.where(
            real > 0,
            counts,
            k.where(
                real < 0,
                _counts(counts[1], counts[0], counts[2]),
                _constant_counts(0, 0, a.shape[0]),
            ),
        ),
        valid,
    )


@reduction(
    Inertia,
    when=(positive_definite,),
    where=lambda a: (
        positive_weights(a)
        and all(positive_semidefinite in properties_of(p) for p in a.terms)
        and any(positive_definite in properties_of(p) for p in a.terms)
    ),
    proof=PROOF + "inertia_positive",
)
def inertia_positive(a: Sum, atol: float) -> Array:
    """A positive sum of PSD terms with a PD term has only positive eigenvalues."""
    if atol:
        raise Unsupported("positive definiteness alone does not bound eigenvalue magnitudes")
    statuses = []
    for weight, part in zip(a.weights, a.terms, strict=True):
        if not hasattr(weight, "dtype"):
            weight = k.constant(value=weight, dtype=entry_dtype(a))
        counts = ask(inertia(part))
        valid = k.isfinite(weight) & k.eq(k.imag(weight), 0) & (k.real(weight) > 0)
        valid = valid & k.eq(counts[1], 0)
        if positive_definite in properties_of(part):
            valid = valid & k.eq(counts[2], 0)
        statuses.append(check(valid, otherwise=int(Status.VIOLATED)))
    return guard(_constant_counts(a.shape[0], 0, 0), *statuses)


@reduction(Inertia, proof=PROOF + "inertia_kronecker")
def inertia_kronecker(a: Kronecker, atol: float) -> Array:
    """Eigenvalue products multiply equal-sign and opposite-sign counts."""
    if atol:
        raise Unsupported("a nonzero eigenvalue cutoff needs the product spectrum")
    p, n, size = k.constant(value=1, dtype="index"), k.constant(value=0, dtype="index"), 1
    for part in a.factors:
        counts = ask(inertia(part))
        p, n = p * counts[0] + n * counts[1], p * counts[1] + n * counts[0]
        size *= int(part.shape[0])
    return _counts(p, n, size - p - n)


def _congruence_parts(a):
    for width in range(1, (len(a.factors) + 1) // 2):
        basis = product(*a.factors[:width])
        right = product(*a.factors[-width:])
        if basis.shape[0] == basis.shape[1] and same(basis.H, right):
            return basis, product(*a.factors[width:-width])
    return None


@reduction(
    Inertia,
    where=lambda a: _congruence_parts(a) is not None,
    proof=PROOF + "inertia_congruence",
)
def inertia_congruence(a: Product, atol: float) -> Array:
    """An invertible congruence preserves inertia (Sylvester's law)."""
    if atol:
        raise Unsupported("congruence does not preserve an absolute eigenvalue cutoff")
    basis, middle = _congruence_parts(a)
    valid = check(k.isfinite(ask(logabsdet(basis))), otherwise=int(Status.VIOLATED))
    return guard(ask(inertia(middle)), valid)


@reduction(Inertia, when=(hermitian,), proof=PROOF + "inertia_spectral")
def inertia_spectral(a: Operator, atol: float) -> Array:
    """Count a Hermitian spectrum, using structured eigenforms or budgeted eigh."""
    return _signs(ask(eigvals(a)), atol)


rules = (
    entries_stored,
    entries_sum,
    entries_hadamard,
    entries_kronecker,
    entries_blocks,
    entries_product,
    entries_apply,
    entries_pullback,
    entries_tangent,
    inertia_diagonal,
    inertia_blocks,
    inertia_scale,
    inertia_positive,
    inertia_kronecker,
    inertia_congruence,
    inertia_spectral,
)
