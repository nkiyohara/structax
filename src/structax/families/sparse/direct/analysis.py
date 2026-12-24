"""Fixed sparse patterns, orderings and symbolic elimination."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from heapq import heapify, heappop, heappush
from operator import index
from typing import ClassVar

import numpy as np

from .... import kernels as k
from ....backends import canonical_dtype, working_dtype
from ....calculus.symmetry import entries_match, stored_pairs
from ....errors import Unsupported
from ....fields import static
from ....ir import guard, require
from ....kernels.declare import inexact
from ....limits import Limits
from ....operators import Array, Leaf, sparse
from ....operators.capabilities import (
    adjoint_defects,
    inverse_diagonal_guards,
    is_directly_solvable,
    is_scalar_triangular,
    stored_frobenius_parts,
    wider_storage_dtype,
)
from ....operators.helpers import (
    adjoint_pair_defect,
    array_input,
    diagonal_defects,
    static_size,
)
from ....properties import Property, assume
from ....queries import (
    DiagonalEntries,
    action_dtype,
    diagonal,
    entry_dtype,
    working_precision,
)
from ....rules.core import reduction
from .kernels import _indices

_AMD = "P. R. Amestoy, T. A. Davis and I. S. Duff, SIAM J. Matrix Anal. Appl. 17 (1996)"


_ND = (
    "A. George, Nested Dissection of a Regular Finite Element Mesh, SIAM J. Numer. Anal. 10 (1973)"
)


class SparseOrdering(StrEnum):
    """Symmetric ordering for sparse elimination."""

    AMD = "amd"
    NESTED_DISSECTION = "nested_dissection"
    NATURAL = "natural"


def _at(x, i):
    return k.getitem(x, index=(i,))


def _stack(items, like, *, trailing=()):
    if not items:
        return k.zeros((0, *trailing), dtype=canonical_dtype(like), like=like)
    return k.concatenate(tuple(k.reshape(item, shape=(1, *item.shape)) for item in items))


def _coordinates(rows, cols, size):
    rows, cols = tuple(map(index, rows)), tuple(map(index, cols))
    if len(rows) != len(cols):
        raise ValueError("sparse rows and columns must have equal lengths")
    m, n = size
    if any(not (0 <= i < m and 0 <= j < n) for i, j in zip(rows, cols, strict=True)):
        raise ValueError("a static sparse coordinate is outside the shape")
    return rows, cols


def _pattern(a):
    return (a.cols, a.rows) if a.orientation in ("transpose", "adjoint") else (a.rows, a.cols)


def stored_values(a, *, dtype=None, check_finite=False):
    """Oriented entries with static duplicates coalesced, or the effective triangular storage."""
    values = a.values
    if check_finite:
        values = guard(values, require(k.all(k.isfinite(values))))
    if isinstance(a, StaticSparse):
        target = dtype if a.dtype.kind in "iu" else wider_storage_dtype(a, dtype)
        if target is not None and target != a.dtype:
            values = k.astype(values, dtype=target)
        if a.coalesce is not None:
            values = k.scatter_add(values, _indices(a.coalesce, values), n=len(a.rows))
    if isinstance(a, SparseTriangular) and a.unit:
        off_diagonal = tuple(int(i != j) for i, j in zip(a.rows, a.cols, strict=True))
        values = k.where(k.ne(_indices(off_diagonal, values), 0), values, 0)
    return k.conj(values) if a.orientation in ("adjoint", "conjugate") else values


def _matvec(a, x):
    rows, cols = _pattern(a)
    values = stored_values(a, dtype=action_dtype(a, x))
    if len(x.shape) == 2:
        values = k.reshape(values, shape=(len(rows), 1))
    entries = k.mul(values, k.gather(x, _indices(cols, x)))
    return k.scatter_add(entries, _indices(rows, entries), n=a.shape[0])


def _norm_bound(a, unit=False):
    values = stored_values(a, dtype=inexact(a.values))
    if not a.rows:
        return k.add(k.zeros((), dtype="real", like=values), int(unit and a.shape[0] > 0))
    magnitude = k.abs(values)
    row_sums = k.scatter_add(magnitude, _indices(a.rows, magnitude), n=a.size[0])
    col_sums = k.scatter_add(magnitude, _indices(a.cols, magnitude), n=a.size[1])
    return k.mul(
        k.sqrt(k.add(k.max(row_sums), int(unit))), k.sqrt(k.add(k.max(col_sums), int(unit)))
    )


@dataclass(frozen=True, repr=False, eq=False)
class StaticSparse(Leaf):
    """A COO matrix with static, sorted, unique coordinates and dynamic values."""

    _serializable: ClassVar[bool] = True

    values: Array
    rows: tuple[int, ...] = static()
    cols: tuple[int, ...] = static()
    size: tuple[int, int] = static()
    coalesce: tuple[int, ...] | None = static(default=None)
    ordering: SparseOrdering = static(default=SparseOrdering.AMD)
    max_nnz: int | None = static(default=None)

    @property
    def shape(self):
        return self._size(self.size)

    @property
    def dtype(self):
        return canonical_dtype(self.values)

    def _diagonal_margins(self):
        rows, cols = _pattern(self)
        values = k.astype(
            stored_values(self, dtype=working_dtype(self.dtype)), dtype=working_dtype(self.dtype)
        )
        indices = _indices(rows, values)
        on_diagonal = k.eq(indices, _indices(cols, values))
        d = k.scatter_add(k.where(on_diagonal, values, 0), indices, n=self.shape[0])
        off = k.scatter_add(k.where(on_diagonal, 0, k.abs(values)), indices, n=self.shape[0])
        return d, off

    def norm_bound(self):
        """Bound the 2-norm by the row and column sums."""
        return _norm_bound(self)

    def matvec(self, x):
        return _matvec(self, x)

    def to_sparse(self):
        """Convert to ordinary COO with array coordinates."""
        rows, cols = _pattern(self)
        if self.coalesce is not None:
            # Keep every contribution until the action dtype is known.
            rows = tuple(rows[i] for i in self.coalesce)
            cols = tuple(cols[i] for i in self.coalesce)
        values = (
            k.conj(self.values) if self.orientation in ("adjoint", "conjugate") else self.values
        )
        return sparse(
            values, _indices(rows, values), _indices(cols, values), self.shape, *self.properties
        )


@wider_storage_dtype.register(StaticSparse)
def _sparse_storage_dtype(a, dtype):
    """Keep real coefficients real even when the right-hand side is complex."""
    if dtype is None or isinstance(dtype, str) or dtype == a.dtype or a.dtype.kind not in "fc":
        return None
    real = np.empty((), dtype=dtype).real.dtype
    target = np.promote_types(a.dtype, real)
    return target if target != a.dtype else None


@stored_frobenius_parts.register
def _coalesced_frobenius_parts(op: StaticSparse):
    return (stored_values(op, dtype=working_precision(op)),)


@stored_pairs.register
def _static_sparse_pairs(op: StaticSparse):
    values = stored_values(op, dtype=working_precision(op))
    values = k.concatenate((values, k.zeros((1,), dtype=values.dtype, like=values)))
    missing = len(op.rows)
    position = {pair: i for i, pair in enumerate(zip(op.rows, op.cols, strict=True))}

    def entries(pairs):
        return k.gather(values, _indices(tuple(position.get(p, missing) for p in pairs), values))

    roots = k.sqrt(k.abs(entries((i, i) for i in range(int(op.shape[0])))))
    scale = k.gather(roots, _indices(op.rows, roots)) * k.gather(roots, _indices(op.cols, roots))
    mirrors = entries(zip(op.cols, op.rows, strict=True))
    return entries_match(values[:missing], mirrors, scale, op.shape[0])


def static_sparse(
    values: Array,
    rows: Sequence[int],
    cols: Sequence[int],
    shape: tuple[int, int],
    *properties: Property,
    ordering: SparseOrdering | str = SparseOrdering.AMD,
    max_nnz: int | None = None,
) -> StaticSparse:
    """A sparse matrix whose pattern is fixed when the operator is built.

    Repeated coordinates add, and missing entries are zero. A wider right-hand
    side promotes the entries before summation and factorization. Because the pattern is
    static, the fill-reducing ordering and the symbolic factorization are computed
    once per pattern, and solves, `logdet`, selected entries of the inverse and
    samples cost what the sparse factor costs: O(n) for a banded pattern, never the
    n³ of a dense factorization. The values may change between calls and under
    `jax.jit`; the coordinates may not.

    Args:
        values: A one-dimensional array of the stored entries.
        rows: The row of each entry, as static integers.
        cols: The column of each entry, as static integers.
        shape: The ``(m, n)`` shape.
        *properties: Promises about the matrix, such as `stx.positive_definite`.
        ordering: The symmetric ordering used for elimination.
        max_nnz: A bound on the entries of the sparse factor. Analysis fails with
            a message naming the fill when the ordering needs more.

    Returns:
        The m × n operator.
    """
    size = tuple(static_size(n, "sparse dimension") for n in shape)
    if len(size) != 2:
        raise ValueError("sparse shape must have two dimensions")
    rows, cols = _coordinates(rows, cols, size)
    values = array_input(values, 1)
    if int(values.shape[0]) != len(rows):
        raise ValueError("sparse values and coordinates must have equal lengths")
    if max_nnz is not None:
        max_nnz = static_size(max_nnz, "max_nnz")
    pairs = tuple(zip(rows, cols, strict=True))
    unique = tuple(sorted(set(pairs)))
    positions = {pair: i for i, pair in enumerate(unique)}
    coalesce = None if pairs == unique else tuple(positions[pair] for pair in pairs)
    return assume(
        StaticSparse(
            values,
            tuple(i for i, _ in unique),
            tuple(j for _, j in unique),
            size,
            coalesce,
            SparseOrdering(ordering),
            max_nnz,
        ),
        *properties,
    )


@dataclass(frozen=True, repr=False, eq=False)
class SparseTriangular(Leaf):
    """A triangular COO factor with an optional implicit unit diagonal."""

    _serializable: ClassVar[bool] = True

    values: Array
    rows: tuple[int, ...] = static()
    cols: tuple[int, ...] = static()
    size: tuple[int, int] = static()
    lower: bool = static(default=True)
    unit: bool = static(default=False)

    @property
    def shape(self):
        return self.size

    @property
    def dtype(self):
        return canonical_dtype(self.values)

    def norm_bound(self):
        return _norm_bound(self, self.unit)

    def matvec(self, x):
        value = _matvec(self, x)
        return k.add(value, x) if self.unit else value


@inverse_diagonal_guards.register
def _sparse_triangular_inverse_diagonal_guards(op: SparseTriangular, values, *, rtol):
    entries = stored_values(op)
    guards = (k.all(k.isfinite(entries)),)
    if op.unit:
        return guards
    rows, _ = _pattern(op)
    pivots = k.gather(values, _indices(rows, entries))
    return (*guards, k.all(k.abs(pivots) > rtol * k.abs(entries)))


@adjoint_defects.register
def _static_sparse_defects(op: StaticSparse):
    """Compare each stored entry with its mirror image. An absent one is zero."""
    values = stored_values(op, dtype=working_precision(op))
    positions = {pair: p for p, pair in enumerate(zip(op.rows, op.cols, strict=True))}
    absent = len(positions)
    padded = k.concatenate((values, k.zeros((1,), dtype=values.dtype, like=values)))

    def read(pairs):
        return k.gather(padded, _indices([positions.get(pair, absent) for pair in pairs], padded))

    pairs = sorted({(max(i, j), min(i, j)) for i, j in positions if i != j})
    main = tuple((i, i) for i, j in positions if i == j)
    found = diagonal_defects(read(main)) if main else ()
    if pairs:
        found += (
            adjoint_pair_defect(
                read(pairs),
                read((j, i) for i, j in pairs),
                read((i, i) for i, _ in pairs),
                read((j, j) for _, j in pairs),
            ),
        )
    return found


@is_scalar_triangular.register
@is_directly_solvable.register
def _has_scalar_triangular_solve(op: SparseTriangular) -> bool:
    return True


@reduction(DiagonalEntries, proof="Structax.Sparse.diagonal")
def diagonal_static_sparse(a: StaticSparse | SparseTriangular, offset: int) -> Array:
    """Gather the stored diagonal and fill absent entries with zeros."""
    row, _, length = diagonal(a, offset).span()
    values = stored_values(a, dtype=entry_dtype(a))
    if isinstance(a, SparseTriangular) and a.unit and offset == 0:
        return k.ones((length,), dtype=a.dtype, like=values)
    rows, cols = _pattern(a)
    entries = [
        (p, i - row) for p, (i, j) in enumerate(zip(rows, cols, strict=True)) if j - i == offset
    ]
    selected = k.gather(values, _indices(tuple(p for p, _ in entries), values))
    return k.scatter_add(selected, _indices(tuple(i for _, i in entries), values), n=length)


@dataclass(frozen=True)
class SparseAnalysis:
    """The permutation and lower factor coordinates in permuted order."""

    permutation: tuple[int, ...]
    parent: tuple[int, ...]
    rows: tuple[int, ...]
    cols: tuple[int, ...]
    column_ptr: tuple[int, ...]

    @property
    def nnz(self):
        return len(self.rows)


def _graph(n, rows, cols):
    adjacent = [set() for _ in range(n)]
    for i, j in zip(rows, cols, strict=True):
        if i != j:
            adjacent[i].add(j)
            adjacent[j].add(i)
    return adjacent


class _Elimination:
    """Represent fill cliques as elements of a quotient graph."""

    def __init__(self, adjacent):
        self.adjacent = adjacent
        self.memberships = [set() for _ in adjacent]
        self.elements = {}

    def degree_bound(self, vertex, size):
        groups = self.memberships[vertex]
        external = sum(len(self.elements[group]) - 1 for group in groups)
        return min(size - 1, len(self.adjacent[vertex]) + external)

    def eliminate(self, vertex):
        neighbors = self.adjacent[vertex]
        for other in neighbors:
            self.adjacent[other].remove(vertex)
        for group in self.memberships[vertex]:
            members = self.elements.pop(group)
            members.remove(vertex)
            for other in members:
                self.memberships[other].remove(group)
            neighbors.update(members)
        self.adjacent[vertex] = set()
        self.memberships[vertex].clear()
        if len(neighbors) > 1:
            self.elements[vertex] = neighbors
            for other in neighbors:
                self.memberships[other].add(vertex)
        return neighbors


def _amd(adjacent):
    # Bound the external degree by summing incident element sizes. Unlike forming
    # fill edges to measure degree, this bound only scans the quotient graph.
    graph = _Elimination(adjacent)
    scores = [len(neighbors) for neighbors in adjacent]
    heap = [(degree, i) for i, degree in enumerate(scores)]
    heapify(heap)
    for remaining in range(len(adjacent) - 1, -1, -1):
        while True:
            degree, vertex = heappop(heap)
            if scores[vertex] == degree:
                break
        yield vertex
        scores[vertex] = -1
        for other in graph.eliminate(vertex):
            new = graph.degree_bound(other, remaining)
            if new != scores[other]:
                scores[other] = new
                heappush(heap, (new, other))


def _levels(adjacent, vertices, start):
    levels, seen = [{start}], {start}
    while front := (set().union(*(adjacent[v] for v in levels[-1])) & vertices) - seen:
        levels.append(front)
        seen.update(front)
    return levels, seen


def _nested_dissection(adjacent, vertices):
    remaining = set(vertices)
    for start in sorted(vertices):
        if start not in remaining:
            continue
        levels, component = _levels(adjacent, remaining, start)
        remaining.difference_update(component)
        if len(component) <= 4:
            yield from sorted(component)
            continue
        far = min(levels[-1], key=lambda i: (len(adjacent[i] & component), i))
        levels, _ = _levels(adjacent, component, far)
        before, total = 0, len(component)
        candidates = []
        for i, level in enumerate(levels):
            after = total - before - len(level)
            if before and after and max(before, after) <= 2 * total / 3:
                candidates.append((len(level), max(before, after), i))
            before += len(level)
        if not candidates:
            yield from _fallback_order(adjacent, component)
            continue
        _, _, split = min(candidates)
        yield from _nested_dissection(adjacent, set().union(*levels[:split]))
        yield from _nested_dissection(adjacent, set().union(*levels[split + 1 :]))
        yield from _fallback_order(adjacent, levels[split])


def _fallback_order(adjacent, vertices):
    return sorted(vertices, key=lambda i: (len(adjacent[i]), i))


def _inverse_order(permutation):
    inverse = [0] * len(permutation)
    for new, old in enumerate(permutation):
        inverse[old] = new
    return inverse


def _ordering(size, rows, cols, ordering):
    if ordering == SparseOrdering.NATURAL:
        return tuple(range(size))
    graph = _graph(size, rows, cols)
    if ordering == SparseOrdering.AMD:
        return tuple(_amd(graph))
    return tuple(_nested_dissection(graph, set(range(size))))


@lru_cache(maxsize=128)
def _analyze(size, rows, cols, ordering, max_nnz):
    if max_nnz is not None and size > max_nnz:
        raise Unsupported(
            f"the factor needs at least {size} entries, max_nnz={max_nnz}. Increase max_nnz"
        )
    permutation = _ordering(size, rows, cols, ordering)
    inverse = _inverse_order(permutation)
    graph = _Elimination(_graph(size, (inverse[i] for i in rows), (inverse[j] for j in cols)))
    parent, factor_rows, factor_cols, pointers = [], [], [], [0]
    nnz = 0
    for col in range(size):
        later = sorted(graph.eliminate(col))
        nnz += len(later) + 1
        if max_nnz is None or nnz <= max_nnz:
            parent.append(later[0] if later else -1)
            factor_rows.extend((col, *later))
            factor_cols.extend((col,) * (1 + len(later)))
            pointers.append(nnz)
    if max_nnz is not None and nnz > max_nnz:
        raise Unsupported(
            f"{ordering} requires nnz(L)={nnz}, max_nnz={max_nnz}. "
            "Increase max_nnz or choose a different ordering"
        )
    return SparseAnalysis(
        permutation, tuple(parent), tuple(factor_rows), tuple(factor_cols), tuple(pointers)
    )


def analyze_sparse(a: StaticSparse) -> SparseAnalysis:
    """Analyze the symmetric union of a square static pattern using its requested ordering."""
    if a.shape[0] != a.shape[1]:
        raise Unsupported("sparse direct factorization requires a square matrix")
    return _analyze(a.size[0], a.rows, a.cols, a.ordering, a.max_nnz)


@dataclass(frozen=True)
class SparseQRAnalysis:
    """Column ordering, packed R, and a value-independent row-insertion schedule.

    Rotations mix a row of R with one input row. The augmented workspace starts
    at [0; A P], so no dense Q, design, or numerical Gram matrix is stored.
    """

    size: tuple[int, int]
    permutation: tuple[int, ...]
    parent: tuple[int, ...]
    rows: tuple[int, ...]
    cols: tuple[int, ...]
    row_ptr: tuple[int, ...]
    input_slots: tuple[int, ...]
    input_cols: tuple[int, ...]
    input_ptr: tuple[int, ...]
    rotation_rows: tuple[int, ...]
    rotation_cols: tuple[int, ...]
    rotation_ptr: tuple[int, ...]
    update_slots: tuple[int, ...]
    update_ptr: tuple[int, ...]

    @property
    def nnz(self):
        return len(self.rows)

    @property
    def rotations(self):
        return len(self.rotation_cols)

    @property
    def index_entries(self):
        """Index slots materialized by the factorization kernel."""
        return sum(
            map(
                len,
                (
                    self.input_slots,
                    self.input_cols,
                    self.input_ptr,
                    self.cols,
                    self.row_ptr,
                    self.rotation_cols,
                    self.rotation_ptr,
                    self.update_slots,
                    self.update_ptr,
                ),
            )
        )

    @property
    def workspace(self):
        """Numeric scalar slots, including output and a row of scratch storage."""
        return self.nnz + 2 * self.rotations + self.size[1]


@lru_cache(maxsize=128)
def _analyze_qr(size, rows, cols, ordering, max_nnz):
    m, n = size
    if m < n:
        raise Unsupported("sparse QR requires at least as many rows as columns")
    supports = [set() for _ in range(m)]
    for i, j in zip(rows, cols, strict=True):
        supports[i].add(j)
    # Only graph edges are formed: never an n by n numerical or boolean array.
    adjacent = [set() for _ in range(n)]
    for support in supports:
        for j in support:
            adjacent[j].update(support - {j})
    edges = tuple((i, j) for i, neighbors in enumerate(adjacent) for j in sorted(neighbors))
    analysis = _analyze(
        n, tuple(i for i, _ in edges), tuple(j for _, j in edges), ordering, max_nnz
    )
    inverse = _inverse_order(analysis.permutation)
    r_rows, r_cols = analysis.cols, analysis.rows
    positions = {pair: p for p, pair in enumerate(zip(r_rows, r_cols, strict=True))}
    inputs = [[] for _ in range(m)]
    for p, (i, j) in enumerate(zip(rows, cols, strict=True)):
        inputs[i].append((inverse[j], p))
    input_slots, input_cols, input_ptr = [], [], [0]
    rotation_rows, rotation_cols, rotation_ptr = [], [], [0]
    update_slots, update_ptr = [], [0]
    filled = [set() for _ in range(n)]
    for i, entries in enumerate(inputs):
        entries.sort()
        input_cols.extend(j for j, _ in entries)
        input_slots.extend(p for _, p in entries)
        input_ptr.append(len(input_slots))
        pending = {j for j, _ in entries}
        while pending:
            j = min(pending)
            pending.remove(j)
            pending.update(filled[j])
            filled[j].update(pending)
            rotation_rows.append(i)
            rotation_cols.append(j)
            update_slots.extend(positions[j, col] for col in (j, *sorted(pending)))
            update_ptr.append(len(update_slots))
        rotation_ptr.append(len(rotation_cols))
    return SparseQRAnalysis(
        size,
        analysis.permutation,
        analysis.parent,
        r_rows,
        r_cols,
        analysis.column_ptr,
        tuple(input_slots),
        tuple(input_cols),
        tuple(input_ptr),
        tuple(rotation_rows),
        tuple(rotation_cols),
        tuple(rotation_ptr),
        tuple(update_slots),
        tuple(update_ptr),
    )


def analyze_sparse_qr(a: StaticSparse, *, limits: Limits | None = None) -> SparseQRAnalysis:
    """Analyze a tall oriented pattern; optional Limits bound workspace entries.

    The planner also accounts for kernel workspace, index arrays and live values
    through the ordinary memory cost. ``max_nnz`` bounds the symbolic R factor.
    """
    rows, cols = _pattern(a)
    result = _analyze_qr(a.shape, rows, cols, a.ordering, a.max_nnz)
    if limits is not None and limits.max_stored_entries is not None:
        required = result.workspace + result.index_entries + 1
        if required > limits.max_stored_entries:
            raise Unsupported(
                f"sparse QR workspace needs {required} entries, "
                f"Limits.max_stored_entries={limits.max_stored_entries}"
            )
    return result
