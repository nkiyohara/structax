"""Level schedules that batch sparse recurrences with a fixed pattern.

A schedule is a static kernel option. It refers to the pattern tuples of the symbolic
analysis and stores nothing else until a backend asks for more:

* `layout` groups the columns or rows into batches. Planning reads it to price the
  work and the workspace.
* `tables` packs the indices into int32 vectors. Only a kernel that runs the schedule
  reads them, so a plan that is never executed does not allocate them.

Only a backend with `batches_elimination_levels` receives a schedule. NumPy, JAX and
sparse QR never build one.
"""

from bisect import insort
from dataclasses import dataclass
from functools import cached_property, lru_cache
from typing import NamedTuple

import numpy as np

# Split a level so that the dense fronts of one batch hold at most this many entries.
_BATCH_ENTRIES = 1 << 18

# Sign vectors that estimate the error which each pivot inherits from earlier ones.
PROBES = 16


class EliminationStep(NamedTuple):
    """Independent columns with equally many later neighbors, at one height of the tree.

    The columns are `start:stop` in schedule order and their packed factor entries
    begin at `entries`. `front` is the workspace offset of their dense fronts, or None
    for leaves, whose fronts receive no updates.
    """

    start: int
    stop: int
    neighbors: int
    entries: int
    front: int | None

    @property
    def count(self):
        return self.stop - self.start

    @property
    def size(self):
        """Entries of the square fronts of this batch."""
        return self.count * (self.neighbors + 1) ** 2


class EliminationLayout(NamedTuple):
    order: np.ndarray
    parent: np.ndarray
    steps: tuple[EliminationStep, ...]
    workspace: int


class EliminationTables(NamedTuple):
    """Packed indices in schedule order.

    `slots` takes stored factor entries to packed order and `unpack` inverts it.
    `relative` places the later neighbors of a column in the front of its parent. That
    front starts at `parent_front` and has `parent_width` rows. `rows` gives the row of
    each packed entry. `updates` counts the earlier columns that update each pivot and the
    low `PROBES` bits of `signs` are its random signs, both in column order.
    """

    columns: np.ndarray
    slots: np.ndarray
    unpack: np.ndarray
    relative: np.ndarray
    parent_front: np.ndarray
    parent_width: np.ndarray
    rows: np.ndarray
    updates: np.ndarray
    signs: np.ndarray


def _pack(largest, *vectors):
    """Use int32 unless positions up to `largest` need more."""
    dtype = np.int32 if largest <= np.iinfo(np.int32).max else np.int64
    return tuple(v.astype(dtype) for v in vectors)


class _Blocks:
    """First-fit offsets for blocks whose lifetimes are known in advance."""

    def __init__(self):
        self.free: list[tuple[int, int]] = []
        self.size = 0

    def take(self, size):
        for i, (offset, available) in enumerate(self.free):
            if available >= size:
                if available == size:
                    del self.free[i]
                else:
                    self.free[i] = (offset + size, available - size)
                return offset
        # Grow in place when the last free block touches the end.
        offset = self.size
        if self.free and sum(self.free[-1]) == self.size:
            offset = self.free.pop()[0]
        self.size = offset + size
        return offset

    def release(self, offset, size):
        insort(self.free, (offset, size))
        i = self.free.index((offset, size))
        if i + 1 < len(self.free) and offset + size == self.free[i + 1][0]:
            size += self.free.pop(i + 1)[1]
            self.free[i] = (offset, size)
        if i and sum(self.free[i - 1]) == offset:
            self.free[i - 1] = (self.free[i - 1][0], self.free[i - 1][1] + size)
            del self.free[i]


@dataclass(frozen=True, repr=False)
class EliminationLevels:
    """The elimination tree of a filled lower pattern, batched by height.

    `rows` lists every column's diagonal and later neighbors in increasing order and
    `ptr` the start of each column. The later neighbors must form a clique, as they do
    after symbolic elimination. Then the neighbors of a column after its parent are
    neighbors of the parent, so one relative position per factor entry locates every
    update. A table of updated entries would need Σ dⱼ(dⱼ + 1)/2 of them.
    """

    rows: tuple[int, ...]
    ptr: tuple[int, ...]

    def __repr__(self):
        return f"EliminationLevels(n={self.n}, nnz={len(self.rows)})"

    @cached_property
    def _hash(self):
        return hash((self.rows, self.ptr))

    def __hash__(self):
        return self._hash

    @property
    def n(self):
        return len(self.ptr) - 1

    @cached_property
    def layout(self) -> EliminationLayout:
        """Batches, the parent of each column and the reused front workspace."""
        n, rows, ptr = self.n, self.rows, self.ptr
        parent = [rows[a + 1] if b - a > 1 else -1 for a, b in zip(ptr, ptr[1:])]
        height = [0] * n
        # The level at which a front receives its first update.
        opened = [n] * n
        for j, p in enumerate(parent):
            if p >= 0:
                height[p] = max(height[p], height[j] + 1)
                opened[p] = min(opened[p], height[j])
        widths = np.diff(np.asarray(ptr, dtype=np.int64))
        levels = np.asarray(height, dtype=np.int64)
        order = np.lexsort((widths, levels))
        groups: list[tuple[int, int, int]] = []
        if n:
            keys = np.stack((levels[order], widths[order]), axis=1)
            edges = np.flatnonzero(np.any(keys[1:] != keys[:-1], axis=1)) + 1
            for start, stop in zip((0, *edges.tolist()), (*edges.tolist(), n)):
                width = int(widths[order[start]])
                batch = max(1, _BATCH_ENTRIES // width**2)
                groups.extend((a, min(a + batch, stop), width) for a in range(start, stop, batch))

        # A front opens at its first update and closes once its own columns are
        # eliminated. Selected inversion runs the levels backwards, where the same
        # interval covers the write of the front and its last read.
        births: dict[int, list[int]] = {}
        deaths: dict[int, list[int]] = {}
        for g, (start, stop, width) in enumerate(groups):
            level = int(levels[order[start]])
            if level:
                births.setdefault(min(opened[j] for j in order[start:stop]), []).append(g)
                deaths.setdefault(level, []).append(g)
        blocks, fronts = _Blocks(), {}
        for level in sorted({*births, *deaths}):
            for g in births.get(level, ()):
                start, stop, width = groups[g]
                fronts[g] = blocks.take((stop - start) * width**2)
            for g in deaths.get(level, ()):
                start, stop, width = groups[g]
                blocks.release(fronts[g], (stop - start) * width**2)

        steps, entries = [], 0
        for g, (start, stop, width) in enumerate(groups):
            steps.append(EliminationStep(start, stop, width - 1, entries, fronts.get(g)))
            entries += (stop - start) * width
        return EliminationLayout(
            order, np.asarray(parent, dtype=np.int64), tuple(steps), blocks.size
        )

    @cached_property
    def tables(self) -> EliminationTables:
        """Pack the indices. Built on the first execution and then shared."""
        order, parent, steps, workspace = self.layout
        n = self.n
        rows = np.asarray(self.rows, dtype=np.int64)
        ptr = np.asarray(self.ptr, dtype=np.int64)
        widths = np.diff(ptr)
        # Slot p of column j moves by the shift of its column.
        packed_start = np.empty(n, dtype=np.int64)
        packed_start[order] = np.cumsum(widths[order]) - widths[order]
        unpack = np.arange(len(rows)) + np.repeat(packed_start - ptr[:-1], widths)
        slots = np.empty_like(unpack)
        slots[unpack] = np.arange(len(rows))

        front, front_width = np.zeros(n, dtype=np.int64), widths
        for step in steps:
            if step.front is not None:
                front[order[step.start : step.stop]] = (
                    step.front + np.arange(step.count) * (step.neighbors + 1) ** 2
                )

        # Column-major keys are sorted, so one search finds a row in its parent.
        columns = np.repeat(np.arange(n), widths)
        later = slots[rows[slots] != columns[slots]]
        target = parent[columns[later]]
        wanted = target * n + rows[later]
        keys = columns * n + rows
        position = np.searchsorted(keys, wanted)
        if not np.array_equal(keys[np.minimum(position, len(keys) - 1)], wanted):
            raise ValueError("A level schedule needs the filled pattern of a factor")
        safe = np.maximum(parent[order], 0)
        relative = position - ptr[target]
        return EliminationTables(
            *_pack(
                max(workspace, len(rows)),
                order,
                slots,
                unpack,
                relative,
                front[safe],
                front_width[safe],
                rows[slots],
                np.bincount(rows, minlength=n) - 1,
                np.random.default_rng(0).integers(0, 1 << PROBES, n),
            )
        )

    @property
    def materialized(self):
        """Whether an execution has allocated the packed tables."""
        return "tables" in vars(self)

    @property
    def index_entries(self):
        """Entries of the packed tables, known without building them."""
        return 4 * len(self.rows) + 4 * self.n

    @property
    def batch_entries(self):
        """Entries of the largest batch of fronts."""
        return max((step.size for step in self.layout.steps), default=0)

    def workspace(self, *, fronts=1):
        """Scalar slots for the tables, `fronts` stacks and the temporaries of a batch.

        A batch holds its updates and their positions in addition to the stacks.
        """
        return self.index_entries + fronts * self.layout.workspace + 2 * self.batch_entries

    @property
    def pivot_entries(self):
        """Scalar slots for the error bound of the pivots, after the fronts are released."""
        largest = max((step.count * step.neighbors for step in self.layout.steps), default=0)
        return len(self.rows) + PROBES * (self.n + largest)

    @property
    def front_entries(self):
        """Σ (dⱼ + 1)², the entries visited by one sweep over the fronts."""
        return sum(step.size for step in self.layout.steps)


class SubstitutionStep(NamedTuple):
    """Unknowns `start:stop` in schedule order and their entries `first:last`."""

    start: int
    stop: int
    first: int
    last: int


class SubstitutionTables(NamedTuple):
    """`order` lists the unknowns by level and `restore` inverts it. `slots` takes the
    stored entries to the same order, `sources` and `targets` give their positions."""

    order: np.ndarray
    restore: np.ndarray
    slots: np.ndarray
    sources: np.ndarray
    targets: np.ndarray


@dataclass(frozen=True, repr=False)
class SubstitutionLevels:
    """Rows of a triangular solve batched by their longest chain of dependencies.

    `cols` lists the off-diagonal columns of each row and `ptr` the start of each row.
    The pattern need not be a filled factor.
    """

    cols: tuple[int, ...]
    ptr: tuple[int, ...]
    lower: bool

    def __repr__(self):
        return f"SubstitutionLevels(n={self.n}, nnz={len(self.cols)}, lower={self.lower})"

    @cached_property
    def _hash(self):
        return hash((self.cols, self.ptr, self.lower))

    def __hash__(self):
        return self._hash

    @property
    def n(self):
        return len(self.ptr) - 1

    @cached_property
    def layout(self) -> tuple[np.ndarray, tuple[SubstitutionStep, ...]]:
        n, cols, ptr = self.n, self.cols, self.ptr
        level = [0] * n
        for i in range(n) if self.lower else range(n - 1, -1, -1):
            level[i] = 1 + max((level[j] for j in cols[ptr[i] : ptr[i + 1]]), default=-1)
        depth = np.asarray(level, dtype=np.int64)
        order = np.argsort(depth, kind="stable")
        counts = np.diff(np.asarray(ptr, dtype=np.int64))[order]
        entries = np.concatenate(([0], np.cumsum(counts)))
        edges = (np.flatnonzero(np.diff(depth[order])) + 1).tolist() if n else []
        steps = tuple(
            SubstitutionStep(start, stop, int(entries[start]), int(entries[stop]))
            for start, stop in zip((0, *edges), (*edges, n))
            if stop > start
        )
        return order, steps

    @cached_property
    def tables(self) -> SubstitutionTables:
        """Pack the indices. Built on the first execution and then shared."""
        order, _ = self.layout
        ptr = np.asarray(self.ptr, dtype=np.int64)
        counts = np.diff(ptr)[order]
        restore = np.empty_like(order)
        restore[order] = np.arange(self.n)
        packed_start = np.cumsum(counts) - counts
        slots = np.arange(len(self.cols)) + np.repeat(ptr[:-1][order] - packed_start, counts)
        sources = restore[np.asarray(self.cols, dtype=np.int64)[slots]]
        targets = np.repeat(np.arange(self.n), counts)
        return SubstitutionTables(
            *_pack(max(self.n, len(self.cols)), order, restore, slots, sources, targets)
        )

    @property
    def materialized(self):
        """Whether an execution has allocated the packed tables."""
        return "tables" in vars(self)

    @property
    def index_entries(self):
        """Entries of the packed tables, known without building them."""
        return 3 * len(self.cols) + 2 * self.n


@lru_cache(maxsize=128)
def elimination_levels(rows, ptr) -> EliminationLevels:
    """Share one schedule between the factor and selected inversion of a pattern."""
    return EliminationLevels(rows, ptr)


@lru_cache(maxsize=128)
def substitution_levels(cols, ptr, lower) -> SubstitutionLevels:
    """Share one schedule between repeated solves with a pattern."""
    return SubstitutionLevels(cols, ptr, lower)


__all__ = [
    "EliminationLevels",
    "SubstitutionLevels",
    "elimination_levels",
    "substitution_levels",
]
