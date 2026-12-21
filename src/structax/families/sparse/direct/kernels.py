"""Declarations for sparse recurrences with fixed symbolic analysis."""

from math import prod

from .... import kernels as k
from ....backends.sparse_schedule import elimination_levels, substitution_levels
from ....kernels.declare import target_backend
from ....kernels.library import Kernels

# Estimates for level-batched kernels, in the multiply-add units of the elementwise
# class. `benchmarks/sparse_levels.py` fits them to measured sweeps on one CPU thread.
_ELIMINATION_FLOPS = 17
_SELECTION_FLOPS = 8
_VARIATION_FLOPS = 32
_ELIMINATION_DISPATCHES = 80
_LU_DISPATCHES = 126
_SELECTION_DISPATCHES = 30
_VARIATION_DISPATCHES = 80
_SUBSTITUTION_DISPATCHES = 4


@k.kernel(
    result=lambda like, *, positions: ((len(positions),), "index"),
    flops=lambda like, *, positions: 0,
)
def _sparse_indices(like, *, positions):
    """Load one vector of static sparse indices."""


def _indices(positions, like):
    if all(i == p for i, p in enumerate(positions)):
        return k.arange(like, n=len(positions))
    return _sparse_indices(like, positions=tuple(positions))


def _elimination_indices(rows, ptr, like):
    """The row and pointer vectors of a filled pattern, and the options that go with them.

    A backend that batches elimination levels reads its indices from a static schedule.
    It receives empty vectors, so neither form pays for the other.
    """
    if target_backend(like).batches_elimination_levels:
        return _indices((), like), _indices((), like), {"schedule": elimination_levels(rows, ptr)}
    return _indices(rows, like), _indices(ptr, like), {}


def _substitution_indices(rows, cols, ptr, reverse_slots, reverse_ptr, like, *, lower):
    """The index vectors of a triangular solve, or empty ones and a level schedule."""
    vectors = rows, cols, ptr, reverse_slots, reverse_ptr
    options = {}
    if target_backend(like).batches_elimination_levels:
        options = {"schedule": substitution_levels(cols, ptr, lower)}
        vectors = ((),) * 5
    return tuple(_indices(v, like) for v in vectors), options


def _schedule_entries(schedule, *, fronts=1):
    return 0 if schedule is None else schedule.workspace(fronts=fronts)


def _level_depth(dispatches, schedule, *, default=1):
    """Array operations issued in sequence. A scalar recurrence runs as one operation."""
    return default if schedule is None else dispatches * len(schedule.layout.steps)


def _elimination_flops(values, rows, ptr, upper, *, kind, work, depth, schedule=None):
    if schedule is None:
        # Equilibration and local roundoff, then one congruence per unit factor.
        sides = 2 if kind == "lu" else 1
        return sides * (32 * values.shape[0] + (26 + 6 * depth) * work)
    # The pivot test sweeps over the fronts once more for each factor.
    sweeps = 3 if kind == "lu" else 2
    return _ELIMINATION_FLOPS * sweeps * schedule.front_entries + 60 * (
        values.shape[0] + upper.shape[0]
    )


@k.kernel(
    version=2,
    result=lambda values, rows, ptr, upper, **_: (
        (values.shape, values.dtype),
        (upper.shape, upper.dtype),
        ((), "bool"),
    ),
    flops=_elimination_flops,
    memory=lambda values, rows, ptr, upper, *, kind, work, depth, schedule=None: (
        2 * (values.shape[0] + upper.shape[0])
        + 1
        + (
            2 * values.shape[0] + 6 * (ptr.shape[0] - 1)
            if schedule is None
            else schedule.workspace() + schedule.pivot_entries
        )
    ),
    depth=lambda values, rows, ptr, upper, *, kind, work, depth, schedule=None: _level_depth(
        _LU_DISPATCHES if kind == "lu" else _ELIMINATION_DISPATCHES, schedule
    ),
    kind="factorization",
)
def _sparse_eliminate(values, rows, ptr, upper, *, kind, work, depth, schedule=None):
    """Eliminate inside a filled CSC envelope, with a transposed upper half for LU."""


@k.kernel(
    result=lambda values, vector, *indices, **_: ((vector.shape, vector.dtype), ((), "bool")),
    flops=lambda values, vector, *indices, **_: (
        4 * prod(vector.shape) + (3 * prod(vector.shape[1:]) + 2) * values.shape[0]
    ),
    memory=lambda values, vector, *indices, lower, unit, schedule=None: (
        2 * prod(vector.shape) + 1 + (0 if schedule is None else schedule.index_entries)
    ),
    depth=lambda values, vector, *indices, lower, unit, schedule=None: (
        1 if schedule is None else _SUBSTITUTION_DISPATCHES * len(schedule.layout[1])
    ),
)
def _sparse_substitute(
    values,
    vector,
    rows,
    cols,
    ptr,
    pivots,
    reverse_slots,
    reverse_ptr,
    *,
    lower,
    unit,
    schedule=None,
):
    """Forward or backward substitution over packed sparse rows."""


def _selected_flops(lower, upper, rows, ptr, *, kind, unit, work, depth, schedule=None):
    if schedule is None:
        return (16 + 6 * depth) * work * (2 if kind == "lu" else 1) + 8 * lower.shape[0]
    return _SELECTION_FLOPS * schedule.front_entries + 8 * (lower.shape[0] + upper.shape[0])


@k.kernel(
    result=lambda lower, upper, rows, ptr, *, kind, **_: (
        (lower.shape, lower.dtype),
        ((lower.shape[0] if kind == "lu" else 0,), lower.dtype),
    ),
    flops=_selected_flops,
    memory=lambda lower, upper, rows, ptr, *, kind, unit, work, depth, schedule=None: (
        lower.shape[0] * (2 if kind == "lu" else 1) + _schedule_entries(schedule)
    ),
    depth=lambda lower, upper, rows, ptr, *, kind, unit, work, depth, schedule=None: _level_depth(
        _SELECTION_DISPATCHES, schedule, default=int(lower.shape[0] != 0)
    ),
)
def _sparse_selected(lower, upper, rows, ptr, *, kind, unit, work, depth, schedule=None):
    """Compute inverse entries on the filled factor pattern in reverse order."""


def _selected_variation_result(lower, upper, inverse, below, above, rows, ptr, **_):
    return (below.shape, below.dtype), (above.shape, above.dtype)


def _selected_variation_work(
    lower, upper, inverse, below, above, rows, ptr, *, work, depth, schedule=None, **_
):
    # Both sweeps visit every pair of later neighbors once, as elimination does.
    if schedule is None:
        return (40 + 8 * depth) * work + 16 * lower.shape[0]
    return _VARIATION_FLOPS * schedule.front_entries + 16 * lower.shape[0]


def _selected_variation_memory(
    lower, upper, inverse, below, above, rows, ptr, *, schedule=None, **_
):
    return 4 * below.shape[0] + _schedule_entries(schedule, fronts=2)


def _selected_variation_depth(
    lower, upper, inverse, below, above, rows, ptr, *, schedule=None, **_
):
    return _level_depth(_VARIATION_DISPATCHES, schedule, default=int(lower.shape[0] != 0))


@k.kernel(
    result=_selected_variation_result,
    flops=_selected_variation_work,
    memory=_selected_variation_memory,
    depth=_selected_variation_depth,
)
def _sparse_selected_tangent(
    lower, upper, inverse, below, above, rows, ptr, *, kind, unit, work, depth, schedule=None
):
    """Linearize Hermitian elimination and selected inversion on the filled pattern."""


@k.kernel(
    result=_selected_variation_result,
    flops=_selected_variation_work,
    memory=_selected_variation_memory,
    depth=_selected_variation_depth,
)
def _sparse_selected_adjoint(
    lower, upper, inverse, below, above, rows, ptr, *, kind, unit, work, depth, schedule=None
):
    """Transpose the linearized elimination and selected inversion on the filled pattern."""


@k.kernel(
    result=lambda values, w, alpha, rows, ptr, touched, **_: (
        (values.shape, values.dtype),
        ((), "bool"),
    ),
    flops=lambda values, w, alpha, rows, ptr, touched, *, entries: (
        16 * touched.shape[0] * w.shape[1] ** 2 + (12 * w.shape[1] + 8) * entries
    ),
    memory=lambda values, w, alpha, rows, ptr, touched, **_: (
        values.shape[0] + prod(w.shape) + 3 * w.shape[1] ** 2
    ),
    kind="factorization",
)
def _sparse_update(values, w, alpha, rows, ptr, touched, *, entries):
    """Propagate a rank-k modification through one traversal of the affected columns."""


@k.kernel(
    result=lambda values, *, analysis: (
        ((analysis.nnz,), values.dtype),
        ((analysis.rotations,), values.dtype),
        ((analysis.rotations,), values.dtype),
        ((), "bool"),
    ),
    flops=lambda values, *, analysis: 30 * analysis.rotations + 12 * len(analysis.update_slots),
    memory=lambda values, *, analysis: analysis.workspace + analysis.index_entries + 1,
    kind="factorization",
)
def _sparse_qr_factor(values, *, analysis):
    """Insert sparse rows by unitary rotations into a statically packed R."""


@k.kernel(
    result=lambda cosine, sine, vector, *, analysis, adjoint: (
        (analysis.size[1] if adjoint else analysis.size[0], *vector.shape[1:]),
        vector.dtype,
    ),
    flops=lambda cosine, sine, vector, *, analysis, adjoint: (
        12 * analysis.rotations * prod(vector.shape[1:])
    ),
    memory=lambda cosine, sine, vector, *, analysis, adjoint: (
        sum(analysis.size) * prod(vector.shape[1:]) + 2 * analysis.rotations
    ),
)
def _sparse_qr_apply(cosine, sine, vector, *, analysis, adjoint):
    """Apply the thin Q or Qᴴ directly from saved unitary rotations."""


KERNELS = Kernels(
    _sparse_indices,
    _sparse_eliminate,
    _sparse_substitute,
    _sparse_selected,
    _sparse_selected_tangent,
    _sparse_selected_adjoint,
    _sparse_update,
    _sparse_qr_factor,
    _sparse_qr_apply,
)
