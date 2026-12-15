"""Declarations for sparse recurrences with fixed symbolic analysis."""

from math import prod

from .... import kernels as k
from ....kernels.library import Kernels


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


@k.kernel(
    result=lambda values, rows, ptr, upper, *, kind, work, depth: (
        (values.shape, values.dtype),
        (upper.shape, upper.dtype),
        ((), "bool"),
    ),
    flops=lambda values, rows, ptr, upper, *, kind, work, depth: (
        8 * values.shape[0] + (8 + 3 * depth) * work * (2 if kind == "lu" else 1)
    ),
    memory=lambda values, rows, ptr, upper, **_: 2 * (values.shape[0] + upper.shape[0]) + 1,
    kind="factorization",
)
def _sparse_eliminate(values, rows, ptr, upper, *, kind, work, depth):
    """Eliminate inside a filled CSC envelope, with a transposed upper half for LU."""


@k.kernel(
    result=lambda values, vector, *indices, **_: ((vector.shape, vector.dtype), ((), "bool")),
    flops=lambda values, vector, *indices, **_: (
        4 * prod(vector.shape) + (3 * prod(vector.shape[1:]) + 2) * values.shape[0]
    ),
    memory=lambda values, vector, *indices, **_: 2 * prod(vector.shape) + 1,
)
def _sparse_substitute(
    values, vector, rows, cols, ptr, pivots, reverse_slots, reverse_ptr, *, lower, unit
):
    """Forward or backward substitution over packed sparse rows."""


@k.kernel(
    result=lambda lower, upper, rows, ptr, *, kind, unit, work, depth: (
        (lower.shape, lower.dtype),
        ((lower.shape[0] if kind == "lu" else 0,), lower.dtype),
    ),
    flops=lambda lower, upper, rows, ptr, *, kind, unit, work, depth: (
        (16 + 6 * depth) * work * (2 if kind == "lu" else 1) + 8 * lower.shape[0]
    ),
)
def _sparse_selected(lower, upper, rows, ptr, *, kind, unit, work, depth):
    """Compute inverse entries on the filled factor pattern in reverse order."""


def _selected_variation_result(lower, upper, inverse, below, above, rows, ptr, **_):
    return (below.shape, below.dtype), (above.shape, above.dtype)


def _selected_variation_work(lower, upper, inverse, below, above, rows, ptr, *, work, depth, **_):
    # Both sweeps visit every pair of later neighbors once, as elimination does.
    return (40 + 8 * depth) * work + 16 * lower.shape[0]


def _selected_variation_memory(lower, upper, inverse, below, above, rows, ptr, **_):
    return 4 * below.shape[0]


@k.kernel(
    result=_selected_variation_result,
    flops=_selected_variation_work,
    memory=_selected_variation_memory,
)
def _sparse_selected_tangent(
    lower, upper, inverse, below, above, rows, ptr, *, kind, unit, work, depth
):
    """Linearize Hermitian elimination and selected inversion on the filled pattern."""


@k.kernel(
    result=_selected_variation_result,
    flops=_selected_variation_work,
    memory=_selected_variation_memory,
)
def _sparse_selected_adjoint(
    lower, upper, inverse, below, above, rows, ptr, *, kind, unit, work, depth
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
