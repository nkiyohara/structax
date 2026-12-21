"""Bordered matrices [[A, Cᴴ], [C, 0]] whose leading block may be singular.

Block elimination through A needs A⁻¹. Here A only has to be positive definite on the
kernel of C, as for a precision or an elliptic operator with a null space that the
constraint removes.

A block D in place of the zero is not a constraint. There E anchors A at coordinates, and
[[A, B], [C, D]] is the Schur complement of I in

    [[G, B, E], [C, D, 0], [Eᴴ, 0, I]],    G = A + E Eᴴ,

whose elimination through G only needs a positive definite G. Nothing is assumed about D,
which may be stored and zero."""

from typing import Any, NamedTuple, cast

from ... import checks, kernels
from ...calculus.blocks import bordered_semidefinite_parts, bordered_update_parts
from ...calculus.grounded import anchor_at_coordinates
from ...ir import ask, guard, require
from ...operators import Block, Inverse, Operator, dense, pinv
from ...queries import (
    Apply,
    LogAbsDet,
    SLogDet,
    apply,
    constrained_solve,
    dense_entries,
    diagonal,
    log_pdet,
    logabsdet,
    logdet,
    restricted_logdet,
    slogdet,
    solve,
    working_precision,
)
from ...rules.core import reduction
from ...rules.forwarding import as_original

Array = Any

_REFERENCE = "M. Benzi, G. H. Golub and J. Liesen, Acta Numerica 14 (2005), 1–137, §3"


@reduction(
    Apply,
    batchable=True,
    where=lambda a: bordered_semidefinite_parts(a.operand) is not None,
    proof="Structax.Constrained.bordered_solution",
    reference=_REFERENCE,
)
def solve_bordered_semidefinite(a: Inverse, vector: Array) -> Array:
    """For [[A, Cᴴ], [C, 0]] [x; λ] = [b; d], x minimizes ½ xᴴ A x − Re bᴴ x over
    C x = d, and then λ = C⁺ᴴ (b − A x)."""
    leading, lower = cast(tuple, bordered_semidefinite_parts(a.operand))
    n = int(leading.shape[0])
    b, d = vector[:n], vector[n:]
    x = ask(constrained_solve(leading, b, constraints=lower, values=d), per_column=True)
    force = b - ask(apply(leading, x), per_column=True)
    rows = int(lower.shape[0])
    multiplier = ask(apply(pinv(lower, rank=rows).H, force), per_column=True)
    _, dtype = apply(a, vector).output_spec(frozenset())
    return kernels.concatenate((as_original(x, dtype), as_original(multiplier, dtype)))


def _magnitude(a, dtype):
    leading, lower = cast(tuple, bordered_semidefinite_parts(a))
    rows = int(lower.shape[0])
    inner = ask(restricted_logdet(leading, constraints=lower))
    return as_original(inner + ask(log_pdet(lower, rank=rows)), dtype), rows


@reduction(
    LogAbsDet,
    where=lambda a: bordered_semidefinite_parts(a) is not None,
    proof="Structax.Constrained.bordered_det",
    reference=_REFERENCE,
)
def logabsdet_bordered_semidefinite(a: Block) -> Array:
    """log |det [[A, Cᴴ], [C, 0]]| = log det(Zᴴ A Z) + log det(C Cᴴ)."""
    return _magnitude(a, logabsdet(a).output_spec(frozenset())[1])[0]


@reduction(
    SLogDet,
    where=lambda a: bordered_semidefinite_parts(a) is not None,
    proof="Structax.Constrained.bordered_det",
    reference=_REFERENCE,
)
def slogdet_bordered_semidefinite(a: Block) -> tuple[Array, Array]:
    """det [[A, Cᴴ], [C, 0]] = (−1)ʳ det(Zᴴ A Z) det(C Cᴴ) for C with r rows."""
    (_, sign), (_, log) = slogdet(a).output_spec(frozenset())
    magnitude, rows = _magnitude(a, log)
    phase = kernels.ones((), dtype=sign) * (-1 if rows % 2 else 1)
    # The sign is only known while A is positive definite on the kernel of C.
    return guard(phase, *magnitude.guards), magnitude


class _Eliminated(NamedTuple):
    """G, G⁻¹ U for U = [B, E], V = [C; Eᴴ], and the complement T = (D ⊕ I) − V G⁻¹ U with
    the singular value decomposition of its scaled entries Tᵢⱼ / (rowsᵢ columnsⱼ)."""

    ground: Operator
    solved: Array
    left: Array
    complement: Array
    rows: Array
    columns: Array
    factors: tuple[Array, Array, Array]


def _is_update(a):
    return bordered_update_parts(a) is not None and bordered_semidefinite_parts(a) is None


def _eliminate(a):
    leading, upper, lower, last = cast(tuple, bordered_update_parts(a))
    m, dtype = int(lower.shape[0]), working_precision(a)
    b, c, d = (kernels.astype(ask(dense_entries(p)), dtype=dtype) for p in (upper, lower, last))
    lengths = kernels.sqrt(kernels.sum_squares(c.conj().T))
    # No null vector of A is orthogonal to the rows of C when the matrix is invertible.
    frame = c.conj().T / kernels.where(lengths > 0, lengths, 1)
    ground, anchors, _, statuses = anchor_at_coordinates(leading, frame)
    anchors = kernels.astype(anchors, dtype=dtype)
    right = kernels.concatenate((b, anchors), axis=1)
    left = kernels.concatenate((c, anchors.conj().T))
    solved = cast(Array, ask(solve(ground, kernels.concatenate((right, left.conj().T), axis=1))))
    zero, eye = kernels.zeros((m, m), dtype=dtype), kernels.eye(n=m, dtype=dtype)
    above, below = (kernels.concatenate(row, axis=1) for row in ((d, zero), (zero, eye)))
    padded = kernels.concatenate((above, below))
    complement = padded - kernels.matmul(left, solved[:, : 2 * m])

    # |vᴴ G⁻¹ u|² ≤ (vᴴ G⁻¹ v) (uᴴ G⁻¹ u) bounds the terms of each entry by one after scaling.
    # A rounding error δ √(Gᵢᵢ Gⱼⱼ) of G moves an entry by at most δ √(growth · growth).
    weights = kernels.sqrt(kernels.real(ask(diagonal(ground))))[:, None]

    def size(frame, image):
        squares = kernels.real(kernels.sum(kernels.conj(frame) * image, axis=0))
        squares = squares + kernels.abs(kernels.diagonal(padded))
        scale = kernels.sqrt(kernels.where(squares > 0, squares, 1))
        return scale, kernels.sum(kernels.sum_squares(weights * image / scale))

    rows, left_growth = size(left.conj().T, solved[:, 2 * m :])
    columns, right_growth = size(right, solved[:, : 2 * m])
    u, spread, vh = kernels.svd(complement / (rows[:, None] * columns[None, :]))
    # A complement that is zero leaves only rounding of those terms, so its own largest
    # singular value is no scale for the others.
    terms = checks.pivot_tolerance(a.shape[0], spread.dtype) * kernels.maximum(
        kernels.max(spread), 1
    )
    unit = checks.pivot_tolerance(1, spread.dtype, c=1.0)
    resolved = spread > terms + unit * kernels.sqrt(left_growth) * kernels.sqrt(right_growth)
    spread = guard(kernels.where(resolved, spread, 1), *statuses, require(kernels.all(resolved)))
    return _Eliminated(ground, solved[:, : 2 * m], left, complement, rows, columns, (u, spread, vh))


@reduction(
    Apply,
    batchable=True,
    where=lambda a: _is_update(a.operand),
    proof="Structax.Constrained.anchored_solution",
    reference=_REFERENCE,
)
def solve_bordered_update(a: Inverse, vector: Array) -> Array:
    """For [[A, B], [C, D]] [x; y] = [b; d] with U = [B, E], V = [C; Eᴴ] and G = A + E Eᴴ,
    solve ((D ⊕ I) − V G⁻¹ U) [y; w] = [d; 0] − V G⁻¹ b and x = G⁻¹ (b − U [y; w])."""
    parts = _eliminate(a.operand)
    m = int(parts.left.shape[0]) // 2
    n = int(a.shape[0]) - m
    u, spread, vh = parts.factors

    def act(rhs):
        image = ask(solve(parts.ground, rhs[:n]), per_column=True)
        zeros = kernels.zeros((m, *rhs.shape[1:]), dtype=rhs.dtype)
        target = kernels.concatenate((rhs[n:], zeros)) - kernels.matmul(parts.left, image)
        rows, values, columns = (
            v if rhs.ndim == 1 else v[:, None] for v in (parts.rows, spread, parts.columns)
        )
        small = kernels.matmul(u.conj().T, target / rows) / values
        small = kernels.matmul(vh.conj().T, small) / columns
        return kernels.concatenate((image - kernels.matmul(parts.solved, small), small[:m]))

    z = act(vector)
    # One refinement step removes the rounding that the anchors amplified.
    z = z + act(vector - ask(apply(a.operand, z), per_column=True))
    return as_original(z, apply(a, vector).output_spec(frozenset())[1])


def _update_magnitude(parts):
    """log det G + log |det T|, where det G > 0."""
    scales = kernels.sum(kernels.log(parts.rows)) + kernels.sum(kernels.log(parts.columns))
    return ask(logdet(parts.ground)) + scales + kernels.sum(kernels.log(parts.factors[1]))


@reduction(
    LogAbsDet,
    where=_is_update,
    proof="Structax.Constrained.anchored_det",
    reference=_REFERENCE,
)
def logabsdet_bordered_update(a: Block) -> Array:
    """det [[A, B], [C, D]] = det G · det((D ⊕ I) − V G⁻¹ U) for U = [B, E], V = [C; Eᴴ]
    and G = A + E Eᴴ."""
    return as_original(_update_magnitude(_eliminate(a)), logabsdet(a).output_spec(frozenset())[1])


@reduction(
    SLogDet,
    where=_is_update,
    proof="Structax.Constrained.anchored_det",
    reference=_REFERENCE,
)
def slogdet_bordered_update(a: Block) -> tuple[Array, Array]:
    """det [[A, B], [C, D]] = det G · det((D ⊕ I) − V G⁻¹ U) for U = [B, E], V = [C; Eᴴ]
    and G = A + E Eᴴ, where det G > 0."""
    (_, sign), (_, log) = slogdet(a).output_spec(frozenset())
    parts = _eliminate(a)
    phase, _ = cast(tuple[Array, Array], ask(slogdet(dense(parts.complement))))
    magnitude = as_original(_update_magnitude(parts), log)
    return guard(as_original(phase, sign), *magnitude.guards), magnitude


RULES = (
    solve_bordered_semidefinite,
    logabsdet_bordered_semidefinite,
    slogdet_bordered_semidefinite,
    solve_bordered_update,
    logabsdet_bordered_update,
    slogdet_bordered_update,
)
