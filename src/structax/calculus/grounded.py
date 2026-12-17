"""Anchoring a singular positive semidefinite matrix at a few of its coordinates.

For E with r scaled coordinate columns, G = A + E Eᴴ is positive definite when no null
vector of A vanishes on those coordinates. G keeps the band or sparsity pattern of A, and
the caller takes E out again with a matrix of order r."""

from typing import Any, NamedTuple

import numpy as np

from .. import checks, kernels
from ..ir import ask, require
from ..operators import BlockDiagonal, Operator, block_diag, dense, diag, inv
from ..properties import assume, invertible, positive_definite
from ..queries import dense_entries, diagonal, solve, working_precision
from ..rules.core import properties_of
from .structured import combine_terms, homogeneous_leaf_sum
from .symmetry import assembled_leaf, hermitian_statuses
from .update_parts import lowrank_base, lowrank_choices

Array = Any


class Anchored(NamedTuple):
    """G = A + E Eᴴ, the n × r array E, its squared size, and the checks of G and A."""

    ground: Operator
    anchors: Array
    scale: Array
    statuses: tuple[Array, ...]


def _independent_rows(y, count):
    """Greedy pivots: each is the longest row of y after removing the earlier ones."""
    rows = []
    for _ in range(count):
        lengths = kernels.sum_squares(y.T)
        index = kernels.argsort(lengths)[-1:]
        rows.append(index)
        row, length = kernels.gather(y, index), kernels.gather(lengths, index)
        along = kernels.matmul(y, row.conj().T) / kernels.where(length > 0, length, 1)
        y = y - kernels.matmul(along, row)
    return kernels.concatenate(tuple(rows))


def _anchorable(a):
    """A in a form whose sum with a few diagonal weights can be factorized.

    A narrow product such as Dᴴ W D would be read as an update of those weights, which
    are singular on their own. It is formed first, within the limits.
    """
    n = int(a.shape[0])
    anchored = a + diag(kernels.zeros((n,), dtype=working_precision(a)))
    if all(
        invertible in properties_of(lowrank_base(anchored, c)) for _, c in lowrank_choices(anchored)
    ):
        return a
    return dense(ask(dense_entries(a)))


def _anchor(a, weights):
    """A + diag(w) in the form that its factorization uses: block by block, and as one
    stored leaf where A is a band or has a static pattern. The selected entries of its
    inverse are then available, and the planner has no equivalent sums to compare."""
    if isinstance(a, BlockDiagonal):
        ends = np.cumsum([int(b.shape[0]) for b in a.blocks]).tolist()
        starts = (0, *ends[:-1])
        parts = (_anchor(b, weights[i:j]) for b, i, j in zip(a.blocks, starts, ends, strict=True))
        return assume(block_diag(*parts), positive_definite)
    ground = assume(a + diag(weights), positive_definite)
    if homogeneous_leaf_sum(ground):
        return combine_terms.body(ground)
    return assembled_leaf(ground) or ground


def _resolved(ground):
    """Whether G is numerically positive definite, for a G with a Cholesky factor.

    Let D = diag G. The entries Gᵢᵢ (G⁻¹)ᵢᵢ are the diagonal of the inverse of
    D^(−1/2) G D^(−1/2), so the largest one is at most the reciprocal of its smallest
    eigenvalue and at least that divided by n. The factorization itself is accurate to
    n ε on this scale, so a rounded zero pivot cannot pass. A band or a sparse factor
    gives these entries without the rest of the inverse.
    """
    entries = kernels.real(ask(diagonal(ground)))
    growth = entries * kernels.real(ask(diagonal(inv(ground))))
    tolerance = checks.pivot_tolerance(ground.shape[0], growth.dtype)
    return require(kernels.all(kernels.isfinite(growth) & (growth * tolerance < 1)))


def anchor_at_coordinates(a: Operator, frame: Array) -> Anchored:
    """Anchor A at one coordinate for each column of `frame`.

    One step of inverse iteration from `frame` exposes the null space of A, provided that
    no null vector of A is orthogonal to the frame. It only selects coordinates, so its
    small shift never enters a value. A null vector that is orthogonal to the frame
    leaves G singular, which the statuses report.
    """
    coefficient = _anchorable(a)
    n, count = int(a.shape[0]), int(frame.shape[1])
    # The largest diagonal entry of a positive semidefinite A is within a factor n of ‖A‖.
    entries = kernels.abs(ask(diagonal(coefficient)))
    scale = kernels.max(entries)
    scale = kernels.where(scale > 0, scale, 1)
    nudge = scale * checks.midpoint_tolerance(entries.dtype, rule="frechet")
    ones = kernels.ones((n,), dtype=entries.dtype)
    near = _anchor(coefficient, nudge * ones)
    index = _independent_rows(ask(solve(near, frame)), count)
    weights = kernels.scatter_add(scale * ones[:count], index, n=n)
    ground = _anchor(coefficient, weights)
    eye = kernels.eye(n=count, dtype=frame.dtype)
    anchors = kernels.scatter_add(kernels.sqrt(scale) * eye, index, n=n)
    return Anchored(ground, anchors, scale, (_resolved(ground), *hermitian_statuses(a)))
