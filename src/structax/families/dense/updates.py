"""Cholesky and QR factorizations of sums with a retained factor."""

from __future__ import annotations

from typing import Any

from ...backends import canonical_dtype
from ...errors import Unsupported
from ...fields import literal_one
from ...ir import ask, guard
from ...operators import Banded, Factored, Product, Sum, Triangular, same
from ...queries import DenseEntries, LeastSquares, apply, solve
from ...rules import forms
from ...rules.core import factorization, reduction
from ...structures.factor_updates import (
    apply_factor_update,
    cholesky_root,
    low_rank_update_parts,
    map_factor_leaves,
    qr_parts,
)

_REFERENCE = "Golub & Van Loan, Matrix Computations, 4th ed., Johns Hopkins 2013, §12.5"


def _sum_parts(a):
    if not isinstance(a, Sum) or len(a.terms) != 2:
        return None
    for i, base in enumerate(a.terms):
        saved = isinstance(base, Factored) or (
            isinstance(base, Product)
            and (cholesky_root(base) is not None or qr_parts(base) is not None)
        )
        if saved and literal_one(a.weights[i]):
            j = 1 - i
            update = a.weights[j] * a.terms[j]
            if low_rank_update_parts(update) is not None:
                return base, update
    return None


def _root_sum(a):
    parts = _sum_parts(a)
    if parts is None or cholesky_root(parts[0]) is None:
        return False
    left, middle, right, weight = low_rank_update_parts(parts[1])
    return (
        same(left.H, right)
        and canonical_dtype(weight if hasattr(weight, "dtype") else type(weight)).kind != "c"
        and (middle is None or middle.dtype.kind != "c")
    )


def _qr_sum(a):
    parts = _sum_parts(a)
    # Banded cores are supported by the explicit API, but are not recognized by
    # the existing isometric shape matcher; avoid advertising a false shape.
    qr = None if parts is None else qr_parts(parts[0])
    return qr is not None and isinstance(qr[1], Triangular)


@factorization(
    forms.sqrt_factor,
    where=_root_sum,
    proof="Structax.FactorUpdates.cholesky_update",
    reference=_REFERENCE,
)
def updated_cholesky(a: Sum):
    """A saved root plus a Hermitian low-rank term has an updated root when every pivot holds."""
    result = apply_factor_update(*_sum_parts(a))
    return map_factor_leaves(result.factorization, lambda value: guard(value, result.status))


@factorization(
    forms.isometric,
    where=_qr_sum,
    proof="Structax.FactorUpdates.qr_update",
    reference=_REFERENCE,
)
def updated_qr(a: Sum):
    """A saved thin QR plus a low-rank term has a thin QR obtained by Givens rotations."""
    result = apply_factor_update(*_sum_parts(a))
    return map_factor_leaves(result.factorization, lambda value: guard(value, result.status))


@reduction(
    LeastSquares,
    batchable=True,
    where=lambda a: qr_parts(a) is not None and isinstance(qr_parts(a)[1], Banded),
    proof="Structax.FactorUpdates.banded_qr_lstsq_residual",
)
def banded_qr_lstsq(a: Product, vector: Any, rtol: float | None, rank: int | None):
    """An orthonormal basis times an invertible banded core is fitted by R⁻¹ Qᴴ b."""
    if rtol is not None or rank is not None:
        raise Unsupported("A truncated banded QR fit needs singular values")
    q, r = qr_parts(a)
    projected = ask(apply(q.H, vector), per_column=True)
    return ask(solve(r, projected), per_column=True)


@reduction(DenseEntries, proof="Structax.FactorUpdates.matrix_triangular")
def dense_entries_triangular(a: Triangular):
    """Read a stored triangle, including its orientation and unit diagonal."""
    return a.entries()


rules = (updated_cholesky, updated_qr, banded_qr_lstsq, dense_entries_triangular)
