"""Updates of saved Cholesky and thin QR forms, without refactorizing the matrix.

The eager functions return ``Factored`` operators. The two factorization rules
make the same algorithms candidates for sums with an existing saved factor;
the planner compares their declared costs with its other update rules.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .. import kernels as k
from ..backends import canonical_dtype
from ..errors import Unsupported
from ..fields import literal_one, map_leaves
from ..ir import ask, guard
from ..kernels.factor_updates import cholesky_update, qr_update
from ..limits import Limits
from ..operators import (
    Banded,
    Dense,
    Diagonal,
    Factored,
    Operator,
    Orthonormal,
    Product,
    Sum,
    Triangular,
    dense,
    diag,
    orthonormal,
    same,
    triangular,
)
from ..queries import DenseEntries, LeastSquares, apply, solve
from . import shapes
from .core import factorization, reduction

_REFERENCE = "Golub & Van Loan, Matrix Computations, 4th ed., Johns Hopkins 2013, §12.5"


def _lower(factor):
    form = factor.factorization if isinstance(factor, Factored) else factor
    if isinstance(form, Product) and len(form.factors) == 2:
        left, right = form.factors
        if not same(left.H, right):
            return None
    else:
        left = form
    if isinstance(left, Triangular) and left.lower and not left.unit:
        return left if left.orientation == "plain" else None
    if isinstance(left, Banded) and max(left.offsets) <= 0 and 0 in left.offsets:
        return left if left.orientation == "plain" else None
    return None


def _qr_parts(factor):
    form = factor.factorization if isinstance(factor, Factored) else factor
    if not isinstance(form, Product) or len(form.factors) != 2:
        return None
    q, r = form.factors
    if not isinstance(q, Orthonormal) or q.orientation != "plain" or q.shape[0] < q.shape[1]:
        return None
    if isinstance(r, Triangular) and not r.lower and not r.unit and r.orientation == "plain":
        return q, r
    if isinstance(r, Banded) and min(r.offsets) >= 0 and r.orientation == "plain":
        return q, r
    return None


def _columns(values, rows):
    if not hasattr(values, "shape"):
        values = np.asarray(values)
    if len(values.shape) == 1:
        values = k.reshape(values, shape=(values.shape[0], 1))
    if len(values.shape) != 2 or values.shape[0] != rows:
        raise ValueError("The update needs one row per factor row")
    if canonical_dtype(values).kind not in "fc":
        values = k.astype(values, dtype=np.float64)
    return values


def _weights(u, sign, weights):
    if hasattr(sign, "shape") and sign.shape != ():
        raise ValueError("sign must be scalar; pass per-column weights with weights=")
    if canonical_dtype(sign if hasattr(sign, "dtype") else type(sign)).kind == "c":
        raise TypeError("Cholesky weights must be real")
    if weights is None:
        weights = k.ones((u.shape[1],), dtype=k.real(u).dtype, like=u)
    elif not hasattr(weights, "shape"):
        weights = np.asarray(weights)
    if weights.shape != (u.shape[1],):
        raise ValueError("weights must have one entry per update column")
    if canonical_dtype(weights).kind == "c":
        raise TypeError("Cholesky weights must be real")
    return sign * weights


def _budget(limits, *, flops, memory, formed=0, inputs=()):
    if limits is None:
        return
    if not isinstance(limits, Limits):
        raise TypeError("limits must be a Limits instance")
    if limits.max_flops is not None and flops > limits.max_flops:
        raise Unsupported("The factor update exceeds Limits.max_flops")
    if limits.max_memory_entries is not None and memory > limits.max_memory_entries:
        raise Unsupported("The factor update exceeds Limits.max_memory_entries")
    if formed > limits.dense_entry_limit(inputs):
        raise Unsupported("The factor update exceeds Limits.max_dense_entries")


def _working(value, limits):
    if limits is None or limits.working_dtype is None:
        return value
    dtype = np.promote_types(canonical_dtype(value), np.dtype(limits.working_dtype))
    return k.astype(value, dtype=dtype)


def _pack(lower):
    n = lower.shape[0]
    width = -min(lower.offsets)
    rows = dict(zip(lower.offsets, lower.bands, strict=True))
    like = lower.bands[0]
    packed = k.concatenate(
        tuple(
            (
                k.pad(rows[-d], after=d)
                if -d in rows
                else k.zeros((n,), dtype=lower.dtype, like=like)
            )[None]
            for d in range(width + 1)
        )
    )
    return packed, width


def _map_shared(form, function):
    saved = {}

    def transform(_, value):
        if id(value) not in saved:
            saved[id(value)] = function(value)
        return saved[id(value)]

    return map_leaves(form, transform)


def _finish(factor, original, form, code):
    if isinstance(factor, Factored):
        code = k.maximum(code, k.max(factor.status))
    # Mask here as well as in the kernels: a preexisting failed factor must not
    # yield usable arrays even when its stored values happen to be finite.
    form = _map_shared(form, lambda value: k.where(k.eq(code, 0), value, float("nan")))
    return Factored(original, form, code)


def update_cholesky(
    factor: Factored | Operator,
    U: Any,
    *,
    sign: float = 1,
    weights: Any = None,
    rtol: float | None = None,
    limits: Limits | None = None,
) -> Factored:
    """Factor ``A + U diag(sign * weights) U.H`` from a saved lower root.

    ``factor`` is a Factored root or a bare non-unit lower Triangular/Banded
    factor. A vector is a single update column. Weights default to ones; mixed
    signs are applied in column order, so every intermediate must be positive
    definite. For a banded root every column's nonzero support must fit within
    its bandwidth. Violations produce status VIOLATED and NaN factors; finite
    but unresolved positive pivots and nonfinite inputs produce UNRESOLVED.
    ``rtol`` is the strict relative pivot tolerance (default 8 machine eps).
    """
    lower = _lower(factor)
    if lower is None:
        raise TypeError("Expected a lower Cholesky factor or a Factored root")
    u = _columns(U, lower.shape[0])
    weights = _weights(u, sign, weights)
    if isinstance(lower, Banded):
        width = -min(lower.offsets)
        entries = (width + 1) * lower.shape[0]
    else:
        width = None
        entries = lower.shape[0] ** 2
    _budget(
        limits,
        flops=16 * entries * u.shape[1],
        memory=2 * entries + 2 * u.shape[0],
    )
    packed = _pack(lower)[0] if width is not None else lower.entries()
    updated, code = cholesky_update(
        _working(packed, limits),
        _working(u, limits),
        k.real(_working(weights, limits)),
        bandwidth=width,
        rtol=rtol,
    )
    if width is None:
        root = triangular(updated)
    else:
        root = Banded(
            tuple(updated[d, : lower.shape[0] - d] for d in range(width + 1)),
            tuple(-d for d in range(width + 1)),
        )
    original = factor.operator if isinstance(factor, Factored) else lower @ lower.H
    basis = dense(u)
    original = original + basis @ diag(weights) @ basis.H
    return _finish(factor, original, root @ root.H, code)


def downdate_cholesky(factor: Factored | Operator, U: Any, **kwargs: Any) -> Factored:
    """Factor ``A - U U.H``; optional weights are multiplied by -1."""
    return update_cholesky(factor, U, sign=-1, **kwargs)


def _upper_dense(r):
    if isinstance(r, Triangular):
        return r.entries()
    n = r.shape[0]
    indices = k.arange(r.bands[0], n=n)
    columns = indices[None, :]
    rows = indices[:, None]
    result = k.zeros((n, n), dtype=r.dtype, like=r.bands[0])
    for offset, band in zip(r.offsets, r.bands, strict=True):
        values = k.pad(band, after=offset)
        result = result + k.where(k.eq(columns - rows, offset), values[:, None], 0)
    return result


def update_qr(
    factor: Factored | Operator,
    U: Any,
    V: Any,
    *,
    rtol: float | None = None,
    limits: Limits | None = None,
    bandwidth: int | None = None,
) -> Factored:
    """Factor ``A + U V.H`` from a saved square or tall thin QR form.

    A banded R retains its envelope, or the explicitly enlarged ``bandwidth``.
    The orthonormal Q remains dense, so this path costs O(m n k), including the
    rotations of Q. The temporary n-by-n R is subject to Limits.max_dense_entries; fill
    outside the requested envelope fails with VIOLATED instead of being dropped.
    """
    parts = _qr_parts(factor)
    if parts is None:
        raise TypeError("Expected a Factored thin QR form with an upper triangular core")
    q, r = parts
    u, v = _columns(U, q.shape[0]), _columns(V, r.shape[1])
    if u.shape[1] != v.shape[1]:
        raise ValueError("U and V must have the same number of columns")
    m, n = q.shape
    banded = isinstance(r, Banded)
    if bandwidth is not None and not banded:
        raise ValueError("bandwidth applies to a banded QR core")
    width = max(r.offsets) if banded and bandwidth is None else bandwidth
    if banded and (not isinstance(width, int) or not 0 <= width < max(n, 1)):
        raise ValueError("The bandwidth must lie between zero and n - 1")
    _budget(
        limits,
        flops=40 * m * n * u.shape[1],
        memory=4 * (m + n) * (n + 1),
        formed=n * n if banded else 0,
        inputs=(q.matrix, u, v),
    )
    new_q, new_r, code = qr_update(
        *(_working(value, limits) for value in (q.matrix, _upper_dense(r), u, v)), rtol=rtol
    )
    if banded:
        indices = k.arange(new_r, n=n)
        outside = indices[None, :] - indices[:, None] > width
        fits = k.all(k.where(outside, k.eq(new_r, 0), True))
        code = k.maximum(code, k.where(fits, 0, 3))
        core = Banded(
            tuple(k.diagonal(new_r[: n - d, d:]) for d in range(width + 1)),
            tuple(range(width + 1)),
        )
    else:
        core = triangular(new_r, lower=False)
    original = factor.operator if isinstance(factor, Factored) else factor
    original = original + dense(u) @ dense(v).H
    return _finish(factor, original, orthonormal(new_q) @ core, code)


def _update_parts(update):
    weight = 1
    if isinstance(update, Sum) and len(update.terms) == 1:
        weight, update = update.weights[0], update.terms[0]
    if not isinstance(update, Product) or len(update.factors) not in (2, 3):
        return None
    left, *middle, right = update.factors
    if not isinstance(left, Dense) or not isinstance(right, Dense):
        return None
    if left.orientation != "plain" or right.orientation != "adjoint":
        return None
    center = middle[0] if middle else None
    if center is not None and (not isinstance(center, Diagonal) or center.orientation != "plain"):
        return None
    return left, center, right, weight


def update_factor(factored: Factored, update_op: Operator, **kwargs: Any) -> Factored:
    """Update a saved factor with a low-rank product, optionally with diagonal weights."""
    if not isinstance(factored, Factored):
        raise TypeError("update_factor needs a Factored operator")
    return _update(factored, update_op, **kwargs)


def _update(factored, update_op, **kwargs):
    parts = _update_parts(update_op)
    if parts is None:
        raise TypeError("Expected U @ V.H or U @ diag(weights) @ V.H with stored dense bases")
    left, middle, right, weight = parts
    if _lower(factored) is not None:
        if not same(left.H, right):
            raise TypeError("A Cholesky update must have matching adjoint bases")
        return update_cholesky(
            factored,
            left.matrix,
            sign=weight,
            weights=None if middle is None else middle.values,
            **kwargs,
        )
    u = weight * left.matrix
    if middle is not None:
        u = u * middle.values[None, :]
    return update_qr(factored, u, right.matrix, **kwargs)


def _sum_parts(a):
    if not isinstance(a, Sum) or len(a.terms) != 2:
        return None
    for i, base in enumerate(a.terms):
        saved = isinstance(base, Factored) or (
            isinstance(base, Product) and (_lower(base) is not None or _qr_parts(base) is not None)
        )
        if saved and literal_one(a.weights[i]):
            j = 1 - i
            update = a.weights[j] * a.terms[j]
            if _update_parts(update) is not None:
                return base, update
    return None


def _root_sum(a):
    parts = _sum_parts(a)
    if parts is None or _lower(parts[0]) is None:
        return False
    left, middle, right, weight = _update_parts(parts[1])
    return (
        same(left.H, right)
        and canonical_dtype(weight if hasattr(weight, "dtype") else type(weight)).kind != "c"
        and (middle is None or middle.dtype.kind != "c")
    )


def _qr_sum(a):
    parts = _sum_parts(a)
    # Banded cores are supported by the explicit API, but are not recognized by
    # the existing isometric shape matcher; avoid advertising a false shape.
    qr = None if parts is None else _qr_parts(parts[0])
    return qr is not None and isinstance(qr[1], Triangular)


@factorization(
    shapes.root,
    where=_root_sum,
    proof="Structax.FactorUpdates.cholesky_update",
    reference=_REFERENCE,
)
def updated_cholesky(a: Sum):
    """A saved root plus a Hermitian low-rank term has an updated root when every pivot holds."""
    result = _update(*_sum_parts(a))
    return _map_shared(result.factorization, lambda value: guard(value, result.status))


@factorization(
    shapes.isometric,
    where=_qr_sum,
    proof="Structax.FactorUpdates.qr_update",
    reference=_REFERENCE,
)
def updated_qr(a: Sum):
    """A saved thin QR plus a low-rank term has a thin QR obtained by Givens rotations."""
    result = _update(*_sum_parts(a))
    return _map_shared(result.factorization, lambda value: guard(value, result.status))


@reduction(
    LeastSquares,
    batchable=True,
    where=lambda a: _qr_parts(a) is not None and isinstance(_qr_parts(a)[1], Banded),
    proof="Structax.FactorUpdates.banded_qr_lstsq_residual",
)
def banded_qr_lstsq(a: Product, vector: Any, rtol: float | None, rank: int | None):
    """An orthonormal basis times an invertible banded core is fitted by R⁻¹ Qᴴ b."""
    if rtol is not None or rank is not None:
        raise Unsupported("A truncated banded QR fit needs singular values")
    q, r = _qr_parts(a)
    projected = ask(apply(q.H, vector), columns=True)
    return ask(solve(r, projected), columns=True)


@reduction(DenseEntries, proof="Structax.FactorUpdates.matrix_triangular")
def matrix_triangular(a: Triangular):
    """Read a stored triangle, including its orientation and unit diagonal."""
    return a.entries()


rules = (updated_cholesky, updated_qr, banded_qr_lstsq, matrix_triangular)
