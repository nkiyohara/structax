"""Low-rank updates and downdates of retained Cholesky and thin QR factors."""

from __future__ import annotations

from typing import Any

import numpy as np

from ... import kernels as k
from ...backends import array_dtype, canonical_dtype
from ...errors import Unsupported
from ...fields import map_leaves
from ...ir.trace import form_dense
from ...kernels.factor_updates import (
    cholesky_append,
    cholesky_delete,
    cholesky_update,
    normalize_delete_indices,
    qr_update,
)
from ...limits import Limits
from ...operators import (
    Banded,
    Dense,
    Diagonal,
    Factored,
    Operator,
    Orthonormal,
    Product,
    Sum,
    Triangular,
    block,
    dense,
    diag,
    orthonormal,
    same,
    selection,
    triangular,
)


def cholesky_root(factor):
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


def qr_parts(factor):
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
    if array_dtype(values).kind not in "fc":
        values = k.astype(values, dtype=np.float64)
    return values


def _weights(u, weights):
    if weights is None:
        weights = k.ones((u.shape[1],), dtype=k.real(u).dtype, like=u)
    elif not hasattr(weights, "shape"):
        if np.iscomplexobj(weights):
            raise TypeError("Cholesky weights must be real")
        if np.isscalar(weights):
            return k.ones((u.shape[1],), dtype=k.real(u).dtype, like=u) * weights
        weights = np.asarray(weights)
    if weights.shape == ():
        weights = k.ones((u.shape[1],), dtype=k.real(u).dtype, like=u) * weights
    if weights.shape != (u.shape[1],):
        raise ValueError("weights must have one entry per update column")
    if array_dtype(weights).kind == "c":
        raise TypeError("Cholesky weights must be real")
    return weights


def _budget(limits, *, flops, memory, formed=None, inputs=()):
    if limits is None:
        return
    if not isinstance(limits, Limits):
        raise TypeError("limits must be a Limits instance")
    if limits.max_flops is not None and flops > limits.max_flops:
        raise Unsupported("The factor update exceeds Limits.max_flops")
    if limits.max_stored_entries is not None and memory > limits.max_stored_entries:
        raise Unsupported("The factor update exceeds Limits.max_stored_entries")
    if formed is not None:
        form_dense(
            formed,
            limit=limits.dense_entry_limit(inputs),
            reason="The factor update exceeds Limits.max_dense_entries",
        )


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


def map_factor_leaves(form, function):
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
    form = map_factor_leaves(form, lambda value: k.where(k.eq(code, 0), value, float("nan")))
    return Factored(original, form, code)


def update_cholesky(
    factor: Factored | Operator,
    u: Any,
    *,
    weights: Any = None,
    rtol: float | None = None,
    limits: Limits | None = None,
) -> Factored:
    """Factor ``A + U diag(weights) U.H`` from a saved lower root.

    ``factor`` is a Factored root or a bare non-unit lower Triangular/Banded
    factor. A vector is a single update column. Weights default to ones; mixed
    signs are applied in column order, so every intermediate must be positive
    definite. For a banded root every column's nonzero support must fit within
    its bandwidth. Violations produce status VIOLATED and NaN factors; finite
    but unresolved positive pivots and nonfinite inputs produce UNRESOLVED.
    ``rtol`` is the strict relative pivot tolerance (default 8 machine eps).
    """
    lower = cholesky_root(factor)
    if lower is None:
        raise TypeError("Expected a lower Cholesky factor or a Factored root")
    u = _columns(u, lower.shape[0])
    weights = _weights(u, weights)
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


def _lower_dense(lower):
    if isinstance(lower, Triangular):
        return lower.entries()
    n = lower.shape[0]
    indices = k.arange(lower.bands[0], n=n)
    columns = indices[None, :]
    rows = indices[:, None]
    result = k.zeros((n, n), dtype=lower.dtype, like=lower.bands[0])
    for offset, band in zip(lower.offsets, lower.bands, strict=True):
        values = k.pad(band, before=-offset)
        result = result + k.where(k.eq(columns - rows, offset), values[:, None], 0)
    return result


def _corner(d, width, like):
    if not hasattr(d, "shape"):
        if np.isscalar(d):
            if width != 1:
                raise ValueError("A scalar corner block requires a single appended column")
            dtype = array_dtype(like)
            if isinstance(d, (complex, np.complexfloating)) and dtype.kind != "c":
                dtype = np.promote_types(dtype, np.complex64)
            return k.ones((1, 1), dtype=dtype, like=like) * d
        d = np.asarray(d)
    if len(d.shape) == 0:
        if width != 1:
            raise ValueError("A scalar corner block requires a single appended column")
        d = k.reshape(d, shape=(1, 1))
    if len(d.shape) != 2 or d.shape != (width, width):
        raise ValueError("The corner block must have shape (k, k) matching the appended columns")
    if array_dtype(d).kind not in "fc":
        d = k.astype(d, dtype=np.float64)
    return d


def append_cholesky(
    factor: Factored | Operator,
    b: Any,
    d: Any,
    *,
    rtol: float | None = None,
    limits: Limits | None = None,
) -> Factored:
    """Factor the bordered matrix ``[[A, B], [B.H, D]]`` from a saved lower root.

    ``factor`` is a Factored root or a bare non-unit lower Triangular/Banded
    factor of ``A``. ``b`` has shape ``(n,)`` or ``(n, k)``, and ``d`` is a
    scalar (when ``k == 1``) or has shape ``(k, k)``. Solves ``L W = B``, forms
    the Schur complement ``S = D - W.H @ W`` subject to ``Limits``, factors
    ``S = L_S L_S.H`` and assembles ``[[L, 0], [W.H, L_S]]`` in O(n²k + k³)
    without refactoring ``A``. Fails closed with ``VIOLATED`` when ``L`` has an
    invalid diagonal, ``D`` is non-Hermitian beyond tolerance, or ``S`` is not
    positive definite, and with ``UNRESOLVED`` on nonfinite inputs, overflow, or
    a near-singular Schur complement.
    """
    lower = cholesky_root(factor)
    if lower is None:
        raise TypeError("Expected a lower Cholesky factor or a Factored root")
    n = lower.shape[0]
    b = _columns(b, n)
    width = b.shape[1]
    d = _corner(d, width, b)
    banded = isinstance(lower, Banded)
    inputs = (*lower.bands, b, d) if banded else (lower.matrix, b, d)
    formed = (n + width, n + width) if banded else ((width, width) if width else None)
    _budget(
        limits,
        flops=n * n * width + n * width * width + (width**3) / 3,
        memory=(n + width) ** 2 + n * n + 2 * n * width + 2 * width**2,
        formed=formed,
        inputs=inputs,
    )
    updated, code = cholesky_append(
        _working(_lower_dense(lower), limits),
        _working(b, limits),
        _working(d, limits),
        rtol=rtol,
    )
    root = triangular(updated)
    original = factor.operator if isinstance(factor, Factored) else lower @ lower.H
    if width == 0:
        bordered = original
    elif n == 0:
        bordered = dense(d)
    else:
        b_op = dense(b)
        bordered = block(((original, b_op), (b_op.H, dense(d))))
    return _finish(factor, bordered, root @ root.H, code)


def delete_cholesky(
    factor: Factored | Operator,
    indices: Any,
    *,
    rtol: float | None = None,
    limits: Limits | None = None,
) -> Factored:
    """Factor the principal submatrix obtained by removing ``indices`` from a saved lower root.

    ``factor`` is a Factored root or a bare non-unit lower Triangular/Banded
    factor of ``A``. ``indices`` is a single index or a sequence of distinct
    indices in ``[0, n)`` leaving at least one row and column. Partitions ``L``
    around the deleted rows and columns and updates the trailing block via a
    positive-definite rank-k Cholesky update, without hyperbolic downdates.
    """
    lower = cholesky_root(factor)
    if lower is None:
        raise TypeError("Expected a lower Cholesky factor or a Factored root")
    n = lower.shape[0]
    deleted = normalize_delete_indices(indices, n)
    m = n - len(deleted)
    p = deleted[0] if deleted else n
    tail = m - p
    banded = isinstance(lower, Banded)
    _budget(
        limits,
        flops=16 * tail * tail * len(deleted),
        memory=n * n + m * m + 2 * tail * tail + tail * (n + len(deleted) + 2),
        formed=(n, n) if banded else None,
        inputs=lower.bands if banded else (lower.matrix,),
    )
    lower_matrix = _lower_dense(lower)
    updated, code = cholesky_delete(
        _working(lower_matrix, limits),
        indices=deleted,
        rtol=rtol,
    )
    root = triangular(updated)
    original = factor.operator if isinstance(factor, Factored) else lower @ lower.H
    if not deleted:
        submatrix = original
    else:
        deleted_set = set(deleted)
        kept = tuple(i for i in range(n) if i not in deleted_set)
        if kept == tuple(range(kept[0], kept[-1] + 1)):
            selector = selection(range(kept[0], kept[-1] + 1), n, like=lower_matrix)
        else:
            selector = selection(
                np.asarray(kept, dtype=np.int32), n, distinct=True, like=lower_matrix
            )
        submatrix = selector @ original @ selector.H
    return _finish(factor, submatrix, root @ root.H, code)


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
    u: Any,
    v: Any,
    *,
    bandwidth: int | None = None,
    rtol: float | None = None,
    limits: Limits | None = None,
) -> Factored:
    """Factor ``A + U V.H`` from a saved square or tall thin QR form.

    Only the upper triangle of R contributes to the update and its derivatives.
    The differential uses the updated factors, including when U vanishes or
    lies in the span of Q. A banded R retains its envelope, or the explicitly
    enlarged ``bandwidth``.
    The orthonormal Q remains dense, so this path costs O(m n k), including the
    rotations of Q. The temporary n-by-n R is subject to Limits.max_dense_entries; fill
    outside the requested envelope fails with VIOLATED instead of being dropped.
    """
    parts = qr_parts(factor)
    if parts is None:
        raise TypeError("Expected a Factored thin QR form with an upper triangular core")
    q, r = parts
    u, v = _columns(u, q.shape[0]), _columns(v, r.shape[1])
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
        formed=(n, n) if banded else None,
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


def low_rank_update_parts(update):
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


def update_factor(
    factor: Factored,
    update: Operator,
    *,
    bandwidth: int | None = None,
    rtol: float | None = None,
    limits: Limits | None = None,
) -> Factored:
    """Update a saved factor with a low-rank product, optionally with diagonal weights."""
    if not isinstance(factor, Factored):
        raise TypeError("update_factor needs a Factored operator")
    return apply_factor_update(factor, update, bandwidth=bandwidth, rtol=rtol, limits=limits)


def apply_factor_update(factored, update_op, **kwargs):
    parts = low_rank_update_parts(update_op)
    if parts is None:
        raise TypeError("Expected U @ V.H or U @ diag(weights) @ V.H with stored dense bases")
    left, middle, right, weight = parts
    if cholesky_root(factored) is not None:
        if kwargs.pop("bandwidth", None) is not None:
            raise TypeError("bandwidth applies only to QR updates")
        if not same(left.H, right):
            raise TypeError("A Cholesky update must have matching adjoint bases")
        return update_cholesky(
            factored,
            left.matrix,
            weights=weight if middle is None else weight * middle.values,
            **kwargs,
        )
    u = weight * left.matrix
    if middle is not None:
        u = u * middle.values[None, :]
    return update_qr(factored, u, right.matrix, **kwargs)
