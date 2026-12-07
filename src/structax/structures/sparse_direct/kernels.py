"""Sparse recurrences and their backend implementations."""

import sys
from functools import partial
from importlib import import_module
from math import prod

import numpy as np

from ... import kernels as k
from ...backends import backend_of, by_name, canonical_dtype
from ...ir import Value


@k.kernel(
    result=lambda like, *, positions: ((len(positions),), "index"),
    flops=lambda like, *, positions: 0,
)
def _sparse_indices(like, *, positions):
    """Load one vector of static sparse indices."""


def _indices(positions, like):
    if isinstance(like, Value):
        for name in ("torch", "numpy"):
            if f"structax.backends.{name}" in sys.modules:
                _register_sparse_backend(name)
    elif like is not None:
        _register_sparse_backend(backend_of(like).name)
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


def _find_slot(rows, ptr, col, row, *, fori, depth, xp):
    def search(_, bounds):
        lo, hi = bounds
        mid = (lo + hi) // 2
        before = rows[mid] < row
        return xp.where(before, mid + 1, lo), xp.where(before, hi, mid)

    # The filled envelope guarantees that the requested row occurs in the column.
    # Pass the last valid slot as the upper bound, so converged searches stay in range.
    return fori(0, depth, search, (ptr[col], ptr[col + 1] - 1))[0]


def _run_elimination(values, rows, ptr, upper, *, kind, work, depth, xp, fori, put):
    general = kind == "lu"
    cholesky = kind == "cholesky"
    eps = np.finfo(canonical_dtype(values)).eps * 8

    def column(j, state):
        lower, upper, good = state
        start, stop = ptr[j], ptr[j + 1]
        pivot = lower[start] if general else xp.real(lower[start])
        scale = xp.abs(values[start])
        if not cholesky:
            scale = fori(start + 1, stop, lambda p, s: xp.maximum(s, xp.abs(values[p])), scale)
            scale = xp.maximum(scale, xp.abs(lower[start] - values[start]))
        valid = xp.isfinite(pivot) & (pivot > 0 if cholesky else xp.abs(pivot) > eps * scale)
        divisor = xp.where(valid, pivot, 1)
        if cholesky:
            divisor = xp.sqrt(divisor)
        lower = put(lower, start, divisor if cholesky else pivot)

        def divide(p, lower):
            return put(lower, p, lower[p] / divisor)

        lower = fori(start + 1, stop, divide, lower)

        def update_column(p, state):
            lower, upper = state
            col = rows[p]
            if general:
                multiplier = upper[p]
            else:
                multiplier = xp.conj(lower[p]) if cholesky else xp.conj(lower[p]) * divisor

            def update_entry(q, state):
                lower, upper = state
                dest = _find_slot(rows, ptr, col, rows[q], fori=fori, depth=depth, xp=xp)
                lower = put(lower, dest, lower[dest] - lower[q] * multiplier)
                # The duplicate diagonal in upper storage is unused until its pivot.
                if general:
                    upper = put(upper, dest, upper[dest] - lower[p] * upper[q])
                return lower, upper

            return fori(p, stop, update_entry, (lower, upper))

        lower, upper = fori(start + 1, stop, update_column, (lower, upper))
        if general:
            upper = put(upper, start, pivot)
        return lower, upper, good & valid

    good = xp.asarray(True, device=getattr(values, "device", None))
    if ptr.shape[0] == 1:
        return values, upper, good
    # Eager mutable backends keep a read-only copy of the input for pivot scaling.
    result = fori(
        0,
        ptr.shape[0] - 1,
        column,
        (xp.asarray(values, copy=True), xp.asarray(upper, copy=True), good),
    )
    lower, upper, good = result
    return lower, upper, good & xp.all(xp.isfinite(lower)) & xp.all(xp.isfinite(upper))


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


def _run_linear_substitution(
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
    xp,
    fori,
    put,
    linear_solve,
):
    def substitute(v, x, c, p, orientation):
        return _run_substitution(
            v, x, c, p, pivots, lower=orientation, unit=unit, xp=xp, fori=fori, put=put
        )

    if linear_solve is None or not vector.shape[0]:
        return substitute(values, vector, cols, ptr, lower)

    def action(x):
        shape = (values.shape[0],) + (1,) * (x.ndim - 1)
        diagonal_shape = (pivots.shape[0],) + (1,) * (x.ndim - 1)
        off_diagonal = values.reshape(shape) * x[cols]
        return (pivots.reshape(diagonal_shape) * x).at[rows].add(off_diagonal)

    def solve(_, x):
        return substitute(values, x, cols, ptr, lower)

    def transpose(_, x):
        return substitute(values[reverse_slots], x, rows[reverse_slots], reverse_ptr, not lower)

    return linear_solve(action, vector, solve=solve, transpose_solve=transpose, has_aux=True)


def _run_substitution(values, vector, cols, ptr, pivots, *, lower, unit, xp, fori, put):
    n = vector.shape[0]
    good = xp.asarray(True, device=getattr(vector, "device", None))
    if not n:
        return vector, good
    eps = np.finfo(canonical_dtype(values)).eps * 8

    def row(step, state):
        solution, good = state
        i = step if lower else n - 1 - step
        pivot = pivots[i]
        scale = xp.abs(pivot)

        def accumulate(p, state):
            rhs, scale = state
            previous = solution[cols[p]]
            # A Torch view would otherwise refer to a row of the subsequently mutated buffer.
            if hasattr(previous, "clone"):
                previous = previous.clone()
            return rhs - values[p] * previous, xp.maximum(scale, xp.abs(values[p]))

        rhs = vector[i]
        if values.shape[0]:
            rhs, scale = fori(ptr[i], ptr[i + 1], accumulate, (rhs, scale))
        if not unit:
            valid = xp.isfinite(pivot) & (xp.abs(pivot) > eps * scale)
            rhs = rhs / xp.where(valid, pivot, 1)
            good = good & valid
        return put(solution, i, rhs), good

    return fori(0, n, row, (xp.zeros_like(vector), good))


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


def _run_selected(lower, upper, rows, ptr, *, kind, unit, work, depth, xp, fori, put):
    general, cholesky = kind == "lu", kind == "cholesky"
    n = ptr.shape[0] - 1
    entries = xp.zeros_like(lower)
    device = getattr(lower, "device", None)
    other = xp.zeros_like(upper) if general else xp.zeros((0,), dtype=lower.dtype, device=device)
    if not n:
        return entries, other
    zero = xp.zeros((), dtype=lower.dtype, device=device)

    def column(step, state):
        lo, hi = state
        j = n - step - 1
        start, stop = ptr[j], ptr[j + 1]
        left_scale = 1 if unit else lower[start]
        pivot = 1 if cholesky else upper[start] if general else upper[j]
        diagonal = 1 / pivot
        if not unit:
            diagonal = (diagonal / left_scale) / xp.conj(left_scale)
        diagonal = xp.asarray(diagonal, dtype=lower.dtype, device=device)

        def tail(p, state):
            lo, hi, diagonal = state
            i = rows[p]

            def accumulate(q, pair):
                r = rows[q]
                slot = _find_slot(
                    rows, ptr, xp.minimum(i, r), xp.maximum(i, r), fori=fori, depth=depth, xp=xp
                )
                above = hi[slot] if general else xp.conj(lo[slot])
                z_ir = xp.where(i >= r, lo[slot], above)
                value = pair[0] - z_ir * (lower[q] / left_scale)
                if general:
                    z_ri = xp.where(i <= r, lo[slot], above)
                    return value, pair[1] - (upper[q] / pivot) * z_ri
                return value, zero

            below, above = fori(start + 1, stop, accumulate, (zero, zero))
            lo = put(lo, p, below)
            if general:
                hi = put(hi, p, above)
            else:
                above = xp.conj(below)
            correction = above * (lower[p] / left_scale)
            if not general:
                correction = xp.real(correction)
            return lo, hi, diagonal - correction

        lo, hi, diagonal = fori(start + 1, stop, tail, (lo, hi, diagonal))
        return put(lo, start, diagonal), hi

    return fori(0, n, column, (entries, other))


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


def _run_update(values, w, alpha, rows, ptr, touched, *, entries, xp, fori, put):
    device = getattr(values, "device", None)
    good = xp.isfinite(alpha)
    if not touched.shape[0]:
        return values, good
    metric = xp.eye(w.shape[1], dtype=w.dtype, device=device) * alpha
    w = xp.where(alpha == 0, xp.zeros_like(w), w)
    eps = np.finfo(canonical_dtype(values)).eps * 8

    def column(p, state):
        values, w, metric, good = state
        j = touched[p]
        start, stop = ptr[j], ptr[j + 1]
        pivot = xp.real(values[start])
        t = w[j] / xp.where(pivot > 0, pivot, 1)
        direction = metric @ xp.conj(t)
        change = xp.real(t @ direction)
        radicand = 1 + change
        valid = xp.isfinite(radicand) & (radicand > eps * xp.maximum(xp.abs(change), 1))
        rho = xp.sqrt(xp.where(valid, radicand, 1))
        values = put(values, start, pivot * rho)

        def entry(p, state):
            values, w = state
            i = rows[p]
            old = values[p]
            row = w[i]
            new = (old + row @ direction) / rho
            tail = row - old * t
            return put(values, p, new), put(w, i, tail)

        values, w = fori(start + 1, stop, entry, (values, w))
        metric = metric - (direction / rho)[:, None] * xp.conj(direction / rho)[None, :]
        return values, w, metric, good & valid

    values, _, _, good = fori(
        0, touched.shape[0], column, (xp.asarray(values, copy=True), w, metric, good)
    )
    return values, good & xp.all(xp.isfinite(values))


def _register_sparse_backend(name):
    backend = by_name(name)
    if _sparse_indices.__name__ in backend.kernels:
        return
    if name == "jax":
        from jax import jit, lax
        from jax import numpy as xp

        fori = lax.fori_loop
        linear_solve = lax.custom_linear_solve

        def put(a, i, x):
            return a.at[i].set(x)
    else:
        xp = import_module("array_api_compat." + name)
        linear_solve = None

        def fori(start, stop, step, state):
            for i in range(int(start), int(stop)):
                state = step(i, state)
            return state

        def put(a, i, x):
            a[i] = x
            return a

        def jit(function, **options):
            return function

    def indices(like, *, positions):
        device = (
            None
            if name == "jax" and isinstance(like, np.ndarray)
            else getattr(like, "device", None)
        )
        return xp.asarray(np.asarray(positions, dtype=np.int32), device=device)

    for kernel, routine, options in (
        (_sparse_eliminate, _run_elimination, ("kind", "work", "depth")),
        (
            _sparse_substitute,
            partial(_run_linear_substitution, linear_solve=linear_solve),
            ("lower", "unit"),
        ),
        (_sparse_selected, _run_selected, ("kind", "unit", "work", "depth")),
        (_sparse_update, _run_update, ("entries",)),
    ):
        backend.kernels.setdefault(
            kernel.__name__,
            jit(partial(routine, xp=xp, fori=fori, put=put), static_argnames=options),
        )
    backend.kernels.setdefault(_sparse_indices.__name__, indices)
