"""Matrix-free randomized approximations from thin operator products."""

from __future__ import annotations

from numbers import Integral, Real
from typing import Any

import numpy as np

from ... import kernels as k
from ...backends import backend_of, canonical_dtype, query_key
from ...backends.sketches import pivot_columns, range_svd, thin_pseudoinverse
from ...fields import array_leaves, map_leaves
from ...ir import Builder, Value, ask, guard, require, run
from ...ir.trace import current, verify_promises
from ...kernels import streams
from ...operators import Operator, Selection, dense, diag, guard_operator, operators_in, orthonormal
from ...properties import assume, positive_semidefinite
from ...queries import apply, working_precision
from ...result import Status


def _action(a, vector):
    try:
        current()
    except LookupError:
        return a.matvec(vector)
    return ask(apply(a, vector))


def _checked_approximation(a, approximation):
    """Retain the input action's checks after discarding its storage.

    Eager kernels do not transport guard metadata. Trace just the status of a
    direct action, pruning the numerical action itself, and save that status
    with the thin factors. Inside a rule, ask already transports the guards.
    """
    try:
        current()
    except LookupError:
        pass
    else:
        return approximation
    arrays = array_leaves(a)
    symbols = {id(x): Value(x.shape, canonical_dtype(x)) for x in arrays}
    symbolic = map_leaves(a, lambda _, x: symbols[id(x)])
    with Builder(tuple(symbols.values())) as builder:
        vector = k.zeros((a.shape[1],), dtype=working_precision(a))
        value = verify_promises(symbolic, symbolic.matvec(vector))
        statuses = tuple(code for part in operators_in(symbolic) for code in part.stored_statuses)
        status = builder.result(guard(value, *statuses)).status
        program = builder.finish(status)
    if not statuses and all(instruction.op == "constant" for instruction in program.body):
        return approximation
    code = run(program, arrays, backend_of(*arrays))[0].value
    return guard_operator(approximation, code)


def _settings(a, rank, key, oversampling, power_iterations=0):
    for name, value, minimum in (
        ("rank", rank, 1),
        ("oversampling", oversampling, 0),
        ("power_iterations", power_iterations, 0),
    ):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if rank > min(a.shape):
        raise ValueError("rank exceeds the operator dimensions")
    if key is None:
        raise ValueError("randomized builders require an explicit key")
    return min(rank + oversampling, max(rank, min(a.shape) - 1))


def randomized_svd_operator(
    a: Operator, rank: int, *, key: Any, oversampling: int = 8, power_iterations: int = 2
) -> Operator:
    """Approximate A by U diag(s) Vᴴ using only thin operator products.

    Halko, Martinsson and Tropp (2011), Algorithms 4.4 and 5.1.
    Algebra: Structax.SelectionLowRank.thin_svd.
    """
    width = _settings(a, rank, key, oversampling, power_iterations)
    key = k.fold_in(query_key(key, a), tag=streams.RANDOMIZED_SVD)
    omega = k.normal(key, shape=(a.shape[1], width), dtype=working_precision(a))
    u, s, vh = range_svd(
        lambda x: _action(a, x),
        lambda x: _action(a.H, x),
        omega,
        rank=rank,
        power_iterations=power_iterations,
        ops=k,
    )
    return _checked_approximation(a, orthonormal(u) @ diag(s) @ orthonormal(k.conj(vh).T).H)


def nystrom_operator(
    a: Operator, rank: int, *, key: Any, oversampling: int = 8, shift: float = 0.0
) -> Operator:
    """A PSD rank-r Nyström approximation, truncating the oversampled factor.

    ``shift`` regularizes the small Gram inverse; zero gives the Moore–Penrose
    inverse on resolved directions. Algebra: Structax.RandNLA.nystrom_exact_on_range.
    """
    width = _settings(a, rank, key, oversampling)
    if a.shape[0] != a.shape[1]:
        raise ValueError("Nyström needs a square operator")
    if (
        isinstance(shift, bool)
        or not isinstance(shift, Real)
        or not np.isfinite(shift)
        or shift < 0
    ):
        raise ValueError("shift must be finite and nonnegative")
    key = k.fold_in(query_key(key, a), tag=streams.NYSTROM)
    omega, _ = k.qr(k.normal(key, shape=(a.shape[1], width), dtype=working_precision(a)))
    y = _action(a, omega)
    gram = k.conj(omega).T @ y
    values, vectors = k.eigh((gram + k.conj(gram).T) / 2)
    eps = float(np.finfo(canonical_dtype(values)).eps)
    threshold = width * eps * k.max(k.abs(values))
    valid = k.all(values >= -8 * threshold) & k.all(k.isfinite(values))
    valid = valid & (k.max(k.abs(gram - k.conj(gram).T)) <= 8 * threshold)
    kept = values > threshold
    roots = k.sqrt(k.where(kept, values + shift, 1))
    factor = (y @ vectors) * k.where(kept, 1 / roots, 0)
    u, s, _ = k.svd(factor)
    try:
        current()
    except LookupError:
        s = k.where(valid, s[:rank], float("nan"))
    else:
        s = guard(s[:rank], require(valid, Status.VIOLATED))
    basis = orthonormal(u[:, :rank])
    return _checked_approximation(a, assume(basis @ diag(s * s) @ basis.H, positive_semidefinite))


def _column_sketch(a, rank, key, oversampling):
    width = _settings(a, rank, key, oversampling)
    key = k.fold_in(query_key(key, a), tag=streams.COLUMNS)
    omega = k.normal(key, shape=(a.shape[0], width), dtype=working_precision(a))
    compressed = k.conj(_action(a.H, omega)).T
    indices = pivot_columns(compressed, rank, ops=k)
    selection = Selection(indices, a.shape[1], distinct=True, scalar_type=a.dtype)
    units = k.transpose(k.one_hot(indices, n=a.shape[1], dtype=working_precision(a)))
    return selection, _action(a, units)


def _pinv(matrix):
    return thin_pseudoinverse(matrix, ops=k, epsilon=float(np.finfo(canonical_dtype(matrix)).eps))


def interpolative_decomposition(
    a: Operator, rank: int, *, key: Any, oversampling: int = 8
) -> Operator:
    """Return A[:, J] P with columns selected by a randomized row sketch.

    P = C⁺ A is computed by an adjoint action, without forming A.
    Algebra: Structax.RandNLA.id_projection_exact.
    """
    selection, columns = _column_sketch(a, rank, key, oversampling)
    inverse = _pinv(columns)
    interpolation = k.conj(_action(a.H, k.conj(inverse).T)).T
    selected = k.gather(interpolation.T, selection.indices).T
    coordinates = k.one_hot(selection.indices, n=a.shape[1], dtype=working_precision(a))
    unit = k.one_hot(k.arange(interpolation, n=rank), n=rank, dtype=working_precision(a))
    interpolation = interpolation + (unit - selected) @ coordinates
    return _checked_approximation(a, dense(columns) @ dense(interpolation))


def cur_decomposition(a: Operator, rank: int, *, key: Any, oversampling: int = 8) -> Operator:
    """Return C U R, U = C⁺ A R⁺, using independently sketched columns and rows.

    Algebra: Structax.RandNLA.cur_projection_exact.
    """
    _settings(a, rank, key, oversampling)
    key = k.fold_in(query_key(key, a), tag=streams.CUR)
    column_key, row_key = k.split_key(key, count=2)
    _, columns = _column_sketch(a, rank, column_key, oversampling)
    _, adjoint_rows = _column_sketch(a.H, rank, row_key, oversampling)
    rows = k.conj(adjoint_rows).T
    middle = _pinv(columns) @ _action(a, _pinv(rows))
    return _checked_approximation(a, dense(columns) @ dense(middle) @ dense(rows))
