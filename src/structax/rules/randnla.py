"""Matrix-free randomized builders and shared stochastic estimators."""

from __future__ import annotations

from numbers import Integral, Real
from typing import Any

import numpy as np

from .. import kernels as k
from ..backends import backend_of, canonical_dtype
from ..backends.sketches import pivot_columns, range_svd, thin_pseudoinverse
from ..errors import Unsupported
from ..fields import array_leaves, map_leaves
from ..ir import Builder, Value, ask, guard, measure, require, run
from ..ir.trace import current
from ..methods import SLQ, Hutchinson, XDiag, XTrace
from ..operators import (
    Applied,
    Array,
    Factored,
    Operator,
    Selection,
    dense,
    diag,
    operators_in,
    orthonormal,
)
from ..properties import assume, positive_definite, positive_semidefinite
from ..queries import DiagonalEntries, LogAbsDet, LogDet, SLogDet, Trace, apply, working_precision
from ..result import Status
from .core import Pullback, derivative, fusion, properties_of, reduction, tangent
from .derivatives import slq_variation, trace_pullback
from .named import (
    diagonal_hutchinson,
    diagonal_probe_samples,
    diagonal_xdiag,
    exchangeable_samples,
    exchangeable_sketch,
    operator_product,
    sign_probes,
    trace_hutchinson,
    trace_xtrace,
)
from .soundness import verify_promises
from .tangents import trace_tangent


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
        statuses = tuple(
            part.status for part in operators_in(symbolic) if isinstance(part, Factored)
        )
        status = builder.result(guard(value, *statuses)).status
        program = builder.finish(status)
    if all(instruction.op == "constant" for instruction in program.body):
        return approximation
    code = run(program, arrays, backend_of(*arrays))[0].value
    return Factored(approximation, approximation, code, properties=approximation.properties)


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
    a: Operator, rank: int, *, key: Any, oversampling: int = 8, power_iterations: int = 1
) -> Operator:
    """Approximate A by U diag(s) Vᴴ using only thin operator products.

    Halko, Martinsson and Tropp (2011), Algorithms 4.4 and 5.1.
    Algebra: Structax.SelectionLowRank.thin_svd.
    """
    width = _settings(a, rank, key, oversampling, power_iterations)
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
    column_key, row_key = k.split_key(key, count=2)
    _, columns = _column_sketch(a, rank, column_key, oversampling)
    _, adjoint_rows = _column_sketch(a.H, rank, row_key, oversampling)
    rows = k.conj(adjoint_rows).T
    middle = _pinv(columns) @ _action(a, _pinv(rows))
    return _checked_approximation(a, dense(columns) @ dense(middle) @ dense(rows))


def _mean(samples):
    count = int(samples.shape[-1])
    mean = k.sum(samples / count, axis=-1)
    if count == 1:
        error = k.abs(mean) * float("nan")
    else:
        scale = k.max(k.abs(samples), axis=-1)
        safe = k.where(scale > 0, scale, 1)
        delta = k.abs(samples / safe[..., None] - (mean / safe)[..., None])
        error = scale * k.sqrt(k.sum(delta * delta, axis=-1) / count / (count - 1))
    measure("standard_error", error)
    return mean


def _groups(queries, identify):
    groups = {}
    for q in queries:
        if (isinstance(q, Trace) and isinstance(q.method, (Hutchinson, XTrace))) or (
            isinstance(q, DiagonalEntries) and isinstance(q.method, (Hutchinson, XDiag))
        ):
            family = "sign" if isinstance(q.method, Hutchinson) else "exchangeable"
            tag = (
                identify(q.operator),
                identify(q.key),
                identify(q.method.solve),
                family,
                q.method.probes,
            )
            groups.setdefault(tag, (q.operator, []))[1].append(q)
    for a, group in groups.values():
        if len(group) > 1:
            yield a, tuple(group)


@fusion(
    _groups,
    producers=(trace_hutchinson, diagonal_hutchinson, trace_xtrace, diagonal_xdiag),
    proof="Structax.RandNLA.shared_probe_linearity",
    reference="Hutchinson (1989); Epperly, Tropp and Webber (2024)",
)
def shared_probes(a: Operator, queries):
    """Share the probe block and its image, retaining each query’s diagnostics.

    Counts must match for exchangeable projectors, whose leave-one-out basis
    changes with the count. Different counts are kept separate to preserve
    fixed-key draws.
    """
    if isinstance(queries[0].method, Hutchinson):
        count = max(q.method.probes for q in queries)
        probes = sign_probes(a, queries[0].key, count)
        images = operator_product(a, queries[0].method)(probes)
        for q in queries:
            z, y = probes[:, : q.method.probes], images[:, : q.method.probes]
            samples = (
                k.sum(k.conj(z) * y, axis=0)
                if isinstance(q, Trace)
                else diagonal_probe_samples(q, z, y)
            )
            yield _mean(samples)
    else:
        if len({q.method.probes for q in queries}) != 1:
            raise Unsupported("shared exchangeable estimators need matching probe counts")
        if any(isinstance(q, DiagonalEntries) and q.offset for q in queries):
            raise Unsupported("XDiag needs the main diagonal")
        if a.shape[0] != a.shape[1]:
            raise Unsupported("exchangeable sharing needs a square operator")
        probes, images, basis, projectors = exchangeable_sketch(
            a, queries[0].method, queries[0].key
        )
        projected = operator_product(a, queries[0].method)(basis)
        adjoint = operator_product(a.H, queries[0].method)(basis)
        for q in queries:
            diagonal = isinstance(q, DiagonalEntries)
            yield _mean(
                exchangeable_samples(
                    probes,
                    images,
                    basis,
                    projectors,
                    adjoint if diagonal else projected,
                    diagonal=diagonal,
                )
            )


def _trace_log(query):
    return (
        isinstance(query, Trace)
        and isinstance(query.method, SLQ)
        and isinstance(query.operator, Applied)
        and query.operator.function.name == "log"
    )


def _logdet_query(query):
    return LogDet(operator=query.operator.operand, method=query.method, key=query.key)


@reduction(
    Trace,
    method=SLQ,
    proof="Structax.Spectral.logdet_slq",
    reference="Ubaru, Chen and Saad (2017), stochastic Lanczos quadrature",
)
def trace_log_slq(a: Applied, method: SLQ, key: Array) -> Array:
    """Estimate tr(log A) with the same quadrature as logdet(A)."""
    if a.function.name != "log":
        raise Unsupported("this SLQ trace rule requires log(A)")
    if method.solve is None and method.derivative == "quadrature":
        raise Unsupported("default SLQ trace(log(A)) uses trace_function_slq")
    return ask(LogDet(operator=a.operand, method=method, key=key))


@derivative(
    Trace,
    specializes=trace_pullback,
    where=_trace_log,
    proof="Structax.Derivatives.log_gauss_quadrature",
)
def trace_log_slq_pullback(query: Trace, value, cotangent) -> Pullback:
    """Differentiate the same fixed-key log quadrature through the operand."""
    if query.method.derivative != "quadrature":
        raise Unsupported("SLQ trace(log(A)) derivatives require derivative='quadrature'")
    variation = slq_variation(_logdet_query(query))
    return Pullback({}, lambda operator: cotangent * variation(operator.operand))


@tangent(
    Trace,
    specializes=trace_tangent,
    where=_trace_log,
    proof="Structax.Derivatives.log_gauss_quadrature",
)
def trace_log_slq_tangent(query: Trace, value, d):
    """Forward variation of the same fixed-key log quadrature."""
    if query.method.derivative != "quadrature":
        raise Unsupported("SLQ trace(log(A)) derivatives require derivative='quadrature'")
    variation = slq_variation(_logdet_query(query))
    return d(lambda q: variation(q.operator.operand))


def _slq_groups(queries, identify):
    groups = {}
    for q in queries:
        if (
            isinstance(q, (LogDet, LogAbsDet, SLogDet)) and isinstance(q.method, SLQ)
        ) or _trace_log(q):
            operator = q.operator.operand if _trace_log(q) else q.operator
            tag = identify(operator), identify(q.key), identify(q.method)
            groups.setdefault(tag, (operator, []))[1].append(q)
    for a, group in groups.values():
        if len(group) > 1:
            yield a, tuple(group)


@fusion(
    _slq_groups,
    producers=(),
    when=positive_definite,
    proof="Structax.Spectral.logdet_slq",
    reference="Ubaru, Chen and Saad (2017), stochastic Lanczos quadrature",
)
def shared_lanczos(a: Operator, queries):
    """Reuse one Lanczos projection for log determinant variants with the same key."""
    if positive_definite not in properties_of(a):
        raise Unsupported("SLQ log determinant needs a positive definite operator")
    q = queries[0]
    probes = sign_probes(a, q.key, q.method.probes)
    n = int(a.shape[0])
    if n:
        projection = k.lanczos_tridiagonal(
            operator_product(a, q.method), probes, steps=min(n, q.method.steps)
        )
        nodes, weights = k.gauss_quadrature(projection.diagonal, projection.off_diagonal)
        valid = k.all(k.isfinite(nodes) & (nodes > 0))
        samples = n * k.sum(weights * k.log(k.where(nodes > 0, nodes, float("nan"))), axis=0)
    else:
        samples = k.sum(k.real(probes), axis=0)
        valid = k.all(k.isfinite(samples))
    for query in queries:
        value = guard(_mean(samples), require(valid))
        yield (
            (k.constant(value=1, dtype=working_precision(a)), value)
            if isinstance(query, SLogDet)
            else value
        )


rules = (
    shared_probes,
    shared_lanczos,
    trace_log_slq,
    trace_log_slq_pullback,
    trace_log_slq_tangent,
)
