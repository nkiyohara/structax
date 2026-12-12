"""Shared stochastic probe and Lanczos rules."""

from __future__ import annotations

from .. import kernels as k
from ..calculus.derivatives import slq_variation, trace_pullback
from ..calculus.named import (
    diagonal_probe_samples,
    diagonal_xdiag,
    exchangeable_samples,
    exchangeable_sketch,
    operator_product,
    sign_probes,
    trace_xtrace,
)
from ..calculus.tangents import trace_tangent
from ..errors import Unsupported
from ..ir import ask, guard, measure, require
from ..methods import SLQ, Hutchinson, XDiag, XTrace
from ..operators import AppliedFunction, Array, Operator
from ..properties import positive_definite
from ..queries import DiagonalEntries, LogAbsDet, LogDet, SLogDet, Trace, working_precision
from ..rules.core import Pullback, derivative, fusion, properties_of, reduction, tangent
from .named import diagonal_hutchinson, trace_hutchinson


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
                identify(q.method.inner_method),
                family,
                q.method.num_probes,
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
        count = max(q.method.num_probes for q in queries)
        probes = sign_probes(a, queries[0].key, count)
        images = operator_product(a, queries[0].method)(probes)
        for q in queries:
            z, y = probes[:, : q.method.num_probes], images[:, : q.method.num_probes]
            samples = (
                k.sum(k.conj(z) * y, axis=0)
                if isinstance(q, Trace)
                else diagonal_probe_samples(q, z, y)
            )
            yield _mean(samples)
    else:
        if len({q.method.num_probes for q in queries}) != 1:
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
        and isinstance(query.operator, AppliedFunction)
        and query.operator.function.name == "logm"
    )


def _logdet_query(query):
    return LogDet(operator=query.operator.operand, method=query.method, key=query.key)


@reduction(
    Trace,
    method=SLQ,
    proof="Structax.Spectral.logdet_slq",
    reference="Ubaru, Chen and Saad (2017), stochastic Lanczos quadrature",
)
def trace_log_slq(a: AppliedFunction, method: SLQ, key: Array) -> Array:
    """Estimate tr(log A) with the same quadrature as logdet(A)."""
    if a.function.name != "logm":
        raise Unsupported("this SLQ trace rule requires log(A)")
    if method.inner_method is None and method.derivative == "quadrature":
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
    probes = sign_probes(a, q.key, q.method.num_probes)
    n = int(a.shape[0])
    if n:
        projection = k.lanczos_tridiagonal(
            operator_product(a, q.method), probes, steps=min(n, q.method.num_steps)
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
