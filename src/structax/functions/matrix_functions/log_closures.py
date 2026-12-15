"""Logarithms of positive definite matrices: the trace and tensor products.

Both identities hold on the positive definite cone only. The determinant of an indefinite
matrix can be positive although its principal logarithm does not exist, and the product of
two negative definite factors is positive definite although neither factor has one."""

from dataclasses import replace
from math import sqrt

from ... import kernels
from ...calculus.closure_parts import hermitian_evidence
from ...checks import column_norm, pivot_tolerance
from ...ir import ask, guard, require
from ...operators import (
    AppliedFunction,
    BlockDiagonal,
    Diagonal,
    Identity,
    Kronecker,
    Sum,
    Triangular,
    kron_sum,
    same,
)
from ...properties import positive_definite
from ...queries import (
    Apply,
    DiagonalEntries,
    QuadraticForm,
    Query,
    Trace,
    dense_entries,
    diagonal,
    logdet,
    trace,
)
from ...rules import forms as factored_forms
from ...rules.core import Pullback, derivative, properties_of, reduction, tangent
from ...rules.forwarding import as_original, forward_query
from ._common import Array
from .derivatives import matrix_function_pullback, matrix_function_tangent
from .exact import stored_sum

_PREFIX = "Structax.MatFuncKron."


def _definite(a):
    return positive_definite in properties_of(a)


def _positive_log(a):
    return isinstance(a, AppliedFunction) and a.function.name == "logm" and _definite(a.operand)


def _trace_log(query):
    return query.method is None and _positive_log(query.operator)


def _pivot_parts(a):
    """The parts whose Cholesky pivots show whether a positive definite A is singular."""
    if not _definite(a):
        return ()
    if isinstance(a, Kronecker):
        parts = a.factors
    elif isinstance(a, BlockDiagonal):
        parts = a.blocks
    elif isinstance(a, Sum) and len(a.terms) == 1:
        parts = a.terms
    elif stored_sum(a):
        return (a,)
    else:
        return ()
    found = []
    for part in parts:
        for leaf in _pivot_parts(part):
            if not any(same(leaf, other) for other in found):
                found.append(leaf)
    return tuple(found)


def _pivot_forms(a):
    return tuple(
        factored_forms.FormRequest(part, factored_forms.sqrt_factor)
        for part in _pivot_parts(a.operand)
        if int(part.shape[0])
    )


def _separated_pivots(root):
    """Whether the pivots of a root S of A = S Sᴴ exceed the rounding error of the largest.
    A Cholesky factorization accepts a singular matrix with a last pivot of size √ε. The
    columns of a root from an eigendecomposition have the lengths √λ instead."""
    if isinstance(root, (Triangular, Diagonal, Identity)):
        pivots = kernels.abs(ask(diagonal(root)))
    else:
        pivots = column_norm(ask(dense_entries(root)))
    floor = sqrt(pivot_tolerance(root.shape[0], pivots.dtype)) * kernels.max(pivots)
    return require(kernels.all(kernels.isfinite(pivots) & (pivots > floor)))


@reduction(
    Trace,
    where=_positive_log,
    forms=_pivot_forms,
    proof=_PREFIX + "trace_log",
)
def trace_log(a: AppliedFunction, forms):
    """The trace of the logarithm of a positive definite matrix is its log determinant.

    A Cholesky determinant reads one triangle, so every stored matrix promised Hermitian
    is compared with its adjoint. A numerically singular matrix is `UNRESOLVED`."""
    value: Array = ask(logdet(a.operand))
    statuses = [require(kernels.isfinite(value)), *hermitian_evidence(a.operand)]
    for form in forms:
        parts = factored_forms.sqrt_factor.parts(form)
        assert parts is not None
        (root,) = parts
        statuses.append(_separated_pivots(root))
    return as_original(guard(value, *statuses), trace(a).output_spec(frozenset())[1])


def _determinant(query):
    return logdet(query.operator.operand)


def trace_differentials(function_differentials):
    """Specialize the registered trace differentials of a matrix function."""
    general = {rule.name: rule for rule in function_differentials}

    @tangent(
        Trace,
        where=_trace_log,
        producers=(trace_log,),
        specializes=general["matrix_function_trace_tangent"],
        via=_determinant,
        proof=_PREFIX + "trace_log_differential",
    )
    def trace_log_tangent(query, value, d, *, delegate):
        """Differentiate log det A with the factors kept by the determinant."""
        change = delegate(kernels.real(value), lambda f: d(lambda q: f(_determinant(q))))
        return as_original(change, value.dtype)

    @derivative(
        Trace,
        where=_trace_log,
        producers=(trace_log,),
        specializes=general["matrix_function_trace_pullback"],
        via=_determinant,
        proof=_PREFIX + "trace_log_differential",
    )
    def trace_log_pullback(query, value, cotangent, *, delegate):
        """Pair tr(A⁻¹ dA) with the real part of the cotangent."""
        back = delegate(kernels.real(value), kernels.real(cotangent))
        return Pullback({}, lambda a: back.scalar(a.operand))

    return trace_log_tangent, trace_log_pullback


def _log_product(query):
    a = query.operator
    return (
        query.method is None
        and not isinstance(query, Trace)
        and _positive_log(a)
        and isinstance(a.operand, Kronecker)
        and all(map(_definite, a.operand.factors))
    )


def _distribute(a):
    return kron_sum(*(a.function(part) for part in a.operand.factors))


def _child(query):
    return replace(query, operator=_distribute(query.operator))


@reduction(Query, where=_log_product, batchable=True, proof=_PREFIX + "log_kronecker")
def log_kronecker(query: Query):
    """The logarithm of a product of positive definite tensor factors is the Kronecker
    sum of their logarithms. A factor that is not promised positive definite is left to
    the spectrum of the product, since its own logarithm may not exist. The logarithm of
    each factor checks its symmetry and its spectrum."""
    return forward_query(query, _distribute(query.operator))


def _log_kronecker_pullback(query, value, cotangent, *, delegate):
    """Differentiate each logarithm on its own axis and transpose their Kronecker sum."""
    back = delegate(value, cotangent)
    return Pullback(back.arguments, lambda a: back.scalar(_distribute(a)))


def _log_kronecker_tangent(query, value, d, *, delegate):
    """Differentiate each logarithm on its own axis and add the variations."""
    return delegate(value, lambda f: d(lambda q: f(_child(q))))


def kronecker_differentials(function_differentials):
    """The differentials of each query, in place of those in the product's eigenbasis."""
    general = {rule.name: rule for rule in function_differentials}
    general |= {
        "matrix_function_apply_tangent": matrix_function_tangent,
        "matrix_function_apply_pullback": matrix_function_pullback,
    }
    for kind, name in (
        (Apply, "apply"),
        (DiagonalEntries, "diagonal"),
        (QuadraticForm, "quadratic_form"),
    ):
        for decorator, suffix, body in (
            (tangent, "tangent", _log_kronecker_tangent),
            (derivative, "pullback", _log_kronecker_pullback),
        ):
            rule = decorator(
                kind,
                where=_log_product,
                producers=(log_kronecker,),
                specializes=general[f"matrix_function_{name}_{suffix}"],
                via=_child,
                proof=_PREFIX + "log_kronecker_differential",
            )(body)
            yield replace(rule, name=f"log_kronecker_{name}_{suffix}")


def log_rules(function_differentials):
    """The logarithm identities with differentials that specialize the registered ones."""
    return (
        trace_log,
        *trace_differentials(function_differentials),
        log_kronecker,
        *kronecker_differentials(function_differentials),
    )
