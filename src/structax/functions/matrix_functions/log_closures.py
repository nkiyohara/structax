"""Logarithms of positive definite matrices: the trace and tensor products.

Both identities hold on the positive definite cone only. The determinant of an indefinite
matrix can be positive although its principal logarithm does not exist, and the product of
two negative definite factors is positive definite although neither factor has one."""

from dataclasses import replace
from typing import Any

from ... import kernels
from ...calculus.cancellation import resolved_diagonal, term_scale
from ...calculus.kronecker import kron_axes
from ...calculus.lowrank import thin_parts
from ...calculus.symmetry import hermitian_evidence, stored_in_full
from ...checks import pivot_tolerance
from ...ir import ask, guard, require, verify_promise
from ...operators import (
    AppliedFunction,
    BlockDiagonal,
    Diagonal,
    Factored,
    Identity,
    Inverse,
    Kronecker,
    Leaf,
    Sum,
    dense,
    inv,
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
    eigvals,
    logdet,
    solve,
    trace,
    working_precision,
)
from ...rules.core import Pullback, derivative, properties_of, reduction, tangent
from ...rules.forms import diagonal_expression, gram_factor, positive_literal
from ...rules.forwarding import as_original, forward_query
from ._common import Array
from .derivatives import matrix_function_pullback, matrix_function_tangent

_PREFIX = "Structax.MatFuncKron."


def _definite(a):
    return positive_definite in properties_of(a)


def _positive_log(a):
    return isinstance(a, AppliedFunction) and a.function.name == "logm" and _definite(a.operand)


def _update_parts(a):
    """The base B and the thin factors (w, L, R) of a sum A = B + Σ w L R."""
    if not isinstance(a, Sum):
        return None
    base, updates = [], []
    for weight, term in zip(a.weights, a.terms, strict=True):
        thin = thin_parts(term)
        if thin is None:
            base.append((weight, term))
        else:
            updates.append((weight, *thin))
    if not base or not updates:
        return None
    (weight, term), *more = base
    single = not more and type(weight) is int and weight == 1
    return (term if single else Sum(*zip(*base, strict=True))), updates


def _decided(a):
    """Whether the determinant of A comes with a test of its definiteness. Its sign alone
    cannot show two negative eigenvalues, nor the sign of either factor of a product. Other
    logarithms read every eigenvalue."""
    if not _definite(a):
        return False
    if isinstance(a, Factored):
        return _decided(a.operator)
    if isinstance(a, Inverse):
        return _decided(a.operand)
    if isinstance(a, Kronecker):
        return all(map(_decided, a.factors))
    if isinstance(a, BlockDiagonal):
        return all(map(_decided, a.blocks))
    if isinstance(a, Leaf) or _definite(replace(a, properties=frozenset())):
        return True
    if not isinstance(a, Sum):
        return False
    if stored_in_full(a):
        return True
    parts = kron_axes(a)
    if parts is not None:
        return not parts[3]
    parts = _update_parts(a)
    return parts is not None and (isinstance(parts[0], Diagonal) or _definite(parts[0]))


def _decided_log(a):
    return _positive_log(a) and _decided(a.operand)


def _trace_log(query):
    return query.method is None and _decided_log(query.operator)


def _factorized_parts(a):
    """The parts of a positive definite A whose determinants are found separately, each
    once. The entries of a diagonal and the values of another function are known to their
    own relative accuracy and need no factorization, but those of a sum can cancel."""
    if isinstance(a, AppliedFunction) or not int(a.shape[0]):
        return ()
    if isinstance(a, Kronecker):
        parts = a.factors
    elif isinstance(a, BlockDiagonal):
        parts = a.blocks
    elif isinstance(a, Factored):
        parts = (a.operator,)
    elif isinstance(a, Inverse):
        parts = (a.operand,)
    elif isinstance(a, Sum) and len(a.terms) == 1:
        parts = a.terms
    else:
        return () if diagonal_expression(a) and not isinstance(a, Sum) else (a,)
    found: list[Any] = []
    for part in parts:
        for leaf in _factorized_parts(part):
            if not any(same(leaf, other) for other in found):
                found.append(leaf)
    return tuple(found)


def _definite_update(a):
    """Statuses that show whether a promised A = B + L R with definite B is definite.

    B^(-1/2) A B^(-1/2) is congruent to A and has the eigenvalues of I + B⁻¹ L R. Apart from
    ones, these are the eigenvalues of the small matrix I + R B⁻¹ L."""
    parts = None if diagonal_expression(a) else _update_parts(a)
    if parts is None or _definite(replace(a, properties=frozenset())):
        return ()
    base, updates = parts
    statuses = []
    if not _definite(base):
        values = kernels.real(ask(diagonal(base)))
        statuses.append(require(kernels.all(values > 0)))
    left = kernels.concatenate([w * ask(dense_entries(part)) for w, part, _ in updates], axis=1)
    right = kernels.concatenate([ask(dense_entries(part)) for _, _, part in updates], axis=0)
    solved: Array = ask(solve(base, left))
    core = kernels.eye(n=left.shape[1], dtype=solved.dtype) + right @ solved
    values = kernels.real(ask(eigvals(dense(core))))
    finite = kernels.all(kernels.isfinite(values))
    positive = verify_promise(positive_definite, a, kernels.all(values > 0) | ~finite)
    return *statuses, require(finite), positive, *values.guards


def _inverse_bound(a):
    """An upper bound on ‖A⁻¹‖ for a positive definite A, from its inverse. No single
    entry gives one, since the vector of the smallest eigenvalue can spread over all rows."""
    if stored_in_full(a):
        # The largest row sum is far below the trace where many eigenvalues are small.
        rows = kernels.sum(kernels.abs(ask(dense_entries(inv(a)))), axis=1)
        return kernels.max(rows), rows
    inverse = kernels.abs(ask(diagonal(inv(a))))
    bound = kernels.sum(inverse)
    if isinstance(a, Sum) and all(map(positive_literal, a.weights)):
        shifts = [
            (w, part)
            for w, part in zip(a.weights, a.terms, strict=True)
            if isinstance(part, (Diagonal, Identity))
        ]
        others = [part for part in a.terms if not isinstance(part, (Diagonal, Identity))]
        if len(shifts) == 1 and all(gram_factor(part) is not None for part in others):
            # D + X Xᴴ has no eigenvalue below the smallest of a positive D.
            ((weight, part),) = shifts
            entries = weight * kernels.real(ask(diagonal(part)))
            least = -kernels.max(-entries)
            positive = least > 0
            least = 1 / kernels.where(positive, least, 1)
            bound = kernels.where(positive & (least < bound), least, bound)
    return bound, inverse


def _resolved_determinant(a):
    """Statuses that show whether the smallest eigenvalue of A exceeds the rounding error of
    a factorization. Upper bounds on both norms give one on the condition number, which the
    direction of the smallest eigenvector cannot affect. The pivots of a factorization do
    not give one: they can all be one while the smallest eigenvalue is 4⁻ⁿ."""
    if diagonal_expression(a):
        return (require(resolved_diagonal(a)),)
    rounding = pivot_tolerance(a.shape[0], working_precision(a))
    parts = kron_axes(a)
    if parts is not None and not parts[3]:
        # The spectrum is read from the axes, which is cheaper than an inverse.
        # The rounding error of each axis stays when the spectra of the axes cancel.
        values = kernels.real(ask(eigvals(a)))
        floor = rounding * kernels.maximum(kernels.max(kernels.abs(values)), term_scale(a))
        return require(kernels.all(kernels.isfinite(values) & (values > floor))), *values.guards
    # The bound of a sum adds those of its terms, so it also covers their cancellation.
    norm = a.norm_bound()
    if norm is None:
        norm = kernels.sum(kernels.abs(ask(diagonal(a))))
        if isinstance(a, Sum):
            norm = kernels.maximum(norm, term_scale(a))
    bound, inverse = _inverse_bound(a)
    resolved = kernels.all(kernels.isfinite(inverse)) & (norm * bound * rounding < 1)
    return require(resolved), *inverse.guards


@reduction(Trace, where=_decided_log, proof=_PREFIX + "trace_log")
def trace_log(a: AppliedFunction):
    """The trace of the logarithm of a positive definite matrix is its log determinant.

    A determinant can read one triangle, so every promise of symmetry is compared with the
    stored entries. A numerically singular matrix is `UNRESOLVED`."""
    value: Array = ask(logdet(a.operand))
    statuses = [
        require(kernels.isfinite(value)),
        *hermitian_evidence(a.operand),
    ]
    for part in _factorized_parts(a.operand):
        statuses += _resolved_determinant(part)
        statuses += _definite_update(part)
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
