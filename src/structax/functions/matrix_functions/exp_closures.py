"""Exact exponential actions on inverse, direct-sum and thin-product expressions."""

from dataclasses import replace
from math import log

import numpy as np

from ... import kernels
from ...calculus import derivatives, protocols, tangents
from ...checks import structure_tolerance
from ...ir import ask, guard, require, verify_promise
from ...kernels.linalg import semisep_matrix_exponential as matrix_exponential
from ...operators import (
    AppliedFunction,
    BlockDiagonal,
    Dense,
    Diagonal,
    Identity,
    Inverse,
    Product,
    Zero,
    block_diag,
    dense,
    diag,
    identity,
)
from ...planner.internal_queries import ResidualAction
from ...properties import hermitian, invertible
from ...queries import (
    Apply,
    DiagonalEntries,
    Entries,
    LogAbsDet,
    QuadraticForm,
    Query,
    Trace,
    apply,
    dense_entries,
    trace,
    working_precision,
)
from ...rules.core import Pullback, derivative, fact, properties_of, reduction, tangent
from ...rules.forwarding import as_original, forward_query
from ..determinant import logabsdet_exp
from .derivatives import matrix_function_pullback, matrix_function_tangent
from .scalar import expm
from .schur_parlett import function_result

_PREFIX = "Structax.ExpClosures."
_QUERIES = (Apply, DiagonalEntries, Trace, QuadraticForm, Entries)


def _exp(a):
    return isinstance(a, AppliedFunction) and a.function.name == "expm"


@fact(invertible, where=_exp, proof=_PREFIX + "exp_invertible")
def exponential_invertible(a: AppliedFunction):
    """A square exponential is a unit, with inverse exp(-A)."""
    return ()


def _blocks(a):
    return isinstance(a, BlockDiagonal) and all(p.shape[0] == p.shape[1] for p in a.blocks)


def _thin(a):
    return (
        isinstance(a, Product)
        and len(a.factors) == 2
        and all(isinstance(p, Dense) for p in a.factors)
        and (int(a.factors[0].shape[1]) < int(a.shape[0]) or a.factors[1].orientation == "adjoint")
    )


def _thin_factors(a, sign):
    left, right = a.factors
    r = int(left.shape[1])
    dtype = working_precision(a)
    u = kernels.astype(left.in_orientation(left.matrix), dtype=dtype) * sign
    w = kernels.astype(right.in_orientation(right.matrix), dtype=dtype)
    if not r:
        return u, kernels.zeros((0, 0), dtype=dtype, like=u), w
    g = w @ u
    # The upper-right block is the entire φ₁ series, including at a zero root.
    top = kernels.concatenate((g, kernels.eye(n=r, dtype=dtype)), axis=1)
    augmented = kernels.concatenate((top, kernels.zeros(top.shape, dtype=dtype, like=top)))
    phi = matrix_exponential(augmented)[:r, r:]
    return u, phi, w


def _dense_exponential(entries):
    """Remove a real scalar shift before scaling and squaring near a scalar matrix."""
    if not int(entries.shape[0]):
        return entries
    shift = entries[0, 0].real
    eye = kernels.eye(n=entries.shape[0], dtype=entries.dtype)
    centered = entries - shift * eye
    # Both exponentials must be representable separately. Outside this range,
    # preserve the backend's scaling policy for the original matrix.
    bound = 0.5 * log(np.finfo(entries.dtype).max)
    radius = kernels.max(kernels.sum(kernels.abs(centered), axis=1))
    shift = kernels.where((radius < kernels.abs(shift)) & (kernels.abs(shift) < bound), shift, 0)
    return kernels.exp(shift) * matrix_exponential(entries - shift * eye)


def _form(a, sign, *, differentiate=False):
    if _blocks(a):
        return block_diag(*(_form(p, sign, differentiate=differentiate) for p in a.blocks))
    if _thin(a):
        u, phi, w = _thin_factors(a, sign)
        return identity(a.shape[0], dtype=u.dtype) + dense(u) @ dense(phi) @ dense(w)
    if isinstance(a, Zero):
        return identity(a.shape[0], dtype=working_precision(a))
    if isinstance(a, Identity):
        scale = kernels.exp(kernels.constant(value=sign, dtype=working_precision(a)))
        return a * scale
    if isinstance(a, Diagonal):
        values = a.checked_values()
        if a.orientation in ("adjoint", "conjugate"):
            values = kernels.conj(values)
        result = kernels.exp(sign * kernels.astype(values, dtype=working_precision(a)))
        return diag(guard(result, require(kernels.all(kernels.isfinite(result)))))
    if isinstance(a, Dense) or differentiate:
        entries = ask(dense_entries(a))
        entries = kernels.astype(entries, dtype=working_precision(a))
        if isinstance(a, Dense) and hermitian in properties_of(a) and int(a.shape[0]):
            # Preserve the Hermitian promise check of the spectral action.
            scale = kernels.max(kernels.abs(entries))
            matches = (
                kernels.abs(entries - entries.conj().T)
                <= structure_tolerance(a.shape[0], entries.dtype) * scale
            )
            entries = guard(entries, verify_promise(hermitian, a, kernels.all(matches)))
        value = _dense_exponential(sign * entries)
        return dense(guard(value, require(kernels.all(kernels.isfinite(value)))))
    return expm(a if sign == 1 else -a)


def _inverse(query):
    a = query.operator
    return query.method is None and isinstance(a, Inverse) and _exp(a.operand)


def _block_exp(query):
    return query.method is None and _exp(query.operator) and _blocks(query.operator.operand)


def _thin_exp(query):
    return query.method is None and _exp(query.operator) and _thin(query.operator.operand)


def _representation(operator, *, differentiate=False):
    if isinstance(operator, Inverse):
        return _form(operator.operand.operand, -1, differentiate=differentiate)
    return _form(operator.operand, 1, differentiate=differentiate)


def _evaluate(query, operator, *, differentiate=False):
    if isinstance(query, Apply):
        inverse = isinstance(operator, Inverse)
        base = operator.operand.operand if inverse else operator.operand
        if _thin(base):
            u, phi, w = _thin_factors(base, -1 if inverse else 1)
            return function_result(query, query.vector + u @ (phi @ (w @ query.vector)))
    form = _representation(operator, differentiate=differentiate)
    if isinstance(query, Entries) and isinstance(form, BlockDiagonal):
        return protocols.entries_blocks.body(form, query.rows, query.cols)
    return forward_query(query, form)


@reduction(_QUERIES, batchable=True, where=_inverse, proof=_PREFIX + "inv_exp")
def inverse_exponential(query: Query):
    """Answer the original inverse query by applying the negative exponential."""
    return _evaluate(query, query.operator)


@reduction(_QUERIES, batchable=True, where=_block_exp, proof=_PREFIX + "exp_block_diag")
def exponential_blocks(query: Query):
    """Evaluate the function on each square summand."""
    return _evaluate(query, query.operator)


@reduction(Apply, batchable=True, where=_thin_exp, proof=_PREFIX + "exp_low_rank_action")
def exponential_low_rank(query: Apply):
    """Apply I + U φ₁(Vᴴ U) Vᴴ with a rank-sized block exponential."""
    return _evaluate(query, query.operator)


@reduction(ResidualAction, where=_exp, batchable=True, proof=_PREFIX + "inv_exp")
def exponential_residual(a: AppliedFunction, vector):
    """Apply the original positive exponential for the solve's backward error."""
    return _evaluate(apply(a, vector), a, differentiate=True)


def _closure_tangent(query, value, d):
    """Differentiate the exact reduced expression, including its RHS."""
    return d(lambda q: _evaluate(q, q.operator, differentiate=True))


def _closure_pullback(query, value, cotangent, *, original):
    """Transpose the reduced expression under the real Hilbert pairing."""

    def scalar(operator):
        result = _evaluate(original, operator, differentiate=True)
        return kernels.real(kernels.sum(kernels.conj(cotangent) * result))

    arguments = {}
    if isinstance(original, (Apply, QuadraticForm)):
        form = _representation(original.operator)
        if isinstance(original, QuadraticForm):
            b = original.vector
            response = kernels.conj(cotangent) * ask(apply(form, b), per_column=True)
            response += cotangent * ask(apply(form.H, b), per_column=True)
        else:
            response = ask(apply(form.H, cotangent), per_column=True)
        arguments["vector"] = as_original(response, original.vector.dtype)
    return Pullback(arguments, scalar)


def closure_differentials(function_differentials):
    """Specialize the registered entry differentials for the selected closure."""
    matrix_rules = {r.name: r for r in function_differentials}
    for kind, prefix in (
        (Apply, "apply"),
        (DiagonalEntries, "diagonal"),
        (Trace, "trace"),
        (QuadraticForm, "quadratic_form"),
        (Entries, "entries"),
    ):
        for decorator, suffix, base, body in (
            (tangent, "tangent", tangents, _closure_tangent),
            (derivative, "pullback", derivatives, _closure_pullback),
        ):
            name = f"{prefix}_{suffix}"
            ordinary = getattr(protocols if kind is Entries else base, name)
            parent = (
                (matrix_function_tangent if decorator is tangent else matrix_function_pullback)
                if kind is Apply
                else matrix_rules.get(f"matrix_function_{name}", ordinary)
            )
            closures = [
                (inverse_exponential, _inverse, ordinary),
                (exponential_blocks, _block_exp, parent),
            ]
            if kind is Apply:
                closures.append((exponential_low_rank, _thin_exp, parent))
            for producer, predicate, general in closures:
                rule = decorator(
                    kind,
                    where=predicate,
                    specializes=general,
                    proof=producer.proof + "_differential",
                )(body)
                yield replace(rule, name=f"{producer.name}_{name}")


def _trace_child(q):
    return trace(q.operator.operand)


@tangent(
    LogAbsDet,
    producers=(logabsdet_exp,),
    specializes=tangents.logabsdet_tangent,
    via=_trace_child,
    proof=_PREFIX + "logabsdet_exp_differential",
)
def logabsdet_exp_tangent(query, value, d, *, delegate):
    """Differentiate Re tr(A) with the trace plan's retained operands."""
    return kernels.real(delegate(value, lambda f: d(lambda q: f(_trace_child(q)))))


@derivative(
    LogAbsDet,
    producers=(logabsdet_exp,),
    specializes=derivatives.logabsdet_pullback,
    via=_trace_child,
    proof=_PREFIX + "logabsdet_exp_differential",
)
def logabsdet_exp_pullback(query, value, cotangent, *, delegate):
    """Pair the trace differential with the real scalar cotangent."""
    back = delegate(value, cotangent)
    return Pullback({}, lambda a: back.scalar(a.operand))


rules = (
    exponential_invertible,
    exponential_residual,
    inverse_exponential,
    exponential_blocks,
    exponential_low_rank,
    logabsdet_exp_tangent,
    logabsdet_exp_pullback,
)
