"""Fréchet actions, tangents and pullbacks with fixed spectral data."""

from dataclasses import replace
from typing import Any

from ... import kernels
from ...checks import tolerance as roundoff
from ...errors import Unsupported
from ...operators import Applied, diag
from ...properties import unitary
from ...queries import Apply, Diag, Quad, Trace, diagonal
from ...rules import derivatives, shapes, tangents
from ...rules.closure import as_original
from ...rules.core import Pullback, derivative, properties_of, tangent
from ...rules.derivatives import function_chain
from ._common import Array, _on_basis
from .exact import _exact_function_query, _schur_parts, _spectral_parts
from .scalar import _domain, _sin, sin
from .schur_parlett import cluster_labels, hermite, polynomial_action, reorder, spectrum

DALECKII_KREIN = "Ju. L. Daleckii and S. G. Krein, 1965; Higham, Functions of Matrices, §3.2"


FRECHET = f"{DALECKII_KREIN}; N. J. Higham, Functions of Matrices, 2008, §3.1"


def _apply_where(q):
    return isinstance(q.operator, Applied)


def _function_basis(a):
    base, functions = function_chain(a)
    parts = shapes.eigen.parts(base)
    if parts is None or unitary not in properties_of(parts[0]):
        return None
    first, *rest = functions
    current = first(base)
    basis, values, mapped = _spectral_parts(current, base)
    stages = [(first, values, mapped)]
    for function in rest:
        current = function(current)
        values, mapped = spectrum(current, mapped)
        stages.append((function, values, mapped))
    return base, basis, stages


def _divided_difference(function, values, mapped, node, image):
    gap = values - node
    nonzero = kernels.ne(gap, 0)
    quotient = (mapped - image) / kernels.where(nonzero, gap, 1)
    if function is sin:
        # For nearby nodes, use the average endpoint cosine times tan(h)/h,
        # where h is half the gap. This also gives the slope at a repeated node.
        close = kernels.abs(gap) <= 1
        half_gap = kernels.where(close, gap * 0.5, 0)
        distinct = kernels.ne(half_gap, 0)
        denominator = kernels.where(distinct, half_gap, 1) * kernels.cos(half_gap)
        factor = kernels.where(distinct, _sin(half_gap) / denominator, 1)
        cosine = kernels.cos(values) * 0.5 + kernels.cos(node) * 0.5
        return kernels.where(close, cosine * factor, quotient)
    midpoint = values * 0.5 + node * 0.5
    slope = function.slope(midpoint)
    # The midpoint slope has second-order error for neighbouring unequal nodes.
    # Use it only when the omitted term is at the level of rounding.
    scale = -kernels.maximum(-kernels.abs(values), -kernels.abs(node))
    if _domain(function) == "complex":
        scale = kernels.maximum(scale, 1)
    close = kernels.abs(gap) <= roundoff(1, values.dtype) ** 0.5 * scale
    close = kernels.where(kernels.isfinite(slope), close, False)
    return kernels.where(nonzero & kernels.eq(close, False), quotient, slope)


def _normal_action(varied, vector, parts):
    base, basis, stages = parts
    variable, _ = function_chain(varied)
    return derivatives.projected_variation(
        base, variable, basis, stages, vector, _divided_difference
    )


def _frechet_data(a, held):
    if "nodes" in held:
        return "schur", hermite(a, held["nodes"], held["values"], held["labels"])
    parts = _function_basis(a)
    if parts is not None:
        return "normal", parts
    if shapes.schur.parts(a.operand) is None:
        raise Unsupported("a matrix-function derivative needs its saved eigen or Schur form")
    core, _, _ = _schur_parts(a.operand)
    values, _ = spectrum(a, kernels.diagonal(core), schur=True)
    if int(values.shape[0]):
        core, _, labels = reorder(core, cluster_labels(a.function, values))
        values, mapped = spectrum(a, kernels.diagonal(core), schur=True)
    else:
        mapped = values
        labels = kernels.arange(n=0)
    return "schur", hermite(a, values, mapped, labels)


def _linearization(a, b, varied, rhs, mode, data):
    if mode == "schur":
        return polynomial_action(varied.operand, rhs, *data)
    return _fixed_action(a, rhs, mode, data) + _normal_action(varied, b, data)


@tangent(
    Apply,
    where=_apply_where,
    proof="Structax.Derivatives.function",
    reference=FRECHET,
)
def matrix_function_tangent(query: Apply, value: Array, d: Any, *, held) -> Array:
    """Apply the Fréchet derivative, with the spectral data held fixed."""
    if query.method is not None:
        raise Unsupported("matrix-function action derivatives need the exact method")
    a, b = query.operator, query.vector
    mode, data = _frechet_data(a, held)

    def action(q):
        return as_original(_linearization(a, b, q.operator, q.vector, mode, data), value.dtype)

    return d(action)


@derivative(
    Apply,
    where=_apply_where,
    proof="Structax.Derivatives.function",
    reference=FRECHET,
)
def matrix_function_pullback(query: Apply, value: Array, cotangent: Array, *, held) -> Pullback:
    """Transpose the Fréchet action with the spectral data held fixed."""
    if query.method is not None:
        raise Unsupported("matrix-function action derivatives need the exact method")
    a, b = query.operator, query.vector
    mode, data = _frechet_data(a, held)
    adjoint = _fixed_action(a, cotangent, mode, data, adjoint=True)

    def scalar(operator):
        action = _linearization(a, b, operator, b, mode, data)
        action = as_original(action, value.dtype)
        return kernels.real(kernels.sum(kernels.conj(cotangent) * action))

    return Pullback({"vector": as_original(adjoint, b.dtype)}, scalar)


def _fixed_action(a, vector, mode, data, *, adjoint=False):
    if mode == "normal":
        _, basis, stages = data
        mapped = stages[-1][2]
        weights = kernels.conj(mapped) if adjoint else mapped
        coordinates = _on_basis(basis.H, vector)
        return _on_basis(basis, diag(weights).matvec(coordinates))
    nodes, coefficients = data
    coefficient = a.operand
    if adjoint:
        coefficient = coefficient.H
        nodes = kernels.conj(nodes)
        coefficients = [kernels.conj(c) for c in coefficients]
    return polynomial_action(coefficient, vector, nodes, coefficients)


def _function_diagonal(query, varied, mode, data):
    a = query.operator
    n = int(a.shape[0])
    row, col, length = query.span() if isinstance(query, Diag) else (0, 0, n)
    if not int(length):
        return kernels.zeros((0,), dtype=diagonal(a).result(frozenset())[1])

    def entry(i):
        column = kernels.one_hot(i + col, n=n, dtype=diagonal(a).result(frozenset())[1])
        if mode == "normal":
            image = _normal_action(varied, column, data)
        else:
            image = polynomial_action(varied.operand, column, *data)
        return kernels.gather(image, i + row)

    return kernels.map(entry, kernels.arange(n=length), count=length)


def _entry_function_tangent(query, value, d, *, held):
    """Take the requested entry contraction of the Fréchet derivative."""
    if isinstance(query, Diag) and not int(value.shape[0]):
        return kernels.zeros(value.shape, dtype=value.dtype, like=value)
    a = query.operator
    mode, data = _frechet_data(a, held)

    def variation(q):
        if isinstance(query, Quad):
            b = query.vector
            image = _linearization(a, b, q.operator, q.vector, mode, data)
            result = kernels.sum(kernels.conj(b) * image, axis=0)
            result += kernels.sum(kernels.conj(q.vector) * _fixed_action(a, b, mode, data), axis=0)
        else:
            result = _function_diagonal(query, q.operator, mode, data)
            if isinstance(query, Trace):
                result = kernels.sum(result)
        return as_original(result, value.dtype)

    return d(variation)


def _entry_function_pullback(query, value, cotangent, *, held):
    """Transpose the requested entry contraction of the Fréchet derivative."""
    if isinstance(query, Diag) and not int(value.shape[0]):
        return Pullback({}, lambda _: kernels.real(kernels.sum(cotangent)))
    a = query.operator
    mode, data = _frechet_data(a, held)
    arguments = {}
    if isinstance(query, Quad):
        b = query.vector
        image = _fixed_action(a, b, mode, data)
        adjoint = _fixed_action(a, b, mode, data, adjoint=True)
        response = kernels.conj(cotangent) * image + cotangent * adjoint
        arguments["vector"] = as_original(response, b.dtype)

    def scalar(operator):
        if isinstance(query, Quad):
            image = _linearization(a, b, operator, b, mode, data)
            result = kernels.sum(kernels.conj(b) * image, axis=0)
        else:
            result = _function_diagonal(query, operator, mode, data)
            if isinstance(query, Trace):
                result = kernels.sum(result)
        result = as_original(result, value.dtype)
        return kernels.real(kernels.sum(kernels.conj(cotangent) * result))

    return Pullback(arguments, scalar)


def _query_differentials():
    for query, forward, reverse in _ordinary_differentials:
        for rule, decorator, body in (
            (forward, tangent, _entry_function_tangent),
            (reverse, derivative, _entry_function_pullback),
        ):
            exact = decorator(
                query,
                specializes=rule,
                where=_exact_function_query,
                proof="Structax.Functions.frechet_block",
                reference=FRECHET,
            )(body)
            yield replace(exact, name="matrix_function_" + rule.name)


_ordinary_differentials = (
    (Trace, tangents.trace_tangent, derivatives.trace_pullback),
    (Diag, tangents.diagonal_tangent, derivatives.diagonal_pullback),
    (Quad, tangents.quad_tangent, derivatives.quad_pullback),
)
