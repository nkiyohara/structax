"""Fréchet actions, tangents and pullbacks with fixed spectral data."""

from dataclasses import replace
from typing import Any

from ... import checks, kernels
from ...calculus import derivatives, tangents
from ...calculus.derivatives import function_chain
from ...calculus.schur_values import schur_eigenvalues
from ...errors import Unsupported
from ...ir import guard, require
from ...operators import AppliedFunction, Factored, FunctionVariation, Triangular, diag
from ...properties import unitary
from ...queries import Apply, DiagonalEntries, QuadraticForm, Trace, diagonal
from ...rules import forms
from ...rules.core import Pullback, derivative, properties_of, reduction, tangent
from ...rules.forwarding import as_original
from ._common import Array, _on_basis
from .exact import _exact_function_query, _spectral_parts
from .krylov import apply_function_lanczos
from .scalar import _domain, _sin, sinm
from .schur_parlett import cluster_labels, hermite, polynomial_action, spectrum

DALECKII_KREIN = "Ju. L. Daleckii and S. G. Krein, 1965; Higham, Functions of Matrices, §3.2"


FRECHET = (
    f"{DALECKII_KREIN}; N. J. Higham, Functions of Matrices, SIAM 2008, §3.1; "
    "https://doi.org/10.1137/1.9780898717778"
)


def _apply_where(q):
    return isinstance(q.operator, AppliedFunction)


def _function_basis(a):
    base, functions = function_chain(a)
    parts = forms.eigen.parts(base)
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
    if function is sinm:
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
    close = kernels.abs(gap) <= checks.midpoint_tolerance(values.dtype, rule="frechet") * scale
    close = kernels.where(kernels.isfinite(slope), close, False)
    return kernels.where(nonzero & kernels.eq(close, False), quotient, slope)


def _frechet_data(a, held):
    if "nodes" in held:
        return "schur", hermite(a, held["nodes"], held["values"], held["labels"])
    parts = _function_basis(a)
    if parts is not None:
        return "normal", parts
    form = a.operand.factorization if isinstance(a.operand, Factored) else a.operand
    eigen = forms.eigen.parts(form)
    if eigen is not None and unitary in properties_of(eigen[0]):
        basis, values, mapped = _spectral_parts(a, form)
        return "normal", (a.operand, basis, [(a.function, values, mapped)])
    parts = forms.schur.parts(form)
    if parts is None:
        raise Unsupported("a matrix-function derivative needs its saved eigen or Schur form")
    _, core = parts
    entries = core.entries() if isinstance(core, Triangular) else core.in_orientation(core.matrix)
    lower = core.orientation in ("adjoint", "transpose")
    if isinstance(core, Triangular):
        lower = lower != core.lower
    if lower:
        entries = kernels.flip(entries, axis=(0, 1))
    values, mapped = spectrum(a, schur_eigenvalues(entries), schur=True)
    if int(values.shape[0]):
        labels = cluster_labels(a.function, values)
        order = kernels.argsort(labels)
        values, mapped, labels = (kernels.gather(x, order) for x in (values, mapped, labels))
    else:
        labels = kernels.arange(n=0)
    return "schur", hermite(a, values, mapped, labels)


def _linearization(a, b, varied, rhs, mode, data):
    return _fixed_action(a, rhs, mode, data) + _variation(a, varied, b, mode, data)


def _variation(fixed, varied, vector, mode, data):
    if mode == "normal":
        base, basis, stages = data
        variable = varied.operand if isinstance(base, Factored) else function_chain(varied)[0]
        return derivatives.projected_variation(
            base, variable, basis, stages, vector, _divided_difference
        )
    nodes, coefficients = data
    if not coefficients:
        return vector * 0
    # Horner evaluation of p([A,E;0,A]) on [0;b], keeping just the two
    # block vectors. E is itself composed from the operand's first variation.
    lower = coefficients[-1] * vector
    upper = vector * 0
    for k in range(len(coefficients) - 2, -1, -1):
        upper = (
            _on_basis(fixed.operand, upper)
            - nodes[k] * upper
            + derivatives.operator_variation(fixed.operand, varied.operand, lower)
        )
        lower = _on_basis(fixed.operand, lower) - nodes[k] * lower + coefficients[k] * vector
    return guard(upper, require(kernels.all(kernels.isfinite(upper))))


@reduction(
    Apply,
    batchable=True,
    proof="Structax.Functions.frechet_horner",
    reference=FRECHET,
)
def apply_function_variation(a: FunctionVariation, vector: Array) -> Array:
    """Apply the upper-right block of f([A,E;0,A]), composing E recursively."""
    fixed = a.fixed.expression
    mode, data = _frechet_data(fixed, {})
    dtype = Apply(operator=a, vector=vector).output_spec(frozenset())[1]
    return as_original(_variation(fixed, a.varied, vector, mode, data), dtype)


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
    row, col, length = query.span() if isinstance(query, DiagonalEntries) else (0, 0, n)
    if not int(length):
        return kernels.zeros((0,), dtype=diagonal(a).output_spec(frozenset())[1])

    def entry(i):
        column = kernels.one_hot(i + col, n=n, dtype=diagonal(a).output_spec(frozenset())[1])
        image = _variation(a, varied, column, mode, data)
        return kernels.gather(image, i + row)

    return kernels.map(entry, kernels.arange(n=length), count=length)


def _entry_function_tangent(query, value, d, *, held):
    """Take the requested entry contraction of the Fréchet derivative."""
    if isinstance(query, DiagonalEntries) and not int(value.shape[0]):
        return kernels.zeros(value.shape, dtype=value.dtype, like=value)
    a = query.operator
    mode, data = _frechet_data(a, held)

    def variation(q):
        if isinstance(query, QuadraticForm):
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
    if isinstance(query, DiagonalEntries) and not int(value.shape[0]):
        return Pullback({}, lambda _: kernels.real(kernels.sum(cotangent)))
    a = query.operator
    mode, data = _frechet_data(a, held)
    arguments = {}
    if isinstance(query, QuadraticForm):
        b = query.vector
        image = _fixed_action(a, b, mode, data)
        adjoint = _fixed_action(a, b, mode, data, adjoint=True)
        response = kernels.conj(cotangent) * image + cotangent * adjoint
        arguments["vector"] = as_original(response, b.dtype)

    def scalar(operator):
        if isinstance(query, QuadraticForm):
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
    (DiagonalEntries, tangents.diagonal_tangent, derivatives.diagonal_pullback),
    (QuadraticForm, tangents.quadratic_form_tangent, derivatives.quadratic_form_pullback),
)


def _lanczos_fixed(query, vector, held):
    columns = vector[:, None] if vector.ndim == 1 else vector
    values = []
    for i in range(int(columns.shape[1])):
        basis = held["lanczos_basis"][i]
        mapped = held["lanczos_values"][i]
        values.append((basis @ (kernels.conj(mapped) * (basis.conj().T @ columns[:, i])))[:, None])
    result = kernels.concatenate(tuple(values), axis=1)
    return result[:, 0] if vector.ndim == 1 else result


def _lanczos_linearization(query, varied, vector, held):
    """Fréchet variation in the held Ritz coordinates, without varying eigenvectors."""
    a = query.operator
    columns = vector[:, None] if vector.ndim == 1 else vector
    fixed = query.vector[:, None] if query.vector.ndim == 1 else query.vector
    values = []
    for i in range(int(columns.shape[1])):
        basis = held["lanczos_basis"][i]
        nodes, mapped = held["lanczos_nodes"][i], held["lanczos_values"][i]
        variation = derivatives.operator_variation(a.operand, varied.operand, basis)
        compressed = basis.conj().T @ variation
        differences = _divided_difference(
            a.function, nodes[:, None], mapped[:, None], nodes[None, :], mapped[None, :]
        )
        coordinates = (differences * compressed) @ (basis.conj().T @ fixed[:, i])
        coordinates += mapped * (basis.conj().T @ columns[:, i])
        values.append((basis @ coordinates)[:, None])
    result = kernels.concatenate(tuple(values), axis=1)
    return result[:, 0] if vector.ndim == 1 else result


@tangent(
    Apply,
    specializes=matrix_function_tangent,
    producers=(apply_function_lanczos,),
    proof="Structax.PhiDeriv.projected_frechet",
    reference=FRECHET,
    derivative_kind="surrogate",
)
def lanczos_function_tangent(query, value, d, *, held):
    """Differentiate the analytic action on the held Krylov subspace."""
    if not int(value.shape[0]) or (value.ndim == 2 and not int(value.shape[1])):
        return value * 0
    return d(lambda q: _lanczos_linearization(query, q.operator, q.vector, held))


@derivative(
    Apply,
    specializes=matrix_function_pullback,
    producers=(apply_function_lanczos,),
    proof="Structax.PhiDeriv.projected_frechet",
    reference=FRECHET,
    derivative_kind="surrogate",
)
def lanczos_function_pullback(query, value, cotangent, *, held):
    """Transpose the held-subspace Fréchet action in the real Hilbert pairing."""
    if not int(value.shape[0]) or (value.ndim == 2 and not int(value.shape[1])):
        return Pullback({"vector": value * 0}, lambda _: kernels.real(kernels.sum(value * 0)))

    def scalar(a):
        change = _lanczos_linearization(query, a, query.vector * 0, held)
        return kernels.real(kernels.sum(kernels.conj(cotangent) * change))

    return Pullback({"vector": _lanczos_fixed(query, cotangent, held)}, scalar)
