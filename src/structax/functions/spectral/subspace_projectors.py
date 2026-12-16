"""Spectral projectors realized by matrix-free subspace iterations.

The exact rules in `projectors` read a complete spectrum and need no premise. Here
the caller bounds the unselected eigenvalues, and the computed residual bounds the
projector's error under that premise. Both kinds of evidence stay in this module.
"""

from dataclasses import dataclass, replace
from functools import reduce
from operator import add, matmul
from typing import Any

from ... import checks, kernels
from ...calculus import derivatives, tangents
from ...calculus.derivatives import operator_variation, pair
from ...calculus.named import apply_preconditioner
from ...errors import Unsupported
from ...ir import ask, guard, measure, require
from ...methods import LOBPCG, iteration_tolerance
from ...operators import Array, Operator, Orthonormal, Product, RitzProjector, diag, orthonormal
from ...properties import hermitian, positive_semidefinite
from ...queries import (
    Apply,
    DenseEntries,
    DiagonalEntries,
    Entries,
    Norm,
    QuadraticForm,
    Query,
    Trace,
    real_dtype,
    working_precision,
)
from ...result import Status
from ...rules import forms as factored_forms
from ...rules.core import (
    Pullback,
    derivative,
    fact,
    factorization,
    properties_of,
    reduction,
    tangent,
)
from ...rules.forwarding import as_original, forward_query
from ._common import (
    _KRYLOV_SCHUR,
    _action,
    _action_magnitude,
    _adjoint,
    _binary_exponent,
    _columns,
    _entry_exponents,
    _headroom,
    _nonzero,
    _orthonormal,
    _products,
    _rescaled,
    _symmetric_action,
    _unit_columns,
    _weighted_product,
)
from .projectors import stored_promises

DAVIS_KAHAN = "C. Davis and W. M. Kahan, SIAM J. Numer. Anal. 7 (1970), pp. 1–46"
KNYAZEV = "A. V. Knyazev, SIAM J. Sci. Comput. 23 (2001), pp. 517–541"
SYLVESTER = "Structax.Derivatives.function"


def _order(values, which):
    return kernels.argsort(-values if which == "largest" else values)


def _rayleigh_ritz(images, basis, which):
    """Ritz values and vectors, with the selected end of the spectrum first."""
    compressed = _adjoint(basis) @ images
    values, rotation = kernels.eigh(compressed * 0.5 + _adjoint(compressed) * 0.5)
    order = _order(values, which)
    rotation = _columns(rotation, order)
    return kernels.gather(values, order), basis @ rotation, images @ rotation, compressed


def _extend(basis, block):
    """Orthonormal directions of `block` outside `basis`, with zero columns where none remain."""
    scale = kernels.max(checks.column_norm(block))
    block = block / _nonzero(scale)
    for _ in range(2):
        block = block - basis @ (_adjoint(basis) @ block)
    left, lengths, _ = kernels.svd(block)
    keep = lengths > checks.orthogonality_tolerance(block.shape[0], block.dtype)
    left = left * keep
    # Rounding in a short direction can reintroduce components of the basis.
    left = left - basis @ (_adjoint(basis) @ left)
    return left / _nonzero(checks.column_norm(left)), keep


def _block_krylov(a, start, width):
    """Rayleigh–Ritz on thick-restarted block Krylov spaces of the operand."""
    operand, method = a.operand, a.method
    size = int(start.shape[1])
    blocks = width // size
    if blocks < 2:
        raise Unsupported("block Arnoldi needs a subspace of at least two starting blocks")
    basis = start
    for _ in range(method.num_restarts):
        block, images = basis, None
        active = kernels.ones((size,), dtype=bool, like=start)
        for _ in range(blocks - 1):
            image = _action(operand, block)
            images = image if images is None else kernels.concatenate((images, image), axis=1)
            block, keep = _extend(basis, image)
            basis = kernels.concatenate((basis, block), axis=1)
            active = kernels.concatenate((active, keep))
        images = kernels.concatenate((images, _action(operand, block)), axis=1)
        compressed = _adjoint(basis) @ images
        # A direction that deflated is zero. Keep its Ritz value out of the selection.
        outside = 2 * kernels.sum(checks.column_norm(compressed)) + 1
        outside = kernels.where(active, 0, -outside if a.which == "largest" else outside)
        compressed = (compressed + _adjoint(compressed)) * 0.5
        compressed = compressed + kernels.eye(n=active.shape[0], dtype=start.dtype) * outside
        values, rotation = kernels.eigh(compressed)
        rotation = _columns(rotation, _order(values, a.which))[:, :size]
        basis = basis @ rotation
    return basis


def _candidate(a, start):
    """An orthonormal block that approximates the selected end of the spectrum."""
    n, size = map(int, start.shape)
    if isinstance(a.method, LOBPCG):
        result = kernels.lobpcg(
            lambda x: _action(a.operand, x),
            start,
            precondition=apply_preconditioner(a.method),
            largest=a.which == "largest",
            # The kernel measures residuals against the largest Ritz value, and the
            # projector needs them against the separation. The margin covers a
            # separation of one hundredth of that value.
            rtol=max(iteration_tolerance(a.method, start.dtype) / 100, _floor(start.dtype)),
            max_iterations=10 * n if a.method.max_iterations is None else a.method.max_iterations,
        )
        return result.vectors
    width = a.method.subspace_dim
    return _block_krylov(a, start, min(n, max(20, 3 * size) if width is None else int(width)))


def _floor(dtype):
    return 4 * float(checks.relation_tolerance(1, dtype))


def _witness(a, values):
    """How far each Ritz value lies beyond the separation, and the least selected distance."""
    inward = values - a.separation if a.which == "largest" else a.separation - values
    return -kernels.max(-inward[: a.rank]), inward


@factorization(
    factored_forms.isometric,
    when=positive_semidefinite,
    guarantee="numerical",
    proof="Structax.Spectral.lobpcg_eigenpairs",
    reference=f"{KNYAZEV}; {_KRYLOV_SCHUR}; {DAVIS_KAHAN}",
)
def ritz_projector_basis(a: RitzProjector) -> Operator:
    """Accept Ritz vectors V when ‖A V − V Θ‖ is small against the stated separation.

    If at most k eigenvalues lie beyond the separation and δ is the distance from it to
    the k Ritz values, the projector onto the range of V differs from the spectral
    projector by at most ‖A V − V Θ‖/δ in norm. A further Ritz value beyond the
    separation refutes the premise, since eigenvalues interlace Ritz values.
    """
    operand, dtype = a.operand, working_precision(a, a.start)
    start = as_original(a.start, dtype)
    start, _ = kernels.qr(kernels.conj(start) if a.conjugate else start)
    candidate = _candidate(a, start)
    independent = _orthonormal(candidate)
    values, vectors, images, compressed = _rayleigh_ritz(
        _action(operand, candidate), candidate, a.which
    )
    finite = kernels.all(kernels.isfinite(compressed)) & kernels.all(kernels.isfinite(vectors))
    symmetric = _symmetric_action(operand, candidate)
    scale = kernels.max(kernels.abs(compressed))
    # The residual has the rounding error of the terms that the operand sums.
    terms = checks.column_norm(_action_magnitude(operand, candidate, kernels.abs(candidate)))
    largest = kernels.maximum(kernels.maximum(scale, abs(a.separation)), kernels.max(terms))
    gap = checks.gap_tolerance(a.shape[0], dtype) * largest
    margin, inward = _witness(a, values)
    premise = kernels.all(inward[a.rank :] <= gap)
    count = a.rank
    selected, vectors = values[:count], vectors[:, :count]
    residual = images[:, :count] - vectors * selected
    length = checks.column_norm(checks.column_norm(residual))
    rtol = iteration_tolerance(a.method, dtype)
    accurate, settled = length <= rtol * margin, length <= rtol * scale
    known = independent & finite
    statuses = (
        # Stored entries are compared in full.
        *stored_promises(operand),
        # A comparison on the subspace can refute the promise. The plan still relies on it
        # for the other directions, through the premise of this rule.
        require(symmetric | ~known, Status.VIOLATED),
        require(known, Status.NOT_CONVERGED),
        require(premise | ~known, Status.VIOLATED),
        # More iterations cannot separate Ritz values that have already settled.
        require((margin > gap) | ~(known & settled)),
        require(accurate | ~known, Status.NOT_CONVERGED),
    )
    basis = orthonormal(guard(vectors, *statuses))
    return basis @ diag(kernels.ones((count,), dtype=values.dtype, like=values)) @ basis.H


@fact(
    positive_semidefinite,
    when=hermitian,
    proof="Structax.Algebra.mul_conjTranspose_posSemidef",
)
def ritz_projector_is_positive_semidefinite(a: RitzProjector):
    """The orthogonal projector V Vᴴ onto a computed subspace is positive semidefinite."""
    # V spans an eigenspace only if the operand is Hermitian. The premise keeps that
    # promise in the report of every plan that uses the projector.
    return (a.operand,)


def _basis_form(a):
    if hermitian not in properties_of(a.operand):
        raise Unsupported(
            "a spectral projector needs a Hermitian operator. Declare a known symmetry "
            "with stx.assume(A, stx.hermitian)"
        )
    return (factored_forms.FormRequest(a, factored_forms.isometric),)


def _ritz_query(q):
    return q.method is None and isinstance(q.operator, RitzProjector)


@dataclass(frozen=True, repr=False, kw_only=True)
class RitzBasis(Query):
    """The orthonormal basis V retained by a projector V Vᴴ."""

    def output_spec(self, properties):
        a = self.operator
        return (a.shape[0], a.rank), working_precision(a)


@dataclass(frozen=True, repr=False, kw_only=True)
class RitzEvidence(Query):
    """The residual norm ‖A V − V Θ‖ of a retained basis V and its error bound.

    The bound is the residual norm over the distance from Θ to the separation. It
    holds under the premise that the separation states.
    """

    def output_spec(self, properties):
        dtype = real_dtype(self.operator)
        return ((), dtype), ((), dtype)


def _basis_array(a, forms, dtype):
    """Read V from the form that the iteration produced, and from no other form of P."""
    parts = factored_forms.isometric.parts(forms[0])
    left = None if parts is None else parts[0]
    if not isinstance(left, Orthonormal) or int(left.shape[1]) != a.rank:
        raise Unsupported("an iterative projector reads its retained Ritz basis")
    return as_original(left.in_orientation(left.matrix), dtype)


@reduction(
    RitzBasis,
    forms=_basis_form,
    guarantee="numerical",
    proof="Structax.Spectral.lobpcg_eigenpairs",
)
def ritz_basis(a: RitzProjector, forms: Any) -> Array:
    """Read the basis that every query on the projector shares."""
    return _basis_array(a, forms, working_precision(a))


@reduction(
    RitzEvidence,
    forms=_basis_form,
    guarantee="numerical",
    proof="Structax.Spectral.lobpcg_eigenpairs",
    reference=DAVIS_KAHAN,
)
def ritz_evidence(a: RitzProjector, forms: Any):
    """Measure the retained basis against the operand and the stated separation."""
    v = _basis_array(a, forms, working_precision(a))
    image = _action(a.operand, v)
    values = kernels.real(kernels.sum(kernels.conj(v) * image, axis=0))
    residual = checks.column_norm(checks.column_norm(image - v * values))
    margin, _ = _witness(a, values)
    bound = residual / kernels.where(margin > 0, margin, 1)
    return residual, kernels.where(margin > 0, bound, float("inf"))


def _report_evidence(a):
    """Attach the conditional error bound to an answer, apart from its value."""
    residual, bound = ask(RitzEvidence(operator=a))
    measure("residual_norm", residual)
    measure("error_indicator", bound)


_READOUTS = (Apply, Trace, DiagonalEntries, QuadraticForm, Entries, DenseEntries)


@reduction(
    Query,
    batchable=True,
    where=lambda q: (
        _ritz_query(q) and (isinstance(q, _READOUTS) or isinstance(q, Norm) and q.ord in ("fro", 2))
    ),
    forms=_basis_form,
    guarantee="numerical",
    proof="Structax.Spectral.lobpcg_eigenpairs",
    reference=DAVIS_KAHAN,
)
def ritz_projector_query(query: Query, forms: Any):
    """Answer on the thin product V Vᴴ of the accepted Ritz vectors."""
    a = query.operator
    basis = _basis_array(a, forms, working_precision(a))
    _report_evidence(a)
    if isinstance(query, (Trace, Norm)):
        exponent = 1 if isinstance(query, Trace) else 0.5 if query.ord == "fro" else 0
        # Reading the basis passes its checks on to the constant.
        rank = int(basis.shape[1])
        value = kernels.where(kernels.all(kernels.isfinite(basis)), rank**exponent, 0)
        return as_original(value, query.output_spec(properties_of(a))[1])
    left = orthonormal(basis)
    return forward_query(query, left @ left.H)


def _complement(v, x):
    for _ in range(2):
        x = x - v @ (_adjoint(v) @ x)
    return x


def _sylvester(a, v, rhs, exponent=0):
    """Solve (θᵢ - A) zᵢ = (I - V Vᴴ) rᵢ 2^exponent in the complement of V.

    The operator is definite there. The result is (Y, e) with zᵢ = yᵢ 2^eᵢ and yᵢ of order
    one, so that a caller can combine e with the scale of its vectors. The iteration bounds
    the error of each column in norm. The component in V leaves before a column is scaled.
    """
    operand, sign = a.operand, 1 if a.which == "largest" else -1
    n = int(v.shape[0])
    values = kernels.real(kernels.sum(kernels.conj(v) * _action(operand, v), axis=0))
    rhs, shift = _headroom(rhs)
    rhs, columns = _unit_columns(_complement(v, rhs))
    scale = _nonzero(checks.column_norm(rhs))
    rtol = iteration_tolerance(a.method, v.dtype)
    # Differences of large eigenvalues overflow unless the operator is scaled first.
    size = _binary_exponent(kernels.maximum(kernels.abs(values), abs(a.separation)))
    one = kernels.ones((), dtype=values.dtype)
    half = _binary_exponent(kernels.sqrt(_rescaled(one, size - 1)))
    values = _rescaled(values, -size)

    def action(z):
        z = _complement(v, z)
        image = _rescaled(_action(operand, _rescaled(z, -half)), half - size)
        return sign * _complement(v, z * values - image)

    result = kernels.batched_conjugate_gradient(
        action,
        sign * rhs / scale,
        rtol=rtol,
        atol=_floor(v.dtype),
        max_iterations=10 * n,
        steps=0,
        probe_columns=0,
    )
    solved = require(kernels.all(result.converged), Status.NOT_CONVERGED)
    solution, gap = _unit_columns(guard(_complement(v, result.value) * scale, solved))
    return solution, gap + columns + shift + exponent - size


def _held_basis(a):
    return ask(RitzBasis(operator=a))


def _ritz_variation(a, v, d, read):
    """dP = Z Vᴴ + V Zᴴ, where Z is the component of dV outside the subspace."""
    change = d(lambda q: operator_variation(a.operand, read(q).operand, v))
    return _sylvester(a, v, change)


def _vary(z, exponent, v, x):
    """(Z Vᴴ + V Zᴴ) x for the columns zᵢ 2^eᵢ of Z, with a separate exponent for each term."""
    block, shift = _headroom(_block(x))
    exponent = exponent[:, None] + shift[None, :]
    image = _weighted_product(z, _adjoint(v) @ block, exponent)
    image += _weighted_product(v, _adjoint(z) @ block, exponent)
    return image[:, 0] if x.ndim == 1 else image


def _block(x):
    return x[:, None] if x.ndim == 1 else x


def _factors(a):
    return a.factors if isinstance(a, Product) else (a,)


def _has_ritz_factor(a):
    return any(isinstance(part, RitzProjector) for part in _factors(a))


def _partial_products(factors, vector):
    """The input of each factor when the product acts on `vector`."""
    inputs = [vector]
    for part in reversed(factors[1:]):
        inputs.append(_action(part, inputs[-1]))
    return tuple(reversed(inputs))


def _product_action(q):
    return q.method is None and _has_ritz_factor(q.operator)


@tangent(
    Apply,
    where=_product_action,
    specializes=tangents.apply_tangent,
    proof=SYLVESTER,
    reference=DAVIS_KAHAN,
)
def ritz_projector_tangent(query: Apply, value: Array, d: Any) -> Array:
    """Vary each factor in turn, solving a Sylvester equation for each projector."""
    factors = _factors(query.operator)
    inputs = _partial_products(factors, query.vector)
    total = d(lambda q: q.vector)
    for i in reversed(range(len(factors))):
        part, x = factors[i], inputs[i]
        if isinstance(part, RitzProjector):
            v = _held_basis(part)
            z, exponent = _ritz_variation(part, v, d, lambda q, i=i: _factors(q.operator)[i])
            change = _vary(z, exponent, v, x)
        else:
            change = d(
                lambda q, i=i, part=part, x=x: operator_variation(part, _factors(q.operator)[i], x)
            )
        total = _action(part, total) + change
    return as_original(total, value.dtype)


def _operand_pairing(a, v, gradient, exponent=0):
    """The pairing of dA V with the solution for one right-hand side."""
    solution, exponent = _sylvester(a, v, gradient, exponent)
    weights = _rescaled(solution, exponent[None, :])
    return lambda varied: pair(weights, operator_variation(a.operand, varied.operand, v))


def _outer_gradient(v, pairs):
    """(G, e) with gᵢ 2^eᵢ = (I - V Vᴴ) Σ l (rᴴ vᵢ) 2^s over the columns of each (L, R, s).

    The component of l in V leaves first. Otherwise it could set the scale of a result
    that does not contain it.
    """
    terms = []
    for left, right, exponent in pairs:
        left, first = _headroom(left)
        right, second = _headroom(right)
        left, size = _unit_columns(_complement(v, left))
        coefficients = _adjoint(_adjoint(v) @ right)
        zero = (
            kernels.eq(coefficients, 0)
            | kernels.eq(kernels.max(kernels.abs(left), axis=0), 0)[:, None]
        )
        power = (first + second + size + exponent)[:, None]
        absent = -(2**20)
        reach = kernels.where(zero, absent, _entry_exponents(coefficients) + power)
        terms.append((left, coefficients, power, kernels.max(reach, axis=0)))
    largest = reduce(kernels.maximum, (reach for *_, reach in terms))
    largest = kernels.where(largest > absent // 2, largest, 0)
    parts = (
        _weighted_product(left, coefficients, power - largest[None, :])
        for left, coefficients, power, _ in terms
    )
    return reduce(add, parts), largest


def _pairing(a, v, left, right):
    """The scalar Re⟨left, dP right⟩ as a pairing with dA V."""
    if not int(left.shape[1]):
        return _operand_pairing(a, v, v * 0)
    return _operand_pairing(a, v, *_outer_gradient(v, ((left, right, 0), (right, left, 0))))


@derivative(
    Apply,
    where=_product_action,
    specializes=derivatives.apply_pullback,
    proof=SYLVESTER,
    reference=DAVIS_KAHAN,
)
def ritz_projector_pullback(query: Apply, value: Array, cotangent: Array) -> Pullback:
    """Transpose the factor variations, with one Sylvester solve for each projector."""
    factors = _factors(query.operator)
    inputs = _partial_products(factors, query.vector)
    adjoint, terms = cotangent, []
    for part, x in zip(factors, inputs, strict=True):
        if isinstance(part, RitzProjector):
            terms.append(_pairing(part, _held_basis(part), _block(adjoint), _block(x)))
        else:
            terms.append(
                lambda varied, part=part, x=x, bar=adjoint: pair(
                    bar, operator_variation(part, varied, x)
                )
            )
        adjoint = _action(part.H, adjoint)

    def scalar(operator):
        parts = zip(terms, _factors(operator), strict=True)
        return sum((term(part) for term, part in parts), kernels.constant(value=0, dtype="real"))

    return Pullback({"vector": as_original(adjoint, query.vector.dtype)}, scalar)


def _ritz_index(a):
    return next((i for i, part in enumerate(a.factors) if isinstance(part, RitzProjector)), None)


def _rest(a, i):
    """The factors after the projector in cyclic order."""
    return reduce(matmul, a.factors[i + 1 :] + a.factors[:i])


def _product_trace(q):
    return q.method is None and isinstance(q.operator, Product) and _has_ritz_factor(q.operator)


@reduction(
    Trace,
    where=lambda a: _ritz_index(a) is not None,
    forms=lambda a: _basis_form(a.factors[_ritz_index(a)]),
    guarantee="numerical",
    proof="Structax.Derivatives.trace_cyclic_function_product",
)
def trace_ritz_product(a: Product, forms: Any) -> Array:
    """tr(V Vᴴ R) = tr(Vᴴ R V) needs one action of R on the retained basis."""
    i = _ritz_index(a)
    v = _basis_array(a.factors[i], forms, working_precision(a))
    _report_evidence(a.factors[i])
    value = kernels.sum(kernels.conj(v) * _action(_rest(a, i), v))
    value = guard(value, require(kernels.isfinite(value)))
    return as_original(value, Trace(operator=a).output_spec(frozenset())[1])


@tangent(
    Trace,
    where=_product_trace,
    specializes=tangents.nested_trace_tangent,
    proof="Structax.Derivatives.trace_cyclic_function_product",
)
def trace_ritz_product_tangent(query: Trace, value: Array, d: Any) -> Array:
    """d tr(P R) = tr(dP R) + tr(P dR), on the retained basis."""
    a = query.operator
    i = _ritz_index(a)
    part, rest = _factors(a)[i], _rest(a, i)
    v = _held_basis(part)
    z, exponent = _ritz_variation(part, v, d, lambda q: q.operator.factors[i])
    change = kernels.sum(_products(kernels.conj(_action(rest.H, v)), z, exponent))
    change += kernels.sum(_products(_action(rest, v), kernels.conj(z), exponent))
    change += d(
        lambda q: kernels.sum(kernels.conj(v) * operator_variation(rest, _rest(q.operator, i), v))
    )
    return as_original(change, value.dtype)


@derivative(
    Trace,
    where=_product_trace,
    specializes=derivatives.nested_trace_pullback,
    proof="Structax.Derivatives.trace_cyclic_function_product",
)
def trace_ritz_product_pullback(query: Trace, value: Array, cotangent: Array) -> Pullback:
    """Transpose d tr(P R) = tr(dP R) + tr(P dR) with one Sylvester solve."""
    a = query.operator
    i = _ritz_index(a)
    part, rest = _factors(a)[i], _rest(a, i)
    v = _held_basis(part)
    # The weight is below one quarter, so that the sum cannot overflow.
    size = _binary_exponent(cotangent) + 2
    weight = _rescaled(cotangent, -size)
    gradient = weight * _action(rest.H, v) + kernels.conj(weight) * _action(rest, v)
    term = _operand_pairing(part, v, gradient, size)

    def scalar(operator):
        outer = operator_variation(rest, _rest(operator, i), v)
        return term(operator.factors[i]) + pair(cotangent * v, outer)

    return Pullback({}, scalar)


def _readout_variation(query, z, exponent, v):
    if isinstance(query, DiagonalEntries):
        terms = _products(kernels.conj(v), z, exponent)
        return 2 * kernels.real(kernels.sum(terms, axis=1))
    x, shift = _headroom(_block(query.vector))
    exponent = exponent[:, None] + 2 * shift[None, :]
    terms = _products(kernels.conj(_adjoint(z) @ x), _adjoint(v) @ x, exponent)
    change = 2 * kernels.real(kernels.sum(terms, axis=0))
    return change[0] if query.vector.ndim == 1 else change


def _readout_tangent(query, value, d):
    """Contract dP = Z Vᴴ + V Zᴴ with a diagonal or a quadratic form."""
    v = _held_basis(query.operator)
    z, exponent = _ritz_variation(query.operator, v, d, lambda q: q.operator)
    change = _readout_variation(query, z, exponent, v)
    if isinstance(query, QuadraticForm):
        image = _action(query.operator, query.vector)
        change = change + 2 * kernels.real(
            d(lambda q: kernels.sum(kernels.conj(image) * q.vector, axis=0))
        )
    return as_original(change, value.dtype)


def _readout_pullback(query, value, cotangent):
    """Pair a diagonal or quadratic form of dP = Z Vᴴ + V Zᴴ with its cotangent."""
    a = query.operator
    v, weight = _held_basis(a), 2 * kernels.real(cotangent)
    arguments, exponent = {}, 0
    if isinstance(query, DiagonalEntries):
        gradient = weight[:, None] * v
    else:
        x = _block(query.vector)
        row, size = _unit_columns(weight[None, None] if weight.ndim == 0 else weight[None, :])
        if int(x.shape[1]):
            gradient, exponent = _outer_gradient(v, ((x, x * row, size),))
        else:
            gradient = v * 0
        arguments["vector"] = as_original(weight * _action(a, query.vector), query.vector.dtype)
    return Pullback(arguments, _operand_pairing(a, v, gradient, exponent))


def _readout_differentials():
    for query, name, forward, reverse, where in (
        (
            DiagonalEntries,
            "diagonal",
            tangents.diagonal_tangent,
            derivatives.diagonal_pullback,
            lambda q: _ritz_query(q) and not q.offset,
        ),
        (
            QuadraticForm,
            "quadratic_form",
            tangents.quadratic_form_tangent,
            derivatives.quadratic_form_pullback,
            _ritz_query,
        ),
    ):
        for kind, decorator, base, body in (
            ("tangent", tangent, forward, _readout_tangent),
            ("pullback", derivative, reverse, _readout_pullback),
        ):
            rule = decorator(
                query, where=where, specializes=base, proof=SYLVESTER, reference=DAVIS_KAHAN
            )(body)
            yield replace(rule, name=f"ritz_projector_{name}_{kind}")


rules = (
    ritz_projector_basis,
    ritz_projector_is_positive_semidefinite,
    ritz_basis,
    ritz_evidence,
    ritz_projector_query,
    ritz_projector_tangent,
    ritz_projector_pullback,
    trace_ritz_product,
    trace_ritz_product_tangent,
    trace_ritz_product_pullback,
    *_readout_differentials(),
)
