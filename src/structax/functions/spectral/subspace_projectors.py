"""Spectral projectors realized by matrix-free subspace iterations.

The exact rules in `projectors` read a complete spectrum and need no premise. Here
the caller bounds the unselected eigenvalues, and the computed residual bounds the
projector's error under that premise. Both kinds of evidence stay in this module.
"""

from dataclasses import dataclass, replace
from functools import partial, reduce
from operator import add, matmul
from typing import Any

import numpy as np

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
    fact,
    factorization,
    properties_of,
    pullback,
    reduction,
    tangent,
)
from ...rules.forwarding import as_original, forward_query
from ._common import (
    _ABSENT,
    _KRYLOV_SCHUR,
    _action,
    _action_magnitude,
    _adjoint,
    _as_pair,
    _binary_exponent,
    _columns,
    _copy_weights,
    _entered,
    _entry_exponents,
    _nonzero,
    _ordinary,
    _orthonormal,
    _products,
    _rescaled,
    _scaled,
    _scaled_image,
    _scaled_pair,
    _symmetric_action,
    _varied_copies,
    _varied_images,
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
    for _ in range(method.num_cycles):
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
    width = a.method.num_steps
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


def _outside(v, scaled):
    """The scaled components of (I - V Vᴴ) X."""
    return _scaled_image(partial(_complement, v), scaled)


# A right-hand side is divided where its sorted exponents have a gap of the first number of
# bits, into at most the second number of parts. A part without entries needs no iteration.
_GAP_BITS, _PARTS = 4, 8


def _powers(unit, power):
    return kernels.where(kernels.eq(unit, 0), _ABSENT, power)


def _magnitude_parts(scaled):
    """R as a list of (Y, e): columns yᵢ 2^eᵢ, each with entries of similar size.

    An iteration bounds the error of a column in norm. Entries far below the largest one
    of their column would be lost, so they are solved for as a right-hand side of their own.
    The components of R are separate right-hand sides.
    """
    phases, *factors = zip(*scaled, strict=True)
    unit, power = (kernels.concatenate(part, axis=1) for part in factors)
    power, count = _powers(unit, power), min(int(unit.shape[0]), _PARTS)
    order = kernels.sort(power.T).T
    # The entries from a cut on are separated by a gap from those below them.
    cuts = kernels.where(order[1:] - order[:-1] >= _GAP_BITS, order[1:], _ABSENT)
    parts, rest = [], power
    for i in range(count):
        top = kernels.max(rest, axis=0)
        member = rest > _ABSENT
        if i + 1 < count:
            least = kernels.max(kernels.where(cuts <= top, cuts, _ABSENT), axis=0)
            member = member & (rest >= least)
        top = kernels.where(top > _ABSENT, top, 0)
        entries = kernels.ldexp(
            kernels.where(member, unit, 0), kernels.where(member, power - top, 0)
        )
        parts.append((entries, top))
        rest = kernels.where(member, _ABSENT, rest)
    columns = int(scaled[0][1].shape[1])
    blocks = [slice(i * columns, (i + 1) * columns) for i in range(len(phases))]
    return [(p * x[:, b], e[b]) for x, e in parts for p, b in zip(phases, blocks, strict=True)]


def _tiled(scaled, copies):
    """The scaled components of an array whose rows are repeated."""
    return tuple(
        (phase, *(kernels.concatenate((part,) * copies, axis=0) for part in parts))
        for phase, *parts in scaled
    )


@dataclass(frozen=True)
class _Solution:
    """Z = Σ Yₖ 2^eₖ over the parts of a right-hand side, with the columns of Yₖ side by side."""

    columns: Any
    exponent: Any
    copies: int

    def pair(self):
        """The sum over the parts, as a pair of two scales."""
        terms = _as_pair(_scaled(self.columns, self.exponent[None, :]))
        count = int(terms.shape[2]) // self.copies
        blocks = (terms[:, :, i * count : (i + 1) * count] for i in range(self.copies))
        return reduce(add, blocks)


def _sylvester(a, v, rhs):
    """Solve (θᵢ - A) zᵢ = rᵢ in the complement of V for the scaled components of R.

    The operator is definite there. The parts of R with different magnitudes, real and
    imaginary, are separate right-hand sides. No entry of their solutions exceeds one, so
    that a caller can combine the exponents with the scale of its vectors.
    """
    operand, sign = a.operand, 1 if a.which == "largest" else -1
    n = int(v.shape[0])
    values = kernels.real(kernels.sum(kernels.conj(v) * _action(operand, v), axis=0))
    # Differences of large eigenvalues overflow unless the operator is scaled first.
    size = _binary_exponent(kernels.maximum(kernels.abs(values), abs(a.separation)))
    one = kernels.ones((), dtype=values.dtype)
    half = _binary_exponent(kernels.sqrt(_rescaled(one, size - 1)))
    values = _rescaled(values, -size)
    rtol = iteration_tolerance(a.method, v.dtype)
    noise = checks.orthogonality_tolerance(n, v.dtype)

    def action(z):
        z = _complement(v, z)
        image = _rescaled(_action(operand, _rescaled(z, -half)), half - size)
        return sign * _complement(v, z * values - image)

    def solve(part):
        # A part of a vector in the complement of V need not lie in it itself. One that lies
        # in V up to rounding has no equation to solve.
        size, part = checks.column_norm(part), _complement(v, part)
        scale = checks.column_norm(part)
        part = kernels.where(scale > noise * size, part, 0)
        scale = _nonzero(checks.column_norm(part))
        result = kernels.batched_conjugate_gradient(
            action,
            sign * part / scale,
            rtol=rtol,
            atol=_floor(v.dtype),
            max_iterations=10 * n,
            steps=0,
            probe_columns=0,
        )
        solved = require(kernels.all(result.converged), Status.NOT_CONVERGED)
        return guard(_complement(v, result.value) * scale, solved)

    parts = _magnitude_parts(rhs)
    units = kernels.concatenate(
        [kernels.astype(unit, dtype=v.dtype)[None] for unit, _ in parts], axis=0
    )
    solutions = kernels.map(solve, units, count=len(parts))
    columns = kernels.concatenate([solutions[i] for i in range(len(parts))], axis=1)
    top = kernels.concatenate([top for _, top in parts], axis=0)
    # A small gap makes the solution large.
    gap = kernels.max(_entry_exponents(columns), axis=0)
    return _Solution(_rescaled(columns, -gap), gap + top - size, len(parts))


def _held_basis(a):
    return ask(RitzBasis(operator=a))


def _ritz_variation(a, v, d, read):
    """dP = Z Vᴴ + V Zᴴ, where Z is the component of dV outside the subspace."""

    def images(q):
        return _varied_images(a.operand, _varied_copies(read(q).operand, v.dtype), v)

    return _sylvester(a, v, _outside(v, _scaled_pair(_entered(d(images), int(v.shape[1])))))


def _inner_coordinates(z, v, x):
    """The scaled components of Vᴴ X and of Zᴴ X, with one row for each column of Z."""
    x = _scaled(x)
    inside = _tiled(_scaled_image(partial(matmul, _adjoint(v)), x), z.copies)
    return inside, _scaled_image(partial(matmul, _adjoint(z.columns)), x)


def _vary(z, v, x):
    """(Z Vᴴ + V Zᴴ) x for the scaled columns of Z, with a separate exponent for each term."""
    inside, outside = _inner_coordinates(z, v, _block(x))
    exponent, repeated = z.exponent[:, None], kernels.concatenate((v,) * z.copies, axis=1)
    total = _weighted_product(_as_pair(_scaled(z.columns)), inside, exponent)
    total = _ordinary(total + _weighted_product(_as_pair(_scaled(repeated)), outside, exponent))
    return total[:, 0] if x.ndim == 1 else total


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
    guarantee="numerical",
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
            change = _vary(
                _ritz_variation(part, v, d, lambda q, i=i: _factors(q.operator)[i]), v, x
            )
        else:
            change = d(
                lambda q, i=i, part=part, x=x: operator_variation(part, _factors(q.operator)[i], x)
            )
        total = _action(part, total) + change
    return as_original(total, value.dtype)


def _operand_pairing(a, v, rhs):
    """The pairing of dA V with the solution for one right-hand side."""
    weights = _sylvester(a, v, rhs).pair()

    def scalar(varied):
        copies = _varied_copies(varied.operand, v.dtype)
        bars = _copy_weights(weights, len(copies))
        terms = (
            pair(bars[i], operator_variation(a.operand, copy, v)) for i, copy in enumerate(copies)
        )
        return reduce(add, terms)

    return scalar


def _outer_gradient(v, pairs, exponent=0):
    """The scaled components of (I - V Vᴴ) Σ L C 2^exponent for those of each L and C.

    The component of L in V leaves first. Otherwise it could set the scale of a result
    that does not contain it.
    """
    terms, reach = [], []
    for left, coefficients in pairs:
        left = _outside(v, left)
        tops = (kernels.max(_powers(unit, power), axis=0) for _, unit, power in left)
        top = reduce(kernels.maximum, tops)[:, None]
        reach.extend(
            kernels.max(_powers(unit, power) + top, axis=0) for _, unit, power in coefficients
        )
        terms.append((left, coefficients))
    reach = reduce(kernels.maximum, reach)
    # A pair has room for products of ordinary size. Each other column moves into its range.
    limit = int(np.finfo(kernels.real(v).dtype).maxexp)
    shift = kernels.where(reach < -limit // 2, -reach, 0)
    shift = kernels.where(reach > limit, limit - reach, shift)
    shift = kernels.where(reach < _ABSENT // 2, 0, shift)[None, :]
    products = (_weighted_product(_as_pair(left), inner, shift) for left, inner in terms)
    return tuple(
        (phase, unit, power + exponent - shift)
        for phase, unit, power in _scaled_pair(reduce(add, products))
    )


def _coefficients(v, x):
    """The scaled components of (Vᴴ X)ᴴ, whose columns belong to the columns of V."""
    inside = _scaled_image(partial(matmul, _adjoint(v)), x)
    return tuple((phase.conjugate(), unit.T, power.T) for phase, unit, power in inside)


def _pairing(a, v, left, right):
    """The scalar Re⟨left, dP right⟩ as a pairing with dA V."""
    if not int(left.shape[1]):
        return _operand_pairing(a, v, _scaled(v * 0))
    left, right = _scaled(left), _scaled(right)
    pairs = ((left, _coefficients(v, right)), (right, _coefficients(v, left)))
    return _operand_pairing(a, v, _outer_gradient(v, pairs))


@pullback(
    Apply,
    where=_product_action,
    guarantee="numerical",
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
    guarantee="numerical",
    specializes=tangents.nested_trace_tangent,
    proof="Structax.Derivatives.trace_cyclic_function_product",
)
def trace_ritz_product_tangent(query: Trace, value: Array, d: Any) -> Array:
    """d tr(P R) = tr(dP R) + tr(P dR), on the retained basis."""
    a = query.operator
    i = _ritz_index(a)
    part, rest = _factors(a)[i], _rest(a, i)
    v = _held_basis(part)
    z = _ritz_variation(part, v, d, lambda q: q.operator.factors[i])
    left, right = kernels.conj(_action(rest.H, v)), _action(rest, v)
    left, right = (kernels.concatenate((x,) * z.copies, axis=1) for x in (left, right))
    change = kernels.sum(_products(left, _scaled(z.columns), z.exponent))
    change = change + kernels.sum(_products(right, _scaled(kernels.conj(z.columns)), z.exponent))
    change = change + d(
        lambda q: kernels.sum(kernels.conj(v) * operator_variation(rest, _rest(q.operator, i), v))
    )
    return as_original(change, value.dtype)


@pullback(
    Trace,
    where=_product_trace,
    guarantee="numerical",
    specializes=derivatives.nested_trace_pullback,
    proof="Structax.Derivatives.trace_cyclic_function_product",
)
def trace_ritz_product_pullback(query: Trace, value: Array, cotangent: Array) -> Pullback:
    """Transpose d tr(P R) = tr(dP R) + tr(P dR) with one Sylvester solve."""
    a = query.operator
    i = _ritz_index(a)
    part, rest = _factors(a)[i], _rest(a, i)
    v = _held_basis(part)
    identity = kernels.eye(n=int(v.shape[1]), dtype=kernels.real(v).dtype)
    weight = _scaled(cotangent * identity)
    adjoint = tuple((phase.conjugate(), unit, power) for phase, unit, power in weight)
    pairs = ((_scaled(_action(rest.H, v)), weight), (_scaled(_action(rest, v)), adjoint))
    term = _operand_pairing(part, v, _outer_gradient(v, pairs))

    def scalar(operator):
        outer = operator_variation(rest, _rest(operator, i), v)
        return term(operator.factors[i]) + pair(cotangent * v, outer)

    return Pullback({}, scalar)


def _readout_variation(query, z, v):
    if isinstance(query, DiagonalEntries):
        repeated = kernels.conj(kernels.concatenate((v,) * z.copies, axis=1))
        terms = _products(repeated, _scaled(z.columns), z.exponent + 1)
        return kernels.real(kernels.sum(terms, axis=1))
    inside, outside = _inner_coordinates(z, v, _block(query.vector))
    change = 0
    for first, unit, power in outside:
        for second, factor, own in inside:
            # Only equal phases contribute to the real part of a conjugate product.
            if first == second:
                terms = _products(unit, ((1, factor, own),), power + z.exponent[:, None] + 1)
                change = change + kernels.sum(terms, axis=0)
    return change[0] if query.vector.ndim == 1 else change


def _readout_tangent(query, value, d):
    """Contract dP = Z Vᴴ + V Zᴴ with a diagonal or a quadratic form."""
    v = _held_basis(query.operator)
    variation = _ritz_variation(query.operator, v, d, lambda q: q.operator)
    change = _readout_variation(query, variation, v)
    if isinstance(query, QuadraticForm):
        image = _action(query.operator, query.vector)
        change = change + 2 * kernels.real(
            d(lambda q: kernels.sum(kernels.conj(image) * q.vector, axis=0))
        )
    return as_original(change, value.dtype)


def _with_factor(scaled, unit, power):
    """The scaled components of X times a scaled factor."""
    return tuple((phase, part * unit, own + power) for phase, part, own in scaled)


def _readout_pullback(query, value, cotangent):
    """Pair a diagonal or quadratic form of dP = Z Vᴴ + V Zᴴ with its cotangent."""
    a, arguments = query.operator, {}
    v, weight = _held_basis(a), kernels.real(cotangent)
    if isinstance(query, DiagonalEntries):
        # The factor two joins the exponents, where it cannot overflow.
        ((_, row, size),) = _scaled(weight[:, None])
        rhs = _outside(v, _with_factor(_scaled(v), row, size + 1))
    else:
        x = _scaled(_block(query.vector))
        if int(x[0][1].shape[1]):
            ((_, row, size),) = _scaled(weight[None, None] if weight.ndim == 0 else weight[:, None])
            rhs = _outer_gradient(v, ((x, _with_factor(_coefficients(v, x), row, size)),), 1)
        else:
            rhs = _scaled(v * 0)
        arguments["vector"] = as_original(2 * weight * _action(a, query.vector), query.vector.dtype)
    return Pullback(arguments, _operand_pairing(a, v, rhs))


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
            ("pullback", pullback, reverse, _readout_pullback),
        ):
            rule = decorator(
                query,
                where=where,
                specializes=base,
                guarantee="numerical",
                proof=SYLVESTER,
                reference=DAVIS_KAHAN,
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
