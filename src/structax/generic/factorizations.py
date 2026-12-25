"""Factorizations: an operator rewritten as a product of easy parts, from its values.

Each returns an operator equal to its argument, of the shape it declares. What that
form is good for is not said here; it follows from the reductions in the `closure_*.py` modules.
"""

from dataclasses import replace
from functools import reduce
from math import prod
from operator import add, mul
from typing import Any

import numpy as np

from .. import checks, kernels
from ..algebra import TensorNetwork
from ..backends import array_dtype
from ..calculus.cancellation import main_diagonal, survives_cancellation
from ..calculus.factorizations import diagonal_values as _diagonal_values
from ..calculus.factorizations import (
    distinct,
    identity_family,
    matrix_action,
    matrix_orientation,
    separate_with_identity,
)
from ..calculus.kronecker import aligned_axes
from ..calculus.lowrank import capacitance_entries
from ..calculus.selection_patterns import contraction_ranges
from ..errors import Unsupported
from ..fields import literal_one, map_leaves
from ..ir import ask, guard, require, verify_promise
from ..ir.trace import current
from ..operators import (
    BlockDiagonal,
    Dense,
    Diagonal,
    Identity,
    Inverse,
    Kronecker,
    MappedDirectSum,
    Operator,
    Product,
    Sum,
    Triangular,
    dense,
    diag,
    identity,
    inv,
    inverse_operand,
    kron,
    multi_dot,
    orthonormal,
    same,
    triangular,
)
from ..operators.builders import permutation_from_bijection
from ..properties import (
    hermitian,
    positive_definite,
    positive_semidefinite,
    unitary,
)
from ..queries import SqrtFactor, apply, dense_entries, entry_dtype, working_precision
from ..result import Status
from ..rules import core
from ..rules import forms as factored_forms
from ..rules.core import factorization, reduction


@reduction(
    SqrtFactor,
    where=lambda a: isinstance(factored_forms.gram_factor(a), Dense),
    proof="Structax.SelectionLowRank.stored_gram_root",
)
def sqrt_factor_stored_gram(a: Product):
    """Pad a thin Gram factor, or compress a wide factor using the QR of its adjoint."""
    factor = factored_forms.gram_factor(a)
    if int(factor.shape[1]) > int(factor.shape[0]):
        root = _gram_r(a).conj().T
    else:
        u = kernels.astype(factor.in_orientation(factor.matrix), dtype=working_precision(a))
        padding = kernels.zeros((u.shape[0], u.shape[0] - u.shape[1]), dtype=u.dtype, like=u)
        root = kernels.concatenate((u, padding), axis=1)
    return guard(root, require(kernels.all(kernels.isfinite(root))))


@factorization(
    factored_forms.normal_matrix,
    forms=lambda a: factored_forms.entry_request(a),
    squares_condition=True,
    proof="Structax.Closure.matrix_from_dense",
)
def normal_equations(a: Product | Sum, forms: Any) -> Operator:
    """Read the assembled normal matrix for a dense factorization."""
    return forms[0]


def _gram_r(a):
    # Sampling accepts singular roots. Only solvable witnesses need the
    # additional pivot check, so keep it separate from the shared QR.
    x = factored_forms.stored_design(a)
    entries = kernels.astype(x.in_orientation(x.matrix), dtype=working_precision(a))
    return kernels.qr(entries)[1]


@factorization(
    factored_forms.qr_sqrt_factor,
    where=lambda a: factored_forms.stored_design(a) is not None,
    proof="Structax.SelectionLowRank.qr_root",
)
def qr_stored_gram(a: Product) -> Operator:
    """The triangular factor of a tall design gives Xᴴ X = Rᴴ R."""
    r = _gram_r(a)
    valid = kernels.all(kernels.isfinite(r))
    if int(r.shape[0]):
        valid = valid & checks.resolved(kernels.diagonal(r), kernels.max(kernels.abs(r)))
    root = triangular(guard(r, require(valid)), lower=False).H
    return root @ root.H


@factorization(
    factored_forms.eigen,
    where=lambda a: factored_forms.unsquared() and factored_forms.stored_design(a) is not None,
    proof="Structax.WhiteningQR.gram_svd",
)
def eigen_stored_gram(a: Product) -> Operator:
    """For X = U Σ Vᴴ, Xᴴ X = V Σ² Vᴴ without assembling a normal matrix."""
    r = _gram_r(a)
    _, values, vh = kernels.svd(r)
    squares = values * values
    valid = require(kernels.all(kernels.isfinite(squares)) & kernels.all(kernels.isfinite(vh)))
    basis = orthonormal(guard(vh.conj().T, valid))
    return basis @ diag(guard(squares, valid)) @ basis.H


def _pencil(pair: tuple[Operator, Operator]) -> bool:
    """Whether the pair consists of square operators of the same shape."""
    return (
        len(pair) == 2 and pair[0].shape == pair[1].shape and pair[0].shape[0] == pair[0].shape[1]
    )


def _distinct_family(operators):
    parts = distinct(operators)
    return (
        factored_forms.FormRequest(
            tuple(parts[i] for i in _axis_order(parts)), factored_forms.separated
        ),
    )


@factorization(
    factored_forms.separated,
    where=lambda operators: (
        not identity_family(operators) and 2 <= len(distinct(operators)) < len(operators)
    ),
    forms=_distinct_family,
    proof="Structax.Separable.separate_repeated",
)
def separate_repeated(operators: tuple[Operator, ...], forms: Any) -> tuple[Operator, ...]:
    """Repeating members of a jointly diagonalized family keeps the same common basis."""
    parts = _distinct_family(operators)[0].operators
    return tuple(
        forms[0][next(i for i, part in enumerate(parts) if same(a, part))] for a in operators
    )


def _pencil_requests(pair):
    first, second = pair
    if isinstance(first, (Dense, Identity)):
        # Dense metrics work in a pencil-only library. For an identity pair,
        # leave the zero-formation route to separate_with_identity.
        return factored_forms.dense.of(first), *factored_forms.stored_matrix(second)
    prior = inverse_operand(first)
    metric = first if prior is None else prior
    return factored_forms.sqrt_factor.of(metric), *factored_forms.stored_matrix(second)


def _check_hermitian(entries):
    # A tolerance check can refute a promise, but cannot prove exact symmetry.
    # Nonfinite storage leaves the structural question unresolved.
    finite = kernels.all(kernels.isfinite(entries))
    magnitude = kernels.component_abs(entries)
    roots = kernels.sqrt(kernels.abs(kernels.diagonal(entries)))
    scale = kernels.maximum(
        kernels.maximum(magnitude, magnitude.T), roots[:, None] * roots[None, :]
    )
    skew = kernels.component_abs(entries - entries.conj().T)
    close = kernels.all(skew <= checks.structure_tolerance(entries.shape[0], entries.dtype) * scale)
    consistent = require(close | ~finite, Status.VIOLATED)
    return kernels.maximum(consistent, require(finite))


def _prior_checks(a, root=None):
    # A Cholesky kernel may read a single triangle. Check the original
    # storage, including each axis of a distributed inverse.
    if isinstance(a, Dense):
        yield _check_hermitian(kernels.astype(a.matrix, dtype=working_precision(a)))
    elif isinstance(root, Triangular) and not isinstance(a, Product):
        # A dense Cholesky fallback on structured storage reads only half.
        yield _check_hermitian(ask(dense_entries(a)))
    elif isinstance(a, (Kronecker, BlockDiagonal)):
        for part in a.factors if isinstance(a, Kronecker) else a.blocks:
            yield from _prior_checks(part)


def _sandwich(left, matrix):
    """Apply left on both sides without storing its matrix or its inverse."""
    if isinstance(left, Inverse) and isinstance(left.operand, Triangular):
        root = left.operand
        entries = root.entries()
        lower = root.lower != (root.orientation in ("adjoint", "transpose"))
        first = kernels.solve_triangular(entries, matrix, lower=lower)
        return kernels.solve_triangular(entries, first.conj().T, lower=lower)
    first = ask(apply(left, matrix))
    return ask(apply(left, first.conj().T))


@factorization(
    factored_forms.separated,
    where=_pencil,
    when=((hermitian, positive_definite), (hermitian,)),
    forms=_pencil_requests,
    proof="Structax.WhiteningQR.pencil_from_root",
    reference="Golub & Van Loan, §8.7",
)
def pencil(pair: tuple[Operator, Operator], stored: Any) -> tuple[Operator, Operator]:
    """For A = S Sᴴ and S⁻¹ B S⁻ᴴ = Q Λ Qᴴ, X = S Q gives A = X Xᴴ and B = X Λ Xᴴ.

    `Structax.Dense.pencil` proves existence for the dense Hermitian pair.
    """
    first, second = stored
    prior = inverse_operand(pair[0])
    entries = kernels.astype(second.in_orientation(second.matrix), dtype=working_precision(second))
    statuses = [_check_hermitian(entries)]
    if isinstance(first, Dense):
        # Direct calls with a stored metric have no retained root.
        matrix = first.in_orientation(first.matrix)
        lower = kernels.cholesky(matrix)
        statuses.append(
            verify_promise(positive_definite, pair[0], kernels.all(kernels.isfinite(lower)))
        )
        root = triangular(lower)
    else:
        parts = factored_forms.sqrt_factor.parts(first)
        if parts is None:
            raise Unsupported("the metric needs a solvable root")
        (root,) = parts
    statuses.extend(_prior_checks(pair[0] if prior is None else prior, root))
    if prior is not None:
        root = inv(root.H)
    reduced = _sandwich(inv(root), entries)
    values, vectors = kernels.eigh(reduced)
    statuses.append(
        require(kernels.all(kernels.isfinite(values)) & kernels.all(kernels.isfinite(vectors)))
    )
    if isinstance(root, Triangular):
        # Both factors of the common basis carry the joint pencil checks.
        root = replace(root, matrix=guard(root.matrix, *statuses))
    basis = root @ orthonormal(guard(vectors, *statuses))
    unit = diag(kernels.ones((first.shape[0],), dtype=values.dtype))
    return basis @ unit @ basis.H, basis @ diag(guard(values, *statuses)) @ basis.H


def _precision_parts(a):
    if len(a.terms) != 2:
        return None
    for i, term in enumerate(a.terms):
        if not literal_one(a.weights[i]):
            continue
        prior = inverse_operand(term)
        if prior is not None and positive_definite in core.properties_of(prior):
            update = a.terms[1 - i]
            # Preserve the shared Woodbury core and diagonal-noise covariance
            # routes. Forming a nearly zero projected covariance separately
            # can also turn cancellation noise into an apparent skew.
            if (
                isinstance(prior, (Dense, Diagonal, Identity))
                and factored_forms.congruent_product(update) is not None
            ):
                continue
            if not literal_one(a.weights[1 - i]):
                update = update * a.weights[1 - i]
            if hermitian in core.properties_of(update) or hermitian in core.properties_of(a):
                return prior, update
    return None


def _precision_requests(a):
    prior, update = _precision_parts(a)
    return factored_forms.sqrt_factor.of(prior), *factored_forms.stored_matrix(update)


def _whiten(a, forms):
    prior, _ = _precision_parts(a)
    (lower,) = factored_forms.sqrt_factor.parts(forms[0])
    matrix = forms[1]
    entries = kernels.astype(matrix.in_orientation(matrix.matrix), dtype=working_precision(a))
    reduced = _sandwich(lower.H, entries)
    unit = kernels.eye(n=a.shape[0], dtype=reduced.dtype)
    statuses = [_check_hermitian(entries), *_prior_checks(prior, lower)]
    return inv(lower.H), reduced, unit, statuses


@factorization(
    factored_forms.congruence,
    where=lambda a: (
        positive_definite not in core.properties_of(a) and _precision_parts(a) is not None
    ),
    forms=_precision_requests,
    proof="Structax.WhiteningQR.whiten",
)
def whiten_hermitian(a: Sum, forms: Any) -> Operator:
    """Diagonalize I + Lᴴ G L to retain the inertia of K⁻¹ + G."""
    transform, reduced, unit, statuses = _whiten(a, forms)
    values, vectors = kernels.eigh(reduced + unit)
    statuses.append(
        require(kernels.all(kernels.isfinite(values)) & kernels.all(kernels.isfinite(vectors)))
    )
    basis = transform @ orthonormal(guard(vectors, *statuses))
    return basis @ diag(guard(values, *statuses)) @ basis.H


@factorization(
    factored_forms.sqrt_factor,
    when=positive_definite,
    where=lambda a: _precision_parts(a) is not None,
    forms=_precision_requests,
    proof="Structax.WhiteningQR.whiten",
)
def whiten_precision(a: Sum, forms: Any) -> Operator:
    """For K = L Lᴴ, K⁻¹ + G = L⁻ᴴ (I + Lᴴ G L) L⁻¹."""
    transform, reduced, unit, statuses = _whiten(a, forms)
    inner = kernels.cholesky(reduced + unit)
    valid = verify_promise(positive_definite, a, kernels.all(kernels.isfinite(inner)))
    if int(a.shape[0]):
        # Compute s_i² = 1 + Σ_j |reduced_ij| before cancellation with I.
        # Split the square root so even a row sum beyond dtype range is safe.
        magnitude = kernels.abs(reduced)
        peak = kernels.maximum(kernels.max(magnitude, axis=1), 1)
        mass = 1 / peak + kernels.sum(magnitude / peak[:, None], axis=1)
        s = kernels.sqrt(peak) * kernels.sqrt(mass)
        # W = L⁻¹ diag(s) carries roundoff through every elimination step.
        # Solve (diag(1/s) L) W = I to reuse the shift's identity.
        w = kernels.solve_triangular(inner / s[:, None], unit, lower=True)
        # Require tol ‖W[i, :]‖² < 1. A single scaled entry ≥ 1 already
        # fails, so saturate there before squaring to prevent overflow.
        tolerance = checks.pivot_tolerance(3 * a.shape[0], s.dtype)
        scaled = kernels.abs(w) * tolerance**0.5
        bounded = kernels.where(scaled < 1, scaled, 1)
        resolved = kernels.all(kernels.sum_squares(bounded.T) < 1)
        statuses.append(require(kernels.all(kernels.isfinite(w)) & resolved))
    factor = transform @ triangular(guard(inner, valid, *statuses))
    return factor @ factor.H


def _complex_weight(weight):
    return array_dtype(weight if hasattr(weight, "dtype") else type(weight)).kind == "c"


def _axis_order(parts):
    if (
        len(parts) == 2
        and positive_definite not in core.properties_of(parts[0])
        and positive_definite in core.properties_of(parts[1])
    ):
        return (1, 0)
    return tuple(range(len(parts)))


def _aligned(a: Sum) -> bool:
    """Whether every term is a Kronecker product over the same square axes, counting a
    multiple of the identity as one."""
    return aligned_axes(a) is not None and all(not _complex_weight(w) for w in a.weights)


def _axis_families(a: Sum) -> Any:
    """For each axis, a request to reduce that axis's factors jointly."""
    return tuple(
        factored_forms.FormRequest(
            tuple(parts[i] for i in _axis_order(parts)), factored_forms.separated
        )
        for parts in aligned_axes(a)
    )


@factorization(
    factored_forms.congruence,
    where=_aligned,
    forms=_axis_families,
    proof="Structax.Separable.separate_axes",
    reference=(
        "C. F. Van Loan, The ubiquitous Kronecker product, J. Comput. Appl. Math. 123 (2000); "
        "R. E. Lynch, J. R. Rice and D. H. Thomas, Numerische Mathematik 6 (1964)"
    ),
)
def separate_axes(a: Sum, axes: Any) -> Operator:
    """Σₜ wₜ ⊗ₐ Mₜₐ = (⊗ₐ Xₐ) (Σₜ wₜ ⊗ₐ Dₜₐ) (⊗ₐ Xₐ)ᴴ when the factors on each axis reduce
    jointly, Mₜₐ = Xₐ Dₜₐ Xₐᴴ. The middle is a diagonal matrix. It is `UNRESOLVED` where its
    terms cancel down to their own rounding errors."""
    separated = factored_forms.separated
    bases = []
    diagonals = [[] for _ in a.terms]
    for parts, forms in zip(aligned_axes(a), axes, strict=True):
        basis, *middles = separated.parts(forms)
        bases.append(basis)
        for i, middle in zip(_axis_order(parts), middles, strict=True):
            diagonals[i].append(_diagonal_values(middle))
    terms = [
        weight * reduce(kernels.kron, entries)
        for weight, entries in zip(a.weights, diagonals, strict=True)
    ]
    values = reduce(add, terms)
    if len(terms) > 1 and int(a.shape[0]):
        # A congruence that is no eigenform only serves solves, signs and determinants.
        signs = positive_semidefinite not in core.properties_of(a) and any(
            unitary not in core.properties_of(part) for part in bases
        )
        values = guard(values, require(_survives_cancellation(a, values, terms, every=signs)))
    basis = kron(*bases)
    return basis @ diag(values) @ basis.H


def _survives_cancellation(a, values, terms, *, every=False):
    sizes = reduce(add, map(kernels.abs, terms))
    every = every or positive_definite in core.properties_of(a)
    return survives_cancellation(values, sizes, aligned_axes(a), every=every)


@factorization(
    factored_forms.blockwise,
    where=lambda a: aligned_axes(a) is not None,
    forms=lambda a: tuple((req,) for req in _axis_families(a)),
    fallback_for=separate_axes,
    proof="Structax.Separable.separate_one_axis",
    reference="C. F. Van Loan, The ubiquitous Kronecker product, J. Comput. Appl. Math. 123 (2000)",
)
def separate_one_axis(a: Sum, forms: Any, *, requests: Any) -> Operator:
    """Σₜ wₜ Mₜ ⊗ Nₜ = (X ⊗ I) (⊕ᵢ Σₜ wₜ dₜᵢ Nₜ) (X ⊗ I)ᴴ when the factors on one axis
    reduce jointly, Mₜ = X Dₜ Xᴴ with Dₜ = diag(dₜ). Each mode i leaves a block on all
    remaining axes, whose factors keep their Kronecker order, never formed whole. The
    blocks carry the sum's Hermitian and definiteness promises, by Sylvester's law of
    inertia, since X ⊗ I is invertible. It stands in for `separate_axes` where that
    rule cannot reduce every axis. The diagonal of a definite block bounds its smallest
    eigenvalue, so a definite sum is `UNRESOLVED` where its terms cancel there."""
    axes = aligned_axes(a)
    (request,) = requests
    axis = next(
        index
        for index, family in enumerate(axes)
        if all(
            same(family[i], part)
            for i, part in zip(_axis_order(family), request.operators, strict=True)
        )
    )
    basis, *middles = request.shape.parts(forms[0])
    count = basis.shape[1]
    order = _axis_order(axes[axis])
    weights: list[Any] = [None] * len(a.terms)
    for index, middle in zip(order, middles, strict=True):
        weights[index] = a.weights[index] * _diagonal_values(middle)

    remaining = axes[:axis] + axes[axis + 1 :]
    terms = tuple(kron(*parts) for parts in zip(*remaining, strict=True))
    if len(terms) > 1 and int(a.shape[0]) and positive_definite in core.properties_of(a):
        mains = [
            weight[:, None] * main_diagonal(term)
            for weight, term in zip(weights, terms, strict=True)
        ]
        resolved = _survives_cancellation(a, reduce(add, mains), mains)
        weights[0] = guard(weights[0], require(resolved))
    batched = map_leaves(terms, lambda _, v: kernels.broadcast_to(v, shape=(count, *v.shape)))
    properties = core.properties_of(a).intersection(
        (hermitian, positive_semidefinite, positive_definite)
    )
    blocks = MappedDirectSum(Sum(tuple(weights), batched, properties=properties), count)

    widths = tuple(family[0].shape[0] for family in axes)
    transform = kron(basis, identity(prod(widths[:axis] + widths[axis + 1 :])))
    if axis:
        size = prod(widths)
        indices = kernels.reshape(kernels.arange(n=size), shape=widths)
        indices = kernels.moveaxis(indices, source=axis, destination=0)
        transform = (
            permutation_from_bijection(kernels.reshape(indices, shape=(size,))).H @ transform
        )
    return transform @ blocks @ transform.H


@factorization(
    factored_forms.sqrt_factor,
    forms=lambda a: (factored_forms.FormRequest(inv(a), factored_forms.sqrt_factor),),
    proof="Structax.Closure.root_inverse",
)
def sqrt_factor_inverse(a: Inverse, forms: Any) -> Operator:
    """A⁻¹ = S⁻ᴴ S⁻¹ when A = S Sᴴ with S square and invertible, so S⁻ᴴ is a root of A⁻¹:
    the root of A serves its inverse, with no factorization of A⁻¹."""
    (root,) = factored_forms.sqrt_factor.parts(forms[0])
    return inv(root.H) @ inv(root)


@factorization(
    factored_forms.eigen,
    where=_aligned,
    forms=_axis_families,
    proof="Structax.Separable.separate_axes",
    reference=separate_axes.reference,
)
def separate_eigen_axes(a: Sum, axes: Any) -> Operator:
    """Joint unitary bases give the eigenvalues of a sum of Kronecker products."""
    form = separate_axes.body(a, axes)
    if factored_forms.eigen.parts(form) is None:
        raise Unsupported("an eigen form needs unitary bases on every axis")
    return form


def _diagonal_forms(a, *, independent=False):
    parts = a.terms if isinstance(a, Sum) else a.factors
    if (
        isinstance(a, Sum)
        and a.shape == (1, 1)
        and len(parts) == 2
        and isinstance(parts[0], Identity)
        and isinstance(parts[1], Product)
    ):
        # The rank-one Woodbury core I + w Y A⁻¹ X is itself a scalar,
        # even though the rectangular factors have no diagonal forms.
        yield ()
    if independent and isinstance(a, Product) and len(parts) > 2:
        # Disjoint selection sandwiches are themselves diagonal. Request
        # each once. Rebracketing their entrywise product costs the same
        # unless a subproduct can be reused or a target prices depth.
        ranges = tuple(contraction_ranges(a))
        if (
            ranges
            and sum(j - i for i, j in ranges) == len(parts)
            and all(j - i == 2 for i, j in ranges)
            and len({id(parts[j - 1].indices) for _, j in ranges}) == len(ranges)
            and len({part.dtype for part in parts}) == 1
        ):
            yield tuple(factored_forms.diagonal.of(multi_dot(parts[i:j])) for i, j in ranges)
            return
    yield tuple(factored_forms.FormRequest(part, factored_forms.diagonal) for part in parts)
    if not isinstance(a, Product) or len(parts) < 3 or a.shape[0] != a.shape[1]:
        return
    for cut in range(1, len(parts)):
        if parts[cut].shape[0] == a.shape[0]:
            left = multi_dot(parts[:cut])
            right = multi_dot(parts[cut:])
            yield (
                factored_forms.FormRequest(left, factored_forms.diagonal),
                factored_forms.FormRequest(right, factored_forms.diagonal),
            )


@factorization(
    factored_forms.diagonal, forms=_diagonal_forms, proof="Structax.Closure.diagonal_algebra"
)
def merge_diagonals(a: Sum | Product | Kronecker, forms: Any) -> Operator:
    """Sums, products and Kronecker products of diagonal matrices are diagonal.
    Identities count as diagonal. A definite Kronecker sum is `UNRESOLVED` where its terms
    cancel down to their rounding errors."""
    if not forms:
        # Keep the usual pivoted core solve when its scalar fits. The verified
        # Woodbury program relies on that factorization.
        if current().dense_entry_limit != 0:
            raise Unsupported("the scalar core fits the dense formation limit")
        return diag(ask(apply(a, kernels.ones((1,), dtype=entry_dtype(a)))))
    values = map(_diagonal_values, forms)
    if isinstance(a, Sum):
        terms = [w * d for w, d in zip(a.weights, values, strict=True)]
        total = reduce(add, terms)
        if (
            len(terms) > 1
            and aligned_axes(a) is not None
            and positive_definite in core.properties_of(a)
        ):
            total = guard(total, require(_survives_cancellation(a, total, terms)))
        return diag(total)
    combine = kernels.kron if isinstance(a, Kronecker) else mul
    return diag(reduce(combine, values))


@factorization(
    factored_forms.dense,
    where=lambda a: bool(a._entrywise_operands),
    forms=lambda a: (
        (
            factored_forms.FormRequest(a._entrywise_operands[0], factored_forms.dense),
            factored_forms.FormRequest(a._entrywise_operands[1], factored_forms.dense),
        ),
    ),
    proof="Structax.Dense.hadamard",
)
def multiply_entrywise(a: TensorNetwork, stored: Any) -> Operator:
    """The entrywise product of two stored matrices is the stored matrix of their
    entrywise products. It is what the diagonal of a factored form needs of each small
    factor."""
    left, right = (factored_forms.dense.parts(form)[0] for form in stored)
    return dense(left.in_orientation(left.matrix) * right.in_orientation(right.matrix))


def _precision_sum(a):
    # Residual norm queries can share a dense coefficient with the forward
    # solve. Read the validated congruence in that case too, so an invalid
    # prior cannot be hidden by a positive update.
    return isinstance(a, Sum) and _precision_parts(a) is not None


@factorization(
    factored_forms.dense,
    where=_precision_sum,
    forms=lambda a: (factored_forms.congruence.of(a),),
    proof="Structax.Dense.form",
)
def precision_entries(a: Sum, forms: Any) -> Operator:
    """Apply the guarded congruence to basis columns when precision entries are required."""
    return _form_matrix(forms[0], entry_dtype(a))


@factorization(
    factored_forms.dense, where=lambda a: not _precision_sum(a), proof="Structax.Dense.form"
)
def materialize_dense(a: Operator) -> Operator:
    """Any operator with an action equals the stored matrix of that action.

    This rule applies within `Limits.max_dense_entries`, so by
    default only to operators no larger than an array you already supplied: the small
    matrix of a low-rank update, or one factor of a Kronecker product. It is formed through
    its shorter side, so nothing larger than the matrix itself is allocated.
    """
    if isinstance(a, Dense):
        return a
    return _form_matrix(a, entry_dtype(a))


@factorization(factored_forms.working_dense, proof="Structax.Dense.form")
def materialize_working_dense(a: Operator) -> Operator:
    """Form the matrix of the operator acting on vectors in its working precision."""
    return _form_matrix(a, working_precision(a))


def _form_matrix(a, dtype):
    if dtype == np.dtype(bool):
        raise Unsupported("Boolean tensor entries require a wire contraction")
    if (entries := capacitance_entries(a, dtype)) is not None:
        return dense(entries, *a.properties)
    action = matrix_action(a, dtype)
    columns = ask(action)
    if columns.shape != action.operator.shape:
        columns = columns.reshape(action.operator.shape)
    return dense(matrix_orientation(a, columns), *a.properties)


roots = (
    sqrt_factor_stored_gram,
    qr_stored_gram,
    eigen_stored_gram,
    normal_equations,
    sqrt_factor_inverse,
    whiten_precision,
    whiten_hermitian,
    precision_entries,
)
materializations = (materialize_dense, materialize_working_dense)
joint = (
    separate_with_identity,
    separate_repeated,
    pencil,
    separate_axes,
    separate_eigen_axes,
    separate_one_axis,
    merge_diagonals,
    multiply_entrywise,
)


rules = roots + materializations + joint
