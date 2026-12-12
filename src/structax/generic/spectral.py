"""Least squares, singular values and functions of matrices: the queries answered
through a factored form that shows a spectrum or an orthonormal basis.

    least squares     x = V C⁺ Uᴴ b from an isometric form A = U C Vᴴ
    singular values   those of C, read off when C is diagonal, from a small SVD of C
                      when it is triangular
    matrix functions  f(X Λ X⁻¹) = X f(Λ) X⁻¹ from an eigen form, for a normal operator
"""

from functools import reduce
from typing import Any

from .. import kernels
from ..checks import tolerance
from ..errors import Unsupported
from ..ir import ask, guard, require, verify_promise
from ..operators import (
    BlockDiagonal,
    Diagonal,
    Identity,
    Inverse,
    Kronecker,
    NullSpace,
    Operator,
    Product,
    Pseudoinverse,
    Triangular,
    block_diag,
    diag,
    inv,
    kron,
    orthonormal,
)
from ..properties import Property, hermitian, unitary
from ..queries import (
    Apply,
    Eigenvalues,
    LeastSquares,
    SingularValues,
    apply,
    diagonal,
    eigvals,
    lstsq,
    solve,
    svdvals,
)
from ..rules import forms as factored_forms
from ..rules.core import factorization, properties_of, reduction
from ..rules.forwarding import as_original
from .schur_values import magnitude_order

Array = Any
PENROSE = "R. Penrose, A generalized inverse for matrices, 1955"


def _isometric_form(a: Operator) -> Any:
    """A request for `a` in isometric form."""
    return (factored_forms.FormRequest(a, factored_forms.isometric),)


def singular_parts(form: Operator) -> tuple[Operator, Array, Operator]:
    """An isometric form read as U diag(s) Vᴴ with s ≥ 0: a diagonal core as it is, its
    phases moved into U; a triangular core through a small SVD of its entries, composed
    with the outer factors. The triplets are thin and stay in basis order unless the core's
    SVD sorts them."""
    if isinstance(form, (Kronecker, BlockDiagonal)):
        tensor = isinstance(form, Kronecker)
        axes = form.factors if tensor else form.blocks
        left, spectra, right = zip(*(singular_parts(axis) for axis in axes), strict=True)
        combine = kron if tensor else block_diag
        values = reduce(kernels.kron, spectra) if tensor else kernels.concatenate(spectra)
        return combine(*left), values, combine(*right)
    parts = factored_forms.isometric.parts(form)
    if parts is None:
        raise Unsupported("the singular subspaces need an isometric form")
    left, core, right = parts
    if isinstance(core, Identity):
        ones = kernels.ones((core.n,), dtype=form.dtype or "real")
        return left, kernels.real(ones), right
    if isinstance(core, Triangular):
        u, values, vh = kernels.svd(core.entries())
        v = orthonormal(kernels.conj(kernels.transpose(vh)))
        return left @ orthonormal(u), values, right @ v
    entries = core.values
    if core.orientation in ("adjoint", "conjugate"):
        entries = kernels.conj(entries)
    values = kernels.abs(entries)
    nonzero = values > 0
    phases = kernels.where(nonzero, entries / kernels.where(nonzero, values, 1), 1)
    return left @ diag(phases), values, right


def kept_singular_values(values, rtol):
    magnitude = kernels.abs(values)
    if rtol is None or not int(values.shape[0]):
        return magnitude > 0
    return magnitude > rtol * kernels.max(magnitude)


def resolved_singular_values(a, values):
    """The singular values that exceed the rounding error at the scale of A."""
    scale = kernels.max(values) if int(values.shape[0]) else 0
    return values > tolerance(max(a.shape, key=int), values.dtype) * scale


def _rank_mask(a, values, rtol, rank):
    keep = kept_singular_values(values, rtol)
    finite = kernels.all(kernels.isfinite(values))
    statuses = [require(finite)]
    if rtol is None:
        resolved = resolved_singular_values(a, values)
        if rank is None:
            statuses.append(require(kernels.all(kernels.where(keep, resolved, True))))
        else:
            count = kernels.sum(kernels.astype(resolved, dtype="index"))
            nonzero = kernels.sum(kernels.astype(keep, dtype="index"))
            if isinstance(a, Diagonal):
                # The stored diagonal determines rank exactly, even below the SVD error scale.
                exact = kernels.sum(kernels.astype(kernels.ne(a.values, 0), dtype="index"))
                can_have_rank = kernels.eq(exact, rank)
            else:
                can_have_rank = (count <= rank) & (nonzero >= rank)
            statuses.append(
                verify_promise(
                    Property(f"rank={rank}"), a, kernels.where(finite, can_have_rank, True)
                )
            )
            statuses.append(require(kernels.eq(count, rank)))
            keep = resolved
    return keep, statuses


def pseudoinverse_fit(a: Pseudoinverse, vector: Array) -> LeastSquares:
    return LeastSquares(operator=a.operand, vector=vector, rtol=a.rtol, rank=a.rank)


@reduction(Apply, batchable=True, proof="Structax.Spectral.lstsq_isometric", reference=PENROSE)
def apply_pseudoinverse(a: Pseudoinverse, vector: Array) -> Array:
    """A⁺ b is the minimum-norm least-squares fit of A x to b."""
    value = ask(pseudoinverse_fit(a, vector), per_column=True)
    return as_original(value, apply(a, vector).output_spec(frozenset())[1])


@factorization(
    factored_forms.isometric,
    forms=lambda a: (factored_forms.FormRequest(a, factored_forms.eigen),),
    proof="Structax.Spectral.svdvals_from_unitary_eigen",
)
def isometric_from_unitary_eigen(a: Operator, forms: Any) -> Operator:
    """Retain a unitary eigenbasis as singular subspaces for both derivative directions."""
    basis, _ = factored_forms.eigen.parts(forms[0])
    if unitary not in properties_of(basis):
        raise Unsupported("an isometric eigen form needs a unitary basis")
    return forms[0]


@reduction(
    Apply,
    batchable=True,
    forms=lambda a: _isometric_form(a.operand),
    proof="Structax.Spectral.null_projector",
    reference=PENROSE,
)
def apply_null_space(a: NullSpace, forms: Any, vector: Array) -> Array:
    """The kernel projector is I − Vₖ Vₖᴴ, where Vₖ spans the kept right singular space."""
    (form,) = forms
    _, values, right = singular_parts(form)
    keep, statuses = _rank_mask(a.operand, values, a.rtol, a.rank)
    coordinates = ask(apply(right.H, vector), per_column=True)
    mask = keep if len(vector.shape) == 1 else keep[:, None]
    kept = guard(kernels.where(mask, coordinates, 0), *statuses)
    projected = ask(apply(right, kept), per_column=True)
    return as_original(vector - projected, apply(a, vector).output_spec(frozenset())[1])


@reduction(
    LeastSquares, batchable=True, forms=_isometric_form, proof="Structax.Spectral.lstsq_isometric"
)
def least_squares_isometric(
    a: Operator, forms: Any, vector: Array, rtol: float | None, rank: int | None
) -> Array:
    """The minimum-norm least-squares solution of A x ≈ b for A = U C Vᴴ is V C⁺ Uᴴ b.

    C is triangular (QR, LQ) when A has full rank and diagonal (SVD) otherwise. With
    `rtol`, the singular values of C at or below rtol · σ_max are treated as zero,
    using a small SVD when C is triangular.
    """
    form = forms[0]
    left, core, right = factored_forms.isometric.parts(form)
    if isinstance(core, Triangular) and rtol is None and rank is None:
        projected = ask(apply(left.H, vector), per_column=True)
        coordinates = ask(solve(core, projected), per_column=True)
    elif isinstance(core, Identity) and rank is None:
        projected = ask(apply(left.H, vector), per_column=True)
        coordinates = projected if rtol is None or rtol < 1 else projected * 0
    else:
        left, values, right = singular_parts(form)
        projected = ask(apply(left.H, vector), per_column=True)
        keep, statuses = _rank_mask(a, values, rtol, rank)
        reciprocal = kernels.where(keep, 1 / kernels.where(keep, values, 1), 0)
        valid = require(kernels.all(kernels.isfinite(reciprocal)))
        coordinates = diag(guard(reciprocal, valid, *statuses)).matvec(projected)
    value = ask(apply(right, coordinates), per_column=True)
    _, dtype = LeastSquares(operator=a, vector=vector).output_spec(frozenset())
    return as_original(value, dtype)


@reduction(
    SingularValues,
    forms=_isometric_form,
    proof="Structax.Spectral.svdvals_from_unitary_eigen",
)
def svdvals_from_unitary_eigen(a: Operator, forms: Any, k: int | None) -> Array:
    """The singular values in a unitary eigenbasis are the absolute eigenvalues."""
    parts = factored_forms.eigen.parts(forms[0])
    if parts is None:
        raise Unsupported("singular values need a unitary eigenbasis")
    basis, middle = parts
    if unitary not in properties_of(basis):
        raise Unsupported("singular values need a unitary eigenbasis")
    values = kernels.flip(kernels.sort(kernels.abs(ask(diagonal(middle)))))
    values = guard(values, require(kernels.all(kernels.isfinite(values))))
    return values if k is None else values[:k]


@reduction(SingularValues, forms=_isometric_form, proof="Structax.Spectral.svals_isometric")
def svdvals_isometric(a: Operator, forms: Any, k: int | None) -> Array:
    """The singular values of A = U C Vᴴ are those of C: its diagonal when it is diagonal,
    and those of a small SVD when it is triangular. The thin spectrum is sorted in
    decreasing order and completed with exact zeros to min(m, n)."""
    _, values, _ = singular_parts(forms[0])
    values = kernels.flip(kernels.sort(values))
    missing = min(a.shape, key=int) - values.shape[0]
    if int(missing):
        values = kernels.pad(values, after=missing)
    values = guard(values, require(kernels.all(kernels.isfinite(values))))
    return values if k is None else values[:k]


# Factor callbacks flatten structural axes with RHS columns and collapse status.
@reduction(LeastSquares, batchable=False, proof="Structax.Spectral.pinv_kron", reference=PENROSE)
def lstsq_kron(a: Kronecker, vector: Array, rtol: float | None, rank: int | None) -> Array:
    """The pseudoinverse of a Kronecker product is the Kronecker product of its
    factors' pseudoinverses."""
    if rtol is not None:
        raise Unsupported("a global singular value cutoff needs the singular values of the product")
    if rank is not None:
        raise Unsupported("a global rank promise needs the singular values of the product")
    return a.H.action(vector, lambda adjoint, columns: ask(lstsq(adjoint.H, columns)))


@reduction(
    LeastSquares, batchable=True, proof="Structax.Spectral.pinv_direct_sum", reference=PENROSE
)
def lstsq_direct_sum(
    a: BlockDiagonal, vector: Array, rtol: float | None, rank: int | None
) -> Array:
    """The pseudoinverse of a direct sum is the direct sum of the blocks' pseudoinverses."""
    if rtol is not None or rank is not None:
        raise Unsupported("a global cutoff or rank promise needs the singular values of the blocks")
    return a.H.action(
        vector, lambda adjoint, columns: ask(lstsq(adjoint.H, columns), per_column=True)
    )


@factorization(
    factored_forms.isometric,
    forms=lambda a: tuple(
        factored_forms.FormRequest(axis, factored_forms.isometric) for axis in a.factors
    ),
    proof="Structax.Spectral.isometric_kron",
)
def isometric_kron(a: Kronecker, forms: Any) -> Operator:
    """Tensor products of the factors' thin isometric forms give a thin isometric
    form of their Kronecker product."""
    return kron(*forms)


@factorization(
    factored_forms.isometric,
    forms=lambda a: tuple(
        factored_forms.FormRequest(part, factored_forms.isometric) for part in a.blocks
    ),
    proof="Structax.Spectral.isometric_direct_sum",
)
def isometric_direct_sum(a: BlockDiagonal, forms: Any) -> Operator:
    """The direct sum of thin isometric forms gives a thin isometric form of the direct sum."""
    return block_diag(*forms)


@factorization(
    factored_forms.eigen,
    where=lambda a: all(p.shape[0] == p.shape[1] for p in a.factors),
    forms=lambda a: tuple(factored_forms.FormRequest(p, factored_forms.eigen) for p in a.factors),
    proof="Structax.Spectral.eigen_kron",
)
def eigen_kron(a: Kronecker, forms: Any) -> Operator:
    """The tensor products of eigenvectors diagonalize the Kronecker product, with
    eigenvalues equal to the products of the factors' eigenvalues."""
    bases, diagonals = zip(*(factored_forms.eigen.parts(form) for form in forms), strict=True)
    basis = kron(*bases)
    values = reduce(kernels.kron, (ask(diagonal(part)) for part in diagonals))
    return basis @ diag(values) @ inv(basis)


@reduction(
    Eigenvalues,
    where=lambda a: all(p.shape[0] == p.shape[1] for p in a.factors),
    proof="Structax.Hypergraph.network_kronecker",
)
def eigvals_kronecker(a: Kronecker, k: int | None, which: str) -> Array:
    """Multiply the factor spectra using their Schur eigenvalues even without eigenbases."""
    properties = properties_of(a)
    if hermitian in properties and not all(hermitian in properties_of(p) for p in a.factors):
        raise Unsupported("the Kronecker spectrum needs checked Hermitian factors")
    values = reduce(kernels.kron, (ask(eigvals(p)) for p in a.factors))
    _, dtype = Eigenvalues(operator=a).output_spec(properties)
    values = as_original(values, dtype)
    if hermitian in properties:
        values = kernels.sort(values)
        return (kernels.flip(values) if k is not None and which == "largest" else values)[:k]
    order = magnitude_order(values, "largest" if k is None else which)
    return kernels.gather(values, order[:k])


@factorization(
    factored_forms.eigen,
    forms=lambda a: (factored_forms.FormRequest(inv(a), factored_forms.eigen),),
    proof="Structax.Closure.eigvals_inverse",
)
def eigen_inverse(a: Inverse, forms: Any) -> Operator:
    """A⁻¹ = X Λ⁻¹ X⁻¹ when A = X Λ X⁻¹ is invertible: the same eigenvectors, the
    reciprocal eigenvalues."""
    basis, middle = factored_forms.eigen.parts(forms[0])
    values = ask(diagonal(middle))
    valid = kernels.isfinite(values) & kernels.ne(values, 0)
    reciprocal = 1 / kernels.where(valid, values, 1)
    return (
        basis
        @ diag(guard(reciprocal, require(kernels.all(valid & kernels.isfinite(reciprocal)))))
        @ inv(basis)
    )


@factorization(
    factored_forms.eigen,
    where=lambda a: all(part.shape[0] == part.shape[1] for part in a.blocks),
    forms=lambda a: tuple(
        factored_forms.FormRequest(part, factored_forms.eigen) for part in a.blocks
    ),
    proof="Structax.Closure.eigvals_direct_sum",
)
def eigen_direct_sum(a: BlockDiagonal, forms: Any) -> Operator:
    """A₁ ⊕ … ⊕ A_k = X Λ X⁻¹ with X = X₁ ⊕ … ⊕ X_k and Λ = Λ₁ ⊕ … ⊕ Λ_k
    when each Aᵢ = Xᵢ Λᵢ Xᵢ⁻¹."""
    bases, diagonals = zip(*(factored_forms.eigen.parts(form) for form in forms), strict=True)
    basis = block_diag(*bases)
    values = kernels.concatenate(tuple(ask(diagonal(part)) for part in diagonals))
    return basis @ diag(values) @ inv(basis)


@reduction(
    Eigenvalues,
    where=lambda a: factored_forms.gram_factor(a) is not None,
    proof="Structax.Spectral.eigvals_gram",
)
def eigvals_gram(a: Product, k: int | None) -> Array:
    """The eigenvalues of X Xᴴ, or of Xᴴ X, are the squares of the singular values of X,
    with as many further zeros as the side exceeds their number. No promise is needed."""
    if k is not None:
        raise Unsupported("a partial spectrum needs a named iterative method")
    values = ask(svdvals(factored_forms.gram_factor(a)))
    squared = values * values
    ordered = kernels.pad(kernels.flip(squared), before=a.shape[0] - squared.shape[0])
    return as_original(ordered, Eigenvalues(operator=a).output_spec(properties_of(a))[1])


rules = (
    isometric_from_unitary_eigen,
    svdvals_from_unitary_eigen,
    apply_pseudoinverse,
    apply_null_space,
    least_squares_isometric,
    svdvals_isometric,
    lstsq_kron,
    lstsq_direct_sum,
    isometric_kron,
    isometric_direct_sum,
    eigen_kron,
    eigvals_kronecker,
    eigen_inverse,
    eigen_direct_sum,
    eigvals_gram,
)
pending = ()
