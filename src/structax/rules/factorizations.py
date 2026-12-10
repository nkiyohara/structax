"""Factorizations: an operator rewritten as a product of easy parts, from its values.

Each returns an operator equal to its argument, of the shape it declares. What that
form is good for is not said here; it follows from the reductions in the `closure_*.py` modules.
"""

from functools import reduce
from math import prod
from operator import add, mul
from typing import Any

import numpy as np

from .. import checks, kernels
from ..algebra import TensorNetwork
from ..backends import canonical_dtype
from ..checks import resolved
from ..errors import Unsupported
from ..fields import map_leaves
from ..ir import ask, guard, require, verify_promise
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
    block_diag,
    dense,
    diag,
    identity,
    inv,
    kron,
    multi_dot,
    orthonormal,
    same,
    triangular,
)
from ..operators.builders import permutation_from_bijection
from ..properties import (
    full_column_rank,
    full_row_rank,
    hermitian,
    positive_definite,
    positive_semidefinite,
    unitary,
)
from ..queries import SqrtFactor, apply, entry_dtype, working_precision
from ..result import Status
from . import core
from . import forms as factored_forms
from .core import factorization, reduction
from .lowrank import capacitance_entries

working_dense = factored_forms.FactoredForm(
    "dense in working precision",
    lambda a: (a,) if isinstance(a, Dense) and a.dtype.kind in "fc" else None,
    part_names=factored_forms.dense.part_names,
)


def _stored(a: Operator) -> Any:
    """A request for `a` as a stored matrix. A `Dense` meets it as it is; anything else
    is formed, within `Limits.max_dense_entries`."""
    dtype = a.dtype
    shape = (
        working_dense
        if not isinstance(a, Dense) and isinstance(dtype, np.dtype) and dtype.kind in "iu"
        else factored_forms.dense
    )
    return (factored_forms.FormRequest(a, shape),)


@reduction(
    SqrtFactor,
    where=lambda a: isinstance(factored_forms.gram_factor(a), Dense),
    proof="Structax.SelectionLowRank.stored_gram_root",
)
def sqrt_factor_stored_gram(a: Product):
    """Pad a thin Gram factor, or compress a wide factor using the QR of its adjoint."""
    factor = factored_forms.gram_factor(a)
    u = kernels.astype(factor.oriented(factor.matrix), dtype=working_precision(a))
    if int(u.shape[1]) > int(u.shape[0]):
        _, r = kernels.qr(u.conj().T)
        root = r.conj().T
    else:
        padding = kernels.zeros((u.shape[0], u.shape[0] - u.shape[1]), dtype=u.dtype, like=u)
        root = kernels.concatenate((u, padding), axis=1)
    return guard(root, require(kernels.all(kernels.isfinite(root))))


@factorization(
    factored_forms.sqrt_factor,
    when=positive_definite,
    verifies=(positive_definite,),
    proof="Structax.Diagonal.root",
)
def sqrt_factor_diagonal(a: Diagonal) -> Operator:
    """diag(d) = S Sᴴ with S = diag(√d), for finite d > 0."""
    factor = _diagonal_root(a.values, a)
    return factor @ factor.H


def _diagonal_root(values, subject):
    entries = kernels.real(values)
    valid = kernels.isfinite(entries) & (entries > 0) & kernels.eq(kernels.imag(values), 0)
    status = verify_promise(positive_definite, subject, kernels.all(valid))
    return diag(guard(kernels.sqrt(kernels.where(valid, entries, 1)), status))


@factorization(
    factored_forms.sqrt_factor,
    forms=lambda a: tuple(
        factored_forms.FormRequest(axis, factored_forms.sqrt_factor) for axis in a.factors
    ),
    proof="Structax.Kron.root",
)
def sqrt_factor_kron(a: Kronecker, forms: Any) -> Operator:
    """kron(A₁, …, A_k) = S Sᴴ with S = kron(S₁, …, S_k) when each Aᵢ = Sᵢ Sᵢᴴ,
    since the Kronecker product is multiplicative and commutes with the adjoint."""
    factor = kron(*(factored_forms.sqrt_factor.parts(form)[0] for form in forms))
    return factor @ factor.H


@factorization(
    factored_forms.sqrt_factor,
    where=lambda a: all(part.shape[0] == part.shape[1] for part in a.blocks),
    forms=lambda a: tuple(
        factored_forms.FormRequest(part, factored_forms.sqrt_factor) for part in a.blocks
    ),
    proof="Structax.Closure.root_direct_sum",
)
def sqrt_factor_block_diagonal(a: BlockDiagonal, forms: Any) -> Operator:
    """A₁ ⊕ … ⊕ A_k = S Sᴴ with S = S₁ ⊕ … ⊕ S_k when each Aᵢ = Sᵢ Sᵢᴴ, since the direct
    sum is multiplicative and commutes with the adjoint."""
    factor = block_diag(*(factored_forms.sqrt_factor.parts(form)[0] for form in forms))
    return factor @ factor.H


@factorization(
    factored_forms.sqrt_factor,
    when=(hermitian, positive_definite),
    verifies=(positive_definite,),
    proof="Structax.Dense.cholesky",
    forms=_stored,
    reference="Golub & Van Loan, Matrix Computations, 4th ed., §4.2",
)
def cholesky(a: Operator, stored: Any) -> Operator:
    """A = L Lᴴ with L lower triangular. For finite input, a breakdown refutes positive
    definiteness given that A is Hermitian. The factorization uses the lower triangle."""
    (form,) = stored
    (matrix,) = factored_forms.dense.parts(form)
    entries = matrix.matrix
    lower = kernels.cholesky(entries)
    finite = kernels.all(kernels.isfinite(entries))
    valid = verify_promise(positive_definite, a, kernels.all(kernels.isfinite(lower)))
    status = kernels.where(finite, valid, int(Status.UNRESOLVED))
    factor = triangular(guard(lower, status))
    return matrix.in_orientation(factor @ factor.H)


@factorization(
    factored_forms.solvable,
    where=lambda a: int(a.shape[0]) == int(a.shape[1]),
    forms=_stored,
    proof="Structax.Dense.lu",
    reference="Golub & Van Loan, §3.4",
)
def lu(a: Operator, stored: Any) -> Operator:
    """A = P L U with partial pivoting, for a square matrix."""
    (form,) = stored
    (matrix,) = factored_forms.dense.parts(form)
    packed, pivots = kernels.lu(matrix.matrix)
    packed = guard(packed, require(kernels.all(kernels.isfinite(packed))))
    row_permutation = permutation_from_bijection(kernels.pivots_to_permutation(pivots))
    factors = row_permutation.T @ triangular(packed, unit=True) @ triangular(packed, lower=False)
    return matrix.in_orientation(factors)


@factorization(
    factored_forms.eigen,
    when=hermitian,
    forms=_stored,
    proof="Structax.Dense.eigh",
    reference="Golub & Van Loan, §8",
)
def eigh(a: Operator, stored: Any) -> Operator:
    """A = Q Λ Qᴴ with Q unitary and Λ real, reading the lower triangle only."""
    (matrix,) = factored_forms.dense.parts(stored[0])
    entries = matrix.matrix
    values, vectors = kernels.eigh(entries)
    valid = kernels.all(kernels.isfinite(values)) & kernels.all(kernels.isfinite(vectors))
    promises = ()
    if isinstance(a, TensorNetwork):
        finite = kernels.all(kernels.isfinite(entries))
        promises = (verify_promise(hermitian, a, checks.hermitian(entries) | ~finite),)
        valid = valid & finite
    status = require(valid)
    basis = orthonormal(guard(vectors, status, *promises))
    return matrix.in_orientation(basis @ diag(guard(values, status, *promises)) @ basis.H)


@factorization(
    factored_forms.isometric,
    where=lambda a: int(a.shape[0]) >= int(a.shape[1]),
    when=full_column_rank,
    forms=_stored,
    proof="Structax.Dense.qr",
    reference="Golub & Van Loan, §5.2",
)
def qr(a: Operator, stored: Any) -> Operator:
    """A = Q R with Q of orthonormal columns and R upper triangular, for a tall matrix of
    full column rank."""
    (matrix,) = factored_forms.dense.parts(stored[0])
    return _qr(matrix.oriented(matrix.matrix))


@factorization(
    factored_forms.isometric,
    where=lambda a: int(a.shape[0]) <= int(a.shape[1]),
    when=full_row_rank,
    forms=_stored,
    proof="Structax.Dense.lq",
)
def lq(a: Operator, stored: Any) -> Operator:
    """A = L Qᴴ with L lower triangular and Q of orthonormal columns, for a wide matrix of
    full row rank."""
    (matrix,) = factored_forms.dense.parts(stored[0])
    adjoint = matrix.H
    return _qr(adjoint.oriented(adjoint.matrix)).H


def _qr(matrix):
    q, r = kernels.qr(matrix)
    valid = require(kernels.all(kernels.isfinite(q)) & kernels.all(kernels.isfinite(r)))
    if int(r.shape[0]):
        valid_rank = require(resolved(kernels.diagonal(r), kernels.max(kernels.abs(r))))
        r = guard(r, valid_rank)
    return orthonormal(guard(q, valid)) @ triangular(r, lower=False)


@factorization(
    factored_forms.isometric,
    forms=_stored,
    proof="Structax.Dense.svd",
    reference="Golub & Van Loan, §8.6",
)
def svd(a: Operator, stored: Any) -> Operator:
    """A = U Σ Vᴴ with U and V of orthonormal columns and Σ diagonal, nonnegative and
    decreasing, for a matrix of any shape and rank."""
    (matrix,) = factored_forms.dense.parts(stored[0])
    u, values, vh = kernels.svd(matrix.matrix)
    valid = require(
        kernels.all(kernels.isfinite(values))
        & kernels.all(kernels.isfinite(u))
        & kernels.all(kernels.isfinite(vh))
    )
    v = orthonormal(kernels.conj(kernels.transpose(vh)))
    return matrix.in_orientation(orthonormal(u) @ diag(guard(values, valid)) @ v.H)


def _pencil(pair: tuple[Operator, Operator]) -> bool:
    """Whether the pair consists of square operators of the same shape."""
    return (
        len(pair) == 2 and pair[0].shape == pair[1].shape and pair[0].shape[0] == pair[0].shape[1]
    )


def _distinct(operators):
    unique = []
    for part in operators:
        if not any(same(part, other) for other in unique):
            unique.append(part)
    return tuple(unique)


def _identity_family(operators):
    return (
        len(operators) >= 2
        and all(a.shape == operators[0].shape for a in operators)
        and len(_distinct(tuple(a for a in operators if factored_forms.identity_weight(a) is None)))
        <= 1
    )


def _non_identity_eigen(operators):
    other = next((a for a in operators if factored_forms.identity_weight(a) is None), None)
    if other is None:
        other = identity(operators[0].shape[0], dtype=operators[0].dtype)
    return ((factored_forms.FormRequest(other, factored_forms.eigen),),)


@factorization(
    factored_forms.separated,
    where=_identity_family,
    forms=_non_identity_eigen,
    proof="Structax.Separable.separate_with_identity",
)
def separate_with_identity(operators: tuple[Operator, ...], forms: Any) -> tuple[Operator, ...]:
    """A unitary eigenbasis also diagonalizes scalar identities and repeats of its operator."""
    basis, middle = factored_forms.eigen.parts(forms[0])
    if unitary not in core.properties_of(basis):
        raise Unsupported("separating with the identity needs a unitary eigenbasis")
    unit = kernels.ones((operators[0].shape[0],), dtype=middle.dtype)
    return tuple(
        basis
        @ (middle if (weight := factored_forms.identity_weight(a)) is None else diag(weight * unit))
        @ basis.H
        for a in operators
    )


def _distinct_family(operators):
    parts = _distinct(operators)
    return (
        factored_forms.FormRequest(
            tuple(parts[i] for i in _axis_order(parts)), factored_forms.separated
        ),
    )


@factorization(
    factored_forms.separated,
    where=lambda operators: (
        not _identity_family(operators) and 2 <= len(_distinct(operators)) < len(operators)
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


@factorization(
    factored_forms.separated,
    where=_pencil,
    when=((hermitian, positive_definite), (hermitian,)),
    forms=lambda pair: (tuple(_stored(a)[0] for a in pair),),
    verifies=(positive_definite,),
    proof="Structax.Dense.pencil",
    reference="Golub & Van Loan, §8.7",
)
def pencil(pair: tuple[Operator, Operator], stored: Any) -> tuple[Operator, Operator]:
    """A = X Xᴴ and B = X Λ Xᴴ with one invertible X and Λ real.

    With A = L Lᴴ and L⁻¹ B L⁻ᴴ = Q Λ Qᴴ, take X = L Q. This is the simultaneous
    diagonalization of a positive definite and a Hermitian matrix by congruence.
    """
    first, second = (factored_forms.dense.parts(form)[0] for form in stored)
    lower = kernels.cholesky(first.matrix)
    if first.orientation in ("transpose", "conjugate"):
        lower = kernels.conj(lower)
    lower = guard(
        lower, verify_promise(positive_definite, pair[0], kernels.all(kernels.isfinite(lower)))
    )
    left = kernels.solve_triangular(lower, second.oriented(second.matrix), lower=True)
    reduced = kernels.solve_triangular(lower, kernels.conj(kernels.transpose(left)), lower=True)
    values, vectors = kernels.eigh(reduced)
    valid = require(kernels.all(kernels.isfinite(values)) & kernels.all(kernels.isfinite(vectors)))
    basis = triangular(lower) @ orthonormal(guard(vectors, valid))
    unit = diag(kernels.ones((first.shape[0],), dtype=values.dtype))
    return basis @ unit @ basis.H, basis @ diag(guard(values, valid)) @ basis.H


def _complex_weight(weight):
    return canonical_dtype(weight if hasattr(weight, "dtype") else type(weight)).kind == "c"


def _axes(a):
    template = next((term.factors for term in a.terms if isinstance(term, Kronecker)), None)
    if template is None or any(int(p.shape[0]) != int(p.shape[1]) for p in template):
        return None
    terms = []
    for term in a.terms:
        if isinstance(term, Identity):
            parts = tuple(identity(p.shape[0], dtype=term.dtype) for p in template)
        elif isinstance(term, Kronecker):
            parts = term.factors
        else:
            return None
        if len(parts) != len(template) or any(
            p.shape != ref.shape for p, ref in zip(parts, template)
        ):
            return None
        terms.append(parts)
    return tuple(zip(*terms, strict=True))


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
    return _axes(a) is not None and all(not _complex_weight(w) for w in a.weights)


def _axis_families(a: Sum) -> Any:
    """For each axis, a request to reduce that axis's factors jointly."""
    return tuple(
        factored_forms.FormRequest(
            tuple(parts[i] for i in _axis_order(parts)), factored_forms.separated
        )
        for parts in _axes(a)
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
    jointly, Mₜₐ = Xₐ Dₜₐ Xₐᴴ. The middle is a diagonal matrix."""
    separated = factored_forms.separated
    bases = []
    diagonals = [[] for _ in a.terms]
    for parts, forms in zip(_axes(a), axes, strict=True):
        basis, *middles = separated.parts(forms)
        bases.append(basis)
        for i, middle in zip(_axis_order(parts), middles, strict=True):
            diagonals[i].append(_diagonal_values(middle))
    values = reduce(
        add,
        (
            weight * reduce(kernels.kron, entries)
            for weight, entries in zip(a.weights, diagonals, strict=True)
        ),
    )
    basis = kron(*bases)
    return basis @ diag(values) @ basis.H


@factorization(
    factored_forms.blockwise,
    where=lambda a: _axes(a) is not None,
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
    rule cannot reduce every axis."""
    axes = _axes(a)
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
    weights = [None] * len(a.terms)
    for index, middle in zip(order, middles, strict=True):
        weights[index] = a.weights[index] * _diagonal_values(middle)

    remaining = axes[:axis] + axes[axis + 1 :]
    terms = tuple(kron(*parts) for parts in zip(*remaining, strict=True))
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


def _diagonal_values(part):
    if isinstance(part, Identity):
        return kernels.ones((part.n,), dtype=part.dtype)
    return (
        kernels.conj(part.values) if part.orientation in ("adjoint", "conjugate") else part.values
    )


def _diagonal_forms(a):
    parts = a.terms if isinstance(a, Sum) else a.factors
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
    Identities count as diagonal."""
    values = map(_diagonal_values, forms)
    if isinstance(a, Sum):
        return diag(reduce(add, (w * d for w, d in zip(a.weights, values, strict=True))))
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
    return dense(left.oriented(left.matrix) * right.oriented(right.matrix))


@factorization(factored_forms.dense, proof="Structax.Dense.form")
def materialize_dense(a: Operator) -> Operator:
    """Any operator with an action equals the stored matrix of that action.

    This is the only rule that forms a matrix. It applies within `Limits.max_dense_entries`, so by
    default only to operators no larger than an array you already supplied: the small
    matrix of a low-rank update, or one factor of a Kronecker product. It is formed through
    its shorter side, so nothing larger than the matrix itself is allocated.
    """
    if isinstance(a, Dense):
        return a
    return _form_matrix(a, entry_dtype(a))


@factorization(working_dense, proof="Structax.Dense.form")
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


def matrix_orientation(a, part):
    """Express entries in the orientation with the shorter domain, or undo that change."""
    if int(a.shape[0]) >= int(a.shape[1]):
        return part
    return part.H if isinstance(part, Operator) else part.conj().T


def matrix_action(a, dtype):
    """The single action on basis columns giving the entries of this operator."""
    operator = matrix_orientation(a, a)
    return apply(operator, kernels.eye(n=operator.shape[1], dtype=dtype))


rules = (
    sqrt_factor_stored_gram,
    sqrt_factor_diagonal,
    sqrt_factor_kron,
    sqrt_factor_block_diagonal,
    sqrt_factor_inverse,
    qr,
    lq,
    svd,
    cholesky,
    lu,
    materialize_dense,
    materialize_working_dense,
    eigh,
    separate_with_identity,
    separate_repeated,
    pencil,
    separate_axes,
    separate_eigen_axes,
    separate_one_axis,
    merge_diagonals,
    multiply_entrywise,
)

pending = ()
