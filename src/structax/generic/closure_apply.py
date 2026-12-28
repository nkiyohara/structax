"""Applications, inverse actions and quadratic forms through operator structure."""

from functools import reduce
from operator import add, matmul
from typing import Any

from .. import kernels
from ..algebra import TensorNetwork
from ..calculus.closure_parts import Array, weighted_dense_parts
from ..calculus.lowrank import push_through_choices, thin_parts
from ..checks import resolved
from ..fields import literal_one
from ..ir import ask, guard, hold, require, verify_promise
from ..ir.trace import checked_input
from ..methods import Method
from ..operators import (
    Block,
    BlockDiagonal,
    Diagonal,
    Inverse,
    Kronecker,
    Leaf,
    Operator,
    Permutation,
    Product,
    Sum,
    Triangular,
    same,
    selected_kronecker_positions,
)
from ..operators.capabilities import has_specialized_apply
from ..operators.helpers import weight_value
from ..properties import positive_definite
from ..queries import Apply, QuadraticForm, apply, diagonal, solve, working_precision
from ..rules import core
from ..rules import forms as factored_forms
from ..rules.core import reduction
from ..rules.forwarding import as_original


@reduction(
    Apply,
    batchable=True,
    where=lambda a: (
        not has_specialized_apply(a)
        and (
            isinstance(a, Leaf)
            or type(a).action is not Operator.action
            or type(a).matvec is not Operator.matvec
            and not a.operands()
        )
    ),
    proof="Structax.Closure.apply_leaf",
)
def apply_leaf(a: Operator, vector: Array) -> Array:
    """A x by the definition of the leaf, in its orientation."""
    if type(a).action is not Operator.action:
        return a.action(vector, lambda part, x: ask(apply(part, x), per_column=True))
    return a.matvec(vector)


@reduction(Apply, batchable=True, proof="Structax.Closure.add_mulVec")
def apply_sum(a: Sum, vector: Array) -> Array:
    """(Σ wₜ Aₜ) x = Σ wₜ (Aₜ x)."""
    dtype = apply(a, vector).output_spec(frozenset())[1]
    images = []
    for weight, term in zip(a.weights, a.terms, strict=True):
        image = as_original(ask(apply(term, vector), per_column=True), dtype)
        images.append(image if literal_one(weight) else weight_value(weight, dtype) * image)
    return reduce(add, images)


@reduction(
    Apply,
    batchable=True,
    where=lambda a: (
        not any(push_through_choices(a)) and (len(a.factors) <= 2 or not any(_column_choices(a)))
    ),
    proof="Structax.Closure.mul_mulVec",
)
def apply_product(a: Product, vector: Array) -> Array:
    """(A B) x = A (B x)."""
    result = vector
    for part in reversed(a.factors):
        result = ask(apply(part, result), per_column=True)
    return result


def _shared_basis(a: Product, i: int, rank: int) -> bool:
    """A⁻¹ U C⁻¹ V A⁻¹ uses the same base on both sides of the correction."""
    if i != 0 or len(a.factors) < 5 or not isinstance(a.factors[2], Inverse):
        return False
    left = a.factors[0]
    if not same(left, a.factors[-1]):
        return False
    # Only two-axis contractions pack a single column with the core's basis.
    # Other rank-one actions keep their vector solve and its factor choices.
    return rank > 1 or (
        isinstance(left, Inverse)
        and isinstance(left.operand, Sum)
        and any(isinstance(t, Kronecker) and len(t.factors) == 2 for t in left.operand.terms)
    )


def _column_choices(a):
    if any(push_through_choices(a)):
        return
    for i, (left, right) in enumerate(zip(a.factors, a.factors[1:])):
        if not isinstance(left, Inverse) or not isinstance(left.operand, Sum):
            continue
        stored = weighted_dense_parts(right)
        if stored is None:
            continue
        rows, rank = stored[0].shape
        if int(rank) == 1 or (0 < int(rank) < int(rows) and _shared_basis(a, i, int(rank))):
            yield ("column", right), i


@reduction(
    Apply,
    batchable=True,
    choices=_column_choices,
    proof="Structax.Closure.mul_mulVec",
)
def apply_product_column(a: Product, vector: Array, *, choice: int) -> Array:
    """(A u) x = (A u) · x for a stored column u: compute its image once for all RHS."""
    left, right = a.factors[choice : choice + 2]
    before, after = a.factors[:choice], a.factors[choice + 2 :]
    if after:
        vector = ask(apply(reduce(matmul, after), vector), per_column=True)
    stored, weight = weighted_dense_parts(right)
    column = stored.in_orientation(stored.matrix)
    if not _shared_basis(a, choice, int(column.shape[1])):
        column = kernels.reshape(column, shape=(stored.shape[0],))
        column = weight * column
    elif not literal_one(weight):
        column = weight * column
    dtype = working_precision(left, column, vector)
    if column.dtype != dtype:
        column = kernels.astype(column, dtype=dtype)
    # This solve is shared by all RHS, so its status is shared, not column-aligned.
    projected = ask(apply(left, column), per_column=False)
    if column.ndim == 2:
        result = kernels.matmul(projected, vector)
    else:
        if vector.ndim == 2:
            projected = kernels.reshape(projected, shape=(left.shape[0], 1))
        result = projected * vector
    return ask(apply(reduce(matmul, before), result), per_column=True) if before else result


def _selected_kron_choices(a):
    for i in selected_kronecker_positions(a.factors):
        yield ("grid", a.factors[i + 1]), i


@reduction(
    Apply,
    batchable=True,
    choices=_selected_kron_choices,
    proof="Structax.Closure.selected_kron_mulVec",
    reference="A. Airola and T. Pahikkala, Fast Kronecker product kernel methods via "
    "generalized vec trick, 2018. J. A. Lin et al., Scalable Gaussian Processes with "
    "Latent Kronecker Structure, 2025",
)
def apply_selected_kronecker(a: Product, vector: Array, *, choice: int) -> Array:
    """Gather one row of R (⊗ Aᵢ) Sᴴ at a time using (⊗ Aᵢ)[r, s] = Πᵢ Aᵢ[rᵢ, sᵢ].
    Contract that row with the right-hand side in selection space."""
    left, grid, right = a.factors[choice : choice + 3]
    before, after = a.factors[:choice], a.factors[choice + 3 :]
    if after:
        vector = ask(apply(reduce(matmul, after), vector), per_column=True)
    result = grid.apply_selected(left, right, vector, lambda part, x: ask(apply(part, x)))
    return ask(apply(reduce(matmul, before), result), per_column=True) if before else result


# Factor callbacks flatten structural axes with RHS columns, collapsing their status.
# After assembly the IR can lower private dense contractions and pack siblings
# without changing the callbacks, their ordering or their status boundaries.
@reduction(Apply, batchable=False, proof="Structax.Closure.kron_mulVec")
def apply_kron(a: Kronecker, vector: Array) -> Array:
    """(A₁ ⊗ … ⊗ Aₖ) x: apply each factor along its own axis of x reshaped to a grid."""
    return a.action(vector, lambda part, x: ask(apply(part, x)))


@reduction(Apply, batchable=True, proof="Structax.Closure.blockDiag_mulVec")
def apply_block_diagonal(a: BlockDiagonal | Block, vector: Array) -> Array:
    """(A ⊕ B) [x; y] = [A x; B y]. A block matrix applies its rows of blocks likewise."""
    return a.action(vector, lambda part, x: ask(apply(part, x), per_column=True))


@reduction(
    Apply,
    where=lambda a: bool(a._entrywise_operands),
    batchable=True,
    forms=lambda a: (factored_forms.FormRequest(a, factored_forms.dense),),
    proof="Structax.Closure.hadamard_mulVec",
)
def apply_hadamard(a: TensorNetwork, forms: Any, vector: Array) -> Array:
    """(A ∘ B) x through the stored matrix of the entrywise product, which is formed from
    stored A and B."""
    (matrix,) = factored_forms.dense.parts(forms[0])
    return matrix.matvec(vector)


@reduction(
    Apply,
    batchable=True,
    where=lambda a: (
        bool(a._entrywise_operands)
        and (
            factored_forms.diagonal_expression(a._entrywise_operands[0])
            or factored_forms.diagonal_expression(a._entrywise_operands[1])
        )
    ),
    proof="Structax.Closure.apply_hadamard_diagonal",
)
def apply_hadamard_diagonal(a: TensorNetwork, vector: Array) -> Array:
    """A diagonal Hadamard operand annihilates all off-diagonal entries."""
    entries = ask(diagonal(a._entrywise_operands[0])) * ask(diagonal(a._entrywise_operands[1]))
    return entries * vector if vector.ndim == 1 else entries[:, None] * vector


def _hadamard_lowrank_parts(a: TensorNetwork) -> tuple[Operator, Operator, Operator]:
    parts = thin_parts(a._entrywise_operands[1])
    base = a._entrywise_operands[0]
    if parts is None:
        parts, base = thin_parts(a._entrywise_operands[0]), a._entrywise_operands[1]
    left, right = parts
    return base, left, right


@reduction(
    Apply,
    # The rank axis is flattened with RHS columns; child statuses are not aligned.
    batchable=False,
    where=lambda a: (
        bool(a._entrywise_operands)
        and (
            thin_parts(a._entrywise_operands[0]) is not None
            or thin_parts(a._entrywise_operands[1]) is not None
        )
    ),
    forms=lambda a: (
        factored_forms.FormRequest(_hadamard_lowrank_parts(a)[1], factored_forms.dense),
        factored_forms.FormRequest(_hadamard_lowrank_parts(a)[2].T, factored_forms.dense),
    ),
    proof="Structax.Closure.apply_hadamard_lowrank",
)
def apply_hadamard_lowrank(a: TensorNetwork, forms: Any, vector: Array) -> Array:
    """A Hadamard low-rank product is a sum of diagonally scaled actions of A."""
    base, _, _ = _hadamard_lowrank_parts(a)
    left_form, right_form = (factored_forms.dense.parts(form)[0] for form in forms)
    u = left_form.in_orientation(left_form.matrix)
    v = right_form.in_orientation(right_form.matrix)
    dtype = working_precision(a, vector)
    rank = int(u.shape[1])
    if rank == 0:
        return kernels.zeros((a.shape[0], *vector.shape[1:]), dtype=dtype)
    if vector.ndim == 1:
        acted = ask(apply(base, v * vector[:, None]), per_column=True)
        return kernels.sum(u * acted, axis=1)
    cols = int(vector.shape[1])
    scaled = kernels.reshape(v[:, :, None] * vector[:, None, :], shape=(v.shape[0], rank * cols))
    acted = kernels.reshape(
        ask(apply(base, scaled), per_column=True),
        shape=(a.shape[0], rank, cols),
    )
    return kernels.sum(u[:, :, None] * acted, axis=1)


def _inverse_of(kind: type) -> Any:
    return lambda a: isinstance(a.operand, kind)


@reduction(
    Apply, batchable=True, where=_inverse_of(Diagonal), proof="Structax.Closure.inv_diagonal"
)
def solve_diagonal(a: Inverse, vector: Array) -> Array:
    """diag(d)⁻¹ x = x / d. A zero entry is reported as `UNRESOLVED`.

    In the opt-in verified path, `Structax.CheckedSolve.bounds_of_solve`
    combines the exact equation for the selected program with the extra
    rational check. `Structax.ErrorBounds.diagonal_bounds` derives the
    perturbation and solution error bounds for the original coefficient.
    `Structax.IR.MBridge.solve_bounds` derives the same statement through a
    program of `Structax.IR`. It uses only the status of the contract
    (`Structax.IR.MBridge.Solve.Accepts.of_solves`) and the reciprocal kernel
    times the right-hand side. `Structax.IR.MBridge.compose` joins exact
    agreement with the check, and `Structax.IR.MBridge.accepted_alone` shows
    that the check alone is not enough.

    `Structax.TightDiagonalBounds.of_solve` adds exact values for each column. The
    error of a row is its residual over its divisor
    (`Structax.TightDiagonalBounds.row_error`), which gives the squared forward error
    (`Structax.TightDiagonalBounds.forward_eq`). The bound above is never smaller
    (`Structax.TightDiagonalBounds.forward_le`) and exceeds it by at most the squared
    condition number (`Structax.TightDiagonalBounds.forward_gap`). The componentwise
    backward error is the smallest relative perturbation of each entry
    (`Structax.TightDiagonalBounds.componentwise_iff`). It perturbs the composed
    coefficient. Perturbed factors imply a larger tolerance for it
    (`Structax.TightDiagonalBounds.composed_of_factorwise`), as
    `Structax.TightDiagonalBounds.factorwise_alone` shows for a repeated factor, and
    `Structax.TightDiagonalBounds.column_alone` shows that two columns need not
    share one perturbation.

    `Structax.ErrorBounds.Dyadic.diagonal_sound` encloses the same error from the stored
    bits in integer arithmetic. It multiplies a proposed row error by its divisor, since a
    rounded reciprocal can give a false bound
    (`Structax.ErrorBounds.Dyadic.truncated_reciprocal_alone`).
    """
    d = a.operand
    values = kernels.conj(d.values) if d.orientation in ("adjoint", "conjugate") else d.values
    usable = kernels.isfinite(values) & kernels.ne(values, 0)
    valid = require(kernels.all(usable))
    if positive_definite in core.properties_of(d):
        positive = kernels.all(
            kernels.isfinite(values)
            & (kernels.real(values) > 0)
            & kernels.eq(kernels.imag(values), 0)
        )
        valid = kernels.maximum(valid, verify_promise(positive_definite, d, positive))
    divisor = checked_input(values, usable)
    if len(vector.shape) != 1:
        divisor = divisor[:, None]
    return guard(vector / divisor, valid)


@reduction(
    Apply,
    batchable=True,
    where=_inverse_of(Triangular),
    reference="Golub & Van Loan, §3.1",
    proof="Structax.Closure.solve_triangular",
)
def solve_triangular(a: Inverse, vector: Array) -> Array:
    """T⁻¹ x by substitution, in the orientation of T. A diagonal entry that is zero
    relative to its row is reported as `UNRESOLVED`."""
    t = a.operand
    value = kernels.solve_triangular(
        t.matrix, vector, lower=t.lower, unit=t.unit, orientation=t.orientation
    )
    if t.unit or not int(t.shape[0]):
        return value
    diagonal = kernels.abs(kernels.diagonal(t.matrix))
    stored = kernels.tril(t.matrix) if t.lower else kernels.triu(t.matrix)
    row_axis = 0 if t.orientation in ("adjoint", "transpose") else 1
    scale = kernels.max(kernels.abs(stored), axis=row_axis)
    return guard(value, require(resolved(diagonal, scale)))


@reduction(
    Apply,
    batchable=True,
    where=_inverse_of(Permutation),
    proof="Structax.Closure.solve_permutation",
)
def solve_permutation(a: Inverse, vector: Array) -> Array:
    """P⁻¹ x scatters x back: the inverse permutation."""
    return a.operand.H.matvec(vector)


@reduction(
    QuadraticForm,
    batchable=True,
    method=Method,
    # The reduction is an identity. A delegated iteration carries its own guarantee.
    guarantee="exact",
    offer=lambda q: Apply(operator=q.operator, vector=q.vector, method=q.method, key=q.key),
    proof="Structax.Closure.quad_from_apply",
)
def quadratic_form_from_apply(
    a: Operator, vector: Array, method: Method | None, key: Array | None
) -> Array:
    """bᴴ A b = bᴴ (A b)."""
    product = ask(apply(a, vector, method=method, key=key), per_column=True)
    # Named iterations must keep their delegated action available to joint fusion.
    if method is None:
        hold("product", product)
    return kernels.sum(kernels.conj(vector) * product, axis=0)


@reduction(
    Apply,
    batchable=True,
    where=lambda a: isinstance(a.operand, Sum) and len(a.operand.terms) == 1,
    proof="Structax.Closure.solve_weighted",
)
def solve_weighted(a: Inverse, vector: Array) -> Array:
    """A scalar multiple shares its operand's solve and factorization."""
    (weight,), (part,) = a.operand.weights, a.operand.terms
    weight = weight_value(weight, working_precision(a, vector))
    return guard(
        ask(solve(part, vector), per_column=True) / weight,
        require(kernels.isfinite(weight) & kernels.ne(weight, 0)),
    )


rules = (
    apply_hadamard_diagonal,
    solve_weighted,
    apply_hadamard_lowrank,
    apply_hadamard,
    apply_leaf,
    apply_sum,
    apply_product,
    apply_product_column,
    apply_selected_kronecker,
    solve_diagonal,
    solve_triangular,
    solve_permutation,
    quadratic_form_from_apply,
    apply_kron,
    apply_block_diagonal,
)
