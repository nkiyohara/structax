"""How each query passes through each way of building an operator.

These reductions are the structural recursion that makes factored forms useful: once
an operator is a product, a Kronecker product or a direct sum of easy parts, every
query on it follows from queries on the parts. They are stated once, here, for all
factorizations.

The leaves end the recursion. A leaf answers a product by its definition, in any
orientation, and the solvable leaves answer the product with their inverse.

When no reduction applies to an operator as written, `through_a_form` asks for an
equal operator in the form the query needs and answers on that.
"""

from dataclasses import replace
from functools import reduce
from math import prod, sqrt
from operator import add, matmul, mul
from typing import Any

import numpy as np

from .. import kernels
from ..answers import Status
from ..backends import canonical_dtype
from ..checks import backward_error, resolved, tolerance
from ..errors import Unsupported
from ..fields import literal_one
from ..ir import ask, check, guard, verify
from ..methods import Method
from ..operators import (
    Applied,
    Block,
    BlockDiagonal,
    Dense,
    Diagonal,
    Hadamard,
    Identity,
    Inverse,
    Kronecker,
    Leaf,
    Operator,
    Orthonormal,
    Permutation,
    Product,
    Selection,
    Sparse,
    Stack,
    Sum,
    Triangular,
    Zero,
    diag,
    hadamard,
    identity,
    inv,
    inverse_operand,
    selected_kronecker_positions,
)
from ..operators import (
    sqrt as operator_sqrt,
)
from ..properties import assume, hermitian, positive_definite, positive_semidefinite, unitary
from ..queries import (
    Apply,
    Diag,
    Eigvals,
    LogAbsDet,
    LogDet,
    Matrix,
    Quad,
    Query,
    Sample,
    SLogDet,
    Trace,
    apply,
    diagonal,
    logabsdet,
    logdet,
    sample,
    slogdet,
    solve,
    trace,
    working_precision,
)
from . import core, shapes
from .core import factorization, reduction
from .factorizations import _diagonal_root, _diagonal_values
from .schur_values import magnitude_order
from .shapes import (
    LowRankChoice,
    adjoint_update_bases,
    lowrank_base_inverse,
    lowrank_choices,
    lowrank_core,
    lowrank_factors,
    unit_block,
    weighted_lowrank_parts,
)

Array = Any

# Products with a vector.


class ResidualAction(Apply):
    """The original coefficient action used to check a solve."""


@reduction(ResidualAction, proof="Matrix.mulVec")
def original_action(a: Operator, vector: Array) -> Array:
    """Apply the original expression by definition, solving its inverse parts separately."""

    def image(part, x):
        if type(part).apply_parts is not Operator.apply_parts:
            return part.apply_parts(x, image)
        try:
            return part.matvec(x)
        except Unsupported:
            pass

        aligned = x.shape[1:] == vector.shape[1:]
        value = ask(apply(part, x), columns=aligned)
        if isinstance(part, Inverse):
            inner = part.operand
            restored = image(inner, value)
            error = backward_error(restored, value, x, inner.norm_bound())
            holds = error <= tolerance(max(inner.shape, key=int), value.dtype)
            status = check(holds if aligned else kernels.all(holds), per_column=aligned)
            value = guard(value, status)
        return value

    # The complete coefficient must be evaluated independently of its factorization.
    if isinstance(a, Inverse) or type(a).apply_parts is not Operator.apply_parts:
        return image(a, vector)
    return a.matvec(vector)


@reduction(
    Apply,
    batchable=True,
    where=lambda a: not shapes.structured_block_bidiagonal(a),
    proof="Structax.Closure.apply_leaf",
)
def apply_leaf(a: Leaf, vector: Array) -> Array:
    """A x by the definition of the leaf, in its orientation."""
    return a.matvec(vector)


@reduction(Apply, batchable=True, proof="Structax.Closure.add_mulVec")
def apply_sum(a: Sum, vector: Array) -> Array:
    """(Σ wₜ Aₜ) x = Σ wₜ (Aₜ x)."""
    return reduce(
        add,
        (
            w * ask(apply(term, vector), columns=True)
            for w, term in zip(a.weights, a.terms, strict=True)
        ),
    )


@reduction(Apply, batchable=True, proof="Structax.Closure.mul_mulVec")
def apply_product(a: Product, vector: Array) -> Array:
    """(A B) x = A (B x)."""
    result = vector
    factors = iter(reversed(a.factors))
    part = next(factors, None)
    while part is not None:
        inner, part = part, next(factors, None)
        if (
            isinstance(inner, Dense)
            and int(inner.shape[1]) == 1
            and isinstance(part, Inverse)
            and isinstance(part.operand, Sum)
        ):
            # Solve once on the stored column, independent of the incoming scalar.
            column = kernels.reshape(inner.oriented(inner.matrix), shape=(inner.shape[0],))
            dtype = working_precision(part, column, result)
            if column.dtype != dtype:
                column = kernels.astype(column, dtype=dtype)
            projected = ask(apply(part, column))
            if result.ndim == 2:
                projected = kernels.reshape(projected, shape=(inner.shape[0], 1))
            result = projected * result
            part = next(factors, None)
        else:
            result = ask(apply(inner, result), columns=True)
    return result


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
        vector = ask(apply(reduce(matmul, after), vector), columns=True)
    result = grid.apply_selected(left, right, vector, lambda part, x: ask(apply(part, x)))
    return ask(apply(reduce(matmul, before), result), columns=True) if before else result


@reduction(Apply, batchable=True, proof="Structax.Closure.kron_mulVec")
def apply_kron(a: Kronecker, vector: Array) -> Array:
    """(A₁ ⊗ … ⊗ Aₖ) x: apply each factor along its own axis of x reshaped to a grid."""
    return a.apply_parts(vector, lambda part, x: ask(apply(part, x)))


@reduction(Apply, batchable=True, proof="Structax.Closure.blockDiag_mulVec")
def apply_block_diagonal(a: BlockDiagonal | Block, vector: Array) -> Array:
    """(A ⊕ B) [x; y] = [A x; B y]. A block matrix applies its rows of blocks likewise."""
    return a.apply_parts(vector, lambda part, x: ask(apply(part, x), columns=True))


@reduction(
    Apply,
    batchable=True,
    forms=lambda a: (shapes.Request(a, shapes.dense),),
    proof="Structax.Closure.hadamard_mulVec",
)
def apply_hadamard(a: Hadamard, forms: Any, vector: Array) -> Array:
    """(A ∘ B) x through the stored matrix of the entrywise product, which is formed from
    stored A and B."""
    (matrix,) = shapes.dense.parts(forms[0])
    return matrix.matvec(vector)


@reduction(
    Apply,
    batchable=True,
    where=lambda a: shapes.diagonal_expression(a.left) or shapes.diagonal_expression(a.right),
    proof="Structax.Closure.apply_hadamard_diagonal",
)
def apply_hadamard_diagonal(a: Hadamard, vector: Array) -> Array:
    """A diagonal Hadamard operand annihilates all off-diagonal entries."""
    entries = ask(diagonal(a.left)) * ask(diagonal(a.right))
    return entries * vector if vector.ndim == 1 else entries[:, None] * vector


def _thin_parts(a):
    if not isinstance(a, Product):
        return None
    cuts = [
        i for i in range(1, len(a.factors)) if int(a.factors[i].shape[0]) < min(map(int, a.shape))
    ]
    if not cuts:
        return None
    cut = min(cuts, key=lambda i: int(a.factors[i].shape[0]))
    return reduce(matmul, a.factors[:cut]), reduce(matmul, a.factors[cut:])


def _hadamard_lowrank_parts(a: Hadamard) -> tuple[Operator, Operator, Operator]:
    parts = _thin_parts(a.right)
    base = a.left
    if parts is None:
        parts, base = _thin_parts(a.left), a.right
    left, right = parts
    return base, left, right


@reduction(
    Apply,
    batchable=True,
    where=lambda a: _thin_parts(a.left) is not None or _thin_parts(a.right) is not None,
    forms=lambda a: (
        shapes.Request(_hadamard_lowrank_parts(a)[1], shapes.dense),
        shapes.Request(_hadamard_lowrank_parts(a)[2].T, shapes.dense),
    ),
    proof="Structax.Closure.apply_hadamard_lowrank",
)
def apply_hadamard_lowrank(a: Hadamard, forms: Any, vector: Array) -> Array:
    """A Hadamard low-rank product is a sum of diagonally scaled actions of A."""
    base, _, _ = _hadamard_lowrank_parts(a)
    left_form, right_form = (shapes.dense.parts(form)[0] for form in forms)
    u = left_form.oriented(left_form.matrix)
    v = right_form.oriented(right_form.matrix)
    dtype = working_precision(a, vector)
    rank = int(u.shape[1])
    if rank == 0:
        return kernels.zeros((a.shape[0], *vector.shape[1:]), dtype=dtype)
    if vector.ndim == 1:
        acted = ask(apply(base, v * vector[:, None]), columns=True)
        return kernels.sum(u * acted, axis=1)
    cols = int(vector.shape[1])
    scaled = kernels.reshape(v[:, :, None] * vector[:, None, :], shape=(v.shape[0], rank * cols))
    acted = kernels.reshape(
        ask(apply(base, scaled), columns=True),
        shape=(a.shape[0], rank, cols),
    )
    return kernels.sum(u[:, :, None] * acted, axis=1)


def _inverse_of(kind: type) -> Any:
    return lambda a: isinstance(a.operand, kind)


@reduction(
    Apply, batchable=True, where=_inverse_of(Diagonal), proof="Structax.Closure.inv_diagonal"
)
def solve_diagonal(a: Inverse, vector: Array) -> Array:
    """diag(d)⁻¹ x = x / d. A zero entry is reported as `UNRESOLVED`."""
    d = a.operand
    values = kernels.conj(d.values) if d.orientation in ("adjoint", "conjugate") else d.values
    valid = check(kernels.all(kernels.isfinite(values) & kernels.ne(values, 0)))
    if positive_definite in core.properties_of(d):
        positive = kernels.all(
            kernels.isfinite(values)
            & (kernels.real(values) > 0)
            & kernels.eq(kernels.imag(values), 0)
        )
        valid = kernels.maximum(valid, verify(positive_definite, d, positive))
    divisor = values if len(vector.shape) == 1 else values[:, None]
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
    if t.unit:
        return value
    diagonal = kernels.abs(kernels.diagonal(t.matrix))
    stored = kernels.tril(t.matrix) if t.lower else kernels.triu(t.matrix)
    row_axis = 0 if t.orientation in ("adjoint", "transpose") else 1
    scale = kernels.max(kernels.abs(stored), axis=row_axis)
    return guard(value, check(resolved(diagonal, scale)))


@reduction(
    Apply,
    batchable=True,
    where=_inverse_of(Permutation),
    proof="Structax.Closure.solve_permutation",
)
def solve_permutation(a: Inverse, vector: Array) -> Array:
    """P⁻¹ x scatters x back: the inverse permutation."""
    return a.operand.H.matvec(vector)


# Determinants.


def _determinant_of_part(part, operator):
    phase, magnitude = ask(slogdet(part))
    (_, phase_type), (_, real_type) = slogdet(operator).result(frozenset())
    return kernels.astype(phase, dtype=phase_type), kernels.astype(magnitude, dtype=real_type)


def _magnitude_of_part(part, operator):
    value = ask(logabsdet(part))
    return kernels.astype(value, dtype=logabsdet(operator).result(frozenset())[1])


def _square_congruence(a):
    parts = shapes.congruent_product(a)
    return parts is not None and parts[0].shape[0] == parts[0].shape[1]


@reduction(SLogDet, where=_square_congruence, proof="Structax.Closure.det_congr")
def slogdet_congruent(a: Product) -> tuple[Array, Array]:
    """det(X M Xᴴ) = |det X|² det M: the phase is that of det M, and the log magnitude
    is that of M plus twice that of X."""
    basis, middle = shapes.congruent_product(a)
    phase, magnitude = _determinant_of_part(middle, a)
    basis_magnitude = _magnitude_of_part(basis, a)
    return kernels.where(
        kernels.eq(basis_magnitude, -np.inf), 0, phase
    ), magnitude + 2 * basis_magnitude


@reduction(
    SLogDet, where=lambda a: a.shape[0] == a.shape[1], proof="Structax.Closure.logabsdet_unitary"
)
def slogdet_orthonormal(a: Orthonormal) -> tuple[Array, Array]:
    """A square matrix with orthonormal columns has |det| = 1 exactly; its phase is that
    of the determinant of the stored matrix."""
    matrix = Dense(a.matrix, orientation=a.orientation)
    phase, _ = ask(slogdet(matrix))
    return phase, kernels.constant(value=0, dtype=logdet(a).result(frozenset())[1])


@reduction(SLogDet, proof="Structax.Closure.det_mul")
def slogdet_product(a: Product) -> tuple[Array, Array]:
    """det(A B) = det A · det B for square factors."""
    if not all(int(part.shape[0]) == int(part.shape[1]) for part in a.factors):
        raise Unsupported("the determinant product needs square factors")
    determinants = tuple(_determinant_of_part(part, a) for part in a.factors)
    return reduce(mul, (phase for phase, _ in determinants)), reduce(
        add, (magnitude for _, magnitude in determinants)
    )


def _integer_power(base, exponent):
    if exponent == 0:
        return kernels.constant(value=1, dtype=base.dtype)
    if exponent == 1:
        return base
    half = _integer_power(base, exponent // 2)
    square = half * half
    return square * base if exponent % 2 else square


def _determinant_factors(a):
    parts = a.factors if isinstance(a, Kronecker) else a.blocks
    if not all(int(p.shape[0]) == int(p.shape[1]) for p in parts):
        raise Unsupported("determinants of individual factors require square factors")
    for axis, part in enumerate(parts):
        repeat = (
            prod(int(p.shape[0]) for i, p in enumerate(parts) if i != axis)
            if isinstance(a, Kronecker)
            else 1
        )
        yield part, repeat


@reduction(SLogDet, proof="Structax.Closure.det_kron")
def slogdet_kron(a: Kronecker | BlockDiagonal) -> tuple[Array, Array]:
    """det(A ⊗ B) = (det A)ⁿ (det B)ᵐ for A of order m and B of order n, and
    det(A ⊕ B) = det A · det B."""
    phases, magnitudes = [], []
    for part, repeat in _determinant_factors(a):
        phase, magnitude = _determinant_of_part(part, a)
        phases.append(_integer_power(phase, repeat))
        magnitudes.append(
            repeat * magnitude if repeat else kernels.constant(value=0, dtype=magnitude.dtype)
        )
    return reduce(mul, phases), reduce(add, magnitudes)


@reduction(SLogDet, proof="Structax.Closure.det_inv")
def slogdet_inverse(a: Inverse) -> tuple[Array, Array]:
    """det(A⁻¹) = (det A)⁻¹."""
    phase, magnitude = ask(slogdet(a.operand))
    valid = check(kernels.abs(phase) > 0)
    return guard(kernels.conj(phase), valid), guard(-magnitude, valid)


def _checked_pivots(a):
    if isinstance(a, (Identity, Permutation)) or isinstance(a, Triangular) and a.unit:
        return None
    values = a.values if isinstance(a, Diagonal) else kernels.diagonal(a.matrix)
    if a.orientation in ("adjoint", "conjugate"):
        values = kernels.conj(values)
    return guard(values, check(kernels.all(kernels.isfinite(values))))


def _pivot_magnitude(a, values):
    if values is None:
        return kernels.constant(value=0, dtype=logabsdet(a).result(frozenset())[1])
    return kernels.sum(kernels.log(kernels.abs(values)))


@reduction(SLogDet, proof="Structax.Closure.slogdet_leaf")
def slogdet_leaf(a: Diagonal | Triangular | Permutation | Identity) -> tuple[Array, Array]:
    """The determinant of a diagonal or triangular matrix is the product of its
    diagonal, and that of a permutation is its sign."""
    values = _checked_pivots(a)
    magnitude = _pivot_magnitude(a, values)
    if values is None:
        if isinstance(a, Permutation):
            indices = a.checked_indices()
            guards = tuple(g for g in indices.guards if g not in a.indices.guards)
            phase = kernels.astype(kernels.permutation_sign(indices), dtype=working_precision(a))
            return phase, guard(magnitude, *guards) if guards else magnitude
        return kernels.constant(value=1, dtype=working_precision(a)), magnitude
    absolute = kernels.abs(values)
    phase = kernels.prod(
        values
        / kernels.where(absolute > 0, absolute, kernels.constant(value=1, dtype=absolute.dtype))
    )
    return phase, magnitude


@reduction(LogAbsDet, proof="Structax.Closure.logabsdet_slogdet")
def logabsdet_from_slogdet(a: Operator) -> Array:
    """log |det A| is the magnitude part of slogdet A."""
    return ask(slogdet(a))[1]


@reduction(
    LogAbsDet,
    when=unitary,
    where=lambda a: not isinstance(a, Permutation),
    proof="Structax.Closure.logabsdet_unitary",
)
def logabsdet_unitary(a: Operator) -> Array:
    """|det Q| = 1 for a unitary Q."""
    return kernels.constant(value=0, dtype=logabsdet(a).result(frozenset())[1])


@reduction(
    LogAbsDet,
    where=lambda a: all(p.shape[0] == p.shape[1] for p in a.factors),
    proof="Structax.Closure.det_mul",
)
def logabsdet_product(a: Product) -> Array:
    """log |det(A B)| = log |det A| + log |det B| for square factors."""
    return reduce(add, (_magnitude_of_part(part, a) for part in a.factors))


@reduction(LogAbsDet, proof="Structax.Closure.det_kron")
def logabsdet_kron(a: Kronecker | BlockDiagonal) -> Array:
    """log |det(A ⊗ B)| = n log |det A| + m log |det B| for A of order m and B of order n,
    and log |det(A ⊕ B)| = log |det A| + log |det B|."""
    return _sum_log_magnitudes(a)


def _sum_log_magnitudes(a):
    zero = kernels.constant(value=0, dtype=logabsdet(a).result(frozenset())[1])
    return sum(
        (
            repeat * _magnitude_of_part(part, a)
            for part, repeat in _determinant_factors(a)
            if repeat
        ),
        zero,
    )


@reduction(LogAbsDet, proof="Structax.Closure.det_inv")
def logabsdet_inverse(a: Inverse) -> Array:
    """log |det A⁻¹| = −log |det A|."""
    value = ask(logabsdet(a.operand))
    return guard(-value, check(kernels.isfinite(value)))


@reduction(LogDet, when=positive_definite, proof="Structax.Closure.logdet_inverse")
def logdet_inverse(a: Inverse) -> Array:
    """log det(A⁻¹) = −log det A, for positive definite A⁻¹ and so A."""
    return -ask(logdet(inv(a)))


@reduction(LogDet, when=positive_definite, proof="Structax.Closure.logdet_kron")
def logdet_kron(a: Kronecker) -> Array:
    """log det(A₁ ⊗ … ⊗ A_k) = Σᵢ (N / nᵢ) log |det Aᵢ| when the product, of side N, is
    positive definite; nᵢ is the side of Aᵢ, and no factor need be positive definite."""
    magnitude = _sum_log_magnitudes(a)
    return guard(
        magnitude,
        check(kernels.ne(magnitude, -np.inf), Status.VIOLATED),
        check(kernels.isfinite(magnitude)),
    )


@reduction(LogAbsDet, proof="Structax.Closure.logabsdet_leaf")
def logabsdet_leaf(a: Diagonal | Triangular | Permutation | Identity) -> Array:
    """The log |det| of a diagonal or triangular matrix is the sum of the logs of the
    magnitudes of its diagonal; that of a permutation is zero."""
    if isinstance(a, Permutation):
        checked = a.checked_indices()
        guards = tuple(g for g in checked.guards if g not in a.indices.guards)
        value = _pivot_magnitude(a, None)
        return guard(value, *guards) if guards else value
    return _pivot_magnitude(a, _checked_pivots(a))


@reduction(LogAbsDet, where=_square_congruence, proof="Structax.Closure.det_congr")
def logabsdet_congruent(a: Product) -> Array:
    """log |det(X M Xᴴ)| = 2 log |det X| + log |det M|."""
    basis, middle = shapes.congruent_product(a)
    return 2 * _magnitude_of_part(basis, a) + _magnitude_of_part(middle, a)


@reduction(
    SLogDet, where=lambda a: unit_block(a) is not None, proof="Structax.Closure.det_unit_block"
)
def slogdet_unit_block(a: Block) -> tuple[Array, Array]:
    """det [[I, 0], [C, I]] = det [[I, B], [0, I]] = 1."""
    return kernels.constant(value=1, dtype=working_precision(a)), kernels.constant(
        value=0, dtype=slogdet(a).result(frozenset())[1][1]
    )


@reduction(SLogDet, where=lambda a: len(a.terms) == 1, proof="Structax.Closure.det_smul")
def slogdet_weighted(a: Sum) -> tuple[Array, Array]:
    """det(c A) = cⁿ det A, for a sum of one term."""
    phase, magnitude = ask(slogdet(a.terms[0]))
    (weight,) = a.weights
    if isinstance(weight, (int, float, complex)):
        weight = kernels.constant(value=weight, dtype=a.dtype)
    absolute = kernels.abs(weight)
    unit = weight / kernels.where(
        absolute > 0, absolute, kernels.constant(value=1, dtype=absolute.dtype)
    )
    order = int(a.shape[0])
    if order == 0:
        return phase, magnitude
    valid = check(kernels.isfinite(weight))
    return guard(_integer_power(unit, order) * phase, valid), guard(
        magnitude + order * kernels.log(absolute), valid
    )


@reduction(
    SLogDet,
    choices=lowrank_choices,
    proof="Structax.Updates.matrix_determinant_lemma",
    reference="D. A. Harville, Matrix Algebra From a Statistician's Perspective, Thm 18.1.1",
)
def determinant_lemma(a: Sum, *, choice: LowRankChoice) -> tuple[Array, Array]:
    """det(A + w X Y) = det(A) · det(I + w Y A⁻¹ X) for a low-rank update."""
    base, left, middle, right, weight = weighted_lowrank_parts(a, choice)
    left, right = lowrank_factors(left, middle, right)
    phase, magnitude = ask(slogdet(base))
    core = lowrank_core(base, left, right, weight, a.dtype)
    small_phase, small_magnitude = ask(slogdet(core))
    valid = check(kernels.abs(phase) > 0)
    return guard(phase * small_phase, valid), guard(magnitude + small_magnitude, valid)


_HAYNSWORTH = (
    "E. V. Haynsworth, Determination of the inertia of a partitioned Hermitian matrix, 1968"
)


@reduction(
    LogDet,
    when=hermitian,
    choices=lowrank_choices,
    proof="Structax.Updates.logdet_update",
    reference=_HAYNSWORTH,
)
def logdet_lowrank_update(a: Sum, *, choice: LowRankChoice) -> Array:
    """For positive definite A, put G = Uᴴ A⁻¹ U. Then A + U C Uᴴ is positive definite
    exactly when I + G¹ᐟ² C G¹ᐟ² is. Their log determinants differ by log det A.
    For C = s I the small matrix simplifies to I + s G."""
    base, basis, middle, right, weight = weighted_lowrank_parts(a, choice)
    _require_positive_base(base, basis, right)
    small = _positive_update_core(base, basis, middle, weight, a.dtype)
    base_magnitude = ask(logdet(base))
    magnitude = ask(logdet(small))
    return guard(
        base_magnitude + magnitude,
        verify(positive_definite, a, kernels.isfinite(magnitude)),
        *_selection_hermitian_status(a, base, basis, middle, weight),
    )


def _require_positive_base(base, basis, right):
    if not adjoint_update_bases(basis, right):
        raise Unsupported("the update needs matching left and right factors")
    if positive_definite not in core.properties_of(base):
        raise Unsupported("the update needs a positive definite base")


def _diagonal_selection_gram(base, basis):
    return (
        isinstance(basis, Selection)
        and basis.orientation in ("plain", "conjugate")
        and shapes.diagonal_expression(base)
    )


def _selection_hermitian_status(a, base, basis, middle, weight):
    """A stored middle matrix lets us check Hermitian symmetry on the picked entries."""
    if not _diagonal_selection_gram(base, basis):
        return ()
    if isinstance(middle, Sum) and len(middle.terms) == 1:
        weight = weight * middle.weights[0]
        middle = middle.terms[0]
    if not isinstance(middle, Dense):
        return ()
    entries = weight * middle.oriented(middle.matrix)
    adjoint = kernels.conj(kernels.transpose(entries))
    scale = kernels.maximum(kernels.abs(entries), kernels.abs(adjoint))
    close = kernels.abs(entries - adjoint) <= tolerance(entries.shape[0], scale.dtype) * scale
    used = ask(diagonal(basis.H @ basis)) > 0
    active = used[:, None] & used[None, :]
    holds = kernels.all(kernels.where(active, close, True))
    return (verify(hermitian, a, holds),)


def _gram_root(base, basis):
    gram = basis.H @ lowrank_base_inverse(base) @ basis
    return operator_sqrt(assume(gram, positive_semidefinite))


def _inverse_diagonal_root(root):
    """Reciprocate the diagonal square root on its active coordinates."""
    scale = kernels.real(ask(diagonal(root)))
    nonzero = scale > 0
    reciprocal = kernels.where(nonzero, 1 / kernels.where(nonzero, scale, 1), 0)
    return diag(reciprocal)


def _positive_update_core(base, basis, middle, weight, dtype):
    if (
        isinstance(middle, Identity)
        and canonical_dtype(weight if hasattr(weight, "dtype") else type(weight)).kind != "c"
    ):
        left, right = lowrank_factors(basis, middle, basis.H)
        small = lowrank_core(base, left, right, weight, dtype)
    else:
        root = _gram_root(base, basis)
        small = identity(root.shape[0], dtype) + (root @ middle @ root) * weight
    return assume(small, positive_definite)


def _selection_update_choices(a):
    if not isinstance(a, Sum):
        return
    updates = [i for i, term in enumerate(a.terms) if not shapes.diagonal_expression(term)]
    if len(updates) != 1:
        return
    (update,) = updates
    term = a.terms[update]
    if not isinstance(term, Product) or not _selected_principal(term):
        return
    for label, i in lowrank_choices(a):
        if i == update:
            yield label, i


def _selection_update(a, choice):
    base, basis, middle, right, weight = weighted_lowrank_parts(a, choice)
    _require_positive_base(base, basis, right)
    return base, basis, middle, weight, _positive_update_core(base, basis, middle, weight, a.dtype)


@reduction(
    Apply,
    when=positive_definite,
    choices=lambda a: _selection_update_choices(a.operand),
    proof="Structax.Updates.woodbury",
    reference=_HAYNSWORTH,
)
def solve_whitened_update(a: Inverse, vector: Array, *, choice: int) -> Array:
    """Woodbury with the Hermitian core M = I + H C H, H² = Uᴴ A⁻¹ U diagonal.
    The zero columns of U are inactive. On the other columns I + H² C = H M H⁻¹."""
    coefficient = a.operand
    base, basis, middle, weight, small = _selection_update(coefficient, choice)
    root = _gram_root(base, basis)
    reciprocal = _inverse_diagonal_root(root)
    solution = ask(solve(base, vector), columns=True)
    coordinates = ask(apply(reciprocal @ basis.H, solution), columns=True)
    solved = ask(solve(small, coordinates), columns=True)
    correction = ask(apply(inv(base) @ basis @ middle @ root, solved), columns=True)
    return guard(
        solution - (correction if literal_one(weight) else weight * correction),
        verify(positive_definite, coefficient, kernels.isfinite(ask(logdet(small)))),
        check(kernels.isfinite(ask(logdet(base)))),
        *_selection_hermitian_status(coefficient, base, basis, middle, weight),
    )


@reduction(
    LogDet,
    where=lambda a: all(p.shape[0] == p.shape[1] for p in a.blocks),
    proof="Structax.Closure.logdet_blockDiag",
)
def logdet_block_diagonal(a: BlockDiagonal) -> Array:
    """The log determinant of a direct sum is the sum of the blocks' log determinants."""
    return reduce(add, (ask(logdet(part)) for part in a.blocks))


@reduction(
    LogDet,
    forms=lambda a: (
        (shapes.Request(a, shapes.congruence),),
        (shapes.Request(a, shapes.blockwise),),
    ),
    proof="Structax.Closure.inertia",
)
def logdet_congruent(a: Operator, forms: Any) -> Array:
    """log det(X M Xᴴ) = log det M + 2 log |det X| for square invertible X, where M is a
    real diagonal (a congruence) or a direct sum of blocks (blockwise); with a diagonal
    M it also verifies definiteness, by Sylvester's law of inertia."""
    (form,) = forms
    basis, middle = shapes.congruence.parts(form) or shapes.blockwise.parts(form)
    magnitude = _magnitude_of_part(basis, a)
    finite = kernels.isfinite(magnitude)
    if isinstance(middle, Identity):
        return guard(2 * magnitude, verify(positive_definite, a, finite))
    if isinstance(middle, Diagonal):
        values = middle.values
        positive = kernels.all(kernels.eq(kernels.imag(values), 0) & (kernels.real(values) > 0))
        status = verify(positive_definite, a, positive & finite)
        return guard(2 * magnitude + kernels.sum(kernels.log(kernels.real(values))), status)
    return guard(2 * magnitude + ask(logdet(middle)), check(finite, Status.VIOLATED))


@reduction(Matrix, forms=lambda a: (shapes.Request(a, shapes.dense),), proof="Matrix.ext_iff")
def matrix_from_dense(a: Operator, forms: Any) -> Array:
    """A stored matrix gives all entries in its declared orientation."""
    (stored,) = forms
    return stored.oriented(stored.matrix)


# Diagonals and traces.


def _checked_reciprocal(a, values):
    valid = check(kernels.all(kernels.isfinite(values) & kernels.ne(values, 0)))
    if positive_definite in core.properties_of(a):
        positive = kernels.all(
            kernels.isfinite(values)
            & (kernels.real(values) > 0)
            & kernels.eq(kernels.imag(values), 0)
        )
        valid = kernels.maximum(valid, verify(positive_definite, a, positive))
    return guard(1 / values, valid)


@factorization(
    shapes.diagonal,
    where=lambda a: shapes.diagonal_expression(a.operand),
    proof="Structax.Closure.diagonal_inverse_diagonal",
)
def inverse_diagonal_form(a: Inverse) -> Operator:
    """A reciprocal diagonal form lets diagonal algebra compose through Schur complements."""
    return diag(_checked_reciprocal(a.operand, ask(diagonal(a.operand))))


@reduction(
    Diag,
    where=lambda a: shapes.diagonal_expression(a.operand),
    proof="Structax.Closure.diagonal_inverse_diagonal",
)
def diagonal_inverse_diagonal(a: Inverse, offset: int) -> Array:
    """Reciprocate the checked diagonal, including composite diagonal expressions."""
    values = _checked_reciprocal(a.operand, ask(diagonal(a.operand)))
    if offset:
        shape, dtype = diagonal(a, offset).result(frozenset())
        return guard(kernels.zeros(shape, dtype=dtype), *values.guards)
    return values


@reduction(
    Query,
    where=lambda q: (
        isinstance(q.operator, Product)
        and not q.offset
        and any(
            shapes.diagonal_expression(p) for p in (q.operator.factors[0], q.operator.factors[-1])
        )
    ),
    proof="Structax.Closure.diagonal_outer",
)
def diagonal_outer(query: Diag) -> Array:
    """Diagonal outer factors scale the corresponding entries of the inner diagonal."""
    parts = list(query.operator.factors)
    count = query.span()[2]
    scales = []
    while len(parts) > 1 and shapes.diagonal_expression(parts[0]):
        scales.append(ask(diagonal(parts.pop(0)))[:count])
    while len(parts) > 1 and shapes.diagonal_expression(parts[-1]):
        scales.append(ask(diagonal(parts.pop()))[:count])
    return reduce(mul, scales) * ask(diagonal(reduce(matmul, parts)))


def _thin_product_halves(a: Product) -> tuple[Operator, Operator]:
    cut = min(range(1, len(a.factors)), key=lambda i: int(a.factors[i].shape[0]))
    return reduce(matmul, a.factors[:cut]), reduce(matmul, a.factors[cut:])


def _stored_thin_factor(part: Operator) -> bool:
    """True when `part` is already a `Dense` array or applies to one without growing it."""
    if isinstance(part, Dense):
        return True
    return (
        isinstance(part, Product)
        and isinstance(part.factors[-1], Dense)
        and int(part.shape[0]) * int(part.shape[1])
        <= int(part.factors[-1].shape[0]) * int(part.factors[-1].shape[1])
    )


def _thin_product_forms(a: Product) -> tuple[shapes.Request, ...]:
    left, right = _thin_product_halves(a)
    requests = []
    for part in (left.T, right):
        if not _stored_thin_factor(part):
            requests.append(shapes.Request(part, shapes.dense))
    return tuple(requests)


@reduction(
    Query,
    where=lambda q: (
        isinstance(q.operator, Product)
        and not q.offset
        and q.operator.shape[0] == q.operator.shape[1]
        and any(int(p.shape[0]) < int(q.operator.shape[0]) for p in q.operator.factors[1:])
    ),
    forms=_thin_product_forms,
    proof="Structax.Closure.diagonal_thin_product",
)
def diagonal_thin_product(query: Diag, forms: Any) -> Array:
    """Contract at the narrowest cut using thin r-row factors within Limits.form."""
    left, right = _thin_product_halves(query.operator)
    formed = iter(forms)

    def rows(part: Operator) -> Array:
        if isinstance(part, Dense):
            return part.oriented(part.matrix)
        if _stored_thin_factor(part):
            leaf = part.factors[-1]
            return ask(apply(reduce(matmul, part.factors[:-1]), leaf.oriented(leaf.matrix)))
        stored = shapes.dense.parts(next(formed))[0]
        return stored.oriented(stored.matrix)

    return kernels.sum(rows(left.T) * rows(right), axis=0)


@reduction(
    Query,
    where=lambda q: (
        isinstance(q.operator, Product)
        and not q.offset
        and isinstance(q.operator.factors[0], Permutation)
        and shapes.adjoint_pair(q.operator.factors[0], q.operator.factors[-1])
    ),
    proof="Structax.Closure.diag_selected_principal",
)
def diagonal_permutation_conjugate(query: Diag) -> Array:
    """A permutation conjugation permutes the diagonal in the same orientation."""
    first, *middle, _ = query.operator.factors
    entries = (
        ask(diagonal(reduce(matmul, middle)))
        if middle
        else kernels.ones((first.shape[0],), dtype=query.result(frozenset())[1])
    )
    return ask(apply(first, entries))


@reduction(
    Trace,
    forms=lambda a: (shapes.Request(a, shapes.eigen),),
    proof="Structax.Closure.trace_from_eigen",
)
def trace_from_eigen(a: Operator, forms: Any) -> Array:
    """Similarity preserves trace, including eigen forms of inverse operators."""
    _, middle = shapes.eigen.parts(forms[0])
    return as_original(kernels.sum(ask(diagonal(middle))), trace(a).result(frozenset())[1])


@reduction(LogDet, where=_square_congruence, proof="Structax.Closure.inertia")
def logdet_congruent_product(a: Product) -> Array:
    """A square congruence needs only a planned finite log magnitude for its basis."""
    basis, middle = shapes.congruent_product(a)
    magnitude = _magnitude_of_part(basis, a)
    return guard(
        2 * magnitude + ask(logdet(middle)),
        verify(positive_definite, a, kernels.isfinite(magnitude)),
    )


@reduction(Diag, proof="Matrix.diag_apply")
def diagonal_stored(a: Dense | Diagonal | Identity | Triangular | Zero, offset: int) -> Array:
    """The diagonal of a stored matrix is read off."""
    if offset or isinstance(a, Zero):
        query = diagonal(a, offset)
        (length,), dtype = query.result(frozenset())
        k = -offset if a.orientation in ("transpose", "adjoint") else offset
        if (
            not int(length)
            or isinstance(a, (Diagonal, Identity, Zero))
            or isinstance(a, Triangular)
            and (k > 0) == a.lower
        ):
            return kernels.zeros((length,), dtype=dtype)
        row, col = max(-k, 0), max(k, 0)
        values = kernels.diagonal(a.matrix[row : row + length, col : col + length])
        return kernels.conj(values) if a.orientation in ("adjoint", "conjugate") else values
    if isinstance(a, Identity) or isinstance(a, Triangular) and a.unit:
        return kernels.ones((a.shape[0],), dtype=a.dtype or "real")
    values = a.values if isinstance(a, Diagonal) else kernels.diagonal(a.matrix)
    return kernels.conj(values) if a.orientation in ("adjoint", "conjugate") else values


@reduction(Diag, proof="Structax.Closure.diagonal_selection")
def diagonal_selection(a: Selection | Permutation, offset: int) -> Array:
    """An entry is 1 when the stored index at its row equals its column."""
    (size,), dtype = diagonal(a, offset).result(frozenset())
    if offset and not int(size):
        return kernels.zeros((size,), dtype=dtype)
    indices = a.checked_indices()
    if offset:
        k = -offset if a.orientation in ("transpose", "adjoint") else offset
        row, col = max(-k, 0), max(k, 0)
        # A narrow index array cannot pick columns above its maximum.
        count = max(0, min(int(size), np.iinfo(indices.dtype).max - col + 1))
        if not count:
            return kernels.zeros((size,), dtype=dtype, like=indices)
        word = np.dtype(f"int{indices.dtype.itemsize * 8}")
        # Index equality can compare the signed words even for unsigned storage.
        picked = kernels.astype(indices[row : row + count], dtype=word)
        columns = kernels.astype(kernels.arange(indices, n=count), dtype=word)
        if col:
            columns = columns + _index_word(col, word)
        values = kernels.astype(kernels.eq(picked, columns), dtype=dtype)
        return kernels.pad(values, after=size - count) if count != size else values
    rows = kernels.arange(indices, n=size)
    if indices.dtype.kind == "u":
        rows = kernels.astype(rows, dtype=indices.dtype)
    return kernels.astype(kernels.eq(indices[:size], rows), dtype=dtype)


def _selected_principal(a):
    left, right = a.factors[0], a.factors[-1]
    return (
        isinstance(left, Selection)
        and isinstance(right, Selection)
        and left.orientation in ("plain", "conjugate")
        and right.orientation in ("transpose", "adjoint")
        and left.indices is right.indices
        and left.n == right.n
    )


@reduction(Diag, where=_selected_principal, proof="Structax.Closure.diag_selected_principal")
def diagonal_selected_principal(a: Product, offset: int) -> Array:
    """Read the paired entries of A at the picks of R A Rᴴ, including repeats."""
    left, *middle, _ = a.factors
    query = diagonal(a, offset)
    (count,), dtype = query.result(frozenset())
    if offset and not int(count):
        return kernels.zeros((count,), dtype=dtype)
    indices = left.checked_indices()
    if offset:
        row, col, _ = query.span()
        rows, cols = indices[row : row + count], indices[col : col + count]
        if not middle:
            return kernels.astype(kernels.eq(rows, cols), dtype=dtype)
        operator = reduce(matmul, middle)

        def entry(i, j):
            return kernels.gather(_product_column(operator, j, dtype), i)

        return as_original(kernels.map(entry, (rows, cols), count=count), dtype)
    if not middle:
        return kernels.ones(indices.shape, dtype=dtype, like=indices)
    return kernels.gather(ask(diagonal(reduce(matmul, middle))), indices)


def _selected_kron_diagonal(a):
    return len(a.factors) == 3 and next(selected_kronecker_positions(a.factors), None) == 0


@reduction(Diag, where=_selected_kron_diagonal, proof="Structax.Closure.diag_selected_kron")
def diagonal_selected_kronecker(a: Product, offset: int) -> Array:
    """Multiply the axis entries at each paired pick. For a principal selection of
    square axes, gather those entries from the axis diagonals."""
    left, grid, right = a.factors
    query = diagonal(a, offset)
    (count,), dtype = query.result(frozenset())
    if offset and not int(count):
        return kernels.zeros((count,), dtype=dtype)
    rows = left.checked_indices()
    widths = tuple(part.shape[0] for part in grid.factors)
    if not int(count):
        empty = kernels.zeros((count,), dtype=dtype, like=rows)
        return empty + kernels.zeros((), dtype=dtype, like=right.checked_indices())
    if (
        offset
        or not _selected_principal(a)
        or any(part.shape[0] != part.shape[1] for part in grid.factors)
    ):
        columns = right.checked_indices()
        row, col, _ = query.span()
        rows = rows[row : row + count] if row else rows[:count]
        columns = columns[col : col + count] if col else columns[:count]
        row_coords = kernels.grid_coordinates(rows, widths)
        col_coords = kernels.grid_coordinates(columns, (p.shape[1] for p in grid.factors))
        return _grid_entries(grid, row_coords, col_coords, count, dtype)

    coords = kernels.grid_coordinates(rows, widths)
    entries = (
        kernels.gather(ask(diagonal(part)), i)
        for part, i in zip(grid.factors, coords, strict=True)
        if not isinstance(part, Identity)
    )
    first = next(entries, None)
    if first is None:
        return kernels.ones(rows.shape, dtype=dtype, like=rows)
    return as_original(reduce(mul, entries, first), dtype)


@reduction(Diag, proof="Structax.Closure.diag_add")
def diagonal_sum(a: Sum, offset: int) -> Array:
    """A diagonal of a weighted sum is the weighted sum of those diagonals."""
    return reduce(
        add, (w * ask(diagonal(term, offset)) for w, term in zip(a.weights, a.terms, strict=True))
    )


@reduction(Diag, proof="Matrix.hadamard_apply")
def diagonal_hadamard(a: Hadamard, offset: int) -> Array:
    """An entrywise product is the product of the two diagonals at the same offset."""
    return ask(diagonal(a.left, offset)) * ask(diagonal(a.right, offset))


def _main_diagonal_of_square_parts(query):
    a = query.operator
    if query.offset or not isinstance(a, (Kronecker, BlockDiagonal)):
        return False
    parts = a.factors if isinstance(a, Kronecker) else a.blocks
    return all(m == n for m, n in (part.shape for part in parts))


@reduction(Query, where=_main_diagonal_of_square_parts, proof="Structax.Closure.diag_kron")
def diagonal_kron(query: Diag) -> Array:
    """For square parts, diag(A ⊗ B) = diag A ⊗ diag B, and diag(A ⊕ B) concatenates."""
    a = query.operator
    parts = a.factors if isinstance(a, Kronecker) else a.blocks
    values = tuple(ask(diagonal(part)) for part in parts)
    return reduce(kernels.kron, values) if isinstance(a, Kronecker) else kernels.concatenate(values)


@reduction(
    Query,
    where=lambda q: isinstance(q.operator, Kronecker) and not _main_diagonal_of_square_parts(q),
    proof="Matrix.kronecker_apply",
)
def diagonal_kron_entries(query: Diag) -> Array:
    """Decode the rows and columns of an offset diagonal on their own Kronecker grids."""
    row, col, count = query.span()
    _, dtype = query.result(frozenset())
    if not int(count):
        return kernels.zeros((count,), dtype=dtype)
    grid = query.operator
    rows = kernels.grid_range((part.shape[0] for part in grid.factors), start=row, count=count)
    cols = kernels.grid_range((part.shape[1] for part in grid.factors), start=col, count=count)
    return _grid_entries(grid, rows, cols, count, dtype)


def _grid_entries(grid, rows, cols, count, dtype):
    axes = len(grid.factors)

    def entry(*coords):
        return grid.selected_row(
            coords[:axes], coords[axes:], dtype, lambda part, x: ask(apply(part, x))
        )

    return as_original(kernels.map(entry, (*rows, *cols), count=count), dtype)


@reduction(
    Query,
    where=lambda q: isinstance(q.operator, BlockDiagonal) and not _main_diagonal_of_square_parts(q),
    proof="Matrix.blockDiagonal'_apply",
)
def diagonal_blocks(query: Diag) -> Array:
    """Read each intersected diagonal block and fill gaps with zeros."""
    return diagonal_block_parts(query, _blocks_with_origins(query.operator))


def _blocks_with_origins(a):
    row = col = 0
    for block in a.blocks:
        yield row, col, block
        m, n = block.shape
        row, col = row + m, col + n


def diagonal_block_parts(query, blocks):
    """Read each intersected block at its local offset and fill gaps with zeros."""
    row, col, count = query.span()
    _, dtype = query.result(frozenset())
    if not int(count):
        return kernels.zeros((count,), dtype=dtype)
    pieces = []
    end = 0
    for block_row, block_col, block in blocks:
        start = max(block_row - row, block_col - col, key=int)
        stop = min(block_row + block.shape[0] - row, block_col + block.shape[1] - col, key=int)
        if start >= stop:
            continue
        if start > end:
            pieces.append(kernels.zeros((start - end,), dtype=dtype))
        local = query.offset + int(block_row) - int(block_col)
        pieces.append(as_original(ask(diagonal(block, local)), dtype))
        end = stop
    if end < count or not pieces:
        pieces.append(kernels.zeros((count - end,), dtype=dtype))
    return pieces[0] if len(pieces) == 1 else kernels.concatenate(pieces)


def _diagonal_factor(a):
    return (
        isinstance(a, (Diagonal, Identity))
        or isinstance(a, Inverse)
        and isinstance(a.operand, Diagonal)
    )


def _main_square_product(query):
    return (
        isinstance(query.operator, Product)
        and not query.offset
        and query.operator.shape[0] == query.operator.shape[1]
    )


@reduction(Query, where=_main_square_product, proof="Structax.Closure.diag_sandwich")
def diagonal_sandwich(query: Diag) -> Array:
    """diag(X D Y) = (X ∘ Yᵀ) d for a diagonal D, the inverse of one, or the identity.

    This one rule gives the diagonal of any factored form and of its inverse. The
    entrywise product passes through Kronecker products and direct sums, so only the
    small factors are ever squared.
    """
    a = query.operator
    _, dtype = query.result(frozenset())
    for i, middle in enumerate(a.factors[1:-1], start=1):
        if _diagonal_factor(middle):
            left = reduce(matmul, a.factors[:i])
            right = reduce(matmul, a.factors[i + 1 :])
            ones = kernels.ones((middle.shape[0],), dtype=dtype)
            entries = ask(apply(middle, ones))
            return ask(apply(hadamard(left, right.T), entries))
    cut = min(range(1, len(a.factors)), key=lambda i: int(a.factors[i].shape[0]))
    left = reduce(matmul, a.factors[:cut])
    right = reduce(matmul, a.factors[cut:])
    return ask(apply(hadamard(left, right.T), kernels.ones((left.shape[1],), dtype=dtype)))


@reduction(
    Query,
    where=lambda q: isinstance(q.operator, Product) and not _main_square_product(q),
    proof="Matrix.mul_apply",
)
def diagonal_product_entries(query: Diag) -> Array:
    """Contract each selected row and column of a product across one shared dimension."""
    a = query.operator
    row, col, count = query.span()
    _, dtype = query.result(frozenset())
    if not int(count):
        return kernels.zeros((count,), dtype=dtype)
    factors = a.factors
    middle_index = next(
        (i for i, part in enumerate(factors[1:-1], 1) if _diagonal_factor(part)), None
    )
    if middle_index is None:
        cut = min(range(1, len(factors)), key=lambda i: int(factors[i].shape[0]))
        left, right = reduce(matmul, factors[:cut]), reduce(matmul, factors[cut:])
        weights = None
    else:
        middle = factors[middle_index]
        left = reduce(matmul, factors[:middle_index])
        right = reduce(matmul, factors[middle_index + 1 :])
        weights = ask(apply(middle, kernels.ones((middle.shape[0],), dtype=dtype)))
    left = left.T

    def entry(i):
        x = _product_column(left, i, dtype, start=row)
        y = _product_column(right, i, dtype, start=col)
        return kernels.sum(x * y if weights is None else x * weights * y)

    return as_original(kernels.map(entry, kernels.arange(n=count), count=count), dtype)


def _product_column(a, index, dtype, *, start=0):
    if isinstance(a, Dense):
        columns = a.matrix if a.orientation in ("transpose", "adjoint") else a.matrix.T
        values = kernels.gather(columns[start:] if start else columns, index)
        return kernels.conj(values) if a.orientation in ("adjoint", "conjugate") else values
    return _column_by_action(a, index, dtype, start)


def _column_by_action(a, index, dtype, start):
    unit = kernels.one_hot(index, n=a.shape[1] - start if start else a.shape[1], dtype=dtype)
    return ask(apply(a, kernels.pad(unit, before=start) if start else unit))


@reduction(
    Diag, where=lambda a: not shapes.diagonal_expression(a), proof="Matrix.mulVec_single_one"
)
def diagonal_by_columns(a: Operator, offset: int) -> Array:
    """A[i, j] = eᵢᵀ A eⱼ, one product per entry, as a map over the columns. Exact,
    with one column of workspace, and costly enough that the planner picks it only when
    nothing structured applies."""
    query = diagonal(a, offset)
    (n,), dtype = query.result(frozenset())
    if not int(n):
        return kernels.zeros((n,), dtype=dtype)
    row, col = max(-offset, 0), max(offset, 0)

    def entry(i):
        column = _column_by_action(a, i, dtype, col)
        return kernels.gather(column[row:] if row else column, i)

    return kernels.map(entry, kernels.arange(n=n), count=n)


@reduction(Trace, proof="Structax.Closure.trace_from_diagonal")
def trace_from_diagonal(a: Operator) -> Array:
    """tr A = Σ diag A."""
    return kernels.sum(ask(diagonal(a)))


@reduction(Trace, proof="Structax.Closure.trace_add")
def trace_sum(a: Sum) -> Array:
    """tr(Σ wₜ Aₜ) = Σ wₜ tr Aₜ."""
    return reduce(add, (w * ask(trace(term)) for w, term in zip(a.weights, a.terms, strict=True)))


@reduction(
    Trace,
    where=lambda a: all(p.shape[0] == p.shape[1] for p in a.factors),
    proof="Structax.Closure.trace_kron",
)
def trace_kron(a: Kronecker) -> Array:
    """tr(A ⊗ B) = tr A · tr B."""
    return reduce(mul, (ask(trace(part)) for part in a.factors))


@reduction(
    Trace,
    where=lambda a: any(isinstance(p, Sum) for p in a.factors),
    proof="Structax.Closure.trace_mul_add",
)
def trace_distribute(a: Product) -> Array:
    """tr(A (B + C)) = tr(A B) + tr(A C), for a sum among the factors."""
    i = next(i for i, part in enumerate(a.factors) if isinstance(part, Sum))
    term = a.factors[i]
    return reduce(
        add,
        (
            w * ask(trace(reduce(matmul, (*a.factors[:i], p, *a.factors[i + 1 :]))))
            for w, p in zip(term.weights, term.terms, strict=True)
        ),
    )


@reduction(
    Trace,
    where=lambda a: any(_diagonal_factor(p) for p in a.factors),
    proof="Structax.Closure.trace_diagonal_mul",
)
def trace_with_diagonal(a: Product) -> Array:
    """tr(diag(d) M) = Σ d · diag M, after rotating a diagonal factor to the front."""
    i = next(i for i, part in enumerate(a.factors) if _diagonal_factor(part))
    part = a.factors[i]
    remaining = reduce(matmul, (*a.factors[i + 1 :], *a.factors[:i]))
    dtype = diagonal(a).result(frozenset())[1]
    entries = ask(apply(part, kernels.ones((part.shape[0],), dtype=dtype)))
    return kernels.sum(entries * as_original(ask(diagonal(remaining)), dtype))


def _cuts(a):
    for cut in range(1, len(a.factors)):
        left = reduce(matmul, a.factors[:cut])
        right = reduce(matmul, a.factors[cut:])
        yield shapes.Request(left, shapes.dense), shapes.Request(right, shapes.dense)


@reduction(Trace, forms=_cuts, proof="Structax.Closure.trace_mul")
def trace_of_stored_product(a: Product, forms: Any) -> Array:
    """tr(A B) = Σᵢⱼ Aᵢⱼ Bⱼᵢ for two stored matrices, cut anywhere in the product."""
    left, right = (shapes.dense.parts(form)[0] for form in forms)
    return kernels.sum(left.oriented(left.matrix) * kernels.transpose(right.oriented(right.matrix)))


@reduction(
    Trace,
    where=lambda a: any(int(p.shape[0]) < int(a.shape[0]) for p in a.factors),
    proof="Structax.Closure.trace_mul_comm",
)
def trace_at_narrowest(a: Product) -> Array:
    """tr(A B) = tr(B A): rotate the product so that it is cut where it is narrowest.
    A trace through a rank-r factor costs r products, never a matrix of full size."""
    cut = min(range(len(a.factors)), key=lambda i: int(a.factors[i].shape[0]))
    return ask(trace(reduce(matmul, a.factors[cut:] + a.factors[:cut])))


@reduction(
    Quad,
    method=Method,
    offer=lambda q: Apply(operator=q.operator, vector=q.vector, method=q.method, key=q.key),
    proof="Matrix.dotProduct_mulVec",
)
def quad_from_apply(a: Operator, vector: Array, method: Method | None, key: Array | None) -> Array:
    """bᴴ A b = bᴴ (A b)."""
    product = ask(apply(a, vector, method=method, key=key), columns=True)
    return kernels.sum(kernels.conj(vector) * product, axis=0)


# Queries answered on an equal operator of the right form.


def _coefficient(a):
    if isinstance(a, Inverse):
        return a.operand
    return inverse_operand(a) if isinstance(a, Stack) else None


def _to_solve_with(a: Operator) -> Any:
    """A request for the operand of an inverse, or for `a` itself, in solvable form."""
    if isinstance(a, Applied):
        return (shapes.Request(a, shapes.eigen),)
    coefficient = _coefficient(a)
    subject = a if coefficient is None else coefficient
    options = [(shapes.Request(subject, shapes.solvable),)]
    if isinstance(a, Inverse):
        options.append((shapes.Request(subject, shapes.blockwise),))
    if shapes.homogeneous_leaf_sum(subject):
        options.append((shapes.Request(subject, shapes.leaf),))
    return tuple(options)


@reduction(
    Query,
    batchable=True,
    where=lambda query: (
        isinstance(query, (LogDet, SLogDet, LogAbsDet, Diag))
        or isinstance(query, Apply)
        and (isinstance(query.operator, Applied) or _coefficient(query.operator) is not None)
    ),
    forms=_to_solve_with,
    proof="Structax.Closure.through_a_form",
)
def through_a_form(query: Query, forms: Any) -> Any:
    """A query on A is the same query on any operator equal to A. For a product with an
    operator that has no action of its own (an inverse or a matrix function), a determinant
    or a diagonal, this asks for A in a form that can be solved with or that shows its
    spectrum, and answers on that. A real query answered through a complex form takes the real
    part, which is exact. A log determinant is answered on the form only by a rule that
    shows the form's definiteness."""
    (form,) = forms
    operator = inv(form) if _coefficient(query.operator) is not None else form
    value = ask(replace(query, operator=operator), columns=isinstance(query, Apply))
    schema = query.result(core.properties_of(query.operator))

    if isinstance(value, tuple):
        return tuple(as_original(v, part[1]) for v, part in zip(value, schema, strict=True))
    return as_original(value, schema[1])


def as_original(value, dtype):
    if value.dtype.kind == "c" and (dtype == "real" or np.dtype(dtype).kind != "c"):
        value = kernels.real(value)
    return kernels.astype(value, dtype=dtype) if dtype != value.dtype else value


@reduction(
    Eigvals,
    forms=lambda a: (shapes.Request(a, shapes.eigen),),
    proof="Structax.Spectral.eigvals_from_eigen",
)
def eigvals_from_eigen(a: Operator, forms: Any, k: int | None, which: str) -> Array:
    """The eigenvalues of A = X Λ X⁻¹ are the entries of Λ.
    A Hermitian spectrum is returned in ascending order, and its derivatives follow the same order.
    """
    if k is not None:
        raise Unsupported("a partial spectrum needs a named iterative method")
    _, middle = shapes.eigen.parts(forms[0])
    properties = core.properties_of(a)
    _, dtype = Eigvals(operator=a).result(properties)
    values = as_original(ask(diagonal(middle)), dtype)
    return (
        kernels.sort(values)
        if hermitian in properties
        else kernels.gather(values, magnitude_order(values, "largest"))
    )


@reduction(
    Sample,
    forms=lambda a: (shapes.Request(a, shapes.root),),
    proof="Structax.SamplingLsq.sample_from_root",
)
def sample_from_root(a: Operator, forms: Any, key: Array, count: int | None) -> Array:
    """S z is a draw from N(0, A) when A = S Sᴴ and z is standard normal."""
    if key is None:
        raise Unsupported("a sample needs a random key")
    (root,) = shapes.root.parts(forms[0])
    shape = (root.shape[1],) if count is None else (root.shape[1], count)
    dtype = working_precision(a)
    draws = kernels.normal(key, shape=shape, dtype=dtype)
    return as_original(ask(apply(root, draws)), dtype)


@reduction(
    Sample,
    forms=lambda a: (shapes.Request(a, shapes.congruence),),
    proof="Structax.Separable.root_congruence",
)
def sample_diagonal_congruence(a: Operator, forms: Any, key: Array, count: int | None) -> Array:
    """X √D z samples X D Xᴴ when D is positive diagonal and z is standard normal."""
    if key is None:
        raise Unsupported("a sample needs a random key")
    basis, middle = shapes.congruence.parts(forms[0])
    root = basis @ _diagonal_root(_diagonal_values(middle), a)
    shape = (root.shape[1],) if count is None else (root.shape[1], count)
    dtype = working_precision(a)
    draw_dtype = working_precision(a, root)
    draws = kernels.normal(key, shape=shape, dtype=draw_dtype)
    value = ask(apply(root, draws))
    # A circular complex draw has half its covariance in each real component.
    if canonical_dtype(draw_dtype).kind == "c" and canonical_dtype(dtype).kind != "c":
        value = sqrt(2) * kernels.real(value)
    return as_original(value, dtype)


def _subsample(middle, key, count, dtype):
    """A draw from N(0, M) in the working precision of the parent. For a complex parent
    and a real M, it is (y₁ + i y₂)/√2 from two keys split from `key`, so the draw is circular."""
    if key is None:
        raise Unsupported("a sample needs a random key")
    field = getattr(dtype, "kind", dtype)
    child = working_precision(middle)
    if field in ("c", "complex") and getattr(child, "kind", child) in ("f", "real"):
        real_key, imag_key = kernels.split_key(key, count=2)
        real = ask(sample(middle, real_key, count=count))
        imag = ask(sample(middle, imag_key, count=count))
        return as_original(real + 1j * imag, dtype) / sqrt(2)
    return as_original(ask(sample(middle, key, count=count)), dtype)


@reduction(
    Sample,
    where=lambda a: shapes.congruent_product(a) is not None,
    proof="Structax.Closure.sample_congruent",
)
def sample_congruent(a: Product, key: Array, count: int | None) -> Array:
    """X y is a draw from N(0, X M Xᴴ) when y is a draw from N(0, M). X may be
    rectangular, as for a low-rank U Uᴴ, so nothing of side n × n is formed."""
    basis, middle = shapes.congruent_product(a)
    return ask(apply(basis, _subsample(middle, key, count, working_precision(a))))


@reduction(Sample, where=shapes.positive_literal_weights, proof="Structax.Closure.sample_sum")
def sample_sum(a: Sum, key: Array, count: int | None) -> Array:
    """Σᵢ √wᵢ yᵢ is a draw from N(0, Σᵢ wᵢ Aᵢ) when the yᵢ are independent draws from
    N(0, Aᵢ) and the weights are positive. Each term draws from its own key, split from
    `key` in the order of the terms."""
    if key is None:
        raise Unsupported("a sample needs a random key")
    dtype = working_precision(a)
    keys = kernels.split_key(key, count=len(a.terms))
    return reduce(
        add,
        (
            sqrt(weight.real) * _subsample(term, subkey, count, dtype)
            for weight, term, subkey in zip(a.weights, a.terms, keys, strict=True)
        ),
    )


def _selection_sample_forms(a):
    for _, choice in _selection_update_choices(a):
        base, basis, middle, _, weight = weighted_lowrank_parts(a, choice)
        small = _positive_update_core(base, basis, middle, weight, a.dtype)
        yield shapes.Request(base, shapes.root), shapes.Request(small, shapes.root)


def _sample_selection_update(a, forms, key, count, choice, *, inverse):
    if key is None:
        raise Unsupported("a sample needs a random key")
    base, basis, middle, weight, small = _selection_update(a, choice)
    reciprocal = _inverse_diagonal_root(_gram_root(base, basis))
    (base_root,), (core_root,) = (shapes.root.parts(form) for form in forms)
    dtype = working_precision(a)
    base_key, core_key = kernels.split_key(key, count=2)
    initial = _standard_draw(base_key, base.shape[0], count, dtype)
    noise = _standard_draw(core_key, small.shape[0], count, dtype)
    whitened = inv(base_root) @ basis @ reciprocal
    coordinates = ask(apply(whitened.H, initial), columns=True)
    draw = ask(apply(inv(core_root.H) if inverse else core_root, noise), columns=True)
    updated = initial + ask(apply(whitened, draw - coordinates), columns=True)
    value = ask(apply(inv(base_root.H) if inverse else base_root, updated), columns=True)
    return guard(
        value,
        verify(positive_definite, a, kernels.isfinite(ask(logdet(small)))),
        *_selection_hermitian_status(a, base, basis, middle, weight),
    )


def _standard_draw(key, n, count, dtype):
    return kernels.normal(key, shape=(n,) if count is None else (n, count), dtype=dtype)


_PATHWISE_CONDITIONING = "J. T. Wilson et al., Pathwise Conditioning of Gaussian Processes, 2021"


@reduction(
    Sample,
    when=positive_definite,
    choices=_selection_update_choices,
    forms=_selection_sample_forms,
    proof="Structax.Updates.sample_whitened",
    reference=_PATHWISE_CONDITIONING,
)
def sample_whitened_update(
    a: Sum, forms: Any, key: Array, count: int | None, *, choice: int
) -> Array:
    """Replace the sampled base coordinates along the whitened update by an independent
    draw from the small covariance. The independent orthogonal complement stays standard."""
    return _sample_selection_update(a, forms, key, count, choice, inverse=False)


@reduction(
    Sample,
    when=positive_definite,
    choices=lambda a: _selection_update_choices(a.operand),
    forms=lambda a: _selection_sample_forms(a.operand),
    proof="Structax.Updates.sample_whitened_inverse",
    reference=_PATHWISE_CONDITIONING,
)
def sample_inverse_whitened_update(
    a: Inverse, forms: Any, key: Array, count: int | None, *, choice: int
) -> Array:
    """Replace the sampled inverse-base coordinates along the whitened update by an
    independent draw from the inverse of the small core."""
    return _sample_selection_update(a.operand, forms, key, count, choice, inverse=True)


@reduction(Diag, proof="Structax.Closure.diagonal_sparse")
def diagonal_sparse(a: Sparse, offset: int) -> Array:
    """Sum the stored entries whose column minus row equals the offset."""
    if offset:
        (length,), dtype = diagonal(a, offset).result(frozenset())
        if not int(length):
            return kernels.zeros((length,), dtype=dtype)
    rows, cols = a.checked_coordinates()
    values = kernels.conj(a.values) if a.orientation in ("adjoint", "conjugate") else a.values
    if offset:
        k = -offset if a.orientation in ("transpose", "adjoint") else offset
        near, far = (rows, cols) if k > 0 else (cols, rows)
        return _scatter_offset(values, near, far, abs(k), length)
    indices = rows if a.size[0] <= a.size[1] else cols
    # Checked coordinates are nonnegative. Compare equal-width words without losing a high bit.
    if rows.dtype != cols.dtype:
        if cols.dtype.itemsize > rows.dtype.itemsize:
            rows = kernels.astype(rows, dtype=cols.dtype)
        else:
            cols = kernels.astype(cols, dtype=rows.dtype)
    entries = kernels.where(kernels.eq(rows, cols), values, 0)
    return kernels.scatter_add(entries, indices, n=min(a.size))


def _index_word(value, dtype):
    """Represent the bits of a nonnegative index as a signed word."""
    sign = -np.iinfo(dtype).min
    return (value + sign) % (2 * sign) - sign


def _scatter_offset(values, near, far, shift, length):
    # Only positions whose shifted coordinate fits in the far index can match.
    count = min(int(length), np.iinfo(far.dtype).max - shift + 1)
    if count <= 0:
        zero = kernels.zeros((length,), dtype=values.dtype, like=near)
        return zero + kernels.zeros((), dtype=values.dtype, like=far)
    dtype = np.dtype(f"int{8 * max(near.dtype.itemsize, far.dtype.itemsize)}")
    near, far = kernels.astype(near, dtype=dtype), kernels.astype(far, dtype=dtype)
    signed = np.iinfo(dtype)
    if count <= signed.max:
        valid = (near >= 0) & (near < count)
    elif count < -2 * signed.min:
        valid = near + signed.min < count + signed.min
    else:
        valid = True
    match = kernels.eq(far - near, _index_word(shift, dtype))
    match = match & valid if valid is not True else match
    return kernels.scatter_add(
        kernels.where(match, values, 0), kernels.where(match, near, 0), n=length
    )


@reduction(SLogDet, when=positive_definite, proof="Structax.Closure.slogdet_of_posdef")
def slogdet_from_logdet(a: Operator) -> tuple[Array, Array]:
    """For a positive definite A, det A > 0, so slogdet A = (1, log det A)."""
    magnitude = ask(logdet(a))
    phase = kernels.constant(value=1, dtype=working_precision(a))
    return guard(phase, check(kernels.isfinite(magnitude))), magnitude


@reduction(
    Apply,
    batchable=True,
    where=lambda a: isinstance(a.operand, Sum) and len(a.operand.terms) == 1,
    proof="Structax.Closure.solve_weighted",
)
def solve_weighted(a: Inverse, vector: Array) -> Array:
    """A scalar multiple shares its operand's solve and factorization."""
    (weight,), (part,) = a.operand.weights, a.operand.terms
    if not hasattr(weight, "dtype"):
        weight = kernels.constant(value=weight, dtype=working_precision(a, vector))
    return guard(
        ask(solve(part, vector), columns=True) / weight,
        check(kernels.isfinite(weight) & kernels.ne(weight, 0)),
    )


@reduction(LogDet, where=lambda a: len(a.terms) == 1, proof="Structax.Closure.logdet_weighted")
def logdet_weighted(a: Sum) -> Array:
    """Positive real scaling adds n log(w) to the positive log determinant."""
    (weight,), (part,) = a.weights, a.terms
    if not hasattr(weight, "dtype"):
        weight = kernels.constant(value=weight, dtype=working_precision(a))
    valid = (
        kernels.isfinite(weight) & kernels.eq(kernels.imag(weight), 0) & (kernels.real(weight) > 0)
    )
    return guard(
        int(a.shape[0]) * kernels.log(kernels.real(weight)) + ask(logdet(part)),
        verify(positive_definite, a, valid),
    )


@reduction(
    LogDet,
    where=lambda a: a.function.name == "exp" and hermitian in core.properties_of(a.operand),
    proof="Structax.Closure.logdet_exp",
)
def logdet_exp(a: Applied) -> Array:
    """The log determinant of a Hermitian exponential is its operand's real trace."""
    value = ask(trace(a.operand))
    return guard(
        kernels.real(value), check(kernels.isfinite(value) & kernels.eq(kernels.imag(value), 0))
    )


@reduction(
    LogDet,
    where=lambda a: (
        a.function.name == "power" and positive_definite in core.properties_of(a.operand)
    ),
    proof="Structax.Closure.logdet_power",
)
def logdet_power(a: Applied) -> Array:
    """A real power of a positive matrix scales its log determinant."""
    return a.function.exponent * ask(logdet(a.operand))


@reduction(
    SLogDet,
    where=lambda a: a.function.name == "power" and float(a.function.exponent).is_integer(),
    proof="Structax.Closure.slogdet_power",
)
def slogdet_power(a: Applied) -> tuple[Array, Array]:
    """Integer powers raise the phase and multiply the log magnitude."""
    p = int(a.function.exponent)
    if p == 0:
        return kernels.constant(value=1, dtype=working_precision(a)), kernels.constant(
            value=0, dtype=logdet(a).result(frozenset())[1]
        )
    phase, magnitude = ask(slogdet(a.operand))
    value = _integer_power(phase if p > 0 else kernels.conj(phase), abs(p))
    if p < 0:
        status = check(kernels.isfinite(magnitude) & kernels.ne(phase, 0))
        return guard(value, status), guard(p * magnitude, status)
    return value, p * magnitude


def _positive_inverse_sum(a):
    from .rewrites import _inverse_terms

    return _inverse_terms(a) is not None and shapes.positive_literal_weights(a)


@reduction(LogDet, where=_positive_inverse_sum, proof="Structax.Closure.logdet_sum_of_inverses")
def logdet_sum_of_inverses(a: Sum) -> Array:
    """The positive inverse sum has determinant det(w₁ B + w₂ A)/(det A det B)."""
    from .rewrites import _inverse_terms

    first, second = _inverse_terms(a)
    middle = Sum(a.weights, (second, first))
    return ask(logdet(middle)) - ask(logdet(first)) - ask(logdet(second))


rules = (
    apply_hadamard_diagonal,
    inverse_diagonal_form,
    logdet_sum_of_inverses,
    solve_weighted,
    logdet_weighted,
    logdet_exp,
    logdet_power,
    slogdet_power,
    apply_hadamard_lowrank,
    diagonal_inverse_diagonal,
    diagonal_outer,
    diagonal_thin_product,
    diagonal_permutation_conjugate,
    trace_from_eigen,
    logdet_congruent_product,
    matrix_from_dense,
    sample_from_root,
    sample_diagonal_congruence,
    sample_congruent,
    sample_sum,
    sample_whitened_update,
    sample_inverse_whitened_update,
    slogdet_from_logdet,
    apply_hadamard,
    apply_leaf,
    apply_sum,
    apply_product,
    apply_selected_kronecker,
    solve_diagonal,
    solve_triangular,
    solve_permutation,
    slogdet_product,
    slogdet_inverse,
    slogdet_leaf,
    slogdet_orthonormal,
    slogdet_congruent,
    logabsdet_unitary,
    logabsdet_product,
    logabsdet_kron,
    logabsdet_inverse,
    logabsdet_leaf,
    logabsdet_congruent,
    logabsdet_from_slogdet,
    logdet_congruent,
    logdet_inverse,
    logdet_kron,
    logdet_lowrank_update,
    solve_whitened_update,
    logdet_block_diagonal,
    trace_sum,
    trace_of_stored_product,
    quad_from_apply,
    through_a_form,
    apply_kron,
    slogdet_kron,
    apply_block_diagonal,
    diagonal_stored,
    diagonal_selection,
    diagonal_selected_principal,
    diagonal_selected_kronecker,
    diagonal_sparse,
    diagonal_sum,
    diagonal_hadamard,
    diagonal_kron,
    diagonal_kron_entries,
    diagonal_blocks,
    diagonal_sandwich,
    diagonal_product_entries,
    trace_from_diagonal,
    trace_kron,
    trace_distribute,
    trace_with_diagonal,
    trace_at_narrowest,
    eigvals_from_eigen,
    slogdet_weighted,
    slogdet_unit_block,
    determinant_lemma,
    diagonal_by_columns,
)

pending = ()
