"""Rewrites: equal expressions the planner may choose between."""

from collections.abc import Iterator
from functools import reduce
from itertools import combinations
from operator import add, matmul
from typing import Any

from .. import kernels
from ..calculus.blocks import bordered_update_parts
from ..calculus.closure_parts import Array
from ..calculus.update_parts import (
    LowRankChoice,
    adjoint_update_bases,
    hermitian_update_core,
    lowrank_base,
    lowrank_choices,
    lowrank_core,
    lowrank_factors,
    lowrank_gram_root,
    positive_capacitance,
    weighted_lowrank_parts,
)
from ..errors import Unsupported
from ..fields import literal_one
from ..ir import ask, verify_promise
from ..ir.trace import current
from ..operators import (
    Block,
    BlockDiagonal,
    Dense,
    Identity,
    Inverse,
    Kronecker,
    MatrixFunction,
    Operator,
    Product,
    Sum,
    Zero,
    block,
    block_diag,
    guard_operator,
    identity,
    inv,
    inverse_operand,
    kron,
    operators_in,
    same,
)
from ..operators.builders import computed_inverse, permutation_from_bijection
from ..properties import assume, hermitian, invertible, positive_definite, unitary
from ..queries import DiagonalEntries, apply, dense_entries, diagonal
from ..rules.core import properties_of, reduction, rewrite
from ..rules.forms import (
    FormRequest,
    adjoint_pair,
    blockwise,
    diagonal_expression,
    positive_literal,
    unit_block,
)


def _combined(a, i, j, replacement):
    terms = tuple(replacement if n == i else p for n, p in enumerate(a.terms) if n != j)
    if len(terms) == 1:
        return terms[0]
    weights = tuple(1 if n == i else w for n, w in enumerate(a.weights) if n != j)
    return Sum(weights, terms)


@rewrite(proof="Structax.Algebra.kron_add")
def factor_out_kronecker(a: Sum) -> Iterator[Operator]:
    """A ⊗ B + A ⊗ C = A ⊗ (B + C), on any axis, for any two terms that agree on the
    other axes. Each use leaves one term fewer."""
    for i, j in combinations(range(len(a.terms)), 2):
        left, right = a.terms[i], a.terms[j]
        if not isinstance(left, Kronecker) or not isinstance(right, Kronecker):
            continue
        if len(left.factors) != len(right.factors):
            continue
        different = [
            axis
            for axis, (x, y) in enumerate(zip(left.factors, right.factors, strict=True))
            if not same(x, y)
        ]
        if len(different) > 1:
            continue
        axis = different[0] if different else len(left.factors) - 1
        x, y = left.factors[axis], right.factors[axis]
        if x.shape != y.shape:
            continue
        middle = Sum((a.weights[i], a.weights[j]), (x, y))
        combined = kron(*left.factors[:axis], middle, *left.factors[axis + 1 :])
        yield _combined(a, i, j, combined)


@rewrite(proof="Structax.Algebra.mul_add")
def factor_out_product(a: Sum) -> Iterator[Operator]:
    """A B + A C = A (B + C) and B A + C A = (B + C) A, for any two terms that share a
    leading or trailing factor."""
    for i, j in combinations(range(len(a.terms)), 2):
        x, y = a.terms[i], a.terms[j]
        if isinstance(x, Product) != isinstance(y, Product):
            product, bare = (x, y) if isinstance(x, Product) else (y, x)
            if isinstance(bare, Inverse):
                continue
            weights = (a.weights[i], a.weights[j])

            def remainder(part):
                unit = identity(part.shape[0], dtype=a.dtype)
                return Sum(weights, (part, unit) if isinstance(x, Product) else (unit, part))

            if same(product.factors[0], bare):
                tail = reduce(matmul, product.factors[1:])
                if tail.shape[0] == tail.shape[1]:
                    yield _combined(a, i, j, bare @ remainder(tail))
            if same(product.factors[-1], bare):
                head = reduce(matmul, product.factors[:-1])
                if head.shape[0] == head.shape[1]:
                    yield _combined(a, i, j, remainder(head) @ bare)
        if not isinstance(x, Product) or not isinstance(y, Product):
            continue
        weights = (a.weights[i], a.weights[j])
        if same(x.factors[0], y.factors[0]):
            terms = tuple(reduce(matmul, p.factors[1:]) for p in (x, y))
            yield _combined(a, i, j, x.factors[0] @ Sum(weights, terms))
        if same(x.factors[-1], y.factors[-1]):
            terms = tuple(reduce(matmul, p.factors[:-1]) for p in (x, y))
            yield _combined(a, i, j, Sum(weights, terms) @ x.factors[-1])


@rewrite(proof="Structax.Algebra.kron_mul_kron")
def multiply_kronecker(a: Product) -> Iterator[Operator]:
    """(A ⊗ B)(C ⊗ D) = (A C) ⊗ (B D), for neighbouring factors over the same axes.

    A choice, not a simplification: for one product with a vector the factors are
    cheaper apart, while a diagonal or a trace of the product needs them together.
    """
    combined = []
    for factor in a.factors:
        if combined and isinstance(combined[-1], Kronecker) and isinstance(factor, Kronecker):
            previous = combined[-1].factors
            current = factor.factors
            if len(previous) == len(current) and all(
                x.shape[1] == y.shape[0] for x, y in zip(previous, current)
            ):
                combined[-1] = kron(*(x @ y for x, y in zip(previous, current)))
                continue
        combined.append(factor)
    if len(combined) < len(a.factors):
        yield reduce(matmul, combined)


def _distributed_inverse(a: Operator) -> Operator | None:
    """w⁻¹ A⁻¹ when `a` is (w A)⁻¹ and w⁻¹ can leave the inverse."""
    if not isinstance(a, Inverse) or a.properties or not isinstance(a.operand, Sum):
        return None
    result = computed_inverse(a.operand)
    return None if isinstance(result, Inverse) else result


@rewrite(proof="Structax.Closure.solve_weighted")
def distribute_weighted_inverse(a: Inverse | Product | Sum) -> Iterator[Operator]:
    """(w A)⁻¹ = w⁻¹ A⁻¹, also as a factor or a term, where A⁻¹ can cancel or combine.

    The query keeps w. A rounded 1/w belongs to the computation, not to the problem,
    so `certify` still compares the answer with (w A)⁻¹.
    An array weight and an A⁻¹ inside A stay, because only their solves check them.
    """
    if isinstance(a, Inverse):
        result = _distributed_inverse(a)
        if result is not None:
            yield result
        return
    parts = a.terms if isinstance(a, Sum) else a.factors
    distributed = tuple(map(_distributed_inverse, parts))
    if all(part is None for part in distributed):
        return
    parts = tuple(new or old for new, old in zip(distributed, parts, strict=True))
    if isinstance(a, Product):
        yield reduce(matmul, parts)
    else:
        yield reduce(add, (p * w for w, p in zip(a.weights, parts, strict=True)))


def _invertible_woodbury_base(a, *, choice):
    return invertible in properties_of(lowrank_base(a.operand, choice))


@rewrite(
    where=lambda a: isinstance(a.operand, Sum),
    choices=lambda a: lowrank_choices(a.operand),
    equivalent_when=_invertible_woodbury_base,
    proof="Structax.Updates.woodbury",
    reference="M. A. Woodbury, Inverting modified matrices, 1950",
)
def woodbury(a: Inverse, *, choice: LowRankChoice) -> Iterator[Operator]:
    """For A + w X Y, the inverse is A⁻¹ − w A⁻¹ X (I + w Y A⁻¹ X)⁻¹ Y A⁻¹.

    It applies to single or grouped updates, whatever their signs or weights. A positive
    middle factor may use its inverse; signed or singular middles use a Hermitian
    core shared with the determinant, without inverting the middle. Both A and the small
    matrix `I + w Y A⁻¹ X` must be invertible, which their own solves report when the plan runs.
    The backward-error check measures cancellation in the original system.
    For a diagonal base and an unweighted update X Y, `Structax.IR.Woodbury.sound`
    composes the two arithmetic regions across a pivoted core solve and checks
    the action used for that residual, subject to the local kernel equations.

    A small residual of the middle system bounds no error of the original one
    (`Structax.ErrorBounds.WoodburyCertificate.core_residual_alone`). For a positive
    diagonal base A and an update U Uᴴ, the original residual does. The updated matrix is
    coercive (`Structax.ErrorBounds.WoodburyCertificate.update_coercive`), so one solution
    exists (`Structax.ErrorBounds.WoodburyCertificate.existsUnique_solution`), and its norm
    is bounded without its entries
    (`Structax.ErrorBounds.WoodburyCertificate.update_norm_le`). Both sides of each error
    follow (`Structax.ErrorBounds.WoodburyCertificate.certifies`), also for the arithmetic
    regions above (`Structax.ErrorBounds.WoodburyCertificate.coefficient_eq` and
    `Structax.ErrorBounds.WoodburyCertificate.of_query`).
    """
    base, left, middle, right, weight = weighted_lowrank_parts(a.operand, choice)
    limit = current().dense_entry_limit
    if (
        limit is not None
        and int(a.shape[0]) ** 2 <= limit
        and invertible not in properties_of(base)
    ):
        # The updated matrix may be nonsingular even when this pivot is zero.
        # If its full matrix fits, solve it without introducing that extra premise.
        raise Unsupported("a whole-matrix solve avoids the unverified Woodbury pivot")
    kernel = positive_capacitance(base, left, middle, right, weight)
    if (
        kernel is None
        and not isinstance(middle, Identity)
        and adjoint_update_bases(left, right)
        and positive_definite in properties_of(base)
        and hermitian in properties_of(a.operand)
        and not any(isinstance(part, (Sum, Kronecker)) for part in operators_in(middle))
    ):
        # (I + C G)⁻¹ C = C - C H (I + H C H)⁻¹ H C, H² = G.
        # This avoids inverting either C or G, and shares logdet's Hermitian core.
        kernel = hermitian_update_core(
            base,
            left,
            middle,
            weight,
            a.dtype,
            definite=positive_definite in properties_of(a.operand),
        )
        # A signed core's eigenbasis supplies both its inverse and its inertia.
        core_inverse = (
            inv(kernel)
            if positive_definite in properties_of(kernel)
            else MatrixFunction("fractional_matrix_power", -1)(kernel)
        )
        root = lowrank_gram_root(base, left)
        effective = middle - (middle @ root @ core_inverse @ root @ middle) * weight
        solve = computed_inverse(base)
        correction = solve @ left @ effective @ right @ solve
        yield solve - (correction if literal_one(weight) else correction * weight)
        return
    if kernel is None:
        left, right = lowrank_factors(left, middle, right)
        kernel = lowrank_core(base, left, right, weight, a.dtype)
    solve = computed_inverse(base)
    correction = solve @ left @ inv(kernel) @ right @ solve
    yield solve - (correction if literal_one(weight) else correction * weight)


def _block_complement(diagonal, lower, pivot, upper):
    if isinstance(diagonal, Block) and isinstance(lower, Block) and isinstance(upper, Block):
        if (
            len(lower.rows[0]) == 1
            and len(upper.rows) == 1
            and len(lower.rows) == len(diagonal.rows)
            and len(upper.rows[0]) == len(diagonal.rows[0])
        ):
            return block(
                tuple(
                    tuple(
                        part
                        if isinstance(lower.rows[i][0], Zero) or isinstance(upper.rows[0][j], Zero)
                        else part - lower.rows[i][0] @ pivot @ upper.rows[0][j]
                        for j, part in enumerate(row)
                    )
                    for i, row in enumerate(diagonal.rows)
                )
            )
    complement = diagonal - lower @ pivot @ upper
    if (
        isinstance(complement, Sum)
        and len(complement.terms) > 1
        and all(
            type(w) in (int, float, complex) and bool(positive_literal(-w))
            for w in complement.weights
        )
    ):
        # Keep the outer sign separate even though ordinary scaling flattens sums.
        return Sum((-1,), (-complement,))
    return complement


def _invertible_pivot(part: Operator) -> bool:
    if invertible in properties_of(part):
        return True
    # A zero diagonal updated by elimination gives −C A⁻¹ B. Its literal
    # minus sign does not change the invertibility of the product.
    if isinstance(part, Sum) and len(part.terms) == 1:
        weight = part.weights[0]
        if type(weight) is int and weight == -1:
            return invertible in properties_of(part.terms[0])
    return False


def _known_pivots(a: Block) -> bool:
    # Only lift elimination through arbitrary parent expressions when every
    # candidate pivot is known to be invertible. Otherwise check it in its solve.
    return len(a.rows) == len(a.rows[0]) == 2 and all(
        isinstance(p, Zero) or _invertible_pivot(p)
        for p in (a.rows[0][0], a.rows[1][1])
        if p is not None
    )


@rewrite(
    equivalent_when=_known_pivots,
    proof="Structax.Updates.block_ldu",
    reference="I. Schur, 1917; see F. Zhang (ed.), The Schur Complement and Its Applications",
)
def eliminate_block(a: Block) -> Iterator[Operator]:
    """[[A, B], [C, D]] = [[I, 0], [C A⁻¹, I]] (A ⊕ (D − C A⁻¹ B)) [[I, A⁻¹ B], [0, I]],
    with adjoint multipliers in the Hermitian case (Structax.BlockCongruence.block_ldl),
    and the same with the roles of A and D exchanged. Structural zero pivots are
    excluded; a zero opposite diagonal requires a promised invertible pivot, and so
    does a leading block that is only promised to be positive semidefinite.
    When B or C is zero the complement is D itself, so a block-triangular matrix
    factors without a Schur complement, and with both zero the matrix is A ⊕ D."""
    if len(a.rows) != 2 or len(a.rows[0]) != 2 or unit_block(a) is not None:
        return
    (first, upper), (lower, last) = a.rows
    if first is None or last is None or upper is None or lower is None:
        return
    if first.shape[0] != first.shape[1] or last.shape[0] != last.shape[1]:
        return
    first_id, last_id = (identity(part.shape[0], dtype=part.dtype) for part in (first, last))

    # The other entries already determine the dtype. A storage-free zero
    # keeps different pivot orders from introducing aliases of input zeros.
    def lower_unit(part):
        return block(((first_id, Zero(part.shape[::-1])), (part, last_id)))

    def upper_unit(part):
        return block(((first_id, part), (Zero(part.shape[::-1]), last_id)))

    if isinstance(lower, Zero) or isinstance(upper, Zero):
        # An explicitly typed zero block can set the dtype of the whole operator.
        diagonal = identity(a.shape[0], dtype=a.dtype) @ block_diag(first, last)
        if isinstance(lower, Zero) and isinstance(upper, Zero):
            yield diagonal
        elif isinstance(lower, Zero):
            yield diagonal @ upper_unit(inv(first) @ upper)
            yield upper_unit(upper @ inv(last)) @ diagonal
        else:
            yield lower_unit(lower @ inv(first)) @ diagonal
            yield diagonal @ lower_unit(inv(last) @ lower)
        return

    # A structural zero cannot be an elimination pivot. In particular, the
    # multiplier block in a KKT system must not win merely because it is small.
    # With a zero opposite diagonal, require an invertibility promise: a full
    # system can be invertible even when its remaining diagonal block is singular.
    props = properties_of(a)
    pair_status = None
    congruent = hermitian in props and adjoint_pair(upper, lower)
    if (
        not congruent
        and hermitian in props
        and isinstance(upper, Dense)
        and isinstance(lower, Dense)
        and hermitian in properties_of(first)
        and hermitian in properties_of(last)
    ):
        # A whole-matrix promise need not identify the two storage slots.
        # Check the pair on every binding before replacing a multiplier by its adjoint.
        b = upper.in_orientation(upper.matrix)
        c = lower.in_orientation(lower.matrix)
        matches = kernels.all(kernels.eq(b, kernels.conj(c).T))
        pair_status = verify_promise(hermitian, a, matches)
        congruent = True

    # In a partitioned dense PD grid, pivot on the single block. A structured
    # trailing grid, however, may supply a cheaper solve than the leading block.
    partitioned = (
        positive_definite in a.properties
        and isinstance(first, Dense)
        and isinstance(upper, Block)
        and isinstance(lower, Block)
        and isinstance(last, Block)
        and all(isinstance(p, (Dense, Zero)) for row in last.rows for p in row)
    )
    unresolved = bordered_update_parts(a) is not None
    for leading in (True,) if partitioned else (True, False):
        base, other, left, right, unit, opposite = (
            (first, last, lower, upper, lower_unit, upper_unit)
            if leading
            else (last, first, upper, lower, upper_unit, lower_unit)
        )
        promised = not unresolved and not isinstance(other, Zero)
        if isinstance(base, Zero) or not (promised or _invertible_pivot(base)):
            continue
        if congruent and positive_definite in props:
            base = assume(base, positive_definite)
        pivot = computed_inverse(base)
        basis = unit(left @ pivot)
        complement = _block_complement(other, left, pivot, right)
        if congruent:
            prop = positive_definite if positive_definite in props else hermitian
            complement = assume(complement, prop)
            if pair_status is not None:
                complement = guard_operator(complement, pair_status)
        middle = block_diag(base, complement) if leading else block_diag(complement, base)
        yield basis @ middle @ (basis.H if congruent else opposite(pivot @ right))


@reduction(
    DiagonalEntries,
    where=lambda a: isinstance(a.operand, Block),
    forms=lambda a: (FormRequest(a.operand, blockwise),),
    proof="Structax.BlockCongruence.inverse_diagonal",
)
def diagonal_inverse_block(a: Inverse, forms: Any, offset: int) -> Array:
    """For multiplier F, add diag(Fᴴ S⁻¹ F) to the inverse pivot diagonal."""
    parts = blockwise.parts(forms[0])
    assert parts is not None
    basis, middle = parts
    if offset or not isinstance(basis, Block) or not isinstance(middle, BlockDiagonal):
        raise Unsupported("requires the main diagonal of a block elimination")
    kind = unit_block(basis)
    if kind is None or len(middle.blocks) != 2:
        raise Unsupported("requires one unit triangular multiplier and two blocks")
    leading = kind == "lower"
    pivot, schur = middle.blocks if leading else middle.blocks[::-1]
    multiplier = basis.rows[1][0] if leading else basis.rows[0][1]
    assert multiplier is not None
    f = ask(dense_entries(multiplier))
    correction = kernels.sum(kernels.conj(f) * ask(apply(inv(schur), f)), axis=0)

    def selected(part):
        if isinstance(part, (Dense, Sum)) and not diagonal_expression(part):
            return kernels.diagonal(ask(dense_entries(inv(part))))
        return ask(diagonal(inv(part)))

    values = (selected(pivot) + correction, selected(schur))
    return kernels.concatenate(values if leading else values[::-1])


@rewrite(proof="Structax.Updates.inv_unit_block")
def invert_unit_block(a: Inverse) -> Iterator[Operator]:
    """[[I, 0], [C, I]]⁻¹ = [[I, 0], [−C, I]], and likewise for the upper form."""
    if isinstance(a.operand, Block):
        kind = unit_block(a.operand)
        if kind is None:
            return
        (first, upper), (lower, last) = a.operand.rows
        if kind == "lower":
            yield block(((first, upper), (-lower, last)))
        elif kind == "upper":
            yield block(((first, -upper), (lower, last)))


def _inverse_terms(a):
    if len(a.terms) != 2 or all(isinstance(p, Identity) for p in a.terms):
        return None
    parts = tuple(
        p
        if isinstance(p, Identity)
        else p.operand
        if isinstance(p, Inverse)
        else inverse_operand(p)
        for p in a.terms
    )
    return parts if all(p is not None for p in parts) else None


@rewrite(where=lambda a: _inverse_terms(a) is not None, proof="Structax.Algebra.sum_of_inverses")
def sum_of_inverses(a: Sum) -> Iterator[Operator]:
    """Move both inverses outside a two-term sum, leaving a sum of their operands."""
    left, right = a.terms
    first, second = _inverse_terms(a)
    if first.shape == second.shape and first.shape[0] == first.shape[1]:
        yield left @ Sum(a.weights, (second, first)) @ right


# Keep each ordering in its own search branch. Lifting all permutations through
# every inverse otherwise expands combinations of unrelated Schur updates.
@rewrite(equivalent_when=lambda a: False, proof="Structax.Updates.partition_block")
def partition_block(a: Block) -> Iterator[Operator]:
    """Isolate each diagonal pivot, undoing the cyclic shift on both axes."""
    size = len(a.rows)
    if (
        size >= 3
        and all(len(row) == size for row in a.rows)
        and all(
            (p := row[i]) is not None and p.shape[0] == p.shape[1] for i, row in enumerate(a.rows)
        )
    ):
        # A one-triangle factorization can stand alone only when the other
        # triangle is redundant. Keep a Schur route for independent inputs.
        fixed_order = positive_definite in a.properties and all(
            isinstance(row[i], Dense) and all(isinstance(part, (Dense, Zero)) for part in row)
            for i, row in enumerate(a.rows)
        )
        if fixed_order:
            limit = current().dense_entry_limit
            if (
                limit is not None
                and int(a.shape[0]) ** 2 <= limit
                and all(
                    (isinstance(row[j], Zero) and isinstance(a.rows[j][i], Zero))
                    or adjoint_pair(row[j], a.rows[j][i])
                    for i, row in enumerate(a.rows)
                    for j in range(i)
                )
            ):
                return

        def at(j, k):
            part = a.rows[j][k]
            # A square zero is its own adjoint. Keep one orientation across
            # the flanks of the grouped matrix and its elimination factors.
            if j != k and isinstance(part, Zero) and part.shape[0] == part.shape[1]:
                return assume(part, hermitian)
            return part

        for i, row in enumerate(a.rows):
            if isinstance(row[i], Zero):
                continue
            rest = (*range(i + 1, size), *range(i))
            grouped = block(
                (
                    (row[i], block((tuple(at(i, j) for j in rest),))),
                    (
                        block(tuple((at(j, i),) for j in rest)),
                        block(tuple(tuple(at(j, k) for k in rest) for j in rest)),
                    ),
                )
            )
            if a.properties:
                grouped = assume(
                    grouped, *a.properties.intersection((hermitian, positive_definite))
                )
            if not i:
                yield grouped
                # Every leading principal pivot of a PD grid is admissible.
                # Avoid recursively permuting the same Schur problems.
                if fixed_order:
                    return
                continue
            prefix = sum(r[0].shape[0] for r in a.rows[:i] if r[0] is not None)
            indices = kernels.arange(n=a.shape[0])
            order = kernels.concatenate((indices[-prefix:], indices[:-prefix]))
            shift = assume(permutation_from_bijection(order), unitary)
            yield shift @ grouped @ shift.H


rules = (
    diagonal_inverse_block,
    partition_block,
    sum_of_inverses,
    factor_out_kronecker,
    factor_out_product,
    multiply_kronecker,
    distribute_weighted_inverse,
    woodbury,
    eliminate_block,
    invert_unit_block,
)
