"""Rewrites: equal expressions the planner may choose between."""

from collections.abc import Iterator
from functools import reduce
from itertools import combinations
from operator import matmul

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
from ..ir.trace import current
from ..operators import (
    Block,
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
    identity,
    inv,
    inverse_operand,
    kron,
    operators_in,
    same,
)
from ..properties import hermitian, invertible, positive_definite
from ..rules.core import properties_of, rewrite
from ..rules.forms import unit_block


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
        solve = inv(base)
        correction = solve @ left @ effective @ right @ solve
        yield solve - (correction if literal_one(weight) else correction * weight)
        return
    if kernel is None:
        left, right = lowrank_factors(left, middle, right)
        kernel = lowrank_core(base, left, right, weight, a.dtype)
    solve = inv(base)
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
    return diagonal - lower @ pivot @ upper


@rewrite(
    proof="Structax.Updates.block_ldu",
    reference="I. Schur, 1917; see F. Zhang (ed.), The Schur Complement and Its Applications",
)
def eliminate_block(a: Block) -> Iterator[Operator]:
    """[[A, B], [C, D]] = [[I, 0], [C A⁻¹, I]] (A ⊕ (D − C A⁻¹ B)) [[I, A⁻¹ B], [0, I]],
    and the same with the roles of A and D exchanged. Structural zero pivots are
    excluded; a zero opposite diagonal requires a promised invertible pivot.
    When B or C is zero the complement is D itself, so a block-triangular matrix
    factors without a Schur complement, and with both zero the matrix is A ⊕ D."""
    if len(a.rows) != 2 or len(a.rows[0]) != 2 or unit_block(a) is not None:
        return
    (first, upper), (lower, last) = a.rows
    if first.shape[0] != first.shape[1] or last.shape[0] != last.shape[1]:
        return
    first_id, last_id = (identity(part.shape[0], dtype=part.dtype) for part in (first, last))

    def lower_unit(part):
        return block(((first_id, None), (part, last_id)))

    def upper_unit(part):
        return block(((first_id, part), (None, last_id)))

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
    if not isinstance(first, Zero) and (
        not isinstance(last, Zero) or invertible in properties_of(first)
    ):
        pivot = inv(first)
        yield (
            lower_unit(lower @ pivot)
            @ block_diag(first, _block_complement(last, lower, pivot, upper))
            @ upper_unit(pivot @ upper)
        )
    if not isinstance(last, Zero) and (
        not isinstance(first, Zero) or invertible in properties_of(last)
    ):
        pivot = inv(last)
        yield (
            upper_unit(upper @ pivot)
            @ block_diag(_block_complement(first, upper, pivot, lower), last)
            @ lower_unit(pivot @ lower)
        )


@rewrite(proof="Structax.Updates.inv_unit_block")
def invert_unit_block(a: Inverse) -> Iterator[Operator]:
    """[[I, 0], [C, I]]⁻¹ = [[I, 0], [−C, I]], and likewise for the upper form."""
    if isinstance(a.operand, Block):
        kind = unit_block(a.operand)
        if kind is None:
            return
        (first, upper), (lower, last) = a.operand.rows
        if kind == "lower":
            yield block(((first, None), (-lower, last)))
        elif kind == "upper":
            yield block(((first, -upper), (None, last)))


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


@rewrite(proof="Structax.Updates.partition_block")
def partition_block(a: Block) -> Iterator[Operator]:
    """Partition the first block row and column from a larger square block grid."""
    size = len(a.rows)
    if (
        size >= 3
        and all(len(row) == size for row in a.rows)
        and all(a.rows[i][i].shape[0] == a.rows[i][i].shape[1] for i in range(size))
    ):
        yield block(
            (
                (a.rows[0][0], block((a.rows[0][1:],))),
                (
                    block(tuple((row[0],) for row in a.rows[1:])),
                    block(tuple(row[1:] for row in a.rows[1:])),
                ),
            )
        )


rules = (
    partition_block,
    sum_of_inverses,
    factor_out_kronecker,
    factor_out_product,
    multiply_kronecker,
    woodbury,
    eliminate_block,
    invert_unit_block,
)
