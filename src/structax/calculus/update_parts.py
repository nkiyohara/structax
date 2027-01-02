"""Structural decompositions shared by low-rank identities and their certificates."""

from collections.abc import Iterator
from functools import reduce
from math import prod, sqrt
from operator import itemgetter, matmul

from .. import kernels
from ..checks import column_norm
from ..fields import literal_one
from ..operators import (
    Block,
    BlockDiagonal,
    Dense,
    Diagonal,
    Identity,
    Inverse,
    Kronecker,
    MatrixFunction,
    Operator,
    Product,
    Selection,
    Sum,
    block,
    block_diag,
    identity,
    inv,
    kron,
    operators_in,
    same,
)
from ..operators.builders import computed_inverse
from ..operators.helpers import weight_value
from ..properties import assume, hermitian, implied, positive_definite, positive_semidefinite
from ..rules.core import properties_of
from ..rules.forms import adjoint_pair, diagonal_expression, positive_literal
from .weights import Weight

LowRankChoice = int | tuple[int, ...]


def _product_cuts(a: Product) -> Iterator[tuple[int, tuple[int, ...]]]:
    """Prefer cuts between existing factors, then look inside nested products."""
    for i, factor in enumerate(a.factors[1:], start=1):
        yield int(factor.shape[0]), (i,)
    for i, factor in enumerate(a.factors):
        if not isinstance(factor, Product):
            continue
        if factor.properties:
            # A Gram retains its PSD and Hermitian facts from the paired
            # factors. Keep groups carrying other promises intact.
            parts = factor.factors
            half = len(parts) // 2
            if (
                not factor.properties <= implied((positive_semidefinite,))
                or len(parts) % 2
                or not all(
                    adjoint_update_bases(left, right)
                    for left, right in zip(parts[:half], reversed(parts[half:]), strict=True)
                )
            ):
                continue
        for rank, cut in _product_cuts(factor):
            yield rank, (i, *cut)


def _lowrank_rank(a: Operator) -> int | None:
    if isinstance(a, Product):
        rank, _ = min(_product_cuts(a), key=itemgetter(0), default=(min(map(int, a.shape)), ()))
        if rank < min(map(int, a.shape)):
            return rank
    if isinstance(a, Kronecker):
        rank = prod(
            rank if (rank := _lowrank_rank(part)) is not None else min(map(int, part.shape))
            for part in a.factors
        )
        if rank < min(map(int, a.shape)):
            return rank
    return None


def _update_class(term, weight):
    if isinstance(term, Kronecker):
        structure = tuple(_update_class(part, 1) for part in term.factors)
    elif isinstance(term, Product):
        structure = tuple(
            (type(part), part.shape, part.dtype, part.properties) for part in term.factors
        )
        structure += (adjoint_update_bases(term.factors[0], term.factors[-1]),)
    else:
        structure = ()
    return type(term), term.shape, term.dtype, term.properties, structure, positive_literal(weight)


def lowrank_terms(a: Sum) -> Iterator[int]:
    """The positions of the low-rank terms of a sum with at least one other term, in order."""
    if len(a.terms) < 2:
        return
    for i, term in enumerate(a.terms):
        if _lowrank_rank(term) is not None:
            yield i


def lowrank_split(a: Sum, i: LowRankChoice) -> tuple[Operator, Operator, Operator, Operator]:
    """The sum read as A + U C Vᴴ with term i's weight absorbed into C."""
    base, left, middle, right, weight = weighted_lowrank_parts(a, i)
    return base, left, _weighted_middle(middle, weight), right.H


def low_rank_updates(a: Sum):
    """Indexed witnesses in one pass over a sum, without enumerating bipartitions."""
    for i, term in enumerate(a.terms):
        if (rank := _lowrank_rank(term)) is not None:
            yield i, rank


def lowrank_choices(a: Sum) -> Iterator[tuple[tuple[str, Operator], LowRankChoice]]:
    """Group narrow updates and peel the last term of each structural class."""
    if len(a.terms) < 2:
        return
    ranks = dict(low_rank_updates(a))
    if 1 < len(ranks) < len(a.terms) and sum(ranks.values()) < int(a.shape[0]):
        indices = tuple(ranks)
        positions = ", ".join(map(str, indices))
        yield (f"grouped update (terms {positions})", a), indices
    canonical = {(rank, _update_class(a.terms[i], a.weights[i])): i for i, rank in ranks.items()}
    for i in sorted(canonical.values()):
        yield ("update", a.terms[i]), i


def update_parts(term) -> tuple[Operator, Operator, Operator]:
    if isinstance(term, Kronecker):
        parts = tuple(_kron_update_axis(part) for part in term.factors)
        return tuple(kron(*axis) for axis in zip(*parts, strict=True))
    left, *parts, last = term.factors
    middle = reduce(matmul, parts) if parts else identity(left.shape[1], dtype=term.dtype)
    return left, middle, last


def _thin_update_parts(term):
    """Use a narrower internal cut when the outer factors overstate the rank."""
    if isinstance(term, Product):
        # The existing decomposition already exposes both outer widths.
        width = min(int(term.factors[0].shape[1]), int(term.factors[-1].shape[0]))
        rank, cut = min(_product_cuts(term), key=itemgetter(0), default=(width, ()))
        if rank < width:
            left, right = _split_product(term, cut)
            return left, identity(rank, dtype=term.dtype), right
    return update_parts(term)


def _split_product(term: Product, cut: tuple[int, ...]) -> tuple[Operator, Operator]:
    i, *inner = cut
    left, right = term.factors[:i], term.factors[i:]
    if inner:
        left_part, right_part = _split_product(right[0], tuple(inner))
        left, right = (*left, left_part), (right_part, *right[1:])
    return reduce(matmul, left), reduce(matmul, right)


def _kron_update_axis(part):
    rows, columns = part.shape
    if _lowrank_rank(part) is not None:
        left, middle, right = _thin_update_parts(part)
        if middle.shape[0] != middle.shape[1]:
            left, right = lowrank_factors(left, middle, right)
            middle = identity(left.shape[1], dtype=part.dtype)
        return left, middle, right
    if rows < columns:
        unit = identity(rows, dtype=part.dtype)
        return unit, unit, part
    if columns < rows:
        unit = identity(columns, dtype=part.dtype)
        return part, unit, unit
    unit = identity(rows, dtype=part.dtype)
    return unit, part, unit


def _grouped_gram(updates):
    """Absorb a positive diagonal center into each basis when structure supplies its sign."""
    factors = []
    for left, middle, right, weight in updates:
        if not (positive_literal(weight) and adjoint_update_bases(left, right)):
            return None
        if not isinstance(middle, Identity):
            if not (
                isinstance(middle, Diagonal) and positive_semidefinite in properties_of(middle)
            ):
                return None
            left = left @ MatrixFunction("sqrtm")(middle)
        factors.append(left if literal_one(weight) else left * sqrt(weight.real))
    return block((factors,))


def _weighted_middle(middle, weight):
    if literal_one(weight):
        return middle
    if isinstance(middle, Sum):
        # Put the scalar on an identity to keep the middle's weights as separate leaves.
        return (identity(middle.shape[0], dtype=middle.dtype) * weight) @ middle
    return middle * weight


def lowrank_base(a: Sum, choice: LowRankChoice) -> Operator:
    """The part of the sum used as the pivot for this update."""
    selected = {choice} if isinstance(choice, int) else set(choice)
    weights = tuple(w for i, w in enumerate(a.weights) if i not in selected)
    terms = tuple(term for i, term in enumerate(a.terms) if i not in selected)
    return terms[0] if len(terms) == 1 and literal_one(weights[0]) else Sum(weights, terms)


def weighted_lowrank_parts(
    a: Sum,
    choice: LowRankChoice,
) -> tuple[Operator, Operator, Operator, Operator, object]:
    """Read the sum as A + w U C Y."""
    base = lowrank_base(a, choice)
    if isinstance(choice, int):
        left, middle, right = _thin_update_parts(a.terms[choice])
        # A nonnegative diagonal can be absorbed without inverting it or
        # taking an eigensquare root of the potentially rank-deficient Gram.
        if (
            isinstance(middle, Diagonal)
            and positive_semidefinite in properties_of(middle)
            and adjoint_update_bases(left, right)
        ):
            left = left @ MatrixFunction("sqrtm")(middle)
            right = left.H
            middle = identity(left.shape[1], dtype=left.dtype)
        return base, left, middle, right, a.weights[choice]

    updates = tuple((*_thin_update_parts(a.terms[i]), a.weights[i]) for i in choice)
    if (basis := _grouped_gram(updates)) is not None:
        return base, basis, identity(basis.shape[1], dtype=basis.dtype), basis.H, 1
    if all(middle.shape[0] == middle.shape[1] for _, middle, _, _ in updates):
        basis = block((tuple(left for left, _, _, _ in updates),))
        right = block(tuple((right,) for _, _, right, _ in updates))
        center = block_diag(*(_weighted_middle(middle, w) for _, middle, _, w in updates))
        return base, basis, center, right, 1
    # Rectangular middles can be absorbed on either side to use the narrower side.
    left, right = zip(
        *(lowrank_factors(u, _weighted_middle(m, w), v) for u, m, v, w in updates), strict=True
    )
    basis = block((left,))
    return (
        base,
        basis,
        identity(basis.shape[1], dtype=basis.dtype),
        block(tuple((p,) for p in right)),
        1,
    )


def adjoint_update_bases(left, right):
    """Whether the two update bases are adjoints, without conjugating array weights."""
    if isinstance(left, Selection) and isinstance(right, Selection):
        return (
            left.same_picks(right)
            and left.n == right.n
            and left.shape == right.shape[::-1]
            and (left.orientation in ("plain", "conjugate"))
            != (right.orientation in ("plain", "conjugate"))
        )
    if isinstance(left, Block) and isinstance(right, Block):
        return (
            len(left.rows) == len(right.rows[0])
            and len(left.rows[0]) == len(right.rows)
            and all(
                adjoint_update_bases(part, right.rows[j][i])
                for i, row in enumerate(left.rows)
                for j, part in enumerate(row)
            )
        )
    if any(
        isinstance(part, Sum) and any(hasattr(w, "dtype") for w in part.weights)
        for part in operators_in(left)
    ):
        return hermitian in implied(left.properties) and same(left, right)
    return adjoint_pair(left, right)


def lowrank_factors(left, middle, right):
    """Absorb C on the side that leaves the smaller inner dimension."""
    if int(left.shape[1]) < int(right.shape[0]):
        return left, middle @ right
    return left @ middle, right


def lowrank_core(base, left, right, weight, dtype):
    """The shared Woodbury and determinant core for A + w X Y."""
    projected = right @ lowrank_base_inverse(base) @ left
    core = identity(right.shape[0], dtype=dtype) + projected * weight
    if (
        positive_literal(weight)
        and adjoint_update_bases(left, right)
        and positive_definite in properties_of(base)
    ):
        return assume(core, positive_definite)
    return core


def shifted_product_lower_bound(a):
    """Bound ‖s I + w X₁ … Xₖ‖₂ from below by the length of its first column.

    Use only stored thin factors and vector intermediates. Apply the shift
    before measuring the column, since the two terms can cancel.
    """
    if not isinstance(a, Sum) or len(a.terms) != 2 or not int(a.shape[0]):
        return None
    for i in lowrank_terms(a):
        update = a.terms[i]
        if not isinstance(a.terms[1 - i], Identity) or not isinstance(update, Product):
            continue
        dtype = a.dtype
        if not all(
            isinstance(p, Dense) and p.dtype.kind in "fc" and p.dtype == dtype
            for p in update.factors
        ):
            continue
        *left, right = update.factors
        column = right.in_orientation(right.matrix)[:, 0]
        for part in reversed(left):
            column = part.matvec(column)
        scaled = weight_value(a.weights[i], dtype) * column
        shift = weight_value(a.weights[1 - i], dtype)
        return column_norm(kernels.concatenate((scaled[:1] + shift, scaled[1:])))
    return None


def gram_norm_sources(a):
    """Return small matrices with the same largest eigenvalue as I + w U Uᴴ.

    For positive w the two Gram spectra differ only in the multiplicity of
    one. A retained dense core therefore supplies a lower norm endpoint.
    """
    if not isinstance(a, Sum) or len(a.terms) != 2:
        return
    for i in lowrank_terms(a):
        base = lowrank_base(a, i)
        if not isinstance(base, Identity) or not positive_literal(a.weights[i]):
            continue
        _, left, middle, right, weight = weighted_lowrank_parts(a, i)
        if isinstance(middle, Identity) and adjoint_update_bases(left, right):
            left, right = lowrank_factors(left, middle, right)
            yield lowrank_core(base, left, right, weight, a.dtype)


def lowrank_gram_root(base, basis):
    """The positive semidefinite square root of Uᴴ A⁻¹ U."""
    gram = basis.H @ lowrank_base_inverse(base) @ basis
    return MatrixFunction("sqrtm")(assume(gram, positive_semidefinite))


def hermitian_update_core(base, basis, middle, weight, dtype, *, definite=True):
    """A shared core I + G¹ᐟ² C G¹ᐟ², valid even for singular G and C."""
    if isinstance(middle, Identity) and Weight(weight).is_real:
        left, right = lowrank_factors(basis, middle, basis.H)
        small = lowrank_core(base, left, right, weight, dtype)
    else:
        root = lowrank_gram_root(base, basis)
        small = identity(root.shape[0], dtype=dtype) + (root @ middle @ root) * weight
    return assume(small, positive_definite if definite else hermitian)


def positive_capacitance(base, basis, middle, right, weight):
    """One Hermitian capacitance expression for a positive definite middle factor."""
    if (
        not isinstance(middle, Identity)
        and literal_one(weight)
        and adjoint_update_bases(basis, right)
        and positive_definite in properties_of(base)
        and positive_definite in properties_of(middle)
        and not any(isinstance(part, (Sum, Kronecker)) for part in operators_in(middle))
    ):
        return assume(inv(middle) + right @ lowrank_base_inverse(base) @ basis, positive_definite)
    return None


def lowrank_base_inverse(base):
    # Keep composite diagonal weights symbolic when naming the core in a form request.
    # A single literal weight has a literal reciprocal, so it needs no instruction either.
    if isinstance(base, (Product, Kronecker, BlockDiagonal, Sum)) and diagonal_expression(base):
        inverse = computed_inverse(base)
        return inverse if isinstance(inverse, Sum) else Inverse(base)
    return inv(base)
