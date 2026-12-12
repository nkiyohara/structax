"""Factored forms that rules ask for, by name.

A factored form is a test on the structure of an operator, with names for its parts. A
reduction asks for an operator in a form; factorizations say which form they give.

    dense        a stored matrix
    solvable     a product, Kronecker product or direct sum of leaves that can be
                 solved with directly: diagonal, triangular, orthonormal, permutation
    eigen        A = X Λ X⁻¹          Λ diagonal: the spectrum, so f(A) = X f(Λ) X⁻¹
    schur        A = Q T Qᴴ           Q unitary, T triangular or real quasi-triangular
    hessenberg   A = Q H Qᴴ           Q unitary, H Hessenberg
    congruence   A = X D Xᴴ           D real diagonal, X solvable
    sqrt_factor  A = S Sᴴ             S solvable; a sampling map
    isometric    A = U C Vᴴ           U, V with orthonormal columns, C triangular or
                                      diagonal: QR, LQ and the SVD; any shape of A
    separated    Aₜ = X Mₜ Xᴴ  ∀ t    several operators reduced by the same X
    each(s)      ⊕ᵢ Aᵢ, each Aᵢ in s  the blocks of a MappedDirectSum, each in the form s
    blockwise    A = X B Xᴴ           X solvable, B a direct sum of blocks: one axis
                                      reduced, the rest left as a block per mode
    leaf         a single leaf        a sum of same-kind structured leaves, combined

`congruence` and `eigen` are different forms on purpose. A congruence shows inertia,
by Sylvester's law, so it decides definiteness and gives determinants. Only an `eigen`
form gives eigenvalues and matrix functions. A unitary X makes a form both.

A stronger form serves wherever a weaker one is asked for; `implied_by` says which.
It also holds the readings of an operator that several rules share, such as its low-rank terms.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import reduce
from math import prod, sqrt
from operator import itemgetter, matmul
from typing import Literal

import numpy as np

from ..backends import canonical_dtype
from ..errors import RuleDefinitionError
from ..fields import literal_one
from ..operators import (
    DFT,
    DST,
    Banded,
    Block,
    BlockDiagonal,
    Circulant,
    Dense,
    Diagonal,
    Identity,
    Inverse,
    Kronecker,
    Leaf,
    MappedDirectSum,
    MatrixFunction,
    Operator,
    Orthonormal,
    Permutation,
    Product,
    Selection,
    Sum,
    Toeplitz,
    Triangular,
    Zero,
    block,
    block_diag,
    identity,
    inv,
    kron,
    operators_in,
    same,
)
from ..operators.capabilities import is_directly_solvable, is_structured_block_bidiagonal
from ..properties import (
    Property,
    assume,
    hermitian,
    implied,
    positive_definite,
    positive_semidefinite,
    unitary,
)
from .core import properties_of


def _unrecognized(subject):
    return None


@dataclass(frozen=True)
class Factorization:
    """A retained form bound to its source, producer and validation scope."""

    form: "FactoredForm"
    source: object
    parts: tuple
    producer: object
    orientation: str = "plain"
    status: tuple = ()
    gauge: object = None
    operator: object = None


@dataclass(frozen=True)
class FactoredForm:
    """A named form. `parts(a)` returns the named parts of an operator of this form, and
    `None` for any other operator. Two forms are the same when their names and
    parameters agree. `parts` of a stronger form gives the parts of this one: a root S Sᴴ
    is the congruence (S, I). `part_names` say what each part is, aligned with `parts`,
    so that `explain` can call a part 'the basis of K' instead of giving its position.
    The last name repeats for the remaining parts of a variable-length family."""

    name: str = field(default="", compare=False)
    parts: Callable[..., tuple[Operator, ...] | None] = field(default=_unrecognized, compare=False)
    id: str = field(default="", kw_only=True)
    version: int = field(default=1, kw_only=True)
    weakens_to: tuple["FactoredForm", ...] = field(default=(), kw_only=True, compare=False)
    element: "FactoredForm | None" = None
    part_names: tuple[str, ...] = field(default=(), compare=False, kw_only=True)
    description: str = field(default="", compare=False, kw_only=True)

    def __post_init__(self):
        if not self.id and self.name:
            object.__setattr__(self, "id", f"structax.{self.name.replace(' ', '_')}")
        if "." not in self.id or not all(self.id.split(".")):
            raise RuleDefinitionError("Expected a namespaced form ID")
        if type(self.version) is not int or self.version < 1:
            raise RuleDefinitionError("Expected a positive form version")
        if not self.name:
            object.__setattr__(self, "name", self.id.rsplit(".", 1)[1])
        if not self.description:
            object.__setattr__(self, "description", f"the {self.name.replace('_', ' ')} form")

    def of(self, source):
        return FormRequest(source, self)


def each(shape: FactoredForm) -> FactoredForm:
    """A mapped direct sum whose blocks all have the requested form.

    One map builds a shared form for all queries that need it."""

    def parts(operator):
        if isinstance(operator, MappedDirectSum) and shape.parts(operator.bind_block()) is not None:
            return (operator,)
        return None

    return FactoredForm(
        f"each({shape.name})",
        parts,
        element=shape,
        part_names=("blocks",),
        description=f"a blockwise factorization with {shape.description} on each block",
    )


@dataclass(frozen=True)
class FormRequest:
    """A request for operators equal to `operators`, in `shape`. One operator, or
    several to be reduced jointly, or another request: FormRequest(FormRequest(a, leaf), s) asks
    for the s-form of the operator that a's leaf form gives, so a form can be reached
    through an equal operator computed first."""

    operators: "Operator | tuple[Operator, ...] | FormRequest"
    shape: FactoredForm


def structured_block_bidiagonal(a):
    return is_structured_block_bidiagonal(a)


def _solvable(a: Operator) -> tuple[Operator, ...] | None:
    if _square(a) and unitary in implied(a.properties):
        return (a,)
    if is_directly_solvable(a):
        return (a,)
    if isinstance(a, MappedDirectSum) and _solvable(a.bind_block()):
        return (a,)
    if isinstance(a, BlockDiagonal) and all(_solvable(part) for part in a.blocks):
        return (a,)
    if isinstance(a, (Kronecker, Product)) and all(_solvable(part) for part in a.factors):
        return (a,)
    if isinstance(a, Inverse) and _solvable(a.operand):
        return (a,)
    return None


def _eigen(a: Operator) -> tuple[Operator, ...] | None:
    if isinstance(a, (Diagonal, Identity)):
        return identity(a.shape[0], dtype=a.dtype), a
    for basis, diagonal, right in _sandwiches(a):
        if _square(basis) and same(inv(basis), right):
            return basis, diagonal
    return None


# Readings of an operator that several rules share.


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


def _positive_literal(w):
    return type(w) in (int, float, complex) and w.imag == 0 and 0 < w.real < float("inf")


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
    return type(term), term.shape, term.dtype, term.properties, structure, _positive_literal(weight)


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
        if not (_positive_literal(weight) and adjoint_update_bases(left, right)):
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
        _positive_literal(weight)
        and adjoint_update_bases(left, right)
        and positive_definite in properties_of(base)
    ):
        return assume(core, positive_definite)
    return core


def gram_norm_sources(a):
    """Return small matrices with the same largest eigenvalue as I + w U Uᴴ.

    For positive w the two Gram spectra differ only in the multiplicity of
    one. A retained dense core therefore supplies a lower norm endpoint.
    """
    if not isinstance(a, Sum) or len(a.terms) != 2:
        return
    for i in lowrank_terms(a):
        base = lowrank_base(a, i)
        if not isinstance(base, Identity) or not _positive_literal(a.weights[i]):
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
    if (
        isinstance(middle, Identity)
        and canonical_dtype(weight if hasattr(weight, "dtype") else type(weight)).kind != "c"
    ):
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
    if isinstance(base, (Product, Kronecker, BlockDiagonal, Sum)) and diagonal_expression(base):
        return Inverse(base)
    return inv(base)


def diagonal_expression(a):
    """Whether the operator is built entirely from diagonal factors."""
    if isinstance(a, (Diagonal, Identity)):
        return True
    if isinstance(a, Inverse):
        return diagonal_expression(a.operand)
    if isinstance(a, Sum):
        return all(diagonal_expression(part) for part in a.terms)
    if isinstance(a, (Product, Kronecker, BlockDiagonal)):
        parts = a.blocks if isinstance(a, BlockDiagonal) else a.factors
        return all(diagonal_expression(part) for part in parts)
    return False


def positive_literal_weights(a: Sum) -> bool:
    """Whether every weight of the sum is a positive real number written in the
    expression, so that the sign is known from structure."""
    return all(map(_positive_literal, a.weights))


def unit_block(a: Block) -> Literal["lower", "upper"] | None:
    """Whether a 2×2 block matrix is [[I, 0], [C, I]] or [[I, B], [0, I]]."""
    if len(a.rows) != 2 or len(a.rows[0]) != 2:
        return None
    (first, upper), (lower, last) = a.rows
    if isinstance(first, Identity) and isinstance(last, Identity):
        if isinstance(upper, Zero):
            return "lower"
        if isinstance(lower, Zero):
            return "upper"
    return None


def adjoint_pair(left, right):
    if same(left.H, right):
        return True
    dtype = left.dtype
    real = dtype is None or dtype == "real" or not isinstance(dtype, str) and dtype.kind != "c"
    return real and same(left.T, right)


def congruent_product(a: Operator) -> tuple[Operator, Operator] | None:
    """The matching outer factors X and the middle M of a product X M Xᴴ."""
    if not isinstance(a, Product):
        return None
    factors = a.factors
    count = 0
    while count < len(factors) // 2 and adjoint_pair(factors[count], factors[-1 - count]):
        count += 1
    if not count:
        return None
    basis = reduce(matmul, factors[:count])
    middle = factors[count : len(factors) - count]
    return basis, reduce(matmul, middle) if middle else identity(basis.shape[1], dtype=basis.dtype)


def gram_factor(a):
    """X when `a` is X Xᴴ or Xᴴ X, None otherwise."""
    parts = congruent_product(a)
    return parts[0] if parts is not None and isinstance(parts[1], Identity) else None


def _congruence(a: Operator) -> tuple[Operator, ...] | None:
    if isinstance(a, (Diagonal, Identity)):
        return identity(a.shape[0], dtype=a.dtype), a
    parts = congruent_product(a)
    if parts:
        basis, middle = parts
        if _square(basis) and _solvable(basis) and isinstance(middle, (Diagonal, Identity)):
            return parts
    return None


def _blockwise(a: Operator) -> tuple[Operator, ...] | None:
    if isinstance(a, (BlockDiagonal, MappedDirectSum)):
        return (identity(a.shape[0], dtype=a.dtype), a) if _square(a) else None
    parts = congruent_product(a)
    if parts is not None:
        basis, blocks = parts
        if (
            isinstance(blocks, (BlockDiagonal, MappedDirectSum))
            and _square(basis)
            and _solvable(basis)
        ):
            return parts
    return None


def _root(a: Operator) -> tuple[Operator, ...] | None:
    parts = _congruence(a)
    return (parts[0],) if parts and isinstance(parts[1], Identity) else None


def _dense(a: Operator) -> tuple[Operator, ...] | None:
    return (a,) if isinstance(a, Dense) else None


# The dense cores carry the structure computed by their factorization. The
# promise includes the transposed form, so it survives transposition and adjoints.
hessenberg_band = Property("Hessenberg")
schur_blocks = Property("real Schur blocks", (hessenberg_band,))


def _unitary_reduction(a, band):
    def is_core(part):
        return isinstance(part, Triangular) or (
            isinstance(part, Dense) and band in implied(part.properties)
        )

    if is_core(a) and _square(a):
        return identity(a.shape[0], dtype=a.dtype), a
    if isinstance(a, Product) and len(a.factors) == 3:
        basis, core, right = a.factors
        if isinstance(basis, Orthonormal) and _square(basis) and is_core(core):
            if adjoint_pair(basis, right):
                return basis, core
    return None


dense = FactoredForm("dense", _dense, description="a dense matrix", part_names=("matrix",))
working_dense = FactoredForm(
    "dense in working precision",
    lambda a: (a,) if isinstance(a, Dense) and a.dtype.kind in "fc" else None,
    part_names=dense.part_names,
)


def stored_matrix(a: Operator) -> tuple[FormRequest, ...]:
    """A request for `a` as a stored matrix. A `Dense` meets it as it is; anything else
    is formed, within `Limits.max_dense_entries`."""
    dtype = a.dtype
    shape = (
        working_dense
        if not isinstance(a, Dense) and isinstance(dtype, np.dtype) and dtype.kind in "iu"
        else dense
    )
    return (FormRequest(a, shape),)


diagonal = FactoredForm(
    "diagonal",
    lambda a: (a,) if isinstance(a, (Diagonal, Identity)) else None,
    description="a diagonal matrix",
    part_names=("diagonal",),
)
leaf = FactoredForm(
    "leaf",
    lambda a: (a,) if isinstance(a, Leaf) else None,
    description="a stored operator",
    part_names=("combination",),
)
solvable = FactoredForm(
    "solvable", _solvable, description="a solvable factorization", part_names=("factorization",)
)
eigen = FactoredForm(
    "eigen", _eigen, description="an eigendecomposition", part_names=("eigenvectors", "eigenvalues")
)
schur = FactoredForm(
    "schur",
    lambda a: _unitary_reduction(a, schur_blocks),
    description="a Schur decomposition",
    part_names=("basis", "Schur core"),
)
hessenberg = FactoredForm(
    "hessenberg",
    lambda a: _unitary_reduction(a, hessenberg_band),
    description="a Hessenberg decomposition",
    part_names=("basis", "Hessenberg core"),
)
congruence = FactoredForm(
    "congruence",
    _congruence,
    description="a congruence factorization",
    part_names=("basis", "diagonal factor"),
)
sqrt_factor = FactoredForm(
    "sqrt_factor", _root, description="a square-root factor", part_names=("square-root factor",)
)
qr_sqrt_factor = FactoredForm(
    "QR square-root factor",
    _root,
    description="a QR square-root factor",
    part_names=("square-root factor",),
)
blockwise = FactoredForm(
    "blockwise", _blockwise, description="a blockwise decomposition", part_names=("basis", "blocks")
)


def homogeneous_leaf_sum(a):
    if not isinstance(a, Sum):
        return False
    parts = tuple(part for part in a.terms if not isinstance(part, Identity))
    if parts and all(isinstance(part, (Diagonal, Banded)) for part in parts):
        return True
    return (
        bool(parts)
        and isinstance(parts[0], (Toeplitz, Circulant, Diagonal, Banded))
        and all(type(part) is type(parts[0]) for part in parts[1:])
    )


def _isometric(a: Operator) -> tuple[Operator, ...] | None:
    """`(U, C, V)` when `a` is `U C Vᴴ` with orthonormal columns in U and V and C
    triangular or diagonal. A Kronecker product or direct sum combines these parts."""
    if isinstance(a, Zero) or not min(map(int, a.shape)):
        m, n = a.shape
        return Zero((m, 0), a.dtype), identity(0, dtype=a.dtype), Zero((n, 0), a.dtype)
    if isinstance(a, (Kronecker, BlockDiagonal)):
        parts = a.factors if isinstance(a, Kronecker) else a.blocks
        axes = tuple(_isometric(part) for part in parts)
        if any(axis is None for axis in axes):
            return None
        combine = kron if isinstance(a, Kronecker) else block_diag
        return tuple(combine(*parts) for parts in zip(*axes, strict=True))
    if isinstance(a, (DFT, Permutation, DST)):
        unit = identity(a.shape[0], dtype=a.dtype)
        return a, unit, unit
    if isinstance(a, Orthonormal):
        unit = identity(min(a.shape, key=int), dtype=a.dtype)
        return (a, unit, unit) if int(a.shape[0]) >= int(a.shape[1]) else (unit, unit, a.H)
    factors = a.factors if isinstance(a, Product) else (a,)
    centers = [
        (i, p) for i, p in enumerate(factors) if isinstance(p, (Diagonal, Triangular, Identity))
    ]
    if len(centers) != 1:
        return None
    i, core = centers[0]
    if i > 1 or len(factors) - 1 - i > 1:
        return None
    left = factors[0] if i else identity(core.shape[0])
    right = factors[-1].H if i + 1 < len(factors) else identity(core.shape[1])

    def is_basis(p):
        return (
            isinstance(p, Identity)
            or unitary in properties_of(p)
            or isinstance(p, Orthonormal)
            and (p.orientation in ("plain", "conjugate") or _square(p))
        )

    return (left, core, right) if is_basis(left) and is_basis(right) else None


isometric = FactoredForm(
    "isometric",
    _isometric,
    description="an isometric decomposition",
    part_names=("left basis", "core", "right basis"),
)


def implied_by(shape: FactoredForm, a: Operator) -> tuple[FactoredForm, ...]:
    """The forms of `a` that are also of form `shape`: for `solvable`, a `congruence`
    or an `eigen` form; for `congruence`, a `sqrt_factor`, and an `eigen` form when `a` is
    Hermitian, whose eigenvector basis is unitary."""
    if shape == solvable:
        return congruence, eigen
    if shape == congruence:
        return (sqrt_factor, eigen) if hermitian in properties_of(a) else (sqrt_factor, diagonal)
    if shape == eigen:
        return (diagonal,)
    return ()


def identity_weight(a):
    if isinstance(a, Identity):
        return 1
    if isinstance(a, Sum) and len(a.terms) == 1 and isinstance(a.terms[0], Identity):
        return a.weights[0]
    return None


def _separated(operators: tuple[Operator, ...]) -> tuple[Operator, ...] | None:
    if not isinstance(operators, tuple) or len(operators) < 2:
        return None
    parts = tuple(_congruence(operator) for operator in operators)
    if not parts or any(part is None for part in parts):
        return None
    basis = parts[0][0]
    if not all(same(part[0], basis) for part in parts):
        return None
    return basis, *(part[1] for part in parts)


# The last part name repeats for every diagonal in this variable-length family.
separated = FactoredForm(
    "separated",
    _separated,
    description="a common eigenbasis",
    part_names=("common basis", "diagonal factor"),
)


def _square(a):
    return int(a.shape[0]) == int(a.shape[1])


def _sandwiches(a):
    if isinstance(a, Product):
        for index, middle in enumerate(a.factors[1:-1], start=1):
            if isinstance(middle, Diagonal):
                yield (
                    reduce(matmul, a.factors[:index]),
                    middle,
                    reduce(matmul, a.factors[index + 1 :]),
                )
