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
Shared low-rank update decompositions live in `structax.calculus.update_parts`.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import reduce
from operator import matmul
from typing import Literal

import numpy as np

from ..errors import RuleDefinitionError
from ..ir.trace import current
from ..operators import (
    Block,
    BlockDiagonal,
    Dense,
    Diagonal,
    Factored,
    Identity,
    Inverse,
    Kronecker,
    Leaf,
    MappedDirectSum,
    Operator,
    PositiveScalar,
    Product,
    Sum,
    Zero,
    block_diag,
    identity,
    inv,
    kron,
    same,
)
from ..operators.capabilities import is_directly_solvable, is_structured_block_bidiagonal
from ..properties import (
    Property,
    hermitian,
    implied,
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
    if isinstance(a, Block) and unit_block(a) is not None:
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


def positive_literal(w):
    return type(w) in (int, float, complex) and w.imag == 0 and 0 < w.real < float("inf")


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
    return all(map(positive_literal, a.weights))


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
        return part.triangular_storage is not None or (
            isinstance(part, Dense) and band in implied(part.properties)
        )

    if is_core(a) and _square(a):
        return identity(a.shape[0], dtype=a.dtype), a
    if isinstance(a, Product) and len(a.factors) == 3:
        basis, core, right = a.factors
        if basis.basis_storage is not None and _square(basis) and is_core(core):
            if adjoint_pair(basis, right):
                return basis, core
    return None


dense = FactoredForm("dense", _dense, description="a dense matrix", part_names=("matrix",))
working_dense = FactoredForm(
    "dense in working precision",
    lambda a: (a,) if isinstance(a, Dense) and a.dtype.kind in "fc" else None,
    part_names=dense.part_names,
)


normal_matrix = FactoredForm("normal matrix", _dense, part_names=dense.part_names)


def stored_design(a):
    """The tall stored X in Xᴴ X, including square designs."""
    factor = gram_factor(a)
    if isinstance(factor, Dense) and int(factor.shape[1]) >= int(factor.shape[0]):
        return factor.H
    return None


def unsquared() -> bool:
    """Only request normal-equation alternatives in the opt-in stability tier."""
    try:
        return current().limits.stability == "unsquared"
    except LookupError:
        # A standalone form request has the default stability policy.
        return False


def _normal_equation(a):
    if isinstance(a, Product):
        return stored_design(a) is not None
    if isinstance(a, Sum) and len(a.terms) == 2:
        return any(
            stored_design(t) is not None and diagonal_expression(a.terms[1 - i])
            for i, t in enumerate(a.terms)
        )
    return False


def stored_matrix(a: Operator) -> tuple[FormRequest, ...]:
    """A request for `a` as a stored matrix. A `Dense` meets it as it is; anything else
    is formed, within `Limits.max_dense_entries`."""
    if unsquared() and _normal_equation(a):
        return (normal_matrix.of(a),)
    return entry_request(a)


def entry_request(a: Operator) -> tuple[FormRequest, ...]:
    """Request entries with integer inputs promoted before contraction."""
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


def _isometric(a: Operator) -> tuple[Operator, ...] | None:
    """`(U, C, V)` when `a` is `U C Vᴴ` with orthonormal columns in U and V and C
    triangular or diagonal. A Kronecker product or direct sum combines these parts."""
    if isinstance(a, Factored) and isinstance(a.operator, Block):
        return _isometric(a.factorization)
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
    if a.basis_storage is not None:
        unit = identity(min(a.shape, key=int), dtype=a.dtype)
        return (a, unit, unit) if int(a.shape[0]) >= int(a.shape[1]) else (unit, unit, a.H)
    factors = a.factors if isinstance(a, Product) else (a,)
    centers = [
        (i, p)
        for i, p in enumerate(factors)
        if isinstance(p, (Diagonal, Identity)) or p.triangular_storage is not None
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
            or p.basis_storage is not None
            and p.intrinsic_isometry
        )

    return (left, core, right) if is_basis(left) and is_basis(right) else None


isometric = FactoredForm(
    "isometric",
    _isometric,
    description="an isometric decomposition",
    part_names=("left basis", "core", "right basis"),
)


def positive_diagonal_update(a):
    """Signs sufficient to try a diagonal-plus-Gram QR without an explicit method."""
    return (
        isinstance(a, Sum)
        and len(a.terms) == 2
        and all(isinstance(w, PositiveScalar) or positive_literal(w) for w in a.weights)
        and any(
            isinstance(t, (Diagonal, Identity)) and positive_semidefinite in properties_of(t)
            for t in a.terms
        )
    )


def implied_by(shape: FactoredForm, a: Operator) -> tuple[FactoredForm, ...]:
    """The forms of `a` that are also of form `shape`: for `solvable`, a `congruence`
    or an `eigen` form; for `congruence`, a `sqrt_factor`, and an `eigen` form when `a` is
    Hermitian, whose eigenvector basis is unitary."""
    if shape == solvable:
        return congruence, eigen
    if shape == congruence:
        return (sqrt_factor, eigen) if hermitian in properties_of(a) else (sqrt_factor, diagonal)
    if shape == sqrt_factor and unsquared():
        # An explicit QR request may check signs at runtime. An automatic
        # factorization must also work for signed updates whose sum is PD.
        if stored_design(a) is not None:
            return (qr_sqrt_factor,)
        if positive_diagonal_update(a):
            return (qr_sqrt_factor,)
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
    first = _congruence(operators[0])
    if first is None:
        return None
    basis, diagonal = first
    diagonals = [diagonal]
    for operator in operators[1:]:
        part = _congruence(operator)
        if part is None or not same(part[0], basis):
            return None
        diagonals.append(part[1])
    return basis, *diagonals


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


CHECKPOINT_FORMS = (
    dense,
    working_dense,
    normal_matrix,
    diagonal,
    leaf,
    solvable,
    eigen,
    schur,
    hessenberg,
    congruence,
    sqrt_factor,
    qr_sqrt_factor,
    blockwise,
    isometric,
    separated,
)


def entry_template(form, a, resolve_dtype, repeats):
    """Construct a symbolic entry representation without allocating its values."""
    from ..ir import Value
    from ..queries import diagonal as diagonal_query
    from ..queries import working_precision

    size, dtype = diagonal_query(a).output_spec(frozenset())
    leaf = Diagonal if form == diagonal else Dense
    if form == working_dense:
        dtype = working_precision(a)
    entries = Value(a.shape if leaf is Dense else size, resolve_dtype(dtype), repeats=repeats)
    return leaf(entries, properties=a.properties)


def in_entry_template(result, template, producer):
    from dataclasses import replace

    from .. import kernels
    from .forwarding import as_original

    if result.shape != template.shape:
        raise ValueError(f"{producer} returned shape {result.shape}; expected {template.shape}")
    if isinstance(result, Identity) and isinstance(template, Diagonal):
        return replace(template, values=kernels.ones(template.values.shape, dtype=template.dtype))
    if not isinstance(result, type(template)):
        raise ValueError(f"{producer} must return an operator in its declared form")
    field_name = "matrix" if isinstance(template, Dense) else "values"
    entries = getattr(result, field_name)
    if result.orientation != template.orientation:
        entries = template.in_orientation(result.in_orientation(entries))
    return replace(template, **{field_name: as_original(entries, template.dtype)})
