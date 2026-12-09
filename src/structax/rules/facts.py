"""Properties that follow from structure. A fact never looks at values."""

from ..backends import canonical_dtype
from ..operators import (
    DFT,
    DST,
    Applied,
    BlockDiagonal,
    Circulant,
    Diagonal,
    Factored,
    Identity,
    Inverse,
    Kronecker,
    MappedDirectSum,
    Operator,
    Orthonormal,
    Permutation,
    PositiveScalar,
    Product,
    Sum,
    Toeplitz,
)
from ..operators.expressions import is_real
from ..properties import (
    full_column_rank,
    full_row_rank,
    hermitian,
    invertible,
    isometry,
    normal,
    positive_definite,
    positive_semidefinite,
    symmetric,
    unitary,
)
from .core import Rule, fact
from .shapes import congruent_product, gram_factor


@fact(positive_definite, unitary, proof="Structax.Algebra.identity_properties")
def identity_is_positive_definite(a: Identity) -> tuple[Operator, ...]:
    """The identity is positive definite and unitary."""
    return ()


@fact(
    isometry,
    where=lambda a: a.orientation in ("plain", "conjugate") or int(a.shape[0]) == int(a.shape[1]),
    proof="Structax.Algebra.orthonormal_isometry",
)
def orthonormal_is_isometry(a: Orthonormal) -> tuple[Operator, ...]:
    """A matrix with orthonormal columns is an isometry."""
    return ()


@fact(
    unitary,
    where=lambda a: a.shape[0] == a.shape[1],
    proof="Structax.Algebra.unitary_of_orthonormal_square",
)
def unitary_leaf(a: Orthonormal | Permutation) -> tuple[Operator, ...]:
    """A square matrix with orthonormal columns, and every permutation, is unitary."""
    return ()


@fact(unitary, when=unitary, proof="Structax.Algebra.unitary_mul")
def unitary_product(a: Product) -> tuple[Operator, ...]:
    """A product of unitary matrices is unitary."""
    return a.factors


@fact(
    invertible,
    when=invertible,
    where=lambda a: all(p.shape[0] == p.shape[1] for p in a.factors),
    proof="Structax.Algebra.invertible_mul",
)
def invertible_product(a: Product) -> tuple[Operator, ...]:
    """A product of square invertible matrices is invertible."""
    return a.factors


@fact(
    positive_semidefinite,
    where=lambda a: gram_factor(a) is not None,
    proof="Structax.Algebra.mul_conjTranspose_posSemidef",
)
def gram_is_positive_semidefinite(a: Product) -> tuple[Operator, ...]:
    """X Xᴴ is positive semidefinite."""
    return ()


@fact(
    hermitian,
    when=hermitian,
    where=lambda a: congruent_product(a) is not None,
    proof="Structax.Algebra.hermitian_congruence",
)
def hermitian_congruence(a: Product) -> tuple[Operator, ...]:
    """X A Xᴴ is Hermitian when A is."""
    _, middle = congruent_product(a)
    return (middle,)


@fact(
    positive_semidefinite,
    when=positive_semidefinite,
    where=lambda a: congruent_product(a) is not None,
    proof="Structax.Algebra.posSemidef_congruence",
)
def positive_semidefinite_congruence(a: Product) -> tuple[Operator, ...]:
    """X D Xᴴ is positive semidefinite when D is. For real X, X D Xᵀ is the same operator."""
    _, middle = congruent_product(a)
    return (middle,)


def _parts(a: Kronecker | BlockDiagonal) -> tuple[Operator, ...]:
    return a.factors if isinstance(a, Kronecker) else a.blocks


through_products = tuple(
    Rule(
        kind="fact",
        name=f"{p.name}_through_products",
        proof=f"Structax.Algebra.{p.name}_through_products",
        statement=f"A ⊗ B and A ⊕ B are {p.name.replace('_', ' ')} when A and B are.",
        body=_parts,
        implies=(p,),
        when=p,
    )
    for p in (normal, hermitian, invertible, unitary, positive_definite, positive_semidefinite)
)


def positive_weights(a: Sum) -> bool:
    """Whether weights are positive literals or carry a checked scalar promise."""
    return all(
        isinstance(w, PositiveScalar)
        or (type(w) in (int, float, complex) and w.imag == 0 and 0 < w.real < float("inf"))
        for w in a.weights
    )


def real_weights(a: Sum) -> bool:
    """Whether every weight is real by its dtype."""
    return all(
        canonical_dtype(w if hasattr(w, "dtype") else type(w)).kind != "c" for w in a.weights
    )


@fact(hermitian, when=hermitian, where=real_weights, proof="Structax.Algebra.hermitian_sum")
def hermitian_sum(a: Sum) -> tuple[Operator, ...]:
    """A real combination of Hermitian operators is Hermitian."""
    return a.terms


@fact(
    positive_semidefinite,
    when=positive_semidefinite,
    where=positive_weights,
    proof="Structax.Algebra.posSemidef_weighted_sum",
)
def positive_semidefinite_sum(a: Sum) -> tuple[Operator, ...]:
    """A sum with positive weights is positive semidefinite when every term is."""
    return a.terms


@fact(
    positive_definite,
    when=positive_semidefinite,
    some=positive_definite,
    where=positive_weights,
    proof="Structax.Algebra.posDef_weighted_sum",
)
def positive_definite_sum(a: Sum) -> tuple[Operator, ...]:
    """A sum with positive weights is positive definite when every term is
    positive semidefinite and at least one is positive definite."""
    return a.terms


@fact(positive_definite, when=positive_definite, proof="Structax.Algebra.inverse_posDef")
def inverse_is_positive_definite(a: Inverse) -> tuple[Operator, ...]:
    """A⁻¹ is positive definite when A is."""
    return (a.operand,)


factored_as_original = tuple(
    Rule(
        kind="fact",
        name=f"factored_{p.name}",
        proof="Structax.Algebra.factored_properties",
        statement=f"A factored operator is {p.name.replace('_', ' ')} when its original is.",
        body=lambda a: (a.operator,),
        implies=(p,),
        when=p,
        where=lambda a: isinstance(a, Factored),
    )
    for p in (hermitian, invertible, positive_definite, positive_semidefinite)
)


@fact(unitary, symmetric, proof="Structax.Structured.fourier_unitary_symmetric")
def fourier_properties(a: DFT) -> tuple[Operator, ...]:
    """The discrete DFT transform is unitary and symmetric."""
    return ()


@fact(unitary, symmetric, hermitian, proof="Structax.Structured.sine_unitary_symmetric")
def sine_properties(a: DST) -> tuple[Operator, ...]:
    """The discrete sine transform DST-I is real, orthogonal and symmetric, so it is unitary
    and Hermitian."""
    return ()


@fact(normal, proof="Structax.Structured.circulant_normal")
def circulant_normal(a: Circulant) -> tuple[Operator, ...]:
    """A circulant is normal: the DFT transform diagonalizes it."""
    return ()


@fact(
    symmetric,
    hermitian,
    where=lambda a: a.row is None and a.dtype.kind != "c",
    proof="Structax.Structured.toeplitz_hermitian",
)
def implicit_toeplitz_hermitian(a: Toeplitz) -> tuple[Operator, ...]:
    """A real Toeplitz matrix given without a row mirrors its column above the diagonal, so it is
    symmetric and Hermitian."""
    return ()


def _stack_block(a: MappedDirectSum) -> tuple[Operator, ...]:
    return (a.bind_block(),)


stack_facts = tuple(
    Rule(
        kind="fact",
        name=f"{p.name}_stack",
        statement=f"A stack of blocks is {p.name.replace('_', ' ')} when its blocks are.",
        body=_stack_block,
        implies=(p,),
        when=p,
        proof="Structax.Structured.stack_property",
    )
    for p in (
        hermitian,
        symmetric,
        normal,
        isometry,
        full_column_rank,
        full_row_rank,
        invertible,
        unitary,
        positive_definite,
        positive_semidefinite,
    )
)


@fact(normal, proof="Structax.Spectral.diagonal_normal")
def diagonal_normal(a: Diagonal) -> tuple[Operator, ...]:
    """A diagonal matrix is normal."""
    return ()


@fact(hermitian, where=lambda a: a.dtype.kind != "c", proof="Structax.Spectral.diagonal_hermitian")
def real_diagonal_hermitian(a: Diagonal) -> tuple[Operator, ...]:
    """A real diagonal matrix is Hermitian."""
    return ()


@fact(normal, when=normal, proof="Structax.Functions.normal")
def normal_function(a: Applied) -> tuple[Operator, ...]:
    """A function of a normal matrix is normal in the same unitary basis."""
    return (a.operand,)


def _positive_function_kind(a, domain):
    from ..functions.matrix_functions.scalar import coshm, inv_sqrtm

    if domain == "hermitian":
        return a.function.name == "exp" or a.function is coshm
    return a.function.name in ("power", "sqrt") or a.function is inv_sqrtm


@fact(
    positive_definite,
    when=hermitian,
    where=lambda a: _positive_function_kind(a, "hermitian"),
    proof="Structax.Algebra.positive_function",
)
def positive_hermitian_function(a: Applied) -> tuple[Operator, ...]:
    """Exponential and hyperbolic cosine are strictly positive on the real spectrum."""
    return (a.operand,)


@fact(
    positive_definite,
    when=positive_definite,
    where=lambda a: _positive_function_kind(a, "positive"),
    proof="Structax.Algebra.positive_function",
)
def positive_definite_function(a: Applied) -> tuple[Operator, ...]:
    """Real powers and square roots preserve a strictly positive spectrum."""
    return (a.operand,)


@fact(
    positive_semidefinite,
    when=positive_semidefinite,
    where=lambda a: a.function.name == "sqrt",
    proof="Structax.Algebra.nonnegative_function",
)
def positive_semidefinite_sqrt(a: Applied) -> tuple[Operator, ...]:
    """Square roots preserve a nonnegative spectrum."""
    return (a.operand,)


@fact(
    hermitian,
    when=symmetric,
    where=lambda a: is_real(a.dtype),
    proof="Structax.Algebra.real_hermitian_iff_symmetric",
)
def real_symmetric_is_hermitian(a: Operator) -> tuple[Operator, ...]:
    """A real symmetric matrix equals its conjugate transpose."""
    return (a,)


@fact(
    symmetric,
    when=hermitian,
    where=lambda a: is_real(a.dtype),
    proof="Structax.Algebra.real_hermitian_iff_symmetric",
)
def real_hermitian_is_symmetric(a: Operator) -> tuple[Operator, ...]:
    """A real Hermitian matrix equals its transpose."""
    return (a,)


rules = (
    real_symmetric_is_hermitian,
    real_hermitian_is_symmetric,
    positive_hermitian_function,
    positive_definite_function,
    positive_semidefinite_sqrt,
    diagonal_normal,
    real_diagonal_hermitian,
    normal_function,
    *stack_facts,
    implicit_toeplitz_hermitian,
    fourier_properties,
    sine_properties,
    circulant_normal,
    identity_is_positive_definite,
    orthonormal_is_isometry,
    unitary_leaf,
    unitary_product,
    invertible_product,
    gram_is_positive_semidefinite,
    positive_semidefinite_congruence,
    hermitian_congruence,
    positive_semidefinite_sum,
    *through_products,
    *factored_as_original,
    hermitian_sum,
    positive_definite_sum,
    inverse_is_positive_definite,
)

pending = ()
