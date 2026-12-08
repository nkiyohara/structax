"""Linear maps, written as expressions.

An `Operator` is an expression for a linear map from 𝔽ⁿ to 𝔽ᵐ, real or complex. It is
the only vocabulary Structax has for matrices: what you write, what a rule matches, and
what a factorization returns are all operators. A Cholesky factorization is the
operator `triangular(L) @ triangular(L).H`, not an object of another kind.

Each kind of operator defines its `shape`, where it has one its `matvec`, and a bound on its norm.
Everything else that is known about it is a rule in `structax.rules`.

Arrays are the leaves of an operator and everything else is static. The static part is
the *structure*: plans are made from it alone and reused for new values.

Normal form
-----------
The functions and operators below build expressions in a normal form, so that rules
match mathematics and not spelling. Every step is a simplification that always
applies and never needs a choice:

- sums, products, Kronecker products and direct sums are flat;
- a sum holds one scalar weight for each term, so `A - 2 * B` is one sum of two terms;
- zeros drop out of sums and identities out of products when that leaves the dtype unchanged;
  `inv` of an identity is it;
- `.H` and `.T` go down to the leaves, where they become the leaf's `orientation`;
  no matrix entry is touched, though `.H` conjugates a complex weight; `A.H` is `A` for a
  Hermitian `A`;
- `inv(inv(A))` is `A`; `inv(A B)` is `inv(B) inv(A)` when the factors are square,
  and `inv` passes through Kronecker products, direct sums and scalars in the same way;
- `inv(Q)` is `Q.H` for a unitary `Q`, and `Q.H @ Q` is the identity when the columns
  of `Q` are orthonormal; `Q @ Q.H` is the identity only for a square `Q`;
- an untruncated pseudoinverse is its own inverse operation; an isometry's
  pseudoinverse is its adjoint, and transposition goes through a pseudoinverse;
- a subexpression with a promise of its own is kept as a unit, so the promise is never
  spread over, or lost from, its parts;
- `inv` passes through a direct_sum as through any direct sum, and `.H` and `.T` apply to
  its blocks; the blocks are put in normal form when they are rebuilt;
- declared properties are a field of the operator, not a wrapper around it;
- an identity without a dtype, alone or inside a part without a dtype, takes the dtype
  of the operator it is part of.

Rewrites that involve a choice, such as pulling out a common factor or multiplying
Kronecker products together, are not part of the normal form. They are rules.

Building an expression never touches array values, apart from arithmetic on scalar weights.
"""

from dataclasses import dataclass, replace
from numbers import Integral

from ..backends import working_dtype
from ..fields import static
from .base import Entrywise, Leaf, Operator, Orientation, bounded, same
from .builders import (
    axis_permutation,
    banded,
    block,
    block_diag,
    circulant,
    coefficient,
    cosine,
    dense,
    diag,
    direct_sum,
    exp,
    fourier,
    hadamard,
    hankel,
    identity,
    identity_like,
    inv,
    inverse_operand,
    kron,
    kron_sum,
    linear,
    log,
    low_rank,
    null_space,
    orth_complement,
    orthonormal,
    permutation,
    pinv,
    power,
    product,
    reflective_tridiagonal,
    select,
    sine,
    sparse,
    sqrt,
    toeplitz,
    triangular,
    tridiagonal_toeplitz,
)
from .differential import hessian, jacobian
from .expressions import (
    Applied,
    Block,
    BlockDiagonal,
    Component,
    Factored,
    FixedExpression,
    FunctionVariation,
    Hadamard,
    Inverse,
    Kronecker,
    MatrixFunction,
    NullSpace,
    Product,
    Pseudoinverse,
    Stack,
    Sum,
    operators_in,
    selected_kronecker_positions,
    split_block_inputs,
)
from .helpers import Array, DType, transposed_properties
from .leaves import (
    AxisPermutation,
    Banded,
    BandedLU,
    Circulant,
    Cosine,
    Dense,
    Diagonal,
    Fourier,
    Identity,
    Linear,
    Orthonormal,
    Permutation,
    ReflectiveTridiagonal,
    Selection,
    Sine,
    Sparse,
    Toeplitz,
    ToeplitzLevinson,
    Triangular,
    Zero,
)
from .positive import PositiveScalar, positive


@dataclass(frozen=True, repr=False, eq=False)
class SingularValueMap(Operator):
    """A polar factor or a scalar map evaluated in paired singular bases."""

    operand: Operator
    function: MatrixFunction | None = static(default=None)
    rank: int | None = static(default=None)
    bounded = False

    @property
    def shape(self):
        return self.operand.shape

    @property
    def dtype(self):
        return working_dtype(self.operand.dtype)

    def _transform(self, adjoint):
        return replace(
            self,
            operand=self.operand.H if adjoint else self.operand.T,
            properties=transposed_properties(self.properties),
        )


def polar(a: Operator, *, rank: int | None = None) -> Operator:
    """Build Uᵣ Vᵣᴴ. By default all min(m,n) singular values must be positive.

    A positive static rank specifies the rank of the input. Its positive
    singular values must be separated from the numerical null space. Rank zero gives zero.
    """
    if rank is not None:
        if isinstance(rank, bool) or not isinstance(rank, Integral):
            raise TypeError("polar rank must be a static integer")
        if not 0 <= rank <= min(a.shape):
            raise ValueError("polar rank must lie between zero and min(m, n)")
        rank = int(rank)
    return SingularValueMap(a, rank=rank)


__all__ = [
    "polar",
    "SingularValueMap",
    "PositiveScalar",
    "positive",
    "Component",
    "Array",
    "DType",
    "Operator",
    "Orientation",
    "Leaf",
    "Entrywise",
    "Dense",
    "RowwiseKron",
    "Diagonal",
    "Identity",
    "Triangular",
    "Orthonormal",
    "Permutation",
    "AxisPermutation",
    "Selection",
    "Sparse",
    "Linear",
    "Zero",
    "Circulant",
    "Toeplitz",
    "Banded",
    "ToeplitzLevinson",
    "BandedLU",
    "Fourier",
    "Sine",
    "Cosine",
    "ReflectiveTridiagonal",
    "Sum",
    "Product",
    "Kronecker",
    "selected_kronecker_positions",
    "split_block_inputs",
    "BlockDiagonal",
    "Block",
    "Hadamard",
    "Stack",
    "MatrixFunction",
    "Applied",
    "Inverse",
    "Pseudoinverse",
    "NullSpace",
    "Factored",
    "FixedExpression",
    "FunctionVariation",
    "dense",
    "diag",
    "identity",
    "identity_like",
    "triangular",
    "tridiagonal_toeplitz",
    "orthonormal",
    "permutation",
    "axis_permutation",
    "select",
    "sparse",
    "linear",
    "product",
    "kron",
    "rowwise_kron",
    "kron_sum",
    "block",
    "block_diag",
    "hadamard",
    "hankel",
    "circulant",
    "toeplitz",
    "banded",
    "fourier",
    "sine",
    "cosine",
    "reflective_tridiagonal",
    "direct_sum",
    "sqrt",
    "exp",
    "log",
    "power",
    "inv",
    "pinv",
    "null_space",
    "orth_complement",
    "operators_in",
    "inverse_operand",
    "coefficient",
    "jacobian",
    "hessian",
    "low_rank",
    "bounded",
    "same",
]


def __getattr__(name: str):
    # Load the independent leaf after the expression package has initialized.
    if name in {"RowwiseKron", "rowwise_kron"}:
        from importlib import import_module

        module = import_module(".rowwise_kron", __name__)
        globals().update(RowwiseKron=module.RowwiseKron, rowwise_kron=module.rowwise_kron)
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | {"RowwiseKron", "rowwise_kron"})
