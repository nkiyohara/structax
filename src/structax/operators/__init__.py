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
- an untruncated pseudoinverse is its own inverse operation; an isometric's
  pseudoinverse is its adjoint, and transposition goes through a pseudoinverse;
- a subexpression with a promise of its own is kept as a unit, so the promise is never
  spread over, or lost from, its parts;
- `inv` passes through a mapped_direct_sum as through any direct sum, and `.H` and `.T` apply to
  its blocks; the blocks are put in normal form when they are rebuilt;
- declared properties are a field of the operator, not a wrapper around it;
- an identity without a dtype, alone or inside a part without a dtype, takes the dtype
  of the operator it is part of.

Rewrites that involve a choice, such as pulling out a common factor or multiplying
Kronecker products together, are not part of the normal form. They are rules.

Building an expression never touches array values, apart from arithmetic on scalar weights.
"""

from importlib import import_module as _import_module
from typing import TYPE_CHECKING

from ..backends import register_kinds as _register_kinds
from .base import Entrywise, Leaf, Orientation
from .base import Operator as Operator
from .base import bounded as bounded
from .base import same as same
from .builders import banded as banded
from .builders import block as block
from .builders import block_diag as block_diag
from .builders import circulant as circulant
from .builders import (
    coefficient as coefficient,
)
from .builders import dct as dct
from .builders import dense as dense
from .builders import dft as dft
from .builders import diag as diag
from .builders import dst as dst
from .builders import hankel as hankel
from .builders import identity as identity
from .builders import identity_like as identity_like
from .builders import inv as inv
from .builders import (
    inverse_operand as inverse_operand,
)
from .builders import kron as kron
from .builders import kron_sum as kron_sum
from .builders import linear as linear
from .builders import low_rank as low_rank
from .builders import mapped_direct_sum as mapped_direct_sum
from .builders import multi_dot as multi_dot
from .builders import multiply as multiply
from .builders import null_space as null_space
from .builders import orth_complement as orth_complement
from .builders import orthonormal as orthonormal
from .builders import permutation as permutation
from .builders import pinv as pinv
from .builders import polar as polar
from .builders import reflective_tridiagonal as reflective_tridiagonal
from .builders import selection as selection
from .builders import sparse as sparse
from .builders import symplectic_form as symplectic_form
from .builders import toeplitz as toeplitz
from .builders import triangular as triangular
from .builders import tridiagonal_toeplitz as tridiagonal_toeplitz
from .differential import hessian as hessian
from .differential import jacobian as jacobian
from .expressions import (
    AppliedFunction,
    Block,
    BlockDiagonal,
    Factored,
    FixedExpression,
    ImagPart,
    Inverse,
    Kronecker,
    MappedDirectSum,
    MatrixFunction,
    NullSpace,
    Product,
    Pseudoinverse,
    RealPart,
    RitzProjector,
    SingularValueFunction,
    SpectralProjector,
    Sum,
    imag_part,
    real_part,
)
from .expressions import (
    FunctionVariation as FunctionVariation,
)
from .expressions import (
    ProjectorVariation as ProjectorVariation,
)
from .expressions import checks_indices as checks_indices
from .expressions import index_statuses as index_statuses
from .expressions import operators_in as operators_in
from .expressions import (
    selected_kronecker_positions as selected_kronecker_positions,
)
from .expressions import (
    split_block_inputs as split_block_inputs,
)
from .helpers import Array as Array
from .helpers import DType as DType
from .leaves import (
    DCT,
    DFT,
    DST,
    Banded,
    BandedLU,
    CheckedZero,
    Circulant,
    Dense,
    Diagonal,
    Identity,
    Linear,
    Orthonormal,
    Permutation,
    ReflectiveTridiagonal,
    Selection,
    Sparse,
    SymplecticForm,
    Toeplitz,
    ToeplitzLevinson,
    Triangular,
    Zero,
)
from .positive_scalars import PositiveScalar
from .positive_scalars import positive_scalar as positive_scalar
from .restricted import RestrictedInverse as RestrictedInverse
from .restricted import RestrictedShift as RestrictedShift
from .syntax import Syntax as _Syntax
from .traversal import ActionCost as ActionCost
from .traversal import NormBounds as NormBounds

if TYPE_CHECKING:
    from .guarded import Guarded as Guarded
    from .guarded import guard_operator as guard_operator

__all__ = [
    "RestrictedInverse",
    "RestrictedShift",
    "SymplecticForm",
    "SingularValueFunction",
    "RitzProjector",
    "SpectralProjector",
    "PositiveScalar",
    "RealPart",
    "ImagPart",
    "real_part",
    "imag_part",
    "Orientation",
    "Leaf",
    "Entrywise",
    "Dense",
    "Diagonal",
    "Identity",
    "Triangular",
    "Orthonormal",
    "Permutation",
    "Selection",
    "Sparse",
    "Linear",
    "CheckedZero",
    "Zero",
    "Circulant",
    "Toeplitz",
    "Banded",
    "ToeplitzLevinson",
    "BandedLU",
    "DFT",
    "DST",
    "DCT",
    "ReflectiveTridiagonal",
    "Sum",
    "Product",
    "Kronecker",
    "BlockDiagonal",
    "Block",
    "MappedDirectSum",
    "MatrixFunction",
    "AppliedFunction",
    "Inverse",
    "Pseudoinverse",
    "NullSpace",
    "Factored",
    "Guarded",
    "FixedExpression",
]


def __getattr__(name: str):
    if name in ("Guarded", "guard_operator"):
        # Load after package initialization so Guarded can extend the common base.
        module = _import_module(".guarded", __name__)
        globals().update(Guarded=module.Guarded, guard_operator=module.guard_operator)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


Operator._syntax = _Syntax
_register_kinds(Operator)
