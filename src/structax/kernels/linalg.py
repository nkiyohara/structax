"""Kernels on stored matrices."""

from functools import wraps
from math import prod
from operator import index
from typing import Any

import numpy as np

from ..backends import canonical_dtype
from .array import astype
from .declare import broadcast, composite_kernel, inexact, kernel, real_inexact
from .library import Kernels

Array = Any


def _columns(b: Array) -> Any:
    return b.shape[1] if len(b.shape) > 1 else 1


def _product_shape(a, b):
    left, right = a.shape, b.shape
    if not left or not right or left[-1] != right[-min(2, len(right))]:
        raise ValueError(f"Incompatible matrix product {left} @ {right}")
    batch = broadcast(left[:-2], right[:-2])
    return (*batch, *left[-2:-1], *(right[-1:] if len(right) > 1 else ()))


@kernel(
    result=lambda a, b: (_product_shape(a, b), None),
    flops=lambda a, b: prod(_product_shape(a, b)) * a.shape[-1],
    kernel_class=lambda a, b: "gemv" if len(b.shape) == 1 else "gemm",
)
def matmul(a: Array, b: Array) -> Array:
    """`a @ b`.

    For two approximate square factors `Structax.ErrorBounds.product`
    propagates absolute input errors in a submultiplicative norm. It
    retains the product of both errors and excludes rounding in this kernel.
    `Structax.ErrorBounds.Composition.comp_error` covers rectangular factors, where the
    distance of two matrices is the norm of their difference
    (`Structax.ErrorBounds.Stability.op_sub`). With a measured rounding error,
    `Structax.ErrorBounds.Composition.comp_extends_product` shows that the two-sided
    rule has the same upper side as the checked product.
    """


@kernel(
    result=lambda a: (a.shape, inexact(a)),
    flops=lambda a: a.shape[0] ** 3 / 3,
    kind="factorization",
)
def cholesky(a: Array) -> Array:
    """The lower Cholesky factor of a Hermitian positive definite matrix, reading the
    lower triangle only. A matrix that is not positive definite gives NaN, which the
    calling rule reports.

    A finite factor proves no definiteness. The row sums of a shifted defect do, as for
    `banded_cholesky`, since a dense matrix is a band matrix of the largest width
    (`Structax.ErrorBounds.ShiftedCholesky.dense_eq` and
    `Structax.ErrorBounds.ShiftedCholesky.dense_certifies`)."""


@kernel(
    result=lambda a: ((a.shape, inexact(a)), ((a.shape[0],), "index")),
    flops=lambda a: 2 * a.shape[0] ** 3 / 3,
    kind="factorization",
)
def lu(a: Array) -> tuple[Array, Array]:
    """`(lu, pivots)` with `P A = L U` by partial pivoting: L and U packed in one matrix,
    and zero-based pivots, row i having been swapped with row `pivots[i]`."""


@kernel(result=lambda pivots: ((pivots.shape[0],), "index"), flops=lambda pivots: pivots.shape[0])
def pivots_to_permutation(pivots: Array) -> Array:
    """The indices p with `A[p] = L U`, from the stepwise pivots of `lu`."""


@kernel(
    result=lambda a, b, **_: (b.shape, inexact(a, b)),
    flops=lambda a, b, **_: a.shape[0] ** 2 * _columns(b),
    kernel_class="trsm",
)
def solve_triangular(
    a: Array, b: Array, *, lower: bool, unit: bool = False, orientation: str = "plain"
) -> Array:
    """Substitution with a triangular matrix, or with its transpose or adjoint."""


@kernel(
    result=lambda a: (((a.shape[0],), real_inexact(a)), (a.shape, inexact(a))),
    flops=lambda a: 9 * a.shape[0] ** 3,
    kind="factorization",
)
def eigh(a: Array) -> tuple[Array, Array]:
    """Eigenvalues, ascending, and orthonormal eigenvectors of a Hermitian matrix,
    reading the lower triangle only."""


def _quadrature_types(diagonal, off_diagonal):
    if len(diagonal.shape) != 2 or int(diagonal.shape[0]) < 1:
        raise ValueError("Gauss quadrature needs at least one diagonal entry per column")
    steps, count = diagonal.shape
    if off_diagonal.shape != (steps - 1, count):
        raise ValueError("The off_diagonal needs one fewer entry in each column")
    dtype = real_inexact(diagonal, off_diagonal)
    return (diagonal.shape, dtype), (diagonal.shape, dtype)


def _quadrature_memory(diagonal, off_diagonal):
    steps, count = diagonal.shape
    return 2 * steps * count + (3 * steps**2 + 2 * steps if int(count) else 0)


@kernel(
    result=_quadrature_types,
    flops=lambda diagonal, off_diagonal: 9 * diagonal.shape[0] ** 3 * diagonal.shape[1],
    memory=_quadrature_memory,
    kind="factorization",
)
def gauss_quadrature(diagonal: Array, off_diagonal: Array) -> tuple[Array, Array]:
    """Nodes and weights of the Gauss quadrature of each column's Jacobi matrix: the
    eigenvalues of the symmetric tridiagonal matrix and the squared first components of
    its unit eigenvectors. G. H. Golub and J. H. Welsch, Math. Comp. 23 (1969)."""


@kernel(
    result=lambda a: (
        ((a.shape[0], min(a.shape)), inexact(a)),
        ((min(a.shape), a.shape[1]), inexact(a)),
    ),
    flops=lambda a: 2 * a.shape[0] * a.shape[1] * min(a.shape) - 2 * min(a.shape) ** 3 / 3,
    kind="factorization",
)
def qr(a: Array) -> tuple[Array, Array]:
    """The thin QR factorization `(Q, R)`: Q with orthonormal columns, R upper
    triangular. Golub & Van Loan, §5.2."""


@kernel(
    result=lambda a: (
        ((a.shape[0], min(a.shape)), inexact(a)),
        ((min(a.shape),), real_inexact(a)),
        ((min(a.shape), a.shape[1]), inexact(a)),
    ),
    flops=lambda a: 12 * max(a.shape) * min(a.shape) ** 2,
    kind="factorization",
)
def svd(a: Array) -> tuple[Array, Array, Array]:
    """The thin singular value decomposition `(U, s, Vᴴ)`, s decreasing. Golub & Van
    Loan, §8.6."""


def _similarity_types(a):
    if len(a.shape) != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("A unitary similarity needs a square matrix")
    matrix = a.shape, inexact(a)
    return matrix, matrix, ((), "index")


@kernel(
    result=_similarity_types,
    flops=lambda a: 15 * a.shape[0] ** 3,
    memory=lambda a: 6 * a.shape[0] ** 2 + 1,
    kind="factorization",
)
def schur(a: Array) -> tuple[Array, Array, Array]:
    """`(T, Q, status)` for A = Q T Qᴴ. T has real 1×1 and 2×2 blocks or is complex
    upper triangular."""


@kernel(
    result=_similarity_types,
    flops=lambda a: 10 * a.shape[0] ** 3 / 3,
    memory=lambda a: 4 * a.shape[0] ** 2 + a.shape[0] + 1,
    kind="factorization",
)
def hessenberg(a: Array) -> tuple[Array, Array, Array]:
    """`(H, Q, status)` for A = Q H Qᴴ, with H upper Hessenberg."""


def _sylvester_types(left, right, rhs, **_):
    if len(rhs.shape) not in (2, 3):
        raise ValueError("A Sylvester right-hand side needs two axes and optional columns")
    m, n, *columns = rhs.shape
    if left.shape != (m, m) or right.shape != (n, n):
        raise ValueError("Sylvester factors must be square and match the right-hand side")
    return (rhs.shape, inexact(left, right, rhs)), (tuple(columns), "index")


def _sylvester_flops(left, right, rhs, *, left_triangular=False, **_):
    m, n = left.shape[0], right.shape[0]
    k = rhs.shape[2] if len(rhs.shape) == 3 else 1
    # One shifted solve per column, and its contraction with preceding columns.
    # Include the rotations and work on both columns of a real Schur block.
    elimination = 0 if left_triangular else n * (m**2 + m * k)
    return elimination + k * (m**2 * n + m * n**2 + 12 * m * n) + 20 * n


def _sylvester_memory(left, right, rhs, **_):
    m, n = left.shape[0], right.shape[0]
    k = rhs.shape[2] if len(rhs.shape) == 3 else 1
    return 4 * m**2 + n**2 + (m * (3 * n + 8) + 1) * k


@kernel(
    version=2,
    result=_sylvester_types,
    flops=_sylvester_flops,
    memory=_sylvester_memory,
    per_column_status=True,
)
def sylvester_triangular(
    left: Array,
    right: Array,
    rhs: Array,
    *,
    left_triangular: bool = False,
    factor_roundoff: float = 0.0,
) -> tuple[Array, Array]:
    """Solve L X + X R = C for each right-hand side.

    L is upper Hessenberg (upper triangular if left_triangular) and R is
    upper Schur. The first subdiagonal of R identifies real 2×2 blocks.
    Ignore storage below these bands, including for scaling and finiteness.
    Nonfinite active factors fail every RHS. A nonfinite RHS fails only its
    own column. Dense inputs must be finite before reduction to these forms.
    Triangular operators project their named triangle before this call.

    Include weights in L and R and the factorization's machine epsilon in
    factor_roundoff when it exceeds the solve precision's.
    """


@kernel(
    result=lambda r: ((r.shape[1], r.shape[0], r.shape[0]), r.dtype),
    flops=lambda r: 16 * r.shape[1] ** 2 * r.shape[0] ** 2,
    memory=lambda r: (r.shape[1] + 8) * r.shape[0] ** 2,
    kind="factorization",
)
def leave_one_out(r: Array) -> Array:
    """Project onto each range after removing one column of a QR sketch's R.

    Full rank uses normalized R⁻ᴴ columns. A deficient sketch uses small SVDs,
    with numerical rank at the rounding scale; no operator action is repeated.
    Epperly, Tropp and Webber (2024), leave-one-out range projection.
    """


def _einsum_axes(xs, subscripts):
    terms, output = subscripts.split("->")
    sizes = {}
    for term, x in zip(terms.split(","), xs, strict=True):
        for label, size in zip(term, x.shape, strict=True):
            if not label.isascii() or not label.isalpha() or sizes.setdefault(label, size) != size:
                raise ValueError(f"Inconsistent einsum index {label!r}")
    if len(set(output)) != len(output) or not sizes.keys() >= set(output):
        raise ValueError(f"Invalid einsum output {output!r}")
    return sizes, output


def _einsum_result(*xs, subscripts):
    sizes, output = _einsum_axes(xs, subscripts)
    return tuple(sizes[label] for label in output), np.result_type(
        *(canonical_dtype(x) for x in xs)
    )


def _einsum_flops(*xs, subscripts):
    sizes, output = _einsum_axes(xs, subscripts)
    # A binary multiply-accumulate counts as one flop. Unary permutations
    # and diagonal views perform no arithmetic.
    volume = prod(sizes.values())
    if len(xs) == 1:
        return volume - prod(sizes[label] for label in output) if int(volume) else 0
    return (len(xs) - 1) * volume


def _promote_einsum(operation):
    @wraps(operation)
    def contract(*xs, subscripts):
        _, dtype = _einsum_result(*xs, subscripts=subscripts)
        xs = tuple(x if canonical_dtype(x) == dtype else astype(x, dtype=dtype) for x in xs)
        return operation(*xs, subscripts=subscripts)

    return contract


@_promote_einsum
@kernel(result=_einsum_result, flops=_einsum_flops, kernel_class="contraction")
def einsum(*xs, subscripts: str):
    """Contract explicit, named axes; the planner selects each pairwise step."""


def _matrix_power_result(x, *, exponent):
    if len(x.shape) != 2 or x.shape[0] != x.shape[1] or index(exponent) < 0:
        raise ValueError("matrix_power requires a square matrix and nonnegative integer exponent")
    return x.shape, x.dtype


@kernel(
    result=_matrix_power_result,
    flops=lambda x, *, exponent: (
        max(0, index(exponent).bit_length() + index(exponent).bit_count() - 2) * x.shape[0] ** 3
    ),
    kernel_class="contraction",
)
def matrix_power(x, *, exponent):
    """Nonnegative integer matrix power by repeated squaring."""


@kernel(
    result=lambda x: (((), x.dtype), ((), real_inexact(x))), flops=lambda x: x.shape[0] ** 3 / 3
)
def slogdet(x): ...


@composite_kernel(
    result=lambda matrix: (
        (matrix.shape[:-2], matrix.dtype),
        (matrix.shape[:-2], real_inexact(matrix)),
        ((), "bool"),
    ),
    flops=lambda matrix: 4 * prod(matrix.shape) * matrix.shape[-1],
    memory=lambda matrix: 3 * prod(matrix.shape),
)
def mimo_block_slogdet(matrix, *, backend):
    """Signs and logarithms of determinants of independent square blocks."""
    k = backend.kernels
    sign, log = k["slogdet"](matrix)
    valid = k["all"](k["isfinite"](log)) & k["all"](sign != 0)
    return sign, log, valid


@composite_kernel(
    result=lambda matrix: (matrix.shape, matrix.dtype),
    flops=lambda matrix: 128 * matrix.shape[0] ** 3,
    memory=lambda matrix: 16 * prod(matrix.shape),
)
def semisep_matrix_exponential(matrix, *, backend):
    """The matrix exponential, including singular and complex matrices."""
    return backend.kernels["matrix_exp"](matrix)


KERNELS = Kernels(
    matmul,
    cholesky,
    lu,
    pivots_to_permutation,
    solve_triangular,
    eigh,
    gauss_quadrature,
    qr,
    svd,
    schur,
    hessenberg,
    sylvester_triangular,
    leave_one_out,
    matrix_power,
    slogdet,
    mimo_block_slogdet,
    semisep_matrix_exponential,
    einsum,
)

mimo_block_slogdet = KERNELS.entry(mimo_block_slogdet)
semisep_matrix_exponential = KERNELS.entry(semisep_matrix_exponential)
