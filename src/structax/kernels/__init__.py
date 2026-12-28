"""Kernels: the operations that programs are made of.

A rule body does its array work by calling kernels and by ordinary arithmetic on the
values they return. Each kernel is declared once, here, with three things: its name,
the shapes and dtypes of its results, and its cost. A backend supplies the numerical
routine under the same name.

Called on arrays, a kernel computes. Called on the symbolic values of a program being
built, it records an instruction. That is the whole mechanism by which one rule runs
on every backend, plans without computing, and reports its cost.

Kernels that take functions, such as `conjugate_gradient` and `map`, receive them as
regions of the program.

The kernels
-----------

- Linear algebra — matmul, cholesky, lu, pivots_to_permutation, solve_triangular, eigh, \
gauss_quadrature, qr, svd, schur, hessenberg, sylvester_triangular, outer, \
call, call_if, call_adjoint
- Elementwise — add, sub, mul, div, neg, conj, abs, real, imag, log, sqrt, cos, exp, power, \
frexp, ldexp, complex, component_abs, is_zero, lt, le, gt, ge, eq, ne, logical_and, isfinite, \
where, maximum, astype
- Reductions and shape — all, any_subnormal, sum, sum_squares, prod, max, transpose, flip, \
prefix_sum, sort, argsort, diagonal, tril, triu, gather, scatter_add, inverse_permutation, \
permutation_sign, getitem, reshape, moveaxis, concatenate, pad, broadcast_to
- Creation — constant, zeros, ones, eye, arange, one_hot
- Randomness — fold_in, split_key, normal, rademacher
- Status — guard, check, verify
- Loops — map, conjugate_gradient, batched_conjugate_gradient, cg_lanczos, gmres, minres, lsmr, \
lanczos, lobpcg, lanczos_tridiagonal
- Derivatives — directional, log_quadrature_factors
- Transforms — fft, dst
- Toeplitz — levinson
- Banded — banded_cholesky, banded_inverse_diagonal, banded_substitution, banded_lu, banded_lu_solve
"""

from ..errors import Unsupported
from .actions import KERNELS as actions_kernels
from .actions import call, call_adjoint, call_if, grid_coordinates, grid_range
from .array import KERNELS as array_kernels
from .array import (
    abs,
    add,
    all,
    any_subnormal,
    arange,
    argsort,
    astype,
    complex,
    component_abs,
    conj,
    constant,
    cos,
    div,
    eq,
    exp,
    eye,
    fold_in,
    frexp,
    gather,
    ge,
    getitem,
    gt,
    imag,
    inverse_permutation,
    is_zero,
    isfinite,
    ldexp,
    le,
    log,
    logical_and,
    logical_not,
    logical_or,
    lt,
    max,
    maximum,
    mul,
    ne,
    neg,
    one_hot,
    permutation_sign,
    pow,
    power,
    prod,
    rademacher,
    random_key,
    real,
    scatter_add,
    sort,
    split,
    split_key,
    sqrt,
    sub,
    sum_squares,
    transpose,
    tril,
    triu,
    where,
)
from .array import backward_error_metrics as backward_error_metrics
from .array import broadcast_to as broadcast_to
from .array import concatenate as concatenate
from .array import diag as diag
from .array import diagonal as diagonal
from .array import expand_dims as expand_dims
from .array import flip as flip
from .array import freeze as freeze
from .array import kron as kron
from .array import moveaxis as moveaxis
from .array import normal as normal
from .array import ones as ones
from .array import outer as outer
from .array import pad as pad
from .array import prefix_sum as prefix_sum
from .array import reshape as reshape
from .array import stack as stack
from .array import sum as sum
from .array import zeros as zeros
from .banded_spectral import KERNELS as banded_spectral_kernels
from .control import associative_scan, branch, fori_loop, linear_solve, scan, set_at, while_loop
from .cost import Cost as Cost
from .cost import Poly, Work
from .declare import (
    RegionArgument,
    composite_kernel,
    kernel,
    resolve_dtype,
)
from .declare import describe as _describe
from .factor_updates import KERNELS as factor_updates_kernels
from .kron_multi import KERNELS as kron_multi_kernels
from .library import Binding, KernelRef, Kernels
from .linalg import KERNELS as linalg_kernels
from .linalg import (
    cholesky,
    eigh,
    gauss_quadrature,
    hessenberg,
    leave_one_out,
    lu,
    matmul,
    matrix_power,
    pivots_to_permutation,
    qr,
    schur,
    solve_triangular,
    svd,
    sylvester_triangular,
)
from .linalg import einsum as einsum
from .linalg import slogdet as slogdet
from .loops import KERNELS as loops_kernels
from .loops import (
    BatchedCG,
    CGLanczos,
    Iterate,
    Ritz,
    Tridiagonal,
    batched_conjugate_gradient,
    cg_lanczos,
    conjugate_gradient,
    directional,
    gmres,
    lanczos,
    lanczos_tridiagonal,
    lobpcg,
    log_quadrature_factors,
    lsmr,
    map,
    minres,
    pivoted_cholesky,
)
from .outlined import KERNELS as outlined_kernels
from .outlined import Subprogram, subprogram
from .scans import KERNELS as scans_kernels
from .structured import KERNELS as structured_kernels
from .structured import (
    banded_cholesky,
    banded_inverse_diagonal,
    banded_lu,
    banded_lu_solve,
    banded_substitution,
    fft,
    levinson,
)
from .structured import dst as dst

CORE = Kernels.compose(
    array_kernels,
    actions_kernels,
    linalg_kernels,
    loops_kernels,
    outlined_kernels,
    structured_kernels,
    banded_spectral_kernels,
    kron_multi_kernels,
    scans_kernels,
    factor_updates_kernels,
)


def declaration(op):
    """Resolve metadata for a traced instruction or a core primitive."""
    if isinstance(op, KernelRef):
        return op.spec.declaration
    try:
        return CORE.specs[op].declaration
    except KeyError as exc:
        raise Unsupported(f"No kernel named {op}") from exc


def kernel_kind(op):
    return declaration(op).kind


def describe(op, *inputs, **options):
    return _describe(declaration(op), op, *inputs, **options)


__all__ = [
    "Kernels",
    "Binding",
    "CORE",
    "Subprogram",
    "subprogram",
    "fori_loop",
    "while_loop",
    "branch",
    "scan",
    "associative_scan",
    "set_at",
    "linear_solve",
    "BatchedCG",
    "call",
    "call_adjoint",
    "call_if",
    "Iterate",
    "Poly",
    "RegionArgument",
    "Work",
    "abs",
    "arange",
    "argsort",
    "astype",
    "banded_cholesky",
    "banded_inverse_diagonal",
    "banded_lu",
    "banded_lu_solve",
    "banded_substitution",
    "complex",
    "component_abs",
    "one_hot",
    "split",
    "fold_in",
    "split_key",
    "add",
    "all",
    "any_subnormal",
    "conj",
    "constant",
    "cos",
    "div",
    "eq",
    "eye",
    "fft",
    "gather",
    "frexp",
    "scatter_add",
    "gmres",
    "minres",
    "lsmr",
    "lanczos",
    "lanczos_tridiagonal",
    "log_quadrature_factors",
    "lobpcg",
    "Ritz",
    "Tridiagonal",
    "ge",
    "getitem",
    "gt",
    "grid_coordinates",
    "grid_range",
    "imag",
    "inverse_permutation",
    "is_zero",
    "isfinite",
    "le",
    "ldexp",
    "levinson",
    "log",
    "logical_or",
    "logical_not",
    "matrix_power",
    "pow",
    "logical_and",
    "lt",
    "max",
    "maximum",
    "mul",
    "ne",
    "neg",
    "permutation_sign",
    "prod",
    "real",
    "exp",
    "power",
    "sort",
    "qr",
    "leave_one_out",
    "rademacher",
    "random_key",
    "svd",
    "sqrt",
    "sub",
    "sum_squares",
    "transpose",
    "tril",
    "triu",
    "where",
    "declaration",
    "describe",
    "directional",
    "cholesky",
    "batched_conjugate_gradient",
    "cg_lanczos",
    "CGLanczos",
    "conjugate_gradient",
    "eigh",
    "gauss_quadrature",
    "hessenberg",
    "kernel",
    "composite_kernel",
    "kernel_kind",
    "resolve_dtype",
    "lu",
    "map",
    "matmul",
    "pivots_to_permutation",
    "pivoted_cholesky",
    "schur",
    "solve_triangular",
    "sylvester_triangular",
]
