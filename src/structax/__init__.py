"""Structax: structured linear algebra, planned from the structure of the problem.

Describe a matrix by how it is built, ask for quantities of it, and Structax finds a
way to compute them together:

    import structax as stx

    K = stx.kron(A, B) + stx.kron(C, D)
    x, logdet = stx.compute((stx.solve(K, y), stx.logdet(K)))

The names fall into five groups:

- Operators: builders such as `stx.diag`, `stx.kron`, `stx.block_tridiagonal` and
  `stx.causal_ssm`, and maps of them such as `stx.inv`, `stx.exp` and `stx.polar`.
- Properties: promises such as `stx.positive_definite`, attached with `stx.assume`
  or passed to a builder.
- Queries: quantities such as `stx.solve`, `stx.logdet`, `stx.diagonal`,
  `stx.sample` and `stx.singular_triplets`. A query is lazy.
- Methods: named algorithms such as `stx.CG` and `stx.SLQ`, for a query that
  should not be answered exactly.
- Entry points: `stx.compute` returns values, or checked `stx.Result` trees with
  `return_result=True`; `stx.plan`, `stx.explain` and `stx.cost` inspect the plan first.

Domain packages import on first use: `stx.distributions`, `stx.state_space`,
`stx.riccati`, `stx.scaling`, `stx.curvature`, `stx.implicit` and `stx.interop`.
`stx.rules` is the extension interface.
"""

from importlib import import_module as _import_module
from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _version

from .algebra import (
    Axis,
    Signature,
    TensorNetwork,
    TensorSpace,
    as_operator,
    broadcast_to,
    concatenate,
    cumsum,
    diff,
    einsum,
    expand_dims,
    flip,
    inner,
    mean,
    moveaxis,
    ones,
    ones_like,
    outer,
    pad,
    repeat,
    reshape,
    roll,
    squeeze,
    stack,
    sum,
    swapaxes,
    tensordot,
    tile,
    zeros,
    zeros_like,
)
from .algebra.builders import axis_permutation, rowwise_kron
from .api import (
    Batch,
    InspectionReport,
    Plan,
    batch,
    calibrate_target,
    compute,
    cost,
    default_rules,
    explain,
    factor,
    inspect,
    plan,
    to_dense,
    unwrap,
)
from .backends import register_kinds, use_backend
from .diagnostics import StructureReport, diagnose_structure
from .errors import NumericalError, PlanningError, SearchBudgetExceeded, StructaxError, Unsupported
from .functions.compatible import compatible_solve
from .functions.matrix_functions import (
    chebyshev_poly,
    chebyshev_polys,
    cos,
    cosh,
    inv_sqrt,
    phi_action,
    scalar_function,
    sin,
    sinh,
    tanh,
)
from .functions.pencils import generalized_schur, pencil_eigenpairs
from .functions.polar import singular_value_function
from .functions.spectral import eigenpairs, krylov_projection, singular_triplets
from .functions.subspaces import principal_angles
from .limits import Limits, TargetProfile
from .methods import (
    ADI,
    CG,
    GMRES,
    LOBPCG,
    LSMR,
    MINRES,
    SLQ,
    Approx,
    Arnoldi,
    ArnoldiFunction,
    BiCGSTAB,
    BlockCG,
    BlockGMRES,
    Chebyshev,
    CirculantEmbedding,
    CyclicReduction,
    FlexibleCG,
    FlexibleGMRES,
    GraphProbing,
    HagerHigham,
    Hutchinson,
    HutchPP,
    Lanczos,
    LanczosFunction,
    Method,
    Nystrom,
    PivotedCholesky,
    QRCholesky,
    RandomizedSVD,
    TaylorExp,
    XDiag,
    XTrace,
)
from .operators import (
    Factored,
    Operator,
    PositiveScalar,
    banded,
    block,
    block_diag,
    circulant,
    cosine,
    dense,
    diag,
    direct_sum,
    exp,
    fourier,
    hadamard,
    hankel,
    hessian,
    identity,
    identity_like,
    inv,
    jacobian,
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
    polar,
    positive,
    power,
    product,
    reflective_tridiagonal,
    select,
    sine,
    sparse,
    sqrt,
    symplectic_form,
    toeplitz,
    triangular,
    tridiagonal_toeplitz,
)
from .preconditioning import (
    adaptive_nystrom,
    block_jacobi_preconditioner,
    block_schur_preconditioner,
    chan_preconditioner,
    ic0_preconditioner,
    kronecker_nearest_preconditioner,
    strang_preconditioner,
)
from .properties import (
    Property,
    assume,
    diagonally_dominant,
    full_column_rank,
    full_row_rank,
    hermitian,
    invertible,
    isometry,
    normal,
    positive_definite,
    positive_diagonal,
    positive_semidefinite,
    skew_hermitian,
    symmetric,
    symplectic,
    unitary,
)
from .queries import (
    Query,
    apply,
    cond,
    det_poly,
    diagonal,
    eigvals,
    entries,
    inertia,
    logabsdet,
    logdet,
    lstsq,
    matrix,
    norm,
    quad,
    rcond,
    root,
    sample,
    shifted_solves,
    slogdet,
    solve,
    svdvals,
    trace,
)
from .result import Diagnostics, Result, Status, ok, status
from .rules import Rules
from .rules.factor_updates import (
    downdate_cholesky,
    update_cholesky,
    update_factor,
    update_qr,
)
from .rules.randnla import (
    cur_decomposition,
    interpolative_decomposition,
    nystrom_operator,
    randomized_svd_operator,
)
from .serialization import (
    load_operator,
    load_plan,
    save_operator,
    save_plan,
)
from .structures.block_bands import (
    block_banded,
    block_bidiagonal,
    block_tridiagonal,
    bordered_block_banded,
    inverse_blocks,
    periodic_block_tridiagonal,
)
from .structures.displacement import cauchy_like, loewner, toeplitz_to_cauchy_like
from .structures.hierarchical import hodlr, hodlr_compress, hss, hss_compress
from .structures.lti_state_space import bilinear_step, lti_ssm, van_loan_step, zoh_step
from .structures.semiseparable import (
    block_causal_ssm,
    causal_ssm,
    compact_wy_transitions,
    diagonal_low_rank,
    householder_transitions,
    semiseparable,
    semiseparable_triangular,
    state_response,
)
from .structures.sketch import sparse_sketch
from .structures.sparse_direct import (
    analyze_sparse,
    analyze_sparse_qr,
    selected_inverse_entries,
    sparse_cholesky_update,
    sparse_inverse_block,
    static_sparse,
)
from .structures.tensor_ops import cp_unfold, partial_trace, tucker_unfold
from .structures.tensor_trains import (
    tensor_train,
    tensor_train_add,
    tensor_train_matmul,
    tensor_train_round,
    tensor_train_vector,
)
from .structures.tiled import convolve, tiled_kernel
from .structures.toeplitz import bccb, bccb_preconditioner, block_circulant, block_toeplitz, bttb
from .structures.wavelet import wavelet

try:
    __version__ = _version("structax")
except _PackageNotFoundError:
    __version__ = "0.2.1"


# Register after every kind is defined so operators, queries and answers cross backend
# transformations. JAX is ready at import and other backends register on first use.
register_kinds(Operator, Query, Method, Result, Diagnostics, Batch)

__all__ = [
    "Axis",
    "TensorNetwork",
    "Signature",
    "TensorSpace",
    "broadcast_to",
    "concatenate",
    "cumsum",
    "diff",
    "expand_dims",
    "flip",
    "inner",
    "moveaxis",
    "ones",
    "ones_like",
    "outer",
    "pad",
    "repeat",
    "reshape",
    "roll",
    "squeeze",
    "stack",
    "swapaxes",
    "tensordot",
    "tile",
    "zeros",
    "zeros_like",
    "as_operator",
    "einsum",
    "sum",
    "mean",
    "Gaussian",
    # Operators and builders
    "hankel",
    "loewner",
    "Operator",
    "Factored",
    "PositiveScalar",
    "positive",
    "analyze_sparse_qr",
    "dense",
    "diag",
    "identity",
    "identity_like",
    "symplectic_form",
    "direct_sum",
    "triangular",
    "orthonormal",
    "permutation",
    "axis_permutation",
    "select",
    "sparse",
    "sparse_sketch",
    "static_sparse",
    "analyze_sparse",
    "linear",
    "tiled_kernel",
    "convolve",
    "jacobian",
    "hessian",
    "kron",
    "rowwise_kron",
    "kron_sum",
    "product",
    "banded",
    "block_banded",
    "block_bidiagonal",
    "block_tridiagonal",
    "bordered_block_banded",
    "periodic_block_tridiagonal",
    "semiseparable",
    "semiseparable_triangular",
    "block_causal_ssm",
    "causal_ssm",
    "diagonal_low_rank",
    "compact_wy_transitions",
    "householder_transitions",
    "lti_ssm",
    "hodlr",
    "hss",
    "hodlr_compress",
    "hss_compress",
    "cauchy_like",
    "toeplitz_to_cauchy_like",
    "bccb",
    "bttb",
    "block_circulant",
    "block_toeplitz",
    "block",
    "block_diag",
    "circulant",
    "polar",
    "singular_value_function",
    "exp",
    "log",
    "power",
    "sqrt",
    "inv_sqrt",
    "sin",
    "cos",
    "sinh",
    "cosh",
    "tanh",
    "scalar_function",
    "fourier",
    "sine",
    "cosine",
    "wavelet",
    "reflective_tridiagonal",
    "tridiagonal_toeplitz",
    "toeplitz",
    "hadamard",
    "inv",
    "pinv",
    "null_space",
    "orth_complement",
    "low_rank",
    "partial_trace",
    "cp_unfold",
    "tucker_unfold",
    "tensor_train",
    "tensor_train_vector",
    "tensor_train_add",
    "tensor_train_matmul",
    "tensor_train_round",
    "block_jacobi_preconditioner",
    "kronecker_nearest_preconditioner",
    "ic0_preconditioner",
    "randomized_svd_operator",
    "nystrom_operator",
    "interpolative_decomposition",
    "cur_decomposition",
    "strang_preconditioner",
    "chan_preconditioner",
    "bccb_preconditioner",
    "block_schur_preconditioner",
    "update_cholesky",
    "downdate_cholesky",
    "update_qr",
    "update_factor",
    "adaptive_nystrom",
    # Properties
    "Property",
    "assume",
    "hermitian",
    "symmetric",
    "symplectic",
    "normal",
    "invertible",
    "full_column_rank",
    "full_row_rank",
    "isometry",
    "unitary",
    "skew_hermitian",
    "diagonally_dominant",
    "positive_diagonal",
    "positive_semidefinite",
    "positive_definite",
    # State discretization
    "bilinear_step",
    "zoh_step",
    "van_loan_step",
    # Queries
    "state_response",
    "Query",
    "entries",
    "cond",
    "rcond",
    "inverse_blocks",
    "norm",
    "root",
    "apply",
    "solve",
    "quad",
    "diagonal",
    "trace",
    "lstsq",
    "matrix",
    "svdvals",
    "logdet",
    "logabsdet",
    "slogdet",
    "eigvals",
    "eigenpairs",
    "compatible_solve",
    "generalized_schur",
    "pencil_eigenpairs",
    "krylov_projection",
    "singular_triplets",
    "principal_angles",
    "chebyshev_poly",
    "chebyshev_polys",
    "phi_action",
    "det_poly",
    "shifted_solves",
    "inertia",
    "selected_inverse_entries",
    "sparse_cholesky_update",
    "sparse_inverse_block",
    "sample",
    # Methods
    "Method",
    "QRCholesky",
    "Approx",
    "CG",
    "GMRES",
    "LSMR",
    "MINRES",
    "BiCGSTAB",
    "Chebyshev",
    "FlexibleCG",
    "FlexibleGMRES",
    "BlockCG",
    "BlockGMRES",
    "Lanczos",
    "LanczosFunction",
    "TaylorExp",
    "LOBPCG",
    "Arnoldi",
    "ArnoldiFunction",
    "ADI",
    "CyclicReduction",
    "CirculantEmbedding",
    "GraphProbing",
    "Nystrom",
    "PivotedCholesky",
    "RandomizedSVD",
    "HagerHigham",
    "Hutchinson",
    "HutchPP",
    "XTrace",
    "XDiag",
    "SLQ",
    # Entry points and what they return
    "Batch",
    "batch",
    "compute",
    "calibrate_target",
    "diagnose_structure",
    "StructureReport",
    "plan",
    "factor",
    "to_dense",
    "unwrap",
    "status",
    "ok",
    "explain",
    "cost",
    "inspect",
    "save_operator",
    "load_operator",
    "save_plan",
    "load_plan",
    "use_backend",
    "InspectionReport",
    "Plan",
    "Result",
    "Status",
    "Diagnostics",
    "Limits",
    "TargetProfile",
    "Rules",
    "default_rules",
    "StructaxError",
    "NumericalError",
    "PlanningError",
    "SearchBudgetExceeded",
    "Unsupported",
]


_LAZY_MODULES = frozenset(
    {"implicit", "riccati", "distributions", "curvature", "interop", "state_space", "scaling"}
)


def __getattr__(name: str):
    if name == "Gaussian":
        return _import_module(f"{__name__}.distributions").Gaussian
    if name in _LAZY_MODULES:
        module = _import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | _LAZY_MODULES)
