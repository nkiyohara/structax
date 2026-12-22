"""Structured linear algebra planned from operator structure and requested queries."""

from importlib import import_module as _import_module
from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _version
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import api, preconditioning, rules, serialization, structures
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
    from .algebra.axis_ops import (
        cyclic_shift,
        finite_difference,
        prefix_sum,
        reversal,
        zero_padding,
    )
    from .algebra.builders import axis_permutation, rowwise_kron
    from .algebra.numpy_ops import multiply
    from .api import Library as Library
    from .api import Provider as Provider
    from .api import (
        batch,
        calibrate_hardware,
        compute,
        cost,
        default_rules,
        explain,
        factor,
        plan,
        record_plans,
        results,
        to_dense,
    )
    from .api import default_codecs as default_codecs
    from .api import default_library as default_library
    from .backends import use_backend
    from .errors import (
        NumericalError,
        PlanningError,
        SearchBudgetExceeded,
        StructaxError,
        Unsupported,
    )
    from .families.tensor_network.tensor_ops import cp_unfold, partial_trace, tucker_unfold
    from .families.wavelet.operators import wavelet
    from .functions.compatible import compatible_solve
    from .functions.matrix_functions import (
        PartialFraction,
        chebyshev_action,
        chebyshev_actions,
        coshm,
        cosm,
        expm,
        fractional_matrix_power,
        inv_sqrtm,
        logm,
        matrix_function,
        phi_action,
        rational_action,
        rational_residuals,
        sinhm,
        sinm,
        sqrtm,
        tanhm,
    )
    from .functions.pencils import generalized_eigenpairs, generalized_schur
    from .functions.singular_values import singular_value_function
    from .functions.spectral import (
        eigenpairs,
        eigvals,
        krylov_projection,
        singular_triplets,
        spectral_projector,
    )
    from .functions.subspaces import principal_angles
    from .limits import Limits
    from .methods import (
        ADI,
        CG,
        GMRES,
        LOBPCG,
        LSMR,
        MINRES,
        SLQ,
        Arnoldi,
        ArnoldiFunction,
        Auto,
        BiCGSTAB,
        BlockCG,
        BlockGMRES,
        Chebyshev,
        CirculantEmbedding,
        FlexibleCG,
        FlexibleGMRES,
        HagerHigham,
        Hutchinson,
        HutchPP,
        IterativeRefinement,
        Lanczos,
        LanczosFunction,
        Method,
        QRCholesky,
        RandomizedSVD,
        RationalKrylov,
        TaylorExp,
        XDiag,
        XTrace,
    )
    from .operators import (
        Operator,
        banded,
        block,
        block_diag,
        circulant,
        dct,
        dense,
        dft,
        diag,
        dst,
        hankel,
        hessian,
        identity,
        identity_like,
        inv,
        jacobian,
        kron,
        kron_sum,
        linear,
        low_rank,
        mapped_direct_sum,
        multi_dot,
        null_space,
        orth_complement,
        orthonormal,
        permutation,
        pinv,
        polar,
        positive_scalar,
        reflective_tridiagonal,
        selection,
        sparse,
        symplectic_form,
        toeplitz,
        triangular,
        tridiagonal_toeplitz,
    )
    from .properties import (
        Property,
        assume,
        diagonally_dominant,
        full_column_rank,
        full_row_rank,
        hermitian,
        invertible,
        isometric,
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
        constrained_solve,
        dense_entries,
        det_polynomial,
        diagonal,
        entries,
        inertia,
        log_pdet,
        logabsdet,
        logdet,
        lstsq,
        norm,
        quadratic_form,
        rcond,
        restricted_logdet,
        sample,
        shifted_solves,
        slogdet,
        solve,
        sqrt_factor,
        svdvals,
        trace,
    )
    from .result import Diagnostics, Result, Status, recover, values
    from .rules import Rules
    from .structure_suggestion import suggest_structure

try:
    __version__ = _version("structax")
except _PackageNotFoundError:
    __version__ = "0+unknown"


def _prepare_results() -> None:
    from . import backends

    backends.prepare_results()


def _result_module():
    module = _import_module(".result", __name__)
    module.defer_result_runtime(_prepare_results)
    return module


def _prepare_tensor_network() -> None:
    _import_module(".algebra.einsum_ops", __name__)


def _operator_exports(module):
    # Plain operators only need algebra's dispatch registrations when a caller
    # uses a tensor method such as op.sum(axis=0).
    _import_module(".operators.base", __name__).defer_tensor_network(_prepare_tensor_network)
    return module


def _prefix_sum_module():
    # The integral dispatch belongs to the family that builds the triangle.
    _import_module(".families.semiseparable", __name__)
    return _import_module(".algebra.axis_ops", __name__)


# `methods` and `queries` import submodules of `operators`. A thread that holds the import
# lock of a submodule while another thread initializes the package deadlocks with it, so
# load the package first.
def _methods_module():
    _import_module(".operators", __name__)
    return _import_module(".methods", __name__)


def _queries_module():
    _import_module(".operators", __name__)
    return _import_module(".queries", __name__)


# Keep imports literal so the architecture checks can follow every lazy edge.
_EXPORTS = {
    name: load
    for load, names in (
        (
            lambda: _import_module(".algebra", __name__),
            "Axis TensorSpace Signature TensorNetwork as_operator einsum sum mean tensordot "
            "inner outer broadcast_to concatenate stack expand_dims squeeze moveaxis swapaxes "
            "reshape repeat tile flip roll pad diff ones ones_like zeros zeros_like",
        ),
        (
            lambda: _import_module(".algebra.axis_ops", __name__),
            "reversal cyclic_shift zero_padding finite_difference",
        ),
        (_prefix_sum_module, "prefix_sum cumsum"),
        (lambda: _import_module(".algebra.builders", __name__), "axis_permutation rowwise_kron"),
        (lambda: _import_module(".algebra.numpy_ops", __name__), "multiply"),
        (lambda: _import_module(".rules.library", __name__), "Library Provider"),
        (
            lambda: _import_module(".api", __name__),
            "compute results plan explain cost factor to_dense batch record_plans "
            "calibrate_hardware default_rules default_library default_codecs",
        ),
        (lambda: _import_module(".backends", __name__), "use_backend"),
        (
            lambda: _import_module(".errors", __name__),
            "StructaxError NumericalError PlanningError SearchBudgetExceeded Unsupported",
        ),
        (
            lambda: _import_module(".families.tensor_network.tensor_ops", __name__),
            "partial_trace cp_unfold tucker_unfold",
        ),
        (lambda: _operator_exports(_import_module(".families.wavelet", __name__)), "wavelet"),
        (
            lambda: _import_module(".functions", __name__),
            "expm logm sqrtm inv_sqrtm fractional_matrix_power sinm cosm sinhm coshm tanhm "
            "matrix_function singular_value_function compatible_solve eigvals eigenpairs "
            "singular_triplets generalized_schur generalized_eigenpairs principal_angles "
            "krylov_projection phi_action chebyshev_action chebyshev_actions spectral_projector "
            "rational_action rational_residuals PartialFraction",
        ),
        (lambda: _import_module(".limits", __name__), "Limits"),
        (
            _methods_module,
            "Method Auto CG MINRES GMRES BiCGSTAB LSMR Chebyshev FlexibleCG FlexibleGMRES "
            "BlockCG BlockGMRES ADI CirculantEmbedding QRCholesky IterativeRefinement "
            "Lanczos LOBPCG Arnoldi "
            "RandomizedSVD LanczosFunction ArnoldiFunction RationalKrylov TaylorExp Hutchinson "
            "HutchPP XTrace XDiag SLQ HagerHigham",
        ),
        (
            lambda: _operator_exports(_import_module(".operators", __name__)),
            "Operator dense diag identity identity_like triangular orthonormal permutation "
            "selection sparse low_rank positive_scalar banded toeplitz circulant hankel "
            "tridiagonal_toeplitz reflective_tridiagonal symplectic_form dft dct dst kron "
            "kron_sum multi_dot block block_diag mapped_direct_sum linear jacobian hessian inv "
            "pinv null_space orth_complement polar",
        ),
        (
            lambda: _import_module(".properties", __name__),
            "Property assume hermitian symmetric positive_definite positive_semidefinite "
            "positive_diagonal diagonally_dominant invertible full_column_rank full_row_rank "
            "unitary isometric normal skew_hermitian symplectic",
        ),
        (
            _queries_module,
            "Query apply solve lstsq shifted_solves quadratic_form dense_entries entries "
            "diagonal trace norm cond rcond logdet logabsdet slogdet log_pdet "
            "constrained_solve restricted_logdet det_polynomial inertia "
            "sqrt_factor sample svdvals",
        ),
        (lambda: _import_module(".result", __name__), "Status"),
        (_result_module, "values recover Result Diagnostics"),
        (lambda: _import_module(".rules", __name__), "Rules"),
        (lambda: _import_module(".structure_suggestion", __name__), "suggest_structure"),
    )
    for name in names.split()
}

_NAMESPACES = {
    "api": lambda: _import_module(".api", __name__),
    "rules": lambda: _import_module(".rules", __name__),
    "structures": lambda: _import_module(".structures", __name__),
    "sparsity": lambda: _import_module(".sparsity", __name__),
    "state_space": lambda: _import_module(".state_space", __name__),
    "preconditioning": lambda: _import_module(".preconditioning", __name__),
    "randomized": lambda: _operator_exports(_import_module(".randomized", __name__)),
    "factor_updates": lambda: _import_module(".factor_updates", __name__),
    "serialization": lambda: _import_module(".serialization", __name__),
    "distributions": lambda: _import_module(".distributions", __name__),
    "riccati": lambda: _import_module(".riccati", __name__),
    "curvature": lambda: _import_module(".curvature", __name__),
    "implicit": lambda: _import_module(".implicit", __name__),
    "scaling": lambda: _import_module(".scaling", __name__),
    "interop": lambda: _import_module(".interop", __name__),
}

__all__ = [
    # 1. Tensors and networks (36)
    "Axis",
    "TensorSpace",
    "Signature",
    "TensorNetwork",
    "as_operator",
    "einsum",
    "sum",
    "mean",
    "multiply",
    "tensordot",
    "inner",
    "outer",
    "broadcast_to",
    "concatenate",
    "stack",
    "expand_dims",
    "squeeze",
    "moveaxis",
    "swapaxes",
    "reshape",
    "repeat",
    "tile",
    "flip",
    "roll",
    "pad",
    "diff",
    "cumsum",
    "ones",
    "ones_like",
    "zeros",
    "zeros_like",
    "partial_trace",
    "axis_permutation",
    "rowwise_kron",
    "cp_unfold",
    "tucker_unfold",
    # 2. Operators and builders (37)
    "Operator",
    "dense",
    "diag",
    "identity",
    "identity_like",
    "triangular",
    "orthonormal",
    "permutation",
    "selection",
    "sparse",
    "low_rank",
    "positive_scalar",
    "reversal",
    "cyclic_shift",
    "zero_padding",
    "finite_difference",
    "prefix_sum",
    "banded",
    "toeplitz",
    "circulant",
    "hankel",
    "tridiagonal_toeplitz",
    "reflective_tridiagonal",
    "symplectic_form",
    "dft",
    "dct",
    "dst",
    "wavelet",
    "kron",
    "kron_sum",
    "multi_dot",
    "block",
    "block_diag",
    "mapped_direct_sum",
    "linear",
    "jacobian",
    "hessian",
    # 3. Matrix functions (18)
    "inv",
    "pinv",
    "null_space",
    "orth_complement",
    "polar",
    "expm",
    "logm",
    "sqrtm",
    "inv_sqrtm",
    "fractional_matrix_power",
    "sinm",
    "cosm",
    "sinhm",
    "coshm",
    "tanhm",
    "matrix_function",
    "singular_value_function",
    "spectral_projector",
    # 4. Properties (16)
    "Property",
    "assume",
    "hermitian",
    "symmetric",
    "positive_definite",
    "positive_semidefinite",
    "positive_diagonal",
    "diagonally_dominant",
    "invertible",
    "full_column_rank",
    "full_row_rank",
    "unitary",
    "isometric",
    "normal",
    "skew_hermitian",
    "symplectic",
    # 5. Queries (38)
    "Query",
    "apply",
    "solve",
    "lstsq",
    "compatible_solve",
    "constrained_solve",
    "shifted_solves",
    "quadratic_form",
    "dense_entries",
    "entries",
    "diagonal",
    "trace",
    "norm",
    "cond",
    "rcond",
    "logdet",
    "logabsdet",
    "slogdet",
    "log_pdet",
    "restricted_logdet",
    "det_polynomial",
    "inertia",
    "sqrt_factor",
    "sample",
    "eigvals",
    "svdvals",
    "eigenpairs",
    "singular_triplets",
    "generalized_schur",
    "generalized_eigenpairs",
    "principal_angles",
    "krylov_projection",
    "phi_action",
    "chebyshev_action",
    "chebyshev_actions",
    "rational_action",
    "rational_residuals",
    "PartialFraction",
    # 6. Methods (30)
    "Method",
    "Auto",
    "CG",
    "MINRES",
    "GMRES",
    "BiCGSTAB",
    "LSMR",
    "Chebyshev",
    "FlexibleCG",
    "FlexibleGMRES",
    "BlockCG",
    "BlockGMRES",
    "ADI",
    "CirculantEmbedding",
    "QRCholesky",
    "IterativeRefinement",
    "Lanczos",
    "LOBPCG",
    "Arnoldi",
    "RandomizedSVD",
    "LanczosFunction",
    "ArnoldiFunction",
    "RationalKrylov",
    "TaylorExp",
    "Hutchinson",
    "HutchPP",
    "XTrace",
    "XDiag",
    "SLQ",
    "HagerHigham",
    # 7. Entry points (23)
    "compute",
    "results",
    "values",
    "recover",
    "plan",
    "explain",
    "cost",
    "factor",
    "to_dense",
    "batch",
    "record_plans",
    "suggest_structure",
    "calibrate_hardware",
    "Limits",
    "Result",
    "Status",
    "Diagnostics",
    "Rules",
    "default_rules",
    "Library",
    "Provider",
    "default_library",
    "default_codecs",
    "use_backend",
    # 8. Errors (5)
    "StructaxError",
    "NumericalError",
    "PlanningError",
    "SearchBudgetExceeded",
    "Unsupported",
    # 9. Sub-namespaces (15)
    "api",
    "rules",
    "structures",
    "sparsity",
    "state_space",
    "preconditioning",
    "randomized",
    "factor_updates",
    "serialization",
    "distributions",
    "riccati",
    "curvature",
    "implicit",
    "scaling",
    "interop",
]


def __getattr__(name: str):
    if name == "facade":
        obj = _import_module(".facade", __name__)
    elif name in _NAMESPACES:
        obj = _NAMESPACES[name]()
    elif name in _EXPORTS:
        obj = getattr(_EXPORTS[name](), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = obj
    return obj


def __dir__():
    return sorted([*__all__, "__version__"])
