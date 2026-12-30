"""Structured linear algebra planned from operator structure and requested queries."""

from importlib import import_module as _import_module
from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _version
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import (
        api,
        curvature,
        distributions,
        factor_updates,
        implicit,
        interop,
        linalg,
        methods,
        preconditioning,
        properties,
        randomized,
        riccati,
        rules,
        scaling,
        serialization,
        sparsity,
        state_space,
        structures,
        tensor_ops,
    )
    from .algebra import einsum
    from .api import batch, compute, cost, explain, factor, plan, results, to_dense
    from .backends import use_backend
    from .certification import Certification, CertificationLevel, certify
    from .errors import (
        NumericalError,
        PlanningError,
        SearchBudgetExceeded,
        StructaxError,
        Unsupported,
    )
    from .functions.matrix_functions import expm
    from .functions.spectral import eigenpairs, eigvals, singular_triplets
    from .limits import Limits
    from .operators import (
        Operator,
        banded,
        block,
        block_diag,
        circulant,
        dense,
        diag,
        hessian,
        identity,
        inv,
        jacobian,
        kron,
        kron_sum,
        linear,
        low_rank,
        orthonormal,
        permutation,
        pinv,
        positive_scalar,
        selection,
        sparse,
        toeplitz,
        triangular,
    )
    from .properties import (
        assume,
        hermitian,
        invertible,
        positive_definite,
        positive_semidefinite,
        symmetric,
    )
    from .queries import (
        apply,
        diagonal,
        logabsdet,
        logdet,
        lstsq,
        norm,
        quadratic_form,
        sample,
        slogdet,
        solve,
        svdvals,
        trace,
    )
    from .result import Diagnostics, Result, Status, recover, stop_gradient, values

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
        (lambda: _import_module(".algebra", __name__), "einsum"),
        (
            lambda: _import_module(".api", __name__),
            "compute results plan explain cost factor to_dense batch",
        ),
        (lambda: _import_module(".backends", __name__), "use_backend"),
        (
            lambda: _import_module(".certification", __name__),
            "certify Certification CertificationLevel",
        ),
        (
            lambda: _import_module(".errors", __name__),
            "StructaxError NumericalError PlanningError SearchBudgetExceeded Unsupported",
        ),
        (
            lambda: _import_module(".functions", __name__),
            "expm eigvals eigenpairs singular_triplets",
        ),
        (lambda: _import_module(".limits", __name__), "Limits"),
        (
            lambda: _operator_exports(_import_module(".operators", __name__)),
            "Operator dense diag identity triangular orthonormal permutation selection sparse "
            "low_rank positive_scalar banded toeplitz circulant kron kron_sum block block_diag "
            "linear jacobian hessian inv pinv",
        ),
        (
            lambda: _import_module(".properties", __name__),
            "assume hermitian symmetric positive_definite positive_semidefinite invertible",
        ),
        (
            _queries_module,
            "apply solve lstsq quadratic_form diagonal trace norm "
            "logdet logabsdet slogdet sample svdvals",
        ),
        (lambda: _import_module(".result", __name__), "Status"),
        (_result_module, "values recover stop_gradient Result Diagnostics"),
    )
    for name in names.split()
}

_NAMESPACES = {
    "api": lambda: _import_module(".api", __name__),
    "rules": lambda: _import_module(".rules", __name__),
    "structures": lambda: _operator_exports(_import_module(".structures", __name__)),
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
    "tensor_ops": lambda: _import_module(".tensor_ops", __name__),
    "linalg": lambda: _import_module(".linalg", __name__),
    "methods": _methods_module,
    "properties": lambda: _import_module(".properties", __name__),
}

__all__ = [
    "compute",
    "results",
    "values",
    "recover",
    "stop_gradient",
    "plan",
    "explain",
    "cost",
    "factor",
    "to_dense",
    "batch",
    "Limits",
    "Result",
    "Status",
    "Diagnostics",
    "certify",
    "Certification",
    "CertificationLevel",
    "use_backend",
    "StructaxError",
    "NumericalError",
    "PlanningError",
    "SearchBudgetExceeded",
    "Unsupported",
    "Operator",
    "dense",
    "diag",
    "identity",
    "triangular",
    "orthonormal",
    "permutation",
    "selection",
    "sparse",
    "low_rank",
    "positive_scalar",
    "banded",
    "toeplitz",
    "circulant",
    "kron",
    "kron_sum",
    "block",
    "block_diag",
    "linear",
    "jacobian",
    "hessian",
    "inv",
    "pinv",
    "expm",
    "einsum",
    "assume",
    "hermitian",
    "symmetric",
    "positive_definite",
    "positive_semidefinite",
    "invertible",
    "apply",
    "solve",
    "lstsq",
    "quadratic_form",
    "diagonal",
    "trace",
    "norm",
    "logdet",
    "logabsdet",
    "slogdet",
    "sample",
    "eigvals",
    "svdvals",
    "eigenpairs",
    "singular_triplets",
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
    "tensor_ops",
    "linalg",
    "methods",
    "properties",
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
