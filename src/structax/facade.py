"""Resolve the public interface through the package's lazy loaders."""

import sys as _sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import ModuleType

    from . import (
        api,
        linalg,
        methods,
        preconditioning,
        properties,
        rules,
        serialization,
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

    # Optional domains are loaded only by the package.
    curvature: ModuleType
    distributions: ModuleType
    factor_updates: ModuleType
    implicit: ModuleType
    interop: ModuleType
    randomized: ModuleType
    riccati: ModuleType
    scaling: ModuleType
    sparsity: ModuleType
    state_space: ModuleType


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
    package = _sys.modules[__package__]
    if name in package.__all__:
        obj = getattr(package, name)
        globals()[name] = obj
        return obj
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
