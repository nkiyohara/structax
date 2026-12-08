"""Complete backend kernel initialization, independent of rule discovery."""

from functools import partial

from .adi import register_adi
from .banded_spectral import register_banded_spectral
from .core_solve import register_core_solve
from .displacement import register_displacement
from .factor_updates import register_factor_updates
from .hierarchical import register_hierarchical
from .kron_multi import register_kron_multi
from .pencils import register_pencils
from .scans import register_scans
from .semisep_mimo import register_semisep_mimo
from .toeplitz import register_toeplitz


def initialize_kernels(backend, krylov, dtype_of, *, scan):
    """Install composite routines before a backend is exposed to callers."""
    for name in (
        "shifted_gmres",
        "iterative_solve",
        "warm_lsmr",
        "bicgstab",
        "chebyshev",
        "flexible_cg",
        "generalized_lobpcg",
        "arnoldi_projection",
        "shifted_lanczos",
        "chebyshev_stream",
        "taylor_exp_action",
    ):
        backend.kernels[name] = getattr(krylov, name)
    backend.kernels["restarted_arnoldi"] = partial(
        krylov.restarted_arnoldi, schur=backend.kernels["schur"]
    )
    register_pencils(backend)
    register_scans(backend, scan)
    register_displacement(backend, dtype_of)
    register_core_solve(backend, dtype_of)
    register_adi(backend)
    register_toeplitz(backend, dtype_of)
    register_banded_spectral(backend, dtype_of)
    register_semisep_mimo(backend, dtype_of)
    register_hierarchical(backend, dtype_of)
    register_factor_updates(backend, dtype_of)
    register_kron_multi(backend, dtype_of)
