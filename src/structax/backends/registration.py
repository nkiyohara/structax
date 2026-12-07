"""Complete backend kernel initialization, independent of rule discovery."""

from functools import partial

from .adi import register_adi
from .core_solve import register_core_solve
from .displacement import register_displacement
from .scans import register_scans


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
    register_scans(backend, scan)
    register_displacement(backend, dtype_of)
    register_core_solve(backend, dtype_of)
    register_adi(backend)
