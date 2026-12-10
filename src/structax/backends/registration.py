"""Complete backend kernel initialization, independent of rule discovery."""

from functools import partial
from threading import RLock
from weakref import WeakSet

import numpy as np

from .adi import register_adi
from .core_solve import register_core_solve
from .kron_multi import register_kron_multi
from .pencils import register_pencils
from .scans import register_scans

# Declarations and optional backends can load in either order. Bind each shared
# implementation to the same primitive table that the IR interpreter selected.
_composites = {}
_instances = WeakSet()
_lock = RLock()


def register_composite(name, bind):
    """Add a portable instruction to existing and future backend instances."""
    with _lock:
        _composites[name] = bind
        for backend in _instances:
            backend.kernels[name] = bind(backend)


def _dense_linalg(backend):
    """Normalize native batched solve failures and matrix exponential names."""
    if backend.name == "jax":
        import jax.numpy as xp
        from jax.scipy.linalg import expm
    elif backend.name == "torch":
        import torch as xp
        from torch import matrix_exp as expm
    else:
        from scipy.linalg import expm

        xp = np

    def solve_checked(matrix, rhs):
        if backend.name == "torch":
            value, info = xp.linalg.solve_ex(matrix, rhs)
            return value, xp.all(info == 0) & xp.all(xp.isfinite(value))
        try:
            value = xp.linalg.solve(matrix, rhs)
        except np.linalg.LinAlgError:
            return xp.full_like(rhs, float("nan")), xp.asarray(False)
        return value, xp.all(xp.isfinite(value))

    return {"solve_checked": solve_checked, "matrix_exp": expm}


def initialize_kernels(backend, krylov, dtype_of, *, scan):
    """Install composite routines before a backend is exposed to callers."""
    backend.kernels["scan"] = scan
    backend.kernels["dtype_of"] = dtype_of
    backend.kernels.update(_dense_linalg(backend))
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
    register_core_solve(backend, dtype_of)
    register_adi(backend)
    register_kron_multi(backend, dtype_of)
    if backend.name == "torch":
        # The table in backends.torch stays free of this kernel's recurrences.
        from .torch_banded import hermitian_banded_eigh

        backend.kernels["hermitian_banded_eigh"] = hermitian_banded_eigh
    with _lock:
        backend.kernels.update({name: bind(backend) for name, bind in _composites.items()})
        _instances.add(backend)
