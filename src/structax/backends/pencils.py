"""Host LAPACK implementations for general complex matrix pencils.

These routines do not invert B. JAX calls them through a CPU callback; the
PyTorch adapter explicitly requires eager CPU tensors.
"""

from functools import partial

import numpy as np

from ..errors import Unsupported


def _unresolved(dtype, *shapes):
    return *(np.full(shape, np.nan, dtype=dtype) for shape in shapes), np.int32(2)


def qz(a, b):
    """Return complex S, T, Q, Z and a status for Qᴴ A Z = S, Qᴴ B Z = T."""
    from scipy import linalg

    a, b = np.asarray(a), np.asarray(b)
    dtype = np.result_type(a, b, np.complex64)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return _unresolved(dtype, *(a.shape,) * 4)
    if not len(a):
        return *(np.empty(a.shape, dtype=dtype) for _ in range(4)), np.int32(0)
    try:
        parts = linalg.qz(a, b, output="complex", check_finite=False)
    except np.linalg.LinAlgError:
        return _unresolved(dtype, *(a.shape,) * 4)
    if not all(np.isfinite(x).all() for x in parts):
        return _unresolved(dtype, *(a.shape,) * 4)
    return *(np.asarray(x, dtype=dtype) for x in parts), np.int32(0)


def pencil_vectors(s, t):
    """Homogeneous eigenvalues and unit right eigenvectors of a triangular pencil."""
    from scipy import linalg

    s, t = np.asarray(s), np.asarray(t)
    dtype = np.result_type(s, t, np.complex64)
    if not (np.isfinite(s).all() and np.isfinite(t).all()):
        return _unresolved(dtype, (2, len(s)), s.shape)
    if not len(s):
        return np.empty((2, 0), dtype=dtype), np.empty(s.shape, dtype=dtype), np.int32(0)
    try:
        values, right = linalg.eig(s, t, homogeneous_eigvals=True, check_finite=False)
    except np.linalg.LinAlgError:
        return _unresolved(dtype, (2, len(s)), s.shape)
    return values.astype(dtype), right.astype(dtype), np.int32(0)


def _jax_callback(a, b, *, routine):
    import jax

    dtype = np.result_type(a.dtype, b.dtype, np.complex64)
    matrix = jax.ShapeDtypeStruct(a.shape, dtype)
    parts = (matrix,) * 4 if routine is qz else (jax.ShapeDtypeStruct((2, len(a)), dtype), matrix)
    return jax.pure_callback(
        routine, (*parts, jax.ShapeDtypeStruct((), np.int32)), a, b, vmap_method="sequential"
    )


def _torch_host(a, b, *, routine):
    import torch

    from .torch_lapack import _eager_cpu

    if (
        torch.compiler.is_compiling()
        or torch.jit.is_tracing()
        or torch._C._are_functorch_transforms_active()
        or not all(_eager_cpu(x) for x in (a, b))
    ):
        raise Unsupported("Generalized Schur kernels require eager CPU PyTorch")
    return tuple(torch.as_tensor(v) for v in routine(a.numpy(force=True), b.numpy(force=True)))


def register_pencils(backend):
    """Install homogeneous LAPACK routines without loading optional backends."""
    adapter = {"torch": _torch_host, "jax": _jax_callback}.get(backend.name)
    for routine in (qz, pencil_vectors):
        backend.kernels[routine.__name__] = (
            partial(adapter, routine=routine) if adapter else routine
        )
