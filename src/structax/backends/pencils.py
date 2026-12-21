"""Host LAPACK implementations for general complex matrix pencils.

These routines do not invert B. They always run on the host CPU. JAX reaches them
through a callback, and the PyTorch adapter explicitly requires eager CPU tensors.
"""

from functools import partial

import numpy as np

from ..errors import Unsupported
from .table import HOST_PENCILS


def _unresolved(dtype, *shapes):
    return *(np.full(shape, np.nan, dtype=dtype) for shape in shapes), np.int32(2)


def _component_max(x):
    return max(np.abs(x.real).max(), np.abs(x.imag).max())


def _ldexp(x, exponent):
    # JAX 0.10 runs host callbacks on a thread that flushes subnormal numbers, also in a
    # product with one, so a zero exponent leaves the entries as they are.
    if not exponent:
        return x
    if not np.iscomplexobj(x):
        return np.ldexp(x, exponent)
    result = np.empty_like(x)
    result.real, result.imag = np.ldexp(x.real, exponent), np.ldexp(x.imag, exponent)
    return result


def _balanced(x):
    """The matrix divided by the power of two above its largest real or imaginary part."""
    exponent = int(np.frexp(_component_max(x))[1])
    return _ldexp(x, -exponent), exponent


def _any_subnormal(parts):
    """Whether a real array stores a subnormal number, from its bits, which a thread that
    flushes those reads as zero in a comparison."""
    unsigned = f"u{parts.dtype.itemsize}"
    magnitude = parts.view(unsigned) << 1
    normal = np.asarray(np.finfo(parts.dtype).tiny, parts.dtype).view(unsigned) << 1
    return bool(np.any((magnitude > 0) & (magnitude < normal)))


def _in_range(x):
    """The matrix moved by a power of two only as far as its largest entry needs.

    The largest real or imaginary part ends below 2^L, with L = -minexp / 2 - nmant - 2,
    just under the size 2^39 or 2^458 above which LAPACK scales a matrix by itself in
    single or double precision, so that a matrix and its scaled copies give the same
    result. A move down that brings the smallest nonzero part within 1 / ε of the
    smallest normal number does not happen: LAPACK sets a diagonal entry of T no larger
    than that number to zero. LAPACK then scales the matrix as it would by itself. A
    matrix with a subnormal part does not move either way, since JAX 0.10 runs this on
    a thread that flushes it in the product.
    """
    info = np.finfo(x.real.dtype)
    limit = -info.minexp // 2 - info.nmant - 2
    parts = np.abs(np.concatenate((x.real.ravel(), x.imag.ravel())))
    nonzero = parts[parts > 0]
    if not len(nonzero):
        return x, 0
    largest, smallest = (int(np.frexp(v)[1]) for v in (nonzero.max(), nonzero.min()))
    shift = int(np.clip(largest, -limit, limit)) - largest
    if _any_subnormal(parts) or (shift < 0 and smallest - 1 + shift < info.minexp + info.nmant + 1):
        shift = 0
    return _ldexp(x, shift), -shift


def qz(a, b):
    """Return complex S, T, Q, Z and a status for Qᴴ A Z = S, Qᴴ B Z = T."""
    from scipy import linalg

    a, b = np.asarray(a), np.asarray(b)
    dtype = np.result_type(a, b, np.complex64)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return _unresolved(dtype, *(a.shape,) * 4)
    if not len(a):
        return *(np.empty(a.shape, dtype=dtype) for _ in range(4)), np.int32(0)
    (a, power_a), (b, power_b) = _in_range(a), _in_range(b)
    try:
        s, t, q, z = linalg.qz(a, b, output="complex", check_finite=False)
    except np.linalg.LinAlgError:
        return _unresolved(dtype, *(a.shape,) * 4)
    with np.errstate(over="ignore"):
        parts = _ldexp(s, power_a), _ldexp(t, power_b), q, z
    if not all(np.isfinite(x).all() for x in parts):
        return _unresolved(dtype, *(a.shape,) * 4)
    return *(np.asarray(x, dtype=dtype) for x in parts), np.int32(0)


def _right_vectors(s, t):
    """Unit right eigenvectors of an upper triangular pair with entries of order one.

    All columns are substituted together, one row at a time, as TGEVC does for a single
    column. A pivot below roundoff is raised to it, so that a repeated root gives an
    eigenvector of a pair that differs by roundoff.
    """
    n = len(s)
    eps = np.finfo(s.dtype).eps
    alpha, beta = s.diagonal(), t.diagonal()
    size = np.maximum(np.abs(alpha), np.abs(beta))
    size = np.where(size > 0, size, 1)
    alpha, beta = alpha / size, beta / size
    vectors = np.eye(n, dtype=s.dtype, order="F")
    for i in range(n - 2, -1, -1):
        later = slice(i + 1, None)
        found = vectors[later, later]
        rhs = beta[later] * (s[i, later] @ found) - alpha[later] * (t[i, later] @ found)
        pivot = beta[later] * s[i, i] - alpha[later] * t[i, i]
        entry = -rhs / np.where(np.abs(pivot) < eps, eps, pivot)
        vectors[i, later] = entry
        magnitude = np.abs(entry)
        for j in np.flatnonzero(magnitude > 1 / eps):
            vectors[i : i + j + 2, i + 1 + j] /= magnitude[j]
    vectors /= np.abs(vectors).max(axis=0)
    return vectors / np.linalg.norm(vectors, axis=0)


def _regularity(linalg, s, t):
    """A lower bound on σ_min(c S − d T) for one unit pair (c, d), with ‖S‖ = ‖T‖ = 1.

    The determinant of a singular pencil vanishes at every (c, d), so a positive value
    proves that the pencil is regular. Each of the n eigenvalues can spoil at most one of
    2 n + 1 separated points of the Riemann sphere, so a good pair is among them.
    """
    count = 2 * len(s) + 1
    index = np.arange(count)
    height = (2 * index + 1) / count - 1
    c = np.sqrt((1 + height) / 2)
    d = np.sqrt((1 - height) / 2) * np.exp(1j * np.pi * (3 - np.sqrt(5)) * index)
    c, d = c.astype(s.dtype), d.astype(s.dtype)
    gaps = np.abs(np.outer(c, s.diagonal()) - np.outer(d, t.diagonal())).min(axis=1)
    best = int(np.argmax(gaps))
    if not gaps[best]:
        return 0.0
    member = c[best] * s - d[best] * t
    with np.errstate(all="ignore"):
        inverse = linalg.solve_triangular(member, np.eye(len(s), dtype=s.dtype), check_finite=False)
        size = np.linalg.norm(inverse)
    return 1 / size if np.isfinite(size) else 0.0


def pencil_vectors(s, t):
    """Unit right eigenvectors W of an upper triangular pair, and its regularity.

    The second result is positive only for a regular pencil. It is the smallest singular
    value of one member c S − d T, relative to the Frobenius norms of S and T.
    """
    from scipy import linalg

    s, t = np.asarray(s), np.asarray(t)
    dtype = np.result_type(s, t, np.complex64)
    real = np.empty((), dtype=dtype).real.dtype
    if not (np.isfinite(s).all() and np.isfinite(t).all()):
        return _unresolved(dtype, s.shape)[0], np.full((), np.nan, dtype=real), np.int32(2)
    if not len(s):
        return np.empty(s.shape, dtype=dtype), np.ones((), dtype=real), np.int32(0)
    s, t = (_balanced(np.triu(x).astype(dtype))[0] for x in (s, t))
    vectors = _right_vectors(s, t)
    s, t = (x / max(np.linalg.norm(x), np.finfo(real).tiny) for x in (s, t))
    margin = np.asarray(_regularity(linalg, s, t), dtype=real)
    if not np.isfinite(vectors).all():
        return _unresolved(dtype, s.shape)[0], margin, np.int32(2)
    return vectors, margin, np.int32(0)


def _jax_callback(a, b, *, routine):
    import jax

    dtype = np.result_type(a.dtype, b.dtype, np.complex64)
    matrix = jax.ShapeDtypeStruct(a.shape, dtype)
    margin = jax.ShapeDtypeStruct((), np.empty((), dtype=dtype).real.dtype)
    parts = (matrix,) * 4 if routine is qz else (matrix, margin)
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
    routines = {"qz": qz, "pencil_vectors": pencil_vectors}
    for name in HOST_PENCILS:
        routine = routines[name]
        backend.kernels[name] = partial(adapter, routine=routine) if adapter else routine
