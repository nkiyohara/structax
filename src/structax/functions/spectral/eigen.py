"""Eigenpair rules for Hermitian and general operators."""

from ... import checks, kernels
from ...calculus.named import apply_preconditioner, ritz_count, start_vector
from ...calculus.schur_values import magnitude_order, real_schur_blocks, schur_eigenvalues
from ...errors import Unsupported
from ...ir import ask, guard, measure, require, verify_promise
from ...methods import LOBPCG, Arnoldi, Lanczos, iteration_tolerance
from ...operators import DFT, Array, Operator, Triangular
from ...properties import hermitian, normal
from ...queries import complex_dtype, diagonal, real_dtype, working_precision
from ...result import Status
from ...rules import forms as factored_forms
from ...rules.core import properties_of, reduction
from ...rules.forwarding import as_original
from ._common import (
    _GOLUB,
    _KRYLOV_SCHUR,
    _accurate,
    _action,
    _adjoint,
    _algebraic_order,
    _columns,
    _finite,
    _nonzero,
    _orthonormal,
    _phase,
    _real_fourier_columns,
    _relation_tolerance,
    _structure_tolerance,
    matrix_array,
)
from .krylov import restarted_arnoldi
from .queries import Eigenpairs, End, _Pencil


def _form(shape):
    return lambda a: (factored_forms.FormRequest(a, shape),)


def _normalize(x):
    exponent, length = checks.scaled_length(x)
    return kernels.ldexp(x, -exponent) / _nonzero(length)


def _hermitian_basis(a, basis):
    dtype = working_precision(a)
    if dtype != real_dtype(a) or working_precision(basis) == real_dtype(basis):
        return matrix_array(basis, dtype)
    if not isinstance(basis, DFT):
        raise Unsupported("a real Hermitian spectrum needs an eigen form with a real basis")
    # The conjugate DFT columns of a real Hermitian circulant share an
    # eigenvalue. Take their real cosine and sine combinations.
    vectors = matrix_array(basis, complex_dtype(a))
    return _real_fourier_columns(vectors)


def _unit_columns(vectors):
    error = kernels.abs(checks.column_norm(vectors) - 1)
    return kernels.all(error <= checks.orthogonality_tolerance(vectors.shape[0], vectors.dtype))


def _ordinary(a):
    return not isinstance(a, _Pencil)


def _ritz_pairs(result, count):
    measure("iterations", result.iterations)
    values, vectors = result.values[:count], result.vectors[:, :count]
    valid = require(
        kernels.all(result.converged[:count]) & _orthonormal(vectors), Status.NOT_CONVERGED
    )
    return guard(values, valid), vectors * _phase(vectors)


def _rotate_pairs(matrix, basis, starts, x, y):
    """Apply disjoint adjacent unitary rotations to a Schur form and its basis."""
    n = matrix.shape[0]
    rows = kernels.arange(starts, n=n)
    ends = kernels.pad(starts[:-1], before=1)
    previous_x = kernels.pad(x[:-1], before=1)
    previous_y = kernels.pad(y[:-1], before=1)
    partner = rows + kernels.where(starts, 1, kernels.where(ends, -1, 0))
    diagonal = kernels.where(starts, x, kernels.where(ends, previous_x.conj(), 1))
    off = kernels.where(starts, y, kernels.where(ends, -previous_y.conj(), 0))

    def rotate(a):
        return a * diagonal + _columns(a, partner) * off

    return _adjoint(rotate(_adjoint(rotate(matrix)))), rotate(basis)


def _pair_rotation(x, y):
    xy = kernels.concatenate((x[None, :], y[None, :]), axis=0)
    unit = _normalize(xy)
    return unit[0], kernels.where(kernels.eq(kernels.abs(x) + kernels.abs(y), 0), 1, unit[1])


def _complex_schur(core, basis):
    """Convert real 2×2 Schur blocks to complex triangular form."""
    n = core.shape[0]
    dtype = _complex_dtype_from(core)
    basis = as_original(basis, dtype)
    if core.dtype.kind == "c" or int(n) < 2:
        return as_original(core, dtype), basis

    index = kernels.arange(core, n=n)
    starts, _, _, half_difference, root, b, c = real_schur_blocks(core)
    x1, y1 = as_original(b, dtype), root - half_difference
    x2, y2 = root + half_difference, as_original(c, dtype)
    first = kernels.abs(x1) + kernels.abs(y1) >= kernels.abs(x2) + kernels.abs(y2)
    x, y = _pair_rotation(kernels.where(first, x1, x2), kernels.where(first, y1, y2))
    triangular, basis = _rotate_pairs(as_original(core, dtype), basis, starts, x, y)
    values = schur_eigenvalues(core)
    return kernels.where(
        kernels.eq(index[:, None], index), values, kernels.triu(triangular, k=1)
    ), basis


def _complex_dtype_from(value):
    return kernels.resolve_dtype("complex", (value,), value.dtype)


def _schur_vectors(core):
    """Back-substitute all right eigenvectors of an upper triangular Schur core."""
    n = core.shape[0]
    values = kernels.diagonal(core)
    indices = kernels.arange(core, n=n)
    vectors = kernels.zeros((0, n), dtype=core.dtype, like=core)
    valid = kernels.isfinite(values)
    separation = checks.gap_tolerance(n, core.dtype)
    rounding = checks.relation_tolerance(n, core.dtype)
    for i in reversed(range(int(n))):
        rhs = core[i, i + 1 :] @ vectors if i + 1 < int(n) else values * 0
        gap = values - values[i]
        resolvable = kernels.abs(gap) > separation
        later = indices > i
        scale = kernels.maximum(1, checks.column_norm(vectors))
        valid = valid & kernels.where(
            later,
            kernels.where(resolvable, True, kernels.abs(rhs) <= rounding * scale),
            True,
        )
        entry = rhs / kernels.where(resolvable, gap, 1)
        entry = kernels.where(later & resolvable, entry, kernels.eq(indices, i))
        vectors = kernels.concatenate((entry[None, :], vectors), axis=0)
        vectors = vectors / kernels.maximum(1, kernels.abs(entry))
    return values, _normalize(vectors), valid


def _upper_core(form, dtype):
    """The entries of a Schur core as an upper triangle of real blocks, with its basis."""
    basis, core = factored_forms.schur.parts(form)
    vectors, entries = matrix_array(basis, dtype), matrix_array(core, dtype)
    transposed = core.orientation in ("transpose", "adjoint")
    if transposed != (isinstance(core, Triangular) and core.lower):
        entries, vectors = entries[::-1, ::-1], vectors[:, ::-1]
    return entries, vectors


def _scaled_schur(core, basis):
    scale = _nonzero(kernels.max(kernels.abs(core)))
    upper, basis = _complex_schur(core / scale, basis)
    return upper, basis, scale


@reduction(
    Eigenpairs,
    where=_ordinary,
    when=hermitian,
    forms=_form(factored_forms.eigen),
    proof="Structax.Dense.eigh",
    reference=f"{_GOLUB}, §8",
)
def hermitian_eigenpairs(a: Operator, forms, k: int | None, which: End):
    """Read an orthonormal eigenbasis, and check Hermiticity and the eigenpair equations."""
    basis, middle = factored_forms.eigen.parts(forms[0])
    values = as_original(ask(diagonal(middle)), real_dtype(a))
    vectors = _hermitian_basis(a, basis)
    if not int(a.shape[0]):
        return values, vectors
    vectors = vectors * _phase(vectors)
    images = _action(a, vectors)
    projected = _adjoint(vectors) @ images
    rounding = _relation_tolerance(a, vectors.dtype)
    valid_basis = _orthonormal(vectors)
    finite = _finite(values, vectors, images, projected)
    scale = kernels.max(kernels.abs(projected))
    symmetric = kernels.all(
        kernels.abs(projected - _adjoint(projected))
        <= _structure_tolerance(a, vectors.dtype) * scale
    )
    promise = verify_promise(hermitian, a, kernels.where(valid_basis & finite, symmetric, True))
    valid = require(
        finite & valid_basis & _accurate(a, images, vectors, vectors * values, rounding)
    )
    order = _algebraic_order(values, k, which)
    return guard(kernels.gather(values, order), valid, promise), _columns(vectors, order)


@reduction(
    Eigenpairs,
    where=_ordinary,
    forms=_form(factored_forms.schur),
    proof="Structax.Spectral.eigenpairs_schur",
    reference=f"{_GOLUB}, §§7.4–7.6",
)
def general_eigenpairs(a: Operator, forms, k: int | None, which: End):
    """Back-substitute Schur eigenvectors and check them on the original operator."""
    properties = properties_of(a)
    if hermitian in properties:
        raise Unsupported("Hermitian eigenpairs need an orthonormal eigen form")
    entries, vectors = _upper_core(forms[0], working_precision(a))
    if not int(a.shape[0]):
        return as_original(kernels.diagonal(entries), complex_dtype(a)), as_original(
            vectors, complex_dtype(a)
        )
    upper, vectors, scale = _scaled_schur(entries, vectors)
    normality = ()
    if normal in properties:
        diagonal = kernels.triu(upper, k=1)
        normality = (
            verify_promise(
                normal,
                a,
                kernels.where(
                    _finite(upper),
                    kernels.all(kernels.abs(diagonal) <= _structure_tolerance(a, upper.dtype)),
                    True,
                ),
            ),
        )
    values, coordinates, resolved = _schur_vectors(upper)
    order = magnitude_order(values, "largest" if k is None else which)[:k]
    values = kernels.gather(values, order) * scale
    vectors = _normalize(vectors @ _columns(coordinates, order))
    vectors = vectors * _phase(vectors)
    valid_basis = _orthonormal(vectors) if normal in properties else _unit_columns(vectors)
    valid = require(
        kernels.all(kernels.gather(resolved, order))
        & _finite(values, vectors)
        & valid_basis
        & _accurate(
            a, _action(a, vectors), vectors, vectors * values, _relation_tolerance(a, vectors.dtype)
        )
    )
    return guard(values, valid, *normality), vectors


@reduction(
    Eigenpairs,
    when=hermitian,
    method=Lanczos,
    proof="Structax.Spectral.lanczos_eigenpairs",
    reference="C. Lanczos, J. Res. NBS 45 (1950)",
)
def lanczos_eigenpairs(a: Operator, k: int, which: End, method: Lanczos, key: Array):
    """Read the extreme Ritz pairs from the Hermitian Lanczos iteration."""
    n = int(a.shape[0])
    start = start_vector(a, key, a.shape[:1])
    largest = which == "largest"
    result = kernels.lanczos(
        lambda x: _action(a, x),
        start,
        k=ritz_count(k, n),
        largest=largest,
        rtol=iteration_tolerance(method, start.dtype),
        max_iterations=n if method.max_iterations is None else method.max_iterations,
    )
    return _ritz_pairs(result, k)


@reduction(
    Eigenpairs,
    where=_ordinary,
    when=hermitian,
    method=LOBPCG,
    proof="Structax.Spectral.lobpcg_eigenpairs",
    reference="A. V. Knyazev, SIAM J. Sci. Comput. 23 (2001)",
)
def lobpcg_eigenpairs(a: Operator, k: int, which: End, method: LOBPCG, key: Array):
    """Read the extreme Ritz pairs from a preconditioned Hermitian block iteration."""
    n = int(a.shape[0])
    start = start_vector(a, key, (a.shape[0], ritz_count(k, n)))
    largest = which == "largest"
    result = kernels.lobpcg(
        lambda x: _action(a, x),
        start,
        precondition=apply_preconditioner(method),
        largest=largest,
        rtol=iteration_tolerance(method, start.dtype),
        max_iterations=10 * n if method.max_iterations is None else method.max_iterations,
    )
    return _ritz_pairs(result, k)


@reduction(
    Eigenpairs,
    method=Arnoldi,
    proof="Structax.Spectral.arnoldi_eigenpairs",
    reference=_KRYLOV_SCHUR,
)
def arnoldi_eigenpairs(a: Operator, k: int, which: End, method: Arnoldi, key: Array):
    """Find extreme Ritz pairs by Arnoldi or thick-restarted Krylov–Schur."""
    n = int(a.shape[0])
    if k is None or k >= n:
        raise Unsupported(f"Arnoldi needs a partial count k smaller than {n}")
    if hermitian in properties_of(a):
        raise Unsupported("use Lanczos or LOBPCG for Hermitian eigenpairs")
    width = min(n, max(20, 2 * k + 1) if method.subspace_dim is None else int(method.subspace_dim))
    if width <= k:
        raise Unsupported("Arnoldi subspace must be larger than k")

    start = as_original(start_vector(a, key, a.shape[:1]), complex_dtype(a))
    retain = min(width - 1, max(k, width // 2))
    values, vectors, iterations = restarted_arnoldi(
        lambda x: _action(a, x),
        start,
        width=width,
        count=k,
        retain=retain,
        cycles=int(method.num_restarts),
        largest=which == "largest",
        rtol=iteration_tolerance(method, start.dtype),
    )
    measure("iterations", iterations)
    return values, vectors * _phase(vectors)
