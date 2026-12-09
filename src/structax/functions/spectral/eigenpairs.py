"""Ordinary Hermitian and general eigenpairs, including named iterative methods."""

from dataclasses import dataclass, replace
from typing import ClassVar

from ... import checks, kernels
from ...backends import working_dtype
from ...errors import Unsupported
from ...fields import static
from ...ir import ask, guard, measure, require, verify_promise
from ...kernels.declare import RegionArgument, kernel
from ...methods import LOBPCG, Approx, Arnoldi, Lanczos, Method, tolerance
from ...operators import Array, Fourier, Operator, Triangular
from ...properties import Property, hermitian, normal
from ...queries import (
    Query,
    complex_dtype,
    diagonal,
    is_square,
    real_dtype,
    spectral_count,
    working_precision,
)
from ...result import Status
from ...rules import shapes
from ...rules.closure import as_original
from ...rules.core import properties_of, reduction
from ...rules.named import apply_preconditioner, ritz_count, start_vector
from ...rules.schur_values import magnitude_order, real_schur_blocks, schur_eigenvalues
from ._common import (
    _GOLUB,
    _KRYLOV_SCHUR,
    End,
    _accurate,
    _action,
    _adjoint,
    _algebraic_order,
    _columns,
    _finite,
    _form,
    _nonzero,
    _normalize,
    _orthonormal,
    _phase,
    _real_fourier_columns,
    _rounding,
    matrix_array,
)


# The planner binds both operands through the coefficient of the query.
@dataclass(frozen=True, repr=False, eq=False)
class _Pencil(Operator):
    serializable: ClassVar[bool] = False
    bounded = False

    a: Operator
    b: Operator

    @property
    def shape(self):
        return self.a.shape

    @property
    def dtype(self):
        return working_dtype(self.a.dtype, self.b.dtype)


@dataclass(frozen=True, repr=False, kw_only=True, init=False)
class Eigenpairs(Query):
    """Eigenvalues and right eigenvectors, with an optional normalization metric."""

    __module__ = __package__

    k: int | None = static(default=None)
    which: End = static(default="largest")

    def __init__(self, *, operator, k=None, which="largest", method=None, key=None, metric=None):
        if metric is not None:
            if metric.shape != operator.shape:
                raise ValueError("the metric must have the same shape as the coefficient")
            if method is not None and not isinstance(method, (LOBPCG, Approx)):
                raise ValueError("generalized eigenpairs need an exact pencil or LOBPCG")
            if isinstance(method, LOBPCG) and method.preconditioner == "auto":
                method = replace(method, preconditioner=None)
            operator = _Pencil(operator, metric)
        object.__setattr__(self, "operator", operator)
        object.__setattr__(self, "method", method)
        object.__setattr__(self, "key", key)
        object.__setattr__(self, "k", k)
        object.__setattr__(self, "which", which)

    @property
    def metric(self):
        """The metric of the generalized eigenproblem, when supplied."""
        return self.operator.b if isinstance(self.operator, _Pencil) else None

    def result(self, properties: frozenset[Property]):
        n = self.operator.shape[0]
        count = n if self.k is None else self.k
        if hermitian in properties:
            return ((count,), real_dtype(self.operator)), (
                (n, count),
                working_precision(self.operator),
            )
        dtype = complex_dtype(self.operator)
        return ((count,), dtype), ((n, count), dtype)


def _end(which):
    if not isinstance(which, str) or which not in ("largest", "smallest"):
        raise ValueError("which must be 'largest' or 'smallest'")


def eigenpairs(
    a: Operator,
    *,
    k: int | None = None,
    which: End = "largest",
    method: Method | None = None,
    key: Array | None = None,
    metric: Operator | None = None,
) -> Eigenpairs:
    """Return (values, vectors), with unit-norm right eigenvectors as columns.

    A full Hermitian spectrum is algebraically ascending. Partial results start
    at the requested end. General eigenvalues are sorted by decreasing magnitude
    for a full spectrum, with ties in decreasing real and then imaginary order.
    Partial general spectra use magnitude at the requested end, largest by default.

    With a positive definite metric M, solve K V = M V Λ with unit M-norm
    columns. Hermitian K gives Vᴴ M V = I and also admits named LOBPCG.

    For ordinary Hermitian or normal eigenpairs, the columns form an orthonormal
    basis. First derivatives are available for full exact ordinary Hermitian
    spectra with separated eigenvalues and a locally fixed column phase.
    """
    is_square(a)
    _end(which)
    k = spectral_count(k, a.shape[0], method)
    return Eigenpairs(operator=a, k=k, which=which, method=method, key=key, metric=metric)


def _ordinary(a):
    return not isinstance(a, _Pencil)


def _hermitian_basis(a, basis):
    dtype = working_precision(a)
    if dtype != real_dtype(a) or working_precision(basis) == real_dtype(basis):
        return matrix_array(basis, dtype)
    if not isinstance(basis, Fourier):
        raise Unsupported("a real Hermitian spectrum needs an eigen form with a real basis")
    # The conjugate Fourier columns of a real Hermitian circulant share an
    # eigenvalue. Take their real cosine and sine combinations.
    vectors = matrix_array(basis, complex_dtype(a))
    return _real_fourier_columns(vectors)


def _unit_columns(vectors):
    error = kernels.abs(checks.column_norm(vectors) - 1)
    return kernels.all(error <= checks.tolerance(vectors.shape[0], vectors.dtype))


@reduction(
    Eigenpairs,
    where=_ordinary,
    when=hermitian,
    forms=_form(shapes.eigen),
    proof="Structax.Dense.eigh",
    reference=f"{_GOLUB}, §8",
)
def hermitian_eigenpairs(a: Operator, forms, k: int | None, which: End):
    """Read an orthonormal eigenbasis, and check Hermiticity and the eigenpair equations."""
    basis, middle = shapes.eigen.parts(forms[0])
    values = as_original(ask(diagonal(middle)), real_dtype(a))
    vectors = _hermitian_basis(a, basis)
    if not int(a.shape[0]):
        return values, vectors
    vectors = vectors * _phase(vectors)
    images = _action(a, vectors)
    projected = _adjoint(vectors) @ images
    rounding = _rounding(a, vectors.dtype)
    valid_basis = _orthonormal(vectors)
    finite = _finite(values, vectors, images, projected)
    scale = kernels.max(kernels.abs(projected))
    symmetric = kernels.all(kernels.abs(projected - _adjoint(projected)) <= rounding * scale)
    promise = verify_promise(hermitian, a, kernels.where(valid_basis & finite, symmetric, True))
    valid = require(
        finite & valid_basis & _accurate(a, images, vectors, vectors * values, rounding)
    )
    order = _algebraic_order(values, k, which)
    return guard(kernels.gather(values, order), valid, promise), _columns(vectors, order)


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
    rounding = checks.tolerance(n, core.dtype)
    for i in reversed(range(int(n))):
        rhs = core[i, i + 1 :] @ vectors if i + 1 < int(n) else values * 0
        gap = values - values[i]
        resolvable = kernels.abs(gap) > rounding
        later = indices > i
        scale = kernels.maximum(1, checks.column_norm(vectors))
        valid = valid & kernels.where(
            later, kernels.where(resolvable, True, kernels.abs(rhs) <= rounding * scale), True
        )
        entry = rhs / kernels.where(resolvable, gap, 1)
        entry = kernels.where(later & resolvable, entry, kernels.eq(indices, i))
        vectors = kernels.concatenate((entry[None, :], vectors), axis=0)
        vectors = vectors / kernels.maximum(1, kernels.abs(entry))
    return values, _normalize(vectors), valid


def _scaled_schur(core, basis):
    scale = _nonzero(kernels.max(kernels.abs(core)))
    upper, basis = _complex_schur(core / scale, basis)
    return upper, basis, scale


@reduction(
    Eigenpairs,
    where=_ordinary,
    forms=_form(shapes.schur),
    proof="Structax.Spectral.eigenpairs_schur",
    reference=f"{_GOLUB}, §§7.4–7.6",
)
def general_eigenpairs(a: Operator, forms, k: int | None, which: End):
    """Back-substitute Schur eigenvectors and check them on the original operator."""
    properties = properties_of(a)
    if hermitian in properties:
        raise Unsupported("Hermitian eigenpairs need an orthonormal eigen form")
    basis, core = shapes.schur.parts(forms[0])
    dtype = working_precision(a)
    vectors = matrix_array(basis, dtype)
    entries = matrix_array(core, dtype)
    if not int(a.shape[0]):
        return as_original(kernels.diagonal(entries), complex_dtype(a)), as_original(
            vectors, complex_dtype(a)
        )
    transposed = core.orientation in ("transpose", "adjoint")
    if transposed != (isinstance(core, Triangular) and core.lower):
        entries, vectors = entries[::-1, ::-1], vectors[:, ::-1]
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
                    kernels.all(kernels.abs(diagonal) <= _rounding(a, upper.dtype)),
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
        & _accurate(a, _action(a, vectors), vectors, vectors * values, _rounding(a, vectors.dtype))
    )
    return guard(values, valid, *normality), vectors


def _ritz_pairs(result, count):
    measure("iterations", result.iterations)
    values, vectors = result.values[:count], result.vectors[:, :count]
    valid = require(
        kernels.all(result.converged[:count]) & _orthonormal(vectors), Status.NOT_CONVERGED
    )
    return guard(values, valid), vectors * _phase(vectors)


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
        rtol=tolerance(method, start.dtype),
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
        rtol=tolerance(method, start.dtype),
        max_iterations=10 * n if method.max_iterations is None else method.max_iterations,
    )
    return _ritz_pairs(result, k)


def _restart_regions(action, start, *, width, count, retain, cycles, **options):
    calls = width + (cycles - 1) * (width - retain) + count
    return (RegionArgument(0, "action", ((start, start.shape),), calls),)


@kernel(
    result=lambda action, start, count, **options: (
        ((count,), start.dtype),
        ((start.shape[0], count), start.dtype),
        ((), "index"),
        ((), "index"),
    ),
    regions=_restart_regions,
    flops=lambda action, start, width, cycles, **options: (
        cycles * (24 * start.shape[0] * width**2 + 35 * width**3)
    ),
    memory=lambda action, start, width, **options: 6 * start.shape[0] * width + 12 * width**2,
    kind="iteration",
)
def restarted_arnoldi(action, start, *, width, count, retain, cycles, largest, rtol): ...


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
    width = min(n, max(20, 2 * k + 1) if method.subspace is None else int(method.subspace))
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
        cycles=int(method.restarts),
        largest=which == "largest",
        rtol=tolerance(method, start.dtype),
    )
    measure("iterations", iterations)
    return values, vectors * _phase(vectors)
