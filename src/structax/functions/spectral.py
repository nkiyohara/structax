"""Eigenpairs and thin singular triplets, exact or by a named method."""

from dataclasses import dataclass, replace
from functools import reduce
from numbers import Integral
from operator import and_
from typing import ClassVar, Literal

from .. import checks, kernels
from ..backends import register_kinds, working_dtype
from ..errors import Unsupported
from ..fields import static
from ..ir import ask, guard, hold, measure, require, verify_promise
from ..kernels.declare import RegionArgument, kernel
from ..methods import LOBPCG, Approx, Arnoldi, Lanczos, Method, RandomizedSVD, tolerance
from ..operators import (
    Array,
    Dense,
    Diagonal,
    Fourier,
    Identity,
    Operator,
    Orthonormal,
    Triangular,
    identity,
    inv,
)
from ..properties import Property, hermitian, normal, positive_definite
from ..queries import (
    Query,
    apply,
    complex_dtype,
    count_arg,
    diagonal,
    is_square,
    matrix,
    real_dtype,
    solve,
    spectral_count,
    vector_shape,
    working_precision,
)
from ..result import Status
from ..rules import shapes
from ..rules.closure import as_original
from ..rules.core import Pullback, derivative, fact, properties_of, reduction, tangent
from ..rules.derivatives import operator_variation
from ..rules.named import apply_preconditioner, ritz_count, start_vector
from ..rules.schur_values import magnitude_order, real_schur_blocks, schur_eigenvalues
from ..rules.spectral import singular_parts

End = Literal["largest", "smallest"]
_GOLUB = "Golub & Van Loan, Matrix Computations, 4th ed."
_KRYLOV_SCHUR = "G. W. Stewart, SIAM J. Matrix Anal. Appl. 23 (2001), pp. 601–614"
_HALKO = "N. Halko, P.-G. Martinsson and J. A. Tropp, SIAM Rev. 53 (2011), Algs. 4.4 and 5.1"


@dataclass(frozen=True, repr=False, kw_only=True, init=False)
class Eigenpairs(Query):
    """Eigenvalues and right eigenvectors, with an optional normalization metric."""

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


@dataclass(frozen=True, repr=False, kw_only=True)
class SingularTriplets(Query):
    """Thin left singular vectors, singular values and right singular vectors."""

    k: int | None = static(default=None)

    def result(self, properties: frozenset[Property]):
        m, n = self.operator.shape
        count = min((m, n), key=int) if self.k is None else self.k
        dtype = working_precision(self.operator)
        return ((m, count), dtype), ((count,), real_dtype(self.operator)), ((n, count), dtype)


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


def singular_triplets(
    a: Operator,
    *,
    k: int | None = None,
    left_metric: Operator | None = None,
    right_metric: Operator | None = None,
    method: Method | None = None,
    key: Array | None = None,
) -> SingularTriplets:
    """The singular triplets (U, s, V) of a, in decreasing singular-value order.

    With metrics M on the output space and N on the input space, the bases satisfy
    Uᴴ M U = Vᴴ N V = I, A V = U diag(s) and Aᴴ M U = N V diag(s). An omitted
    metric is the identity. With ordinary inner products the full thin SVD
    reconstructs A = U diag(s) Vᴴ.

    Exact triplets have first derivatives at separated, positive singular values
    with a locally fixed column phase. Metric derivatives include variations of
    both inner products. `stx.RandomizedSVD` triplets have no derivative rules.

    Args:
        a: An m × n operator.
        k: Keyword-only. The number of largest triplets. Defaults to all
            min(m, n) of them.
        left_metric: An m × m metric M, which must carry or imply the
            `stx.positive_definite` promise.
        right_metric: An n × n metric N, which must carry or imply the
            `stx.positive_definite` promise.
        method: An iterative method for a few triplets, such as
            `stx.RandomizedSVD()`.
        key: A random key for the iterative method's start.

    Returns:
        A lazy query whose value is ``(U, s, V)`` with shapes ``(m, k)``, ``(k,)``
        and ``(n, k)``.
    """
    if left_metric is not None or right_metric is not None:
        metrics = []
        for metric, size in zip((left_metric, right_metric), a.shape, strict=True):
            if metric is None:
                metric = identity(size, dtype=a.dtype)
            if metric.shape != (size, size):
                raise ValueError(f"expected a square metric of shape {(size, size)}")
            metrics.append(metric)
        a = _MetricMap(a, *metrics)
    k = spectral_count(k, min(a.shape, key=int), method)
    return SingularTriplets(operator=a, k=k, method=method, key=key)


def _form(shape):
    return lambda a: (shapes.Request(a, shape),)


def _adjoint(a):
    return a.conj().T


def _action(a, vectors):
    return ask(apply(a, vectors))


def _columns(a, order):
    return kernels.gather(a.T, order).T


def _nonzero(x):
    return kernels.where(kernels.eq(x, 0), 1, x)


def _finite(*arrays):
    return reduce(and_, (kernels.all(kernels.isfinite(array)) for array in arrays))


def _normalize(x):
    exponent, length = checks.scaled_length(x)
    return kernels.ldexp(x, -exponent) / _nonzero(length)


def matrix_array(a, dtype):
    """Materialize an operator in the requested dtype, using stored entries when available."""
    if isinstance(a, (Dense, Orthonormal)):
        return as_original(a.oriented(a.matrix), dtype)
    if isinstance(a, Triangular):
        return as_original(a.entries(), dtype)
    eye = kernels.eye(n=a.shape[1], dtype=dtype)
    return eye if isinstance(a, Identity) else as_original(_action(a, eye), dtype)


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


def _real_fourier_columns(vectors):
    n = vectors.shape[1]
    frequency = kernels.arange(vectors, n=n)
    edge = kernels.where(kernels.eq(frequency, 0), True, kernels.eq(2 * frequency, int(n)))
    real = kernels.where(2 * frequency > int(n), vectors.imag, vectors.real)
    root_two = kernels.sqrt(kernels.constant(value=2, dtype=real.dtype))
    return real * kernels.where(edge, 1, root_two)


def _orthonormal(vectors):
    if not int(vectors.shape[1]):
        return _finite(vectors)
    gram = _adjoint(vectors) @ vectors
    error = gram - kernels.eye(n=gram.shape[0], dtype=gram.dtype)
    return kernels.all(kernels.abs(error) <= checks.tolerance(vectors.shape[0], vectors.dtype))


def _unit_columns(vectors):
    error = kernels.abs(checks.column_norm(vectors) - 1)
    return kernels.all(error <= checks.tolerance(vectors.shape[0], vectors.dtype))


def _rounding(a, dtype):
    return checks.tolerance(max(a.shape, key=int), dtype, c=32)


def _accurate(a, images, vectors, targets, rtol):
    if not int(vectors.shape[1]):
        return _finite(images)
    error = checks.backward_error(images, vectors, targets, a.norm_bound())
    return kernels.all(error <= rtol)


def _phase_pivot(vectors):
    # The first entry at least half as large as the largest fixes a stable phase.
    # This avoids switching pivots whenever two large entries exchange order.
    magnitude = kernels.abs(vectors)
    threshold = kernels.max(magnitude, axis=0) / 2
    n = vectors.shape[0]
    rows = kernels.arange(vectors, n=n)[:, None]
    first = -kernels.max(kernels.where(magnitude >= threshold, -rows, -int(n)), axis=0)
    pivot = kernels.eq(rows, first)
    return pivot, magnitude, threshold


def _at_pivot(vectors, pivot):
    return kernels.sum(kernels.where(pivot, vectors, 0), axis=0)


def _phase(vectors):
    if not int(vectors.shape[1]):
        return kernels.ones((0,), dtype=vectors.dtype, like=vectors)
    pivot, _, _ = _phase_pivot(vectors)
    entries = _at_pivot(vectors, pivot)
    return entries.conj() / _nonzero(kernels.abs(entries))


def _algebraic_order(values, count, which):
    order = kernels.argsort(values)
    if count is None:
        return order
    return (kernels.flip(order) if which == "largest" else order)[:count]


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


_positive_metric = Property("positive_metric")


@fact(hermitian, when=hermitian, proof="Structax.SpectralExtra.pencil")
def hermitian_pencil(a: _Pencil):
    """Both members of a Hermitian pencil are Hermitian."""
    return a.a, a.b


@fact(_positive_metric, when=positive_definite, proof="Structax.SpectralExtra.pencil")
def positive_pencil_metric(a: _Pencil):
    """A definite pencil has a positive definite metric."""
    return (a.b,)


def _ordinary(a):
    return not isinstance(a, _Pencil)


def _pencil_forms(a):
    return (shapes.Request((a.b, a.a), shapes.separated),)


def _projection_scale(operator, vectors, images):
    """Roundoff scale for Vᴴ A V, including cancellation in applying A."""
    bound = operator.norm_bound()
    if bound is None:
        return kernels.abs(vectors).T @ kernels.abs(images)
    norms = checks.column_norm(vectors)
    return bound * norms[:, None] * norms


def _verify_pencil(a, values, vectors, rtol, *, full, mx=None):
    kx = _action(a.a, vectors)
    if mx is None:
        mx = _action(a.b, vectors)
    target = mx * values
    gram = _adjoint(vectors) @ mx
    projected = _adjoint(vectors) @ kx
    rounding = _rounding(a, vectors.dtype)
    identity = kernels.eye(n=vectors.shape[1], dtype=vectors.dtype)
    if full:
        scale = kernels.maximum(1, _projection_scale(a.b, vectors, mx))
        accurate = _accurate(a.a, kx, vectors, target, rtol)
    else:
        scale = 1
        accurate = kernels.all(
            checks.column_norm(kx - target)
            <= rtol * (checks.column_norm(kx) + checks.column_norm(target))
        )
    gram_error = kernels.all(kernels.abs(gram - identity) <= rounding * scale)
    statuses = [
        require(
            _finite(values, vectors, kx, mx) & gram_error & accurate,
            Status.UNRESOLVED if full else Status.NOT_CONVERGED,
        )
    ]
    for operand, local, images in ((a.a, projected, kx), (a.b, gram, mx)):
        if isinstance(operand, Dense):
            local = operand.matrix
            allowed = rounding * kernels.max(kernels.abs(local))
        elif full:
            scale = _projection_scale(operand, vectors, images)
            allowed = rounding * (scale + scale.T)
        else:
            allowed = rounding * kernels.max(kernels.abs(local))
        symmetric = kernels.all(kernels.abs(local - _adjoint(local)) <= allowed)
        evidence = kernels.where(_finite(local), symmetric, True)
        statuses.append(
            verify_promise(hermitian, operand, evidence)
            if full or isinstance(operand, Dense)
            else require(evidence, Status.VIOLATED)
        )
    return statuses


@reduction(
    Eigenpairs,
    when=(hermitian, _positive_metric),
    forms=_pencil_forms,
    proof="Structax.SpectralExtra.pencil",
    reference=f"{_GOLUB}, §8.7",
)
def generalized_eigenpairs(a: _Pencil, forms, k: int | None, which: End):
    """Use a congruence pencil and back-transform to metric-orthonormal eigenvectors."""
    basis, _, diagonal_form = shapes.separated.parts(forms[0])
    dtype = working_precision(a)
    values = as_original(ask(diagonal(diagonal_form)), real_dtype(a))
    vectors = ask(solve(basis.H, kernels.eye(n=a.shape[0], dtype=dtype)))
    if not int(a.shape[0]):
        return values, vectors
    mx = _action(a.b, vectors)
    norms = kernels.real(kernels.sum(vectors.conj() * mx, axis=0))
    normalizable = kernels.all(kernels.isfinite(norms) & (norms > 0))
    rescale = _phase(vectors) / kernels.sqrt(kernels.where(norms > 0, norms, 1))
    vectors = vectors * rescale
    statuses = _verify_pencil(
        a, values, vectors, _rounding(a, vectors.dtype), full=True, mx=mx * rescale
    )
    statuses.append(require(normalizable))
    order = _algebraic_order(values, k, which)
    return guard(kernels.gather(values, order), *statuses), _columns(vectors, order)


def _generalized_regions(action, metric, start, *precondition, max_iterations, **options):
    width = start.shape[1]
    vector = ((start, start.shape[:1]),)
    calls = width * (1 + 2 * max_iterations)
    regions = (
        RegionArgument(0, "stiffness", vector, calls),
        RegionArgument(1, "metric", vector, calls),
    )
    if precondition:
        regions += (RegionArgument(3, "precondition", vector, width * max_iterations),)
    return regions


@kernel(
    result=lambda action, metric, start, *precondition, **options: (
        (start.shape[1:], "real"),
        (start.shape, start.dtype),
        ((), "index"),
        ((), "index"),
    ),
    regions=_generalized_regions,
    flops=lambda action, metric, start, *precondition, max_iterations, **options: (
        (1 + max_iterations)
        * (120 * start.shape[0] * start.shape[1] ** 2 + 180 * start.shape[1] ** 3)
    ),
    memory=lambda action, metric, start, *precondition, **options: (
        24 * start.shape[0] * start.shape[1] + 24 * start.shape[1] ** 2
    ),
    kind="iteration",
)
def generalized_lobpcg(
    action, metric, start, precondition=None, *, largest, rtol, max_iterations
): ...


@reduction(
    Eigenpairs,
    when=(hermitian, _positive_metric),
    method=LOBPCG,
    proof="Structax.SpectralExtra.pencil",
    reference="A. V. Knyazev, SIAM J. Sci. Comput. 23 (2001)",
)
def generalized_lobpcg_eigenpairs(a: _Pencil, k: int, which: End, method: LOBPCG, key: Array):
    """Find the extreme generalized Ritz pairs using actions of both pencil members."""
    n = int(a.shape[0])
    start = start_vector(a, key, (a.shape[0], ritz_count(k, n)))
    rtol = tolerance(method, start.dtype)
    precondition = apply_preconditioner(method)
    values, vectors, steps = generalized_lobpcg(
        lambda x: _action(a.a, x),
        lambda x: _action(a.b, x),
        start,
        *((precondition,) if precondition else ()),
        largest=which == "largest",
        rtol=rtol,
        max_iterations=10 * n if method.max_iterations is None else method.max_iterations,
    )
    values, vectors = values[:k], vectors[:, :k] * _phase(vectors[:, :k])
    measure("iterations", steps)
    return guard(values, *_verify_pencil(a, values, vectors, rtol, full=False)), vectors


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


@dataclass(frozen=True, repr=False, eq=False)
class _MetricMap(Operator):
    """Bind both inner products to the coefficient for planning and differentiation."""

    coefficient: Operator
    left: Operator
    right: Operator
    bounded = False
    serializable: ClassVar[bool] = False

    @property
    def shape(self):
        return self.coefficient.shape

    @property
    def dtype(self):
        return working_dtype(self.coefficient.dtype, self.left.dtype, self.right.dtype)


@fact(_positive_metric, when=positive_definite, proof="Structax.PolarSVD.metric_equivalence")
def positive_singular_metrics(a: _MetricMap):
    """Both inner products must be positive definite."""
    return a.left, a.right


def _metric_forms(a):
    return tuple(shapes.Request(metric, shapes.root) for metric in (a.left, a.right))


def _metric_result(a, left, values, right, k, *, approximate=False):
    phase = _phase(right)
    left, right = left * phase, right * phase
    mu, nv = _action(a.left, left), _action(a.right, right)
    tol = _rounding(a, left.dtype)
    eye = kernels.eye(n=values.shape[0], dtype=left.dtype)
    orthogonal = kernels.all(kernels.abs(_adjoint(left) @ mu - eye) <= tol) & kernels.all(
        kernels.abs(_adjoint(right) @ nv - eye) <= tol
    )
    valid = require(_finite(left, values, right) & orthogonal)
    op = a.coefficient
    accurate = _accurate(op, _action(op, right), right, left * values, tol) & _accurate(
        op.H, _action(op.H, mu), mu, nv * values, tol
    )
    residual = require(accurate, Status.NOT_CONVERGED if approximate else Status.UNRESOLVED)
    if not approximate:
        for name, item in (("left", left), ("values", values), ("right", right), ("mu", mu)):
            hold(name, item)
    symmetry = []
    for metric in (a.left, a.right):
        if isinstance(metric, Dense) and int(metric.shape[0]):
            stored = metric.oriented(metric.matrix)
            error = kernels.abs(stored - _adjoint(stored))
            symmetry.append(
                verify_promise(
                    hermitian,
                    metric,
                    kernels.where(
                        _finite(stored),
                        kernels.all(error <= tol * kernels.max(kernels.abs(stored))),
                        True,
                    ),
                )
            )
    return left[:, :k], guard(values[:k], valid, residual, *symmetry), right[:, :k]


@reduction(
    SingularTriplets,
    when=_positive_metric,
    where=lambda a: all(
        isinstance(part, (Diagonal, Identity)) for part in (a.coefficient, a.left, a.right)
    ),
    proof="Structax.PolarSVD.metric_equivalence",
)
def diagonal_metric_triplets(a: _MetricMap, k):
    """Whiten the diagonal entries and normalize the coordinate vectors in each metric."""
    entries, left, right = (ask(diagonal(x)) for x in (a.coefficient, a.left, a.right))

    def metric_scale(values, subject):
        finite = _finite(values)
        positive = kernels.all((values.real > 0) & kernels.eq(values.imag, 0))
        valid = verify_promise(positive_definite, subject, kernels.where(finite, positive, True))
        return guard(
            kernels.sqrt(kernels.where(values.real > 0, values.real, 1)), require(finite), valid
        )

    c, d = metric_scale(left, a.left), metric_scale(right, a.right)
    magnitudes = kernels.abs(entries)
    phase = kernels.where(magnitudes > 0, entries / _nonzero(magnitudes), 1)
    # Compute |a| c / d with a shared binary scale so either intermediate
    # product can exceed the working range while the final value is finite.
    ma, ea = kernels.frexp(magnitudes)
    mc, ec = kernels.frexp(c)
    md, ed = kernels.frexp(d)
    values = kernels.ldexp(ma * mc / md, ea + ec - ed)
    order = kernels.argsort(-values)
    eye = kernels.eye(n=a.shape[0], dtype=working_precision(a))
    u = _columns(eye * (phase / c), order)
    v = _columns(eye / d, order)
    s = kernels.gather(values, order)
    for name, item in (
        ("left", u),
        ("values", s),
        ("right", v),
        ("mu", _columns(eye * (phase * c), order)),
    ):
        hold(name, item)
    return u[:, :k], guard(s[:k], require(_finite(u, s, v))), v[:, :k]


@reduction(
    SingularTriplets,
    when=_positive_metric,
    forms=_metric_forms,
    proof="Structax.PolarSVD.metric_equivalence",
)
def metric_singular_triplets(a: _MetricMap, forms, k):
    """Reduce C A D⁻¹ to an ordinary SVD using factor actions and triangular solves."""
    c, d = (shapes.root.parts(form)[0].H for form in forms)
    # Request the coefficient through its dense form, charging its materialization.
    ca = _action(c, ask(matrix(a.coefficient)))
    transformed = _adjoint(ask(solve(d.H, _adjoint(ca))))
    u, values, vh = kernels.svd(transformed)
    return _metric_result(a, ask(solve(c, u)), values, ask(solve(d, _adjoint(vh))), k)


@reduction(
    SingularTriplets,
    forms=_metric_forms,
    when=_positive_metric,
    reference=_HALKO,
    method=RandomizedSVD,
    proof="Structax.PolarSVD.metric_equivalence",
)
def randomized_metric_triplets(a: _MetricMap, forms, k, method, key):
    """Sketch the transformed operator and verify the triplets in the original metrics."""
    c, d = (shapes.root.parts(form)[0].H for form in forms)
    transformed = c @ a.coefficient @ inv(d)
    u, values, v = ask(singular_triplets(transformed, k=k, method=method, key=key))
    return _metric_result(a, ask(solve(c, u)), values, ask(solve(d, v)), k, approximate=True)


def _svd_forms(a):
    yield (shapes.Request(a, shapes.isometric),)
    yield (shapes.Request(a, shapes.dense),)


@reduction(
    SingularTriplets,
    where=lambda a: not isinstance(a, _MetricMap),
    forms=_svd_forms,
    proof="Structax.Dense.svd",
    reference=f"{_GOLUB}, §8.6",
)
def exact_singular_triplets(a: Operator, forms, k: int | None, *, requests):
    """Read the thin SVD and verify both singular-vector equations on the operator."""
    (form,) = forms
    if requests[0].shape == shapes.isometric:
        left, values, right = singular_parts(form)
        requested = min(map(int, a.shape)) if k is None else k
        if int(values.shape[0]) < requested:
            raise Unsupported("thin triplets need a complete basis for the zero singular values")
        dtype = working_precision(a)
        if dtype == real_dtype(a) and isinstance(right, Fourier):
            # The phase-shifted left columns and the right Fourier columns
            # are conjugate pairs, including for nonsymmetric real circulants.
            left, right = (
                _real_fourier_columns(matrix_array(b, complex_dtype(a))) for b in (left, right)
            )
        elif dtype == real_dtype(a) and any(
            working_precision(b) != real_dtype(b) for b in (left, right)
        ):
            raise Unsupported("the real SVD needs a real singular basis")
        else:
            left, right = matrix_array(left, dtype), matrix_array(right, dtype)
        if int(values.shape[0]):
            order = kernels.argsort(-values)
            left, values, right = (
                _columns(left, order),
                kernels.gather(values, order),
                _columns(right, order),
            )
    else:
        left, values, vh = kernels.svd(form.oriented(form.matrix))
        right = _adjoint(vh)

    phase = _phase(right)
    left, right = left * phase, right * phase
    rounding = _rounding(a, values.dtype)
    valid = require(
        _finite(left, values, right)
        & _orthonormal(left)
        & _orthonormal(right)
        & _accurate(a, _action(a, right), right, left * values, rounding)
        & _accurate(a.H, _action(a.H, left), left, right * values, rounding)
    )
    if k is not None:
        hold("left", left)
        hold("values", values)
        hold("right", right)
    return left[:, :k], guard(values[:k], valid), right[:, :k]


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


@reduction(
    SingularTriplets,
    where=lambda a: not isinstance(a, _MetricMap),
    method=RandomizedSVD,
    proof="Structax.Dense.svd",
    reference=_HALKO,
)
def randomized_singular_triplets(a: Operator, k: int, method: RandomizedSVD, key: Array):
    """Read the thin triplets of the same keyed projection used by randomized svdvals."""
    dimension = min(map(int, a.shape))
    if k is None or not 0 < k < dimension:
        raise Unsupported(f"RandomizedSVD needs a partial count k smaller than {dimension}")
    width = min(k + int(method.oversampling), dimension - 1)
    wide = a.shape[0] < a.shape[1]
    if wide:
        a = a.H
    omega = start_vector(a, key, (a.shape[1], width))
    basis, _ = kernels.qr(_action(a, omega))
    for _ in range(method.power_iterations):
        right, _ = kernels.qr(_action(a.H, basis))
        basis, _ = kernels.qr(_action(a, right))
    projected = _action(a.H, basis)
    right, all_values, vh = kernels.svd(projected)
    coordinates = _adjoint(vh)[:, :k]
    left, values, right = basis @ coordinates, all_values[:k], right[:, :k]
    # AᴴU = VΣ is exact on the sketched range. The other equation has a
    # projection error controlled by the named sketch and power iterations.
    valid = require(
        _finite(left, all_values, right)
        & _orthonormal(left)
        & _orthonormal(right)
        & _accurate(a.H, projected @ coordinates, left, right * values, _rounding(a, values.dtype))
    )
    if wide:
        left, right = right, left
    phase = _phase(right)
    return left * phase, guard(values, valid), right * phase


def _projection_regions(action, start, *, width, **options):
    return (RegionArgument(0, "action", ((start, start.shape),), width),)


@kernel(
    result=lambda action, start, width: (
        ((start.shape[0], width), start.dtype),
        ((start.shape[0], width), start.dtype),
        ((), "index"),
        ((), "index"),
    ),
    regions=_projection_regions,
    flops=lambda action, start, width: 16 * start.shape[0] * width**2,
    memory=lambda action, start, width: start.shape[0] * (2 * width + 8) + width,
    kind="iteration",
)
def arnoldi_projection(action, start, *, width): ...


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


@dataclass(frozen=True, repr=False, kw_only=True)
class KrylovProjection(Query):
    """An unrestarted Arnoldi or Lanczos basis, core, final residual and active mask."""

    vector: Array
    steps: int = static()

    def result(self, properties):
        n, width = self.operator.shape[0], self.steps
        dtype = working_precision(self.operator, self.vector)
        return ((n, width), dtype), ((width, width), dtype), ((n,), dtype), ((width,), bool)


def krylov_projection(a: Operator, b: Array, *, method: Arnoldi | Lanczos, steps=None):
    """The Krylov decomposition A Q = Q H + r eᴴ started from the vector b.

    Q has orthonormal columns spanning the Krylov space of b, H is upper Hessenberg
    (tridiagonal for `stx.Lanczos`), and r is the residual at the last active
    column. Unused columns and rows are zero after breakdown.

    Args:
        a: A square operator.
        b: The starting vector, of shape ``(n,)``.
        method: Unrestarted `stx.Arnoldi()` or `stx.Lanczos()`. Restarted Arnoldi
            returns Ritz pairs rather than this projection.
        steps: The number of Krylov steps. Defaults to the method's subspace size
            or iteration count.

    Returns:
        A lazy query whose value is ``(Q, H, r, active)``.
    """
    is_square(a)
    vector_shape(a, b)
    if len(b.shape) != 1:
        raise ValueError("a Krylov projection needs one starting vector")
    if isinstance(method, Arnoldi):
        if method.restarts != 1:
            raise ValueError("a Krylov projection needs unrestarted Arnoldi")
        default = method.subspace
    elif isinstance(method, Lanczos):
        default = method.max_iterations
    else:
        raise TypeError("a Krylov projection needs Arnoldi or Lanczos")
    width = (int(a.shape[0]) if default is None else default) if steps is None else steps
    if isinstance(width, bool) or not isinstance(width, Integral):
        raise ValueError("steps must be an integer")
    count_arg(width, a.shape[0])
    return KrylovProjection(operator=a, vector=b, steps=int(width), method=method)


def _project(a, vector, steps, *, lanczos):
    dtype = working_precision(a, vector)
    vector = kernels.astype(vector, dtype=dtype)
    q, images, count = arnoldi_projection(lambda x: _action(a, x), vector, width=steps)
    rows = kernels.arange(n=steps)
    active = rows < count
    last = kernels.eq(rows + 1, count)
    raw = _adjoint(q) @ images
    upper = rows[:, None] <= rows + 1
    if lanczos:
        upper = upper & (rows[:, None] + 1 >= rows)
    h = kernels.where(upper, raw, 0)
    residual = images - q @ h
    tail = kernels.sum(kernels.where(last, residual, 0), axis=1)
    tolerance = _rounding(a, q.dtype)
    gram = _adjoint(q) @ q
    identity = kernels.eye(n=steps, dtype=q.dtype) * active
    valid = (
        (count > 0)
        & _finite(q, h, residual)
        & kernels.all(kernels.abs(gram - identity) <= tolerance)
        & kernels.all(
            checks.column_norm(residual - tail[:, None] * last)
            <= tolerance * checks.column_norm(images)
        )
        & kernels.all(
            kernels.abs(_adjoint(q) @ tail) <= tolerance * kernels.max(checks.column_norm(images))
        )
    )
    statuses = (require(valid, Status.NOT_CONVERGED),)
    if lanczos:
        symmetric = kernels.all(
            kernels.abs(raw - _adjoint(raw)) <= tolerance * kernels.max(kernels.abs(raw))
        )
        statuses += (require(symmetric, Status.VIOLATED),)
    measure("iterations", count)
    return guard(q, *statuses), h, tail, active


@reduction(
    KrylovProjection,
    method=Arnoldi,
    proof="Structax.SpectralExtra.projection",
    reference=_KRYLOV_SCHUR,
)
def project_arnoldi(a: Operator, vector: Array, steps: int):
    """Verify the Arnoldi relation on the unrestarted, reorthogonalized basis."""
    return _project(a, vector, steps, lanczos=False)


@reduction(
    KrylovProjection,
    method=Lanczos,
    when=hermitian,
    proof="Structax.SpectralExtra.projection",
    reference="C. Lanczos, J. Res. NBS 45 (1950)",
)
def project_lanczos(a: Operator, vector: Array, steps: int):
    """Verify the Lanczos relation and tridiagonal structure on the active basis."""
    return _project(a, vector, steps, lanczos=True)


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


def _off_diagonal_gap(values, size):
    """Return normalized gaps λⱼ − λᵢ and their separation in working precision."""
    scale = _nonzero(kernels.max(kernels.abs(values)))
    normalized = values / scale
    gap = normalized[None, :] - normalized[:, None]
    index = kernels.arange(values, n=values.shape[0])
    diagonal = kernels.eq(index[:, None], index)
    rounding = checks.tolerance(size, values.dtype)
    separated = kernels.all(kernels.where(diagonal, True, kernels.abs(gap) > rounding))
    divisor = kernels.where(diagonal, 1, kernels.where(kernels.abs(gap) > rounding, gap, 1))
    return normalized, divisor, diagonal, scale, separated


def _phase_variation(vectors, change):
    """Differentiate the phase convention at its current pivot."""
    pivot, magnitude, threshold = _phase_pivot(vectors)
    at_pivot = _at_pivot(vectors, pivot).real
    rows = kernels.arange(vectors, n=vectors.shape[0])[:, None]
    index = kernels.sum(kernels.where(pivot, rows, 0), axis=0)
    rounding = checks.tolerance(vectors.shape[0], vectors.dtype)
    boundary = kernels.abs(magnitude - threshold) <= rounding * threshold
    fixed = kernels.all(kernels.where(rows <= index, kernels.eq(boundary, False), True))
    phase = 0
    if vectors.dtype.kind == "c":
        phase = -1j * (_at_pivot(change, pivot).imag / _nonzero(at_pivot))
    return phase, require(fixed & kernels.all(at_pivot > 0))


def _eigenpair_change(projected, values, vectors):
    if not int(values.shape[0]):
        return kernels.diagonal(projected).real, projected
    _, gaps, diagonal, scale, separated = _off_diagonal_gap(values, vectors.shape[0])
    # The projection onto Hermitian directions is also used in the pullback.
    projected = (projected + _adjoint(projected)) / 2
    rotation = kernels.where(diagonal, 0, (projected / scale) / gaps)
    change = vectors @ rotation
    phase, fixed = _phase_variation(vectors, change)
    return kernels.diagonal(projected).real, guard(
        change + vectors * phase, require(separated), fixed
    )


def _svd_rotations(projected, values, size):
    """Skew basis velocities for a positive, separated diagonal singular core."""
    normalized, gaps, diagonal, scale, separated = _off_diagonal_gap(values, size)
    positive = normalized > checks.tolerance(size, values.dtype)
    sigma = kernels.where(positive, normalized, 1)
    p = projected / scale
    ph = _adjoint(p)
    si, sj = normalized[:, None], normalized[None, :]
    # (σⱼ² − σᵢ²) = (σⱼ − σᵢ)(σⱼ + σᵢ) in units of σ_max².
    sums = si + sj
    denominator = gaps * _nonzero(sums)
    left_rotation = kernels.where(diagonal, 0, (sj * p + si * ph) / denominator)
    right_rotation = kernels.where(diagonal, 0, (si * p + sj * ph) / denominator)
    if projected.dtype.kind == "c":
        left_rotation = kernels.where(
            diagonal, 1j * kernels.diagonal(p).imag / sigma, left_rotation
        )
    valid = require(separated & kernels.all(positive))
    return left_rotation, right_rotation, scale, sigma, valid


def _svd_change(left_image, right_image, left, values, right):
    if not int(values.shape[0]):
        return left_image, kernels.diagonal(_adjoint(left) @ left_image).real, right_image
    size = max(left.shape[0], right.shape[0], key=int)
    projected = _adjoint(left) @ left_image
    left_rotation, right_rotation, scale, sigma, valid = _svd_rotations(projected, values, size)
    p = projected / scale
    du, dv = left @ left_rotation, right @ right_rotation
    if left.shape[0] > values.shape[0]:
        du = du + ((left_image / scale) - left @ p) / sigma
    if right.shape[0] > values.shape[0]:
        dv = dv + ((right_image / scale) - right @ _adjoint(p)) / sigma

    phase, fixed = _phase_variation(right, dv)
    return (
        du + left * phase,
        guard(kernels.diagonal(projected).real, valid, fixed),
        dv + right * phase,
    )


def _full_exact(query):
    return query.method is None and query.k is None and query.metric is None


def _exact(query):
    return query.method is None


def _require_hermitian(values):
    if values.dtype.kind == "c":
        raise Unsupported("eigenpair differentiation needs a full Hermitian spectrum")


_KATO = "T. Kato, Perturbation Theory for Linear Operators"
_SVD_DERIVATIVE = "G. W. Stewart, SVD Perturbation Theory, in SVD and Signal Processing II (1991)"


@tangent(
    Eigenpairs,
    where=_full_exact,
    proof="Structax.Derivatives.eigenpairs",
    reference=_KATO,
)
def eigenpairs_tangent(query: Eigenpairs, value, d):
    """Differentiate the Hermitian eigenpair equations with the eigenbasis held fixed."""
    values, vectors = value
    _require_hermitian(values)
    projected = d(lambda q: _adjoint(vectors) @ _action(q.operator, vectors))
    return _eigenpair_change(projected, values, vectors)


def _pair(cotangents, changes):
    return sum(
        kernels.sum((bar.conj() * dx).real) for bar, dx in zip(cotangents, changes, strict=True)
    )


@derivative(
    Eigenpairs,
    where=_full_exact,
    proof="Structax.Derivatives.eigenpairs",
    reference=_KATO,
)
def eigenpairs_pullback(query: Eigenpairs, value, cotangent):
    """Transpose the Hermitian eigenpair variation in the real inner product."""
    values, vectors = value
    _require_hermitian(values)

    def scalar(operator):
        projected = _adjoint(vectors) @ _action(operator, vectors)
        return _pair(cotangent, _eigenpair_change(projected, values, vectors))

    return Pullback({}, scalar)


def _metric_change(a, fixed, held):
    """Differentiate both equations in the metric frames, including dM and dN."""
    u, s, v, mu = (held[name] for name in ("left", "values", "right", "mu"))
    if not int(s.shape[0]):
        return u * 0, s * 0, v * 0
    image = operator_variation(fixed.coefficient, a.coefficient, v)
    dm = _adjoint(u) @ operator_variation(fixed.left, a.left, u)
    dn_v = operator_variation(fixed.right, a.right, v)
    dn = _adjoint(v) @ dn_v
    projected = _adjoint(mu) @ image
    # In instantaneous orthonormal frames the symmetric metric velocities
    # are half the respective Gram variations.
    core = projected + (dm * s - s[:, None] * dn) / 2
    du, dv, _, _, resolved = _svd_rotations(core, s, max(a.shape, key=int))
    ds = kernels.diagonal(core).real
    du, dv = u @ (du - dm / 2), v @ (dv - dn / 2)
    if u.shape[0] > s.shape[0]:
        du += (image - u @ projected) / s
    if v.shape[0] > s.shape[0]:
        rhs = operator_variation(fixed.coefficient.H, a.coefficient.H, mu) - dn_v * s
        dv += (ask(solve(fixed.right, rhs)) - v @ (_adjoint(v) @ rhs)) / s
    phase, valid = _phase_variation(v, dv)
    return du + u * phase, guard(ds, valid, resolved), dv + v * phase


def _wanted_triplets(parts, k):
    u, s, v = parts
    return u[:, :k], s[:k], v[:, :k]


@tangent(
    SingularTriplets,
    where=_exact,
    proof="Structax.Derivatives.singular_triplets",
    reference=_SVD_DERIVATIVE,
)
def singular_triplets_tangent(query: SingularTriplets, value, d, *, held):
    """Differentiate the two singular-vector equations with both bases held fixed."""
    left, values, right = (held["left"], held["values"], held["right"]) if held else value
    left_image = d(lambda q: _action(q.operator, right))
    right_image = d(lambda q: _action(q.operator.H, left))
    parts = _svd_change(left_image, right_image, left, values, right)
    return _wanted_triplets(parts, query.k)


@derivative(
    SingularTriplets,
    where=_exact,
    proof="Structax.Derivatives.singular_triplets",
    reference=_SVD_DERIVATIVE,
)
def singular_triplets_pullback(query: SingularTriplets, value, cotangent, *, held):
    """Transpose the thin SVD variation in the real inner product."""
    left, values, right = (held["left"], held["values"], held["right"]) if held else value

    def scalar(operator):
        parts = _svd_change(
            _action(operator, right), _action(operator.H, left), left, values, right
        )
        return _pair(cotangent, _wanted_triplets(parts, query.k))

    return Pullback({}, scalar)


@tangent(
    SingularTriplets,
    producers=(metric_singular_triplets, diagonal_metric_triplets),
    specializes=singular_triplets_tangent,
    proof="Structax.PolarSVD.metric_velocity",
)
def metric_triplets_tangent(query: SingularTriplets, value, d, *, held):
    """Differentiate the paired singular equations and metric normalizations together."""
    return tuple(
        d(lambda q: _wanted_triplets(_metric_change(q.operator, query.operator, held), q.k)[i])
        for i in range(3)
    )


@derivative(
    SingularTriplets,
    producers=(metric_singular_triplets, diagonal_metric_triplets),
    specializes=singular_triplets_pullback,
    proof="Structax.PolarSVD.metric_velocity",
)
def metric_triplets_pullback(query: SingularTriplets, value, cotangent, *, held):
    """Pair all three cotangents with the two-sided metric variation."""
    return Pullback(
        {},
        lambda a: _pair(
            cotangent, _wanted_triplets(_metric_change(a, query.operator, held), query.k)
        ),
    )


rules = (
    hermitian_pencil,
    positive_pencil_metric,
    generalized_eigenpairs,
    generalized_lobpcg_eigenpairs,
    hermitian_eigenpairs,
    general_eigenpairs,
    exact_singular_triplets,
    positive_singular_metrics,
    diagonal_metric_triplets,
    metric_singular_triplets,
    randomized_metric_triplets,
    metric_triplets_tangent,
    metric_triplets_pullback,
    lanczos_eigenpairs,
    lobpcg_eigenpairs,
    arnoldi_eigenpairs,
    randomized_singular_triplets,
    project_arnoldi,
    project_lanczos,
    eigenpairs_tangent,
    eigenpairs_pullback,
    singular_triplets_tangent,
    singular_triplets_pullback,
)

register_kinds()
