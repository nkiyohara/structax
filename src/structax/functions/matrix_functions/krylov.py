"""Hermitian Lanczos actions and stochastic trace quadrature."""

from dataclasses import dataclass

from ... import kernels
from ...answers import Status
from ...checks import tolerance as roundoff
from ...errors import Unsupported
from ...fields import static
from ...ir import ask, check, guard, measure
from ...methods import SLQ, Method, tolerance
from ...operators import Applied
from ...properties import Property, hermitian, invertible, positive_definite, positive_semidefinite
from ...queries import Apply, Trace, apply, working_precision
from ...rules.closure import as_original
from ...rules.core import fact, reduction
from ...rules.named import sign_probes
from ._common import Array, _columns, _length
from .scalar import _domain, _map_nodes
from .schur_parlett import spectrum


def _mean(samples):
    """The mean of the samples along the last axis, with its standard error measured."""
    count = int(samples.shape[-1])
    mean = kernels.sum(samples / count, axis=-1)
    if count == 1:
        error = kernels.abs(mean) * float("nan")
    else:
        scale = kernels.max(kernels.abs(samples), axis=-1)
        safe = kernels.where(scale > 0, scale, 1)
        centered = samples / safe[..., None] - (mean / safe)[..., None]
        deviations = kernels.abs(centered)
        squares = kernels.sum(deviations * deviations, axis=-1)
        error = scale * kernels.sqrt(squares / count / (count - 1))
    measure("standard_error", error)
    return mean


QUADRATURE = "S. Ubaru, J. Chen and Y. Saad, SIAM J. Matrix Anal. Appl. 38 (2017), 1075–1099"


KRYLOV = "Y. Saad, SIAM J. Numer. Anal. 29 (1992), 209–228; Higham, Functions of Matrices, §13"


_lanczos_domain = Property("Hermitian operand on the scalar function's spectral domain")


@fact(
    _lanczos_domain,
    when=hermitian,
    where=lambda a: _domain(a.function) not in ("positive", "nonnegative", "nonzero"),
    proof="Structax.Functions.lanczos_hermitian_domain",
)
def lanczos_hermitian_domain(a: Applied):
    """Lanczos builds a Hermitian compression of its operand."""
    return (a.operand,)


@fact(
    _lanczos_domain,
    when=positive_definite,
    where=lambda a: _domain(a.function) == "positive",
    proof="Structax.Functions.lanczos_positive_domain",
)
def lanczos_positive_domain(a: Applied):
    """A compression of a positive definite operand has positive eigenvalues."""
    return (a.operand,)


@fact(
    _lanczos_domain,
    when=positive_semidefinite,
    where=lambda a: _domain(a.function) == "nonnegative",
    proof="Structax.Functions.lanczos_nonnegative_domain",
)
def lanczos_nonnegative_domain(a: Applied):
    """A compression of a positive semidefinite operand has nonnegative eigenvalues."""
    return (a.operand,)


@fact(
    _lanczos_domain,
    when=(hermitian, invertible),
    where=lambda a: _domain(a.function) == "nonzero",
    proof="Structax.Functions.lanczos_nonzero_domain",
)
def lanczos_nonzero_domain(a: Applied):
    """The spectrum of a Hermitian invertible operand is real and nonzero."""
    return (a.operand,)


@reduction(
    Trace,
    when=_lanczos_domain,
    method=SLQ,
    proof="Structax.Functions.slq_trace",
    reference=QUADRATURE,
)
def trace_function_slq(a: Applied, method: SLQ, key: Array) -> Array:
    """Estimate tr f(A) by Gauss quadrature of independent sign probes."""
    if method.solve is not None or method.derivative != "quadrature":
        raise Unsupported(
            'SLQ for a matrix-function trace needs solve=None and derivative="quadrature"'
        )
    probes = sign_probes(a.operand, key, method.probes)
    n = int(a.shape[0])
    if n == 0:
        samples = kernels.sum(probes, axis=0)
    else:
        tri = kernels.lanczos_tridiagonal(
            lambda z: ask(apply(a.operand, z)), probes, steps=min(n, method.steps)
        )
        nodes, weights = kernels.gauss_quadrature(tri.diagonal, tri.off_diagonal)
        _, mapped = spectrum(a, nodes, ritz=True)
        samples = n * kernels.sum(weights * mapped, axis=0)
    return as_original(_mean(samples), Trace(operator=a).result(frozenset())[1])


@dataclass(frozen=True)
class LanczosFunction(Method):
    """Hermitian Krylov action with full reorthogonalization.

    Compare successive projections against a relative tolerance `rtol`. An invariant
    Krylov space gives the exact action up to rounding.
    """

    steps: int = static(default=30)
    rtol: float | None = static(default=None)

    def __post_init__(self):
        self._count("steps")
        if self.rtol is not None:
            self._real("rtol")


def _projection(a, diagonal, off_diagonal, active):
    m = len(diagonal)
    eye = kernels.eye(n=m, dtype=diagonal[0].dtype)
    jacobi = eye * kernels.concatenate(tuple(d[None] for d in diagonal))
    if m > 1:
        off = kernels.concatenate(tuple(d[None] for d in off_diagonal))
        upper = kernels.pad(eye[:-1, :-1] * off, after=1)
        upper = kernels.pad(upper.T, before=1).T
        jacobi += upper + upper.T
    nodes, vectors = kernels.eigh(jacobi)
    _, mapped, allowed, finite = _map_nodes(a, nodes)
    valid = kernels.all(kernels.where(active & kernels.ne(vectors[0], 0), allowed & finite, True))
    return vectors @ (mapped * vectors[0]), valid


def _lanczos_column(a, vector, steps, rtol):
    n = int(vector.shape[0])
    magnitude = _length(vector)
    active = magnitude > 0
    direction = vector / kernels.where(active, magnitude, 1)
    scale = roundoff(n, vector.dtype)
    basis, alpha, beta = [], [], []
    iterations = kernels.constant(value=0, dtype="index")
    for _ in range(steps):
        basis.append(direction[:, None])
        q = kernels.concatenate(tuple(basis), axis=1)
        image = ask(apply(a.operand, direction), columns=True)
        diagonal = kernels.real(kernels.sum(kernels.conj(direction) * image))
        alpha.append(kernels.where(active, diagonal, alpha[0] if alpha else 1))
        residual = image - q @ (q.conj().T @ image)
        residual -= q @ (q.conj().T @ residual)
        norm = _length(residual)
        resolved = active & (norm > scale * _length(image))
        beta.append(kernels.where(resolved, norm, 0))
        direction = kernels.where(resolved, residual / kernels.where(resolved, norm, 1), 0)
        iterations += kernels.astype(active, dtype=iterations.dtype)
        active = resolved

    any_nodes = magnitude > 0
    coordinates, valid = _projection(a, alpha, beta[:-1], any_nodes)
    image = q @ coordinates
    error = kernels.constant(value=float("inf"), dtype=coordinates.dtype)
    if steps > 1:
        previous, valid_previous = _projection(a, alpha[:-1], beta[:-2], any_nodes)
        error = _length(coordinates - kernels.pad(previous, after=1))
        valid &= kernels.where(active & (steps < n), valid_previous, True)
    # At breakdown the Krylov space is invariant. An n-dimensional basis is complete.
    error = kernels.where(active & (steps < n), error, 0)
    converged = error <= rtol * _length(image)
    value = kernels.where(any_nodes, magnitude * image, 0)
    valid &= kernels.isfinite(magnitude) & kernels.all(kernels.isfinite(value))
    return value, iterations, converged, valid, error


# Mapped callback statuses are reduced across columns by the map region.
@reduction(
    Apply,
    batchable=False,
    when=_lanczos_domain,
    method=LanczosFunction,
    proof="Structax.Functions.lanczos_action",
    reference=KRYLOV,
)
def apply_function_lanczos(a: Applied, vector: Array, method: LanczosFunction) -> Array:
    """Use a Lanczos projection of f(A) with an indicator from successive projections."""
    dtype = working_precision(a, vector)
    n = int(a.shape[0])
    columns = _columns(kernels.astype(vector, dtype=dtype))
    count = int(columns.shape[1])
    if not n or not count:
        return kernels.zeros(vector.shape, dtype=dtype, like=vector)
    steps = min(n, method.steps)
    rtol = tolerance(method, columns.dtype)
    values, iterations, passed, valid, error = kernels.map(
        lambda b: _lanczos_column(a, b, steps, rtol), columns.T, count=count
    )
    if vector.ndim == 1:
        values, iterations, passed, valid, error = (
            values[0],
            iterations[0],
            passed[0],
            valid[0],
            error[0],
        )
    else:
        values = values.T
    measure("iterations", iterations)
    # The plan exposes this measurement. Diagnostics has no dedicated error field yet.
    measure("error_indicator", error)
    each = vector.ndim == 2
    return guard(
        as_original(values, dtype),
        check(passed, Status.NOT_CONVERGED, per_column=each),
        check(valid, per_column=each),
    )
