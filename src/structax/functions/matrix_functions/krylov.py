"""Hermitian Lanczos actions and stochastic trace quadrature."""

from ... import kernels
from ...calculus.named import sign_probes
from ...checks import pivot_tolerance
from ...errors import Unsupported
from ...ir import ask, guard, hold, measure, require
from ...ir.statistics import sample_mean
from ...kernels import streams
from ...methods import SLQ, LanczosFunction, iteration_tolerance
from ...operators import AppliedFunction
from ...properties import Property, hermitian, invertible, positive_definite, positive_semidefinite
from ...queries import Apply, Trace, apply, working_precision
from ...result import Status
from ...rules.core import fact, reduction
from ...rules.forwarding import as_original
from ._common import Array, _columns, _length
from .scalar import _domain, _map_nodes
from .schur_parlett import spectrum

QUADRATURE = "S. Ubaru, J. Chen and Y. Saad, SIAM J. Matrix Anal. Appl. 38 (2017), 1075–1099"


KRYLOV = "Y. Saad, SIAM J. Numer. Anal. 29 (1992), 209–228; Higham, Functions of Matrices, §13"


_lanczos_domain = Property("Hermitian operand on the scalar function's spectral domain")


@fact(
    _lanczos_domain,
    when=hermitian,
    where=lambda a: _domain(a.function) not in ("positive", "nonnegative", "nonzero"),
    proof="Structax.Functions.lanczos_hermitian_domain",
)
def lanczos_hermitian_domain(a: AppliedFunction):
    """Lanczos builds a Hermitian compression of its operand."""
    return (a.operand,)


@fact(
    _lanczos_domain,
    when=positive_definite,
    where=lambda a: _domain(a.function) == "positive",
    proof="Structax.Functions.lanczos_positive_domain",
)
def lanczos_positive_domain(a: AppliedFunction):
    """A compression of a positive definite operand has positive eigenvalues."""
    return (a.operand,)


@fact(
    _lanczos_domain,
    when=positive_semidefinite,
    where=lambda a: _domain(a.function) == "nonnegative",
    proof="Structax.Functions.lanczos_nonnegative_domain",
)
def lanczos_nonnegative_domain(a: AppliedFunction):
    """A compression of a positive semidefinite operand has nonnegative eigenvalues."""
    return (a.operand,)


@fact(
    _lanczos_domain,
    when=(hermitian, invertible),
    where=lambda a: _domain(a.function) == "nonzero",
    proof="Structax.Functions.lanczos_nonzero_domain",
)
def lanczos_nonzero_domain(a: AppliedFunction):
    """The spectrum of a Hermitian invertible operand is real and nonzero."""
    return (a.operand,)


@reduction(
    Trace,
    when=_lanczos_domain,
    method=SLQ,
    proof="Structax.Functions.slq_trace",
    reference=QUADRATURE,
)
def trace_function_slq(a: AppliedFunction, method: SLQ, key: Array) -> Array:
    """Estimate tr f(A) by Gauss quadrature of independent sign probes."""
    if method.inner_method is not None or method.derivative != "quadrature":
        raise Unsupported(
            'SLQ for a matrix-function trace needs solve=None and derivative="quadrature"'
        )
    probes = sign_probes(a.operand, key, method.num_probes, tag=streams.SLQ)
    n = int(a.shape[0])
    if n == 0:
        samples = kernels.sum(probes, axis=0)
    else:
        tri = kernels.lanczos_tridiagonal(
            lambda z: ask(apply(a.operand, z)), probes, steps=min(n, method.num_steps)
        )
        nodes, weights = kernels.gauss_quadrature(tri.diagonal, tri.off_diagonal)
        _, mapped = spectrum(a, nodes, ritz=True)
        samples = n * kernels.sum(weights * mapped, axis=0)
    return as_original(sample_mean(samples), Trace(operator=a).output_spec(frozenset())[1])


def _projection(a, diagonal, off_diagonal, active, *, parts=False):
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
    result = vectors @ (mapped * vectors[0]), valid
    return (*result, nodes, vectors, mapped) if parts else result


def _lanczos_column(a, vector, steps, rtol):
    n = int(vector.shape[0])
    magnitude = _length(vector)
    active = magnitude > 0
    direction = vector / kernels.where(active, magnitude, 1)
    scale = pivot_tolerance(n, vector.dtype)
    basis, alpha, beta = [], [], []
    iterations = kernels.constant(value=0, dtype="index")
    for _ in range(steps):
        basis.append(direction[:, None])
        q = kernels.concatenate(tuple(basis), axis=1)
        image = ask(apply(a.operand, direction), per_column=True)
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
    coordinates, valid, nodes, vectors, mapped = _projection(
        a, alpha, beta[:-1], any_nodes, parts=True
    )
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
    return value, iterations, converged, valid, error, q @ vectors, nodes, mapped


# Mapped callback statuses are reduced across columns by the map region.
@reduction(
    Apply,
    batchable=False,
    when=_lanczos_domain,
    method=LanczosFunction,
    proof="Structax.Functions.lanczos_action",
    reference=KRYLOV,
)
def apply_function_lanczos(a: AppliedFunction, vector: Array, method: LanczosFunction) -> Array:
    """Use a Lanczos projection of f(A) with an indicator from successive projections.

    AD holds each RHS's Krylov basis Q fixed and differentiates
    Q f(Qᴴ A Q) Qᴴ b, using divided differences on the small projection.
    This is the exact projected analytic derivative, not the derivative of
    basis construction or stopping. It equals the full derivative for a
    complete basis, or for variations staying in the held invariant space.
    Primal convergence alone does not certify derivative convergence.
    """
    dtype = working_precision(a, vector)
    n = int(a.shape[0])
    columns = _columns(kernels.astype(vector, dtype=dtype))
    count = int(columns.shape[1])
    if not n or not count:
        return kernels.zeros(vector.shape, dtype=dtype, like=vector)
    steps = min(n, method.num_steps)
    rtol = iteration_tolerance(method, columns.dtype)
    values, iterations, passed, valid, error, basis, nodes, mapped = kernels.map(
        lambda b: _lanczos_column(a, b, steps, rtol), columns.T, count=count
    )
    hold("lanczos_basis", basis)
    hold("lanczos_nodes", nodes)
    hold("lanczos_values", mapped)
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
        require(passed, Status.NOT_CONVERGED, per_column=each),
        require(valid, per_column=each),
    )
