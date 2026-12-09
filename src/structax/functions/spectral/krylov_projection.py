"""Unrestarted Arnoldi and Lanczos projections."""

from dataclasses import dataclass
from numbers import Integral

from ... import checks, kernels
from ...fields import static
from ...ir import guard, measure, require
from ...kernels.declare import RegionArgument, kernel
from ...methods import Arnoldi, Lanczos
from ...operators import Array, Operator
from ...properties import hermitian
from ...queries import Query, count_arg, is_square, vector_shape, working_precision
from ...result import Status
from ...rules.core import reduction
from ._common import _KRYLOV_SCHUR, _action, _adjoint, _finite, _rounding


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


@dataclass(frozen=True, repr=False, kw_only=True)
class KrylovProjection(Query):
    """An unrestarted Arnoldi or Lanczos basis, core, final residual and active mask."""

    __module__ = __package__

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
