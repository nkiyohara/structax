"""Arnoldi and Lanczos projections, including restarted Arnoldi."""

from ... import checks, kernels
from ...ir import guard, measure, require
from ...kernels.declare import RegionArgument, kernel
from ...kernels.library import Kernels
from ...methods import Arnoldi, Lanczos
from ...operators import Array, Operator
from ...properties import hermitian
from ...queries import working_precision
from ...result import Status
from ...rules.core import reduction
from ._common import (
    _KRYLOV_SCHUR,
    _action,
    _adjoint,
    _finite,
    _orthogonality_tolerance,
    _relation_tolerance,
    _structure_tolerance,
)
from .queries import KrylovProjection


def _projection_regions(action, start, *, width, **options):
    return (RegionArgument(0, "action", ((start, start.shape),), width),)


@kernel(
    result=lambda action, start, width, function_action=False: (
        ((start.shape[0], width), start.dtype),
        ((start.shape[0], width), start.dtype),
        ((width,), "real") if function_action else ((), "index"),
        ((), "index"),
    ),
    regions=_projection_regions,
    flops=lambda action, start, width, function_action=False: (
        (48 if function_action else 16) * start.shape[0] * width**2
    ),
    memory=lambda action, start, width, **options: start.shape[0] * (2 * width + 8) + width,
    kind="iteration",
)
def arnoldi_projection(action, start, *, width, function_action=False): ...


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


def _project(a, vector, steps, *, lanczos, function_action=False):
    dtype = working_precision(a, vector)
    vector = kernels.astype(vector, dtype=dtype)
    q, images, info = arnoldi_projection(
        lambda x: _action(a, x), vector, width=steps, function_action=function_action
    )
    count = steps if function_action else info
    rows = kernels.arange(n=steps)
    active = rows < count
    last = kernels.eq(rows + 1, count)
    raw = _adjoint(q) @ images
    upper = rows[:, None] <= rows + 1
    if lanczos:
        upper = upper & (rows[:, None] + 1 >= rows)
    h = kernels.where(upper, raw, 0)
    if function_action:
        # The recurrence norms retain small links that Qᴴ AQ can lose to
        # cancellation, and give exact zero for a completed direction.
        h = kernels.where(kernels.eq(rows[:, None], rows + 1), info, h)
    residual = images - q @ h
    tail = kernels.sum(kernels.where(last, residual, 0), axis=1)
    gram_tol = _orthogonality_tolerance(a, q.dtype)
    defect = _relation_tolerance(a, q.dtype)
    gram = _adjoint(q) @ q
    identity = kernels.eye(n=steps, dtype=q.dtype) * active
    valid = (
        (count > 0)
        & _finite(q, h, residual)
        & kernels.all(kernels.abs(gram - identity) <= gram_tol)
        & kernels.all(
            checks.column_norm(residual - tail[:, None] * last)
            <= defect * checks.column_norm(images)
        )
        & kernels.all(
            kernels.abs(_adjoint(q) @ tail) <= gram_tol * kernels.max(checks.column_norm(images))
        )
    )
    statuses = [require(valid, Status.NOT_CONVERGED)]
    if lanczos:
        symmetric = kernels.all(
            kernels.abs(raw - _adjoint(raw))
            <= _structure_tolerance(a, q.dtype) * kernels.max(kernels.abs(raw))
        )
        statuses.append(require(symmetric, Status.VIOLATED))
    if function_action:
        return guard(q, *statuses), h, info
    measure("iterations", count)
    return guard(q, *statuses), h, tail, active


@reduction(
    KrylovProjection,
    method=Arnoldi,
    proof="Structax.SpectralExtra.projection",
    reference=_KRYLOV_SCHUR,
)
def project_arnoldi(a: Operator, vector: Array, steps: int, function_action: bool):
    """Verify the Arnoldi relation on the unrestarted, reorthogonalized basis."""
    return _project(a, vector, steps, lanczos=False, function_action=function_action)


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


KERNELS = Kernels(
    arnoldi_projection,
    restarted_arnoldi,
)
