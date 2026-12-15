"""Eigenpair rules for Hermitian-definite pencils."""

from ... import checks, kernels
from ...calculus.named import apply_preconditioner, ritz_count, start_vector
from ...ir import ask, guard, measure, require, verify_promise
from ...kernels.declare import RegionArgument, kernel
from ...kernels.library import Kernels
from ...methods import LOBPCG, iteration_tolerance
from ...operators import Array, Dense, Diagonal, Identity
from ...properties import hermitian, positive_definite
from ...queries import diagonal, real_dtype, solve, working_precision
from ...result import Status
from ...rules import forms as factored_forms
from ...rules.core import fact, reduction
from ...rules.forwarding import as_original
from ._common import (
    _GOLUB,
    _accurate,
    _action,
    _adjoint,
    _algebraic_order,
    _columns,
    _finite,
    _orthogonality_tolerance,
    _phase,
    _positive_metric,
    _relation_tolerance,
    _structure_tolerance,
)
from .queries import Eigenpairs, End, _Pencil


@fact(hermitian, when=hermitian, proof="Structax.SpectralExtra.hermitian_pencil")
def hermitian_pencil(a: _Pencil):
    """Both members of a Hermitian pencil are Hermitian."""
    return a.a, a.b


@fact(_positive_metric, when=positive_definite, proof="Matrix.posDef_iff_dotProduct_mulVec")
def positive_pencil_metric(a: _Pencil):
    """A definite pencil has a positive definite metric."""
    return (a.b,)


def _pencil_forms(a):
    return (factored_forms.FormRequest((a.b, a.a), factored_forms.separated),)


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
    rounding = _structure_tolerance(a, vectors.dtype)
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
    gram_error = kernels.all(
        kernels.abs(gram - identity) <= _orthogonality_tolerance(a, vectors.dtype) * scale
    )
    statuses = [
        require(
            _finite(values, vectors, kx, mx) & gram_error & accurate,
            Status.UNRESOLVED if full else Status.NOT_CONVERGED,
        )
    ]
    partial = full and int(vectors.shape[1]) < int(a.shape[0])
    for operand, local, images in ((a.a, projected, kx), (a.b, gram, mx)):
        if partial and isinstance(operand, Identity):
            continue
        if partial and isinstance(operand, Diagonal):
            entries = operand.values
            symmetric = kernels.all(
                kernels.abs(entries - entries.conj()) <= rounding * kernels.abs(entries)
            )
            finite = _finite(entries)
            statuses.append(require(finite))
            statuses.append(
                verify_promise(hermitian, operand, kernels.where(finite, symmetric, True))
            )
            continue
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
    basis, _, diagonal_form = factored_forms.separated.parts(forms[0])
    dtype = working_precision(a)
    values = as_original(ask(diagonal(diagonal_form)), real_dtype(a))
    order = _algebraic_order(values, k, which)
    # A projected Hermiticity check needs a complete basis. Only truncate early
    # when both promises can be checked independently on the original storage.
    partial = (
        k is not None
        and k < int(a.shape[0])
        and all(isinstance(op, (Dense, Diagonal, Identity)) for op in (a.a, a.b))
    )
    selected = kernels.gather(values, order)
    if partial:
        rhs = kernels.one_hot(order, n=a.shape[0], dtype=dtype).T
    else:
        rhs = kernels.eye(n=a.shape[0], dtype=dtype)
    vectors = ask(solve(basis.H, rhs))
    if not int(a.shape[0]):
        return values, vectors
    mx = _action(a.b, vectors)
    norms = kernels.real(kernels.sum(vectors.conj() * mx, axis=0))
    normalizable = kernels.all(kernels.isfinite(norms) & (norms > 0))
    rescale = _phase(vectors) / kernels.sqrt(kernels.where(norms > 0, norms, 1))
    vectors = vectors * rescale
    statuses = _verify_pencil(
        a,
        selected if partial else values,
        vectors,
        _relation_tolerance(a, vectors.dtype),
        full=True,
        mx=mx * rescale,
    )
    statuses.append(require(normalizable))
    return guard(selected, *statuses), vectors if partial else _columns(vectors, order)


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
    rtol = iteration_tolerance(method, start.dtype)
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


KERNELS = Kernels(
    generalized_lobpcg,
)
