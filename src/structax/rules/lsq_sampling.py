"""Sampling through a precision solve and least squares through local blocks."""

from typing import Any

from .. import checks, kernels, methods
from ..answers import Status
from ..errors import Unsupported
from ..ir import ask, check, guard
from ..methods import Method
from ..operators import Block, BlockDiagonal, Inverse, Stack
from ..properties import positive_definite
from ..queries import LeastSquares, Sample, apply, lstsq, sample, solve, working_precision
from . import shapes
from .closure import as_original
from .core import reduction


@reduction(
    Sample,
    when=positive_definite,
    method=Method,
    proof="Structax.SamplingLsq.perturb_and_map",
    reference="G. Papandreou and A. L. Yuille, Gaussian Sampling by Local Perturbations (2010)",
)
def sample_precision(a: Inverse, key: Any, count: int | None, method: Method | None) -> Any:
    """If b has covariance P, then x = P⁻¹ b has covariance P⁻¹ for positive definite P."""
    if key is None:
        raise Unsupported("a sample needs a random key")
    if method is not None and not (hasattr(method, "rtol") and hasattr(method, "atol")):
        raise Unsupported("a precision sample needs a solve method with a residual tolerance")
    precision = a.operand
    rhs = ask(sample(precision, key, count=count))
    result = ask(solve(precision, rhs, method=method))
    try:
        product = precision.matvec(result)
    except Unsupported:
        product = ask(apply(precision, result))
    if method is None:
        error = checks.backward_error(product, result, rhs, precision.norm_bound())
        valid = check(error <= checks.tolerance(precision.shape[0], result.dtype))
    else:
        rtol = methods.tolerance(method, result.dtype)
        valid = check(
            checks.within_tolerance(product, rhs, rtol, method.atol), Status.NOT_CONVERGED
        )
    return guard(as_original(result, working_precision(a)), valid)


def _no_truncation(rtol, rank):
    if rtol is not None or rank is not None:
        raise Unsupported("a global cutoff or rank promise needs the singular values of the design")


@reduction(
    LeastSquares,
    where=lambda a: int(a.shape[0]) >= int(a.shape[1]),
    proof="Structax.SamplingLsq.lstsq_stack",
)
def lstsq_stack(a: Stack, vector: Any, rtol: float | None, rank: int | None) -> Any:
    """Fit each block of the rectangular direct sum to its rows of the right-hand side."""
    _no_truncation(rtol, rank)
    value = a.H.apply_parts(vector, lambda block, rhs: ask(lstsq(block.H, rhs), columns=True))
    value = as_original(value, working_precision(a, vector))
    return guard(value, check(kernels.all(kernels.isfinite(value), axis=0), per_column=True))


def _coupled(a):
    if len(a.rows) != 1 or len(a.rows[0]) != 2:
        return False
    shared, local = a.rows[0]
    if not isinstance(local, (BlockDiagonal, Stack)):
        return False
    blocks = local.blocks if isinstance(local, BlockDiagonal) else (local.block(),)
    return (
        0 < int(shared.shape[1])
        and int(a.shape[0]) >= int(a.shape[1])
        and all(0 < int(b.shape[1]) <= int(b.shape[0]) for b in blocks)
    )


def _coupled_forms(a):
    shared, local = a.rows[0]
    parts = (
        (shapes.Request(local, shapes.each(shapes.dense)),)
        if isinstance(local, Stack)
        else tuple(shapes.Request(b, shapes.dense) for b in local.blocks)
    )
    return (shapes.Request(shared, shapes.dense), *parts)


def _reflect(vector, primal, weight):
    adjoint = kernels.conj(vector)
    projected = kernels.matmul(adjoint, primal) * weight
    update = vector * projected if len(primal.shape) == 1 else kernels.outer(vector, projected)
    return primal - update


def _rows(rows):
    return kernels.concatenate(tuple(row[None, ...] for row in rows))


def _eliminate(local, shared, rhs, dtype):
    """Triangularize the local columns and apply their reflectors to the other columns."""
    panel = kernels.astype(local.oriented(local.matrix), dtype=dtype)
    upper, top, head = [], [], []
    for j in range(int(panel.shape[1])):
        column = panel[:, 0]
        scale = kernels.max(kernels.abs(column))
        unit = column / kernels.where(kernels.eq(scale, 0), 1, scale)
        first = kernels.abs(unit[0])
        phase = kernels.where(kernels.eq(first, 0), 1, unit[0]) / kernels.where(
            kernels.eq(first, 0), 1, first
        )
        alpha = -phase * kernels.sqrt(kernels.sum(kernels.power(kernels.abs(unit), exponent=2)))
        vector = kernels.concatenate(((unit[0] - alpha)[None], unit[1:]))
        length = kernels.sum(kernels.power(kernels.abs(vector), exponent=2))
        weight = 2 / kernels.where(kernels.eq(length, 0), 1, length)
        rest = _reflect(vector, panel[:, 1:], weight)
        reflected = _reflect(vector, shared, weight)
        rotated = _reflect(vector, rhs, weight)
        upper.append(kernels.pad(kernels.concatenate(((alpha * scale)[None], rest[0])), before=j))
        top.append(reflected[0])
        head.append(rotated[0])
        panel, shared, rhs = rest[1:], reflected[1:], rotated[1:]
    r = _rows(upper)
    valid = check(checks.resolved(kernels.diagonal(r), kernels.max(kernels.abs(r))))
    return guard(r, valid), _rows(top), _rows(head), shared, rhs


def _recover(r, top, head, shared_fit):
    return kernels.solve_triangular(r, head - kernels.matmul(top, shared_fit), lower=False)


@reduction(
    LeastSquares,
    where=_coupled,
    forms=_coupled_forms,
    proof="Structax.SamplingLsq.coupled_qr",
    reference="N. Demmel et al., Square Root Bundle Adjustment (2021), §4",
)
def lstsq_coupled_qr(
    a: Block, forms: Any, vector: Any, rtol: float | None, rank: int | None
) -> Any:
    """For [A B] with local columns B, solve the orthogonal remainder for x and then
    recover each local y by triangular substitution. The design must have full column rank."""
    _no_truncation(rtol, rank)
    dtype = working_precision(a, vector)
    shared, *local = forms
    matrix = kernels.astype(shared.oriented(shared.matrix), dtype=dtype)
    rhs = kernels.astype(vector, dtype=dtype)
    if isinstance(local[0], Stack):
        (stack,) = local
        rows = stack.block().shape[0]
        a_rows = kernels.reshape(matrix, shape=(stack.count, rows, *matrix.shape[1:]))
        b_rows = kernels.reshape(rhs, shape=(stack.count, rows, *rhs.shape[1:]))

        def eliminate(*args):
            return _eliminate(stack.block(args[:-2]), *args[-2:], dtype)

        r, top, head, tail, reduced_rhs = kernels.map(
            eliminate, (*stack.arrays(), a_rows, b_rows), count=stack.count
        )
        reduced = kernels.reshape(tail, shape=(stack.count * tail.shape[1], matrix.shape[1]))
        target = kernels.reshape(reduced_rhs, shape=(reduced.shape[0], *rhs.shape[1:]))
    else:
        sizes = tuple(part.shape[0] for part in local)
        panels = zip(
            local, kernels.split(matrix, sizes=sizes), kernels.split(rhs, sizes=sizes), strict=True
        )
        pieces = tuple(_eliminate(b, c, d, dtype) for b, c, d in panels)
        r, top, head, tails, targets = zip(*pieces, strict=True)
        reduced, target = kernels.concatenate(tails), kernels.concatenate(targets)

    q, reduced_r = kernels.qr(reduced)
    valid = check(checks.resolved(kernels.diagonal(reduced_r), kernels.max(kernels.abs(matrix))))
    projected = kernels.matmul(kernels.conj(kernels.transpose(q)), target)
    x = guard(kernels.solve_triangular(reduced_r, projected, lower=False), valid)
    if isinstance(local[0], Stack):
        y = kernels.map(lambda r, c, d: _recover(r, c, d, x), (r, top, head), count=stack.count)
        locals_fit = kernels.reshape(y, shape=(stack.shape[1], *rhs.shape[1:]))
    else:
        locals_fit = kernels.concatenate(
            tuple(_recover(r_i, c, d, x) for r_i, c, d in zip(r, top, head, strict=True))
        )
    return kernels.concatenate((x, locals_fit))


rules = (sample_precision, lstsq_stack, lstsq_coupled_qr)
