"""Least squares through rectangular direct sums and coupled block elimination."""

from typing import Any

from .. import checks, kernels
from ..errors import Unsupported
from ..ir import ask, check, guard
from ..operators import Block, BlockDiagonal, Kronecker, Operator, Stack, block_diag, diag
from ..queries import LeastSquares, lstsq, working_precision
from . import shapes
from .core import factorization, reduction
from .forwarding import as_original
from .spectral import _rank_mask, singular_parts


def _no_truncation(rtol, rank):
    if rtol is not None or rank is not None:
        raise Unsupported("a global cutoff or rank promise needs the singular values of the design")


def _global_fit(a, form, vector, rtol, rank):
    left, values, right = singular_parts(form)
    keep, statuses = _rank_mask(a, values, rtol, rank)
    reciprocal = guard(kernels.where(keep, 1 / kernels.where(keep, values, 1), 0), *statuses)
    result = right.matvec(diag(reciprocal).matvec(left.H.matvec(vector)))
    return as_original(result, working_precision(a, vector))


@reduction(
    LeastSquares,
    batchable=True,
    forms=lambda a: (shapes.Request(a, shapes.isometric),),
    proof="Structax.KronMulti.global_cutoff",
)
def lstsq_global_tensor(
    a: Kronecker | BlockDiagonal,
    forms: Any,
    vector: Any,
    rtol: float | None,
    rank: int | None,
) -> Any:
    """Apply one cutoff to the complete product or union of singular values."""
    return _global_fit(a, forms[0], vector, rtol, rank)


@factorization(
    shapes.isometric,
    forms=lambda a: (shapes.Request(a, shapes.each(shapes.isometric)),),
    proof="Structax.KronMulti.isometric_stack",
)
def isometric_stack_global(a: Stack, forms: Any) -> Operator:
    """Expose each mapped singular basis to global cutoffs and their residual check."""
    (stack,) = forms
    arrays = stack.arrays()
    return block_diag(*(stack.block(tuple(x[i] for x in arrays)) for i in range(stack.count)))


@reduction(
    LeastSquares,
    batchable=True,
    forms=lambda a: (shapes.Request(a, shapes.isometric),),
    proof="Structax.KronMulti.global_cutoff",
)
def lstsq_stack_global(
    a: Stack, forms: Any, vector: Any, rtol: float | None, rank: int | None
) -> Any:
    """Use one global singular-value threshold across every block of a stack."""
    return _global_fit(a, forms[0], vector, rtol, rank)


@reduction(
    LeastSquares,
    batchable=False,
    where=lambda a: int(a.shape[0]) >= int(a.shape[1]),
    proof="Structax.SamplingLsq.lstsq_stack",
)
def lstsq_stack(a: Stack, vector: Any, rtol: float | None, rank: int | None) -> Any:
    """Keep the mapped full-rank solve when no truncation or global rank is requested."""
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
    batchable=True,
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


rules = (
    isometric_stack_global,
    lstsq_global_tensor,
    lstsq_stack_global,
    lstsq_stack,
    lstsq_coupled_qr,
)
