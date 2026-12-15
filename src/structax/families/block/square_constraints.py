"""Saddle-point matrices [[A, C], [B, 0]] eliminated through square constraint blocks.

Every rule here refuses a constraint that is singular to working precision. A promised
positive definite A can instead select its Schur complement, and a formation limit that
admits the whole matrix can select dense LU. Those routes keep their own checks, and
dense LU accepts any answer with a small backward error."""

from typing import Any, cast

from ... import kernels
from ...calculus.blocks import diagonal_block_parts
from ...checks import pivot_tolerance
from ...ir import ask, guard, require
from ...methods import HagerHigham
from ...operators import Block, Inverse, Operator, Zero, inv
from ...queries import (
    Apply,
    DiagonalEntries,
    Query,
    SLogDet,
    apply,
    rcond,
    slogdet,
    solve,
)
from ...rules.core import reduction
from ...rules.forwarding import as_original

Array = Any

_REFERENCE = "M. Benzi, G. H. Golub and J. Liesen, Acta Numerica 14 (2005), 1–137, §3"


def _parts(a: Operator) -> tuple[Operator, Operator, Operator, bool] | None:
    """The blocks C and B of [[A, C], [B, 0]] or [[0, C], [B, A]], the remaining block A
    and whether it leads. Both off-diagonal blocks are square. No promise is needed:
    the whole matrix is invertible exactly when both of them are."""
    if not isinstance(a, Block) or len(a.rows) != 2 or len(a.rows[0]) != 2:
        return None
    (first, upper), (lower, last) = a.rows
    if first is None or last is None or upper is None or lower is None:
        return None
    if any(isinstance(p, Zero) or p.shape[0] != p.shape[1] for p in (upper, lower)):
        return None
    if isinstance(last, Zero):
        return upper, lower, first, True
    return (upper, lower, last, False) if isinstance(first, Zero) else None


def _regular(part: Operator) -> Array:
    """`OK` while the reciprocal 1-norm condition number of a constraint stays above
    rounding level. A backward-stable solve cannot see this loss. The estimate reuses
    the factors of `part`. It can only overestimate the reciprocal, up to rounding."""
    estimate = cast(Array, ask(rcond(part, ord=1, method=HagerHigham())))
    return require(estimate > pivot_tolerance(int(part.shape[0]), estimate.dtype))


@reduction(
    Apply,
    batchable=True,
    where=lambda a: _parts(a.operand) is not None,
    proof="Structax.KktHodlr.square_constraint_solve",
    reference=_REFERENCE,
)
def solve_square_constraints(a: Inverse, vector: Array) -> Array:
    """For [[A, C], [B, 0]] [x₁; x₂] = [b₁; b₂], solve B x₁ = b₂ and then C x₂ = b₁ − A x₁.
    The mirrored form [[0, C], [B, A]] solves C x₂ = b₁ and then B x₁ = b₂ − A x₂. A is
    only applied, so it may be singular or zero. These substitutions read the
    factorization `Structax.KktHodlr.square_constraint_factor`."""
    parts = _parts(a.operand)
    assert parts is not None
    upper, lower, other, leading = parts
    m = int(upper.shape[0])
    top, bottom = vector[:m], vector[m:]

    def substitute(first, second, value, rest):
        x = ask(solve(first, value), per_column=True)
        if not isinstance(other, Zero):
            rest = rest - ask(apply(other, x), per_column=True)
        return x, ask(solve(second, rest), per_column=True)

    if leading:
        head, tail = substitute(lower, upper, bottom, top)
    else:
        tail, head = substitute(upper, lower, top, bottom)
    _, dtype = apply(a, vector).output_spec(frozenset())
    result = kernels.concatenate((as_original(head, dtype), as_original(tail, dtype)))
    return guard(result, _regular(upper), _regular(lower))


@reduction(
    SLogDet,
    where=lambda a: _parts(a) is not None,
    proof="Structax.KktHodlr.square_constraint_signed_det",
    reference=_REFERENCE,
)
def slogdet_square_constraints(a: Block) -> tuple[Array, Array]:
    """det [[A, C], [B, 0]] = (−1)^{mn} det C det B for C of order m and B of order n, and
    likewise for [[0, C], [B, A]]. The matrix is regular exactly when B and C are
    (`Structax.KktHodlr.square_constraint_det`), whatever A is."""
    parts = _parts(a)
    assert parts is not None
    upper, lower, _, _ = parts
    phase, magnitude = cast(tuple[Array, Array], ask(slogdet(upper)))
    second, other = cast(tuple[Array, Array], ask(slogdet(lower)))
    phase = phase * second
    if int(upper.shape[0]) * int(lower.shape[0]) % 2:
        phase = -phase
    (_, sign), (_, log) = slogdet(a).output_spec(frozenset())
    statuses = _regular(upper), _regular(lower)
    return (
        guard(as_original(phase, sign), *statuses),
        guard(as_original(magnitude + other, log), *statuses),
    )


@reduction(
    Query,
    where=lambda q: isinstance(q.operator, Inverse) and _parts(q.operator.operand) is not None,
    proof="Structax.KktHodlr.square_constraint_inverse",
)
def diagonal_inverse_square_constraints(query: DiagonalEntries) -> Array:
    """[[A, C], [B, 0]]⁻¹ = [[0, B⁻¹], [C⁻¹, −C⁻¹ A B⁻¹]] for square B and C, and
    [[0, C], [B, A]]⁻¹ = [[−B⁻¹ A C⁻¹, B⁻¹], [C⁻¹, 0]]. Read the diagonal from these blocks."""
    parts = _parts(cast(Inverse, query.operator).operand)
    assert parts is not None
    upper, lower, other, leading = parts
    m, n = int(upper.shape[0]), int(lower.shape[0])
    top, bottom = inv(lower), inv(upper)
    # Row and column starts in the order a diagonal visits the blocks.
    blocks: list[tuple[int, int, Operator]] = [(0, m, top), (n, 0, bottom)]
    if not isinstance(other, Zero):
        if leading:
            blocks.append((n, m, -(bottom @ other @ top)))
        else:
            blocks.insert(0, (0, 0, -(top @ other @ bottom)))
    # A diagonal can miss the inverse of either constraint, even for a zero answer.
    return guard(diagonal_block_parts(query, blocks), _regular(upper), _regular(lower))


RULES = (
    solve_square_constraints,
    slogdet_square_constraints,
    diagonal_inverse_square_constraints,
)
