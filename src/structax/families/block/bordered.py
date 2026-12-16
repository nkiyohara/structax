"""Bordered matrices [[A, Cᴴ], [C, 0]] whose leading block may be singular.

Block elimination through A needs A⁻¹. Here A only has to be positive definite on the
kernel of C, as for a precision or an elliptic operator with a null space that the
constraint removes."""

from typing import Any, cast

from ... import kernels
from ...calculus.blocks import bordered_semidefinite_parts
from ...ir import ask, guard
from ...operators import Block, Inverse, pinv
from ...queries import (
    Apply,
    LogAbsDet,
    SLogDet,
    apply,
    constrained_solve,
    log_pdet,
    logabsdet,
    restricted_logdet,
    slogdet,
)
from ...rules.core import reduction
from ...rules.forwarding import as_original

Array = Any

_REFERENCE = "M. Benzi, G. H. Golub and J. Liesen, Acta Numerica 14 (2005), 1–137, §3"


@reduction(
    Apply,
    batchable=True,
    where=lambda a: bordered_semidefinite_parts(a.operand) is not None,
    proof="Structax.Constrained.bordered_solution",
    reference=_REFERENCE,
)
def solve_bordered_semidefinite(a: Inverse, vector: Array) -> Array:
    """For [[A, Cᴴ], [C, 0]] [x; λ] = [b; d], x minimizes ½ xᴴ A x − Re bᴴ x over
    C x = d, and then λ = C⁺ᴴ (b − A x)."""
    leading, lower = cast(tuple, bordered_semidefinite_parts(a.operand))
    n = int(leading.shape[0])
    b, d = vector[:n], vector[n:]
    x = ask(constrained_solve(leading, b, constraints=lower, values=d), per_column=True)
    force = b - ask(apply(leading, x), per_column=True)
    rows = int(lower.shape[0])
    multiplier = ask(apply(pinv(lower, rank=rows).H, force), per_column=True)
    _, dtype = apply(a, vector).output_spec(frozenset())
    return kernels.concatenate((as_original(x, dtype), as_original(multiplier, dtype)))


def _magnitude(a, dtype):
    leading, lower = cast(tuple, bordered_semidefinite_parts(a))
    rows = int(lower.shape[0])
    inner = ask(restricted_logdet(leading, constraints=lower))
    return as_original(inner + ask(log_pdet(lower, rank=rows)), dtype), rows


@reduction(
    LogAbsDet,
    where=lambda a: bordered_semidefinite_parts(a) is not None,
    proof="Structax.Constrained.bordered_det",
    reference=_REFERENCE,
)
def logabsdet_bordered_semidefinite(a: Block) -> Array:
    """log |det [[A, Cᴴ], [C, 0]]| = log det(Zᴴ A Z) + log det(C Cᴴ)."""
    return _magnitude(a, logabsdet(a).output_spec(frozenset())[1])[0]


@reduction(
    SLogDet,
    where=lambda a: bordered_semidefinite_parts(a) is not None,
    proof="Structax.Constrained.bordered_det",
    reference=_REFERENCE,
)
def slogdet_bordered_semidefinite(a: Block) -> tuple[Array, Array]:
    """det [[A, Cᴴ], [C, 0]] = (−1)ʳ det(Zᴴ A Z) det(C Cᴴ) for C with r rows."""
    (_, sign), (_, log) = slogdet(a).output_spec(frozenset())
    magnitude, rows = _magnitude(a, log)
    phase = kernels.ones((), dtype=sign) * (-1 if rows % 2 else 1)
    # The sign is only known while A is positive definite on the kernel of C.
    return guard(phase, *magnitude.guards), magnitude


RULES = (
    solve_bordered_semidefinite,
    logabsdet_bordered_semidefinite,
    slogdet_bordered_semidefinite,
)
