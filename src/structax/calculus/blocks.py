"""Layout witnesses for block queries."""

from .. import kernels
from ..ir import ask
from ..operators import Block, Operator, Zero
from ..properties import invertible, positive_definite, positive_semidefinite
from ..queries import diagonal
from ..rules.core import properties_of
from ..rules.forms import adjoint_pair
from ..rules.forwarding import as_original


def _semidefinite_grid(a: Operator) -> tuple[Operator, Operator, Operator, Operator] | None:
    """A, B, C and D of [[A, B], [C, D]] with a positive semidefinite A and a wide C."""
    if not isinstance(a, Block) or len(a.rows) != 2 or len(a.rows[0]) != 2:
        return None
    (leading, upper), (lower, last) = a.rows
    if leading is None or upper is None or lower is None or last is None:
        return None
    if isinstance(upper, Zero) or isinstance(lower, Zero):
        return None
    if int(leading.shape[0]) != int(leading.shape[1]) or int(last.shape[0]) != int(last.shape[1]):
        return None
    if int(lower.shape[0]) >= int(lower.shape[1]):
        return None
    if positive_semidefinite not in properties_of(leading):
        return None
    return leading, upper, lower, last


def bordered_semidefinite_parts(a: Operator) -> tuple[Operator, Operator] | None:
    """A and C of [[A, Cᴴ], [C, 0]] with a positive semidefinite A and a wide C.

    The promise on A makes the matrix invertible exactly when C has full row rank and A
    is positive definite on ker C. A itself may be singular."""
    parts = _semidefinite_grid(a)
    if parts is None or not isinstance(parts[3], Zero) or not adjoint_pair(parts[1], parts[2]):
        return None
    return parts[0], parts[2]


def bordered_update_parts(a: Operator) -> tuple[Operator, Operator, Operator, Operator] | None:
    """The blocks of [[A, B], [C, D]] when A is only promised positive semidefinite.

    Such a matrix can be invertible while A is not, and a stored D may be zero, so
    neither one is a pivot that can be tried and checked."""
    parts = _semidefinite_grid(a)
    if parts is None or positive_definite in properties_of(a):
        return None
    return None if invertible in properties_of(parts[0]) else parts


def diagonal_block_parts(query, blocks):
    """Read each intersected block at its local offset and fill gaps with zeros."""
    row, col, count = query.span()
    _, dtype = query.output_spec(frozenset())
    if not int(count):
        return kernels.zeros((count,), dtype=dtype)
    pieces = []
    end = 0
    for block_row, block_col, block in blocks:
        start = max(block_row - row, block_col - col, key=int)
        stop = min(block_row + block.shape[0] - row, block_col + block.shape[1] - col, key=int)
        if start >= stop:
            continue
        if start > end:
            pieces.append(kernels.zeros((start - end,), dtype=dtype))
        local = query.offset + int(block_row) - int(block_col)
        pieces.append(as_original(ask(diagonal(block, local)), dtype))
        end = stop
    if end < count or not pieces:
        pieces.append(kernels.zeros((count - end,), dtype=dtype))
    return pieces[0] if len(pieces) == 1 else kernels.concatenate(pieces)
