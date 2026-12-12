"""Layout witnesses for diagonal block queries."""

from .. import kernels
from ..ir import ask
from ..queries import diagonal
from ..rules.forwarding import as_original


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
