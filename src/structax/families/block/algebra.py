"""Block identities and query reductions."""

from dataclasses import replace
from typing import Any

from ... import kernels
from ...calculus.blocks import diagonal_block_parts
from ...calculus.schur_values import magnitude_order
from ...ir import ask
from ...operators import (
    Identity,
    MappedDirectSum,
    Operator,
    diag,
    identity,
    inv,
    mapped_direct_sum,
)
from ...properties import assume, hermitian, unitary
from ...queries import (
    Apply,
    DiagonalEntries,
    Eigenvalues,
    LogAbsDet,
    LogDet,
    QuadraticForm,
    Query,
    SLogDet,
    Trace,
    apply,
    diagonal,
)
from ...rules import forms as factored_forms
from ...rules.core import factorization, properties_of, reduction

Array = Any


def _stack_part(blocks, shape, position):
    part = shape.parts(blocks.bind_block())[position]
    if isinstance(part, Identity):
        return identity(blocks.num_blocks * part.n, dtype=part.dtype)
    arrays = blocks.arrays()
    if not arrays:
        return MappedDirectSum(part, blocks.num_blocks)
    return mapped_direct_sum(
        lambda *slices: shape.parts(blocks.bind_block(slices))[position], *arrays
    )


@factorization(
    (
        factored_forms.sqrt_factor,
        factored_forms.congruence,
        factored_forms.solvable,
        factored_forms.eigen,
    ),
    forms=lambda a, *, shape: (factored_forms.FormRequest(a, factored_forms.each(shape)),),
    proof="Structax.Structured.stack_form",
)
def mapped_direct_sum_form(a: MappedDirectSum, forms: Any, *, requests: Any) -> Operator:
    """A direct sum of blocks in the same root, congruence, solvable or eigen form has
    that form: the block bases and factors are taken in direct sum, and diagonal entries
    are concatenated."""
    (blocks,) = forms
    shape = requests[0].shape.element
    if shape == factored_forms.solvable:
        return blocks
    basis = _stack_part(blocks, shape, 0)
    if shape == factored_forms.sqrt_factor:
        return basis @ basis.H
    middle = _stack_part(blocks, shape, 1)
    if isinstance(middle, MappedDirectSum):
        diagonal = middle.block
        values = kernels.reshape(diagonal.values, shape=(middle.shape[0],))
        middle = diag(diagonal.in_orientation(values))
    if shape == factored_forms.congruence:
        return basis @ middle @ basis.H
    if isinstance(basis, MappedDirectSum) and unitary in properties_of(basis):
        basis = assume(basis, unitary)
    return basis @ middle @ inv(basis)


def _block_query(query):
    if not isinstance(query.operator, MappedDirectSum):
        return False
    if isinstance(query, Apply):
        return True
    if isinstance(query, Eigenvalues) and query.k is not None:
        return False
    if isinstance(query, DiagonalEntries) and query.offset:
        return False
    block = query.operator.bind_block()
    return block.shape[0] == block.shape[1] and isinstance(
        query, (DiagonalEntries, Trace, QuadraticForm, LogDet, LogAbsDet, SLogDet, Eigenvalues)
    )


@reduction(Query, batchable=False, where=_block_query, proof="Structax.Structured.blockwise")
def blockwise(query: Query) -> Any:
    """A query on a direct sum of blocks is the same query on each block, combined: a
    product is a product per block, a determinant a sum of logs, a diagonal a
    concatenation. The blocks are visited by a map, once each."""
    a = query.operator
    if isinstance(query, Apply):
        return a.action(query.vector, lambda part, x: ask(apply(part, x), per_column=True))
    arrays = a.arrays()
    if isinstance(query, QuadraticForm):
        rhs = kernels.reshape(
            query.vector, shape=(a.num_blocks, a.bind_block().shape[1], *query.vector.shape[1:])
        )

        def evaluate(*parts):
            return ask(
                replace(query, operator=a.bind_block(parts[:-1]), vector=parts[-1]), per_column=True
            )

        values = kernels.map(evaluate, (*arrays, rhs), count=a.num_blocks)
    else:

        def evaluate(*parts):
            return ask(replace(query, operator=a.bind_block(parts if arrays else ())))

        values = kernels.map(
            evaluate, arrays or (kernels.arange(n=a.num_blocks),), count=a.num_blocks
        )
    if isinstance(query, SLogDet):
        phases, magnitudes = values
        return kernels.prod(phases), kernels.sum(magnitudes)
    if isinstance(query, (DiagonalEntries, Eigenvalues)):
        flat = kernels.reshape(values, shape=(a.shape[0],))
        if isinstance(query, Eigenvalues) and hermitian in properties_of(a):
            return kernels.sort(kernels.real(flat))
        if isinstance(query, Eigenvalues):
            return kernels.gather(flat, magnitude_order(flat, "largest"))
        return flat
    return kernels.sum(values, axis=0)


@reduction(
    Query,
    where=lambda q: (
        isinstance(q.operator, MappedDirectSum)
        and (q.offset or q.operator.bind_block().shape[0] != q.operator.bind_block().shape[1])
    ),
    proof="Matrix.blockDiagonal_apply",
)
def diagonal_mapped_direct_sum(query: DiagonalEntries) -> Array:
    """Read diagonals inside the stacked blocks, with zeros between them."""
    a = query.operator
    (length,), dtype = query.output_spec(frozenset())
    if not int(length):
        return kernels.zeros((length,), dtype=dtype)
    m, n = a.bind_block().shape
    arrays = a.arrays()
    offset = query.offset
    if m == n:
        gap = abs(offset)
        if gap >= m:
            return kernels.zeros((length,), dtype=dtype)

        def evaluate(*parts):
            values = ask(diagonal(a.bind_block(parts if arrays else ()), offset))
            return kernels.pad(values, after=gap)

        values = kernels.map(evaluate, arrays or kernels.arange(n=a.num_blocks), count=a.num_blocks)
        return kernels.reshape(values, shape=(a.shape[0],))[:length]

    # Block i can contribute only when its local offset, k + i(m − n), fits.
    rows, cols, k = (int(m), int(n), offset) if m > n else (int(n), int(m), -offset)
    step = rows - cols
    first = max(0, -((rows - 1 + k) // step))
    last = min(int(a.num_blocks) - 1, (cols - 1 - k) // step)
    blocks = (
        (i * m, i * n, a.bind_block(tuple(array[i] for array in arrays)))
        for i in range(first, last + 1)
    )
    return diagonal_block_parts(query, blocks)


RULES = (
    mapped_direct_sum_form,
    blockwise,
    diagonal_mapped_direct_sum,
)
