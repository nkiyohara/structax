"""Circulant, Toeplitz and banded matrices, the transforms that diagonalize them, and
stacks of small operators.

A circulant is diagonal in the DFT basis, and a symmetric tridiagonal Toeplitz
matrix in the sine basis, so both are `eigen` forms with a unitary basis: everything
the closure rules know about such forms applies, including the separation of the axes
of a Kronecker sum. A banded matrix keeps its band through Cholesky and through LU, and
a Hermitian positive definite Toeplitz matrix is solved by the Levinson recursion
without being formed.
"""

from dataclasses import replace
from functools import reduce
from math import pi
from operator import add, matmul
from typing import Any

import numpy as np

from .. import kernels
from ..algebra import TensorNetwork
from ..backends import canonical_dtype
from ..checks import resolved, tolerance
from ..ir import ask, guard, require, verify_promise
from ..kernels import structured as structured_kernels
from ..operators import (
    Banded,
    BandedLU,
    Circulant,
    Dense,
    Diagonal,
    Identity,
    Inverse,
    MappedDirectSum,
    Operator,
    Product,
    Selection,
    Sum,
    Toeplitz,
    ToeplitzLevinson,
    dft,
    diag,
    dst,
    identity,
    inv,
    mapped_direct_sum,
    same,
)
from ..operators.capabilities import inverse_diagonal_guards, is_scalar_triangular
from ..properties import assume, hermitian, positive_definite, unitary
from ..queries import (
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
    logabsdet,
    slogdet,
)
from . import forms as factored_forms
from .closure import diagonal_block_parts
from .core import factorization, properties_of, reduction
from .factorizations import separate_with_identity
from .schur_values import magnitude_order

Array = Any


def _tridiagonal_toeplitz(a: Toeplitz) -> bool:
    """Whether the structure is a real symmetric tridiagonal Toeplitz matrix: a real
    Toeplitz with at most two stored entries and no row."""
    return a.row is None and int(a.column.shape[0]) <= 2 and a.dtype.kind != "c"


def _family(kind: type) -> Any:
    """A test that every operator of a tuple is of `kind` or a multiple of the
    identity, all of one order."""

    def test(operators: tuple[Operator, ...]) -> bool:
        return (
            len(operators) >= 2
            and all(a.shape == operators[0].shape for a in operators)
            and all(
                factored_forms.identity_weight(a) is not None
                or (isinstance(a, kind) and (kind is not Toeplitz or _tridiagonal_toeplitz(a)))
                for a in operators
            )
        )

    return test


# Diagonalizations.


@factorization(
    factored_forms.eigen,
    proof="Structax.Structured.circulant",
    reference="P. J. Davis, Circulant Matrices, 1979",
)
def diagonalize_circulant(a: Circulant) -> Operator:
    """C = Fᴴ diag(√n · F c) F, with F the unitary DFT transform."""
    return _in_basis(dft(a.shape[0]).H, _circulant_values(a))


def _circulant_values(a):
    values = a.spectrum()
    if hermitian in properties_of(a):
        column = a.column
        threshold = tolerance(a.shape[0], column.dtype) * kernels.max(kernels.abs(column))
        holds = (kernels.abs(kernels.imag(column[0])) <= threshold) & kernels.all(
            kernels.abs(column[1:] - kernels.conj(kernels.flip(column[1:]))) <= threshold
        )
        values = guard(kernels.real(values), verify_promise(hermitian, a, holds))
    return values


def _in_basis(basis, values):
    return basis @ diag(values) @ basis.H


def _family_forms(pair, basis, spectrum):
    forms = []
    for a in pair:
        weight = factored_forms.identity_weight(a)
        values = (
            spectrum(a)
            if weight is None
            else kernels.ones((a.shape[0],), dtype=a.dtype or "real") * weight
        )
        forms.append(_in_basis(basis, values))
    return tuple(forms)


@factorization(
    factored_forms.separated,
    where=_family(Circulant),
    fallback_for=separate_with_identity,
    proof="Structax.Structured.circulant_family",
)
def diagonalize_circulants(pair: tuple[Operator, ...]) -> tuple[Operator, ...]:
    """Circulants of one order, and multiples of the identity, are diagonalized by the
    same DFT transform."""
    return _family_forms(pair, dft(pair[0].shape[0]).H, _circulant_values)


@factorization(
    factored_forms.eigen,
    where=_tridiagonal_toeplitz,
    proof="Structax.Structured.sine",
    reference="G. Strang, The discrete cosine transform, SIAM Review 41 (1999)",
)
def diagonalize_tridiagonal_toeplitz(a: Toeplitz) -> Operator:
    """tridiag(b, a, b) = S diag(a + 2b cos(kπ/(n+1))) S, with S the sine transform."""
    return _in_basis(dst(a.n), _sine_values(a))


def _sine_values(a):
    k = kernels.astype(kernels.arange(n=a.n), dtype=a.dtype) + 1
    off_diagonal = a.column[1] if int(a.column.shape[0]) > 1 else 0
    return a.column[0] + 2 * off_diagonal * kernels.cos(k * (pi / (int(a.n) + 1)))


@factorization(
    factored_forms.separated,
    where=_family(Toeplitz),
    fallback_for=separate_with_identity,
    proof="Structax.Structured.sine_family",
)
def diagonalize_tridiagonal_toeplitzes(
    pair: tuple[Operator, ...],
) -> tuple[Operator, ...]:
    """Real symmetric tridiagonal Toeplitz matrices of one order, and multiples of the
    identity, are diagonalized by the same sine transform."""
    return _family_forms(pair, dst(pair[0].shape[0]), _sine_values)


# Banded matrices.


def _pack(a, lower, upper, *, transpose=False):
    n = a.shape[0]
    offsets = tuple(-offset for offset in a.offsets) if transpose else a.offsets
    by_offset = dict(zip(offsets, a.bands, strict=True))
    rows = []
    for offset in range(upper, -lower - 1, -1):
        band = by_offset.get(offset)
        row = (
            kernels.pad(band, before=max(offset, 0), after=max(-offset, 0))
            if band is not None
            else kernels.zeros((n,), dtype=a.dtype)
        )
        rows.append(row[None, :])
    return kernels.concatenate(tuple(rows))


def _one_sided(a):
    return isinstance(a, Banded) and (min(a.offsets) >= 0 or max(a.offsets) <= 0)


@factorization(
    factored_forms.sqrt_factor,
    when=(hermitian, positive_definite),
    verifies=(positive_definite,),
    proof="Structax.Structured.banded_cholesky",
    reference="Golub & Van Loan, §4.3",
)
def banded_cholesky(a: Banded) -> Operator:
    """A = L Lᴴ with L lower triangular and of the same bandwidth. A breakdown refutes
    positive definiteness, given that A is Hermitian."""
    width = max(abs(k) for k in a.offsets)
    packed = _pack(a, width, 0)
    lower = structured_kernels.banded_cholesky(packed, width=width)
    lower = guard(lower, verify_promise(positive_definite, a, kernels.all(kernels.isfinite(lower))))
    bands = tuple(lower[d, : int(a.shape[0]) - d] for d in range(width + 1))
    factor = Banded(bands, tuple(-d for d in range(width + 1)))
    return a.in_orientation(factor @ factor.H)


@factorization(
    factored_forms.solvable,
    proof="Structax.Structured.banded_lu",
    reference="Golub & Van Loan, §4.3",
)
def banded_lu(a: Banded) -> Operator:
    """A banded matrix as its pivoted LU factorization, of bandwidth lower + upper above
    the diagonal."""
    lower, upper = max(0, -min(a.offsets)), max(0, max(a.offsets))
    packed = _pack(a, lower, upper)
    factors, pivots = structured_kernels.banded_lu(packed, lower=lower, upper=upper)
    pivot = factors[lower + upper]
    valid = require(resolved(pivot, kernels.max(kernels.abs(packed))))
    return BandedLU(guard(factors, valid), pivots, lower, upper, orientation=a.orientation)


def _banded_triangle(a: Inverse) -> bool:
    """Whether the inverse is of a banded matrix whose offsets lie on one side of the
    diagonal."""
    return _one_sided(a.operand)


@reduction(
    Apply,
    batchable=True,
    where=_banded_triangle,
    reference="Golub & Van Loan, §4.3",
    proof="Structax.Closure.solve_triangular",
)
def solve_banded_triangular(a: Inverse, vector: Array) -> Array:
    """T⁻¹ x by substitution with a banded triangular matrix, in O(n w) for bandwidth w,
    in the orientation of T."""
    triangle = a.operand
    upper = min(triangle.offsets) >= 0
    width = max(abs(k) for k in triangle.offsets)
    packed = _pack(triangle, width, 0, transpose=upper)
    orientation = triangle.T.orientation if upper else triangle.orientation
    value = structured_kernels.banded_substitution(
        packed, vector, width=width, orientation=orientation
    )
    return guard(value, require(resolved(packed[0], kernels.max(kernels.abs(packed)))))


def _inverse_of_banded_lu(a: Inverse) -> bool:
    return isinstance(a.operand, BandedLU)


@reduction(
    Apply, batchable=True, where=_inverse_of_banded_lu, proof="Structax.Structured.banded_lu_solve"
)
def solve_banded_lu(a: Inverse, vector: Array) -> Array:
    """A⁻¹ x from the pivoted banded LU factorization of A, in its orientation."""
    f = a.operand
    return structured_kernels.banded_lu_solve(
        f.factors, f.pivots, vector, lower=f.lower, upper=f.upper, orientation=f.orientation
    )


@reduction(SLogDet, proof="Structax.Structured.pivoted_banded_lu_det")
def slogdet_banded_lu(a: BandedLU) -> tuple[Array, Array]:
    """det A is the product of the diagonal of U, with the sign of the row swaps."""
    diagonal = a.factors[a.lower + a.upper]
    phase, magnitude = ask(slogdet(diag(diagonal)))
    if a.orientation in ("conjugate", "adjoint"):
        phase = kernels.conj(phase)
    swaps = kernels.ne(kernels.arange(n=a.shape[0]), a.pivots)
    parity = kernels.prod(kernels.where(swaps, -1, 1))
    return phase * kernels.astype(parity, dtype=phase.dtype), magnitude


@reduction(LogAbsDet, proof="Structax.Structured.banded_lu_det")
def logabsdet_banded_lu(a: BandedLU) -> Array:
    """log |det A| is the sum of the logs of the magnitudes of the diagonal of U."""
    return ask(logabsdet(diag(a.factors[a.lower + a.upper])))


@reduction(SLogDet, where=_one_sided, proof="Structax.Structured.banded_triangular_det")
def slogdet_banded_triangular(a: Banded) -> tuple[Array, Array]:
    """The determinant of a banded triangle is the product of its diagonal."""
    return ask(slogdet(diag(ask(diagonal(a)))))


@reduction(LogAbsDet, where=_one_sided, proof="Structax.Structured.banded_triangular_det")
def logabsdet_banded_triangular(a: Banded) -> Array:
    """The log |det| of a banded triangle is the sum of the logs of the magnitudes of its
    diagonal."""
    return ask(logabsdet(diag(ask(diagonal(a)))))


def _inverse_of_banded_root(a: Product) -> bool:
    """Whether the inverse is of L Lᴴ with L a lower triangular banded matrix."""
    if len(a.factors) != 2:
        return False
    left, right = a.factors
    return (
        isinstance(left, Inverse)
        and isinstance(right, Inverse)
        and isinstance(right.operand, Banded)
        and max(right.operand.offsets) <= 0
        and right.operand.orientation in ("plain", "conjugate")
        and same(left.operand, right.operand.H)
    )


@reduction(
    Query,
    where=lambda q: (
        not q.offset and isinstance(q.operator, Product) and _inverse_of_banded_root(q.operator)
    ),
    proof="Structax.Structured.selected_inversion",
    reference="A. M. Erisman and W. F. Tinney, Communications of the ACM 18 (1975)",
)
def selected_inversion(query: DiagonalEntries) -> Array:
    """diag((L Lᴴ)⁻¹) for a banded lower triangular L, from the entries of the inverse
    within the band alone, in O(n w²)."""
    a = query.operator
    lower = a.factors[1].operand
    width = -min(lower.offsets)
    packed = _pack(lower, width, 0)
    values = structured_kernels.banded_inverse_diagonal(packed, width=width)
    valid = require(resolved(packed[0], kernels.max(kernels.abs(packed))))
    return guard(kernels.astype(values, dtype=a.dtype), valid)


@reduction(DiagonalEntries, proof="Structax.Structured.stored_diagonal")
def diagonal_structured(a: Circulant | Toeplitz | Banded, offset: int) -> Array:
    """Read the stored band or repeat the entry of a constant diagonal."""
    if offset:
        _, _, length = diagonal(a, offset).span()
        k = -offset if a.orientation in ("transpose", "adjoint") else offset
        if not int(length):
            return kernels.zeros((length,), dtype=a.dtype)
        if isinstance(a, Banded):
            if k not in a.offsets:
                return kernels.zeros((length,), dtype=a.dtype)
            values = kernels.astype(a.bands[a.offsets.index(k)], dtype=a.dtype)
        elif isinstance(a, Circulant):
            values = kernels.broadcast_to(a.column[-k % int(a.shape[0])], shape=(length,))
        else:
            source = a.column if k < 0 or a.row is None else a.row
            if abs(k) >= int(source.shape[0]):
                return kernels.zeros((length,), dtype=a.dtype)
            entry = kernels.astype(source[abs(k)], dtype=a.dtype)
            if k > 0 and a.row is None:
                entry = kernels.conj(entry)
            values = kernels.broadcast_to(entry, shape=(length,))
        return kernels.conj(values) if a.orientation in ("conjugate", "adjoint") else values
    if isinstance(a, Banded):
        values = (
            kernels.astype(a.bands[a.offsets.index(0)], dtype=a.dtype)
            if 0 in a.offsets
            else kernels.zeros((a.shape[0],), dtype=a.dtype)
        )
    else:
        values = kernels.ones((a.shape[0],), dtype=a.dtype) * a.column[0]
    return kernels.conj(values) if a.orientation in ("conjugate", "adjoint") else values


# Hermitian positive definite Toeplitz matrices.


@factorization(
    factored_forms.solvable,
    when=(hermitian, positive_definite),
    verifies=(hermitian, positive_definite),
    proof="Structax.Structured.levinson",
    reference="N. Levinson, J. Math. Phys. 25 (1946); J. Durbin, Rev. Inst. Int. Stat. 28 (1960)",
)
def levinson(a: Toeplitz) -> Operator:
    """The Levinson–Durbin recursion gives the last column of the inverse and the
    prediction error variances of a Hermitian positive definite Toeplitz matrix."""
    column = kernels.pad(a.column, after=a.n - a.column.shape[0])
    holds = kernels.eq(kernels.imag(column[0]), 0)
    if a.row is not None:
        row = kernels.pad(a.row, after=a.n - a.row.shape[0])
        holds = holds & kernels.all(kernels.eq(row[1:], kernels.conj(column[1:])))
    column = kernels.astype(column, dtype=a.dtype)
    last, variances = structured_kernels.levinson(
        guard(column, verify_promise(hermitian, a, holds))
    )
    status = verify_promise(
        positive_definite, a, kernels.all(kernels.isfinite(variances) & (variances > 0))
    )
    return ToeplitzLevinson(
        guard(last, status),
        guard(variances, status),
        orientation=a.orientation,
        properties=frozenset((hermitian, positive_definite)),
    )


@reduction(
    Apply,
    batchable=True,
    where=lambda a: isinstance(a.operand, ToeplitzLevinson),
    proof="Structax.Structured.gohberg_semencul",
    reference=(
        "N. Levinson, J. Math. Phys. 25 (1946); "
        "I. Gohberg and A. Semencul, Matematicheskie Issledovaniya 7 (1972)"
    ),
)
def solve_toeplitz(a: Inverse, vector: Array) -> Array:
    """T⁻¹ x for a Hermitian positive definite Toeplitz T, by the Gohberg–Semencul
    formula T⁻¹ = (L₁ L₁ᴴ − L₂ L₂ᴴ) / δ with triangular Toeplitz L₁ and L₂ built from the
    Levinson recursion: O(n²) once, then four convolutions per right-hand side.
    A variance that is not positive refutes positive definiteness."""
    t = a.operand
    last = kernels.conj(t.last) if t.orientation in ("transpose", "conjugate") else t.last
    first = kernels.conj(kernels.flip(last))
    shifted = kernels.pad(last[:-1], before=1)
    left = Toeplitz(first, first[:1], t.shape[0])
    right = Toeplitz(shifted, shifted[:1], t.shape[0])
    difference = left.matvec(left.H.matvec(vector)) - right.matvec(right.H.matvec(vector))
    return difference / t.variances[-1]


@reduction(
    LogDet,
    when=(hermitian, positive_definite),
    proof="Structax.Structured.toeplitz_logdet",
    reference="J. Durbin, Rev. Inst. Int. Stat. 28 (1960)",
)
def logdet_toeplitz(a: ToeplitzLevinson) -> Array:
    """log det T = Σ log σₖ², the prediction error variances of the Levinson–Durbin
    recursion. A variance that is not positive refutes positive definiteness."""
    return kernels.sum(kernels.log(a.variances))


# Stacks.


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
        middle = diag(diagonal.oriented(values))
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


# The mapped_direct_sum map reduces child statuses across RHS columns.
@reduction(Query, batchable=False, where=_block_query, proof="Structax.Structured.blockwise")
def blockwise(query: Query) -> Any:
    """A query on a direct sum of blocks is the same query on each block, combined: a
    product is a product per block, a determinant a sum of logs, a diagonal a
    concatenation. The blocks are visited by a map, once each."""
    a = query.operator
    if isinstance(query, Apply):
        return a._apply_parts(query.vector, lambda part, x: ask(apply(part, x), per_column=True))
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


def _add_columns(weighted):
    columns = tuple(weight * column for weight, column in weighted)
    length = max((column.shape[0] for column in columns), key=int)
    return reduce(
        add,
        (
            kernels.pad(v, after=length - v.shape[0]) if int(v.shape[0]) < int(length) else v
            for v in columns
        ),
    )


def _toeplitz_sides(part):
    lower = part.column[1:]
    upper = kernels.conj(lower) if part.row is None else part.row[1:]
    if part.orientation in ("transpose", "adjoint"):
        lower, upper = upper, lower
    diagonal = part.column[:1]
    if part.orientation in ("adjoint", "conjugate"):
        diagonal, lower, upper = kernels.conj(diagonal), kernels.conj(lower), kernels.conj(upper)
    return diagonal, lower, upper


def circulant_column(part: Circulant) -> Any:
    """Return the first column after applying the circulant's orientation."""
    column = part.column
    if part.orientation in ("transpose", "adjoint"):
        column = kernels.concatenate((column[:1], kernels.flip(column[1:])))
    return kernels.conj(column) if part.orientation in ("adjoint", "conjugate") else column


def _identity_as_leaf(part, first, dtype):
    if isinstance(first, Banded) and isinstance(part, Diagonal):
        return Banded(
            (part.values,), (0,), orientation=part.orientation, properties=part.properties
        )
    if not isinstance(part, Identity):
        return part
    n = part.shape[0]
    if isinstance(first, Toeplitz):
        return Toeplitz(kernels.ones((1,), dtype=dtype), None, n)
    if isinstance(first, Circulant):
        return Circulant(kernels.pad(kernels.ones((1,), dtype=dtype), after=n - 1))
    entries = kernels.ones((n,), dtype=dtype)
    if isinstance(first, Banded):
        return Banded((entries,), (0,))
    return diag(entries)


@factorization(
    factored_forms.leaf,
    where=factored_forms.homogeneous_leaf_sum,
    proof="Structax.Structured.combine_terms",
)
def combine_terms(a: Sum) -> Operator:
    """A weighted sum of Toeplitz matrices of one order is the Toeplitz matrix of the
    weighted sums of their columns and rows; the same holds for circulant, diagonal and
    banded matrices of one shape, including diagonal and scalar identity shifts. The `leaf` form is
    a choice for solves and determinants, never part of the normal form."""
    first = next((part for part in a.terms if not isinstance(part, Identity)), None)
    if first is None:
        return Diagonal(
            reduce(add, (w * ask(diagonal(p)) for w, p in zip(a.weights, a.terms, strict=True))),
            properties=properties_of(a),
        )
    first = next((part for part in a.terms if isinstance(part, Banded)), first)
    terms = tuple(_identity_as_leaf(part, first, a.dtype) for part in a.terms)
    properties = properties_of(a)
    if isinstance(first, Toeplitz):
        main_entries, lower, upper = zip(*map(_toeplitz_sides, terms), strict=True)
        main = _add_columns(zip(a.weights, main_entries, strict=True))
        below = _add_columns(zip(a.weights, lower, strict=True))
        column = kernels.concatenate((main, below))
        implicit = all(
            part.row is None
            and canonical_dtype(weight if hasattr(weight, "dtype") else type(weight)).kind != "c"
            for part, weight in zip(terms, a.weights, strict=True)
        )
        row = None
        if not implicit:
            above = _add_columns(zip(a.weights, upper, strict=True))
            row = kernels.concatenate((main, above))
        return Toeplitz(column, row, first.n, properties=properties)
    if isinstance(first, Banded):
        bands = {}
        for weight, part in zip(a.weights, terms, strict=True):
            for offset, entries in zip(part.offsets, part.bands, strict=True):
                if part.orientation in ("transpose", "adjoint"):
                    offset = -offset
                values = (
                    kernels.conj(entries)
                    if part.orientation in ("adjoint", "conjugate")
                    else entries
                )
                bands.setdefault(offset, []).append((weight, values))
        offsets = tuple(sorted(bands))
        return Banded(
            tuple(_add_columns(bands[i]) for i in offsets), offsets, properties=properties
        )
    if isinstance(first, Circulant):
        columns = map(circulant_column, terms)
        return Circulant(_add_columns(zip(a.weights, columns, strict=True)), properties=properties)
    values = (part.oriented(part.values) for part in terms)
    return Diagonal(_add_columns(zip(a.weights, values, strict=True)), properties=properties)


@factorization(
    (
        factored_forms.sqrt_factor,
        factored_forms.congruence,
        factored_forms.solvable,
        factored_forms.eigen,
    ),
    where=factored_forms.homogeneous_leaf_sum,
    forms=lambda a, *, shape: (
        factored_forms.FormRequest(factored_forms.FormRequest(a, factored_forms.leaf), shape),
    ),
    proof="Structax.Structured.through_combined_leaf",
)
def through_combined_leaf(a: Sum, forms: Any) -> Operator:
    """A sum that combines into one leaf has every form that leaf has."""
    return forms[0]


def _selection_sandwich(factors):
    left, *middle, right = factors
    return (
        isinstance(left, Selection)
        and isinstance(right, Selection)
        and left.orientation in ("adjoint", "transpose")
        and right.orientation in ("plain", "conjugate")
        and left.n == right.n
        and left.same_picks(right)
        and all(factored_forms.diagonal_expression(part) for part in middle)
    )


@factorization(
    factored_forms.diagonal,
    where=lambda a: _selection_sandwich(a.factors),
    proof="Structax.Structured.select_contraction",
    reference="M. Binois, R. B. Gramacy and M. Ludkovski, "
    "Practical heteroskedastic Gaussian process modeling for large simulation experiments, 2018",
)
def contract_selection(a: Product) -> Operator:
    """Rᴴ diag(d) R = diag(Σᵢ dᵢ e_{jᵢ}) for a selection R of indices j: entry k of the
    diagonal adds the dᵢ of every pick of k, a scatter-add, and Rᴴ R counts the picks.
    R is real, so Rᵀ gives the same, for complex d too. An index out of range makes it
    VIOLATED."""
    selection = a.factors[-1]
    indices = selection.checked_indices()
    middle = a.factors[1:-1]
    if len(middle) == 1 and isinstance(middle[0], Diagonal):
        weights = middle[0].oriented(middle[0].values)
    elif middle and not all(isinstance(part, Identity) for part in middle):
        ones = kernels.ones(
            indices.shape, dtype=diagonal(a).output_spec(frozenset())[1], like=indices
        )
        weights = ask(apply(reduce(matmul, middle), ones))
    else:
        count = indices.shape[0]
        dtype = np.int64 if int(count) > np.iinfo(np.int32).max else np.int32
        ones = kernels.ones((count,), dtype=dtype, like=indices)
        counts = kernels.scatter_add(ones, indices, n=selection.n)
        return diag(
            kernels.astype(counts, dtype=diagonal(a).output_spec(frozenset())[1]), *a.properties
        )
    return diag(kernels.scatter_add(weights, indices, n=selection.n), *a.properties)


def _contraction_ranges(a):
    for start, part in enumerate(a.factors[:-1]):
        if not isinstance(part, Selection) or part.orientation not in ("adjoint", "transpose"):
            continue
        for stop in range(start + 1, len(a.factors)):
            factors = a.factors[start : stop + 1]
            if _selection_sandwich(factors) and len(factors) < len(a.factors):
                yield start, stop + 1
            if not factored_forms.diagonal_expression(a.factors[stop]):
                break


@reduction(
    Apply,
    batchable=True,
    where=lambda a: next(_contraction_ranges(a), None) is not None,
    proof="Structax.Structured.apply_selection_contraction",
)
def apply_selection_contraction(a: Product, vector: Array) -> Array:
    """Apply the disjoint diagonal selection contractions in a product by associativity."""
    factors = a.factors
    end = len(factors)
    for start, stop in reversed(tuple(_contraction_ranges(a))):
        if stop < end:
            vector = ask(apply(reduce(matmul, factors[stop:end]), vector), per_column=True)
        contraction = reduce(matmul, factors[start:stop])
        entries = ask(diagonal(contraction))
        if contraction.dtype is None:
            entries = kernels.astype(entries, dtype=vector.dtype)
        vector = diag(entries).matvec(vector)
        end = start
    return ask(apply(reduce(matmul, factors[:end]), vector), per_column=True) if end else vector


@reduction(
    Query,
    where=lambda q: (
        isinstance(q.operator, Inverse)
        and not q.offset
        and is_scalar_triangular(q.operator.operand)
    ),
    proof="Structax.Closure.diagonal_inverse_triangular",
)
def diagonal_inverse_triangular(query: DiagonalEntries) -> Array:
    """The inverse triangle has reciprocal pivots, with the solve's pivot checks."""
    from .closure import _checked_reciprocal

    a = query.operator.operand
    values = ask(diagonal(a))
    result = _checked_reciprocal(a, values)
    for valid in inverse_diagonal_guards(a, values, rtol=tolerance(1, values.dtype)):
        result = guard(result, require(valid))
    return result


@reduction(
    Query,
    where=lambda q: (
        isinstance(q.operator, Inverse)
        and not q.offset
        and isinstance(q.operator.operand, Circulant)
    ),
    proof="Structax.Structured.diagonal_inv_circulant",
)
def diagonal_inv_circulant(query: DiagonalEntries) -> Array:
    """Every inverse circulant diagonal entry is the mean reciprocal spectrum."""
    from .closure import _checked_reciprocal, as_original

    a = query.operator.operand
    spectrum = _circulant_values(a)
    values = _checked_reciprocal(a, spectrum)
    value = kernels.sum(values) / int(a.shape[0])
    return as_original(
        kernels.broadcast_to(value, shape=(a.shape[0],)), query.output_spec(frozenset())[1]
    )


def _banded_expression(a):
    if isinstance(a, (Banded, Diagonal, Identity)):
        return True
    if isinstance(a, Product):
        return all(_banded_expression(p) for p in a.factors)
    if isinstance(a, Sum):
        return all(_banded_expression(p) for p in a.terms)
    return False


def _bands(a):
    if isinstance(a, Banded):
        return {
            (-k if a.orientation in ("transpose", "adjoint") else k): kernels.conj(b)
            if a.orientation in ("adjoint", "conjugate")
            else b
            for k, b in zip(a.offsets, a.bands, strict=True)
        }
    return {0: ask(diagonal(a))}


@factorization(
    factored_forms.leaf,
    where=_banded_expression,
    forms=lambda a: tuple(factored_forms.FormRequest(p, factored_forms.leaf) for p in a.factors),
    proof="Structax.Structured.multiply_banded",
)
def multiply_banded(a: Product, forms: Any) -> Operator:
    """Convolve the stored diagonals, clipping intermediate coordinates at boundaries."""
    n = int(a.shape[0])
    bands = _bands(forms[0])
    for part in forms[1:]:
        result = {}
        for i, x in bands.items():
            for j, y in _bands(part).items():
                k = i + j
                start, stop = max(0, -i, -k), min(n, n - i, n - k)
                if start >= stop:
                    continue
                values = (
                    x[start - max(0, -i) : stop - max(0, -i)]
                    * y[start + i - max(0, -j) : stop + i - max(0, -j)]
                )
                values = kernels.pad(values, before=start - max(0, -k), after=min(n, n - k) - stop)
                result[k] = result[k] + values if k in result else values
        bands = result
    if not bands:
        return Diagonal(kernels.zeros((a.shape[0],), dtype=a.dtype), properties=properties_of(a))
    offsets = tuple(sorted(bands))
    return Banded(tuple(bands[k] for k in offsets), offsets, properties=properties_of(a))


@factorization(
    factored_forms.leaf,
    where=lambda a: _banded_expression(a) and not factored_forms.homogeneous_leaf_sum(a),
    forms=lambda a: tuple(factored_forms.FormRequest(p, factored_forms.leaf) for p in a.terms),
    proof="Structax.Structured.combine_terms",
)
def combine_banded_expressions(a: Sum, forms: Any) -> Operator:
    """Combine banded products and shifts after their costed leaf forms are chosen."""
    return combine_terms.body(Sum(a.weights, tuple(forms), properties=a.properties))


@factorization(
    (factored_forms.solvable, factored_forms.congruence, factored_forms.sqrt_factor),
    where=_banded_expression,
    forms=lambda a, *, shape: (
        factored_forms.FormRequest(factored_forms.FormRequest(a, factored_forms.leaf), shape),
    ),
    proof="Structax.Structured.through_combined_leaf",
)
def through_banded_expression(a: Product | Sum, forms: Any) -> Operator:
    """Use a combined band only when its requested factorization is cheaper."""
    return forms[0]


@reduction(
    Apply,
    batchable=True,
    where=lambda a: (
        bool(a._entrywise_operands)
        and (
            _stored_lowrank(a._entrywise_operands[0]) and _stored_lowrank(a._entrywise_operands[1])
        )
    ),
    proof="Structax.Closure.hadamard_lowrank",
)
def hadamard_lowrank(a: TensorNetwork, vector: Array) -> Array:
    """Row-wise tensor products of the two bases give rank r times s generators."""

    def factors(part):
        left, right = part.factors
        return left.oriented(left.matrix), right.T.oriented(right.matrix)

    u, v = factors(a._entrywise_operands[0])
    p, q = factors(a._entrywise_operands[1])
    left = kernels.reshape(
        u[:, :, None] * p[:, None, :], shape=(a.shape[0], u.shape[1] * p.shape[1])
    )
    right = kernels.reshape(
        v[:, :, None] * q[:, None, :], shape=(a.shape[1], v.shape[1] * q.shape[1])
    )
    return ask(apply(Dense(left) @ Dense(right).T, vector), per_column=True)


def _stored_lowrank(a):
    return (
        isinstance(a, Product)
        and len(a.factors) == 2
        and all(isinstance(p, Dense) for p in a.factors)
        and int(a.factors[0].shape[1]) < min(map(int, a.shape))
    )


rules = (
    hadamard_lowrank,
    diagonal_inverse_triangular,
    diagonal_inv_circulant,
    multiply_banded,
    combine_banded_expressions,
    through_banded_expression,
    diagonalize_circulant,
    diagonalize_circulants,
    diagonalize_tridiagonal_toeplitz,
    diagonalize_tridiagonal_toeplitzes,
    banded_cholesky,
    banded_lu,
    solve_banded_triangular,
    solve_banded_lu,
    slogdet_banded_lu,
    logabsdet_banded_lu,
    slogdet_banded_triangular,
    logabsdet_banded_triangular,
    selected_inversion,
    diagonal_structured,
    diagonal_mapped_direct_sum,
    levinson,
    solve_toeplitz,
    logdet_toeplitz,
    mapped_direct_sum_form,
    blockwise,
    combine_terms,
    through_combined_leaf,
    contract_selection,
    apply_selection_contraction,
)
pending = ()
