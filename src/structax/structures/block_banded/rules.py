"""Planning rules for block-banded operators and exact block closures."""

from functools import reduce
from typing import Any

from ... import kernels as k
from ...errors import Unsupported
from ...fields import array_leaves
from ...ir import ask, check, guard
from ...operators import (
    Array,
    Banded,
    BlockDiagonal,
    Diagonal,
    Identity,
    Inverse,
    Operator,
    Product,
    Stack,
    Sum,
    diag,
    identity,
    inv,
)
from ...properties import assume, positive_definite
from ...queries import (
    Apply,
    Diag,
    LeastSquares,
    LogDet,
    Query,
    SLogDet,
    Trace,
    apply,
    diagonal,
    logdet,
    slogdet,
    solve,
    trace,
    working_precision,
)
from ...rules import shapes
from ...rules.closure_parts import determinant_of_part
from ...rules.core import factorization, properties_of, reduction, rewrite
from ...rules.forwarding import as_original, forward_query
from ...rules.structured import banded_lu
from . import algorithms
from .algorithms import (
    _aligned_product,
    _aligned_sum,
    _bidiagonal_pivots,
    _block_diagonal,
    _combine_direct_sum,
    _dplr_parts,
    _is_tridiagonal,
    _pack_expression,
    _packed_layout,
    _selected_diagonal,
)
from .operators import BandedQ, BlockBanded, BlockBidiagonal, CyclicReduction, _cast

_BANDED = "Golub & Van Loan, Matrix Computations, 4th ed., §4.3"
_CYCLIC = "B. L. Buzbee, G. H. Golub and C. W. Nielson, SIAM J. Numer. Anal. 7 (1970)"
_SELECTED = "A. M. Erisman and W. F. Tinney, Commun. ACM 18 (1975)"


@reduction(
    Apply,
    batchable=True,
    where=lambda a: a.structured,
    proof="Structax.BlockBanded.bidiagonal_apply",
)
def apply_structured_block_bidiagonal(a: BlockBidiagonal, vector: Array) -> Array:
    """Apply each diagonal and adjacent block through its own planned action."""
    return a.apply_parts(vector, lambda part, value: ask(apply(part, value), columns=True))


@rewrite(
    where=lambda a: a.shape == (0, 0),
    proof="Structax.Semiseparable.empty_eq_identity",
)
def empty_block_banded(a: BlockBanded | BlockBidiagonal):
    """The empty square map is the identity."""
    yield identity(0, a.dtype)


@factorization(
    (shapes.root, shapes.solvable),
    when=positive_definite,
    where=_is_tridiagonal,
    verifies=(positive_definite,),
    proof="Structax.BlockBanded.cholesky",
    reference=_BANDED,
)
def block_tridiagonal_cholesky(a: BlockBanded) -> Operator:
    """Eliminate one block at a time to factor A = L Lᴴ, with bidiagonal L."""
    return algorithms.block_tridiagonal_cholesky(a)


def _needs_lu(a):
    return _is_tridiagonal(a) and positive_definite not in properties_of(a)


@factorization(
    shapes.solvable,
    where=_needs_lu,
    proof="Structax.BlockBanded.lu",
    reference=_BANDED,
)
def block_tridiagonal_lu(a: BlockBanded) -> Operator:
    """Eliminate block rows with partial pivoting inside each diagonal block."""
    return algorithms.block_tridiagonal_lu(a)


@reduction(
    Apply,
    batchable=True,
    where=lambda a: isinstance(a.operand, BlockBidiagonal) and not a.operand.structured,
    proof="Structax.BlockBanded.bidiagonal_solve",
    reference=_BANDED,
)
def solve_block_bidiagonal(a: Inverse, vector: Array) -> Array:
    """Solve a block bidiagonal system by forward or backward substitution."""
    return algorithms.solve_block_bidiagonal(a, vector)


def _dplr_bidiagonal(a):
    if (
        not isinstance(a.operand, BlockBidiagonal)
        or not a.operand.structured
        or not array_leaves(a.operand)
    ):
        return False
    diagonal, off = (
        (band.block(),) if isinstance(band, Stack) else band
        for band in (a.operand.diagonal, a.operand.off_diagonal)
    )
    return all(
        isinstance(part, (Identity, Diagonal)) and not part.properties for part in diagonal
    ) and all(_dplr_parts(part) is not None for part in off)


@reduction(
    Apply,
    batchable=True,
    where=_dplr_bidiagonal,
    proof="Structax.BlockBanded.structured_cyclic_reduction",
    reference=_CYCLIC,
)
def solve_dplr_block_bidiagonal(a: Inverse, vector: Array) -> Array:
    """Solve diagonal pivots with diagonal plus low-rank off-diagonal blocks."""
    return algorithms.solve_dplr_block_bidiagonal(a, vector)


# The algorithm delegates RHS solves without column-aligned status.
@reduction(
    Apply,
    batchable=False,
    where=lambda a: (
        isinstance(a.operand, BlockBidiagonal) and a.operand.structured and not _dplr_bidiagonal(a)
    ),
    proof="Structax.BlockBanded.bidiagonal_solve",
    reference=_BANDED,
)
def solve_structured_block_bidiagonal(a: Inverse, vector: Array) -> Array:
    """Substitute using each block's own solve and action."""
    return algorithms.solve_structured_block_bidiagonal(a, vector)


@reduction(
    SLogDet,
    where=lambda a: a.structured,
    proof="Structax.BlockBanded.structured_bidiagonal_det",
)
def slogdet_structured_block_bidiagonal(a: BlockBidiagonal) -> tuple[Array, Array]:
    """The determinant is the product of the diagonal-block determinants."""
    diagonal, _, _ = a._operators()
    values = [determinant_of_part(part, a) for part in diagonal]
    return reduce(lambda x, y: x * y, (p for p, _ in values)), sum(v for _, v in values)


@reduction(
    LogDet,
    when=positive_definite,
    where=lambda a: a.structured,
    proof="Structax.BlockBanded.structured_bidiagonal_det",
)
def logdet_structured_block_bidiagonal(a: BlockBidiagonal) -> Array:
    """Positive definite block triangles have positive definite diagonal blocks."""
    diagonal, _, _ = a._operators()
    dtype = logdet(a).result(properties_of(a))[1]
    return sum(
        as_original(ask(logdet(assume(part, positive_definite))), dtype) for part in diagonal
    )


@reduction(SLogDet, where=lambda a: not a.structured, proof="Structax.BlockBanded.bidiagonal_det")
def slogdet_block_bidiagonal(a: BlockBidiagonal) -> tuple[Array, Array]:
    """The determinant is the product of the scalar triangular pivots."""
    values = _block_diagonal(a._entries()[0])
    return ask(slogdet(diag(k.reshape(values, shape=(a.shape[0],)))))


def _matching_bidiagonal_triangles(a):
    if len(a.factors) != 2 or not isinstance(a.factors[0], Inverse):
        return False
    left, right = a.factors[0].operand, a.factors[1]
    return (
        isinstance(left, BlockBidiagonal)
        and isinstance(right, BlockBidiagonal)
        and left.structured
        and right.structured
        and left._grid() == right._grid()
        and (left.lower != (left.orientation in ("transpose", "adjoint")))
        == (right.lower != (right.orientation in ("transpose", "adjoint")))
    )


@reduction(
    Trace,
    where=_matching_bidiagonal_triangles,
    proof="Structax.BlockBanded.triangular_inverse_trace",
)
def trace_bidiagonal_inverse_product(a: Product) -> Array:
    """The trace of A⁻¹ B uses only their matching triangular diagonal blocks."""
    left = a.factors[0].operand._operators()[0]
    right = a.factors[1]._operators()[0]
    return sum(ask(trace(inv(x) @ y)) for x, y in zip(left, right, strict=True))


def _is_block_tridiagonal_inverse(a):
    return (
        isinstance(a, Inverse) and isinstance(a.operand, BlockBanded) and _is_tridiagonal(a.operand)
    )


def _inverse_factor_request(a):
    return (shapes.Request(a.operand, shapes.solvable),)


@reduction(
    Diag,
    where=lambda a: _is_block_tridiagonal_inverse(a),
    forms=_inverse_factor_request,
    proof="Structax.BlockBanded.selected_inverse",
    reference=_SELECTED,
)
def diagonal_inv_block_tridiagonal(a: Inverse, forms: Any, offset: int) -> Array:
    """Recover the main inverse diagonal from successive trailing inverse blocks."""
    if offset:
        raise Unsupported("the block selected inverse gives only the main diagonal")
    form = forms[0]
    if not isinstance(form, Product) or not all(
        isinstance(part, BlockBidiagonal) for part in form.factors[-2:]
    ):
        raise Unsupported("the block selected inverse needs block bidiagonal factors")
    return as_original(_selected_diagonal(form), Diag(operator=a).result(properties_of(a))[1])


@reduction(
    Apply,
    batchable=True,
    where=_is_block_tridiagonal_inverse,
    method=CyclicReduction,
    proof="Structax.BlockBanded.cyclic_reduction",
    reference=_CYCLIC,
)
def solve_cyclic_reduction(
    a: Inverse, vector: Array, method: CyclicReduction, key: Array | None
) -> Array:
    """Eliminate all odd block rows together and recover them after solving the even rows."""
    return algorithms.solve_cyclic_reduction(a, vector, method, key)


_QR = "S. Olver and A. Townsend, A Fast and Well-Conditioned Spectral Method, SIAM Rev. 55 (2013)"


def _qr_parts(form):
    if isinstance(form, Product) and len(form.factors) == 2:
        left, right = form.factors
        if isinstance(left, BandedQ) and isinstance(right, Banded):
            return left, right
        if isinstance(left, Banded) and isinstance(right, BandedQ):
            return left, right
    return None


_banded_qr = shapes.Shape("banded QR", _qr_parts, part_names=("left factor", "right factor"))


def _can_qr(a):
    return min(a.shape) > 0 and (
        isinstance(a, Banded) or a.bands[0].shape[1] == a.bands[0].shape[2]
    )


@factorization(
    _banded_qr,
    where=_can_qr,
    proof="Structax.BlockBanded.banded_qr",
    reference=_QR,
)
def banded_qr(a: Banded | BlockBanded) -> Operator:
    """Eliminate subdiagonals with local rotations, keeping upper-band fill only."""
    return algorithms.banded_qr(a)


@reduction(
    LeastSquares,
    batchable=True,
    forms=lambda a: (shapes.Request(a, _banded_qr),),
    proof="Structax.BlockBanded.banded_lstsq",
    reference=_QR,
)
def least_squares_banded(
    a: Banded | BlockBanded,
    forms: Any,
    vector: Array,
    rtol: float | None,
    rank: int | None,
) -> Array:
    """Use thin QR for a full-column-rank fit, or thin LQ for a full-row-rank fit."""
    if rtol is not None or rank is not None:
        raise Unsupported("banded QR least squares requires the default rank and tolerance")
    left, right = _banded_qr.parts(forms[0])
    if isinstance(left, BandedQ):
        coordinates = ask(apply(left.H, vector), columns=True)
        return ask(solve(right, coordinates), columns=True)
    coordinates = ask(solve(left, vector), columns=True)
    return ask(apply(right.H, coordinates), columns=True)


@factorization(
    shapes.solvable,
    where=lambda a: (
        a.shape[0] == a.shape[1]
        and (
            positive_definite not in properties_of(a)
            if isinstance(a, Banded)
            else not _is_tridiagonal(a)
        )
    ),
    forms=lambda a: (shapes.Request(a, _banded_qr),),
    fallback_for=banded_lu,
    proof="Structax.BlockBanded.banded_qr",
    reference=_QR,
)
def solvable_banded_qr(a: Banded | BlockBanded, forms: Any) -> Operator:
    """Use square banded QR as a product of an orthogonal and a triangular factor."""
    return forms[0]


@reduction(
    SLogDet,
    where=lambda a: a.shape[0] == a.shape[1],
    proof="Structax.BlockBanded.rotation_det",
)
def slogdet_banded_q(a: BandedQ) -> tuple[Array, Array]:
    """Each plane rotation has determinant one."""
    (_, phase), (_, magnitude) = slogdet(a).result(frozenset())
    valid = check(k.all(k.isfinite(a.rotations)))
    return (
        guard(k.ones((), dtype=phase, like=a.rotations), valid),
        guard(k.zeros((), dtype=magnitude, like=a.rotations), valid),
    )


def _small_projected_inverse(a):
    """A narrow interface containing a projection of a larger block-banded inverse."""
    rows, columns = a.shape
    return rows == columns and any(
        isinstance(term, Product)
        and any(
            isinstance(part, Inverse)
            and isinstance(part.operand, BlockBanded)
            and rows < part.shape[0]
            for part in term.factors[1:-1]
        )
        for term in a.terms
    )


@factorization(
    shapes.solvable,
    where=_small_projected_inverse,
    proof="Structax.BlockBanded.projected_qr",
    reference=_QR,
)
def projected_inverse_qr(a: Sum) -> Operator:
    """Factor a narrow projected inverse update by applying it one column at a time."""
    return algorithms.projected_inverse_qr(a)


@reduction(Diag, proof="Structax.BlockBanded.bidiagonal_diagonal")
def diagonal_block_bidiagonal(a: BlockBidiagonal, offset: int) -> Array:
    """The main diagonal of a block triangle concatenates its block diagonals."""
    if offset:
        raise Unsupported("block bidiagonal diagonal requires offset zero")
    if a.structured:
        return _cast(
            k.concatenate(tuple(ask(diagonal(part)) for part in a._operators()[0])), a.dtype
        )
    return k.reshape(_bidiagonal_pivots(a, a.dtype), shape=(a.shape[0],))


@reduction(Trace, proof="Structax.BlockBanded.bidiagonal_trace")
def trace_block_bidiagonal(a: BlockBidiagonal) -> Array:
    """The trace of a block triangle sums the traces of its diagonal blocks."""
    if a.structured:
        return _cast(sum(ask(trace(part)) for part in a._operators()[0]), a.dtype)
    return k.sum(_bidiagonal_pivots(a, a.dtype))


@reduction(
    Diag,
    where=lambda a: isinstance(a.operand, BlockBidiagonal),
    proof="Structax.BlockBanded.bidiagonal_inverse_diagonal",
)
def diagonal_inv_block_bidiagonal(a: Inverse, offset: int) -> Array:
    """The diagonal blocks of an inverse block triangle are the inverse diagonal blocks."""
    if offset:
        raise Unsupported("inverse block bidiagonal diagonal requires offset zero")
    base = a.operand
    if base.structured:
        return _cast(
            k.concatenate(tuple(ask(diagonal(inv(part))) for part in base._operators()[0])),
            working_precision(a),
        )
    # Array-backed diagonal blocks are themselves triangular, so only their pivots matter.
    pivots = _bidiagonal_pivots(base, working_precision(a))
    valid = check(k.all(k.isfinite(pivots) & (k.abs(pivots) > 0)))
    return guard(k.reshape(1 / pivots, shape=(base.shape[0],)), valid)


@factorization(
    shapes.leaf,
    where=lambda a: _packed_layout(a) is not None,
    proof="Structax.BlockBanded.combine_bands",
)
def combine_block_banded_terms(a: Sum) -> Operator:
    """Add compatible block bands and diagonal shifts on their union of offsets."""
    return _pack_expression(a)


@factorization(
    shapes.leaf,
    where=lambda a: _packed_layout(a) is not None,
    proof="Structax.BlockBanded.multiply_bands",
)
def multiply_block_banded(a: Product) -> Operator:
    """Multiply packed block bands by convolving offsets over valid inner block indices."""
    return _pack_expression(a)


_block_combination = shapes.Shape(
    "block_combination", lambda a: (a,) if isinstance(a, (BlockDiagonal, Stack)) else None
)


@factorization(
    _block_combination,
    where=lambda a: _aligned_sum(a, BlockDiagonal),
    proof="Structax.Sparse.assemble_sum",
)
def combine_block_diagonal_terms(a: Sum) -> Operator:
    """An aligned sum of direct sums adds its blocks independently."""
    return _combine_direct_sum(a, BlockDiagonal)


@factorization(
    _block_combination,
    where=lambda a: _aligned_sum(a, Stack),
    proof="Structax.BlockBanded.combine_direct_sum",
)
def combine_stack_diagonal(a: Sum) -> Operator:
    """A scalar diagonal shift splits over the blocks of a stack."""
    return _combine_direct_sum(a, Stack)


@factorization(
    _block_combination, where=_aligned_product, proof="Structax.BlockBanded.multiply_direct_sum"
)
def multiply_aligned_block_diagonal(a: Product) -> Operator:
    """Products of aligned direct sums multiply their corresponding blocks."""
    from operator import matmul

    return BlockDiagonal(
        tuple(reduce(matmul, parts) for parts in zip(*(t.blocks for t in a.factors), strict=True)),
        properties=properties_of(a),
    )


def _block_closure_requests(a):
    subject = a.operand if isinstance(a, Inverse) else a
    options = []
    if isinstance(subject, (Sum, Product)) and _packed_layout(subject) is not None:
        options.append((shapes.Request(subject, shapes.leaf),))
    if (
        isinstance(subject, Sum)
        and (_aligned_sum(subject, BlockDiagonal) or _aligned_sum(subject, Stack))
    ) or (isinstance(subject, Product) and _aligned_product(subject)):
        options.append((shapes.Request(subject, _block_combination),))
    return tuple(options)


@reduction(
    Query,
    batchable=True,
    forms=_block_closure_requests,
    where=lambda q: bool(_block_closure_requests(q.operator)),
    proof="Structax.Closure.through_a_form",
)
def through_block_closure(query: Query, forms: Any) -> Any:
    """Evaluate a query on an equal packed band or aligned direct sum."""
    form = inv(forms[0]) if isinstance(query.operator, Inverse) else forms[0]
    return forward_query(query, form)


@factorization(
    (shapes.solvable, shapes.root, shapes.congruence),
    where=lambda a: bool(_block_closure_requests(a)),
    forms=lambda a, *, shape: tuple(
        (shapes.Request(option[0], shape),) for option in _block_closure_requests(a)
    ),
    proof="Structax.Structured.through_combined_leaf",
)
def block_closure_form(a: Sum | Product, forms: Any) -> Operator:
    """An exact block closure inherits every factorization of the resulting operator."""
    return forms[0]


rules = (
    diagonal_block_bidiagonal,
    trace_block_bidiagonal,
    diagonal_inv_block_bidiagonal,
    combine_block_banded_terms,
    multiply_block_banded,
    combine_block_diagonal_terms,
    combine_stack_diagonal,
    multiply_aligned_block_diagonal,
    through_block_closure,
    block_closure_form,
    apply_structured_block_bidiagonal,
    empty_block_banded,
    block_tridiagonal_cholesky,
    block_tridiagonal_lu,
    solve_block_bidiagonal,
    solve_structured_block_bidiagonal,
    solve_dplr_block_bidiagonal,
    slogdet_structured_block_bidiagonal,
    logdet_structured_block_bidiagonal,
    trace_bidiagonal_inverse_product,
    slogdet_block_bidiagonal,
    diagonal_inv_block_tridiagonal,
    solve_cyclic_reduction,
    banded_qr,
    least_squares_banded,
    solvable_banded_qr,
    slogdet_banded_q,
    projected_inverse_qr,
)
