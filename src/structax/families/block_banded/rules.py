"""Planning rules for block-banded operators and exact block closures."""

from functools import reduce
from typing import Any

from ... import kernels as k
from ...calculus.closure_parts import determinant_of_part
from ...calculus.derivatives import logabsdet_pullback, logdet_pullback, slogdet_pullback
from ...calculus.tangents import logabsdet_tangent, logdet_tangent, slogdet_tangent
from ...errors import Unsupported
from ...families.banded.direct import banded_lu
from ...fields import array_leaves
from ...ir import ask, guard, require
from ...kernels.scans import semiseparable_scan
from ...methods import CyclicReduction
from ...operators import (
    Array,
    Banded,
    BlockDiagonal,
    Diagonal,
    Identity,
    Inverse,
    MappedDirectSum,
    Operator,
    Product,
    Selection,
    Sum,
    diag,
    identity,
    inv,
)
from ...properties import assume, positive_definite
from ...queries import (
    Apply,
    DenseEntries,
    DiagonalEntries,
    Entries,
    LeastSquares,
    LogAbsDet,
    LogDet,
    Query,
    SLogDet,
    Trace,
    apply,
    diagonal,
    entry_dtype,
    logdet,
    slogdet,
    solve,
    trace,
    working_precision,
)
from ...result import Status
from ...rules import forms as factored_forms
from ...rules.core import (
    Pullback,
    derivative,
    factorization,
    properties_of,
    reduction,
    rewrite,
    tangent,
)
from ...rules.forwarding import as_original, forward_query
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
from .operators import BandedQ, BlockBanded, BlockBidiagonal, InverseBlocks, _cast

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
    return a._apply_parts(vector, lambda part, value: ask(apply(part, value), per_column=True))


@rewrite(
    where=lambda a: a.shape == (0, 0),
    proof="Structax.Semiseparable.empty_eq_identity",
)
def empty_block_banded(a: BlockBanded | BlockBidiagonal):
    """The empty square map is the identity."""
    yield identity(0, dtype=a.dtype)


@factorization(
    (factored_forms.sqrt_factor, factored_forms.solvable),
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
    factored_forms.solvable,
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
        (band.bind_block(),) if isinstance(band, MappedDirectSum) else band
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
    dtype = logdet(a).output_spec(properties_of(a))[1]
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
    return (factored_forms.FormRequest(a.operand, factored_forms.solvable),)


@reduction(
    DiagonalEntries,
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
    return as_original(
        _selected_diagonal(form), DiagonalEntries(operator=a).output_spec(properties_of(a))[1]
    )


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


@reduction(
    Apply,
    batchable=True,
    where=_is_block_tridiagonal_inverse,
    proof="Structax.BandedSpectral.block_cyclic_solve",
    reference=_CYCLIC,
)
def solve_block_cyclic_auto(a: Inverse, vector: Array) -> Array:
    """Cost odd-even elimination alongside sequential block substitution."""
    return algorithms.parallel_solve(a.operand, vector)


@reduction(
    SLogDet,
    where=_is_tridiagonal,
    proof="Structax.BandedSpectral.block_cyclic_det",
    reference=_CYCLIC,
)
def slogdet_block_cyclic(a: BlockBanded) -> tuple[Array, Array]:
    """Multiply all eliminated pivot determinants."""
    return algorithms.parallel_slogdet(a)


@reduction(
    LogDet,
    when=positive_definite,
    where=_is_tridiagonal,
    proof="Structax.BandedSpectral.block_cyclic_det",
    reference=_CYCLIC,
)
def logdet_block_cyclic(a: BlockBanded) -> Array:
    """Sum positive cyclic-reduction pivot logarithms."""
    return algorithms.parallel_slogdet(a)[1]


def _selected_block_query(query):
    if not isinstance(query.operator, Inverse):
        return False
    if isinstance(query, Entries):
        return (
            _is_block_tridiagonal_inverse(query.operator) and query.static_coordinates is not None
        )
    a = query.operator.operand
    return (
        isinstance(a, BlockBanded)
        and a.blocks[0] == a.blocks[1] > 0
        and a.bands[0].shape[1] == a.bands[0].shape[2]
        and query.span()[2] > 0
    )


def _gather_inverse_blocks(a, rows, cols):
    width = int(a.bands[0].shape[1])
    n = int(a.shape[0])
    envelope = max(map(abs, a.offsets))
    groups = {}
    for position, (i, j) in enumerate(zip(rows, cols, strict=True)):
        bi, ri = divmod(i, width)
        bj, rj = divmod(j, width)
        offset = bj - bi
        if not (0 <= i < n and 0 <= j < n and abs(offset) <= envelope):
            raise Unsupported("requested inverse entries exceed the selected block envelope")
        slot = (min(bi, bj) * width + ri) * width + rj
        groups.setdefault(offset, []).append((position, slot))

    gathered, order = [], []
    for offset, group in groups.items():
        positions, slots = zip(*group, strict=True)
        blocks = ask(InverseBlocks(operator=a, offset=offset))
        flat = k.reshape(blocks, shape=(-1,))
        gathered.append(k.gather(flat, k.constant(flat, value=slots, dtype="index")))
        order.extend(positions)
    if len(gathered) == 1:
        return gathered[0]
    values = k.concatenate(tuple(gathered))
    return k.gather(
        values, k.inverse_permutation(k.constant(values, value=tuple(order), dtype="index"))
    )


@reduction(
    (DiagonalEntries, Entries),
    where=_selected_block_query,
    proof="Structax.BandedSpectral.block_cyclic_selected",
    reference=_SELECTED,
)
def selected_inverse_block_cyclic(query: DiagonalEntries | Entries) -> Array:
    """Read scalar entries inside the selected inverse block envelope."""
    a = query.operator.operand
    statuses = ()
    if isinstance(query, Entries):
        rows, cols = query.static_coordinates
        if not len(rows) == len(cols) == query.rows.shape[0] > 0:
            raise Unsupported("selected inverse entries require nonempty static coordinates")
        statuses = (
            require(
                k.all(k.eq(query.rows, k.constant(query.rows, value=rows, dtype=query.rows.dtype)))
                & k.all(
                    k.eq(query.cols, k.constant(query.cols, value=cols, dtype=query.cols.dtype))
                ),
                Status.VIOLATED,
            ),
        )
    elif _is_tridiagonal(a):
        row, col, size = map(int, query.span())
        rows, cols = range(row, row + size), range(col, col + size)
    else:
        return algorithms.parallel_selected_diagonal(a, query.offset)
    return guard(
        as_original(_gather_inverse_blocks(a, rows, cols), entry_dtype(query.operator)), *statuses
    )


@reduction(
    InverseBlocks,
    when=positive_definite,
    where=_is_tridiagonal,
    forms=lambda a: (factored_forms.FormRequest(a, factored_forms.sqrt_factor),),
    proof="Structax.BlockBanded.selected_inverse",
    reference=_SELECTED,
)
def inverse_blocks_from_sqrt_factor(a: BlockBanded, forms: Any, offset: int):
    """Recover selected covariances from the shared bidiagonal Cholesky root.

    Each backward update preserves PSD by `Structax.ControlGramians.propagate_posSemidef`.
    """
    (root,) = factored_forms.sqrt_factor.parts(forms[0])
    if not isinstance(root, BlockBidiagonal) or root.structured or abs(offset) > 1:
        raise Unsupported("selected covariance recurrence requires a bidiagonal array root")
    pivots, below = root.diagonal, root.off_diagonal
    width = pivots.shape[-1]
    unit = k.eye(n=width, dtype=pivots.dtype)

    def step(next_cov, pivot, off):
        inverse = k.solve_triangular(pivot, unit, lower=True)
        gain = -k.conj(k.transpose(k.matmul(off, inverse)))
        cross = k.matmul(gain, next_cov)
        covariance = k.matmul(k.conj(k.transpose(inverse)), inverse) + k.matmul(
            cross, k.conj(k.transpose(gain))
        )
        return covariance, covariance, cross

    zero = k.zeros((width, width), dtype=pivots.dtype, like=pivots)
    _, covariance, cross = semiseparable_scan(
        step, zero, k.flip(pivots), k.flip(k.pad(below, after=1))
    )
    if offset == 0:
        return k.flip(covariance)
    upper = k.flip(cross)[:-1]
    return upper if offset == 1 else k.conj(k.moveaxis(upper, source=-1, destination=-2))


@reduction(
    InverseBlocks,
    where=lambda a: not (_is_tridiagonal(a) and positive_definite in properties_of(a)),
    proof="Structax.BandedSpectral.block_cyclic_selected",
    reference=_SELECTED,
)
def selected_inverse_blocks(a: BlockBanded, offset: int) -> Array:
    """Return every inverse block on a requested diagonal of the band envelope."""
    return algorithms.selected_blocks(a, offset)


def _selected_inverse_slice(a):
    if len(a.factors) != 3:
        return False
    left, middle, right = a.factors
    if not (
        isinstance(left, Selection)
        and isinstance(right, Selection)
        and left.interval is not None
        and right.interval is not None
        and left.orientation in ("plain", "conjugate")
        and right.orientation in ("adjoint", "transpose")
        and isinstance(middle, Inverse)
        and isinstance(middle.operand, BlockBanded)
    ):
        return False
    base = middle.operand
    width = base.bands[0].shape[1]
    if base.shape[0] != base.shape[1] or width != base.bands[0].shape[2]:
        return False
    i, end_i = left.interval
    j, end_j = right.interval
    envelope = max(map(abs, base.offsets))
    return (
        i < end_i
        and j < end_j
        and max(abs(i // width - (end_j - 1) // width), abs(j // width - (end_i - 1) // width))
        <= envelope
    )


@reduction(
    DenseEntries,
    where=_selected_inverse_slice,
    proof="Structax.AxisPerm.select_dense",
    reference=_SELECTED,
)
def selected_inverse_entries(a: Product) -> Array:
    """Read a contiguous inverse slice lying inside the selected block envelope."""
    left, middle, right = a.factors
    base = middle.operand
    width = int(base.bands[0].shape[1])
    bands = {}
    rows = []
    for i in range(*left.interval):
        entries = []
        for j in range(*right.interval):
            bi, ri = divmod(i, width)
            bj, rj = divmod(j, width)
            offset = bj - bi
            if offset not in bands:
                bands[offset] = ask(InverseBlocks(operator=base, offset=offset))
            entries.append(bands[offset][min(bi, bj), ri, rj])
        rows.append(k.concatenate(tuple(v[None] for v in entries)))
    valid = left.index_status()
    return guard(k.concatenate(tuple(row[None] for row in rows)), valid, right.index_status())


def _inverse_block_columns(query, original):
    a = query.operator
    source = original.operator
    width = int(source.bands[0].shape[1])
    for t in range(int(source.blocks[0]) - abs(query.offset)):
        i, j = t + max(-query.offset, 0), t + max(query.offset, 0)
        columns = k.arange(source.bands[0], n=width) + j * width
        rhs = k.transpose(k.one_hot(columns, n=int(a.shape[0]), dtype=working_precision(a)))
        yield i * width, ask(solve(a, rhs))


@tangent(InverseBlocks, proof="Structax.BandedSpectral.selected_variation")
def inverse_blocks_tangent(query, value, d, *, original):
    """Differentiate A X = E on each requested block column."""
    width = int(original.operator.bands[0].shape[1])
    blocks = []
    for start, columns in _inverse_block_columns(query, original):
        change = d(lambda q: ask(apply(q.operator, columns)))
        solution = ask(solve(query.operator, -change))
        blocks.append(solution[start : start + width])
    return k.concatenate(tuple(block[None] for block in blocks))


@derivative(InverseBlocks, proof="Structax.BandedSpectral.selected_variation")
def inverse_blocks_pullback(query, value, cotangent, *, original):
    """Transpose the selected inverse equation using adjoint block solves."""
    width = int(original.operator.bands[0].shape[1])
    fixed = []
    for t, (start, columns) in enumerate(_inverse_block_columns(query, original)):
        seed = k.pad(cotangent[t], before=start, after=int(query.operator.shape[0]) - start - width)
        fixed.append((columns, ask(solve(query.operator.H, seed))))

    def scalar(operator):
        return -sum(
            k.real(k.sum(k.conj(adjoint) * ask(apply(operator, columns))))
            for columns, adjoint in fixed
        )

    return Pullback({}, scalar)


_QR = "S. Olver and A. Townsend, A Fast and Well-Conditioned Spectral Method, SIAM Rev. 55 (2013)"


def _qr_parts(form):
    if isinstance(form, Product) and len(form.factors) == 2:
        left, right = form.factors
        if isinstance(left, BandedQ) and isinstance(right, Banded):
            return left, right
        if isinstance(left, Banded) and isinstance(right, BandedQ):
            return left, right
    return None


_banded_qr = factored_forms.FactoredForm(
    "banded QR", _qr_parts, part_names=("left factor", "right factor")
)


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
    forms=lambda a: (factored_forms.FormRequest(a, _banded_qr),),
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
        coordinates = ask(apply(left.H, vector), per_column=True)
        return ask(solve(right, coordinates), per_column=True)
    coordinates = ask(solve(left, vector), per_column=True)
    return ask(apply(right.H, coordinates), per_column=True)


@factorization(
    factored_forms.solvable,
    where=lambda a: (
        a.shape[0] == a.shape[1]
        and (
            positive_definite not in properties_of(a)
            if isinstance(a, Banded)
            else not _is_tridiagonal(a)
        )
    ),
    forms=lambda a: (factored_forms.FormRequest(a, _banded_qr),),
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
    (_, phase), (_, magnitude) = slogdet(a).output_spec(frozenset())
    valid = require(k.all(k.isfinite(a.rotations)))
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
    factored_forms.solvable,
    where=_small_projected_inverse,
    proof="Structax.BlockBanded.projected_qr",
    reference=_QR,
)
def projected_inverse_qr(a: Sum) -> Operator:
    """Factor a narrow projected inverse update by applying it one column at a time."""
    return algorithms.projected_inverse_qr(a)


@reduction(DiagonalEntries, proof="Structax.BlockBanded.bidiagonal_diagonal")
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
    DiagonalEntries,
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
    valid = require(k.all(k.isfinite(pivots) & (k.abs(pivots) > 0)))
    return guard(k.reshape(1 / pivots, shape=(base.shape[0],)), valid)


@factorization(
    factored_forms.leaf,
    where=lambda a: _packed_layout(a) is not None and bool(array_leaves(a)),
    proof="Structax.BlockBanded.combine_bands",
)
def combine_block_banded_terms(a: Sum) -> Operator:
    """Add compatible block bands and diagonal shifts on their union of offsets."""
    return _pack_expression(a)


@factorization(
    factored_forms.leaf,
    where=lambda a: _packed_layout(a) is not None and bool(array_leaves(a)),
    proof="Structax.BlockBanded.multiply_bands",
)
def multiply_block_banded(a: Product) -> Operator:
    """Multiply packed block bands by convolving offsets over valid inner block indices."""
    return _pack_expression(a)


_block_combination = factored_forms.FactoredForm(
    "block_combination", lambda a: (a,) if isinstance(a, (BlockDiagonal, MappedDirectSum)) else None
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
    where=lambda a: _aligned_sum(a, MappedDirectSum),
    proof="Structax.BlockBanded.combine_direct_sum",
)
def combine_mapped_direct_sum_diagonal(a: Sum) -> Operator:
    """A scalar diagonal shift splits over the blocks of a stack."""
    return _combine_direct_sum(a, MappedDirectSum)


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
        options.append((factored_forms.FormRequest(subject, factored_forms.leaf),))
    if (
        isinstance(subject, Sum)
        and (_aligned_sum(subject, BlockDiagonal) or _aligned_sum(subject, MappedDirectSum))
    ) or (isinstance(subject, Product) and _aligned_product(subject)):
        options.append((factored_forms.FormRequest(subject, _block_combination),))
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
    (factored_forms.solvable, factored_forms.sqrt_factor, factored_forms.congruence),
    where=lambda a: bool(_block_closure_requests(a)),
    forms=lambda a, *, shape: tuple(
        (factored_forms.FormRequest(option[0], shape),) for option in _block_closure_requests(a)
    ),
    proof="Structax.Closure.factor_through_form",
)
def block_closure_form(a: Sum | Product, forms: Any) -> Operator:
    """An exact block closure inherits every factorization of the resulting operator."""
    return forms[0]


rules = (
    selected_inverse_entries,
    inverse_blocks_tangent,
    inverse_blocks_pullback,
    inverse_blocks_from_sqrt_factor,
    selected_inverse_blocks,
    solve_block_cyclic_auto,
    slogdet_block_cyclic,
    logdet_block_cyclic,
    selected_inverse_block_cyclic,
    diagonal_block_bidiagonal,
    trace_block_bidiagonal,
    diagonal_inv_block_bidiagonal,
    combine_block_banded_terms,
    multiply_block_banded,
    combine_block_diagonal_terms,
    combine_mapped_direct_sum_diagonal,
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


def _band_determinant_variation(a):
    """Jacobi's trace restricted to the support of the varied block bands."""
    if int(a.shape[0]) == 0:
        return lambda operator: k.sum(operator.bands[0])
    selected = {offset: ask(InverseBlocks(operator=a, offset=-offset)) for offset, _ in a._bands()}

    def variation(operator):
        return sum(
            k.sum(k.moveaxis(selected[offset], source=-1, destination=-2) * band)
            for offset, band in operator._bands()
        )

    return variation


@derivative(
    LogDet,
    specializes=logdet_pullback,
    where=lambda q: isinstance(q.operator, BlockBanded) and q.method is None,
    proof="Structax.BlockBandedDeriv.band_logdet",
)
def logdet_block_banded_pullback(query, value, cotangent, *, original):
    """Contract the determinant variation on the stored band support."""
    variation = _band_determinant_variation(original.operator)
    return Pullback({}, lambda operator: cotangent * k.real(variation(operator)))


@tangent(
    LogDet,
    specializes=logdet_tangent,
    where=lambda q: isinstance(q.operator, BlockBanded) and q.method is None,
    proof="Structax.BlockBandedDeriv.band_logdet",
)
def logdet_block_banded_tangent(query, value, d, *, original):
    """Contract the determinant variation on the stored band support."""
    variation = _band_determinant_variation(original.operator)
    change = d(lambda q: variation(q.operator))
    return k.real(change)


@derivative(
    LogAbsDet,
    specializes=logabsdet_pullback,
    where=lambda q: isinstance(q.operator, BlockBanded) and q.method is None,
    proof="Structax.BlockBandedDeriv.band_slogdet",
)
def logabsdet_block_banded_pullback(query, value, cotangent, *, original):
    """Contract the determinant variation on the stored band support."""
    variation = _band_determinant_variation(original.operator)
    return Pullback({}, lambda operator: cotangent * k.real(variation(operator)))


@tangent(
    LogAbsDet,
    specializes=logabsdet_tangent,
    where=lambda q: isinstance(q.operator, BlockBanded) and q.method is None,
    proof="Structax.BlockBandedDeriv.band_slogdet",
)
def logabsdet_block_banded_tangent(query, value, d, *, original):
    """Contract the determinant variation on the stored band support."""
    variation = _band_determinant_variation(original.operator)
    change = d(lambda q: variation(q.operator))
    return k.real(change)


@derivative(
    SLogDet,
    specializes=slogdet_pullback,
    where=lambda q: isinstance(q.operator, BlockBanded) and q.method is None,
    proof="Structax.BlockBandedDeriv.band_slogdet",
)
def slogdet_block_banded_pullback(query, value, cotangent, *, original):
    """Contract the determinant variation on the stored band support."""
    variation = _band_determinant_variation(original.operator)
    phase, _ = value
    phase_bar, magnitude_bar = cotangent
    angular_weight = -k.imag(k.conj(phase_bar) * phase)

    def scalar(operator):
        change = variation(operator)
        return magnitude_bar * k.real(change) + angular_weight * k.imag(change)

    return Pullback({}, scalar)


@tangent(
    SLogDet,
    specializes=slogdet_tangent,
    where=lambda q: isinstance(q.operator, BlockBanded) and q.method is None,
    proof="Structax.BlockBandedDeriv.band_slogdet",
)
def slogdet_block_banded_tangent(query, value, d, *, original):
    """Contract the determinant variation on the stored band support."""
    variation = _band_determinant_variation(original.operator)
    change = d(lambda q: variation(q.operator))
    phase, _ = value
    turn = 1j * phase * k.imag(change) if phase.dtype.kind == "c" else phase * 0
    return turn, k.real(change)


rules += (
    logdet_block_banded_pullback,
    logdet_block_banded_tangent,
    logabsdet_block_banded_pullback,
    logabsdet_block_banded_tangent,
    slogdet_block_banded_pullback,
    slogdet_block_banded_tangent,
)
