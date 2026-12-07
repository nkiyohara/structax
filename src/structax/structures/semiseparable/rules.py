"""Planning rules for semiseparable operators and their exact forms."""

from typing import Any

from ... import kernels as k
from ...backends import canonical_dtype, working_dtype
from ...ir import ask, guard, verify
from ...operators import (
    Array,
    Banded,
    Diagonal,
    Identity,
    Inverse,
    Operator,
    Product,
    Sum,
    diag,
    identity,
    inv,
    same,
)
from ...properties import hermitian, positive_definite
from ...queries import Apply, Diag, LogAbsDet, LogDet, Query, SLogDet, Trace, logabsdet, slogdet
from ...rules import shapes
from ...rules.core import fact, factorization, properties_of, reduction, rewrite
from ...rules.forwarding import forward_query
from .algorithms import (
    _cast,
    _diagonal,
    _diagonal_steps,
    _oriented_entries,
    _solve_triangle,
    _steps,
    _transposed,
    cholesky_generators,
    inverse_diagonal,
)
from .operators import Semiseparable, SemiseparableTriangular

_CELERITE = (
    "D. Foreman-Mackey et al., AJ 154 (2017), 220, §5, arXiv:1703.09710; "
    "J.-B. Delisle et al., A&A 638 (2020), A95, doi:10.1051/0004-6361/201936906"
)
_PARALLEL_SSM = (
    "J. T. H. Smith et al., Simplified State Space Layers for Sequence Modeling, ICLR 2023"
)
_CHUNKED_SSM = "T. Dao and A. Gu, Transformers are SSMs, ICML 2024, §6, arXiv:2405.21060"


def _is_triangle_inverse(a):
    return isinstance(a.operand, SemiseparableTriangular)


def _has_diagonal_sweep(a):
    if isinstance(a, Semiseparable):
        return _diagonal_steps(a.transitions) or (
            a.upper_u is not None and _diagonal_steps(a.upper_transitions)
        )
    return isinstance(a, SemiseparableTriangular) and _diagonal_steps(a.transitions)


def _has_chunks(triangle):
    return 1 < (triangle.chunk_size or 1) < int(triangle.shape[0])


def _inverse_root(a):
    if not isinstance(a, Product) or len(a.factors) != 2:
        return False
    left, right = a.factors
    return (
        isinstance(left, Inverse)
        and isinstance(right, Inverse)
        and isinstance(right.operand, SemiseparableTriangular)
        and same(left.operand, right.operand.H)
    )


def _fusion_choices(a):
    for i, term in enumerate(a.terms):
        if isinstance(term, Semiseparable) and all(
            isinstance(t, (Diagonal, Banded)) for j, t in enumerate(a.terms) if j != i
        ):
            yield ("semiseparable term", term), i


def _band_values(a):
    if isinstance(a, Diagonal):
        yield 0, _oriented_entries(a, a.values)
    else:
        for offset, values in zip(a.offsets, a.bands, strict=True):
            yield -offset if _transposed(a) else offset, _oriented_entries(a, values)


def _band_generators(bands, n, dtype, like):
    """Color positions modulo width + 1 and expire the previous value of that color."""
    if not bands:
        return None
    rank = max(bands) + 1
    unit = k.one_hot(k.arange(like, n=rank), n=rank, dtype=dtype)
    repeat = (n + rank - 1) // rank
    colors = k.reshape(
        k.broadcast_to(unit, shape=(repeat, rank, rank)), shape=(repeat * rank, rank)
    )[:n]
    u = sum(
        k.pad(values[:, None] * colors[: n - offset], before=offset)
        for offset, values in bands.items()
    )
    return u, colors, 1 - colors[1:]


def _augment(base, bands, n, dtype):
    if not bands:
        return base
    u, v, t = base
    fused_u = k.concatenate((u, bands[0]), axis=1)
    fused_v = k.concatenate((v, bands[1]), axis=1)
    if t is None:
        t = k.ones((max(n - 1, 0), u.shape[1]), dtype=dtype, like=u)
    if _steps(t):
        transition = k.concatenate((t, bands[2]), axis=1)
    else:
        rank, extra = t.shape[1], bands[2].shape[1]
        unit = k.one_hot(k.arange(u, n=extra), n=extra, dtype=dtype)
        band_transition = bands[2][:, :, None] * unit
        left = k.pad(k.moveaxis(t, source=-1, destination=0), after=extra)
        right = k.pad(k.moveaxis(band_transition, source=-1, destination=0), before=rank)
        transition = k.moveaxis(k.concatenate((left, right), axis=2), source=0, destination=-1)
    return fused_u, fused_v, transition


def _semiseparable_shift(a):
    return sum(isinstance(t, Semiseparable) for t in a.terms) == 1 and all(
        isinstance(t, (Semiseparable, Diagonal, Identity)) for t in a.terms
    )


def _shifted_semiseparable_request(a):
    subject = a.operand if isinstance(a, Inverse) else a
    if isinstance(subject, Sum) and _semiseparable_shift(subject):
        return (shapes.Request(subject, shapes.leaf),)
    return ()


@reduction(
    Apply,
    where=_has_diagonal_sweep,
    # Optional chunk arithmetic selects its overflow fallback jointly across RHS columns.
    batchable=False,
    proof="Structax.Semiseparable.affine_scan_assoc",
    reference=_PARALLEL_SSM,
)
def apply_semiseparable_diagonal(
    a: Semiseparable | SemiseparableTriangular, vector: Array
) -> Array:
    """Apply the generators using associative composition of diagonal affine steps."""
    return a.matvec(vector)


@reduction(
    Apply,
    where=lambda a: _is_triangle_inverse(a) and _has_chunks(a.operand),
    # The chunk overflow/residual fallback is selected jointly for all RHS columns.
    batchable=False,
    proof="Structax.Semiseparable.chunked_triangular_solve",
    reference=_CHUNKED_SSM,
)
def solve_semiseparable_triangular(a: Inverse, vector: Array) -> Array:
    """Eliminate local blocks, then propagate their rank-sized boundary states."""
    return _solve_triangle(a.operand, vector)


@reduction(
    Apply,
    where=lambda a: _is_triangle_inverse(a) and not _has_chunks(a.operand),
    batchable=True,
    proof="Structax.Semiseparable.triangular_solve",
)
def substitute_semiseparable_triangular(a: Inverse, vector: Array) -> Array:
    """Substitute row by row when no chunk decomposition was requested."""
    return _solve_triangle(a.operand, vector)


@fact(
    hermitian,
    where=lambda a: a.upper_u is None and canonical_dtype(a.diagonal).kind != "c",
    proof="Structax.Semiseparable.hermitian_of_mirrored",
)
def mirrored_semiseparable_is_hermitian(a: Semiseparable) -> tuple[Operator, ...]:
    """A real diagonal and adjoint strict triangles give a Hermitian matrix."""
    return ()


@factorization(
    shapes.root,
    when=(hermitian, positive_definite),
    verifies=(positive_definite,),
    proof="Structax.Semiseparable.cholesky",
    reference=_CELERITE,
)
def cholesky_semiseparable(a: Semiseparable) -> Operator:
    """Compute L Lᴴ by carrying the rank-sized Gram matrix of the eliminated columns."""
    root, u, columns, transitions, valid = cholesky_generators(a)
    status = verify(positive_definite, a, valid)
    lower = SemiseparableTriangular(
        guard(root, status), u, guard(columns, status), transitions, chunk_size=a.chunk_size
    )
    return a.in_orientation(lower @ lower.H)


@reduction(
    Query,
    where=lambda q: (
        q.offset == 0 and isinstance(q.operator, (Semiseparable, SemiseparableTriangular))
    ),
    proof="Structax.Semiseparable.diagonal",
)
def diagonal_semiseparable(query: Diag) -> Array:
    """The main diagonal is stored directly."""
    return _cast(_diagonal(query.operator), query.operator.dtype)


@reduction(Trace, proof="Structax.Semiseparable.trace")
def trace_semiseparable(a: Semiseparable | SemiseparableTriangular) -> Array:
    """Sum the stored diagonal."""
    return k.sum(_cast(_diagonal(a), a.dtype))


@reduction(SLogDet, proof="Structax.Semiseparable.triangular_det")
def slogdet_semiseparable_triangular(a: SemiseparableTriangular) -> tuple[Array, Array]:
    """The determinant of a triangle is the product of its pivots."""
    return ask(slogdet(diag(_cast(_diagonal(a), working_dtype(a.dtype)))))


@reduction(LogAbsDet, proof="Structax.Semiseparable.triangular_det")
def logabsdet_semiseparable_triangular(a: SemiseparableTriangular) -> Array:
    """The log absolute determinant is the sum of the log absolute pivots."""
    return ask(logabsdet(diag(_cast(_diagonal(a), working_dtype(a.dtype)))))


@reduction(LogDet, when=hermitian, proof="Structax.Semiseparable.triangular_logdet")
def logdet_semiseparable_triangular(a: SemiseparableTriangular) -> Array:
    """A Hermitian triangle is diagonal, with log det given by its positive pivots."""
    pivots = _cast(_diagonal(a), working_dtype(a.dtype))
    values = k.real(pivots)
    valid = k.all((values > 0) & k.isfinite(values) & k.eq(k.imag(pivots), 0))
    return guard(k.sum(k.log(values)), verify(positive_definite, a, valid))


@reduction(
    Query,
    where=lambda q: q.offset == 0 and _inverse_root(q.operator),
    proof="Structax.Semiseparable.inverse_diagonal",
    reference=_CELERITE,
)
def diagonal_inv_semiseparable(query: Diag) -> Array:
    """Accumulate the squared norms of columns of L⁻¹ with a backward state Gramian."""
    return inverse_diagonal(query.operator.factors[1].operand, query.result(frozenset())[1])


@rewrite(choices=_fusion_choices, proof="Structax.Semiseparable.add_banded")
def fuse_semiseparable_bands(a: Sum, *, choice: int):
    """Add bands to the diagonal and independent generator states for the two sides."""
    base = a.terms[choice]
    n = int(base.shape[0])
    dtype = a.dtype
    weight = a.weights[choice]
    main = _cast(_diagonal(base), dtype) * weight
    bands = {}
    for i, (w, term) in enumerate(zip(a.weights, a.terms, strict=True)):
        if i == choice:
            continue
        for offset, values in _band_values(term):
            weighted = _cast(values, dtype) * w
            if offset:
                bands[offset] = bands[offset] + weighted if offset in bands else weighted
            else:
                main = main + weighted

    # The upper side is encoded in reverse traversal order by the same construction.
    sides = base._sides()[::-1] if _transposed(base) else base._sides()
    fused = []
    for reverse, (u, v, t) in enumerate(sides):
        u, v, t = (_cast(x, dtype) for x in (u, v, t))
        selected = {
            abs(d): k.flip(entries) if reverse else entries
            for d, entries in bands.items()
            if (d > 0) == bool(reverse)
        }
        extra = _band_generators(selected, n, dtype, main)
        if reverse and extra is not None:
            extra = tuple(k.flip(x) for x in extra)
        fused.append(_augment((u * weight, v, t), extra, n, dtype))
    yield Semiseparable(
        main, *fused[0], *fused[1], chunk_size=base.chunk_size, properties=properties_of(a)
    )


@rewrite(
    where=lambda a: int(a.shape[0]) == 0,
    proof="Structax.Semiseparable.empty_eq_identity",
)
def empty_semiseparable(a: Semiseparable | SemiseparableTriangular):
    """The unique linear map on the zero-dimensional space is the identity."""
    yield identity(0, a.dtype)


@factorization(
    shapes.leaf, where=_semiseparable_shift, proof="Structax.Semiseparable.absorb_diagonal"
)
def sum_semiseparable_diagonal(a: Sum) -> Operator:
    """A diagonal shift changes only the diagonal of a semiseparable matrix."""
    base = next(t for t in a.terms if isinstance(t, Semiseparable))
    weight = a.weights[a.terms.index(base)]
    main = _cast(_diagonal(base), a.dtype) * weight
    for w, term in zip(a.weights, a.terms, strict=True):
        if term is base:
            continue
        values = (
            k.ones((a.shape[0],), dtype=a.dtype, like=base.diagonal)
            if isinstance(term, Identity)
            else term.oriented(term.values)
        )
        main = main + w * _cast(values, a.dtype)
    sides = base._sides()[::-1] if _transposed(base) else base._sides()
    sides = tuple(
        (weight * _cast(u, a.dtype), _cast(v, a.dtype), None if t is None else _cast(t, a.dtype))
        for u, v, t in sides
    )
    return Semiseparable(
        main, *sides[0], *sides[1], chunk_size=base.chunk_size, properties=properties_of(a)
    )


@factorization(
    (shapes.solvable, shapes.root, shapes.congruence),
    where=_semiseparable_shift,
    forms=lambda a, *, shape: (shapes.Request(shapes.Request(a, shapes.leaf), shape),),
    proof="Structax.Structured.through_combined_leaf",
)
def shifted_semiseparable_form(a: Sum, forms: Any) -> Operator:
    """A semiseparable matrix with its diagonal shift absorbed retains its exact forms."""
    return forms[0]


@reduction(
    Query,
    batchable=True,
    forms=_shifted_semiseparable_request,
    where=lambda q: bool(_shifted_semiseparable_request(q.operator)),
    proof="Structax.Closure.through_a_form",
)
def through_shifted_semiseparable(query: Query, forms: Any) -> Any:
    """Evaluate a query on a semiseparable matrix with the shift absorbed."""
    form = inv(forms[0]) if isinstance(query.operator, Inverse) else forms[0]
    return forward_query(query, form)


rules = (
    through_shifted_semiseparable,
    sum_semiseparable_diagonal,
    shifted_semiseparable_form,
    mirrored_semiseparable_is_hermitian,
    apply_semiseparable_diagonal,
    solve_semiseparable_triangular,
    substitute_semiseparable_triangular,
    cholesky_semiseparable,
    diagonal_semiseparable,
    trace_semiseparable,
    slogdet_semiseparable_triangular,
    logabsdet_semiseparable_triangular,
    logdet_semiseparable_triangular,
    diagonal_inv_semiseparable,
    fuse_semiseparable_bands,
    empty_semiseparable,
)
