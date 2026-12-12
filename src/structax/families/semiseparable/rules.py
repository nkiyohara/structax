"""Planning rules for semiseparable operators and their exact forms."""

from typing import Any

from ... import kernels as k
from ...algebra import TensorNetwork
from ...backends import canonical_dtype, working_dtype
from ...calculus import update_parts as updates
from ...calculus.derivatives import logabsdet_pullback, logdet_pullback, slogdet_pullback
from ...calculus.references import WY
from ...calculus.tangents import logabsdet_tangent, logdet_tangent, slogdet_tangent
from ...ir import ask, guard, hold, verify_promise
from ...kernels.linalg import mimo_block_slogdet
from ...operators import (
    Array,
    Banded,
    Dense,
    Diagonal,
    Identity,
    Inverse,
    Operator,
    Product,
    Selection,
    Sum,
    diag,
    identity,
    inv,
    same,
)
from ...operators.capabilities import is_directly_solvable
from ...properties import hermitian, positive_definite
from ...queries import (
    Apply,
    DiagonalEntries,
    LogAbsDet,
    LogDet,
    Query,
    SLogDet,
    Trace,
    dense_entries,
    logabsdet,
    slogdet,
)
from ...rules import forms as factored_forms
from ...rules.core import (
    Pullback,
    derivative,
    fact,
    factorization,
    properties_of,
    reduction,
    rewrite,
    tangent,
)
from ...rules.forwarding import forward_query
from .algorithms import (
    DiagonalLowRank,
    _cast,
    _diagonal,
    _diagonal_steps,
    _oriented_entries,
    _solve_triangle,
    _steps,
    _transposed,
    block_action,
    block_diagonal,
    block_parameters,
    boundary_scan,
    cholesky_generators,
    inverse_diagonal,
)
from .mimo import mimo_block_solve
from .operators import (
    BlockSemiseparable,
    Semiseparable,
    SemiseparableQR,
    SemiseparableTriangular,
    StateResponse,
    recurrence_layout,
)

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
        return (factored_forms.FormRequest(subject, factored_forms.leaf),)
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
    factored_forms.sqrt_factor,
    when=(hermitian, positive_definite),
    verifies=(positive_definite,),
    proof="Structax.Semiseparable.cholesky",
    reference=_CELERITE,
)
def cholesky_semiseparable(a: Semiseparable) -> Operator:
    """Compute L Lᴴ by carrying the rank-sized Gram matrix of the eliminated columns."""
    root, u, columns, transitions, valid = cholesky_generators(a)
    status = verify_promise(positive_definite, a, valid)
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
def diagonal_semiseparable(query: DiagonalEntries) -> Array:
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
    return guard(k.sum(k.log(values)), verify_promise(positive_definite, a, valid))


@reduction(
    Query,
    where=lambda q: q.offset == 0 and _inverse_root(q.operator),
    proof="Structax.Semiseparable.inverse_diagonal",
    reference=_CELERITE,
)
def diagonal_inv_semiseparable(query: DiagonalEntries) -> Array:
    """Accumulate the squared norms of columns of L⁻¹ with a backward state Gramian."""
    return inverse_diagonal(query.operator.factors[1].operand, query.output_spec(frozenset())[1])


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
    yield identity(0, dtype=a.dtype)


@factorization(
    factored_forms.leaf, where=_semiseparable_shift, proof="Structax.Semiseparable.absorb_diagonal"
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
            else term.in_orientation(term.values)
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
    (factored_forms.solvable, factored_forms.sqrt_factor, factored_forms.congruence),
    where=_semiseparable_shift,
    forms=lambda a, *, shape: (
        factored_forms.FormRequest(factored_forms.FormRequest(a, factored_forms.leaf), shape),
    ),
    proof="Structax.Closure.factor_through_form",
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


_qr_shape = factored_forms.FactoredForm(
    "semiseparable orthogonal factors", lambda a: (a,) if isinstance(a, SemiseparableQR) else None
)


def _qr_request(a):
    subject = a.operand if isinstance(a, Inverse) else a
    return (factored_forms.FormRequest(subject, _qr_shape),) if int(subject.shape[0]) else ()


@factorization(
    (factored_forms.solvable, _qr_shape),
    where=lambda a: int(a.shape[0]) > 0,
    proof="Structax.SemiseparableMIMO.augmented_qr_solve",
    reference="G. H. Golub and C. F. Van Loan, Matrix Computations, 4th ed., section 5.1",
)
def factor_semiseparable_general(a: Semiseparable) -> Operator:
    """Retain orthogonal factors of the banded generator-state equations."""
    from ...ir import require
    from .algorithms import general_qr

    upper, cosine, sine, valid, stride = general_qr(a, working_dtype(a.dtype))
    status = require(valid)
    return SemiseparableQR(
        a, guard(upper, status), guard(cosine, status), guard(sine, status), stride
    )


def _solve_qr(a, vector):
    from .algorithms import general_substitute

    dtype = working_dtype(a.dtype, canonical_dtype(vector))
    upper, cosine, sine = (_cast(x, dtype) for x in (a.upper, a.cosine, a.sine))
    if a.orientation in ("adjoint", "conjugate"):
        upper, sine = k.conj(upper), k.conj(sine)
    valid = k.all(k.isfinite(upper)) & k.all(k.ne(upper[:, 0], 0))
    return general_substitute(
        (upper, cosine, sine, valid, a.stride), _cast(vector, dtype), transposed=_transposed(a)
    )


@reduction(
    Apply,
    where=lambda a: isinstance(a.operand, Semiseparable),
    forms=_qr_request,
    batchable=True,
    proof="Structax.SemiseparableMIMO.augmented_qr_solve",
)
def solve_semiseparable_general(a: Inverse, forms: Any, vector: Array) -> Array:
    """Solve with orthogonal factors without assuming positive leading pivots."""
    return (
        _solve_qr(forms[0], vector)
        if forms
        else _cast(vector, working_dtype(a.dtype, canonical_dtype(vector)))
    )


@reduction(
    Apply,
    where=lambda a: isinstance(a.operand, SemiseparableQR),
    batchable=True,
    proof="Structax.SemiseparableMIMO.augmented_qr_solve",
)
def solve_semiseparable_qr(a: Inverse, vector: Array) -> Array:
    """Reuse saved rotations for any transpose or adjoint of the factorization."""
    return _solve_qr(a.operand, vector)


@reduction(SLogDet, proof="Structax.SemiseparableMIMO.orthogonal_determinant")
def slogdet_semiseparable_qr(a: SemiseparableQR) -> tuple[Array, Array]:
    """Unit-determinant rotations leave only the upper-band pivots."""
    from ...ir import require

    pivots = _oriented_entries(a, a.upper[:, 0])
    absolute = k.abs(pivots)
    status = require(k.all(k.isfinite(pivots) & k.ne(pivots, 0)))
    return guard(k.prod(pivots / absolute), status), guard(k.sum(k.log(absolute)), status)


@reduction(SLogDet, forms=_qr_request, proof="Structax.SemiseparableMIMO.augmented_qr_determinant")
def slogdet_semiseparable_general(a: Semiseparable, forms: Any) -> tuple[Array, Array]:
    """The augmented band has the same determinant as its scalar Schur complement."""
    if forms:
        return slogdet_semiseparable_qr.body(forms[0])
    return k.ones((), dtype=working_dtype(a.dtype), like=a.diagonal), k.zeros(
        (), dtype="real", like=a.diagonal
    )


@reduction(
    Query,
    where=lambda q: (
        q.offset == 0
        and isinstance(q.operator, Inverse)
        and isinstance(q.operator.operand, (Semiseparable, SemiseparableQR))
    ),
    forms=_qr_request,
    proof="Structax.SemiseparableMIMO.inverse_diagonal",
)
def diagonal_inv_semiseparable_general(query: DiagonalEntries, forms: Any) -> Array:
    """Stream coordinate solves through one shared orthogonal factorization."""
    a = query.operator.operand
    dtype, n = working_dtype(a.dtype), a.shape[0]
    if not int(n):
        return k.zeros((0,), dtype=dtype, like=a.diagonal)
    factor = forms[0]

    def entry(i):
        return k.gather(_solve_qr(factor, k.one_hot(i, n=n, dtype=dtype)), i)

    return k.map(entry, k.arange(factor.upper, n=n), count=n)


def _generator_sum(a):
    structured = sum(isinstance(t, Semiseparable) for t in a.terms)
    updates = any(isinstance(t, Product) for t in a.terms)
    return (
        structured > 0
        and (structured > 1 or updates)
        and all(
            isinstance(t, (Semiseparable, Diagonal, Identity))
            or (
                isinstance(t, Product)
                and isinstance(t.factors[0], Dense)
                and isinstance(t.factors[-1], Dense)
            )
            for t in a.terms
        )
    )


def _join_sides(parts, n, dtype):
    from .algorithms import _full_steps

    us, vs, ts = zip(*parts, strict=True)
    if all(t is None or _steps(t) for t in ts):
        transitions = k.concatenate(
            tuple(
                k.ones((max(0, n - 1), u.shape[1]), dtype=dtype, like=u) if t is None else t
                for u, t in zip(us, ts, strict=True)
            ),
            axis=1,
        )
    else:
        rank = sum(u.shape[1] for u in us)
        rows, before = [], 0
        for u, t in zip(us, ts, strict=True):
            width = u.shape[1]
            t = _full_steps(t, n, width, u, dtype)
            rows.append(
                k.concatenate(
                    (
                        k.zeros((max(0, n - 1), width, before), dtype=dtype, like=u),
                        t,
                        k.zeros((max(0, n - 1), width, rank - before - width), dtype=dtype, like=u),
                    ),
                    axis=2,
                )
            )
            before += width
        transitions = k.concatenate(tuple(rows), axis=1)
    return k.concatenate(us, axis=1), k.concatenate(vs, axis=1), transitions


@factorization(
    factored_forms.leaf, where=_generator_sum, proof="Structax.SemiseparableMIMO.generator_sum"
)
def combine_semiseparable_generators(a: Sum) -> Operator:
    """Direct-sum weighted generator spaces, absorbing low-rank updates on both sides."""
    from ...queries import apply

    base = next(t for t in a.terms if isinstance(t, Semiseparable))
    n, dtype = a.shape[0], a.dtype
    main = k.zeros((n,), dtype=dtype, like=base.diagonal)
    lower, upper = [], []
    for weight, term in zip(a.weights, a.terms, strict=True):
        if isinstance(term, Semiseparable):
            main = main + weight * _cast(_diagonal(term), dtype)
            sides = term._sides()[::-1] if _transposed(term) else term._sides()
            for output, (u, v, t) in zip((lower, upper), sides, strict=True):
                output.append((weight * _cast(u, dtype), _cast(v, dtype), _cast(t, dtype)))
        elif isinstance(term, (Diagonal, Identity)):
            values = (
                k.ones((n,), dtype=dtype, like=main)
                if isinstance(term, Identity)
                else _cast(term.in_orientation(term.values), dtype)
            )
            main = main + weight * values
        else:
            left, center, right = updates.update_parts(term)
            u = _cast(left.in_orientation(left.matrix), dtype)
            v = _cast(right.in_orientation(right.matrix), dtype)
            if not isinstance(center, Identity):
                v = ask(apply(center, v), per_column=True)
            u = weight * u
            v = k.transpose(v)
            main = main + k.sum(u * v, axis=1)
            lower.append((u, v, None))
            upper.append((u, v, None))
    return Semiseparable(
        main,
        *_join_sides(lower, n, dtype),
        *_join_sides(upper, n, dtype),
        properties=properties_of(a),
    )


def _combined_request(a):
    subject = a.operand if isinstance(a, Inverse) else a
    return (
        (factored_forms.FormRequest(subject, factored_forms.leaf),)
        if isinstance(subject, Sum) and _generator_sum(subject)
        else ()
    )


@factorization(
    (factored_forms.solvable, factored_forms.sqrt_factor, factored_forms.congruence),
    where=_generator_sum,
    forms=lambda a, *, shape: (
        factored_forms.FormRequest(factored_forms.FormRequest(a, factored_forms.leaf), shape),
    ),
    proof="Structax.Closure.factor_through_form",
)
def combined_semiseparable_form(a: Sum, forms: Any) -> Operator:
    """A combined semiseparable sum retains the exact forms of its generator representation."""
    return forms[0]


@reduction(
    Query,
    batchable=True,
    where=lambda q: bool(_combined_request(q.operator)) and not isinstance(q.operator, Inverse),
    forms=lambda a: _combined_request(a),
    proof="Structax.SemiseparableMIMO.through_generators",
)
def through_combined_semiseparable(query: Query, forms: Any) -> Any:
    """Use the same combined generators for actions, inverses and scalar queries."""
    return forward_query(query, forms[0])


rules += (
    solve_semiseparable_general,
    slogdet_semiseparable_general,
    diagonal_inv_semiseparable_general,
    combine_semiseparable_generators,
    combined_semiseparable_form,
    through_combined_semiseparable,
)


def _planned_action(op, x):
    return ask(Apply(operator=op, vector=x), per_column=True)


def _planned_matrix(op):
    return ask(dense_entries(op))


@reduction(Apply, batchable=True, proof="Structax.SemiseparableMIMO.affine_prefix")
def apply_block_semiseparable(a: BlockSemiseparable, vector: Array) -> Array:
    """Apply the block recurrence by state actions or stored affine prefixes."""
    return block_action(a, vector, action=_planned_action)


@reduction(
    Apply,
    batchable=True,
    where=lambda a: isinstance(a.operand, BlockSemiseparable) and is_directly_solvable(a.operand),
    proof="Structax.SemiseparableMIMO.inverse_recurrence",
)
def solve_block_semiseparable(a: Inverse, vector: Array) -> Array:
    """Close the state feedback through the instantaneous diagonal block."""
    return block_action(a.operand, vector, inverse=True, form=_planned_matrix)


@reduction(
    SLogDet,
    where=lambda a: is_directly_solvable(a),
    proof="Structax.SemiseparableMIMO.block_determinant",
)
def slogdet_block_semiseparable(a: BlockSemiseparable) -> tuple[Array, Array]:
    """Multiply determinant phases and sum log magnitudes of the diagonal blocks."""
    from ...ir import require

    d = _oriented_entries(a, block_diagonal(a, working_dtype(a.dtype), _planned_matrix))
    sign, log, valid = mimo_block_slogdet(d)
    return guard(k.prod(sign), require(valid)), guard(k.sum(log), require(valid))


@reduction(
    Query,
    where=lambda q: (
        q.offset == 0
        and isinstance(q.operator, BlockSemiseparable)
        and is_directly_solvable(q.operator)
    ),
    proof="Structax.SemiseparableMIMO.block_diagonal",
)
def diagonal_block_semiseparable(query: DiagonalEntries) -> Array:
    """Flatten the scalar diagonals of the diagonal blocks in time order."""
    a = query.operator
    d = _oriented_entries(a, block_diagonal(a, a.dtype, _planned_matrix))
    return k.reshape(k.map(lambda x: k.diagonal(x), d, count=d.shape[0]), shape=(a.shape[0],))


@reduction(
    Query,
    where=lambda q: (
        q.offset == 0
        and isinstance(q.operator, Inverse)
        and isinstance(q.operator.operand, BlockSemiseparable)
        and is_directly_solvable(q.operator.operand)
    ),
    proof="Structax.SemiseparableMIMO.block_inverse_diagonal",
)
def diagonal_inv_block_semiseparable(query: DiagonalEntries) -> Array:
    """Only inverses of diagonal blocks contribute to the main inverse diagonal."""
    from ...ir import require

    a = query.operator.operand
    dtype = working_dtype(a.dtype)
    d = block_diagonal(a, dtype, _planned_matrix)
    n, p, _ = d.shape
    unit = k.one_hot(k.arange(d, n=p), n=p, dtype=dtype)
    rhs = k.broadcast_to(unit, shape=(n, p, p))
    solved, valid = mimo_block_solve(d, rhs)
    values = _oriented_entries(
        a, k.reshape(k.map(lambda x: k.diagonal(x), solved, count=n), shape=(a.shape[0],))
    )
    return guard(values, require(valid))


rules += (
    apply_block_semiseparable,
    solve_block_semiseparable,
    slogdet_block_semiseparable,
    diagonal_block_semiseparable,
    diagonal_inv_block_semiseparable,
)


@reduction(
    Apply,
    batchable=True,
    where=lambda a: (
        _is_triangle_inverse(a)
        and not _has_chunks(a.operand)
        and not isinstance(a.operand.transitions, DiagonalLowRank)
    ),
    proof="Structax.SemiseparableMIMO.inverse_recurrence",
)
def solve_semiseparable_parallel(a: Inverse, vector: Array) -> Array:
    """Use associative feedback transitions for a logarithmic-depth triangular solve."""
    from .algorithms import parallel_triangle

    return parallel_triangle(a.operand, vector)


rules += (solve_semiseparable_parallel,)


@reduction(
    LogDet,
    when=(hermitian, positive_definite),
    where=lambda a: is_directly_solvable(a),
    proof="Structax.SemiseparableMIMO.block_logdet",
)
def logdet_block_semiseparable(a: BlockSemiseparable) -> Array:
    """A positive block triangle has positive diagonal blocks."""
    d = block_diagonal(a, working_dtype(a.dtype), _planned_matrix)

    def block_log(block):
        root = k.cholesky(block)
        pivots = k.real(k.diagonal(root))
        valid = k.all(k.isfinite(root)) & k.all(pivots > 0)
        return 2 * k.sum(k.log(pivots)), valid

    values, valid = k.map(block_log, d, count=d.shape[0])
    return guard(k.sum(values), verify_promise(positive_definite, a, k.all(valid)))


rules += (logdet_block_semiseparable,)


rules += (factor_semiseparable_general, solve_semiseparable_qr, slogdet_semiseparable_qr)


@reduction(
    Apply,
    batchable=False,
    where=lambda a: (
        isinstance(a.transitions, DiagonalLowRank)
        or isinstance(getattr(a, "upper_transitions", None), DiagonalLowRank)
    ),
    proof="Structax.SemiseparableMIMO.ut_chunk_transition",
    reference=WY,
)
def apply_semiseparable_structured(
    a: Semiseparable | SemiseparableTriangular, vector: Array
) -> Array:
    """Apply diagonal-minus-low-rank transitions by compact block elimination."""
    return a.matvec(vector)


rules += (apply_semiseparable_structured,)


def _kronecker_rows(left, right):
    return k.reshape(
        left[:, :, None] * right[:, None, :],
        shape=(left.shape[0], left.shape[1] * right.shape[1]),
    )


def _hadamard_sides(left, right, n, dtype):
    from .algorithms import _full_steps

    u, v, t = left
    p, q, z = right
    if _diagonal_steps(t) and _diagonal_steps(z):
        t = k.ones((max(0, n - 1), u.shape[1]), dtype=dtype, like=u) if t is None else t
        z = k.ones((max(0, n - 1), p.shape[1]), dtype=dtype, like=p) if z is None else z
        steps = _kronecker_rows(t, z)
    else:
        t = _full_steps(t, n, u.shape[1], u, dtype)
        z = _full_steps(z, n, p.shape[1], p, dtype)
        rank = u.shape[1] * p.shape[1]
        steps = k.reshape(
            t[:, :, None, :, None] * z[:, None, :, None, :],
            shape=(max(0, n - 1), rank, rank),
        )
    return _kronecker_rows(u, p), _kronecker_rows(v, q), steps


def _semiseparable_hadamard(a):
    return isinstance(a._entrywise_operands[0], Semiseparable) and isinstance(
        a._entrywise_operands[1], Semiseparable
    )


@rewrite(
    where=lambda a: bool(a._entrywise_operands) and (_semiseparable_hadamard(a)),
    proof="Structax.SemiseparableMIMO.hadamard_generators",
)
def hadamard_semiseparable(a: TensorNetwork):
    """Kronecker generator spaces multiply corresponding matrix entries."""
    left, right = a._entrywise_operands
    sides = [x._sides()[::-1] if _transposed(x) else x._sides() for x in (left, right)]
    lower, upper = (_hadamard_sides(x, y, a.shape[0], a.dtype) for x, y in zip(*sides, strict=True))
    yield Semiseparable(
        _diagonal(left) * _diagonal(right), *lower, *upper, properties=properties_of(a)
    )


def _selected_semiseparable(a):
    if len(a.factors) != 3:
        return False
    left, middle, right = a.factors
    return (
        isinstance(left, Selection)
        and isinstance(right, Selection)
        and isinstance(middle, Semiseparable)
        and left.distinct
        and left.orientation in ("plain", "conjugate")
        and right.orientation in ("transpose", "adjoint")
        and left.same_picks(right)
    )


@rewrite(where=_selected_semiseparable, proof="Structax.SemiseparableMIMO.subsequence_contraction")
def select_semiseparable(a: Product):
    """Contract transition intervals between strictly ascending selected coordinates."""
    from ...ir import require
    from ...result import Status
    from .algorithms import contract_subsequence

    selection, source, _ = a.factors
    indices = selection.checked_indices()
    valid = require(k.all(indices[1:] > indices[:-1]), otherwise=Status.VIOLATED)
    sides = source._sides()[::-1] if _transposed(source) else source._sides()
    contracted = []
    for reverse, (u, v, t) in enumerate(sides):
        contracted.append(
            (
                guard(k.gather(u, indices), valid),
                k.gather(v, indices),
                contract_subsequence(
                    t, indices, source.shape[0], u.shape[1], u, source.dtype, reverse=bool(reverse)
                ),
            )
        )
    yield Semiseparable(
        guard(k.gather(_diagonal(source), indices), valid),
        *contracted[0],
        *contracted[1],
        properties=properties_of(a),
    )


@reduction(
    LogDet,
    when=(hermitian, positive_definite),
    where=lambda a: (
        not isinstance(a.transitions, DiagonalLowRank)
        and not isinstance(a.upper_transitions, DiagonalLowRank)
    ),
    proof="Structax.SemiseparableMIMO.logdet_pivots",
    reference=_CELERITE,
)
def logdet_semiseparable(a: Semiseparable) -> Array:
    """Sum the logarithms of Schur pivots, retaining the original generators."""
    root, _, _, _, valid = cholesky_generators(a)
    for name in ("diagonal", "u", "v", "transitions", "upper_u", "upper_v", "upper_transitions"):
        array = getattr(a, name)
        if array is not None:
            hold(name, array)
    return guard(2 * k.sum(k.log(root)), verify_promise(positive_definite, a, valid))


@derivative(
    LogDet,
    specializes=logdet_pullback,
    producers=(logdet_semiseparable,),
    where=lambda q: (
        isinstance(q.operator, Semiseparable)
        and not isinstance(q.operator.transitions, DiagonalLowRank)
        and not isinstance(q.operator.upper_transitions, DiagonalLowRank)
    ),
    proof="Structax.SemiseparableMIMO.logdet_derivative",
    reference=_CELERITE,
)
def logdet_semiseparable_pullback(
    query: LogDet, value: Array, cotangent: Array, *, held
) -> Pullback:
    """Pair generator variations with two linear-time Schur/adjoint sweeps."""
    from .algorithms import logdet_generator_gradients, logdet_two_sided_gradients

    names = ("diagonal", "u", "v", "transitions")
    if "upper_u" in held:
        names += ("upper_u", "upper_v", "upper_transitions")
    original = Semiseparable(*(held.get(name) for name in names))
    gradients = (
        logdet_generator_gradients(original)
        if original.upper_u is None
        else logdet_two_sided_gradients(original)
    )

    def scalar(operator):
        arrays = tuple(getattr(operator, name) for name in names)
        return cotangent * sum(
            k.real(k.sum(k.conj(g) * x))
            for g, x in zip(gradients, arrays, strict=True)
            if g is not None
        )

    return Pullback({}, scalar)


rules += (
    hadamard_semiseparable,
    select_semiseparable,
    logdet_semiseparable,
    logdet_semiseparable_pullback,
)


def _triangular_determinant_variation(a):
    """A triangular determinant varies only through its scalar pivots."""
    pivots = _cast(_diagonal(a), working_dtype(a.dtype))
    return lambda operator: k.sum(_diagonal(operator) / pivots)


@derivative(
    LogDet,
    specializes=logdet_pullback,
    where=lambda q: isinstance(q.operator, SemiseparableTriangular) and q.method is None,
    proof="Structax.BlockBandedDeriv.triangular_logdet",
)
def logdet_semiseparable_triangular_pullback(query, value, cotangent, *, original):
    """Contract the determinant variation on the stored diagonal."""
    variation = _triangular_determinant_variation(original.operator)
    return Pullback({}, lambda operator: cotangent * k.real(variation(operator)))


@tangent(
    LogDet,
    specializes=logdet_tangent,
    where=lambda q: isinstance(q.operator, SemiseparableTriangular) and q.method is None,
    proof="Structax.BlockBandedDeriv.triangular_logdet",
)
def logdet_semiseparable_triangular_tangent(query, value, d, *, original):
    """Contract the determinant variation on the stored diagonal."""
    variation = _triangular_determinant_variation(original.operator)
    change = d(lambda q: variation(q.operator))
    return k.real(change)


@derivative(
    LogAbsDet,
    specializes=logabsdet_pullback,
    where=lambda q: isinstance(q.operator, SemiseparableTriangular) and q.method is None,
    proof="Structax.BlockBandedDeriv.triangular_slogdet",
)
def logabsdet_semiseparable_triangular_pullback(query, value, cotangent, *, original):
    """Contract the determinant variation on the stored diagonal."""
    variation = _triangular_determinant_variation(original.operator)
    return Pullback({}, lambda operator: cotangent * k.real(variation(operator)))


@tangent(
    LogAbsDet,
    specializes=logabsdet_tangent,
    where=lambda q: isinstance(q.operator, SemiseparableTriangular) and q.method is None,
    proof="Structax.BlockBandedDeriv.triangular_slogdet",
)
def logabsdet_semiseparable_triangular_tangent(query, value, d, *, original):
    """Contract the determinant variation on the stored diagonal."""
    variation = _triangular_determinant_variation(original.operator)
    change = d(lambda q: variation(q.operator))
    return k.real(change)


@derivative(
    SLogDet,
    specializes=slogdet_pullback,
    where=lambda q: isinstance(q.operator, SemiseparableTriangular) and q.method is None,
    proof="Structax.BlockBandedDeriv.triangular_slogdet",
)
def slogdet_semiseparable_triangular_pullback(query, value, cotangent, *, original):
    """Contract the determinant variation on the stored diagonal."""
    variation = _triangular_determinant_variation(original.operator)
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
    where=lambda q: isinstance(q.operator, SemiseparableTriangular) and q.method is None,
    proof="Structax.BlockBandedDeriv.triangular_slogdet",
)
def slogdet_semiseparable_triangular_tangent(query, value, d, *, original):
    """Contract the determinant variation on the stored diagonal."""
    variation = _triangular_determinant_variation(original.operator)
    change = d(lambda q: variation(q.operator))
    phase, _ = value
    turn = 1j * phase * k.imag(change) if phase.dtype.kind == "c" else phase * 0
    return turn, k.real(change)


rules += (
    logdet_semiseparable_triangular_pullback,
    logdet_semiseparable_triangular_tangent,
    logabsdet_semiseparable_triangular_pullback,
    logabsdet_semiseparable_triangular_tangent,
    slogdet_semiseparable_triangular_pullback,
    slogdet_semiseparable_triangular_tangent,
)


def _boundary_response(a, vector, state, *, adjoint=False):
    kind, n, r, p, q = recurrence_layout(a)
    dtype = working_dtype(a.dtype, canonical_dtype(vector), canonical_dtype(state))
    vector, state = _cast(vector, dtype), _cast(state, dtype)
    if kind == "scalar":
        c, b, transitions = a._stored()
        b, c, diagonal = (_cast(x, dtype) for x in (b, c, a.diagonal_entries()))
        b, c, diagonal = b[:, :, None], c[:, None, :], diagonal[:, None, None]
        transition = _cast(transitions, dtype)
        first = _cast(a.initial_transition, dtype)
        if a.inverse_bands is not None:
            first = k.ones((1, 1), dtype=dtype, like=vector)
        if transition is None:
            transition = k.ones((n, r), dtype=dtype, like=vector)
        elif int(n):
            if isinstance(transition, DiagonalLowRank):
                transition = DiagonalLowRank(
                    *(k.concatenate((x, y)) for x, y in zip(first, transition, strict=True))
                )
            else:
                transition = k.concatenate((first, transition))
    elif kind == "block":
        transition, b, c, diagonal = block_parameters(a, dtype, _planned_action)
    else:
        b, c = _cast(a.b, dtype), _cast(a.c, dtype)
        diagonal = k.sum(c * b) + (0 if a.d is None else _cast(a.d, dtype))
        b = k.broadcast_to(b[None, :, None], shape=(n, r, p))
        c = k.broadcast_to(c[None, None, :], shape=(n, q, r))
        diagonal = k.broadcast_to(diagonal, shape=(n, q, p))

        def transition(h, *, adjoint):
            return ask(Apply(operator=a.transition.H if adjoint else a.transition, vector=h))

    return boundary_scan(
        transition,
        b,
        c,
        diagonal,
        vector,
        state,
        complete_diagonal=kind != "block",
        adjoint=adjoint,
    )


def _has_boundary_storage(a):
    try:
        recurrence_layout(a)
    except (TypeError, ValueError):
        return False
    return True


@reduction(
    StateResponse,
    where=_has_boundary_storage,
    batchable=False,
    proof="Structax.PhiDeriv.boundary_append",
)
def recurrence_response(a: Operator, vector: Array, initial_state: Array):
    """Read the outputs and terminal boundary from the same affine state scan."""
    return _boundary_response(a, vector, initial_state)


@tangent(StateResponse, proof="Structax.PhiDeriv.boundary_derivative")
def recurrence_response_tangent(query, value, d):
    """Vary the complete recurrence, including its initial and terminal boundaries."""
    rows = value[0].shape[0]

    def packed(q):
        output, terminal = _boundary_response(q.operator, q.vector, q.initial_state)
        return k.concatenate((output, terminal))

    change = d(packed)
    return change[:rows], change[rows:]


@derivative(StateResponse, proof="Structax.PhiDeriv.boundary_derivative")
def recurrence_response_pullback(query, value, cotangent, *, original):
    """Reverse the boundary recurrence and contract the operator variation."""
    output_bar, terminal_bar = cotangent
    vector_bar, initial_bar = _boundary_response(
        original.operator, output_bar, terminal_bar, adjoint=True
    )

    def scalar(a):
        output, terminal = _boundary_response(a, query.vector, query.initial_state)
        return k.real(k.sum(k.conj(output_bar) * output) + k.sum(k.conj(terminal_bar) * terminal))

    return Pullback({"vector": vector_bar, "initial_state": initial_bar}, scalar)


rules += (recurrence_response, recurrence_response_tangent, recurrence_response_pullback)
