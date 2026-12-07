"""Selection closures, thin factorizations and scaled operator norms."""

from dataclasses import replace
from math import prod
from typing import Any

from .. import checks
from .. import kernels as k
from ..answers import Status
from ..block_banded import BlockBanded
from ..errors import Unsupported
from ..ir import ask, check, guard, verify
from ..methods import QRCholesky
from ..operators import (
    Banded,
    Block,
    BlockDiagonal,
    Circulant,
    Dense,
    Diagonal,
    Fourier,
    Identity,
    Kronecker,
    Operator,
    Permutation,
    Product,
    Selection,
    Sum,
    Toeplitz,
    Triangular,
    Zero,
    block,
    block_diag,
    dense,
    diag,
    identity,
    orthonormal,
    product,
    same,
    triangular,
)
from ..properties import (
    full_column_rank,
    hermitian,
    invertible,
    positive_definite,
    positive_semidefinite,
    symmetric,
)
from ..queries import (
    LeastSquares,
    Norm,
    Query,
    Root,
    Sample,
    apply,
    diagonal,
    lstsq,
    matrix,
    norm,
    solve,
    svdvals,
    trace,
    working_precision,
)
from ..semiseparable import Semiseparable
from ..sparse_direct.analysis import StaticSparse, stored_values
from . import shapes
from .core import Pullback, derivative, factorization, properties_of, reduction, rewrite, tangent
from .spectral import singular_parts

PROOF = "Structax.SelectionLowRank."
MATRIX_COMPUTATIONS = (
    "Golub & Van Loan, Matrix Computations, 4th ed., Johns Hopkins University Press 2013, "
    "https://doi.org/10.56021/9781421407944"
)


def _principal(a):
    if len(a.factors) != 3:
        return False
    left, _, right = a.factors
    return (
        isinstance(left, Selection)
        and left.orientation in ("plain", "conjugate")
        and same(left.H, right)
    )


@rewrite(proof=PROOF + "select_distributes")
def select_distributes(a: Product):
    """Selection distributes over weighted sums on either side."""
    if not any(isinstance(p, Selection) for p in (a.factors[0], a.factors[-1])):
        return
    for i, part in enumerate(a.factors):
        if isinstance(part, Sum):
            yield Sum(
                part.weights,
                tuple(product(*a.factors[:i], term, *a.factors[i + 1 :]) for term in part.terms),
            )
            return


@factorization(
    shapes.diagonal,
    where=lambda a: _principal(a) and a.factors[0].distinct and isinstance(a.factors[1], Diagonal),
    proof=PROOF + "select_diagonal",
)
def select_diagonal(a: Product) -> Operator:
    """Distinct principal selection of a diagonal is the selected diagonal."""
    left, middle, _ = a.factors
    return diag(
        k.gather(middle.oriented(middle.checked_values()), left.checked_indices()), *a.properties
    )


def _slice(a):
    return (
        _principal(a)
        and a.factors[0].interval is not None
        and isinstance(a.factors[1], (Banded, Toeplitz, BlockBanded, Semiseparable))
    )


@factorization(shapes.leaf, where=_slice, proof=PROOF + "slice_entries")
def select_contiguous(a: Product) -> Operator:
    """A contiguous principal submatrix retains its bands or displacement generators."""
    left, middle, _ = a.factors
    middle = replace(
        middle,
        properties=middle.properties
        & frozenset({hermitian, symmetric, positive_definite, positive_semidefinite}),
    )
    valid = left.index_status()
    start, stop = left.interval
    size = stop - start

    def sliced(x, lo=start, hi=stop):
        return None if x is None else guard(x[lo:hi], valid)

    if isinstance(middle, Toeplitz):
        return replace(
            middle, column=sliced(middle.column, 0, size), row=sliced(middle.row, 0, size), n=size
        )
    if isinstance(middle, Banded):
        pairs = [
            (offset, sliced(band, start, stop - abs(offset)))
            for offset, band in zip(middle.offsets, middle.bands, strict=True)
            if abs(offset) < size
        ]
        if not pairs:
            return diag(guard(k.zeros((size,), dtype=middle.dtype), valid))
        offsets, bands = zip(*pairs, strict=True)
        return replace(middle, offsets=offsets, bands=bands)
    if isinstance(middle, BlockBanded):
        p, q = map(int, middle.bands[0].shape[1:])
        if p != q or start % p or stop % p:
            raise Unsupported("block-banded slices must align with square block boundaries")
        lo, hi = start // p, stop // p
        pairs = [
            (offset, sliced(band, lo, hi - abs(offset)))
            for offset, band in zip(middle.offsets, middle.bands, strict=True)
            if abs(offset) < hi - lo
        ]
        if not pairs:
            return diag(guard(k.zeros((size,), dtype=middle.dtype), valid))
        offsets, bands = zip(*pairs, strict=True)
        return replace(middle, bands=bands, offsets=offsets, blocks=(hi - lo, hi - lo))
    return replace(
        middle,
        diagonal=sliced(middle.diagonal),
        u=sliced(middle.u),
        v=sliced(middle.v),
        transitions=sliced(middle.transitions, start, max(start, stop - 1)),
        upper_u=sliced(middle.upper_u),
        upper_v=sliced(middle.upper_v),
        upper_transitions=sliced(middle.upper_transitions, start, max(start, stop - 1)),
    )


@reduction(
    Query,
    forms=lambda a: (shapes.Request(a, shapes.leaf),),
    where=lambda q: isinstance(q.operator, Product) and _slice(q.operator),
    proof=PROOF + "slice_entries",
)
def query_selected_leaf(query: Query, forms: Any):
    """Queries on a contiguous submatrix use the extracted structured leaf."""
    return ask(replace(query, operator=forms[0]))


def _thin_parts(a):
    if not isinstance(a, Product):
        return None
    dimensions = [int(p.shape[1]) for p in a.factors[:-1]]
    rank = min(dimensions)
    if rank >= min(map(int, a.shape)):
        return None
    cut = dimensions.index(rank) + 1
    return product(*a.factors[:cut]), product(*a.factors[cut:])


lowrank = shapes.Shape("low-rank", _thin_parts, part_names=("left factor", "right factor"))


def _thin_requests(a):
    left, right = _thin_parts(a)
    return shapes.Request(left, shapes.dense), shapes.Request(right.H, shapes.dense)


@factorization(
    shapes.isometric,
    where=lambda a: _thin_parts(a) is not None,
    forms=_thin_requests,
    proof=PROOF + "thin_svd",
    reference=MATRIX_COMPUTATIONS + ", §5.2 and §8.6",
)
def thin_lowrank_svd(a: Product, forms: Any) -> Operator:
    """Thin QR of the two factors and SVD of their small core give U Σ Vᴴ."""
    left, right = (p.oriented(p.matrix) for p in forms)
    q, r = k.qr(left)
    p, s = k.qr(right)
    u, values, vh = k.svd(ask(matrix(dense(r) @ dense(s).H)))
    valid = check(k.all(k.isfinite(values)))
    return (
        orthonormal(k.matmul(q, u))
        @ diag(guard(values, valid))
        @ orthonormal(k.matmul(p, k.conj(k.transpose(vh)))).H
    )


@factorization(
    lowrank,
    where=lambda a: _thin_parts(a) is not None and any(isinstance(p, Selection) for p in a.factors),
    forms=_thin_requests,
    proof=PROOF + "select_lowrank",
)
def select_lowrank(a: Product, forms: Any) -> Operator:
    """R U C Vᴴ Sᴴ = (R U) C (S V)ᴴ; only thin selected factors are stored."""
    return forms[0] @ forms[1].H


@factorization(
    lowrank,
    where=lambda a: (
        len(a.terms) > 1
        and all(_thin_parts(p) is not None for p in a.terms)
        and sum(_thin_parts(p)[0].shape[1] for p in a.terms) < min(a.shape)
    ),
    proof=PROOF + "concat_lowrank",
)
def concat_lowrank(a: Sum):
    """Concatenate low-rank factors and place their weighted cores on a block diagonal."""
    parts = [_thin_parts(p) for p in a.terms]
    left = block((tuple(u for u, _ in parts),))
    core = block_diag(
        *(identity(u.shape[1], a.dtype) * w for (u, _), w in zip(parts, a.weights, strict=True))
    )
    right = block(tuple((v,) for _, v in parts))
    return left @ core @ right


def _psd_parts(a):
    parts = shapes.congruent_product(a)
    if parts is None:
        return None
    basis, middle = parts
    if not isinstance(middle, Diagonal) or positive_semidefinite not in properties_of(middle):
        return None
    return basis, middle


def _psd_sqrt(middle):
    values = middle.oriented(middle.values)
    real = k.real(values)
    valid = verify(
        positive_semidefinite,
        middle,
        k.all((real >= 0) & k.eq(k.imag(values), 0) & k.isfinite(real)),
    )
    # No sqrt derivative at zero is evaluated, even when a sampling map is varied.
    return guard(k.where(real > 0, k.sqrt(k.where(real > 0, real, 1)), 0), valid)


psd_factor = shapes.Shape(
    "PSD factor", lambda a: (shapes.gram_factor(a),) if shapes.gram_factor(a) is not None else None
)


@factorization(
    psd_factor,
    where=lambda a: _psd_parts(a) is not None,
    proof=PROOF + "psd_diagonal",
)
def contract_psd_diagonal(a: Product) -> Operator:
    """B diag(w) Bᴴ = (B diag(√w)) (B diag(√w))ᴴ for w ≥ 0, including zeros."""
    basis, middle = _psd_parts(a)
    factor = basis @ diag(_psd_sqrt(middle))
    return factor @ factor.H


def _ridge(a):
    return (
        len(a.rows) == 2
        and all(len(row) == 1 for row in a.rows)
        and shapes.diagonal_expression(a.rows[1][0])
    )


@reduction(LeastSquares, where=_ridge, proof=PROOF + "ridge_normal")
def lstsq_ridge(a: Block, vector: Any, rtol: float | None, rank: int | None) -> Any:
    """A vertical diagonal penalty contributes Dᴴ D to the normal equations."""
    if rtol is not None or rank is not None:
        raise Unsupported("a global spectral cutoff requires the singular values of the design")
    upper, lower = a.rows[0][0], a.rows[1][0]
    cut = upper.shape[0]
    rhs = ask(apply(upper.H, vector[:cut])) + ask(apply(lower.H, vector[cut:]))
    return ask(solve(upper.H @ upper + lower.H @ lower, rhs))


@reduction(
    LeastSquares,
    where=lambda a: (
        isinstance(a.factors[-1], Diagonal)
        and invertible in properties_of(a.factors[-1])
        and full_column_rank in properties_of(product(*a.factors[:-1]))
    ),
    proof=PROOF + "scaled_lstsq",
)
def lstsq_right_diagonal(a: Product, vector: Any, rtol: float | None, rank: int | None) -> Any:
    """For a full-column-rank A and invertible D, (A D)⁺ b = D⁻¹ A⁺ b."""
    if rtol is not None or rank is not None:
        raise Unsupported("a diagonal scaling does not preserve a singular-value cutoff")
    return ask(solve(a.factors[-1], ask(lstsq(product(*a.factors[:-1]), vector))))


def _root_weight(weight):
    if type(weight) in (int, float, complex):
        return weight.imag == 0 and 0 < weight.real < float("inf")
    return hasattr(weight, "shape") and weight.shape == ()


def _sqrt_weight(weight):
    if type(weight) in (int, float, complex):
        return weight.real**0.5
    real = k.real(weight)
    valid = check(
        k.isfinite(real) & (real > 0) & k.eq(k.imag(weight), 0), otherwise=int(Status.VIOLATED)
    )
    return guard(k.sqrt(k.where(real > 0, real, 1)), valid)


def _qr_parts(a):
    if len(a.terms) != 2:
        return None
    for i in range(2):
        base, update = a.terms[i], a.terms[1 - i]
        if not isinstance(base, (Diagonal, Identity)) or not all(
            _root_weight(w) for w in a.weights
        ):
            continue
        parts = shapes.congruent_product(update)
        if parts is not None:
            basis, core = parts
            if (
                isinstance(core, Identity)
                or (isinstance(core, Diagonal) and positive_semidefinite in properties_of(core))
                or positive_definite in properties_of(core)
            ):
                return base, basis, core, a.weights[i], a.weights[1 - i]
    return None


qr_root = shapes.Shape("QR root", shapes.root.parts, part_names=("square root",))


def _qr_requests(a, **_):
    base, basis, core, _, _ = _qr_parts(a)
    # Asking for the diagonal as dense accounts for the n² square output/storage limit.
    requests = (shapes.Request(base, shapes.dense), shapes.Request(basis, shapes.dense))
    if not isinstance(core, (Diagonal, Identity)):
        requests += (shapes.Request(core, shapes.root),)
    return requests


@factorization(
    qr_root,
    where=lambda a: _qr_parts(a) is not None,
    forms=_qr_requests,
    proof=PROOF + "qr_root",
    reference=MATRIX_COMPUTATIONS + ", §5.2",
)
def qr_lowrank_root(a: Sum, forms: Any) -> Operator:
    """QR of [√C Uᴴ; √D] gives A = Rᴴ R without forming the updated Gram matrix."""
    base, _, core, wd, wu = _qr_parts(a)
    entries = ask(diagonal(base))
    values = k.real(entries)
    valid = verify(
        positive_semidefinite,
        base,
        k.all((values >= 0) & k.isfinite(values) & k.eq(k.imag(entries), 0)),
    )
    if positive_definite in properties_of(base):
        valid = k.maximum(valid, verify(positive_definite, base, k.all(values > 0)))
    roots = k.where(values > 0, k.sqrt(k.where(values > 0, values, 1)), 0)
    diagonal_root = (_sqrt_weight(wd) * guard(roots, valid))[:, None] * k.eye(
        n=base.shape[0], dtype=working_precision(a)
    )
    basis = forms[1].oriented(forms[1].matrix)
    upper = k.conj(k.transpose(basis)) * _sqrt_weight(wu)
    if isinstance(core, Diagonal):
        upper = _psd_sqrt(core)[:, None] * upper
    elif not isinstance(core, Identity):
        upper = ask(apply(shapes.root.parts(forms[2])[0].H, upper))
    _, r = k.qr(k.concatenate((upper, diagonal_root)))
    pivots = k.diagonal(r)
    magnitude = k.abs(pivots)
    valid = check(k.all(k.isfinite(r)) & k.all(magnitude > 0))
    phase = pivots / k.where(magnitude > 0, magnitude, 1)
    r = guard(k.conj(phase)[:, None] * r, valid)
    factor = triangular(r, lower=False).H
    return factor @ factor.H


@reduction(Root, forms=lambda a: (shapes.Request(a, shapes.root),), proof=PROOF + "root_read")
def root_from_form(a: Operator, forms: Any) -> Any:
    """Read the square factor of A = S Sᴴ."""
    return ask(matrix(shapes.root.parts(forms[0])[0]))


@reduction(
    Root,
    method=QRCholesky,
    forms=lambda a: (shapes.Request(a, qr_root),),
    proof=PROOF + "root_read",
    reference=MATRIX_COMPUTATIONS + ", §5.2",
)
def root_qr(a: Operator, forms: Any, method: QRCholesky) -> Any:
    """Explicit QRCholesky selects the stacked-root QR factorization."""
    return ask(matrix(shapes.root.parts(forms[0])[0]))


def _length(values):
    flat = k.reshape(values, shape=(prod(values.shape),))
    if flat.dtype.kind in "iu":
        flat = k.astype(flat, dtype="real")
    return checks.column_norm(flat)


def _lengths(values):
    return _length(k.concatenate(tuple(x[None] for x in values)))


@reduction(Norm, proof=PROOF + "frobenius_entries")
def norm_stored(
    a: Dense | Diagonal | Triangular | Banded | BlockBanded | StaticSparse | Toeplitz | Circulant,
    ord: str | int,
) -> Any:
    """The Frobenius norm sums the squared magnitudes of actual entries with multiplicity."""
    if ord != "fro":
        raise Unsupported("stored-entry reduction computes the Frobenius norm")
    if isinstance(a, Dense):
        return _length(a.matrix)
    if isinstance(a, Diagonal):
        return _length(a.checked_values())
    if isinstance(a, Triangular):
        return _length(a.entries())
    if isinstance(a, StaticSparse):
        return _length(stored_values(a, dtype=working_precision(a)))
    if isinstance(a, (Banded, BlockBanded)):
        return _lengths(tuple(_length(band) for band in a.bands))
    if isinstance(a, Circulant):
        return _length(a.column) * int(a.shape[0]) ** 0.5
    n = int(a.n)
    upper = k.conj(a.column) if a.row is None else a.row
    dtype = Norm(operator=a).result(frozenset())[1]

    def weighted(entries, offset):
        positions = k.astype(k.arange(entries, n=entries.shape[0]), dtype=dtype) + offset
        return entries * k.sqrt(n - positions)

    return _length(k.concatenate((weighted(a.column, 0), weighted(upper[1:], 1))))


@reduction(Norm, proof=PROOF + "frobenius_isometry")
def norm_isometry(a: Permutation | Selection | Identity | Fourier | Zero, ord: str | int) -> Any:
    """The Frobenius norm of a selection is √k and that of a unitary is √n."""
    if ord != "fro":
        raise Unsupported("entry counts compute the Frobenius norm")
    valid = None
    if isinstance(a, Selection):
        valid = a.index_status()
    elif isinstance(a, Permutation):
        ordered = k.sort(a.indices)
        valid = check(
            k.all(k.eq(ordered, k.arange(ordered, n=a.shape[0]))), otherwise=int(Status.VIOLATED)
        )
    count = (
        0
        if isinstance(a, Zero)
        else (a.indices.shape[0] if isinstance(a, Selection) else a.shape[0])
    )
    value = k.constant(value=float(count) ** 0.5, dtype=Norm(operator=a).result(frozenset())[1])
    return value if valid is None else guard(value, valid)


@reduction(Norm, proof=PROOF + "frobenius_blocks")
def norm_blocks(a: Block | BlockDiagonal, ord: str | int) -> Any:
    """Disjoint blocks contribute disjoint entries to the Frobenius sum of squares."""
    if ord != "fro":
        raise Unsupported("block sums compute the Frobenius norm")
    parts = a.blocks if isinstance(a, BlockDiagonal) else tuple(p for row in a.rows for p in row)
    return _lengths(tuple(ask(norm(p)) for p in parts))


@reduction(Norm, proof=PROOF + "frobenius_scale")
def norm_scaled(a: Sum, ord: str | int) -> Any:
    """The norm of w A is |w| times the norm of A."""
    if ord != "fro" or len(a.terms) != 1:
        raise Unsupported("scaling reduction serves the Frobenius norm")
    weight = a.weights[0]
    magnitude = abs(weight) if isinstance(weight, (int, float, complex)) else k.abs(weight)
    return magnitude * ask(norm(a.terms[0], ord=ord))


@reduction(
    Norm,
    forms=lambda a: (shapes.Request(a, shapes.isometric),),
    where=lambda a: _thin_parts(a) is not None or isinstance(a, Sum) and concat_lowrank.where(a),
    proof=PROOF + "frobenius_singular",
)
def norm_singular(a: Operator, forms: Any, ord: str | int) -> Any:
    """Isometric factors preserve the Frobenius norm; the largest singular value is the 2-norm."""
    if ord != "fro":
        raise Unsupported("spectral norms use the leading singular-value query")
    _, values, _ = singular_parts(forms[0])
    return _length(values)


@reduction(
    Norm,
    forms=lambda a: (shapes.Request(a, shapes.dense),),
    where=lambda a: (
        not isinstance(
            a,
            (
                Dense,
                Diagonal,
                Triangular,
                Banded,
                BlockBanded,
                StaticSparse,
                Toeplitz,
                Circulant,
                Permutation,
                Selection,
                Identity,
                Fourier,
                Zero,
                Block,
                BlockDiagonal,
                Kronecker,
            ),
        )
        and not (isinstance(a, Sum) and len(a.terms) == 1)
    ),
    proof=PROOF + "frobenius_entries",
)
def norm_fallback(a: Operator, forms: Any, ord: str | int) -> Any:
    """Form a matrix within Limits.form, then compute its norm with safe scaling."""
    if ord != "fro":
        raise Unsupported("spectral norms use the leading singular-value query")
    return _length(forms[0].matrix)


@reduction(Norm, proof=PROOF + "frobenius_kron")
def norm_kronecker(a: Kronecker, ord: str | int) -> Any:
    """Frobenius norms multiply over a Kronecker product, with binary rescaling."""
    if ord != "fro":
        raise Unsupported("spectral norms use the leading singular-value query")
    values = [ask(norm(p, ord=ord)) for p in a.factors]
    fraction, exponent = k.frexp(values[0])
    for value in values[1:]:
        part, power = k.frexp(value)
        fraction, shift = k.frexp(fraction * part)
        exponent = exponent + power + shift
    return k.ldexp(fraction, exponent)


@reduction(
    Sample,
    where=lambda a: _psd_parts(a) is not None,
    forms=lambda a: (shapes.Request(a, psd_factor),),
    proof=PROOF + "psd_diagonal",
)
def sample_psd_contraction(a: Product, forms: Any, key: Any, count: int | None) -> Any:
    """A checked PSD diagonal contraction samples through its safely scaled thin factor."""
    if key is None:
        raise Unsupported("a sample needs a random key")
    basis = psd_factor.parts(forms[0])[0]
    shape = (basis.shape[1],) if count is None else (basis.shape[1], count)
    return ask(apply(basis, k.normal(key, shape=shape, dtype=working_precision(a))))


@reduction(
    Sample,
    when=positive_semidefinite,
    where=lambda a: positive_definite not in properties_of(a),
    proof=PROOF + "psd_diagonal",
)
def sample_psd_diagonal(a: Diagonal, key: Any, count: int | None) -> Any:
    """A PSD diagonal samples with a safe square root, including exact zero variances."""
    if key is None:
        raise Unsupported("a sample needs a random key")
    values = _psd_sqrt(a)
    shape = (a.shape[0],) if count is None else (a.shape[0], count)
    draws = k.normal(key, shape=shape, dtype=working_precision(a))
    return (values if count is None else values[:, None]) * draws


def _normalized(a, value):
    denominator = k.where(value > 0, value, 1)
    if isinstance(a, Dense):
        return replace(a, matrix=a.matrix / denominator)
    if isinstance(a, Diagonal):
        return replace(a, values=a.values / denominator)
    return a * (1 / denominator)


@derivative(Norm, where=lambda q: q.ord == "fro", proof=PROOF + "frobenius_differential")
def norm_pullback(query: Norm, value: Any, cotangent: Any) -> Pullback:
    """d‖A‖F = Re tr((A/‖A‖F)ᴴ dA), with no differentiation of a factorization."""
    valid = check(value > 0)
    unit = _normalized(query.operator, value)
    return Pullback({}, lambda a: guard(cotangent * k.real(ask(trace(unit.H @ a))), valid))


@tangent(Norm, where=lambda q: q.ord == "fro", proof=PROOF + "frobenius_differential")
def norm_tangent(query: Norm, value: Any, d: Any) -> Any:
    """The Frobenius tangent pairs the normalized original operator with its variation."""
    valid = check(value > 0)
    unit = _normalized(query.operator, value)
    return guard(d(lambda q: k.real(ask(trace(unit.H @ q.operator)))), valid)


@derivative(Root, holds_forms=False, proof=PROOF + "root_differential")
def root_pullback(query: Root, value: Any, cotangent: Any) -> Pullback:
    """Differentiate the explicitly chosen covariance factor, keeping its gauge."""
    return Pullback({}, lambda a: k.real(k.sum(k.conj(cotangent) * value)))


@tangent(Root, holds_forms=False, proof=PROOF + "root_differential")
def root_tangent(query: Root, value: Any, d: Any) -> Any:
    """Differentiate the chosen square-root factorization in forward mode."""
    return d(lambda q: ask(q))


@factorization(
    shapes.isometric,
    where=concat_lowrank.where,
    forms=lambda a: (shapes.Request(shapes.Request(a, lowrank), shapes.isometric),),
    proof=PROOF + "thin_svd",
)
def svd_concatenated_lowrank(a: Sum, forms: Any) -> Operator:
    """The concatenated low-rank factors supply a shared thin singular-value form."""
    return forms[0]


def _leading_singular(query):
    return svdvals(query.operator, k=1) if min(map(int, query.operator.shape)) else None


@reduction(Norm, proof=PROOF + "frobenius_singular")
def norm_spectral(a: Operator, ord: str | int) -> Any:
    """The spectral norm is the largest singular value, zero for an empty operator."""
    if ord != 2:
        raise Unsupported("the leading singular value computes the spectral norm")
    query = _leading_singular(Norm(operator=a))
    return (
        ask(query)[0]
        if query is not None
        else k.zeros((), dtype=Norm(operator=a).result(frozenset())[1])
    )


@derivative(
    Norm, where=lambda q: q.ord == 2, via=_leading_singular, proof="Structax.Derivatives.svals"
)
def spectral_norm_pullback(query: Norm, value: Any, cotangent: Any, *, delegate) -> Pullback:
    """Use the analytic derivative of the leading, separated singular value."""
    child = _leading_singular(query)
    if child is None:
        return Pullback({}, lambda a: k.zeros((), dtype=value.dtype))
    return delegate(value[None], cotangent[None])


@tangent(
    Norm, where=lambda q: q.ord == 2, via=_leading_singular, proof="Structax.Derivatives.svals"
)
def spectral_norm_tangent(query: Norm, value: Any, d: Any, *, delegate) -> Any:
    """The spectral tangent uses only the leading singular direction and its gap."""
    if _leading_singular(query) is None:
        return k.zeros((), dtype=value.dtype)

    def vary(f):
        return d(lambda q: f(_leading_singular(q)))

    return delegate(value[None], vary)[0]


def _qr_root_variation(factor, variation):
    left = k.solve_triangular(factor, variation, lower=True)
    adjoint = k.conj(k.transpose(left))
    relative = k.conj(k.transpose(k.solve_triangular(factor, adjoint, lower=True)))
    half_diagonal = 0.5 * k.real(k.diagonal(relative))
    lower = k.tril(relative, k=-1) + half_diagonal[:, None] * k.eye(
        n=factor.shape[0], dtype=factor.dtype
    )
    return k.matmul(factor, lower)


@derivative(
    Root,
    where=lambda q: isinstance(q.method, QRCholesky),
    specializes=root_pullback,
    producers=(root_qr,),
    proof=PROOF + "root_differential",
)
def qr_root_pullback(query: Root, value: Any, cotangent: Any) -> Pullback:
    """Differentiate S Sᴴ = A in its triangular gauge, using the original covariance."""

    def scalar(operator):
        variation = _qr_root_variation(value, ask(matrix(operator)))
        return k.real(k.sum(k.conj(cotangent) * variation))

    return Pullback({}, scalar)


@tangent(
    Root,
    where=lambda q: isinstance(q.method, QRCholesky),
    specializes=root_tangent,
    producers=(root_qr,),
    proof=PROOF + "root_differential",
)
def qr_root_tangent(query: Root, value: Any, d: Any) -> Any:
    """dS = S Φ(S⁻¹ dA S⁻ᴴ), so a zero central weight still contributes its exact dA."""
    variation = d(lambda q: ask(matrix(q.operator)))
    return _qr_root_variation(value, variation)


rules = (
    select_distributes,
    select_diagonal,
    select_contiguous,
    query_selected_leaf,
    thin_lowrank_svd,
    select_lowrank,
    concat_lowrank,
    contract_psd_diagonal,
    lstsq_ridge,
    lstsq_right_diagonal,
    qr_lowrank_root,
    root_from_form,
    root_qr,
    norm_stored,
    norm_isometry,
    norm_blocks,
    norm_scaled,
    norm_singular,
    norm_fallback,
    norm_kronecker,
    sample_psd_contraction,
    sample_psd_diagonal,
    norm_pullback,
    norm_tangent,
    root_pullback,
    root_tangent,
    svd_concatenated_lowrank,
    norm_spectral,
    spectral_norm_pullback,
    spectral_norm_tangent,
    qr_root_pullback,
    qr_root_tangent,
)
