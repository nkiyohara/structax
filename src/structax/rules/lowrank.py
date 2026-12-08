"""Low-rank factorizations, least squares, roots and their differentials."""

from typing import Any

from .. import kernels as k
from ..answers import Status
from ..errors import Unsupported
from ..ir import ask, check, guard, verify
from ..methods import QRCholesky
from ..operators import (
    Block,
    Dense,
    Diagonal,
    Identity,
    Inverse,
    Kronecker,
    Operator,
    Orthonormal,
    PositiveScalar,
    Product,
    RowwiseKron,
    Sum,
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
from ..operators.positive import checked_positive
from ..properties import (
    full_column_rank,
    invertible,
    isometry,
    positive_definite,
    positive_semidefinite,
)
from ..queries import (
    Apply,
    Diag,
    LeastSquares,
    LogDet,
    Root,
    Sample,
    apply,
    diagonal,
    lstsq,
    matrix,
    solve,
    working_precision,
)
from . import shapes
from .core import Pullback, derivative, factorization, properties_of, reduction, tangent
from .forwarding import as_original

PROOF = "Structax.SelectionLowRank."


MATRIX_COMPUTATIONS = (
    "Golub & Van Loan, Matrix Computations, 4th ed., Johns Hopkins University Press 2013, "
    "https://doi.org/10.56021/9781421407944"
)


def thin_parts(a: Operator) -> tuple[Operator, Operator] | None:
    """Split a product at its smallest inner dimension, when strictly thin."""
    if not isinstance(a, Product):
        return None
    dimensions = [int(p.shape[1]) for p in a.factors[:-1]]
    rank = min(dimensions)
    if rank >= min(map(int, a.shape)):
        return None
    cut = dimensions.index(rank) + 1
    return product(*a.factors[:cut]), product(*a.factors[cut:])


lowrank = shapes.Shape("low-rank", thin_parts, part_names=("left factor", "right factor"))


def thin_requests(a: Product) -> tuple[shapes.Request, shapes.Request]:
    """Request stored thin factors, with the right factor represented adjointed."""
    left, right = thin_parts(a)
    return shapes.Request(left, shapes.dense), shapes.Request(right.H, shapes.dense)


@factorization(
    shapes.isometric,
    where=lambda a: thin_parts(a) is not None,
    forms=thin_requests,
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
    where=lambda a: (
        len(a.terms) > 1
        and all(thin_parts(p) is not None for p in a.terms)
        and sum(thin_parts(p)[0].shape[1] for p in a.terms) < min(a.shape)
    ),
    proof=PROOF + "concat_lowrank",
)
def concat_lowrank(a: Sum):
    """Concatenate low-rank factors and place their weighted cores on a block diagonal."""
    parts = [thin_parts(p) for p in a.terms]
    left = block((tuple(u for u, _ in parts),))
    core = block_diag(
        *(
            identity(u.shape[1], dtype=a.dtype) * w
            for (u, _), w in zip(parts, a.weights, strict=True)
        )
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


@reduction(LeastSquares, batchable=True, where=_ridge, proof=PROOF + "ridge_normal")
def lstsq_ridge(a: Block, vector: Any, rtol: float | None, rank: int | None) -> Any:
    """A vertical diagonal penalty contributes Dᴴ D to the normal equations."""
    if rtol is not None or rank is not None:
        raise Unsupported("a global spectral cutoff requires the singular values of the design")
    upper, lower = a.rows[0][0], a.rows[1][0]
    cut = upper.shape[0]
    rhs = ask(apply(upper.H, vector[:cut]), columns=True) + ask(
        apply(lower.H, vector[cut:]), columns=True
    )
    return ask(solve(upper.H @ upper + lower.H @ lower, rhs), columns=True)


@reduction(
    LeastSquares,
    batchable=True,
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
    rhs = ask(lstsq(product(*a.factors[:-1]), vector), columns=True)
    return ask(solve(a.factors[-1], rhs), columns=True)


def _root_weight(weight):
    if isinstance(weight, PositiveScalar):
        return True
    if type(weight) in (int, float, complex):
        return weight.imag == 0 and 0 < weight.real < float("inf")
    return hasattr(weight, "shape") and weight.shape == ()


def _sqrt_weight(weight, like):
    if isinstance(weight, PositiveScalar):
        weight = checked_positive(weight, like=like)
        if hasattr(weight, "dtype"):
            return k.sqrt(weight)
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
    entries = as_original(ask(diagonal(base)), working_precision(a))
    values = k.real(entries)
    valid = verify(
        positive_semidefinite,
        base,
        k.all((values >= 0) & k.isfinite(values) & k.eq(k.imag(entries), 0)),
    )
    if positive_definite in properties_of(base):
        valid = k.maximum(valid, verify(positive_definite, base, k.all(values > 0)))
    roots = k.where(values > 0, k.sqrt(k.where(values > 0, values, 1)), 0)
    diagonal_root = (_sqrt_weight(wd, roots) * guard(roots, valid))[:, None] * k.eye(
        n=base.shape[0], dtype=working_precision(a)
    )
    basis = forms[1].oriented(forms[1].matrix)
    upper = k.conj(k.transpose(basis)) * _sqrt_weight(wu, basis)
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


def _automatic_qr(a):
    # Unlike an explicit QRCholesky request, an automatic choice must know
    # the signs from structure: an unpromised negative update may still be PD.
    if not isinstance(a, Sum) or not all(
        isinstance(w, PositiveScalar) or type(w) in (int, float, complex) and _root_weight(w)
        for w in a.weights
    ):
        return False
    parts = _qr_parts(a)
    return parts is not None and positive_semidefinite in properties_of(parts[0])


def _root_requests(a):
    form = qr_root if _automatic_qr(a) else shapes.root
    return (shapes.Request(a, form),)


@reduction(Root, forms=_root_requests, proof=PROOF + "root_read")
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
    where=lambda q: (
        isinstance(q.method, QRCholesky) or (q.method is None and _automatic_qr(q.operator))
    ),
    specializes=root_pullback,
    producers=(root_qr, root_from_form),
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
    where=lambda q: (
        isinstance(q.method, QRCholesky) or (q.method is None and _automatic_qr(q.operator))
    ),
    specializes=root_tangent,
    producers=(root_qr, root_from_form),
    proof=PROOF + "root_differential",
)
def qr_root_tangent(query: Root, value: Any, d: Any) -> Any:
    """dS = S Φ(S⁻¹ dA S⁻ᴴ), so a zero central weight still contributes its exact dA."""
    variation = d(lambda q: ask(matrix(q.operator)))
    return _qr_root_variation(value, variation)


def push_through_choices(a):
    """Structurally matched updated inverses immediately followed by their range factor."""
    for i, inverse in enumerate(a.factors[:-1]):
        if not isinstance(inverse, Inverse) or not isinstance(inverse.operand, Sum):
            continue
        coefficient = inverse.operand
        for j, update in enumerate(coefficient.terms):
            parts = shapes.congruent_product(update)
            if parts is None:
                continue
            basis, middle = parts
            if basis.shape[1] >= basis.shape[0]:
                continue
            factors = basis.factors if isinstance(basis, Product) else (basis,)
            stop = i + 1 + len(factors)
            if stop > len(a.factors) or not same(product(*a.factors[i + 1 : stop]), basis):
                continue
            weights = tuple(w for k, w in enumerate(coefficient.weights) if k != j)
            terms = tuple(t for k, t in enumerate(coefficient.terms) if k != j)
            if not terms:
                continue
            base = Sum(weights, terms)
            if invertible not in properties_of(base):
                continue
            yield (
                ("update", update),
                (i, stop, base, basis, middle, basis.H, coefficient.weights[j]),
            )


def _shifted_thin_parts(a):
    if not isinstance(a, Sum) or len(a.terms) != 2:
        return None
    for i in range(2):
        if not isinstance(a.terms[i], Identity) or not _root_weight(a.weights[i]):
            continue
        parts = shapes.congruent_product(a.terms[1 - i])
        if parts is None:
            continue
        basis, middle = parts
        if (
            isinstance(middle, (Diagonal, Identity))
            and basis.shape[1] < basis.shape[0]
            and isometry in properties_of(basis)
        ):
            return basis, middle, a.weights[i], a.weights[1 - i]
    return None


def _shifted_thin_data(a, *, require_positive=False):
    basis, middle, sigma, weight = _shifted_thin_parts(a)
    values = ask(diagonal(middle))
    if isinstance(sigma, PositiveScalar):
        sigma = checked_positive(sigma, like=values)
    if not hasattr(sigma, "dtype"):
        sigma = k.constant(value=sigma, dtype=working_precision(a))
    shifted = sigma + weight * values
    if require_positive or positive_definite in properties_of(a):
        valid = verify(
            positive_definite,
            a,
            k.isfinite(sigma)
            & (k.real(sigma) > 0)
            & k.eq(k.imag(sigma), 0)
            & k.all(k.isfinite(shifted) & (k.real(shifted) > 0) & k.eq(k.imag(shifted), 0)),
        )
        return basis, guard(k.real(sigma), valid), guard(k.real(shifted), valid)
    valid = check(
        k.isfinite(sigma) & k.ne(sigma, 0) & k.all(k.isfinite(shifted) & k.ne(shifted, 0))
    )
    return basis, guard(sigma, valid), guard(shifted, valid)


def _spectral_action(basis, baseline, correction, vector):
    coordinates = ask(apply(basis.H, vector), columns=True)
    scaled = (correction if vector.ndim == 1 else correction[:, None]) * coordinates
    return baseline * vector + ask(apply(basis, scaled), columns=True)


@reduction(
    Apply,
    batchable=True,
    where=lambda a: _shifted_thin_parts(a.operand) is not None,
    proof="Structax.PushThrough.shifted_inverse",
)
def solve_shifted_thin(a: Inverse, vector):
    """Invert the shifted eigenvalues and the scalar orthogonal complement."""
    basis, sigma, shifted = _shifted_thin_data(a.operand)
    return as_original(
        _spectral_action(basis, 1 / sigma, 1 / shifted - 1 / sigma, vector),
        apply(a, vector).result(frozenset())[1],
    )


@reduction(
    LogDet,
    where=lambda a: _shifted_thin_parts(a) is not None,
    proof="Structax.PushThrough.shifted_logdet",
)
def logdet_shifted_thin(a: Sum):
    """The complement contributes (n-r) log sigma without constructing a basis."""
    basis, sigma, shifted = _shifted_thin_data(a, require_positive=True)
    return int(basis.shape[0] - basis.shape[1]) * k.log(sigma) + k.sum(k.log(shifted))


@reduction(
    Diag,
    where=lambda a: _shifted_thin_parts(a.operand) is not None,
    proof="Structax.PushThrough.shifted_inverse_diagonal",
)
def diagonal_shifted_thin_inverse(a: Inverse, offset: int):
    """Contract the squared thin eigenvectors; preserve offset diagonal semantics."""
    basis, sigma, shifted = _shifted_thin_data(a.operand)
    correction = 1 / shifted - 1 / sigma
    if isinstance(basis, (Dense, Orthonormal)):
        entries = basis.oriented(basis.matrix)
        row, col, count = diagonal(a, offset).span()
        values = k.sum(
            entries[row : row + count] * k.conj(entries[col : col + count]) * correction[None, :],
            axis=1,
        )
    else:
        values = ask(diagonal(basis @ diag(correction) @ basis.H, offset))
    return as_original(
        values if offset else 1 / sigma + values, diagonal(a, offset).result(frozenset())[1]
    )


@reduction(
    Sample,
    where=lambda a: _shifted_thin_parts(a) is not None,
    proof="Structax.PushThrough.shifted_root",
)
def sample_shifted_thin(a: Sum, key: Any, count: int | None):
    """Apply the principal root to one ambient standard normal draw in O(nr)."""
    if key is None:
        raise Unsupported("a sample needs a random key")
    basis, sigma, shifted = _shifted_thin_data(a, require_positive=True)
    shape = (a.shape[0],) if count is None else (a.shape[0], count)
    vector = k.normal(key, shape=shape, dtype=working_precision(a))
    return _spectral_action(basis, k.sqrt(sigma), k.sqrt(shifted) - k.sqrt(sigma), vector)


def _rowwise_gram_parts(a):
    parts = shapes.congruent_product(a)
    if parts is None:
        return None
    basis, middle = parts
    if not isinstance(middle, (Diagonal, Identity)):
        return None
    transform = None
    if isinstance(basis, Product) and len(basis.factors) == 2:
        transform, basis = basis.factors
        if not isinstance(transform, Kronecker) or len(transform.factors) != 2:
            return None
    if not isinstance(basis, RowwiseKron):
        return None
    if transform is not None and basis.orientation not in ("transpose", "adjoint"):
        return None
    return basis, middle, transform


@reduction(
    Diag,
    where=lambda q: not q.offset and _rowwise_gram_parts(q.operator) is not None,
    proof="Structax.PushThrough.khatri_rao_diagonal",
)
def diagonal_rowwise_kron_gram(query: Diag):
    """Row norms or weighted feature variances, including a Kronecker basis change."""
    basis, middle, transform = _rowwise_gram_parts(query.operator)
    dtype = query.result(frozenset())[1]
    left, right = basis.left, basis.right
    if basis.orientation in ("adjoint", "transpose"):
        if basis.orientation == "transpose":
            left, right = k.conj(left), k.conj(right)
        if transform is not None:
            q1, q2 = transform.H.factors
            left = k.transpose(ask(apply(q1.T, k.transpose(left))))
            right = k.transpose(ask(apply(q2.T, k.transpose(right))))
        weights = ask(diagonal(middle))
        values = k.matmul(
            k.transpose(k.real(k.conj(left) * left)),
            weights[:, None] * k.real(k.conj(right) * right),
        )
        return as_original(
            k.reshape(values, shape=(basis.shape[0] if transform is None else transform.shape[0],)),
            dtype,
        )
    if isinstance(middle, Identity):
        return as_original(
            k.sum(k.real(k.conj(left) * left), axis=1)
            * k.sum(k.real(k.conj(right) * right), axis=1),
            dtype,
        )
    # A diagonal on the feature coordinates need not separate into two axes.
    weights = k.reshape(ask(diagonal(middle)), shape=(left.shape[1], right.shape[1]))
    return as_original(
        k.sum(
            k.matmul(k.real(k.conj(left) * left), weights) * k.real(k.conj(right) * right), axis=1
        ),
        dtype,
    )


rules = (
    solve_shifted_thin,
    logdet_shifted_thin,
    diagonal_shifted_thin_inverse,
    sample_shifted_thin,
    diagonal_rowwise_kron_gram,
    thin_lowrank_svd,
    concat_lowrank,
    contract_psd_diagonal,
    lstsq_ridge,
    lstsq_right_diagonal,
    qr_lowrank_root,
    root_from_form,
    root_qr,
    sample_psd_contraction,
    sample_psd_diagonal,
    root_pullback,
    root_tangent,
    svd_concatenated_lowrank,
    qr_root_pullback,
    qr_root_tangent,
)
