"""Low-rank factorizations, least squares, roots and their differentials."""

from math import prod
from typing import Any

from .. import kernels as k
from ..algebra import TensorNetwork
from ..errors import Unsupported
from ..fields import literal_one
from ..generic import update_parts as updates
from ..ir import ask, guard, require, verify_promise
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
    Sum,
    block,
    block_diag,
    dense,
    diag,
    identity,
    multi_dot,
    orthonormal,
    same,
    triangular,
)
from ..operators.helpers import weight_value
from ..operators.positive_scalars import checked_positive
from ..properties import (
    full_column_rank,
    invertible,
    isometric,
    positive_definite,
    positive_semidefinite,
)
from ..queries import (
    Apply,
    DiagonalEntries,
    LeastSquares,
    LogDet,
    Sample,
    SqrtFactor,
    apply,
    dense_entries,
    diagonal,
    lstsq,
    solve,
    working_precision,
)
from ..result import Status
from ..rules import forms as factored_forms
from ..rules.core import Pullback, derivative, factorization, properties_of, reduction, tangent
from ..rules.forwarding import as_original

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
    return multi_dot(a.factors[:cut]), multi_dot(a.factors[cut:])


lowrank = factored_forms.FactoredForm(
    "low-rank", thin_parts, part_names=("left factor", "right factor")
)


def rowwise_layout(a):
    transform = ()
    if isinstance(a, Product) and len(a.factors) == 2:
        a, change = a.factors
        if not isinstance(change, Kronecker):
            return None
        transform = change.factors
    if not isinstance(a, TensorNetwork):
        return None
    layout = a._star_incidence()
    if layout is None or layout.row_labels is not None or len(layout.column_labels) < 2:
        return None
    if transform and tuple(p.shape[0] for p in transform) != a.inputs.shape:
        return None
    return a, layout, transform


def rowwise_gram_entries(a, middle, dtype, *, diagonal_only=False):
    """Contract a rowwise Gram with a diagonal middle in the product of its mode spaces."""
    from ..egraph.contraction import wire_einsum

    layout = rowwise_layout(a)
    if layout is None or not factored_forms.diagonal_expression(middle):
        return None
    a, layout, transform = layout
    _, modes, weight, _ = a._star_factors(layout, dtype)
    if transform:
        modes = tuple(
            as_original(ask(apply(part.T, mode)), dtype)
            for part, mode in zip(transform, modes, strict=True)
        )
    weights = None if isinstance(middle, Identity) else as_original(ask(diagonal(middle)), dtype)
    if weight is not None:
        squares = k.conj(weight) * weight
        weights = squares if weights is None else weights * squares
    rows = tuple(range(1, len(modes) + 1))
    ports = tuple((i, 0) for i in rows)
    if diagonal_only:
        values = tuple(k.conj(m) * m for m in modes)
        output = rows
    else:
        cols = tuple(range(len(modes) + 1, 2 * len(modes) + 1))
        values = (*tuple(k.conj(m) for m in modes), *modes)
        ports += tuple((i, 0) for i in cols)
        output = rows + cols
    if weights is not None:
        values += (weights,)
        ports += ((0,),)
    result = wire_einsum(values, ports, output)
    size = prod(m.shape[0] for m in modes)
    return result.reshape((size,) if diagonal_only else (size, size))


def capacitance_entries(a, dtype):
    """Form a Woodbury core I + w P U directly from the stored thin columns U."""
    if not isinstance(a, Sum) or len(a.terms) != 2:
        return None
    unit, product = a.terms
    shift, weight = a.weights
    if not isinstance(unit, Identity) or not literal_one(shift) or not isinstance(product, Product):
        return None
    basis = product.factors[-1]
    if basis.shape[1] >= basis.shape[0]:
        return None
    if isinstance(basis, Dense):
        columns = as_original(basis.oriented(basis.matrix), dtype)
        projected = as_original(ask(apply(multi_dot(product.factors[:-1]), columns)), dtype)
    elif len(product.factors) == 3 and updates.adjoint_update_bases(product.factors[0], basis):
        projected = rowwise_gram_entries(basis, product.factors[1], dtype)
        if projected is None:
            return None
    else:
        return None
    if not literal_one(weight):
        projected = weight_value(weight, dtype) * projected
    return k.eye(n=unit.shape[0], dtype=dtype) + projected


def thin_requests(a: Product) -> tuple[factored_forms.FormRequest, factored_forms.FormRequest]:
    """Request stored thin factors, with the right factor represented adjointed."""
    left, right = thin_parts(a)
    return factored_forms.FormRequest(left, factored_forms.dense), factored_forms.FormRequest(
        right.H, factored_forms.dense
    )


@factorization(
    factored_forms.isometric,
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
    u, values, vh = k.svd(ask(dense_entries(dense(r) @ dense(s).H)))
    valid = require(k.all(k.isfinite(values)))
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
    parts = factored_forms.congruent_product(a)
    if parts is None:
        return None
    basis, middle = parts
    if not isinstance(middle, Diagonal) or positive_semidefinite not in properties_of(middle):
        return None
    return basis, middle


def _psd_sqrt(middle):
    values = middle.oriented(middle.values)
    real = k.real(values)
    valid = verify_promise(
        positive_semidefinite,
        middle,
        k.all((real >= 0) & k.eq(k.imag(values), 0) & k.isfinite(real)),
    )
    # No sqrt derivative at zero is evaluated, even when a sampling map is varied.
    return guard(k.where(real > 0, k.sqrt(k.where(real > 0, real, 1)), 0), valid)


psd_factor = factored_forms.FactoredForm(
    "PSD factor",
    lambda a: (
        (factored_forms.gram_factor(a),) if factored_forms.gram_factor(a) is not None else None
    ),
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
        and factored_forms.diagonal_expression(a.rows[1][0])
    )


@reduction(LeastSquares, batchable=True, where=_ridge, proof=PROOF + "ridge_normal")
def lstsq_ridge(a: Block, vector: Any, rtol: float | None, rank: int | None) -> Any:
    """A vertical diagonal penalty contributes Dᴴ D to the normal equations."""
    if rtol is not None or rank is not None:
        raise Unsupported("a global spectral cutoff requires the singular values of the design")
    upper, lower = a.rows[0][0], a.rows[1][0]
    cut = upper.shape[0]
    rhs = ask(apply(upper.H, vector[:cut]), per_column=True) + ask(
        apply(lower.H, vector[cut:]), per_column=True
    )
    return ask(solve(upper.H @ upper + lower.H @ lower, rhs), per_column=True)


@reduction(
    LeastSquares,
    batchable=True,
    where=lambda a: (
        isinstance(a.factors[-1], Diagonal)
        and invertible in properties_of(a.factors[-1])
        and full_column_rank in properties_of(multi_dot(a.factors[:-1]))
    ),
    proof=PROOF + "scaled_lstsq",
)
def lstsq_right_diagonal(a: Product, vector: Any, rtol: float | None, rank: int | None) -> Any:
    """For a full-column-rank A and invertible D, (A D)⁺ b = D⁻¹ A⁺ b."""
    if rtol is not None or rank is not None:
        raise Unsupported("a diagonal scaling does not preserve a singular-value cutoff")
    rhs = ask(lstsq(multi_dot(a.factors[:-1]), vector), per_column=True)
    return ask(solve(a.factors[-1], rhs), per_column=True)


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
    valid = require(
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
        parts = factored_forms.congruent_product(update)
        if parts is not None:
            basis, core = parts
            if (
                isinstance(core, Identity)
                or (isinstance(core, Diagonal) and positive_semidefinite in properties_of(core))
                or positive_definite in properties_of(core)
            ):
                return base, basis, core, a.weights[i], a.weights[1 - i]
    return None


def _qr_requests(a, **_):
    base, basis, core, _, _ = _qr_parts(a)
    # Asking for the diagonal as dense accounts for the n² square output/storage limit.
    requests = (
        factored_forms.FormRequest(base, factored_forms.dense),
        factored_forms.FormRequest(basis, factored_forms.dense),
    )
    if not isinstance(core, (Diagonal, Identity)):
        requests += (factored_forms.FormRequest(core, factored_forms.sqrt_factor),)
    return requests


@factorization(
    factored_forms.qr_sqrt_factor,
    where=lambda a: _qr_parts(a) is not None,
    forms=_qr_requests,
    proof=PROOF + "qr_root",
    reference=MATRIX_COMPUTATIONS + ", §5.2",
)
def qr_lowrank_sqrt_factor(a: Sum, forms: Any) -> Operator:
    """QR of [√C Uᴴ; √D] gives A = Rᴴ R without forming the updated Gram matrix."""
    base, _, core, wd, wu = _qr_parts(a)
    entries = as_original(ask(diagonal(base)), working_precision(a))
    values = k.real(entries)
    valid = verify_promise(
        positive_semidefinite,
        base,
        k.all((values >= 0) & k.isfinite(values) & k.eq(k.imag(entries), 0)),
    )
    if positive_definite in properties_of(base):
        valid = k.maximum(valid, verify_promise(positive_definite, base, k.all(values > 0)))
    roots = k.where(values > 0, k.sqrt(k.where(values > 0, values, 1)), 0)
    diagonal_root = (_sqrt_weight(wd, roots) * guard(roots, valid))[:, None] * k.eye(
        n=base.shape[0], dtype=working_precision(a)
    )
    basis = forms[1].oriented(forms[1].matrix)
    upper = k.conj(k.transpose(basis)) * _sqrt_weight(wu, basis)
    if isinstance(core, Diagonal):
        upper = _psd_sqrt(core)[:, None] * upper
    elif not isinstance(core, Identity):
        upper = ask(apply(factored_forms.sqrt_factor.parts(forms[2])[0].H, upper))
    _, r = k.qr(k.concatenate((upper, diagonal_root)))
    pivots = k.diagonal(r)
    magnitude = k.abs(pivots)
    valid = require(k.all(k.isfinite(r)) & k.all(magnitude > 0))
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
    form = factored_forms.qr_sqrt_factor if _automatic_qr(a) else factored_forms.sqrt_factor
    return (factored_forms.FormRequest(a, form),)


@reduction(SqrtFactor, forms=_root_requests, proof=PROOF + "root_read")
def sqrt_factor_from_form(a: Operator, forms: Any) -> Any:
    """Read the square factor of A = S Sᴴ."""
    return ask(dense_entries(factored_forms.sqrt_factor.parts(forms[0])[0]))


@reduction(
    SqrtFactor,
    method=QRCholesky,
    forms=lambda a: (factored_forms.FormRequest(a, factored_forms.qr_sqrt_factor),),
    proof=PROOF + "root_read",
    reference=MATRIX_COMPUTATIONS + ", §5.2",
)
def sqrt_factor_qr(a: Operator, forms: Any, method: QRCholesky) -> Any:
    """Explicit QRCholesky selects the stacked-root QR factorization."""
    return ask(dense_entries(factored_forms.sqrt_factor.parts(forms[0])[0]))


@reduction(
    Sample,
    where=lambda a: _psd_parts(a) is not None,
    forms=lambda a: (factored_forms.FormRequest(a, psd_factor),),
    proof=PROOF + "psd_diagonal",
)
def sample_psd_contraction(a: Product, forms: Any, key: Any, num_samples: int | None) -> Any:
    """A checked PSD diagonal contraction samples through its safely scaled thin factor."""
    if key is None:
        raise Unsupported("a sample needs a random key")
    basis = psd_factor.parts(forms[0])[0]
    shape = (basis.shape[1],) if num_samples is None else (basis.shape[1], num_samples)
    return ask(apply(basis, k.normal(key, shape=shape, dtype=working_precision(a))))


@reduction(
    Sample,
    when=positive_semidefinite,
    where=lambda a: positive_definite not in properties_of(a),
    proof=PROOF + "psd_diagonal",
)
def sample_psd_diagonal(a: Diagonal, key: Any, num_samples: int | None) -> Any:
    """A PSD diagonal samples with a safe square root, including exact zero variances."""
    if key is None:
        raise Unsupported("a sample needs a random key")
    values = _psd_sqrt(a)
    shape = (a.shape[0],) if num_samples is None else (a.shape[0], num_samples)
    draws = k.normal(key, shape=shape, dtype=working_precision(a))
    return (values if num_samples is None else values[:, None]) * draws


@derivative(SqrtFactor, holds_forms=False, proof=PROOF + "root_differential")
def sqrt_factor_pullback(query: SqrtFactor, value: Any, cotangent: Any) -> Pullback:
    """Differentiate the explicitly chosen covariance factor, keeping its gauge."""
    return Pullback({}, lambda a: k.real(k.sum(k.conj(cotangent) * value)))


@tangent(SqrtFactor, holds_forms=False, proof=PROOF + "root_differential")
def sqrt_factor_tangent(query: SqrtFactor, value: Any, d: Any) -> Any:
    """Differentiate the chosen square-root factorization in forward mode."""
    return d(lambda q: ask(q))


@factorization(
    factored_forms.isometric,
    where=concat_lowrank.where,
    forms=lambda a: (
        factored_forms.FormRequest(
            factored_forms.FormRequest(a, lowrank), factored_forms.isometric
        ),
    ),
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
    SqrtFactor,
    where=lambda q: (
        isinstance(q.method, QRCholesky) or (q.method is None and _automatic_qr(q.operator))
    ),
    specializes=sqrt_factor_pullback,
    producers=(sqrt_factor_qr, sqrt_factor_from_form),
    proof=PROOF + "root_differential",
)
def qr_sqrt_factor_pullback(query: SqrtFactor, value: Any, cotangent: Any) -> Pullback:
    """Differentiate S Sᴴ = A in its triangular gauge, using the original covariance."""

    def scalar(operator):
        variation = _qr_root_variation(value, ask(dense_entries(operator)))
        return k.real(k.sum(k.conj(cotangent) * variation))

    return Pullback({}, scalar)


@tangent(
    SqrtFactor,
    where=lambda q: (
        isinstance(q.method, QRCholesky) or (q.method is None and _automatic_qr(q.operator))
    ),
    specializes=sqrt_factor_tangent,
    producers=(sqrt_factor_qr, sqrt_factor_from_form),
    proof=PROOF + "root_differential",
)
def qr_sqrt_factor_tangent(query: SqrtFactor, value: Any, d: Any) -> Any:
    """dS = S Φ(S⁻¹ dA S⁻ᴴ), so a zero central weight still contributes its exact dA."""
    variation = d(lambda q: ask(dense_entries(q.operator)))
    return _qr_root_variation(value, variation)


def push_through_choices(a):
    """Structurally matched updated inverses immediately followed by their range factor."""
    for i, inverse in enumerate(a.factors[:-1]):
        if not isinstance(inverse, Inverse) or not isinstance(inverse.operand, Sum):
            continue
        coefficient = inverse.operand
        for j, update in enumerate(coefficient.terms):
            parts = factored_forms.congruent_product(update)
            if parts is None:
                continue
            basis, middle = parts
            if basis.shape[1] >= basis.shape[0]:
                continue
            factors = basis.factors if isinstance(basis, Product) else (basis,)
            stop = i + 1 + len(factors)
            if stop > len(a.factors) or not same(multi_dot(a.factors[i + 1 : stop]), basis):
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
        parts = factored_forms.congruent_product(a.terms[1 - i])
        if parts is None:
            continue
        basis, middle = parts
        if (
            isinstance(middle, (Diagonal, Identity))
            and basis.shape[1] < basis.shape[0]
            and isometric in properties_of(basis)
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
        valid = verify_promise(
            positive_definite,
            a,
            k.isfinite(sigma)
            & (k.real(sigma) > 0)
            & k.eq(k.imag(sigma), 0)
            & k.all(k.isfinite(shifted) & (k.real(shifted) > 0) & k.eq(k.imag(shifted), 0)),
        )
        return basis, guard(k.real(sigma), valid), guard(k.real(shifted), valid)
    valid = require(
        k.isfinite(sigma) & k.ne(sigma, 0) & k.all(k.isfinite(shifted) & k.ne(shifted, 0))
    )
    return basis, guard(sigma, valid), guard(shifted, valid)


def _spectral_action(basis, baseline, correction, vector):
    coordinates = ask(apply(basis.H, vector), per_column=True)
    scaled = (correction if vector.ndim == 1 else correction[:, None]) * coordinates
    return baseline * vector + ask(apply(basis, scaled), per_column=True)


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
        apply(a, vector).output_spec(frozenset())[1],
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
    DiagonalEntries,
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
        values if offset else 1 / sigma + values, diagonal(a, offset).output_spec(frozenset())[1]
    )


@reduction(
    Sample,
    where=lambda a: _shifted_thin_parts(a) is not None,
    proof="Structax.PushThrough.shifted_root",
)
def sample_shifted_thin(a: Sum, key: Any, num_samples: int | None):
    """Apply the principal root to one ambient standard normal draw in O(nr)."""
    if key is None:
        raise Unsupported("a sample needs a random key")
    basis, sigma, shifted = _shifted_thin_data(a, require_positive=True)
    shape = (a.shape[0],) if num_samples is None else (a.shape[0], num_samples)
    vector = k.normal(key, shape=shape, dtype=working_precision(a))
    return _spectral_action(basis, k.sqrt(sigma), k.sqrt(shifted) - k.sqrt(sigma), vector)


rules = (
    solve_shifted_thin,
    logdet_shifted_thin,
    diagonal_shifted_thin_inverse,
    sample_shifted_thin,
    thin_lowrank_svd,
    concat_lowrank,
    contract_psd_diagonal,
    lstsq_ridge,
    lstsq_right_diagonal,
    qr_lowrank_sqrt_factor,
    sqrt_factor_from_form,
    sqrt_factor_qr,
    sample_psd_contraction,
    sample_psd_diagonal,
    sqrt_factor_pullback,
    sqrt_factor_tangent,
    svd_concatenated_lowrank,
    qr_sqrt_factor_pullback,
    qr_sqrt_factor_tangent,
)
