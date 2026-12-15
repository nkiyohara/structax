"""Low-rank factorizations, least squares, roots and their differentials."""

from typing import Any

from ... import kernels as k
from ...calculus.lowrank import PROOF, concat_lowrank, lowrank, thin_parts, thin_requests
from ...checks import pivot_tolerance
from ...errors import Unsupported
from ...ir import ask, guard, require, verify_promise
from ...ir.trace import current
from ...kernels.scans import length, semiseparable_factor_scan
from ...methods import QRCholesky
from ...operators import (
    Block,
    Dense,
    Diagonal,
    Factored,
    Identity,
    Inverse,
    Operator,
    Orthonormal,
    PositiveScalar,
    Product,
    Sum,
    dense,
    diag,
    multi_dot,
    orthonormal,
    triangular,
)
from ...operators.positive_scalars import checked_positive
from ...properties import (
    full_column_rank,
    invertible,
    isometric,
    positive_definite,
    positive_semidefinite,
)
from ...queries import (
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
from ...result import Status
from ...rules import forms as factored_forms
from ...rules.core import Pullback, derivative, factorization, properties_of, reduction, tangent
from ...rules.forwarding import as_original

MATRIX_COMPUTATIONS = (
    "Golub & Van Loan, Matrix Computations, 4th ed., Johns Hopkins University Press 2013, "
    "https://doi.org/10.56021/9781421407944"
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
    left, right = (p.in_orientation(p.matrix) for p in forms)
    q, r = k.qr(left)
    p, s = k.qr(right)
    u, values, vh = k.svd(ask(dense_entries(dense(r) @ dense(s).H)))
    valid = require(k.all(k.isfinite(values)))
    return (
        orthonormal(k.matmul(q, u))
        @ diag(guard(values, valid))
        @ orthonormal(k.matmul(p, k.conj(k.transpose(vh)))).H
    )


def _psd_parts(a):
    parts = factored_forms.congruent_product(a)
    if parts is None:
        return None
    basis, middle = parts
    if not isinstance(middle, Diagonal) or positive_semidefinite not in properties_of(middle):
        return None
    return basis, middle


def _psd_sqrt(middle):
    values = middle.in_orientation(middle.values)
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


@factorization(
    factored_forms.isometric,
    where=_ridge,
    forms=lambda a: factored_forms.stored_matrix(a.rows[0][0]),
    proof="Structax.WhiteningQR.ridge_svd",
    reference=MATRIX_COMPUTATIONS + ", §5.2",
)
def stacked_qr_ridge(a: Block, forms: Any) -> Operator:
    """Thin QR of [X; P] followed by the SVD of R supports deficient designs and cutoffs."""
    dtype = working_precision(a)
    upper = k.astype(forms[0].in_orientation(forms[0].matrix), dtype=dtype)
    lower = a.rows[1][0]
    if lower is None:
        raise Unsupported("the penalty block is missing")
    penalty = k.astype(ask(diagonal(lower)), dtype=dtype)
    q, r = k.qr(k.concatenate((upper, k.diag(penalty))))
    u, values, vh = k.svd(r)
    left = k.matmul(q, u)
    valid = require(k.all(k.isfinite(values)) & k.all(k.isfinite(left)) & k.all(k.isfinite(vh)))
    form = (
        orthonormal(guard(left, valid))
        @ diag(guard(values, valid))
        @ orthonormal(guard(vh.conj().T, valid)).H
    )
    # The least-squares variation needs the original block layout as well
    # as the fixed SVD used for the primal and adjoint fits.
    return Factored(a, form, valid, properties=a.properties)


@reduction(
    LeastSquares, batchable=True, where=_ridge, proof=PROOF + "ridge_normal", squares_condition=True
)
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
    _, basis, core, _, _ = _qr_parts(a)
    requests = (factored_forms.FormRequest(basis, factored_forms.dense),)
    if not isinstance(core, (Diagonal, Identity)):
        requests += (factored_forms.FormRequest(core, factored_forms.sqrt_factor),)
    return requests


def _stacked_r(upper, diagonal_root):
    """Householder QR with the diagonal rows implicit for a thin update.

    At column j only the diagonal pivot d and the residual panel column x
    participate. With h = ‖[d; x]‖, the new row is [h, xᴴ B / h] and
    the trailing panel becomes B - x (xᴴ B / h) / (h + d). Keep the
    column positions fixed so a scan stores only the panel and R.
    """
    rank, n = upper.shape
    # For wider panels, the backend blocked QR amortizes the diagonal storage.
    if not int(rank) or 4 * int(rank) > int(n):
        return k.qr(k.concatenate((upper, k.diag(diagonal_root))))[1]
    limit = current().dense_entry_limit
    if limit is not None and int(n) ** 2 > limit:
        raise Unsupported("the triangular QR root exceeds Limits.max_dense_entries")

    def step(panel, d, index):
        column = k.gather(panel.T, index)[0]
        h = length(k.concatenate((d[None], column)))
        safe = k.where(h > 0, h, 1)
        unit = column / safe
        positions = k.arange(panel, n=n)
        tail = k.where(positions > index[0], panel, 0)
        row = k.matmul(k.conj(unit), tail)
        if int(rank) == 1:
            # Avoid subtracting almost equal rows for a tiny penalty.
            remaining = tail * (d / safe)
        else:
            remaining = tail - k.outer(unit / (1 + d / safe), row)
        return remaining, k.where(k.eq(positions, index[0]), h, row)

    _, r = semiseparable_factor_scan(step, upper, diagonal_root, k.arange(upper, n=n)[:, None])
    return r


@factorization(
    factored_forms.qr_sqrt_factor,
    where=lambda a: _qr_parts(a) is not None,
    forms=_qr_requests,
    proof="Structax.WhiteningQR.stacked_qr",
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
    diagonal_root = k.astype(
        _sqrt_weight(wd, roots) * guard(roots, valid), dtype=working_precision(a)
    )
    basis = k.astype(forms[0].in_orientation(forms[0].matrix), dtype=working_precision(a))
    upper = k.conj(k.transpose(basis)) * _sqrt_weight(wu, basis)
    if isinstance(core, Diagonal):
        upper = _psd_sqrt(core)[:, None] * upper
    elif not isinstance(core, Identity):
        upper = ask(apply(factored_forms.sqrt_factor.parts(forms[1])[0].H, upper))
    r = _stacked_r(upper, diagonal_root)
    pivots = k.diagonal(r)
    magnitude = k.abs(pivots)
    resolved = magnitude > 0
    if int(r.shape[0]):
        # A nonzero diagonal penalty supplies an independent row. Where it
        # vanishes, resolve the pivot against its own column before division.
        scale = k.max(k.abs(r), axis=0)
        tolerance = pivot_tolerance(upper.shape[0] + upper.shape[1], magnitude.dtype)
        resolved = resolved & ((k.abs(diagonal_root) > 0) | (magnitude > tolerance * scale))
    valid = require(k.all(k.isfinite(r)) & k.all(resolved))
    phase = pivots / k.where(magnitude > 0, magnitude, 1)
    r = guard(k.conj(phase)[:, None] * r, valid)
    factor = triangular(r, lower=False).H
    return factor @ factor.H


def _automatic_qr(a):
    return factored_forms.positive_diagonal_update(a) and _qr_parts(a) is not None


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


@derivative(SqrtFactor, differentiates_forms=True, proof=PROOF + "root_differential")
def sqrt_factor_pullback(query: SqrtFactor, value: Any, cotangent: Any) -> Pullback:
    """Differentiate the explicitly chosen covariance factor, keeping its gauge."""
    return Pullback({}, lambda a: k.real(k.sum(k.conj(cotangent) * value)))


@tangent(SqrtFactor, differentiates_forms=True, proof=PROOF + "root_differential")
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


def _projection_precision(x):
    """Accumulate before dividing the small complement by the shift."""
    from ...backends import backend_of

    dtype = "complex128" if x.dtype.kind == "c" else "float64"
    return x if backend_of().precision_requirement((dtype,)) else as_original(x, dtype)


def _resolved_contraction(terms, mass, scale, dtype):
    """Reserve half the significand after amplifying dot-product roundoff."""
    from ... import checks

    error = checks.cancellation_tolerance(terms, mass.dtype) * mass
    return error <= checks.tolerance(1, dtype, c=1) ** 0.5 * scale


def _exact_lift(coordinates):
    """A single signed power of two requires no rounding or accumulation."""
    magnitude = k.component_abs(coordinates)
    fraction, _ = k.frexp(k.max(magnitude, axis=0))
    count = k.sum(k.astype(k.ne(magnitude, 0), dtype=magnitude.dtype), axis=0)
    exact = k.eq(fraction, 0.5) & k.eq(count, 1)
    if coordinates.dtype.kind == "c":
        exact = exact & k.all(k.eq(coordinates.real, 0) | k.eq(coordinates.imag, 0), axis=0)
    return exact


def _resolved_projection(u, leading, complement, scaled, sigma):
    """Screen the error in U @ leading before amplifying it by 1 / sigma."""
    # Bound the largest row contraction separately for each RHS. For an
    # implicit isometry retain the bound from |U_ij| <= 1 without forming U.
    if u is not None and int(u.shape[1]) == 1:
        mass = k.max(k.abs(u)) * k.abs(leading[0])
    elif u is not None:
        mass = k.max(k.abs(u) @ k.abs(leading), axis=0)
    else:
        mass = k.sum(k.abs(leading.real) + k.abs(leading.imag), axis=0)
    # Compare in RHS units to avoid overflow for small shifts.
    scale = k.maximum(k.max(k.abs(complement), axis=0), k.abs(sigma) * k.max(k.abs(scaled), axis=0))
    resolved = _resolved_contraction(leading.shape[0], mass, scale, leading.dtype)
    return _exact_lift(leading) | resolved


def _block_projection(u, x=None):
    """Sum UᴴX or the diagonal of UᴴU over the same four row panels."""

    def panel(lo, hi):
        rows = u[lo:hi]
        return k.sum_squares(rows) if x is None else rows.conj().T @ x[lo:hi]

    def half(lo, hi):
        mid = (lo + hi) // 2
        return panel(lo, mid) + panel(mid, hi)

    n = int(u.shape[0])
    if n < 4:
        return panel(0, n)
    return half(0, n // 2) + half(n // 2, n)


def _resolved_block(u, coordinates, residual, range_scale=None):
    from ... import checks

    # Bound the largest row contraction by max_i ||U_i||₂ ||c||₂.
    # Only the isometry has bounded entries. Never square unscaled RHS data.
    if int(u.shape[1]) == 1:
        mass = k.max(k.abs(u)) * k.abs(coordinates[0])
    else:
        mass = k.sqrt(k.max(k.sum_squares(u.T))) * checks.column_norm(coordinates)
    scale = k.max(k.abs(residual), axis=0)
    if range_scale is not None:
        scale = k.maximum(scale, range_scale)
    # Screen loss of half the significand from rounding the lift, in RHS
    # units. The solve's independent backward-error check covers accumulation.
    eps = checks.tolerance(1, coordinates.dtype, c=1)
    return eps**0.5 * mass <= scale


def _block_inverse_action(u, sigma, shifted, vector, unit_shift):
    """Fuse the two lifts of the split inverse for a wide block of columns."""
    rank = u.shape[1]
    if int(rank) == 1:
        # Reproject the small residual to remove the first projection's
        # range error before amplifying it by the reciprocal shift.
        coordinates = u.conj().T @ vector
        residual = vector - u @ coordinates
        scaled = coordinates / shifted
        correction = u.conj().T @ residual
        result = residual / sigma + u @ (scaled - correction / sigma)
        resolved = _resolved_block(u, coordinates, residual, k.abs(sigma * scaled[0]))
        valid = require(_exact_lift(coordinates) | resolved, per_column=True)
        return guard(result, valid)

    coordinates = _block_projection(u, vector)
    if unit_shift:
        # No amplification by the reciprocal shift. Screen cancellation
        # from large weights in the fused result itself.
        residual = vector - u @ (coordinates - coordinates / shifted[:, None])
        resolved = _resolved_block(u, coordinates, residual)
        return guard(residual, require(resolved, per_column=True))

    # Correct the stored column lengths without forming a full Gram matrix.
    coordinates = coordinates / _block_projection(u)[:, None]
    # For a single power-of-two coordinate keep the range term outside
    # the subtraction. Its lift is exact even at extreme contrast.
    inverse = 1 / shifted[:, None]
    rate = k.sum(k.where(k.ne(coordinates, 0), inverse, 0), axis=0)
    exact = _exact_lift(coordinates) & (k.abs(sigma * rate) <= 0.5)
    rate = k.where(exact, rate, 0)
    # For any rate a, P = U (1 - sigma / shifted) c / (1 - sigma a)
    # gives (B - P) / sigma + a P. Keep the denominator away from zero.
    correction = (inverse - rate) / (1 - sigma * rate)
    projected = u @ (coordinates - sigma * (correction * coordinates))
    residual = vector - projected
    resolved = _resolved_block(u, coordinates, residual)
    return guard(residual / sigma + rate * projected, require(exact | resolved, per_column=True))


def _split_inverse_action(a, vector):
    from ...fields import literal_one

    basis, sigma, shifted = _shifted_thin_data(a)
    u = None
    if isinstance(basis, (Dense, Orthonormal)):
        u = _projection_precision(basis.in_orientation(basis.matrix))
        vector = _projection_precision(vector)
        # Fuse the two lifts for wide blocks. Keep direct reprojection
        # for small blocks where it is inexpensive.
        rank = int(u.shape[1])
        if vector.ndim == 2 and rank and int(vector.shape[1]) > max(2, rank // 2):
            shift = a.weights[0 if isinstance(a.terms[0], Identity) else 1]
            return _block_inverse_action(u, sigma, shifted, vector, literal_one(shift))

    def project(x) -> Any:
        return u.conj().T @ x if u is not None else ask(apply(basis.H, x), per_column=True)

    def lift(x):
        return u @ x if u is not None else ask(apply(basis, x), per_column=True)

    coordinates = project(vector)
    scaled = coordinates / (shifted if vector.ndim == 1 else shifted[:, None])
    wide = vector.real.dtype.itemsize >= 8
    if wide and u is not None and vector.ndim == 2 and int(vector.shape[1]) >= int(u.shape[1]):
        # Share the second projection across a block of RHS columns:
        # (I - UUᴴ)²b = b - U(2I - UᴴU)c.
        corrected = 2 * coordinates - (u.conj().T @ u) @ coordinates
        return lift(scaled) + (vector - lift(corrected)) / sigma

    leading = coordinates
    if not wide and int(basis.shape[1]):
        # Split off the leading bits on a common grid per RHS. In particular
        # a rounded projection of a basis column can have spurious O(eps)
        # coordinates. Multiplying those back into U before subtracting
        # would leave O(eps) noise outside the span.
        largest = k.max(k.component_abs(coordinates), axis=0)
        _, exponent = k.frexp(largest)
        scale = k.ldexp(k.ones(largest.shape, dtype=largest.dtype), exponent + 3)
        scale = k.where(k.isfinite(scale), scale, 0)
        if coordinates.dtype.kind == "c":
            scale = scale + 1j * scale
        leading = (coordinates + scale) - scale
    # (I - UUᴴ)(b - U leading) = (I - UUᴴ)b. Reprojection suppresses
    # the first-order error from the rounded isometry.
    residual = vector - lift(leading)
    complement = residual - lift(project(residual))
    result = lift(scaled) + complement / sigma
    if not wide and int(basis.shape[1]):
        resolved = _resolved_projection(u, leading, complement, scaled, sigma)
        result = guard(result, require(resolved, per_column=True))
    return result


def _complement_diagonal(u):
    # The leverage scores sum to r. Recompute the r largest as
    # ‖(I - UUᴴ)eᵢ‖², avoiding subtraction near one without forming I.
    n, rank = u.shape
    leverage = k.sum_squares(u.T)
    order = k.argsort(-leverage)
    high = order[:rank]
    columns = k.one_hot(high, n=n, dtype=u.dtype).T
    residual = columns - u @ k.gather(u, high).conj().T
    low = 1 - k.gather(leverage, order[rank:])
    return k.scatter_add(k.concatenate((k.sum_squares(residual), low)), order, n=n)


@reduction(
    Apply,
    batchable=True,
    where=lambda a: _shifted_thin_parts(a.operand) is not None,
    proof="Structax.PushThrough.shifted_inverse_split",
)
def solve_shifted_thin(a: Inverse, vector):
    """Split the two subspaces before scaling.

    Expanding the complement gives `Structax.PushThrough.shifted_inverse`.
    """
    return as_original(
        _split_inverse_action(a.operand, vector),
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
    proof="Structax.PushThrough.shifted_inverse_diagonal_split",
)
def diagonal_shifted_thin_inverse(a: Inverse, offset: int):
    """Use `Structax.PushThrough.shifted_inverse_entry_split` for arbitrary offsets.

    Expanding the main diagonal gives `Structax.PushThrough.shifted_inverse_diagonal`.
    """
    basis, sigma, shifted = _shifted_thin_data(a.operand)
    if isinstance(basis, (Dense, Orthonormal)):
        u = _projection_precision(basis.in_orientation(basis.matrix))
        row, col, count = diagonal(a, offset).span()
        left, right = u[row : row + count], u[col : col + count].conj()
        products = left * right
        weighted = products / shifted[None, :]
        values = k.sum(weighted, axis=1)
        if offset:
            complement = -k.sum(products, axis=1)
            # The requested diagonal has one status. Compare infinity norms
            # so one near-zero entry need not resolve relative to itself.
            if int(count):
                mass = k.max(k.sum(k.abs(products), axis=1))
                scale = k.max(k.abs(complement) + k.abs(sigma) * k.sum(k.abs(weighted), axis=1))
                resolved = _resolved_contraction(u.shape[1], mass, scale, shifted.dtype)
                complement = guard(complement, require(resolved))
        else:
            complement = _complement_diagonal(u)
    else:
        values = ask(diagonal(basis @ diag(1 / shifted) @ basis.H, offset))
        projected: Any = ask(diagonal(basis @ basis.H, offset))
        complement = -projected if offset else 1 - projected
    return as_original(values + complement / sigma, diagonal(a, offset).output_spec(frozenset())[1])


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
    stacked_qr_ridge,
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
