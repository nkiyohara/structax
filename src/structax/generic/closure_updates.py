"""Solves, determinants and samples through low-rank updates."""

from functools import reduce
from math import isfinite, log, sqrt
from operator import matmul
from typing import Any

from .. import kernels
from ..calculus.closure_parts import Array, determinant_of_part, weighted_dense_parts
from ..calculus.closure_parts import selected_principal as _selected_principal
from ..calculus.factorizations import diagonal_values as _diagonal_values
from ..calculus.second import bordered_core
from ..calculus.update_parts import (
    LowRankChoice,
    adjoint_update_bases,
    hermitian_update_core,
    lowrank_choices,
    lowrank_core,
    lowrank_factors,
    lowrank_gram_root,
    positive_capacitance,
    weighted_lowrank_parts,
)
from ..checks import hermitian_pairs, pivot_tolerance, structure_tolerance
from ..errors import Unsupported
from ..fields import literal_one
from ..ir import ask, guard, require, verify_promise
from ..operators import (
    Dense,
    Diagonal,
    Identity,
    Inverse,
    Kronecker,
    Operator,
    Product,
    Selection,
    Sum,
    Triangular,
    diag,
    identity,
    inv,
    operators_in,
    same,
)
from ..properties import hermitian, positive_definite, positive_semidefinite
from ..queries import (
    Apply,
    LogAbsDet,
    LogDet,
    Sample,
    SLogDet,
    apply,
    dense_entries,
    diagonal,
    logabsdet,
    logdet,
    slogdet,
    solve,
    working_precision,
)
from ..result import Status
from ..rules import core
from ..rules import forms as factored_forms
from ..rules.core import factorization, reduction
from ..rules.forwarding import as_original


@reduction(
    SLogDet,
    choices=lowrank_choices,
    proof="Structax.Updates.matrix_determinant_lemma",
    reference="D. A. Harville, Matrix Algebra From a Statistician's Perspective, Thm 18.1.1",
)
def determinant_lemma(a: Sum, *, choice: LowRankChoice) -> tuple[Array, Array]:
    """det(A + w X Y) = det(A) · det(I + w Y A⁻¹ X) for a low-rank update."""
    return _factored_update_determinant(a, *weighted_lowrank_parts(a, choice))


def _factored_update_determinant(a, base, left, middle, right, weight):
    left, right = lowrank_factors(left, middle, right)
    phase, magnitude = determinant_of_part(base, a)
    core = lowrank_core(base, left, right, weight, a.dtype)
    small_phase, small_magnitude = determinant_of_part(core, a)
    valid = require(kernels.abs(phase) > 0)
    return guard(phase * small_phase, valid), guard(magnitude + small_magnitude, valid)


_HAYNSWORTH = (
    "E. V. Haynsworth, Determination of the inertia of a partitioned Hermitian matrix, 1968"
)


@reduction(
    LogDet,
    when=hermitian,
    choices=lowrank_choices,
    proof="Structax.Updates.logdet_update",
    reference=_HAYNSWORTH,
)
def logdet_lowrank_update(a: Sum, *, choice: LowRankChoice) -> Array:
    """For positive definite A, put G = Uᴴ A⁻¹ U. Then A + U C Uᴴ is positive definite
    exactly when I + G¹ᐟ² C G¹ᐟ² is. Their log determinants differ by log det A.
    For C = s I the small matrix simplifies to I + s G.
    For a positive diagonal base and C = I, `Structax.IR.Woodbury.Joint.logdet`
    derives this value from the lower triangle of the solve's Cholesky factor."""
    base, basis, middle, right, weight = weighted_lowrank_parts(a, choice)
    _require_positive_base(base, basis, right)
    small = positive_capacitance(base, basis, middle, right, weight)
    dtype = logdet(a).output_spec(frozenset())[1]
    base_magnitude = as_original(ask(logdet(base)), dtype)
    if small is None:
        small = hermitian_update_core(
            base,
            basis,
            middle,
            weight,
            a.dtype,
            definite=positive_definite in core.properties_of(a),
        )
    else:
        base_magnitude = base_magnitude + as_original(ask(logdet(middle)), dtype)
    magnitude = as_original(ask(logdet(small)), dtype)
    return guard(
        base_magnitude + magnitude,
        verify_promise(positive_definite, a, kernels.isfinite(magnitude)),
        *_selection_hermitian_status(a, base, basis, middle, weight),
    )


@reduction(
    LogDet,
    when=positive_definite,
    choices=lowrank_choices,
    proof="Structax.Updates.matrix_determinant_lemma",
)
def logdet_factored_update(a: Sum, *, choice: LowRankChoice) -> Array:
    """Use the determinant lemma for a positive definite sum with separate thin factors.

    On the shared diagonal-base LU route, `Structax.IR.Woodbury.Joint.sound`
    checks the reductions and permutation used with the solve. The sign test
    cannot establish the full positive-definite promise. With
    `Structax.IR.Woodbury.Joint.shared`, the solve and the determinant read one
    factorization witness, and `Structax.IR.Woodbury.shared` gives the solve alone.
    """
    base, left, middle, right, weight = weighted_lowrank_parts(a, choice)
    gram = adjoint_update_bases(left, right)
    if gram and positive_definite in core.properties_of(base):
        raise Unsupported("matching adjoints use the Hermitian capacitance matrix")
    if (
        gram
        and isinstance(base, Diagonal)
        and base.orientation == "plain"
        and isinstance(middle, Identity)
        and isinstance(left, Dense)
        and isinstance(right, Dense)
        and literal_one(weight)
        and int(left.shape[1]) > 1
    ):
        # Eliminating a tiny, unverified diagonal pivot can erase an entire
        # direction of the capacitance matrix. Eliminate only the remainder:
        # det(D+UV) = det(D_rest) det(B), with the small pivots inside B.
        d = base.values
        border, remainder, *_ = bordered_core(
            d, left.in_orientation(left.matrix), right.in_orientation(right.matrix)
        )
        sign, logs = determinant_of_part(diag(remainder), a)
        small_sign, small_logs = determinant_of_part(border, a)
        phase = sign * small_sign
        valid_base = kernels.all(kernels.isfinite(d) & kernels.ne(d, 0))
        magnitude = guard(logs + small_logs, require(valid_base))
    else:
        phase, magnitude = _factored_update_determinant(a, base, left, middle, right, weight)
    valid = kernels.abs(phase - 1) <= structure_tolerance(a.shape[0], magnitude.dtype)
    # A positive phase does not show that a stored factor promised Hermitian is.
    leaves = (_stored_hermitian(leaf, ask(dense_entries(leaf))) for leaf in _hermitian_leaves(a))
    return guard(magnitude, require(valid, Status.VIOLATED), *leaves)


def _require_positive_base(base, basis, right):
    if not adjoint_update_bases(basis, right):
        raise Unsupported("the update needs matching left and right factors")
    if positive_definite not in core.properties_of(base):
        raise Unsupported("the update needs a positive definite base")


def _diagonal_selection_gram(base, basis):
    return (
        isinstance(basis, Selection)
        and basis.orientation in ("plain", "conjugate")
        and factored_forms.diagonal_expression(base)
    )


def _selection_hermitian_status(a, base, basis, middle, weight):
    """A stored middle matrix lets us check Hermitian symmetry on the picked entries."""
    if not _diagonal_selection_gram(base, basis):
        return ()
    stored = weighted_dense_parts(middle)
    if stored is None:
        return ()
    middle, scale_weight = stored
    entries = (weight * scale_weight) * middle.in_orientation(middle.matrix)
    adjoint = kernels.conj(kernels.transpose(entries))
    scale = kernels.maximum(kernels.abs(entries), kernels.abs(adjoint))
    close = (
        kernels.abs(entries - adjoint) <= structure_tolerance(entries.shape[0], scale.dtype) * scale
    )
    used = ask(diagonal(basis.H @ basis)) > 0
    active = used[:, None] & used[None, :]
    holds = kernels.all(kernels.where(active, close, True))
    return (verify_promise(hermitian, a, holds),)


def _inverse_diagonal_root(root):
    """Reciprocate the diagonal square root on its active coordinates."""
    scale = kernels.real(ask(diagonal(root)))
    nonzero = scale > 0
    reciprocal = kernels.where(nonzero, 1 / kernels.where(nonzero, scale, 1), 0)
    return diag(reciprocal)


def _selection_update_choices(a):
    if not isinstance(a, Sum):
        return
    updates = [i for i, term in enumerate(a.terms) if not factored_forms.diagonal_expression(term)]
    if len(updates) != 1:
        return
    (update,) = updates
    term = a.terms[update]
    if not isinstance(term, Product) or not _selected_principal(term):
        return
    for label, i in lowrank_choices(a):
        if i == update:
            yield label, i


def _selection_update(a, choice):
    base, basis, middle, right, weight = weighted_lowrank_parts(a, choice)
    _require_positive_base(base, basis, right)
    return base, basis, middle, weight, hermitian_update_core(base, basis, middle, weight, a.dtype)


@reduction(
    Apply,
    batchable=True,
    when=positive_definite,
    choices=lambda a: _selection_update_choices(a.operand),
    proof="Structax.Closure.solve_whitened_update",
    reference=_HAYNSWORTH,
)
def solve_whitened_update(a: Inverse, vector: Array, *, choice: int) -> Array:
    """Woodbury with the Hermitian core M = I + H C H, H² = Uᴴ A⁻¹ U diagonal.
    The zero columns of U are inactive. On the other columns I + H² C = H M H⁻¹."""
    coefficient = a.operand
    base, basis, middle, weight, small = _selection_update(coefficient, choice)
    root = lowrank_gram_root(base, basis)
    reciprocal = _inverse_diagonal_root(root)
    solution = ask(solve(base, vector), per_column=True)
    coordinates = ask(apply(reciprocal @ basis.H, solution), per_column=True)
    solved = ask(solve(small, coordinates), per_column=True)
    correction = ask(apply(inv(base) @ basis @ middle @ root, solved), per_column=True)
    return guard(
        solution - (correction if literal_one(weight) else weight * correction),
        verify_promise(positive_definite, coefficient, kernels.isfinite(ask(logdet(small)))),
        require(kernels.isfinite(ask(logdet(base)))),
        *_selection_hermitian_status(coefficient, base, basis, middle, weight),
    )


def _selection_sample_forms(a):
    for _, choice in _selection_update_choices(a):
        base, basis, middle, _, weight = weighted_lowrank_parts(a, choice)
        small = hermitian_update_core(base, basis, middle, weight, a.dtype)
        yield (
            factored_forms.FormRequest(base, factored_forms.sqrt_factor),
            factored_forms.FormRequest(small, factored_forms.sqrt_factor),
        )


def _sample_selection_update(a, forms, key, count, choice, *, inverse):
    if key is None:
        raise Unsupported("a sample needs a random key")
    base, basis, middle, weight, small = _selection_update(a, choice)
    reciprocal = _inverse_diagonal_root(lowrank_gram_root(base, basis))
    (base_root,), (core_root,) = (factored_forms.sqrt_factor.parts(form) for form in forms)
    dtype = working_precision(a)
    base_key, core_key = kernels.split_key(key, count=2)
    initial = _standard_draw(base_key, base.shape[0], count, dtype)
    noise = _standard_draw(core_key, small.shape[0], count, dtype)
    whitened = inv(base_root) @ basis @ reciprocal
    coordinates = ask(apply(whitened.H, initial), per_column=True)
    draw = ask(apply(inv(core_root.H) if inverse else core_root, noise), per_column=True)
    updated = initial + ask(apply(whitened, draw - coordinates), per_column=True)
    value = ask(apply(inv(base_root.H) if inverse else base_root, updated), per_column=True)
    return guard(
        value,
        verify_promise(positive_definite, a, kernels.isfinite(ask(logdet(small)))),
        *_selection_hermitian_status(a, base, basis, middle, weight),
    )


def _standard_draw(key, n, count, dtype):
    return kernels.normal(key, shape=(n,) if count is None else (n, count), dtype=dtype)


_PATHWISE_CONDITIONING = "J. T. Wilson et al., Pathwise Conditioning of Gaussian Processes, 2021"


@reduction(
    Sample,
    when=positive_definite,
    choices=_selection_update_choices,
    forms=_selection_sample_forms,
    proof="Structax.Updates.sample_whitened",
    reference=_PATHWISE_CONDITIONING,
)
def sample_whitened_update(
    a: Sum, forms: Any, key: Array, num_samples: int | None, *, choice: int
) -> Array:
    """Replace the sampled base coordinates along the whitened update by an independent
    draw from the small covariance. The independent orthogonal complement stays standard."""
    return _sample_selection_update(a, forms, key, num_samples, choice, inverse=False)


@reduction(
    Sample,
    when=positive_definite,
    choices=lambda a: _selection_update_choices(a.operand),
    forms=lambda a: _selection_sample_forms(a.operand),
    proof="Structax.Updates.sample_whitened_inverse",
    reference=_PATHWISE_CONDITIONING,
)
def sample_inverse_whitened_update(
    a: Inverse, forms: Any, key: Array, num_samples: int | None, *, choice: int
) -> Array:
    """Replace the sampled inverse-base coordinates along the whitened update by an
    independent draw from the inverse of the small core."""
    return _sample_selection_update(a.operand, forms, key, num_samples, choice, inverse=True)


_RASMUSSEN = (
    "C. E. Rasmussen and C. K. I. Williams, Gaussian Processes for Machine Learning, 2006, "
    "Algorithms 3.1 and 3.2"
)


def _literal(weight, value) -> bool:
    return type(weight) in (int, float) and weight == value


def _semidefinite(a: Operator) -> bool:
    return positive_semidefinite in core.properties_of(a)


def _stored_diagonal(a: Operator) -> bool:
    return isinstance(a, (Diagonal, Identity))


def _triangular(root: Operator) -> bool:
    if isinstance(root, (Triangular, Diagonal, Identity)):
        return True
    return isinstance(root, Kronecker) and all(map(_triangular, root.factors))


def _stored_hermitian(a: Operator, entries: Array) -> Array:
    """`VIOLATED` where a stored A is not Hermitian. Cholesky reads one triangle."""
    finite = kernels.all(kernels.isfinite(entries))
    return verify_promise(hermitian, a, hermitian_pairs(entries) | ~finite)


def _hermitian_leaves(a: Operator) -> tuple[Dense, ...]:
    """The stored matrices in A that are promised Hermitian themselves, each once. The
    promise of a leaf is its own, so it is checked wherever the leaf occurs."""
    if isinstance(a, Dense):
        return (a,) if hermitian in core.properties_of(a) else ()
    leaves: list[Dense] = []
    for part in a.operands():
        for leaf in _hermitian_leaves(part):
            if not any(same(leaf, other) for other in leaves):
                leaves.append(leaf)
    return tuple(leaves)


def cholesky_checks(a: Operator, root: Operator) -> tuple[Any, ...]:
    """Statuses for a rule that consumes A = L Lᴴ in place of a promised positive
    definite A. Every pivot of a triangular L must exceed the rounding error of the
    largest, or the answer is `UNRESOLVED`: a singular A leaves a pivot of the size of
    √ε that a Cholesky factorization accepts. Every stored matrix promised Hermitian,
    A itself or one inside it such as a Kronecker factor, must be, or the answer is
    `VIOLATED`: Cholesky reads one triangle of each."""
    statuses = []
    n = int(root.shape[0])
    if n and _triangular(root):
        pivots = kernels.abs(ask(diagonal(root)))
        floor = sqrt(pivot_tolerance(n, pivots.dtype)) * kernels.max(pivots)
        statuses.append(require(kernels.all(kernels.isfinite(pivots) & (pivots > floor))))
    for leaf in _hermitian_leaves(a):
        statuses.append(_stored_hermitian(leaf, ask(dense_entries(leaf))))
    return tuple(statuses)


def laplace_parts(a: Operator) -> tuple[Any, Any, Operator, Operator, bool] | None:
    """(α, β, K, W, left) when `a` is α I + β K W, or α I + β W K with `left`, for positive
    literal weights and positive semidefinite K and W. When both factors are
    semidefinite either can play W. A stored diagonal is preferred, since its square
    root is free.

    A K that applies an inverse is refused. The capacitance matrix I + Vᴴ B⁻¹ V C of a
    low-rank update has that form, and the update rules already reach it: reading it
    again here would search every solve with B once more for each of its readings."""
    if not isinstance(a, Sum) or len(a.terms) != 2:
        return None
    readings = []
    for i in (0, 1):
        scale, term = a.terms[i], a.terms[1 - i]
        alpha, beta = a.weights[i], a.weights[1 - i]
        if not isinstance(scale, Identity) or not isinstance(term, Product):
            continue
        if not (factored_forms.positive_literal(alpha) and factored_forms.positive_literal(beta)):
            continue
        for left in (False, True):
            weight = term.factors[0] if left else term.factors[-1]
            kernel = reduce(matmul, term.factors[1:] if left else term.factors[:-1])
            if any(isinstance(part, Inverse) for part in operators_in(kernel)):
                continue
            if _semidefinite(weight) and _semidefinite(kernel) and _scale(alpha, beta):
                readings.append((alpha.real, beta.real, kernel, weight, left))
    return min(readings, key=lambda r: not _stored_diagonal(r[3]), default=None)


def _scale(alpha, beta) -> float:
    """√β / √α, which scales S in place of β/α on K: the ratio itself can underflow or
    overflow when the scaled core is of order one. Zero when it is not representable."""
    scale = sqrt(beta.real) / sqrt(alpha.real)
    return scale if isfinite(scale) and scale > 0 else 0.0


def _laplace_forms(a: Operator) -> tuple[factored_forms.FormRequest, ...]:
    parts = laplace_parts(a)
    return (
        () if parts is None else (factored_forms.FormRequest(parts[3], factored_forms.sqrt_factor),)
    )


@factorization(
    factored_forms.sqrt_factor,
    when=positive_semidefinite,
    where=lambda a: positive_definite not in core.properties_of(a),
    proof="Structax.Diagonal.root",
)
def sqrt_factor_semidefinite_diagonal(a: Diagonal) -> Operator:
    """diag(d) = S Sᴴ with S = diag(√d), for finite d ≥ 0. A zero entry keeps a zero
    column, and a negative or nonfinite entry is reported as `VIOLATED`."""
    values = _diagonal_values(a)
    entries = kernels.real(values)
    valid = kernels.isfinite(entries) & (entries >= 0) & kernels.eq(kernels.imag(values), 0)
    status = verify_promise(positive_semidefinite, a, kernels.all(valid))
    factor = diag(guard(kernels.sqrt(kernels.where(valid, entries, 0)), status))
    return factor @ factor.H


def _laplace_core(a: Operator, forms: Any):
    """α, K, the scaled root R = (√β / √α) S, the core T = I + Rᴴ K R of
    α I + β K S Sᴴ = α (I + K R Rᴴ), whether W multiplies from the left, and the status
    of T. The core is positive definite because K is positive semidefinite, which the
    planner infers from the promises on K, so they stay relied on. It is Hermitian only
    if K is, and its Cholesky factorization reads one triangle, so its stored entries
    are checked against the promise on K."""
    parts = laplace_parts(a)
    assert parts is not None
    alpha, beta, kernel, _, left = parts
    weight_root = factored_forms.sqrt_factor.parts(forms[0])
    assert weight_root is not None
    (root,) = weight_root
    scale = _scale(alpha, beta)
    if scale != 1:
        root = scale * root
    small = identity(root.shape[1], dtype=a.dtype) + root.H @ kernel @ root
    status = _stored_hermitian(kernel, ask(dense_entries(small)))
    return alpha, kernel, root, small, left, status


def _laplace_magnitude(a: Operator, forms: Any, dtype) -> Array:
    alpha, _, _, small, _, status = _laplace_core(a, forms)
    value = guard(as_original(ask(logdet(small)), dtype), status)
    return value + int(a.shape[0]) * log(alpha) if alpha != 1 else value


@reduction(
    LogAbsDet,
    where=lambda a: laplace_parts(a) is not None,
    forms=_laplace_forms,
    proof="Structax.ClosureIdentities.sylvester_det",
    reference=_RASMUSSEN,
)
def logabsdet_laplace(a: Sum, forms: Any) -> Array:
    """log |det(α I + β K W)| = n log α + log det(I + Rᴴ K R) for W = S Sᴴ and
    R = (√β / √α) S, and the same for α I + β W K. The core is Hermitian positive
    definite for positive semidefinite K, so a Cholesky factor replaces the LU of the
    nonsymmetric matrix. A diagonal W = diag(w) has S = diag(√w), and a negative weight
    is reported as `VIOLATED`. The matrix itself is not Hermitian, so `logdet` still
    refuses it."""
    return _laplace_magnitude(a, forms, logabsdet(a).output_spec(frozenset())[1])


@reduction(
    SLogDet,
    where=lambda a: laplace_parts(a) is not None,
    forms=_laplace_forms,
    proof="Structax.ClosureIdentities.sylvester_det",
    reference=_RASMUSSEN,
)
def slogdet_laplace(a: Sum, forms: Any) -> tuple[Array, Array]:
    """det(α I + β K W) is positive, so its phase is one and its magnitude is the log
    determinant of the same Hermitian core."""
    (_, phase_type), (_, real_type) = slogdet(a).output_spec(frozenset())
    magnitude = _laplace_magnitude(a, forms, real_type)
    return guard(kernels.ones((), dtype=phase_type), *magnitude.guards), magnitude


@reduction(
    Apply,
    batchable=True,
    where=lambda a: laplace_parts(a.operand) is not None,
    forms=lambda a: _laplace_forms(a.operand),
    proof="Structax.ClosureIdentities.sylvester_inverse",
    reference=_RASMUSSEN,
)
def solve_laplace(a: Inverse, forms: Any, vector: Array) -> Array:
    """(α I + β K S Sᴴ)⁻¹ y = (y − K R T⁻¹ Rᴴ y) / α with R = (√β / √α) S and the
    Hermitian core T = I + Rᴴ K R. For α I + β S Sᴴ K the correction is R T⁻¹ Rᴴ K y."""
    alpha, kernel, root, small, left, status = _laplace_core(a.operand, forms)
    coordinates = ask(apply(root.H @ kernel if left else root.H, vector), per_column=True)
    solved = ask(solve(small, coordinates), per_column=True)
    correction = ask(apply(root if left else kernel @ root, solved), per_column=True)
    value = guard(vector - correction, status)
    return value if alpha == 1 else value / alpha


def covariance_downdate(a: Operator) -> tuple[Operator, Operator, Operator, Inverse] | None:
    """(K, X, R, (X K Xᴴ + R)⁻¹) when `a` is K − K Xᴴ (X K Xᴴ + R)⁻¹ X K. R collects the
    other terms of the inverted sum, with their weights."""
    if not isinstance(a, Sum) or len(a.terms) != 2:
        return None
    for i in (0, 1):
        prior, update = a.terms[i], a.terms[1 - i]
        if not (_literal(a.weights[i], 1) and _literal(a.weights[1 - i], -1)):
            continue
        if not isinstance(update, Product) or len(update.factors) != 5:
            continue
        first, left, inverse, basis, last = update.factors
        if not (
            isinstance(inverse, Inverse)
            and same(first, prior)
            and same(last, prior)
            and factored_forms.adjoint_pair(basis, left)
        ):
            continue
        noise = _observation_noise(inverse.operand, basis, prior, left)
        if noise is not None:
            return prior, basis, noise, inverse
    return None


def _observation_noise(gram, basis, prior, adjoint):
    if not isinstance(gram, Sum) or len(gram.terms) < 2:
        return None
    for j, term in enumerate(gram.terms):
        if (
            _literal(gram.weights[j], 1)
            and isinstance(term, Product)
            and len(term.factors) == 3
            and all(map(same, term.factors, (basis, prior, adjoint)))
        ):
            weights = gram.weights[:j] + gram.weights[j + 1 :]
            terms = gram.terms[:j] + gram.terms[j + 1 :]
            if len(terms) == 1 and _literal(weights[0], 1):
                return terms[0]
            return Sum(weights, terms)
    return None


def _precision_update(a: Operator) -> bool:
    parts = covariance_downdate(a)
    return parts is not None and all(
        positive_definite in core.properties_of(part) for part in (parts[0], parts[2])
    )


def downdate_forms(a: Operator) -> tuple[factored_forms.FormRequest, ...]:
    """Cholesky factors of K and R in K − K Xᴴ (X K Xᴴ + R)⁻¹ X K."""
    parts = covariance_downdate(a)
    if parts is None:
        return ()
    prior, _, noise, _ = parts
    return tuple(
        factored_forms.FormRequest(part, factored_forms.sqrt_factor) for part in (prior, noise)
    )


def downdate_checks(a: Operator, forms: Any) -> tuple[Any, ...]:
    """The statuses of the factors of K and R that the downdate is computed from."""
    parts = covariance_downdate(a)
    assert parts is not None
    prior, _, noise, _ = parts
    statuses: tuple[Any, ...] = ()
    for part, form in zip((prior, noise), forms, strict=True):
        root = factored_forms.sqrt_factor.parts(form)
        assert root is not None
        statuses += cholesky_checks(part, root[0])
    return statuses


@reduction(
    LogDet,
    where=_precision_update,
    forms=downdate_forms,
    proof="Structax.ClosureIdentities.reverse_woodbury",
    reference=(
        "C. E. Rasmussen and C. K. I. Williams, Gaussian Processes for Machine Learning, 2006, "
        "eq. (A.9)"
    ),
)
def reverse_woodbury(a: Sum, forms: Any) -> Array:
    """K − K Xᴴ (X K Xᴴ + R)⁻¹ X K = (K⁻¹ + Xᴴ R⁻¹ X)⁻¹ for positive definite K and R, so
    its log determinant is −log det(K⁻¹ + Xᴴ R⁻¹ X), from a Cholesky factor of the
    precision update without forming the difference. A singular or non-Hermitian K or R
    would pass that factorization, so their own factors are checked."""
    parts = covariance_downdate(a)
    assert parts is not None
    prior, basis, noise, _ = parts
    precision = inv(prior) + basis.H @ inv(noise) @ basis
    dtype = logdet(a).output_spec(frozenset())[1]
    return guard(-as_original(ask(logdet(precision)), dtype), *downdate_checks(a, forms))


rules = (
    sample_whitened_update,
    sample_inverse_whitened_update,
    logdet_lowrank_update,
    logdet_factored_update,
    solve_whitened_update,
    determinant_lemma,
    sqrt_factor_semidefinite_diagonal,
    logabsdet_laplace,
    slogdet_laplace,
    solve_laplace,
    reverse_woodbury,
)
