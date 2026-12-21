"""Tangents and pullbacks of finite and homogeneous matrix pencil spectra.

Every rule holds the checked eigenvectors of the plan fixed. One inverse of the matrix of
left directions then serves all eigenvalues and eigenvectors, so a derivative costs O(n³).
"""

from .. import checks, kernels
from ..calculus.derivatives import operator_variation
from ..ir import ask, guard, require
from ..operators import Dense
from ..properties import hermitian
from ..queries import norm, solve, working_precision
from ..rules.core import Pullback, derivative, properties_of, tangent
from .pencils import relative_sizes
from .spectral._common import _action, _adjoint, _nonzero
from .spectral.derivatives import (
    _exact,
    _off_diagonal_gap,
    _pair,
    _pencil_separation,
    _phase_variation,
)
from .spectral.queries import (
    Eigenpairs,
    MetricEigenvalues,
    PencilEigenpairs,
    PencilEigenvalues,
)

_PROJECTIVE = "Structax.MatrixPencils.homogeneous_velocity"
_METRIC = "Structax.MatrixPencils.metric_velocity"
_REFERENCE = "Stewart & Sun, Matrix Perturbation Theory (1990), ch. VI"


def _images(a, fixed, vectors):
    """dA V and dB V with the eigenvectors V held fixed."""
    return tuple(operator_variation(x, dx, vectors) for x, dx in ((fixed.a, a.a), (fixed.b, a.b)))


def _left_directions(u):
    """The inverse of U, whose rows are the left eigenvectors."""
    return ask(solve(Dense(u), kernels.eye(n=u.shape[0], dtype=u.dtype)))


def _row_norms(x):
    return checks.column_norm(x.T)


def _isolated(distance, condition, dtype):
    """Whether each eigenvalue is farther from every other one than rounding moves them.

    For data of norm one, an eigenvalue with condition number κ moves by about κ ε. The two
    computed eigenvalues of a defective pencil can be √ε apart, but their condition numbers
    are then about 1/√ε. The bound has no factor n, since the rounding of the Schur form
    relative to the Frobenius norm does not grow with n.
    """
    index = kernels.arange(distance, n=distance.shape[0])
    floor = checks.gap_tolerance(1, dtype) * (condition[:, None] + condition)
    return kernels.all(kernels.where(kernels.eq(index[:, None], index), True, distance > floor))


def _homogeneous_change(query, pairs, vectors, *, basis):
    """The real-linear map from dA V and dB V to the change of every (α, β) and v.

    The unit vectors u satisfy A v = α u and B v = β u. With p = α / r, q = β / r and
    r² = |α|² + |β|², eliminating dα and dβ gives (p_j q_i − q_j p_i) r_j c_ji = −f_ji for
    dv_i = Σ_j v_j c_ji and F = U⁻¹ (dA V q − dB V p). Then dα = uᴴ (dA v + A dv) up to
    the common phase of α and β.
    """
    n, dtype = vectors.shape[0], vectors.dtype
    a = query.operator
    # Measure α and β against ‖A‖ and ‖B‖. All the computed β can be rounding of zero.
    power_a, power_b = (kernels.frexp(ask(norm(x)))[1] for x in (a.a, a.b))
    av = kernels.ldexp(_action(a.a, vectors), -power_a)
    bv = kernels.ldexp(_action(a.b, vectors), -power_b)
    alpha, beta = kernels.ldexp(pairs[0], -power_a), kernels.ldexp(pairs[1], -power_b)
    r = checks.column_norm(kernels.concatenate((alpha[None, :], beta[None, :])))
    p, q = alpha / _nonzero(r), beta / _nonzero(r)
    u = (av * p.conj() + bv * q.conj()) / _nonzero(r)
    inverse = _left_directions(u)
    index = kernels.arange(vectors, n=n)
    diagonal = kernels.eq(index[:, None], index)
    distance = p[:, None] * q - q[:, None] * p
    divisor = kernels.where(diagonal, 1, _nonzero(distance))
    statuses = [require(_isolated(kernels.abs(distance), _row_norms(inverse) / _nonzero(r), dtype))]

    size_a, size_b = relative_sizes(alpha, beta)
    finite = size_b >= size_a / 2
    pivot = kernels.where(finite, beta, alpha).real
    # At the switch between the two phases the pair jumps, unless it stays real.
    switch = kernels.abs(size_b - size_a / 2) <= checks.structure_tolerance(n, dtype)
    if working_precision(a).kind != "c":
        ratio = p * q.conj()
        switch = switch & (kernels.abs(ratio - kernels.abs(ratio)) > 0)
    statuses.append(require(kernels.all(kernels.eq(switch, False))))
    # The relative sizes need a largest |α| and |β| above zero. Where every β vanishes, a
    # change of B makes some β the largest and turns its pair to a real positive β, which
    # flips the sign or phase of α. Where every α vanishes, a change of A turns each pair
    # whose β is below half of the largest one to a real positive α.
    largest_a, largest_b = (kernels.max(kernels.abs(x)) for x in (pairs[0], pairs[1]))
    turns = kernels.where(
        kernels.eq(largest_b, 0),
        True,
        kernels.eq(largest_a, 0) & kernels.eq(kernels.all(size_b >= 1 / 2), False),
    )
    statuses.append(require(kernels.eq(turns, False)))
    overlap = _adjoint(vectors) @ vectors
    if basis:
        _, fixed = _phase_variation(vectors, vectors)
        statuses.append(fixed)

    def change(da, db):
        da, db = kernels.ldexp(da, -power_a), kernels.ldexp(db, -power_b)
        rhs = inverse @ (da * q - db * p)
        rotation = kernels.where(diagonal, 0, -(rhs / _nonzero(r)[:, None]) / divisor)
        # ‖v‖ = 1 fixes the real part of the diagonal, and the phase of v its imaginary part.
        rotation = rotation - _diagonal_matrix(
            kernels.sum(overlap.T * rotation, axis=0).real, dtype
        )
        moved = vectors @ rotation
        dalpha = kernels.sum(u.conj() * (da + av @ rotation), axis=0)
        dbeta = kernels.sum(u.conj() * (db + bv @ rotation), axis=0)
        turn = 1j * (kernels.where(finite, dbeta, dalpha).imag / _nonzero(pivot))
        dalpha, dbeta = dalpha - turn * alpha, dbeta - turn * beta
        dalpha, dbeta = kernels.ldexp(dalpha, power_a), kernels.ldexp(dbeta, power_b)
        dpairs = guard(kernels.concatenate((dalpha[None, :], dbeta[None, :])), *statuses)
        if not basis:
            return (dpairs,)
        phase, _ = _phase_variation(vectors, moved)
        return dpairs, moved + vectors * phase

    return change


def _diagonal_matrix(values, dtype):
    return kernels.eye(n=values.shape[0], dtype=dtype) * values


def _metric_change(query, values, vectors, *, basis):
    """The real-linear map from dK V and dM V to the change of every λ and v.

    For G = M V and R = G⁻¹ (dK V − dM V Λ), dλ_i = r_ii and dv_i = Σ_j v_j c_ji with
    c_ji = r_ji / (λ_i − λ_j). The diagonal of c keeps vᴴ M v = 1 and the phase of v.
    """
    n, dtype = vectors.shape[0], vectors.dtype
    a = query.operator
    image = _action(a.b, vectors)
    real = values.dtype.kind != "c"
    inverse = _adjoint(vectors) if real else _left_directions(image)
    normalized, gaps, diagonal, scale, separated = _off_diagonal_gap(values, n)
    statuses = [require(separated)]
    gram = _adjoint(vectors) @ image
    if real:
        # As for the Hermitian-definite eigenpairs: an ill-conditioned metric widens the
        # gap that rounding can close.
        statuses.append(require(_pencil_separation(a, values, vectors)))
    else:
        # With M = L Lᴴ, the matrix C = L⁻¹ K L⁻ᴴ has the eigenvectors W = Lᴴ V. The rows of
        # W⁻¹ give the condition numbers, and ‖C‖² = tr((Wᴴ W)⁻¹ Λᴴ Wᴴ W Λ).
        inverse_gram = inverse @ _action(a.b, _adjoint(inverse))
        condition = kernels.diagonal(inverse_gram).real
        condition = kernels.sqrt(kernels.where(condition > 0, condition, 1))
        weighted = normalized.conj()[:, None] * gram * normalized
        size = kernels.sqrt(kernels.maximum(kernels.sum(inverse_gram.T * weighted).real, 1))
        distance = kernels.abs(normalized[None, :] - normalized[:, None])
        statuses.append(require(_isolated(distance, size * condition, dtype)))
        # The spectrum is in decreasing magnitude order, so a tie can exchange two values.
        size = kernels.abs(normalized)
        tied = size[:-1] - size[1:] <= checks.gap_tolerance(n, dtype)
        statuses.append(require(kernels.all(kernels.eq(tied, False))))
    if basis:
        _, fixed = _phase_variation(vectors, vectors)
        statuses.append(fixed)

    def change(dk, dm):
        if real:
            # Only the Hermitian parts of dK and dM are directions of a definite pencil.
            dk, weight = (_adjoint(vectors) @ x for x in (dk, dm))
            dk, weight = (dk + _adjoint(dk)) / 2, (weight + _adjoint(weight)) / 2
            rhs = dk - weight * values
        else:
            weight = _adjoint(vectors) @ dm
            rhs = inverse @ (dk - dm * values)
        dvalues = kernels.diagonal(rhs)
        dvalues = guard(dvalues.real if real else dvalues, *statuses)
        if not basis:
            return (dvalues,)
        rotation = kernels.where(diagonal, 0, (rhs / scale) / gaps)
        norms = kernels.diagonal(weight).real / 2 + kernels.sum(gram.T * rotation, axis=0).real
        moved = vectors @ rotation - vectors * norms
        phase, _ = _phase_variation(vectors, moved)
        return dvalues, moved + vectors * phase

    return change


def _full_metric(query):
    return _exact(query) and query.k is None and getattr(query, "metric", True) is not None


def _general_metric(query):
    """A full exact spectrum with a metric whose coefficient is not Hermitian.

    The Hermitian-definite eigenpairs have their own rules in the spectral package."""
    return _full_metric(query) and hermitian not in properties_of(query.operator)


def _empty(query):
    return not int(query.operator.shape[0])


def _zero_change(*values):
    return lambda *_: tuple(x * 0 for x in values)


def _tangent(query, change, vectors, d):
    images = tuple(d(lambda q: _images(q.operator, query.operator, vectors)[i]) for i in range(2))
    return change(*images)


def _pullback(query, change, vectors, cotangents):
    def scalar(operator):
        return _pair(cotangents, change(*_images(operator, query.operator, vectors)))

    return Pullback({}, scalar)


def _homogeneous(query, pairs, vectors, *, basis):
    if _empty(query):
        return _zero_change(*((pairs, vectors) if basis else (pairs,)))
    return _homogeneous_change(query, pairs, vectors, basis=basis)


def _metric(query, values, vectors, *, basis):
    if _empty(query):
        return _zero_change(*((values, vectors) if basis else (values,)))
    return _metric_change(query, values, vectors, basis=basis)


@tangent(PencilEigenpairs, proof=_PROJECTIVE, reference=_REFERENCE)
def homogeneous_eigenpairs_tangent(query: PencilEigenpairs, value, d):
    """Differentiate β A v = α B v, also at an infinite eigenvalue."""
    pairs, vectors = value
    return _tangent(query, _homogeneous(query, pairs, vectors, basis=True), vectors, d)


@derivative(PencilEigenpairs, proof=_PROJECTIVE, reference=_REFERENCE)
def homogeneous_eigenpairs_pullback(query: PencilEigenpairs, value, cotangent):
    """Transpose the projective eigenpair variation in the real inner product."""
    pairs, vectors = value
    return _pullback(query, _homogeneous(query, pairs, vectors, basis=True), vectors, cotangent)


@tangent(PencilEigenvalues, proof=_PROJECTIVE, reference=_REFERENCE)
def homogeneous_eigenvalues_tangent(query: PencilEigenvalues, value, d, *, held):
    """Differentiate (α, β) with the held eigenvectors. Their phase plays no role."""
    vectors = held["vectors"]
    return _tangent(query, _homogeneous(query, value, vectors, basis=False), vectors, d)[0]


@derivative(PencilEigenvalues, proof=_PROJECTIVE, reference=_REFERENCE)
def homogeneous_eigenvalues_pullback(query: PencilEigenvalues, value, cotangent, *, held):
    """Transpose the variation of (α, β) with the held eigenvectors."""
    vectors = held["vectors"]
    return _pullback(query, _homogeneous(query, value, vectors, basis=False), vectors, (cotangent,))


@tangent(Eigenpairs, where=_general_metric, proof=_METRIC, reference=_REFERENCE)
def general_metric_eigenpairs_tangent(query: Eigenpairs, value, d):
    """Differentiate K v = λ M v and vᴴ M v = 1 together."""
    values, vectors = value
    return _tangent(query, _metric(query, values, vectors, basis=True), vectors, d)


@derivative(Eigenpairs, where=_general_metric, proof=_METRIC, reference=_REFERENCE)
def general_metric_eigenpairs_pullback(query: Eigenpairs, value, cotangent):
    """Transpose the metric eigenpair variation in the real inner product."""
    values, vectors = value
    return _pullback(query, _metric(query, values, vectors, basis=True), vectors, cotangent)


@tangent(MetricEigenvalues, where=_full_metric, proof=_METRIC, reference=_REFERENCE)
def metric_eigenvalues_tangent(query: MetricEigenvalues, value, d, *, held):
    """dλ = wᴴ (dK − λ dM) v for the left eigenvector w with wᴴ M v = 1."""
    vectors = held["vectors"]
    return _tangent(query, _metric(query, value, vectors, basis=False), vectors, d)[0]


@derivative(MetricEigenvalues, where=_full_metric, proof=_METRIC, reference=_REFERENCE)
def metric_eigenvalues_pullback(query: MetricEigenvalues, value, cotangent, *, held):
    """Transpose dλ = wᴴ (dK − λ dM) v with the held eigenvectors."""
    vectors = held["vectors"]
    return _pullback(query, _metric(query, value, vectors, basis=False), vectors, (cotangent,))


rules = (
    homogeneous_eigenpairs_tangent,
    homogeneous_eigenpairs_pullback,
    homogeneous_eigenvalues_tangent,
    homogeneous_eigenvalues_pullback,
    general_metric_eigenpairs_tangent,
    general_metric_eigenpairs_pullback,
    metric_eigenvalues_tangent,
    metric_eigenvalues_pullback,
)
