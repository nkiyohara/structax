"""Tangents and pullbacks of eigenpairs and singular triplets."""

from ... import checks, kernels
from ...calculus.derivatives import operator_variation
from ...errors import Unsupported
from ...ir import ask, guard, require
from ...properties import hermitian
from ...queries import solve
from ...rules.core import Pullback, derivative, properties_of, tangent
from ._common import _action, _adjoint, _at_pivot, _nonzero, _phase_pivot
from .queries import Eigenpairs, SingularTriplets
from .svd import diagonal_metric_triplets, metric_singular_triplets

_KATO = "T. Kato, Perturbation Theory for Linear Operators"


_SVD_DERIVATIVE = "G. W. Stewart, SVD Perturbation Theory, in SVD and Signal Processing II (1991)"


def _off_diagonal_gap(values, size):
    """Return normalized gaps λⱼ − λᵢ and their separation in working precision."""
    scale = _nonzero(kernels.max(kernels.abs(values)))
    normalized = values / scale
    gap = normalized[None, :] - normalized[:, None]
    index = kernels.arange(values, n=values.shape[0])
    diagonal = kernels.eq(index[:, None], index)
    rounding = checks.gap_tolerance(size, values.dtype)
    separated = kernels.all(kernels.where(diagonal, True, kernels.abs(gap) > rounding))
    divisor = kernels.where(diagonal, 1, kernels.where(kernels.abs(gap) > rounding, gap, 1))
    return normalized, divisor, diagonal, scale, separated


def _phase_variation(vectors, change):
    """Differentiate the phase convention at its current pivot."""
    pivot, magnitude, threshold = _phase_pivot(vectors)
    at_pivot = _at_pivot(vectors, pivot).real
    rows = kernels.arange(vectors, n=vectors.shape[0])[:, None]
    index = kernels.sum(kernels.where(pivot, rows, 0), axis=0)
    rounding = checks.structure_tolerance(vectors.shape[0], vectors.dtype)
    boundary = kernels.abs(magnitude - threshold) <= rounding * threshold
    fixed = kernels.all(kernels.where(rows <= index, kernels.eq(boundary, False), True))
    phase = 0
    if vectors.dtype.kind == "c":
        phase = -1j * (_at_pivot(change, pivot).imag / _nonzero(at_pivot))
    return phase, require(fixed & kernels.all(at_pivot > 0))


def _eigenpair_change(projected, values, vectors):
    if not int(values.shape[0]):
        return kernels.diagonal(projected).real, projected
    _, gaps, diagonal, scale, separated = _off_diagonal_gap(values, vectors.shape[0])
    # The projection onto Hermitian directions is also used in the pullback.
    projected = (projected + _adjoint(projected)) / 2
    rotation = kernels.where(diagonal, 0, (projected / scale) / gaps)
    change = vectors @ rotation
    phase, fixed = _phase_variation(vectors, change)
    return kernels.diagonal(projected).real, guard(
        change + vectors * phase, require(separated), fixed
    )


def _svd_rotations(projected, values, size):
    """Skew basis velocities for a positive, separated diagonal singular core."""
    normalized, gaps, diagonal, scale, separated = _off_diagonal_gap(values, size)
    positive = normalized > checks.pivot_tolerance(size, values.dtype)
    sigma = kernels.where(positive, normalized, 1)
    p = projected / scale
    ph = _adjoint(p)
    si, sj = normalized[:, None], normalized[None, :]
    # (σⱼ² − σᵢ²) = (σⱼ − σᵢ)(σⱼ + σᵢ) in units of σ_max².
    sums = si + sj
    denominator = gaps * _nonzero(sums)
    left_rotation = kernels.where(diagonal, 0, (sj * p + si * ph) / denominator)
    right_rotation = kernels.where(diagonal, 0, (si * p + sj * ph) / denominator)
    if projected.dtype.kind == "c":
        left_rotation = kernels.where(
            diagonal, 1j * kernels.diagonal(p).imag / sigma, left_rotation
        )
    valid = require(separated & kernels.all(positive))
    return left_rotation, right_rotation, scale, sigma, valid


def _svd_change(left_image, right_image, left, values, right):
    if not int(values.shape[0]):
        return left_image, kernels.diagonal(_adjoint(left) @ left_image).real, right_image
    size = max(left.shape[0], right.shape[0], key=int)
    projected = _adjoint(left) @ left_image
    left_rotation, right_rotation, scale, sigma, valid = _svd_rotations(projected, values, size)
    p = projected / scale
    du, dv = left @ left_rotation, right @ right_rotation
    if left.shape[0] > values.shape[0]:
        du = du + ((left_image / scale) - left @ p) / sigma
    if right.shape[0] > values.shape[0]:
        dv = dv + ((right_image / scale) - right @ _adjoint(p)) / sigma

    phase, fixed = _phase_variation(right, dv)
    return (
        du + left * phase,
        guard(kernels.diagonal(projected).real, valid, fixed),
        dv + right * phase,
    )


def _full_exact(query):
    return query.method is None and query.k is None and query.metric is None


def _exact(query):
    return query.method is None


def _require_hermitian(values):
    if values.dtype.kind == "c":
        raise Unsupported("eigenpair differentiation needs a full Hermitian spectrum")


def _pair(cotangents, changes):
    return sum(
        kernels.sum((bar.conj() * dx).real) for bar, dx in zip(cotangents, changes, strict=True)
    )


def _metric_change(a, fixed, held):
    """Differentiate both equations in the metric frames, including dM and dN."""
    u, s, v, mu = (held[name] for name in ("left", "values", "right", "mu"))
    if not int(s.shape[0]):
        return u * 0, s * 0, v * 0
    image = operator_variation(fixed.coefficient, a.coefficient, v)
    dm = _adjoint(u) @ operator_variation(fixed.left, a.left, u)
    dn_v = operator_variation(fixed.right, a.right, v)
    dn = _adjoint(v) @ dn_v
    projected = _adjoint(mu) @ image
    # In instantaneous orthonormal frames the symmetric metric velocities
    # are half the respective Gram variations.
    core = projected + (dm * s - s[:, None] * dn) / 2
    du, dv, _, _, resolved = _svd_rotations(core, s, max(a.shape, key=int))
    ds = kernels.diagonal(core).real
    du, dv = u @ (du - dm / 2), v @ (dv - dn / 2)
    if u.shape[0] > s.shape[0]:
        du += (image - u @ projected) / s
    if v.shape[0] > s.shape[0]:
        rhs = operator_variation(fixed.coefficient.H, a.coefficient.H, mu) - dn_v * s
        dv += (ask(solve(fixed.right, rhs)) - v @ (_adjoint(v) @ rhs)) / s
    phase, valid = _phase_variation(v, dv)
    return du + u * phase, guard(ds, valid, resolved), dv + v * phase


def _wanted_triplets(parts, k):
    u, s, v = parts
    return u[:, :k], s[:k], v[:, :k]


@tangent(
    Eigenpairs,
    where=_full_exact,
    proof="Structax.Derivatives.eigenpairs",
    reference=_KATO,
)
def eigenpairs_tangent(query: Eigenpairs, value, d):
    """Differentiate the Hermitian eigenpair equations with the eigenbasis held fixed."""
    values, vectors = value
    _require_hermitian(values)
    projected = d(lambda q: _adjoint(vectors) @ _action(q.operator, vectors))
    return _eigenpair_change(projected, values, vectors)


@derivative(
    Eigenpairs,
    where=_full_exact,
    proof="Structax.Derivatives.eigenpairs",
    reference=_KATO,
)
def eigenpairs_pullback(query: Eigenpairs, value, cotangent):
    """Transpose the Hermitian eigenpair variation in the real inner product."""
    values, vectors = value
    _require_hermitian(values)

    def scalar(operator):
        projected = _adjoint(vectors) @ _action(operator, vectors)
        return _pair(cotangent, _eigenpair_change(projected, values, vectors))

    return Pullback({}, scalar)


def _operator_size(a, vectors):
    """A bound on ‖A‖, or its largest action on the eigenvectors when A gives none."""
    bound = a.norm_bound()
    if bound is not None:
        return bound
    return kernels.max(checks.column_norm(_action(a, vectors)) / checks.column_norm(vectors))


def _pencil_separation(fixed, values, vectors):
    """Whether each gap exceeds the rounding error of its two eigenvalues.

    The eigenvalue of K v = λ M v moves by at most ‖v‖² (‖δK‖ + |λ| ‖δM‖) with unit vᴴ M v.
    An ill-conditioned metric makes ‖v‖ large, where a gap that is clear relative to the
    largest eigenvalue can still be noise."""
    lengths = checks.column_norm(vectors)
    size = _operator_size(fixed.a, vectors) + kernels.abs(values) * _operator_size(fixed.b, vectors)
    radius = checks.gap_tolerance(vectors.shape[0], values.dtype) * size * lengths * lengths
    distance = kernels.abs(values[None, :] - values[:, None])
    index = kernels.arange(values, n=values.shape[0])
    diagonal = kernels.eq(index[:, None], index)
    return kernels.all(kernels.where(diagonal, True, distance > radius[None, :] + radius[:, None]))


def _pencil_projections(a, fixed, vectors):
    """Vᴴ dK V and Vᴴ dM V for the variations of the two members."""
    return tuple(
        _adjoint(vectors) @ operator_variation(member, varied, vectors)
        for member, varied in ((fixed.a, a.a), (fixed.b, a.b))
    )


def _pencil_change(projections, fixed, values, vectors):
    """Differentiate K V = M V Λ and Vᴴ M V = I with respect to both members.

    With P = Vᴴ dK V and Q = Vᴴ dM V, dλᵢ = Pᵢᵢ − λᵢ Qᵢᵢ and dV = V R, where
    Rᵢⱼ = (Pᵢⱼ − λⱼ Qᵢⱼ) / (λⱼ − λᵢ) and Rᵢᵢ = −Qᵢᵢ / 2 up to the column phase."""
    if not int(values.shape[0]):
        return values * 0, vectors * 0
    # The projection onto Hermitian directions is also used in the pullback.
    stiffness, metric = ((x + _adjoint(x)) / 2 for x in projections)
    _, gaps, diagonal, scale, separated = _off_diagonal_gap(values, vectors.shape[0])
    core = stiffness - metric * values
    rotation = kernels.where(diagonal, -metric / 2, (core / scale) / gaps)
    change = vectors @ rotation
    phase, fixed_phase = _phase_variation(vectors, change)
    valid = require(separated & _pencil_separation(fixed, values, vectors))
    return (
        guard(kernels.diagonal(core).real, valid, fixed_phase),
        change + vectors * phase,
    )


def _full_pencil(query):
    """A full exact Hermitian-definite spectrum. Other pencils have their own rules."""
    return (
        query.method is None
        and query.k is None
        and query.metric is not None
        and hermitian in properties_of(query.operator)
    )


@tangent(
    Eigenpairs,
    where=_full_pencil,
    proof="Structax.MatFuncKron.metric_eigenpairs",
    reference=_KATO,
)
def metric_eigenpairs_tangent(query: Eigenpairs, value, d):
    """Differentiate a Hermitian-definite pencil in both members, with the basis held fixed."""
    fixed, (values, vectors) = query.operator, value
    _require_hermitian(values)
    projections = tuple(
        d(lambda q: _pencil_projections(q.operator, fixed, vectors)[i]) for i in (0, 1)
    )
    return _pencil_change(projections, fixed, values, vectors)


@derivative(
    Eigenpairs,
    where=_full_pencil,
    proof="Structax.MatFuncKron.metric_eigenpairs",
    reference=_KATO,
)
def metric_eigenpairs_pullback(query: Eigenpairs, value, cotangent):
    """Transpose the variation of the pencil in the real inner product."""
    fixed, (values, vectors) = query.operator, value
    _require_hermitian(values)

    def scalar(a):
        projections = _pencil_projections(a, fixed, vectors)
        return _pair(cotangent, _pencil_change(projections, fixed, values, vectors))

    return Pullback({}, scalar)


@tangent(
    SingularTriplets,
    where=_exact,
    proof="Structax.Derivatives.singular_triplets",
    reference=_SVD_DERIVATIVE,
)
def singular_triplets_tangent(query: SingularTriplets, value, d, *, held):
    """Differentiate the two singular-vector equations with both bases held fixed."""
    left, values, right = (held["left"], held["values"], held["right"]) if held else value
    left_image = d(lambda q: _action(q.operator, right))
    right_image = d(lambda q: _action(q.operator.H, left))
    parts = _svd_change(left_image, right_image, left, values, right)
    return _wanted_triplets(parts, query.k)


@derivative(
    SingularTriplets,
    where=_exact,
    proof="Structax.Derivatives.singular_triplets",
    reference=_SVD_DERIVATIVE,
)
def singular_triplets_pullback(query: SingularTriplets, value, cotangent, *, held):
    """Transpose the thin SVD variation in the real inner product."""
    left, values, right = (held["left"], held["values"], held["right"]) if held else value

    def scalar(operator):
        parts = _svd_change(
            _action(operator, right), _action(operator.H, left), left, values, right
        )
        return _pair(cotangent, _wanted_triplets(parts, query.k))

    return Pullback({}, scalar)


@tangent(
    SingularTriplets,
    producers=(metric_singular_triplets, diagonal_metric_triplets),
    specializes=singular_triplets_tangent,
    proof="Structax.PolarSVD.metric_velocity",
)
def metric_triplets_tangent(query: SingularTriplets, value, d, *, held):
    """Differentiate the paired singular equations and metric normalizations together."""
    return tuple(
        d(lambda q: _wanted_triplets(_metric_change(q.operator, query.operator, held), q.k)[i])
        for i in range(3)
    )


@derivative(
    SingularTriplets,
    producers=(metric_singular_triplets, diagonal_metric_triplets),
    specializes=singular_triplets_pullback,
    proof="Structax.PolarSVD.metric_velocity",
)
def metric_triplets_pullback(query: SingularTriplets, value, cotangent, *, held):
    """Pair all three cotangents with the two-sided metric variation."""
    return Pullback(
        {},
        lambda a: _pair(
            cotangent, _wanted_triplets(_metric_change(a, query.operator, held), query.k)
        ),
    )
