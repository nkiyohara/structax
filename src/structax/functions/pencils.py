"""Definite metric reductions and homogeneous spectra of general square pencils."""

from dataclasses import dataclass
from typing import cast

from .. import checks, kernels
from ..backends import register_kinds
from ..ir import ask, guard, hold, require, verify_promise
from ..kernels.declare import kernel
from ..kernels.library import Kernels
from ..methods import Method
from ..operators import Array, Dense, Diagonal, Identity, Operator, Triangular, inv
from ..properties import Property, hermitian, require_operator, unitary
from ..queries import Query, apply, complex_dtype, diagonal, solve, working_precision
from ..rules import forms as factored_forms
from ..rules.core import properties_of, reduction
from .spectral._common import _finite, _nonzero, _phase, _positive_metric, matrix_array
from .spectral.eigen import _complex_schur, _scaled_schur, _upper_core
from .spectral.queries import (
    Eigenpairs,
    End,
    MetricEigenvalues,
    PencilEigenpairs,
    PencilEigenvalues,
    _Pencil,
    eigenpairs,
    square_pencil,
)

_QZ = "Moler & Stewart, SIAM J. Numer. Anal. 10 (1973), doi:10.1137/0710024"
_PROOF = "Structax.MatrixPencils."


@reduction(
    Eigenpairs,
    when=_positive_metric,
    where=lambda a: hermitian not in properties_of(a.a),
    forms=lambda a: (
        (factored_forms.FormRequest(a.b, factored_forms.sqrt_factor),) if int(a.shape[0]) else ()
    ),
    proof="Structax.CompatibleQZ.metric",
)
def metric_eigenpairs(a: _Pencil, forms, k, which):
    """Whiten with the structured metric factor, then back-solve for right eigenvectors."""
    dtype = complex_dtype(a)
    if not int(a.shape[0]):
        return kernels.zeros((0,), dtype=dtype), kernels.zeros((0, 0), dtype=dtype)
    (root,) = factored_forms.sqrt_factor.parts(forms[0])
    if isinstance(a.a, Dense):
        left = ask(solve(root, matrix_array(a.a, working_precision(a))))
        whitened = Dense(ask(solve(root, left.conj().T)).conj().T)
    else:
        inverse = inv(root)
        whitened = inverse @ a.a @ inverse.H
    values, w = ask(eigenpairs(whitened, k=k, which=which))
    values = kernels.astype(values, dtype=dtype)
    v = ask(solve(root.H, kernels.astype(w, dtype=dtype)))
    v = v * _phase(v)
    av, mv = (ask(apply(x, v)) for x in (a.a, a.b))
    tol = checks.relation_tolerance(a.shape[0], dtype, c=64)
    norms = kernels.sum(v.conj() * mv, axis=0)
    error = checks.backward_error(av, v, mv * values, a.a.norm_bound())
    valid = (
        _finite(values, v, mv)
        & kernels.all(
            kernels.abs(norms - 1) <= checks.orthogonality_tolerance(a.shape[0], dtype, c=64)
        )
        & kernels.all(error <= tol)
    )
    statuses = [require(valid)]
    if isinstance(a.b, Dense):
        entries = a.b.matrix
        symmetric = kernels.all(
            kernels.abs(entries - entries.conj().T)
            <= checks.structure_tolerance(a.shape[0], dtype, c=64)
            * kernels.max(kernels.abs(entries))
        )
        statuses.append(
            verify_promise(hermitian, a.b, kernels.where(_finite(entries), symmetric, True))
        )
    return guard(values, *statuses), v


@reduction(MetricEigenvalues, method=Method, proof="Structax.CompatibleQZ.metric")
def metric_eigenvalues(a: _Pencil, k: int | None, which: End, method: Method | None, key: Array):
    """The eigenvalues of a definite pencil come with its checked eigenvectors."""
    query = Eigenpairs(operator=a.a, metric=a.b, k=k, which=which, method=method, key=key)
    pairs = ask(query, per_column=True)
    hold("vectors", pairs[1])
    return pairs[0]


@dataclass(frozen=True, repr=False, kw_only=True)
class GeneralizedSchur(Query):
    """The full complex generalized Schur decomposition of a square pencil."""

    def output_spec(self, properties: frozenset[Property]):
        return ((self.operator.shape, complex_dtype(self.operator)),) * 4


def generalized_schur(a: Operator, b: Operator) -> GeneralizedSchur:
    """The complex generalized Schur (QZ) decomposition of the pencil (A, B).

    Computes upper-triangular S and T and unitary Q and Z with A = Q S Zᴴ and
    B = Q T Zᴴ. The homogeneous eigenvalues are the pairs α = S[i, i] and
    β = T[i, i], with every β real and nonnegative, so that λ = α / β and β = 0 is an
    infinite eigenvalue. The decomposition also exists for a singular pencil, where some
    pair is (0, 0) up to rounding. `generalized_eigenpairs` detects that
    case.

    Two diagonal matrices, two triangular matrices of one orientation and a unitary B
    need no QZ iteration. Every other pencil runs on the CPU through SciPy's LAPACK, in a
    JAX host callback or eager PyTorch. Q and Z are not unique, so the decomposition has
    no derivative rules. The homogeneous eigenvalues and eigenvectors do.

    Args:
        a: A square operator.
        b: A square operator of the same shape.

    Returns:
        A lazy query whose value is ``(S, T, Q, Z)``, four complex n × n arrays.

    Examples:
        >>> A = stx.triangular(np.array([[6.0, 1.0], [0.0, 5.0]]), lower=False)
        >>> B = stx.diag(np.array([2.0, 0.0]))
        >>> S, T, Q, Z = stx.compute(stx.linalg.generalized_schur(A, B))
        >>> print(np.diag(S).real, np.diag(T).real)
        [6. 5.] [2. 0.]
    """
    require_operator("generalized_schur", a)
    require_operator("generalized_schur b", b)
    return GeneralizedSchur(operator=square_pencil(a, b))


def generalized_eigvals(a: Operator, b: Operator) -> PencilEigenvalues:
    """Return the two rows of homogeneous eigenvalues (α, β), including β=0 at infinity."""
    require_operator("generalized_eigvals", a)
    require_operator("generalized_eigvals", b)
    return PencilEigenvalues(operator=square_pencil(a, b))


def generalized_eigenpairs(a: Operator, b: Operator) -> PencilEigenpairs:
    """The homogeneous eigenvalues and right eigenvectors of the pencil (A, B).

    Each eigenvalue is a pair (α, β) with β A v = α B v, so λ = α / β.
    β = 0 represents an infinite eigenvalue. The scale is |α| = ‖A v‖
    and |β| = ‖B v‖. β is real and positive except near infinity, where
    α is real and positive instead. The pairs follow decomposition order.
    Singular pencils are unresolved. First derivatives are available for
    separated eigenvalues, including an infinite one.

    Args:
        a: A square operator.
        b: A square operator of the same shape.

    Returns:
        A lazy query whose value is ``(alpha_beta, V)``: a complex array of shape
        ``(2, n)`` whose rows are α and β, and an n × n array of unit-norm right
        eigenvectors as columns.
    """
    require_operator("generalized_eigenpairs", a)
    require_operator("generalized_eigenpairs b", b)
    return PencilEigenpairs(operator=square_pencil(a, b))


@kernel(
    result=lambda a, b: (*((a.shape, "complex"),) * 4, ((), "index")),
    flops=lambda a, b: 60 * a.shape[0] ** 3,
    memory=lambda a, b: 12 * a.shape[0] ** 2 + 1,
    kind="factorization",
)
def qz(a, b):
    """Complex generalized Schur decomposition and LAPACK status, on the host CPU."""


@kernel(
    result=lambda s, t: ((s.shape, "complex"), ((), "real"), ((), "index")),
    flops=lambda s, t: 2 * s.shape[0] ** 3,
    memory=lambda s, t: 8 * s.shape[0] ** 2 + 8 * s.shape[0] + 2,
    kind="factorization",
    version=2,
)
def pencil_vectors(s, t):
    """Unit right eigenvectors of an upper triangular pair, and a lower bound on the
    smallest singular value of one unit member c S − d T for ‖S‖ = ‖T‖ = 1. Runs on the
    host CPU."""


def balanced(x):
    """Divide by the power of two above the largest real or imaginary part."""
    exponent = kernels.frexp(kernels.max(kernels.component_abs(x)))[1]
    return kernels.ldexp(x, -exponent), exponent


def _mantissas(x):
    """Each entry divided by the power of two above its larger part, with that exponent."""
    exponent = kernels.frexp(kernels.component_abs(x))[1]
    return kernels.ldexp(x, -exponent), exponent


def unit_phase(x):
    """The conjugate phase of each entry, or one at zero."""
    unit = kernels.ldexp(x, -kernels.frexp(kernels.component_abs(x))[1])
    magnitude = kernels.abs(unit)
    return kernels.where(magnitude > 0, unit.conj() / _nonzero(magnitude), 1)


def relative_sizes(alpha, beta):
    """|α| and |β| of every pair, relative to the largest |α| and |β| of the spectrum."""
    return tuple(x / _nonzero(kernels.max(x)) for x in (kernels.abs(alpha), kernels.abs(beta)))


def _stored_zero(x):
    """Whether each entry is stored as zero, from its bits, where a comparison would also
    take a subnormal number that the processor flushes."""
    return kernels.is_zero(kernels.real(x)) & kernels.is_zero(kernels.imag(x))


def _keeps_nonzero(before, after):
    """Whether every entry stored as nonzero before is still stored as nonzero after."""
    return kernels.all(kernels.where(_stored_zero(before), True, ~_stored_zero(after)))


def _pairs(alpha, beta):
    """Homogeneous pairs with β real and positive, or α near an infinite eigenvalue, and
    whether they are exact up to the phase.

    Each entry keeps its own power of two, so no pair loses a small nonzero coordinate. A
    real pivot only flips the sign of a pair, which keeps the entries as stored: XLA flushes
    a subnormal number in a product, also with ±1, but not in a negation. Where it flushes
    a nonzero pivot, or a nonzero coordinate, the pairs are not exact.
    """
    (a, power_a), (b, power_b) = _mantissas(alpha), _mantissas(beta)
    size_a, size_b = relative_sizes(alpha, beta)
    finite = size_b >= size_a / 2
    pivot = kernels.where(finite, beta, alpha)
    phase = unit_phase(pivot)
    a = kernels.where(finite, a * phase, kernels.abs(a))
    b = kernels.where(finite, kernels.abs(b), b * phase)
    turned = kernels.concatenate(
        (kernels.ldexp(a, power_a)[None, :], kernels.ldexp(b, power_b)[None, :])
    )
    stored = kernels.concatenate((alpha[None, :], beta[None, :]))
    pairs = kernels.where(
        kernels.eq(phase, 1), stored, kernels.where(kernels.eq(phase, -1), -stored, turned)
    )
    readable = kernels.where(_stored_zero(pivot), True, kernels.component_abs(pivot) > 0)
    return pairs, kernels.all(readable) & _keeps_nonzero(stored, pairs)


def _image_pairs(alpha, beta, images, by_alpha):
    """Scale each Schur pair by ‖A v‖ / |α| where `by_alpha` holds, else by ‖B v‖ / |β|.

    `images` holds A v or B v to match. Each pair and each image keeps its own powers of
    two, so a coordinate is zero only where its Schur diagonal is.
    """
    (a, power_a), (b, power_b) = _mantissas(alpha), _mantissas(beta)
    pivot, power = kernels.where(by_alpha, a, b), kernels.where(by_alpha, power_a, power_b)
    exponent, length = checks.scaled_length(images)
    ratio = length / _nonzero(kernels.abs(pivot))
    return (
        kernels.ldexp(a * ratio, power_a - power + exponent),
        kernels.ldexp(b * ratio, power_b - power + exponent),
    )


def _both_diagonal(a):
    return all(isinstance(x, (Diagonal, Identity)) for x in (a.a, a.b))


@reduction(GeneralizedSchur, where=_both_diagonal, proof="Structax.CompatibleQZ.diagonal_qz")
def diagonal_qz(a: _Pencil):
    """A diagonal pencil is already in triangular coordinates."""
    dtype = complex_dtype(a)
    eye = kernels.eye(n=a.shape[0], dtype=dtype)
    alpha, beta = (kernels.astype(ask(diagonal(x)), dtype=dtype) for x in (a.a, a.b))
    magnitude, phase = kernels.abs(beta), unit_phase(beta).conj()
    s, t = eye * (phase.conj() * alpha), eye * magnitude
    return guard(s, require(_finite(s, t))), t, eye * phase, eye


def _orientation(a):
    """Whether a pencil member is upper or lower triangular, "both" for a diagonal one."""
    if isinstance(a, (Diagonal, Identity)):
        return "both"
    if isinstance(a, Triangular):
        return "lower" if a.lower != (a.orientation in ("transpose", "adjoint")) else "upper"
    return None


def _matching_triangles(a):
    first, second = _orientation(a.a), _orientation(a.b)
    if first is None or second is None or first == second == "both":
        return None
    if first == "both" or first == second:
        return second
    return first if second == "both" else None


@reduction(
    GeneralizedSchur,
    where=lambda a: _matching_triangles(a) is not None,
    proof=_PROOF + "triangular_qz",
)
def triangular_qz(a: _Pencil):
    """Two triangles of one orientation need only a reversal and the phases of B."""
    dtype = complex_dtype(a)
    s, t = (matrix_array(x, dtype) for x in (a.a, a.b))
    eye = kernels.eye(n=a.shape[0], dtype=dtype)
    z = eye
    if _matching_triangles(a) == "lower":
        s, t, z = s[::-1, ::-1], t[::-1, ::-1], kernels.flip(eye)
    entries = kernels.diagonal(t)
    phase = unit_phase(entries)
    s, t = kernels.triu(phase[:, None] * s), kernels.triu(phase[:, None] * t, k=1)
    t = t + eye * kernels.abs(entries)
    return guard(s, require(_finite(s, t))), t, z * phase.conj(), z


def _checked_schur(a, s, t, q, z, *statuses):
    """Check both reconstructions, triangularity and both unitary bases."""
    valid = _finite(s, t, q, z)
    if int(a.shape[0]):
        tol = checks.relation_tolerance(a.shape[0], s.dtype, c=64)
        for base in (q, z):
            valid = valid & _unitary(base)
        for op, core in ((a.a, s), (a.b, t)):
            az, target = ask(apply(op, z)), q @ core
            size = kernels.max(kernels.component_abs(az))
            error = kernels.component_abs(az - target)
            valid = valid & _finite(az, target) & kernels.all(error <= tol * size)
            valid = valid & kernels.all(kernels.eq(kernels.tril(core, k=-1), 0))
    return guard(s, *statuses, require(valid)), t, q, z


def _unitary(base):
    eye = kernels.eye(n=base.shape[0], dtype=base.dtype)
    tol = checks.orthogonality_tolerance(base.shape[0], base.dtype, c=64)
    return kernels.all(kernels.abs(base.conj().T @ base - eye) <= tol)


def _complex_core(core, basis):
    """The complex Schur form of a real or complex Schur core.

    Real 2 × 2 blocks are rotated at the scale of the largest entry. Where that scale would
    flush a nonzero entry to zero, the rotation runs on the entries as they are.
    """
    if core.dtype.kind == "c":
        return core, basis
    upper, rotated, scale = _scaled_schur(core, basis)
    flushed = kernels.eq(core / scale, 0) & kernels.ne(core, 0)
    intact = kernels.all(kernels.eq(flushed, False))
    direct, direct_basis = _complex_schur(core, basis)
    return (
        kernels.where(intact, kernels.triu(upper * scale), kernels.triu(direct)),
        kernels.where(intact, rotated, direct_basis),
    )


def _unitary_metric(a):
    return unitary in properties_of(a.b) and not _both_diagonal(a)


@reduction(
    GeneralizedSchur,
    where=_unitary_metric,
    forms=lambda a: (factored_forms.FormRequest(a.b.H @ a.a, factored_forms.schur),),
    proof=_PROOF + "unitary_metric",
)
def unitary_metric_qz(a: _Pencil, forms):
    """For unitary B, the Schur form Bᴴ A = Z S Zᴴ gives A = (B Z) S Zᴴ and B = (B Z) Zᴴ."""
    dtype = complex_dtype(a)
    s, z = _upper_core(forms[0], working_precision(a))
    if not int(a.shape[0]):
        empty = kernels.zeros(a.shape, dtype=dtype)
        return (empty,) * 4
    s, z = _complex_core(s, z)
    q = ask(apply(a.b, z))
    t = kernels.eye(n=a.shape[0], dtype=dtype)
    # Z is unitary by itself, so a defect of B Z refutes the promise about B.
    holds = kernels.where(_finite(q, z) & _unitary(z), _unitary(q), True)
    return _checked_schur(a, s, t, q, z, verify_promise(unitary, a.b, holds))


@reduction(
    GeneralizedSchur,
    forms=lambda a: tuple(factored_forms.FormRequest(x, factored_forms.dense) for x in (a.a, a.b)),
    proof="Structax.CompatibleQZ.qz_reconstruction",
    reference=_QZ,
)
def dense_qz(a: _Pencil, forms):
    """Check both QZ reconstructions, triangularity and both unitary bases."""
    dtype = complex_dtype(a)
    s, t, q, z, status = qz(*(matrix_array(x, dtype) for x in forms))
    return _checked_schur(a, s, t, q, z, status)


@reduction(
    PencilEigenpairs,
    where=_both_diagonal,
    proof="Structax.CompatibleQZ.diagonal_eigenpairs",
)
def diagonal_pencil_eigenpairs(a: _Pencil):
    """The stored homogeneous diagonal pairs already have coordinate eigenvectors."""
    dtype = complex_dtype(a)
    eye = kernels.eye(n=a.shape[0], dtype=dtype)
    if not int(a.shape[0]):
        return kernels.zeros((2, 0), dtype=dtype), eye
    alpha, beta = (kernels.astype(ask(diagonal(op)), dtype=dtype) for op in (a.a, a.b))
    pairs, exact = _pairs(alpha, beta)
    # The entries are exact. The determinant ∏ (αᵢ − λ βᵢ) vanishes identically only if
    # some pair is exactly (0, 0), at any scale.
    valid = (
        exact
        & _finite(alpha, beta, pairs)
        & kernels.all(kernels.where(kernels.eq(alpha, 0), kernels.ne(beta, 0), True))
    )
    return guard(pairs, require(valid)), eye


@reduction(PencilEigenpairs, proof=_PROOF + "homogeneous_eigenpairs", reference=_QZ)
def homogeneous_eigenpairs(a: _Pencil):
    """Certify one nonsingular member, then check β A v = α B v on the original pencil.

    A pair (0, 0) occurs exactly when every member c A − d B is singular, by
    Structax.MatrixPencils.singular_pencil. Testing the pairs themselves would miss some of
    these pencils, because rounding can move such a pair as far as √ε from zero.
    Structax.CompatibleQZ.pencil carries an eigenvector of (S, T) back to (A, B).
    """
    s, t, _, z = cast(tuple[Array, ...], ask(GeneralizedSchur(operator=a)))
    if not int(a.shape[0]):
        return kernels.zeros((2, 0), dtype=complex_dtype(a)), z
    w, regular, status = pencil_vectors(s, t)
    v = z @ w
    v = v * _phase(v)
    images = av, bv = tuple(ask(apply(x, v)) for x in (a.a, a.b))
    schur_alpha, schur_beta = kernels.diagonal(s), kernels.diagonal(t)
    # Separate powers of two for A and B keep every product of the check in range. They
    # can flush coordinates far below ‖A‖ or ‖B‖, which the check can ignore.
    (s, power_a), (t, power_b) = balanced(s), balanced(t)
    av, bv = kernels.ldexp(av, -power_a), kernels.ldexp(bv, -power_b)
    alpha, beta = kernels.diagonal(s), kernels.diagonal(t)
    size_a, size_b = kernels.abs(alpha), kernels.abs(beta)
    # The Schur diagonals fix the ratio, with exact zeros. The larger image fixes the size.
    by_alpha = kernels.where(
        kernels.eq(size_a, size_b), kernels.ne(schur_alpha, 0), size_a > size_b
    )
    scale = kernels.where(
        by_alpha,
        checks.column_norm(av) / _nonzero(size_a),
        checks.column_norm(bv) / _nonzero(size_b),
    )
    alpha, beta = alpha * scale, beta * scale
    length = checks.column_norm(kernels.concatenate((alpha[None, :], beta[None, :])))
    residual = av * (beta / _nonzero(length)) - bv * (alpha / _nonzero(length))
    pairs, exact = _pairs(
        *_image_pairs(
            schur_alpha, schur_beta, kernels.where(by_alpha, images[0], images[1]), by_alpha
        )
    )
    schur = kernels.concatenate((schur_alpha[None, :], schur_beta[None, :]))
    unit = kernels.abs(checks.column_norm(v) - 1)
    n, dtype = a.shape[0], v.dtype
    valid = (
        _finite(pairs, v, av, bv)
        & exact
        & _keeps_nonzero(schur, pairs)
        # A singular pencil measures about ε for every n, and an ordinary one measures less
        # as n grows. So this threshold has no factor n.
        & (regular > checks.pivot_tolerance(1, dtype, c=16))
        & kernels.all(checks.column_norm(residual) <= checks.relation_tolerance(n, dtype, c=64))
        & kernels.all(unit <= checks.orthogonality_tolerance(n, dtype, c=64))
    )
    return guard(pairs, status, require(valid)), v


@reduction(PencilEigenvalues, proof=_PROOF + "homogeneous_eigenpairs")
def homogeneous_eigenvalues(a: _Pencil):
    """The eigenvectors fix the scale of each pair and serve its derivative."""
    answer = ask(PencilEigenpairs(operator=a))
    hold("vectors", answer[1])
    return answer[0]


rules = (
    metric_eigenpairs,
    metric_eigenvalues,
    diagonal_qz,
    triangular_qz,
    unitary_metric_qz,
    dense_qz,
    diagonal_pencil_eigenpairs,
    homogeneous_eigenpairs,
    homogeneous_eigenvalues,
)

register_kinds()


KERNELS = Kernels(
    qz,
    pencil_vectors,
)
