"""Definite metric reductions and homogeneous spectra of general square pencils."""

from dataclasses import dataclass

from .. import checks, kernels
from ..backends import register_kinds
from ..ir import ask, guard, require, verify_promise
from ..kernels.declare import kernel
from ..kernels.library import Kernels
from ..operators import Dense, Diagonal, Identity, Operator, inv
from ..properties import Property, hermitian
from ..queries import Query, apply, complex_dtype, diagonal, is_square, solve, working_precision
from ..rules import forms as factored_forms
from ..rules.core import properties_of, reduction
from .spectral._common import _finite, _phase, _positive_metric, matrix_array
from .spectral.queries import Eigenpairs, _Pencil, eigenpairs

_QZ = "Moler & Stewart, SIAM J. Numer. Anal. 10 (1973), doi:10.1137/0710024"
_PROOF = "Structax.CompatibleQZ.pencil"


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


@dataclass(frozen=True, repr=False, kw_only=True)
class GeneralizedSchur(Query):
    """The full complex generalized Schur decomposition of a square pencil."""

    def output_spec(self, properties: frozenset[Property]):
        return ((self.operator.shape, complex_dtype(self.operator)),) * 4


@dataclass(frozen=True, repr=False, kw_only=True)
class PencilEigenpairs(Query):
    """The full homogeneous spectrum and right eigenvectors of a square pencil."""

    def output_spec(self, properties: frozenset[Property]):
        a = self.operator
        return ((2, a.shape[0]), complex_dtype(a)), (a.shape, complex_dtype(a))


def _pencil(a, b):
    is_square(a)
    if a.shape != b.shape:
        raise ValueError("both pencil members must have the same square shape")
    return _Pencil(a, b)


def generalized_schur(a: Operator, b: Operator) -> GeneralizedSchur:
    """The complex generalized Schur (QZ) decomposition of the pencil (A, B).

    Computes upper-triangular S and T and unitary Q and Z with A = Q S Zᴴ and
    B = Q T Zᴴ. The generalized eigenvalues are the ratios S[i, i] / T[i, i].
    The decomposition runs on the CPU, through SciPy's LAPACK, a JAX host callback
    or eager PyTorch, and has no derivative rules.

    Args:
        a: A square operator.
        b: A square operator of the same shape.

    Returns:
        A lazy query whose value is ``(S, T, Q, Z)``, four complex n × n arrays.
    """
    return GeneralizedSchur(operator=_pencil(a, b))


def generalized_eigenpairs(a: Operator, b: Operator) -> PencilEigenpairs:
    """The homogeneous eigenvalues and right eigenvectors of the pencil (A, B).

    Each eigenvalue is a pair (α, β) with β A v = α B v, so that λ = α / β. A pair
    with β = 0 is an infinite eigenvalue, and (0, 0) marks a singular pencil, which
    is unresolved. The eigenvalues are in LAPACK order. The computation runs on the
    CPU, as in `generalized_schur`, and has no derivative rules.

    Args:
        a: A square operator.
        b: A square operator of the same shape.

    Returns:
        A lazy query whose value is ``(alpha_beta, V)``: a complex array of shape
        ``(2, n)`` whose rows are α and β, and an n × n array of unit-norm right
        eigenvectors as columns.
    """
    return PencilEigenpairs(operator=_pencil(a, b))


@kernel(
    result=lambda a, b: (*((a.shape, "complex"),) * 4, ((), "index")),
    flops=lambda a, b: 60 * a.shape[0] ** 3,
    memory=lambda a, b: 12 * a.shape[0] ** 2 + 1,
    kind="factorization",
)
def qz(a, b):
    """Complex generalized Schur decomposition and LAPACK status."""


@kernel(
    result=lambda s, t: (((2, s.shape[0]), "complex"), (s.shape, "complex"), ((), "index")),
    flops=lambda s, t: 20 * s.shape[0] ** 3,
    memory=lambda s, t: 6 * s.shape[0] ** 2 + 4 * s.shape[0] + 1,
    kind="factorization",
)
def pencil_vectors(s, t):
    """Right eigenvectors and homogeneous values of the triangular pair."""


@reduction(
    GeneralizedSchur,
    where=lambda a: all(isinstance(x, (Diagonal, Identity)) for x in (a.a, a.b)),
    proof="Structax.CompatibleQZ.diagonal_qz",
)
def diagonal_qz(a: _Pencil):
    """A diagonal pencil is already in triangular coordinates."""
    dtype = complex_dtype(a)
    eye = kernels.eye(n=a.shape[0], dtype=dtype)
    alpha, beta = (kernels.astype(ask(diagonal(x)), dtype=dtype) for x in (a.a, a.b))
    magnitude = kernels.abs(beta)
    phase = kernels.where(magnitude > 0, beta / kernels.where(magnitude > 0, magnitude, 1), 1)
    s, t = eye * (phase.conj() * alpha), eye * magnitude
    return guard(s, require(_finite(s, t))), t, eye * phase, eye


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
    valid = _finite(s, t, q, z)
    if int(a.shape[0]):
        tol = checks.relation_tolerance(a.shape[0], dtype, c=64)
        eye = kernels.eye(n=a.shape[0], dtype=dtype)
        for base in (q, z):
            valid = valid & kernels.all(
                kernels.abs(base.conj().T @ base - eye)
                <= checks.orthogonality_tolerance(a.shape[0], dtype, c=64)
            )
        for op, core in ((a.a, s), (a.b, t)):
            az = ask(apply(op, z))
            scale = kernels.max(kernels.abs(az))
            target = q @ core
            valid = (
                valid & _finite(az, target) & kernels.all(kernels.abs(az - target) <= tol * scale)
            )
            valid = valid & kernels.all(kernels.eq(kernels.tril(core, k=-1), 0))
    return guard(s, status, require(valid)), t, q, z


@reduction(
    PencilEigenpairs,
    where=lambda a: all(isinstance(x, (Diagonal, Identity)) for x in (a.a, a.b)),
    proof="Structax.CompatibleQZ.diagonal_eigenpairs",
)
def diagonal_pencil_eigenpairs(a: _Pencil):
    """The stored homogeneous diagonal pairs already have coordinate eigenvectors."""
    dtype = complex_dtype(a)
    alpha, beta = (kernels.astype(ask(diagonal(op)), dtype=dtype) for op in (a.a, a.b))
    pairs = kernels.concatenate((alpha[None, :], beta[None, :]))
    valid = _finite(pairs) & kernels.all(
        kernels.where(kernels.eq(alpha, 0), kernels.ne(beta, 0), True)
    )
    return guard(pairs, require(valid)), kernels.eye(n=a.shape[0], dtype=dtype)


@reduction(PencilEigenpairs, proof=_PROOF, reference=_QZ)
def homogeneous_eigenpairs(a: _Pencil):
    """Check β A v − α B v on the original operators, including infinite roots."""
    s, t, _, z = ask(GeneralizedSchur(operator=a))
    pairs, w, status = pencil_vectors(s, t)
    v = z @ w
    v = v * _phase(v)
    valid = _finite(pairs, v)
    if int(a.shape[0]):
        alpha, beta = pairs[0], pairs[1]
        # Separate binary scales for A, B, alpha and beta. Compare both
        # products in common units without forming either potentially huge product.
        av, bv = (ask(apply(x, v)) for x in (a.a, a.b))
        tol = checks.relation_tolerance(a.shape[0], v.dtype, c=64)
        size_s, size_t = (kernels.max(kernels.component_abs(core)) for core in (s, t))
        # An unresolved common zero in the Schur diagonals makes the spectrum
        # ambiguous, even if roundoff moves (0, 0) to two tiny nonzero numbers.
        floor = checks.pivot_tolerance(a.shape[0], v.dtype, c=64)
        small_s = kernels.component_abs(kernels.diagonal(s)) <= floor * size_s
        resolvable = kernels.where(
            small_s, kernels.component_abs(kernels.diagonal(t)) > floor * size_t, True
        )
        valid = valid & kernels.all(resolvable)
        ea, eb = kernels.frexp(size_s)[1], kernels.frexp(size_t)[1]
        pa = kernels.frexp(kernels.component_abs(alpha))[1]
        pb = kernels.frexp(kernels.component_abs(beta))[1]
        left, right = ea + pb, eb + pa
        common = kernels.where(
            kernels.eq(beta, 0),
            right,
            kernels.where(kernels.eq(alpha, 0), left, kernels.maximum(left, right)),
        )
        lhs = kernels.ldexp(
            kernels.ldexp(av, -ea) * kernels.ldexp(beta, -pb),
            kernels.where(kernels.eq(beta, 0), 0, left - common),
        )
        rhs = kernels.ldexp(
            kernels.ldexp(bv, -eb) * kernels.ldexp(alpha, -pa),
            kernels.where(kernels.eq(alpha, 0), 0, right - common),
        )
        valid = valid & kernels.all(
            kernels.ne(kernels.maximum(kernels.abs(alpha), kernels.abs(beta)), 0)
        )
        valid = valid & kernels.all(checks.column_norm(lhs - rhs) <= tol)
        valid = valid & kernels.all(
            kernels.abs(checks.column_norm(v) - 1)
            <= checks.orthogonality_tolerance(a.shape[0], v.dtype, c=64)
        )
    return guard(pairs, status, require(valid)), v


rules = (
    metric_eigenpairs,
    diagonal_qz,
    dense_qz,
    diagonal_pencil_eigenpairs,
    homogeneous_eigenpairs,
)

register_kinds()


KERNELS = Kernels(
    qz,
    pencil_vectors,
)
