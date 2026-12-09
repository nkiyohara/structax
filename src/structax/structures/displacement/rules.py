"""Planning rules for displacement operators."""

from ... import kernels as k
from ...backends import canonical_dtype, working_dtype
from ...ir import ask, guard, require, verify_promise
from ...operators import (
    DFT,
    Array,
    Inverse,
    Operator,
    Toeplitz,
    ToeplitzLevinson,
    diag,
)
from ...properties import assume, hermitian, positive_definite
from ...queries import Apply, DiagonalEntries, SLogDet, Trace, diagonal, slogdet, working_precision
from ...rules import shapes
from ...rules.core import factorization, reduction, rewrite
from .algorithms import (
    _general_toeplitz,
    _generalized_schur,
    _gko_factor,
    _gko_substitution,
    _heinig_product,
    _square_displacement,
    _toeplitz_cauchy_form,
    _toeplitz_coordinates,
)
from .operators import _CONJUGATED, _TRANSPOSED, CauchyLike, GKOFactor, _guard_separation

_AMMAR_GRAGG = "G. S. Ammar and W. B. Gragg, SIAM J. Matrix Anal. Appl. 9 (1988), 61–76"
_DISPLACEMENT = "T. Kailath, S.-Y. Kung and M. Morf, J. Math. Anal. Appl. 68 (1979), 395–407"
_GKO = "I. Gohberg, T. Kailath and V. Olshevsky, Math. Comp. 64 (1995), 1557–1576"


@reduction(DiagonalEntries, proof="Structax.Displacement.cauchy_diagonal", reference=_DISPLACEMENT)
def diagonal_cauchy_like(a: CauchyLike, offset: int) -> Array:
    """Evaluate the displacement formula at the requested pairs of nodes."""
    i, j, count = diagonal(a, offset).span()
    omega, lam, u, v = a._generators()
    denominator = omega[i : i + count] - lam[j : j + count]
    separated = k.ne(denominator, 0)
    values = k.sum(u[i : i + count] * v[j : j + count], axis=1)
    return _guard_separation(values / k.where(separated, denominator, 1), k.all(separated))


@reduction(Trace, proof="Structax.Displacement.cauchy_trace", reference=_DISPLACEMENT)
def trace_cauchy_like(a: CauchyLike) -> Array:
    """Sum the paired entries on the main diagonal."""
    return k.sum(ask(diagonal(a)))


# A rewrite preserves query dtypes. The solvable form also serves real Toeplitz
# inputs through the planner's conversion back to the query's original dtype.
@rewrite(
    where=lambda a: a.dtype.kind == "c" and _general_toeplitz(a),
    proof="Structax.Displacement.heinig",
    reference=_GKO,
)
def heinig_toeplitz(a: Toeplitz):
    """Express a Toeplitz matrix using the DFT transform of its displacement."""
    cauchy, phase = _toeplitz_cauchy_form(a)
    yield assume(_heinig_product(a, cauchy, phase), *a.properties)


@reduction(SLogDet, proof="Structax.Displacement.fourier_det")
def slogdet_fourier(a: DFT) -> tuple[Array, Array]:
    """The unitary DFT determinant is the phase of its Vandermonde product."""
    n = int(a.n)
    phase = (-1j) ** ((n * (n - 1) // 2 + (n - 1) ** 2) % 4) if n else 1
    if a.orientation in _CONJUGATED:
        phase = phase.conjugate()
    phase_type = working_precision(a)
    _, (_, magnitude_type) = slogdet(a).output_spec(frozenset())
    return k.constant(value=phase, dtype=phase_type), k.constant(value=0, dtype=magnitude_type)


@factorization(
    shapes.solvable,
    when=(hermitian, positive_definite),
    verifies=(hermitian, positive_definite),
    proof="Structax.Displacement.generalized_schur",
    reference=_AMMAR_GRAGG,
)
def superfast_toeplitz(a: Toeplitz) -> Operator:
    """Compute the Szegő polynomial and variances by FFT Schur doubling."""
    column, row = _toeplitz_coordinates(a)
    holds = k.eq(k.imag(column[0]), 0)
    if a.row is not None:
        holds = holds & k.all(k.eq(row[1:], k.conj(column[1:])))
    hermitian_status = verify_promise(hermitian, a, holds)
    last, variances, refuted = _generalized_schur(column)
    positive_status = verify_promise(positive_definite, a, k.eq(refuted, False))
    resolved = require(k.all(k.isfinite(variances) & (variances > 0)) & k.all(k.isfinite(last)))
    statuses = hermitian_status, positive_status, resolved
    return ToeplitzLevinson(
        guard(last, *statuses),
        guard(variances, *statuses),
        orientation=a.orientation,
        properties=frozenset((hermitian, positive_definite)),
    )


@factorization(
    shapes.solvable,
    where=_square_displacement,
    proof="Structax.Displacement.gko_lu",
    reference=_GKO,
)
def gko_lu(a: CauchyLike | Toeplitz) -> Operator:
    """Eliminate a Cauchy-like matrix with partial pivoting on its generators."""
    if isinstance(a, Toeplitz):
        cauchy, phase = _toeplitz_cauchy_form(a)
        return _heinig_product(a, _gko_factor(cauchy), phase)
    return _gko_factor(a)


@reduction(
    Apply,
    batchable=True,
    where=lambda a: isinstance(a.operand, GKOFactor),
    proof="Structax.Displacement.gko_solve",
    reference=_GKO,
)
def solve_gko(a: Inverse, vector: Array) -> Array:
    """Substitute in the two implicit triangles and account for the row permutation."""
    factor = a.operand
    omega, lam, u, v = factor.source._generators()
    order = factor.permutation
    omega, u = k.gather(omega, order), k.gather(u, order)
    left, right, pivots = factor.left_pivots, factor.right_pivots, factor.pivots
    if factor.orientation in _CONJUGATED:
        omega, lam, u, v, left, right, pivots = (
            k.conj(x) for x in (omega, lam, u, v, left, right, pivots)
        )
    transposed = factor.orientation in _TRANSPOSED
    dtype = working_dtype(factor.dtype, canonical_dtype(vector))
    rhs = k.astype(vector, dtype=dtype)
    if not transposed:
        rhs = k.gather(rhs, order)
    answer = _gko_substitution(omega, lam, u, v, left, right, pivots, rhs, transposed=transposed)
    return k.scatter_add(answer, order, n=factor.shape[0]) if transposed else answer


@reduction(SLogDet, proof="Structax.Displacement.gko_det", reference=_GKO)
def slogdet_gko(a: GKOFactor) -> tuple[Array, Array]:
    """Multiply the permutation sign and pivot phases, and sum log absolute pivots."""
    pivots = k.conj(a.pivots) if a.orientation in _CONJUGATED else a.pivots
    phase, magnitude = ask(slogdet(diag(pivots)))
    return k.permutation_sign(a.permutation) * phase, magnitude


rules = (
    diagonal_cauchy_like,
    trace_cauchy_like,
    heinig_toeplitz,
    slogdet_fourier,
    superfast_toeplitz,
    gko_lu,
    solve_gko,
    slogdet_gko,
)
