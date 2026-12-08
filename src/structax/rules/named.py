"""Reductions that run only when you name their method.

Each answers a query from products with the operator alone, so it applies to any
expression. None of them is exact, which is why none is ever chosen for you.

An estimator draws its probes from the query's key and reports the standard error of
its mean with `measure`. Its value is `OK` once computed: how close it is, is what the
standard error says.

A preconditioner is an operator M close to K. The iteration asks for `inv(M) @ r` like
any other query, inside the region the loop runs, so whatever factorization M needs is
planned with everything else and computed once, outside the loop.
"""

from collections.abc import Callable
from dataclasses import replace
from functools import reduce
from math import prod
from operator import add
from typing import Any

from .. import checks, kernels
from ..answers import Status
from ..backends import working_dtype
from ..errors import Unsupported
from ..fields import array_leaves
from ..ir import Builder, ask, check, guard, hold, measure, norm_witness
from ..ir.trace import current
from ..kernels.loops import iterative_solve, shifted_gmres, warm_lsmr
from ..methods import (
    CG,
    GMRES,
    LOBPCG,
    LSMR,
    MINRES,
    SLQ,
    BiCGSTAB,
    BlockCG,
    BlockGMRES,
    Chebyshev,
    FlexibleCG,
    FlexibleGMRES,
    Hutchinson,
    HutchPP,
    Lanczos,
    RandomizedSVD,
    XDiag,
    XTrace,
    tolerance,
)
from ..operators import Identity, Operator, Product, Sum, coefficient
from ..properties import hermitian, positive_definite
from ..queries import (
    Apply,
    Diag,
    Eigvals,
    LeastSquares,
    LogAbsDet,
    LogDet,
    Query,
    SLogDet,
    SVDvals,
    Trace,
    apply,
    solve,
    working_precision,
)
from .core import fusion, properties_of, reduction

Array = Any


def _solve_settings(query):
    policy = query.method
    return dict(
        rtol=policy.rtol,
        atol=policy.atol,
        max_iterations=policy.max_iterations,
        preconditioner=policy.preconditioner,
    )


def _partial_spectrum(query):
    return query.k is not None and query.k < min(query.operator.shape)


def _rhs(a, vector):
    dtype = working_precision(a, vector)
    return kernels.astype(vector, dtype=dtype) if dtype != vector.dtype else vector


def apply_preconditioner(method, *, columns=False):
    """Build a preconditioner solve action, or return None when none is specified."""
    if method.preconditioner is None:
        return None

    def action(v):
        if columns and int(v.shape[1]) == 1:
            return ask(solve(method.preconditioner, v[:, 0]))[:, None]
        return ask(solve(method.preconditioner, v), columns=columns)

    return action


def _guard_preconditioner(value, method):
    """Keep the factory checks even if every right-hand side needs zero steps."""
    statuses = tuple(
        dict.fromkeys(
            status
            for array in array_leaves(method.preconditioner)
            for status in getattr(array, "guards", ())
            if not status.per_column
        )
    )
    return guard(value, *statuses) if statuses else value


def _solution(result):
    measure("iterations", result.iterations)
    return guard(result.value, check(result.converged, Status.NOT_CONVERGED, per_column=True))


@reduction(
    Apply,
    when=positive_definite,
    method=CG,
    batchable=True,
    offer=lambda q: CG(**_solve_settings(q)),
    reference="M. R. Hestenes and E. Stiefel, J. Res. NBS 49 (1952)",
    proof="Structax.Krylov.conjugate_gradients",
)
def conjugate_gradients(a: Operator, vector: Array, method: CG) -> Array:
    """A⁻¹ b by preconditioned conjugate gradients. A column that misses the tolerance
    is `NOT_CONVERGED`. It applies to any product with an inverse; the system solved
    is the one whose inverse that is."""
    limit = 10 * int(a.shape[0]) if method.max_iterations is None else method.max_iterations
    if method.x0 is not None:
        return _iterative(a, vector, method, "cg")
    rhs = _guard_preconditioner(_rhs(a, vector), method)
    result = kernels.conjugate_gradient(
        lambda v: ask(apply(a, v)),
        rhs,
        precondition=apply_preconditioner(method),
        rtol=tolerance(method, rhs.dtype),
        atol=method.atol,
        max_iterations=limit,
    )
    return _solution(result)


@reduction(
    Apply,
    when=hermitian,
    method=MINRES,
    batchable=True,
    offer=lambda q: MINRES(**_solve_settings(q)),
    proof="Structax.Krylov.minres_rotation",
    reference="C. C. Paige and M. A. Saunders, SIAM J. Numer. Anal. 12(4), 617–629 (1975)",
)
def solve_minres(a: Operator, vector: Array, method: MINRES) -> Array:
    """A⁻¹ b by MINRES with a positive definite preconditioner and a true residual check."""
    if method.x0 is not None:
        return _iterative(a, vector, method, "minres")
    rhs = _guard_preconditioner(_rhs(a, vector), method)
    result = kernels.minres(
        lambda v: ask(apply(a, v)),
        rhs,
        precondition=apply_preconditioner(method),
        rtol=tolerance(method, rhs.dtype),
        atol=method.atol,
        max_iterations=10 * int(a.shape[0])
        if method.max_iterations is None
        else method.max_iterations,
    )
    return _solution(result)


@reduction(
    Apply,
    method=GMRES,
    batchable=True,
    offer=lambda q: GMRES(**_solve_settings(q), restart=q.method.restart),
    reference="Y. Saad and M. H. Schultz, SIAM J. Sci. Stat. Comput. 7 (1986)",
    proof="Structax.Krylov.generalized_minimal_residual",
)
def generalized_minimal_residual(a: Operator, vector: Array, method: GMRES) -> Array:
    """A⁻¹ b by restarted GMRES, preconditioned on the right. A column that misses the
    tolerance is `NOT_CONVERGED`. It applies to any product with an inverse; the
    system solved is the one whose inverse that is."""
    n = int(a.shape[0])
    if method.x0 is not None:
        return _iterative(a, vector, method, "gmres")
    rhs = _rhs(a, vector)
    result = kernels.gmres(
        lambda v: ask(apply(a, v)),
        rhs,
        precondition=apply_preconditioner(method),
        rtol=tolerance(method, rhs.dtype),
        atol=method.atol,
        max_iterations=10 * n if method.max_iterations is None else method.max_iterations,
        restart=min(n, method.restart),
    )
    return _solution(result)


@reduction(
    LeastSquares,
    method=LSMR,
    batchable=True,
    offer=lambda q: LSMR(q.method.rtol, q.method.atol, q.method.max_iterations),
    reference="D. C.-L. Fong and M. Saunders, SIAM J. Sci. Comput. 33 (2011)",
    proof="Structax.KrylovSolvers.right_preconditioned_lsmr_normal",
)
def least_squares_minimal_residual(
    a: Operator, vector: Array, rtol: float | None, rank: int | None, method: LSMR
) -> Array:
    """The minimum-norm least-squares solution by LSMR, from products with A and Aᴴ. A
    query's own `rtol` truncation cannot be honoured by an iteration and is refused."""
    if rtol is not None:
        raise Unsupported("LSMR cannot truncate singular values at the query's rtol")
    if rank is not None:
        raise Unsupported("LSMR cannot verify the query's rank promise")
    rhs = _rhs(a, vector)
    precondition = apply_preconditioner(method)
    if precondition is not None:

        def forward(v):
            return ask(apply(a, precondition(v)))

        def reverse(u):
            return ask(solve(method.preconditioner.H, ask(apply(a.H, u))))
    else:

        def forward(v):
            return ask(apply(a, v))

        def reverse(u):
            return ask(apply(a.H, u))

    options = dict(
        columns=a.shape[1],
        rtol=tolerance(method, rhs.dtype),
        atol=method.atol,
        max_iterations=10 * min(map(int, a.shape))
        if method.max_iterations is None
        else method.max_iterations,
    )
    if method.x0 is None:
        result = kernels.lsmr(forward, reverse, rhs, **options)
    else:
        initial = _rhs(a, method.x0)
        if precondition is not None:
            initial = ask(apply(method.preconditioner, initial))
        result = warm_lsmr(forward, reverse, rhs, initial, **options)
    value = _solution(result)
    witness = result.norm_direction
    if precondition is not None:
        value = precondition(value)
        witness = precondition(witness)
    norm_witness(witness)
    if precondition is not None:
        residual = rhs - ask(apply(a, value))
        normal = ask(apply(a.H, residual))
        length = checks.column_norm(witness)
        bound = checks.column_norm(ask(apply(a, witness))) / kernels.where(length > 0, length, 1)
        error = checks.column_norm(residual)
        relative = tolerance(method, rhs.dtype)
        primal = error <= method.atol + relative * checks.column_norm(rhs)
        optimal = checks.column_norm(normal) <= method.atol + relative * bound * error
        value = guard(
            value,
            check(kernels.where(primal, True, optimal), Status.NOT_CONVERGED, per_column=True),
        )
    return value


def _iterative(a, vector, method, solver):
    rhs = _guard_preconditioner(_rhs(a, vector), method)
    initial = (
        kernels.zeros(shape=rhs.shape, dtype=rhs.dtype) if method.x0 is None else _rhs(a, method.x0)
    )
    low = getattr(method, "low", 1.0)
    high = getattr(method, "high", 1.0)
    result = iterative_solve(
        lambda v: ask(apply(a, v)),
        rhs,
        initial,
        low,
        high,
        apply_preconditioner(method),
        solver=solver,
        rtol=tolerance(method, rhs.dtype),
        atol=method.atol,
        max_iterations=10 * int(a.shape[0])
        if method.max_iterations is None
        else method.max_iterations,
        restart=getattr(method, "restart", 30),
        m_max=getattr(method, "m_max", 30),
    )
    return _solution(result)


@reduction(
    Apply,
    method=BiCGSTAB,
    batchable=True,
    proof="Structax.KrylovSolvers.bicgstab_exact_solution",
    reference="H. A. van der Vorst, SIAM J. Sci. Stat. Comput. 13 (1992), doi:10.1137/0913035",
)
def solve_bicgstab(a: Operator, vector: Array, method: BiCGSTAB) -> Array:
    """Solve a nonsymmetric linear system by preconditioned BiCGSTAB iteration."""
    return _iterative(a, vector, method, "bicgstab")


@reduction(
    Apply,
    method=Chebyshev,
    when=positive_definite,
    batchable=True,
    proof="Structax.KrylovSolvers.chebyshev_residual_identity",
    reference=(
        "R. Barrett et al., Templates for the Solution of Linear Systems, "
        "SIAM (1994), doi:10.1137/1.9781611971538"
    ),
)
def solve_chebyshev(a: Operator, vector: Array, method: Chebyshev) -> Array:
    """Solve a positive-definite system with a Chebyshev polynomial iteration on [low, high]."""
    return _iterative(a, vector, method, "chebyshev")


@reduction(
    Apply,
    method=FlexibleCG,
    when=positive_definite,
    batchable=True,
    proof="Structax.KrylovSolvers.flexible_cg_residual",
    reference=(
        "Y. Notay, Flexible Conjugate Gradients, SIAM J. Sci. Comput. 22 (2000), "
        "doi:10.1137/S1064827599362314"
    ),
)
def solve_flexible_cg(a: Operator, vector: Array, method: FlexibleCG) -> Array:
    """Solve a positive-definite system with truncated-orthogonalization flexible CG."""
    return _iterative(a, vector, method, "flexible_cg")


@reduction(
    Apply,
    method=FlexibleGMRES,
    batchable=True,
    proof="Structax.KrylovSolvers.flexible_gmres_residual",
    reference=(
        "Y. Saad, A Flexible Inner-Outer Preconditioned GMRES Algorithm, "
        "SIAM J. Sci. Comput. 14 (1993), doi:10.1137/0914028"
    ),
)
def solve_flexible_gmres(a: Operator, vector: Array, method: FlexibleGMRES) -> Array:
    """Solve a general linear system with right-preconditioned flexible GMRES."""
    return _iterative(a, vector, method, "flexible_gmres")


@reduction(
    Apply,
    method=BlockCG,
    when=positive_definite,
    proof="Structax.KrylovSolvers.block_cg_residual",
    reference=(
        "D. P. O'Leary, The Block Conjugate Gradient Algorithm, "
        "Linear Algebra Appl. 29 (1980), doi:10.1016/0024-3795(80)90247-5"
    ),
)
def solve_block_cg(a: Operator, vector: Array, method: BlockCG) -> Array:
    """Solve multiple positive-definite right-hand sides jointly by block CG."""
    return _iterative(a, vector, method, "block_cg")


@reduction(
    Apply,
    method=BlockGMRES,
    proof="Structax.KrylovSolvers.block_gmres_residual",
    reference=(
        "A. A. Nikishin and A. Yu. Yeremin, SIAM J. Matrix Anal. Appl. 16 (1995), "
        "doi:10.1137/S0895479892230478"
    ),
)
def solve_block_gmres(a: Operator, vector: Array, method: BlockGMRES) -> Array:
    """Solve multiple general right-hand sides jointly by restarted block GMRES."""
    return _iterative(a, vector, method, "block_gmres")


def start_vector(a, key, shape):
    """Draw starting vectors in the operator's working precision; require a key."""
    if key is None:
        raise Unsupported("pass key= for the iteration's starting vectors")
    return kernels.normal(key, shape=shape, dtype=working_precision(a))


def ritz_count(k, dimension):
    """Reserve one extra Ritz vector when the dimension permits a partial spectrum."""
    if k is None:
        raise Unsupported("an iterative spectrum requires a partial count k")
    return min(k + 1, int(dimension))


def _ritz_values(result, k):
    hold("values", result.values)
    hold("vectors", result.vectors)
    hold("converged", result.converged)
    measure("iterations", result.iterations)
    valid = check(kernels.all(result.converged[:k]), Status.NOT_CONVERGED)
    return guard(result.values[:k], valid)


@reduction(
    Eigvals,
    when=hermitian,
    method=Lanczos,
    offer=lambda q: (
        Lanczos(q.method.rtol, q.method.max_iterations) if _partial_spectrum(q) else None
    ),
    reference="C. Lanczos, J. Res. NBS 45 (1950)",
    proof="Structax.Spectral.lanczos_eigenpairs",
)
def lanczos_eigenvalues(a: Operator, k: int, which: str, method: Lanczos, key: Array) -> Array:
    """The k extreme eigenvalues of a Hermitian operator by Lanczos iteration from a
    starting vector drawn with the query's key."""
    n = int(a.shape[0])
    start = start_vector(a, key, (a.shape[0],))
    result = kernels.lanczos(
        lambda v: ask(apply(a, v)),
        start,
        k=ritz_count(k, n),
        largest=which == "largest",
        rtol=tolerance(method, start.dtype),
        max_iterations=n if method.max_iterations is None else method.max_iterations,
    )
    return _ritz_values(result, k)


@reduction(
    SVDvals,
    method=Lanczos,
    reference="C. Lanczos, J. Res. NBS 45 (1950)",
    proof="Structax.Spectral.eigvals_gram",
)
def lanczos_singular_values(a: Operator, k: int, method: Lanczos, key: Array) -> Array:
    """The k largest singular values of A, as the square roots of the eigenvalues of
    Aᴴ A found by Lanczos iteration."""
    n = int(a.shape[1])
    start = start_vector(a, key, (a.shape[1],))
    result = kernels.lanczos(
        lambda v: ask(apply(a.H, ask(apply(a, v)))),
        start,
        k=ritz_count(k, min(a.shape, key=int)),
        largest=True,
        rtol=tolerance(method, start.dtype),
        max_iterations=n if method.max_iterations is None else method.max_iterations,
    )
    return kernels.sqrt(kernels.maximum(_ritz_values(result, k), 0))


@reduction(
    SVDvals,
    method=RandomizedSVD,
    offer=lambda q: RandomizedSVD() if _partial_spectrum(q) else None,
    proof="Structax.Dense.svd",
    reference=(
        "N. Halko, P.-G. Martinsson and J. A. Tropp, SIAM Rev. 53 (2011), Algorithms 4.4 and 5.1"
    ),
)
def randomized_singular_values(a: Operator, k: int, method: RandomizedSVD, key: Array) -> Array:
    """Estimate the leading singular values by factoring the operator's projection."""
    dimension = min(map(int, a.shape))
    if k is None or not 0 < k < dimension:
        raise Unsupported(f"RandomizedSVD needs a partial count k smaller than {dimension}")
    if key is None:
        raise Unsupported("pass key=... to svdvals to draw the RandomizedSVD sketch")
    width = min(k + int(method.oversampling), dimension - 1)
    # Project onto the shorter side by sampling the range on the longer side.
    if a.shape[0] < a.shape[1]:
        a = a.H
    adjoint = a.H
    omega = kernels.normal(key, shape=(a.shape[1], width), dtype=working_precision(a))
    basis, _ = kernels.qr(ask(apply(a, omega)))
    for _ in range(method.power_iterations):
        right, _ = kernels.qr(ask(apply(adjoint, basis)))
        basis, _ = kernels.qr(ask(apply(a, right)))
    _, values, _ = kernels.svd(ask(apply(adjoint, basis)))
    return guard(values[:k], check(kernels.all(kernels.isfinite(values))))


@reduction(
    Eigvals,
    when=hermitian,
    method=LOBPCG,
    offer=lambda q: (
        LOBPCG(q.method.rtol, q.method.max_iterations, q.method.preconditioner)
        if _partial_spectrum(q)
        else None
    ),
    reference="A. V. Knyazev, SIAM J. Sci. Comput. 23 (2001)",
    proof="Structax.Spectral.lobpcg_eigenpairs",
)
def lobpcg_eigenvalues(a: Operator, k: int, which: str, method: LOBPCG, key: Array) -> Array:
    """The k extreme eigenvalues of a Hermitian operator by LOBPCG."""
    n = int(a.shape[0])
    start = _guard_preconditioner(start_vector(a, key, (a.shape[0], ritz_count(k, n))), method)
    result = kernels.lobpcg(
        lambda v: ask(apply(a, v)),
        start,
        precondition=apply_preconditioner(method),
        largest=which == "largest",
        rtol=tolerance(method, start.dtype),
        max_iterations=10 * n if method.max_iterations is None else method.max_iterations,
    )
    return _ritz_values(result, k)


def _probe_key(key):
    if key is None:
        raise Unsupported("pass key= for the estimator's probes")
    return key


def operator_product(a: Operator, method: Any) -> Callable[[Array], Array]:
    """v ↦ A v for an estimator's probes. When `method.solve` is named, each part at the
    top of A (A itself, or a factor of a product or a term of a sum there) that is an
    inverse is one solve by that method: an explicit inverse with its own operand, and a
    pure inverse written apart, as inv(kron(K, L)) is, with its whole coefficient.
    Without `solve`, and for every other part of A, products are exact."""

    integral = getattr(a.dtype, "kind", None) in ("b", "i", "u")
    if integral and isinstance(method, (Hutchinson, HutchPP, XTrace, XDiag)):
        raise Unsupported(
            "an estimator needs a floating-point operator; pass a floating-point array"
        )
    inner = method.solve
    if inner is None:
        return lambda vector: ask(apply(a, vector))
    if isinstance(a, (Product, Sum)):
        parts = a.factors if isinstance(a, Product) else a.terms
        steps = tuple((part, inner if coefficient(part) is not None else None) for part in parts)
        if any(solver is not None for _, solver in steps):
            if isinstance(a, Product):

                def product(vector):
                    for part, solver in reversed(steps):
                        vector = ask(apply(part, vector, method=solver))
                    return vector

                return product

            def weighted_sum(vector):
                return reduce(
                    add,
                    (
                        weight * ask(apply(part, vector, method=solver))
                        for weight, (part, solver) in zip(a.weights, steps, strict=True)
                    ),
                )

            return weighted_sum
    solver = inner if coefficient(a) is not None else None
    return lambda vector: ask(apply(a, vector, method=solver))


def sign_probes(a, key, count):
    """`count` probe vectors of random signs, as the columns of an n × count block."""
    key = _probe_key(key)
    return kernels.rademacher(key, shape=(a.shape[1], count), dtype=working_precision(a))


def _mean(samples):
    """The mean of the samples along the last axis, with its standard error measured."""
    count = int(samples.shape[-1])
    mean = kernels.sum(samples / count, axis=-1)
    if count == 1:
        error = kernels.abs(mean) * float("nan")
    else:
        scale = kernels.max(kernels.abs(samples), axis=-1)
        safe = kernels.where(scale > 0, scale, 1)
        centered = samples / safe[..., None] - (mean / safe)[..., None]
        deviations = kernels.abs(centered)
        squares = kernels.sum(deviations * deviations, axis=-1)
        error = scale * kernels.sqrt(squares / count / (count - 1))
    measure("standard_error", error)
    return mean


@reduction(
    Trace,
    method=Hutchinson,
    offer=lambda q: Hutchinson(q.method.probes, solve=q.method) if q.method.probes < 3 else None,
    reference="M. F. Hutchinson, Commun. Stat. Simul. Comput. 18 (1989)",
    proof="Structax.Estimators.trace_hutchinson",
)
def trace_hutchinson(a: Operator, method: Hutchinson, key: Array) -> Array:
    """tr A = E[zᴴ A z] for z of independent random signs, estimated by the mean over
    the probes."""
    probes = sign_probes(a, key, method.probes)
    return _mean(kernels.sum(kernels.conj(probes) * operator_product(a, method)(probes), axis=0))


@reduction(
    Diag,
    method=Hutchinson,
    offer=lambda q: Hutchinson(q.method.probes, solve=q.method),
    reference="C. Bekas, E. Kokiopoulou and Y. Saad, Appl. Numer. Math. 57 (2007)",
    proof="Structax.Estimators.diagonal_hutchinson",
)
def diagonal_hutchinson(a: Operator, method: Hutchinson, key: Array, offset: int) -> Array:
    """A[i, j] = E[z̄[j] (A z)[i]] for independent random signs.

    Pair the rows with the columns of the requested diagonal and average across probes.
    The identity follows from E[z̄[j] z[l]] being 1 for j = l and 0 otherwise.
    """
    query = Diag(operator=a, offset=offset, method=method, key=key)
    if offset:
        (length,), dtype = query.result(frozenset())
        if not int(length):
            values = kernels.zeros((length,), dtype=dtype)
            measure("standard_error", kernels.abs(values))
            return values
    probes = sign_probes(a, key, method.probes)
    images = operator_product(a, method)(probes)
    return _mean(diagonal_probe_samples(query, probes, images))


def diagonal_probe_samples(query, probes, images):
    """Pair each row of the image with the requested column's probe signs."""
    if not query.offset:
        length = min(query.operator.shape, key=int)
        return kernels.conj(probes[:length]) * images[:length]
    row, col, length = query.span()
    return kernels.conj(probes[col : col + length]) * images[row : row + length]


@reduction(
    Trace,
    method=HutchPP,
    proof="Structax.Estimators.control_variate",
    offer=lambda q: HutchPP(q.method.probes, solve=q.method) if q.method.probes >= 3 else None,
    reference="R. A. Meyer, C. Musco, C. Musco and D. P. Woodruff, SOSA (2021)",
)
def trace_hutchpp(a: Operator, method: HutchPP, key: Array) -> Array:
    """tr A = tr(Qᴴ A Q) + tr((I − Q Qᴴ) A (I − Q Qᴴ)) for Q an orthonormal basis of the
    range of A S, with S a third of the probes; the first term is exact and the second
    is Hutchinson's estimate from another third."""
    count = method.probes // 3
    range_key, remainder_key = kernels.split_key(_probe_key(key), count=2)
    action = operator_product(a, method)
    basis, _ = kernels.qr(action(sign_probes(a, range_key, count)))
    hold("basis", basis)
    exact = kernels.sum(kernels.conj(basis) * action(basis))
    probes = sign_probes(a, remainder_key, count)
    residual = probes - basis @ (kernels.conj(basis).T @ probes)
    samples = kernels.sum(kernels.conj(residual) * action(residual), axis=0)
    return exact + _mean(samples)


XTRACE_REFERENCE = "E. N. Epperly, J. A. Tropp and R. J. Webber, SIMAX 45(1), 1–23 (2024)"


def exchangeable_sketch(a, method, key):
    probes = sign_probes(a, key, method.probes // 2)
    images = operator_product(a, method)(probes)
    basis, triangular = kernels.qr(images)
    hold("basis", basis)
    # In full rank these projectors are I − sᵢ sᵢᴴ, with normalized
    # sᵢ = R⁻ᴴ eᵢ. In deficient rank, retain the actual leave-one-out range.
    projectors = hold("leave_one_out", kernels.leave_one_out(triangular))
    return probes, images, basis, projectors


def exchangeable_samples(probes, images, basis, projectors, projected, *, diagonal):
    """Leave-one-out control variates, including the residual outside the sketch."""
    samples = []
    for i in range(int(probes.shape[1])):
        q = basis @ projectors[i]
        remainder = images[:, i] - q @ (kernels.conj(basis).T @ images[:, i])
        if diagonal:
            exact = kernels.sum(q * kernels.conj(projected), axis=1)
            sample = exact + kernels.conj(probes[:, i]) * remainder
        else:
            exact = kernels.sum(kernels.conj(q) * projected)
            sample = exact + kernels.sum(kernels.conj(probes[:, i]) * remainder)
        samples.append(sample)
    return kernels.concatenate(tuple(sample[..., None] for sample in samples), axis=-1)


@reduction(
    Trace, method=XTrace, proof="Structax.Estimators.control_variate", reference=XTRACE_REFERENCE
)
def trace_xtrace(a: Operator, method: XTrace, key: Array) -> Array:
    """Estimate tr A from exchangeable leave-one-out range projectors."""
    probes, images, basis, projectors = exchangeable_sketch(a, method, key)
    return _mean(
        exchangeable_samples(
            probes,
            images,
            basis,
            projectors,
            operator_product(a, method)(basis),
            diagonal=False,
        )
    )


@reduction(
    Diag, method=XDiag, proof="Structax.Estimators.control_variate", reference=XTRACE_REFERENCE
)
def diagonal_xdiag(a: Operator, method: XDiag, key: Array, offset: int) -> Array:
    """Estimate diag A from exchangeable leave-one-out range projectors."""
    if offset != 0:
        raise Unsupported("XDiag estimates the main diagonal; use Hutchinson for offset diagonals")
    if a.shape[0] != a.shape[1]:
        raise Unsupported("XDiag needs a square operator; use Hutchinson for rectangular diagonals")
    probes, images, basis, projectors = exchangeable_sketch(a, method, key)
    adjoint = a if hermitian in properties_of(a) else a.H
    return _mean(
        exchangeable_samples(
            probes,
            images,
            basis,
            projectors,
            operator_product(adjoint, method)(basis),
            diagonal=True,
        )
    )


@reduction(
    (LogDet, LogAbsDet, SLogDet),
    when=positive_definite,
    method=SLQ,
    offer=lambda q: SLQ(q.method.probes, q.method.steps, solve=q.method, derivative="logdet"),
    reference="S. Ubaru, J. Chen and Y. Saad, SIAM J. Matrix Anal. Appl. 38 (2017)",
    proof="Structax.Spectral.logdet_slq",
)
def logdet_slq(query: Query) -> Array | tuple[Array, Array]:
    """log det A = tr log A = E[zᴴ log(A) z], and zᴴ log(A) z ≈ ‖z‖² Σ wᵢ log θᵢ, the
    Gauss quadrature from `steps` Lanczos steps started at z. A node θᵢ that is not
    positive leaves the answer `UNRESOLVED`."""
    a, method = query.operator, query.method
    probes = sign_probes(a, query.key, method.probes)
    n = int(a.shape[0])
    if n:
        tridiagonal = kernels.lanczos_tridiagonal(
            operator_product(a, method), probes, steps=min(n, method.steps)
        )
        magnitude = _log_quadrature(tridiagonal, n)
    else:
        magnitude = _mean(kernels.sum(kernels.real(probes), axis=0))
    if isinstance(query, SLogDet):
        return kernels.constant(value=1, dtype=working_precision(a)), magnitude
    return magnitude


def _log_quadrature(tridiagonal, n):
    nodes, weights = kernels.gauss_quadrature(tridiagonal.diagonal, tridiagonal.offdiagonal)
    valid = kernels.isfinite(nodes) & (nodes > 0)
    logs = kernels.log(kernels.where(valid, nodes, float("nan")))
    samples = n * kernels.sum(weights * logs, axis=0)
    return guard(_mean(samples), check(kernels.all(valid), Status.UNRESOLVED))


def _stored_coefficient(operator):
    # Reversing a distributed inverse can require a numerical reciprocal of an
    # array weight. Only a coefficient already expressed in the inputs can be shared.
    with Builder(default_dtype=current().default_dtype) as normalization:
        result = coefficient(operator)
    return result, not normalization.body


def _unpreconditioned(a, matrix):
    if matrix is None:
        return True
    if type(matrix) is not Identity or matrix.properties or matrix.shape != a.shape:
        return False
    dtype = current().dtype(working_precision(a))
    return working_dtype(matrix.dtype, dtype) == dtype


def _compatible_slq(a, slq):
    if slq.solve is None:
        return True
    # A named inner solve can change how the estimate applies an inverse term.
    parts = a.factors if isinstance(a, Product) else (a.terms if isinstance(a, Sum) else ())
    return all(_stored_coefficient(part) == (None, True) for part in (a, *parts))


def _krylov_groups(queries, identify):
    systems, estimates = {}, {}
    for q in queries:
        if isinstance(q, LogDet) and q.key is not None:
            estimates.setdefault(identify(q.operator), []).append(q)
        if not isinstance(q, Apply) or getattr(q.method, "x0", None) is not None:
            continue
        a, stored = _stored_coefficient(q.operator)
        if not stored or a is None or not int(a.shape[0]) or not prod(q.vector.shape[1:]):
            continue
        dtype = current().dtype(working_precision(a, q.vector))
        key = identify(a), identify(q.method), dtype
        systems.setdefault(key, (a, []))[1].append(q)

    for (subject, _, dtype), (a, solves) in systems.items():
        for q in estimates.get(subject, ()):
            if dtype == current().dtype(working_precision(a)) and _compatible_slq(a, q.method):
                yield a, (*solves, q)
        if len({q.vector for q in solves}) > 1:
            yield a, solves


@fusion(
    _krylov_groups,
    producers=(conjugate_gradients, logdet_slq),
    when=positive_definite,
    proof="Structax.Krylov.shared_action",
    reference="J. R. Gardner et al., NeurIPS 31 (2018), Algorithm 2 and §3.2",
)
def shared_krylov(a: Operator, queries, *, precondition):
    """Batch coefficient actions across independent Krylov columns.

    The solves retain their preconditioner and tolerances. Fixed-key quadrature
    constructs its reorthogonalized Lanczos projection of the original operator.
    """
    quadrature = queries[-1] if isinstance(queries[-1], LogDet) else None
    solves = queries[:-1] if quadrature is not None else queries
    method = solves[0].method
    matrix = precondition(method)
    if matrix is not None and positive_definite not in properties_of(matrix):
        raise Unsupported("shared CG requires a positive definite preconditioner")
    if _unpreconditioned(a, matrix):
        matrix = None
    method = replace(method, preconditioner=matrix)
    columns = {}
    start = 0
    for q in solves:
        b = q.vector
        if b not in columns:
            width = int(prod(b.shape[1:]))
            columns[b] = slice(start, start + width) if len(b.shape) == 2 else start
            start += width
    blocks = tuple(_rhs(a, v) for v in columns)
    blocks = tuple(v[:, None] if len(v.shape) == 1 else v for v in blocks)
    n = int(a.shape[0])
    rhs = kernels.concatenate(blocks, axis=1)
    options = dict(
        rtol=tolerance(method, rhs.dtype),
        atol=method.atol,
        max_iterations=10 * n if method.max_iterations is None else method.max_iterations,
    )
    if quadrature is None:
        result = kernels.batched_conjugate_gradient(
            lambda v: ask(apply(a, v)),
            _guard_preconditioner(rhs, method),
            precondition=apply_preconditioner(method),
            steps=0,
            probe_columns=0,
            **options,
        )
    else:
        settings = quadrature.method
        starts = sign_probes(a, quadrature.key, settings.probes)
        initial_status = current().result(_guard_preconditioner(rhs, method)).status
        result = kernels.cg_lanczos(
            lambda v: ask(apply(a, v), columns=True),
            rhs,
            starts,
            initial_status,
            precondition=apply_preconditioner(method, columns=True),
            steps=min(n, settings.steps),
            **options,
        )
    for q in solves:
        selected = columns[q.vector]
        value = guard(
            result.value[:, selected],
            check(result.converged[selected], Status.NOT_CONVERGED, per_column=True),
        )
        if quadrature is not None:
            value = guard(value, result.solve_status[selected], per_column=True)
        measure("iterations", result.iterations[selected])
        yield value
    if quadrature is not None:
        yield guard(_log_quadrature(result, n), result.probe_status)


def _shifted_gmres_groups(queries, identify):
    groups = {}
    for q in queries:
        if not isinstance(q, Apply) or type(q.method) is not GMRES:
            continue
        method = q.method
        if method.preconditioner is not None or method.x0 is not None or len(q.vector.shape) != 1:
            continue
        a, stored = _stored_coefficient(q.operator)
        if not stored or a is None:
            continue
        base, shift = a, 0.0
        if isinstance(a, Sum) and len(a.terms) == 2:
            for i, term in enumerate(a.terms):
                if isinstance(term, Identity) and not hasattr(a.weights[i], "dtype"):
                    j = 1 - i
                    if a.weights[j] == 1:
                        base, shift = a.terms[j], a.weights[i]
                        break
        key = identify(base), q.vector, current().dtype(working_precision(a, q.vector))
        groups.setdefault(key, (base, []))[1].append((q, shift))
    for base, members in groups.values():
        if len(members) > 1:
            yield base, tuple(q for q, _ in members)


@fusion(
    _shifted_gmres_groups,
    producers=(generalized_minimal_residual,),
    proof="Structax.KrylovSolvers.shifted_operator_identity",
    reference=(
        "A. Frommer and U. Glässner, Restarted GMRES for Shifted Linear Systems, "
        "SIAM J. Sci. Comput. 19 (1998), doi:10.1137/S1064827596304563"
    ),
)
def shared_shifted_gmres(a: Operator, queries, *, precondition):
    """Share an unrestarted Arnoldi basis when every requested budget fits the restart."""
    shifts, limits, tolerances, absolute = [], [], [], []
    rhs = _rhs(a, queries[0].vector)
    n = int(a.shape[0])
    for q in queries:
        coefficient, _ = _stored_coefficient(q.operator)
        shift = 0.0
        if isinstance(coefficient, Sum):
            shift = next(
                w
                for w, term in zip(coefficient.weights, coefficient.terms, strict=True)
                if isinstance(term, Identity)
            )
        method = q.method
        limit = min(n, 10 * n if method.max_iterations is None else method.max_iterations)
        if limit > method.restart:
            raise Unsupported("shared shifted GMRES requires budgets within one restart")
        shifts.append(shift)
        limits.append(limit)
        tolerances.append(tolerance(method, rhs.dtype))
        absolute.append(method.atol)
    shift_array = kernels.concatenate(
        tuple(kernels.constant(value=s, dtype=rhs.dtype)[None] for s in shifts)
    )
    values, steps, statuses = shifted_gmres(
        lambda v: ask(apply(a, v)),
        rhs,
        shift_array,
        limits=tuple(limits),
        tolerances=tuple(tolerances),
        absolute=tuple(absolute),
        max_iterations=max(limits),
    )
    for j in range(len(queries)):
        measure("iterations", steps[j])
        yield guard(values[:, j], statuses[j])


rules = (
    shared_shifted_gmres,
    solve_bicgstab,
    solve_chebyshev,
    solve_flexible_cg,
    solve_flexible_gmres,
    solve_block_cg,
    solve_block_gmres,
    shared_krylov,
    conjugate_gradients,
    solve_minres,
    generalized_minimal_residual,
    least_squares_minimal_residual,
    lanczos_eigenvalues,
    lanczos_singular_values,
    randomized_singular_values,
    lobpcg_eigenvalues,
    trace_hutchinson,
    diagonal_hutchinson,
    trace_hutchpp,
    trace_xtrace,
    diagonal_xdiag,
    logdet_slq,
)
pending = ()
