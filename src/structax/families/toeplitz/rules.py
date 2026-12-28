"""Planning rules for Toeplitz inverse statistics, sampling, and DFT blocks."""

from math import prod
from typing import Any

from ... import kernels as k
from ...algebra import TensorNetwork
from ...calculus.derivatives import diagonal_pullback, pair, trace_pullback
from ...calculus.differentials import inverse_endpoints, trace_or_diagonal_variation
from ...calculus.protocols import coordinates, zero_entries
from ...calculus.tangents import diagonal_tangent, trace_tangent
from ...checks import backward_error, column_norm, pivot_tolerance, solve_tolerance
from ...errors import Unsupported
from ...ir import ask, guard, require, verify_promise
from ...methods import CirculantEmbedding
from ...operators import (
    Array,
    Factored,
    Inverse,
    Operator,
    Product,
    Sum,
    Toeplitz,
    ToeplitzLevinson,
    same,
)
from ...properties import assume, hermitian, positive_definite, positive_semidefinite, symmetric
from ...queries import (
    Apply,
    DiagonalEntries,
    Eigenvalues,
    Entries,
    LogDet,
    Norm,
    Sample,
    SingularValues,
    SLogDet,
    Trace,
    apply,
    diagonal,
    sample,
    solve,
)
from ...rules import forms as factored_forms
from ...rules.core import (
    Law,
    Pullback,
    fact,
    factorization,
    properties_of,
    pullback,
    reduction,
    rewrite,
    tangent,
)
from .algorithms import (
    from_spectrum,
    toeplitz_coordinates,
    toeplitz_grid_diagonal,
    toeplitz_grid_inverse_diagonal,
    toeplitz_grid_sample,
    toeplitz_grid_slogdet,
    toeplitz_grid_solve,
    toeplitz_grid_values,
    toeplitz_gs_diagonal,
    toeplitz_innovations,
)
from .convolution import toeplitz_grid_frobenius, toeplitz_grid_spectrum
from .frequency import (
    BlockCirculantRoot,
    block_circulant_cholesky,
    block_circulant_inverse_lags,
    block_circulant_inverse_variation,
)
from .operators import (
    BCCB,
    BTTB,
    BlockCirculant,
    BlockToeplitz,
    SummedBlockCirculant,
    lag_sum,
    same_grid,
)

_GS = "I. Gohberg and A. Semencul, Matematicheskie Issledovaniya 7 (1972), 201–223"
_DURBIN = (
    "J. Durbin, The fitting of time-series models, Rev. Int. Stat. Inst. 28 (1960), "
    "doi:10.2307/1401322"
)
_FOURIER = "P. J. Davis, Circulant Matrices, Wiley (1979)"
_EMBEDDING = (
    "A. T. A. Wood and G. Chan, Simulation of stationary Gaussian processes, "
    "JCGS 3 (1994), doi:10.1080/10618600.1994.10474655"
)


def _toeplitz_inverse(a):
    return isinstance(a.operand, (Toeplitz, ToeplitzLevinson))


def _inverse_generators(t):
    """The first and last columns x, y of T⁻¹, with statuses for the two failures of the
    Gohberg–Semencul formula: a column that does not solve its system, and rounding
    amplified by ‖T‖ ‖x‖ ‖y‖ / |x₀|, which bounds the conditioning up to a factor 2√n."""
    # Both columns carry the error of their own solve, hence the wider allowance.
    tolerance = pivot_tolerance(t.shape[0], t.dtype, c=64.0)
    statuses = []
    if isinstance(t, ToeplitzLevinson):
        first, last = inverse_endpoints(t)
        # No column entry of a positive definite T exceeds its diagonal, the first variance.
        norm = t.variances[0] * int(t.shape[0]) ** 0.5
    else:
        indices = k.arange(t.column, n=t.n)
        units = tuple(k.astype(k.eq(indices, i), dtype=t.dtype) for i in (0, t.n - 1))
        first = ask(solve(t, units[0]))
        reflected = hermitian in properties_of(t)
        last = k.conj(k.flip(first)) if reflected else ask(solve(t, units[1]))
        column, row = toeplitz_coordinates(t)
        lower = k.maximum(column_norm(column), column_norm(row))
        norm = t.norm_bound()
        for x, unit in ((first, units[0]), (last, units[1])):
            error = backward_error(ask(apply(t, x)), x, unit, lower)
            statuses.append(require(error <= solve_tolerance(t.n, t.dtype)))
    pivot = k.abs(first[0])
    ratio = column_norm(last) / k.where(pivot > 0, pivot, 1)
    amplification = norm * column_norm(first) * ratio
    statuses.append(require((pivot > 0) & (tolerance * amplification < 1)))
    return first, last, statuses


@reduction(
    DiagonalEntries,
    where=_toeplitz_inverse,
    proof="Structax.ToeplitzSelection.inverse_entry",
    reference=_GS,
)
def diagonal_inverse_toeplitz(a: Inverse, offset: int) -> Array:
    """Two endpoint solves and linear prefix sums give any diagonal of the inverse.

    `Structax.ToeplitzSelection.inverse_lag_step` is the step along a diagonal, and
    `Structax.BlockToeplitz.inverse_diagonal` is the main diagonal in factored form."""
    n = int(a.shape[0])
    if abs(offset) >= n:
        return k.zeros((0,), dtype=a.dtype)
    first, last, statuses = _inverse_generators(a.operand)
    values, valid = toeplitz_gs_diagonal(first, last, offset=offset)
    return guard(values, require(valid), *statuses)


@reduction(
    Entries,
    where=_toeplitz_inverse,
    proof="Structax.ToeplitzSelection.inverse_entry",
    reference=_GS,
)
def entries_inverse_toeplitz(a: Inverse, rows: Array, cols: Array) -> Array:
    """Each entry of the inverse is a sum of at most 2n products of its end columns."""
    rows, cols, coordinate_statuses = coordinates(a, rows, cols)
    if not int(a.shape[0]) or not int(rows.shape[0]):
        return guard(zero_entries(a, rows), *coordinate_statuses)
    first, last, statuses = _inverse_generators(a.operand)
    n = int(a.shape[0])
    scale = k.maximum(k.max(k.abs(first)), k.max(k.abs(last)))
    scale = k.where(scale > 0, scale, 1)
    x, y = first / scale, last / scale
    steps = k.arange(x, n=n)

    def entry(row, col):
        below, above = k.maximum(row - col, 0), k.maximum(col - row, 0)
        active = steps <= row - below
        later = active & (steps > 0)

        def pick(values, indices, present):
            return k.where(present, k.gather(values, k.where(present, indices, 0)), 0)

        products = pick(x, steps + below, active) * pick(y, n - 1 - above - steps, active)
        shifted = pick(y, steps + below - 1, later) * pick(x, n - above - steps, later)
        return k.sum(products - shifted)

    values = k.map(entry, (rows, cols), count=rows.shape[0])
    values = values / k.where(k.eq(x[0], 0), 1, x[0]) * scale
    return guard(values, require(k.all(k.isfinite(values))), *coordinate_statuses, *statuses)


@reduction(
    Trace, where=_toeplitz_inverse, proof="Structax.BlockToeplitz.inverse_trace", reference=_GS
)
def trace_inverse_toeplitz(a: Inverse) -> Array:
    """Sum the linear-time Gohberg–Semencul diagonal."""
    return k.sum(ask(diagonal(a)))


def _sampling_operator(a):
    return a.operand if isinstance(a, Inverse) else a


def _toeplitz_sampling(a):
    return isinstance(_sampling_operator(a), Toeplitz)


def _noise(a, key, count, *, n=None):
    if key is None:
        raise Unsupported("a sample needs a random key")
    n = int(a.shape[0]) if n is None else n
    return k.normal(key, shape=(n,) if count is None else (n, count), dtype=a.dtype)


def _hermitian_check(t, column, row):
    holds = k.eq(k.imag(column[0]), 0) & k.all(k.eq(row[1:], k.conj(column[1:])))
    return verify_promise(hermitian, t, holds)


@reduction(
    Sample,
    when=(hermitian, positive_definite),
    where=_toeplitz_sampling,
    proof="Structax.BlockToeplitz.innovations_covariance",
    reference=_DURBIN,
)
def sample_toeplitz(a: Toeplitz | Inverse, key: Array, num_samples: int | None) -> Array:
    """Apply the exact innovations root or adjoint whitening root, without a dense factor."""
    t = _sampling_operator(a)
    column, row = toeplitz_coordinates(t)
    herm = _hermitian_check(t, column, row)
    value, refuted, resolved = toeplitz_innovations(
        column, _noise(a, key, num_samples), inverse=isinstance(a, Inverse)
    )
    positive = verify_promise(positive_definite, t, k.eq(refuted, False))
    return guard(value, herm, positive, require(resolved))


@reduction(
    Sample,
    when=(hermitian, positive_definite),
    method=CirculantEmbedding,
    proof="Structax.BlockToeplitz.embedding_covariance",
    reference=_EMBEDDING,
)
def sample_embedding(
    a: Toeplitz, key: Array, num_samples: int | None, method: CirculantEmbedding
) -> Array:
    """Sample a verified positive circulant embedding and retain its leading coordinates."""
    column, row = toeplitz_coordinates(a)
    m = a.n if method.size is None else method.size
    if m < a.n:
        raise ValueError("embedding half-size must be at least the Toeplitz order")
    herm = _hermitian_check(a, column, row)
    embedding = k.concatenate(
        (k.pad(column, after=2 * m - 2 * a.n + 1), k.flip(k.conj(column[1:])))
    )
    h = k.reshape(embedding, shape=(2 * m, 1, 1))
    value, holds, refuted, resolved = toeplitz_grid_sample(
        h, _noise(a, key, num_samples, n=2 * m), grid=(2 * m,), orientation="plain", inverse=False
    )
    # Embedding positivity is an algorithm precondition, not a claim that T is indefinite.
    from ...result import Status

    return guard(
        value[: a.n],
        herm,
        require(holds),
        require(k.eq(refuted, False), Status.VIOLATED),
        require(resolved),
    )


@reduction(
    Sample,
    when=(hermitian, positive_definite),
    where=lambda a: isinstance(a.operand, Toeplitz),
    method=CirculantEmbedding,
    proof="Structax.BlockToeplitz.precision_covariance",
    reference=_EMBEDDING,
)
def sample_inverse_embedding(
    a: Inverse, key: Array, num_samples: int | None, method: CirculantEmbedding
) -> Array:
    """A checked solve maps a covariance sample to an inverse-covariance sample."""
    return ask(
        solve(a.operand, ask(sample(a.operand, key, num_samples=num_samples, method=method)))
    )


@reduction(DiagonalEntries, proof="Structax.BlockToeplitz.lag_diagonal")
def diagonal_grid(a: BCCB | BTTB | BlockToeplitz, offset: int) -> Array:
    """The diagonal reads the corresponding signed or periodic lag entries."""
    return toeplitz_grid_diagonal(
        a.coordinates(),
        grid=a.grid,
        orientation=a.orientation,
        periodic=isinstance(a, BCCB),
        offset=offset,
    )


@reduction(Trace, proof="Structax.BlockToeplitz.lag_trace")
def trace_grid(a: BCCB | BTTB | BlockToeplitz) -> Array:
    """The trace sums the zero-lag block diagonal once per grid point."""
    return k.sum(ask(diagonal(a)))


@reduction(Norm, proof="Structax.BlockToeplitz.lag_frobenius")
def norm_grid(a: BCCB | BTTB | BlockToeplitz, ord: str | int) -> Array:
    """The Frobenius norm counts the multiplicity of every lag."""
    if ord != "fro":
        raise Unsupported("lag multiplicities give the Frobenius norm")
    return toeplitz_grid_frobenius(a.coordinates(), grid=a.grid, periodic=isinstance(a, BCCB))


def square_blocks(a: Operator) -> bool:
    """Whether `a` (or every factor of a `Product`) has square blocks."""
    if isinstance(a, Inverse):
        return square_blocks(a.operand)
    if isinstance(a, Product):
        return bool(a.factors) and all(square_blocks(factor) for factor in a.factors)
    return a.shape[0] == a.shape[1]


_FOURIER_SOLVE = Law("Structax.BlockToeplitz.fourier_solve", domain=square_blocks)
_FOURIER_DET = Law("Structax.BlockToeplitz.fourier_det", domain=square_blocks)
_FOURIER_INVERSE_DIAGONAL = Law(
    "Structax.BlockToeplitz.fourier_inverse_diagonal", domain=square_blocks
)
_FOURIER_COVARIANCE = Law("Structax.BlockToeplitz.fourier_covariance", domain=square_blocks)
_FOURIER_EIGENVALUES = Law("Structax.BlockToeplitz.fourier_eigenvalues", domain=square_blocks)
# `fourier_singular_values` and `fourier_add` in Lean currently state the square case
# (`Matrix n n R`); two-basis rectangular generalizations are tracked alongside #236
# (`fourier_product_rect`), while these rules keep supporting rectangular blocks at runtime.
_FOURIER_SINGULAR_VALUES = Law("Structax.BlockToeplitz.fourier_singular_values")
_FOURIER_ADD = Law("Structax.BlockToeplitz.fourier_add", domain=lambda a: same_grid(a.terms))
_FOURIER_PRODUCT = Law("Structax.BlockToeplitz.fourier_product", domain=square_blocks)


def _definite_blocks(a):
    """Whether one Cholesky factor per frequency answers the queries on A."""
    return isinstance(a, BlockCirculant) and {hermitian, positive_definite} <= properties_of(a)


@reduction(
    Apply,
    batchable=True,
    where=lambda a: isinstance(a.operand, BCCB) and not _definite_blocks(a.operand),
    proof=_FOURIER_SOLVE,
    reference=_FOURIER,
)
def solve_bccb(a: Inverse, vector: Array) -> Array:
    """Solve independent DFT blocks and transform back to grid coordinates."""
    t = a.operand
    value, valid = toeplitz_grid_solve(
        t.coordinates(), vector, grid=t.grid, orientation=t.orientation
    )
    return guard(value, require(valid))


@reduction(SLogDet, proof=_FOURIER_DET, reference=_FOURIER)
def slogdet_bccb(a: BCCB) -> tuple[Array, Array]:
    """The determinant is the product of the DFT block determinants."""
    return toeplitz_grid_slogdet(a.coordinates(), grid=a.grid, orientation=a.orientation)


@reduction(
    LogDet,
    when=(hermitian, positive_definite),
    where=lambda a: not _definite_blocks(a),
    proof=_FOURIER_DET,
    reference=_FOURIER,
)
def logdet_bccb(a: BCCB) -> Array:
    """Positive DFT blocks give log determinant as a sum of log eigenvalues."""
    values, valid = toeplitz_grid_values(
        a.coordinates(), grid=a.grid, orientation=a.orientation, singular=False, hermitian=True
    )
    positive = verify_promise(
        positive_definite, a, k.all(k.where(k.isfinite(values), values > 0, True))
    )
    return guard(k.sum(k.log(k.where(values > 0, values, 1))), positive, require(valid))


@reduction(
    DiagonalEntries,
    where=lambda a: isinstance(a.operand, BCCB) and not _definite_blocks(a.operand),
    proof=_FOURIER_INVERSE_DIAGONAL,
    reference=_FOURIER,
)
def diagonal_inverse_bccb(a: Inverse, offset: int) -> Array:
    """Each inverse diagonal block is the average of the inverse DFT blocks."""
    if offset:
        raise Unsupported("inverse DFT diagonal rule requires offset zero")
    t = a.operand
    value, valid = toeplitz_grid_inverse_diagonal(
        t.coordinates(), grid=t.grid, orientation=t.orientation
    )
    return guard(value, require(valid))


@reduction(
    Trace,
    where=lambda a: isinstance(a.operand, BCCB) and not _definite_blocks(a.operand),
    proof="Structax.BlockToeplitz.inverse_trace",
)
def trace_inverse_bccb(a: Inverse) -> Array:
    """Sum the repeated inverse diagonal blocks."""
    return k.sum(ask(diagonal(a)))


@reduction(
    Sample,
    when=(hermitian, positive_definite),
    where=lambda a: (
        isinstance(_sampling_operator(a), BCCB) and not _definite_blocks(_sampling_operator(a))
    ),
    proof=_FOURIER_COVARIANCE,
    reference=_FOURIER,
)
def sample_bccb(a: BCCB | Inverse, key: Array, num_samples: int | None) -> Array:
    """Apply Hermitian positive DFT block square roots to isotropic noise."""
    t = _sampling_operator(a)
    value, herm, refuted, resolved = toeplitz_grid_sample(
        t.coordinates(),
        _noise(a, key, num_samples),
        grid=t.grid,
        orientation=t.orientation,
        inverse=isinstance(a, Inverse),
    )
    return guard(
        value,
        verify_promise(hermitian, t, herm),
        verify_promise(positive_definite, t, k.eq(refuted, False)),
        require(resolved),
    )


@factorization(
    factored_forms.sqrt_factor,
    where=_definite_blocks,
    when=(hermitian, positive_definite),
    proof=_FOURIER_COVARIANCE,
    reference=_FOURIER,
)
def block_circulant_root(a: BlockCirculant) -> Operator:
    """A = R Rᴴ with R block circulant and lower triangular at each frequency. The factor
    serves solves, determinants, samples and inverse entries."""
    terms = (a.magnitude,) if isinstance(a, SummedBlockCirculant) else ()
    lower, herm, refuted, resolved = block_circulant_cholesky(
        a.coordinates(), *terms, grid=a.grid, orientation=a.orientation
    )
    statuses = (
        verify_promise(hermitian, a, herm),
        verify_promise(positive_definite, a, k.eq(refuted, False)),
        require(resolved),
    )
    root = BlockCirculantRoot(guard(lower, *statuses), a.dtype.kind != "c")
    return root @ root.H


def _plain_root(a):
    return isinstance(a, BlockCirculantRoot) and a.orientation in ("plain", "conjugate")


def _held_root(a):
    """The frequency root R when `a` is R Rᴴ, also when a plan holds it as a factor."""
    while isinstance(a, Factored):
        a = a.factorization
    if isinstance(a, Product) and len(a.factors) == 2:
        left, right = a.factors
        if _plain_root(left) and same(left.H, right):
            return left
    return None


def _inverse_root(factors):
    """The frequency root R when these factors multiply to (R Rᴴ)⁻¹."""
    if not all(isinstance(p, Inverse) for p in factors):
        return None
    if len(factors) == 1:
        return _held_root(factors[0].operand)
    if len(factors) == 2:
        left, right = (p.operand for p in factors)
        if _plain_root(right) and same(right.H, left):
            return right
    return None


def _inverse_gram(a):
    factors = a.factors if isinstance(a, Product) else (a,)
    return _inverse_root(factors)


@reduction(
    Apply,
    batchable=True,
    where=lambda a: isinstance(a.operand, BlockCirculantRoot),
    proof=_FOURIER_SOLVE,
    reference=_FOURIER,
)
def solve_block_circulant_root(a: Inverse, vector: Array) -> Array:
    """Substitute through the triangular block of every frequency."""
    root: Any = a.operand
    return root.solve(vector)


@reduction(
    Apply,
    batchable=True,
    where=lambda a: _inverse_gram(a) is not None,
    proof="Structax.ToeplitzSelection.frequency_solve",
    reference=_FOURIER,
)
def solve_block_circulant_gram(a: Product, vector: Array) -> Array:
    """Both triangular sweeps of A⁻¹ = R⁻ᴴ R⁻¹ share one FFT pair."""
    return _inverse_gram(a).solve_gram(vector)


@reduction(SLogDet, proof="Structax.ToeplitzSelection.frequency_logdet", reference=_FOURIER)
def slogdet_block_circulant_root(a: BlockCirculantRoot) -> tuple[Array, Array]:
    """Triangular blocks with positive diagonals give log det R as a sum of logs."""
    value = a.log_pivots()
    return k.ones((), dtype=a.dtype, like=value), value


def _inverse_lags(root):
    lags = block_circulant_inverse_lags(root.factor, grid=root.grid, real=root.real_valued)
    return k.conj(lags) if root.orientation == "conjugate" else lags


def _lag_diagonal(lags, root, offset):
    return toeplitz_grid_diagonal(
        lags, grid=root.grid, orientation="plain", periodic=True, offset=offset
    )


@reduction(
    DiagonalEntries,
    where=lambda a: _inverse_gram(a) is not None,
    proof="Structax.ToeplitzSelection.frequency_solve",
    reference=_FOURIER,
)
def diagonal_inverse_block_circulant(a: Product, offset: int) -> Array:
    """A⁻¹ is block circulant with frequency blocks Lₖ⁻ᴴ Lₖ⁻¹, so its lags hold each diagonal."""
    root = _inverse_gram(a)
    return _lag_diagonal(_inverse_lags(root), root, offset)


@reduction(
    Trace,
    where=lambda a: _inverse_gram(a) is not None,
    proof="Structax.BlockToeplitz.inverse_trace",
)
def trace_inverse_block_circulant(a: Product) -> Array:
    """Sum the repeated diagonal of the zero lag of A⁻¹."""
    return k.sum(ask(diagonal(a)))


def _inverse_times_blocks(a):
    if len(a.factors) not in (2, 3) or not isinstance(a.factors[-1], BlockCirculant):
        return None
    root, varied = _inverse_root(a.factors[:-1]), a.factors[-1]
    if root is None or root.grid != varied.grid or root.shape != varied.shape:
        return None
    return root, varied


@reduction(
    Trace,
    where=lambda a: _inverse_times_blocks(a) is not None,
    proof="Structax.ToeplitzSelection.inverse_lag_trace",
    reference=_FOURIER,
)
def trace_inverse_block_product(a: Product) -> Array:
    """tr(A⁻¹ B) = N Σ ⟨Vₕ, Bₕ⟩ over the lag blocks V of the Hermitian A⁻¹."""
    root, varied = _inverse_times_blocks(a)
    lags = _inverse_lags(root)
    if varied.orientation in ("transpose", "adjoint"):
        # A⁻¹ is Hermitian, so lag −h of Bᵀ against V is lag h of B against V̄.
        lags = k.conj(lags)
    values = varied.coordinates()
    if varied.orientation in ("conjugate", "adjoint"):
        values = k.conj(values)
    return int(prod(root.grid)) * k.sum(k.conj(lags) * values)


def _varied_blocks(a):
    """The block circulant leaf of this expression, with any shifts by multiples of I added."""
    return a if isinstance(a, BlockCirculant) else BlockCirculant(lag_sum(a)[0])


def _varied_inverse_blocks(query):
    """Whether the query asks for entries of A⁻¹ with A definite and block circulant."""
    if query.method is not None or not isinstance(query.operator, Inverse):
        return False
    a = query.operator.operand
    return _definite_blocks(a) or (
        isinstance(a, Sum)
        and same_grid(a.terms)
        and any(isinstance(term, BlockCirculant) for term in a.terms)
        and {hermitian, positive_definite} <= properties_of(a)
    )


def _inverse_variation(query, operator):
    """The requested diagonal of −A⁻¹ dA A⁻¹, or its sum for a trace. A plan that holds no
    frequency root of A uses the general variation."""
    root = _inverse_gram(query.operator)
    if root is None:
        return trace_or_diagonal_variation(query, operator)
    varied = _varied_blocks(operator.operand)
    conjugate = root.orientation == "conjugate"
    varied = varied.H.T if conjugate else varied
    lags = block_circulant_inverse_variation(
        root.factor,
        varied.coordinates(),
        grid=root.grid,
        orientation=varied.orientation,
        real=root.real_valued,
    )
    lags = k.conj(lags) if conjugate else lags
    if isinstance(query, Trace):
        return -k.sum(_lag_diagonal(lags, root, 0))
    return -_lag_diagonal(lags, root, query.offset)


@pullback(
    DiagonalEntries,
    specializes=diagonal_pullback,
    where=_varied_inverse_blocks,
    proof="Structax.ToeplitzSelection.inverse_variation",
    reference=_FOURIER,
)
def diagonal_inverse_block_pullback(query, value, cotangent) -> Pullback:
    """d A⁻¹ = −A⁻¹ dA A⁻¹ stays block circulant, so its lags hold d diag(A⁻¹)."""
    return Pullback({}, lambda operator: pair(cotangent, _inverse_variation(query, operator)))


@tangent(
    DiagonalEntries,
    specializes=diagonal_tangent,
    where=_varied_inverse_blocks,
    proof="Structax.ToeplitzSelection.inverse_variation",
    reference=_FOURIER,
)
def diagonal_inverse_block_tangent(query, value, d) -> Array:
    """Read the diagonal of −A⁻¹ dA A⁻¹ from its lag blocks."""
    return d(lambda q: _inverse_variation(query, q.operator))


@pullback(
    Trace,
    specializes=trace_pullback,
    where=_varied_inverse_blocks,
    proof="Structax.ToeplitzSelection.inverse_variation",
    reference=_FOURIER,
)
def trace_inverse_block_pullback(query, value, cotangent) -> Pullback:
    """d tr A⁻¹ = −tr(A⁻¹ dA A⁻¹) sums the zero lag of a block circulant matrix."""
    return Pullback({}, lambda operator: pair(cotangent, _inverse_variation(query, operator)))


@tangent(
    Trace,
    specializes=trace_tangent,
    where=_varied_inverse_blocks,
    proof="Structax.ToeplitzSelection.inverse_variation",
    reference=_FOURIER,
)
def trace_inverse_block_tangent(query, value, d) -> Array:
    """Sum the zero lag of −A⁻¹ dA A⁻¹ over the grid."""
    return d(lambda q: _inverse_variation(query, q.operator))


@reduction(Eigenvalues, proof=_FOURIER_EIGENVALUES, reference=_FOURIER)
def eigvals_bccb(a: BCCB, k: int | None, which: str) -> Array:
    """The multiset of eigenvalues is the union of the DFT block spectra."""
    herm = hermitian in properties_of(a)
    values, valid = toeplitz_grid_values(
        a.coordinates(),
        grid=a.grid,
        orientation=a.orientation,
        singular=False,
        hermitian=herm,
        which=None if k is None else which,
    )
    values = guard(values, require(valid))
    return values if k is None else values[:k]


@reduction(SingularValues, proof=_FOURIER_SINGULAR_VALUES, reference=_FOURIER)
def svdvals_bccb(a: BCCB, k: int | None) -> Array:
    """The singular values are the sorted union of the DFT block singular values."""
    values, valid = toeplitz_grid_values(
        a.coordinates(), grid=a.grid, orientation=a.orientation, singular=True, hermitian=False
    )
    values = guard(values, require(valid))
    return values if k is None else values[:k]


def _spectrum(a):
    return toeplitz_grid_spectrum(a.coordinates(), grid=a.grid, orientation=a.orientation)


@rewrite(proof=_FOURIER_ADD, reference=_FOURIER)
def add_bccb(a: Sum):
    """Sums of matching periodic grids and scalar identities add their lag blocks."""
    lags, magnitude = lag_sum(a)
    result: BCCB
    if any(isinstance(term, BlockCirculant) for term in a.terms):
        result = SummedBlockCirculant(lags, magnitude)
    else:
        grid = next(term.grid for term in a.terms if isinstance(term, BCCB))
        result = BCCB(k.reshape(lags, shape=grid))
    yield assume(result, *properties_of(a))


@rewrite(
    where=lambda a: (
        len(a.factors) == 2 and all(isinstance(t, BCCB) for t in a.factors) and same_grid(a.factors)
    ),
    proof=_FOURIER_PRODUCT,
    reference=_FOURIER,
)
def multiply_bccb(a: Product):
    """A common Fourier basis lets us multiply square DFT blocks in order."""
    left, right = a.factors
    assert isinstance(left, BCCB) and isinstance(right, BCCB)
    # matmul's ordinary kernel accepts batches on the backend; symbolic matmul is 2-D.
    b = left.oriented_block_shape[0]
    ls = k.reshape(_spectrum(left), shape=(prod(left.grid), b, b))
    rs = k.reshape(_spectrum(right), shape=(prod(left.grid), b, b))
    indices = k.arange(left.kernel, n=prod(left.grid))
    values = k.map(
        lambda i: k.matmul(k.gather(ls, i), k.gather(rs, i)), indices, count=prod(left.grid)
    )
    yield assume(
        from_spectrum(k.reshape(values, shape=(*left.grid, b, b)), left, dtype=a.dtype),
        *properties_of(a),
    )


def _hadamard_grid(a):
    left, right = a._entrywise_operands
    return (
        isinstance(left, (BCCB, BTTB, BlockToeplitz))
        and all(
            isinstance(left, kind) == isinstance(right, kind)
            for kind in (BCCB, BlockCirculant, BTTB, BlockToeplitz)
        )
        and left.grid == right.grid
        and left.shape == right.shape
    )


def _hadamard_toeplitz(a):
    return isinstance(a._entrywise_operands[0], Toeplitz) and isinstance(
        a._entrywise_operands[1], Toeplitz
    )


def _hadamard_closed(a):
    return _hadamard_toeplitz(a) or _hadamard_grid(a)


@fact(
    hermitian,
    when=hermitian,
    where=lambda a: bool(a._entrywise_operands) and (_hadamard_closed(a)),
    proof="Matrix.IsHermitian.hadamard",
)
def hermitian_hadamard_toeplitz(a: TensorNetwork):
    """Entrywise products of Hermitian lag matrices remain Hermitian."""
    return a._entrywise_operands


@fact(
    symmetric,
    when=symmetric,
    where=lambda a: bool(a._entrywise_operands) and (_hadamard_closed(a)),
    proof="Structax.BlockToeplitz.hadamard_symmetric",
)
def symmetric_hadamard_toeplitz(a: TensorNetwork):
    """Entrywise products of symmetric lag matrices remain symmetric."""
    return a._entrywise_operands


@fact(
    positive_definite,
    when=positive_definite,
    where=lambda a: bool(a._entrywise_operands) and (_hadamard_closed(a)),
    proof="Structax.BlockToeplitz.hadamard_posDef",
)
def positive_hadamard_toeplitz(a: TensorNetwork):
    """The Schur product of two positive definite matrices is positive definite."""
    return a._entrywise_operands


@fact(
    positive_semidefinite,
    when=positive_semidefinite,
    where=lambda a: bool(a._entrywise_operands) and (_hadamard_closed(a)),
    proof="Structax.BlockToeplitz.hadamard_posSemidef",
)
def semidefinite_hadamard_toeplitz(a: TensorNetwork):
    """The Schur product of two positive semidefinite matrices is positive semidefinite."""
    return a._entrywise_operands


@rewrite(
    where=lambda a: bool(a._entrywise_operands) and (_hadamard_toeplitz(a)),
    proof="Structax.BlockToeplitz.hadamard_toeplitz",
)
def hadamard_toeplitz(a: TensorNetwork):
    """Multiply the oriented first columns and rows without forming either matrix."""
    lc, lr = toeplitz_coordinates(a._entrywise_operands[0])
    rc, rr = toeplitz_coordinates(a._entrywise_operands[1])
    yield assume(Toeplitz(lc * rc, lr * rr, a._entrywise_operands[0].n), *properties_of(a))


def _oriented_coordinates(a):
    values = a.coordinates()
    if a.orientation in ("transpose", "adjoint"):
        for axis in range(len(a.grid)):
            if isinstance(a, BCCB):
                # Modular negation fixes lag zero and reverses the remaining lags.
                values = k.moveaxis(values, source=axis, destination=0)
                values = k.concatenate((values[:1], k.flip(values[1:])))
                values = k.moveaxis(values, source=0, destination=axis)
            else:
                values = k.flip(values, axis=axis)
        values = k.moveaxis(values, source=-1, destination=-2)
    if a.orientation in ("adjoint", "conjugate"):
        values = k.conj(values)
    return values


@rewrite(
    where=lambda a: bool(a._entrywise_operands) and (_hadamard_grid(a)),
    proof="Structax.BlockToeplitz.hadamard_lags",
)
def hadamard_grid(a: TensorNetwork):
    """Matching signed or periodic lag grids close under entrywise products."""
    left = a._entrywise_operands[0]
    values = _oriented_coordinates(left) * _oriented_coordinates(a._entrywise_operands[1])
    if isinstance(left, BlockToeplitz):
        n = left.grid[0]
        column = values[n - 1 :]
        row = k.concatenate((column[:1], k.flip(values[: n - 1])))
        result = BlockToeplitz(column, row)
    elif isinstance(left, BlockCirculant):
        result = BlockCirculant(values)
    elif isinstance(left, BCCB):
        result = BCCB(k.reshape(values, shape=left.grid))
    else:
        result = BTTB(k.reshape(values, shape=left.kernel.shape), left.grid)
    yield assume(result, *properties_of(a))


rules = (
    hadamard_toeplitz,
    hadamard_grid,
    hermitian_hadamard_toeplitz,
    symmetric_hadamard_toeplitz,
    positive_hadamard_toeplitz,
    semidefinite_hadamard_toeplitz,
    diagonal_inverse_toeplitz,
    entries_inverse_toeplitz,
    trace_inverse_toeplitz,
    sample_toeplitz,
    sample_embedding,
    sample_inverse_embedding,
    diagonal_grid,
    trace_grid,
    norm_grid,
    solve_bccb,
    slogdet_bccb,
    logdet_bccb,
    diagonal_inverse_bccb,
    trace_inverse_bccb,
    block_circulant_root,
    solve_block_circulant_root,
    solve_block_circulant_gram,
    slogdet_block_circulant_root,
    diagonal_inverse_block_circulant,
    trace_inverse_block_circulant,
    trace_inverse_block_product,
    diagonal_inverse_block_pullback,
    diagonal_inverse_block_tangent,
    trace_inverse_block_pullback,
    trace_inverse_block_tangent,
    sample_bccb,
    eigvals_bccb,
    svdvals_bccb,
    add_bccb,
    multiply_bccb,
)
