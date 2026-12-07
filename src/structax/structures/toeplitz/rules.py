"""Planning rules for Toeplitz inverse statistics, sampling, and Fourier blocks."""

from math import prod

from ... import kernels as k
from ...errors import Unsupported
from ...ir import ask, check, guard, verify
from ...kernels.toeplitz import (
    toeplitz_grid_diagonal,
    toeplitz_grid_frobenius,
    toeplitz_grid_inverse_diagonal,
    toeplitz_grid_sample,
    toeplitz_grid_slogdet,
    toeplitz_grid_solve,
    toeplitz_grid_spectrum,
    toeplitz_grid_values,
    toeplitz_gs_diagonal,
    toeplitz_innovations,
)
from ...operators import Array, Identity, Inverse, Product, Sum, Toeplitz, ToeplitzLevinson
from ...properties import assume, hermitian, positive_definite
from ...queries import (
    Apply,
    Diag,
    Eigvals,
    LogDet,
    Norm,
    Sample,
    SLogDet,
    SVDvals,
    Trace,
    diagonal,
    sample,
    solve,
)
from ...rules.core import properties_of, reduction, rewrite
from .algorithms import CirculantEmbedding, from_spectrum, toeplitz_coordinates
from .operators import BCCB, BTTB, BlockToeplitz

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


@reduction(
    Diag, where=_toeplitz_inverse, proof="Structax.BlockToeplitz.inverse_diagonal", reference=_GS
)
def diagonal_inverse_toeplitz(a: Inverse, offset: int) -> Array:
    """Two endpoint solves and linear prefix sums give the main inverse diagonal."""
    if offset:
        raise Unsupported("Gohberg–Semencul diagonal rule requires offset zero")
    t = a.operand
    if isinstance(t, ToeplitzLevinson):
        last = t.last / t.variances[-1]
        if t.orientation in ("transpose", "conjugate"):
            last = k.conj(last)
        first = k.conj(k.flip(last))
    else:
        indices = k.arange(t.column, n=t.n)
        first = ask(solve(t, k.astype(k.eq(indices, 0), dtype=t.dtype)))
        if hermitian in properties_of(t):
            last = k.conj(k.flip(first))
        else:
            last = ask(solve(t, k.astype(k.eq(indices, t.n - 1), dtype=t.dtype)))
    values, valid = toeplitz_gs_diagonal(first, last)
    return guard(values, check(valid))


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
    return verify(hermitian, t, holds)


@reduction(
    Sample,
    when=(hermitian, positive_definite),
    where=_toeplitz_sampling,
    proof="Structax.BlockToeplitz.innovations_covariance",
    reference=_DURBIN,
)
def sample_toeplitz(a: Toeplitz | Inverse, key: Array, count: int | None) -> Array:
    """Apply the exact innovations root or adjoint whitening root, without a dense factor."""
    t = _sampling_operator(a)
    column, row = toeplitz_coordinates(t)
    herm = _hermitian_check(t, column, row)
    value, refuted, resolved = toeplitz_innovations(
        column, _noise(a, key, count), inverse=isinstance(a, Inverse)
    )
    positive = verify(positive_definite, t, k.eq(refuted, False))
    return guard(value, herm, positive, check(resolved))


@reduction(
    Sample,
    when=(hermitian, positive_definite),
    method=CirculantEmbedding,
    proof="Structax.BlockToeplitz.embedding_covariance",
    reference=_EMBEDDING,
)
def sample_embedding(
    a: Toeplitz, key: Array, count: int | None, method: CirculantEmbedding
) -> Array:
    """Sample a verified positive circulant embedding and retain its leading coordinates."""
    column, row = toeplitz_coordinates(a)
    m = a.n if method.m is None else method.m
    if m < a.n:
        raise ValueError("embedding half-size must be at least the Toeplitz order")
    herm = _hermitian_check(a, column, row)
    embedding = k.concatenate(
        (k.pad(column, after=2 * m - 2 * a.n + 1), k.flip(k.conj(column[1:])))
    )
    h = k.reshape(embedding, shape=(2 * m, 1, 1))
    value, holds, refuted, resolved = toeplitz_grid_sample(
        h, _noise(a, key, count, n=2 * m), grid=(2 * m,), orientation="plain", inverse=False
    )
    # Embedding positivity is an algorithm precondition, not a claim that T is indefinite.
    from ...answers import Status

    return guard(
        value[: a.n],
        herm,
        check(holds),
        check(k.eq(refuted, False), Status.VIOLATED),
        check(resolved),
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
    a: Inverse, key: Array, count: int | None, method: CirculantEmbedding
) -> Array:
    """A checked solve maps a covariance sample to an inverse-covariance sample."""
    return ask(solve(a.operand, ask(sample(a.operand, key, count=count, method=method))))


@reduction(Diag, proof="Structax.BlockToeplitz.lag_diagonal")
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


@reduction(
    Apply,
    batchable=True,
    where=lambda a: isinstance(a.operand, BCCB) and a.shape[0] == a.shape[1],
    proof="Structax.BlockToeplitz.fourier_solve",
    reference=_FOURIER,
)
def solve_bccb(a: Inverse, vector: Array) -> Array:
    """Solve independent Fourier blocks and transform back to grid coordinates."""
    t = a.operand
    value, valid = toeplitz_grid_solve(
        t.coordinates(), vector, grid=t.grid, orientation=t.orientation
    )
    return guard(value, check(valid))


@reduction(SLogDet, proof="Structax.BlockToeplitz.fourier_det", reference=_FOURIER)
def slogdet_bccb(a: BCCB) -> tuple[Array, Array]:
    """The determinant is the product of the Fourier block determinants."""
    if a.shape[0] != a.shape[1]:
        raise Unsupported("determinants need square Fourier blocks")
    return toeplitz_grid_slogdet(a.coordinates(), grid=a.grid, orientation=a.orientation)


@reduction(
    LogDet,
    when=(hermitian, positive_definite),
    proof="Structax.BlockToeplitz.fourier_det",
    reference=_FOURIER,
)
def logdet_bccb(a: BCCB) -> Array:
    """Positive Fourier blocks give log determinant as a sum of log eigenvalues."""
    values, valid = toeplitz_grid_values(
        a.coordinates(), grid=a.grid, orientation=a.orientation, singular=False, hermitian=True
    )
    positive = verify(positive_definite, a, k.all(k.where(k.isfinite(values), values > 0, True)))
    return guard(k.sum(k.log(k.where(values > 0, values, 1))), positive, check(valid))


@reduction(
    Diag,
    where=lambda a: isinstance(a.operand, BCCB),
    proof="Structax.BlockToeplitz.fourier_inverse_diagonal",
    reference=_FOURIER,
)
def diagonal_inverse_bccb(a: Inverse, offset: int) -> Array:
    """Each inverse diagonal block is the average of the inverse Fourier blocks."""
    if offset:
        raise Unsupported("inverse Fourier diagonal rule requires offset zero")
    t = a.operand
    value, valid = toeplitz_grid_inverse_diagonal(
        t.coordinates(), grid=t.grid, orientation=t.orientation
    )
    return guard(value, check(valid))


@reduction(
    Trace, where=lambda a: isinstance(a.operand, BCCB), proof="Structax.BlockToeplitz.inverse_trace"
)
def trace_inverse_bccb(a: Inverse) -> Array:
    """Sum the repeated inverse diagonal blocks."""
    return k.sum(ask(diagonal(a)))


@reduction(
    Sample,
    when=(hermitian, positive_definite),
    where=lambda a: isinstance(_sampling_operator(a), BCCB),
    proof="Structax.BlockToeplitz.fourier_covariance",
    reference=_FOURIER,
)
def sample_bccb(a: BCCB | Inverse, key: Array, count: int | None) -> Array:
    """Apply Hermitian positive Fourier block square roots to isotropic noise."""
    t = _sampling_operator(a)
    value, herm, refuted, resolved = toeplitz_grid_sample(
        t.coordinates(),
        _noise(a, key, count),
        grid=t.grid,
        orientation=t.orientation,
        inverse=isinstance(a, Inverse),
    )
    return guard(
        value,
        verify(hermitian, t, herm),
        verify(positive_definite, t, k.eq(refuted, False)),
        check(resolved),
    )


@reduction(Eigvals, proof="Structax.BlockToeplitz.fourier_eigenvalues", reference=_FOURIER)
def eigvals_bccb(a: BCCB, k: int | None, which: str) -> Array:
    """The multiset of eigenvalues is the union of the Fourier block spectra."""
    herm = hermitian in properties_of(a)
    if a.shape[0] != a.shape[1]:
        raise Unsupported("eigenvalues need square blocks")
    values, valid = toeplitz_grid_values(
        a.coordinates(), grid=a.grid, orientation=a.orientation, singular=False, hermitian=herm
    )
    values = guard(values, check(valid))
    return values if k is None else values[-k:] if herm and which == "largest" else values[:k]


@reduction(SVDvals, proof="Structax.BlockToeplitz.fourier_singular_values", reference=_FOURIER)
def svdvals_bccb(a: BCCB, k: int | None) -> Array:
    """The singular values are the sorted union of the Fourier block singular values."""
    values, valid = toeplitz_grid_values(
        a.coordinates(), grid=a.grid, orientation=a.orientation, singular=True, hermitian=False
    )
    values = guard(values, check(valid))
    return values if k is None else values[:k]


def _same_grid(parts):
    nonunit = [a for a in parts if not isinstance(a, Identity)]
    return (
        bool(nonunit)
        and all(isinstance(a, BCCB) for a in nonunit)
        and all(
            a.grid == nonunit[0].grid and a.block_shape == nonunit[0].block_shape for a in nonunit
        )
    )


def _spectrum(a):
    return toeplitz_grid_spectrum(a.coordinates(), grid=a.grid, orientation=a.orientation)


@rewrite(
    where=lambda a: _same_grid(a.terms),
    proof="Structax.BlockToeplitz.fourier_add",
    reference=_FOURIER,
)
def add_bccb(a: Sum):
    """Sums of matching periodic grids and scalar identities preserve Fourier blocks."""
    first = next(t for t in a.terms if isinstance(t, BCCB))
    values = None
    for weight, term in zip(a.weights, a.terms, strict=True):
        if isinstance(term, Identity):
            b = first.block_shape[0]
            indices = k.arange(first.kernel, n=b)
            v = k.astype(k.eq(indices[:, None], indices[None, :]), dtype=first.dtype)
            v = k.broadcast_to(v, shape=(*first.grid, b, b))
        else:
            v = _spectrum(term)
        values = weight * v if values is None else values + weight * v
    yield assume(from_spectrum(values, first, dtype=a.dtype), *properties_of(a))


@rewrite(
    where=lambda a: (
        len(a.factors) == 2
        and _same_grid(a.factors)
        and all(isinstance(t, BCCB) for t in a.factors)
    ),
    proof="Structax.BlockToeplitz.fourier_product",
    reference=_FOURIER,
)
def multiply_bccb(a: Product):
    """Matching periodic grids multiply their Fourier blocks in order."""
    left, right = a.factors
    # matmul's ordinary kernel accepts batches on the backend; symbolic matmul is 2-D.
    b = left.block_shape[0]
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


rules = (
    diagonal_inverse_toeplitz,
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
    sample_bccb,
    eigvals_bccb,
    svdvals_bccb,
    add_bccb,
    multiply_bccb,
)
