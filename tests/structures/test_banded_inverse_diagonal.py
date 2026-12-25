"""The inverse diagonal of a general band against dense references and adversarial pivots."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.backends import by_name
from structax.errors import PlanningError
from structax.families.banded.direct import _pack
from structax.families.banded.pivoted import inverse_norm, solve_with_exponents
from structax.families.banded.substitution import scaled_band_solve
from structax.ir.program import column_loops
from structax.kernels import structured
from structax.operators import BandedLU
from structax.planner.structure import separate_inputs

jax.config.update("jax_enable_x64", True)

LIMITS = stx.Limits(max_dense_entries=0, max_column_loops=0)
ORIENTATIONS = {
    "plain": (lambda a: a, lambda a: a),
    "transpose": (lambda a: a.T, lambda a: a.T),
    "adjoint": (lambda a: a.H, lambda a: a.conj().T),
    "conjugate": (lambda a: a.conj(), lambda a: a.conj()),
}
SHAPES = ((2, 1, 1), (5, 1, 1), (6, 2, 1), (7, 1, 3), (9, 3, 2), (4, 3, 3))


def random_bands(rng, n, lower, upper, complex_values=False, dtype=None):
    offsets = tuple(range(-lower, upper + 1))
    bands = []
    for offset in offsets:
        values = rng.normal(size=n - abs(offset))
        if complex_values:
            values = values + 1j * rng.normal(size=n - abs(offset))
        bands.append(values if dtype is None else values.astype(dtype))
    return bands, offsets


def assembled(bands, offsets, xp=np):
    return sum(xp.diag(band, offset) for band, offset in zip(bands, offsets, strict=True))


def on_backend(bands, backend):
    return [jnp.asarray(band) for band in bands] if backend == "jax" else bands


def tridiagonal(lower, diagonal, upper, backend):
    bands = [np.asarray(band, dtype=float) for band in (lower, diagonal, upper)]
    return stx.banded(on_backend(bands, backend), (-1, 0, 1)), assembled(bands, (-1, 0, 1))


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize("complex_values", [False, True])
def test_every_diagonal_in_the_band(backend, orientation, complex_values):
    rng = np.random.default_rng(1)
    orient, orient_dense = ORIENTATIONS[orientation]
    with stx.use_backend(backend):
        for n, lower, upper in SHAPES:
            bands, offsets = random_bands(rng, n, lower, upper, complex_values)
            a = orient(stx.banded(on_backend(bands, backend), offsets))
            inverse = np.linalg.inv(orient_dense(assembled(bands, offsets)))
            flipped = orientation in ("transpose", "adjoint")
            for offset in range(-upper, lower + 1):
                offset = -offset if flipped else offset
                query = stx.diagonal(stx.inv(a), offset)
                plan = stx.plan(query, limits=LIMITS)
                assert "diagonal_inverse_banded_lu" in {rule.name for rule in plan.rules_used}
                answer = plan.results(query)
                assert answer.ok
                np.testing.assert_allclose(
                    answer.value,
                    np.diagonal(inverse, offset),
                    atol=1e-11 * np.abs(inverse).max(),
                    rtol=0,
                )


def test_a_diagonal_outside_the_band_is_not_selected():
    bands, offsets = random_bands(np.random.default_rng(2), 8, 1, 1)
    inner = stx.inv(stx.banded(bands, offsets))
    with pytest.raises(PlanningError, match="column_loops"):
        stx.plan(stx.diagonal(inner, 3), limits=LIMITS)
    plan = stx.plan(stx.diagonal(inner, 3), limits=stx.Limits(max_column_loops=1))
    assert "diagonal_inverse_banded_lu" not in {rule.name for rule in plan.rules_used}
    expected = np.diagonal(np.linalg.inv(assembled(bands, offsets)), 3)
    np.testing.assert_allclose(plan(stx.diagonal(inner, 3)), expected, rtol=1e-10)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_trace_sums_the_selected_diagonal(backend):
    bands, offsets = random_bands(np.random.default_rng(3), 40, 2, 1)
    with stx.use_backend(backend):
        query = stx.trace(stx.inv(stx.banded(on_backend(bands, backend), offsets)))
        plan = stx.plan(query)
        names = {rule.name for rule in plan.rules_used}
        assert {"trace_from_diagonal", "diagonal_inverse_banded_lu"} <= names
        expected = np.trace(np.linalg.inv(assembled(bands, offsets)))
        np.testing.assert_allclose(plan(query), expected, rtol=1e-9)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_single_precision(backend, dtype):
    rng = np.random.default_rng(4)
    bands, offsets = random_bands(rng, 12, 1, 2, dtype == np.complex64, dtype)
    with stx.use_backend(backend):
        a = stx.banded(on_backend(bands, backend), offsets)
        answer = stx.results(stx.diagonal(stx.inv(a)), limits=LIMITS)
        assert answer.ok and answer.value.dtype == dtype
        inverse = np.linalg.inv(assembled(bands, offsets).astype(np.complex128))
        error = np.abs(np.asarray(answer.value) - np.diagonal(inverse)).max()
        assert error <= 1e-4 * np.abs(inverse).max()


def test_a_zero_diagonal_needs_the_row_swaps():
    # Every leading pivot is zero, so elimination without swaps divides by zero.
    n = 10
    rng = np.random.default_rng(5)
    lower, upper = rng.normal(size=n - 1), rng.normal(size=n - 1)
    a, matrix = tridiagonal(lower, np.zeros(n), upper, "numpy")
    answer = stx.results(stx.diagonal(stx.inv(a), 1), limits=LIMITS)
    assert answer.ok
    np.testing.assert_allclose(answer.value, np.diagonal(np.linalg.inv(matrix), 1), rtol=1e-10)


def test_the_selected_inverse_shares_the_factor_of_a_solve():
    bands, offsets = random_bands(np.random.default_rng(6), 30, 1, 1)
    a = stx.banded(bands, offsets)
    b = np.ones(30)
    queries = stx.solve(a, b), stx.diagonal(stx.inv(a)), stx.logabsdet(a)
    plan = stx.plan(queries)
    assert sum(ins.op == "banded_lu" for ins in plan._program.body) == 1
    inverse = np.linalg.inv(assembled(bands, offsets))
    solved, values, _ = plan(queries)
    np.testing.assert_allclose(solved, inverse @ b, rtol=1e-9)
    np.testing.assert_allclose(values, np.diag(inverse), rtol=1e-9)


def singular(kind, n=12):
    ones = np.ones(n - 1)
    first = (np.arange(n - 1) == 0).astype(float)
    if kind == "zero matrix":
        return 0 * ones, np.zeros(n), 0 * ones
    if kind == "zero row":
        return 0 * ones, np.where(np.arange(n) == 4, 0.0, 2.0), 0 * ones
    if kind == "odd hopping":
        return ones[1:], np.zeros(n - 1), ones[1:]
    if kind == "dependent rows":
        return first, np.ones(n), first
    if kind == "nearly dependent rows":
        return first, np.ones(n) + 1e-15 * (np.arange(n) == 0), first
    if kind == "shift by an eigenvalue":
        return -ones, np.full(n, 2 * np.cos(2 * np.pi / (n + 1))), -ones
    if kind == "nan":
        return ones, np.where(np.arange(n) == 4, np.nan, 3.0), ones
    raise AssertionError(kind)


SINGULAR = (
    "zero matrix",
    "zero row",
    "odd hopping",
    "dependent rows",
    "nearly dependent rows",
    "shift by an eigenvalue",
    "nan",
)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("kind", SINGULAR)
def test_a_singular_band_is_unresolved(backend, kind):
    with stx.use_backend(backend):
        a, _ = tridiagonal(*singular(kind), backend)
        queries = stx.diagonal(stx.inv(a)), stx.trace(stx.inv(a))
        for limits in (LIMITS, stx.Limits()):
            for query in queries:
                answer = stx.results(query, limits=limits)
                assert int(answer.status) == stx.Status.UNRESOLVED
                assert np.isnan(np.asarray(answer.value)).all()


def alternating_chain(n=120):
    """Hoppings 1, 2, 1, 2, …, 1: the smallest singular value is near 2^(−n/2)."""
    hops = np.where(np.arange(n - 1) % 2 == 0, 1.0, 2.0)
    return hops, np.zeros(n), hops


def hidden_growth(n=120):
    """Pivots near one hide an inverse that grows geometrically away from the band."""
    return np.full(n - 1, 1e-3), np.ones(n), np.full(n - 1, 2.0)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize(
    "build, healthy_pivots", [(alternating_chain, False), (hidden_growth, True)]
)
def test_healthy_pivots_do_not_hide_an_ill_conditioned_band(backend, build, healthy_pivots):
    with stx.use_backend(backend):
        a, matrix = tridiagonal(*build(), backend)
        assert np.linalg.cond(matrix) > 1e15
        # When the determinant accepts the pivots, only the size of the inverse can refuse.
        assert bool(stx.results(stx.logabsdet(a)).ok) is healthy_pivots
        answer = stx.results(stx.diagonal(stx.inv(a)), limits=LIMITS)
        assert int(answer.status) == stx.Status.UNRESOLVED
        assert np.isnan(np.asarray(answer.value)).all()


def cancelling_probe(n=60, coupling=2.0, backend="numpy"):
    """The solve for cos(1 + 2.4 i) returns ones, whatever the size of the inverse.

    Row i of the matrix is tᵢ times (−1, coupling), so a back substitution multiplies an
    error by `coupling` at each step while the terms of this one right side cancel.
    """
    t = np.cos(1.0 + 2.4 * np.arange(n))
    diagonal = t * (1 - coupling)
    diagonal[0], diagonal[-1] = t[0] / (1 + coupling), t[-1]
    upper = coupling * t[:-1]
    upper[0] = coupling * diagonal[0]
    return tridiagonal(np.full(n - 1, 1e-25), diagonal, upper, backend)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("verify_residuals", [False, True])
def test_growth_cannot_hide_behind_a_cancelling_solve(backend, verify_residuals):
    with stx.use_backend(backend):
        a, matrix = cancelling_probe(backend=backend)
        assert np.abs(np.linalg.inv(matrix)).max() > 1e18
        for query in (stx.diagonal(stx.inv(a)), stx.trace(stx.inv(a))):
            answer = stx.results(query, verify_residuals=verify_residuals)
            assert int(answer.status) == stx.Status.UNRESOLVED
            assert np.isnan(np.asarray(answer.value)).all()
        # The same cancelling solve with a decaying inverse.
        a, matrix = cancelling_probe(coupling=0.25, backend=backend)
        answer = stx.results(stx.diagonal(stx.inv(a)), verify_residuals=verify_residuals)
        assert answer.ok
        np.testing.assert_allclose(answer.value, np.diag(np.linalg.inv(matrix)), rtol=1e-12)


@pytest.mark.parametrize("verify_residuals", [False, True])
@pytest.mark.parametrize("read", ["diagonal", "trace"])
def test_growth_fails_every_derivative(read, verify_residuals):
    options = {"errors": "nan", "limits": LIMITS, "verify_residuals": verify_residuals}

    def loss(bands):
        query = getattr(stx, read)(stx.inv(stx.banded(bands, (-1, 0, 1))))
        return jnp.sum(stx.compute(query, **options) ** 2)

    def derivatives(bands):
        direction = jax.tree.map(jnp.ones_like, bands)
        return (
            jax.grad(loss)(bands),
            jax.jvp(loss, (bands,), (direction,))[1],
            jax.jvp(jax.grad(loss), (bands,), (direction,))[1],
        )

    with stx.use_backend("jax"):
        for coupling, accepted in ((2.0, False), (0.25, True)):
            _, matrix = cancelling_probe(coupling=coupling)
            bands = [jnp.asarray(np.diagonal(matrix, i)) for i in (-1, 0, 1)]
            for run in (derivatives, jax.jit(derivatives)):
                for leaf in jax.tree.leaves(run(bands)):
                    assert (jnp.isfinite(leaf) if accepted else jnp.isnan(leaf)).all()


def nilpotent_chain(coupling, blocks=64):
    """Unit blocks whose couplings cancel exactly, so every diagonal entry of A⁻¹ is one.

    The rows that meet in u Z are long and opposite. A bound that adds their rounding
    errors as independent squares feeds them back into itself at every block.
    """
    unit, link = np.array([[1.0, 0.0], [1.0, 1.0]]), np.array([[coupling] * 2, [0.0, 0.0]])
    return np.kron(np.eye(blocks), unit) + np.kron(np.eye(blocks, k=1), link)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("verify_residuals", [False, True])
@pytest.mark.parametrize("dtype, coupling", [(np.float32, 12), (np.float32, 60), (np.float64, 1e5)])
def test_rounding_slack_does_not_compound(backend, verify_residuals, dtype, coupling):
    matrix, offsets = nilpotent_chain(coupling), (-1, 0, 1, 2, 3)
    bands = [np.diagonal(matrix, i).astype(dtype) for i in offsets]
    with stx.use_backend(backend):
        inverse = stx.inv(stx.banded(on_backend(bands, backend), offsets))
        options = {"limits": LIMITS, "verify_residuals": verify_residuals}
        answer = stx.results(stx.diagonal(inverse), **options)
        assert answer.ok and answer.value.dtype == dtype
        np.testing.assert_array_equal(answer.value, np.ones(128))
        answer = stx.results(stx.trace(inverse), **options)
        assert answer.ok and answer.value == 128


@pytest.mark.parametrize("dtype, couplings", [(np.float32, (1, 12, 1e3)), (np.float64, (12, 1e6))])
def test_the_size_of_a_cancelling_chain_is_exact(dtype, couplings):
    for coupling in couplings:
        matrix = nilpotent_chain(coupling)
        bands = [np.diagonal(matrix, i).astype(dtype) for i in range(-1, 4)]
        size = factor_bound(stx.banded(bands, range(-1, 4)), 1, 3)
        np.testing.assert_allclose(size, np.linalg.norm(np.linalg.inv(matrix)), rtol=1e-3)


@pytest.mark.parametrize("complex_values", [False, True])
@pytest.mark.parametrize("lower, upper", [(0, 2), (1, 1), (2, 2), (1, 3), (3, 1), (4, 4)])
def test_the_size_of_the_inverse_is_bounded_above_and_not_overestimated(
    lower, upper, complex_values
):
    rng = np.random.default_rng(13)
    for n in (1, 3, 12, 60):
        low, up = min(lower, n - 1), min(upper, n - 1)
        bands, offsets = random_bands(rng, n, low, up, complex_values)
        matrix = assembled(bands, offsets)
        # An eigenvalue shift covers condition numbers up to about 1e10.
        root = min(np.linalg.eigvals(matrix), key=lambda z: abs(z.imag))
        root = root if complex_values else root.real
        for gap in (1.0, 1e-4, 1e-8):
            shifted = [b - (root + gap) if i == 0 else b for b, i in zip(bands, offsets)]
            matrix = assembled(shifted, offsets)
            size = np.linalg.norm(np.linalg.inv(matrix))
            if n > 1 and np.linalg.cond(matrix) > 1e12:
                continue
            bound = factor_bound(stx.banded(shifted, offsets), low, up)
            assert (1 - 1e-3) * size <= bound <= (1 + 1e-3) * size


def factor_bound(a, lower, upper):
    """Evaluate the bound of the guard on the pivoted factors of a band."""
    factors, pivots = structured.banded_lu(_pack(a, lower, upper), lower=lower, upper=upper)
    factored = BandedLU(factors, pivots, lower, upper)
    scale = np.abs(factors[: lower + upper + 1]).max()
    return inverse_norm(factored, scale) / scale


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_healthy_pentadiagonal_bands_of_any_length_are_accepted(backend):
    # The comparison matrix of U has an inverse near 1e42 here, and the band has none.
    bands, offsets = random_bands(np.random.default_rng(14), 400, 2, 2)
    matrix = assembled(bands, offsets)
    assert np.linalg.cond(matrix) < 1e6
    with stx.use_backend(backend):
        a = stx.banded(on_backend(bands, backend), offsets)
        answer = stx.results(stx.diagonal(stx.inv(a)), limits=LIMITS)
        assert answer.ok
        np.testing.assert_allclose(answer.value, np.diag(np.linalg.inv(matrix)), rtol=1e-8)


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_a_common_scale_does_not_change_the_guard(scale):
    bands, offsets = random_bands(np.random.default_rng(7), 40, 1, 1)
    reference = np.diag(np.linalg.inv(assembled(bands, offsets)))
    answer = stx.results(stx.diagonal(stx.inv(stx.banded([scale * b for b in bands], offsets))))
    assert answer.ok
    np.testing.assert_allclose(np.asarray(answer.value) * scale, reference, rtol=1e-9)


def test_a_failed_member_of_a_batch_stays_alone():
    def inverse_diagonal(diagonal):
        ones = jnp.ones(diagonal.shape[0] - 1)
        a = stx.banded((ones, diagonal, ones), (-1, 0, 1))
        return stx.compute(stx.diagonal(stx.inv(a)), errors="nan", limits=LIMITS)

    with stx.use_backend("jax"):
        diagonals = jnp.stack((jnp.full(7, 3.0), jnp.zeros(7), jnp.full(7, -4.0)))
        values = jax.jit(jax.vmap(inverse_diagonal))(diagonals)
        assert np.isnan(values[1]).all()
        for i in (0, 2):
            matrix = np.diag(diagonals[i]) + np.eye(7, k=1) + np.eye(7, k=-1)
            np.testing.assert_allclose(values[i], np.diag(np.linalg.inv(matrix)), rtol=1e-12)


def scaled_coupling(scale, dtype, read, verify_residuals, squared):
    """sᵢ ↦ Re Σ wᵢ (B⁻¹)ᵢᵢ for B = s [1, c; x, 1], with x = s t or x = t, and its derivatives.

    The inverse has 1/(s (1 − c x)) twice on its diagonal. Its variation on the band of B is
    of order c/s², and the factor c must not take an intermediate product below the range.
    """
    real = np.finfo(dtype).dtype
    s = jnp.asarray(scale, dtype=real)
    phase = 0.96 + 0.28j if np.issubdtype(dtype, np.complexfloating) else 1
    c = 0.008 * phase
    limits = stx.Limits(max_dense_entries=0, max_column_loops=0)

    def loss(t):
        x = s * t if squared else t
        lower = (s * x)[None].astype(dtype)
        bands = [lower, s * jnp.ones(2, dtype), s * jnp.asarray([c], dtype)]
        inner = stx.inv(stx.banded(bands, (-1, 0, 1)))
        query = stx.trace(inner) if read == "trace" else stx.diagonal(inner)
        answer = stx.compute(query, limits=limits, verify_residuals=verify_residuals)
        return answer.real if read == "trace" else jnp.sum(answer * jnp.asarray([1, 2])).real

    weight = 2 if read == "trace" else 3
    first = weight * np.real(c) * (1 if squared else 1 / scale)
    second = 2 * weight * np.real(c * c) * (scale if squared else 1 / scale)
    return loss, jnp.asarray(0, dtype=real), first, second


SCALES = [
    *((scale, dtype) for dtype in (np.float32, np.complex64) for scale in (1e-18, 1e17, 1e18)),
    *(
        (scale, dtype)
        for dtype in (np.float64, np.complex128)
        for scale in (1e-153, 1e-150, 1e150, 9e151, 8e152)
    ),
]


@pytest.mark.parametrize("verify_residuals, compiled", [(False, False), (True, True)])
@pytest.mark.parametrize("read", ["trace", "diagonal"])
@pytest.mark.parametrize("squared", [True, False])
@pytest.mark.parametrize("scale, dtype", SCALES)
def test_reverse_derivatives_keep_the_scale_of_the_band(
    scale, dtype, squared, read, verify_residuals, compiled
):
    loss, at, first, second = scaled_coupling(scale, dtype, read, verify_residuals, squared)
    one = jnp.ones_like(at)
    wrap = jax.jit if compiled else lambda f: f
    tolerance = 100 * np.finfo(dtype).eps
    gradient, tangent = wrap(jax.grad(loss))(at), wrap(lambda t: jax.jvp(loss, (t,), (one,))[1])(at)
    np.testing.assert_allclose(tangent, first, rtol=tolerance)
    np.testing.assert_allclose(gradient, first, rtol=tolerance)
    hvp = wrap(lambda t: jax.jvp(jax.grad(loss), (t,), (one,))[1])(at)
    if not squared and abs(second) / scale < np.finfo(dtype).tiny:
        # The cotangent of the band itself, of order c²/s², is below the normal range here.
        assert scale in (1e18, 8e152) and hvp == 0
    else:
        np.testing.assert_allclose(hvp, second, rtol=tolerance)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("read", ["trace", "diagonal"])
@pytest.mark.parametrize("dtype, s, b", [(np.float32, 1e-18, 128), (np.float64, 1e-153, 64)])
def test_a_large_entry_of_a_direction_does_not_hide_a_small_one(dtype, s, b, read, compiled):
    """A(t) = [s + t s², t b; 0, s] has the inverse diagonal [1/(s + t s²), 1/s]."""
    s, b, zero = (jnp.asarray(x, dtype=dtype) for x in (s, b, 0))

    def value(t):
        bands = [jnp.zeros(1, dtype), jnp.stack([s + t * (s * s), s]), (t * b)[None]]
        inner = stx.inv(stx.banded(bands, (-1, 0, 1)))
        query = stx.trace(inner) if read == "trace" else stx.diagonal(inner)
        return stx.compute(query, limits=LIMITS)

    def both(t):
        _, tangent = jax.jvp(value, (t,), (jnp.ones_like(t),))
        return tangent, jax.grad(lambda t: jnp.sum(value(t)))(t)

    tangent, gradient = (jax.jit(both) if compiled else both)(zero)
    tolerance = 100 * np.finfo(dtype).eps
    np.testing.assert_allclose(tangent, -1 if read == "trace" else [-1, 0], rtol=tolerance)
    np.testing.assert_allclose(gradient, -1, rtol=tolerance)


@pytest.mark.parametrize("compiled", [False, True])
def test_a_large_cotangent_does_not_hide_a_small_one(compiled):
    s = jnp.float32(2.0**-60)
    weights = jnp.stack([jnp.float32(64), s * s])

    def pullback(d):
        none = jnp.zeros(1, d.dtype)

        def value(d):
            inner = stx.inv(stx.banded([none, d, none], (-1, 0, 1)))
            return stx.compute(stx.diagonal(inner), limits=LIMITS)

        return jax.vjp(value, d)[1](weights)[0]

    actual = (jax.jit(pullback) if compiled else pullback)(s * jnp.ones(2, jnp.float32))
    np.testing.assert_array_equal(actual, [-(2.0**126), -1])


@pytest.mark.parametrize("verify_residuals, compiled", [(False, True), (True, False)])
@pytest.mark.parametrize("read", ["trace", "diagonal"])
@pytest.mark.parametrize("b", [0.499, 0.5, 1.0])
@pytest.mark.parametrize("dtype, s", [(np.float32, 1e-18), (np.float64, 1e-153)])
def test_a_direction_of_order_one_leaves_room_for_a_weak_coupling(
    dtype, s, b, read, verify_residuals, compiled
):
    """B(t) = s [1, c + t b/s; t s, 1] has 1/(s (1 − t (c s + t b))) twice on its inverse diagonal.

    The first derivative is c, from a product c s² that is below the range on its own.
    """
    c = 1e-4
    s, b, zero = (jnp.asarray(x, dtype=dtype) for x in (s, b, 0))

    def value(t):
        bands = [(t * (s * s))[None], s * jnp.ones(2, dtype), (c * s + t * b)[None]]
        inner = stx.inv(stx.banded(bands, (-1, 0, 1)))
        query = stx.trace(inner) if read == "trace" else stx.diagonal(inner)
        return stx.compute(query, limits=LIMITS, verify_residuals=verify_residuals)

    def derivatives(t):
        tangent = jax.jvp(value, (t,), (jnp.ones_like(t),))[1]
        return tangent, jax.grad(lambda t: jnp.sum(value(t)))(t)

    tangent, gradient = (jax.jit(derivatives) if compiled else derivatives)(zero)
    tolerance = 100 * np.finfo(dtype).eps
    np.testing.assert_allclose(tangent, 2 * c if read == "trace" else [c, c], rtol=tolerance)
    np.testing.assert_allclose(gradient, 2 * c, rtol=tolerance)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("read", ["trace", "diagonal"])
def test_a_hessian_product_leaves_room_for_a_weak_coupling(read, compiled):
    """The trace 2/(s − c x) + 1/y has second derivatives 4c²/s³ and 2/s³ at x = 0, y = s."""
    c, s, small = 1e-4, 1e-10, 1e-35

    def loss(x, y):
        bands = [
            jnp.stack([x, 0 * x]),
            jnp.stack([jnp.full_like(y, s), jnp.full_like(y, s), y]),
            jnp.asarray([c * s, 0], x.dtype),
        ]
        inner = stx.inv(stx.banded(bands, (-1, 0, 1)))
        query = stx.trace(inner) if read == "trace" else stx.diagonal(inner)
        return jnp.sum(stx.compute(query, limits=LIMITS))

    def product(point, direction):
        return jax.jvp(jax.grad(loss, argnums=(0, 1)), point, direction)[1]

    point, direction = (tuple(map(jnp.float32, pair)) for pair in ((0, s), (small, 0.5)))
    actual = (jax.jit(product) if compiled else product)(point, direction)
    np.testing.assert_allclose(actual[0], 4 * c * c * small / s**3, rtol=1e-5)
    np.testing.assert_allclose(actual[1], 1 / s**3, rtol=1e-5)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("seed", [0.25, 0.5, 1.0])
def test_the_cotangent_of_another_block_leaves_room_for_a_weak_coupling(seed, compiled):
    c, s = 1e-4, jnp.float32(1e-18)
    weights = jnp.stack([s * s, s * s, jnp.float32(seed)])

    def pullback(lower):
        def value(lower):
            bands = [lower, s * jnp.ones(3, lower.dtype), s * jnp.asarray([c, 0], lower.dtype)]
            inner = stx.inv(stx.banded(bands, (-1, 0, 1)))
            return stx.compute(stx.diagonal(inner), limits=LIMITS)

        return jax.vjp(value, lower)[1](weights)[0]

    actual = (jax.jit(pullback) if compiled else pullback)(jnp.zeros(2, jnp.float32))
    np.testing.assert_allclose(actual, [2 * c, 0], rtol=1e-5)


def weak_coupling(dtype, s, c, b, read, verify_residuals=True):
    """t ↦ the inverse diagonal of [s, c s + t b; t s², s], with first derivative c twice."""
    s, b = jnp.asarray(s, dtype), jnp.asarray(b, dtype)

    def value(t):
        bands = [(t * (s * s))[None], s * jnp.ones(2, dtype), (c * s + t * b)[None]]
        inner = stx.inv(stx.banded(bands, (-1, 0, 1)))
        query = stx.trace(inner) if read == "trace" else stx.diagonal(inner)
        return stx.compute(query, limits=LIMITS, verify_residuals=verify_residuals)

    return value


def isolated_cotangent(dtype, s, c, seed, verify_residuals=True):
    """The weights of [s, c s; ·, s] ⊕ s on its lower band, for the cotangent (s², s², seed)."""
    s = jnp.asarray(s, dtype)
    weights = jnp.stack([s * s, s * s, jnp.asarray(seed, dtype)])

    def pullback(lower):
        def value(lower):
            bands = [lower, s * jnp.ones(3, dtype), s * jnp.asarray([c, 0], dtype)]
            inner = stx.inv(stx.banded(bands, (-1, 0, 1)))
            return stx.compute(
                stx.diagonal(inner), limits=LIMITS, verify_residuals=verify_residuals
            )

        return jax.vjp(value, lower)[1](weights)[0]

    return pullback, jnp.zeros(2, dtype)


MIXED_SIZES = [
    (np.float32, -60, -65, 7),
    (np.float32, -60, -65, 6),
    (np.float32, -60, -18, 56),
    (np.float32, -60, -18, 100),
    (np.float64, -508, -18, 504),
    (np.complex64, -60, -65, 7),
    (np.complex128, -508, -18, 504),
]


@pytest.mark.parametrize("verify_residuals, compiled", [(False, True), (True, False)])
@pytest.mark.parametrize("dtype, s, c, b", MIXED_SIZES)
def test_unrelated_sizes_in_one_direction_are_exact(dtype, s, c, b, verify_residuals, compiled):
    s, c, b = 2.0**s, 2.0**c, 2.0**b
    if np.issubdtype(dtype, np.complexfloating):
        # The small part of the entry s² + i b lies under its large part.
        c = c * 1j
    wrap = jax.jit if compiled else lambda f: f
    zero, one = jnp.zeros((), dtype), jnp.ones((), dtype)
    for read, expected in (("trace", 2 * c), ("diagonal", [c, c])):
        value = weak_coupling(dtype, s, c, b, read, verify_residuals)
        tangent = wrap(lambda t, value=value: jax.jvp(value, (t,), (one,))[1])(zero)
        np.testing.assert_array_equal(tangent, expected)
    pullback, at = isolated_cotangent(dtype, s, c, b, verify_residuals)
    np.testing.assert_array_equal(wrap(pullback)(at), [2 * c, 0])


@pytest.mark.parametrize("compiled", [False, True])
def test_the_parts_of_a_complex_entry_may_differ_in_size(compiled):
    """The diagonal band s + i 0 moves along s² + i b, where b is far larger than s²."""
    s, b = jnp.float32(2.0**-60), jnp.float32(2.0**7)

    def value(t):
        band = jax.lax.complex(s + t * (s * s), t * b)[None]
        none = jnp.zeros(1, band.dtype)
        bands = [none, jnp.concatenate([band, jnp.ones(1) * s + 0j]).astype(band.dtype), none]
        return stx.compute(stx.trace(stx.inv(stx.banded(bands, (-1, 0, 1)))), limits=LIMITS).real

    def both(t):
        return jax.jvp(value, (t,), (jnp.ones_like(t),))[1], jax.grad(value)(t)

    actual = (jax.jit(both) if compiled else both)(jnp.float32(0))
    np.testing.assert_array_equal(actual, [-1, -1])


@pytest.mark.parametrize("compiled", [False, True])
def test_three_sizes_in_one_direction_and_one_cotangent(compiled):
    """diag(d) moves along v and takes weights w, with entries near 2⁻¹²⁰, 1 and 2¹²⁰."""
    with jax.enable_x64(False):
        sizes = jnp.asarray([2.0**-120, 1.0, 2.0**120, 2.0**-60, 2.0**60], jnp.float32)
        none = jnp.zeros(4, jnp.float32)

        def value(d):
            inner = stx.inv(stx.banded([none, d, none], (-1, 0, 1)))
            return stx.compute(stx.diagonal(inner), limits=LIMITS)

        def both(d):
            tangent = jax.jvp(value, (d,), (sizes,))[1]
            second = jax.jvp(lambda d: jax.vjp(value, d)[1](1 / sizes)[0], (d,), (sizes,))[1]
            return tangent, jax.vjp(value, d)[1](sizes)[0], second

        tangent, weights, second = (jax.jit(both) if compiled else both)(jnp.ones_like(sizes))
    np.testing.assert_array_equal(tangent, -sizes)
    np.testing.assert_array_equal(weights, -sizes)
    np.testing.assert_array_equal(second, 2 * np.ones(5))


@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("position", [0, 2])
def test_a_direction_that_is_not_finite_is_reported(bad, position):
    ones, none = jnp.ones(3, jnp.float32), jnp.zeros(2, jnp.float32)
    moving = ones.at[position].set(bad)

    def value(d):
        return stx.compute(stx.diagonal(stx.inv(stx.banded([none, d, none], (-1, 0, 1)))))

    for change in (jax.jvp(value, (ones,), (moving,))[1], jax.vjp(value, ones)[1](moving)[0]):
        assert not np.isfinite(change[position])
    steady = jax.jvp(value, (ones,), (jnp.zeros_like(ones),))[1]
    np.testing.assert_array_equal(steady, np.zeros(3))


def weak_superdiagonal(n, dtype):
    """The bands −2 … 2 of 2⁻³⁹ (I + 2⁻⁶¹ N), where N is the unit first superdiagonal."""
    bands = [jnp.zeros(n - abs(i), dtype) for i in range(-2, 3)]
    bands[2], bands[3] = bands[2] + 2.0**-39, bands[3] + 2.0**-100
    return bands


def inverse_diagonal(bands, verify_residuals=True):
    inner = stx.inv(stx.banded(bands, range(-2, 3)))
    return stx.compute(stx.diagonal(inner), limits=LIMITS, verify_residuals=verify_residuals)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("verify_residuals", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_a_large_entry_of_one_part_keeps_a_smaller_one_in_range(dtype, verify_residuals, compiled):
    """(A⁻¹)₀₂ = 2⁻⁸³ joins 2⁴³ and 2¹²⁶, which are close enough to share a scale."""

    def tangent(bands):
        change = [jnp.zeros_like(band) for band in bands]
        change[0], change[4] = change[0] + 2.0**43, change[4] + 2.0**126
        return jax.jvp(lambda b: inverse_diagonal(b, verify_residuals), (bands,), (change,))[1]

    def weights(bands):
        seed = jnp.asarray([2.0**43] * 3 + [2.0**126], dtype)
        return jax.vjp(lambda b: inverse_diagonal(b, verify_residuals), bands)[1](seed)[0][0]

    wrap = jax.jit if compiled else lambda f: f
    np.testing.assert_array_equal(wrap(tangent)(weak_superdiagonal(3, dtype)), [-0.5] * 3)
    actual = wrap(weights)(weak_superdiagonal(4, dtype))
    np.testing.assert_array_equal(actual[0], -1.5)


def weak_chain_product(last, compiled, coupling=2.0**-74):
    """The Hessian of tr B⁻¹ in the lower band of B = 2⁻²⁷ [1, c; 0, 1] ⊕ I, at zero."""
    s = jnp.float32(2.0**-27)

    def loss(lower):
        bands = [lower, s * jnp.ones(4, jnp.float32), s * jnp.asarray([coupling, 0, 0], s.dtype)]
        return stx.compute(stx.trace(stx.inv(stx.banded(bands, (-1, 0, 1)))), limits=LIMITS)

    def product(lower, direction):
        return jax.jvp(jax.grad(loss), (lower,), (direction,))[1]

    direction = jnp.asarray([2.0**65, 0, last], jnp.float32)
    return (jax.jit(product) if compiled else product)(jnp.zeros(3, jnp.float32), direction)


@pytest.mark.parametrize("compiled", [False, True])
def test_a_second_derivative_that_may_have_left_the_range_is_not_zero(compiled):
    # The first entry is 4 c² 2⁶⁵/s³ = 1, although c² 2⁶⁵ and 2¹²⁴ have no common scale.
    np.testing.assert_array_equal(weak_chain_product(2.0**124, compiled), [1, 0, 0])
    np.testing.assert_array_equal(weak_chain_product(0, compiled), [1, 0, 0])


@pytest.mark.parametrize("last", [0, 1, 2.0**66, 2.0**100])
def test_a_healthy_second_derivative_is_not_refused(last):
    exact = 4 * 2.0**-24 * 2.0**65 * 2.0**81
    np.testing.assert_array_equal(weak_chain_product(last, True, 2.0**-12)[0], exact)


def chain_and_point(length, s, c, dtype):
    """The diagonals −1, 0, 1 of s [(I + c (N + Nᵀ)) ⊕ 1] with a chain of `length` entries."""
    coupling = jnp.asarray([s * c] * (length - 1) + [0], dtype)
    return coupling, jnp.full(length + 1, s, dtype), coupling


def ends(length, last, dtype, at):
    """2 at one entry of the chain and `last` at the separate point."""
    return jnp.zeros(length + 1, dtype).at[at].set(2).at[length].set(last)


def moved_diagonal(bands, verify_residuals=True):
    lower, _, upper = bands

    def value(d):
        inner = stx.inv(stx.banded([lower, d, upper], (-1, 0, 1)))
        return stx.compute(stx.diagonal(inner), limits=LIMITS, verify_residuals=verify_residuals)

    return value, bands[1]


def curvature(bands, weights, change):
    value, d = moved_diagonal(bands)
    return jax.jvp(lambda d: jax.vjp(value, d)[1](weights)[0], (d,), (change,))[1]


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize(
    "dtype, s, c, last",
    [
        (np.float32, -3, -16, 55),
        (np.complex64, -3, -16, 55),
        (np.float64, -20, -160, 470),
    ],
)
def test_a_second_derivative_lost_along_a_chain_is_not_zero(dtype, s, c, last, compiled):
    """Entries 0 … 3 are 8 c⁶/s³, the product of six couplings."""
    bands = chain_and_point(4, 2.0**s, 2.0**c, dtype)
    product = jax.jit(curvature) if compiled else curvature

    exact, separate = 2.0 ** (3 + 6 * c - 3 * s), 2.0 ** (1 + 2 * last - 3 * s)
    for x, point in ((0, 0), (2.0**last, separate)):
        actual = product(bands, ends(4, x, dtype, 0), ends(4, x, dtype, 3))
        np.testing.assert_allclose(actual, [exact] * 4 + [point], rtol=1e-6, atol=0)


@pytest.mark.parametrize("verify_residuals, compiled", [(False, True), (True, False)])
@pytest.mark.parametrize(
    "dtype, s, c, last",
    [
        (np.float32, -30, -22, 62),
        (np.complex64, -30, -22, 62),
        (np.float64, -240, -185, 505),
    ],
)
def test_a_derivative_lost_along_a_chain_is_not_zero(dtype, s, c, last, verify_residuals, compiled):
    """Entry k is −2 c²ᵏ/s² for k couplings, next to one entry of size `last`/s²."""
    bands = chain_and_point(5, 2.0**s, 2.0**c, dtype)

    def both(tangent, weights):
        value, d = moved_diagonal(bands, verify_residuals)
        return jax.jvp(value, (d,), (tangent,))[1][::-1], jax.vjp(value, d)[1](weights)[0]

    run = jax.jit(both) if compiled else both
    exact = [-(2.0 ** (1 + 2 * k * c - 2 * s)) for k in range(5)]
    for x, point in ((0, 0), (2.0**last, -(2.0 ** (last - 2 * s)))):
        tangent, weights = run(ends(5, x, dtype, 4), ends(5, x, dtype, 0))
        np.testing.assert_allclose(tangent, [point, *exact], rtol=1e-6, atol=0)
        np.testing.assert_allclose(weights, [*exact, point], rtol=1e-6, atol=0)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("coupling", [-63, -64, -66])
def test_a_product_of_couplings_inside_the_inverse_stays_in_range(coupling, compiled):
    """c² is below the range for A = s (I + c N), but the derivative −c²/s² is not."""

    def tangent(bands):
        change = [jnp.zeros_like(band) for band in bands]
        change[0] = change[0] + 1
        return jax.jvp(inverse_diagonal, (bands,), (change,))[1]

    bands = [jnp.zeros(3 - abs(i), jnp.float32) for i in range(-2, 3)]
    bands[2], bands[3] = bands[2] + 2.0**-60, bands[3] + 2.0 ** (coupling - 60)
    actual = (jax.jit(tangent) if compiled else tangent)(bands)
    np.testing.assert_array_equal(actual, [-(2.0 ** (2 * coupling + 120))] * 3)


@pytest.mark.parametrize("scale", [2.0**-30, 1.0, 2.0**20])
@pytest.mark.parametrize("coupling", [0.5, 0.25, 2.0**-10])
def test_decay_along_a_long_band_ends_in_zeros(coupling, scale):
    """Far from a local direction the exact derivative is below the range, which is zero."""
    n = 100
    rng = np.random.default_rng(3)
    off = np.full(n - 1, scale * coupling)
    dense = np.diag(np.full(n, scale)) + np.diag(off, 1) + np.diag(off, -1)
    inverse = np.linalg.inv(dense)
    bands = [jnp.asarray(x, jnp.float32) for x in (off, np.full(n, scale), off)]
    value, d = moved_diagonal(bands)
    tangent = jax.jit(lambda v: jax.jvp(value, (d,), (v,))[1])
    weights = jax.jit(lambda w: jax.vjp(value, d)[1](w)[0])
    product = jax.jit(curvature)
    first, last = np.eye(n)[0], np.eye(n)[-1]
    for v, w in ((last, first), (first, first), (rng.normal(size=n), rng.normal(size=n))):
        changes = -(inverse**2) @ v, -(inverse**2) @ w
        second = 2 * np.diag(inverse @ np.diag(w) @ inverse @ np.diag(v) @ inverse)
        v, w = (jnp.asarray(scale * x, jnp.float32) for x in (v, w))
        actual = tangent(v), weights(w), product(bands, w, v)
        exact = scale * changes[0], scale * changes[1], scale**2 * second
        for x, y in zip(actual, exact, strict=True):
            np.testing.assert_allclose(x, y, rtol=0, atol=1e-2 * np.abs(y).max() + 1e-37)


def test_small_terms_that_almost_cancel_keep_their_difference():
    """Entry 0 is −(c⁶ d₃ + c⁴ d₂)/s², whose terms agree to six digits."""
    s, c, d = 2.0**-50, 2.0**-30, 2.0**60
    bands = chain_and_point(4, s, c, np.float32)
    move = jnp.asarray([0, 0, -(1 + 2.0**-20), d, 0], np.float32)
    value, at = moved_diagonal(bands)
    tangent = jax.jit(lambda v: jax.jvp(value, (at,), (v,))[1])(move)
    weights = jax.jit(lambda w: jax.vjp(value, at)[1](w)[0])(move)
    for actual in (tangent, weights):
        np.testing.assert_allclose(actual[0], 2.0**-40, rtol=1e-6)


SMALL = [(np.float32, -60), (np.complex64, -60), (np.float64, -500), (np.complex128, -500)]
BELOW = [(np.float32, -60), (np.complex64, -60), (np.float64, -510), (np.complex128, -510)]
LOWEST = [(np.float32, -63), (np.complex64, -63), (np.float64, -511), (np.complex128, -511)]


def small_cycle(s, dtype, xp=jnp):
    """The diagonals −1 … 2 of s (I + s E₁₀ + s E₀₂), where U₁₂ = −s³ is below the range."""
    entries = [s * s, 0], [s] * 3, [0] * 2, [s * s]
    return [xp.asarray(x, dtype=dtype) for x in entries]


@pytest.mark.parametrize("verify_residuals, compiled", [(False, True), (True, True), (True, False)])
@pytest.mark.parametrize("dtype, power", SMALL)
def test_a_product_inside_the_factors_of_a_small_band_is_kept(
    dtype, power, verify_residuals, compiled
):
    """(A⁻¹)₁₂ = s is the product of two entries of A over three pivots."""
    s = 2.0**power
    lower, *fixed = small_cycle(s, dtype)

    def value(lower, diagonal):
        inner = stx.inv(stx.banded([lower, diagonal, *fixed[1:]], range(-1, 3)))
        return stx.compute(stx.diagonal(inner), limits=LIMITS, verify_residuals=verify_residuals)

    def weights(diagonal):
        seed = jnp.asarray([0, 1, 0], dtype)
        return jax.vjp(lambda x: value(x, diagonal), lower)[1](seed)[0]

    def derivatives(d):
        change, moved = jnp.asarray([0, 1], dtype), jnp.asarray([0, s, s], dtype)
        tangent = jax.jvp(lambda x: value(x, d), (lower,), (change,))[1]
        return tangent, *jax.jvp(weights, (d,), (moved,))

    actual = (jax.jit(derivatives) if compiled else derivatives)(fixed[0])
    for x, exact in zip(actual, ([-1, -1, -1], [0, -1], [0, 3]), strict=True):
        np.testing.assert_array_equal(x, exact)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("dtype, power", SMALL)
def test_values_of_a_small_band_keep_a_product_inside_the_factors(backend, dtype, power):
    s = 2.0**power
    with stx.use_backend(backend):
        xp = jnp if backend == "jax" else np
        a = stx.banded(small_cycle(s, dtype, xp), range(-1, 3))
        for orientation, column in (("plain", [-1, s, 1 / s]), ("transpose", [0, 0, 1 / s])):
            oriented = ORIENTATIONS[orientation][0](a)
            last = xp.asarray([0, 0, 1], dtype=dtype)
            solve = stx.inv(oriented) @ last
            assert "solve_banded_lu" in {rule.name for rule in stx.plan(solve).rules_used}
            actual = stx.compute(solve)
            np.testing.assert_array_equal(actual, column)
            assert actual.dtype == dtype
        above = stx.compute(stx.diagonal(stx.inv(a), 1), limits=LIMITS)
        np.testing.assert_array_equal(above, [0, s])
        phase, magnitude = stx.compute(stx.slogdet(a))
        assert phase == 1
        np.testing.assert_allclose(magnitude, 3 * power * np.log(2), rtol=1e-6)
        np.testing.assert_allclose(stx.compute(stx.logabsdet(a)), magnitude, rtol=1e-6)


NEAR_THE_TOP = [(np.float32, 126), (np.complex64, 126), (np.float64, 1022), (np.complex128, 1022)]


def reflection(dtype, power, xp):
    """A = 2^power · 3/8 [1, 1; 1, −1] with a right-hand side and a solution of size 2^top."""
    s = 0.375 * 2.0**power
    bands = [xp.asarray(x, dtype=dtype) for x in ([s], [s, -s], [s])]
    return stx.banded(bands, (-1, 0, 1))


TOP_SIDES = [([2.25, 0], [3, 3]), ([1.125, -1.125], [0, 3])]


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("verify_residuals", [False, True])
@pytest.mark.parametrize("power", [0, -12])
@pytest.mark.parametrize("rhs, exact", TOP_SIDES)
@pytest.mark.parametrize("dtype, top", NEAR_THE_TOP)
def test_a_solution_near_the_top_of_the_range_is_finite(
    dtype, top, rhs, exact, power, verify_residuals, backend
):
    """Neither the right-hand side nor its forward substitution leaves the range first."""

    def solved(b):
        a = reflection(dtype, power, jnp if backend == "jax" else np)
        answer = stx.results(stx.inv(a) @ b, limits=LIMITS, verify_residuals=verify_residuals)
        return answer.value, answer.status

    with stx.use_backend(backend):
        b = np.asarray(rhs, dtype) * np.asarray(2.0 ** (top + power), dtype)
        runs = [solved] if backend == "numpy" else [solved, jax.jit(solved)]
        for run in runs:
            value, status = run(jnp.asarray(b) if backend == "jax" else b)
            assert np.all(np.asarray(status) == 0)
            np.testing.assert_array_equal(value, np.asarray(exact) * 2.0**top)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("dtype, top", NEAR_THE_TOP)
def test_a_forward_substitution_past_the_top_of_the_range_is_lowered(dtype, top, backend):
    """A = 3/2 [1, 1; 1, −1] is not scaled, and its second step doubles the largest entry."""
    xp = np if backend == "numpy" else jnp
    with stx.use_backend(backend):
        b = xp.asarray(np.asarray([1.5, -1.5], dtype) * np.asarray(2.0 ** (top + 1), dtype))
        answer = stx.results(stx.inv(reflection(dtype, 2, xp)) @ b, limits=LIMITS)
    assert answer.ok
    np.testing.assert_array_equal(answer.value, [0, 2.0 ** (top + 1)])


@pytest.mark.parametrize("verify_residuals, compiled", [(False, True), (True, True), (True, False)])
@pytest.mark.parametrize("dtype, power", SMALL)
def test_a_solve_with_a_small_band_keeps_its_variation(dtype, power, verify_residuals, compiled):
    """x₁ = s⁵/(d₀ d₁ d₂) = s², while the entry of dA x behind its variation is s³."""
    s = 2.0**power
    lower, d, *upper = small_cycle(s, dtype)
    b, move, seed = (jnp.asarray(x, dtype) for x in ([0, 0, s], [0, s, 0], [0, 1, 0]))

    def solution(d):
        a = stx.banded([lower, d, *upper], range(-1, 3))
        return stx.compute(stx.inv(a) @ b, limits=LIMITS, verify_residuals=verify_residuals)

    def weights(d):
        return jax.vjp(solution, d)[1](seed)[0]

    def derivatives(d):
        tangent = jax.jvp(solution, (d,), (move,))[1]
        return tangent, *jax.jvp(weights, (d,), (move,))

    tangent, gradient, product = (jax.jit(derivatives) if compiled else derivatives)(d)
    np.testing.assert_array_equal(tangent, [0, -(s**2), 0])
    np.testing.assert_array_equal(gradient, [-s] * 3)
    np.testing.assert_array_equal(product, [s, 2 * s, s])


@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize("complex_values", [False, True])
@pytest.mark.parametrize("columns", [None, 3])
def test_solve_derivatives_to_second_order(orientation, complex_values, columns):
    rng = np.random.default_rng(21)
    orient, orient_dense = ORIENTATIONS[orientation]
    shape = (7,) if columns is None else (7, columns)
    rhs = [rng.normal(size=shape) + 1j * complex_values * rng.normal(size=shape) for _ in "ab"]
    rhs = [jnp.asarray(x if complex_values else x.real) for x in rhs]
    (bands, offsets), (directions, _) = (
        random_bands(rng, 7, 2, 1, complex_values) for _ in range(2)
    )
    bands, directions = on_backend(bands, "jax"), on_backend(directions, "jax")
    weights = jnp.asarray(rng.normal(size=shape))

    def loss(x):
        return jnp.sum(weights * jnp.real((1 - 0.5j) * x) ** 2)

    def structured(bands, b):
        return loss(stx.compute(stx.inv(orient(stx.banded(bands, offsets))) @ b, limits=LIMITS))

    def reference(bands, b):
        return loss(jnp.linalg.solve(orient_dense(assembled(bands, offsets, jnp)), b))

    def run(f):
        point, direction = (bands, rhs[0]), (directions, rhs[1])
        gradient = jax.grad(f, argnums=(0, 1))
        return gradient(*point), *(jax.jvp(g, point, direction)[1] for g in (f, gradient))

    assert_trees_close(jax.jit(lambda: run(structured))(), run(reference))


@pytest.mark.parametrize("power", [0, -60])
def test_a_failed_column_of_a_solve_stays_alone(power):
    """Zero, infinite and undefined columns leave the others and their variations exact."""
    s = 2.0**power
    lower, d, *upper = small_cycle(s, np.float32)
    b = jnp.asarray([[0, 0, np.nan, np.inf, 0]] + [[0] * 5] + [[s, 0, 0, 0, 2 * s]], jnp.float32)

    def solution(d):
        a = stx.banded([lower, d, *upper], range(-1, 3))
        return stx.compute(stx.inv(a) @ b, errors="nan", limits=LIMITS)

    move = jnp.asarray([0, s, 0], jnp.float32)
    value, tangent = jax.jit(lambda d: jax.jvp(solution, (d,), (move,)))(d)
    for actual, exact in ((value, [-s, s * s, 1]), (tangent, [0, -(s * s), 0])):
        np.testing.assert_array_equal(actual[:, 0], exact)
        np.testing.assert_array_equal(actual[:, 1], [0, 0, 0])
        np.testing.assert_array_equal(actual[:, 4], 2 * np.asarray(exact))
        assert not np.isfinite(actual[:, 2:4]).all(axis=0).any()


def test_a_large_band_keeps_its_small_entries():
    """The first entry of the solution is −c b/s², although c/s is below the range."""
    s, c, b = 2.0**100, 2.0**-40, 2.0**120
    bands = [jnp.asarray(x, jnp.float32) for x in ([0], [s, s], [c])]
    a = stx.banded(bands, (-1, 0, 1))
    actual = stx.compute(stx.inv(a) @ jnp.asarray([0, b], jnp.float32))
    np.testing.assert_array_equal(actual, [-(2.0**-120), 2.0**20])


def lower_coupling(s, dtype, xp=jnp, pivot=1):
    """diag(s, `pivot` s, s) + s² E₁₀ with b = (s², 0, 1/s), where A⁻¹ b = (s, −s², 1/s²)
    for pivot 1."""
    entries = [s * s, 0], [s, pivot * s, s], [0, 0]
    bands = [xp.asarray(x, dtype=dtype) for x in entries]
    exact = [s, -(s**2) / pivot, s**-2]
    return stx.banded(bands, (-1, 0, 1)), xp.asarray([s * s, 0, 1 / s], dtype=dtype), exact


@pytest.mark.parametrize("verify_residuals", [False, True])
@pytest.mark.parametrize("pivot", [1, 2.0**-10])
@pytest.mark.parametrize("dtype, power", BELOW + LOWEST)
def test_a_large_entry_of_a_side_keeps_a_product_of_the_small_ones(
    dtype, power, pivot, verify_residuals
):
    """The entry 1/s leaves no room for a scale that keeps the product s² · s² of the others."""
    options = {"limits": LIMITS, "verify_residuals": verify_residuals}

    def solved(b, a):
        answer = stx.results(stx.inv(a) @ b, **options)
        return answer.value, answer.status

    a, b, exact = lower_coupling(2.0**power, dtype, pivot=pivot)
    for run in (solved, jax.jit(solved)):
        value, status = run(b, a)
        assert status == 0
        np.testing.assert_array_equal(value, exact)


@pytest.mark.parametrize("verify_residuals", [False, True])
@pytest.mark.parametrize("dtype, power", LOWEST)
def test_numpy_keeps_a_product_beside_a_large_entry(dtype, power, verify_residuals):
    with stx.use_backend("numpy"):
        a, b, exact = lower_coupling(2.0**power, dtype, np)
        answer = stx.results(stx.inv(a) @ b, limits=LIMITS, verify_residuals=verify_residuals)
    assert answer.ok and answer.value.dtype == dtype
    np.testing.assert_array_equal(answer.value, exact)


@pytest.mark.parametrize("verify_residuals, compiled", [(False, True), (True, True), (True, False)])
@pytest.mark.parametrize("dtype, power", SMALL)
def test_a_large_residual_keeps_a_small_one(dtype, power, verify_residuals, compiled):
    """dA x has the entries s³ and 1/s, in parts of A that share nothing."""
    s = 2.0**power
    lower, d, *upper = small_cycle(s, dtype)
    lower, d, *upper = (jnp.append(x, e) for x, e in zip((lower, d, *upper), (0, s, 0, 0)))
    b, move, seed = (jnp.asarray(x, dtype) for x in ([0, 0, s, s], [0, s, 0, 1 / s], [0, 1, 0, 0]))

    def solution(d):
        a = stx.banded([lower, d, *upper], range(-1, 3))
        return stx.compute(stx.inv(a) @ b, limits=LIMITS, verify_residuals=verify_residuals)

    def derivatives(d):
        return jax.jvp(solution, (d,), (move,))[1], jax.vjp(solution, d)[1](seed)[0]

    tangent, weights = (jax.jit(derivatives) if compiled else derivatives)(d)
    np.testing.assert_array_equal(tangent, [0, -(s**2), 0, -(s**-2)])
    np.testing.assert_array_equal(weights, [-s, -s, -s, 0])
    assert jnp.sum(weights * move) == tangent[1]


def three_sizes(dtype, power, xp=jnp):
    """A large solution, a product of two small entries and a small pivot, in one column.

    A is s (3/4 [1, 1; 1, −1] ⊕ ½ C ⊕ p), where s C is `small_cycle`. The scaled right-hand
    side leaves the range in its first entry, although no entry of the solution does.
    """
    s, p, top = 2.0**power, 2.0**-10, np.finfo(dtype).maxexp - 2
    c, small = s / 2, 2.0 ** (12 - top - power)
    bands = [
        [0.75 * s, 0, c * s, 0, 0],
        [0.75 * s, -0.75 * s, c, c, c, p * s],
        [0.75 * s, 0, 0, 0, 0],
        [0, 0, c * s, 0],
    ]
    b = [4.5 * s * 2.0**top, 0, 0, 0, c, p * s * small]
    *bands, b = (xp.asarray(np.asarray(x, dtype)) for x in (*bands, b))
    return bands, b, np.asarray([3 * 2.0**top] * 2 + [-s, s * s, 1, small])


@pytest.mark.parametrize("verify_residuals", [False, True])
@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("dtype, power", SMALL)
def test_a_column_beyond_one_scale_is_solved_by_size(dtype, power, backend, verify_residuals):
    options = {"limits": LIMITS, "verify_residuals": verify_residuals}

    def solved(b):
        return stx.compute(stx.inv(stx.banded(bands, range(-1, 3))) @ b, **options)

    with stx.use_backend(backend):
        bands, b, exact = three_sizes(dtype, power, jnp if backend == "jax" else np)
        for run in [solved] if backend == "numpy" else [solved, jax.jit(solved)]:
            np.testing.assert_array_equal(run(b), exact)


@pytest.mark.parametrize("dtype, power", [(np.float32, -30), (np.float64, -240)])
def test_a_variation_beyond_one_scale_is_solved_by_size(dtype, power):
    """db is too large for the scale of the factors, and an entry of dA x is below it."""
    bands, b, exact = three_sizes(dtype, power)
    top = np.finfo(dtype).maxexp - 2
    lower, d, *upper = bands
    move = jnp.zeros_like(d).at[5].set(2.0 ** (2 * power - 18))
    change = b.at[5].set(0)

    def solution(d, b):
        a = stx.banded([lower, d, *upper], range(-1, 3))
        return stx.compute(stx.inv(a) @ b, limits=LIMITS)

    tangent = jax.jvp(solution, (d, b), (move, change))[1]
    np.testing.assert_array_equal(tangent, [*exact[:5], -(2.0 ** (4 - top))])


@pytest.mark.parametrize("dtype, power", [(np.complex64, -60), (np.complex128, -500)])
def test_a_large_real_part_keeps_a_small_imaginary_one(dtype, power):
    """x₂ = −2s x₀, where the parts of x₀ are near the top of the range and near s."""
    s, top = 2.0**power, np.finfo(dtype).maxexp - 2
    bands = [2 * s * s], [0.75 * s, 0], [0.75 * s, -0.75 * s, s], [0.75 * s, 0]
    bands = [jnp.asarray(x, dtype) for x in bands]
    b = jnp.asarray([4.5 * s * 2.0**top + 1.5j * s * s, 0, 0], dtype)
    x = 3 * 2.0**top + 1j * s
    actual = stx.compute(stx.inv(stx.banded(bands, range(-2, 2))) @ b, limits=LIMITS)
    np.testing.assert_array_equal(actual, [x, x, -2 * s * x])


@pytest.mark.parametrize("dtype, power", LOWEST)
def test_a_mapped_side_keeps_a_product_beside_a_large_entry(dtype, power):
    s = 2.0**power
    a, b, exact = lower_coupling(s, dtype)

    def derivatives(b):
        def solution(b):
            return stx.compute(stx.inv(a) @ b, limits=LIMITS)

        value, tangent = jax.jvp(solution, (b,), (b,))
        (weights,) = jax.vjp(solution, b)[1](jnp.asarray([0, 1, 0], dtype))
        return value, tangent, jnp.sum(weights * b)

    value, tangent, paired = jax.jit(jax.vmap(derivatives))(jnp.stack([b, jnp.zeros_like(b)]))
    np.testing.assert_array_equal(value, [exact, [0, 0, 0]])
    np.testing.assert_array_equal(tangent, [exact, [0, 0, 0]])
    np.testing.assert_array_equal(paired, [-(s**2), 0])


def ordinary_coupling(s, dtype, xp=jnp):
    """Normal entries in A, its factors, b and x, but not in the product s · s/2 between."""
    bands = [xp.asarray(x, dtype=dtype) for x in ([s / 2, 0], [0.5, 2.0**-12, 0.5], [0, 0])]
    b = xp.asarray([s / 2, 0, 1], dtype=dtype)
    return stx.banded(bands, (-1, 0, 1)), b, [s, -(2.0**11) * s**2, 2]


@pytest.mark.parametrize("verify_residuals", [False, True])
@pytest.mark.parametrize("dtype, power", LOWEST)
def test_a_lost_product_inside_an_ordinary_solve_is_found(dtype, power, verify_residuals):
    options = {"limits": LIMITS, "verify_residuals": verify_residuals}
    a, b, exact = ordinary_coupling(2.0**power, dtype)

    def solved(b):
        return stx.compute(stx.inv(a) @ b, **options)

    for run in (solved, jax.jit(solved)):
        np.testing.assert_array_equal(run(b), exact)


@pytest.mark.parametrize("verify_residuals", [False, True])
def test_an_ordinary_entry_between_large_and_small_ones_is_kept(verify_residuals):
    p, h = 2.0**-10, 2.0**120
    bands = [jnp.asarray(x, jnp.float32) for x in ([p, 0], [1, p, 1], [0, 0])]
    a, b = stx.banded(bands, (-1, 0, 1)), jnp.asarray([1 / h, 0, h], jnp.float32)
    options = {"limits": LIMITS, "verify_residuals": verify_residuals}

    def solved(b):
        return stx.compute(stx.inv(a) @ b, **options)

    for run in (solved, jax.jit(solved)):
        np.testing.assert_array_equal(run(b), [1 / h, -1 / h, h])


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("transposed", [False, True])
def test_a_lost_quotient_by_a_large_pivot_is_found(transposed, compiled):
    """The quotient 2⁻¹³⁰ is below the range, and the next entry is 2¹⁰⁰/2⁸⁵ times as large.

    The check of the residual is off, since it refuses a solution with a flushed entry.
    """
    large, pivot = 2.0**100, 2.0**85
    d = [large, pivot] if transposed else [pivot, large]
    bands = [jnp.asarray(x, jnp.float32) for x in ([0], d, [large])]
    a = stx.banded(bands, (-1, 0, 1))
    a, b = (a.T, [2.0**-30, 0]) if transposed else (a, [0, 2.0**-30])

    def solved(b):
        answer = stx.results(stx.inv(a) @ b, limits=LIMITS, verify_residuals=False)
        return answer.value, answer.status

    actual, status = (jax.jit(solved) if compiled else solved)(jnp.asarray(b, jnp.float32))
    assert status == 0 and actual[int(transposed)] == -(2.0**-115)


def growing_chain(scale, xp, last=0.0):
    """The bands of `scale` (I − Z − Z²) for the shift Z, whose inverse holds the Fibonacci
    numbers, and `last` in the last entry above the diagonal."""
    n = 195
    entries = [-np.ones(n - 2), -np.ones(n - 1), np.ones(n), np.append(np.zeros(n - 2), last)]
    return [xp.asarray(np.asarray(scale * x, np.float32)) for x in entries]


@pytest.mark.parametrize("verify_residuals", [False, True])
def test_an_entry_below_the_range_can_grow_into_it(verify_residuals):
    b = np.zeros(195, np.float32)
    b[0], b[-1] = 2.0**-127, 1
    with stx.use_backend("numpy"):
        bands = growing_chain(1, np, last=2.0**-10)
        solve = stx.inv(stx.banded(bands, range(-2, 2))) @ b
        answer = stx.results(solve, limits=LIMITS, verify_residuals=verify_residuals)
    matrix = assembled([x.astype(np.float64) for x in bands], range(-2, 2))
    assert answer.ok
    np.testing.assert_allclose(answer.value[-1], 149.549, rtol=1e-5)
    np.testing.assert_allclose(answer.value, np.linalg.solve(matrix, b), rtol=1e-4)


@pytest.mark.parametrize("compiled", [False, True])
def test_a_variation_below_the_range_can_grow_into_it(compiled):
    """The first entry of dA x is 2⁻¹⁸⁹, and that of dx is fib(195) times 2⁻¹²⁹."""
    lower2, lower1, d, upper = growing_chain(2.0**-60, jnp)
    b = jnp.zeros(195, jnp.float32).at[1].set(2.0**-123)

    def solution(upper):
        a = stx.banded([lower2, lower1, d, upper], range(-2, 2))
        return stx.compute(stx.inv(a) @ b, limits=LIMITS)

    def tangent(upper):
        return jax.jvp(solution, (upper,), (jnp.zeros_like(upper).at[0].set(2.0**-126),))

    value, change = (jax.jit(tangent) if compiled else tangent)(upper)
    np.testing.assert_allclose(value[-1], 1.69523e21, rtol=1e-5)
    np.testing.assert_allclose(change[-1], -37.1737, rtol=1e-5)


def graded_system(orientation, complex_values, xp):
    """A diagonally dominant band with A⁻¹ ≥ 0 and sides of every size, so that no entry of
    the solution cancels. Complex sides hold another one in their imaginary part."""
    rng = np.random.default_rng(31)
    orient, orient_dense = ORIENTATIONS[orientation]
    n, offsets = 12, (-2, -1, 0, 1)
    bands = [
        (4.0 if i == 0 else -1) * 2.0 ** rng.integers(-60 * (i != 0), 1, n - abs(i))
        for i in offsets
    ]
    sides = 2.0 ** rng.integers(-126, 124, (2, n, 6))
    b = sides[0] + 1j * sides[1] if complex_values else sides[0]
    dtype = np.complex64 if complex_values else np.float32
    exact = np.linalg.solve(orient_dense(assembled(bands, offsets)), b)
    bands = [xp.asarray(np.asarray(x, dtype)) for x in bands]
    return orient(stx.banded(bands, offsets)), xp.asarray(b.astype(dtype)), exact


def assert_parts_close(actual, exact):
    actual = np.asarray(actual)
    for part in (np.real, np.imag):
        x, y = part(actual), part(exact)
        np.testing.assert_allclose(x, np.where(np.abs(y) < 2.0**-126, x, y), rtol=1e-5)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("complex_values", [False, True])
@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_sides_of_every_size_are_solved_entry_by_entry(orientation, complex_values, backend):
    with stx.use_backend(backend):
        xp = np if backend == "numpy" else jnp
        a, b, exact = graded_system(orientation, complex_values, xp)
        answer = stx.results(stx.inv(a) @ b, limits=LIMITS)
    assert np.all(np.asarray(answer.status) == 0)
    assert_parts_close(answer.value, exact)


@pytest.mark.parametrize("complex_values", [False, True])
@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize("n, lower, upper", [*SHAPES, (1, 0, 0), (5, 0, 2), (5, 2, 0)])
def test_substitution_with_exponents_matches_a_dense_solve(
    n, lower, upper, orientation, complex_values
):
    rng = np.random.default_rng(n)
    bands, offsets = random_bands(rng, n, lower, upper, complex_values)
    factors = structured.banded_lu(
        _pack(stx.banded(bands, offsets), lower, upper), lower=lower, upper=upper
    )
    orient, orient_dense = ORIENTATIONS[orientation]
    b = rng.normal(size=(1 + complex_values, n, 3))
    actual = solve_with_exponents(orient(BandedLU(*factors, lower, upper)), b, 0)
    b = b[0] + 1j * b[1] if complex_values else b[0]
    exact = np.linalg.solve(orient_dense(assembled(bands, offsets)), b)
    np.testing.assert_allclose(actual, exact, rtol=1e-10)


@pytest.mark.parametrize(
    "factor_dtype, side_dtype",
    [("f8", "c16"), ("c16", "f8"), ("f4", "f8"), ("f4", "c16"), ("c8", "c16"), ("f8", "f8")],
)
@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_the_solve_kernel_promotes_its_factors_and_side(orientation, factor_dtype, side_dtype):
    """The second column needs exponents. JAX traces that solve for every column."""
    rng = np.random.default_rng(23)
    for n, lower, upper in (*SHAPES, (1, 0, 0), (5, 0, 2), (5, 2, 0)):
        bands, offsets = random_bands(rng, n, lower, upper, factor_dtype[0] == "c", factor_dtype)
        factors, pivots = structured.banded_lu(
            _pack(stx.banded(bands, offsets), lower, upper), lower=lower, upper=upper
        )
        sides = rng.normal(size=(2, n, 2))
        sides[0, 0, 1] = 1e-300
        b = (sides[0] + 1j * sides[1] if side_dtype[0] == "c" else sides[0]).astype(side_dtype)
        options = {"lower": lower, "upper": upper, "orientation": orientation}

        def solution(factors, pivots, b, options=options):
            zero = 0 * pivots[0]
            return scaled_band_solve(factors, pivots, zero, b, zero, **options)

        actual = solution(factors, pivots, b)
        dtype = np.result_type(factor_dtype, side_dtype)
        exact = structured.banded_lu_solve(
            factors.astype(dtype), pivots, b.astype(dtype), **options
        )
        traced = jax.eval_shape(solution, factors, pivots, b)
        assert (actual.dtype, traced.dtype, traced.shape) == (dtype, dtype, b.shape)
        np.testing.assert_allclose(actual, exact, rtol=1e-11, atol=1e-11)


def real_band_with_complex_sides(orientation, xp):
    """Columns of every size for a real band, where the two parts do not depend on each other."""
    a, b, exact = graded_system(orientation, False, xp)
    return a, b[:, :3] + 1j * b[:, 3:], exact[:, :3] + 1j * exact[:, 3:]


@pytest.mark.parametrize("backend", ["numpy", "jax", "jit", "map"])
@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_a_real_band_solves_complex_sides_of_every_size(orientation, backend):
    with stx.use_backend("numpy" if backend == "numpy" else "jax"):
        a, b, exact = real_band_with_complex_sides(orientation, np if backend == "numpy" else jnp)

        def solved(b):
            answer = stx.results(stx.inv(a) @ b, limits=LIMITS)
            return answer.value, answer.status

        if backend == "map":
            value, status = jax.lax.map(solved, jnp.stack((b, -b)))
            exact = np.stack((exact, -exact))
        else:
            value, status = (jax.jit(solved) if backend == "jit" else solved)(b)
    assert np.all(np.asarray(status) == 0)
    assert_parts_close(value, exact)


@pytest.mark.parametrize("mapped", [False, True])
def test_derivatives_of_a_real_band_with_a_complex_side(mapped):
    rng = np.random.default_rng(29)
    bands, offsets = random_bands(rng, 6, 2, 1)
    moves, _ = random_bands(rng, 6, 2, 1)
    b, move, seed = rng.normal(size=(3, 6)) + 1j * rng.normal(size=(3, 6))
    matrix, change = assembled(bands, offsets), assembled(moves, offsets)
    bands, moves = (tuple(map(jnp.asarray, x)) for x in (bands, moves))

    def solution(bands, b):
        return stx.compute(stx.inv(stx.banded(bands, offsets)) @ b, limits=LIMITS)

    def derivatives(b):
        tangent = jax.jvp(solution, (bands, b), (moves, move))[1]
        return tangent, jax.vjp(solution, bands, b)[1](jnp.asarray(seed))

    if mapped:
        tangent, (weights, side) = jax.tree.map(lambda x: x[0], jax.lax.map(derivatives, b[None]))
    else:
        tangent, (weights, side) = derivatives(jnp.asarray(b))
    expected = np.linalg.solve(matrix, move - change @ np.linalg.solve(matrix, b))
    np.testing.assert_allclose(tangent, expected, rtol=1e-10)
    paired = sum(np.sum(x * y) for x, y in zip(weights, moves, strict=True)) + np.sum(side * move)
    np.testing.assert_allclose(paired.real, np.sum(seed * expected).real, rtol=1e-10)


def direct_derivatives(backend, xp, transforms):
    """The derivatives of the solve kernel itself along b, with one column for exponents."""
    rng = np.random.default_rng(17)
    bands, offsets = random_bands(rng, 6, 1, 1)
    matrix = assembled(bands, offsets)
    b, move, seed = rng.normal(size=(3, 6, 2))
    b[0, 1] = 1e-300
    with stx.use_backend(backend), stx.api.default_rules.bind(by_name(backend)).use():
        a = stx.banded([xp.asarray(x) for x in bands], offsets)
        factors, pivots = structured.banded_lu(_pack(a, 1, 1), lower=1, upper=1)

        def solution(b):
            zero = 0 * pivots[0]
            return scaled_band_solve(factors, pivots, zero, b, zero, lower=1, upper=1)

        b, move, seed = map(xp.asarray, (b, move, seed))
        tangent = transforms.jvp(solution, (b,), (move,))[1]
        (weights,) = transforms.vjp(solution, b)[1](seed)
    np.testing.assert_allclose(tangent, np.linalg.solve(matrix, move), rtol=1e-12)
    np.testing.assert_allclose(weights, np.linalg.solve(matrix.T, seed), rtol=1e-12)


def test_the_solve_kernel_is_differentiable_along_its_side():
    direct_derivatives("jax", jnp, jax)


@pytest.mark.torch
def test_the_torch_solve_kernel_is_differentiable_along_its_side():
    torch = pytest.importorskip("torch")
    direct_derivatives("torch", torch, torch.func)


@pytest.mark.parametrize("columns", [3, 5])
@pytest.mark.parametrize("n", [3, 4])
def test_the_default_plan_of_a_small_system_keeps_the_band(n, columns):
    bands = [np.full(n - abs(i), 6 if i == 0 else 1, np.float32) for i in (-1, 0, 1)]
    plan = stx.plan(stx.inv(stx.banded(bands, (-1, 0, 1))) @ np.ones((n, columns), np.float32))
    assert "solve_banded_lu" in {rule.name for rule in plan.rules_used}


def loss_pair(offsets, orientation, read, weights):
    """The same real loss through Structax and through a dense inverse."""
    orient, orient_dense = ORIENTATIONS[orientation]

    def value(entries):
        return jnp.sum(weights[: entries.size] * jnp.real((1 - 0.5j) * entries) ** 2)

    def structured(bands):
        inverse = stx.inv(orient(stx.banded(bands, offsets)))
        query = stx.trace(inverse) if read == "trace" else stx.diagonal(inverse, read)
        return value(jnp.atleast_1d(stx.compute(query, limits=LIMITS)))

    def reference(bands):
        inverse = jnp.linalg.inv(orient_dense(assembled(bands, offsets, jnp)))
        entries = jnp.trace(inverse) if read == "trace" else jnp.diagonal(inverse, read)
        return value(jnp.atleast_1d(entries))

    return structured, reference


def assert_trees_close(actual, expected, rtol=1e-8):
    scale = max(float(jnp.abs(x).max()) for x in jax.tree.leaves(expected))
    for x, y in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(x, y, rtol=0, atol=rtol * scale)


@pytest.mark.parametrize("read", [0, 1, "trace"])
@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize("complex_values", [False, True])
def test_derivatives_to_second_order(read, orientation, complex_values):
    rng = np.random.default_rng(8)
    bands, offsets = random_bands(rng, 7, 2, 1, complex_values)
    directions, _ = random_bands(rng, 7, 2, 1, complex_values)
    bands, directions = on_backend(bands, "jax"), on_backend(directions, "jax")
    weights = jnp.asarray(rng.normal(size=7))
    with stx.use_backend("jax"):
        f, reference = loss_pair(offsets, orientation, read, weights)

        def run(loss):
            return (
                jax.grad(loss)(bands),
                jax.jvp(loss, (bands,), (directions,))[1],
                jax.jvp(jax.grad(loss), (bands,), (directions,))[1],
            )

        assert_trees_close(jax.jit(lambda: run(f))(), run(reference))


@pytest.mark.parametrize("second", [False, True])
def test_the_derivative_of_a_shifted_band(second):
    bands, offsets = random_bands(np.random.default_rng(9), 9, 1, 2)
    bands = on_backend(bands, "jax")

    def f(bands):
        a = stx.banded(bands, offsets) + 0.5 * stx.identity(9)
        return jnp.sum(stx.compute(stx.diagonal(stx.inv(a)), limits=LIMITS) ** 2)

    def reference(bands):
        return jnp.sum(
            jnp.diag(jnp.linalg.inv(assembled(bands, offsets, jnp) + 0.5 * jnp.eye(9))) ** 2
        )

    with stx.use_backend("jax"):
        if second:
            # The direction of an affine expression is not a band of its tangents.
            with pytest.raises(stx.Unsupported, match="stored band"):
                jax.jvp(jax.grad(f), (bands,), (bands,))
        else:
            assert_trees_close(jax.grad(f)(bands), jax.grad(reference)(bands))
            actual = jax.jvp(f, (bands,), (bands,))[1]
            np.testing.assert_allclose(actual, jax.jvp(reference, (bands,), (bands,))[1], rtol=1e-8)


def test_the_guard_leaves_small_full_bands_to_the_sweep():
    # A costlier guard loses to the column solve here, which these limits forbid.
    bands, offsets = random_bands(np.random.default_rng(15), 4, 3, 3)
    a = stx.banded(bands, offsets) + 0.3 * stx.identity(4)
    plan = stx.plan(stx.diagonal(stx.inv(a)), limits=LIMITS)
    assert "diagonal_inverse_banded_lu" in {rule.name for rule in plan.rules_used}


def test_a_fixed_integer_band_has_no_second_direction():
    n = 8
    diagonal = jnp.linspace(3.0, 5.0, n)
    hops = jnp.ones(n - 1, dtype=jnp.int32)
    direction = jnp.cos(diagonal)

    def f(x):
        a = stx.banded((hops, x, -hops), (-1, 0, 1))
        return stx.compute(stx.trace(stx.inv(a)), limits=LIMITS)

    def reference(x):
        return jnp.trace(jnp.linalg.inv(jnp.diag(x) + jnp.eye(n, k=-1) - jnp.eye(n, k=1)))

    with stx.use_backend("jax"):
        actual, expected = (
            jax.jvp(jax.grad(loss), (diagonal,), (direction,))[1] for loss in (f, reference)
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-10)


@pytest.mark.torch
@pytest.mark.parametrize(
    "name, scale", [("float32", 1e18), ("float64", 8e152), ("float64", 1e-150)]
)
def test_torch_reverse_derivatives_keep_the_scale_of_the_band(name, scale):
    torch = pytest.importorskip("torch")
    dtype = getattr(torch, name)
    with stx.use_backend("torch"):
        t = torch.zeros(1, dtype=dtype, requires_grad=True)
        ones = torch.ones(2, dtype=dtype)
        bands = [scale * t, scale * ones, 0.008 * scale * ones[:1]]
        stx.compute(stx.trace(stx.inv(stx.banded(bands, (-1, 0, 1)))), limits=LIMITS).backward()
    np.testing.assert_allclose(t.grad.numpy() * scale, 0.016, rtol=1e-5)


@pytest.mark.torch
@pytest.mark.parametrize("name, s, c, b", [("float32", -60, -65, 7), ("float64", -508, -18, 504)])
def test_torch_unrelated_sizes_in_one_cotangent_are_exact(name, s, c, b):
    torch = pytest.importorskip("torch")
    dtype, s, c = getattr(torch, name), 2.0**s, 2.0**c
    with stx.use_backend("torch"):
        lower = torch.zeros(2, dtype=dtype, requires_grad=True)
        upper = torch.tensor([c * s, 0], dtype=dtype)
        inner = stx.inv(stx.banded([lower, s * torch.ones(3, dtype=dtype), upper], (-1, 0, 1)))
        values = stx.compute(stx.diagonal(inner), limits=LIMITS)
        values.backward(torch.tensor([s * s, s * s, 2.0**b], dtype=dtype))
    np.testing.assert_array_equal(lower.grad, [2 * c, 0])


@pytest.mark.torch
def test_torch_keeps_a_derivative_along_a_chain():
    torch = pytest.importorskip("torch")
    s, c = 2.0**-30, 2.0**-22
    coupling = torch.tensor([s * c] * 4 + [0], dtype=torch.float32)
    d = torch.full((6,), s, dtype=torch.float32, requires_grad=True)
    with stx.use_backend("torch"):
        inner = stx.inv(stx.banded([coupling, d, coupling], (-1, 0, 1)))
        values = stx.compute(stx.diagonal(inner), limits=LIMITS)
        values.backward(torch.tensor([2, 0, 0, 0, 0, 2.0**62], dtype=torch.float32))
    exact = [*(-(2.0 ** (61 - 44 * k)) for k in range(5)), -(2.0**122)]
    np.testing.assert_allclose(d.grad.numpy(), exact, rtol=1e-6, atol=0)


@pytest.mark.torch
@pytest.mark.parametrize("name, power", [("float32", -60), ("float64", -500)])
def test_torch_keeps_a_product_inside_the_factors_of_a_small_band(name, power):
    torch = pytest.importorskip("torch")
    dtype, s = getattr(torch, name), 2.0**power
    with stx.use_backend("torch"):
        lower, *fixed = small_cycle(s, dtype, torch)

        def value(lower):
            inner = stx.inv(stx.banded([lower, *fixed], range(-1, 3)))
            return stx.compute(stx.diagonal(inner), limits=LIMITS)

        tangent = torch.func.jvp(value, (lower,), (torch.tensor([0, 1], dtype=dtype),))[1]
        seed = torch.tensor([0, 1, 0], dtype=dtype)
        (weights,) = torch.func.vjp(value, lower)[1](seed)
    np.testing.assert_array_equal(tangent, [-1, -1, -1])
    np.testing.assert_array_equal(weights, [0, -1])


@pytest.mark.torch
@pytest.mark.parametrize("verify_residuals", [False, True])
@pytest.mark.parametrize("power", [0, -12])
@pytest.mark.parametrize("rhs, exact", TOP_SIDES)
@pytest.mark.parametrize("dtype, top", NEAR_THE_TOP)
def test_torch_solution_near_the_top_of_the_range_is_finite(
    dtype, top, rhs, exact, power, verify_residuals
):
    torch = pytest.importorskip("torch")
    name = getattr(torch, np.dtype(dtype).name)
    with stx.use_backend("torch"):
        b = torch.tensor([x * 2.0 ** (top + power) for x in rhs], dtype=name)
        solve = stx.inv(reflection(name, power, torch)) @ b
        answer = stx.results(solve, limits=LIMITS, verify_residuals=verify_residuals)
    assert answer.ok
    np.testing.assert_array_equal(answer.value, np.asarray(exact) * 2.0**top)


@pytest.mark.torch
@pytest.mark.parametrize("dtype, power", SMALL)
def test_torch_solve_with_a_small_band_keeps_its_variation(dtype, power):
    torch = pytest.importorskip("torch")
    name, s = getattr(torch, np.dtype(dtype).name), 2.0**power
    with stx.use_backend("torch"):
        lower, d, *upper = small_cycle(s, name, torch)
        b, move, seed = (torch.tensor(x, dtype=name) for x in ([0, 0, s], [0, s, 0], [0, 1, 0]))

        def solution(d):
            a = stx.banded([lower, d, *upper], range(-1, 3))
            return stx.compute(stx.inv(a) @ b, limits=LIMITS)

        tangent = torch.func.jvp(solution, (d,), (move,))[1]
        (weights,) = torch.func.vjp(solution, d)[1](seed)
    np.testing.assert_array_equal(tangent, [0, -(s**2), 0])
    np.testing.assert_array_equal(weights, [-s] * 3)


@pytest.mark.torch
@pytest.mark.parametrize("verify_residuals", [False, True])
@pytest.mark.parametrize("dtype, power", LOWEST)
def test_torch_solve_keeps_a_product_beside_a_large_entry(dtype, power, verify_residuals):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        a, b, exact = lower_coupling(2.0**power, getattr(torch, np.dtype(dtype).name), torch)
        answer = stx.results(stx.inv(a) @ b, limits=LIMITS, verify_residuals=verify_residuals)
    assert answer.ok
    np.testing.assert_array_equal(answer.value, exact)


@pytest.mark.torch
@pytest.mark.parametrize("dtype, power", LOWEST)
def test_torch_solves_a_column_by_size_in_every_mode(dtype, power):
    """Eager, over a mapped axis with an ordinary lane, and compiled."""
    torch = pytest.importorskip("torch")
    name = getattr(torch, np.dtype(dtype).name)
    with stx.use_backend("torch"):
        bands, b, exact = three_sizes(dtype, power, torch)
        query = stx.inv(stx.banded(bands, range(-1, 3))) @ b
        plan = stx.plan(query, limits=LIMITS)

        def solution(b):
            return stx.compute(stx.inv(stx.banded(bands, range(-1, 3))) @ b, limits=LIMITS)

        small = b * torch.tensor([0, 0, 1, 1, 1, 1], dtype=name)
        values = torch.func.vmap(solution)(torch.stack((b, small)))
        _, arrays = separate_inputs(query)
        (compiled, *_), _ = torch.compile(
            plan._call, backend="eager", fullgraph=True, isolate_recompiles=True
        )(*arrays)
    np.testing.assert_array_equal(solution(b), exact)
    np.testing.assert_array_equal(values, [exact, [0, 0, *exact[2:]]])
    np.testing.assert_array_equal(compiled[0] if isinstance(compiled, tuple) else compiled, exact)


@pytest.mark.torch
@pytest.mark.parametrize("dtype, power", LOWEST)
def test_torch_solve_keeps_a_small_residual_beside_a_large_one(dtype, power):
    torch = pytest.importorskip("torch")
    name, s = getattr(torch, np.dtype(dtype).name), 2.0**power
    with stx.use_backend("torch"):
        entries = [s * s, 0, 0], [s] * 4, [0] * 3, [s * s, 0]
        lower, d, *upper = (torch.tensor(x, dtype=name) for x in entries)
        sides = [0, 0, s, s], [0, s, 0, 1 / s], [0, 1, 0, 0]
        b, move, seed = (torch.tensor(x, dtype=name) for x in sides)

        def solution(d):
            a = stx.banded([lower, d, *upper], range(-1, 3))
            return stx.compute(stx.inv(a) @ b, limits=LIMITS)

        tangent = torch.func.jvp(solution, (d,), (move,))[1]
        (weights,) = torch.func.vjp(solution, d)[1](seed)
    np.testing.assert_array_equal(tangent, [0, -(s**2), 0, -(s**-2)])
    np.testing.assert_array_equal(weights, [-s, -s, -s, 0])


@pytest.mark.torch
@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_torch_sides_of_every_size_are_solved_entry_by_entry(orientation):
    torch = pytest.importorskip("torch")
    for complex_values in (False, True):
        with stx.use_backend("torch"):
            a, b, exact = graded_system(orientation, complex_values, torch)
            answer = stx.results(stx.inv(a) @ b, limits=LIMITS)
        assert (answer.status == 0).all()
        assert_parts_close(answer.value, exact)


@pytest.mark.torch
@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_torch_solves_complex_sides_of_a_real_band_in_every_mode(orientation):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        a, b, exact = real_band_with_complex_sides(orientation, torch)
        query = stx.inv(a) @ b
        plan = stx.plan(query, limits=LIMITS)
        _, arrays = separate_inputs(query)
        (compiled, *_), _ = torch.compile(
            plan._call, backend="eager", fullgraph=True, isolate_recompiles=True
        )(*arrays)
        values = torch.func.vmap(lambda b: stx.compute(stx.inv(a) @ b, limits=LIMITS))(
            torch.stack((b, -b))
        )
        assert_parts_close(stx.compute(query, limits=LIMITS), exact)
    assert_parts_close(compiled[0] if isinstance(compiled, tuple) else compiled, exact)
    assert_parts_close(values, np.stack((exact, -exact)))


@pytest.mark.torch
def test_torch_solves_keep_what_an_intermediate_entry_loses():
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        b = torch.zeros(195)
        b[0], b[-1] = 2.0**-127, 1
        a = stx.banded(growing_chain(1, torch, last=2.0**-10), range(-2, 2))
        value = stx.compute(stx.inv(a) @ b, limits=LIMITS)
        np.testing.assert_allclose(value[-1], 149.549, rtol=1e-5)
        # An ordinary matrix loses the product below the subnormal numbers of torch.
        a, b, exact = ordinary_coupling(2.0**-75, torch.float32, torch)
        value = stx.compute(stx.inv(a) @ b, limits=LIMITS)
        np.testing.assert_array_equal(value, exact)


@pytest.mark.torch
def test_torch_values_and_derivatives():
    torch = pytest.importorskip("torch")
    bands, offsets = random_bands(np.random.default_rng(10), 9, 2, 1)
    expected = jax.grad(
        lambda bands: jnp.sum(jnp.diag(jnp.linalg.inv(assembled(bands, offsets, jnp))) ** 2)
    )(on_backend(bands, "jax"))
    with stx.use_backend("torch"):
        leaves = [torch.tensor(band, requires_grad=True) for band in bands]
        values = stx.compute(stx.diagonal(stx.inv(stx.banded(leaves, offsets))), limits=LIMITS)
        gradients = torch.autograd.grad((values**2).sum(), leaves)
        for actual, reference in zip(gradients, expected, strict=True):
            np.testing.assert_allclose(actual, reference, rtol=1e-8, atol=1e-8)


def inverse_band_programs():
    offsets = (-2, -1, 0, 1)

    def entries(bands):
        return stx.compute(stx.diagonal(stx.inv(stx.banded(bands, offsets))), limits=LIMITS)

    def loss(bands):
        return jnp.sum(entries(bands) ** 2)

    return {
        "value": entries,
        "grad": jax.grad(loss),
        "jvp": lambda bands: jax.jvp(entries, (bands,), (bands,)),
        "hvp": lambda bands: jax.jvp(jax.grad(loss), (bands,), (bands,)),
    }


@pytest.mark.parametrize("name", ["value", "grad", "jvp", "hvp"])
def test_work_is_linear_in_the_dimension(name):
    program = inverse_band_programs()[name]
    compiled, written, largest = [], [], []
    with stx.use_backend("jax"):
        for n in (32, 256):
            bands, _ = random_bands(np.random.default_rng(11), n, 2, 1)
            bands = on_backend(bands, "jax")
            compiled.append(jax.jit(program).lower(bands).compile().cost_analysis()["flops"])
            jaxpr = jax.make_jaxpr(program)(bands).jaxpr
            written.append(entries_written(jaxpr))
            largest.append(
                max(np.prod(out.aval.shape) for eq in equations(jaxpr) for out in eq.outvars)
            )
    for small, large in (compiled, written, largest):
        assert 4 < large / small < 9


def nested(equation):
    """The programs an equation runs, such as the body of a scan."""
    for value in jax.tree.leaves(
        list(equation.params.values()), is_leaf=lambda x: hasattr(x, "eqns") or hasattr(x, "jaxpr")
    ):
        if hasattr(value, "eqns") or hasattr(value, "jaxpr"):
            yield getattr(value, "jaxpr", value)


def equations(jaxpr):
    for equation in jaxpr.eqns:
        yield equation
        for inner in nested(equation):
            yield from equations(inner)


def entries_written(jaxpr):
    """Entries written by every operation, with each scan body repeated over its length.

    XLA's own cost analysis may count the body of a loop once.
    """
    total = 0
    for equation in jaxpr.eqns:
        inner = sum(entries_written(j) for j in nested(equation))
        total += inner * equation.params.get("length", 1)
        total += sum(int(np.prod(out.aval.shape)) for out in equation.outvars)
    return total


def test_the_planned_cost_is_linear_and_free_of_column_loops():
    flops = {"value": [], "hvp": []}
    with stx.use_backend("jax"):
        for n in (64, 512):
            bands, offsets = random_bands(np.random.default_rng(12), n, 2, 1)
            a = stx.banded(on_backend(bands, "jax"), offsets)
            plan = stx.plan(stx.diagonal(stx.inv(a)))
            assert column_loops(plan._program) == 0
            assert column_loops(plan._reverse.scalar_program) == 0
            assert all("lu" not in ins.op for ins in plan._reverse.scalar_program.body)
            (work,) = plan.cost().queries.values()
            flops["value"].append(int(work.flops))
            work = plan.cost(derivative="hvp").queries["HVP sweeps (estimate)"]
            flops["hvp"].append(int(work.flops))
    for small, large in flops.values():
        assert 7 < large / small < 9
