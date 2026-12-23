"""One Cholesky factor per frequency answers every query on a block circulant matrix."""

from math import prod

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array
from support.cases import representative_cases

import structax as stx
from structax.families.toeplitz import BlockCirculantRoot
from structax.families.toeplitz.frequency import block_circulant_cholesky
from structax.ir.program import column_loops
from structax.serialization import load_operator, load_plan, save_operator, save_plan
from structax.structures import bccb, block_circulant

PD = stx.positive_definite
NO_DENSE = stx.Limits(max_dense_entries=0)


def spectrum(grid, b, dtype, *, seed=0):
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=(*grid, b, b))
    if dtype is complex:
        noise = noise + 1j * rng.normal(size=noise.shape)
    values = np.fft.fftn(noise, axes=tuple(range(len(grid))))
    return values @ np.conj(np.swapaxes(values, -1, -2)) / prod(grid) + np.eye(b)


def from_spectrum(values, dtype):
    lags = np.fft.ifftn(values, axes=tuple(range(values.ndim - 2)))
    return lags if dtype is complex else lags.real


def kernel(grid, b, dtype, *, seed=0):
    return from_spectrum(spectrum(grid, b, dtype, seed=seed), dtype)


def dense(h):
    grid, b = h.shape[:-2], h.shape[-1]
    points = list(np.ndindex(*grid))
    return np.block(
        [
            [h[tuple((i - j) % n for i, j, n in zip(p, q, grid, strict=True))] for q in points]
            for p in points
        ]
    ).reshape((prod(grid) * b,) * 2)


def check_queries(backend, grid, b, dtype, transposed):
    convert = backend.array
    h = kernel(grid, b, dtype)
    a, matrix = block_circulant(convert(h), PD), dense(h)
    if transposed:
        a, matrix = a.T, matrix.T
    inverse = np.linalg.inv(matrix)
    n = len(matrix)
    rhs = np.random.default_rng(1).normal(size=(n, 2))
    cases = (
        (stx.solve(a, convert(rhs)), inverse @ rhs),
        (stx.solve(a, convert(rhs[:, 0])), inverse @ rhs[:, 0]),
        (stx.logdet(a), np.linalg.slogdet(matrix)[1]),
        (stx.diagonal(stx.inv(a)), np.diag(inverse)),
        (stx.diagonal(stx.inv(a), 1), np.diagonal(inverse, 1)),
        (stx.diagonal(stx.inv(a), -2), np.diagonal(inverse, -2)),
        (stx.trace(stx.inv(a)), np.trace(inverse)),
    )
    for query, expected in cases:
        plan = stx.plan(query, limits=NO_DENSE)
        assert plan.relied_on == ()
        if n > 4:
            # Reading one or two columns of a tiny inverse can cost less.
            assert "block_circulant_root" in plan.explain()
            assert {p for _, p in plan.verified} == {stx.hermitian, PD}
            assert column_loops(plan._program) == 0
        result = plan.results(query)
        assert np.all(to_host_array(result.ok)), (query, result)
        np.testing.assert_allclose(to_host_array(result.value), expected, rtol=1e-11, atol=1e-12)


GRIDS = ((1,), (5,), (2, 3))
AXES = (
    ("grid", GRIDS),
    ("b", (1, 3)),
    ("dtype", (float, complex)),
    ("transposed", (False, True)),
)


@pytest.mark.slow
@pytest.mark.parametrize("transposed", (False, True))
@pytest.mark.parametrize("dtype", (float, complex))
@pytest.mark.parametrize("b", (1, 3))
@pytest.mark.parametrize("grid", GRIDS)
def test_queries(float64_backend, grid, b, dtype, transposed):
    check_queries(float64_backend, grid, b, dtype, transposed)


@pytest.mark.parametrize(*representative_cases(*AXES, count=4))
def test_queries_smoke(float64_backend, grid, b, dtype, transposed):
    check_queries(float64_backend, grid, b, dtype, transposed)


def bundle(a, rhs, key):
    return (
        stx.solve(a, rhs),
        stx.logdet(a),
        stx.sample(a, key),
        stx.sample(stx.inv(a), key),
        stx.diagonal(stx.inv(a)),
        stx.trace(stx.inv(a)),
        stx.apply(a, rhs),
    )


def test_queries_share_one_factor(float64_backend):
    convert = float64_backend.array
    h = kernel((8,), 3, float)
    a = block_circulant(convert(h), PD)
    queries = bundle(a, convert(np.ones(24)), float64_backend.key(0))
    plan = stx.plan(queries, limits=NO_DENSE)
    names = [ins.op for ins in plan._program.body]
    assert names.count("block_circulant_cholesky") == 1
    assert not {
        "toeplitz_grid_solve",
        "toeplitz_grid_values",
        "toeplitz_grid_sample",
        "toeplitz_grid_inverse_diagonal",
    }.intersection(names)
    assert plan.relied_on == ()
    assert all(bool(to_host_array(r.ok)) for r in plan.results(queries))


@pytest.mark.parametrize("dtype", (float, complex))
def test_root_reproduces_the_matrix(float64_backend, dtype):
    convert = float64_backend.array
    h = kernel((2, 3), 2, dtype)
    matrix = dense(h)
    lower, *flags = block_circulant_cholesky(convert(h), grid=(2, 3), orientation="plain")
    assert [bool(to_host_array(flag)) for flag in flags] == [True, False, True]
    root = BlockCirculantRoot(lower, dtype is float)
    assert root.dtype == np.dtype(dtype)
    entries = to_host_array(stx.compute(stx.linalg.dense_entries(root)))
    assert entries.dtype == np.dtype(dtype)
    np.testing.assert_allclose(entries @ entries.conj().T, matrix, rtol=1e-12, atol=1e-13)
    identity = convert(np.eye(12))
    for turned, expected in (
        (root, entries),
        (root.T, entries.T),
        (root.H, entries.conj().T),
        (root.H.T, entries.conj()),
    ):
        np.testing.assert_allclose(to_host_array(turned.matvec(identity)), expected, atol=1e-13)
        np.testing.assert_allclose(
            to_host_array(stx.compute(stx.apply(stx.inv(turned), identity))),
            np.linalg.inv(expected),
            atol=1e-12,
        )
    assert float(to_host_array(root.norm_bound())) >= np.linalg.norm(entries, 2) * (1 - 1e-12)


@pytest.mark.parametrize("dtype", (float, complex))
@pytest.mark.parametrize("inverted", (False, True))
def test_sample_covariance(dtype, inverted):
    h = kernel((4,), 2, dtype)
    matrix = dense(h)
    count = 60_000
    with stx.use_backend("jax"):
        a = block_circulant(jnp.asarray(h), PD)
        subject = stx.inv(a) if inverted else a
        draws = stx.compute(stx.sample(subject, jax.random.key(3), num_samples=count))
    draws = np.asarray(draws)
    expected = np.linalg.inv(matrix) if inverted else matrix
    scale = np.max(np.abs(expected))
    np.testing.assert_allclose(draws @ draws.conj().T / count, expected, atol=0.03 * scale)


def statuses(backend, h):
    convert = backend.array
    a = block_circulant(convert(h), PD)
    queries = bundle(a, convert(np.ones(a.shape[0])), backend.key(1))[:-1]
    codes = []
    for query in queries:
        result = stx.results(query, limits=NO_DENSE)
        code = int(np.max(to_host_array(result.status)))
        if code:
            assert np.isnan(to_host_array(result.value)).all()
        codes.append(code)
    return codes


@pytest.mark.parametrize("scale", (1.0, 1e-12, 1e12))
@pytest.mark.parametrize("dtype", (float, complex))
def test_failures_are_reported(float64_backend, dtype, scale):
    backend = float64_backend
    violated, count = int(stx.Status.VIOLATED), 6
    values = spectrum((6,), 2, dtype)
    h = from_spectrum(values, dtype)
    assert statuses(backend, scale * h) == [0] * count
    for lag, i, j in ((0, 0, 1), (1, 0, 1), (3, 1, 1)):
        skew = h.copy()
        skew[lag, i, j] += 1e-3 if lag != 3 else 1e-3j if dtype is complex else 0.0
        if np.array_equal(skew, h):
            continue
        assert statuses(backend, scale * skew) == [violated] * count
    eigenvalues, basis = np.linalg.eigh(values)

    def with_smallest(value):
        changed = eigenvalues.copy()
        changed[0, 0] = value
        blocks = (basis * changed[..., None, :]) @ np.conj(np.swapaxes(basis, -1, -2))
        return scale * from_spectrum(blocks, dtype)

    assert statuses(backend, with_smallest(-0.1)) == [violated] * count
    for smallest in (0.0, 1e-17, -1e-17, 1e-15):
        assert all(statuses(backend, with_smallest(smallest)))
    assert statuses(backend, with_smallest(1e-8)) == [0] * count
    nonfinite = h.copy()
    nonfinite[0, 0, 0] = np.nan
    assert all(statuses(backend, nonfinite))


@pytest.mark.parametrize("scale", (1e-25, 1e-20, 1.0, 1e18))
def test_conditioning_is_judged_at_every_single_precision_scale(scale):
    """Squares of these entries leave the range of single precision."""
    with stx.use_backend("numpy"):
        for smallest, accepted in ((1e-1, True), (1e-9, False)):
            values = np.broadcast_to(np.diag([1.0, smallest]), (4, 2, 2))
            rotation = np.array([[0.6, -0.8], [0.8, 0.6]])
            h = np.fft.ifft(rotation @ values @ rotation.T, axis=0).real
            a = block_circulant((scale * h).astype(np.float32), PD)
            for status in stx.results((stx.logdet(a), stx.trace(stx.inv(a)))):
                assert (status.status_name == "OK") == accepted, (scale, smallest)


def shifted(convert, lag, dtype, *, scalar=False):
    """A + I for the block circulant A with this block at lag zero and no other lag."""
    lag = np.asarray(lag, dtype)
    h = np.zeros((3, *lag.shape), dtype)
    h[0] = lag
    a = bccb(convert(h[:, 0, 0])) if scalar else block_circulant(convert(h))
    return stx.assume(a + stx.identity(a.shape[0]), PD)


def inverse_queries(a, rhs):
    inverse = stx.inv(a)
    return {
        "logdet": stx.logdet(a),
        "diagonal": stx.diagonal(inverse),
        "lag": stx.diagonal(inverse, 1),
        "trace": stx.trace(inverse),
        "solve": stx.solve(a, rhs),
    }


def assert_refused(a, rhs, verify):
    for name, query in inverse_queries(a, rhs).items():
        result = stx.results(query, verify_residuals=verify)
        assert (to_host_array(result.status) != int(stx.Status.OK)).all(), name
        assert np.isnan(to_host_array(result.value)).all(), name


@pytest.mark.parametrize("verify", (True, False))
@pytest.mark.parametrize("dtype", (float, complex))
@pytest.mark.parametrize("value", (-1.0, -1 + 1e-16, -1 - 2e-16), ids=("zero", "above", "below"))
@pytest.mark.parametrize("b,scalar", ((2, False), (1, False), (1, True)))
def test_a_cancelled_shift_is_refused(float64_backend, b, scalar, value, dtype, verify):
    """What remains of A + I after A cancels I is zero or rounding error, never a spectrum."""
    a = shifted(float64_backend.array, value * np.eye(b), dtype, scalar=scalar)
    assert_refused(a, float64_backend.array(np.ones(3 * b)), verify)


@pytest.mark.parametrize("verify", (True, False))
def test_a_shift_is_judged_by_its_terms(float64_backend, verify):
    """An indefinite or singular shift is refused. One well away from zero is answered."""
    convert, rhs = float64_backend.array, float64_backend.array(np.ones(6))
    for lag in (-1.5 * np.eye(2), np.diag([-1.0, 1.0])):
        assert_refused(shifted(convert, lag, float), rhs, verify)
    a = shifted(convert, -0.5 * np.eye(2), float)
    expected = {"logdet": 6 * np.log(0.5), "diagonal": 2, "lag": 0, "trace": 12, "solve": 2}
    for name, query in inverse_queries(a, rhs).items():
        value = stx.results(query, verify_residuals=verify).value
        np.testing.assert_allclose(to_host_array(value), expected[name], atol=1e-14, rtol=1e-14)


@pytest.mark.parametrize("verify", (True, False))
def test_weighted_and_nested_sums_keep_the_size_of_their_terms(float64_backend, verify):
    """Rounding errors of cancelled terms survive any weights and a later shift."""
    convert, rhs = float64_backend.array, float64_backend.array(np.ones(6))
    h = np.zeros((3, 2, 2))
    h[0] = np.eye(2)
    unit, eye = block_circulant(convert(h)), stx.identity(6)
    for a in (0.1 * unit + 0.2 * unit - 0.3 * eye, (eye - unit) + 1e-17 * eye):
        assert_refused(stx.assume(a, PD), rhs, verify)


def test_small_channel_cannot_hide_skew(float64_backend):
    """Each pair of entries is compared on the scale of its own output channels."""
    h = kernel((4,), 2, float)
    weight = np.array([1e8, 1e-8])
    h = h * weight[:, None] * weight
    # The channels differ in scale by 1e16, so only the Hermitian check is of interest.
    a = np.sqrt(np.diag(h[0]))
    skew = h.copy()
    skew[1, 1, 1] += 1e-3 * a[1] ** 2
    assert set(statuses(float64_backend, skew)) == {int(stx.Status.VIOLATED)}


@pytest.mark.parametrize("dtype", (float, complex))
def test_derivatives(dtype):
    grid, b = (4,), 2
    h = jnp.asarray(kernel(grid, b, dtype))
    tangent = jnp.asarray(kernel(grid, b, dtype, seed=8))
    rng = np.random.default_rng(2)
    n = 8
    full, short = rng.normal(size=n), rng.normal(size=n - 1)

    def symmetric(h):
        reflected = jnp.conj(jnp.swapaxes(jnp.roll(h[::-1], 1, axis=0), -1, -2))
        return (h + reflected) / 2

    def matrix(h):
        return jnp.block([[h[(i - j) % 4] for j in range(4)] for i in range(4)])

    def real_sum(weight, value):
        return jnp.real(jnp.sum(weight * value))

    def noisy(a):
        return a + 0.3 * stx.identity(n)

    cases = {
        "logdet": (stx.logdet, lambda m: jnp.linalg.slogdet(m)[1], 1.0),
        "solve": (
            lambda a: stx.solve(a, jnp.asarray(full)),
            lambda m: jnp.linalg.solve(m, full + 0 * m[0]),
            full,
        ),
        "diagonal": (
            lambda a: stx.diagonal(stx.inv(a)),
            lambda m: jnp.diagonal(jnp.linalg.inv(m)),
            full,
        ),
        "lag": (
            lambda a: stx.diagonal(stx.inv(a), 1),
            lambda m: jnp.diagonal(jnp.linalg.inv(m), 1),
            short,
        ),
        "trace": (lambda a: stx.trace(stx.inv(a)), lambda m: jnp.trace(jnp.linalg.inv(m)), 1.0),
        "noisy trace": (
            lambda a: stx.trace(stx.inv(noisy(a))),
            lambda m: jnp.trace(jnp.linalg.inv(m + 0.3 * jnp.eye(n))),
            1.0,
        ),
        "noisy logdet": (
            lambda a: stx.logdet(noisy(a)),
            lambda m: jnp.linalg.slogdet(m + 0.3 * jnp.eye(n))[1],
            1.0,
        ),
        "noisy diagonal": (
            lambda a: stx.diagonal(stx.inv(noisy(a))),
            lambda m: jnp.diagonal(jnp.linalg.inv(m + 0.3 * jnp.eye(n))),
            full,
        ),
    }
    for name, (query, reference, weight) in cases.items():

        def structured(h, query=query, weight=weight):
            a = block_circulant(symmetric(h), PD)
            return real_sum(weight, stx.compute(query(a), limits=NO_DENSE))

        def expected(h, reference=reference, weight=weight):
            return real_sum(weight, reference(matrix(symmetric(h))))

        actual = jax.jit(jax.grad(structured))(h)
        np.testing.assert_allclose(
            actual, jax.grad(expected)(h), rtol=1e-9, atol=1e-11, err_msg=name
        )
        np.testing.assert_allclose(
            jax.jvp(structured, (h,), (tangent,))[1],
            jax.jvp(expected, (h,), (tangent,))[1],
            rtol=1e-9,
            atol=1e-11,
            err_msg=name,
        )


def test_reverse_mode_has_no_column_loop():
    """The variation of the inverse stays block circulant, so no column is solved alone."""
    with stx.use_backend("jax"):
        a = block_circulant(jnp.asarray(kernel((8,), 3, float)), PD)
        inverse = stx.inv(a)
        for query in (
            stx.logdet(a),
            stx.trace(inverse),
            stx.diagonal(inverse),
            stx.diagonal(inverse, 2),
            stx.logdet(noisy := a + 0.3 * stx.identity(24)),
            stx.diagonal(stx.inv(noisy)),
            stx.trace(stx.inv(noisy)),
        ):
            plan = stx.plan(query, limits=NO_DENSE)
            program = plan._derivative_program("reverse")
            assert column_loops(program) == 0, query
            names = [ins.op for ins in program.body]
            assert names.count("block_circulant_cholesky") <= 1


def test_sample_gradient_is_finite_for_repeated_eigenvalues():
    """A Cholesky factor is smooth where the eigenvectors of a block are not unique."""
    h = jnp.zeros((4, 2, 2)).at[0].set(2.0 * jnp.eye(2))

    def loss(h):
        draw = stx.compute(stx.sample(block_circulant(h, PD), jax.random.key(0)))
        return jnp.sum(draw**2)

    assert np.isfinite(jax.grad(loss)(h)).all()


def test_saved_plan_and_root(float64_backend, tmp_path):
    convert = float64_backend.array

    def query(seed):
        h = kernel((5,), 2, float, seed=seed)
        a = block_circulant(convert(h), PD)
        return (stx.solve(a, convert(np.ones(10))), stx.logdet(a)), dense(h)

    first, _ = query(0)
    path = tmp_path / "block_circulant.plan"
    save_plan(stx.plan(first, limits=NO_DENSE), path)
    second, matrix = query(1)
    solution, value = load_plan(path)(second)
    np.testing.assert_allclose(to_host_array(solution), np.linalg.solve(matrix, np.ones(10)))
    np.testing.assert_allclose(to_host_array(value), np.linalg.slogdet(matrix)[1])
    h = convert(kernel((5,), 2, float))
    lower, *_ = block_circulant_cholesky(h, grid=(5,), orientation="plain")
    root = BlockCirculantRoot(lower, True)
    save_operator(root, tmp_path / "root")
    loaded = load_operator(tmp_path / "root")
    assert loaded.real_valued and loaded.grid == (5,)
    np.testing.assert_array_equal(loaded.factor, to_host_array(lower))
