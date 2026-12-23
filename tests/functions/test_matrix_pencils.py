"""Homogeneous spectra, Schur fast paths and derivatives of matrix pencils."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import linalg

import structax as stx
from structax.backends import by_name
from structax.errors import PlanningError
from structax.serialization import load_plan, save_plan

STRICT = stx.Limits(max_dense_entries=0, max_column_loops=0)
OK, VIOLATED, UNRESOLVED = stx.Status.OK, stx.Status.VIOLATED, stx.Status.UNRESOLVED


def _draw(rng, shape, complex_data):
    x = rng.normal(size=shape)
    return x + 1j * rng.normal(size=shape) if complex_data else x


def _homogeneous(a, b, *, vectors=True):
    query = stx.eigenpairs if vectors else stx.eigvals
    return query(stx.dense(a), metric=stx.dense(b), homogeneous=True)


def _same_spectrum(actual, expected, rtol=1e-9):
    assert actual.shape == expected.shape
    nearest = np.abs(actual[:, None] - expected).argmin(axis=1)
    assert len(set(nearest)) == len(nearest)
    np.testing.assert_allclose(actual, expected[nearest], rtol=rtol)


def _check_pairs(a, b, pairs, v, rtol=1e-11):
    """Check β A v = α B v and the documented normalization on balanced data."""
    (alpha, beta), v = np.asarray(pairs), np.asarray(v)
    a, alpha = a / np.abs(a).max(), alpha / np.abs(a).max()
    b, beta = b / np.abs(b).max(), beta / np.abs(b).max()
    np.testing.assert_allclose((a @ v) * beta, (b @ v) * alpha, atol=rtol)
    np.testing.assert_allclose(np.linalg.norm(v, axis=0), 1, rtol=rtol)
    np.testing.assert_allclose(np.abs(alpha), np.linalg.norm(a @ v, axis=0), atol=rtol)
    np.testing.assert_allclose(np.abs(beta), np.linalg.norm(b @ v, axis=0), atol=rtol)
    finite = np.abs(beta) / np.abs(beta).max() >= np.abs(alpha) / np.abs(alpha).max() / 2
    pivot = np.where(finite, beta, alpha)
    assert np.all(pivot.imag == 0) and np.all(pivot.real > 0)


@pytest.mark.parametrize("complex_data", [False, True])
def test_homogeneous_queries_share_one_decomposition(backend, complex_data):
    rng = np.random.default_rng(1)
    a, b = (_draw(rng, (5, 5), complex_data) for _ in range(2))
    b[:, 0] = 0
    arr = backend.array
    pairs, v = stx.compute(_homogeneous(arr(a), arr(b)), errors="raise")
    _check_pairs(a, b, pairs, v)
    same = stx.compute(stx.linalg.generalized_eigenpairs(stx.dense(arr(a)), stx.dense(arr(b))))
    values = stx.compute(_homogeneous(arr(a), arr(b), vectors=False), errors="raise")
    for other in (same[0], values):
        np.testing.assert_array_equal(np.asarray(other), np.asarray(pairs))
    alpha, beta = np.asarray(pairs)
    # One column of B is zero, so one eigenvalue is infinite and has β = 0 exactly.
    assert np.sum(beta == 0) == 1 and np.all(alpha[beta == 0] != 0)
    reference = linalg.eigvals(a, b)
    _same_spectrum(
        alpha[beta != 0] / beta[beta != 0],
        reference[np.isfinite(reference) & (np.abs(reference) < 1e10)],
    )


def test_omitted_metric_is_the_identity(backend):
    a = np.array([[2.0, 1.0], [0.0, 3.0]])
    op = stx.dense(backend.array(a))
    pairs, v = stx.compute(stx.eigenpairs(op, homogeneous=True), errors="raise")
    _check_pairs(a, np.eye(2), pairs, v)
    np.testing.assert_allclose(np.sort((pairs[0] / pairs[1]).real), [2.0, 3.0])


def test_homogeneous_query_validation():
    a = stx.dense(np.eye(3))
    b = stx.dense(np.eye(2))
    for query in (stx.eigvals, stx.eigenpairs):
        for options in (
            {"k": 1},
            {"which": "smallest"},
            {"method": stx.methods.LOBPCG()},
            {"key": jax.random.key(0)},
        ):
            with pytest.raises(ValueError, match="whole spectrum"):
                query(a, metric=a, homogeneous=True, **options)
        with pytest.raises(ValueError, match="same square shape"):
            query(a, metric=b, homogeneous=True)
        with pytest.raises(TypeError):
            query(a, metric=np.eye(3), homogeneous=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="second matrix"):
        stx.linalg.generalized_schur(a)
    with pytest.raises(TypeError, match="second matrix"):
        stx.linalg.generalized_schur(a, a, metric=a)
    assert stx.linalg.generalized_schur(a, metric=a).operator.b is a  # type: ignore[attr-defined]


@pytest.mark.parametrize("hermitian", [False, True])
def test_metric_eigenvalues_match_eigenpairs(backend, hermitian):
    rng = np.random.default_rng(2)
    k = rng.normal(size=(5, 5))
    k = k + k.T if hermitian else k
    root = rng.normal(size=(5, 5))
    m = root @ root.T + 5 * np.eye(5)
    arr = backend.array
    a = stx.dense(arr(k), *((stx.hermitian,) if hermitian else ()))
    metric = stx.dense(arr(m), stx.positive_definite)
    for count in (None, 2):
        values = stx.compute(stx.eigvals(a, metric=metric, k=count), errors="raise")
        pairs, _ = stx.compute(stx.eigenpairs(a, metric=metric, k=count), errors="raise")
        np.testing.assert_array_equal(np.asarray(values), np.asarray(pairs))
    reference = linalg.eigvals(k, m)
    full = np.asarray(stx.compute(stx.eigvals(a, metric=metric)))
    _same_spectrum(full, reference.real if hermitian else reference)
    assert np.iscomplexobj(full) != hermitian


def test_metric_eigenvalues_by_iteration(backend):
    arr = backend.array
    a = stx.diag(arr(np.arange(1.0, 41.0)), stx.hermitian)
    metric = stx.diag(arr(np.full(40, 2.0)), stx.positive_definite)
    q = stx.eigvals(a, metric=metric, k=2, method=stx.methods.LOBPCG(rtol=1e-8), key=backend.key(0))
    values = stx.compute(q, errors="raise")
    np.testing.assert_allclose(np.asarray(values), [20.0, 19.5], rtol=1e-7)


def _schur(a, b, limits=STRICT):
    q = stx.linalg.generalized_schur(a, metric=b)
    plan = stx.plan(q, limits=limits)
    return plan, tuple(map(np.asarray, plan(q, errors="raise")))


def _check_schur(a, b, parts):
    s, t, q, z = parts
    for original, core in ((a, s), (b, t)):
        np.testing.assert_allclose(
            q @ core @ z.conj().T, original, atol=1e-12 * np.abs(original).max()
        )
        np.testing.assert_array_equal(core, np.triu(core))
    for base in (q, z):
        np.testing.assert_allclose(base.conj().T @ base, np.eye(len(a)), atol=1e-12)
    assert np.all(np.diag(t).imag == 0) and np.all(np.diag(t).real >= 0)


def _operations(plan):
    return {instruction.op for instruction in plan._program.body}


@pytest.mark.parametrize("complex_data", [False, True])
@pytest.mark.parametrize("lower", [False, True])
def test_matching_triangles_need_no_iteration(backend, lower, complex_data):
    rng = np.random.default_rng(3)
    cut = np.tril if lower else np.triu
    a, b = (cut(_draw(rng, (4, 4), complex_data)) for _ in range(2))
    b[1, 1] = 0
    arr = backend.array
    first, second = (stx.triangular(arr(x), lower=lower) for x in (a, b))
    d = np.array([1.0, -2.0, 0.0, 3.0])
    cases = [
        (first, second, a, b),
        (first, stx.diag(arr(d)), a, np.diag(d)),
        (stx.diag(arr(d)), second, np.diag(d), b),
        (first, stx.identity(4, dtype=np.float64), a, np.eye(4)),
    ]
    for x, y, dense_x, dense_y in cases:
        plan, parts = _schur(x, y)
        _check_schur(dense_x, dense_y, parts)
        assert not _operations(plan) & {"qz", "schur"}
        query = stx.eigenpairs(x, metric=y, homogeneous=True)
        plan = stx.plan(query, limits=STRICT)
        assert not _operations(plan) & {"qz", "schur"}
        _check_pairs(dense_x, dense_y, *plan(query, errors="raise"))
    # An adjoint triangle has the opposite orientation.
    flipped = stx.triangular(arr(a.conj().T.copy()), lower=not lower).H
    plan, parts = _schur(flipped, second, stx.Limits())
    _check_schur(a, b, parts)
    assert "qz" not in _operations(plan)


def test_mixed_triangles_use_qz(backend):
    arr = backend.array
    a, b = np.triu(np.arange(1.0, 10.0).reshape(3, 3)), np.tril(np.ones((3, 3)))
    plan, parts = _schur(
        stx.triangular(arr(a), lower=False), stx.triangular(arr(b), lower=True), stx.Limits()
    )
    _check_schur(a, b, parts)
    assert "qz" in _operations(plan)


@pytest.mark.parametrize("complex_data", [False, True])
def test_unitary_metric_uses_one_schur_form(backend, complex_data):
    rng = np.random.default_rng(4)
    a = _draw(rng, (5, 5), complex_data)
    b = np.linalg.qr(_draw(rng, (5, 5), complex_data))[0]
    arr = backend.array
    plan, parts = _schur(stx.dense(arr(a)), stx.dense(arr(b), stx.properties.unitary), stx.Limits())
    _check_schur(a, b, parts)
    np.testing.assert_array_equal(parts[1], np.eye(5))
    assert "qz" not in _operations(plan)
    plan, parts = _schur(stx.dense(arr(a)), stx.identity(5, dtype=a.dtype), stx.Limits())
    _check_schur(a, np.eye(5), parts)
    assert "qz" not in _operations(plan)
    wrong = b.copy()
    wrong[0] *= 1.5
    q = stx.linalg.generalized_schur(
        stx.dense(arr(a)), stx.dense(arr(wrong), stx.properties.unitary)
    )
    result = stx.results(q)
    assert int(result.status) == VIOLATED
    assert all(np.isnan(np.asarray(x)).all() for x in result.value)


def test_formation_limits_are_strict():
    a = stx.linear(lambda x, m: m @ x, (4, 4), np.float64, inputs=(np.eye(4),))
    limited = stx.Limits(max_dense_entries=15)
    for query in (
        stx.linalg.generalized_schur(a, metric=a),
        stx.eigenpairs(a, metric=a, homogeneous=True),
        stx.eigvals(a, metric=a, homogeneous=True),
    ):
        with pytest.raises(PlanningError, match="max_dense_entries is 15"):
            stx.plan(query, limits=limited)


_SINGULAR = {
    "zero pair": (np.diag([1.0, 0.0, 2.0]), np.diag([3.0, 0.0, 1.0])),
    "common kernel": (np.outer([1.0, 2, 3], [1.0, 2, 3]), np.outer([1.0, 0, 1], [1.0, 2, 3])),
    # Neither matrix has a common kernel vector with the other one.
    "kronecker block": (
        np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 0]]),
        np.array([[0, 1.0, 0], [0, 0, 1.0], [0, 0, 0]]),
    ),
    "both zero": (np.zeros((2, 2)), np.zeros((2, 2))),
}


@pytest.mark.parametrize("name", _SINGULAR)
@pytest.mark.parametrize("scale", [(0, 0), (500, -500), (-500, 500)])
def test_singular_pencils_are_unresolved(backend, name, scale):
    rng = np.random.default_rng(5)
    a, b = _SINGULAR[name]
    n = len(a)
    left, right = (np.linalg.qr(rng.normal(size=(n, n)))[0] for _ in range(2))
    for x, y in ((a, b), (left @ a @ right, left @ b @ right)):
        x, y = np.ldexp(x, scale[0]), np.ldexp(y, scale[1])
        for vectors in (False, True):
            result = stx.results(_homogeneous(backend.array(x), backend.array(y), vectors=vectors))
            assert int(result.status) == UNRESOLVED
            parts = result.value if vectors else (result.value,)
            assert all(np.isnan(np.asarray(v)).all() for v in parts)
        if name == "zero pair" and np.array_equal(x, np.diag(np.diag(x))):
            pair = (stx.diag(backend.array(np.diag(v).copy())) for v in (x, y))
            result = stx.results(stx.eigenpairs(next(pair), metric=next(pair), homogeneous=True))
            assert int(result.status) == UNRESOLVED


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("member", [0, 1])
def test_nonfinite_pencils_are_unresolved(backend, bad, member):
    data = [np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[2.0, 1.0], [0.0, 1.0]])]
    data[member][0, 1] = bad
    for vectors in (False, True):
        result = stx.results(_homogeneous(*map(backend.array, data), vectors=vectors))
        assert int(result.status) in (UNRESOLVED, VIOLATED)
        parts = result.value if vectors else (result.value,)
        assert all(np.isnan(np.asarray(v)).all() for v in parts)


def _empty_queries(a, b):
    return {
        "homogeneous values": stx.eigvals(a, metric=b, homogeneous=True),
        "homogeneous pairs": stx.eigenpairs(a, metric=b, homogeneous=True),
        "metric values": stx.eigvals(a, metric=stx.dense(b.matrix, stx.positive_definite)),
        "metric pairs": stx.eigenpairs(a, metric=stx.dense(b.matrix, stx.positive_definite)),
        "schur": stx.linalg.generalized_schur(a, metric=b),
    }


@pytest.mark.parametrize("complex_data", [False, True])
def test_empty_pencils(backend, complex_data):
    dtype = np.complex128 if complex_data else np.float64
    shapes = {
        "homogeneous values": [(2, 0)],
        "homogeneous pairs": [(2, 0), (0, 0)],
        "metric values": [(0,)],
        "metric pairs": [(0,), (0, 0)],
        "schur": [(0, 0)] * 4,
    }
    empty = backend.array(np.zeros((0, 0), dtype))
    for name, query in _empty_queries(stx.dense(empty), stx.dense(empty)).items():
        result = stx.results(query)
        assert int(result.status) == OK, name
        parts = result.value if isinstance(result.value, tuple) else (result.value,)
        assert [tuple(np.shape(x)) for x in parts] == shapes[name], name


def test_empty_pencils_have_empty_derivatives():
    def loss(name):
        def run(x, y):
            value = stx.compute(_empty_queries(stx.dense(x), stx.dense(y))[name])
            return sum(jnp.sum(jnp.abs(v) ** 2) for v in _outputs(value))

        return run

    with jax.enable_x64():
        empty = jnp.zeros((0, 0))
        for name in ("homogeneous values", "homogeneous pairs", "metric values", "metric pairs"):
            for compiled in (False, True):
                grad = jax.grad(loss(name), (0, 1))
                for g in (jax.jit(grad) if compiled else grad)(empty, empty):
                    assert g.shape == (0, 0)
                _, change = jax.jvp(loss(name), (empty, empty), (empty, empty))
                assert np.asarray(change) == 0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("parts", [(1, 1), (1, 0), (0, 1), (-1, 1), (1, -1)])
def test_extreme_independent_scales(backend, dtype, parts):
    power = 60 if dtype is np.float32 else 500
    rng = np.random.default_rng(6)
    complex_dtype = np.result_type(dtype, np.complex64)

    def draw(real, imaginary):
        x = np.empty((4, 4), complex_dtype)
        x.real = np.ldexp(rng.normal(size=(4, 4)), real * power).astype(dtype)
        x.imag = np.ldexp(rng.normal(size=(4, 4)), imaginary * power).astype(dtype)
        return x

    for a, b in ((draw(*parts), draw(0, 0)), (draw(0, 0), draw(*parts)), (draw(*parts),) * 2):
        if a is b:
            b = draw(-parts[0], -parts[1])
        pairs, v = stx.compute(_homogeneous(backend.array(a), backend.array(b)), errors="raise")
        assert np.isfinite(np.asarray(pairs)).all()
        _check_pairs(
            a.astype(complex), b.astype(complex), np.asarray(pairs).astype(complex), v,
            1e-4 if dtype is np.float32 else 1e-11,
        )  # fmt: skip


def _wide(dtype):
    """H and 1 / H, with H² beyond the range of the dtype."""
    big = 2.0 ** (80 if np.finfo(dtype).dtype == np.float32 else 550)
    return big, 1 / big


@pytest.mark.parametrize("verify", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_small_coordinates_survive_a_large_entry(backend, dtype, verify):
    # Scaling by the largest entry H would flush 1 / H to zero, and so (t, 2 t) to (0, 0).
    big, small = _wide(dtype)

    def answer(query):
        result = stx.results(query, verify_residuals=verify)
        assert int(result.status) == OK
        return result.value

    diagonal = stx.diag(backend.array(np.array([big, small], dtype)))
    doubled = stx.diag(backend.array(np.array([big, 2 * small], dtype)))
    pairs, _ = answer(stx.linalg.generalized_eigenpairs(diagonal, doubled))
    np.testing.assert_allclose(np.asarray(pairs), [[big, small], [big, 2 * small]], rtol=1e-6)

    eye = stx.dense(backend.array(np.eye(2, dtype=dtype)))
    wide = stx.dense(backend.array(np.diag(np.array([big, small], dtype))))
    pairs, _ = answer(stx.eigenpairs(eye, metric=wide, homogeneous=True))
    alpha, beta = np.asarray(pairs)
    order = np.argsort(np.abs(beta))
    np.testing.assert_allclose(alpha[order], [1, 1], rtol=1e-6)
    np.testing.assert_allclose(beta[order], [small, big], rtol=1e-6)
    s, t, _, _ = answer(stx.linalg.generalized_schur(eye, metric=wide))
    np.testing.assert_allclose(np.sort(np.abs(np.diag(np.asarray(t)))), [small, big], rtol=1e-6)

    unitary = stx.dense(backend.array(np.eye(2, dtype=dtype)), stx.properties.unitary)
    s, t, _, _ = answer(stx.linalg.generalized_schur(wide, metric=unitary))
    np.testing.assert_allclose(np.sort(np.abs(np.diag(np.asarray(s)))), [small, big], rtol=1e-6)


@pytest.mark.parametrize("corner", [0.0, 1.0])
@pytest.mark.parametrize("verify", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_scaling_makes_no_subnormal_entry(backend, dtype, verify, corner):
    # LAPACK keeps 1 / H normal for these H, but a move of H further down makes it
    # subnormal, which LAPACK flushes to zero.
    big = 2.0 ** (82 if np.finfo(dtype).dtype == np.float32 else 740)
    small = 1 / big

    def answer(query):
        result = stx.results(query, verify_residuals=verify)
        assert int(result.status) == OK
        return result.value

    eye = stx.dense(backend.array(np.eye(2, dtype=dtype)))
    upper = stx.dense(backend.array(np.array([[big, corner], [0, small]], dtype)))
    _, t, _, _ = answer(stx.linalg.generalized_schur(eye, metric=upper))
    np.testing.assert_allclose(np.sort(np.abs(np.diag(np.asarray(t)))), [small, big], rtol=1e-6)
    pairs, _ = answer(stx.eigenpairs(eye, metric=upper, homogeneous=True))
    alpha, beta = np.abs(np.asarray(pairs))
    order = np.argsort(beta)
    np.testing.assert_allclose(alpha[order], [1, 1], rtol=1e-6)
    np.testing.assert_allclose(beta[order], [small, big], rtol=1e-6)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_stored_subnormal_coordinates_are_kept(backend, dtype):
    # XLA flushes a subnormal number in a product, also with ±1, so a real pivot keeps
    # the stored entries or flips their signs.
    big = 2.0 ** (80 if np.finfo(dtype).dtype == np.float32 else 550)
    tiny = np.finfo(dtype).tiny / 2
    a, b = np.array([big, tiny], dtype), np.array([big, 1], dtype)
    for sign in (1, -1):
        pencil = (stx.diag(backend.array(x)) for x in (a, sign * b))
        result = stx.results(stx.linalg.generalized_eigenpairs(*pencil))
        assert int(result.status) == OK
        np.testing.assert_array_equal(np.asarray(result.value[0]), np.stack([sign * a, b]))


_TINY = np.finfo(np.float64).tiny / 2

# Diagonal pencils, stored as dense or not, whose pairs XLA flushes, with the pairs that
# the other libraries give.
_FLUSHED = {
    # A complex pivot turns α = tiny / 2 by a product.
    "complex pivot": (False, [1, _TINY], [1, 1j], [[1, -1j * _TINY], [1, 1]]),
    # A negative subnormal pivot reads as zero, which has the phase one.
    "subnormal pivot": (False, [1, 0], [1, -_TINY], [[1, 0], [1, _TINY]]),
    # The Schur diagonal holds tiny / 2, which the scaling by the images flushes.
    "schur diagonal": (True, [1, _TINY], [1, 1], [[1, _TINY], [1, 1]]),
}


@pytest.mark.parametrize("case", _FLUSHED)
def test_flushed_coordinates_are_refused(backend, case):
    dense, a, b, expected = _FLUSHED[case]

    def member(x):
        x = np.array(x, complex)
        return stx.dense(backend.array(np.diag(x))) if dense else stx.diag(backend.array(x))

    result = stx.results(stx.linalg.generalized_eigenpairs(member(a), member(b)))
    if backend.name == "jax":
        assert int(result.status) != OK
        assert np.isnan(np.asarray(result.value[0])).all()
    else:
        assert int(result.status) == OK
        np.testing.assert_allclose(
            np.asarray(result.value[0]), np.array(expected, complex), rtol=1e-12, atol=0
        )


def test_schur_forms_keep_stored_subnormal_entries(backend):
    # LAPACK only permutes a diagonal pencil, so its Schur form holds the stored entries,
    # also where JAX runs it on a thread that flushes subnormal numbers in a product.
    members = (np.diag(np.array(x, complex)) for x in ([1, _TINY], [1, 1]))
    a, b = (stx.dense(backend.array(x)) for x in members)
    result = stx.results(stx.linalg.generalized_schur(a, metric=b))
    assert int(result.status) == OK
    np.testing.assert_array_equal(np.diag(np.asarray(result.value[0])), [1, _TINY])


@pytest.mark.parametrize("verify", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_small_pencils_keep_stored_subnormal_entries(backend, dtype, verify):
    # The largest entry would move up by one power of two, which flushes tiny / 2 where
    # JAX 0.10 runs the host QZ. The pairs are exact, or refused where XLA flushes them.
    tiny = np.finfo(dtype).tiny / 2
    diagonal = np.array([2.0 ** (-40 if dtype is np.float32 else -459), tiny], dtype)
    a, b = (backend.array(x) for x in (np.diag(diagonal), np.eye(2, dtype=dtype)))
    modes = (False, True) if backend.name == "jax" else (False,)

    def answers(query):
        def run(x, y):
            return stx.results(query(stx.dense(x), metric=stx.dense(y)), verify_residuals=verify)

        for compiled in modes:
            result = (jax.jit(run) if compiled else run)(a, b)
            yield int(result.status), result.value

    for status, (s, *_) in answers(stx.linalg.generalized_schur):
        assert status == OK
        np.testing.assert_array_equal(np.diag(np.asarray(s)), diagonal)
    for status, (pairs, _) in answers(partial(stx.eigenpairs, homogeneous=True)):
        if backend.name == "jax":
            assert status != OK
            assert np.isnan(np.asarray(pairs)).all()
        else:
            assert status == OK
            expected = np.stack((diagonal, np.ones_like(diagonal)))
            np.testing.assert_allclose(np.asarray(pairs), expected, rtol=1e-6, atol=0)


def test_scaling_a_member_scales_its_coordinate(backend):
    rng = np.random.default_rng(7)
    a, b = (rng.normal(size=(4, 4)) for _ in range(2))
    arr = backend.array
    base, v = stx.compute(_homogeneous(arr(a), arr(b)), errors="raise")
    for p, q in ((500, -500), (-500, -500), (-3, 400)):
        pairs, w = stx.compute(_homogeneous(arr(np.ldexp(a, p)), arr(np.ldexp(b, q))))
        np.testing.assert_allclose(np.asarray(pairs[0]) * 2.0**-p, base[0], rtol=1e-11)
        np.testing.assert_allclose(np.asarray(pairs[1]) * 2.0**-q, base[1], rtol=1e-11)
        np.testing.assert_allclose(np.asarray(w), v, atol=1e-11)


# Derivatives


def _metric_query(a, b, *, vectors=True, hermitian=False):
    coefficient = stx.dense(a, *((stx.hermitian,) if hermitian else ()))
    query = stx.eigenpairs if vectors else stx.eigvals
    return query(coefficient, metric=stx.dense(b, stx.positive_definite))


def _outputs(value):
    return value if isinstance(value, tuple) else (value,)


def _jax_jvp(query, inputs, directions, compiled):
    def run(*xs):
        return _outputs(stx.compute(query(*xs)))

    def jvp(xs, ds):
        return jax.jvp(run, xs, ds)

    with jax.enable_x64():
        xs, ds = (tuple(map(jnp.asarray, v)) for v in (inputs, directions))
        value, change = (jax.jit(jvp) if compiled else jvp)(xs, ds)
        return tuple(map(np.asarray, value)), tuple(map(np.asarray, change))


def _jax_vjp(query, inputs, bars, compiled):
    """Gradients of Re ⟨bar, value⟩, as arrays paired with Re ⟨·, ·⟩."""

    def loss(*xs):
        parts = _outputs(stx.compute(query(*xs)))
        return sum(jnp.sum(jnp.real(jnp.conj(w) * x)) for w, x in zip(bars, parts, strict=True))

    with jax.enable_x64():
        grad = jax.grad(loss, argnums=tuple(range(len(inputs))))
        xs = tuple(map(jnp.asarray, inputs))
        return tuple(np.conj(np.asarray(g)) for g in (jax.jit(grad) if compiled else grad)(*xs))


def _torch_vjp(query, inputs, bars):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        xs = tuple(torch.as_tensor(x).requires_grad_() for x in inputs)
        parts = _outputs(stx.compute(query(*xs)))
        loss = sum(
            (torch.as_tensor(w).conj() * x).real.sum() for w, x in zip(bars, parts, strict=True)
        )
        loss.backward()
        return tuple(np.asarray(x.grad.resolve_conj()) for x in xs)


def _difference(query, inputs, directions, step=1e-6):
    """Central differences, with the pairs matched to their order at the center."""
    center = _outputs(stx.compute(query(*inputs), errors="raise"))

    def at(t):
        parts = _outputs(
            stx.compute(
                query(*(x + t * d for x, d in zip(inputs, directions, strict=True))),
                errors="raise",
            )
        )
        size = np.abs(center[0]).max(axis=-1, keepdims=True)
        gap = np.abs((parts[0] / size)[..., None, :] - (center[0] / size)[..., :, None])
        gap = gap if gap.ndim == 2 else gap.max(axis=0)
        order = gap.argmin(axis=1)
        assert len(set(order)) == len(order)
        return tuple(x[..., order] for x in parts)

    return tuple((p - m) / (2 * step) for p, m in zip(at(step), at(-step), strict=True))


def _infinite_pencil(complex_data, rng):
    a, b = (_draw(rng, (4, 4), complex_data) for _ in range(2))
    b[:, 1] = 2 * b[:, 0]
    return a, b


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("vectors", [False, True])
@pytest.mark.parametrize("complex_data", [False, True])
@pytest.mark.parametrize("kind", ["regular", "infinite", "hermitian metric", "metric"])
def test_derivatives_match_differences(kind, complex_data, vectors, compiled):
    rng = np.random.default_rng(8)
    shape = (4, 4)
    a, b = (_draw(rng, shape, complex_data) for _ in range(2))
    directions = [_draw(rng, shape, complex_data) for _ in range(2)]
    if kind == "infinite":
        a, b = _infinite_pencil(complex_data, rng)
    if "metric" in kind:
        b = b @ b.conj().T + 4 * np.eye(4)
        directions[1] = directions[1] + directions[1].conj().T
        if kind == "hermitian metric":
            a, directions[0] = a + a.conj().T, directions[0] + directions[0].conj().T
        elif not complex_data:
            # Distinct magnitudes keep the order, so use a real spectrum.
            a = b @ (np.diag([4.0, -3.0, 2.0, 1.0]) + np.triu(a, 1) / 2)

        def query(x, y):
            return _metric_query(x, y, vectors=vectors, hermitian=kind == "hermitian metric")
    else:

        def query(x, y):
            return _homogeneous(x, y, vectors=vectors)

    expected = _difference(query, (a, b), directions)
    value, change = _jax_jvp(query, (a, b), directions, compiled)
    if kind == "infinite":
        assert np.sum(np.abs(value[0][1]) < 1e-12) == 1
    for actual, reference in zip(change, expected, strict=True):
        np.testing.assert_allclose(actual, reference, rtol=1e-6, atol=1e-6)
    bars = tuple(_draw(rng, x.shape, np.iscomplexobj(x)) for x in value)
    paired = sum(np.vdot(w, dx).real for w, dx in zip(bars, change, strict=True))
    grads = [_jax_vjp(query, (a, b), bars, compiled)]
    if not compiled:
        grads.append(_torch_vjp(query, (a, b), bars))
    for grad in grads:
        total = sum(np.vdot(g, d).real for g, d in zip(grad, directions, strict=True))
        np.testing.assert_allclose(total, paired, rtol=1e-9)


def _jordan(complex_data=False):
    return np.array([[2.0, 1.0], [0.0, 2.0]], complex if complex_data else float), np.eye(2)


# Every entry has an answer without a derivative, or no answer at all.
_NOT_DIFFERENTIABLE = {
    "zero pair": (np.diag([1.0, 0.0]), np.diag([1.0, 0.0])),
    "common kernel": _SINGULAR["common kernel"],
    "repeated": (np.diag([2.0, 2.0, 1.0]), np.diag([1.0, 1.0, 3.0])),
    "repeated infinite": (np.diag([2.0, 1.0, 1.0]), np.diag([0.0, 0.0, 3.0])),
    "defective": _jordan(),
    "nan": (np.array([[1.0, np.nan], [0.0, 2.0]]), np.eye(2)),
    "inf": (np.eye(2), np.array([[1.0, np.inf], [0.0, 2.0]])),
}


@pytest.mark.parametrize("vectors", [False, True])
@pytest.mark.parametrize("name", _NOT_DIFFERENTIABLE)
def test_failed_pencils_have_nan_derivatives(name, vectors):
    a, b = _NOT_DIFFERENTIABLE[name]
    n = len(a)
    inputs, directions = (a, b), (np.ones((n, n)), np.eye(n))

    def query(x, y):
        return _homogeneous(x, y, vectors=vectors)

    for compiled in (False, True):
        value, change = _jax_jvp(query, inputs, directions, compiled)
        assert all(np.isnan(x).all() for x in change)
        bars = tuple(np.ones_like(x) for x in value)
        assert all(np.isnan(g).all() for g in _jax_vjp(query, inputs, bars, compiled))
    assert all(np.isnan(g).all() for g in _torch_vjp(query, inputs, bars))


@pytest.mark.parametrize("vectors", [False, True])
@pytest.mark.parametrize("hermitian", [False, True])
@pytest.mark.parametrize("case", ["repeated", "indefinite metric", "nan", "opposite"])
def test_failed_metric_spectra_have_nan_derivatives(case, hermitian, vectors):
    a, b = np.diag([1.0, 3.0, 5.0]), np.diag([1.0, 2.0, 4.0])
    if case == "repeated":
        a[0, 0] = 1.5
    elif case == "indefinite metric":
        b[2, 2] = -4.0
    elif case == "nan":
        a[0, 0] = np.nan
    else:
        # Magnitude ties leave a Hermitian spectrum ordered, but not a general one.
        a[0, 0] = -1.5
    directions = (np.diag([1.0, 2.0, -1.0]), np.eye(3))

    def query(x, y):
        return _metric_query(x, y, vectors=vectors, hermitian=hermitian)

    fails = case != "opposite" or not hermitian
    for compiled in (False, True):
        value, change = _jax_jvp(query, (a, b), directions, compiled)
        bars = tuple(np.ones_like(x) for x in value)
        for x in (*change, *_jax_vjp(query, (a, b), bars, compiled)):
            assert np.isnan(x).all() if fails else np.isfinite(x).all()
    for x in _torch_vjp(query, (a, b), bars):
        assert np.isnan(x).all() if fails else np.isfinite(x).all()


def _differentiable_case(kind, complex_data, vectors):
    """The query, inputs, directions and generator of one pencil with a derivative."""
    rng = np.random.default_rng(8)
    shape = (4, 4)
    a, b = (_draw(rng, shape, complex_data) for _ in range(2))
    directions = [_draw(rng, shape, complex_data) for _ in range(2)]
    if kind == "infinite":
        a, b = _infinite_pencil(complex_data, rng)
    if "metric" in kind:
        b = b @ b.conj().T + 4 * np.eye(4)
        directions[1] = directions[1] + directions[1].conj().T
        if kind == "hermitian metric":
            a, directions[0] = a + a.conj().T, directions[0] + directions[0].conj().T
        elif not complex_data:
            a = b @ (np.diag([4.0, -3.0, 2.0, 1.0]) + np.triu(a, 1) / 2)

        def query(x, y):
            return _metric_query(x, y, vectors=vectors, hermitian=kind == "hermitian metric")
    else:

        def query(x, y):
            return _homogeneous(x, y, vectors=vectors)

    return query, (a, b), tuple(directions), rng


@pytest.mark.parametrize("library", ["jax", "torch"])
@pytest.mark.parametrize("vectors", [False, True])
@pytest.mark.parametrize("complex_data", [False, True])
@pytest.mark.parametrize("kind", ["regular", "infinite", "hermitian metric", "metric"])
def test_gradients_pair_with_differences(kind, complex_data, vectors, library):
    # Every library pairs its gradient with central differences, without the others.
    if library == "torch":
        pytest.importorskip("torch")
    query, inputs, directions, rng = _differentiable_case(kind, complex_data, vectors)
    expected = _difference(query, inputs, directions)
    bars = tuple(_draw(rng, x.shape, np.iscomplexobj(x)) for x in expected)
    paired = sum(np.vdot(w, dx).real for w, dx in zip(bars, expected, strict=True))
    if library == "torch":
        grads = [_torch_vjp(query, inputs, bars)]
    else:
        grads = []
        for compiled in (False, True):
            _, change = _jax_jvp(query, inputs, directions, compiled)
            for actual, reference in zip(change, expected, strict=True):
                np.testing.assert_allclose(actual, reference, rtol=1e-6, atol=1e-6)
            grads.append(_jax_vjp(query, inputs, bars, compiled))
    assert len(grads) == (1 if library == "torch" else 2)
    for grad in grads:
        total = sum(np.vdot(g, d).real for g, d in zip(grad, directions, strict=True))
        np.testing.assert_allclose(total, paired, rtol=1e-6, atol=1e-6)


def _derivative_count(library, vectors):
    """Two gradients, or per mode one tangent for each output and two gradients."""
    return 2 if library == "torch" else 2 * ((2 if vectors else 1) + 2)


def _all_derivatives(library, query, inputs, directions):
    """Every tangent and gradient of one library, with ones as the cotangents."""
    bars = tuple(np.ones_like(x) for x in _outputs(stx.compute(query(*inputs))))
    if library == "torch":
        return _torch_vjp(query, inputs, bars)
    return tuple(
        x
        for compiled in (False, True)
        for x in (
            *_jax_jvp(query, inputs, directions, compiled)[1],
            *_jax_vjp(query, inputs, bars, compiled),
        )
    )


@pytest.mark.parametrize("library", ["jax", "torch"])
@pytest.mark.parametrize("vectors", [False, True])
@pytest.mark.parametrize("name", _NOT_DIFFERENTIABLE)
def test_failed_pencils_have_nan_gradients(name, vectors, library):
    if library == "torch":
        pytest.importorskip("torch")
    a, b = _NOT_DIFFERENTIABLE[name]
    n = len(a)

    def query(x, y):
        return _homogeneous(x, y, vectors=vectors)

    derivatives = _all_derivatives(library, query, (a, b), (np.ones((n, n)), np.eye(n)))
    assert len(derivatives) == _derivative_count(library, vectors)
    for x in derivatives:
        assert np.isnan(x).all()


@pytest.mark.parametrize("library", ["jax", "torch"])
@pytest.mark.parametrize("vectors", [False, True])
@pytest.mark.parametrize("hermitian", [False, True])
@pytest.mark.parametrize("case", ["repeated", "indefinite metric", "nan", "opposite"])
def test_failed_metric_spectra_have_nan_gradients(case, hermitian, vectors, library):
    if library == "torch":
        pytest.importorskip("torch")
    a, b = np.diag([1.0, 3.0, 5.0]), np.diag([1.0, 2.0, 4.0])
    if case == "repeated":
        a[0, 0] = 1.5
    elif case == "indefinite metric":
        b[2, 2] = -4.0
    elif case == "nan":
        a[0, 0] = np.nan
    else:
        # Magnitude ties leave a Hermitian spectrum ordered, but not a general one.
        a[0, 0] = -1.5

    def query(x, y):
        return _metric_query(x, y, vectors=vectors, hermitian=hermitian)

    directions = (np.diag([1.0, 2.0, -1.0]), np.eye(3))
    expected = np.isfinite if case == "opposite" and hermitian else np.isnan
    derivatives = _all_derivatives(library, query, (a, b), directions)
    assert len(derivatives) == _derivative_count(library, vectors)
    for x in derivatives:
        assert expected(x).all()


@pytest.mark.parametrize("library", ["jax", "torch"])
@pytest.mark.parametrize("vectors", [False, True])
@pytest.mark.parametrize("complex_data", [False, True])
def test_pairs_without_a_largest_coordinate_have_nan_derivatives(complex_data, vectors, library):
    # With B = [[b]], the pair is (2, b) for b > 0 and (−2, −b) for b < 0. At b = 0 every β
    # vanishes, and the sign or phase of α jumps with the direction of the change.
    if library == "torch":
        pytest.importorskip("torch")
    dtype = complex if complex_data else float
    directions = (np.zeros((1, 1), dtype), np.ones((1, 1), dtype))

    def query(x, y):
        return _homogeneous(x, y, vectors=vectors)

    for b, fails in ((0.0, True), (0.5, False), (-0.5, False)):
        inputs = (np.full((1, 1), 2.0, dtype), np.full((1, 1), b, dtype))
        value, _ = _jax_jvp(query, inputs, directions, False)
        bars = tuple(np.ones_like(x) for x in value)
        if library == "torch":
            changes = _torch_vjp(query, inputs, bars)
        else:
            changes = tuple(
                x
                for compiled in (False, True)
                for x in (
                    *_jax_jvp(query, inputs, directions, compiled)[1],
                    *_jax_vjp(query, inputs, bars, compiled),
                )
            )
        for x in changes:
            assert np.isnan(x).all() if fails else np.isfinite(x).all()


@pytest.mark.parametrize("library", ["jax", "torch"])
def test_metric_eigenvalues_need_a_gap_above_the_metric_rounding(library):
    # Unit M-norm makes the second eigenvector 10⁶ long, so rounding of size 10⁻¹⁶ moves
    # its eigenvalue by 10⁻⁴, and the gap of 10⁻⁸ is noise. The eigenpairs refuse too.
    if library == "torch":
        pytest.importorskip("torch")
    q = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2)
    k = q @ np.diag([1.0, (1 + 1e-8) * 1e-12]) @ q.T
    m = q @ np.diag([1.0, 1e-12]) @ q.T

    def values(x, y):
        return _metric_query(x, y, vectors=False, hermitian=True)

    def pairs(x, y):
        return _metric_query(x, y, vectors=True, hermitian=True)

    for query in (values, pairs):
        value, _ = _jax_jvp(query, (k, m), (np.eye(2), np.zeros((2, 2))), False)
        bars = tuple(np.ones_like(x) for x in value)
        if library == "torch":
            changes = _torch_vjp(query, (k, m), bars)
        else:
            changes = (
                *_jax_jvp(query, (k, m), (np.eye(2), np.zeros((2, 2))), False)[1],
                *_jax_vjp(query, (k, m), bars, False),
                *_jax_vjp(query, (k, m), bars, True),
            )
        assert all(np.isnan(x).all() for x in changes)


def test_batched_lanes_fail_separately():
    rng = np.random.default_rng(9)
    good = [tuple(rng.normal(size=(3, 3)) for _ in range(2)) for _ in range(2)]
    bad = [
        _NOT_DIFFERENTIABLE["common kernel"],
        _NOT_DIFFERENTIABLE["repeated"],
        (np.full((3, 3), np.nan), np.eye(3)),
    ]
    lanes = [good[0], *bad, good[1]]
    a, b = (np.stack([lane[i] for lane in lanes]) for i in range(2))
    da, db = (rng.normal(size=a.shape) for _ in range(2))

    def run(x, y):
        result = stx.results(_homogeneous(x, y))
        return result.value, result.status

    def jvp(x, y, dx, dy):
        return jax.jvp(lambda *xs: run(*xs)[0], (x, y), (dx, dy))[1]

    def grad(x, y):
        def loss(*xs):
            return sum(jnp.sum(jnp.abs(v[0]) ** 2) + jnp.sum(v.real) for v in run(*xs)[0])

        return jax.grad(loss, (0, 1))(x, y)

    with jax.enable_x64():
        (pairs, v), status = jax.jit(jax.vmap(run))(a, b)
        np.testing.assert_array_equal(status, [OK, UNRESOLVED, OK, UNRESOLVED, OK])
        answered = np.asarray(status) == OK
        changes = (*jax.jit(jax.vmap(jvp))(a, b, da, db), *jax.jit(jax.vmap(grad))(a, b))
        for lane in range(len(lanes)):
            for x in (pairs, v):
                assert (np.isfinite if answered[lane] else np.isnan)(np.asarray(x[lane])).all()
            single = (*jvp(a[lane], b[lane], da[lane], db[lane]), *grad(a[lane], b[lane]))
            for x, expected in zip(changes, single, strict=True):
                np.testing.assert_allclose(x[lane], expected, rtol=1e-9, atol=1e-11)
                finite = lane in (0, len(lanes) - 1)
                assert (np.isfinite if finite else np.isnan)(np.asarray(x[lane])).all()


@pytest.mark.parametrize("scale", [(500, -500), (-500, 500), (500, 500), (-500, -500)])
def test_derivatives_follow_independent_scales(scale):
    rng = np.random.default_rng(10)
    a, b, da, db = (_draw(rng, (4, 4), True) for _ in range(4))
    p, q = (2.0**s for s in scale)
    _, (pairs, v) = _jax_jvp(_homogeneous, (a, b), (da, db), True)
    _, (scaled, w) = _jax_jvp(_homogeneous, (a * p, b * q), (da * p, db * q), True)
    np.testing.assert_allclose(scaled[0] / p, pairs[0], rtol=1e-9)
    np.testing.assert_allclose(scaled[1] / q, pairs[1], rtol=1e-9)
    np.testing.assert_allclose(w, v, rtol=1e-9)


def test_derivative_at_the_phase_switch():
    # The second pair has |β| / max |β| = ½ |α| / max |α|, where its real coordinate changes.
    a, b = np.diag([1.0, 2.0]), np.diag([2.0, 2.0])
    b[0, 0], b[1, 1] = 2.0, 1.0
    inputs = (a, b)
    real = (np.array([[0.1, 0.2], [0.3, -0.4]]), np.array([[0.5, 0.0], [0.1, 0.2]]))
    value, change = _jax_jvp(_homogeneous, inputs, real, False)
    expected = _difference(_homogeneous, inputs, real)
    for actual, reference in zip(change, expected, strict=True):
        np.testing.assert_allclose(actual, reference, atol=1e-8)
    # A complex perturbation turns the pair, so each side has its own derivative.
    complex_inputs = tuple(x.astype(complex) for x in inputs)
    _, change = _jax_jvp(_homogeneous, complex_inputs, tuple(x * (1 + 1j) for x in real), False)
    assert all(np.isnan(x).all() for x in change)


def test_structured_members_receive_structured_gradients():
    d = np.array([3.0, 1.0, 2.0])
    a = np.array([[1.0, 0.2, 0.0], [0.1, -2.0, 0.3], [0.5, 0.0, 4.0]])

    def query(x, y):
        return stx.eigvals(stx.dense(x), metric=stx.diag(y), homogeneous=True)

    def query_triangular(x, y):
        return stx.eigenpairs(stx.triangular(x, lower=True), metric=stx.diag(y), homogeneous=True)

    for build, first in ((query, a), (query_triangular, np.tril(a))):
        directions = (np.tril(np.ones((3, 3))), np.array([1.0, -1.0, 0.5]))
        value, change = _jax_jvp(build, (first, d), directions, True)
        for actual, reference in zip(
            change, _difference(build, (first, d), directions), strict=True
        ):
            np.testing.assert_allclose(actual, reference, rtol=1e-6, atol=1e-7)
        bars = tuple(np.ones_like(x) for x in value)
        grads = _jax_vjp(build, (first, d), bars, True)
        paired = sum(np.vdot(w, x).real for w, x in zip(bars, change, strict=True))
        total = sum(np.vdot(g, x).real for g, x in zip(grads, directions, strict=True))
        np.testing.assert_allclose(total, paired, rtol=1e-9)


def test_no_derivative_of_the_schur_factors_or_partial_spectra():
    a, b = np.diag([1.0, 2.0, 3.0]) + 0.1, np.eye(3)
    pencil = stx.dense(jnp.asarray(b), stx.positive_definite)
    for query in (
        lambda x: stx.linalg.generalized_schur(stx.dense(x), stx.dense(jnp.asarray(b))),
        lambda x: stx.eigvals(stx.dense(x), metric=pencil, k=1),
    ):
        with pytest.raises(stx.Unsupported):
            jax.jvp(lambda x: stx.compute(query(x)), (jnp.asarray(a),), (jnp.asarray(b),))


# Plans


@pytest.mark.parametrize(
    "build",
    [
        lambda a, b: _homogeneous(a, b),
        lambda a, b: _homogeneous(a, b, vectors=False),
        lambda a, b: _metric_query(a, b, vectors=False),
        lambda a, b: stx.linalg.generalized_schur(stx.dense(a), metric=stx.dense(b)),
        lambda a, b: stx.linalg.generalized_schur(
            stx.dense(a), metric=stx.identity(3, dtype=b.dtype)
        ),
        lambda a, b: stx.linalg.generalized_schur(
            stx.triangular(a, lower=True), metric=stx.triangular(b, lower=True)
        ),
    ],
    ids=["eigenpairs", "eigvals", "metric eigvals", "qz", "unitary metric", "triangular"],
)
def test_saved_plans_answer_new_pencils(backend, build, tmp_path):
    rng = np.random.default_rng(11)

    def data():
        a, b = rng.normal(size=(3, 3)), np.diag(rng.uniform(1, 2, 3))
        return backend.array(np.tril(a)), backend.array(b)

    plan = stx.plan(build(*data()))
    path = tmp_path / "pencil.json"
    save_plan(plan, path)
    restored = load_plan(path)
    query = build(*data())
    for x, y in zip(_outputs(restored(query, errors="raise")), _outputs(plan(query)), strict=True):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


@pytest.mark.parametrize("library", ["jax", "torch"])
def test_qz_is_a_host_callback_on_the_cpu(library):
    if library == "torch":
        pytest.importorskip("torch")
    table = stx.api.default_rules.bind(by_name(library)).table
    for name in ("qz", "pencil_vectors"):
        assert by_name(library).native_capability(name).kind == "callback"
        assert table.supports(name, device="cpu")
        assert table.supports(name, device="cuda") is False
        assert "device 'cuda'" in table.refusal(name, device="cuda")
        # JAX calls the host from a compiled program. PyTorch only calls it eagerly.
        assert table.supports(name, mode="compiled", device="cpu") is (library == "jax")


def test_torch_transforms_keep_the_host_call_eager():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(12)
    a, b, da, db = (rng.normal(size=(3, 3)) for _ in range(4))

    def query(x, y):
        return _homogeneous(x, y, vectors=False)

    def run(x, y):
        return stx.compute(query(x, y))

    (expected,), (change,) = _jax_jvp(query, (a, b), (da, db), False)
    with stx.use_backend("torch"):
        xs, ds = (tuple(map(torch.as_tensor, v)) for v in ((a, b), (da, db)))
        value, tangent = torch.func.jvp(run, xs, ds)
        stacked = torch.func.vmap(run)(*(torch.stack((x, 2 * x)) for x in xs))
    np.testing.assert_allclose(value, expected, rtol=1e-12)
    np.testing.assert_allclose(tangent, change, rtol=1e-10)
    np.testing.assert_allclose(stacked, np.stack((expected, 2 * expected)), rtol=1e-12)


def test_derivative_work_is_cubic():
    """Every eigenvector shares one inverse, so doubling n multiplies the work by about 8."""

    def work(n):
        a = jax.ShapeDtypeStruct((n, n), np.float64)

        def loss(x, y):
            return sum(jnp.sum(jnp.abs(v)) for v in stx.compute(_homogeneous(x, y)))

        with jax.enable_x64():
            lowered = jax.jit(jax.grad(loss, (0, 1))).lower(a, a)
            return lowered.compile().cost_analysis()["flops"]  # type: ignore[index]

    assert work(128) / work(64) < 9


def _blocks(kind, n, rng, complex_data):
    """A pencil with one defective or repeated eigenvalue in a general basis."""
    values, unit = np.diag(np.arange(1.0, n + 1)), np.eye(n)
    size = 3 if kind.endswith("3") else 2
    repeated = 0.0 if "infinite" in kind else 2.0
    for i in range(size):
        values[i, i] = repeated
        if i + 1 < size and "semisimple" not in kind:
            values[i, i + 1] = 1.0
    left, right = (_draw(rng, (n, n), complex_data) for _ in range(2))
    a, b = left @ values @ right, left @ unit @ right
    return (b, a) if "infinite" in kind else (a, b)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "kind", ["defective2", "defective3", "infinite2", "infinite3", "semisimple"]
)
def test_rounding_does_not_separate_repeated_eigenvalues(kind, dtype):
    rng = np.random.default_rng(13)
    for n in (3, 4, 12):
        for complex_data in (False, True):
            for _ in range(3):
                inputs = _blocks(kind, n, rng, complex_data)
                inputs = tuple(
                    x.astype(
                        np.result_type(dtype, x.dtype)
                        if dtype is np.float64
                        else (np.complex64 if complex_data else dtype)
                    )
                    for x in inputs
                )
                _, change = _jax_jvp(_homogeneous, inputs, inputs[::-1], True)
                assert all(np.isnan(x).all() for x in change)


def test_nilpotent_metric_spectrum_has_no_derivative():
    rng = np.random.default_rng(14)
    basis = rng.normal(size=(3, 3))
    root = rng.normal(size=(3, 3)) + 3 * np.eye(3)
    # Every eigenvalue is zero, so the computed ones are rounding of any relative size.
    a = root @ basis @ np.diag([1.0, 1.0], 1) @ np.linalg.inv(basis) @ root.T
    for vectors in (False, True):
        _, change = _jax_jvp(
            lambda x, y: _metric_query(x, y, vectors=vectors),
            (a, root @ root.T),
            (np.eye(3), np.eye(3)),
            True,
        )
        assert all(np.isnan(x).all() for x in change)


@pytest.mark.parametrize("n", [100, 200])
def test_large_single_precision_pencils_are_regular(n):
    rng = np.random.default_rng(15)
    a, b = (rng.normal(size=(n, n)).astype(np.float32) for _ in range(2))
    pairs, v = stx.compute(_homogeneous(a, b), errors="raise")
    _check_pairs(a, b, pairs, v, 1e-3)
    singular = a @ np.diag(np.r_[np.ones(n - 1), 0]).astype(np.float32)
    status = stx.results(_homogeneous(singular, b @ singular)).status
    assert int(status) == UNRESOLVED
