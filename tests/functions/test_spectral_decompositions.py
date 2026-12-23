"""Spectral bases, matrix-free methods and their derivative contracts."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases

import structax as stx
from structax import eigenpairs, singular_triplets
from structax.methods import Arnoldi

RULES = stx.api.default_rules

MATRIX_FREE = stx.Limits(max_dense_entries=0)


def test_hermitian_eigenpairs(autodiff_backend):
    array = autodiff_backend.array
    matrix = np.array([[2, 1j, 0], [-1j, -3, 2], [0, 2, 4]], dtype=np.complex128)
    a = stx.dense(array(matrix), stx.hermitian)
    expected = np.linalg.eigvalsh(matrix)
    vals, vecs = map(np.asarray, stx.compute(eigenpairs(a), errors="raise"))
    np.testing.assert_allclose(vals, expected, atol=1e-13)
    np.testing.assert_allclose(matrix @ vecs, vecs * vals, atol=1e-13)
    np.testing.assert_allclose(vecs.conj().T @ vecs, np.eye(3), atol=1e-13)
    for which, wanted in (("smallest", expected[:2]), ("largest", expected[::-1][:2])):
        values, vectors = stx.compute(eigenpairs(a, k=2, which=which), errors="raise")
        np.testing.assert_allclose(values, wanted, atol=1e-13)
        np.testing.assert_allclose(matrix @ np.asarray(vectors), vectors * values, atol=1e-13)


@pytest.mark.slow
@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_real_hermitian_circulant_uses_a_real_basis(autodiff_backend, dtype):
    array = autodiff_backend.array
    column = np.array([3.0, 1.0, 0.5, 1.0], dtype=dtype)
    matrix = column[(np.arange(4)[:, None] - np.arange(4)) % 4]
    a = stx.circulant(array(column), stx.hermitian)
    values, vectors = map(
        np.asarray, stx.compute(eigenpairs(a), limits=MATRIX_FREE, errors="raise")
    )
    assert vectors.dtype == np.dtype(dtype)
    atol = 20 * np.finfo(dtype).eps
    np.testing.assert_allclose(matrix @ vectors, vectors * values, atol=atol)
    np.testing.assert_allclose(vectors.T @ vectors, np.eye(4), atol=atol)


@pytest.mark.slow
@pytest.mark.parametrize("kind", ("real", "complex", "transposed", "lower"))
def test_general_eigenpairs(autodiff_backend, kind):
    array = autodiff_backend.array
    if kind in ("real", "transposed"):
        matrix = np.array(
            [
                [1.0, -4.0, 1.0, 2.0],
                [1.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, -2.0, 3.0],
                [0.0, 0.0, 0.0, 2.0],
            ]
        )
        op = stx.dense(array(matrix))
        if kind == "transposed":
            matrix, op = matrix.T, op.T
        expected = [1 + 2j, 1 - 2j, 2, -2]
    elif kind == "lower":
        matrix = np.array([[3.0, 0.0], [1.0, 2.0]])
        op = stx.triangular(array(matrix))
        expected = [3, 2]
    else:
        matrix = np.array([[2j, 1, 3j], [0, -3j, 1j], [0, 0, -1]])
        op = stx.dense(array(matrix))
        expected = [-3j, 2j, -1]
    vals, vecs = map(np.asarray, stx.compute(eigenpairs(op), errors="raise"))
    np.testing.assert_allclose(vals, expected, atol=2e-13)
    np.testing.assert_allclose(matrix @ vecs, vecs * vals, atol=2e-13)
    np.testing.assert_allclose(np.linalg.norm(vecs, axis=0), 1, atol=2e-13)


def test_normal_eigenpairs(autodiff_backend):
    array = autodiff_backend.array
    matrix = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.5]])
    query = eigenpairs(stx.dense(array(matrix), stx.properties.normal))
    values, vectors = map(np.asarray, stx.compute(query, errors="raise"))
    np.testing.assert_allclose(values, [1j, -1j, 0.5], atol=1e-13)
    np.testing.assert_allclose(matrix @ vectors, vectors * values, atol=1e-13)
    np.testing.assert_allclose(vectors.conj().T @ vectors, np.eye(3), atol=1e-13)


def test_dense_violations_and_defective_eigenpairs(autodiff_backend):
    array = autodiff_backend.array
    jordan = array(np.array([[2.0, 1.0], [0.0, 2.0]]))
    for promise in (None, stx.hermitian, stx.properties.normal):
        op = stx.dense(jordan, *(() if promise is None else (promise,)))
        answer = stx.results(eigenpairs(op))
        assert int(answer.status) == (
            stx.Status.UNRESOLVED if promise is None else stx.Status.VIOLATED
        )
        assert all(np.isnan(part).all() for part in map(np.asarray, answer.value))


@pytest.mark.parametrize("shape", ((6, 4), (4, 6), (4, 4), (0, 4)))
def test_dense_svd(autodiff_backend, shape):
    array = autodiff_backend.array
    rng = np.random.default_rng(2)
    matrix = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    a = stx.dense(array(matrix))
    u, s, v = map(np.asarray, stx.compute(singular_triplets(a), errors="raise"))
    np.testing.assert_allclose(s, np.linalg.svd(matrix, compute_uv=False), atol=1e-13)
    np.testing.assert_allclose((u * s) @ v.conj().T, matrix, atol=1e-13)
    np.testing.assert_allclose(matrix.conj().T @ u, v * s, atol=1e-13)
    np.testing.assert_allclose(u.conj().T @ u, np.eye(len(s)), atol=1e-13)
    np.testing.assert_allclose(v.conj().T @ v, np.eye(len(s)), atol=1e-13)


@pytest.mark.slow
@pytest.mark.parametrize("which", ("smallest", "largest"))
@pytest.mark.parametrize("method", ("lanczos", "lobpcg", "nystrom"))
def test_hermitian_ritz_vectors(autodiff_backend, which, method):
    array, key = autodiff_backend.array, autodiff_backend.key
    spectrum = np.arange(1.0, 13.0)
    if method == "lanczos":
        method = stx.methods.Lanczos()
    elif method == "lobpcg":
        method = stx.methods.LOBPCG()
    else:
        method = stx.methods.LOBPCG(preconditioner=stx.preconditioning.Nystrom(3, key=key(4)))
    a = stx.diag(array(spectrum), stx.positive_definite)
    query = eigenpairs(a, k=2, method=method, which=which, key=key(3))
    result = stx.results(query, limits=MATRIX_FREE)
    values, vectors = map(np.asarray, result.unwrap())
    expected = spectrum[:2] if which == "smallest" else spectrum[::-1][:2]
    np.testing.assert_allclose(values, expected, atol=1e-7)
    np.testing.assert_allclose(spectrum[:, None] * vectors, vectors * values, atol=1e-7)
    np.testing.assert_allclose(vectors.conj().T @ vectors, np.eye(2), atol=1e-8)


@pytest.mark.slow
@pytest.mark.parametrize(
    "method", (stx.methods.Lanczos(max_iterations=2), stx.methods.LOBPCG(max_iterations=1))
)
def test_hermitian_ritz_nonconvergence(autodiff_backend, method):
    array, key = autodiff_backend.array, autodiff_backend.key
    a = stx.diag(array(np.arange(1.0, 11.0)))
    result = stx.results(eigenpairs(a, k=1, method=method, key=key(3)), limits=MATRIX_FREE)
    assert int(result.status) == stx.Status.NOT_CONVERGED
    assert all(np.isnan(part).all() for part in map(np.asarray, result.value))


def test_arnoldi_single_cycle_conjugate_pairs(autodiff_backend):
    array, key = autodiff_backend.array, autodiff_backend.key
    matrix = np.diag([0.5, 0.6, -2.0, -1.0, 1.0])
    matrix[:2, :2] = [[1.0, -4.0], [1.0, 1.0]]
    matrix[0, 2] = 0.7
    q = eigenpairs(stx.dense(array(matrix)), k=2, method=Arnoldi(), key=key(1))
    result = stx.results(q, limits=MATRIX_FREE)
    values, vectors = map(np.asarray, result.unwrap())
    np.testing.assert_allclose(values, [1 + 2j, 1 - 2j], atol=1e-13)
    np.testing.assert_allclose(matrix @ vectors, vectors * values, atol=1e-13)
    assert int(result.diagnostics.iterations) == 5


def test_arnoldi_restart_and_nonconvergence(autodiff_backend):
    array, key = autodiff_backend.array, autodiff_backend.key
    spectrum = np.array([14.0, 9.0, 2.0, 1.0, -1.0, -2.0, 0.0])
    upper = np.full(6, 0.2)
    matrix = np.diag(spectrum) + np.diag(upper, k=1)
    a = stx.banded((array(spectrum), array(upper)), (0, 1))
    one = eigenpairs(a, k=2, method=Arnoldi(5), key=key(2))
    answer = stx.results(one, limits=MATRIX_FREE)
    assert int(answer.status) == stx.Status.NOT_CONVERGED
    assert all(np.isnan(part).all() for part in map(np.asarray, answer.value))

    restarted = eigenpairs(a, k=2, method=Arnoldi(5, num_restarts=7), key=key(2))
    answer = stx.results(restarted, limits=MATRIX_FREE)
    values, vectors = map(np.asarray, answer.unwrap())
    assert int(answer.diagnostics.iterations) == 23
    np.testing.assert_allclose(values, [14.0, 9.0], atol=1e-8)
    np.testing.assert_allclose(matrix @ vectors, vectors * values, atol=1e-7)


@pytest.mark.slow
@pytest.mark.parametrize("wide", (False, True))
def test_randomized_triplets_share_the_keyed_projection(autodiff_backend, wide):
    array, key = autodiff_backend.array, autodiff_backend.key
    rng = np.random.default_rng(8)
    matrix = rng.normal(size=(14, 12)) + 1j * rng.normal(size=(14, 12))
    if wide:
        matrix = matrix.conj().T.copy()
    a = stx.dense(array(matrix))
    method = stx.methods.RandomizedSVD(oversampling=4, power_iterations=2)
    draw = key(12)
    outputs = (
        singular_triplets(a, k=3, method=method, key=draw),
        stx.svdvals(a, k=3, method=method, key=draw),
    )
    plan = stx.plan(outputs, rules=RULES, limits=MATRIX_FREE)
    assert sum(op.op == "svd" for op in plan._program.body) == 1
    triplets, values = plan.results(outputs)
    u, s, v = map(np.asarray, triplets.unwrap())
    np.testing.assert_array_equal(s, values.unwrap())
    np.testing.assert_allclose(u.conj().T @ u, np.eye(3), atol=1e-13)
    np.testing.assert_allclose(v.conj().T @ v, np.eye(3), atol=1e-13)
    if wide:
        np.testing.assert_allclose(matrix @ v, u * s, atol=2e-13)
    else:
        np.testing.assert_allclose(matrix.conj().T @ u, v * s, atol=2e-13)
    second = stx.results(outputs[0], limits=MATRIX_FREE)
    for first, again in zip(triplets.value, second.unwrap(), strict=True):
        np.testing.assert_array_equal(first, again)


def test_jax_jit_and_vmap():
    with jax.enable_x64():
        matrix = jnp.array([[4.0, 1.0, 2.0], [1.0, 2.0, 1.0], [2.0, 1.0, 3.0]])
        matrices = jnp.stack([matrix, 2 * matrix])
        for query in (
            lambda a: eigenpairs(stx.dense(a, stx.hermitian)),
            lambda a: eigenpairs(stx.dense(a)),
            lambda a: singular_triplets(stx.dense(a)),
        ):

            def work(a):
                return stx.results(query(a))

            eager = work(matrix)
            compiled = jax.jit(work)(matrix)
            batched = jax.jit(jax.vmap(work))(matrices)
            assert int(compiled.status) == stx.Status.OK
            assert (np.asarray(batched.status) == stx.Status.OK).all()
            for x, y, z in zip(eager.value, compiled.value, batched.value, strict=True):
                np.testing.assert_allclose(x, y, atol=1e-13)
                np.testing.assert_allclose(x, z[0], atol=1e-13)

        query = eigenpairs(stx.dense(matrix, stx.hermitian))
        leaves, _ = jax.tree_util.tree_flatten(query)
        assert len(leaves) == 1 and leaves[0] is matrix


def test_eigenpairs_selects_the_query_end_with_the_same_arnoldi_method():
    with jax.enable_x64():
        a = stx.dense(jnp.diag(jnp.arange(2.0, 6.0)) + jnp.diag(jnp.ones(3), k=1))
        method = Arnoldi(subspace_dim=4)
        key = jax.random.key(11)
        for options, expected in (({}, 5.0), ({"which": "smallest"}, 2.0)):
            answer = stx.results(eigenpairs(a, k=1, method=method, key=key, **options))
            assert answer.ok
            np.testing.assert_allclose(answer.value[0], [expected])


@pytest.mark.parametrize("quantity", [stx.eigvals, stx.svdvals, eigenpairs, singular_triplets])
def test_exact_full_spectra_accept_an_approximation_policy(quantity):
    a = stx.diag(jnp.arange(2.0, 6.0), stx.hermitian)
    policy = quantity(a, method=stx.methods.Auto())
    plan = stx.plan(policy)
    assert plan.exact
    actual, expected = plan.results(policy), stx.results(quantity(a))
    assert actual.ok and expected.ok
    for x, y in zip(jax.tree.leaves(actual.value), jax.tree.leaves(expected.value), strict=True):
        np.testing.assert_array_equal(x, y)


def test_matrix_free_queries_jit_and_vmap():
    with jax.enable_x64():
        keys = jax.random.split(jax.random.key(12), 2)
        matrix = jnp.array([[2.0, 2.0, 0.0], [0.0, 3.0, 1.0], [0.0, 0.0, 1.0]])

        def work(a, key):
            op = stx.dense(a)
            return stx.results(
                (
                    eigenpairs(op, k=1, which="smallest", method=Arnoldi(), key=key),
                    singular_triplets(op, k=1, method=stx.methods.RandomizedSVD(), key=key),
                ),
                limits=MATRIX_FREE,
            )

        eigen, singular = jax.jit(jax.vmap(work, in_axes=(None, 0)))(matrix, keys)
        np.testing.assert_array_equal(eigen.status, stx.Status.OK)
        np.testing.assert_array_equal(singular.status, stx.Status.OK)
        values, _ = eigen.value
        np.testing.assert_allclose(values, 1.0, atol=1e-13)
        u, values, v = singular.value
        np.testing.assert_allclose(matrix.T @ u, v * values[:, None, :], atol=1e-13)


def _pair(a, b):
    return sum(jnp.real(jnp.vdot(x, y)) for x, y in zip(a, b, strict=True))


@pytest.mark.slow
@pytest.mark.parametrize("complex_data", (False, True))
@pytest.mark.parametrize("kind", ("eigenpairs", "tall", "wide", "square", "partial"))
def test_jax_spectral_derivatives(kind, complex_data):
    with jax.enable_x64():
        rng = np.random.default_rng(12)

        def random(shape):
            x = rng.normal(size=shape)
            return jnp.asarray(x + 1j * rng.normal(size=shape) if complex_data else x)

        shapes = {"tall": (5, 3), "wide": (3, 5), "square": (3, 3), "partial": (5, 3)}
        if kind == "eigenpairs":
            matrix, direction = random((4, 4)), random((4, 4))
            matrix, direction = matrix + matrix.conj().T, direction + direction.conj().T

            def work(a):
                return stx.compute(eigenpairs(stx.dense(a, stx.hermitian)))
        else:
            matrix, direction = random(shapes[kind]), random(shapes[kind])

            def work(a):
                return stx.compute(
                    singular_triplets(stx.dense(a), k=2 if kind == "partial" else None)
                )

        value, tangent = jax.jit(lambda a, d: jax.jvp(work, (a,), (d,)))(matrix, direction)
        samples = tuple(random(part.shape) for part in value)
        cotangents = tuple(
            sample if part.dtype.kind == "c" else sample.real
            for part, sample in zip(value, samples, strict=True)
        )
        gradient = jax.jit(jax.grad(lambda a: _pair(cotangents, work(a))))(matrix)
        np.testing.assert_allclose(
            _pair(cotangents, tangent), jnp.real(jnp.sum(gradient * direction)), atol=2e-12
        )
        delta = 1e-5
        p, m = work(matrix + delta * direction), work(matrix - delta * direction)
        for change, plus, minus in zip(tangent, p, m, strict=True):
            np.testing.assert_allclose(change, (plus - minus) / (2 * delta), atol=1e-7)

        if kind == "eigenpairs":
            varied = random(direction.shape)
            _, outside = jax.jvp(work, (matrix,), (varied,))
            np.testing.assert_allclose(
                _pair(cotangents, outside), jnp.real(jnp.sum(gradient * varied)), atol=2e-12
            )


@pytest.mark.parametrize(
    "query,spectrum",
    (
        (lambda a: eigenpairs(stx.dense(a, stx.hermitian)), [2.0, 2.0, 3.0]),
        (lambda a: singular_triplets(stx.dense(a)), [2.0, 2.0, 3.0]),
        (lambda a: singular_triplets(stx.dense(a)), [2.0, 0.0, 3.0]),
    ),
)
def test_unresolved_derivatives(query, spectrum):
    with jax.enable_x64():
        a = jnp.diag(jnp.array(spectrum))

        def work(x):
            return stx.compute(query(x))

        primal, tangent = jax.jvp(work, (a,), (jnp.ones_like(a),))
        assert all(np.isfinite(part).all() for part in primal)
        assert all(np.isnan(part).all() for part in tangent)
        gradient = jax.grad(lambda x: sum(p.sum() for p in work(x)))(a)
        assert np.isnan(gradient).all()


@pytest.mark.slow
@pytest.mark.parametrize(
    "method", (stx.methods.Lanczos(), stx.methods.LOBPCG(), stx.methods.RandomizedSVD(), Arnoldi())
)
def test_iterative_vector_derivatives_are_refused(method):
    with jax.enable_x64():
        matrix = jnp.diag(jnp.arange(1.0, 7.0))
        key = jax.random.key(5)

        def work(a):
            if isinstance(method, stx.methods.RandomizedSVD):
                query = singular_triplets(stx.dense(a), k=1, method=method, key=key)
            else:
                promises = () if isinstance(method, Arnoldi) else (stx.hermitian,)
                query = eigenpairs(stx.dense(a, *promises), k=1, method=method, key=key)
            return stx.compute(query, limits=MATRIX_FREE)

        with pytest.raises(stx.Unsupported, match="no tangent rule"):
            jax.jvp(work, (matrix,), (jnp.ones_like(matrix),))
        with pytest.raises(stx.Unsupported, match="no derivative rule"):
            jax.grad(lambda a: jnp.real(work(a)[-1]).sum())(matrix)


@pytest.mark.torch
@pytest.mark.parametrize(
    "query",
    (
        lambda a: eigenpairs(stx.dense(a, stx.hermitian)),
        lambda a: singular_triplets(stx.dense(a)),
    ),
)
def test_torch_spectral_pullbacks(query):
    torch = pytest.importorskip("torch")
    matrix = torch.tensor([[4.0, 1.0, 2.0], [1.0, 2.0, 1.0], [2.0, 1.0, 3.0]], dtype=torch.float64)
    direction = torch.tensor(
        [[1.0, 2.0, 4.0], [2.0, 5.0, 3.0], [4.0, 3.0, 2.0]], dtype=torch.float64
    )

    def loss(a):
        parts = stx.compute(query(a))
        return sum((part * torch.arange(part.numel()).reshape(part.shape)).sum() for part in parts)

    (gradient,) = torch.autograd.grad(loss(matrix.requires_grad_()), matrix)
    delta = 1e-5
    with torch.no_grad():
        expected = (loss(matrix + delta * direction) - loss(matrix - delta * direction)) / (
            2 * delta
        )
    torch.testing.assert_close((gradient * direction).sum(), expected, atol=2e-7, rtol=1e-7)


def test_compiled_arnoldi_on_nonnormal_advection_diffusion():
    with jax.enable_x64(), jax.default_device(jax.devices("cpu")[0]):
        n = 60
        lower, upper = -0.85, -1.15
        matrix = 2 * np.eye(n) + lower * np.eye(n, k=-1) + upper * np.eye(n, k=1)
        a = stx.banded(
            (jnp.full(n - 1, lower), jnp.full(n, 2.0), jnp.full(n - 1, upper)), (-1, 0, 1)
        )
        method = Arnoldi(subspace_dim=26, num_restarts=8, rtol=1e-8)
        query = eigenpairs(a, k=3, method=method, key=jax.random.key(0))
        plan = stx.plan(query, rules=RULES, limits=MATRIX_FREE)
        assert sum(step.op == "restarted_arnoldi" for step in plan._program.body) == 1
        result = jax.jit(lambda q: plan.results(q))(query)
        values, vectors = result.unwrap()
        grid = np.arange(1, 4) * np.pi / (n + 1)
        expected = 2 + 2 * np.sqrt(lower * upper) * np.cos(grid)
        np.testing.assert_allclose(values, expected, atol=1e-7, rtol=0)
        np.testing.assert_allclose(matrix @ vectors, vectors * values, atol=1e-7, rtol=0)


@pytest.mark.parametrize(
    *representative_cases(
        ("method", ("lanczos", "lobpcg", "nystrom")), ("which", ("smallest", "largest"))
    )
)
def test_hermitian_ritz_vectors_smoke(autodiff_backend, which, method):
    test_hermitian_ritz_vectors(autodiff_backend, which, method)


@pytest.mark.parametrize(
    *representative_cases(
        ("kind", ("eigenpairs", "tall", "wide", "square", "partial")),
        ("complex_data", (False, True)),
    )
)
def test_jax_spectral_derivatives_smoke(kind, complex_data):
    test_jax_spectral_derivatives(kind, complex_data)


@pytest.mark.parametrize(*representative_cases(("dtype", (np.float32, np.float64))))
def test_real_hermitian_circulant_uses_a_real_basis_smoke(autodiff_backend, dtype):
    test_real_hermitian_circulant_uses_a_real_basis(autodiff_backend, dtype)


@pytest.mark.parametrize(
    *representative_cases(("kind", ("real", "complex", "transposed", "lower")))
)
def test_general_eigenpairs_smoke(autodiff_backend, kind):
    test_general_eigenpairs(autodiff_backend, kind)


@pytest.mark.parametrize(
    *representative_cases(
        ("method", (stx.methods.Lanczos(max_iterations=2), stx.methods.LOBPCG(max_iterations=1)))
    )
)
def test_hermitian_ritz_nonconvergence_smoke(autodiff_backend, method):
    test_hermitian_ritz_nonconvergence(autodiff_backend, method)


@pytest.mark.parametrize(*representative_cases(("wide", (False, True))))
def test_randomized_triplets_share_the_keyed_projection_smoke(autodiff_backend, wide):
    test_randomized_triplets_share_the_keyed_projection(autodiff_backend, wide)


@pytest.mark.parametrize(
    *representative_cases(
        (
            "method",
            (stx.methods.Lanczos(), stx.methods.LOBPCG(), stx.methods.RandomizedSVD(), Arnoldi()),
        )
    )
)
def test_iterative_vector_derivatives_are_refused_smoke(method):
    test_iterative_vector_derivatives_are_refused(method)


@pytest.mark.parametrize("query", [stx.eigenpairs, stx.singular_triplets])
@pytest.mark.parametrize("gap", [1.0, 1e-15])
def test_spectral_derivatives_are_invariant_under_query_composition(query, gap):
    with jax.enable_x64():
        a = jnp.diag(jnp.array([2.0, 2.0 + gap, 5.0]))
        direction = jnp.ones_like(a)

        def calculate(x, mixed):
            q = query(stx.dense(x, stx.hermitian))
            return stx.compute((q, stx.einsum("ii->", x)))[0] if mixed else stx.compute(q)

        def derivatives(mixed):
            def f(x):
                return calculate(x, mixed)

            primal, jvp = jax.jvp(f, (a,), (direction,))
            vjp = jax.grad(lambda x: sum(v.sum() for v in f(x)))(a)
            return (*primal, *jvp, vjp)

        single, mixed = derivatives(False), derivatives(True)
        for expected, actual in zip(single, mixed, strict=True):
            np.testing.assert_allclose(actual, expected, equal_nan=True)
        assert np.isnan(mixed[-1]).all() if gap < 1e-10 else np.isfinite(mixed[-1]).all()


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_symmetry_implies_hermitian_exactly_over_real_scalars(dtype):
    from structax.rules import infer

    with stx.use_backend("numpy"):
        a = np.diag(np.array([2, -4, 1], dtype=dtype))
        if np.issubdtype(dtype, np.complexfloating):
            a[0, 0] += 1j
        for op in (stx.dense(a), stx.einsum("ij->ij", a)):
            symmetric = stx.assume(op, stx.symmetric)
            p = stx.plan(stx.eigvals(symmetric))
            vals = p(stx.eigvals(symmetric))
            real = np.issubdtype(dtype, np.floating)
            assert (stx.hermitian in infer(symmetric, stx.api.default_rules)) == real
            assert (
                stx.symmetric in infer(stx.assume(op, stx.hermitian), stx.api.default_rules)
            ) == real
            assert np.isrealobj(vals) == real
            if real:
                np.testing.assert_allclose(vals, [-4, 1, 2])
                assert stx.symmetric in {prop for _, prop in (*p.verified, *p.relied_on)}
            else:
                np.testing.assert_allclose(vals, [-4, 2 + 1j, 1])


@pytest.mark.parametrize("which", ["smallest", "largest"])
@pytest.mark.parametrize("k", [None, 2])
def test_spectrum_order_is_independent_of_representation(which, k):
    with stx.use_backend("numpy"):
        a = np.diag([2.0, -4.0, 1.0])
        expected = ([1, 2] if k and which == "smallest" else [-4, 2, 1])[:k]
        for op in (stx.dense(a), stx.einsum("ij->ij", a)):
            np.testing.assert_allclose(stx.compute(stx.eigvals(op, k=k, which=which)), expected)
