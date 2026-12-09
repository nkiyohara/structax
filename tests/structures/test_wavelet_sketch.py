from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax import kernels
from structax.properties import implied
from structax.structures.sketch import SparseSketch
from structax.structures.wavelet import Wavelet

NO_FORM = stx.Limits(form=0)


@pytest.fixture(params=("numpy", "jax", "torch"))
def backend(request):
    name = request.param
    if name == "torch":
        torch = pytest.importorskip("torch")
        ops = SimpleNamespace(
            array=torch.as_tensor,
            host=lambda value: value.detach().cpu().numpy(),
            key=lambda seed: torch.tensor(seed, dtype=torch.int64),
            torch=torch,
        )
    elif name == "jax":
        ops = SimpleNamespace(array=jnp.asarray, host=np.asarray, key=jax.random.key)
    else:
        ops = SimpleNamespace(array=np.asarray, host=np.asarray, key=np.int64)
    with jax.enable_x64(), stx.use_backend(name):
        yield SimpleNamespace(name=name, **vars(ops))


def _compute(query):
    answer = stx.compute(query, limits=NO_FORM, return_result=True)
    assert answer.ok.all()
    return answer.value


def _apply(operator, vector):
    return _compute(stx.apply(operator, vector))


def _wavelet_matrix(n, family, levels):
    low = {
        "haar": np.ones(2) / np.sqrt(2),
        "db2": np.array([1 + np.sqrt(3), 3 + np.sqrt(3), 3 - np.sqrt(3), 1 - np.sqrt(3)])
        / (4 * np.sqrt(2)),
        "db4": np.array(
            [
                0.2303778133088965,
                0.7148465705529156,
                0.6308807679298589,
                -0.02798376941685985,
                -0.18703481171909308,
                0.03084138183556076,
                0.0328830116668852,
                -0.010597401785069032,
            ]
        ),
    }[family]
    high = low[::-1].copy()
    high[1::2] *= -1
    matrix = np.eye(n)
    for level in range(levels):
        width = n >> level
        stage = np.zeros((width, width))
        for j in range(width // 2):
            for k in range(len(low)):
                col = (2 * j + k) % width
                stage[j, col] += low[k]
                stage[width // 2 + j, col] += high[k]
        matrix[:width] = stage @ matrix[:width]
    return matrix


def _sketch_matrix(operator, backend):
    rows, cols = operator.shape
    buckets = backend.host(operator.buckets)
    signs = backend.host(operator.signs)
    matrix = np.zeros((rows, cols))
    matrix[buckets, np.arange(cols)[:, None]] = signs / np.sqrt(operator.sparsity)
    return matrix


@pytest.mark.parametrize(
    ("family", "size", "levels"), [("haar", 12, 2), ("db2", 24, 2), ("db4", 32, 2)]
)
def test_periodic_wavelet_reconstruction(backend, family, size, levels):
    w = stx.wavelet(size, family=family, dtype=np.float64)
    assert isinstance(w, Wavelet)
    assert w.levels == levels
    assert {stx.unitary, stx.invertible, stx.normal} <= implied(w.properties)
    expected = _wavelet_matrix(size, family, levels)
    identity = np.eye(size)
    x = identity + 0.25j * np.roll(identity, 1, axis=0)
    vector = backend.array(x)
    coefficients = _apply(w, vector)
    np.testing.assert_allclose(backend.host(coefficients), expected @ x, atol=4e-15)
    # Apply both cascades separately to exercise their numerics before planner cancellation.
    np.testing.assert_allclose(backend.host(_apply(w.H, coefficients)), x, atol=4e-15)
    np.testing.assert_allclose(backend.host(_apply(w.T, vector)), expected.T @ x, atol=4e-15)
    np.testing.assert_array_equal(backend.host(_apply(w.H @ w, vector)), x)
    np.testing.assert_allclose(backend.host(_compute(stx.solve(w, vector))), expected.T @ x)
    assert backend.host(_compute(stx.logabsdet(w))) == 0


def test_wavelet_diagonal_sandwich(backend):
    w = stx.wavelet(16, family="db4")
    basis = _wavelet_matrix(16, "db4", 1)
    eigenvalues = np.linspace(0.2, 1.2, 16)
    a = w @ stx.diag(backend.array(eigenvalues)) @ w.H
    x = np.linspace(-2, 1, 16)
    b = backend.array(x)
    for query, transform in (
        (stx.solve(a, b), np.reciprocal),
        (stx.apply(stx.sqrt(a), b), np.sqrt),
        (stx.apply(stx.exp(a), b), np.exp),
    ):
        expected = basis @ (transform(eigenvalues) * (basis.T @ x))
        np.testing.assert_allclose(backend.host(_compute(query)), expected, atol=4e-14)
    np.testing.assert_allclose(backend.host(_compute(stx.logdet(a))), np.log(eigenvalues).sum())
    key = backend.key(15)
    draws = kernels.normal(key, shape=(16, 3), dtype=np.float64)
    expected = basis @ (np.sqrt(eigenvalues)[:, None] * backend.host(draws))
    np.testing.assert_allclose(backend.host(_compute(stx.sample(a, key, count=3))), expected)


def test_separable_wavelet(backend):
    w1, w2 = stx.wavelet(4), stx.wavelet(8, family="db2")
    w = stx.kron(w1, w2)
    expected = np.kron(_wavelet_matrix(4, "haar", 1), _wavelet_matrix(8, "db2", 1))
    x = np.arange(32, dtype=np.float64) / 10
    coefficients = _apply(w, backend.array(x))
    np.testing.assert_allclose(backend.host(coefficients), expected @ x, atol=4e-15)
    np.testing.assert_allclose(backend.host(_apply(w.H, coefficients)), x, atol=4e-15)


def test_wavelet_levels_and_dtype(backend):
    w = stx.wavelet(9, family="db4", dtype=np.float32)
    assert w.levels == 0
    x = np.arange(9, dtype=np.int32)
    for operator in (w, w.H):
        actual = backend.host(_apply(operator, backend.array(x)))
        assert actual.dtype == np.float32
        np.testing.assert_array_equal(actual, x)
    with pytest.raises(ValueError, match="family"):
        stx.wavelet(16, family="db3")
    with pytest.raises(TypeError, match="boundary"):
        stx.wavelet(16, boundary="reflect")
    with pytest.raises(ValueError, match="filter length"):
        stx.wavelet(7, family="db4")
    with pytest.raises(ValueError, match="at most 1"):
        stx.wavelet(18, levels=2)
    with pytest.raises(ValueError, match="at most 1"):
        stx.wavelet(16, family="db4", levels=2)


@pytest.mark.parametrize("sparsity", [1, 2, 4])
def test_sparse_sketch_columns_actions_and_adjoint(backend, sparsity):
    key = backend.key(9)
    s = stx.sparse_sketch((7, 19), key=key, sparsity=sparsity, dtype=np.float64)
    replay = stx.sparse_sketch((7, 19), key=key, sparsity=sparsity)
    other = stx.sparse_sketch((7, 19), key=backend.key(10), sparsity=sparsity)
    assert isinstance(s, SparseSketch)
    matrix = _sketch_matrix(s, backend)
    np.testing.assert_array_equal(matrix, _sketch_matrix(replay, backend))
    assert not np.array_equal(matrix, _sketch_matrix(other, backend))
    np.testing.assert_array_equal(np.count_nonzero(matrix, axis=0), sparsity)
    np.testing.assert_allclose(np.linalg.norm(matrix, axis=0), 1, atol=2e-16)
    rng = np.random.default_rng(11)
    x = rng.standard_normal((19, 3)) + 1j * rng.standard_normal((19, 3))
    y = rng.standard_normal((7, 3)) + 1j * rng.standard_normal((7, 3))
    sx = backend.host(_apply(s, backend.array(x)))
    shy = backend.host(_apply(s.H, backend.array(y)))
    np.testing.assert_allclose(sx, matrix @ x, atol=3e-15)
    np.testing.assert_allclose(shy, matrix.T @ y, atol=3e-15)
    np.testing.assert_allclose(np.vdot(sx, y), np.vdot(x, shy), atol=8e-15)


@pytest.mark.parametrize("sparsity", [1, 2, 4])
def test_sparse_sketch_norm_preservation(sparsity):
    with stx.use_backend("numpy"):
        x = np.random.default_rng(18).normal(size=512)
        squared_norms = []
        for seed in range(32):
            s = stx.sparse_sketch((128, len(x)), key=seed, sparsity=sparsity)
            sx = s.matvec(x)
            squared_norms.append(np.vdot(sx, sx) / np.vdot(x, x))
        np.testing.assert_allclose(np.mean(squared_norms), 1, atol=0.06)
        assert np.max(np.abs(np.array(squared_norms) - 1)) < 0.45


def test_sparse_sketch_key_and_empty_columns(backend):
    s = stx.sparse_sketch((4, 0), key=backend.key(3), sparsity=4)
    np.testing.assert_array_equal(backend.host(_apply(s, backend.array(np.empty(0)))), np.zeros(4))
    assert _apply(s.H, backend.array(np.zeros(4))).shape == (0,)
    for rows, cols, sparsity in [(0, 2, 1), (4, -1, 1), (4, 2, 0), (4, 2, 5)]:
        with pytest.raises(ValueError):
            stx.sparse_sketch((rows, cols), key=backend.key(3), sparsity=sparsity)
    with pytest.raises(TypeError, match="key|seed"):
        stx.sparse_sketch((4, 2), key=None)


def test_sparse_sketch_composite_queries(backend):
    rng = np.random.default_rng(12)
    s = stx.sparse_sketch((7, 13), key=backend.key(6), sparsity=2)
    matrix = _sketch_matrix(s, backend)
    a = rng.normal(size=(13, 13))
    operator = stx.dense(backend.array(a))
    for op, expected in ((s @ operator, matrix @ a), (operator @ s.H, a @ matrix.T)):
        x = rng.normal(size=op.shape[1])
        np.testing.assert_allclose(backend.host(_apply(op, backend.array(x))), expected @ x)
    composite = s @ operator @ s.H
    expected = matrix @ a @ matrix.T
    x = rng.normal(size=7)
    rows, cols = np.array([0, 2, 1, 2]), np.array([1, 2, 3, 2])
    for query, reference in (
        (stx.trace(composite), np.trace(expected)),
        (stx.quad(composite, backend.array(x)), x @ expected @ x),
        (stx.entries(composite, backend.array(rows), backend.array(cols)), expected[rows, cols]),
        (stx.entries(s.H, backend.array(rows), backend.array(cols)), matrix.T[rows, cols]),
    ):
        np.testing.assert_allclose(backend.host(_compute(query)), reference, atol=2e-14)


def test_sparse_sketch_randomized_svd(backend):
    rng = np.random.default_rng(23)
    a = rng.normal(size=(13, 3)) @ rng.normal(size=(3, 11))
    s = stx.sparse_sketch((7, 13), key=backend.key(17), sparsity=4)
    matrix = _sketch_matrix(s, backend)
    compressed = s @ stx.dense(backend.array(a))
    key = backend.key(18)
    expected = np.linalg.svd(matrix @ a, compute_uv=False)[:3]
    q = stx.svdvals(compressed, k=3, method=stx.RandomizedSVD(oversampling=2), key=key)
    np.testing.assert_allclose(backend.host(_compute(q)), expected, rtol=2e-13)
    approx = stx.randomized_svd_operator(compressed, 3, key=key, oversampling=2)
    x = rng.normal(size=11)
    np.testing.assert_allclose(backend.host(_apply(approx, backend.array(x))), matrix @ a @ x)


@pytest.mark.parametrize("kind", ["wavelet", "countsketch", "osnap2", "osnap4"])
def test_wavelet_and_sketch_input_derivatives(backend, kind):
    if kind == "wavelet":
        operator = stx.wavelet(16, family="db2")
        matrix = _wavelet_matrix(16, "db2", 2)
    else:
        sparsity = {"countsketch": 1, "osnap2": 2, "osnap4": 4}[kind]
        operator = stx.sparse_sketch((7, 16), key=backend.key(8), sparsity=sparsity)
        matrix = _sketch_matrix(operator, backend)

    def action(op, x):
        return stx.compute(stx.apply(op, x), limits=NO_FORM)

    rng = np.random.default_rng(21)
    for op, reference in ((operator, matrix), (operator.H, matrix.T)):
        x, direction = [backend.array(v) for v in rng.normal(size=(2, op.shape[1]))]
        bar = backend.array(rng.normal(size=op.shape[0]))

        def value(x, op=op):
            return action(op, x)

        eps = 1e-5
        finite_difference = (value(x + eps * direction) - value(x - eps * direction)) / (2 * eps)
        forward = reference @ backend.host(direction)
        np.testing.assert_allclose(backend.host(finite_difference), forward, atol=5e-11)
        if backend.name == "jax":
            batch = jnp.stack((x, direction))
            batched = jax.jit(jax.vmap(action, in_axes=(None, 0)))(op, batch)
            np.testing.assert_allclose(batched, batch @ reference.T, atol=3e-15)
            tangent = jax.jvp(value, (x,), (direction,))[1]
            gradient = jax.jit(jax.grad(lambda x: (bar * value(x)).sum()))(x)
        elif backend.name == "torch":
            tangent = backend.torch.func.jvp(value, (x,), (direction,))[1]
            x = x.requires_grad_()
            gradient = backend.torch.autograd.grad((bar * value(x)).sum(), x)[0]
        else:
            continue
        np.testing.assert_allclose(backend.host(tangent), forward, atol=3e-15)
        np.testing.assert_allclose(backend.host(gradient), reference.T @ backend.host(bar))


def test_sparse_sketch_composite_derivatives(backend):
    s = stx.sparse_sketch((7, 12), key=backend.key(4), sparsity=4)
    matrix = _sketch_matrix(s, backend)
    rng = np.random.default_rng(14)
    x, y = rng.normal(size=(2, 7))
    b, bar = backend.array(x), backend.array(y)
    variable, direction = [backend.array(v) for v in rng.normal(size=(2, 12, 12))]

    def loss(a):
        op = s @ stx.dense(a) @ s.H
        return (bar * stx.compute(stx.apply(op, b), limits=NO_FORM)).sum()

    expected_gradient = np.outer(matrix.T @ y, matrix.T @ x)
    expected_tangent = np.sum(expected_gradient * backend.host(direction))
    eps = 1e-5
    finite_difference = (loss(variable + eps * direction) - loss(variable - eps * direction)) / (
        2 * eps
    )
    np.testing.assert_allclose(backend.host(finite_difference), expected_tangent, atol=3e-10)
    if backend.name == "jax":
        tangent = jax.jvp(loss, (variable,), (direction,))[1]
        gradient = jax.jit(jax.grad(loss))(variable)
    elif backend.name == "torch":
        tangent = backend.torch.func.jvp(loss, (variable,), (direction,))[1]
        variable = variable.requires_grad_()
        gradient = backend.torch.autograd.grad(loss(variable), variable)[0]
    else:
        return
    np.testing.assert_allclose(backend.host(tangent), expected_tangent)
    np.testing.assert_allclose(backend.host(gradient), expected_gradient, atol=3e-15)


def test_haar_pair_and_transform_determinants(backend):
    pair = stx.wavelet(n=2, levels=1)
    np.testing.assert_allclose(backend.host(stx.to_dense(pair)), _wavelet_matrix(2, "haar", 1))
    for op in (pair, stx.wavelet(4), stx.cosine(5)):
        phase, magnitude = stx.compute(
            stx.slogdet(op), limits=stx.Limits(form=25), return_result=True
        ).unwrap()
        sign, _ = np.linalg.slogdet(backend.host(stx.to_dense(op)))
        np.testing.assert_allclose(backend.host(phase), sign)
        np.testing.assert_allclose(backend.host(magnitude), 0, atol=1e-6)


def test_batched_axis_permutation(backend):
    values = np.arange(8.0).reshape(2, 4)
    op = stx.axis_permutation((2, 2), (1, 0))
    result = stx.compute(
        stx.batch(lambda x: stx.apply(op, x), backend.array(values)), return_result=True
    )
    np.testing.assert_array_equal(backend.host(result.unwrap()), values[:, [0, 2, 1, 3]])
