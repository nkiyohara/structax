"""First variations on separated singular clusters, including their failure boundary."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx


def _sample(shape, dtype):
    rng = np.random.default_rng(327)

    def draw(size):
        x = rng.normal(size=size)
        if np.issubdtype(dtype, np.complexfloating):
            x = x + 1j * rng.normal(size=size)
        return x

    m, n = shape
    u, v = (np.linalg.qr(draw((k, 3)))[0] for k in shape)
    matrix = (u * [3, 3, 0.4]) @ v.conj().T
    return tuple(x.astype(dtype) for x in (matrix, draw(shape), draw((n, n)), draw((n, 2))))


@pytest.mark.parametrize("shape", [(3, 3), (5, 3), (3, 5)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("constructor", [stx.pinv, stx.null_space])
def test_repeated_cluster(shape, dtype, constructor):
    a, da, c, seed = _sample(shape, dtype)
    m, n = shape
    size = m if constructor is stx.pinv else n
    b = np.arange(2 * size, dtype=dtype).reshape(size, 2) / 7

    def reference(t):
        x = a.astype(np.result_type(dtype, np.float64)) + t * da.astype(
            np.result_type(dtype, np.float64)
        )
        p = np.linalg.pinv(x, rcond=0.25)
        return c @ (p if constructor is stx.pinv else np.eye(n) - p @ x) @ b

    def evaluate(x):
        op = stx.dense(jnp.asarray(c)) @ constructor(stx.dense(x), rtol=0.25)
        return stx.compute(op @ jnp.asarray(b))

    def derivatives(x, dx):
        value, tangent = jax.jvp(evaluate, (x,), (dx,))
        gradient = jax.grad(lambda y: jnp.vdot(seed, evaluate(y)).real)(x)
        return value, tangent, gradient

    value, tangent, gradient = jax.jit(derivatives)(a, da)
    assert value.dtype == tangent.dtype == gradient.dtype == dtype
    h = 1e-5
    expected = (reference(h) - reference(-h)) / (2 * h)
    tol = 3e-5 if np.finfo(dtype).eps > 1e-10 else 2e-9
    np.testing.assert_allclose(value, reference(0), atol=tol, rtol=tol)
    np.testing.assert_allclose(tangent, expected, atol=tol, rtol=tol)
    np.testing.assert_allclose(
        np.sum(gradient * da).real, np.vdot(seed, expected).real, atol=tol, rtol=tol
    )


@pytest.mark.parametrize("constructor", [stx.pinv, stx.null_space])
@pytest.mark.parametrize("verify", [True, False])
def test_cutoff_failures(constructor, verify):
    def evaluate(x, b):
        op = constructor(stx.dense(x), rtol=0.25) + stx.identity(2)
        return stx.results(op @ b, verify_residuals=verify)

    def lane(x):
        b = jnp.ones(2, dtype=jnp.complex128)

        def value(a, rhs):
            return evaluate(a, rhs).value

        y, dy = jax.jvp(value, (x, b), (jnp.ones_like(x), b))
        gx, gb = jax.vjp(value, x, b)[1](b)
        return evaluate(x, b).status, y, dy, gx, gb

    batch = jax.vmap(jnp.diag)(
        jnp.array([[4, 0], [4, 1], [4, 1 + 1e-15], [0, 0], [4, np.nan], [np.inf, 1], [4, 2]])
    )
    for run in (lane, jax.jit(lane)):
        status, *arrays = run(batch[1])
        assert status == stx.Status.UNRESOLVED
        for array in arrays:
            assert np.isnan(array).all()
    status, *arrays = jax.jit(jax.vmap(lane))(batch)
    np.testing.assert_array_equal(status, [0, 2, 2, 2, 2, 2, 0])
    for array in arrays:
        assert np.isfinite(array[0]).all()
        assert np.isfinite(array[-1]).all()
        assert np.isnan(array[1:-1]).all()


@pytest.mark.parametrize("constructor", [stx.pinv, stx.null_space])
@pytest.mark.parametrize("dtype,exponent", [(jnp.complex64, 60), (jnp.complex128, 500)])
def test_binary_scales(constructor, dtype, exponent):
    a = jnp.diag(jnp.array([1j, 0.1, 0], dtype=dtype))
    da = jnp.arange(9).reshape(3, 3).astype(dtype) * (0.2 + 0.3j)
    b = jnp.ones(3, dtype=dtype)

    def value(x):
        op = stx.diag(b) @ constructor(stx.dense(x), rtol=0.25)
        return stx.compute(op @ b)

    @jax.jit
    def scaled(scale):
        x = a * scale
        factor = scale if constructor is stx.pinv else 1
        y, dy = jax.jvp(value, (x,), (da * scale,))
        (g,) = jax.vjp(value, x)[1](factor * b)
        return factor * y, factor * dy, scale * g

    reference = scaled(1.0)
    for power in (-exponent, exponent):
        for actual, expected in zip(scaled(2.0**power), reference, strict=True):
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6, equal_nan=False)


@pytest.mark.parametrize("constructor", [stx.pinv, stx.null_space])
@pytest.mark.parametrize("cutoff", [0.1, 1.25])
def test_constant_clusters(constructor, cutoff):
    x = jnp.array([4.0, 2.0, 2.0])

    def value(entries):
        op = constructor(stx.diag(entries), rtol=cutoff) + stx.identity(3)
        return stx.compute(op @ jnp.ones(3), limits=stx.Limits(max_dense_entries=0))

    y, dy = jax.jvp(value, (x,), (jnp.ones_like(x),))
    g = jax.grad(lambda a: value(a).sum())(x)
    inverse = constructor is stx.pinv and cutoff < 1
    expected = -1 / x**2 if inverse else jnp.zeros_like(x)
    np.testing.assert_allclose(
        y, 1 + (1 / x if inverse else int(constructor is stx.null_space and cutoff > 1))
    )
    np.testing.assert_allclose(dy, expected)
    np.testing.assert_allclose(g, expected)


@pytest.mark.parametrize("constructor", [stx.pinv, stx.null_space])
def test_failed_input_status(constructor):
    from structax.operators import guard_operator

    def evaluate(x, status):
        source = guard_operator(stx.dense(x), status)
        op = constructor(source, rtol=0.25) + stx.identity(2)
        return stx.results(op @ jnp.ones(2))

    def lane(x, status):
        def value(z):
            return evaluate(z, status).value

        y, dy = jax.jvp(value, (x,), (jnp.ones_like(x),))
        g = jax.grad(lambda z: value(z).sum())(x)
        return evaluate(x, status).status, y, dy, g

    x = jnp.diag(jnp.array([3.0, 0.2]))
    status, *arrays = jax.jit(jax.vmap(lane, in_axes=(None, 0)))(x, jnp.array([0, 2, 3]))
    np.testing.assert_array_equal(status, [0, 2, 3])
    for array in arrays:
        assert np.isfinite(array[0]).all()
        assert np.isnan(array[1:]).all()


def test_nested_range_projector():
    a, da, _, _ = _sample((5, 3), np.complex128)
    b = jnp.arange(5.0)

    def value(x):
        inverse = stx.pinv(stx.dense(x), rtol=0.25)
        op = stx.identity(5) - stx.null_space(inverse, rtol=0.25)
        return stx.compute(op @ b)

    def reference(t):
        x = a + t * da
        return x @ np.linalg.pinv(x, rcond=0.25) @ np.asarray(b)

    y, dy = jax.jvp(value, (jnp.asarray(a),), (da,))
    g = jax.grad(lambda x: value(x).real.sum())(jnp.asarray(a))
    expected = (reference(1e-5) - reference(-1e-5)) / 2e-5
    np.testing.assert_allclose(y, reference(0), atol=1e-12)
    np.testing.assert_allclose(dy, expected, atol=1e-9)
    np.testing.assert_allclose(np.sum(g * da).real, expected.sum().real, atol=1e-9)


@pytest.mark.torch
@pytest.mark.parametrize("constructor", [stx.pinv, stx.null_space])
def test_torch_cluster(constructor):
    torch = pytest.importorskip("torch")
    a, da, c, _ = _sample((3, 3), np.complex128)
    b = np.arange(3.0)

    def value(x):
        op = stx.dense(torch.tensor(c)) @ constructor(stx.dense(x), rtol=0.25)
        return stx.compute(op @ torch.tensor(b))

    def reference(t):
        x = a + t * da
        p = np.linalg.pinv(x, rcond=0.25)
        return c @ (p if constructor is stx.pinv else np.eye(3) - p @ x) @ b

    expected = (reference(1e-5) - reference(-1e-5)) / 2e-5
    with stx.use_backend("torch"):
        for matrix in (a, np.diag([4, 1, 0]).astype(complex)):
            x = torch.tensor(matrix, requires_grad=True)
            y, dy = torch.func.jvp(value, (x,), (torch.tensor(da),))
            (g,) = torch.autograd.grad(value(x).sum().real, x)
            if matrix is a:
                np.testing.assert_allclose(dy.detach(), expected, atol=1e-9)
                np.testing.assert_allclose(
                    np.vdot(g.numpy(), da).real, expected.sum().real, atol=1e-9
                )
            else:
                for array in (y, dy, g):
                    assert torch.isnan(array).all()


@pytest.mark.parametrize("constructor", [stx.pinv, stx.null_space])
def test_cutoff_at_maximum(constructor):
    def value(x):
        op = constructor(stx.dense(x), rtol=1.0) + stx.identity(2)
        return stx.results(op @ jnp.ones(2))

    a = jnp.eye(2)
    result = value(a)
    assert result.status == stx.Status.UNRESOLVED
    assert np.isnan(result.value).all()
    assert np.isnan(jax.jvp(lambda x: value(x).value, (a,), (a,))[1]).all()
    assert np.isnan(jax.grad(lambda x: value(x).value.sum())(a)).all()


def test_mixed_columns():
    a = jnp.diag(jnp.array([4.0, 0.2], dtype=jnp.float32))
    b = jnp.array([[1j, jnp.nan], [2, 3]], dtype=jnp.complex128)

    def evaluate(x, rhs):
        op = stx.pinv(stx.dense(x), rtol=0.25) + stx.identity(2)
        return stx.results(op @ rhs)

    def value(x, rhs):
        return evaluate(x, rhs).value

    np.testing.assert_array_equal(evaluate(a, b).status, [0, 2])
    y, dy = jax.jvp(value, (a, b), (a, jnp.zeros_like(b)))
    assert y.dtype == dy.dtype == b.dtype
    np.testing.assert_allclose(dy[:, 0], [-0.25j, 0])
    assert np.isnan(dy[:, 1]).all()
    pullback = jax.vjp(value, a, b)[1]
    gx, gb = pullback(jnp.array([[1j, 0], [1j, 0]]))
    assert gx.dtype == a.dtype
    assert np.isfinite(gx).all()
    assert np.isfinite(gb).all()
    gx, gb = pullback(jnp.ones_like(b))
    assert np.isnan(gx).all()
    assert np.isfinite(gb[:, 0]).all()
    assert np.isnan(gb[:, 1]).all()


@pytest.mark.parametrize("constructor", [stx.pinv, stx.null_space])
def test_empty_cutoff(constructor):
    def value(x):
        op = constructor(stx.dense(x), rtol=0.25)
        return stx.compute(op @ jnp.ones(op.shape[1]))

    a = jnp.empty((0, 3))
    y, dy = jax.jvp(value, (a,), (a,))
    np.testing.assert_array_equal(y, np.full(3, int(constructor is stx.null_space)))
    np.testing.assert_array_equal(dy, np.zeros(3))
    assert jax.grad(lambda x: value(x).sum())(a).shape == a.shape


@pytest.mark.parametrize("constructor", [stx.pinv, stx.null_space])
def test_implicit_zero_spectrum(constructor):
    from structax.operators import Zero

    for source, cutoff in [(Zero((2, 2)), 0.25), (stx.identity(2), 1.0)]:
        result = stx.results(constructor(source, rtol=cutoff) @ jnp.ones(2))
        assert result.status == stx.Status.UNRESOLVED
        assert np.isnan(result.value).all()
