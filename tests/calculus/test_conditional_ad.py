"""Direct differentiation of JAX conditional callbacks, independent of GP rules."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from structax import kernels as k


@pytest.mark.parametrize("mixed", [False, True])
def test_conditional_callback_batched_derivatives(mixed):
    def loss(x, scale):
        # Exercise both explicit and captured differentiable arguments.
        return k.call_if(x > 0, lambda t: scale * jnp.sqrt(t), x, shape=(), dtype=x.dtype)

    def reference(x, scale):
        return scale * jnp.sqrt(jnp.where(x > 0, x, 1.0)) * (x > 0)

    def derivatives(f):
        grad = jax.grad(f, (0, 1))

        def evaluate(x, scale):
            direction = (jnp.ones_like(x), jnp.ones_like(scale))
            return (
                jax.value_and_grad(f, (0, 1))(x, scale),
                jax.jvp(f, (x, scale), direction),
                jax.jvp(grad, (x, scale), direction),
                jax.jacfwd(grad, (0, 1))(x, scale),
                jax.jacrev(grad, (0, 1))(x, scale),
            )

        return jax.jit(jax.vmap(evaluate))

    args = jnp.array([-4.0, 9.0 if mixed else -9.0]), jnp.array([3.0, 5.0])
    actual = derivatives(loss)(*args)
    expected = derivatives(reference)(*args)
    for got, want in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-13, atol=0)


def test_grad_of_vmapped_conditional_cube():
    def cube(x):
        return k.call_if(x > 0, lambda t: t**3, x, shape=(), dtype=x.dtype)

    def loss(x):
        return jnp.sum(jax.vmap(cube)(x))

    x = jnp.array([-2.0, 0.0, 3.0])
    np.testing.assert_array_equal(jax.grad(loss)(x), [0, 0, 27])


def test_grad_of_vmapped_sparse_tiled_selection():
    import structax as stx
    from structax.families.tiled import tiled_kernel

    def loss(points):
        kernel = tiled_kernel(lambda x, y: k.sqrt(x[:, None]) * k.sqrt(y[None, :]), points)
        mask = stx.sparse(jnp.array([1.0, 2.0, -1.0]), jnp.arange(3), jnp.array([1, 2, 1]), (3, 3))
        weighted = stx.tensor_ops.multiply(kernel, mask)

        def row(i):
            return (stx.selection(i, 3) @ weighted).matvec(jnp.array([1.0, 1.0, 3.0]))

        return jax.vmap(row)(jnp.array([[1], [2], [1]])).sum()

    # The unselected first row has a singular square root derivative.
    points = jnp.array([0.0, 4.0, 9.0])
    value, gradient = jax.jit(jax.value_and_grad(loss))(points)
    np.testing.assert_allclose(value, 66.0)
    np.testing.assert_allclose(gradient, [0, 11 * 3 / 4, 11 * 2 / 6])


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64, jnp.complex64, jnp.complex128])
def test_outer_grad_of_vmapped_callback_with_singular_lanes_and_captures(dtype):
    def lane(x, scale):
        return k.call_if(x.real > 0, lambda t: scale * jnp.sqrt(t), x, shape=(), dtype=x.dtype)

    def reference(x, scale):
        active = x.real > 0
        return jnp.where(active, scale * jnp.sqrt(jnp.where(active, x, 1)), 0)

    def derivatives(f):
        def loss(x, scale):
            return jax.vmap(f)(x, scale).real.sum()

        grad = jax.grad(loss, (0, 1))

        def hvp(x, scale):
            return jax.jvp(grad, (x, scale), (jnp.ones_like(x), jnp.ones_like(scale)))[1]

        @jax.jit
        def evaluate(x, scale):
            third = jax.jvp(hvp, (x, scale), (jnp.ones_like(x), jnp.ones_like(scale)))[1]
            return grad(x, scale), hvp(x, scale), third

        return evaluate

    x = jnp.array([0.0, -1.0, 4.0], dtype=dtype)
    scale = jnp.array([1.0, 2.0, 3.0], dtype=dtype)
    if jnp.iscomplexobj(x):
        x = x.at[2].add(2j)
        scale = scale + 1j
    actual = derivatives(lane)(x, scale)
    expected = derivatives(reference)(x, scale)
    tol = 2e-6 if x.real.dtype == jnp.float32 else 2e-13
    for got, want in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(got[:2], 0)
        np.testing.assert_allclose(got, want, rtol=tol, atol=tol)


def test_outer_grad_with_shared_capture_and_integer_argument():
    def loss(x, scale):
        def lane(i):
            return k.call_if(
                i > 0, lambda a, j: scale * jnp.sqrt(a[j]), x, i, shape=(), dtype=x.dtype
            )

        return jax.vmap(lane)(jnp.array([0, 1, 2, 1])).sum()

    x = jnp.array([0.0, 4.0, 9.0])
    dx, ds = jax.jit(jax.grad(loss, (0, 1)))(x, 6.0)
    np.testing.assert_array_equal(dx, [0, 3, 1])
    np.testing.assert_array_equal(ds, 7)
