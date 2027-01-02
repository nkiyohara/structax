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
