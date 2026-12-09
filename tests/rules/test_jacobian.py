"""Slice 3b: Jacobians and Hessians as operators known by their action.

Every reference is computed densely with jax.jacfwd or jax.hessian; Structax must
agree without forming J or H.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx

jax.config.update("jax_enable_x64", True)

rng = np.random.default_rng(9)

n, m = 30, 50  # parameters, residuals

inputs = jnp.asarray(rng.standard_normal((m, n)) / np.sqrt(n))

targets = jnp.asarray(rng.standard_normal(m))

theta = jnp.asarray(0.1 * rng.standard_normal(n))

damping = 0.5

cg = stx.CG(rtol=1e-12)


def residual(theta, inputs, targets):
    """A small nonlinear least-squares model: r(θ) = tanh(X θ) − y."""
    return jnp.tanh(inputs @ theta) - targets


def loss(theta, inputs, targets):
    """The regularized nonlinear least-squares loss ½‖r(θ)‖² + ½ θᵀθ, positive definite
    near the test points but not everywhere."""
    r = residual(theta, inputs, targets)
    return 0.5 * r @ r + 0.5 * theta @ theta


def dense_jacobian(theta):
    return jax.jacfwd(residual)(theta, inputs, targets)


def test_jacobian_acts_and_its_adjoint_acts():
    J = stx.jacobian(residual, theta, inputs, targets)
    v, u = jnp.asarray(rng.standard_normal(n)), jnp.asarray(rng.standard_normal(m))
    assert J.shape == (m, n)
    np.testing.assert_allclose(stx.compute(stx.apply(J, v)), dense_jacobian(theta) @ v)
    np.testing.assert_allclose(stx.compute(stx.apply(J.H, u)), dense_jacobian(theta).T @ u)


def test_gauss_newton_step_by_cg_without_forming():
    J = stx.jacobian(residual, theta, inputs, targets)
    G = stx.assume(J.H @ J + damping * stx.identity(n), stx.positive_definite)
    g = jnp.asarray(rng.standard_normal(n))
    step = stx.compute(stx.solve(G, g, method=cg), limits=stx.Limits(form=0), return_result=True)
    jd = dense_jacobian(theta)
    expected = jnp.linalg.solve(jd.T @ jd + damping * jnp.eye(n), g)
    assert step.ok
    np.testing.assert_allclose(step.value, expected, rtol=1e-8)


def test_an_exact_gauss_newton_solve_says_what_would_work():
    J = stx.jacobian(residual, theta, inputs, targets)
    G = stx.assume(J.H @ J + damping * stx.identity(n), stx.positive_definite)
    with pytest.raises(stx.PlanningError, match=r"method=stx\.CG\(\)"):
        stx.plan(stx.solve(G, jnp.ones(n)), limits=stx.Limits(form=0))


def test_hessian_solve_logdet_and_trace():
    # A Hessian is only Hermitian in general; this loss is convex near theta, as promised.
    H = stx.assume(stx.hessian(loss, theta, inputs, targets), stx.positive_definite)
    dense = jax.hessian(loss)(theta, inputs, targets)
    g = jnp.asarray(rng.standard_normal(n))
    key = jax.random.key(0)
    step, logdet, trace = stx.compute(
        (
            stx.solve(H, g, method=cg),
            stx.logdet(H, method=stx.SLQ(probes=200, steps=n), key=key),
            stx.trace(H, method=stx.Hutchinson(400), key=key),
        ),
        return_result=True,
    )
    assert step.ok
    np.testing.assert_allclose(step.value, jnp.linalg.solve(dense, g), rtol=1e-8)
    for answer, exact in ((logdet, jnp.linalg.slogdet(dense)[1]), (trace, jnp.trace(dense))):
        assert answer.ok
        assert abs(answer.value - exact) <= 5 * answer.diagnostics.standard_error


def test_hessian_is_promised_hermitian():
    H = stx.hessian(loss, theta, inputs, targets)
    assert stx.hermitian in stx.rules.infer(H, stx.rules.default_rules)


def test_gradient_with_respect_to_model_parameters():
    """d/dX of gᵀ (Jᵀ J + λ I)⁻¹ g, through the CG adjoint, never differentiating the loop."""
    g = jnp.asarray(rng.standard_normal(n))

    def structured(inputs):
        J = stx.jacobian(residual, theta, inputs, targets)
        G = stx.assume(J.H @ J + damping * stx.identity(n), stx.positive_definite)
        return stx.compute(stx.quad(stx.inv(G), g, method=cg))

    def dense(inputs):
        jd = jax.jacfwd(residual)(theta, inputs, targets)
        return g @ jnp.linalg.solve(jd.T @ jd + damping * jnp.eye(n), g)

    np.testing.assert_allclose(jax.grad(structured)(inputs), jax.grad(dense)(inputs), rtol=1e-6)
    np.testing.assert_allclose(
        jax.jit(jax.grad(structured))(inputs), jax.grad(dense)(inputs), rtol=1e-6
    )


def test_composes_with_block_diagonal_and_kronecker_products():
    H1 = stx.assume(stx.hessian(loss, theta, inputs, targets), stx.positive_definite)
    H2 = stx.assume(stx.hessian(loss, 2 * theta, inputs, targets), stx.positive_definite)
    d1 = jax.hessian(loss)(theta, inputs, targets)
    d2 = jax.hessian(loss)(2 * theta, inputs, targets)
    b = jnp.asarray(rng.standard_normal(2 * n))
    x = stx.compute(stx.solve(stx.block_diag(H1, H2), b, method=cg))
    np.testing.assert_allclose(x, jnp.linalg.solve(jax.scipy.linalg.block_diag(d1, d2), b))
    small = jnp.asarray([[2.0, 0.5], [0.5, 1.0]])
    v = jnp.asarray(rng.standard_normal(2 * n))
    product = stx.compute(stx.apply(stx.kron(stx.dense(small), H1), v))
    np.testing.assert_allclose(product, jnp.kron(small, d1) @ v)


def test_the_same_function_reuses_the_plan():
    J1 = stx.jacobian(residual, theta, inputs, targets)
    J2 = stx.jacobian(residual, theta + 1.0, inputs, targets)
    v = jnp.ones(n)
    assert stx.plan(stx.apply(J1, v)) is stx.plan(stx.apply(J2, v))


def test_torch_jacobian_and_gradient():
    torch = pytest.importorskip("torch")
    x = torch.tensor(np.asarray(inputs), requires_grad=True)
    t = torch.tensor(np.asarray(theta), requires_grad=True)
    y = torch.tensor(np.asarray(targets))

    def residual_torch(theta, inputs, targets):
        return torch.tanh(inputs @ theta) - targets

    J = stx.jacobian(residual_torch, t, x, y)
    v = torch.ones(n, dtype=torch.float64)
    answer = stx.compute(stx.apply(J.H @ J, v), limits=stx.Limits(form=0), return_result=True)
    assert answer.ok
    jd = dense_jacobian(theta)
    np.testing.assert_allclose(answer.value.detach().numpy(), jd.T @ jd @ jnp.ones(n), atol=1e-12)
    answer.value.sum().backward()

    def reference(theta, inputs):
        jd = jax.jacfwd(residual)(theta, inputs, targets)
        return (jd.T @ jd @ jnp.ones(n)).sum()

    dt, dx = jax.grad(reference, argnums=(0, 1))(theta, inputs)
    np.testing.assert_allclose(t.grad.numpy(), dt, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(x.grad.numpy(), dx, rtol=1e-8, atol=1e-12)
