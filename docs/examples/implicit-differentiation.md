# Tune a regularizer by differentiating through the optimum

Many models are defined by an optimization: the weights w\*(λ) minimize a training
objective for a hyperparameter λ. Tuning λ by gradient needs dw\*/dλ, and the implicit
function theorem gives it without unrolling the solver. At the optimum the gradient of
the objective L is zero, so differentiating ∇L(w\*(λ), λ) = 0 gives

$$
\frac{dw^*}{d\lambda} = -H^{-1} \frac{\partial \nabla L}{\partial \lambda},
\qquad H = \nabla^2_{w} L(w^*, \lambda),
$$

one more solve with the Hessian at the optimum. `structax.implicit.minimize` finds w\*
with Newton steps and supplies this derivative to `jax.grad` or `torch.autograd`. Write
the Hessian as a structured operator, and both the Newton steps and the derivative use
its structure.

**You will use:** [`implicit.minimize`](../reference/implicit.md) with a `hessian`,
`stx.diag` and `stx.low_rank`, and `jax.grad` or `torch.autograd` through the optimum.

## A regularizer for logistic regression

L2-regularized logistic regression with p = 200 features and only n = 40 training
points minimizes

$$
L(w, \lambda) = \sum_{i=1}^{n} \log\!\left(1 + e^{-t_i a_i^{\mathsf T} w}\right) + \frac{\lambda}{2} \|w\|^2,
\qquad
H = \lambda I + A^{\mathsf T} D A,
$$

with D the diagonal of σ(zᵢ)(1 − σ(zᵢ)). H is 200 × 200, but AᵀDA has rank 40, so every
solve with H goes through the Woodbury identity on a 40 × 40 core. The outer problem
chooses λ to minimize the logistic loss on 200 validation points.

=== "JAX"

    ```python
    import jax
    import jax.numpy as jnp
    import numpy as np

    import structax as stx
    from structax.implicit import minimize

    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(0)
    n, n_val, p = 40, 200, 200
    truth = np.zeros(p)
    truth[:10] = 2 * rng.standard_normal(10)
    A, A_val = rng.standard_normal((n, p)), rng.standard_normal((n_val, p))
    t = np.where(A @ truth + 0.5 * rng.standard_normal(n) > 0, 1.0, -1.0)
    t_val = np.where(A_val @ truth > 0, 1.0, -1.0)


    def objective(w, lam):
        return jnp.sum(jnp.logaddexp(0, -t * (A @ w))) + lam / 2 * w @ w


    def hessian(w, lam):
        s = jax.nn.sigmoid(t * (A @ w))
        root_d = jnp.sqrt(s * (1 - s))
        return stx.diag(jnp.full(p, lam), stx.positive_definite) + stx.low_rank(A.T * root_d)


    def validation_loss(log_lam):
        w = minimize(objective, jnp.zeros(p), jnp.exp(log_lam), hessian=hessian).value
        return jnp.mean(jnp.logaddexp(0, -t_val * (A_val @ w)))


    value_and_grad = jax.jit(jax.value_and_grad(validation_loss))
    log_lam = 0.0
    print(f"λ = 1: validation loss {value_and_grad(log_lam)[0]:.3f}")
    for _ in range(12):
        log_lam = log_lam - 30 * value_and_grad(log_lam)[1]
    print(f"λ = {np.exp(log_lam):.1f}: validation loss {value_and_grad(log_lam)[0]:.3f}")
    ```

    ```text
    λ = 1: validation loss 0.772
    λ = 31.9: validation loss 0.655
    ```

    ??? success "Checked by finite differences of a dense Newton fit"

        ```python
        def fit_by_hand(lam):
            w = np.zeros(p)
            for _ in range(30):
                s = 1 / (1 + np.exp(-t * (A @ w)))
                gradient = -A.T @ (t * (1 - s)) + lam * w
                w -= np.linalg.solve(A.T @ (A * (s * (1 - s))[:, None]) + lam * np.eye(p), gradient)
            return w


        def validation_by_hand(log_lam):
            w = fit_by_hand(np.exp(log_lam))
            return np.mean(np.logaddexp(0, -t_val * (A_val @ w)))


        value, gradient = value_and_grad(0.0)
        by_differences = (validation_by_hand(1e-5) - validation_by_hand(-1e-5)) / 2e-5
        np.testing.assert_allclose(value, validation_by_hand(0.0), rtol=1e-12)
        np.testing.assert_allclose(gradient, by_differences, rtol=1e-6)
        ```

=== "PyTorch"

    ```python
    # pip install "structax[torch]"
    import numpy as np
    import torch

    import structax as stx
    from structax.implicit import minimize

    rng = np.random.default_rng(0)
    n, n_val, p = 40, 200, 200
    truth = np.zeros(p)
    truth[:10] = 2 * rng.standard_normal(10)
    A, A_val = rng.standard_normal((n, p)), rng.standard_normal((n_val, p))
    t = np.where(A @ truth + 0.5 * rng.standard_normal(n) > 0, 1.0, -1.0)
    t_val = np.where(A_val @ truth > 0, 1.0, -1.0)
    A, A_val, t, t_val = map(torch.tensor, (A, A_val, t, t_val))


    def objective(w, lam):
        return torch.nn.functional.softplus(-t * (A @ w)).sum() + lam / 2 * w @ w


    def hessian(w, lam):
        s = torch.sigmoid(t * (A @ w))
        root_d = torch.sqrt(s * (1 - s))
        prior = stx.diag(lam * torch.ones(p, dtype=torch.float64), stx.positive_definite)
        return prior + stx.low_rank(A.T * root_d)


    def validation_loss(log_lam):
        start = torch.zeros(p, dtype=torch.float64)
        w = minimize(objective, start, log_lam.exp(), hessian=hessian).value
        return torch.nn.functional.softplus(-t_val * (A_val @ w)).mean()


    log_lam = torch.zeros((), dtype=torch.float64, requires_grad=True)
    print(f"λ = 1: validation loss {validation_loss(log_lam):.3f}")
    for _ in range(12):
        (gradient,) = torch.autograd.grad(validation_loss(log_lam), log_lam)
        log_lam = (log_lam - 30 * gradient).detach().requires_grad_()
    print(f"λ = {log_lam.exp():.1f}: validation loss {validation_loss(log_lam):.3f}")
    ```

    ```text
    λ = 1: validation loss 0.772
    λ = 31.9: validation loss 0.655
    ```

    ??? success "Checked by finite differences of a dense Newton fit"

        ```python
        def fit_by_hand(lam):
            w = torch.zeros(p, dtype=torch.float64)
            for _ in range(30):
                s = torch.sigmoid(t * (A @ w))
                gradient = -A.T @ (t * (1 - s)) + lam * w
                H = A.T @ (A * (s * (1 - s))[:, None]) + lam * torch.eye(p, dtype=torch.float64)
                w = w - torch.linalg.solve(H, gradient)
            return w


        def validation_by_hand(log_lam):
            w = fit_by_hand(np.exp(log_lam))
            return torch.nn.functional.softplus(-t_val * (A_val @ w)).mean()


        start = torch.zeros((), dtype=torch.float64, requires_grad=True)
        (gradient,) = torch.autograd.grad(validation_loss(start), start)
        by_differences = (validation_by_hand(1e-5) - validation_by_hand(-1e-5)) / 2e-5
        torch.testing.assert_close(gradient, by_differences, rtol=1e-6, atol=0)
        ```

The validation loss falls as λ moves from 1 to about 32. Each evaluation runs Newton to
a gradient norm of 10⁻¹⁰; `minimize` returns `NOT_CONVERGED` and a NaN value if it does
not get there, so a failed inner solve can never pass for an optimum.

## What Structax did

Each Newton step and the derivative are solves with H, and each goes through the
Woodbury identity:

```python
import numpy as np

import structax as stx

H = stx.diag(np.ones(200), stx.positive_definite) + stx.low_rank(np.zeros((200, 40)))
plan = stx.explain(stx.solve(H, np.zeros(200)), names={H: "H"}, brief=True)
print("\n".join(plan.splitlines()[:2]))
```

```text
solve(H, y)
  woodbury  (H)  [update H.terms[1]]
```

The derivative of the validation loss V needs one more solve at the optimum:
dV/dλ = −∇V(w\*)ᵀ H⁻¹ w\*, because ∂∇L/∂λ = w\*. Newton's iterations are never
differentiated, so the cost of a gradient does not grow with the number of Newton steps.

## Entropic optimal transport

`structax.implicit.find_root` does the same for a system of equations. Entropic optimal
transport between marginals a and b with cost C and regularization ε has the plan
Πᵢⱼ = exp((αᵢ + βⱼ − Cᵢⱼ)/ε), where the duals α and β make the marginals of Π equal a
and b (Cuturi, 2013). Fixing the last entry of β to zero removes the one redundant
equation, and the Jacobian of the marginal equations is then the positive definite
block matrix

$$
\frac{1}{\varepsilon} \begin{bmatrix} \operatorname{diag}(a) & \Pi_r \\ \Pi_r^{\mathsf T} & \operatorname{diag}(b_r) \end{bmatrix},
$$

with r the retained columns. Differentiating the transport plan with respect to the cost
is one solve with this Jacobian, with no differentiation through the iterations.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx
from structax.implicit import find_root

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
m, n, eps = 40, 30, 0.1
X, Y = rng.uniform(size=(m, 2)), rng.uniform(size=(n, 2))
cost = jnp.asarray(((X[:, None] - Y[None]) ** 2).sum(-1))
a, b = jnp.full(m, 1 / m), jnp.full(n, 1 / n)
direction = jnp.asarray(rng.standard_normal((m, n)))


def transport(dual, cost):
    beta = jnp.pad(dual[m:], (0, 1))
    return jnp.exp((dual[:m, None] + beta - cost) / eps)


def residual(dual, cost):
    pi = transport(dual, cost)
    return jnp.concatenate([pi.sum(axis=1) - a, (pi.sum(axis=0) - b)[:-1]])


def jacobian(dual, cost):
    pi = transport(dual, cost)
    cross = stx.dense(pi[:, :-1])
    rows, cols = stx.diag(pi.sum(axis=1)), stx.diag(pi[:, :-1].sum(axis=0))
    return stx.assume(stx.block([[rows, cross], [cross.H, cols]]) / eps, stx.positive_definite)


def plan(cost):
    limits = stx.Limits(form=(m + n - 1) ** 2)
    start = jnp.zeros(m + n - 1)
    dual = find_root(residual, start, cost, jacobian=jacobian, atol=1e-13, limits=limits)
    return transport(dual.value, cost)


pi, tangent = jax.jvp(plan, (cost,), (direction,))
derivative = jnp.sum(tangent * cost + pi * direction)
print(f"transport cost {jnp.sum(pi * cost):.4f}, its derivative {derivative:.4f}")
```

```text
transport cost 0.0916, its derivative -0.0755
```

??? success "Checked against Sinkhorn and finite differences"

    ```python
    def sinkhorn(c, iterations=2000):
        kernel = np.exp(-np.asarray(c) / eps)
        v = np.ones(n)
        for _ in range(iterations):
            u = np.asarray(a) / (kernel @ v)
            v = np.asarray(b) / (kernel.T @ u)
        return u[:, None] * kernel * v


    step = 1e-6
    np.testing.assert_allclose(pi, sinkhorn(cost), atol=1e-12)
    forward, backward = sinkhorn(cost + step * direction), sinkhorn(cost - step * direction)
    by_differences = (forward - backward) / (2 * step)
    np.testing.assert_allclose(tangent, by_differences, atol=1e-8)
    ```

The Jacobian can be any operator Structax can solve with. In a time-stepping problem,
where each step couples only to the one before it, return it as
`stx.block_bidiagonal(diagonal, off_diagonal)`; its blocks may be structured, such as
`diag + low_rank` or `kron`, and `implicit.find_root` then solves with it without forming
it ([Operators and queries](../guide/operators-and-queries.md#a-block-bidiagonal-operator-with-structured-blocks)).

## References

- Steven G. Krantz and Harold R. Parks, *The Implicit Function Theorem: History,
  Theory, and Applications*, Birkhäuser 2002.
  [doi:10.1007/978-1-4612-0059-8](https://doi.org/10.1007/978-1-4612-0059-8)
- Yoshua Bengio, *Gradient-based optimization of hyperparameters*, Neural Computation
  2000. [doi:10.1162/089976600300015187](https://doi.org/10.1162/089976600300015187)
- Mathieu Blondel, Quentin Berthet, Marco Cuturi, Roy Frostig, Stephan Hoyer, Felipe
  Llinares-López, Fabian Pedregosa and Jean-Philippe Vert, *Efficient and modular
  implicit differentiation*, NeurIPS 2022.
  [arXiv:2105.15183](https://arxiv.org/abs/2105.15183)
- Marco Cuturi, *Sinkhorn distances: lightspeed computation of optimal transport*,
  NeurIPS 2013. [arXiv:1306.0895](https://arxiv.org/abs/1306.0895)
- William W. Hager, *Updating the inverse of a matrix*, SIAM Review 1989.
  [doi:10.1137/1031049](https://doi.org/10.1137/1031049)

## Next

- [GP hyperparameters](gp-hyperparameters.md): hyperparameters of a model with a closed
  form, tuned with the same derivatives of solves and log determinants.
- [Derivatives](../guide/derivatives.md): how implicit derivatives are computed.
