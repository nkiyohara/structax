<!-- generated-from: notebooks/implicit_differentiation.py -->

# Tune a regularizer by differentiating through the optimum

<div class="notebook-actions" markdown>

[Open in Colab](https://colab.research.google.com/github/nkiyohara/structax/blob/main/notebooks/implicit_differentiation.ipynb){ .md-button .md-button--primary .notebook-colab target="_blank" rel="noopener" }
[Download .ipynb](https://raw.githubusercontent.com/nkiyohara/structax/main/notebooks/implicit_differentiation.ipynb){ .md-button .notebook-download download="implicit_differentiation.ipynb" }

</div>

Many models are defined by an optimization: the weights $w^*(\lambda)$ minimize a
training objective for a hyperparameter $\lambda$. Choosing $\lambda$ well is a
*bilevel* problem: an outer loss, measured on held-out data, depends on $\lambda$ only
through the inner optimum. Tuning $\lambda$ by gradient needs $dw^*/d\lambda$, how the
optimum moves when the hyperparameter is nudged.

One way is to unroll the inner solver and differentiate through every iteration. It
stores every iterate, and its derivative is only as accurate as the last iterate. The
implicit function theorem gives the derivative from the optimum alone. At the optimum
the gradient of the objective $L$ is zero, for every $\lambda$:
$\nabla L(w^*(\lambda), \lambda) = 0$. Differentiating that identity in $\lambda$
gives

$$
\frac{dw^*}{d\lambda} = -H^{-1} \frac{\partial \nabla L}{\partial \lambda},
\qquad H = \nabla^2_{w} L(w^*, \lambda),
$$

one more solve with the Hessian at the optimum, however many steps the solver took.
`structax.implicit.minimize` finds $w^*$ with Newton steps and supplies this derivative
to `jax.grad` or `torch.autograd`. Write the Hessian as a structured operator, and both
the Newton steps and the derivative use its structure.

**You'll use:** `implicit.minimize` and `implicit.find_root`
([Implicit functions](../reference/implicit.md)) with a `hessian` or `jacobian` built
from `stx.diag`, `stx.low_rank` and `stx.block` ([Operators](../reference/operators.md)),
and `jax.grad`, `jax.jvp` or `torch.autograd` through the solution.

**Hardware:** CPU. A GPU is optional, for larger dimensions.

## A regularizer for logistic regression

L2-regularized logistic regression with $p = 200$ features and only $n = 40$ training
points minimizes

$$
L(w, \lambda) = \sum_{i=1}^{n} \log\!\left(1 + e^{-t_i a_i^{\mathsf T} w}\right)
+ \frac{\lambda}{2} \|w\|^2,
\qquad
H = \lambda I + A^{\mathsf T} D A,
$$

with $D$ the diagonal of $\sigma(z_i)(1 - \sigma(z_i))$. With five times more features
than points, the fit interpolates the training labels unless $\lambda$ holds it back:
too small a $\lambda$ overfits, too large a one shrinks every weight toward zero. The
outer problem chooses $\lambda$ to minimize the logistic loss on 200 validation
points.

$H$ is $200 \times 200$, but $A^{\mathsf T} D A$ has rank 40: a diagonal plus a low-rank
update. Every Newton step and the implicit derivative are solves with $H$, and
Structax plans each through the Woodbury identity on a $40 \times 40$ core. A plan
depends only on structure and shapes, so a stand-in with zeros shows it. The first
two lines of its explanation, which calls any queried operator $K$, name the rule:

```python
import jax
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)


@stx.compute
def newton_direction(lam, U, g):
    H = stx.diag(lam, stx.positive_definite) + stx.low_rank(U)  # Λ + UUᵀ
    return stx.inv(H) @ g


stand_in = np.ones(200), np.zeros((200, 40)), np.zeros(200)
plan = newton_direction.plan(*stand_in).explain(brief=True)
print("\n".join(plan.splitlines()[:2]))
```

```text
solve(K, y)
  woodbury  (K)  [update: K.terms[1]]
```

`.diagram` draws the program the solve compiles to, as a Mermaid flowchart with one
node per array operation and its cost in the diagram's own size symbols: here
$n = 200$ and $m = 40$. Paste it into a Mermaid viewer to see the graph. The one
factorization is the `cholesky` of the $m \times m$ core, $m^3/3$ flops, and the
costliest node, the product $U^{\mathsf T} \Lambda^{-1} U$ that forms the core, is
marked `hot`. A `where` on the diagonal keeps zero or nonfinite entries out
of the divisor. The solve still fails if any such entry occurs. Nothing of
size $n \times n$ appears.

```python
print(newton_direction.diagram(*stand_in))
```

```text
flowchart LR
  v0["lam: f64[n]"]
  v1["U: f64[n, m]"]
  v2["g: f64[n]"]
  v3["isfinite<br/>n FLOPs"]
  v4["constant<br/>0"]
  v5["ne<br/>n FLOPs"]
  v6["logical_and<br/>n FLOPs"]
  v7["constant<br/>1"]
  v8["where<br/>n FLOPs"]
  v9["div<br/>n FLOPs<br/>! unresolved<br/>! positive_definite"]
  v10["constant<br/>-1"]
  v11["transpose"]
  v12["matmul<br/>m·n FLOPs"]
  v13["eye"]
  v14["getitem"]
  v15["div<br/>m·n FLOPs<br/>! unresolved<br/>! positive_definite"]
  v16["matmul<br/>m²·n FLOPs"]:::hot
  v17["add<br/>m² FLOPs"]
  v18["cholesky<br/>1/3·m³ FLOPs<br/>! positive_definite<br/>! finite"]
  v19["solve_triangular<br/>m² FLOPs<br/>! unresolved"]
  v20["solve_triangular<br/>m² FLOPs<br/>! unresolved"]
  v21["matmul<br/>m·n FLOPs"]
  v22["div<br/>n FLOPs"]
  v23["mul<br/>n FLOPs"]
  v24["add<br/>n FLOPs<br/>! unresolved<br/>! positive_definite<br/>! finite<br/>! residual"]
  v25["output 0"]
  v0 --> v3
  v0 --> v5
  v4 --> v5
  v3 --> v6
  v5 --> v6
  v6 --> v8
  v0 --> v8
  v7 --> v8
  v2 --> v9
  v8 --> v9
  v1 --> v11
  v11 --> v12
  v9 --> v12
  v8 --> v14
  v1 --> v15
  v14 --> v15
  v11 --> v16
  v15 --> v16
  v13 --> v17
  v16 --> v17
  v17 --> v18
  v18 --> v19
  v12 --> v19
  v18 --> v20
  v19 --> v20
  v1 --> v21
  v20 --> v21
  v21 --> v22
  v8 --> v22
  v10 --> v23
  v22 --> v23
  v9 --> v24
  v23 --> v24
  v24 --> v25
  classDef hot fill:#ffdfac,stroke:#a45a00,stroke-width:2px
```

The same model in JAX and in PyTorch. `validation_loss` solves the inner problem to
a gradient norm of $10^{-10}$ and returns the outer loss; twelve steps of gradient
descent on $\log \lambda$ then tune the regularizer. The objective is strictly convex
for $\lambda > 0$, so a stationary point is the minimum, and `verify_minimum=False`
skips the inertia certificate that `minimize` otherwise computes to prove it.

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
        w = minimize(objective, jnp.zeros(p), jnp.exp(log_lam), hessian=hessian, verify_minimum=False)
        return jnp.mean(jnp.logaddexp(0, -t_val * (A_val @ w)))


    value_and_grad = jax.jit(jax.value_and_grad(validation_loss))
    log_lam = 0.0
    path = [log_lam]
    print(f"λ = 1: validation loss {value_and_grad(log_lam)[0]:.3f}")
    for _ in range(12):
        log_lam = log_lam - 30 * value_and_grad(log_lam)[1]
        path.append(log_lam)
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

    To see the whole outer problem, evaluate the validation loss and its implicit
    derivative over a grid of $\lambda$, and compare the derivative with central
    differences of the loss. `jax.vmap` runs the 41 inner solves as one batch.

    ```python
    plot_log_lams = np.linspace(np.log(0.1), np.log(1e4), 41)
    plot_losses, plot_slopes = map(
        np.asarray, jax.jit(jax.vmap(jax.value_and_grad(validation_loss)))(plot_log_lams)
    )
    plot_path = np.exp(np.asarray(path))
    plot_path_losses = np.array([value_and_grad(s)[0] for s in path])
    step = 1e-4
    plot_differences = np.array(
        [
            (value_and_grad(s + step)[0] - value_and_grad(s - step)[0]) / (2 * step)
            for s in plot_log_lams[::4]
        ]
    )
    best = np.argmin(plot_losses)
    print(f"best λ on the grid: {np.exp(plot_log_lams[best]):.1f}, loss {plot_losses[best]:.3f}")
    agree = np.abs(plot_slopes[::4] - plot_differences).max() < 1e-6
    print(f"implicit derivatives within 1e-6 of central differences: {agree}")
    ```

    ```text
    best λ on the grid: 31.6, loss 0.655
    implicit derivatives within 1e-6 of central differences: True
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
        w = minimize(objective, start, log_lam.exp(), hessian=hessian, verify_minimum=False)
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

Both frameworks take the same twelve steps: the validation loss falls as $\lambda$
moves from 1 to about 32. Each evaluation runs Newton to a gradient norm of
$10^{-10}$; `minimize` returns `NOT_CONVERGED` and a NaN value if it does not get
there, so a failed inner solve can never pass for an optimum.

![Tuning λ through the optimum of a logistic regression](../figures/examples/implicit-diff-regularizer-light.svg#only-light)
![Tuning λ through the optimum of a logistic regression](../figures/examples/implicit-diff-regularizer-dark.svg#only-dark)

On the left, the loss falls steeply from $\lambda = 1$, where the fit overfits, to a
shallow minimum near $\lambda = 32$, then rises toward $\log 2 \approx 0.693$, the loss of
a classifier that predicts nothing, as the regularizer shrinks every weight to zero. The gradient
steps take long strides while the slope is steep and slow down as it flattens. On
the right, the implicit derivative agrees with central differences of the loss at
every $\lambda$, and crosses zero at the minimum.

**What Structax did.** The derivative of the validation loss $V$ needs one more solve
at the optimum: $dV/d\lambda = -\nabla V(w^*)^{\mathsf T} H^{-1} w^*$, because
$\partial \nabla L / \partial \lambda = w^*$. Like each Newton step, that solve goes
through Woodbury on the $40 \times 40$ core. Newton's iterations are never
differentiated, so the cost of a gradient does not grow with the number of Newton
steps.

## Entropic optimal transport

`structax.implicit.find_root` does the same for a system of equations. Entropic optimal
transport moves mass $a$ on $m$ points onto mass $b$ on $n$ points at cost $C$, blurred
by a regularization $\varepsilon$; its plan is
$\Pi_{ij} = \exp((\alpha_i + \beta_j - C_{ij})/\varepsilon)$, where the duals $\alpha$
and $\beta$ make the marginals of $\Pi$ equal $a$ and $b$ (Cuturi, 2013). Sinkhorn's
algorithm finds the duals by rescaling rows and columns in turn; the derivative of
the plan with respect to the cost is wanted, for example, when the transport cost
is a loss.

Fixing the last entry of $\beta$ to zero removes the one redundant equation, and the
Jacobian of the marginal equations is then the positive definite block matrix

$$
\frac{1}{\varepsilon} \begin{bmatrix} \operatorname{diag}(a) & \Pi_r \\
\Pi_r^{\mathsf T} & \operatorname{diag}(b_r) \end{bmatrix},
$$

with $r$ the retained columns. Differentiating the transport plan with respect to the
cost is one solve with this Jacobian, with no differentiation through the iterations.

=== "JAX"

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
        limits = stx.Limits(max_dense_entries=(m + n - 1) ** 2)
        start = jnp.zeros(m + n - 1)
        dual = find_root(residual, start, cost, jacobian=jacobian, atol=1e-13, limits=limits)
        return transport(dual, cost)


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

    Compare with unrolling: run $k$ Sinkhorn iterations as JAX code and push the same
    direction through all of them with `jax.jvp`. Both the transport cost and its
    derivative are then only as accurate as the $k$-th iterate, and reverse mode would
    store every iterate.

    ```python
    def unrolled(cost, iterations):
        kernel = jnp.exp(-cost / eps)

        def sweep(v, _):
            return b / (kernel.T @ (a / (kernel @ v))), None

        v = jax.lax.scan(sweep, jnp.ones(n), length=iterations)[0]
        pi_k = (a / (kernel @ v))[:, None] * kernel * v
        return jnp.sum(pi_k * cost)


    transport_cost = jnp.sum(pi * cost)
    unrolled_iterations = np.arange(1, 80, 3)
    unrolled_errors = []
    for iterations in unrolled_iterations:
        value_k, derivative_k = jax.jvp(lambda c: unrolled(c, int(iterations)), (cost,), (direction,))
        unrolled_errors.append(
            (
                abs(value_k - transport_cost) / transport_cost,
                abs(derivative_k - derivative) / abs(derivative),
            )
        )
    unrolled_errors = np.array(unrolled_errors)
    for iterations, (cost_error, derivative_error) in zip(unrolled_iterations, unrolled_errors):
        if iterations in (10, 40):
            print(
                f"{iterations} iterations: relative error of the cost {cost_error:.0e}, "
                f"of its derivative {derivative_error:.0e}"
            )
    ```

    ```text
    10 iterations: relative error of the cost 6e-04, of its derivative 5e-04
    40 iterations: relative error of the cost 1e-09, of its derivative 1e-08
    ```

![Unrolled Sinkhorn against the implicit derivative](../figures/examples/implicit-diff-unrolled-sinkhorn-light.svg#only-light)
![Unrolled Sinkhorn against the implicit derivative](../figures/examples/implicit-diff-unrolled-sinkhorn-dark.svg#only-dark)

Both errors fall geometrically, a straight line on this scale, at the rate of
Sinkhorn's iteration, and the derivative's error trails the cost's: a loop stopped
when the value looks converged can still return a poorer gradient. The rate slows
sharply as $\varepsilon$ shrinks, and reverse mode through the loop stores every
iterate. The implicit derivative costs one solve with the $69 \times 69$ Jacobian,
whatever the number of iterations, and is exact to the tolerance of `find_root`.

The Jacobian can be any operator Structax can solve with. In a time-stepping problem,
where each step couples only to the one before it, return it as
`stx.structures.block_bidiagonal(diagonal, off_diagonal)`; its blocks may be
structured, such as `diag + low_rank` or `kron`, and `implicit.find_root` then solves
with it without forming it; see "A block bidiagonal operator with structured blocks"
in [Operators and queries](../guide/operators-and-queries.md).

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
- [Optimal transport and Bures geometry](optimal-transport-bures.md): entropic transport
  and its regularization in more depth.
- [Derivatives](../guide/derivatives.md): how implicit derivatives are computed.
