<!-- generated-from: notebooks/gp_hyperparameters.py -->

# Fit Gaussian-process hyperparameters on 10,000 points

<div class="notebook-actions" markdown>

[Open in Colab](https://colab.research.google.com/github/nkiyohara/structax/blob/main/notebooks/gp_hyperparameters.ipynb){ .md-button .md-button--primary .notebook-colab target="_blank" rel="noopener" }
[Download .ipynb](https://raw.githubusercontent.com/nkiyohara/structax/main/notebooks/gp_hyperparameters.ipynb){ .md-button .notebook-download download="gp_hyperparameters.ipynb" }

</div>

A Gaussian process fits a curve through noisy data, and three numbers decide what
that curve looks like: a **length scale** $\ell$ (how quickly the function can wiggle),
an **amplitude** $a$ (how far it strays from zero) and a **noise level** $\sigma$ (how
much of the scatter is measurement error rather than signal). The standard way to
choose them is to maximize the probability of the data under the model, the
*marginal likelihood*, with a gradient-based optimizer.

Random Fourier features (Rahimi and Recht, 2007) approximate a stationary kernel by
$k(x, x') \approx \varphi(x)^{\mathsf T} \varphi(x')$, with $m$ features
$\varphi_j(x) = a \sqrt{2/m}\,\cos(x\,w_j / \ell + b_j)$ for fixed random frequencies
$w_j$ and phases $b_j$. With $\Phi$ the $n \times m$ feature matrix of the
observations, the covariance of $n$ noisy observations is

$$
\sigma^2 K, \qquad K = I + \tilde\Phi \tilde\Phi^{\mathsf T}, \qquad \tilde\Phi = \Phi / \sigma,
$$

and the hyperparameters minimize the negative log marginal likelihood

$$
\operatorname{NLL}(\ell, a, \sigma)
  = \tfrac12 \left( \sigma^{-2} y^{\mathsf T} K^{-1} y + \log\det K + n \log 2\pi\sigma^2 \right).
$$

**Why structure matters.** $K$ is $n \times n$. At $n = 10{,}000$ a dense $K$ holds
$10^8$ entries, and factoring it costs about $3 \times 10^{11}$ operations, at
*every* evaluation of the objective. But $K$ is the identity plus a rank-$m$ term.
Structax sees that and answers both queries through the $m \times m$ core
$I + \tilde\Phi^{\mathsf T} \tilde\Phi$: the Woodbury identity for the solve and the
matrix determinant lemma for the log determinant, at $O(n m^2)$ cost. The gradient
is a few more solves with the same factor; no factorization is differentiated.

The Structax part is one function, `marginal_terms`, defined with the data below and
shared by every framework: it builds $K = I + \tilde\Phi \tilde\Phi^{\mathsf T}$ from
`stx.identity(n) + stx.low_rank(Phi)` and returns `stx.inv(K) @ y` and
`stx.logdet(K)`. It takes JAX arrays, PyTorch tensors or NumPy arrays and returns the
same kind. Only the automatic differentiation and the optimizer change: JAX with
SciPy's L-BFGS, PyTorch with `torch.optim.LBFGS`, and NumPy with a derivative-free
grid search.

**Hardware:** CPU. A GPU is optional, for larger networks or datasets.

**You will use:** [`stx.identity` and `stx.low_rank`](../reference/operators.md),
[`stx.inv` and `stx.logdet`](../reference/queries.md) in one `@stx.compute` function,
its `.explain`, `.cost` and `.diagram` ([planning](../reference/planning.md)), inside
`jax.value_and_grad` or `torch.autograd`, and
[`stx.use_backend("numpy")`](../reference/planning.md).

## The data and the features

Ten thousand noisy samples of $\sin x + 0.3 \sin 3x$ on $[0, 10]$, and 64 random
frequencies and phases. These NumPy arrays are shared by every framework below.

```python
import jax
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)  # float64 in every framework below
rng = np.random.default_rng(0)
n, m = 10_000, 64
x = rng.uniform(0, 10, n)
y = np.sin(x) + 0.3 * np.sin(3 * x) + 0.1 * rng.standard_normal(n)
w, b = rng.standard_normal(m), rng.uniform(0, 2 * np.pi, m)
print(f"a dense K would store {n * n:,} entries; the core I + ΦᵀΦ stores {m * m:,}")


@stx.compute
def marginal_terms(Phi, y):
    K = stx.identity(n) + stx.low_rank(Phi)  # I + ΦΦᵀ
    return stx.inv(K) @ y, stx.logdet(K)
```

```text
a dense K would store 100,000,000 entries; the core I + ΦᵀΦ stores 4,096
```

## The plan Structax makes

A plan depends only on the structure and the shapes, not on the values, so a
stand-in with zeros shows what Structax will do before any data is involved.
`.plan(...).explain()` prints the steps; `.cost(...)` counts their floating-point
operations.

```python
stand_in = np.zeros((n, m)), np.zeros(n)
print(marginal_terms.plan(*stand_in).explain(brief=True))
print(marginal_terms.cost(*stand_in))
```

```text
solve(K, y)
  woodbury  (K)  [update: K.terms[1]]
    apply_sum  (K)
      apply_leaf  (K.terms[0])
      apply_product  (intermediate of K)
        apply_leaf  (K.terms[1].factors[1])
        through_a_form  (intermediate of K)
          cholesky  (intermediate of K)  [shared by solve(K, y), logdet(K)]
            materialize_dense  (intermediate of K)  [shared by solve(K, y), logdet(K)]
              apply_leaf  (K.terms[1].factors[1])
          apply_product  (intermediate of K)
            solve_triangular  (intermediate of K)
            solve_triangular  (intermediate of K)
        apply_leaf  (K.terms[1].factors[0])
logdet(K)
  logdet_lowrank_update  (K)  [update: K.terms[1]]
    logdet_congruent  (K.terms[0])
      logabsdet_unitary  (K.terms[0])
    through_a_form  (intermediate of K)
      cholesky  (intermediate of K)  [shared]
      logdet_congruent  (intermediate of K)
        logabsdet_leaf  (intermediate of K)
stage         |    flops | stored entries | depth
factor        | 41067863 |          24581 |    10
solve(Phi, y) |  1321252 |          39226 |    27
logdet(Phi)   |      337 |            214 |    22
checks        |  3420128 |         790212 |    92
```

Read it from the top. `woodbury` answers the solve and `logdet_lowrank_update` the
log determinant, and both lean on **one** Cholesky factorization of the $64 \times 64$
core, marked `[shared by solve(K, y), logdet(K)]`. Forming and factoring that core is
the `factor` row, about $8 \times 10^7$ operations; a dense $K$ would need roughly
4,000 times as many, and storage for $10^8$ numbers.

`.diagram` draws the program that runs, one node per array operation, as a Mermaid
flowchart; paste it into any Mermaid viewer, or save it with
`diagram.save("plan.mmd")`. This one is small enough to read whole. The only
factorization is `cholesky` at $m^3/3$ flops, and the only work that grows with $n$
is the products with $\Phi$ (`matmul`, $nm^2$ for the core). The diagram names sizes
by its own symbols, here $n = 10{,}000$ and $m = 64$, and marks the costliest node and
the checks each output carries (`!`).

```python
print(marginal_terms.diagram(*stand_in))
```

```text
flowchart LR
  v0["Phi: f64[n, m]"]
  v1["y: f64[n]"]
  v2["constant<br/>-1"]
  v3["transpose"]
  v4["matmul<br/>m·n FLOPs"]
  v5["eye"]
  v6["matmul<br/>m²·n FLOPs"]:::hot
  v7["add<br/>m² FLOPs"]
  v8["cholesky<br/>1/3·m³ FLOPs<br/>! positive_definite<br/>! finite"]
  v9["solve_triangular<br/>m² FLOPs<br/>! unresolved"]
  v10["diagonal<br/>! finite"]
  v11["solve_triangular<br/>m² FLOPs<br/>! unresolved"]
  v12["matmul<br/>m·n FLOPs"]
  v13["mul<br/>n FLOPs"]
  v14["add<br/>n FLOPs<br/>! positive_definite<br/>! finite<br/>! unresolved<br/>! residual"]
  v15["constant<br/>2"]
  v16["constant<br/>0<br/>! positive_definite<br/>! unresolved"]
  v17["abs<br/>m FLOPs"]
  v18["log<br/>m FLOPs"]
  v19["sum<br/>m FLOPs"]
  v20["mul<br/>1 FLOP<br/>! positive_definite<br/>! unresolved"]
  v21["add<br/>1 FLOP<br/>! positive_definite<br/>! unresolved<br/>! finite"]
  v22["output 0"]
  v23["output 1"]
  v0 --> v3
  v3 --> v4
  v1 --> v4
  v3 --> v6
  v0 --> v6
  v5 --> v7
  v6 --> v7
  v7 --> v8
  v8 --> v9
  v4 --> v9
  v8 --> v10
  v8 --> v11
  v9 --> v11
  v0 --> v12
  v11 --> v12
  v2 --> v13
  v12 --> v13
  v1 --> v14
  v13 --> v14
  v10 --> v17
  v17 --> v18
  v18 --> v19
  v15 --> v20
  v19 --> v20
  v16 --> v21
  v20 --> v21
  v14 --> v22
  v21 --> v23
  classDef hot fill:#ffdfac,stroke:#a45a00,stroke-width:2px
```

Derivatives reuse the same factor. With $\alpha = K^{-1} y$,
$d(y^{\mathsf T} K^{-1} y) = -\alpha^{\mathsf T} dK\,\alpha$ and
$d \log\det K = \operatorname{tr}(K^{-1} dK)$, so each partial derivative is a few
more products and solves with the core, not a derivative of the Cholesky algorithm.

## Fit in your framework

Pick a tab. Each one writes the negative log likelihood the same way and hands it
to that framework's optimizer.

=== "JAX"

    `jax.value_and_grad` differentiates straight through `marginal_terms`, and `jax.jit`
    compiles the objective and its gradient into one program. SciPy's L-BFGS-B drives it
    from NumPy; a callback records each iterate for the figures further down. The
    hyperparameters are optimized in log space, so they stay positive.

    ```python
    import jax
    import jax.numpy as jnp
    from scipy.optimize import minimize

    jax.config.update("jax_enable_x64", True)


    def features(points, lengthscale, amplitude):
        return amplitude * jnp.sqrt(2 / m) * jnp.cos(jnp.outer(points / lengthscale, w) + b)


    def nll(log_hypers):
        lengthscale, amplitude, noise = jnp.exp(log_hypers)
        alpha, logdet = marginal_terms(features(x, lengthscale, amplitude) / noise, y)
        normalizer = n * jnp.log(2 * jnp.pi * noise**2)
        return (y @ alpha / noise**2 + logdet + normalizer) / 2


    value_and_grad = jax.jit(jax.value_and_grad(nll))


    def objective(log_hypers):
        value, grad = value_and_grad(log_hypers)
        return float(value), np.asarray(grad)


    start = np.log([1.0, 1.0, 0.3])
    trace = [(objective(start)[0], np.exp(start))]


    def record(intermediate_result):
        trace.append((intermediate_result.fun, np.exp(intermediate_result.x)))


    fit = minimize(objective, start, jac=True, method="L-BFGS-B", callback=record)
    lengthscale, amplitude, noise = np.exp(fit.x)
    print(f"lengthscale {lengthscale:.2f}, amplitude {amplitude:.2f}, noise {noise:.3f}")
    ```

    ```text
    lengthscale 0.72, amplitude 0.60, noise 0.099
    ```

    ??? success "Checked against the same computation by hand"

        ```python
        def nll_by_hand(log_hypers):
            lengthscale, amplitude, noise = np.exp(log_hypers)
            Phi = amplitude * np.sqrt(2 / m) * np.cos(np.outer(x / lengthscale, w) + b) / noise
            L = np.linalg.cholesky(np.eye(m) + Phi.T @ Phi)  # the m × m core
            z = np.linalg.solve(L, Phi.T @ y)
            quad = (y @ y - z @ z) / noise**2  # Woodbury
            logdet = 2 * np.log(np.diag(L)).sum()  # the determinant lemma
            return (quad + logdet + n * np.log(2 * np.pi * noise**2)) / 2


        value, grad = value_and_grad(start)
        steps = 1e-6 * np.eye(3)
        by_differences = [(nll_by_hand(start + e) - nll_by_hand(start - e)) / 2e-6 for e in steps]
        np.testing.assert_allclose(value, nll_by_hand(start), rtol=1e-12)
        np.testing.assert_allclose(grad, by_differences, rtol=1e-5)
        ```

    With the hyperparameters fitted, the posterior at new points $x_*$ is two more solves
    with the same $K$: the mean $k_*^{\mathsf T} (\sigma^2 K)^{-1} y$ and the variance
    $k(x_*, x_*) - k_*^{\mathsf T} (\sigma^2 K)^{-1} k_*$, where $k_* = \Phi \varphi(x_*)$.
    Both are products with one $K^{-1}$, so they share one factorization.

    ```python
    @stx.compute
    def posterior_solves(Phi, y, cross):
        K_inv = stx.inv(stx.identity(n) + stx.low_rank(Phi))
        return K_inv @ y, K_inv @ cross


    @jax.jit
    def posterior(log_hypers, points):
        lengthscale, amplitude, noise = jnp.exp(log_hypers)
        Phi, Phi_new = features(x, lengthscale, amplitude), features(points, lengthscale, amplitude)
        cross = Phi @ Phi_new.T  # k(x, x*), n × len(points)
        alpha, v = posterior_solves(Phi / noise, y, cross)
        mean = cross.T @ alpha / noise**2
        variance = jnp.sum(Phi_new**2, axis=1) - jnp.sum(cross * v, axis=0) / noise**2
        return mean, variance


    # Kept under their own names, so the figures below use the JAX fit.
    jax_hypers, jax_trace = np.exp(fit.x), trace
    jax_grid = np.linspace(0, 10, 201)
    jax_mean, jax_variance = map(np.asarray, posterior(fit.x, jax_grid))
    truth = np.sin(jax_grid) + 0.3 * np.sin(3 * jax_grid)
    print(
        "posterior mean within 0.02 of the noiseless curve:",
        bool(np.abs(jax_mean - truth).max() < 0.02),
    )
    ```

    ```text
    posterior mean within 0.02 of the noiseless curve: True
    ```

=== "PyTorch"

    The same objective with `torch` tensors. `torch.autograd` differentiates through the
    same `marginal_terms`, and `torch.optim.LBFGS` with a strong Wolfe line search
    minimizes it. The data are converted once, under new names, so the NumPy arrays stay
    as they are.

    ```python
    # pip install "structax[torch]"
    import torch

    x_t, y_t, w_t, b_t = (torch.from_numpy(a) for a in (x, y, w, b))


    def nll(log_hypers):
        lengthscale, amplitude, noise = log_hypers.exp()
        Phi = amplitude * (2 / m) ** 0.5 * torch.cos(torch.outer(x_t / lengthscale, w_t) + b_t)
        alpha, logdet = marginal_terms(Phi / noise, y_t)
        normalizer = n * torch.log(2 * torch.pi * noise**2)
        return (y_t @ alpha / noise**2 + logdet + normalizer) / 2


    log_hypers = torch.log(torch.tensor([1.0, 1.0, 0.3], dtype=torch.float64)).requires_grad_()
    optimizer = torch.optim.LBFGS([log_hypers], max_iter=100, line_search_fn="strong_wolfe")


    def closure():
        optimizer.zero_grad()
        loss = nll(log_hypers)
        loss.backward()
        return loss


    optimizer.step(closure)
    lengthscale, amplitude, noise = log_hypers.detach().exp()
    print(f"lengthscale {lengthscale:.2f}, amplitude {amplitude:.2f}, noise {noise:.3f}")
    ```

    ```text
    lengthscale 0.72, amplitude 0.60, noise 0.099
    ```

    ??? success "Checked against the same computation by hand"

        ```python
        def nll_by_hand(log_hypers):
            lengthscale, amplitude, noise = log_hypers.exp()
            features = torch.cos(torch.outer(x_t / lengthscale, w_t) + b_t)
            Phi = amplitude * (2 / m) ** 0.5 * features / noise
            L = torch.linalg.cholesky(torch.eye(m, dtype=torch.float64) + Phi.T @ Phi)
            z = torch.linalg.solve_triangular(L, (Phi.T @ y_t)[:, None], upper=False)[:, 0]
            quad = (y_t @ y_t - z @ z) / noise**2  # Woodbury
            logdet = 2 * torch.log(torch.diagonal(L)).sum()  # the determinant lemma
            return (quad + logdet + n * torch.log(2 * torch.pi * noise**2)) / 2


        start = torch.log(torch.tensor([1.0, 1.0, 0.3], dtype=torch.float64)).requires_grad_()
        (grad,) = torch.autograd.grad(nll(start), start)
        (expected,) = torch.autograd.grad(nll_by_hand(start), start)
        torch.testing.assert_close(grad, expected, rtol=1e-8, atol=1e-8)
        ```

=== "NumPy / SciPy"

    The NumPy backend runs plans eagerly on NumPy arrays and has no derivatives, so this
    tab evaluates the likelihood on a small grid of hyperparameters and keeps the best;
    any derivative-free optimizer from SciPy works the same way. Under
    `stx.use_backend("numpy")`, `marginal_terms` returns NumPy arrays.

    ```python
    def nll(lengthscale, amplitude, noise):
        Phi = amplitude * np.sqrt(2 / m) * np.cos(np.outer(x / lengthscale, w) + b)
        alpha, logdet = marginal_terms(Phi / noise, y)
        return (y @ alpha / noise**2 + logdet + n * np.log(2 * np.pi * noise**2)) / 2


    grid = [
        (lengthscale, amplitude, noise)
        for lengthscale in (0.5, 0.7, 1.0, 1.4)
        for amplitude in (0.5, 1.0)
        for noise in (0.05, 0.1, 0.2)
    ]
    with stx.use_backend("numpy"):
        values = [nll(*hypers) for hypers in grid]
    lengthscale, amplitude, noise = grid[int(np.argmin(values))]
    print(f"lengthscale {lengthscale:.2f}, amplitude {amplitude:.2f}, noise {noise:.3f}")
    ```

    ```text
    lengthscale 0.70, amplitude 1.00, noise 0.100
    ```

    ??? success "Checked against the same computation by hand"

        ```python
        def nll_by_hand(lengthscale, amplitude, noise):
            Phi = amplitude * np.sqrt(2 / m) * np.cos(np.outer(x / lengthscale, w) + b) / noise
            L = np.linalg.cholesky(np.eye(m) + Phi.T @ Phi)  # the m × m core
            z = np.linalg.solve(L, Phi.T @ y)
            quad = (y @ y - z @ z) / noise**2  # Woodbury
            logdet = 2 * np.log(np.diag(L)).sum()  # the determinant lemma
            return (quad + logdet + n * np.log(2 * np.pi * noise**2)) / 2


        np.testing.assert_allclose(values, [nll_by_hand(*hypers) for hypers in grid], rtol=1e-10)
        ```

JAX and PyTorch land on the same optimum, $\ell \approx 0.72$ and $\sigma \approx 0.1$,
the noise level the data were drawn with. The grid search, limited to its grid,
picks the nearest corner.

## The fitted process

The posterior from the JAX fit, on 201 points across the data. The shaded band is the
95% predictive interval for a new observation, the posterior variance plus
$\sigma^2$; with 10,000 observations the curve itself is pinned down far more tightly
than the noise, so the band is almost all measurement noise. One observation in 25
is drawn.

![Random-feature GP fitted by L-BFGS on 10,000 points](../figures/examples/gp-hypers-posterior-light.svg#only-light)
![Random-feature GP fitted by L-BFGS on 10,000 points](../figures/examples/gp-hypers-posterior-dark.svg#only-dark)

How the optimizer got there: each L-BFGS iteration costs one or two evaluations of
the likelihood and its gradient, each a single factorization of the $64 \times 64$
core. The left panel shows the gap to the final objective; the right panel how the
three hyperparameters move. The noise settles first, since every residual informs
it; the length scale jumps once the optimizer finds the faster wiggle of
$\sin 3x$; the amplitude drifts last, because the likelihood is flat in it.

![L-BFGS on the negative log marginal likelihood](../figures/examples/gp-hypers-convergence-light.svg#only-light)
![L-BFGS on the negative log marginal likelihood](../figures/examples/gp-hypers-convergence-dark.svg#only-dark)

## Writing the noise with a differentiated σ

The noise is factored out of $K$ above, so the identity carries no promise and the
derivative reaches $\sigma$ through $\tilde\Phi$ alone. To write
$\sigma^2 I + \Phi\Phi^{\mathsf T}$ directly with a differentiated $\sigma$, use
`stx.diag(jnp.full(n, noise**2), stx.positive_definite)`, not
`noise**2 * stx.identity(n)`: a traced scale carries no promise of definiteness, and
the determinant lemma needs one. See
[results and failures](../guide/results-and-failures.md) and
[properties](../reference/properties.md).

## References

- A. Rahimi and B. Recht, *Random features for large-scale kernel machines*,
  NeurIPS (2007).
  [Proceedings](https://papers.nips.cc/paper_files/paper/2007/hash/013a006f03dbc5392effeb8f18fda755-Abstract.html)
- C. E. Rasmussen and C. K. I. Williams, *Gaussian Processes for Machine Learning*,
  MIT Press (2006), chapter 5.
  [doi:10.7551/mitpress/3206.001.0001](https://doi.org/10.7551/mitpress/3206.001.0001)
- W. W. Hager, *Updating the inverse of a matrix*, SIAM Review 31 (1989).
  [doi:10.1137/1031049](https://doi.org/10.1137/1031049)
- D. C. Liu and J. Nocedal, *On the limited memory BFGS method for large scale
  optimization*, Mathematical Programming 45 (1989).
  [doi:10.1007/BF01589116](https://doi.org/10.1007/BF01589116)

## Next

- [Gaussian processes](gaussian-processes.md): Toeplitz, Kronecker and hierarchical
  covariances.
- [State-space Gaussian processes](state-space-gp.md): Matérn processes in linear
  time through a Kalman smoother.
- [Derivatives](../guide/derivatives.md): what Structax differentiates, and how.
