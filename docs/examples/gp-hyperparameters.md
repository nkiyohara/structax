# Fit Gaussian-process hyperparameters on 10,000 points

A Gaussian process with random Fourier features approximates a stationary kernel by
k(x, x′) ≈ φ(x)ᵀφ(x′), with m features φ(x) = a √(2/m) cos(x w / ℓ + b) for fixed random
frequencies w and phases b (Rahimi and Recht, 2007). With noise σ, the covariance of n
observations is

$$
\sigma^2 K, \qquad K = I + \tilde\Phi \tilde\Phi^{\mathsf T}, \qquad \tilde\Phi = \Phi / \sigma,
$$

where Φ is the n × m feature matrix, and the hyperparameters ℓ, a and σ are fitted by
minimizing the negative log marginal likelihood

$$
\tfrac12 \left( \sigma^{-2} y^{\mathsf T} K^{-1} y + \log\det K + n \log 2\pi\sigma^2 \right).
$$

K is n × n, but Structax works with the m × m core I + Φ̃ᵀΦ̃ through the Woodbury
identity and the matrix determinant lemma, at O(n m²) cost, and differentiates both
terms with further solves on that core rather than through the factorization.

**You will use:** `stx.identity` and `stx.low_rank`, `stx.solve` and `stx.logdet` in one
`stx.compute`, inside `jax.value_and_grad` or `torch.autograd`, and the NumPy backend.

=== "JAX"

    ```python
    import jax
    import jax.numpy as jnp
    import numpy as np
    from scipy.optimize import minimize

    import structax as stx

    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(0)
    n, m = 10_000, 64
    x = rng.uniform(0, 10, n)
    y = np.sin(x) + 0.3 * np.sin(3 * x) + 0.1 * rng.standard_normal(n)
    w, b = rng.standard_normal(m), rng.uniform(0, 2 * np.pi, m)


    def nll(log_hypers):
        lengthscale, amplitude, noise = jnp.exp(log_hypers)
        Phi = amplitude * jnp.sqrt(2 / m) * jnp.cos(jnp.outer(x / lengthscale, w) + b)
        K = stx.identity(n) + stx.low_rank(Phi / noise)
        alpha, logdet = stx.compute((stx.solve(K, y), stx.logdet(K)))
        normalizer = n * jnp.log(2 * jnp.pi * noise**2)
        return (y @ alpha.value / noise**2 + logdet.value + normalizer) / 2


    value_and_grad = jax.jit(jax.value_and_grad(nll))
    start = np.log([1.0, 1.0, 0.3])
    as_numpy = lambda h: [np.asarray(v) for v in value_and_grad(h)]
    fit = minimize(as_numpy, start, jac=True, method="L-BFGS-B")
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

=== "PyTorch"

    ```python
    # pip install "structax[torch]"
    import numpy as np
    import torch

    import structax as stx

    rng = np.random.default_rng(0)
    n, m = 10_000, 64
    x = rng.uniform(0, 10, n)
    y = np.sin(x) + 0.3 * np.sin(3 * x) + 0.1 * rng.standard_normal(n)
    w, b = rng.standard_normal(m), rng.uniform(0, 2 * np.pi, m)
    x, y, w, b = map(torch.tensor, (x, y, w, b))


    def nll(log_hypers):
        lengthscale, amplitude, noise = log_hypers.exp()
        Phi = amplitude * (2 / m) ** 0.5 * torch.cos(torch.outer(x / lengthscale, w) + b)
        K = stx.identity(n) + stx.low_rank(Phi / noise)
        alpha, logdet = stx.compute((stx.solve(K, y), stx.logdet(K)))
        normalizer = n * torch.log(2 * torch.pi * noise**2)
        return (y @ alpha.value / noise**2 + logdet.value + normalizer) / 2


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
            features = torch.cos(torch.outer(x / lengthscale, w) + b)
            Phi = amplitude * (2 / m) ** 0.5 * features / noise
            L = torch.linalg.cholesky(torch.eye(m, dtype=torch.float64) + Phi.T @ Phi)
            z = torch.linalg.solve_triangular(L, (Phi.T @ y)[:, None], upper=False)[:, 0]
            quad = (y @ y - z @ z) / noise**2  # Woodbury
            logdet = 2 * torch.log(torch.diagonal(L)).sum()  # the determinant lemma
            return (quad + logdet + n * torch.log(2 * torch.pi * noise**2)) / 2


        start = torch.log(torch.tensor([1.0, 1.0, 0.3], dtype=torch.float64)).requires_grad_()
        (grad,) = torch.autograd.grad(nll(start), start)
        (expected,) = torch.autograd.grad(nll_by_hand(start), start)
        torch.testing.assert_close(grad, expected, rtol=1e-8, atol=1e-8)
        ```

=== "NumPy / SciPy"

    ```python
    import numpy as np

    import structax as stx

    rng = np.random.default_rng(0)
    n, m = 10_000, 64
    x = rng.uniform(0, 10, n)
    y = np.sin(x) + 0.3 * np.sin(3 * x) + 0.1 * rng.standard_normal(n)
    w, b = rng.standard_normal(m), rng.uniform(0, 2 * np.pi, m)


    def nll(lengthscale, amplitude, noise):
        Phi = amplitude * np.sqrt(2 / m) * np.cos(np.outer(x / lengthscale, w) + b)
        K = stx.identity(n) + stx.low_rank(Phi / noise)
        alpha, logdet = stx.unwrap(stx.compute((stx.solve(K, y), stx.logdet(K))))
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

The NumPy backend runs plans eagerly on NumPy arrays and has no derivatives, so this tab
evaluates the likelihood on a grid; any derivative-free optimizer works the same way.
The JAX tab passes Structax's gradient to SciPy's L-BFGS, and the PyTorch tab uses
`torch.optim.LBFGS`.

## What Structax did

The plan depends only on the structure and the shapes, so a stand-in with the same
shapes shows it without any data:

```python
import numpy as np

import structax as stx

n, m = 10_000, 64
K = stx.identity(n) + stx.low_rank(np.zeros((n, m)))
queries = (stx.solve(K, np.zeros(n)), stx.logdet(K))
print(stx.explain(queries, names={K: "K"}, brief=True))
print(stx.cost(queries))
```

```text
solve(K, y)
  woodbury  (K)  [update K.terms[1]]
    apply_sum  (K)
      apply_leaf  (K.terms[0])
      apply_product  (within K)
        apply_leaf  (K.terms[1].factors[1])
        through_a_form  (within K)
          cholesky  (within K)  [shared by solve(K, y), logdet(K)]
            form_matrix  (within K)  [shared by solve(K, y), logdet(K)]
              apply_sum  (within K)
                apply_leaf  (within K)
                apply_product  (within K)
                  apply_leaf  (K.terms[1].factors[0])
                  apply_leaf  (K.terms[1].factors[1])
          apply_product  (within K)
            solve_triangular  (within K)
            solve_triangular  (within K)
        apply_leaf  (K.terms[1].factors[0])
logdet(K)
  logdet_lowrank_update  (K)  [update K.terms[1]]
    logdet_congruent  (K.terms[0])
      logabsdet_unitary  (K.terms[0])
    through_a_form  (within K)
      cholesky  (within K)  [shared]
      logdet_congruent  (within K)
        logabsdet_leaf  (within K)
stage | flops | stored entries | depth
factor | 82667862 | 1308675 | 11
solve(K, y) | 1331316 | 49290 | 29
logdet(K) | 334 | 211 | 21
checks | 3420130 | 790212 | 94
```

Both queries share one Cholesky factorization of the 64 × 64 core: `woodbury` for the
solve, `logdet_lowrank_update` for the determinant lemma. Forming and factoring the core
takes 8 × 10⁷ operations; a dense K would hold 10⁸ entries and take about 3 × 10¹¹
operations to factor, at every evaluation. The derivative of each query is a few more
solves with the same factor, d(yᵀK⁻¹y) = −αᵀ dK α with α = K⁻¹y and
d log det K = tr(K⁻¹ dK), so no factorization is differentiated.

The noise is factored out of K, so the identity carries no promise and the derivative
reaches σ through Φ̃ alone. To write σ²I + ΦΦᵀ directly with a differentiated σ, use
`stx.diag(jnp.full(n, noise**2), stx.positive_definite)`, not `noise**2 * stx.identity(n)`:
a traced scale carries no promise of definiteness, and the determinant lemma needs one.
See [results and failures](../guide/results-and-failures.md).

## References

- Ali Rahimi and Benjamin Recht, *Random features for large-scale kernel machines*,
  NeurIPS 2007. [Proceedings](https://papers.nips.cc/paper_files/paper/2007/hash/013a006f03dbc5392effeb8f18fda755-Abstract.html)
- Carl Edward Rasmussen and Christopher K. I. Williams, *Gaussian Processes for Machine
  Learning*, MIT Press 2006, chapter 5.
  [doi:10.7551/mitpress/3206.001.0001](https://doi.org/10.7551/mitpress/3206.001.0001)
- William W. Hager, *Updating the inverse of a matrix*, SIAM Review 1989.
  [doi:10.1137/1031049](https://doi.org/10.1137/1031049)
- Dong C. Liu and Jorge Nocedal, *On the limited memory BFGS method for large scale
  optimization*, Mathematical Programming 1989.
  [doi:10.1007/BF01589116](https://doi.org/10.1007/BF01589116)

## Next

- [Gaussian processes](gaussian-processes.md): Toeplitz, Kronecker and hierarchical
  covariances.
- [Derivatives](../guide/derivatives.md): what Structax differentiates, and how.
