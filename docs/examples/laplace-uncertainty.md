<!-- generated-from: notebooks/laplace_uncertainty.py -->

# Add Laplace uncertainty to a trained network

<div class="notebook-actions" markdown>

[Open in Colab](https://colab.research.google.com/github/nkiyohara/structax/blob/main/notebooks/laplace_uncertainty.ipynb){ .md-button .md-button--primary .notebook-colab target="_blank" rel="noopener" }
[Download .ipynb](https://raw.githubusercontent.com/nkiyohara/structax/main/notebooks/laplace_uncertainty.ipynb){ .md-button .notebook-download download="laplace_uncertainty.ipynb" }

</div>

A trained network gives one answer at every input, with no sign of how much to trust
it. Away from its training data it extrapolates just as confidently as it
interpolates. The **Laplace approximation** fixes that after training, without
changing the weights: it replaces the single trained weight vector $\theta^*$ by a
Gaussian centred there, whose precision is the curvature of the training loss.
Directions in weight space that the data pin down get a small variance; directions
the data do not constrain keep the prior's.

For a Gaussian likelihood with noise $\sigma$ and a Gaussian prior with precision
$\lambda$, the generalized Gauss–Newton curvature gives the precision

$$
H = \lambda I + G G^{\mathsf T}, \qquad
G = \tfrac{1}{\sigma} \big[\, \nabla_\theta f(x_1; \theta^*) \;\cdots\;
  \nabla_\theta f(x_m; \theta^*) \,\big],
$$

one column of $G$ per training point. Three things come from it:

- **The prior precision.** The Laplace evidence is, up to a constant,
  $-L(\theta^*) - \tfrac{\lambda}{2}\lVert\theta^*\rVert^2 + \tfrac{p}{2}\log\lambda
  - \tfrac12 \log\det H$. It is stationary where
  $p/\lambda = \lVert\theta^*\rVert^2 + \operatorname{tr}(H^{-1})$, and MacKay's update
  $\lambda \leftarrow (p - \lambda \operatorname{tr}(H^{-1})) / \lVert\theta^*\rVert^2$
  finds that point in a few steps, with $\theta^*$ and $G$ held fixed. Since
  $\operatorname{tr}(H^{-1}) = \partial_\lambda \log\det H$, the trace is simply
  `jax.grad` or `torch.autograd` of `stx.logdet`.
- **The variance of each weight**, the diagonal of $H^{-1}$.
- **The predictive spread** at a new input $x$: $g(x)^{\mathsf T} H^{-1} g(x) + \sigma^2$,
  with $g(x) = \nabla_\theta f(x; \theta^*)$.

**Why structure matters.** $H$ is $p \times p$ for $p$ weights: $10^{12}$ entries
for a network with a million. But it is a diagonal plus a rank-$m$ term, with $m$
the number of training points. Structax answers every query through the
$m \times m$ core $I + G^{\mathsf T} (\lambda I)^{-1} G$, with the Woodbury identity
and the matrix determinant lemma, and never forms $H$.

**Hardware:** CPU. A GPU is optional, for larger networks or datasets.

**You will use:** [`stx.diag` and `stx.low_rank`](../reference/operators.md) with
the [`stx.positive_definite`](../reference/properties.md) promise, the derivative
of [`stx.logdet`](../reference/queries.md), and `stx.diagonal(H_inv)` with
`H_inv @ g` for `H_inv = stx.inv(H)` in one `stx.compute`.

## The data

Sixty-four noisy samples of $\sin x$ on $[-3, 3]$, with noise $\sigma = 0.1$, shared
by every framework. The network will be asked about $x = 0$ and $x = 2$, inside the
data, and $x = 6$, well outside it.

```python
import numpy as np

import structax as stx

rng = np.random.default_rng(0)
sigma = 0.1
x_data = rng.uniform(-3, 3, (64, 1))
y_data = np.sin(x_data[:, 0]) + sigma * rng.standard_normal(64)
x_new_data = np.array([[0.0], [2.0], [6.0]])
```

## The plan Structax makes

The networks below have $p = 321$ weights, and $m = 64$. A stand-in with those
shapes shows the plan for the weight variances and the predictive solves before any
training:

```python
p, m = 321, 64
H = stx.diag(np.ones(p), stx.positive_definite) + stx.low_rank(np.zeros((p, m)))
H_inv = stx.inv(H)
queries = (stx.diagonal(H_inv), H_inv @ np.zeros((p, 3)))
print(stx.explain(queries, names={H: "H"}, brief=True))
```

```text
diagonal(inv(H))
  woodbury  (inv(H))  [update: H.terms[1]]
    diagonal_sum  (inv(H))
      diagonal_inverse_diagonal  (inv(H.terms[0]))
        diagonal_stored  (H.terms[0])
      diagonal_outer  (intermediate of inv(H))
        diagonal_thin_product  (intermediate of inv(H))
          through_a_form  (intermediate of inv(H))
            cholesky  (intermediate of inv(H))  [shared by diagonal(inv(H)), solve(H, y)]
              materialize_dense  (intermediate of inv(H))  [shared by diagonal(inv(H)), solve(H, y)]
                apply_product  (intermediate of inv(H))
                  solve_diagonal  (H.terms[0])
                  apply_leaf  (H.terms[1].factors[1])
            apply_product  (intermediate of inv(H))
              solve_triangular  (intermediate of inv(H))
              solve_triangular  (intermediate of inv(H))
solve(H, y)
  woodbury  (H)  [update: H.terms[1]]
    apply_sum  (H)
      solve_diagonal  (H.terms[0])
      apply_product  (intermediate of H)
        apply_leaf  (H.terms[1].factors[1])
        through_a_form  (intermediate of H)
          cholesky  (intermediate of H)  [shared]
          apply_product  (intermediate of H)
            solve_triangular  (intermediate of H)
            solve_triangular  (intermediate of H)
        apply_leaf  (H.terms[1].factors[0])
```

Both queries go through `woodbury`, with **one** Cholesky factorization of the
$64 \times 64$ core, `[shared by diagonal(inv(H)), solve(H, y)]`, and diagonal
solves (`solve_diagonal`) with $\lambda I$. `diagonal_thin_product` reads the
diagonal of $H^{-1}$ from thin factors, never from $H^{-1}$ itself. Nothing in the
plan has $p^2$ entries, so the same code runs on a network with many more weights,
as long as $m$ stays moderate.

λ is differentiated below, so the prior is written
`stx.diag(full(p, λ), stx.positive_definite)`. The promise sits on the diagonal,
where the determinant lemma needs it; a traced `λ * stx.identity(p)` carries no
promise, and its log determinant would be refused.

## Train, then add uncertainty

Each tab trains a $1 \to 16 \to 16 \to 1$ tanh network with Adam for 500 steps, then
computes per-example gradients of the output, runs MacKay's update, and asks for the
weight variances and the predictive spread at $x = 0, 2, 6$. Only the training loop
and the per-example gradients are framework-specific; `precision`, the MacKay loop
and the final `stx.compute` are the same in every tab. Each framework initializes its
own weights, so the numbers differ in detail.

=== "JAX"

    The weights are a list of dictionaries. `jax.vmap` of `jax.grad` gives one gradient
    of the output per input, and `coords.ravel` flattens each into a column of $G$.

    ```python
    # pip install structax optax
    import jax
    import jax.numpy as jnp
    import optax

    from structax.interop.jax import pytree_coordinates

    jax.config.update("jax_enable_x64", True)
    x, y, x_new = jnp.asarray(x_data), jnp.asarray(y_data), jnp.asarray(x_new_data)


    def f(params, x):
        for layer in params[:-1]:
            x = jnp.tanh(x @ layer["w"] + layer["b"])
        return (x @ params[-1]["w"] + params[-1]["b"])[..., 0]


    def loss(params):
        return jnp.sum((f(params, x) - y) ** 2) / (2 * sigma**2)


    keys, sizes = jax.random.split(jax.random.key(0), 3), (1, 16, 16, 1)
    params = [
        {"w": jax.random.normal(k, (a, b)) / np.sqrt(a), "b": jnp.zeros(b)}
        for k, a, b in zip(keys, sizes, sizes[1:])
    ]
    adam = optax.adam(2e-2)
    train = jax.jit(lambda p, s: adam.update(jax.grad(loss)(p), s))
    state = adam.init(params)
    for _ in range(500):
        updates, state = train(params, state)
        params = optax.apply_updates(params, updates)

    # Per-example gradients of the output, one column per point.
    coords = pytree_coordinates(params)
    gradients = jax.vmap(lambda xi: coords.ravel(jax.grad(f)(params, xi)))
    G, g_new = gradients(x).T / sigma, gradients(x_new).T
    p, theta = coords.size, coords.vector


    def precision(lam):
        return stx.diag(jnp.full(p, lam), stx.positive_definite) + stx.low_rank(G)


    # d log det H / dλ = tr(H⁻¹): the derivative Structax gives for a log determinant.
    @stx.compute
    def log_precision(lam):
        return stx.logdet(precision(lam))


    trace_inverse = jax.jit(jax.grad(log_precision))
    lam = jnp.asarray(1.0)
    for _ in range(10):  # MacKay's update: the evidence is stationary at its fixed point
        lam = (p - lam * trace_inverse(lam)) / (theta @ theta)

    H_inv = stx.inv(precision(lam))


    @stx.compute
    def uncertainty(inverse, gradients):
        return stx.diagonal(inverse), inverse @ gradients


    variances, solved = uncertainty(H_inv, g_new)
    predictive = jnp.sqrt(jnp.sum(g_new * solved, axis=0) + sigma**2)
    print(f"prior precision {lam:.2f}")
    print(f"weight std from {jnp.sqrt(variances).min():.2g} to {jnp.sqrt(variances).max():.2g}")
    print("predictive std at x = 0, 2, 6:", " ".join(f"{s:.2f}" for s in predictive))
    ```

    ```text
    prior precision 0.24
    weight std from 0.7 to 2.1
    predictive std at x = 0, 2, 6: 0.12 0.11 1.35
    ```

    ??? success "Checked against a dense computation"

        ```python
        dense = lam * np.eye(p) + G @ G.T
        np.testing.assert_allclose(variances, np.diag(np.linalg.inv(dense)), rtol=1e-8)
        np.testing.assert_allclose(solved, np.linalg.solve(dense, g_new), rtol=1e-7, atol=1e-12)
        # The evidence is stationary in λ where p / λ = |θ|² + tr(H⁻¹) (MacKay 1992).
        stationary = theta @ theta + np.trace(np.linalg.inv(dense))
        np.testing.assert_allclose(p / lam, stationary, rtol=1e-8)
        ```

    **For the figures.** On the grid we need only the scalar variance at each
    point. If the gradient $g$ is nearly in the span of $G$, the Woodbury solve
    subtracts two nearly equal vectors. We can evaluate the same quadratic form
    as a sum of squares:

    $$
    g^\mathsf{T} H^{-1} g = \|c\|^2 + \|g-Gc\|^2 / \lambda,\qquad
    (G^\mathsf{T}G+\lambda I)c=G^\mathsf{T}g.
    $$

    All 241 right-hand sides share one $64 \times 64$ Cholesky factor. The log
    evidence along $\lambda$ costs one log determinant per value.

    ```python
    jax_grid = np.linspace(-6, 6, 241)
    g_grid = gradients(jnp.asarray(jax_grid)[:, None]).T
    core = stx.dense(G.T @ G + lam * jnp.eye(G.shape[1]), stx.positive_definite)
    c = stx.compute(stx.solve(core, G.T @ g_grid), errors="raise")
    variance_grid = jnp.sum(c**2, axis=0) + jnp.sum((g_grid - G @ c) ** 2, axis=0) / lam
    jax_mean = np.asarray(f(params, jnp.asarray(jax_grid)[:, None]))
    jax_spread = np.asarray(jnp.sqrt(variance_grid + sigma**2))

    logdet = jax.jit(log_precision)


    def log_evidence(lam):  # the terms of the Laplace evidence that depend on λ
        return float(-lam * (theta @ theta) / 2 + p / 2 * jnp.log(lam) - logdet(lam) / 2)


    jax_lam = float(lam)
    jax_lams = np.geomspace(0.02, 3, 61)
    jax_evidence = np.array([log_evidence(value) for value in jax_lams])
    jax_iterates = [1.0]
    for _ in range(6):
        previous = jnp.asarray(jax_iterates[-1])
        jax_iterates.append(float((p - previous * trace_inverse(previous)) / (theta @ theta)))
    jax_iterate_evidence = np.array([log_evidence(value) for value in jax_iterates])

    inside = np.abs(jax_grid) <= 3
    print(f"largest predictive std on [-3, 3]: {jax_spread[inside].max():.2f}")
    print(f"predictive std at x = -6 and 6: {jax_spread[0]:.2f} and {jax_spread[-1]:.2f}")
    ```

    ```text
    largest predictive std on [-3, 3]: 0.13
    predictive std at x = -6 and 6: 2.08 and 1.35
    ```

    ??? success "Check all grid variances against the full precision matrix"

        ```python
        reference_grid = np.sum(g_grid * np.linalg.solve(dense, g_grid), axis=0)
        np.testing.assert_allclose(variance_grid, reference_grid, rtol=1e-8, atol=1e-12)
        ```

=== "Flax NNX"

    `nnx.Optimizer` trains the model in place under `nnx.jit`. For the per-example
    gradients, `coords.unravel(v)` rebuilds the model from a flat vector `v`, so
    `jax.grad` with respect to `v` gives each column of $G$ directly.

    ```python
    # pip install "structax[flax]" optax
    import jax
    import jax.numpy as jnp
    import optax
    from flax import nnx

    from structax.interop.flax import module_coordinates

    jax.config.update("jax_enable_x64", True)
    x, y, x_new = jnp.asarray(x_data), jnp.asarray(y_data), jnp.asarray(x_new_data)


    class MLP(nnx.Module):
        def __init__(self, rngs):
            sizes = (1, 16, 16, 1)
            self.layers = nnx.List(
                [nnx.Linear(a, b, param_dtype=jnp.float64, rngs=rngs) for a, b in zip(sizes, sizes[1:])]
            )

        def __call__(self, h):
            *hidden, last = self.layers
            for layer in hidden:
                h = jnp.tanh(layer(h))
            return last(h)[..., 0]


    def loss(model):
        return jnp.sum((model(x) - y) ** 2) / (2 * sigma**2)


    @nnx.jit
    def train(model, optimizer):
        optimizer.update(model, nnx.grad(loss)(model))


    model = MLP(nnx.Rngs(0))
    optimizer = nnx.Optimizer(model, optax.adam(2e-2), wrt=nnx.Param)
    for _ in range(500):
        train(model, optimizer)

    # Per-example gradients of the output, one column per point.
    coords = module_coordinates(model)


    def output(v, xi):
        return coords.unravel(v)(xi[None])[0]


    gradients = jax.vmap(jax.grad(output), in_axes=(None, 0))
    G, g_new = gradients(coords.vector, x).T / sigma, gradients(coords.vector, x_new).T
    p, theta = coords.size, coords.vector


    def precision(lam):
        return stx.diag(jnp.full(p, lam), stx.positive_definite) + stx.low_rank(G)


    # d log det H / dλ = tr(H⁻¹): the derivative Structax gives for a log determinant.
    @stx.compute
    def log_precision(lam):
        return stx.logdet(precision(lam))


    trace_inverse = jax.jit(jax.grad(log_precision))
    lam = jnp.asarray(1.0)
    for _ in range(10):  # MacKay's update: the evidence is stationary at its fixed point
        lam = (p - lam * trace_inverse(lam)) / (theta @ theta)

    H_inv = stx.inv(precision(lam))


    @stx.compute
    def uncertainty(inverse, gradients):
        return stx.diagonal(inverse), inverse @ gradients


    variances, solved = uncertainty(H_inv, g_new)
    predictive = jnp.sqrt(jnp.sum(g_new * solved, axis=0) + sigma**2)
    print(f"prior precision {lam:.2f}")
    print(f"weight std from {jnp.sqrt(variances).min():.2g} to {jnp.sqrt(variances).max():.2g}")
    print("predictive std at x = 0, 2, 6:", " ".join(f"{s:.2f}" for s in predictive))
    ```

    ```text
    prior precision 0.27
    weight std from 1.3 to 1.9
    predictive std at x = 0, 2, 6: 0.12 0.11 2.20
    ```

    ??? success "Checked against a dense computation"

        ```python
        dense = lam * np.eye(p) + G @ G.T
        np.testing.assert_allclose(variances, np.diag(np.linalg.inv(dense)), rtol=1e-8)
        np.testing.assert_allclose(solved, np.linalg.solve(dense, g_new), rtol=1e-7, atol=1e-12)
        # The evidence is stationary in λ where p / λ = |θ|² + tr(H⁻¹) (MacKay 1992).
        stationary = theta @ theta + np.trace(np.linalg.inv(dense))
        np.testing.assert_allclose(p / lam, stationary, rtol=1e-8)
        ```

=== "Flax Linen"

    The Linen parameters are a dictionary from `model.init`, trained with Optax like the
    JAX tab. Its per-example gradients are `jax.grad` of `model.apply` with respect to
    that dictionary, flattened by the JAX adapter.

    ```python
    # pip install "structax[flax]" optax
    import flax.linen as nn
    import jax
    import jax.numpy as jnp
    import optax

    from structax.interop.jax import pytree_coordinates

    jax.config.update("jax_enable_x64", True)
    x, y, x_new = jnp.asarray(x_data), jnp.asarray(y_data), jnp.asarray(x_new_data)


    class MLP(nn.Module):
        @nn.compact
        def __call__(self, h):
            for width in (16, 16):
                h = jnp.tanh(nn.Dense(width, param_dtype=jnp.float64)(h))
            return nn.Dense(1, param_dtype=jnp.float64)(h)[..., 0]


    model = MLP()


    def loss(params):
        return jnp.sum((model.apply({"params": params}, x) - y) ** 2) / (2 * sigma**2)


    params = model.init(jax.random.key(0), x)["params"]
    adam = optax.adam(2e-2)
    train = jax.jit(lambda p, s: adam.update(jax.grad(loss)(p), s))
    state = adam.init(params)
    for _ in range(500):
        updates, state = train(params, state)
        params = optax.apply_updates(params, updates)

    # Per-example gradients of the output, one column per point.
    coords = pytree_coordinates(params)


    def output(params, xi):
        return model.apply({"params": params}, xi)


    gradients = jax.vmap(lambda xi: coords.ravel(jax.grad(output)(params, xi)))
    G, g_new = gradients(x).T / sigma, gradients(x_new).T
    p, theta = coords.size, coords.vector


    def precision(lam):
        return stx.diag(jnp.full(p, lam), stx.positive_definite) + stx.low_rank(G)


    # d log det H / dλ = tr(H⁻¹): the derivative Structax gives for a log determinant.
    @stx.compute
    def log_precision(lam):
        return stx.logdet(precision(lam))


    trace_inverse = jax.jit(jax.grad(log_precision))
    lam = jnp.asarray(1.0)
    for _ in range(10):  # MacKay's update: the evidence is stationary at its fixed point
        lam = (p - lam * trace_inverse(lam)) / (theta @ theta)

    H_inv = stx.inv(precision(lam))


    @stx.compute
    def uncertainty(inverse, gradients):
        return stx.diagonal(inverse), inverse @ gradients


    variances, solved = uncertainty(H_inv, g_new)
    predictive = jnp.sqrt(jnp.sum(g_new * solved, axis=0) + sigma**2)
    print(f"prior precision {lam:.2f}")
    print(f"weight std from {jnp.sqrt(variances).min():.2g} to {jnp.sqrt(variances).max():.2g}")
    print("predictive std at x = 0, 2, 6:", " ".join(f"{s:.2f}" for s in predictive))
    ```

    ```text
    prior precision 0.23
    weight std from 0.54 to 2.1
    predictive std at x = 0, 2, 6: 0.12 0.11 2.15
    ```

    ??? success "Checked against a dense computation"

        ```python
        dense = lam * np.eye(p) + G @ G.T
        np.testing.assert_allclose(variances, np.diag(np.linalg.inv(dense)), rtol=1e-8)
        np.testing.assert_allclose(solved, np.linalg.solve(dense, g_new), rtol=1e-7, atol=1e-12)
        # The evidence is stationary in λ where p / λ = |θ|² + tr(H⁻¹) (MacKay 1992).
        stationary = theta @ theta + np.trace(np.linalg.inv(dense))
        np.testing.assert_allclose(p / lam, stationary, rtol=1e-8)
        ```

=== "Equinox"

    `eqx.filter_jit` and `eqx.filter_grad` train the arrays of the model and leave its
    activation alone; `eqx.filter_vmap` of `eqx.filter_grad` gives the per-example
    gradients, which `coords.ravel` flattens.

    ```python
    # pip install "structax[equinox]" optax
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import optax

    from structax.interop.equinox import module_coordinates

    jax.config.update("jax_enable_x64", True)
    x, y, x_new = jnp.asarray(x_data), jnp.asarray(y_data), jnp.asarray(x_new_data)


    def loss(model):
        return jnp.sum((jax.vmap(model)(x) - y) ** 2) / (2 * sigma**2)


    @eqx.filter_jit
    def train(model, state):
        updates, state = adam.update(eqx.filter_grad(loss)(model), state)
        return eqx.apply_updates(model, updates), state


    key = jax.random.key(0)
    model = eqx.nn.MLP(1, "scalar", width_size=16, depth=2, activation=jnp.tanh, key=key)
    adam = optax.adam(2e-2)
    state = adam.init(eqx.filter(model, eqx.is_array))
    for _ in range(500):
        model, state = train(model, state)

    # Per-example gradients of the output, one column per point.
    coords = module_coordinates(model)
    gradients = eqx.filter_vmap(lambda xi: coords.ravel(eqx.filter_grad(lambda m: m(xi))(model)))
    G, g_new = gradients(x).T / sigma, gradients(x_new).T
    p, theta = coords.size, coords.vector


    def precision(lam):
        return stx.diag(jnp.full(p, lam), stx.positive_definite) + stx.low_rank(G)


    # d log det H / dλ = tr(H⁻¹): the derivative Structax gives for a log determinant.
    @stx.compute
    def log_precision(lam):
        return stx.logdet(precision(lam))


    trace_inverse = jax.jit(jax.grad(log_precision))
    lam = jnp.asarray(1.0)
    for _ in range(10):  # MacKay's update: the evidence is stationary at its fixed point
        lam = (p - lam * trace_inverse(lam)) / (theta @ theta)

    H_inv = stx.inv(precision(lam))


    @stx.compute
    def uncertainty(inverse, gradients):
        return stx.diagonal(inverse), inverse @ gradients


    variances, solved = uncertainty(H_inv, g_new)
    predictive = jnp.sqrt(jnp.sum(g_new * solved, axis=0) + sigma**2)
    print(f"prior precision {lam:.2f}")
    print(f"weight std from {jnp.sqrt(variances).min():.2g} to {jnp.sqrt(variances).max():.2g}")
    print("predictive std at x = 0, 2, 6:", " ".join(f"{s:.2f}" for s in predictive))
    ```

    ```text
    prior precision 0.28
    weight std from 0.8 to 1.9
    predictive std at x = 0, 2, 6: 0.11 0.11 1.73
    ```

    ??? success "Checked against a dense computation"

        ```python
        dense = lam * np.eye(p) + G @ G.T
        np.testing.assert_allclose(variances, np.diag(np.linalg.inv(dense)), rtol=1e-8)
        np.testing.assert_allclose(solved, np.linalg.solve(dense, g_new), rtol=1e-7, atol=1e-12)
        # The evidence is stationary in λ where p / λ = |θ|² + tr(H⁻¹) (MacKay 1992).
        stationary = theta @ theta + np.trace(np.linalg.inv(dense))
        np.testing.assert_allclose(p / lam, stationary, rtol=1e-8)
        ```

=== "PyTorch"

    A `torch.nn.Sequential` trained with `torch.optim.Adam`. `torch.func.vmap` of
    `torch.func.grad` over `functional_call` gives the per-example gradients, and the
    MacKay trace comes from `torch.autograd.grad` of the Structax log determinant.

    ```python
    # pip install "structax[torch]"
    import torch

    x_t, y_t, x_new_t = (torch.from_numpy(a) for a in (x_data, y_data, x_new_data))
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(1, 16),
        torch.nn.Tanh(),
        torch.nn.Linear(16, 16),
        torch.nn.Tanh(),
        torch.nn.Linear(16, 1),
        torch.nn.Flatten(0),
    ).double()


    def loss():
        return torch.sum((model(x_t) - y_t) ** 2) / (2 * sigma**2)


    optimizer = torch.optim.Adam(model.parameters(), lr=2e-2)
    for _ in range(500):
        optimizer.zero_grad()
        loss().backward()
        optimizer.step()

    # Per-example gradients of the output, one column per point.
    params = {name: value.detach() for name, value in model.named_parameters()}


    def output(params, xi):
        return torch.func.functional_call(model, params, (xi[None],))[0]


    def gradients(points):
        grads = torch.func.vmap(torch.func.grad(output), in_dims=(None, 0))(params, points)
        return torch.cat([g.flatten(1) for g in grads.values()], dim=1).T


    G, g_new = gradients(x_t) / sigma, gradients(x_new_t)
    theta = torch.cat([value.flatten() for value in params.values()])
    p = theta.numel()


    def precision(lam):
        ones = torch.ones(p, dtype=torch.float64)
        return stx.diag(lam * ones, stx.positive_definite) + stx.low_rank(G)


    @stx.compute
    def log_precision(lam):
        return stx.logdet(precision(lam))


    def trace_inverse(lam):  # d log det H / dλ = tr(H⁻¹), through torch.autograd
        lam = lam.clone().requires_grad_()
        logdet = log_precision(lam)
        return torch.autograd.grad(logdet, lam)[0]


    lam = torch.tensor(1.0, dtype=torch.float64)
    for _ in range(10):  # MacKay's update: the evidence is stationary at its fixed point
        lam = (p - lam * trace_inverse(lam)) / (theta @ theta)

    H_inv = stx.inv(precision(lam))


    @stx.compute
    def uncertainty(inverse, gradients):
        return stx.diagonal(inverse), inverse @ gradients


    variances, solved = uncertainty(H_inv, g_new)
    predictive = torch.sqrt(torch.sum(g_new * solved, dim=0) + sigma**2)
    print(f"prior precision {lam:.2f}")
    print(f"weight std from {variances.sqrt().min():.2g} to {variances.sqrt().max():.2g}")
    print("predictive std at x = 0, 2, 6:", " ".join(f"{s:.2f}" for s in predictive))
    ```

    ```text
    prior precision 0.32
    weight std from 1.2 to 1.8
    predictive std at x = 0, 2, 6: 0.11 0.11 1.59
    ```

    ??? success "Checked against a dense computation"

        ```python
        dense = lam * torch.eye(p, dtype=torch.float64) + G @ G.T
        inverse = torch.linalg.inv(dense)
        torch.testing.assert_close(variances, torch.diagonal(inverse), rtol=1e-8, atol=0)
        torch.testing.assert_close(solved, torch.linalg.solve(dense, g_new), rtol=1e-7, atol=1e-12)
        # The evidence is stationary in λ where p / λ = |θ|² + tr(H⁻¹) (MacKay 1992).
        stationary = theta @ theta + torch.trace(inverse)
        torch.testing.assert_close(p / lam, stationary, rtol=1e-8, atol=0)
        ```

In every framework the predictive standard deviation at $x = 0$ and $x = 2$, inside
the data, is close to the noise level $\sigma = 0.1$: the data pin the function
down there, and what is left is measurement noise. At $x = 6$, three units beyond the
last training point, it is more than ten times larger.

## Error bars that know where the data are

From the JAX tab, on a grid from $-6$ to $6$. The band is the network's prediction
$\pm 2$ predictive standard deviations. Between the dashed lines, where the training
data lie, it hugs $\sin x$ at a width set by the noise. Outside, the network still
returns confident-looking numbers, but the Laplace band opens up and says how little
they mean.

![Laplace predictive uncertainty of a trained tanh network](../figures/examples/laplace-predictive-light.svg#only-light)
![Laplace predictive uncertainty of a trained tanh network](../figures/examples/laplace-predictive-dark.svg#only-dark)

How the prior precision was chosen. The left panel is the log evidence as a function
of $\lambda$, with $\theta^*$ and $G$ fixed; each point on it is one Structax log
determinant. MacKay's update starts at $\lambda = 1$ and lands next to the maximum in
one step. The right panel shows the distance to the fixed point shrinking by a
constant factor per iteration.

![Choosing the prior precision by the Laplace evidence](../figures/examples/laplace-evidence-light.svg#only-light)
![Choosing the prior precision by the Laplace evidence](../figures/examples/laplace-evidence-dark.svg#only-dark)

## What Structax did

Every tab computes the same quantities on the same structure. The derivative of the
log determinant is the mathematics, $\operatorname{tr}(H^{-1})$; no factorization is
differentiated. The weight variances and the predictive solves share one Cholesky
factor of the $64 \times 64$ core, as the plan above shows, at $O(m^3)$ cost, small
next to the $O(p m^2)$ of forming the core. $H$ itself, with $p^2$ entries, never
exists; the dense checks in each tab build it once, only to confirm the answers.

The predictive spread is that of the network linearized at $\theta^*$, which is what
the GGN posterior describes. Pushing weight draws from `stx.sample(stx.inv(H), key)`
through the nonlinear network instead tends to give far too wide predictions
(Immer et al., 2021); the [Gaussian models](gaussian-models.md) example shows
`stx.sample`.

## References

- D. J. C. MacKay, *A practical Bayesian framework for backpropagation networks*,
  Neural Computation 4 (1992).
  [doi:10.1162/neco.1992.4.3.448](https://doi.org/10.1162/neco.1992.4.3.448)
- H. Ritter, A. Botev and D. Barber, *A scalable Laplace approximation for neural
  networks*, ICLR (2018). [OpenReview](https://openreview.net/forum?id=Skdvd2xAZ)
- A. Immer, M. Korzepa and M. Bauer, *Improving predictions of Bayesian neural nets
  via local linearization*, AISTATS (2021).
  [arXiv:2008.08400](https://arxiv.org/abs/2008.08400)
- E. Daxberger, A. Kristiadi, A. Immer, R. Eschenhagen, M. Bauer and P. Hennig,
  *Laplace Redux: effortless Bayesian deep learning*, NeurIPS (2021).
  [arXiv:2106.14806](https://arxiv.org/abs/2106.14806)
- W. W. Hager, *Updating the inverse of a matrix*, SIAM Review 31 (1989).
  [doi:10.1137/1031049](https://doi.org/10.1137/1031049)

## Next

- [Second-order training](second-order-training.md): the same curvature, used to take
  optimization steps.
- [Derivatives](../guide/derivatives.md): what Structax differentiates, and how.
