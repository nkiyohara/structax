# Add Laplace uncertainty to a trained network

The Laplace approximation turns a trained network into a Gaussian posterior over its
weights, centered at the trained weights θ\* with precision

$$
H = \lambda I + G G^{\mathsf T}, \qquad
G = \tfrac{1}{\sigma} \big[\, \nabla_\theta f(x_1; \theta^*) \;\cdots\; \nabla_\theta f(x_m; \theta^*) \,\big],
$$

the generalized Gauss–Newton curvature of a Gaussian likelihood with noise σ, plus a
Gaussian prior with precision λ. H is p × p for p weights, but G has only one column per
data point, so Structax works with an m × m core, through the Woodbury identity and the
matrix determinant lemma, and never forms H. Three things come from it:

- **The prior precision.** The Laplace evidence is, up to a constant,
  −L(θ\*) − λ‖θ\*‖²/2 + (p/2) log λ − ½ log det H. It is stationary where
  p/λ = ‖θ\*‖² + tr(H⁻¹), and MacKay's update λ ← (p − λ tr(H⁻¹)) / ‖θ\*‖² finds that
  point in a few steps. The update tunes λ on this post-hoc evidence with θ\* and G held
  fixed, without retraining the weights for each λ. tr(H⁻¹) is the derivative of log det H in λ, so it comes from
  `jax.grad` or `torch.autograd` of `stx.logdet`.
- **The variance of each weight**, the diagonal of H⁻¹.
- **The predictive spread** at new points x: g(x)ᵀ H⁻¹ g(x) + σ², with
  g(x) = ∇θ f(x; θ\*).

**You will use:** `stx.diag` and `stx.low_rank` with a promise, the derivative of
`stx.logdet`, and `stx.diagonal(stx.inv(H))` with `stx.solve` in one `stx.compute`.

λ is differentiated, so the prior is written `stx.diag(full(p, λ), stx.positive_definite)`.
The promise sits on the diagonal, where the determinant lemma needs it; a traced
`λ * stx.identity(p)` carries no promise, and its log determinant would be refused.

=== "JAX"

    ```python
    # pip install structax optax
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax

    import structax as stx
    from structax.interop import jax as sxj

    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(0)
    sigma = 0.1
    x = jnp.asarray(rng.uniform(-3, 3, (64, 1)))
    y = jnp.sin(x[:, 0]) + sigma * jnp.asarray(rng.standard_normal(64))
    x_new = jnp.array([[0.0], [2.0], [6.0]])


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
    coords = sxj.space(params)
    gradients = jax.vmap(lambda xi: coords.ravel(jax.grad(f)(params, xi)))
    G, g_new = gradients(x).T / sigma, gradients(x_new).T
    p, theta = coords.size, coords.vector


    def precision(lam):
        return stx.diag(jnp.full(p, lam), stx.positive_definite) + stx.low_rank(G)


    # d log det H / dλ = tr(H⁻¹): the derivative Structax gives for a log determinant.
    trace_inverse = jax.jit(jax.grad(lambda lam: stx.compute(stx.logdet(precision(lam))).value))
    lam = jnp.asarray(1.0)
    for _ in range(10):  # MacKay's update: the evidence is stationary at its fixed point
        lam = (p - lam * trace_inverse(lam)) / (theta @ theta)

    H = precision(lam)
    variances, solved = stx.unwrap(stx.compute((stx.diagonal(stx.inv(H)), stx.solve(H, g_new))))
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


=== "Flax NNX"

    ```python
    # pip install "structax[flax]" optax
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    from flax import nnx

    import structax as stx
    from structax.interop import flax as sxf

    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(0)
    sigma = 0.1
    x = jnp.asarray(rng.uniform(-3, 3, (64, 1)))
    y = jnp.sin(x[:, 0]) + sigma * jnp.asarray(rng.standard_normal(64))
    x_new = jnp.array([[0.0], [2.0], [6.0]])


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
    coords = sxf.space(model)
    output = lambda v, xi: coords.unravel(v)(xi[None])[0]
    gradients = jax.vmap(jax.grad(output), in_axes=(None, 0))
    G, g_new = gradients(coords.vector, x).T / sigma, gradients(coords.vector, x_new).T
    p, theta = coords.size, coords.vector


    def precision(lam):
        return stx.diag(jnp.full(p, lam), stx.positive_definite) + stx.low_rank(G)


    # d log det H / dλ = tr(H⁻¹): the derivative Structax gives for a log determinant.
    trace_inverse = jax.jit(jax.grad(lambda lam: stx.compute(stx.logdet(precision(lam))).value))
    lam = jnp.asarray(1.0)
    for _ in range(10):  # MacKay's update: the evidence is stationary at its fixed point
        lam = (p - lam * trace_inverse(lam)) / (theta @ theta)

    H = precision(lam)
    variances, solved = stx.unwrap(stx.compute((stx.diagonal(stx.inv(H)), stx.solve(H, g_new))))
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

    ```python
    # pip install "structax[flax]" optax
    import flax.linen as nn
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax

    import structax as stx
    from structax.interop import jax as sxj

    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(0)
    sigma = 0.1
    x = jnp.asarray(rng.uniform(-3, 3, (64, 1)))
    y = jnp.sin(x[:, 0]) + sigma * jnp.asarray(rng.standard_normal(64))
    x_new = jnp.array([[0.0], [2.0], [6.0]])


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
    coords = sxj.space(params)
    output = lambda params, xi: model.apply({"params": params}, xi)
    gradients = jax.vmap(lambda xi: coords.ravel(jax.grad(output)(params, xi)))
    G, g_new = gradients(x).T / sigma, gradients(x_new).T
    p, theta = coords.size, coords.vector


    def precision(lam):
        return stx.diag(jnp.full(p, lam), stx.positive_definite) + stx.low_rank(G)


    # d log det H / dλ = tr(H⁻¹): the derivative Structax gives for a log determinant.
    trace_inverse = jax.jit(jax.grad(lambda lam: stx.compute(stx.logdet(precision(lam))).value))
    lam = jnp.asarray(1.0)
    for _ in range(10):  # MacKay's update: the evidence is stationary at its fixed point
        lam = (p - lam * trace_inverse(lam)) / (theta @ theta)

    H = precision(lam)
    variances, solved = stx.unwrap(stx.compute((stx.diagonal(stx.inv(H)), stx.solve(H, g_new))))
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

    ```python
    # pip install "structax[equinox]" optax
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax

    import structax as stx
    from structax.interop import equinox as sxe

    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(0)
    sigma = 0.1
    x = jnp.asarray(rng.uniform(-3, 3, (64, 1)))
    y = jnp.sin(x[:, 0]) + sigma * jnp.asarray(rng.standard_normal(64))
    x_new = jnp.array([[0.0], [2.0], [6.0]])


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
    coords = sxe.space(model)
    gradients = eqx.filter_vmap(lambda xi: coords.ravel(eqx.filter_grad(lambda m: m(xi))(model)))
    G, g_new = gradients(x).T / sigma, gradients(x_new).T
    p, theta = coords.size, coords.vector


    def precision(lam):
        return stx.diag(jnp.full(p, lam), stx.positive_definite) + stx.low_rank(G)


    # d log det H / dλ = tr(H⁻¹): the derivative Structax gives for a log determinant.
    trace_inverse = jax.jit(jax.grad(lambda lam: stx.compute(stx.logdet(precision(lam))).value))
    lam = jnp.asarray(1.0)
    for _ in range(10):  # MacKay's update: the evidence is stationary at its fixed point
        lam = (p - lam * trace_inverse(lam)) / (theta @ theta)

    H = precision(lam)
    variances, solved = stx.unwrap(stx.compute((stx.diagonal(stx.inv(H)), stx.solve(H, g_new))))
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

    ```python
    # pip install "structax[torch]"
    import numpy as np
    import torch

    import structax as stx

    rng = np.random.default_rng(0)
    sigma = 0.1
    x = torch.tensor(rng.uniform(-3, 3, (64, 1)))
    y = torch.sin(x[:, 0]) + sigma * torch.tensor(rng.standard_normal(64))
    x_new = torch.tensor([[0.0], [2.0], [6.0]], dtype=torch.float64)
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
        return torch.sum((model(x) - y) ** 2) / (2 * sigma**2)


    optimizer = torch.optim.Adam(model.parameters(), lr=2e-2)
    for _ in range(500):
        optimizer.zero_grad()
        loss().backward()
        optimizer.step()

    # Per-example gradients of the output, one column per point.
    params = {name: value.detach() for name, value in model.named_parameters()}
    output = lambda params, xi: torch.func.functional_call(model, params, (xi[None],))[0]


    def gradients(points):
        grads = torch.func.vmap(torch.func.grad(output), in_dims=(None, 0))(params, points)
        return torch.cat([g.flatten(1) for g in grads.values()], dim=1).T


    G, g_new = gradients(x) / sigma, gradients(x_new)
    theta = torch.cat([value.flatten() for value in params.values()])
    p = theta.numel()


    def precision(lam):
        ones = torch.ones(p, dtype=torch.float64)
        return stx.diag(lam * ones, stx.positive_definite) + stx.low_rank(G)


    def trace_inverse(lam):  # d log det H / dλ = tr(H⁻¹), through torch.autograd
        lam = lam.clone().requires_grad_()
        logdet = stx.compute(stx.logdet(precision(lam))).value
        return torch.autograd.grad(logdet, lam)[0]


    lam = torch.tensor(1.0, dtype=torch.float64)
    for _ in range(10):  # MacKay's update: the evidence is stationary at its fixed point
        lam = (p - lam * trace_inverse(lam)) / (theta @ theta)

    H = precision(lam)
    variances, solved = stx.unwrap(stx.compute((stx.diagonal(stx.inv(H)), stx.solve(H, g_new))))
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


## What Structax did

The network is fitted at x in [−3, 3], so the predictive spread is close to the noise
level σ = 0.1 at x = 0 and 2 and an order of magnitude larger at x = 6, outside the data.

Every tab computes the same quantities on the same structure. The derivative of the log
determinant is the mathematics, tr(H⁻¹); no factorization is differentiated. The weight
variances and the predictive solves both go through Woodbury, with a Cholesky factor of
the m × m core I + Gᵀ(λI)⁻¹G and diagonal solves with λI. Each of the two queries
currently factors that core itself: `stx.explain` shows two `cholesky` steps and no
`[shared]` mark. That costs O(m³) twice, small next to the O(pm²) of forming the core.
Neither query forms H, which would take p² entries, so the same code runs on a network
with many more weights than this one, as long as m stays moderate.

The predictive spread is that of the network linearized at θ\*, which is what the GGN
posterior describes. Pushing weight draws from `stx.sample(stx.inv(H), key)` through the
nonlinear network instead tends to give far too wide predictions (Immer et al., 2021);
the [Gaussian models](gaussian-models.md) example shows `stx.sample`.

## References

- David J. C. MacKay, *A practical Bayesian framework for backpropagation networks*,
  Neural Computation 1992.
  [doi:10.1162/neco.1992.4.3.448](https://doi.org/10.1162/neco.1992.4.3.448)
- Hippolyt Ritter, Aleksandar Botev and David Barber, *A scalable Laplace approximation
  for neural networks*, ICLR 2018.
  [OpenReview](https://openreview.net/forum?id=Skdvd2xAZ)
- Alexander Immer, Maciej Korzepa and Matthias Bauer, *Improving predictions of Bayesian
  neural nets via local linearization*, AISTATS 2021.
  [arXiv:2008.08400](https://arxiv.org/abs/2008.08400)
- Erik Daxberger, Agustinus Kristiadi, Alexander Immer, Runa Eschenhagen, Matthias Bauer
  and Philipp Hennig, *Laplace Redux: effortless Bayesian deep learning*, NeurIPS 2021.
  [arXiv:2106.14806](https://arxiv.org/abs/2106.14806)
- William W. Hager, *Updating the inverse of a matrix*, SIAM Review 1989.
  [doi:10.1137/1031049](https://doi.org/10.1137/1031049)

## Next

- [Second-order training](second-order-training.md): the same curvature, used to take
  optimization steps.
- [Derivatives](../guide/derivatives.md): what Structax differentiates, and how.
