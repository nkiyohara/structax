# Train a state-space layer on long sequences

A linear state-space layer, as in S4 and S5, maps an input sequence u to an output y
through the recurrence

$$
x_k = \bar A x_{k-1} + \bar B u_k, \qquad y_k = C x_k + D u_k,
$$

with Ā and B̄ discretized from a continuous system. Over a whole sequence the layer is a
lower triangular L × L operator K, and Structax keeps it as one: applying it uses the
impulse response and FFTs, in O(L log L), and `stx.solve(K, y)` recovers the input with a
scan in O(L N). Here a layer with a diagonal continuous transition, discretized by the
bilinear transform, learns a filter on four sequences of length 4,096, inside each
framework's own module and optimizer.

**You will use:** [`stx.lti_ssm`](../reference/structures.md), `stx.bilinear_step`, an operator
applied to a matrix of sequences, and `stx.solve` for the inverse layer.

=== "JAX"

    ```python
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    from scipy.signal import fftconvolve

    import structax as stx

    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(0)
    N, L, dt = 16, 4096, 0.01  # state size, sequence length, time step
    u = rng.standard_normal((L, 4))  # four sequences, as columns
    t = dt * np.arange(L)
    h = dt * (np.exp(-2 * t) - 0.5 * np.exp(-20 * t))  # the filter to learn
    target = fftconvolve(u, h[:, None])[:L]


    def ssm(params):
        rates = -jnp.exp(params["log_rate"])
        A, b = stx.bilinear_step(stx.diag(rates), params["b"], dt)
        return stx.lti_ssm(A, b, params["c"], length=L, d=params["d"])


    def loss(params):
        return jnp.mean((stx.compute(ssm(params) @ u).value - target) ** 2)


    params = {
        "log_rate": jnp.log(jnp.linspace(0.5, 20.0, N)),
        "b": jnp.ones(N),
        "c": jnp.zeros(N),
        "d": jnp.zeros(()),
    }
    adam = optax.adam(0.05)
    step = jax.jit(lambda p, s: adam.update(jax.grad(loss)(p), s))
    state, before = adam.init(params), loss(params)
    for _ in range(200):
        updates, state = step(params, state)
        params = optax.apply_updates(params, updates)
    print(f"loss {before:.1e} -> {loss(params):.1e}")

    K = ssm(params)
    y = stx.compute(K @ u).unwrap()
    recovered = stx.unwrap(stx.compute(stx.solve(K, y)))  # the input, from the output
    ```

    ```text
    loss 2.0e-03 -> 9.5e-08
    ```

    ??? success "Checked against the recurrence"

        ```python
        rates = -np.exp(params["log_rate"])
        b, c, d = params["b"], params["c"], params["d"]
        a = (1 + dt / 2 * rates) / (1 - dt / 2 * rates)  # the bilinear transform
        b_bar = dt * b / (1 - dt / 2 * rates)
        state, expected = np.zeros((N, 4)), np.empty((L, 4))
        for k in range(L):
            state = a[:, None] * state + b_bar[:, None] * u[k]
            expected[k] = c @ state + d * u[k]
        np.testing.assert_allclose(y, expected, atol=1e-12)
        np.testing.assert_allclose(recovered, u, atol=1e-10)
        ```

=== "Flax NNX"

    ```python
    # pip install "structax[flax]" optax
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    from flax import nnx
    from scipy.signal import fftconvolve

    import structax as stx

    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(0)
    N, L, dt = 16, 4096, 0.01  # state size, sequence length, time step
    u = rng.standard_normal((L, 4))  # four sequences, as columns
    t = dt * np.arange(L)
    h = dt * (np.exp(-2 * t) - 0.5 * np.exp(-20 * t))  # the filter to learn
    target = fftconvolve(u, h[:, None])[:L]


    class SSMLayer(nnx.Module):
        def __init__(self, state_size):
            self.log_rate = nnx.Param(jnp.log(jnp.linspace(0.5, 20.0, state_size)))
            self.b = nnx.Param(jnp.ones(state_size))
            self.c = nnx.Param(jnp.zeros(state_size))
            self.d = nnx.Param(jnp.zeros(()))

        def operator(self, length):
            rates = -jnp.exp(self.log_rate[...])
            A, b = stx.bilinear_step(stx.diag(rates), self.b[...], dt)
            return stx.lti_ssm(A, b, self.c[...], length=length, d=self.d[...])

        def __call__(self, u):
            return stx.compute(self.operator(u.shape[0]) @ u).value


    def loss(model):
        return jnp.mean((model(u) - target) ** 2)


    @nnx.jit
    def train(model, optimizer):
        optimizer.update(model, nnx.grad(loss)(model))


    model = SSMLayer(N)
    optimizer = nnx.Optimizer(model, optax.adam(0.05), wrt=nnx.Param)
    before = loss(model)
    for _ in range(200):
        train(model, optimizer)
    print(f"loss {before:.1e} -> {loss(model):.1e}")

    K = model.operator(L)
    y = stx.compute(K @ u).unwrap()
    recovered = stx.unwrap(stx.compute(stx.solve(K, y)))  # the input, from the output
    ```

    ```text
    loss 2.0e-03 -> 9.5e-08
    ```

    ??? success "Checked against the recurrence"

        ```python
        rates = -np.exp(model.log_rate[...])
        b, c, d = model.b[...], model.c[...], model.d[...]
        a = (1 + dt / 2 * rates) / (1 - dt / 2 * rates)  # the bilinear transform
        b_bar = dt * b / (1 - dt / 2 * rates)
        state, expected = np.zeros((N, 4)), np.empty((L, 4))
        for k in range(L):
            state = a[:, None] * state + b_bar[:, None] * u[k]
            expected[k] = c @ state + d * u[k]
        np.testing.assert_allclose(y, expected, atol=1e-12)
        np.testing.assert_allclose(recovered, u, atol=1e-10)
        ```

=== "Flax Linen"

    ```python
    # pip install "structax[flax]" optax
    import flax.linen as nn
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    from scipy.signal import fftconvolve

    import structax as stx

    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(0)
    N, L, dt = 16, 4096, 0.01  # state size, sequence length, time step
    u = rng.standard_normal((L, 4))  # four sequences, as columns
    t = dt * np.arange(L)
    h = dt * (np.exp(-2 * t) - 0.5 * np.exp(-20 * t))  # the filter to learn
    target = fftconvolve(u, h[:, None])[:L]


    class SSMLayer(nn.Module):
        state_size: int

        def setup(self):
            n = self.state_size
            self.log_rate = self.param("log_rate", lambda key: jnp.log(jnp.linspace(0.5, 20.0, n)))
            self.b = self.param("b", nn.initializers.ones, (n,), jnp.float64)
            self.c = self.param("c", nn.initializers.zeros, (n,), jnp.float64)
            self.d = self.param("d", nn.initializers.zeros, (), jnp.float64)

        def operator(self, length):
            A, b = stx.bilinear_step(stx.diag(-jnp.exp(self.log_rate)), self.b, dt)
            return stx.lti_ssm(A, b, self.c, length=length, d=self.d)

        def __call__(self, u):
            return stx.compute(self.operator(u.shape[0]) @ u).value


    model = SSMLayer(N)


    def loss(params):
        return jnp.mean((model.apply({"params": params}, u) - target) ** 2)


    params = model.init(jax.random.key(0), u)["params"]
    adam = optax.adam(0.05)
    step = jax.jit(lambda p, s: adam.update(jax.grad(loss)(p), s))
    state, before = adam.init(params), loss(params)
    for _ in range(200):
        updates, state = step(params, state)
        params = optax.apply_updates(params, updates)
    print(f"loss {before:.1e} -> {loss(params):.1e}")

    K = model.apply({"params": params}, L, method=SSMLayer.operator)
    y = stx.compute(K @ u).unwrap()
    recovered = stx.unwrap(stx.compute(stx.solve(K, y)))  # the input, from the output
    ```

    ```text
    loss 2.0e-03 -> 9.5e-08
    ```

    ??? success "Checked against the recurrence"

        ```python
        rates = -np.exp(params["log_rate"])
        b, c, d = params["b"], params["c"], params["d"]
        a = (1 + dt / 2 * rates) / (1 - dt / 2 * rates)  # the bilinear transform
        b_bar = dt * b / (1 - dt / 2 * rates)
        state, expected = np.zeros((N, 4)), np.empty((L, 4))
        for k in range(L):
            state = a[:, None] * state + b_bar[:, None] * u[k]
            expected[k] = c @ state + d * u[k]
        np.testing.assert_allclose(y, expected, atol=1e-12)
        np.testing.assert_allclose(recovered, u, atol=1e-10)
        ```

=== "Equinox"

    ```python
    # pip install "structax[equinox]" optax
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    from scipy.signal import fftconvolve

    import structax as stx

    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(0)
    N, L, dt = 16, 4096, 0.01  # state size, sequence length, time step
    u = rng.standard_normal((L, 4))  # four sequences, as columns
    t = dt * np.arange(L)
    h = dt * (np.exp(-2 * t) - 0.5 * np.exp(-20 * t))  # the filter to learn
    target = fftconvolve(u, h[:, None])[:L]


    class SSMLayer(eqx.Module):
        log_rate: jax.Array
        b: jax.Array
        c: jax.Array
        d: jax.Array

        def __init__(self, state_size):
            self.log_rate = jnp.log(jnp.linspace(0.5, 20.0, state_size))
            self.b, self.c, self.d = jnp.ones(state_size), jnp.zeros(state_size), jnp.zeros(())

        def operator(self, length):
            A, b = stx.bilinear_step(stx.diag(-jnp.exp(self.log_rate)), self.b, dt)
            return stx.lti_ssm(A, b, self.c, length=length, d=self.d)

        def __call__(self, u):
            return stx.compute(self.operator(u.shape[0]) @ u).value


    def loss(model):
        return jnp.mean((model(u) - target) ** 2)


    @eqx.filter_jit
    def train(model, state):
        updates, state = adam.update(eqx.filter_grad(loss)(model), state)
        return eqx.apply_updates(model, updates), state


    model = SSMLayer(N)
    adam = optax.adam(0.05)
    state, before = adam.init(model), loss(model)
    for _ in range(200):
        model, state = train(model, state)
    print(f"loss {before:.1e} -> {loss(model):.1e}")

    K = model.operator(L)
    y = stx.compute(K @ u).unwrap()
    recovered = stx.unwrap(stx.compute(stx.solve(K, y)))  # the input, from the output
    ```

    ```text
    loss 2.0e-03 -> 9.5e-08
    ```

    ??? success "Checked against the recurrence"

        ```python
        rates = -np.exp(model.log_rate)
        b, c, d = model.b, model.c, model.d
        a = (1 + dt / 2 * rates) / (1 - dt / 2 * rates)  # the bilinear transform
        b_bar = dt * b / (1 - dt / 2 * rates)
        state, expected = np.zeros((N, 4)), np.empty((L, 4))
        for k in range(L):
            state = a[:, None] * state + b_bar[:, None] * u[k]
            expected[k] = c @ state + d * u[k]
        np.testing.assert_allclose(y, expected, atol=1e-12)
        np.testing.assert_allclose(recovered, u, atol=1e-10)
        ```

=== "PyTorch"

    ```python
    # pip install "structax[torch]"
    import numpy as np
    import torch
    from scipy.signal import fftconvolve

    import structax as stx

    rng = np.random.default_rng(0)
    N, L, dt = 16, 512, 0.01  # state size, sequence length, time step
    u = rng.standard_normal((L, 4))  # four sequences, as columns
    t = dt * np.arange(L)
    h = dt * (np.exp(-2 * t) - 0.5 * np.exp(-20 * t))  # the filter to learn
    target = fftconvolve(u, h[:, None])[:L]
    u, target = torch.tensor(u), torch.tensor(target)


    class SSMLayer(torch.nn.Module):
        def __init__(self, state_size):
            super().__init__()
            rates = torch.linspace(0.5, 20.0, state_size, dtype=torch.float64)
            self.log_rate = torch.nn.Parameter(rates.log())
            self.b = torch.nn.Parameter(torch.ones(state_size, dtype=torch.float64))
            self.c = torch.nn.Parameter(torch.zeros(state_size, dtype=torch.float64))
            self.d = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))

        def operator(self, length):
            A, b = stx.bilinear_step(stx.diag(-self.log_rate.exp()), self.b, dt)
            return stx.lti_ssm(A, b, self.c, length=length, d=self.d)

        def forward(self, u):
            return stx.compute(self.operator(u.shape[0]) @ u).value


    model = SSMLayer(N)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    loss = lambda: torch.mean((model(u) - target) ** 2)
    before = loss().item()
    for _ in range(50):
        optimizer.zero_grad()
        loss().backward()
        optimizer.step()
    print(f"loss {before:.1e} -> {loss().item():.1e}")

    with torch.no_grad():
        K = model.operator(L)
        y = stx.compute(K @ u).unwrap()
        recovered = stx.unwrap(stx.compute(stx.solve(K, y)))  # the input, from the output
    ```

    ```text
    loss 2.4e-03 -> 1.2e-05
    ```

    ??? success "Checked against the recurrence"

        ```python
        rates = -model.log_rate.detach().exp().numpy()
        b, c, d = (p.detach().numpy() for p in (model.b, model.c, model.d))
        u, y, recovered = u.numpy(), y.numpy(), recovered.numpy()
        a = (1 + dt / 2 * rates) / (1 - dt / 2 * rates)  # the bilinear transform
        b_bar = dt * b / (1 - dt / 2 * rates)
        state, expected = np.zeros((N, 4)), np.empty((L, 4))
        for k in range(L):
            state = a[:, None] * state + b_bar[:, None] * u[k]
            expected[k] = c @ state + d * u[k]
        np.testing.assert_allclose(y, expected, atol=1e-12)
        np.testing.assert_allclose(recovered, u, atol=1e-10)
        ```

The layer's parameters are the continuous rates, through their logarithms so that the
system stays stable, and B, C and D. The derivative of K @ u reaches them through
`bilinear_step` and the impulse response, so each training step is one FFT convolution
forward and one backward. The other tabs compile the step with `jax.jit`, `nnx.jit` or
`eqx.filter_jit`. The PyTorch tab runs eagerly with `torch.autograd`, on sequences of
length 512 for 50 steps: on PyTorch the impulse response is computed by a scan that runs
one time step at a time, so a training step at length 4,096 takes about a second.

## What Structax did

The plans depend only on the structure, so a stand-in with the same shapes shows them:

```python
import numpy as np

import structax as stx

N, L = 16, 4096
A, b = stx.bilinear_step(stx.diag(-np.ones(N)), np.ones(N), 0.01)
K = stx.lti_ssm(A, b, np.ones(N), length=L, d=0.0)
u = np.ones((L, 4))
print(stx.explain(K @ u, names={K: "K"}, brief=True))
print(stx.explain(stx.solve(K, u), names={K: "K"}, brief=True))
```

```text
apply(K, y)
  query_lti_toeplitz  (K)
    lti_impulse_to_toeplitz  (K)
      apply_leaf  (K.transition)
    apply_leaf  (K)
solve(K, y)
  solve_lti_scan  (K)
    apply_leaf  (K.transition)
```

`query_lti_toeplitz` turns the state-space map into the causal Toeplitz operator of its
impulse response, and applies it with FFTs; `solve_lti_scan` runs the inverse
recurrence. Neither forms the 4,096 × 4,096 matrix.

## Beyond diagonal transitions

### Diagonal plus low rank

S4 parameterizes the transition as a normal matrix plus a low-rank term. For a discrete
transition A = diag(λ) − u vᴴ, the transfer function at the L-th roots of unity ζ is
ζ c̃ᵀ (ζ I − A)⁻¹ b + d, with c̃ = c − (Aᵀ)ᴸ c. The Woodbury identity turns each
resolvent into a Cauchy-like product, and an inverse FFT gives the impulse response:
the layer becomes a causal Toeplitz operator without running the recurrence.

```python
import jax
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(92)
n, length, d = 16, 1024, 0.2
lam = np.linspace(0.15, 0.75, n)
u, v = rng.normal(scale=0.1, size=(2, n))
b, c = rng.normal(size=(2, n))
x = rng.normal(size=length)

transition = stx.diag(lam) - stx.low_rank(u[:, None], v[:, None])
tail = c
for _ in range(length):
    tail = lam * tail - v * (u @ tail)  # (Aᵀ)ᴸ c
c_tilde = c - tail
layer = stx.lti_ssm(transition, b, length=length, d=d, c_tilde=c_tilde)
query = layer @ x
print(stx.explain(query, limits=stx.Limits(form=0), names={layer: "K"}, brief=True))
y = stx.compute(query, limits=stx.Limits(form=0)).unwrap()
```

```text
apply(K, y)
  query_lti_toeplitz  (K)
    lti_dplr_to_toeplitz  (K)
    apply_leaf  (K)
```

??? success "Checked against the recurrence and the transfer function by hand"

    ```python
    a = np.diag(lam) - np.outer(u, v)
    state, expected = np.zeros(n), []
    for value in x:
        state = a @ state + b * value
        expected.append(c @ state + d * value)
    np.testing.assert_allclose(y, expected, atol=1e-12)

    # The same transfer function: Woodbury on each resolvent, grouped as a Cauchy-like action.
    roots = np.exp(2j * np.pi * np.arange(length) / length)
    cauchy = stx.cauchy_like(roots, lam, np.ones((length, 1)), np.ones((n, 1)))
    products = np.column_stack([c_tilde * b, c_tilde * u, v * b, v * u])
    cb, cu, vb, vu = stx.compute(cauchy @ products, limits=stx.Limits(form=0)).unwrap().T
    impulse = np.fft.ifft(roots * (cb - cu * vb / (1 + vu)) + d).real
    np.testing.assert_allclose(np.convolve(impulse, x)[:length], expected, atol=1e-12)
    ```

### Time-varying transitions

When the transition, input and output vectors change at every step, as in selective
state-space models such as Mamba, the layer is `stx.causal_ssm`. It is a semiseparable
lower triangular operator, applied and inverted by recurrences. The inverse has
transitions (I − B_k C_kᵀ / (C_k·B_k + D)) A_k, and is accurate when products of these
stay bounded.

```python
import jax
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(1)
N, L = 4, 4096  # state size, sequence length
A = np.exp(-rng.uniform(0.01, 0.5, size=(L, N)))  # one diagonal transition per step
B, C, D = rng.normal(size=(L, N)) / 2, rng.normal(size=(L, N)) / 2, 1.0
K = stx.causal_ssm(A, B, C, D)
u = rng.normal(size=L)

y = stx.compute(K @ u).unwrap()
recovered = stx.compute(stx.solve(K, y)).unwrap()
print(stx.explain(K @ u, names={K: "K"}, brief=True))
print(stx.explain(stx.solve(K, y), names={K: "K"}, brief=True))

chunked = stx.causal_ssm(A, B, C, D, chunk_size=128)  # blocks of 128 steps
recovered_by_chunks = stx.compute(stx.solve(chunked, y)).unwrap()
print(stx.explain(stx.solve(chunked, y), names={chunked: "K"}, brief=True))
```

```text
apply(K, y)
  apply_semiseparable_diagonal  (K)
solve(K, y)
  substitute_semiseparable_triangular  (K)
solve(K, y)
  solve_semiseparable_triangular  (K)
```

??? success "Checked against the recurrence"

    ```python
    x, expected = np.zeros(N), []
    for k in range(L):
        x = A[k] * x + B[k] * u[k]
        expected.append(C[k] @ x + D * u[k])
    np.testing.assert_allclose(y, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(recovered, u, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(recovered_by_chunks, u, rtol=1e-8, atol=1e-8)
    ```

The first solve substitutes row by row, a sweep of 4,096 dependent steps. With
`chunk_size`, a positive static integer, the operator asks for the chunked solve of Dao
and Gu (2024) instead: the sequence is cut into blocks, the triangle inside each block
is solved for all blocks at once, and only an N-sized state passes from one block to the
next. The blocks are used when 1 < `chunk_size` < n; otherwise the solve substitutes row
by row. The plan checks at run time that the products inside each block stay in
floating-point range, and falls back to the row-by-row sweep where they do not. The
chunks pay off on parallel hardware; on a CPU, as here, the sweep is faster.

## References

- Albert Gu, Karan Goel and Christopher Ré, *Efficiently modeling long sequences with
  structured state spaces*, ICLR 2022. [arXiv:2111.00396](https://arxiv.org/abs/2111.00396)
- Albert Gu, Ankit Gupta, Karan Goel and Christopher Ré, *On the parameterization and
  initialization of diagonal state space models*, NeurIPS 2022.
  [arXiv:2206.11893](https://arxiv.org/abs/2206.11893)
- Jimmy T. H. Smith, Andrew Warrington and Scott W. Linderman, *Simplified state space
  layers for sequence modeling*, ICLR 2023. [arXiv:2208.04933](https://arxiv.org/abs/2208.04933)
- Albert Gu and Tri Dao, *Mamba: linear-time sequence modeling with selective state
  spaces*, COLM 2024. [arXiv:2312.00752](https://arxiv.org/abs/2312.00752)
- Tri Dao and Albert Gu, *Transformers are SSMs: generalized models and efficient
  algorithms through structured state space duality*, ICML 2024.
  [arXiv:2405.21060](https://arxiv.org/abs/2405.21060)

## Next

- [Signals](signals.md): Toeplitz and Hankel operators applied with FFTs.
- [Derivatives](../guide/derivatives.md): how derivatives reach the parameters of a
  structured operator.
