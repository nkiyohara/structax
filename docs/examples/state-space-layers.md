<!-- generated-from: notebooks/state_space_layers.py -->

# Train a state-space layer on long sequences

<div class="notebook-actions" markdown>

[Open in Colab](https://colab.research.google.com/github/nkiyohara/structax/blob/main/notebooks/state_space_layers.ipynb){ .md-button .md-button--primary .notebook-colab target="_blank" rel="noopener" }
[Download .ipynb](https://raw.githubusercontent.com/nkiyohara/structax/main/notebooks/state_space_layers.ipynb){ .md-button .notebook-download download="state_space_layers.ipynb" }

</div>

A linear state-space layer, as in S4 and S5, maps an input sequence $u$ to an output
sequence $y$ through a hidden state $s$ of size $N$:

$$
s_{t+1} = \bar A s_t + \bar B u_t, \qquad y_t = C s_{t+1} + D u_t, \qquad s_0 = 0 .
$$

The state is updated first and then read. Every causal builder in Structax uses this
post-update convention: `lti_state_space` here, `causal_state_space` and
`block_causal_state_space` for time-varying layers, and the `state_response` query
that returns the final state as well as the outputs. $\bar A$ and $\bar B$ come from a
continuous system $\dot s = A s + B u$, discretized with time step $\Delta t$.

Over a sequence of length $L$ the layer is a lower triangular $L \times L$ Toeplitz
matrix $K$. Its first column is the impulse response
$k_0 = C \bar B + D$, $k_j = C \bar A^{j} \bar B$, and $y = K u$. Structax keeps $K$ as
one operator and never forms its $L^2$ entries:

- `K @ u` computes the impulse response and convolves with FFTs, in $O(L \log L)$;
- `stx.inv(K) @ y` runs the inverse recurrence, a scan in $O(L N)$, and returns the
  input that produced $y$;
- `state_response(K, u)` returns the outputs and the final state, so a long
  sequence can be processed in pieces.

This notebook trains a layer with a diagonal continuous transition, discretized by
the bilinear transform, to reproduce a fixed filter on four sequences of 4,096 steps.
The same layer is written as a module of each framework, trained by that framework's
optimizer, then checked step by step against the recurrence in NumPy.

The notebook runs on a CPU. A GPU is optional, for longer sequences.

It uses `stx.structures.lti_state_space`, `stx.structures.causal_state_space`,
`bilinear_step` and `state_response` from [state space](../reference/state_space.md), an
operator applied to a matrix of sequences, `stx.inv` for the inverse layer, and the
`@stx.compute` decorator on a module's forward method.

## The task: learn a filter

The inputs are four sequences of white noise, stored as the columns of a
$4096 \times 4$ matrix. The target is each input convolved with the filter
$h(t) = \Delta t\,(e^{-2t} - \tfrac12 e^{-20t})$, a fast negative mode on top of a slow
positive one. A layer of $N = 16$ states can represent it exactly: it needs two of its
continuous rates near 2 and 20. `recurrence` is the layer run one step at a time in
NumPy, the reference every framework is checked against.

```python
import jax
import jax.numpy as jnp
import numpy as np
from scipy.signal import fftconvolve

import structax as stx
from structax.state_space import bilinear_step, state_response
from structax.structures import causal_state_space, lti_state_space

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
MATRIX_FREE = stx.Limits(max_dense_entries=0)
N, L, dt = 16, 4096, 0.01  # state size, sequence length, time step
u = rng.standard_normal((L, 4))  # four sequences, as columns
t = dt * np.arange(L)
h = dt * (np.exp(-2 * t) - 0.5 * np.exp(-20 * t))  # the filter to learn
target = fftconvolve(u, h[:, None])[:L]


def recurrence(rates, b, c, d, u):
    """The layer, one step at a time: s[t+1] = a s[t] + b̄ u[t], y[t] = c·s[t+1] + d u[t]."""
    rates, b, c, d, u = (np.asarray(x) for x in (rates, b, c, d, u))
    a = (1 + dt / 2 * rates) / (1 - dt / 2 * rates)  # the bilinear transform
    b_bar = dt * b / (1 - dt / 2 * rates)
    state, y = np.zeros((len(rates), u.shape[1])), np.empty(u.shape)
    for k in range(len(u)):
        state = a[:, None] * state + b_bar[:, None] * u[k]
        y[k] = c @ state + d * u[k]
    return y


print(f"{u.shape[1]} sequences of {L:,} steps, target RMS {np.sqrt(np.mean(target**2)):.4f}")
```

```text
4 sequences of 4,096 steps, target RMS 0.0452
```

## One layer, five frameworks

The layer's parameters are the continuous rates, through their logarithms so that
every rate stays negative and the layer stays stable, and $B$, $C$ and $D$.
`bilinear_step` turns the continuous diagonal transition into $\bar A$ and
$\bar B$, and `lti_state_space` builds $K$. The derivative of the loss reaches the
parameters through the bilinear step and the impulse response, so a training step is
one FFT convolution forward and one backward. Each tab is the same experiment in one
framework: pick the one you use. A forward method decorated with `@stx.compute`
returns the array its query asks for, so the layer is an ordinary module of its
framework, under `nnx.jit`, `eqx.filter_jit` or `torch.autograd`. Every tab ends by
applying the trained $K$ and then its inverse, which must give back the input.

=== "JAX"

    ```python
    import optax


    def ssm(params):
        rates = -jnp.exp(params["log_rate"])
        A, b = bilinear_step(stx.diag(rates), params["b"], dt)
        return lti_state_space(A, b, params["c"], length=L, d=params["d"])


    @stx.compute
    def apply_layer(params, u):
        return ssm(params) @ u


    def loss(params):
        return jnp.mean((apply_layer(params, u) - target) ** 2)


    params = {
        "log_rate": jnp.log(jnp.linspace(0.5, 20.0, N)),
        "b": jnp.ones(N),
        "c": jnp.zeros(N),
        "d": jnp.zeros(()),
    }
    adam = optax.adam(0.05)


    @jax.jit
    def train(params, state):
        value, grads = jax.value_and_grad(loss)(params)
        updates, state = adam.update(grads, state)
        return optax.apply_updates(params, updates), state, value


    state, history = adam.init(params), []
    for _ in range(200):
        params, state, value = train(params, state)
        history.append(float(value))
    print(f"loss {history[0]:.1e} -> {loss(params):.1e}")

    K = ssm(params)
    y = stx.compute(K @ u)
    recovered = stx.compute(stx.inv(K) @ y)  # the input, from the output
    impulse = stx.compute(K @ np.eye(L, 1))[:, 0]  # the first column of K
    print(f"largest error of the learned filter {np.abs(impulse - h).max():.1e}")
    jax_history, jax_impulse, jax_y, jax_recovered = history, impulse, y, recovered
    ```

    ```text
    loss 2.0e-03 -> 9.5e-08
    largest error of the learned filter 2.8e-05
    ```

    ??? success "Checked against the recurrence"

        ```python
        expected = recurrence(-np.exp(params["log_rate"]), params["b"], params["c"], params["d"], u)
        np.testing.assert_allclose(y, expected, atol=1e-12)
        np.testing.assert_allclose(recovered, u, atol=1e-10)
        ```

=== "Flax NNX"

    ```python
    import optax
    from flax import nnx


    class SSMLayer(nnx.Module):
        def __init__(self, state_size):
            self.log_rate = nnx.Param(jnp.log(jnp.linspace(0.5, 20.0, state_size)))
            self.b = nnx.Param(jnp.ones(state_size))
            self.c = nnx.Param(jnp.zeros(state_size))
            self.d = nnx.Param(jnp.zeros(()))

        def operator(self, length):
            rates = -jnp.exp(self.log_rate[...])
            A, b = bilinear_step(stx.diag(rates), self.b[...], dt)
            return lti_state_space(A, b, self.c[...], length=length, d=self.d[...])

        @stx.compute
        def __call__(self, u):
            return self.operator(u.shape[0]) @ u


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
    y = stx.compute(K @ u)
    recovered = stx.compute(stx.inv(K) @ y)  # the input, from the output
    ```

    ```text
    loss 2.0e-03 -> 9.5e-08
    ```

    ??? success "Checked against the recurrence"

        ```python
        rates = -np.exp(model.log_rate[...])
        expected = recurrence(rates, model.b[...], model.c[...], model.d[...], u)
        np.testing.assert_allclose(y, expected, atol=1e-12)
        np.testing.assert_allclose(recovered, u, atol=1e-10)
        ```

=== "Flax Linen"

    ```python
    import flax.linen as nn
    import optax


    class SSMLayer(nn.Module):
        state_size: int

        def setup(self):
            n = self.state_size
            self.log_rate = self.param("log_rate", lambda key: jnp.log(jnp.linspace(0.5, 20.0, n)))
            self.b = self.param("b", nn.initializers.ones, (n,), jnp.float64)
            self.c = self.param("c", nn.initializers.zeros, (n,), jnp.float64)
            self.d = self.param("d", nn.initializers.zeros, (), jnp.float64)

        def operator(self, length):
            A, b = bilinear_step(stx.diag(-jnp.exp(self.log_rate)), self.b, dt)
            return lti_state_space(A, b, self.c, length=length, d=self.d)

        @stx.compute
        def __call__(self, u):
            return self.operator(u.shape[0]) @ u


    model = SSMLayer(N)


    def loss(params):
        return jnp.mean((model.apply({"params": params}, u) - target) ** 2)


    params = model.init(jax.random.key(0), u)["params"]
    adam = optax.adam(0.05)


    @jax.jit
    def train(params, state):
        updates, state = adam.update(jax.grad(loss)(params), state)
        return optax.apply_updates(params, updates), state


    state, before = adam.init(params), loss(params)
    for _ in range(200):
        params, state = train(params, state)
    print(f"loss {before:.1e} -> {loss(params):.1e}")

    K = model.apply({"params": params}, L, method=SSMLayer.operator)
    y = stx.compute(K @ u)
    recovered = stx.compute(stx.inv(K) @ y)  # the input, from the output
    ```

    ```text
    loss 2.0e-03 -> 9.5e-08
    ```

    ??? success "Checked against the recurrence"

        ```python
        expected = recurrence(-np.exp(params["log_rate"]), params["b"], params["c"], params["d"], u)
        np.testing.assert_allclose(y, expected, atol=1e-12)
        np.testing.assert_allclose(recovered, u, atol=1e-10)
        ```

=== "Equinox"

    ```python
    import equinox as eqx
    import optax


    class SSMLayer(eqx.Module):
        log_rate: jax.Array
        b: jax.Array
        c: jax.Array
        d: jax.Array

        def __init__(self, state_size):
            self.log_rate = jnp.log(jnp.linspace(0.5, 20.0, state_size))
            self.b, self.c, self.d = jnp.ones(state_size), jnp.zeros(state_size), jnp.zeros(())

        def operator(self, length):
            A, b = bilinear_step(stx.diag(-jnp.exp(self.log_rate)), self.b, dt)
            return lti_state_space(A, b, self.c, length=length, d=self.d)

        @stx.compute
        def __call__(self, u):
            return self.operator(u.shape[0]) @ u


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
    y = stx.compute(K @ u)
    recovered = stx.compute(stx.inv(K) @ y)  # the input, from the output
    ```

    ```text
    loss 2.0e-03 -> 9.5e-08
    ```

    ??? success "Checked against the recurrence"

        ```python
        expected = recurrence(-np.exp(model.log_rate), model.b, model.c, model.d, u)
        np.testing.assert_allclose(y, expected, atol=1e-12)
        np.testing.assert_allclose(recovered, u, atol=1e-10)
        ```

=== "PyTorch"

    ```python
    import torch

    short = 512  # PyTorch runs eagerly: a shorter sequence, see below
    u_torch, target_torch = torch.tensor(u[:short]), torch.tensor(target[:short])


    class SSMLayer(torch.nn.Module):
        def __init__(self, state_size):
            super().__init__()
            rates = torch.linspace(0.5, 20.0, state_size, dtype=torch.float64)
            self.log_rate = torch.nn.Parameter(rates.log())
            self.b = torch.nn.Parameter(torch.ones(state_size, dtype=torch.float64))
            self.c = torch.nn.Parameter(torch.zeros(state_size, dtype=torch.float64))
            self.d = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))

        def operator(self, length):
            A, b = bilinear_step(stx.diag(-self.log_rate.exp()), self.b, dt)
            return lti_state_space(A, b, self.c, length=length, d=self.d)

        @stx.compute
        def forward(self, u):
            return self.operator(u.shape[0]) @ u


    model = SSMLayer(N)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)


    def loss():
        return torch.mean((model(u_torch) - target_torch) ** 2)


    before = loss().item()
    for _ in range(50):
        optimizer.zero_grad()
        loss().backward()
        optimizer.step()
    print(f"loss {before:.1e} -> {loss().item():.1e}")

    with torch.no_grad():
        K = model.operator(short)
        y = stx.compute(K @ u_torch)
        recovered = stx.compute(stx.inv(K) @ y)  # the input, from the output
    ```

    ```text
    loss 2.4e-03 -> 1.2e-05
    ```

    ??? success "Checked against the recurrence"

        ```python
        rates, b, c, d = (p.detach().numpy() for p in (model.log_rate, model.b, model.c, model.d))
        expected = recurrence(-np.exp(rates), b, c, d, u[:short])
        np.testing.assert_allclose(y.numpy(), expected, atol=1e-12)
        np.testing.assert_allclose(recovered.numpy(), u[:short], atol=1e-10)
        ```

The JAX, Flax and Equinox tabs compile the whole training step, forward FFTs,
gradient and optimizer update, with `jax.jit`, `nnx.jit` or `eqx.filter_jit`, and
reach the same loss. The PyTorch tab runs eagerly with `torch.autograd`, on the first
512 steps for 50 Adam steps: on PyTorch the impulse response is computed by a scan
that runs one time step at a time, so a training step at length 4,096 takes about a
second. The data are the same in every tab; the PyTorch tab keeps its tensors under
their own names, so the tabs can run one after another in the same notebook.

## What the layer learned

The first column of the trained $K$ is the learned impulse response. It lies on the
target filter, including the sharp rise over the first few steps, where the fast
negative mode cancels half of the slow one. The loss falls by four orders of
magnitude in 200 Adam steps (JAX tab).

![A 16-state layer learns the filter of a 4,096-step convolution](../figures/examples/ssm-layers-filter-light.svg#only-light)
![A 16-state layer learns the filter of a 4,096-step convolution](../figures/examples/ssm-layers-filter-dark.svg#only-dark)

## Recovering the input

The layer is invertible whenever its direct term $k_0 = C \bar B + D$ is nonzero:
the inverse of a causal Toeplitz map is causal, and its state-space form has the
transition $\bar A - \bar B C \bar A / k_0$, so `stx.inv(K) @ y` is another scan of
4,096 steps. The left panel shows the output of the trained layer on the target, for
one sequence; the right panel shows how far the input recovered from that output is
from the true input, at every step.

![Applying the trained layer, and inverting it with stx.inv](../figures/examples/ssm-layers-recovery-light.svg#only-light)
![Applying the trained layer, and inverting it with stx.inv](../figures/examples/ssm-layers-recovery-dark.svg#only-dark)

## What Structax did

The plans depend only on the structure, so a stand-in with the same shapes shows them.

```python
A, b = bilinear_step(stx.diag(-np.ones(N)), np.ones(N), 0.01)
K = lti_state_space(A, b, np.ones(N), length=L, d=0.0)
print(stx.explain(K @ u, names={K: "K"}, brief=True))
print(stx.explain(stx.inv(K) @ u, names={K: "K"}, brief=True))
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

`query_lti_toeplitz` turns the state-space map into the causal Toeplitz operator of
its impulse response, and applies it with FFTs; `solve_lti_scan` runs the inverse
recurrence. Neither forms the 4,096 × 4,096 matrix.

## Streaming a long sequence in chunks

A sequence that arrives in pieces, or is too long to hold at once, can be processed
chunk by chunk. `state_response(K, u)` returns the outputs and the terminal state
$s_T$, the state after all $T$ updates, from one scan. Passing that state as
`initial_state` to the next chunk continues the recurrence exactly where it stopped,
so two chunks of 2,048 steps give the outputs of one pass over 4,096.

```python
half = lti_state_space(A, b, np.ones(N), length=L // 2, d=0.0)  # the same layer, half as long
first, carried = stx.compute(state_response(half, u[: L // 2]))
second, final = stx.compute(state_response(half, u[L // 2 :], initial_state=carried))
whole, final_whole = stx.compute(state_response(K, u))
print("state shape:", tuple(carried.shape))
print("two chunks match one pass:", bool(np.allclose(np.vstack([first, second]), whole)))
print("final states match:", bool(np.allclose(final, final_whole)))
print(stx.explain(state_response(K, u), names={K: "K"}, brief=True))
```

```text
state shape: (16, 4)
two chunks match one pass: True
final states match: True
stateresponse(K, y)
  recurrence_response  (K)
    apply_leaf  (K.transition)
```

## Beyond diagonal transitions

### Diagonal plus low rank

Start from the continuous HiPPO-LegS matrix used in S4. With indices starting at
zero, $B_i=\sqrt{2i+1}$, $A_{ii}=-(i+1)$ and $A_{ij}=-B_i B_j$ for $j<i$.
The upper triangle is zero. Set $p=B/\sqrt{2}$. Then
$A=-I/2+S-pp^\mathsf{T}$ with $S$ skew-symmetric. Diagonalizing the Hermitian
matrix $iS=V\,\mathrm{diag}(\omega)V^\mathsf{H}$ once gives
$V^\mathsf{H} A V=\mathrm{diag}(-1/2-i\omega)-vv^\mathsf{H}$,
where $v=V^\mathsf{H}p$.

```python
rng = np.random.default_rng(92)
n, length, dt, d = 16, 1024, 0.01, 0.2
i = np.arange(n)
eye = np.eye(n)
b = np.sqrt(2 * i + 1.0)
a = -np.tril(np.outer(b, b), -1) - np.diag(i + 1.0)
p = b / np.sqrt(2)
skew = a + eye / 2 + np.outer(p, p)
omega, V = np.linalg.eigh(1j * skew)
lam, v = -0.5 - 1j * omega, V.conj().T @ p
continuous = stx.diag(lam) - stx.low_rank(v[:, None])
transition, drive = bilinear_step(continuous, V.conj().T @ b, dt)
```

The finite-length readout is $\tilde c=V^\mathsf{T}(c-(\bar A^\mathsf{T})^L c)$.
The transpose follows from writing the output as $c^\mathsf{T}Vh$ in the new
basis. Here we use the small real reference matrix to construct this readout.
S4 can also learn it directly. The plan evaluates the transfer function at the
roots of unity using Woodbury and applies the resulting Toeplitz convolution
after an inverse FFT. The zero dense-entry budget applies to that plan.

```python
a_bar = np.linalg.solve(eye - dt * a / 2, eye + dt * a / 2)
b_bar = np.linalg.solve(eye - dt * a / 2, dt * b)
c, x = rng.normal(size=n), rng.normal(size=length)
c_tilde = V.T @ (c - np.linalg.matrix_power(a_bar.T, length) @ c)
layer = lti_state_space(transition, drive, length=length, d=d, c_tilde=c_tilde)
query = layer @ x
plan = stx.plan(query, limits=MATRIX_FREE)
print(stx.explain(query, limits=MATRIX_FREE, names={layer: "K"}, brief=True))
y = plan.results(query).unwrap()
```

```text
apply(K, y)
  query_lti_toeplitz  (K)
    lti_dplr_to_toeplitz  (K)
    apply_leaf  (K)
```

??? success "Checked against the real LegS recurrence and the transfer function"

    ```python
    assert "lti_dplr_to_toeplitz" in {rule.name for rule in plan.rules_used}
    np.testing.assert_allclose(skew + skew.T, 0, atol=2e-14)
    state, expected = np.zeros(n), []
    for value in x:
        state = a_bar @ state + b_bar * value
        expected.append(c @ state + d * value)
    np.testing.assert_allclose(y, expected, rtol=1e-11, atol=1e-12)

    # Evaluate the continuous resolvent after the bilinear substitution.
    # Keep the factor z + 1 in the denominator to include the Nyquist frequency.
    z = np.exp(2j * np.pi * np.arange(length) / length)
    hz = dt * (z + 1) / 2
    cauchy = 1 / ((z - 1)[:, None] - hz[:, None] * lam)
    b_hat = V.conj().T @ b
    products = np.column_stack([c_tilde * b_hat, c_tilde * v, v.conj() * b_hat, v.conj() * v])
    cb, cv, vb, vv = (cauchy @ products).T
    impulse = np.fft.ifft(z * dt * (cb - hz * cv * vb / (1 + hz * vv)) + d)
    np.testing.assert_allclose(np.convolve(impulse, x)[:length], expected, atol=1e-12)
    ```

### Time-varying transitions

When the transition, input and output vectors change at every step, as in selective
state-space models such as Mamba, the layer is `causal_state_space`:
$s_{t+1} = A_t s_t + B_t u_t$ and $y_t = C_t \cdot s_{t+1} + D u_t$, the same
post-update convention. It is a semiseparable lower triangular operator, applied and
inverted by recurrences. The inverse has transitions
$(I - B_t C_t^{\mathsf T} / (C_t \cdot B_t + D)) A_t$, and is accurate when products of
these stay bounded. With a matrix-valued input and output per step, `B` and `C` of
shape `(T, N, channels)`, the same call builds a `block_causal_state_space`.

```python
rng = np.random.default_rng(1)
N, L = 4, 4096  # state size, sequence length
A = np.exp(-rng.uniform(0.01, 0.5, size=(L, N)))  # one diagonal transition per step
B, C, D = rng.normal(size=(L, N)) / 2, rng.normal(size=(L, N)) / 2, 1.0
K = causal_state_space(A, B, C, D)
u = rng.normal(size=L)

y = stx.compute(K @ u)
recovered = stx.compute(stx.inv(K) @ y)
print(stx.explain(K @ u, names={K: "K"}, brief=True))
print(stx.explain(stx.inv(K) @ y, names={K: "K"}, brief=True))

chunked = causal_state_space(A, B, C, D, chunk_size=128)  # blocks of 128 steps
recovered_by_chunks = stx.compute(stx.inv(chunked) @ y)
print(stx.explain(stx.inv(chunked) @ y, names={chunked: "K"}, brief=True))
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
    s, expected = np.zeros(N), []
    for k in range(L):
        s = A[k] * s + B[k] * u[k]  # update the state first
        expected.append(C[k] @ s + D * u[k])  # then read it
    np.testing.assert_allclose(y, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(recovered, u, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(recovered_by_chunks, u, rtol=1e-8, atol=1e-8)
    ```

The first solve substitutes row by row, a sweep of 4,096 dependent steps. With
`chunk_size`, a positive static integer, the operator asks for the chunked solve of
Dao and Gu (2024) instead: the sequence is cut into blocks, the triangle inside each
block is solved for all blocks at once, and only an $N$-sized state passes from one
block to the next. The blocks are used when 1 < `chunk_size` < $L$; otherwise the
solve substitutes row by row. The plan checks at run time that the products inside
each block stay in floating-point range, and falls back to the row-by-row sweep where
they do not. The chunks pay off on parallel hardware; on a CPU, as here, the sweep is
faster.

## References

- Albert Gu, Karan Goel and Christopher Ré, *Efficiently modeling long sequences with
  structured state spaces*, ICLR 2022.
  [arXiv:2111.00396](https://arxiv.org/abs/2111.00396)
- Albert Gu, Ankit Gupta, Karan Goel and Christopher Ré, *On the parameterization and
  initialization of diagonal state space models*, NeurIPS 2022.
  [arXiv:2206.11893](https://arxiv.org/abs/2206.11893)
- Jimmy T. H. Smith, Andrew Warrington and Scott W. Linderman, *Simplified state space
  layers for sequence modeling*, ICLR 2023.
  [arXiv:2208.04933](https://arxiv.org/abs/2208.04933)
- Albert Gu and Tri Dao, *Mamba: linear-time sequence modeling with selective state
  spaces*, COLM 2024. [arXiv:2312.00752](https://arxiv.org/abs/2312.00752)
- Tri Dao and Albert Gu, *Transformers are SSMs: generalized models and efficient
  algorithms through structured state space duality*, ICML 2024.
  [arXiv:2405.21060](https://arxiv.org/abs/2405.21060)

API reference: [structured families](../reference/structures.md),
[interoperability](../reference/interop.md). Guides:
[state space and control](../guide/state-space-and-control.md),
[derivatives](../guide/derivatives.md). Next example: [signals](signals.md), Toeplitz
and Hankel operators applied with FFTs.
