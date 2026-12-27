<!-- generated-from: notebooks/second_order_training.py -->

# Train a network with matrix-free Gauss–Newton steps

<div class="notebook-actions" markdown>

[Open in Colab](https://colab.research.google.com/github/nkiyohara/structax/blob/main/notebooks/second_order_training.ipynb){ .md-button .md-button--primary .notebook-colab target="_blank" rel="noopener" }
[Download .ipynb](https://raw.githubusercontent.com/nkiyohara/structax/main/notebooks/second_order_training.ipynb){ .md-button .notebook-download download="second_order_training.ipynb" }

</div>

Gradient descent and Adam move the weights along the slope of the loss, and a learning
rate decides how far. A *Gauss–Newton* step also uses the curvature, which sets the
length of the step. For a least-squares loss $\tfrac12 \lVert r(\theta) \rVert^2$ with
residuals $r$ and Jacobian $J = \partial r / \partial \theta$, the damped step $\delta$
solves

$$
(J^{\mathsf T} J + \lambda I)\,\delta = -J^{\mathsf T} r ,
$$

the Levenberg–Marquardt system: $J^{\mathsf T} J$ is the curvature of the residuals
linearized at $\theta$, and the damping $\lambda$ keeps the step short where that
linearization is not trusted.

$J$ has one row per residual and one column per parameter,
and $J^{\mathsf T} J$ is $p \times p$ for $p$ parameters. The network below is small,
$p = 1{,}153$, but at a million parameters $J^{\mathsf T} J$ would hold $10^{12}$
entries. Conjugate gradients never needs it: each iteration takes one product
$J v$, a forward-mode derivative of the model (a JVP), and one product $J^{\mathsf T} u$,
a reverse-mode derivative (a VJP). Structax builds the operator from the model,
and under `stx.Limits(max_dense_entries=0)` the planner rejects any plan that would
form a matrix.

The same step runs in five frameworks below. Each wraps its own model in flat
parameter coordinates, with `module_coordinates(model)` for a module or
`pytree_coordinates(params)` for a tree of arrays; from there the Structax lines are
identical.

The notebook runs on a CPU. A GPU is optional, for larger networks or datasets.

It uses `module_coordinates(model).jacobian` and `pytree_coordinates` from
[`structax.interop`](../reference/interop.md),
[`curvature.gauss_newton`](../reference/curvature.md), a named
[`stx.methods.CG`](../reference/methods.md),
[`stx.Limits(max_dense_entries=0)`](../reference/planning.md), which forbids forming
any matrix, and `stx.results`, which returns each step with its
status and CG iteration count.

## The data

Sixty-four noisy samples of $\sin x$ on $[-3, 3]$, shared by every framework. The
loss of $\sin x$ itself on these samples, about 0.08, is the floor a good fit should
reach without going far below it.

```python
import numpy as np

rng = np.random.default_rng(0)
x_data = rng.uniform(-3, 3, (64, 1))
y_data = np.sin(x_data[:, 0]) + 0.05 * rng.standard_normal(64)
noise_floor = np.sum((y_data - np.sin(x_data[:, 0])) ** 2) / 2
print(f"loss of sin x on the samples: {noise_floor:.3g}")
```

```text
loss of sin x on the samples: 0.0785
```

## Why the solve must be iterative

Under `stx.Limits(max_dense_entries=0)` no plan may form a matrix, so a direct factorization is
off the table and the solve has to be an iteration. An iteration runs only when you
name it. Ask without `method=` and the planner refuses *before running anything*,
and lists what would work. A tiny stand-in shows it:

```python
import jax.numpy as jnp

import structax as stx
from structax import curvature
from structax.interop.jax import pytree_coordinates

MATRIX_FREE = stx.Limits(max_dense_entries=0)
params = {"w": jnp.ones((8, 16))}
J = pytree_coordinates(params).jacobian(lambda p: jnp.tanh(p["w"]).sum(axis=1))
H = curvature.gauss_newton(J, damping=1.0)
try:
    stx.plan(stx.inv(H) @ jnp.ones(128), limits=MATRIX_FREE, names={H: "H"})
except stx.PlanningError as error:
    print(error)
```

```text
cannot answer  solve(H, y)
  at       H
  missing  lu: forming the matrix needs 64 entries; Limits.max_dense_entries is 0
           woodbury [update: H.terms[0]]: needs apply(…)
  options  stx.solve(H, y, method=stx.methods.Auto())
           limits=stx.Limits(max_dense_entries=64)
           limits=stx.Limits(max_dense_entries=16384)
           stx.solve(H, y, method=stx.methods.CG()) (also BiCGSTAB, Chebyshev, FlexibleCG, FlexibleGMRES, MINRES, GMRES)
  note     Remedy search truncated after 10 trials.
```

`curvature.gauss_newton(J, damping=1.0)` is the operator $J^{\mathsf T} J + \lambda I$
with the damping written by you; Structax never adds any of its own. `jacobian`
wraps the function as an operator that can only be *applied*, so the only plans
left are the Krylov methods in the list. CG fits: the matrix is symmetric positive
definite.

## One step, five frameworks

Every tab trains the same $1 \to 32 \to 32 \to 1$ tanh network for eight steps, and
every step is one call to `stx.results`, which returns the step with its status and
diagnostics so the loop can print the CG iteration count:

1. `coords = module_coordinates(model)` flattens the parameters into a vector;
2. `coords.jacobian(residual)` is $J$, applied by JVPs and VJPs;
3. `stx.solve(H, -g, method=cg)` runs CG on $J^{\mathsf T} J + I$ under `MATRIX_FREE`;
4. the step is mapped back into the framework's own parameter structure.

The step's status is `OK` only when CG meets the tolerance you set; otherwise it is
`NOT_CONVERGED` and the value is NaN, so a failed solve cannot enter the weights
unnoticed. Each initialization is the framework's own, so the loss curves differ in
detail.

=== "JAX"

    The parameters are a plain list of dictionaries, a pytree. `jax.jit` compiles the
    whole step, model derivatives and CG iterations included, into one program.

    ```python
    import jax

    jax.config.update("jax_enable_x64", True)
    x, y = jnp.asarray(x_data), jnp.asarray(y_data)


    def init(key, sizes=(1, 32, 32, 1)):
        keys = jax.random.split(key, len(sizes) - 1)
        return [
            {"w": jax.random.normal(k, (a, b)) / np.sqrt(a), "b": jnp.zeros(b)}
            for k, a, b in zip(keys, sizes[:-1], sizes[1:])
        ]


    def predict(params, h):
        for layer in params[:-1]:
            h = jnp.tanh(h @ layer["w"] + layer["b"])
        return (h @ params[-1]["w"] + params[-1]["b"])[:, 0]


    def residual(params):
        return predict(params, x) - y


    def loss(params):
        return residual(params) @ residual(params) / 2


    cg = stx.methods.CG(rtol=1e-8, max_iterations=200)


    @jax.jit
    def gauss_newton_step(params):
        coords = pytree_coordinates(params)
        H = curvature.gauss_newton(coords.jacobian(residual), damping=1.0)
        g = coords.ravel(jax.grad(loss)(params))
        delta = stx.results(stx.solve(H, -g, method=cg), limits=MATRIX_FREE)
        return coords.unravel(coords.vector + delta.value), delta


    params = init(jax.random.key(0))
    print(f"start   loss {loss(params):.3g}")
    for step in range(1, 9):
        params, delta = gauss_newton_step(params)
        iterations = int(delta.diagnostics.iterations)
        print(f"step {step}  loss {loss(params):.3g}  {delta.status_name}, {iterations} CG iterations")
    ```

    ```text
    start   loss 26.2
    step 1  loss 0.899  OK, 9 CG iterations
    step 2  loss 0.551  OK, 11 CG iterations
    step 3  loss 0.367  OK, 11 CG iterations
    step 4  loss 0.175  OK, 13 CG iterations
    step 5  loss 0.113  OK, 13 CG iterations
    step 6  loss 0.0974  OK, 15 CG iterations
    step 7  loss 0.0888  OK, 15 CG iterations
    step 8  loss 0.0835  OK, 15 CG iterations
    ```

    ??? success "One step checked against a dense solve"

        ```python
        _, delta = gauss_newton_step(params)
        coords = pytree_coordinates(params)
        J = jax.jacfwd(lambda v: residual(coords.unravel(v)))(coords.vector)
        H = J.T @ J + np.eye(coords.size)
        expected = np.linalg.solve(H, -J.T @ residual(params))
        np.testing.assert_allclose(delta.value, expected, rtol=1e-6, atol=1e-9)
        ```

    For comparison, train the same network from the same start with
    Adam (learning rate $10^{-2}$, from Optax). Steps are not a fair unit of comparison, since
    a Gauss–Newton step does more work, so also count *network products*: a gradient is
    one VJP, and each CG iteration costs one JVP and one VJP.

    ```python
    import optax

    params = init(jax.random.key(0))
    gn_losses, gn_products = [float(loss(params))], [0]
    for _ in range(8):
        params, delta = gauss_newton_step(params)
        gn_losses.append(float(loss(params)))
        gn_products.append(gn_products[-1] + 1 + 2 * int(delta.diagnostics.iterations))
    gn_params = params

    adam = optax.adam(1e-2)


    @jax.jit
    def adam_step(params, state):
        updates, state = adam.update(jax.grad(loss)(params), state)
        return optax.apply_updates(params, updates), state


    params = init(jax.random.key(0))
    state = adam.init(params)
    adam_params = [params]
    for _ in range(1000):
        params, state = adam_step(params, state)
        adam_params.append(params)
    adam_losses = [float(loss(p)) for p in adam_params]

    budget = gn_products[-1]
    print(f"Gauss–Newton, 8 steps, {budget} products: loss {gn_losses[-1]:.3g}")
    print(f"Adam, 8 steps: loss {adam_losses[8]:.3g}")
    print(f"Adam, {budget} steps, {budget} products: loss {adam_losses[budget]:.3g}")

    # Kept under their own names, so the figures below use the JAX run.
    jax_gn_losses, jax_gn_products, jax_adam_losses = gn_losses, gn_products, adam_losses
    jax_grid = np.linspace(-3.5, 3.5, 141)
    grid = jnp.asarray(jax_grid)[:, None]
    jax_gn_fit = np.asarray(predict(gn_params, grid))
    jax_adam_fits = {k: np.asarray(predict(adam_params[k], grid)) for k in (8, budget)}
    ```

    ```text
    Gauss–Newton, 8 steps, 212 products: loss 0.0835
    Adam, 8 steps: loss 4.24
    Adam, 212 steps, 212 products: loss 0.0817
    ```

=== "Flax NNX"

    An NNX model is a mutable Python object. `nnx.jit` traces it like a pytree, and
    `nnx.update` writes the new parameters back into the model in place, so the step
    returns only the Structax result.

    ```python
    # pip install "structax[flax]"
    import jax
    from flax import nnx

    from structax.interop.flax import module_coordinates

    jax.config.update("jax_enable_x64", True)
    x, y = jnp.asarray(x_data), jnp.asarray(y_data)


    class MLP(nnx.Module):
        def __init__(self, rngs):
            sizes = (1, 32, 32, 1)
            self.layers = nnx.List(
                [nnx.Linear(a, b, param_dtype=jnp.float64, rngs=rngs) for a, b in zip(sizes, sizes[1:])]
            )

        def __call__(self, h):
            *hidden, last = self.layers
            for layer in hidden:
                h = jnp.tanh(layer(h))
            return last(h)


    def residual(model):
        return model(x)[:, 0] - y


    def loss(model):
        return residual(model) @ residual(model) / 2


    cg = stx.methods.CG(rtol=1e-8, max_iterations=200)


    @nnx.jit
    def gauss_newton_step(model):
        coords = module_coordinates(model)
        H = curvature.gauss_newton(coords.jacobian(residual), damping=1.0)
        g = coords.ravel(nnx.grad(loss)(model))
        delta = stx.results(stx.solve(H, -g, method=cg), limits=MATRIX_FREE)
        nnx.update(model, coords.state(coords.vector + delta.value))
        return delta


    model = MLP(nnx.Rngs(0))
    print(f"start   loss {loss(model):.3g}")
    for step in range(1, 9):
        delta = gauss_newton_step(model)
        iterations = int(delta.diagnostics.iterations)
        print(f"step {step}  loss {loss(model):.3g}  {delta.status_name}, {iterations} CG iterations")
    ```

    ```text
    start   loss 12.4
    step 1  loss 1.3  OK, 10 CG iterations
    step 2  loss 0.771  OK, 11 CG iterations
    step 3  loss 0.234  OK, 14 CG iterations
    step 4  loss 0.146  OK, 14 CG iterations
    step 5  loss 0.122  OK, 14 CG iterations
    step 6  loss 0.108  OK, 13 CG iterations
    step 7  loss 0.0993  OK, 14 CG iterations
    step 8  loss 0.0932  OK, 14 CG iterations
    ```

    ??? success "One step checked against a dense solve"

        ```python
        coords = module_coordinates(model)
        J = jax.jacfwd(lambda v: residual(coords.unravel(v)))(coords.vector)
        expected = np.linalg.solve(J.T @ J + np.eye(coords.size), -J.T @ residual(model))
        delta = gauss_newton_step(model)
        np.testing.assert_allclose(delta.value, expected, rtol=1e-6, atol=1e-9)
        ```

=== "Flax Linen"

    A Linen module is stateless: `model.init` returns a parameter dictionary and
    `model.apply` runs the network with it. That dictionary is a pytree, so the JAX
    adapter `structax.interop.jax` handles it and `jax.jit` compiles the step.

    ```python
    # pip install "structax[flax]"
    import flax.linen as nn
    import jax

    from structax.interop.jax import pytree_coordinates

    jax.config.update("jax_enable_x64", True)
    x, y = jnp.asarray(x_data), jnp.asarray(y_data)


    class MLP(nn.Module):
        @nn.compact
        def __call__(self, h):
            for width in (32, 32):
                h = jnp.tanh(nn.Dense(width, param_dtype=jnp.float64)(h))
            return nn.Dense(1, param_dtype=jnp.float64)(h)


    model = MLP()


    def residual(params):
        return model.apply({"params": params}, x)[:, 0] - y


    def loss(params):
        return residual(params) @ residual(params) / 2


    cg = stx.methods.CG(rtol=1e-8, max_iterations=200)


    @jax.jit
    def gauss_newton_step(params):
        coords = pytree_coordinates(params)
        H = curvature.gauss_newton(coords.jacobian(residual), damping=1.0)
        g = coords.ravel(jax.grad(loss)(params))
        delta = stx.results(stx.solve(H, -g, method=cg), limits=MATRIX_FREE)
        return coords.unravel(coords.vector + delta.value), delta


    params = model.init(jax.random.key(0), x)["params"]
    print(f"start   loss {loss(params):.3g}")
    for step in range(1, 9):
        params, delta = gauss_newton_step(params)
        iterations = int(delta.diagnostics.iterations)
        print(f"step {step}  loss {loss(params):.3g}  {delta.status_name}, {iterations} CG iterations")
    ```

    ```text
    start   loss 76
    step 1  loss 1.28  OK, 9 CG iterations
    step 2  loss 1.33  OK, 9 CG iterations
    step 3  loss 0.528  OK, 11 CG iterations
    step 4  loss 0.29  OK, 14 CG iterations
    step 5  loss 0.141  OK, 14 CG iterations
    step 6  loss 0.114  OK, 14 CG iterations
    step 7  loss 0.101  OK, 15 CG iterations
    step 8  loss 0.0934  OK, 15 CG iterations
    ```

    ??? success "One step checked against a dense solve"

        ```python
        _, delta = gauss_newton_step(params)
        coords = pytree_coordinates(params)
        J = jax.jacfwd(lambda v: residual(coords.unravel(v)))(coords.vector)
        expected = np.linalg.solve(J.T @ J + np.eye(coords.size), -J.T @ residual(params))
        np.testing.assert_allclose(delta.value, expected, rtol=1e-6, atol=1e-9)
        ```

=== "Equinox"

    An Equinox model is a pytree with arrays and non-array leaves (the activation).
    `eqx.filter_jit` traces only the arrays, `module_coordinates` gives
    coordinates to those arrays alone, and `eqx.apply_updates` adds the step.

    ```python
    # pip install "structax[equinox]"
    import equinox as eqx
    import jax

    from structax.interop.equinox import module_coordinates

    jax.config.update("jax_enable_x64", True)
    x, y = jnp.asarray(x_data), jnp.asarray(y_data)


    def residual(model):
        return jax.vmap(model)(x)[:, 0] - y


    def loss(model):
        return residual(model) @ residual(model) / 2


    cg = stx.methods.CG(rtol=1e-8, max_iterations=200)


    @eqx.filter_jit
    def gauss_newton_step(model):
        coords = module_coordinates(model)
        H = curvature.gauss_newton(coords.jacobian(residual), damping=1.0)
        g = coords.ravel(eqx.filter_grad(loss)(model))
        delta = stx.results(stx.solve(H, -g, method=cg), limits=MATRIX_FREE)
        return eqx.apply_updates(model, coords.unravel(delta.value)), delta


    key = jax.random.key(0)
    model = eqx.nn.MLP(1, 1, width_size=32, depth=2, activation=jnp.tanh, key=key)
    print(f"start   loss {loss(model):.3g}")
    for step in range(1, 9):
        model, delta = gauss_newton_step(model)
        iterations = int(delta.diagnostics.iterations)
        print(f"step {step}  loss {loss(model):.3g}  {delta.status_name}, {iterations} CG iterations")
    ```

    ```text
    start   loss 12.3
    step 1  loss 1.68  OK, 8 CG iterations
    step 2  loss 0.412  OK, 10 CG iterations
    step 3  loss 0.21  OK, 11 CG iterations
    step 4  loss 0.136  OK, 11 CG iterations
    step 5  loss 0.0942  OK, 11 CG iterations
    step 6  loss 0.0816  OK, 12 CG iterations
    step 7  loss 0.0772  OK, 13 CG iterations
    step 8  loss 0.0756  OK, 12 CG iterations
    ```

    ??? success "One step checked against a dense solve"

        ```python
        _, delta = gauss_newton_step(model)
        coords = module_coordinates(model)
        J = jax.jacfwd(lambda v: residual(eqx.apply_updates(model, coords.unravel(v))))(
            jnp.zeros(coords.size)
        )
        expected = np.linalg.solve(J.T @ J + np.eye(coords.size), -J.T @ residual(model))
        np.testing.assert_allclose(delta.value, expected, rtol=1e-6, atol=1e-9)
        ```

=== "PyTorch"

    PyTorch runs eagerly, with derivatives through `torch.autograd` and `torch.func`.
    `module_coordinates(model)` reads the module's named parameters; `jacobian(residual, x)`
    passes the input through to the residual, and the step is added to the parameters
    in place under `torch.no_grad()`.

    ```python
    # pip install "structax[torch]"
    import torch

    from structax.interop.torch import module_coordinates

    x_t, y_t = torch.from_numpy(x_data), torch.from_numpy(y_data)
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(1, 32),
        torch.nn.Tanh(),
        torch.nn.Linear(32, 32),
        torch.nn.Tanh(),
        torch.nn.Linear(32, 1),
    ).double()


    def residual(model, x):
        return model(x)[:, 0] - y_t


    def loss(model):
        return residual(model, x_t) @ residual(model, x_t) / 2


    cg = stx.methods.CG(rtol=1e-8, max_iterations=200)


    def gauss_newton_step(model):
        coords = module_coordinates(model)
        H = curvature.gauss_newton(coords.jacobian(residual, x_t), damping=1.0)
        names, params = zip(*model.named_parameters())
        g = coords.ravel(dict(zip(names, torch.autograd.grad(loss(model), params))))
        delta = stx.results(stx.solve(H, -g, method=cg), limits=MATRIX_FREE)
        with torch.no_grad():
            for name, update in coords.unravel(delta.value).items():
                model.get_parameter(name).add_(update)
        return delta


    print(f"start   loss {loss(model):.3g}")
    for step in range(1, 9):
        delta = gauss_newton_step(model)
        iterations = int(delta.diagnostics.iterations)
        print(f"step {step}  loss {loss(model):.3g}  {delta.status_name}, {iterations} CG iterations")
    ```

    ```text
    start   loss 9.64
    step 1  loss 0.709  OK, 8 CG iterations
    step 2  loss 0.185  OK, 11 CG iterations
    step 3  loss 0.109  OK, 11 CG iterations
    step 4  loss 0.0865  OK, 13 CG iterations
    step 5  loss 0.0784  OK, 12 CG iterations
    step 6  loss 0.0755  OK, 12 CG iterations
    step 7  loss 0.0744  OK, 13 CG iterations
    step 8  loss 0.0739  OK, 13 CG iterations
    ```

    ??? success "One step checked against a dense solve"

        ```python
        coords = module_coordinates(model)
        J = torch.func.jacrev(
            lambda v: torch.func.functional_call(model, coords.unravel(v), (x_t,))[:, 0] - y_t
        )(coords.vector)
        H = J.T @ J + torch.eye(coords.size, dtype=J.dtype)
        expected = torch.linalg.solve(H, -J.T @ residual(model, x_t))
        delta = gauss_newton_step(model)
        torch.testing.assert_close(delta.value, expected, rtol=1e-6, atol=1e-9)
        ```

In every framework the first step cuts the loss by roughly an order of magnitude,
and eight steps bring it to the loss of $\sin x$ itself, about 0.08, with no
learning rate to tune. CG needs only 8 to 15 iterations per step here: the damping
$\lambda = 1$ keeps $J^{\mathsf T} J + I$ well conditioned.

## Gauss–Newton against Adam

From the JAX tab. Per step (left), Gauss–Newton is far ahead: eight
steps reach a loss that Adam needs about two hundred steps for, after an early
overshoot that is its learning rate at work. Per network product (right), the two
are level on this small problem, because each Gauss–Newton step spends its products
on a CG solve. What Gauss–Newton buys is fewer, better-scaled steps and no learning
rate to tune; and the products inside one step are a single solve with no
optimizer state in between, which batches well on parallel hardware.

![Matrix-free Gauss–Newton against Adam](../figures/examples/second-order-loss-light.svg#only-light)
![Matrix-free Gauss–Newton against Adam](../figures/examples/second-order-loss-dark.svg#only-dark)

And the functions themselves. After eight steps Gauss–Newton already follows
$\sin x$ through the data; Adam after eight steps is still a flattened sketch of
it, and catches up after as many steps as Gauss–Newton spent network products.
Outside $[-3, 3]$, marked by the dashed verticals, there are no data and the fits
part from $\sin x$; the [Laplace uncertainty](laplace-uncertainty.md) notebook puts
error bars on exactly that.

![The fitted functions](../figures/examples/second-order-fit-light.svg#only-light)
![The fitted functions](../figures/examples/second-order-fit-dark.svg#only-dark)

## What Structax did

Each Gauss–Newton step is one `stx.results`. `module_coordinates(model)` gives the parameters
flat coordinates, and `jacobian` wraps the residual function as an operator that
can only be applied: a product $J v$ is a Jacobian-vector product of the model and
$J^{\mathsf T} u$ a vector-Jacobian product. No $64 \times 1{,}153$ Jacobian and no
$1{,}153 \times 1{,}153$ curvature matrix exists at any point, and
`stx.Limits(max_dense_entries=0)` would have refused a plan that built one. The dense checks
in each tab form both, once, only to confirm the answer.

For larger models, the memory of a step is a few parameter-sized vectors, and
its cost is the CG iterations times a forward and a backward pass. See
[curvature](../guide/curvature.md) for the other curvature operators, and
[results and failures](../guide/results-and-failures.md) for statuses such as
`NOT_CONVERGED`.

## References

- K. Levenberg, *A method for the solution of certain non-linear problems in least
  squares*, Quarterly of Applied Mathematics 2 (1944).
  [doi:10.1090/qam/10666](https://doi.org/10.1090/qam/10666)
- D. W. Marquardt, *An algorithm for least-squares estimation of nonlinear
  parameters*, Journal of the Society for Industrial and Applied Mathematics 11 (1963).
  [doi:10.1137/0111030](https://doi.org/10.1137/0111030)
- M. R. Hestenes and E. Stiefel, *Methods of conjugate gradients for solving linear
  systems*, Journal of Research of the National Bureau of Standards 49 (1952).
  [doi:10.6028/jres.049.044](https://doi.org/10.6028/jres.049.044)
- N. N. Schraudolph, *Fast curvature matrix-vector products for second-order
  gradient descent*, Neural Computation 14 (2002).
  [doi:10.1162/08997660260028683](https://doi.org/10.1162/08997660260028683)
- J. Martens, *Deep learning via Hessian-free optimization*, ICML (2010).
  [Proceedings](https://icml.cc/Conferences/2010/papers/458.pdf)
- D. P. Kingma and J. Ba, *Adam: a method for stochastic optimization*, ICLR (2015).
  [arXiv:1412.6980](https://arxiv.org/abs/1412.6980)

## Next

- [Laplace uncertainty](laplace-uncertainty.md): the same curvature at the fitted
  parameters, used for posterior variances and predictive error bars.
- [Derivatives](../guide/derivatives.md): how Structax differentiates solves and log
  determinants.
