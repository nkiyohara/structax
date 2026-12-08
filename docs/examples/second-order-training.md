# Train a network with matrix-free Gauss–Newton steps

A Gauss–Newton step fits a model by solving a linear system with the curvature of its
residuals. For a network with residuals r(θ) and Jacobian J, the damped step δ solves

$$
(J^{\mathsf T} J + \lambda I)\,\delta = -J^{\mathsf T} r .
$$

J has one row per data point and one column per parameter, so for a real network it is
too large to form. Conjugate gradients needs only products with J and Jᵀ, which are a
forward-mode and a reverse-mode derivative of the model. Here a network with 1,153
parameters is fitted to 64 noisy samples of sin x, in five steps, with each framework's
own model and parameter structure.

**You will use:** `space(model).jacobian` from `structax.interop`,
[`curvature.gauss_newton`](../reference/curvature.md), a named
[`stx.CG`](../guide/operators-and-queries.md), and `stx.Limits(form=0)`, which forbids
forming any matrix.

=== "JAX"

    ```python
    import jax
    import jax.numpy as jnp
    import numpy as np

    import structax as stx
    from structax import curvature
    from structax.interop import jax as sxj

    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.uniform(-3, 3, (64, 1)))
    y = jnp.sin(x[:, 0]) + 0.05 * jnp.asarray(rng.standard_normal(64))


    def init(key, sizes=(1, 32, 32, 1)):
        keys = jax.random.split(key, len(sizes) - 1)
        return [
            {"w": jax.random.normal(k, (a, b)) / np.sqrt(a), "b": jnp.zeros(b)}
            for k, a, b in zip(keys, sizes[:-1], sizes[1:])
        ]


    def residual(params):
        h = x
        for layer in params[:-1]:
            h = jnp.tanh(h @ layer["w"] + layer["b"])
        return (h @ params[-1]["w"] + params[-1]["b"])[:, 0] - y


    def loss(params):
        return residual(params) @ residual(params) / 2


    cg = stx.CG(rtol=1e-8, max_iterations=200)


    @jax.jit
    def gauss_newton_step(params):
        coords = sxj.space(params)
        H = curvature.gauss_newton(coords.jacobian(residual), damping=1.0)
        g = coords.ravel(jax.grad(loss)(params))
        delta = stx.compute(stx.solve(H, -g, method=cg), limits=stx.Limits(form=0))
        return coords.unravel(coords.vector + delta.value), delta


    params = init(jax.random.key(0))
    print(f"loss {loss(params):.3g}")
    for _ in range(5):
        params, delta = gauss_newton_step(params)
        print(f"loss {loss(params):.3g}", delta.status_name)
    ```

    ```text
    loss 26.2
    loss 0.899 OK
    loss 0.551 OK
    loss 0.367 OK
    loss 0.175 OK
    loss 0.113 OK
    ```

    ??? success "One step checked against a dense solve"

        ```python
        _, delta = gauss_newton_step(params)
        coords = sxj.space(params)
        J = jax.jacfwd(lambda v: residual(coords.unravel(v)))(coords.vector)
        H = J.T @ J + np.eye(coords.size)
        expected = np.linalg.solve(H, -J.T @ residual(params))
        np.testing.assert_allclose(delta.value, expected, rtol=1e-6, atol=1e-9)
        ```

=== "Flax NNX"

    ```python
    # pip install "structax[flax]"
    import jax
    import jax.numpy as jnp
    import numpy as np
    from flax import nnx

    import structax as stx
    from structax import curvature
    from structax.interop import flax as sxf

    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.uniform(-3, 3, (64, 1)))
    y = jnp.sin(x[:, 0]) + 0.05 * jnp.asarray(rng.standard_normal(64))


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


    cg = stx.CG(rtol=1e-8, max_iterations=200)


    @nnx.jit
    def gauss_newton_step(model):
        coords = sxf.space(model)
        H = curvature.gauss_newton(coords.jacobian(residual), damping=1.0)
        g = coords.ravel(nnx.grad(loss)(model))
        delta = stx.compute(stx.solve(H, -g, method=cg), limits=stx.Limits(form=0))
        nnx.update(model, coords.state(coords.vector + delta.value))
        return delta


    model = MLP(nnx.Rngs(0))
    print(f"loss {loss(model):.3g}")
    for _ in range(5):
        delta = gauss_newton_step(model)
        print(f"loss {loss(model):.3g}", delta.status_name)
    ```

    ```text
    loss 12.4
    loss 1.3 OK
    loss 0.771 OK
    loss 0.234 OK
    loss 0.146 OK
    loss 0.122 OK
    ```

    ??? success "One step checked against a dense solve"

        ```python
        coords = sxf.space(model)
        J = jax.jacfwd(lambda v: residual(coords.unravel(v)))(coords.vector)
        expected = np.linalg.solve(J.T @ J + np.eye(coords.size), -J.T @ residual(model))
        delta = gauss_newton_step(model)
        np.testing.assert_allclose(delta.value, expected, rtol=1e-6, atol=1e-9)
        ```

=== "Flax Linen"

    ```python
    # pip install "structax[flax]"
    import flax.linen as nn
    import jax
    import jax.numpy as jnp
    import numpy as np

    import structax as stx
    from structax import curvature
    from structax.interop import jax as sxj

    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.uniform(-3, 3, (64, 1)))
    y = jnp.sin(x[:, 0]) + 0.05 * jnp.asarray(rng.standard_normal(64))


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


    cg = stx.CG(rtol=1e-8, max_iterations=200)


    @jax.jit
    def gauss_newton_step(params):
        coords = sxj.space(params)
        H = curvature.gauss_newton(coords.jacobian(residual), damping=1.0)
        g = coords.ravel(jax.grad(loss)(params))
        delta = stx.compute(stx.solve(H, -g, method=cg), limits=stx.Limits(form=0))
        return coords.unravel(coords.vector + delta.value), delta


    params = model.init(jax.random.key(0), x)["params"]
    print(f"loss {loss(params):.3g}")
    for _ in range(5):
        params, delta = gauss_newton_step(params)
        print(f"loss {loss(params):.3g}", delta.status_name)
    ```

    ```text
    loss 76
    loss 1.28 OK
    loss 1.33 OK
    loss 0.528 OK
    loss 0.29 OK
    loss 0.141 OK
    ```

    ??? success "One step checked against a dense solve"

        ```python
        _, delta = gauss_newton_step(params)
        coords = sxj.space(params)
        J = jax.jacfwd(lambda v: residual(coords.unravel(v)))(coords.vector)
        expected = np.linalg.solve(J.T @ J + np.eye(coords.size), -J.T @ residual(params))
        np.testing.assert_allclose(delta.value, expected, rtol=1e-6, atol=1e-9)
        ```

=== "Equinox"

    ```python
    # pip install "structax[equinox]"
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import numpy as np

    import structax as stx
    from structax import curvature
    from structax.interop import equinox as sxe

    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.uniform(-3, 3, (64, 1)))
    y = jnp.sin(x[:, 0]) + 0.05 * jnp.asarray(rng.standard_normal(64))


    def residual(model):
        return jax.vmap(model)(x)[:, 0] - y


    def loss(model):
        return residual(model) @ residual(model) / 2


    cg = stx.CG(rtol=1e-8, max_iterations=200)


    @eqx.filter_jit
    def gauss_newton_step(model):
        coords = sxe.space(model)
        H = curvature.gauss_newton(coords.jacobian(residual), damping=1.0)
        g = coords.ravel(eqx.filter_grad(loss)(model))
        delta = stx.compute(stx.solve(H, -g, method=cg), limits=stx.Limits(form=0))
        return eqx.apply_updates(model, coords.unravel(delta.value)), delta


    key = jax.random.key(0)
    model = eqx.nn.MLP(1, 1, width_size=32, depth=2, activation=jnp.tanh, key=key)
    print(f"loss {loss(model):.3g}")
    for _ in range(5):
        model, delta = gauss_newton_step(model)
        print(f"loss {loss(model):.3g}", delta.status_name)
    ```

    ```text
    loss 12.3
    loss 1.68 OK
    loss 0.412 OK
    loss 0.21 OK
    loss 0.136 OK
    loss 0.0942 OK
    ```

    ??? success "One step checked against a dense solve"

        ```python
        _, delta = gauss_newton_step(model)
        coords = sxe.space(model)
        J = jax.jacfwd(lambda v: residual(eqx.apply_updates(model, coords.unravel(v))))(
            jnp.zeros(coords.size)
        )
        expected = np.linalg.solve(J.T @ J + np.eye(coords.size), -J.T @ residual(model))
        np.testing.assert_allclose(delta.value, expected, rtol=1e-6, atol=1e-9)
        ```

=== "PyTorch"

    ```python
    # pip install "structax[torch]"
    import numpy as np
    import torch

    import structax as stx
    from structax import curvature
    from structax.interop import torch as sxt

    rng = np.random.default_rng(0)
    x = torch.tensor(rng.uniform(-3, 3, (64, 1)))
    y = torch.sin(x[:, 0]) + 0.05 * torch.tensor(rng.standard_normal(64))
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(1, 32),
        torch.nn.Tanh(),
        torch.nn.Linear(32, 32),
        torch.nn.Tanh(),
        torch.nn.Linear(32, 1),
    ).double()


    def residual(model, x):
        return model(x)[:, 0] - y


    def loss(model):
        return residual(model, x) @ residual(model, x) / 2


    cg = stx.CG(rtol=1e-8, max_iterations=200)


    def gauss_newton_step(model):
        coords = sxt.space(model)
        H = curvature.gauss_newton(coords.jacobian(residual, x), damping=1.0)
        names, params = zip(*model.named_parameters())
        g = coords.ravel(dict(zip(names, torch.autograd.grad(loss(model), params))))
        delta = stx.compute(stx.solve(H, -g, method=cg), limits=stx.Limits(form=0))
        with torch.no_grad():
            for name, update in coords.unravel(delta.value).items():
                model.get_parameter(name).add_(update)
        return delta


    print(f"loss {loss(model):.3g}")
    for _ in range(5):
        delta = gauss_newton_step(model)
        print(f"loss {loss(model):.3g}", delta.status_name)
    ```

    ```text
    loss 9.64
    loss 0.709 OK
    loss 0.185 OK
    loss 0.109 OK
    loss 0.0865 OK
    loss 0.0784 OK
    ```

    ??? success "One step checked against a dense solve"

        ```python
        coords = sxt.space(model)
        J = torch.func.jacrev(
            lambda v: torch.func.functional_call(model, coords.unravel(v), (x,))[:, 0] - y
        )(coords.vector)
        H = J.T @ J + torch.eye(coords.size, dtype=J.dtype)
        expected = torch.linalg.solve(H, -J.T @ residual(model, x))
        delta = gauss_newton_step(model)
        torch.testing.assert_close(delta.value, expected, rtol=1e-6, atol=1e-9)
        ```

PyTorch runs eagerly, with derivatives through `torch.autograd`; the other tabs compile
the whole step with `jax.jit`, `nnx.jit` or `eqx.filter_jit`.

## What Structax did

Each step is one call to `stx.compute`. `space(model)` gives the parameters flat
coordinates, and `jacobian` wraps the residual function as an operator that can only be
applied: a product J v is a Jacobian-vector product of the model and Jᵀ u a
vector-Jacobian product. `curvature.gauss_newton(J, damping=1.0)` is the operator
JᵀJ + λI, with the damping written by you; Structax never adds any of its own.

Under `stx.Limits(form=0)` no plan may form a matrix, so the solve has to be an
iteration, and an iteration runs only when you name it. Without `method=cg`, the
planner refuses before running anything and lists what would work:

```python
import jax.numpy as jnp

import structax as stx
from structax import curvature
from structax.interop import jax as sxj

params = {"w": jnp.ones((8, 16))}
J = sxj.space(params).jacobian(lambda p: jnp.tanh(p["w"]).sum(axis=1))
H = curvature.gauss_newton(J, damping=1.0)
try:
    stx.plan(stx.solve(H, jnp.ones(128)), limits=stx.Limits(form=0), names={H: "H"})
except stx.PlanningError as error:
    print(error)
```

```text
cannot answer  solve(H, y)
  at       H
  missing  lu: forming the matrix needs 64 entries; the limit is 0
           woodbury [update H.terms[0]]: unmet Apply
  options  limits=stx.Limits(form=64)
           limits=stx.Limits(form=16384)
           stx.solve(H, y, method=stx.BiCGSTAB())
           stx.solve(H, y, method=stx.Chebyshev())
           stx.solve(H, y, method=stx.FlexibleCG())
           stx.solve(H, y, method=stx.FlexibleGMRES())
           stx.solve(H, y, method=stx.BlockCG())
           stx.solve(H, y, method=stx.BlockGMRES())
           stx.solve(H, y, method=stx.CG())
           stx.solve(H, y, method=stx.MINRES())
           stx.solve(H, y, method=stx.GMRES())
```

The step from CG is checked against the system as written: its status is `OK` only when
the residual meets the tolerance you set, and otherwise `NOT_CONVERGED` with a
NaN value. See [results and failures](../guide/results-and-failures.md).

## References

- Kenneth Levenberg, *A method for the solution of certain non-linear problems in least
  squares*, Quarterly of Applied Mathematics 1944.
  [doi:10.1090/qam/10666](https://doi.org/10.1090/qam/10666)
- Donald W. Marquardt, *An algorithm for least-squares estimation of nonlinear
  parameters*, Journal of the Society for Industrial and Applied Mathematics 1963.
  [doi:10.1137/0111030](https://doi.org/10.1137/0111030)
- Magnus R. Hestenes and Eduard Stiefel, *Methods of conjugate gradients for solving
  linear systems*, Journal of Research of the National Bureau of Standards 1952.
  [doi:10.6028/jres.049.044](https://doi.org/10.6028/jres.049.044)
- Nicol N. Schraudolph, *Fast curvature matrix-vector products for second-order gradient
  descent*, Neural Computation 2002.
  [doi:10.1162/08997660260028683](https://doi.org/10.1162/08997660260028683)
- James Martens, *Deep learning via Hessian-free optimization*, ICML 2010.
  [Proceedings](https://icml.cc/Conferences/2010/papers/458.pdf)

## Next

- [Laplace uncertainty](laplace-uncertainty.md): the same curvature at the fitted
  parameters, used for posterior variances and draws.
- [Derivatives](../guide/derivatives.md): how Structax differentiates solves and log
  determinants.
