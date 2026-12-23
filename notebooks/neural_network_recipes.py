# ---
# title: Train a precision-weighted layer and update K-FAC online
# description: >-
#   Learn a low-rank covariance in Flax NNX, Equinox and PyTorch, then precondition
#   a regression step with running Kronecker factors in JAX and PyTorch.
# category: Framework integrations
# extras: flax,equinox,torch
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# Suppose three sensors share one source of noise. Their independent variances
# form a diagonal matrix $D$, and a column $u$ gives the sensitivity of each
# sensor to the shared disturbance. A precision-weighted layer maps a reading
# $x$ to $(D + uu^T)^{-1}x$, downweighting noisy directions.
#
# We have two calibration readings (columns of $X$) and their desired outputs
# $Y$. We fit $u$ by minimizing half the sum of squared errors. Starting at
# zero would give a zero derivative through $uu^T$, so we start with a small
# nonzero column. A dense solve gives us a check on this tiny example.

# %%
import jax
import jax.numpy as jnp
import numpy as np
import optax

import structax as stx
from structax import curvature

jax.config.update("jax_enable_x64", True)
variance = np.array([1.0, 1.5, 0.8])
initial = np.array([[0.3], [-0.2], [0.4]])
X = np.array([[1.0, 0.2], [-0.5, 1.0], [0.7, -0.3]])
Y = np.array([[0.4, 0.1], [-0.1, 0.5], [0.3, -0.1]])
reference = np.linalg.solve(np.diag(variance) + initial @ initial.T, X)


def precision(u, d, x):
    covariance = stx.diag(d, stx.positive_definite) + stx.low_rank(u)
    return stx.solve(covariance, x)


def squared_error(prediction, target):
    return ((prediction - target) ** 2).sum() / 2


# %% [markdown]
# ## Flax NNX
#
# Each module owns its trainable column. The decorated method returns the
# solution array, so the loss and optimizer use ordinary framework operations.
# NNX tracks the parameter and the optimizer state across compiled calls.

# %%
from flax import nnx

d, x, y = map(jnp.asarray, (variance, X, Y))
sgd = optax.sgd(0.2)


def loss(model):
    return squared_error(model(d, x), y)


class FlaxLayer(nnx.Module):
    def __init__(self):
        self.u = nnx.Param(jnp.asarray(initial))

    @stx.compute
    def __call__(self, d, x):
        return precision(self.u[...], d, x)


@nnx.jit
def flax_step(model, optimizer):
    value, grads = nnx.value_and_grad(loss)(model)
    optimizer.update(model, grads)
    return value, grads.u[...]


flax_layer = FlaxLayer()
np.testing.assert_allclose(flax_layer(d, x), reference)
optimizer = nnx.Optimizer(flax_layer, sgd, wrt=nnx.Param)
for _ in range(4):
    value, _ = flax_step(flax_layer, optimizer)
    print(f"loss {value:.6f}")

# %% [markdown]
# ## Equinox
#
# Equinox treats the module as a PyTree. Pass the updated tree and Optax
# state back into the next call. Here the only array leaf is the column we fit.

# %%
import equinox as eqx


class EquinoxLayer(eqx.Module):
    u: jax.Array

    @stx.compute
    def __call__(self, d, x):
        return precision(self.u, d, x)


@eqx.filter_jit
def equinox_step(model, state):
    value, grads = eqx.filter_value_and_grad(loss)(model)
    updates, state = sgd.update(grads, state, model)
    return eqx.apply_updates(model, updates), state, value, grads.u


eq_layer = EquinoxLayer(jnp.asarray(initial))
np.testing.assert_allclose(eq_layer(d, x), reference)
state = sgd.init(eq_layer)
for _ in range(4):
    eq_layer, state, value, _ = equinox_step(eq_layer, state)
    print(f"loss {value:.6f}")

# %% [markdown]
# ## PyTorch
#
# Compile the forward pass as a single graph. The AOT eager backend also
# traces the backward pass. The optimizer still owns the original parameter.

# %%
import torch


class TorchLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.u = torch.nn.Parameter(torch.tensor(initial))

    @stx.compute
    def forward(self, d, x):
        return precision(self.u, d, x)


dt, xt, yt = map(torch.tensor, (variance, X, Y))
layer = TorchLayer()
torch.testing.assert_close(layer(dt, xt), torch.tensor(reference))
compiled = torch.compile(layer, fullgraph=True, backend="aot_eager")
torch_optimizer = torch.optim.SGD(layer.parameters(), lr=0.2)
for _ in range(4):
    torch_optimizer.zero_grad()
    error = squared_error(compiled(dt, xt), yt)
    error.backward()
    torch_optimizer.step()
    print(f"loss {error.item():.6f}")

# %% [markdown]
# ## Online K-FAC for a linear readout
#
# Now fit a readout $XW$ to $Y$, treating the three rows as examples.
# For the mean half squared error, the per-example output gradients are
# the rows of $R=XW-Y$. K-FAC approximates the empirical Fisher by the
# Kronecker product of two second moments, $A=X^T X/n$ and $G=R^T R/n$.
# Store their exponential moving averages as arrays, starting from identity
# matrices and giving each new observation 20% weight.
#
# Flattening $W$ by rows puts the output index last. In that order the
# direction solves $(A_{\rm ema}\otimes G_{\rm ema}+0.5I)p =
# \mathrm{vec}(X^T R/n)$. Damping keeps the solve well defined even when
# a batch misses an input direction. Only the small factors persist between
# batches. Here we reuse one batch to track the objective across steps.


# %%
@stx.compute
def direction(a, g, gradient):
    return stx.solve(curvature.kfac(a, g, damping=0.5), gradient.reshape(-1))


def kfac_step(w, a, g, inputs, targets):
    residual = inputs @ w - targets
    n = inputs.shape[0]
    a = 0.8 * a + 0.2 * (inputs.T @ inputs / n)
    g = 0.8 * g + 0.2 * (residual.T @ residual / n)
    gradient = inputs.T @ residual / n
    step = direction(a, g, gradient).reshape(w.shape)
    return w - 0.3 * step, a, g, gradient


# %% [markdown]
# JAX can compile the whole update. In PyTorch we apply the explicit gradient
# under `no_grad` so the moving averages carry no history of past derivatives.

# %%
jax_step = jax.jit(kfac_step)
w, a, g = jnp.zeros((2, 2)), jnp.eye(2), jnp.eye(2)
losses = [float(squared_error(x @ w, y) / len(x))]
for _ in range(4):
    w, a, g, _ = jax_step(w, a, g, x, y)
    losses.append(float(squared_error(x @ w, y) / len(x)))
    print(f"mean loss {losses[-1]:.6f}")

# %%
wt = torch.zeros_like(xt.T @ yt)
at = gt = torch.eye(2, dtype=xt.dtype)
with torch.no_grad():
    for _ in range(4):
        wt, at, gt, _ = kfac_step(wt, at, gt, xt, yt)
torch.testing.assert_close(wt, torch.tensor(np.asarray(w)))
print("Both readouts agree.")

# %% [markdown]
# The first point is the loss of the zero readout. Each subsequent point
# includes one more update of both the factors and the weights.

# %% tags=["figure"]
from svgplot import Figure, show

figure = Figure(
    "online-kfac-loss",
    title="Fitting the readout with online K-FAC",
    subtitle="Four updates with damping 0.5 and a moving average decay of 0.8",
    height=320,
)
panel = figure.panel(xlabel="updates", ylabel="mean half squared error")
panel.line(np.arange(len(losses)), losses, markers=True)
show(figure)
