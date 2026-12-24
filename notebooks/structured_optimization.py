# ---
# title: Polar steps, Kronecker curvature and streamed recurrences
# description: >-
#   Orthogonalize a gradient exactly and differentiate through it, precondition a
#   softmax regression with its exact empirical Fisher and with a Kronecker
#   factorization, and stream a long recurrence in chunks with exact gradients
#   across the boundaries.
# category: Optimization
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# Three pieces of linear algebra recur inside optimizers for matrix-shaped parameters.
# An orthogonalized step replaces a gradient $G = U \Sigma V^\top$ by its polar factor
# $UV^\top$. A second-order step solves with a curvature matrix whose rows are
# Kronecker products. And a recurrent model is trained on sequences too long to hold at
# once, so its state is carried from one chunk to the next. Each is a structured
# operator, and each is checked here against a dense computation.
#
# The notebook uses `stx.linalg.polar` and `stx.linalg.singular_value_function`
# ([Matrix functions](../reference/functions.md)), `stx.tensor_ops.rowwise_kron` and `stx.kron`
# ([Operators](../reference/operators.md)), and `stx.structures.causal_state_space` with
# `state_response` from [`stx.state_space`](../reference/state_space.md).
#
# It runs on a CPU. A GPU is optional: the sizes are kept small so that the notebook
# runs quickly on a CPU, and in Colab a GPU runtime runs the same cells unchanged with
# larger matrices and longer sequences.

# %%
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx
from structax.state_space import state_response
from structax.structures import causal_state_space

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)

# %% [markdown]
# ## The polar factor of a gradient
#
# Among all steps $\Delta$ with spectral norm at most one, the one that decreases the
# linear model $\langle G, \Delta \rangle$ the most is $\Delta = -UV^\top$: every
# singular direction of $G$ moves by the same amount, however small its singular value.
# Take a $96 \times 48$ gradient whose singular values span three decades.

# %%
m, n = 96, 48
left = np.linalg.qr(rng.standard_normal((m, n)))[0]
right = np.linalg.qr(rng.standard_normal((n, n)))[0]
sigma = np.geomspace(1.0, 1e-3, n)
G = left @ np.diag(sigma) @ right.T

polar = stx.to_dense(stx.linalg.polar(stx.dense(jnp.asarray(G))))
U, s, Vt = np.linalg.svd(G, full_matrices=False)
print("max |polar - U Vᵀ| < 1e-12:", bool(np.abs(polar - U @ Vt).max() < 1e-12))
print("max |Qᵀ Q - I| < 1e-12:", bool(np.abs(polar.T @ polar - np.eye(n)).max() < 1e-12))

# %% [markdown]
# Optimizers that orthogonalize their updates usually approximate $UV^\top$ by a few
# Newton–Schulz steps, an odd polynomial applied to the singular values. Five steps of
# a widely used quintic, $p(x) = 3.4445x - 4.7750x^3 + 2.0315x^5$, push the singular
# values toward one, but the smallest ones are still far from it.


# %%
def newton_schulz(g, steps=5):
    x = g / np.linalg.norm(g)
    for _ in range(steps):
        gram = x.T @ x
        x = 3.4445 * x - 4.7750 * x @ gram + 2.0315 * x @ gram @ gram
    return x


approximate = np.linalg.svd(newton_schulz(G), compute_uv=False)
exact = np.linalg.svd(np.asarray(polar), compute_uv=False)
print(f"Newton-Schulz singular values in [{approximate.min():.2f}, {approximate.max():.2f}]")
print(f"polar factor singular values in [{exact.min():.6f}, {exact.max():.6f}]")

# %% [markdown]
# Between the raw gradient and the polar factor lie spectral maps $U f(\Sigma) V^\top$.
# `stx.linalg.singular_value_function` applies any $f$ with $f(0) = 0$; here a soft clip
# $f(\sigma) = \sigma\tau/(\sigma+\tau)$ that leaves small singular values alone and caps
# the large ones at $\tau$.

# %%
tau = 0.05
shaped = stx.linalg.singular_value_function(
    stx.dense(jnp.asarray(G)), lambda x: x * tau / (x + tau)
)
clipped = stx.to_dense(shaped)
expected = U @ np.diag(s * tau / (s + tau)) @ Vt
print("max |U f(Σ) Vᵀ - reference| < 1e-12:", bool(np.abs(clipped - expected).max() < 1e-12))

# %% tags=["figure"]
from svgplot import Figure, show  # noqa: E402

clipped_values = np.linalg.svd(np.asarray(clipped), compute_uv=False)
figure = Figure(
    "polar-spectrum",
    title="Singular values of a gradient and of three updates built from it",
    subtitle="A 96 × 48 gradient; the polar factor from stx.linalg.polar, the soft clip from "
    "stx.linalg.singular_value_function",
)
panel = figure.panel(
    xlabel="index of the singular value",
    ylabel="singular value",
    yscale="log",
    ylim=(1e-4, 10),
    legend="lower left",
)
index = np.arange(1, n + 1)
panel.line(index, s, color="muted", label="gradient G")
panel.line(index, approximate, color="orange", label="5 Newton–Schulz steps")
panel.line(index, clipped_values, color="green", label="soft clip, τ = 0.05")
panel.line(index, exact, color="blue", label="polar factor U Vᵀ")
show(figure)

# %% [markdown]
# ## Derivatives of the polar factor
#
# The polar factor is a smooth function of a full-rank $G$, and Structax differentiates
# it through the singular value decomposition, with the divided differences
# $1/(\sigma_i + \sigma_j)$ that its derivative needs. Compare a reverse-mode gradient
# with a central difference of the SVD formula, along a random direction, for a
# well-conditioned $G$.

# %%
H = rng.standard_normal((m, n)) / np.sqrt(m) + np.eye(m, n)
C = rng.standard_normal((m, n))
E = rng.standard_normal((m, n))


@stx.compute
def polar_factor(g):
    return stx.linalg.dense_entries(stx.linalg.polar(stx.dense(g)))


def alignment(g):
    q = polar_factor(g)
    return jnp.sum(jnp.asarray(C) * q)


def reference(g):
    u, _, vt = np.linalg.svd(g, full_matrices=False)
    return np.sum(C * (u @ vt))


gradient = jax.grad(alignment)(jnp.asarray(H))
step = 1e-5
central = (reference(H + step * E) - reference(H - step * E)) / (2 * step)
error = abs(float(jnp.sum(gradient * E)) - central) / abs(central)
print("relative error of the directional derivative < 1e-7:", bool(error < 1e-7))

# %% [markdown]
# ## Kronecker curvature of a linear layer
#
# A softmax regression maps features $a_i \in \mathbb{R}^{d}$ to class probabilities
# $p_i = \operatorname{softmax}(W^\top a_i)$, with $W \in \mathbb{R}^{d \times c}$. The
# gradient of example $i$ with respect to $W$ is the outer product of $a_i$ and the
# residual $e_i = p_i - y_i$, so the matrix of per-example gradients, one row per
# example, is the row-wise Kronecker product of $A$ and $E$:
#
# $$
# J = \begin{bmatrix} a_1^\top \otimes e_1^\top \\ \vdots \\ a_N^\top \otimes e_N^\top
# \end{bmatrix} = A \mathbin{\bullet} E,
# \qquad
# F = \tfrac{1}{N} J^\top J .
# $$
#
# $F$ is the empirical Fisher. `stx.tensor_ops.rowwise_kron` stores $J$ as its two factors, and
# the damped natural-gradient step $(F + \lambda I)^{-1} g$ is a solve with that
# expression. Kronecker-factored curvature replaces $F$ by
# $\tfrac{1}{N}A^\top A \otimes \tfrac{1}{N}E^\top E$, whose solve takes two small
# factors.

# %%
N, d, c = 512, 20, 5
centers = rng.standard_normal((c, d)) * 1.5
labels = rng.integers(0, c, N)
A = centers[labels] + rng.standard_normal((N, d)) * np.linspace(0.3, 3.0, d)
Y = np.eye(c)[labels]
damping = 1e-3


def residuals(w):
    return jax.nn.softmax(A @ w, axis=1) - Y


def loss(w):
    return -jnp.mean(jnp.sum(Y * jax.nn.log_softmax(A @ w, axis=1), axis=1))


@stx.compute
def direction(metric, gradient):
    return stx.inv(metric) @ gradient


def natural_step(w):
    e = residuals(w)
    g = (A.T @ e).reshape(-1) / N
    J = stx.tensor_ops.rowwise_kron(jnp.asarray(A), e)
    fisher = J.H @ J / N + damping * stx.identity(d * c)
    return direction(fisher, g).reshape(d, c)


def kronecker_step(w):
    e = residuals(w)
    g = (A.T @ e).reshape(-1) / N
    root = np.sqrt(damping)
    left = stx.dense(jnp.asarray(A.T @ A / N + root * np.eye(d)))
    right = stx.dense(e.T @ e / N + root * jnp.eye(c))
    return direction(stx.kron(left, right), g).reshape(d, c)


w0 = jnp.zeros((d, c))
J0 = np.einsum("ni,nj->nij", A, np.asarray(residuals(w0))).reshape(N, -1)
dense = np.linalg.solve(J0.T @ J0 / N + damping * np.eye(d * c), J0.mean(axis=0))
error = np.abs(np.asarray(natural_step(w0)).reshape(-1) - dense).max() / np.abs(dense).max()
print("natural step matches the dense solve to 1e-10:", bool(error < 1e-10))

# %% [markdown]
# Train from zero with each step direction: plain gradient descent at the largest
# stable rate we found, the Kronecker-factored step and the exact natural-gradient step,
# both with unit step length.

# %%
gradient_step = jax.jit(lambda w: w - 2.0 * jax.grad(loss)(w))
kronecker_update = jax.jit(lambda w: w - kronecker_step(w))
natural_update = jax.jit(lambda w: w - natural_step(w))

steps = 30
history = {}
for name, update in [
    ("gradient", gradient_step),
    ("kronecker", kronecker_update),
    ("natural", natural_update),
]:
    w, losses = w0, [float(loss(w0))]
    for _ in range(steps):
        w = update(w)
        losses.append(float(loss(w)))
    history[name] = np.array(losses)

for name, losses in history.items():
    print(f"{name:>9}: loss after {steps} steps < 0.5: {bool(losses[-1] < 0.5)}")
print(
    "natural < kronecker < gradient:",
    bool(history["natural"][-1] < history["kronecker"][-1] < history["gradient"][-1]),
)

# %% tags=["figure"]
figure = Figure(
    "kronecker-curvature",
    title="Softmax regression trained with three step directions",
    subtitle=f"N = {N} examples, {d} features, {c} classes; damping λ = {damping:g}",
)
panel = figure.panel(xlabel="step", ylabel="training loss", yscale="log")
iterations = np.arange(steps + 1)
panel.line(iterations, history["gradient"], color="muted", label="gradient descent")
panel.line(iterations, history["kronecker"], color="orange", label="Kronecker-factored")
panel.line(iterations, history["natural"], color="blue", label="exact empirical Fisher")
show(figure)

# %% [markdown]
# ## A long recurrence in chunks
#
# A gated linear recurrence $h_t = \operatorname{diag}(\alpha_t)\, h_{t-1} + k_t u_t$,
# $y_t = q_t^\top h_t$, is a causal state-space map. `state_response` returns its
# outputs together with the final state, and accepts an initial state, so a sequence
# can be processed in chunks with the state carried across. The chunked outputs equal
# those of one pass, and so does the gradient with respect to the gates, which flows
# back through every boundary.

# %%
T, k = 2048, 16
gates = jnp.asarray(rng.uniform(0.9, 0.999, (T, k)))
keys = jnp.asarray(rng.standard_normal((T, k)) / np.sqrt(k))
queries = jnp.asarray(rng.standard_normal((T, k)))
inputs = jnp.asarray(rng.standard_normal((T, 3)))


@stx.compute
def response(op, inputs, state):
    return state_response(op, inputs, initial_state=state)


def run(gates, chunk):
    state, outputs = jnp.zeros((k, 3)), []
    for lo in range(0, T, chunk):
        part = slice(lo, lo + chunk)
        op = causal_state_space(gates[part], keys[part], queries[part])
        y, state = response(op, inputs[part], state)
        outputs.append(y)
    return jnp.concatenate(outputs), state


whole, end = run(gates, T)
chunked, chunked_end = run(gates, 512)
print("chunked outputs equal one pass:", bool(jnp.abs(whole - chunked).max() < 1e-12))
print("final states agree:", bool(jnp.abs(end - chunked_end).max() < 1e-12))


def scan_reference(gates):
    def step(h, row):
        a, kk, q, u = row
        h = a[:, None] * h + kk[:, None] * u[None, :]
        return h, q @ h

    return jax.lax.scan(step, jnp.zeros((k, 3)), (gates, keys, queries, inputs))[1]


grad_chunked = jax.grad(lambda a: jnp.sum(jnp.sin(run(a, 512)[0])))(gates)
grad_scan = jax.grad(lambda a: jnp.sum(jnp.sin(scan_reference(a))))(gates)
error = jnp.abs(grad_chunked - grad_scan).max() / jnp.abs(grad_scan).max()
print("gradient through 4 chunks matches a scan to 1e-10:", bool(error < 1e-10))

# %% [markdown]
# ## References
#
# - N. J. Higham, *Computing the polar decomposition, with applications*, SIAM J. Sci.
#   Stat. Comput. 7 (1986).
# - Å. Björck and C. Bowie, *An iterative algorithm for computing the best estimate of
#   an orthogonal matrix*, SIAM J. Numer. Anal. 8 (1971).
# - S. Amari, *Natural gradient works efficiently in learning*, Neural Computation 10
#   (1998).
# - J. Martens and R. Grosse, *Optimizing neural networks with Kronecker-factored
#   approximate curvature*, ICML (2015).
