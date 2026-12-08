# ---
# title: Continuous-time Gaussian processes as state-space models
# description: >-
#   Regress on irregularly sampled data with a Matérn-3/2 process written as a
#   stochastic differential equation: exact discretization, sequential and parallel
#   Kalman filters, a smoother that skips missing data, hyperparameter gradients
#   in linear time, and bridges pinned at both ends.
# category: Statistics
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# A Gaussian process with a Matérn kernel of half-integer order is the output of a
# linear stochastic differential equation. For order $3/2$, with length scale $\ell$,
# variance $\sigma^2$ and $\lambda = \sqrt{3}/\ell$, the state $x = (f, f')$ obeys
#
# $$
# dx = \underbrace{\begin{bmatrix} 0 & 1 \\ -\lambda^2 & -2\lambda \end{bmatrix}}_{F}
#   x\,dt + \begin{bmatrix} 0 \\ 1 \end{bmatrix} d\beta,
# \qquad
# \mathbb{E}[d\beta^2] = q\,dt, \quad q = 4\lambda^3\sigma^2,
# $$
#
# and $f$ has covariance $k(\tau) = \sigma^2(1 + \lambda|\tau|)e^{-\lambda|\tau|}$.
# Between two observation times the state moves by a Gaussian step, so regression on
# $T$ points becomes a Kalman filter and smoother: $O(T)$ work instead of the $O(T^3)$
# of a dense kernel matrix, for any spacing of the times. This notebook builds that
# model, checks every answer against the dense Gaussian process, and differentiates
# through it.
#
# Each call below is wrapped in `jax.jit`, so that it compiles once into one program;
# without it the same code runs eagerly, one operation at a time.
#
# **Hardware:** CPU. A GPU is optional, for longer series.
#
# **You'll use:** `stx.van_loan_step` and `structax.state_space.LinearGaussianSSM`
# with its `filter`, `smooth`, `log_likelihood`, `sample` and `bridge`
# ([State-space models](../reference/state_space.md)).

# %%
import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm

import structax as stx
from structax.state_space import LinearGaussianSSM

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(7)


def matern32(length, variance=1.0):
    """Drift, diffusion and stationary covariance of the Matérn-3/2 SDE."""
    lam = jnp.sqrt(3.0) / length
    drift = jnp.array([[0.0, 1.0], [-(lam**2), -2.0 * lam]])
    diffusion = jnp.array([[0.0, 0.0], [0.0, 4.0 * lam**3 * variance]])
    stationary = jnp.diag(jnp.stack([variance, lam**2 * variance]))
    return drift, diffusion, stationary


# %% [markdown]
# ## Exact discretization
#
# Over an interval $\Delta$ the state moves by $x \mapsto A x + w$ with
# $A = e^{F\Delta}$ and $w \sim \mathcal{N}(0, Q)$,
# $Q = \int_0^\Delta e^{Fs} L q L^\top e^{F^\top s}\,ds$. Van Loan's block exponential
# gives both from one matrix exponential of twice the size. For a stationary process
# there is a second, independent route: $Q = P_\infty - A P_\infty A^\top$.

# %%
times = np.cumsum(rng.uniform(0.02, 0.12, 160))
steps = np.diff(times)
drift, diffusion, stationary = matern32(length=0.6)

step = stx.van_loan_step(drift, diffusion, jnp.asarray(steps))
transitions, noise = step.value
print("every interval OK:", bool(np.all(np.asarray(step.status) == stx.Status.OK)))
print("shapes:", transitions.shape, noise.shape)

A = np.stack([expm(np.asarray(drift) * dt) for dt in steps])
P = np.asarray(stationary)
Q = P - A @ P @ A.transpose(0, 2, 1)
print("transition error < 1e-12:", bool(np.abs(transitions - A).max() < 1e-12))
print("process noise error < 1e-12:", bool(np.abs(noise - Q).max() < 1e-12))

# %% [markdown]
# ## A model, a sample and a gap in the data
#
# `LinearGaussianSSM.from_continuous` discretizes the SDE at the given times, here 160
# of them, irregular, and adds a noisy observation $y_t = f(t_t) + \varepsilon_t$ with
# $\varepsilon_t \sim \mathcal{N}(0, 0.15^2)$. Draw one path from the model as the
# truth, then hide every observation in a window, as a sensor outage would.

# %%
noise_sd = 0.15


def model(length, variance=1.0, grid=times):
    drift, diffusion, stationary = matern32(length, variance)
    return LinearGaussianSSM.from_continuous(
        drift,
        diffusion,
        jnp.asarray(grid),
        jnp.array([[1.0, 0.0]]),
        jnp.array([[noise_sd**2]]),
        initial_covariance=stationary,
    )


ssm = jax.jit(model)(0.6)
states, y = jax.jit(ssm.sample)(jax.random.key(3)).value
observed = ~((times > 5.0) & (times < 6.5))
print("states:", states.shape, "| observations:", y.shape, "| observed:", int(observed.sum()))

# %% [markdown]
# ## Sequential and parallel filters
#
# The Kalman filter is a recursion, one step per time. Its steps also compose
# associatively, so a parallel scan evaluates the same filter in $O(\log T)$ depth
# (Särkkä and García-Fernández, 2021). The two agree to rounding, and both give the
# marginal likelihood of the observations.
# The depth matters on parallel hardware: in Colab, a GPU runtime runs the same cells
# unchanged and lets the parallel filter take much longer series than these 160 times.

# %%
mask = jnp.asarray(observed)
sequential = jax.jit(lambda y: ssm.filter(y, mask=mask))(y)
parallel = jax.jit(lambda y: ssm.filter(y, mask=mask, parallel=True))(y)
print("statuses:", sequential.status_name, parallel.status_name)
gap = jnp.abs(sequential.value.mean - parallel.value.mean).max()
print("filtered means agree to 1e-10:", bool(gap < 1e-10))
difference = abs(sequential.value.log_likelihood - parallel.value.log_likelihood)
print("log-likelihoods agree to 1e-10:", bool(difference < 1e-10))

# %% [markdown]
# ## The smoother, against the dense Gaussian process
#
# `smooth` returns the posterior of every state given all the observations, from one
# block tridiagonal precision factored once. Rows marked missing in `mask` drop out of
# the likelihood. The dense Gaussian process gives the same posterior from the
# $T \times T$ kernel matrix: $\mu = K_{*o}(K_{oo} + \sigma_n^2 I)^{-1} y_o$.

# %%
smoothed = jax.jit(lambda y: ssm.smooth(y, mask=mask))(y)
posterior = smoothed.value
mean, variance = posterior.mean[:, 0], posterior.covariances[:, 0, 0]


def kernel(t, s, length=0.6, variance=1.0):
    r = np.sqrt(3.0) * np.abs(t[:, None] - s[None, :]) / length
    return variance * (1 + r) * np.exp(-r)


t_obs, y_obs = times[observed], np.asarray(y)[observed, 0]
K = kernel(t_obs, t_obs) + noise_sd**2 * np.eye(len(t_obs))
cross = kernel(times, t_obs)
dense_mean = cross @ np.linalg.solve(K, y_obs)
dense_variance = 1.0 - np.einsum("ij,ji->i", cross, np.linalg.solve(K, cross.T))
sign, logdet = np.linalg.slogdet(K)
dense_ll = -0.5 * (y_obs @ np.linalg.solve(K, y_obs) + logdet + len(y_obs) * np.log(2 * np.pi))

print("status:", smoothed.status_name)
print("posterior mean error < 1e-9:", bool(np.abs(mean - dense_mean).max() < 1e-9))
print("posterior variance error < 1e-9:", bool(np.abs(variance - dense_variance).max() < 1e-9))
print("log-likelihood error < 1e-9:", bool(abs(posterior.log_likelihood - dense_ll) < 1e-9))

# %% [markdown]
# ## Hyperparameter gradients in linear time
#
# The log marginal likelihood is differentiable in the SDE's parameters, through the
# Van Loan exponentials and the filter. Its gradient with respect to the length scale
# and the variance costs $O(T)$; the dense gradient, used here as the reference, costs
# $O(T^3)$.


# %%
def log_likelihood(params):
    length, variance = jnp.exp(params)
    return model(length, variance).log_likelihood(y, mask=mask).value


def dense_log_likelihood(params):
    length, variance = jnp.exp(params)
    r = jnp.sqrt(3.0) * jnp.abs(t_obs[:, None] - t_obs[None, :]) / length
    K = variance * (1 + r) * jnp.exp(-r) + noise_sd**2 * jnp.eye(len(t_obs))
    factor = jnp.linalg.cholesky(K)
    alpha = jax.scipy.linalg.cho_solve((factor, True), y_obs)
    return (
        -0.5 * y_obs @ alpha
        - jnp.log(jnp.diag(factor)).sum()
        - len(t_obs) * jnp.log(2 * jnp.pi) / 2
    )


params = jnp.log(jnp.array([0.6, 1.0]))
gradient = jax.jit(jax.grad(log_likelihood))(params)
reference = jax.grad(dense_log_likelihood)(params)
print("gradient matches the dense GP to 1e-8:", bool(jnp.abs(gradient - reference).max() < 1e-8))

# %% [markdown]
# A few steps of gradient ascent on $(\log \ell, \log \sigma^2)$ raise the likelihood
# from the starting guess.

# %%
ascend = jax.jit(jax.value_and_grad(log_likelihood))
fit, path = jnp.log(jnp.array([0.2, 0.5])), []
for _ in range(40):
    value, slope = ascend(fit)
    path.append(float(value))
    fit = fit + 0.02 * slope
print("likelihood increased:", bool(path[-1] > path[0]))
print(f"fitted length scale within [0.3, 1.2]: {bool(0.3 < float(jnp.exp(fit[0])) < 1.2)}")

# %% tags=["figure"]
from svgplot import Figure, show  # noqa: E402

figure = Figure(
    "state-space-gp-posterior",
    title="Matérn-3/2 posterior from the state-space smoother",
    subtitle="160 irregular times; observations between t = 5 and 6.5 are missing",
    height=380,
)
panel = figure.panel(xlabel="time", ylabel="f(t)", legend="lower left")
sd = np.sqrt(np.asarray(variance))
panel.band(times, mean - 2 * sd, mean + 2 * sd, color="blue", label="posterior ± 2 sd")
panel.line(times, np.asarray(states)[:, 0], color="muted", thin=True, label="true path")
panel.line(times, mean, color="blue", label="posterior mean")
panel.scatter(
    times[observed], np.asarray(y)[observed, 0], color="orange", size=2.5, label="observations"
)
panel.reference(x=5.0)
panel.reference(x=6.5)
show(figure)

# %% [markdown]
# ## Bridges
#
# A bridge conditions the process on its state at both ends of a grid, here the first
# 50 times, and on nothing in between: the dynamics alone fill in the path. `bridge`
# returns the conditional moments of every state, and draws from that law. With no
# boundary noise the ends are fixed exactly. The dense check conditions the joint
# Gaussian of all states, $\operatorname{Cov}(x_i, x_j) = e^{F(t_i - t_j)} P_\infty$
# for $t_i \ge t_j$, on the two end states.

# %%
start, end = jnp.array([-1.0, 0.0]), jnp.array([1.5, 0.0])
short = times[:50]
pinned = model(length=0.6, grid=short)
bridged = jax.jit(lambda a, b: pinned.bridge(a, b, key=jax.random.key(11), count=4))(start, end)
bridge = bridged.value
print("status:", bridged.status_name, "| draws:", bridge.samples.shape)


def covariance(i, j):
    if short[i] >= short[j]:
        return expm(np.asarray(drift) * (short[i] - short[j])) @ P
    return covariance(j, i).T


ends = [0, len(short) - 1]
boundary = np.block([[covariance(a, b) for b in ends] for a in ends])
values = np.concatenate([start, end])
expected = np.stack(
    [
        np.hstack([covariance(i, b) for b in ends]) @ np.linalg.solve(boundary, values)
        for i in range(len(short))
    ]
)
print("bridge mean error < 1e-9:", bool(np.abs(bridge.mean - expected).max() < 1e-9))
print(
    "draws start and end where pinned:",
    bool(
        jnp.abs(bridge.samples[:, 0] - start).max() < 1e-9
        and jnp.abs(bridge.samples[:, -1] - end).max() < 1e-9
    ),
)

# %% tags=["figure"]
figure = Figure(
    "state-space-gp-bridge",
    title="Matérn-3/2 bridges pinned at both ends",
    subtitle="The first 50 times; conditional mean ± 2 sd from LinearGaussianSSM.bridge, "
    "and four draws",
    height=360,
)
panel = figure.panel(xlabel="time", ylabel="f(t)", legend="upper left")
spread = np.sqrt(np.asarray(bridge.covariances)[:, 0, 0])
panel.band(
    short,
    bridge.mean[:, 0] - 2 * spread,
    bridge.mean[:, 0] + 2 * spread,
    color="violet",
    label="mean ± 2 sd",
)
for draw, color in zip(np.asarray(bridge.samples), ["blue", "orange", "green", "muted"]):
    panel.line(short, draw[:, 0], color=color, thin=True)
panel.line(short, bridge.mean[:, 0], color="violet", label="conditional mean")
show(figure)

# %% [markdown]
# ## References
#
# - J. Hartikainen and S. Särkkä, *Kalman filtering and smoothing solutions to temporal
#   Gaussian process regression models*, IEEE MLSP (2010).
# - C. F. Van Loan, *Computing integrals involving the matrix exponential*, IEEE Trans.
#   Automat. Control 23 (1978).
# - H. E. Rauch, F. Tung and C. T. Striebel, *Maximum likelihood estimates of linear
#   dynamic systems*, AIAA J. 3 (1965).
# - S. Särkkä and Á. F. García-Fernández, *Temporal parallelization of Bayesian
#   smoothers*, IEEE Trans. Automat. Control 66 (2021).
# - C. E. Rasmussen and C. K. I. Williams, *Gaussian Processes for Machine Learning*,
#   MIT Press (2006), §4.2.
