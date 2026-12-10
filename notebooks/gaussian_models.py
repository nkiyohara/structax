# ---
# title: "Gaussian models: mean, variances, draws and evidence from one factor"
# description: >-
#   Work with Gaussian models in precision form: smooth 10,000 noisy samples with a
#   banded smoothing-spline prior, and classify binary data with a Laplace
#   approximation. The posterior mean, marginal variances, posterior draws and the log
#   evidence all come from one sparse Cholesky factor, checked against SciPy and dense
#   Newton steps.
# category: Gaussian processes and state-space models
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# Many Gaussian models are easiest to write through their precision, the inverse
# covariance. A smoothness prior says that neighbouring values should be close; a
# Markov chain says that each value depends only on the previous one. Either way
# each variable talks only to a few neighbours, so the precision $P$ is sparse even
# though the covariance $P^{-1}$ is dense: every value is correlated with every other,
# through the chain of neighbours. With a linear term $b$ from the data, the posterior
# is $\mathcal{N}(P^{-1} b,\, P^{-1})$, and the quantities you want from it are
#
# $$
# \mu = P^{-1} b, \qquad \operatorname{diag}(P^{-1}), \qquad
# \mu + L^{-\top} \xi \ \ (P = L L^\top,\ \xi \sim \mathcal{N}(0, I)), \qquad \log\det P,
# $$
#
# the posterior mean, the marginal variances, posterior draws and the log determinant
# that enters the evidence. Every one of them comes from the same Cholesky factor of
# $P$, which is as sparse as $P$ itself. Ask for them in one call and Structax factors
# $P$ once, reads the variances off the factor by selected inversion, and never forms
# $P^{-1}$. This notebook does that for a smoothing spline and for a Laplace
# approximation to a model of binary data, plots the posteriors, and checks every
# number against SciPy or a dense computation.
#
# The spline below is a function decorated with `@stx.compute`, written as the
# mathematics reads: $P^{-1} b$, $\operatorname{diag}(P^{-1})$, draws from
# $\mathcal{N}(0, P^{-1})$ and $\log\det P$. It returns plain arrays. Wrapped in
# `jax.jit`, its plan is chosen and compiled once, and later calls with new data reuse
# the compiled program.
#
# **Hardware:** CPU. A GPU is optional, for larger problem sizes.
#
# **You'll use:** `stx.banded` ([Operators](../reference/operators.md)); `stx.inv`,
# `stx.diagonal`, `stx.sample` and `stx.logdet` ([Queries](../reference/queries.md));
# `@stx.compute` and the shared factors its plan explains
# ([Planning and limits](../guide/planning-and-limits.md)); and
# `structax.implicit.minimize` ([Implicit functions](../reference/implicit.md)).

# %%
import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg
from scipy.special import expit

import structax as stx
from structax.implicit import minimize

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
limits = stx.Limits(max_dense_entries=0)  # never form a dense matrix: no O(n³) fallback

# %% [markdown]
# ## A smoothing spline in precision form
#
# Smooth $n = 10{,}000$ noisy samples of a curve, about 30% of them observed and none
# in a gap between $t = 0.55$ and $t = 0.7$, as a sensor outage would leave. The prior
# penalizes curvature: with $D$ the second-difference matrix, the prior precision is
# $\tau D^\top D$, so a straight line costs nothing and a kink costs a lot. Each
# observation adds $1/\sigma^2$ to its own diagonal entry, so the posterior precision
# is
#
# $$
# P = \tau D^\top D + \operatorname{diag}(w), \qquad
# w_i = \begin{cases} 1/\sigma^2 & \text{observed} \\ 0 & \text{otherwise,} \end{cases}
# $$
#
# with five nonzero diagonals: $P$ is pentadiagonal. Its inverse would have $10^8$
# entries.

# %%
n, tau, sigma = 10_000, 1e8, 0.3
t = np.linspace(0.0, 1.0, n)
observed = (rng.uniform(size=n) < 0.3) & ((t < 0.55) | (t > 0.7))
y = np.where(observed, np.sin(12 * t) + sigma * rng.normal(size=n), 0.0)
w = observed / sigma**2

# P = tau DᵀD + diag(w), stored by its five diagonals.
d0 = tau * np.r_[1, 5, np.full(n - 4, 6), 5, 1] + w
d1 = tau * np.r_[-2, np.full(n - 3, -4), -2]
d2 = tau * np.ones(n - 2)
b = w * y
key = jax.random.key(0)


@stx.compute(limits=limits)
def spline(d0, d1, d2, b, key):
    P = stx.banded((d2, d1, d0, d1, d2), (-2, -1, 0, 1, 2), stx.positive_definite)
    P_inv = stx.inv(P)
    return P_inv @ b, stx.diagonal(P_inv), stx.sample(P_inv, key, num_samples=3), stx.logdet(P)


mean, variance, centered, logdet = jax.jit(spline)(d0, d1, d2, b, key)
draws = mean[:, None] + centered
print(spline.plan(d0, d1, d2, b, key).explain(brief=True))
print("shapes:", mean.shape, variance.shape, draws.shape)

# %% [markdown]
# **What Structax did.** One banded Cholesky factor $P = LL^\top$ serves all four
# queries; the tree marks it `[shared by …]` once and `[shared]` after. (The explanation
# calls the queried operator $K$ and the right-hand side $y$.) The mean is two banded
# triangular solves. The variances come from selected inversion, which computes only the
# entries of $P^{-1}$ inside the band of $L$, in $O(n)$. A draw from
# $\mathcal{N}(0, P^{-1})$ is one adjoint triangular solve $L^{-\top}\xi$.
#
# The figure shows what those four answers mean. Where data are dense, the posterior
# hugs the curve and the draws agree with each other. Inside the gap, nothing pins the
# curve down: the mean continues as the smoothest bridge between the two sides, the
# marginal standard deviation grows, and the draws fan out within the band.

# %%
sd = np.sqrt(variance)
in_gap = (t > 0.55) & (t < 0.7)
print(
    "sd in the gap over 3 times the sd elsewhere:", bool(sd[in_gap].max() > 3 * sd[~in_gap].max())
)
print(
    "RMS error outside the gap < 0.1:",
    bool(np.sqrt(np.mean((mean - np.sin(12 * t))[~in_gap] ** 2)) < 0.1),
)

# %% check="The same by hand, with SciPy's banded Cholesky"
# The mean, the log determinant and the draws from scipy.linalg.cholesky_banded with
# the same normal deviates. Variances are checked at five random points by solving
# with a unit vector, the slow way to read one diagonal entry of P⁻¹. Inside the gap
# only the prior constrains the curve, which leaves P with a condition number near
# 10¹², so two correct factorizations agree to about 10⁻⁶, not to the last digit.
upper = scipy.linalg.cholesky_banded(np.stack([np.r_[0, 0, d2], np.r_[0, d1], d0]))
xi = np.asarray(jax.random.normal(key, (n, 3)))
np.testing.assert_allclose(mean, scipy.linalg.cho_solve_banded((upper, False), b), atol=1e-6)
np.testing.assert_allclose(logdet, 2 * np.log(upper[2]).sum(), rtol=1e-10)
np.testing.assert_allclose(centered, scipy.linalg.solve_banded((0, 2), upper, xi), atol=1e-6)

points = rng.choice(n, 5, replace=False)
units = np.zeros((n, 5))
units[points, np.arange(5)] = 1.0
columns = scipy.linalg.cho_solve_banded((upper, False), units)
np.testing.assert_allclose(variance[points], columns[points, np.arange(5)], rtol=1e-6)
print("mean, log det, draws and variances match SciPy: True")

# %% tags=["figure"]
from svgplot import Figure, show  # noqa: E402

every = slice(None, None, 10)
figure = Figure(
    "gaussian-models-spline",
    title="A smoothing spline from one banded factor",
    subtitle="Mean, ± 2 sd from selected inversion and three draws L⁻ᵀξ; no data "
    "between the dashed lines; one observation in eight drawn",
    width=820,
    height=390,
)
panel = figure.panel(xlabel="t", ylabel="f(t)", ylim=(-2.0, 3.2), legend="upper right")
panel.scatter(t[observed][::8], y[observed][::8], color="orange", size=2.0, label="observations")
panel.band(
    t[every], (mean - 2 * sd)[every], (mean + 2 * sd)[every], color="blue", label="posterior ± 2 sd"
)
for k, color in enumerate(("green", "violet", "muted")):
    panel.line(
        t[every],
        draws[every, k],
        color=color,
        thin=True,
        label="posterior draws" if k == 0 else None,
    )
panel.line(t[every], mean[every], color="blue", label="posterior mean")
panel.line(
    t[every], np.sin(12 * t[every]), color="fg", thin=True, dashed=True, label="hidden curve"
)
panel.reference(x=0.55)
panel.reference(x=0.7)
show(figure)

# %% [markdown]
# ## A Laplace approximation for binary data
#
# Now the observations are binary. A latent curve $z$ has a stationary autoregressive
# prior, $z_i = a z_{i-1} + \eta \varepsilon_i$ with $a = 0.99$, so it wanders slowly,
# over about a hundred steps. Its precision $Q$ is tridiagonal: each $z_i$ is
# conditionally independent of the rest given its two neighbours. Each outcome is
# $y_i \sim \operatorname{Bernoulli}(\operatorname{sigmoid}(z_i))$, and the true curve
# is drawn from the prior itself. The posterior
# is no longer Gaussian, but near its mode $z^\star$ it is close to one. The Hessian of
# the negative log posterior there is
#
# $$
# P = Q + \operatorname{diag}\bigl(p(1 - p)\bigr), \qquad p = \operatorname{sigmoid}(z^\star),
# $$
#
# still tridiagonal: each outcome only adds to its own diagonal entry, by how
# uncertain the classifier is there. The Laplace approximation is
# $\mathcal{N}(z^\star, P^{-1})$, and its estimate of the log evidence is
#
# $$
# \log p(y) \approx \log p(y \mid z^\star) - \tfrac12 z^{\star\top} Q z^\star
# + \tfrac12\left(\log\det Q - \log\det P\right).
# $$
#
# `implicit.minimize` finds the mode by Newton steps with the structured Hessian. One
# plan then returns the marginal variances, posterior draws and both log determinants.

# %%
n_binary, a, eta = 2000, 0.99, 0.2
latent = np.zeros(n_binary)
latent[0] = rng.normal(scale=eta / np.sqrt(1 - a**2))
for i in range(1, n_binary):
    latent[i] = a * latent[i - 1] + eta * rng.normal()
outcomes = jnp.asarray(rng.uniform(size=n_binary) < expit(latent), dtype=float)

# The prior precision Q of the stationary chain, by its three diagonals.
main = jnp.asarray(np.r_[1.0, np.full(n_binary - 2, 1 + a**2), 1.0] / eta**2)
off = jnp.full(n_binary - 1, -a / eta**2)


def precision(diagonal):
    return stx.banded((off, diagonal, off), (-1, 0, 1), stx.positive_definite)


def objective(z, y):
    prior = 0.5 * main @ (z**2) + off @ (z[:-1] * z[1:])
    return prior + jnp.sum(jnp.logaddexp(0.0, z) - y * z)


def hessian(z, y):
    p = jax.nn.sigmoid(z)
    return precision(main + p * (1 - p))


@jax.jit
def laplace(y, key):
    mode = minimize(objective, jnp.zeros(n_binary), y, hessian=hessian, limits=limits)
    Q, P = precision(main), hessian(mode, y)
    P_inv = stx.inv(P)
    queries = (
        stx.diagonal(P_inv),
        stx.sample(P_inv, key, num_samples=3),
        stx.logdet(P),
        stx.logdet(Q),
    )
    variance, centered, logdet_p, logdet_q = stx.compute(queries, limits=limits)
    log_evidence = -objective(mode, y) + (logdet_q - logdet_p) / 2
    return mode, variance, mode[:, None] + centered, log_evidence


laplace_key = jax.random.key(4)
mode, latent_variance, latent_draws, log_evidence = laplace(outcomes, laplace_key)
print(f"log evidence ≈ {log_evidence:.2f}")

# %% [markdown]
# **What Structax did.** Each Newton step of `minimize` solved with the tridiagonal
# Hessian by a banded Cholesky factor. After the mode, the variances, the draws and
# $\log\det P$ shared one factor of $P$; $\log\det Q$ took its own. A draw
# $z^\star + L^{-\top}\xi$ is also the perturb-and-MAP sample: the maximizer of the log
# posterior's quadratic approximation after adding the linear perturbation $L\xi$.
#
# Pushed through the sigmoid, the latent posterior becomes a posterior over the
# probability of a positive outcome. Each outcome carries little information, so the
# credible band is wide, and it is widest where the outcomes are mixed.

# %%
latent_sd = np.sqrt(latent_variance)
truth = expit(latent)
inside = (truth > expit(mode - 2 * latent_sd)) & (truth < expit(mode + 2 * latent_sd))
print("true probability within the ± 2 sd band at 90% of points:", bool(inside.mean() >= 0.9))

# %% check="Checked against a dense Newton fit"
# At n = 2000 the dense matrices are still cheap.
q = np.diag(np.asarray(main)) + np.diag(np.asarray(off), 1) + np.diag(np.asarray(off), -1)
z = np.zeros(n_binary)
for _ in range(50):
    p = expit(z)
    step = np.linalg.solve(q + np.diag(p * (1 - p)), q @ z + p - np.asarray(outcomes))
    z -= step
    if np.abs(step).max() < 1e-13:
        break
p = expit(z)
h = q + np.diag(p * (1 - p))
expected = np.sum(np.asarray(outcomes) * z - np.logaddexp(0, z)) - z @ q @ z / 2
expected += (np.linalg.slogdet(q)[1] - np.linalg.slogdet(h)[1]) / 2
xi = np.asarray(jax.random.normal(laplace_key, (n_binary, 3)))

np.testing.assert_allclose(mode, z, atol=1e-10)
np.testing.assert_allclose(latent_variance, np.diag(np.linalg.inv(h)), atol=1e-10)
np.testing.assert_allclose(log_evidence, expected, rtol=1e-10)
np.testing.assert_allclose(latent_draws, z[:, None] + np.linalg.solve(np.linalg.cholesky(h).T, xi))
print("mode, variances, evidence and draws match the dense fit: True")

# %% tags=["figure"]
every = slice(None, None, 4)
index = np.arange(n_binary)
figure = Figure(
    "gaussian-models-laplace",
    title="Laplace posterior for binary outcomes",
    subtitle="sigmoid of the mode, of mode ± 2 sd and of two posterior draws; "
    "one outcome in four drawn, at 0 or 1",
    width=820,
    height=390,
)
panel = figure.panel(xlabel="index i", ylabel="P(yᵢ = 1)", ylim=(-0.1, 1.75), legend="upper left")
panel.scatter(index[every], np.asarray(outcomes)[every], color="orange", size=2.0, label="outcomes")
panel.band(
    index[every],
    expit(mode - 2 * latent_sd)[every],
    expit(mode + 2 * latent_sd)[every],
    color="blue",
    label="posterior ± 2 sd",
)
for k, color in enumerate(("green", "violet")):
    panel.line(
        index[every],
        expit(latent_draws[every, k]),
        color=color,
        thin=True,
        label="posterior draws" if k == 0 else None,
    )
panel.line(index[every], expit(mode)[every], color="blue", label="sigmoid of the mode")
panel.line(index[every], truth[every], color="fg", thin=True, dashed=True, label="true probability")
show(figure)

# %% [markdown]
# ## References
#
# - E. T. Whittaker, *On a new method of graduation*, Proceedings of the Edinburgh
#   Mathematical Society 1922.
#   [doi:10.1017/S0013091500077853](https://doi.org/10.1017/S0013091500077853)
# - H. Rue and L. Held, *Gaussian Markov Random Fields: Theory and Applications*,
#   Chapman & Hall/CRC 2005. [doi:10.1201/9780203492024](https://doi.org/10.1201/9780203492024)
# - K. Takahashi, J. Fagan and M.-S. Chen, *Formation of a sparse bus impedance matrix
#   and its application to short circuit study*, Proceedings of the 8th PICA
#   Conference 1973.
# - L. Tierney and J. B. Kadane, *Accurate approximations for posterior moments and
#   marginal densities*, Journal of the American Statistical Association 1986.
#   [doi:10.1080/01621459.1986.10478240](https://doi.org/10.1080/01621459.1986.10478240)
# - H. Rue, S. Martino and N. Chopin, *Approximate Bayesian inference for latent Gaussian
#   models by using integrated nested Laplace approximations*, Journal of the Royal
#   Statistical Society: Series B 2009.
#   [doi:10.1111/j.1467-9868.2008.00700.x](https://doi.org/10.1111/j.1467-9868.2008.00700.x)
# - G. Papandreou and A. L. Yuille, *Perturb-and-MAP random fields: Using discrete
#   optimization to learn and sample from energy models*, ICCV 2011.
#   [doi:10.1109/ICCV.2011.6126242](https://doi.org/10.1109/ICCV.2011.6126242)
#
# ## Next
#
# - [Kalman smoothing](kalman-smoothing.md): the same queries for a state-space model, with
#   a block tridiagonal precision.
# - [Gaussian processes](gaussian-processes.md): the covariance form, with Toeplitz,
#   hierarchical and Kronecker structure.
# - [Laplace uncertainty](laplace-uncertainty.md): a Laplace approximation for a trained
#   network, with the curvature as diagonal plus low rank.
# - [Distributions](../guide/distributions.md): Gaussian and Student-t distributions over
#   any structured covariance or precision, with densities, draws and conditioning.
# - [Results and failures](../guide/results-and-failures.md): what a computation returns
#   when its status is not `OK`, and how `stx.results` keeps the status.
