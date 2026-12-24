# ---
# title: Optimal transport and Bures–Wasserstein geometry
# description: >-
#   Solve entropic transport on a grid with a Kronecker Gibbs kernel that is never
#   formed, differentiate the transport cost through its Sinkhorn potentials, measure
#   exact 2-Wasserstein distances between Gaussians with structured covariances, follow
#   the geodesic between two of them, and condition a Gaussian on exact marginal
#   constraints.
# category: Statistics and ML
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# Optimal transport compares two distributions by the least cost of moving one onto
# the other. For discrete marginals the problem is a linear program over couplings;
# adding an entropy term turns it into a matrix scaling problem, solved by Sinkhorn's
# alternating normalizations. For Gaussian marginals and quadratic cost the answer is
# in closed form: the Bures–Wasserstein distance between covariances. Both reduce to
# structured linear algebra, and each result below is checked against a dense
# computation.
#
# The notebook uses `stx.scaling.matrix_scaling`
# ([Matrix scaling](../reference/scaling.md)), `stx.kron` and `stx.Limits`
# ([Operators](../reference/operators.md)), and `Gaussian.wasserstein2_squared` with
# `Gaussian.condition` ([Distributions](../reference/distributions.md)).
#
# It runs on a CPU at the sizes used here. A GPU is optional and helps only at larger
# sizes. For a finer transport grid, choose a GPU in Colab under
# *Runtime → Change runtime type* and raise `s` in the first section; the other cells
# run unchanged.

# %%
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx
from structax.distributions import Gaussian

jax.config.update("jax_enable_x64", True)

# %% [markdown]
# ## Entropic transport with a separable kernel
#
# Place two densities on an $s \times s$ grid of the unit square, $N = s^2$ points
# $x_k$, with weights $a$ and $b$. Here they are discretized Gaussians. Entropic
# transport with regularization $\varepsilon$ seeks the coupling
#
# $$
# P^\star = \operatorname*{arg\,min}_{P\mathbf 1 = a,\; P^\top \mathbf 1 = b}
# \;\langle P, C\rangle + \varepsilon \sum_{kl} P_{kl}(\log P_{kl} - 1),
# \qquad C_{kl} = \lVert x_k - x_l \rVert^2 ,
# $$
#
# whose solution has the form $P^\star = \operatorname{diag}(u)\, K \operatorname{diag}(v)$
# with the Gibbs kernel $K = e^{-C/\varepsilon}$. On a tensor grid the squared distance
# splits over the two coordinates, so $K = K_1 \otimes K_1$ with
# $(K_1)_{ij} = e^{-(g_i - g_j)^2/\varepsilon}$. `stx.kron` keeps the two $s \times s$
# factors, and `stx.Limits(max_dense_entries=0)` forbids every plan that would form an
# $N \times N$ matrix: each Sinkhorn step applies $K$ factor by factor.
#
# `matrix_scaling` returns the scaled plan as a `ScalingSolution`: the log potentials,
# the marginals it was balanced to (`row_sums`, `col_sums`), and `matvec` and `rmatvec`,
# which apply $P^\star$ and its transpose without forming it. Called as
# `matrix_scaling.results(...)`, it also keeps the status and the diagnostics, which
# this section inspects to confirm that Sinkhorn converged.
#
# On a GPU runtime, `s = 128` needs no other change to the solver: the factors then hold
# 32,768 entries where the dense kernel would hold $2.7 \times 10^8$, so skip the dense
# NumPy check that follows.

# %%
s = 32
no_dense = stx.Limits(max_dense_entries=0)
grid = np.linspace(0.0, 1.0, s)
points = np.stack(np.meshgrid(grid, grid, indexing="ij"), axis=-1).reshape(-1, 2)


def discretized_gaussian(mean, cov):
    centred = points - mean
    weights = np.exp(-0.5 * np.einsum("ki,ij,kj->k", centred, np.linalg.inv(cov), centred))
    return weights / weights.sum()


a = discretized_gaussian(np.array([0.35, 0.40]), np.array([[0.012, 0.006], [0.006, 0.010]]))
b = discretized_gaussian(np.array([0.62, 0.60]), np.array([[0.006, -0.003], [-0.003, 0.015]]))
X = jnp.asarray(points)


@jax.jit
def sinkhorn(a, b, eps):
    """The scaled plan diag(u) (K₁ ⊗ K₁) diag(v), with its status and diagnostics."""
    factor = stx.dense(jnp.exp(-((grid[:, None] - grid) ** 2) / eps))
    kernel = stx.kron(factor, factor)
    return stx.scaling.matrix_scaling.results(a, b, kernel=kernel, limits=no_dense, rtol=1e-12)


def transport_cost(plan):
    # ⟨P, C⟩ = Σ a|x|² + Σ b|y|² − 2⟨X, P X⟩, with one matrix-free product P X.
    return (
        plan.row_sums @ jnp.sum(X**2, 1)
        + plan.col_sums @ jnp.sum(X**2, 1)
        - 2 * jnp.sum(X * plan.matvec(X))
    )


eps = 0.01
result = sinkhorn(jnp.asarray(a), jnp.asarray(b), eps)
plan = result.value
print("status:", result.status_name)
print(f"entries of K: {s**4:,}; entries stored in its two factors: {2 * s * s:,}")
print("row sums equal a to 1e-12:", bool(jnp.abs(plan.matvec(jnp.ones(s * s)) - a).max() < 1e-12))
print(
    "column sums equal b to 1e-12:", bool(jnp.abs(plan.rmatvec(jnp.ones(s * s)) - b).max() < 1e-12)
)

# %% [markdown]
# The same scaling with the dense kernel, in NumPy, gives the same potentials once both
# are put in the gauge Structax uses: the potentials are defined up to
# $(u, v) \mapsto (cu, v/c)$, and `matrix_scaling` fixes $\log v_0 = 0$.

# %%
K = np.exp(-((points[:, None, :] - points[None, :, :]) ** 2).sum(-1) / eps)  # symmetric
v = np.ones(s * s)
for _ in range(300):
    u = a / (K @ v)
    v = b / (K @ u)
log_u, log_v = np.log(u * v[0]), np.log(v / v[0])
print("log u matches a dense Sinkhorn to 1e-8:", bool(np.abs(plan.log_u - log_u).max() < 1e-8))
print("log v matches a dense Sinkhorn to 1e-8:", bool(np.abs(plan.log_v - log_v).max() < 1e-8))
dense_cost = np.sum(u[:, None] * K * v * ((points[:, None] - points[None]) ** 2).sum(-1))
print(
    "⟨P, C⟩ matches the dense plan to 1e-10:", bool(abs(transport_cost(plan) - dense_cost) < 1e-10)
)

# %% [markdown]
# ## The regularization
#
# As $\varepsilon$ decreases, the coupling concentrates, its transport cost
# $\langle P^\star, C\rangle$ falls toward the unregularized squared 2-Wasserstein
# distance, and Sinkhorn needs more steps. The compiled solver takes $\varepsilon$ as
# an argument, so one compilation serves the whole sweep.

# %%
epsilons = np.geomspace(0.1, 0.004, 9)
sweep = [sinkhorn(jnp.asarray(a), jnp.asarray(b), e) for e in epsilons]
print("all converged:", all(r.status_name == "OK" for r in sweep))
iterations = np.array([int(r.value.iterations) for r in sweep])
costs = np.array([float(transport_cost(r.value)) for r in sweep])
print("iterations grow as ε falls:", bool(np.all(np.diff(iterations) > 0)))
print("transport cost falls as ε falls:", bool(np.all(np.diff(costs) < 0)))

# %% [markdown]
# For Gaussian marginals the limit is known in closed form. With means $m_i$ and
# covariances $\Sigma_i$,
#
# $$
# W_2^2 = \lVert m_1 - m_2 \rVert^2 + \operatorname{tr}\Sigma_1 + \operatorname{tr}\Sigma_2
# - 2 \operatorname{tr}\bigl(\Sigma_1^{1/2} \Sigma_2 \Sigma_1^{1/2}\bigr)^{1/2},
# $$
#
# and for any two distributions this value, computed from their means and covariances,
# is a lower bound on $W_2^2$ (Gelbrich's bound). `Gaussian.wasserstein2_squared`
# evaluates it for the moments of the two grid densities. The transport cost of every
# entropic coupling lies above it, and its excess shrinks in proportion to
# $\varepsilon$.


# %%
def moments(weights):
    mean = weights @ points
    centred = points - mean
    return mean, (weights[:, None] * centred).T @ centred


(m1, S1), (m2, S2) = moments(a), moments(b)
source = Gaussian.from_covariance(stx.dense(jnp.asarray(S1), stx.positive_definite), mean=m1)
target = Gaussian.from_covariance(stx.dense(jnp.asarray(S2), stx.positive_definite), mean=m2)
bures = float(source.wasserstein2_squared(target))
print(f"Bures–Wasserstein W₂² of the moments: {bures:.4f}")
print(f"Sinkhorn transport cost at ε = {epsilons[-1]}: {costs[-1]:.4f}")
print("above the Bures value at every ε:", bool(np.all(costs > bures)))
print("excess below ε at every ε:", bool(np.all(costs - bures < epsilons)))

# %% tags=["figure"]
from svgplot import Figure, show  # noqa: E402

figure = Figure(
    "ot-sinkhorn-epsilon",
    title="Entropic transport between two densities on a 32 × 32 grid",
    subtitle="Kronecker Gibbs kernel, never formed; marginal tolerance 1e-12",
)
left = figure.panel(
    xlabel="regularization ε", ylabel="Sinkhorn iterations", xscale="log", yscale="log"
)
left.line(epsilons, iterations, color="blue", markers=True, label="iterations to tolerance")
right = figure.panel(
    xlabel="regularization ε",
    ylabel="⟨P, C⟩ − Bures–Wasserstein W₂²",
    xscale="log",
    yscale="log",
    legend="upper left",
)
right.line(epsilons, costs - bures, color="blue", markers=True, label="excess transport cost")
right.line(epsilons, epsilons, color="muted", dashed=True, label="ε")
show(figure)

# %% [markdown]
# ## Derivatives through the potentials
#
# The entropic cost
# $\mathrm{OT}_\varepsilon(a, b) = \langle a, f\rangle + \langle b, g\rangle - \varepsilon$,
# with potentials $f = \varepsilon \log u$ and $g = \varepsilon \log v$, is differentiable
# in the marginals and in the kernel. `matrix_scaling` does not differentiate through
# its iterations: it differentiates the two converged marginal equations implicitly,
# in the gauge $\log v_0 = 0$, with one conjugate gradient solve. Two consequences of
# the envelope theorem give independent checks. Along a direction $\delta$ that keeps
# the total mass, the derivative in $a$ is $\langle f, \delta\rangle$. And the derivative
# in $\varepsilon$ is the entropy term alone,
# $\sum P_{kl}(\log P_{kl} - 1) = (\mathrm{OT}_\varepsilon - \langle P, C\rangle)/\varepsilon$.
#
# The derivative system has $\operatorname{diag}(a)$ and $\operatorname{diag}(b)$ on its
# diagonal, so weights as small as the Gaussian tails here, near $10^{-26}$, leave it
# too ill-conditioned for conjugate gradients; Structax then returns NaN rather than an
# inaccurate derivative. Mixing one percent of uniform mass into both marginals keeps
# the solve well posed.

# %%
floor = np.full(s * s, 1 / (s * s))
a_mixed, b_mixed = 0.99 * a + 0.01 * floor, 0.99 * b + 0.01 * floor


def entropic_cost(a, eps):
    return sinkhorn(a, jnp.asarray(b_mixed), eps).value.entropic_cost(eps)


grad_a, grad_eps = jax.grad(entropic_cost, argnums=(0, 1))(jnp.asarray(a_mixed), eps)
mixed = sinkhorn(jnp.asarray(a_mixed), jnp.asarray(b_mixed), eps).value

rng = np.random.default_rng(0)
delta = rng.standard_normal(s * s) * a_mixed
delta -= a_mixed * delta.sum()  # zero total mass
step = 1e-6
central = (
    entropic_cost(jnp.asarray(a_mixed + step * delta), eps)
    - entropic_cost(jnp.asarray(a_mixed - step * delta), eps)
) / (2 * step)
reverse = float(grad_a @ delta)
potential = float(eps * mixed.log_u @ delta)
envelope = (float(mixed.entropic_cost(eps)) - float(transport_cost(mixed))) / eps
print("d/da along δ matches a central difference to 1e-6:", bool(abs(reverse / central - 1) < 1e-6))
print("d/da along δ equals ⟨f, δ⟩ to 1e-8:", bool(abs(reverse / potential - 1) < 1e-8))
print("d/dε equals the entropy term to 1e-8:", bool(abs(float(grad_eps) / envelope - 1) < 1e-8))

# %% [markdown]
# ## Bures–Wasserstein geodesics
#
# Between two Gaussians the optimal map is affine, $T(x) = m_2 + A(x - m_1)$ with
#
# $$
# A = \Sigma_1^{-1/2}\bigl(\Sigma_1^{1/2}\Sigma_2\Sigma_1^{1/2}\bigr)^{1/2}\Sigma_1^{-1/2},
# $$
#
# and McCann's displacement interpolation pushes the first Gaussian through
# $(1-t)\,\mathrm{id} + tT$. Its laws $N\bigl((1-t)m_1 + tm_2,\; A_t \Sigma_1 A_t\bigr)$,
# $A_t = (1-t)I + tA$, form a constant-speed geodesic: $W_2(\mu_0, \mu_t) = t\,W_2(\mu_0, \mu_1)$.
# Check this along the path between the moment-matched Gaussians of the grid example,
# with the distances computed by Structax.


# %%
def matrix_sqrt(S):
    w, V = np.linalg.eigh(S)
    return (V * np.sqrt(w)) @ V.T


root = matrix_sqrt(S1)
A = np.linalg.solve(root, np.linalg.solve(root, matrix_sqrt(root @ S2 @ root)).T).T


def interpolant(t):
    At = (1 - t) * np.eye(2) + t * A
    return (1 - t) * m1 + t * m2, At @ S1 @ At


@jax.jit
@jax.vmap
def w2_squared(m, S, n, R):
    first = Gaussian.from_covariance(stx.dense(S, stx.positive_definite), mean=m)
    second = Gaussian.from_covariance(stx.dense(R, stx.positive_definite), mean=n)
    return first.wasserstein2_squared(second)


times = np.linspace(0.0, 1.0, 11)
path = [interpolant(t) for t in times]
means, covs = (jnp.asarray(np.stack(x)) for x in zip(*path))


def repeat(x):
    return jnp.broadcast_to(x, (len(times), *np.shape(x)))


from_start = np.sqrt(w2_squared(repeat(m1), repeat(jnp.asarray(S1)), means, covs))
to_end = np.sqrt(w2_squared(means, covs, repeat(m2), repeat(jnp.asarray(S2))))
total = np.sqrt(bures)
print("W₂(μ₀, μₜ) = t W₂(μ₀, μ₁) to 1e-8:", bool(np.abs(from_start - times * total).max() < 1e-8))
print(
    "W₂(μₜ, μ₁) = (1 − t) W₂(μ₀, μ₁) to 1e-8:",
    bool(np.abs(to_end - (1 - times) * total).max() < 1e-8),
)

# %% tags=["figure"]
figure = Figure(
    "bures-geodesic",
    title="The Bures–Wasserstein geodesic between two Gaussians",
    subtitle="Moments of the two grid densities; distances from Gaussian.wasserstein2_squared",
)
ellipses = figure.panel(xlabel="x₁", ylabel="x₂", equal=True, legend="upper left")
angle = np.linspace(0.0, 2 * np.pi, 121)
circle = np.stack([np.cos(angle), np.sin(angle)])
for t, (m, S) in zip(times[::2], path[::2]):
    curve = m[:, None] + 2 * matrix_sqrt(S) @ circle
    if t == 0.0:
        ellipses.line(curve[0], curve[1], color="blue", label="μ₀")
    elif t == 1.0:
        ellipses.line(curve[0], curve[1], color="orange", label="μ₁")
    else:
        ellipses.line(curve[0], curve[1], color="muted", thin=True)
centres = np.stack([m for m, _ in path])
ellipses.line(centres[:, 0], centres[:, 1], color="muted", dashed=True, label="means, t = 0 … 1")
speed = figure.panel(xlabel="t", ylabel="W₂ distance", legend="upper right")
speed.line(times, from_start, color="blue", markers=True, label="W₂(μ₀, μₜ)")
speed.line(times, to_end, color="orange", markers=True, label="W₂(μₜ, μ₁)")
show(figure)

# %% [markdown]
# ## Matrix-normal laws
#
# A Gaussian over $p \times q$ matrices with covariance $\Sigma = U \otimes V$, row
# covariance $U$ and column covariance $V$, has $pq$ coordinates but only
# $p^2 + q^2$ covariance parameters. For two such laws the square root in the
# Bures term factors,
# $\bigl(\Sigma_1^{1/2}\Sigma_2\Sigma_1^{1/2}\bigr)^{1/2}
# = \bigl(U_1^{1/2}U_2U_1^{1/2}\bigr)^{1/2} \otimes \bigl(V_1^{1/2}V_2V_1^{1/2}\bigr)^{1/2}$,
# and Structax finds that factorization itself. With $p = 32$ and $q = 48$ the
# covariance has $1536^2$ entries, and `stx.Limits(max_dense_entries=0)` confirms that
# none is formed. This check reads the status, so the distance is requested with
# `.results`.

# %%
p, q = 32, 48


def random_covariance(n):
    G = rng.standard_normal((n, n)) / np.sqrt(n)
    return G @ G.T + 0.2 * np.eye(n)


U1, U2, V1, V2 = (random_covariance(n) for n in (p, p, q, q))
M1, M2 = rng.standard_normal((p, q)), rng.standard_normal((p, q))


@jax.jit
def matrix_normal_w2(U1, V1, M1, U2, V2, M2):
    def law(U, V, M):
        cov = stx.kron(stx.dense(U, stx.positive_definite), stx.dense(V, stx.positive_definite))
        return Gaussian.from_covariance(cov, mean=M.reshape(-1), limits=no_dense)

    return law(U1, V1, M1).wasserstein2_squared.results(law(U2, V2, M2))


answer = matrix_normal_w2(*map(jnp.asarray, (U1, V1, M1, U2, V2, M2)))


def cross(S, R):
    r = matrix_sqrt(S)
    return np.trace(matrix_sqrt(r @ R @ r))


reference = (
    np.sum((M1 - M2) ** 2)
    + np.trace(U1) * np.trace(V1)
    + np.trace(U2) * np.trace(V2)
    - 2 * cross(U1, U2) * cross(V1, V2)
)
print("status:", answer.status_name)
print(
    "matches the factored formula to 1e-12:",
    bool(abs(float(answer.value) - reference) < 1e-12 * reference),
)

# %% [markdown]
# ## Conditioning on exact marginals
#
# The couplings of $a \in \mathbb{R}^m$ and $b \in \mathbb{R}^n$ lie on the affine
# subspace $\{P : P\mathbf 1 = a,\; P^\top\mathbf 1 = b\}$ of dimension $(m-1)(n-1)$: the
# $m + n$ marginal equations have rank $m + n - 1$, since both sum to the total mass.
# Put a Gaussian prior on $\operatorname{vec} P$, centred at the product of uniform
# marginals with a smooth Kronecker covariance, and condition on the marginal equations
# with no noise. `Gaussian.condition(H, y)` with `noise=None` returns a law supported
# on the subspace, and `rank=` declares the redundancy. The posterior mean satisfies
# the equations exactly and the posterior variance along every constrained direction
# is zero.

# %%
m, n = 6, 8
gm, gn = np.linspace(0, 1, m), np.linspace(0, 1, n)
Km = np.exp(-((gm[:, None] - gm) ** 2) / 0.1) + 1e-3 * np.eye(m)
Kn = np.exp(-((gn[:, None] - gn) ** 2) / 0.1) + 1e-3 * np.eye(n)
row = np.linspace(1, 2, m) / np.linspace(1, 2, m).sum()
col = np.linspace(2, 1, n) ** 2 / (np.linspace(2, 1, n) ** 2).sum()
prior_mean = np.full(m * n, 1 / (m * n))
H = np.vstack([np.kron(np.eye(m), np.ones((1, n))), np.kron(np.ones((1, m)), np.eye(n))])
y = np.concatenate([row, col])


@stx.compute
def covariance_columns(covariance):
    return covariance @ jnp.eye(m * n)


@jax.jit
def exact_posterior(Km, Kn, mean, H, y):
    cov = stx.kron(stx.dense(Km, stx.positive_definite), stx.dense(Kn, stx.positive_definite))
    posterior = Gaussian.from_covariance(cov, mean=mean).condition(stx.dense(H), y, rank=m + n - 1)
    columns = covariance_columns(posterior.covariance)
    return posterior.mean.results(), columns, posterior.rank


moment, cov, rank = exact_posterior(*map(jnp.asarray, (Km, Kn, prior_mean, H, y)))
mean, cov = np.asarray(moment.value), np.asarray(cov)
print("status:", moment.status_name)
print(f"posterior rank: {rank}; (m − 1)(n − 1) = {(m - 1) * (n - 1)}")
print("marginals of the mean are exact to 1e-14:", bool(np.abs(H @ mean - y).max() < 1e-14))
print("variance of H x is zero to 1e-14:", bool(np.abs(H @ cov @ H.T).max() < 1e-14))

S = np.kron(Km, Kn)
gain = S @ H.T @ np.linalg.pinv(H @ S @ H.T)
print(
    "mean matches the dense formula to 1e-12:",
    bool(np.abs(mean - (prior_mean + gain @ (y - H @ prior_mean))).max() < 1e-12),
)
print(
    "covariance matches the dense formula to 1e-12:",
    bool(np.abs(cov - (S - gain @ H @ S)).max() < 1e-12),
)

# %% [markdown]
# ## References
#
# - R. Sinkhorn and P. Knopp, *Concerning nonnegative matrices and doubly stochastic
#   matrices*, Pacific J. Math. 21 (1967).
# - M. Cuturi, *Sinkhorn distances: lightspeed computation of optimal transport*,
#   NeurIPS (2013).
# - G. Peyré and M. Cuturi, *Computational optimal transport*, Found. Trends Mach.
#   Learn. 11 (2019).
# - D. C. Dowson and B. V. Landau, *The Fréchet distance between multivariate normal
#   distributions*, J. Multivariate Anal. 12 (1982).
# - M. Gelbrich, *On a formula for the L² Wasserstein metric between measures on
#   Euclidean and Hilbert spaces*, Math. Nachr. 147 (1990).
# - R. J. McCann, *A convexity principle for interacting gases*, Adv. Math. 128 (1997).
# - R. Bhatia, T. Jain and Y. Lim, *On the Bures–Wasserstein distance between positive
#   definite matrices*, Expo. Math. 37 (2019).
