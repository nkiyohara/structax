# ---
# title: Wavelets, sparse sketches and randomized trace estimation
# description: >-
#   Denoise a signal with a wavelet-domain Besov penalty tuned by Stein's unbiased risk
#   estimate, solve a tall least-squares problem through a sparse embedding, and
#   compare Hutchinson, Hutch++ and XTrace on the trace of a Gaussian Markov random
#   field covariance.
# category: Science and engineering
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# Three randomized and multiresolution tools reduce a large linear problem to a small
# one. An orthogonal wavelet transform represents a piecewise smooth signal with few
# coefficients and costs $O(n)$ to apply. A sparse random embedding compresses a tall
# matrix to a short one while preserving the geometry of its column space. And a
# randomized trace estimator reads the trace of an operator from a handful of products
# with it. Each is an operator here, and each is checked against an exact answer.
#
# The notebook uses `stx.structures.wavelet`, `sparse_sketch` from `stx.randomized`, `stx.kron_sum`
# and `stx.Limits` ([Operators](../reference/operators.md)), `stx.methods.Hutchinson`,
# `stx.methods.HutchPP` and `stx.methods.XTrace` ([Methods](../reference/methods.md)), `stx.inv`,
# `stx.trace` and `stx.lstsq` ([Queries](../reference/queries.md)), and the
# `@stx.compute` decorator with `stx.explain` ([Planning](../reference/planning.md)).
#
# Every cell runs on a CPU, and the sizes are kept small so that the notebook finishes
# quickly. A GPU is optional. A Colab GPU
# runtime helps when you raise the sizes, as described in the last section.

# %%
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx
from structax.randomized import sparse_sketch

jax.config.update("jax_enable_x64", True)
NO_FORM = stx.Limits(max_dense_entries=0)
rng = np.random.default_rng(0)

# %% [markdown]
# ## An orthogonal transform in $O(n)$
#
# `stx.structures.wavelet(n, family="db4")` is the periodic discrete wavelet transform with
# Daubechies' eight-tap filters. Each level splits the current approximation into a
# half-length approximation and a half-length detail band, so the cascade costs
# $O(n)$ and the coefficients are packed from the coarsest band to the finest. The
# filters are orthonormal, so $W^\mathsf{H} W = I$: the inverse is the adjoint and
# $\log\lvert\det W\rvert = 0$.
#
# `NO_FORM = stx.Limits(max_dense_entries=0)` forbids every plan from forming matrix entries. Each
# query below runs on the filter bank alone. Wrapping the queries in `jax.jit` compiles
# the whole plan into one program.

# %%
n = 1024
W = stx.structures.wavelet(n, family="db4")
t = np.arange(n) / n
signal = (
    np.sin(4 * np.pi * t) * (t < 0.5)
    + 0.8 * ((t > 0.3) & (t < 0.42))
    - 0.6 * (t > 0.7)
    + 0.3 * np.cos(10 * np.pi * t) * (t > 0.7)
)
f = jnp.asarray(signal)


@jax.jit
def analyze(x):
    coefficients, logabsdet = stx.compute((W @ x, stx.logabsdet(W)), limits=NO_FORM)
    restored = stx.compute(W.H @ coefficients, limits=NO_FORM)
    return coefficients, logabsdet, restored


c, logabsdet, restored = analyze(f)
print(f"{W.levels} levels; the coarsest band has {n >> W.levels} coefficients")
print("Wᴴ W f = f to 1e-13:", bool(jnp.abs(restored - f).max() < 1e-13))
print("‖W f‖ = ‖f‖ to 1e-13:", bool(abs(jnp.linalg.norm(c) - jnp.linalg.norm(f)) < 1e-13))
print("log |det W| =", float(logabsdet))

# %% [markdown]
# The signal is smooth except at four jumps. A wavelet whose support avoids a jump
# sees a smooth function, and its coefficient decays with the scale, so the energy
# concentrates in few coefficients. Each jump spreads over every Fourier coefficient.


# %%
def energy_outside_largest(x):
    energy = np.sort(np.abs(np.asarray(x)) ** 2)[::-1]
    return 1 - np.cumsum(energy) / energy.sum()


wavelet_tail = energy_outside_largest(c)
fourier_tail = energy_outside_largest(np.fft.fft(signal, norm="ortho"))
for name, tail in [("wavelet", wavelet_tail), ("Fourier", fourier_tail)]:
    print(
        f"{name:>7}: the largest {np.argmax(tail < 1e-3) + 1} coefficients hold 99.9% of the energy"
    )

# %% [markdown]
# ## Denoising with a Besov penalty
#
# Observe $y = f + \sigma e$ with white noise $e$. The Besov norm $B^s_{2,2}$, which is
# equivalent to the Sobolev norm $H^s$, weights the wavelet coefficients of band $j$ by
# $2^{js}$, where the band holds $2^j$ times as many coefficients as the coarsest one.
# Tikhonov regularization with this norm, for $s = 1$, minimizes
#
# $$
# \lVert x - y \rVert^2 + \lambda \lVert D W x \rVert^2,
# \qquad
# (I + \lambda W^\mathsf{H} D^2 W)\, x = y,
# \qquad
# D = \operatorname{diag}(2^{j s}).
# $$
#
# The operator on the left is written as it appears. The planner recognizes that $I$
# and $W^\mathsf{H} D^2 W$ share the eigenbasis $W$, merges their eigenvalues and
# solves with one analysis, one division and one synthesis.

# %%
sigma = 0.1
y = f + sigma * jnp.asarray(rng.standard_normal(n))

coarsest = n >> W.levels
sizes = [coarsest] + [coarsest << j for j in range(W.levels)]
weights = jnp.asarray(np.repeat([(size / coarsest) ** 2 for size in sizes], sizes))
penalty = W.H @ stx.diag(weights, stx.positive_definite) @ W


def regularized(lam):
    return stx.identity(n) + lam * penalty


print(stx.explain(stx.inv(regularized(jnp.asarray(1e-2))) @ y, limits=NO_FORM, brief=True))

# %% [markdown]
# The estimate $x_\lambda = H_\lambda y$, with $H_\lambda = (I + \lambda
# W^\mathsf{H} D^2 W)^{-1}$, is linear in $y$. Stein's unbiased risk estimate
#
# $$
# \operatorname{SURE}(\lambda) = \lVert y - x_\lambda \rVert^2 - n\sigma^2
# + 2\sigma^2 \operatorname{tr} H_\lambda
# $$
#
# has the expectation of the true risk $\lVert x_\lambda - f \rVert^2$ and needs only
# the data and the degrees of freedom $\operatorname{tr} H_\lambda$. Both queries
# share one plan, and `jax.vmap` maps it over a grid of $\lambda$.


# %%
@stx.compute(limits=NO_FORM)
def fit(lam):
    H = stx.inv(regularized(lam))
    return H @ y, stx.trace(H)


lams = jnp.geomspace(1e-4, 1e-1, 13)
estimates, dofs = jax.jit(jax.vmap(fit))(lams)
sure = jnp.sum((y - estimates) ** 2, axis=1) - n * sigma**2 + 2 * sigma**2 * dofs
risk = jnp.sum((estimates - f) ** 2, axis=1)
best = int(jnp.argmin(sure))
x_sure = estimates[best]

closed_form = jnp.sum(1 / (1 + lams[:, None] * weights), axis=1)
print("tr H_λ matches Σ 1/(1 + λ d²) to 1e-10:", bool(jnp.abs(dofs - closed_form).max() < 1e-10))
print(f"SURE picks λ = {float(lams[best]):.1e}, with {float(dofs[best]):.0f} degrees of freedom")
print("its true risk is within 10% of the best on the grid:", bool(risk[best] < 1.1 * risk.min()))
print(f"relative error: data {float(jnp.linalg.norm(y - f) / jnp.linalg.norm(f)):.3f}, ", end="")
print(f"estimate {float(jnp.linalg.norm(x_sure - f) / jnp.linalg.norm(f)):.3f}")

# %% tags=["figure"]
from svgplot import Figure, show  # noqa: E402

figure = Figure(
    "wavelet-denoising",
    title="A piecewise smooth signal in a Daubechies wavelet basis",
    subtitle=f"n = {n}; Besov-penalized estimate with λ = {float(lams[best]):.1e} chosen by SURE",
    width=900,
)
panel = figure.panel(xlabel="t", ylabel="value", legend="lower left")
panel.line(t, np.asarray(y), color="muted", label="noisy data", thin=True)
panel.line(t, signal, color="fg", label="signal", dashed=True, thin=True)
panel.line(t, np.asarray(x_sure), color="blue", label="estimate")
panel = figure.panel(
    xlabel="number of coefficients kept",
    ylabel="fraction of energy left out",
    xscale="log",
    yscale="log",
    xlim=(1, n),
    ylim=(1e-6, 1),
    legend="lower left",
)
kept = np.arange(1, n + 1)
panel.line(kept[:-1], fourier_tail[:-1], color="orange", label="Fourier")
panel.line(kept[:-1], wavelet_tail[:-1], color="blue", label="db4 wavelets")
show(figure)

# %% [markdown]
# Hutchinson introduced his estimator for exactly this trace, the degrees of freedom of
# a smoother, in a setting where the smoother is available only through solves. Here
# the shared wavelet basis gives it exactly. The last section compares randomized
# estimators of such a trace on an operator whose exact trace is also known.
#
# ## A sparse embedding for tall least squares
#
# `sparse_sketch((m, N), key=..., num_nonzeros_per_column=s)` draws an $m \times N$
# matrix $S$ with $s$ nonzeros per column, each $\pm 1/\sqrt{s}$ in a random row.
# With one nonzero per column it is CountSketch; with a few it is an OSNAP embedding.
# The draw happens once, from the key, and only the row indices and signs are stored,
# so $SA$ costs $O(s \cdot \operatorname{nnz}(A))$.
#
# If $S$ nearly preserves the norm of every vector in the span of $[A \;\; b]$, that
# is, the singular values of $SU$ lie in $[1 - \varepsilon, 1 + \varepsilon]$ for an
# orthonormal basis $U$ of that span, then the solution $\tilde x$ of the sketched
# problem $\min \lVert S(Ax - b) \rVert$ has a residual within a factor
# $(1 + \varepsilon)/(1 - \varepsilon)$ of the optimal one.

# %%
N, d, m = 20_000, 30, 600
A = rng.standard_normal((N, d)) * np.geomspace(1, 1e-2, d)
b = A @ rng.standard_normal(d) + 0.5 * rng.standard_normal(N)
S = sparse_sketch((m, N), key=0, num_nonzeros_per_column=4)

U = np.linalg.qr(np.column_stack([A, b]))[0]
SU = stx.compute(S @ jnp.asarray(U), limits=NO_FORM)
singular_values = np.linalg.svd(np.asarray(SU), compute_uv=False)
print(S, "stores", S.buckets.shape, "row indices and as many signs")
print(f"singular values of S U in [{singular_values.min():.2f}, {singular_values.max():.2f}]")

# %% [markdown]
# Solve the sketched problem as written. The plan forms $SA$, a $600 \times 30$
# matrix, by applying $S$ to the columns of $A$, and never forms $S$.

# %%
Sb = stx.compute(S @ jnp.asarray(b), limits=NO_FORM)
sketched = stx.lstsq(S @ stx.dense(jnp.asarray(A)), Sb)
print(stx.explain(sketched, brief=True))

x_sketch = np.asarray(stx.compute(sketched))
x_exact = np.linalg.lstsq(A, b, rcond=None)[0]
ratio = np.linalg.norm(A @ x_sketch - b) / np.linalg.norm(A @ x_exact - b)
print(f"‖A x̃ - b‖ / ‖A x* - b‖ = {ratio:.4f}")
print("within (1 + ε)/(1 - ε):", bool(ratio <= singular_values.max() / singular_values.min()))

# %% [markdown]
# ## Randomized trace estimation
#
# A Gaussian Markov random field on a $p \times p$ grid has the sparse precision
# $Q = \kappa^2 I + L \oplus L$, with $L$ the second-difference matrix with Dirichlet
# boundaries. The total variance $\operatorname{tr} Q^{-1}$ is also the derivative of
# $\log\det Q$ with respect to $\kappa^2$, which a maximum-likelihood fit of $\kappa$
# needs. The eigenvalues of $Q^{-1}$ decay like $1/k$, and its eigenvectors, products
# of sines, are spread over the whole grid.
#
# Three estimators read the trace from $m$ products with $Q^{-1}$, each a solve.
# Hutchinson averages $\omega^\top Q^{-1} \omega$ over random sign vectors $\omega$,
# with error $O(1/\sqrt{m})$. Hutch++ spends a third of the products on a basis for
# the dominant eigenvectors, takes their trace exactly, and applies Hutchinson to the
# remainder; for a positive semidefinite matrix its error is $O(1/m)$. XTrace builds
# the basis from all its probes and averages leave-one-out estimates, with the same
# rate and, in practice, a smaller constant. The sine basis also gives the exact
# trace, the reference here.

# %%
p, kappa2 = 32, 0.01
grid = p * p
precision = stx.kron_sum(
    stx.structures.tridiagonal_toeplitz(p), stx.structures.tridiagonal_toeplitz(p)
)
precision = precision + kappa2 * stx.identity(grid)
exact = float(stx.compute(stx.trace(stx.inv(precision)), limits=NO_FORM))

mu = 2 - 2 * np.cos(np.pi * np.arange(1, p + 1) / (p + 1))
reference = np.sum(1 / (mu[:, None] + mu[None, :] + kappa2))
print(f"tr Q⁻¹ = {exact:.4f}")
print("matches Σ 1/(μᵢ + μⱼ + κ²) to 1e-10:", bool(abs(exact - reference) < 1e-10 * reference))

# %% [markdown]
# Each estimate is repeated with 32 seeds at four budgets. The loop runs many small
# independent queries, so it uses the NumPy backend, which plans each budget once and
# runs eagerly without compiling. The operator is rebuilt inside the context so that
# its arrays are NumPy arrays.
#
# To scale up on a Colab GPU runtime, drop the `use_backend` context so that the same
# queries run with JAX on the GPU, map over the keys with `jax.vmap` instead of looping
# over seeds, and raise `p`.

# %%
budgets = [12, 24, 48, 96]
seeds = 32
estimators = {
    "Hutchinson": stx.methods.Hutchinson,
    "Hutch++": stx.methods.HutchPP,
    "XTrace": stx.methods.XTrace,
}
errors = {}
with stx.use_backend("numpy"):
    L = stx.structures.tridiagonal_toeplitz(p)
    covariance = stx.inv(stx.kron_sum(L, L) + kappa2 * stx.identity(grid))
    for name, method in estimators.items():
        errors[name] = []
        for probes in budgets:
            draws = [
                stx.compute(
                    stx.trace(covariance, method=method(num_probes=probes), key=np.int64(seed)),
                    limits=NO_FORM,
                )
                for seed in range(seeds)
            ]
            errors[name].append(np.sqrt(np.mean((np.array(draws) - exact) ** 2)) / exact)

for name, rms in errors.items():
    slope = np.polyfit(np.log(budgets), np.log(rms), 1)[0]
    print(f"{name:>10}: relative error {rms[-1]:.4f} at m = 96, error ∝ m^{slope:.1f}")
print(
    "XTrace < Hutch++ < Hutchinson at m = 96:",
    bool(errors["XTrace"][-1] < errors["Hutch++"][-1] < errors["Hutchinson"][-1]),
)

# %% [markdown]
# The exponents are fitted to root-mean-square errors over 32 seeds, so they carry a
# sampling error of about $\pm 0.1$; they sit near the predicted $-1/2$ for Hutchinson
# and $-1$ for the two estimators that deflate the dominant eigenvectors. At small
# budgets Hutch++ and XTrace spend probes on a basis that does not yet capture much of
# the trace, and Hutchinson is as accurate. The advantage grows with $m$.

# %% tags=["figure"]
figure = Figure(
    "trace-estimators",
    title="Relative error of three trace estimators against the number of products",
    subtitle=f"tr Q⁻¹ for a {p} × {p} Gaussian Markov random field; root mean square over "
    f"{seeds} seeds",
)
panel = figure.panel(
    xlabel="products with Q⁻¹ (m)",
    ylabel="relative error",
    xscale="log",
    yscale="log",
    legend="lower left",
)
budget = np.array(budgets, dtype=float)
panel.line(
    budget,
    errors["Hutchinson"][0] * (budget / 12) ** -0.5,
    color="muted",
    dashed=True,
    thin=True,
    label="slope −1/2",
)
panel.line(
    budget,
    errors["XTrace"][0] * (budget / 12) ** -1.0,
    color="fg",
    dashed=True,
    thin=True,
    label="slope −1",
)
panel.line(budget, errors["Hutchinson"], color="orange", label="Hutchinson", markers=True)
panel.line(budget, errors["Hutch++"], color="green", label="Hutch++", markers=True)
panel.line(budget, errors["XTrace"], color="blue", label="XTrace", markers=True)
show(figure)

# %% [markdown]
# ## References
#
# - I. Daubechies, *Orthonormal bases of compactly supported wavelets*, Comm. Pure
#   Appl. Math. 41 (1988).
# - S. G. Mallat, *A theory for multiresolution signal decomposition: the wavelet
#   representation*, IEEE Trans. Pattern Anal. Mach. Intell. 11 (1989).
# - C. M. Stein, *Estimation of the mean of a multivariate normal distribution*, Ann.
#   Statist. 9 (1981).
# - D. L. Donoho and I. M. Johnstone, *Adapting to unknown smoothness via wavelet
#   shrinkage*, J. Amer. Statist. Assoc. 90 (1995).
# - W. B. Johnson and J. Lindenstrauss, *Extensions of Lipschitz mappings into a
#   Hilbert space*, Contemp. Math. 26 (1984).
# - T. Sarlós, *Improved approximation algorithms for large matrices via random
#   projections*, FOCS (2006).
# - K. L. Clarkson and D. P. Woodruff, *Low-rank approximation and regression in input
#   sparsity time*, J. ACM 63 (2017).
# - J. Nelson and H. L. Nguyễn, *OSNAP: Faster numerical linear algebra algorithms via
#   sparser subspace embeddings*, FOCS (2013).
# - M. F. Hutchinson, *A stochastic estimator of the trace of the influence matrix for
#   Laplacian smoothing splines*, Commun. Stat. Simul. Comput. 18 (1989).
# - R. A. Meyer, C. Musco, C. Musco and D. P. Woodruff, *Hutch++: Optimal stochastic
#   trace estimation*, SOSA (2021).
# - E. N. Epperly, J. A. Tropp and R. J. Webber, *XTrace: Making the most of every
#   sample in stochastic trace estimation*, SIAM J. Matrix Anal. Appl. 45 (2024).
# - H. Rue and L. Held, *Gaussian Markov Random Fields: Theory and Applications*,
#   Chapman & Hall/CRC (2005).
