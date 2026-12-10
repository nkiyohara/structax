# ---
# title: "Signals: nonuniform Fourier reconstruction and Hankel spectral analysis"
# description: >-
#   Reconstruct a profile from Fourier samples at irregular frequencies by a
#   regularized Toeplitz solve, then find two damped oscillations in a noisy signal
#   from the top singular vectors of its Hankel matrix, without forming either matrix.
# category: Signals, tensors and randomized methods
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# Two classic structures in signal processing come from sums of complex exponentials.
#
# An MRI scanner, a radio telescope or a radar does not sample a signal directly; it
# measures Fourier coefficients of it, at frequencies set by the hardware and rarely
# on a uniform grid. Fitting a signal to such samples by least squares leads to a
# normal matrix whose entry $(j, k)$ depends only on $j - k$: a **Toeplitz** matrix,
# defined by one sequence of $2n - 1$ numbers instead of $n^2$.
#
# A signal made of a few damped oscillations, $h_k = \sum_{q=1}^{r} a_q z_q^k$, fills
# its **Hankel** matrix $H_{ij} = h_{i+j}$ with a matrix of rank $r$, because each
# oscillation contributes the outer product of $(z_q^i)_i$ and $(z_q^j)_j$. With noise,
# the top $r$ singular vectors still carry the oscillations, and their shift
# structure gives away the frequencies.
#
# Structax builds both matrices from their generating sequences and applies them by
# FFT, so the solve and the singular value decomposition below never form either
# matrix. You will see a profile recovered from irregular samples, why it needs
# regularization, and two hidden frequencies read off from a noisy signal.
#
# **Hardware:** CPU. A GPU is optional, for larger grids or higher dimensions.
#
# **You'll use:** `stx.toeplitz`, `stx.hankel` and `stx.assume`
# ([Operators](../reference/operators.md)), `stx.RandomizedSVD`
# ([Methods](../reference/methods.md)), `stx.inv` and `stx.singular_triplets`
# ([Queries](../reference/queries.md)), and `@stx.compute` and `stx.explain`
# ([Planning](../reference/planning.md)).

# %%
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
NO_FORM = stx.Limits(max_dense_entries=0)
rng = np.random.default_rng(0)

# %% [markdown]
# ## Fourier samples at irregular frequencies
#
# The unknown is a real profile $c$ of length $n = 1024$: a plateau, a smooth bump and
# an oscillating patch. A scanner measures $S = 3000$ of its Fourier coefficients,
#
# $$
# s_\ell = \frac{1}{\sqrt{S}} \sum_{j=0}^{n-1} c_j\, e^{-i\omega_\ell j} + e_\ell,
# $$
#
# at frequencies $\omega_\ell$ drawn densely near zero and sparsely near $\pm\pi$, as
# a spiral or radial MRI trajectory would, with complex noise $e_\ell$ of size
# $10^{-2}$. Each sample gets a density-compensation weight $w_\ell$, the width of the
# band of frequencies it is the nearest sample to, scaled to average one. The weighted,
# regularized least-squares problem is
#
# $$
# \min_c\ \lVert W^{1/2}(Fc - s)\rVert^2 + \lambda \lVert c\rVert^2
# \quad\Longleftrightarrow\quad
# (F^\mathsf{H} W F + \lambda I)\, c = F^\mathsf{H} W s,
# \qquad F_{\ell j} = e^{-i\omega_\ell j}/\sqrt{S}.
# $$

# %%
S, n = 3000, 1024
u = rng.uniform(-1, 1, S)
omega = np.sort(np.pi * np.sign(u) * u**2)
edges = np.concatenate([[-np.pi], (omega[1:] + omega[:-1]) / 2, [np.pi]])
weights = np.diff(edges) * S / (2 * np.pi)

t = np.arange(n) / n
profile = (
    1.0 * ((t > 0.15) & (t < 0.35))
    + 0.6 * np.exp(-(((t - 0.6) / 0.05) ** 2))
    + 0.2 * ((t > 0.75) & (t < 0.9)) * (1 + np.sin(20 * np.pi * t))
)
noise = 1e-2 * (rng.normal(size=S) + 1j * rng.normal(size=S)) / np.sqrt(2)
samples = np.exp(-1j * np.outer(omega, np.arange(n))) @ profile / np.sqrt(S) + noise
print(f"{S} samples, {n} unknowns; mean weight {weights.mean():.2f}")
print(f"sample spacing near ω = 0: {np.diff(omega)[S // 2 - 5 : S // 2 + 5].mean():.0e}", end="")
print(f", near ω = π: {np.diff(omega)[-10:].mean():.0e}")

# %% [markdown]
# ## The normal matrix is Toeplitz
#
# Entry $(j, k)$ of $F^\mathsf{H} W F$ is the moment
#
# $$
# m_{j-k} = \frac{1}{S}\sum_\ell w_\ell\, e^{i\omega_\ell (j-k)},
# $$
#
# a Riemann sum for $\frac{1}{2\pi}\int_{-\pi}^{\pi} e^{i\omega (j-k)}\,d\omega$, which
# is one on the diagonal and zero off it. Density compensation makes the normal matrix
# close to the identity; the moments $m_1, m_2, \dots$ measure how far from it the
# irregular sampling leaves it. The moments and the right-hand side
# $F^\mathsf{H} W s$ are computed directly here, in $O(Sn)$; in practice a nonuniform
# FFT does that step in $O(S + n \log n)$.

# %%
lags = np.arange(n)
moments = np.exp(1j * np.outer(lags, omega)) @ weights / S
rhs = np.exp(1j * np.outer(lags, omega)) @ (weights * samples) / np.sqrt(S)
print(f"m₀ = {moments[0].real:.3f}, largest |mₖ| off the diagonal: {abs(moments[1:]).max():.2f}")


def normal_operator(lam):
    gram = stx.toeplitz(jnp.asarray(moments), stx.positive_semidefinite, row=moments.conj())
    return stx.assume(gram + lam * stx.identity(n), stx.positive_definite)


print(stx.explain(stx.inv(normal_operator(1e-2)) @ jnp.asarray(rhs), limits=NO_FORM, brief=True))

# %% [markdown]
# **What Structax did.** It combined the Toeplitz Gram and $\lambda I$ into one
# Toeplitz matrix (`combine_terms`), factored it by the superfast Schur algorithm, and
# solved with the factor: $O(n \log^2 n)$ after the moments, instead of $O(n^3)$ for a
# dense solve or $O(n^2)$ per iteration for CG with a dense Gram.
#
# ## How much to regularize
#
# $\lambda$ enters the plan as an array. Decorated with `@stx.compute`, the solve is
# an ordinary function of $\lambda$: `jax.jit` compiles the superfast solve once and
# `jax.vmap` runs it for a grid of values. Had any solve failed its checks, its
# answer would be NaN, never a plausible wrong number.


# %%
@jax.jit
@jax.vmap
@stx.compute(limits=NO_FORM)
def reconstruct(lam):
    return stx.inv(normal_operator(lam)) @ jnp.asarray(rhs)


lams = jnp.asarray([1e-6, 1e-4, 1e-3, 1e-2, 1e-1])
answers = reconstruct(lams)
errors = np.linalg.norm(np.asarray(answers) - profile, axis=1) / np.linalg.norm(profile)
print("every answer finite:", bool(np.isfinite(np.asarray(answers)).all()))
for value, error in zip(np.asarray(lams), errors):
    print(f"λ = {value:.0e}: relative error {error:.3f}")
best = int(np.argmin(errors))
print(f"best λ on the grid: {float(lams[best]):.0e}")

# %% check="Checked against a dense computation"
F = np.exp(-1j * np.outer(omega, np.arange(n))) / np.sqrt(S)
gram = F.conj().T @ (weights[:, None] * F)
print("moments match the dense Gram:", bool(np.allclose(gram[:, 0], moments, atol=1e-12)))
for k, lam in enumerate(np.asarray(lams)):
    dense = np.linalg.solve(gram + lam * np.eye(n), F.conj().T @ (weights * samples))
    close = np.allclose(answers[k], dense, rtol=0, atol=1e-8 * abs(dense).max())
    print(f"λ = {lam:.0e} matches a dense solve:", close)
eigenvalues = np.linalg.eigvalsh(gram)

# %% [markdown]
# Without regularization, the eigenvalues of $F^\mathsf{H} W F$ that are close to zero
# belong to patterns the irregular samples barely see, and the solve amplifies the
# noise along them. $\lambda$ lifts every eigenvalue to at least $\lambda$: patterns
# with eigenvalue above it are recovered, and the rest are damped towards zero.

# %% tags=["figure"]
from svgplot import Figure, show  # noqa: E402

best_label = "λ = 10" + str(round(np.log10(float(lams[best])))).translate(
    str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
)

figure = Figure(
    "signals-nonuniform",
    title="A profile from 3000 Fourier samples at irregular frequencies",
    subtitle=f"n = {n}, noise 10⁻² per sample; Toeplitz normal equations solved by the "
    "superfast Schur algorithm",
    width=900,
)
panel = figure.panel(xlabel="position j / n", ylabel="value", ylim=(-0.5, 1.75))
panel.line(t, np.asarray(answers[0]).real, color="muted", label="λ = 10⁻⁶", thin=True)
panel.line(t, profile, color="fg", label="true profile", dashed=True, thin=True)
panel.line(t, np.asarray(answers[best]).real, color="blue", label=best_label)
panel = figure.panel(
    xlabel="eigenvalue index",
    xlim=(0, n),
    ylabel="eigenvalue of Fᴴ W F",
    yscale="log",
    ylim=(1e-6, 10),
    legend="lower right",
)
panel.line(np.arange(n), eigenvalues, color="orange", label="Fᴴ W F")
panel.reference(y=float(lams[best]), label=best_label)
show(figure)

# %% [markdown]
# ## Low-rank structure in a Hankel matrix
#
# The second signal is a sum of two damped complex oscillations,
#
# $$
# h_k = z_1^k + (0.5 + 0.4i)\, z_2^k + e_k,
# \qquad z_1 = 0.999\, e^{0.37 i}, \quad z_2 = 0.998\, e^{-1.2 i},
# $$
#
# with complex noise $e_k$ of size $10^{-3}$, sampled at $k = 0, \dots, 1998$. Its
# $1200 \times 800$ Hankel matrix has rank two up to the noise. This is the first step
# of singular spectrum analysis and of subspace methods such as ESPRIT.
#
# `stx.hankel(column, row=row)` takes the first column and the last row. Internally a
# Hankel matrix is a Toeplitz matrix with its rows reversed, so a product with it, or
# with its adjoint, is one FFT-based Toeplitz product, $O(p \log p)$ for
# $p = 1200$. The randomized SVD sketches the range of $H$ with ten random vectors and
# refines it with two power iterations.

# %%
m, n_cols = 1200, 800
k = np.arange(m + n_cols - 1)
z1, z2 = 0.999 * np.exp(0.37j), 0.998 * np.exp(-1.2j)
noise = 1e-3 * (rng.normal(size=k.size) + 1j * rng.normal(size=k.size)) / np.sqrt(2)
h = z1**k + (0.5 + 0.4j) * z2**k + noise
H = stx.hankel(jnp.asarray(h[:m]), row=jnp.asarray(h[m - 1 :]))


@jax.jit
@stx.compute(limits=NO_FORM)
def top_triplets(key):
    return stx.singular_triplets(H, k=2, method=stx.RandomizedSVD(oversampling=8), key=key)


left, values, right = top_triplets(jax.random.key(2))
print("shape:", H.shape, "| top two singular values:", np.round(np.asarray(values), 3))

# %% check="Checked against a dense SVD"
dense = h[np.arange(m)[:, None] + np.arange(n_cols)]
singular_values = np.linalg.svd(dense, compute_uv=False)
print("values match a dense SVD to 1e-8:", np.allclose(values, singular_values[:2], rtol=1e-8))
print("H V = U Σ:", np.allclose(dense @ right, left * values, atol=1e-8))
print("Hᴴ U = V Σ:", np.allclose(dense.conj().T @ left, right * values, atol=1e-8))
print("third value below 10⁻³ of the second:", singular_values[2] < 1e-3 * singular_values[1])

# %% [markdown]
# ## Reading off the frequencies
#
# The left singular vectors $U$ span the same space as the two columns
# $(z_q^i)_{i}$. Shifting a column down by one row multiplies it by $z_q$, so
# $U$ without its first row equals $U$ without its last row times a $2 \times 2$
# matrix whose eigenvalues are $z_1$ and $z_2$. This is ESPRIT: two singular vectors
# and a $2 \times 2$ eigenvalue problem give the damping and the frequency of each
# oscillation.

# %%
U = np.asarray(left)
shift = np.linalg.lstsq(U[:-1], U[1:], rcond=None)[0]
poles = sorted(np.linalg.eigvals(shift), key=np.angle, reverse=True)
for name, pole in zip(("z₁", "z₂"), poles):
    print(f"{name}: modulus {abs(pole):.4f}, frequency {np.angle(pole):+.4f} rad per sample")

# %% [markdown]
# Both moduli and frequencies come back to the four digits printed. On the left, the
# periodogram of the signal has two peaks, broadened by the damping, and the ESPRIT
# frequencies sit on them. On the right, the singular values tell the same story: two
# stand far above the rest, and the remaining 798 sit at the noise level, three orders
# of magnitude lower.

# %% tags=["figure"]
figure = Figure(
    "signals-hankel",
    title="Two damped oscillations hidden in a noisy signal",
    subtitle=f"Hankel matrix {m} × {n_cols}; two triplets from a randomized SVD, "
    "checked against a dense SVD",
    width=900,
)
padded = 8192
frequency = np.fft.fftshift(np.fft.fftfreq(padded)) * 2 * np.pi
periodogram = abs(np.fft.fftshift(np.fft.fft(h, padded))) / k.size
panel = figure.panel(
    xlabel="frequency ω (rad per sample)",
    ylabel="|ĥ(ω)|",
    yscale="log",
    xlim=(-np.pi, np.pi),
    ylim=(1e-4, 1e2),
    legend="upper right",
)
panel.line(frequency, periodogram, color="blue", label="periodogram", thin=True)
for index, pole in enumerate(poles):
    panel.reference(x=float(np.angle(pole)), label=None if index else "ESPRIT frequencies")
panel = figure.panel(
    xlabel="index",
    ylabel="singular value",
    yscale="log",
    xlim=(0, 40),
    ylim=(1e-2, 1e3),
    legend="upper right",
)
panel.line(np.arange(1, 41), singular_values[:40], color="muted", label="dense SVD", markers=True)
panel.scatter([1, 2], np.asarray(values), color="orange", label="randomized SVD", size=5)
show(figure)

# %% [markdown]
# ## References
#
# - J. A. Fessler, S. Lee, V. T. Olafsson, H. R. Shi and D. C. Noll, *Toeplitz-based
#   iterative image reconstruction for MRI with correction for magnetic field
#   inhomogeneity*, IEEE Trans. Signal Process. 53 (2005).
#   [doi:10.1109/TSP.2005.853152](https://doi.org/10.1109/TSP.2005.853152)
# - J. G. Pipe and P. Menon, *Sampling density compensation in MRI: rationale and an
#   iterative numerical solution*, Magn. Reson. Med. 41 (1999).
# - T. Strohmer, *A Levinson–Galerkin algorithm for regularized trigonometric
#   approximation*, SIAM J. Sci. Comput. 22 (2000).
#   [doi:10.1137/S1064827597329254](https://doi.org/10.1137/S1064827597329254)
# - G. S. Ammar and W. B. Gragg, *Superfast solution of real positive definite Toeplitz
#   systems*, SIAM J. Matrix Anal. Appl. 9 (1988).
# - R. Roy and T. Kailath, *ESPRIT—estimation of signal parameters via rotational
#   invariance techniques*, IEEE Trans. Acoust. Speech Signal Process. 37 (1989).
# - N. Halko, P.-G. Martinsson and J. A. Tropp, *Finding structure with randomness:
#   Probabilistic algorithms for constructing approximate matrix decompositions*,
#   SIAM Rev. 53 (2011). [doi:10.1137/090771806](https://doi.org/10.1137/090771806)
# - N. Golyandina, V. Nekrutkin and A. Zhigljavsky, *Analysis of Time Series Structure:
#   SSA and Related Techniques*, Chapman & Hall/CRC (2001).
# - A. Korobeynikov, *Computation- and space-efficient implementation of SSA*,
#   Stat. Interface 3 (2010). [arXiv:0911.4498](https://arxiv.org/abs/0911.4498)
#
# ## Next
#
# - [Deblurring](deblurring.md): two-dimensional convolutions diagonalized by the FFT.
# - [Gaussian processes](gaussian-processes.md): Toeplitz covariances and the superfast
#   factor in a likelihood.
# - [Structured layers](structured-layers.md): Hadamard, Monarch and other fast
#   transforms inside a model.
