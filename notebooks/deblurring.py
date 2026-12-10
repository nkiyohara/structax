# ---
# title: Deblur an image with Tikhonov regularization in the Fourier basis
# description: >-
#   Undo a Gaussian blur on a 256 × 256 image: with periodic boundaries the regularized
#   normal equations are one division in the Fourier basis, and with zero boundaries
#   conjugate gradients converges in half the steps when the periodic problem
#   preconditions it.
# category: Signals, tensors and randomized methods
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# A camera that is out of focus replaces each pixel by a weighted average of its
# neighbours. On an $n \times n$ image that average is a linear map $H$, a
# two-dimensional convolution with the blur kernel, and the recorded image is
# $y = Hx + e$ for the sharp image $x$ and sensor noise $e$. Undoing the blur means
# solving for $x$, but $H$ nearly erases fine detail: it multiplies each spatial
# frequency by the kernel's Fourier transform $\hat h$, which for a Gaussian blur
# falls below the noise level within a few dozen frequencies. Dividing by it would
# amplify the noise without bound.
#
# Tikhonov regularization asks for an $x$ that explains the data and stays small,
#
# $$
# \min_x\ \lVert Hx - y \rVert^2 + \lambda \lVert x \rVert^2
# \quad\Longleftrightarrow\quad
# (H^\mathsf{H} H + \lambda I)\, x = H^\mathsf{H} y .
# $$
#
# The matrix on the left has $N = n^2 = 65{,}536$ rows, so it has more than four
# billion entries, and none of them is ever needed. In the Fourier basis the
# regularized inverse is a filter: each frequency is multiplied by
# $\overline{\hat h} / (\lvert \hat h \rvert^2 + \lambda)$, which inverts the blur
# where $\lvert \hat h \rvert^2 \gg \lambda$ and switches off where the blur has left
# only noise. You will see the restored profile of an image, the filter that produced
# it, and what changes when the boundary is not periodic.
#
# **Hardware:** CPU. A GPU is optional, for larger grids or higher dimensions.
#
# **You'll use:** `stx.structures.convolution` with periodic and `"same"` boundaries
# ([Structures](../reference/structures.md)), operator algebra such as
# `stx.inv(H.H @ H + lam * stx.identity(N)) @ H.H @ y`
# ([Operators](../reference/operators.md)), `@stx.compute` and its plan
# ([Planning and limits](../guide/planning-and-limits.md)), and `stx.solve` with
# `stx.CG` and a structured preconditioner, read through `stx.results`
# ([Methods](../reference/methods.md), [Queries](../reference/queries.md)).

# %%
import jax
import jax.numpy as jnp
import numpy as np
from scipy import ndimage, signal

import structax as stx

jax.config.update("jax_enable_x64", True)
no_dense = stx.Limits(max_dense_entries=0)  # never form an N × N matrix

# %% [markdown]
# ## A blurred, noisy test image
#
# The test image is a bright rectangle and a smooth Gaussian bump on a dark
# background, $256 \times 256$ pixels. The blur is a separable $15 \times 15$ Gaussian
# kernel, applied with periodic wrap-around, and the noise has standard deviation
# $10^{-3}$, about a thousandth of the brightest pixel.

# %%
n = 256
N = n * n
i, j = np.mgrid[:n, :n] / n
image = ((abs(i - 0.35) < 0.15) & (abs(j - 0.4) < 0.2)) + np.exp(
    -((i - 0.7) ** 2 + (j - 0.65) ** 2) / 0.01
)
g = np.exp(-(np.arange(-7, 8) ** 2) / 8)
kernel = np.outer(g, g) / np.outer(g, g).sum()
noise = 1e-3 * np.random.default_rng(0).standard_normal((n, n))
y = ndimage.convolve(image, kernel, mode="wrap") + noise
print("image", image.shape, "| kernel", kernel.shape, "| unknowns", N)

# %% [markdown]
# ## Periodic boundaries: one division in the Fourier basis
#
# `stx.structures.convolution(kernel, (n, n))` is the periodic two-dimensional
# convolution, a block-circulant matrix with circulant blocks. Every such matrix is
# diagonalized by the two-dimensional discrete Fourier transform $F$, and so are its
# adjoint and the identity. The restoration is written exactly as the equation above,
# $x = (H^\mathsf{H} H + \lambda I)^{-1} H^\mathsf{H} y$, and the planner recognizes
# the shared basis. `deblur` takes $\lambda$ as an array, so `jax.jit` compiles the plan
# once for every value.

# %%
H = stx.structures.convolution(jnp.asarray(kernel), (n, n))


def normal_operator(lam):
    return H.H @ H + lam * stx.identity(N)


@stx.compute(limits=no_dense)
def restore(y, lam):
    return stx.inv(normal_operator(lam)) @ H.H @ y.ravel()


deblur = jax.jit(restore)
lam = 1e-3
restoration = deblur(jnp.asarray(y), jnp.asarray(lam))
x = restoration.real  # the FFT plan works in complex arithmetic
print("imaginary part below 1e-12:", bool(abs(restoration.imag).max() < 1e-12))
print(restore.plan(jnp.asarray(y), jnp.asarray(lam)).explain(brief=True))

# %% [markdown]
# **What Structax did.** The explanation calls the whole product $K$. Its first steps
# apply $H^\mathsf{H}$ through its own Fourier factorization: a two-dimensional FFT
# (`apply_kron`, one transform per axis), the diagonal of kernel coefficients
# (`apply_leaf`) and the inverse FFT. For the inverse, `factor_shared_unitary_basis`
# found that $H^\mathsf{H}$, $H$ and $\lambda I$ share the basis $F$, and merged their
# eigenvalues into one diagonal,
# $H^\mathsf{H} H + \lambda I = F^\mathsf{H} (\lvert \hat h \rvert^2 + \lambda) F$. The
# solve is a forward FFT, a division and an inverse FFT: $O(N \log N)$ work, and
# nothing of size $N \times N$ is formed. Under `Limits(max_dense_entries=0)` nothing
# could be.

# %% check="The same by hand, with NumPy's FFT"
padded = np.zeros((n, n))
padded[:15, :15] = kernel
h_hat = np.fft.fft2(np.roll(padded, (-7, -7), axis=(0, 1)))
expected = np.fft.ifft2(np.conj(h_hat) * np.fft.fft2(y) / (abs(h_hat) ** 2 + lam)).real
print(
    "matches the textbook Tikhonov filter to 1e-10:", bool(abs(x - expected.ravel()).max() < 1e-10)
)

# %% [markdown]
# ## How much to regularize
#
# A small $\lambda$ trusts frequencies the blur has buried in noise; a large one blurs
# the restoration itself. Since $\lambda$ is a runtime argument, `jax.vmap` maps the
# compiled solve over a grid of values, and the known test image scores each
# restoration by its relative error.

# %%
lams = jnp.geomspace(1e-6, 1e-1, 11)
restorations = jax.jit(jax.vmap(restore, in_axes=(None, 0)))(jnp.asarray(y), lams).real
errors = np.linalg.norm(np.asarray(restorations) - image.ravel(), axis=1)
errors /= np.linalg.norm(image)
print(f"relative error of the data: {np.linalg.norm(y - image) / np.linalg.norm(image):.2f}")
for value, error in zip(np.asarray(lams)[::2], errors[::2]):
    print(f"λ = {value:.0e}: relative error {error:.2f}")
print(f"best λ on the grid: {float(lams[np.argmin(errors)]):.0e}")

# %% [markdown]
# The profile below runs along the main diagonal of the image, from the top-left
# corner to the bottom-right, crossing first the rectangle and then the bump. The
# blur rounds the edges of the rectangle and lowers the bump; the restoration with
# $\lambda = 10^{-3}$ sharpens the edges again, at the price of a small ripple, the
# Gibbs-like trace of the frequencies it had to switch off. The right panel shows why:
# the filter $\lvert \hat h \rvert^2 / (\lvert \hat h \rvert^2 + \lambda)$ is close to
# one while the blur keeps a frequency above $\lambda$, and drops to zero after.

# %% tags=["figure"]
from svgplot import Figure, show  # noqa: E402

diagonal = np.arange(n) / n
restored = np.asarray(x).reshape(n, n)
frequencies = np.arange(n // 2 + 1)
blur_power = abs(h_hat[: n // 2 + 1, 0]) ** 2
figure = Figure(
    "deblurring-restoration",
    title="Tikhonov deblurring is a filter in the Fourier basis",
    subtitle=f"{n} × {n} image, 15 × 15 Gaussian blur, noise 10⁻³, λ = 10⁻³",
    width=900,
)
panel = figure.panel(
    xlabel="position along the diagonal",
    ylabel="intensity",
    ylim=(-0.25, 1.75),
    legend="upper right",
)
panel.line(diagonal, np.diagonal(y), color="muted", label="blurred and noisy", thin=True)
panel.line(diagonal, np.diagonal(image), color="fg", label="true image", dashed=True, thin=True)
panel.line(diagonal, np.diagonal(restored), color="blue", label="restored")
panel = figure.panel(
    xlabel="frequency along one axis",
    ylabel="gain",
    yscale="log",
    xlim=(0, n // 2),
    ylim=(1e-14, 10),
    legend="lower left",
)
panel.line(frequencies, blur_power, color="orange", label="blur |ĥ|²")
panel.line(
    frequencies, blur_power / (blur_power + lam), color="blue", label="filter |ĥ|²/(|ĥ|² + λ)"
)
panel.reference(y=lam, label="λ")
show(figure)

# %% [markdown]
# ## Zero boundaries: conjugate gradients, preconditioned by the periodic problem
#
# A real camera does not wrap around. With `boundary="same"` the blur pads the image
# with zeros and keeps the central $n \times n$ part, as
# `scipy.signal.convolve(..., mode="same")` does. The normal operator is then no
# longer diagonal in the Fourier basis, so there is no one-division solve. It differs
# from the periodic operator only in a band of seven pixels along the edges, though,
# which makes the periodic operator an excellent preconditioner: conjugate gradients
# then has to correct only for the edges.
#
# Each CG iteration applies $A = H^\mathsf{H} H + \lambda I$ as written, by FFTs, and
# solves with the preconditioner through the periodic plan above. The stopping
# tolerance is a compile-time setting, so the sweep below compiles one solve per
# tolerance and records how many iterations each method needs to reach it.

# %%
y_same = signal.convolve(image, kernel, mode="same") + noise
H_same = stx.structures.convolution(jnp.asarray(kernel), (n, n), boundary="same")
A = H_same.H @ H_same + lam * stx.identity(N)
periodic = stx.assume(normal_operator(lam), stx.positive_definite)


def cg_solver(rtol, preconditioner):
    method = stx.CG(rtol=rtol, max_iterations=2000, preconditioner=preconditioner)

    @jax.jit
    def solve(y):
        rhs = stx.compute(H_same.H @ y.ravel(), limits=no_dense)
        # The iteration count and the residual are the point here: keep the diagnostics.
        return stx.results(stx.solve(A, rhs, method=method), limits=no_dense)

    return solve


tolerances = 10.0 ** -np.arange(1, 11)
history = {"plain": [], "preconditioned": []}
statuses = set()
for rtol in tolerances:
    for name, preconditioner in (("plain", None), ("preconditioned", periodic)):
        result = cg_solver(rtol, preconditioner)(jnp.asarray(y_same))
        diagnostics = result.diagnostics
        relative = float(diagnostics.residual_norm / diagnostics.rhs_norm)
        history[name].append((int(diagnostics.iterations), relative))
        statuses.add(result.status_name)

solution = np.asarray(result.value.real)  # preconditioned, rtol = 1e-10
counts = {name: [steps for steps, _ in runs] for name, runs in history.items()}
print("every solve:", ", ".join(sorted(statuses)))
print("preconditioning needs fewer than half the iterations at rtol = 1e-10:", end=" ")
print(counts["preconditioned"][-1] < counts["plain"][-1] / 2)

# %% [markdown]
# **What Structax did.** Every CG iteration applied two zero-padded convolutions and a
# scaled identity, all by FFT, and the preconditioned iteration also solved the
# periodic problem by one division in the Fourier basis. The plan never formed $A$.
# The exact iteration counts vary with floating-point rounding across platforms, so
# only their comparison is printed.


# %% check="Checked with SciPy's convolution"
def blur(picture):
    return signal.convolve(picture, kernel, mode="same")


solution = solution.reshape(n, n)
residual = blur(blur(solution)) + lam * solution - blur(y_same)
rhs = stx.compute(H_same.H @ jnp.asarray(y_same.ravel())).real
print("Hᴴ y matches SciPy to 1e-12:", bool(abs(rhs - blur(y_same).ravel()).max() < 1e-12))
print(
    "normal-equation residual below 1e-9 ‖Hᴴ y‖:",
    bool(np.linalg.norm(residual) <= 1e-9 * np.linalg.norm(blur(y_same))),
)

# %% [markdown]
# Each point below is one solve: how many iterations it took, and the relative
# residual it reached. Without a preconditioner CG fights the condition number
# $\kappa \approx 1/\lambda = 10^3$ of the whole operator. With the periodic
# preconditioner the effective operator is the identity plus a correction confined to
# the edges, and the first few iterations already remove most of the residual.

# %% tags=["figure"]
figure = Figure(
    "deblurring-cg",
    title="Conjugate gradients with zero boundaries, with and without preconditioning",
    subtitle=f"{n} × {n} image, λ = 10⁻³; one solve per tolerance from 10⁻¹ to 10⁻¹⁰",
)
panel = figure.panel(
    xlabel="CG iterations",
    ylabel="relative residual",
    yscale="log",
    ylim=(1e-11, 1),
    legend="upper right",
)
for name, color in (("plain", "orange"), ("preconditioned", "blue")):
    steps = [0] + [steps for steps, _ in history[name]]
    residuals = [1.0] + [relative for _, relative in history[name]]
    panel.line(steps, residuals, color=color, label=name, markers=True)
show(figure)

# %% [markdown]
# ## References
#
# - A. N. Tikhonov, *Solution of incorrectly formulated problems and the
#   regularization method*, Soviet Math. Dokl. 4 (1963).
# - P. C. Hansen, J. G. Nagy and D. P. O'Leary, *Deblurring Images: Matrices,
#   Spectra, and Filtering*, SIAM (2006).
#   [doi:10.1137/1.9780898718874](https://doi.org/10.1137/1.9780898718874)
# - M. R. Hestenes and E. Stiefel, *Methods of conjugate gradients for solving linear
#   systems*, J. Res. Natl. Bur. Stand. 49 (1952).
# - G. Strang, *A proposal for Toeplitz matrix calculations*, Stud. Appl. Math. 74
#   (1986).
# - T. F. Chan, *An optimal circulant preconditioner for Toeplitz systems*, SIAM J.
#   Sci. Stat. Comput. 9 (1988). [doi:10.1137/0909051](https://doi.org/10.1137/0909051)
# - R. H. Chan and M. K. Ng, *Conjugate gradient methods for Toeplitz systems*, SIAM
#   Rev. 38 (1996). [doi:10.1137/S0036144594276474](https://doi.org/10.1137/S0036144594276474)
#
# ## Next
#
# - [Signals](signals.md): Toeplitz and Hankel operators from Fourier sums.
# - [Poisson equation](poisson.md): another operator diagonalized by a fast transform.
# - [Planning and limits](../guide/planning-and-limits.md): named methods such as
#   `stx.CG`, and what `Limits(max_dense_entries=0)` forbids.
