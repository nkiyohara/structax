# ---
# title: Poisson's equation with fast sine transforms
# description: >-
#   Solve the five-point Poisson problem on a 255 × 255 grid with a few fast sine
#   transforms, watch the discretization converge at second order, see why conjugate
#   gradients needs ever more iterations as the grid is refined, and compare what the
#   planner can do when the same operator is stored as a band or a sparse pattern.
# category: Differential equations and dynamical systems
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# Hold the edges of a square metal plate at temperature zero and inject heat inside it
# at a rate $f(x, y)$. Once the temperature $u$ stops changing, heat flowing out of
# every small patch balances the heat put in, which is Poisson's equation
#
# $$
# -\Delta u = f \quad \text{on } (0, 1)^2, \qquad u = 0 \text{ on the boundary}.
# $$
#
# On an $n \times n$ grid of interior points with spacing $h = 1/(n + 1)$, the
# five-point stencil replaces $-\Delta u$ at a point by four times its value minus its
# four neighbours, divided by $h^2$. One row of the matrix per grid point, the whole
# system is
#
# $$
# K u = f, \qquad
# K = T \otimes I + I \otimes T, \qquad
# T = \frac{1}{h^2}\operatorname{tridiag}(-1, 2, -1),
# $$
#
# a Kronecker sum: $T$ differences along one axis, and $I$ leaves the other alone.
# $K$ has $n^2$ rows, so a $255 \times 255$ grid already has $65{,}025$ unknowns and
# $4.2 \times 10^9$ matrix entries. The structure that makes it cheap is that every
# $T$ is diagonalized by the same discrete sine transform: its eigenvectors are the
# vibration modes $\sin(k\pi x)$ of a string with fixed ends. In that basis $K$ is
# diagonal, and solving is a transform, a division and an inverse transform.
#
# This notebook lets Structax find that route, checks it against SciPy's sine
# transform, measures the discretization error as the grid is refined, compares it
# with conjugate gradients on the same matrix, and shows what changes when $T$ is
# stored as a general band or a sparse pattern instead.
#
# The notebook runs on a CPU. A GPU is optional, for larger problem sizes.
#
# It uses `stx.structures.tridiagonal_toeplitz`, `stx.kron_sum`, `stx.banded`,
# `static_sparse` and `analyze_sparse` from `stx.sparsity`, `stx.inv`, `stx.logdet`
# and `stx.diagonal`, with `stx.methods.CG`, `stx.Limits` and the `@stx.compute` decorator
# ([Operators](../reference/operators.md), [Structures](../reference/structures.md),
# [Queries](../reference/queries.md), [Methods](../reference/methods.md),
# [Planning](../reference/planning.md)).

# %%
import functools

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from scipy.fft import dstn, idstn

import structax as stx
from structax.sparsity import analyze_sparse, static_sparse

jax.config.update("jax_enable_x64", True)

# %% [markdown]
# ## A heated plate as a Kronecker sum
#
# To know the right answer, pick the temperature first and work out the heat source
# that produces it, a manufactured solution:
#
# $$
# u_\star(x, y) = e^{x + y} \sin(\pi x) \sin(\pi y), \qquad
# f = -\Delta u_\star
# = e^{x+y}\bigl[(2\pi^2 - 2)\, s - 2\pi\,(\cos\pi x \sin\pi y + \sin\pi x \cos\pi y)\bigr],
# $$
#
# with $s = \sin(\pi x)\sin(\pi y)$. `stx.structures.tridiagonal_toeplitz` stores $T$ as its two
# coefficients, and `stx.kron_sum` stores $K$ as the pair of factors.


# %%
def exact(x, y):
    return np.exp(x + y) * np.sin(np.pi * x) * np.sin(np.pi * y)


def source(x, y):
    """-Δ of `exact`, worked out by hand."""
    s = np.sin(np.pi * x) * np.sin(np.pi * y)
    mixed = np.cos(np.pi * x) * np.sin(np.pi * y) + np.sin(np.pi * x) * np.cos(np.pi * y)
    return np.exp(x + y) * ((2 * np.pi**2 - 2) * s - 2 * np.pi * mixed)


def grid(n):
    x = np.arange(1, n + 1) / (n + 1)
    return np.meshgrid(x, x, indexing="ij")


def laplacian(n):
    h = 1.0 / (n + 1)
    T = stx.structures.tridiagonal_toeplitz(n, diagonal=2.0 / h**2, off_diagonal=-1.0 / h**2)
    return stx.kron_sum(T, T)


n = 255
X, Y = grid(n)
f = jnp.asarray(source(X, Y).ravel())
K = laplacian(n)
MATRIX_FREE = stx.Limits(max_dense_entries=0)
queries = stx.inv(K) @ f, stx.logdet(K)
plan = stx.plan(queries, limits=MATRIX_FREE)
print("unknowns:", K.shape[0])
print(plan.explain(brief=True))
print(plan.verified)

# %% [markdown]
# The planner recognized that both terms of the Kronecker sum are diagonalized by the same
# sine basis (`separate_eigen_axes`), so $K = (S \otimes S)\,\Lambda\,(S \otimes S)^{-1}$
# with $\Lambda$ diagonal. The solve is a transform, a division and an inverse transform,
# $O(n^2 \log n)$; the log determinant is $\sum_{ij} \log(\lambda_i + \lambda_j)$. The
# eigenvalues are all positive, which also shows that $K$ is positive definite:
# `plan.verified` reports it, so no promise was needed. `Limits(max_dense_entries=0)`
# forbade forming any matrix: the sine transforms act on the grid values, reshaped to an
# $n \times n$ array, and neither an $n \times n$ transform matrix nor the
# $n^2 \times n^2$ matrix $K$ was built.
#
# A function decorated with `@stx.compute` builds the queries and returns their
# values. Stacked under `jax.jit`, it compiles once into a single program; a new
# source of the same size reuses it.


# %%
@jax.jit
@stx.compute(limits=MATRIX_FREE)
def poisson(f):
    K = laplacian(int(round(f.shape[0] ** 0.5)))
    return stx.inv(K) @ f, stx.logdet(K)


u, logdet = poisson(f)
error = np.abs(np.asarray(u) - exact(X, Y).ravel()).max()
print(f"largest error against the exact temperature: {error:.1e}")

# %% check="The same by hand, with SciPy's DST-I"
# The type-I sine transform diagonalizes T, with eigenvalues (2 - 2 cos(kπh)) / h².
h = 1.0 / (n + 1)
eigenvalues = (2 - 2 * np.cos(np.arange(1, n + 1) * np.pi * h)) / h**2
both = eigenvalues[:, None] + eigenvalues[None, :]
expected = idstn(dstn(np.asarray(f).reshape(n, n), type=1) / both, type=1)
np.testing.assert_allclose(u, expected.ravel(), rtol=1e-10, atol=1e-15)
np.testing.assert_allclose(logdet, np.log(both).sum(), rtol=1e-12)
print("solve and log determinant match SciPy's DST-I: True")

# %% [markdown]
# ## Refining the grid
#
# The five-point stencil is second-order accurate: halving $h$ should divide the error
# by four. Solve on grids from $7 \times 7$ to $255 \times 255$; each new size is a new
# shape, so `poisson` compiles once per size.

# %%
sizes = [7, 15, 31, 63, 127, 255]
errors, midlines = [], {}
for size in sizes:
    Xs, Ys = grid(size)
    solution, _ = poisson(jnp.asarray(source(Xs, Ys).ravel()))
    temperature = np.asarray(solution).reshape(size, size)
    errors.append(np.abs(temperature - exact(Xs, Ys)).max())
    midlines[size] = Xs[:, 0], temperature[:, size // 2]  # the line y = 1/2

spacings = 1.0 / (np.array(sizes) + 1)
order = np.polyfit(np.log(spacings), np.log(errors), 1)[0]
print(f"observed order of accuracy: {order:.2f}")
print("error divides by about 4 per halving:", bool(np.all(np.diff(np.log2(errors)) < -1.9)))

# %% tags=["figure"]
from svgplot import Figure, show  # noqa: E402

figure = Figure(
    "poisson-refinement",
    title="The five-point Poisson solution converges at second order",
    subtitle="u⋆ = e^(x+y) sin(πx) sin(πy) on the unit square, solved by fast sine transforms",
)
left = figure.panel(xlabel="x", ylabel="temperature on the line y = 1/2", ylim=(0, 4.5))
fine = np.linspace(0, 1, 201)
left.line(fine, exact(fine, 0.5), color="fg", label="exact u⋆", thin=True)
left.scatter(*midlines[31], color="blue", label="n = 31", size=2.5)
left.scatter(*midlines[7], color="orange", label="n = 7", size=5)
left.legend = "upper left"
right = figure.panel(
    xlabel="grid spacing h",
    ylabel="largest error",
    xscale="log",
    yscale="log",
    xlim=(2e-3, 0.3),
    ylim=(1e-6, 1e-1),
    legend="lower right",
)
right.line(spacings, errors, color="blue", label="sine-transform solve", markers=True)
right.line(spacings, 0.5 * spacings**2, color="muted", label="∝ h²", dashed=True)
show(figure)

# %% [markdown]
# On the left, even the $7 \times 7$ grid sits close to the exact temperature: the
# error is a few percent of a degree, invisible at this scale. On the right the error
# falls by a factor of four each time $h$ halves, parallel to the dashed $h^2$ line,
# down to $3 \times 10^{-5}$ at $n = 255$. Smaller errors need finer grids, which is
# where the cost of each solve starts to matter.
#
# ## Conjugate gradients on the same matrix
#
# $K$ is symmetric positive definite, so conjugate gradients (CG) applies, using only
# products with $K$. Its convergence is governed by the condition number: the
# eigenvalues of $K$ run from about $2\pi^2$ to $8/h^2$, so
# $\kappa(K) \approx 4 / (\pi h)^2$ grows like $n^2$, and CG needs a number of
# iterations proportional to $\sqrt{\kappa} \propto n$. Each iteration sweeps the
# grid once, so CG costs $O(n^3)$ against $O(n^2 \log n)$ for the sine transforms.
#
# CG needs the promise that $K$ is positive definite, given with `stx.assume`. Run it
# to a range of tolerances: each `rtol` is a static setting, so it compiles a new
# program. The iteration count is a diagnostic, so this cell calls `stx.results`,
# which returns each answer with its status and diagnostics. The residual
# $\|f - Ku\|/\|f\|$ is measured independently, with the stencil written out in NumPy.


# %%
def stencil(u, size):
    """K u for the five-point Laplacian, written out with array shifts."""
    grid_u = np.pad(u.reshape(size, size), 1)
    neighbours = grid_u[:-2, 1:-1] + grid_u[2:, 1:-1] + grid_u[1:-1, :-2] + grid_u[1:-1, 2:]
    return ((4 * grid_u[1:-1, 1:-1] - neighbours) * (size + 1) ** 2).ravel()


@functools.partial(jax.jit, static_argnames="rtol")
def conjugate_gradients(f, rtol):
    K = stx.assume(laplacian(int(round(f.shape[0] ** 0.5))), stx.positive_definite)
    return stx.results(stx.solve(K, f, method=stx.methods.CG(rtol=rtol)), limits=MATRIX_FREE)


tolerances = [1e-2, 1e-4, 1e-6, 1e-8, 1e-10]
cg_sizes = [15, 31, 63, 127]
cg_runs, direct_residual = {}, {}
for size in cg_sizes:
    Xs, Ys = grid(size)
    rhs = source(Xs, Ys).ravel()
    runs = []
    for rtol in tolerances:
        result = conjugate_gradients(jnp.asarray(rhs), rtol)
        residual = np.linalg.norm(rhs - stencil(np.asarray(result.value), size))
        runs.append((int(result.diagnostics.iterations), residual / np.linalg.norm(rhs)))
    cg_runs[size] = runs
    direct, _ = poisson(jnp.asarray(rhs))
    direct_residual[size] = np.linalg.norm(rhs - stencil(np.asarray(direct), size))
    direct_residual[size] /= np.linalg.norm(rhs)

to_1e8 = np.array([cg_runs[size][3][0] for size in cg_sizes])
print(
    "every CG run met its tolerance:",
    all(r <= t for s in cg_sizes for (_, r), t in zip(cg_runs[s], tolerances)),
)
print(
    "iterations to 1e-8 roughly double with n:",
    bool(np.all(np.abs(to_1e8[1:] / to_1e8[:-1] - 2) < 0.3)),
)
print(f"condition number of K at n = 127: {4 / (np.pi / 128) ** 2:.1e}")
print("sine-transform residuals below 1e-11:", all(r < 1e-11 for r in direct_residual.values()))

# %% tags=["figure"]
figure = Figure(
    "poisson-cg",
    title="Conjugate gradients slows down as the grid is refined; the sine transform does not",
    subtitle="the same five-point Laplacian, solved by CG to tolerances 1e-2 … 1e-10",
)
left = figure.panel(
    xlabel="CG iterations",
    ylabel="relative residual ‖f − Ku‖ / ‖f‖",
    yscale="log",
    ylim=(1e-16, 1e6),
    legend="upper right",
)
for size, color in zip(cg_sizes, ["green", "orange", "blue", "violet"]):
    iterations, residuals = zip(*cg_runs[size])
    left.line(iterations, residuals, color=color, label=f"n = {size}", markers=True)
left.reference(y=max(direct_residual.values()), label="sine transform")
right = figure.panel(
    xlabel="grid size n",
    ylabel="CG iterations to reach 1e-8",
    xscale="log",
    yscale="log",
    xlim=(10, 200),
    ylim=(10, 1000),
    legend="upper left",
)
right.line(cg_sizes, to_1e8, color="blue", label="CG", markers=True)
slope_one = 0.7 * to_1e8[0] / cg_sizes[0] * np.array(cg_sizes)
right.line(cg_sizes, slope_one, color="muted", label="∝ n", dashed=True)
show(figure)

# %% [markdown]
# Each CG curve is a straight line on the log scale, a fixed reduction per iteration,
# and the slope halves every time $n$ doubles. On the right, the iteration count to
# reach $10^{-8}$ tracks the dashed line proportional to $n$, as $\sqrt{\kappa}$
# predicts. The sine-transform solve has no iterations to count: one pass reaches
# rounding level, below the dashed horizontal line at every size here. (That level
# itself grows like $\kappa$ times the machine precision, the accuracy any solver can
# promise for the residual of an ill-conditioned matrix.) A good preconditioner
# narrows the gap for CG. The sine-transform solve is exact up to rounding and costs
# $O(n^2 \log n)$ because the structure is declared.
#
# ## The factor stored as a general band
#
# The fast route depends on how $T$ is stored, not on its values. Stored as a general
# band, $T$ carries no promise that a sine transform diagonalizes it. An eigenbasis is
# still possible, but only after forming the $n \times n$ factor, and
# `Limits(max_dense_entries=0)` forbids that. The planner refuses, and says what would work. A
# $63 \times 63$ grid keeps the search short.

# %%
k = 63
Xk, Yk = grid(k)
f_band = jnp.asarray(source(Xk, Yk).ravel())
main, off = np.full(k, 2.0 * (k + 1) ** 2), np.full(k - 1, -1.0 * (k + 1) ** 2)
T_band = stx.banded((off, main, off), (-1, 0, 1), stx.positive_definite)
K_band = stx.kron_sum(T_band, T_band)

try:
    stx.plan(stx.inv(K_band) @ f_band, limits=MATRIX_FREE)
except stx.PlanningError as planning_error:
    print(planning_error)


@stx.compute(limits=stx.Limits(max_dense_entries=k * k))
def banded_solve(f):
    return stx.inv(K_band) @ f


u_band = banded_solve.results(f_band)
print("status with Limits(max_dense_entries=k * k):", u_band.status_name)

# %% [markdown]
# With room to form one $k \times k$ factor (`Limits(max_dense_entries=k * k)`), the
# planner forms $T$ once, takes its symmetric eigendecomposition $T = V \Lambda V^\top$
# and separates both axes with it. That costs $O(k^3)$ once. Each solve then reshapes the
# right-hand side to a $k \times k$ array, applies $V^\top$ along each axis, divides by
# the eigenvalues of $K$ and applies $V$ along each axis: four dense $k \times k$ products,
# $O(k^3)$ in all, far from the $O(k^6)$ of a dense solve. Storing $T$ with
# `stx.structures.tridiagonal_toeplitz`, as above, skips the eigendecomposition entirely.

# %% check="The same as the sine-transform solve"
u_sine, _ = poisson(f_band)
np.testing.assert_allclose(banded_solve(f_band), u_sine, rtol=1e-9, atol=1e-12)
print("banded eigenbasis solve matches the sine-transform solve: True")

# %% [markdown]
# ## The operator stored as a sparse pattern
#
# As a coordinate sparse matrix, the same operator is factored by sparse Cholesky
# after a fill-reducing ordering. The pattern is static and the values are traced, so
# the whole computation compiles under `jax.jit`, and one factor serves the solve, the
# log determinant and the diagonal of the inverse. A $30 \times 30$ grid keeps the
# dense check cheap.

# %%
m = 30
T_sparse = sp.diags_array([-np.ones(m - 1), 2 * np.ones(m), -np.ones(m - 1)], offsets=[-1, 0, 1])
L = (sp.kron(T_sparse, sp.eye(m)) + sp.kron(sp.eye(m), T_sparse)).tocoo()
g = jnp.asarray(np.random.default_rng(0).standard_normal(m * m))


def sparse_laplacian(values, ordering="nested_dissection"):
    return static_sparse(values, L.row, L.col, L.shape, stx.positive_definite, ordering=ordering)


for ordering in ("natural", "amd", "nested_dissection"):
    print(
        f"{ordering:>17}: factor nonzeros",
        analyze_sparse(sparse_laplacian(L.data, ordering)).nnz,
    )


@jax.jit
@stx.compute(limits=MATRIX_FREE)
def sparse_queries(values):
    K = sparse_laplacian(values)
    K_inv = stx.inv(K)
    return K_inv @ g, stx.logdet(K), stx.diagonal(K_inv)


u_sparse, logdet_sparse, variances = sparse_queries(jnp.asarray(L.data))
print("solve, log determinant and variances:", u_sparse.shape, logdet_sparse.shape, variances.shape)

# %% [markdown]
# The orderings trade fill-in: the natural row-by-row order
# fills the whole band of the factor, while nested dissection, which splits the grid
# by separators recursively, keeps the factor about 2.6 times sparser. One sparse
# Cholesky factor answers the solve and the log determinant, and selected inversion
# reads the diagonal of $K^{-1}$ off the factor's pattern. Because only the values are
# traced, a new set of values reuses the compiled program.

# %% check="Checked against a dense computation"
dense = L.toarray()
np.testing.assert_allclose(u_sparse, np.linalg.solve(dense, g), rtol=1e-10, atol=1e-13)
np.testing.assert_allclose(logdet_sparse, np.linalg.slogdet(dense)[1], rtol=1e-12)
np.testing.assert_allclose(variances, np.diag(np.linalg.inv(dense)), rtol=1e-10)
print("solve, log determinant and diagonal of the inverse match NumPy: True")

# %% [markdown]
# ## References
#
# - B. L. Buzbee, G. H. Golub and C. W. Nielson, *On direct methods for solving
#   Poisson's equations*, SIAM J. Numer. Anal. 7 (1970).
#   [doi:10.1137/0707049](https://doi.org/10.1137/0707049)
# - R. J. LeVeque, *Finite Difference Methods for Ordinary and Partial Differential
#   Equations*, SIAM (2007).
#   [doi:10.1137/1.9780898717839](https://doi.org/10.1137/1.9780898717839)
# - M. R. Hestenes and E. Stiefel, *Methods of conjugate gradients for solving linear
#   systems*, J. Res. Natl. Bur. Stand. 49 (1952).
#   [doi:10.6028/jres.049.044](https://doi.org/10.6028/jres.049.044)
# - A. George, *Nested dissection of a regular finite element mesh*, SIAM J. Numer.
#   Anal. 10 (1973). [doi:10.1137/0710032](https://doi.org/10.1137/0710032)
# - P. R. Amestoy, T. A. Davis and I. S. Duff, *An approximate minimum degree ordering
#   algorithm*, SIAM J. Matrix Anal. Appl. 17 (1996).
#   [doi:10.1137/S0895479894278952](https://doi.org/10.1137/S0895479894278952)
#
# ## Next
#
# - [Tensor trains](tensor-trains.md): the same Laplacian in ten dimensions.
# - [Sparse matrices](sparse-matrices.md): sparse Cholesky and orderings in more depth.
# - [Planning and limits](../guide/planning-and-limits.md): reading a planning error.
