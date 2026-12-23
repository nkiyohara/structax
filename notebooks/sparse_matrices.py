# ---
# title: Solves, log determinants and variances of a sparse matrix
# description: >-
#   Factor the sparse precision matrix of a Gaussian Markov random field once, and read
#   the posterior mean, the log determinant and every marginal variance from that one
#   factor, in JAX or on NumPy and SciPy; then switch to conjugate gradients when the
#   factor fills in.
# category: Framework integrations
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# A Gaussian Markov random field on a grid has a sparse precision matrix: each value
# interacts with its four neighbours only. With the grid Laplacian $L$ and a scale
# $\kappa^2$,
#
# $$
# Q = L + \kappa^2 I ,
# $$
#
# and with $Q$ in hand you need three things: the mean $Q^{-1}y$, the log determinant
# $\log\det Q$ for the likelihood, and the marginal variances, the diagonal of $Q^{-1}$.
# SciPy's `scipy.sparse.linalg.splu` gives a sparse LU factor, so the log determinant
# can be read from the diagonal of $U$, and the variances from $n$ solves, one per
# column. SciPy has no sparse Cholesky and no selected inversion.
#
# Structax factors $Q$ once by sparse Cholesky, after an approximate minimum degree
# ordering that limits fill-in, and answers the solve, the log determinant and all the
# variances from that one factor. The variances come from the *selected inverse*, which
# computes the entries of $Q^{-1}$ on the pattern of the factor and no others, in one
# pass (Erisman and Tinney, 1975; Lin et al., 2011). On a fine grid the factor itself
# fills in, and the last section switches to conjugate gradients, which only multiply
# by $Q$.
#
# The notebook runs on a CPU. A GPU is optional, for larger grids.
#
# It uses `static_sparse` from `stx.sparsity` with a fixed pattern, or
# [`from_scipy_sparse`](../reference/interop.md#structax.interop.scipy.from_scipy_sparse);
# three queries in one `stx.compute`, written as $Q^{-1} y$, $\log\det Q$ and
# $\operatorname{diag}(Q^{-1})$; `jax.grad` of a log determinant; `analyze_sparse`
# and `stx.methods.CG`.

# %% [markdown]
# ## The precision of a field on a 20 × 20 grid
#
# The Laplacian of the grid is the Kronecker sum of two path Laplacians, built here
# with SciPy. Each row of $Q$ has at most five nonzeros, so $Q$ stores about 1% of its
# 160,000 entries.

# %%
import numpy as np
import scipy.sparse as sp

import structax as stx
from structax.sparsity import analyze_sparse, static_sparse

MATRIX_FREE = stx.Limits(max_dense_entries=0)
k = 20  # a k × k grid
path = sp.diags_array([-np.ones(k - 1), 2 * np.ones(k), -np.ones(k - 1)], offsets=[-1, 0, 1])
laplacian = sp.kronsum(path, path, format="csr").tocoo()
y = np.random.default_rng(0).standard_normal(k * k)
print(f"Q is {k * k} × {k * k} with {laplacian.nnz:,} nonzeros")

# %% [markdown]
# ## Three answers from one factor
#
# Both tabs ask for the solve, the log determinant and the diagonal of the inverse in a
# single `stx.compute`, under `stx.Limits(max_dense_entries=0)`, which forbids forming
# any dense matrix. With `Q_inv = stx.inv(Q)`, they read as the mathematics does:
# `Q_inv @ y`, `stx.logdet(Q)` and `stx.diagonal(Q_inv)`. The JAX tab also
# differentiates the log determinant in $\kappa^2$: since
# $\partial_{\kappa^2} \log\det Q = \operatorname{tr}(Q^{-1})$, the derivative must
# equal the sum of the variances.

# %% tab="JAX"
import jax

jax.config.update("jax_enable_x64", True)


def precision(kappa2):
    L = laplacian
    values = L.data + kappa2 * (L.row == L.col)
    return static_sparse(values, L.row, L.col, L.shape, stx.positive_definite)


Q = precision(0.1)
Q_inv = stx.inv(Q)
mean, logdet, variances = stx.compute(
    (Q_inv @ y, stx.logdet(Q), stx.diagonal(Q_inv)), limits=MATRIX_FREE, errors="raise"
)


# d log det Q / dκ² = tr(Q⁻¹), the sum of the variances.
@stx.compute(limits=MATRIX_FREE)
def logdet_of(kappa2):
    return stx.logdet(precision(kappa2))


derivative = jax.jit(jax.grad(logdet_of))(0.1)
print(f"log det {logdet:.4f}, sum of variances {variances.sum():.4f}")
print(f"derivative of log det in κ² {derivative:.4f}")

# %% tab="JAX" check="Checked against a dense computation"
dense = (laplacian + 0.1 * sp.eye_array(k * k)).toarray()
np.testing.assert_allclose(mean, np.linalg.solve(dense, y), rtol=1e-10)
np.testing.assert_allclose(logdet, np.linalg.slogdet(dense)[1], rtol=1e-12)
np.testing.assert_allclose(variances, np.diag(np.linalg.inv(dense)), rtol=1e-10)
np.testing.assert_allclose(derivative, np.trace(np.linalg.inv(dense)), rtol=1e-10)

# %% [markdown] tab="JAX"
# The pattern is fixed and only the values depend on $\kappa^2$, so one compiled
# function serves every $\kappa^2$: the ordering and the symbolic factorization are
# computed once, at the first call.


# %% tab="JAX"
@jax.jit
@stx.compute(limits=MATRIX_FREE)
def variances_of(kappa2):
    return stx.diagonal(stx.inv(precision(kappa2)))


scales = (0.01, 0.1, 1.0)
jax_variances = {kappa2: variances_of(kappa2) for kappa2 in scales}  # kept for the figure
for kappa2, values in jax_variances.items():
    print(f"κ² = {kappa2:<4}: variances from {values.min():.3f} to {values.max():.3f}")

# %% tab="NumPy / SciPy"
from structax.interop.scipy import from_scipy_sparse

matrix = (laplacian + 0.1 * sp.eye_array(k * k)).tocsr()

with stx.use_backend("numpy"):
    Q = from_scipy_sparse(matrix, stx.positive_definite, static_pattern=True, asarray=np.asarray)
    Q_inv = stx.inv(Q)
    queries = (Q_inv @ y, stx.logdet(Q), stx.diagonal(Q_inv))
    mean, logdet, variances = stx.compute(queries, limits=MATRIX_FREE, errors="raise")
print(f"log det {logdet:.4f}, sum of variances {variances.sum():.4f}")
print(type(variances).__name__)

# %% tab="NumPy / SciPy" check="Checked against a dense computation"
dense = matrix.toarray()
np.testing.assert_allclose(mean, np.linalg.solve(dense, y), rtol=1e-10)
np.testing.assert_allclose(logdet, np.linalg.slogdet(dense)[1], rtol=1e-12)
np.testing.assert_allclose(variances, np.diag(np.linalg.inv(dense)), rtol=1e-10)

# %% [markdown]
# `static_pattern=True` promises that the sparsity pattern is fixed, so the ordering
# and the symbolic factorization are computed once from the pattern while the values
# stay arrays: on JAX they can be traced, jitted and differentiated. On the NumPy
# backend, `asarray=np.asarray` keeps the values as NumPy arrays, and every result is a
# NumPy array.
#
# The variances show what $\kappa^2$ does. The Laplacian here has a zero boundary
# condition, so values next to the edge are pinned and vary less; far from the edge the
# field wanders more. A larger $\kappa^2$ shortens the correlation length, about
# $1/\kappa$ grid cells, and every variance shrinks towards $1/(4 + \kappa^2)$, the value
# with no neighbours at all.

# %% tags=["figure"]
# ruff: noqa: E402 - each tab imports its own library.
from svgplot import Figure, show

middle = k // 2
figure = Figure(
    "sparse-matrices-variances",
    title="Marginal variances of a 20 × 20 Gaussian Markov random field",
    subtitle="The diagonal of Q⁻¹ along the middle row of the grid, "
    "from one selected inversion per κ²",
)
panel = figure.panel(
    xlabel="column of the grid",
    ylabel="variance, diag(Q⁻¹)",
    ylim=(0, 0.9),
    legend="upper right",
)
for (kappa2, values), color in zip(jax_variances.items(), ["blue", "orange", "green"]):
    row = np.asarray(values).reshape(k, k)[middle]
    panel.line(np.arange(k), row, color=color, label=f"κ² = {kappa2}", markers=True)
show(figure)

# %% [markdown]
# ## What Structax did

# %%
import jax

from structax.interop.scipy import from_scipy_sparse

jax.config.update("jax_enable_x64", True)
matrix = laplacian + 0.1 * sp.eye_array(k * k)
Q = from_scipy_sparse(matrix, stx.positive_definite, static_pattern=True)
Q_inv = stx.inv(Q)
queries = (Q_inv @ np.ones(k * k), stx.logdet(Q), stx.diagonal(Q_inv))
print(stx.explain(queries, limits=MATRIX_FREE, names={Q: "Q"}, brief=True))

# %% [markdown]
# `sparse_cholesky` runs once, `[shared by ...]` all three queries. Its factor is a
# permutation (factor 0) times a sparse triangular matrix (factor 1). The solve is two
# sparse triangular solves, the log determinant reads the diagonal of the factor, and
# the variances come from the selected inverse on the factor's pattern. Under
# `stx.Limits(max_dense_entries=0)` nothing dense is formed.
#
# ## When the factor is too large: conjugate gradients
#
# Eliminating a node connects all its remaining neighbours, so the Cholesky factor has
# entries where $Q$ has none. A fill-reducing ordering keeps this in check, but on a
# two-dimensional grid the factor still grows faster than $Q$. `analyze_sparse`
# computes the ordering and the factor's pattern without any arithmetic, so the growth
# can be measured before anything is factored.

# %%
sizes, stored, factor = [], [], []
for side in (10, 20, 40, 60, 80, 100):
    line = sp.diags_array(
        [-np.ones(side - 1), 2 * np.ones(side), -np.ones(side - 1)], offsets=[-1, 0, 1]
    )
    grid = (sp.kronsum(line, line) + 0.1 * sp.eye_array(side * side)).tocoo()
    pattern = static_sparse(grid.data, grid.row, grid.col, grid.shape, stx.positive_definite)
    sizes.append(side * side)
    stored.append((grid.nnz + side * side) // 2)  # the lower triangle of Q
    factor.append(analyze_sparse(pattern).nnz)
for n, q, f in zip(sizes, stored, factor):
    print(f"{n:>6,} unknowns: Q {q:>7,} nonzeros, factor {f:>9,} ({f / q:4.1f} times Q)")

# %% [markdown]
# An iteration that only multiplies by $Q$ needs no factor at all. Name it, and the plan
# uses only the sparse product. On a $200 \times 200$ grid, 40,000 unknowns, conjugate
# gradients reach each tolerance in a number of iterations that grows linearly in the
# number of digits asked for.

# %%
side = 200  # 40,000 unknowns
line = sp.diags_array(
    [-np.ones(side - 1), 2 * np.ones(side), -np.ones(side - 1)], offsets=[-1, 0, 1]
)
fine = (sp.kronsum(line, line) + 0.1 * sp.eye_array(side * side)).tocsr()
Q = from_scipy_sparse(fine, stx.positive_definite)
rhs = np.random.default_rng(0).standard_normal(side * side)

cg = stx.methods.CG(rtol=1e-10, max_iterations=1000)
solution = stx.results(stx.solve(Q, rhs, method=cg), limits=MATRIX_FREE)
print(solution.status_name)

tolerances = [10.0**-e for e in range(1, 11)]
cg_iterations, cg_residuals = [], []
for rtol in tolerances:
    method = stx.methods.CG(rtol=rtol, max_iterations=1000)
    result = stx.results(stx.solve(Q, rhs, method=method), limits=MATRIX_FREE)
    cg_iterations.append(int(result.diagnostics.iterations))
    cg_residuals.append(np.linalg.norm(fine @ result.value - rhs) / np.linalg.norm(rhs))
print("iterations for rtol 1e-1 ... 1e-10:", cg_iterations)

# %% check="Checked by the residual"
residual = np.linalg.norm(fine @ solution.value - rhs) / np.linalg.norm(rhs)
assert residual < 1e-9
assert all(r <= t for r, t in zip(cg_residuals, tolerances))

# %% tags=["figure"]
from svgplot import Figure, show

figure = Figure(
    "sparse-matrices-cg",
    title="From sparse Cholesky to conjugate gradients on a grid Laplacian",
    subtitle="Left: fill-in of the Cholesky factor after the AMD ordering. "
    "Right: CG on 200 × 200, 40,000 unknowns.",
)
panel = figure.panel(
    xlabel="unknowns n",
    ylabel="stored nonzeros",
    title="Fill-in",
    xscale="log",
    yscale="log",
    legend="upper left",
    ylim=(1e2, 1e7),
)
panel.line(sizes, factor, color="orange", label="Cholesky factor", markers=True)
panel.line(sizes, stored, color="blue", label="Q, lower triangle", markers=True)
panel = figure.panel(
    xlabel="CG iterations",
    ylabel="relative residual ‖Qx − y‖ / ‖y‖",
    title="Conjugate gradients",
    yscale="log",
    ylim=(1e-11, 1),
)
panel.line(cg_iterations, cg_residuals, color="green", markers=True)
panel.reference(y=1e-10, label="rtol 1e-10")
show(figure)

# %% [markdown]
# The status is `OK` only when CG reaches the tolerance you named, measured on $Q$ as
# written; otherwise it is `NOT_CONVERGED` and the value is NaN. The iterations grow
# with the square root of the condition number of $Q$, about $8/\kappa^2$ here: a
# larger $\kappa^2$ needs fewer, a smaller one more. Variances by iteration are estimates, and the
# [operators guide](../guide/operators-and-queries.md) shows the estimators, such as
# XDiag, that Structax provides for them.
#
# ## References
#
# - Patrick R. Amestoy, Timothy A. Davis and Iain S. Duff, *An approximate minimum
#   degree ordering algorithm*, SIAM Journal on Matrix Analysis and Applications 1996.
#   [doi:10.1137/S0895479894278952](https://doi.org/10.1137/S0895479894278952)
# - A. M. Erisman and W. F. Tinney, *On computing certain elements of the inverse of a
#   sparse matrix*, Communications of the ACM 1975.
#   [doi:10.1145/360680.360704](https://doi.org/10.1145/360680.360704)
# - Lin Lin, Chao Yang, Juan C. Meza, Jianfeng Lu, Lexing Ying and Weinan E, *SelInv: an
#   algorithm for selected inversion of a sparse symmetric matrix*, ACM Transactions on
#   Mathematical Software 2011.
#   [doi:10.1145/1916461.1916464](https://doi.org/10.1145/1916461.1916464)
# - Håvard Rue and Leonhard Held, *Gaussian Markov Random Fields: Theory and
#   Applications*, Chapman and Hall/CRC 2005.
#   [doi:10.1201/9780203492024](https://doi.org/10.1201/9780203492024)
# - Alan George, *Nested dissection of a regular finite element mesh*, SIAM Journal on
#   Numerical Analysis 1973. [doi:10.1137/0710032](https://doi.org/10.1137/0710032)
# - Magnus R. Hestenes and Eduard Stiefel, *Methods of conjugate gradients for solving
#   linear systems*, Journal of Research of the National Bureau of Standards 1952.
#   [doi:10.6028/jres.049.044](https://doi.org/10.6028/jres.049.044)
#
# API reference: [structured families](../reference/structures.md),
# [interoperability](../reference/interop.md), [methods](../reference/methods.md).
# Next examples: [graphs](graphs.md), heat diffusion and effective resistances on a
# sparse graph; [Poisson equation](poisson.md), sparse Cholesky, a fast transform and
# CG on one PDE.
