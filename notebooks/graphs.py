# ---
# title: Diffusion, resistances and spectral counts on a graph
# description: >-
#   Spread heat over a 10,000-node small-world graph with matrix-free Lanczos, read
#   effective resistances off a sparse Cholesky factor by selected inversion, and
#   count Laplacian eigenvalues below any threshold from the inertia of one sparse
#   LDLᵀ factorization, all compiled once with jax.jit and checked against SciPy.
# category: Differential equations and dynamical systems
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# A graph with edge weights $w_{ij}$ has the Laplacian $L = D - W$, where $W$ holds the
# weights and $D$ the weighted degrees on its diagonal. Applied to a vector of values
# on the nodes,
#
# $$
# (Lx)_i = \sum_j w_{ij}\,(x_i - x_j),
# $$
#
# it measures how much each node differs from its neighbours. That makes $L$ the
# graph's version of $-\Delta$: heat flows along edges at a rate set by the weights,
# and three natural questions about the graph are matrix functions of $L$:
#
# $$
# u(t) = e^{-tL} b, \qquad
# R_{ij} = \Sigma_{ii} + \Sigma_{jj} - 2\Sigma_{ij}
# \ \text{ with } \Sigma = (L + \delta I)^{-1}, \qquad
# \#\{\lambda(L) < \sigma\}.
# $$
#
# The first is heat diffusing from a source for time $t$, and needs only products with
# $L$, so Lanczos computes it matrix-free. The second is the effective resistance of
# the graph as an electrical network, and needs a few entries of an inverse, which a
# sparse Cholesky factor gives by selected inversion. The third counts the slow modes
# of diffusion, and needs only the signs of a sparse $LDL^\top$ factor of
# $L - \sigma I$.
#
# All three sections use a square grid with a few random long-range shortcuts, a
# small-world network. The shortcuts are a small fraction of the edges, but the
# figures show how much they change: heat reaches the far side of the grid at once,
# and the slowest modes of diffusion speed up.
#
# The notebook runs on a CPU. A GPU is optional, for larger problem sizes.
#
# It uses `stx.sparsity.static_sparse`, `stx.expm` with
# `stx.methods.LanczosFunction`, `stx.sparsity.selected_inverse_entries`, `stx.linalg.inertia`, and
# `stx.results` where a status is read
# ([Operators](../reference/operators.md), [Structures](../reference/structures.md),
# [Queries](../reference/queries.md), [Methods](../reference/methods.md)).

# %%
import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply

import structax as stx

jax.config.update("jax_enable_x64", True)


def small_world(w, shortcuts, rng, weights=None):
    """The edges (i < j) of a w × w grid with `shortcuts` random extra edges, and the
    graph Laplacian with unit weights or `weights(count)`."""
    n = w * w
    path = sp.diags_array([np.ones(w - 1)], offsets=[1], shape=(w, w))
    grid = sp.kron(sp.eye(w), path) + sp.kron(path, sp.eye(w))
    extra = sp.coo_array((np.ones(shortcuts), rng.integers(0, n, (2, shortcuts))), (n, n))
    edges = sp.triu(grid + extra + (grid + extra).T, 1).tocoo()
    i, j = edges.row, edges.col
    values = np.ones(i.size) if weights is None else weights(i.size)
    adjacency = sp.coo_array((values, (i, j)), (n, n))
    adjacency = adjacency + adjacency.T
    laplacian = (sp.diags_array(adjacency.sum(axis=1)) - adjacency).tocoo()
    return i, j, values, laplacian


# %% [markdown]
# ## Heat diffusion with Lanczos
#
# On a $100 \times 100$ grid with 400 shortcuts, $L$ has $10{,}000$ rows. Put a unit of
# heat on the centre node and let it diffuse: $u(t) = e^{-tL}b$. Lanczos builds an
# orthonormal Krylov basis from products with $L$, at most 60 of them, and evaluates
# the exponential of the small tridiagonal projection, stopping early once its
# estimate meets `rtol`. The sparsity pattern is fixed and the values and $t$ are
# traced, so `jax.jit` compiles the whole computation once per graph.

# %%
w = 100
n = w * w
graphs = {
    "400 shortcuts": small_world(w, 400, np.random.default_rng(0))[3],
    "plain grid": small_world(w, 0, np.random.default_rng(0))[3],
}
b = np.zeros(n)
b[n // 2 + w // 2] = 1.0  # row 50, column 50
lanczos = stx.methods.LanczosFunction(num_steps=60, rtol=1e-10)
no_dense = stx.Limits(max_dense_entries=0)  # never form an n × n matrix


def heat_flow(laplacian):
    @jax.jit
    @stx.compute(limits=no_dense)
    def flow(values, t):
        L = stx.sparsity.static_sparse(
            values, laplacian.row, laplacian.col, (n, n), stx.positive_semidefinite
        )
        return stx.apply(stx.expm(-t * L), jnp.asarray(b), method=lanczos)  # e^{-tL} b

    return flow


L = stx.sparsity.static_sparse(
    graphs["400 shortcuts"].data,
    graphs["400 shortcuts"].row,
    graphs["400 shortcuts"].col,
    (n, n),
    stx.positive_semidefinite,
)
print(stx.explain(stx.apply(stx.expm(-2.0 * L), jnp.asarray(b), method=lanczos), brief=True))

times = [0.5, 2.0, 8.0]
profiles, heat = {}, {}
for name, laplacian in graphs.items():
    flow = heat_flow(laplacian)
    for t in times:
        heat[name, t] = np.asarray(flow(jnp.asarray(laplacian.data), jnp.asarray(t)))
        profiles[name, t] = heat[name, t].reshape(w, w)[w // 2]  # the row through the source

print("heat is conserved:", all(abs(u.sum() - 1) < 1e-10 for u in heat.values()))
far = {name: heat[name, 2.0].reshape(w, w)[w // 2, 0] for name in graphs}
print(f"heat at the left edge after t = 2: {far['400 shortcuts']:.0e} with shortcuts")
print("  and below 1e-20 on the plain grid:", bool(far["plain grid"] < 1e-20))

# %% [markdown]
# `apply_function_lanczos` runs the Lanczos recurrence on the
# scaled operator $-tL$, one pass over the nonzeros of $L$ per step, and nothing of
# size $n \times n$ is formed. The heat sums to one at every time: $L$ has zero row
# sums, so $e^{-tL}$ conserves the total.

# %% check="Checked against SciPy's expm_multiply"
for name, laplacian in graphs.items():
    expected = expm_multiply(-2.0 * laplacian.tocsc(), b)
    np.testing.assert_allclose(heat[name, 2.0], expected, atol=1e-12)
print("Lanczos heat at t = 2 matches SciPy on both graphs: True")

# %% tags=["figure"]
from svgplot import Figure, show  # noqa: E402

figure = Figure(
    "graphs-heat",
    title="Shortcuts carry heat across the grid at once",
    subtitle="e^(−tL) b on a 100 × 100 grid, unit heat at the centre; the row through the source",
)
columns = np.arange(w)
for name in graphs:
    panel = figure.panel(
        title=name,
        xlabel="column of the grid",
        ylabel="heat (log scale)" if name == "400 shortcuts" else "",
        yscale="log",
        ylim=(1e-16, 1e4),
        xlim=(0, w - 1),
        legend="upper left",
    )
    for t, color in zip(times, ["orange", "blue", "violet"]):
        label = f"t = {t:g}" if name == "plain grid" else None
        panel.line(columns, np.maximum(profiles[name, t], 1e-30), color=color, label=label)
show(figure)

# %% [markdown]
# On the plain grid (right), heat creeps outwards: each profile is a Gaussian-like
# peak, a parabola on the log scale, and at $t = 2$ the far edge holds less than
# $10^{-20}$ of the heat. With shortcuts (left), heat turns up far from the source
# almost at once: a shortcut near the source carries it to a distant node, which then
# spreads it locally, giving the bumps away from the centre. At $t = 2$ the left edge
# already holds a millionth of the heat, and by $t = 8$ the small-world profile varies
# by only a few decades across the whole row, while the plain grid is still a narrow
# peak.
#
# ## Effective resistances by selected inversion
#
# Treat each edge as a resistor of conductance $w_{ij}$. Inject one unit of current at
# $i$ and draw it out at $j$: the voltage between them is the effective resistance
# $R_{ij}$. An edge with many parallel routes around it has a resistance well below
# its own $1/w_{ij}$, while a lone bridge has exactly $1/w_{ij}$. With the precision
# $Q = L + \delta I$, which grounds every node weakly through $\delta$, the resistance
# is $\Sigma_{ii} + \Sigma_{jj} - 2\Sigma_{ij}$ with $\Sigma = Q^{-1}$.
#
# Every edge lies in the pattern of the Cholesky factor, so the Takahashi recursion
# reads these entries off the factor without forming $\Sigma$. A $40 \times 40$ grid
# with 40 shortcuts and random weights keeps the dense check cheap.

# %%
w_small, delta = 40, 1e-2
n_small = w_small * w_small
rng = np.random.default_rng(0)
i, j, weights, laplacian = small_world(
    w_small, 40, rng, weights=lambda count: rng.uniform(0.5, 2.0, count)
)
precision = (laplacian + delta * sp.eye(n_small)).tocoo()
rows, cols = np.concatenate([i, j, i]), np.concatenate([i, j, j])


@jax.jit
def resistances(values):
    Q = stx.sparsity.static_sparse(
        values, precision.row, precision.col, (n_small, n_small), stx.positive_definite
    )
    # Q⁻¹ at the pairs (i, i), (j, j) and (i, j), with the status kept.
    entries = stx.results(stx.sparsity.selected_inverse_entries(Q, rows, cols), limits=no_dense)
    ii, jj, ij = jnp.split(entries.value, 3)
    return ii + jj - 2 * ij, entries.status


r, status = resistances(jnp.asarray(precision.data))
on_grid = (j - i == w_small) | ((j - i == 1) & (j % w_small != 0))
print(f"{i.size} edges, of which {np.sum(~on_grid)} are shortcuts")
print(f"w·R on grid edges: mean {np.mean(weights[on_grid] * r[on_grid]):.2f}")
print(f"w·R on shortcuts:  mean {np.mean(weights[~on_grid] * r[~on_grid]):.2f}")

# %% [markdown]
# The plan computes one sparse Cholesky factor of $Q$ after a fill-reducing ordering, then
# runs the Takahashi recursion over the factor's pattern, which contains every requested
# $(i, j)$. The storage is proportional to the factor's nonzeros, and the work grows with
# the sum of the squares of its column counts: far less than forming the dense
# $n \times n$ inverse. `stx.results` keeps the status next to the value, as an array, so
# it can leave `jax.jit` and be checked below.
#
# The two means read as fractions of each edge's own resistance $1/w$. A grid edge
# carries half of the current between its ends, the rest going around through
# neighbouring squares: on an infinite square lattice with unit resistors every edge
# has resistance exactly $1/2$, and the random weights average out to the same. A
# shortcut joins two distant nodes, yet carries only a little more. In two
# dimensions the resistance between far-apart nodes grows only like the logarithm of
# their distance, because current spreads over ever more parallel paths, so even a
# long detour competes with the direct wire.

# %% check="Checked against a dense inverse"
covariance = np.linalg.inv(precision.toarray())
assert int(status) == stx.Status.OK
expected = covariance[i, i] + covariance[j, j] - 2 * covariance[i, j]
np.testing.assert_allclose(r, expected, rtol=1e-10)
print("resistances match the dense inverse: True")

# %% [markdown]
# ## Counting eigenvalues with the inertia
#
# The eigenvalues of $L$ are the decay rates of the patterns heat can form: an
# eigenvector with eigenvalue $\lambda$ fades like $e^{-\lambda t}$. The smallest,
# $\lambda_1 = 0$, is the uniform state; the next, the spectral gap $\lambda_2$, sets
# how long the slowest pattern lingers. Counting the eigenvalues below $\sigma$
# counts the patterns that survive past time $1/\sigma$.
#
# `stx.linalg.inertia` returns the numbers of positive, negative and zero eigenvalues of a
# Hermitian operator from the signs of the diagonal factor of a sparse $LDL^\top$
# factorization; by Sylvester's law of inertia these are the signs of the
# eigenvalues. For $L - \sigma I$, the negative count is the number of eigenvalues of
# $L$ below $\sigma$, with no eigenvalue computed. Only the diagonal values depend on
# $\sigma$, which is a traced argument: a new shift of the same type reuses the compiled
# program.

# %%
rng = np.random.default_rng(0)
spectra = {
    "40 shortcuts": small_world(w_small, 40, rng)[3],
    "plain grid": small_world(w_small, 0, rng)[3],
}


def eigenvalue_counter(laplacian):
    on_diagonal = jnp.asarray(laplacian.row == laplacian.col)

    @jax.jit
    def count_below(sigma):
        values = jnp.asarray(laplacian.data) - sigma * on_diagonal
        K = stx.sparsity.static_sparse(
            values, laplacian.row, laplacian.col, (n_small, n_small), stx.hermitian
        )
        counts = stx.results(stx.linalg.inertia(K), limits=no_dense)
        return counts.value, counts.status

    return count_below


shifts = np.geomspace(0.004, 0.98, 40)
counting, gaps, dense_eigenvalues = {}, {}, {}
for name, laplacian in spectra.items():
    count_below = eigenvalue_counter(laplacian)
    results = [count_below(sigma) for sigma in shifts]
    assert all(int(status) == stx.Status.OK for _, status in results)
    counting[name] = np.array([int(counts[1]) for counts, _ in results])
    # Bisection on the count brackets the spectral gap λ₂ with the same program.
    low, high = 1e-6, 1.0
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (low, middle) if int(count_below(middle)[0][1]) >= 2 else (middle, high)
    gaps[name] = (low + high) / 2
    dense_eigenvalues[name] = np.linalg.eigvalsh(laplacian.toarray())

for name in spectra:
    below = f"{counting[name][-1]} eigenvalues below {shifts[-1]:g}"
    print(f"{name:>13}: {below}, spectral gap {gaps[name]:.4f}")
ratio = gaps["40 shortcuts"] / gaps["plain grid"]
print(f"40 shortcuts raise the spectral gap {ratio:.1f}-fold")

# %% [markdown]
# For each shift the plan computes one sparse $LDL^\top$ factorization of the indefinite
# matrix $L - \sigma I$ and counts the signs on the diagonal of $D$. Bisection on that
# count is the standard way to locate eigenvalues of a large sparse matrix in an interval
# without computing any of them. Here 40 halvings narrow the bracket $[10^{-6}, 1]$ to
# about $10^{-12}$, and the check below compares the result with the dense $\lambda_2$ to
# $10^{-9}$.
#
# Each graph makes 80 calls, 40 for the sweep and 40 for the bisection, and `jax.jit`
# compiles `count_below` twice: once for the NumPy `float64` shifts of the sweep and once
# for the Python floats of the bisection, which JAX treats as weakly typed. Every later
# call reuses one of those two programs.

# %% check="Checked against dense eigenvalues"
for name in spectra:
    expected = [np.sum(dense_eigenvalues[name] < sigma) for sigma in shifts]
    assert np.array_equal(counting[name], expected)
    assert abs(gaps[name] - dense_eigenvalues[name][1]) < 1e-9
print("counts and spectral gaps match numpy.linalg.eigvalsh: True")

# %% tags=["figure"]
figure = Figure(
    "graphs-spectrum",
    title="How many diffusion modes are slower than rate σ?",
    subtitle="eigenvalue counts of a 40 × 40 grid Laplacian from the inertia of L − σI",
    width=760,
    height=380,
)
panel = figure.panel(
    xlabel="threshold σ",
    ylabel="eigenvalues of L below σ",
    xscale="log",
    yscale="log",
    xlim=(1e-3, 1),
    ylim=(1, 1e4),
    legend="upper left",
)
fine = np.geomspace(1e-3, 1, 801)
for name, color in zip(spectra, ["blue", "orange"]):
    staircase = np.searchsorted(dense_eigenvalues[name], fine)
    panel.line(fine, staircase, color=color, label=f"{name}: dense eigenvalues", thin=True)
    panel.scatter(shifts, counting[name], color=color, label=f"{name}: inertia count")
show(figure)

# %% [markdown]
# The dots, one sparse factorization each, sit on the staircases of the dense
# eigenvalues. On these logarithmic axes the count grows like $\sigma$, as Weyl's law
# predicts for a two-dimensional grid, except at the low end. Below
# $\sigma \approx 0.02$ the plain grid has several eigenvalues: long smooth
# patterns that fade slowly. The 40 shortcuts, 1.3% of the edges, tie distant parts
# of the grid together and lift those slow modes, which more than triples the
# spectral gap and
# is why heat spread so much faster in the first section.

# %% [markdown]
# ## References
#
# - Y. Saad, *Analysis of some Krylov subspace approximations to the matrix exponential
#   operator*, SIAM J. Numer. Anal. 29 (1992).
#   [doi:10.1137/0729014](https://doi.org/10.1137/0729014)
# - A. H. Al-Mohy and N. J. Higham, *Computing the action of the matrix exponential,
#   with an application to exponential integrators*, SIAM J. Sci. Comput. 33 (2011).
#   [doi:10.1137/100788860](https://doi.org/10.1137/100788860)
# - D. J. Watts and S. H. Strogatz, *Collective dynamics of 'small-world' networks*,
#   Nature 393 (1998). [doi:10.1038/30918](https://doi.org/10.1038/30918)
# - D. J. Klein and M. Randić, *Resistance distance*, J. Math. Chem. 12 (1993).
#   [doi:10.1007/BF01164627](https://doi.org/10.1007/BF01164627)
# - K. Takahashi, J. Fagan and M.-S. Chen, *Formation of a sparse bus impedance matrix
#   and its application to short circuit study*, Proc. 8th PICA Conference (1973).
# - A. M. Erisman and W. F. Tinney, *On computing certain elements of the inverse of a
#   sparse matrix*, Commun. ACM 18 (1975).
#   [doi:10.1145/360680.360704](https://doi.org/10.1145/360680.360704)
# - J. J. Sylvester, *A demonstration of the theorem that every homogeneous quadratic
#   polynomial is reducible by real orthogonal substitutions to the form of a sum of
#   positive and negative squares*, Philos. Mag. 4 (1852).
#   [doi:10.1080/14786445208647087](https://doi.org/10.1080/14786445208647087)
# - F. R. K. Chung, *Spectral Graph Theory*, AMS (1997).
#
# ## Next
#
# - [Sparse matrices](sparse-matrices.md): sparse Cholesky, orderings and selected
#   inversion from a SciPy matrix.
# - [Poisson's equation](poisson.md): the grid Laplacian with fast transforms instead of
#   a sparse factor.
# - [Operators and queries](../guide/operators-and-queries.md): matrix functions such as
#   `stx.expm`.
