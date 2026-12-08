# ---
# title: A Laplacian on a million grid points as a tensor train
# description: >-
#   Store the d-dimensional Laplacian as a tensor train of bond rank 2, apply it and
#   solve with it by conjugate gradients on a million grid points, and evaluate a
#   quadratic form on 10³⁰ grid points without leaving train form.
# category: Signals, tensors and randomized methods
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# A function of $d$ variables sampled on a grid with $n$ points per axis has $n^d$
# values. For $n = 4$ and $d = 10$ that is a million; for $d = 50$ it is $10^{30}$,
# more numbers than any computer will ever store. This is the curse of
# dimensionality, and it is what quantum many-body states, high-dimensional
# Fokker–Planck equations and parametric PDEs run into.
#
# Many of the operators that act on such functions are nevertheless simple. The
# discrete Laplacian is the Kronecker sum of the one-dimensional second difference $T$
# over the $d$ axes,
#
# $$
# L = \sum_{k=1}^{d} I \otimes \cdots \otimes \underbrace{T}_{k\text{-th}}
# \otimes \cdots \otimes I ,
# $$
#
# a sum of $d$ terms, each of which differentiates along one axis and leaves the
# others alone. A **tensor train**, or matrix product operator, writes $L$ as a chain
# of $d$ small cores, one per axis, linked by a bond of rank 2. Read the chain from
# left to right as a two-state machine: state 1 means "the $T$ has not been placed
# yet", state 2 means "it has". Each core either stays in state 1 and applies $I$,
# moves to state 2 and applies $T$, or stays in state 2 and applies $I$:
#
# $$
# L = \begin{bmatrix} T & I \end{bmatrix}
# \begin{bmatrix} I & 0 \\ T & I \end{bmatrix}
# \cdots
# \begin{bmatrix} I & 0 \\ T & I \end{bmatrix}
# \begin{bmatrix} I \\ T \end{bmatrix},
# $$
#
# where the products of the $n \times n$ blocks are Kronecker products. Every path
# through the chain places exactly one $T$, so the chain sums the $d$ terms. Storing
# it takes $O(d n^2)$ numbers, linear in $d$. You will see the train applied and
# inverted on a million grid points, and a quadratic form evaluated on $10^{30}$.
#
# **Hardware:** CPU. A GPU is optional, for larger grids or higher dimensions.
#
# **You'll use:** `stx.tensor_train`, `stx.tensor_train_add` and
# `stx.tensor_train_matmul` ([Structures](../reference/structures.md)), `stx.CG`
# ([Methods](../reference/methods.md)), `stx.apply`, `stx.solve` and `stx.trace`
# ([Queries](../reference/queries.md)), and `stx.plan` with `plan.forms` and
# `plan.cost` ([Planning](../reference/planning.md)).

# %%
from functools import reduce

import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
NO_FORM = stx.Limits(form=0)
rng = np.random.default_rng(0)

n = 4
t = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
i, zero = np.eye(n), np.zeros((n, n))


def laplacian(d, *properties):
    """The d-dimensional Laplacian as a train of cores (left bond, row, column, right bond)."""
    first = np.stack([t, i], axis=-1)[None]
    middle = np.stack([np.stack([i, zero], axis=-1), np.stack([t, i], axis=-1)])
    last = np.stack([i, t])[..., None]
    return stx.tensor_train([first] + [middle] * (d - 2) + [last], *properties)


print("cores at d = 4:", [core.shape for core in laplacian(4).cores])

# %% [markdown]
# ## Apply it in ten dimensions
#
# With $d = 10$, $L$ acts on vectors of length $4^{10} = 1{,}048{,}576$. The vector
# here is dense, so the product still touches all its entries: it contracts the
# vector with the ten cores in turn, each contraction a small tensor product over one
# axis, at $O(d r^2 n^{d+1})$ work for bond rank $r$. `stx.plan` shows that the plan
# forms nothing and what it costs before anything runs.

# %%
d = 10
a = laplacian(d)
x = rng.normal(size=n**d)
plan = stx.plan(stx.apply(a, x), limits=NO_FORM)
print(a.shape, "formed:", plan.forms)
print(plan.cost())

apply = jax.jit(lambda x: stx.compute(stx.apply(a, x), limits=NO_FORM))
ax = apply(jnp.asarray(x))
print("status:", ax.status_name)

# %% [markdown]
# **What Structax did.** The contraction takes about $1.5 \times 10^8$ flops, and
# `plan.forms` is empty: nothing was formed. Stored densely, $L$ would have $10^{12}$
# entries; its train has 576.

# %% check="Checked against the definition, and against a dense matrix at d = 3"
grid = x.reshape((n,) * d)
expected = sum(np.moveaxis(np.tensordot(t, grid, axes=(1, k)), 0, k) for k in range(d))
print(
    "matches the Kronecker sum axis by axis:", np.allclose(ax.value, expected.ravel(), atol=1e-12)
)

# The rank-2 train, the exact sum of three rank-1 trains, and the dense Kronecker sum.
terms = [
    stx.tensor_train([(t if j == k else i)[None, :, :, None] for j in range(3)]) for k in range(3)
]
dense = sum(reduce(np.kron, [t if j == k else i for j in range(3)]) for k in range(3))
x3 = rng.normal(size=n**3)
for name, train in (
    ("rank-2 train", laplacian(3)),
    ("sum of 3 terms", reduce(stx.tensor_train_add, terms)),
):
    agrees = np.allclose(stx.compute(train @ x3).value, dense @ x3, atol=1e-12)
    print(
        f"{name}: bond ranks {[core.shape[3] for core in train.cores[:-1]]}, matches dense:", agrees
    )

# %% [markdown]
# `stx.tensor_train_add` adds trains exactly by stacking their cores, so the sum of
# the three Kronecker terms has bond rank 3, one more than it needs. The hand-built
# train above is the compressed form: bond rank 2 at every $d$.
#
# ## Solve with conjugate gradients
#
# $L$ is positive definite. Its eigenvalues are the sums
# $\mu_{k_1} + \cdots + \mu_{k_d}$ of eigenvalues of $T$, so the smallest is
# $d\mu_{\min}$, the largest $d\mu_{\max}$, and the condition number
# $\kappa = \mu_{\max}/\mu_{\min} \approx 9.5$ does not depend on $d$. Conjugate
# gradients therefore needs a number of iterations that stops growing with $d$, each
# one a product with the train. The promise `stx.positive_definite` lets the plan use
# CG, and `jax.jit` compiles each solve once.


# %%
def cg_solve(d):
    a = laplacian(d, stx.positive_definite)
    method = stx.CG(rtol=1e-10)
    return jax.jit(lambda b: stx.compute(stx.solve(a, b, method=method), limits=NO_FORM))


b = rng.normal(size=n**10)
u = cg_solve(10)(jnp.asarray(b))
print(f"d = 10: {u.status_name}, in fewer than 40 iterations:", int(u.diagnostics.iterations) < 40)

# %% check="Checked by the residual of the definition"
grid = np.asarray(u.value).reshape((n,) * 10)
residual = sum(np.moveaxis(np.tensordot(t, grid, axes=(1, k)), 0, k) for k in range(10))
print(
    "‖L u − b‖ ≤ 1e-9 ‖b‖:", bool(np.linalg.norm(residual.ravel() - b) <= 1e-9 * np.linalg.norm(b))
)

# %% [markdown]
# **What Structax did.** Each CG iteration is one product with the train, so the
# solve, a few dozen iterations, costs a few billion flops in all, with the train's
# 576 numbers and a handful of vectors in memory. A dense Cholesky factor of $L$ would
# need $10^{12}$ entries.
#
# How many iterations does each dimension need? In exact arithmetic, CG finishes in at
# most as many steps as the matrix has distinct eigenvalues; in finite precision, it
# is also bounded by the condition number, through
# $2\sqrt{\kappa}\,\bigl((\sqrt{\kappa}-1)/(\sqrt{\kappa}+1)\bigr)^k \le 10^{-10}$.
# `stx.CG.from_spectrum` evaluates that bound.

# %%
mu = np.linalg.eigvalsh(t)
dimensions = list(range(2, 11))
iterations, distinct = [], []
for d in dimensions:
    rhs = rng.normal(size=n**d)
    iterations.append(int(cg_solve(d)(jnp.asarray(rhs)).diagnostics.iterations))
    sums = reduce(lambda s, _: np.unique(np.round(s[:, None] + mu, 9)), range(d - 1), mu)
    distinct.append(sums.size)
bound = stx.CG.from_spectrum(
    laplacian(10), (10 * float(mu[0]), 10 * float(mu[-1])), rtol=1e-10
).max_iterations
print(f"κ = {mu[-1] / mu[0]:.2f} at every d; the bound allows {bound} iterations")
print("d:                 ", " ".join(f"{d:>3}" for d in dimensions))
print("distinct eigenvalues", " ".join(f"{c:>3}" for c in distinct))
print(
    "CG never needs more steps than distinct eigenvalues:",
    all(map(int.__le__, iterations, distinct)),
)
print("CG stays within the condition-number bound:", max(iterations) <= bound)
print("iterations level off, within 2 of each other for d = 8, 9, 10:", end=" ")
print(max(iterations[-3:]) - min(iterations[-3:]) <= 2)

# %% [markdown]
# At $d = 2$ the 16 eigenvalues of $L$ take only 9 distinct values, and CG stops after
# 9 steps. The count of distinct values grows quickly with $d$, but the iteration count
# levels off below the condition-number bound: from $d = 8$ on, a million unknowns
# cost about as many iterations as sixty-five thousand.

# %% tags=["figure"]
from svgplot import Figure, show  # noqa: E402

figure = Figure(
    "tensor-trains-cg",
    title="Conjugate gradients on the d-dimensional Laplacian",
    subtitle=f"n = {n} points per axis, rtol = 10⁻¹⁰; up to 4¹⁰ ≈ 10⁶ unknowns",
)
panel = figure.panel(
    xlabel="dimension d",
    ylabel="count",
    xlim=(2, 10),
    ylim=(0, 60),
    legend="lower right",
)
panel.line(dimensions, distinct, color="muted", label="distinct eigenvalues", dashed=True)
panel.line(dimensions, iterations, color="blue", label="CG iterations", markers=True)
panel.reference(y=bound, label="condition-number bound")
show(figure)

# %% [markdown]
# ## Stay in train form at $d = 50$
#
# A dense vector has $n^d$ entries, so the last section stopped at $d = 10$. When the
# vector is itself a train, the whole computation stays in train form.
# `stx.tensor_train_matmul` forms exact products of trains, core by core, so the
# quadratic form $x^\top L x$ of a rank-one $x = x_1 \otimes \cdots \otimes x_d$ is a
# train of $1 \times 1$ cores, and its trace is a product of $d$ small matrices. Here
# $d = 50$ and $4^{50} \approx 10^{30}$.

# %%
d = 50
a = laplacian(d)
xs = rng.normal(size=(d, n))


@jax.jit
def quadratic_form(xs):
    x = stx.tensor_train([xk[None, :, None, None] for xk in xs])
    form = stx.tensor_train_matmul(x.T, stx.tensor_train_matmul(a, x))
    return stx.compute(stx.trace(form), limits=NO_FORM)


quadratic = quadratic_form(jnp.asarray(xs))
print("x has shape", stx.tensor_train([xk[None, :, None, None] for xk in xs]).shape)
print("status:", quadratic.status_name, f"| xᵀ L x ≈ {float(quadratic.value):.4e}")

# %% check="The same by hand, from the Kronecker structure"
# For a rank-one x, xᵀ L x = Σₖ (xₖᵀ T xₖ) Πⱼ≠ₖ ‖xⱼ‖².
norms = np.sum(xs**2, axis=1)
forms = np.einsum("ki,ij,kj->k", xs, t, xs)
expected = sum(forms[k] * np.prod(np.delete(norms, k)) for k in range(d))
print("matches to 1e-12:", bool(abs(float(quadratic.value) - expected) <= 1e-12 * abs(expected)))

# %% [markdown]
# **What Structax did.** It multiplied the trains core by core, so the product
# $x^\top L x$ is a train of bond rank 2, and took its trace as a product of 50
# $2 \times 2$ matrices. Stored densely, $x$ would have $10^{30}$ entries; its train has
# 200.
#
# The storage gap is the whole point of the format. A dense $L$ grows like $n^{2d}$, a
# dense vector like $n^d$, and the trains of both grow linearly in $d$.

# %% tags=["figure"]
dims = np.arange(2, 51)
operator_train = [sum(core.size for core in laplacian(k).cores) for k in dims]
figure = Figure(
    "tensor-trains-storage",
    title="Numbers stored for the Laplacian and a vector on an nᵈ grid",
    subtitle=f"n = {n}; the train of L has bond rank 2, the rank-one vector bond rank 1",
)
panel = figure.panel(
    xlabel="dimension d",
    ylabel="numbers stored",
    yscale="log",
    xlim=(2, 50),
    ylim=(1, 1e63),
    legend="upper left",
)
panel.line(dims, float(n) ** (2 * dims), color="orange", label="dense L, n²ᵈ")
panel.line(dims, float(n) ** dims, color="violet", label="dense vector, nᵈ")
panel.line(dims, operator_train, color="blue", label="train of L")
panel.line(dims, n * dims, color="green", label="rank-one train of x", dashed=True)
panel.reference(x=10)
panel.reference(x=50)
show(figure)

# %% [markdown]
# The dashed lines mark $d = 10$, where the dense vector still fits in memory and
# the CG solve above ran, and $d = 50$, where only trains remain.
#
# ## References
#
# - I. V. Oseledets, *Tensor-train decomposition*, SIAM J. Sci. Comput. 33 (2011).
#   [doi:10.1137/090752286](https://doi.org/10.1137/090752286)
# - S. R. White, *Density matrix formulation for quantum renormalization groups*,
#   Phys. Rev. Lett. 69 (1992).
# - F. Verstraete, J. J. García-Ripoll and J. I. Cirac, *Matrix product density
#   operators: simulation of finite-temperature and dissipative systems*, Phys. Rev.
#   Lett. 93 (2004).
# - V. A. Kazeev and B. N. Khoromskij, *Low-rank explicit QTT representation of the
#   Laplace operator and its inverse*, SIAM J. Matrix Anal. Appl. 33 (2012).
#   [doi:10.1137/100820479](https://doi.org/10.1137/100820479)
# - M. R. Hestenes and E. Stiefel, *Methods of conjugate gradients for solving linear
#   systems*, J. Res. Natl. Bur. Stand. 49 (1952).
# - L. Grasedyck, D. Kressner and C. Tobler, *A literature survey of low-rank tensor
#   approximation techniques*, GAMM-Mitt. 36 (2013).
#   [doi:10.1002/gamm.201310004](https://doi.org/10.1002/gamm.201310004)
#
# ## Next
#
# - [Poisson equation](poisson.md): the same Laplacian in two dimensions, with fast
#   sine transforms and sparse Cholesky.
# - [Tensor contractions](tensor-contractions.md): einsum paths and tensor networks.
# - [Lyapunov and Gramians](lyapunov.md): Kronecker sums as matrix equations.
