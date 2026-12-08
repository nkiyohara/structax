# ---
# title: Partial traces and tensor unfoldings
# description: >-
#   Reduce the density operator of a 40-site spin chain, an operator of order 3⁴⁰, to
#   the state of a few sites and read off its spectrum and entropy; then fit, solve and
#   differentiate with matricized CP and Tucker tensors, all without forming the large
#   operators.
# category: Science and engineering
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# Operators on a tensor product space $\mathbb{C}^{n_1} \otimes \cdots \otimes
# \mathbb{C}^{n_d}$ have order $n_1 \cdots n_d$, and matrices built by flattening a
# $d$-way tensor have as many entries as the tensor itself. Two operations recur on
# such objects. A *partial trace* sums out some of the factors, leaving an operator on
# the rest: in quantum mechanics it turns the state of a whole system into the state of
# a subsystem. An *unfolding* (matricization) groups the modes of a tensor into rows
# and columns, the matrix through which tensor decompositions are fitted and analysed.
# When the operator or the tensor is stored in factored form, both can be carried out
# on the factors. This notebook does so, checks each result against a dense `einsum`
# on a small instance, and then repeats it at sizes where the dense object could not
# be stored.
#
# **You will use:** `stx.partial_trace`, `stx.tensor_train`, `stx.kron`,
# `stx.cp_unfold`, `stx.tucker_unfold`, `stx.axis_permutation`, `stx.batch` and
# `stx.Limits` (see the [operator](../reference/operators.md),
# [structure](../reference/structures.md) and [query](../reference/queries.md)
# references).
#
# **Hardware: GPU optional.** Every cell runs on a CPU in well under a minute. A GPU
# (in Colab, Runtime → Change runtime type) helps only if you raise the mode sizes in
# the cell *A CP unfolding with 3.6 × 10¹⁰ entries*.

# %%
from functools import reduce

import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
MATRIX_FREE = stx.Limits(form=0)

# %% [markdown]
# Each computation below is wrapped in `jax.jit`. Structax plans when the function is
# traced, and JAX then compiles the planned program as one unit.
#
# ## The density operator of a spin chain
#
# The AKLT state is a ground state of the spin-1 chain with Hamiltonian
# $\sum_j \big[\mathbf{S}_j \cdot \mathbf{S}_{j+1} + \tfrac13 (\mathbf{S}_j \cdot
# \mathbf{S}_{j+1})^2\big]$. It is a matrix product state of bond dimension 2: the
# amplitude of the configuration $(i_1, \dots, i_L) \in \{+, 0, -\}^L$ is
#
# $$
# \psi_{i_1 \cdots i_L} = u^\top A^{i_1} A^{i_2} \cdots A^{i_L} u,
# \qquad
# A^{+} = \sqrt{\tfrac23}\,\sigma^{+}, \quad
# A^{0} = -\sqrt{\tfrac13}\,\sigma^{z}, \quad
# A^{-} = -\sqrt{\tfrac23}\,\sigma^{-},
# $$
#
# where $u = (1, 0)^\top$. On an open chain the ground space is fourfold degenerate, one
# state for each choice of the two edge vectors, and $u$ picks one. The density
# operator $\rho = \psi\psi^{\mathsf H}$ has order $3^L$, and its entries are again a
# product of small matrices,
# $\rho_{(i_1 \ldots i_L), (j_1 \ldots j_L)} = \prod_k \big(A^{i_k} \otimes
# \overline{A^{j_k}}\big)$ contracted with the boundaries. That is a tensor train
# (a matrix product operator) with $3 \times 3$ site blocks and bond dimension 4.


# %%
def site_tensor():
    """The AKLT tensor, indexed (left bond, spin, right bond)."""
    plus = np.sqrt(2 / 3) * np.array([[0.0, 1.0], [0.0, 0.0]])
    zero = -np.sqrt(1 / 3) * np.diag([1.0, -1.0])
    minus = -np.sqrt(2 / 3) * np.array([[0.0, 0.0], [1.0, 0.0]])
    return np.stack([plus, zero, minus]).transpose(1, 0, 2)


def mps_cores(length):
    a, u = site_tensor(), np.array([1.0, 0.0])
    first = np.einsum("a,aib->ib", u, a)[None]
    last = np.einsum("aib,b->ai", a, u)[..., None]
    return [first] + [a] * (length - 2) + [last]


def density_cores(cores):
    """Tensor-train cores of ψψᴴ: each site block is A^i ⊗ conj(A^j)."""
    out = []
    for c in cores:
        left, n, right = c.shape
        doubled = np.einsum("aib,cjd->acijbd", c, c.conj())
        out.append(doubled.reshape(left * left, n, n, right * right))
    return out


def density_operator(length):
    cores = density_cores(mps_cores(length))
    return stx.tensor_train(cores, stx.hermitian, stx.positive_semidefinite)


# %% [markdown]
# ## Partial traces, checked on eight sites
#
# For a subsystem $K$ of the sites and its complement $B$, the reduced density operator
# is
#
# $$
# \rho_K = \operatorname{tr}_B \rho,
# \qquad
# (\rho_K)_{k k'} = \sum_{b} \rho_{(k, b), (k', b)} .
# $$
#
# On a tensor train the sum over a traced site replaces its core by the $4 \times 4$
# matrix $\sum_i W[:, i, i, :]$, so tracing out $L - \ell$ sites costs a product of
# small matrices. `stx.partial_trace(op, shape=..., axes=...)` takes the sizes of the
# factors and the factors to trace out, which need not be contiguous. With $L = 8$
# the state vector has $3^8 = 6561$ entries, and $\rho_K$ for $K = \{1, 2, 5\}$ (sites
# numbered from 0) can be
# formed directly from it with `einsum`.

# %%
small = 8
kept = (1, 2, 5)
traced = tuple(i for i in range(small) if i not in kept)
psi = reduce(lambda x, y: np.tensordot(x, y, axes=1), mps_cores(small))[0, ..., 0]
moved = np.moveaxis(psi, kept, range(len(kept))).reshape(3 ** len(kept), -1)
reference = moved @ moved.conj().T


@jax.jit
def reduced_small():
    rho = density_operator(small)
    reduced = stx.partial_trace(rho, shape=(3,) * small, axes=traced)
    return stx.compute(stx.matrix(reduced), limits=stx.Limits(form=reduced.shape[0] ** 2)).value


print("ambient order:", density_operator(small).shape[0])
print("reduced order:", reference.shape[0])
error = np.abs(reduced_small() - reference).max() / np.abs(reference).max()
print("partial trace matches einsum to 1e-13:", bool(error < 1e-13))

# %% [markdown]
# `Limits(form=27**2)` let the plan form the $27 \times 27$ result and nothing
# larger: no matrix of order $3^8$ was built.
#
# ## Forty sites
#
# With $L = 40$ the density operator has order $3^{40} \approx 1.2 \times 10^{19}$. Its
# trace, $\lVert \psi \rVert^2$, needs no formed matrix at all. The reduced state of a
# block of $\ell$ consecutive sites in the middle of the chain has order $3^\ell$; for
# $\ell \le 5$ we form it and take its full spectrum, so the largest matrix in the plan
# has $3^{10}$ entries.

# %%
length = 40
blocks = range(1, 6)


def middle(block):
    start = (length - block) // 2
    return tuple(range(start)) + tuple(range(start + block, length))


@jax.jit
def chain_norm():
    return stx.compute(stx.trace(density_operator(length)), limits=MATRIX_FREE).value


@jax.jit
def block_spectra(scale):
    rho = scale * density_operator(length)
    queries = tuple(
        stx.eigvals(stx.partial_trace(rho, shape=(3,) * length, axes=middle(ell))) for ell in blocks
    )
    return [r.value for r in stx.compute(queries, limits=stx.Limits(form=3 ** (2 * 5)))]


norm = chain_norm()
spectra = [np.asarray(s) for s in block_spectra(1 / norm)]
print(f"order of ρ: 3^{length} = {3**length:.3e}")
print(f"trace of ψψᴴ: {float(norm):.6f}")
print("trace of each reduced state is 1:", all(abs(s.sum() - 1) < 1e-12 for s in spectra))

# %% [markdown]
# The rank of $\rho_\ell$ is at most $2^2 = 4$, one factor of 2 for each bond cut by the
# block. Its four nonzero eigenvalues have a closed form in the bulk of the chain,
#
# $$
# \lambda_1 = \tfrac14\big(1 + 3q\big), \qquad
# \lambda_{2,3,4} = \tfrac14\big(1 - q\big), \qquad q = \big(-\tfrac13\big)^{\ell},
# $$
#
# so the von Neumann entropy $S(\rho_\ell) = -\sum_k \lambda_k \ln \lambda_k$ tends to
# $2 \ln 2$ as $\ell$ grows: a block's entanglement with the rest of the chain is set by
# its two boundaries, not by its length.


# %%
def leading(values, k=4):
    """The k largest eigenvalues, padded with zeros when the block has fewer."""
    values = np.sort(np.concatenate([np.asarray(values), np.zeros(k)]))[::-1]
    return values[:k]


print(" ℓ   largest eigenvalues                     S(ρ_ℓ)")
entropy, errors = [], []
for ell, values in zip(blocks, spectra):
    top = leading(values)
    q = (-1 / 3) ** ell
    errors.append(np.abs(top - leading([(1 + 3 * q) / 4] + [(1 - q) / 4] * 3)).max())
    p = top[top > 1e-12]
    entropy.append(-np.sum(p * np.log(p)))
    print(f"{ell:2d}   {'  '.join(f'{v:.6f}' for v in top)}   {entropy[-1]:.6f}")
print(f"2 ln 2 = {2 * np.log(2):.6f}")
print("eigenvalues match the closed form to 1e-8:", max(errors) < 1e-8)

# %% [markdown]
# ## Mixed states: sums of Kronecker products
#
# Mixing in white noise gives $\rho_p = (1 - p)\,\hat\rho + p\,(I_3/3)^{\otimes L}$,
# where $\hat\rho = \rho / \operatorname{tr}\rho$. The second term is a Kronecker
# product of 40 small matrices, and `stx.partial_trace` maps a sum to the sum of the
# traced terms, each in its own structure. For $p > 0$ the reduced state has full rank,
# and its entropy grows with $\ell$ instead of saturating: it now counts the noise in
# the block as well as its entanglement.

# %%
noise = 0.05


def mixed_state(scale, p):
    noise_term = stx.kron(*[stx.identity(3) / 3.0] * length)
    return (1 - p) * scale * density_operator(length) + p * noise_term


@jax.jit
def mixed_spectra(scale):
    rho = mixed_state(scale, noise)
    queries = tuple(
        stx.eigvals(stx.partial_trace(rho, shape=(3,) * length, axes=middle(ell))) for ell in blocks
    )
    return [r.value for r in stx.compute(queries, limits=stx.Limits(form=3 ** (2 * 5)))]


mixed_entropy, errors = [], []
for ell, values in zip(blocks, mixed_spectra(1 / norm)):
    values = np.sort(np.asarray(values))[::-1]
    mixed_entropy.append(-np.sum(values * np.log(values)))
    q = (-1 / 3) ** ell
    pure = leading([(1 + 3 * q) / 4] + [(1 - q) / 4] * 3, 3**ell)
    errors.append(np.abs(values - ((1 - noise) * pure + noise / 3**ell)).max())
print("mixed spectra equal (1 - p) λ + p / 3^ℓ to 1e-8:", max(errors) < 1e-8)
print("entropies:", " ".join(f"{s:.4f}" for s in mixed_entropy))

# %% [markdown]
# For $p > 0$ the reduced state is positive definite, and linear systems with it need
# only its action. For a block of $\ell = 8$ sites, of order $3^8 = 6561$, the plan
# applies $\rho_8$ through the contracted train and the traced Kronecker term, and
# conjugate gradients runs under `Limits(form=0)`. The state is a multiple of the
# identity plus a term of rank at most four, so in exact arithmetic CG terminates within
# five steps.

# %%
ell = 8
b = jnp.asarray(rng.standard_normal(3**ell))


@jax.jit
def mixed_solve(scale, b):
    rho = mixed_state(scale, noise)
    reduced = stx.partial_trace(rho, shape=(3,) * length, axes=middle(ell))
    reduced = stx.assume(reduced, stx.positive_definite)
    method = stx.CG(rtol=1e-10, preconditioner=None)
    x = stx.compute(stx.solve(reduced, b, method=method), limits=MATRIX_FREE)
    residual = stx.compute(stx.apply(reduced, x.value), limits=MATRIX_FREE).value - b
    return x.ok, x.diagnostics.iterations, jnp.linalg.norm(residual) / jnp.linalg.norm(b)


ok, iterations, residual = mixed_solve(1 / norm, b)
print("solve ok:", bool(ok), "| CG steps ≤ 5:", bool(iterations <= 5))
print("relative residual < 1e-10:", bool(residual < 1e-10))

# %% tags=["figure"]
from svgplot import Figure, show  # noqa: E402

figure = Figure(
    "tensor-aklt-blocks",
    title="Reduced states of ℓ middle sites of a 40-site AKLT chain",
    subtitle="From stx.partial_trace on an operator of order 3⁴⁰; q = (−1/3)^ℓ",
    height=380,
)
left = figure.panel(
    xlabel="block length ℓ", ylabel="four largest eigenvalues", legend="upper right"
)
ells = np.array(list(blocks))
q = (-1 / 3) ** ells
left.reference(y=0.25, label="1/4")
left.line(ells, (1 + 3 * q) / 4, color="orange", dashed=True, label="¼(1 + 3q)")
left.line(ells, (1 - q) / 4, color="green", dashed=True, label="¼(1 − q), three times")
for ell, values in zip(blocks, spectra):
    top = leading(values)
    left.scatter([ell] * 4, top, color="blue", size=4.5, label="computed" if ell == 1 else None)

right = figure.panel(xlabel="block length ℓ", ylabel="von Neumann entropy", legend="upper left")
right.line(ells, mixed_entropy, color="orange", markers=True, label=f"mixed, p = {noise:g}")
right.line(ells, entropy, color="blue", markers=True, label="pure AKLT state")
right.reference(y=2 * np.log(2), label="2 ln 2")
show(figure)

# %% [markdown]
# ## CP unfoldings
#
# A rank-$R$ CP tensor $T_{ijkl} = \sum_{r} w_r\, a_{ir} b_{jr} c_{kr} d_{lr}$ is
# stored as four factor matrices. Grouping modes $(1, 2)$ into rows and $(3, 4)$ into
# columns gives the unfolding
#
# $$
# M = (A \odot B)\, \operatorname{diag}(w)\, (C \odot D)^{\top},
# $$
#
# where $\odot$ is the column-wise Kronecker (Khatri–Rao) product. `stx.cp_unfold`
# keeps $M$ as the factors. Its action passes through the $R$-dimensional coefficient
# space, its Frobenius norm is
# $\lVert M \rVert_F^2 = w^{\mathsf H} \big(A^{\mathsf H}A \ast B^{\mathsf H}B \ast
# C^{\mathsf H}C \ast D^{\mathsf H}D\big)\, w$ with $\ast$ the entrywise product, and
# the Gram operator $M^{\mathsf H} M$ is applied through an $R \times R$ matrix. A
# ridge fit, $(M^{\mathsf H}M + \lambda I)\,x = M^{\mathsf H} y$, and a minimum-norm
# least-squares fit use only these actions. With modes of sizes
# $(10, 12, 15, 20)$, $M$ is $120 \times 300$ and can be checked against `einsum`.

# %%
sizes, rank, ridge = (10, 12, 15, 20), 6, 1e-2
factors = [jnp.asarray(rng.standard_normal((n, rank)) / np.sqrt(n)) for n in sizes]
weights = jnp.asarray(rng.uniform(1.0, 2.0, rank))
dense_m = np.einsum("r,ir,jr,kr,lr->ijkl", weights, *factors).reshape(120, 300)
x = jnp.asarray(rng.standard_normal(300))
y = jnp.asarray(rng.standard_normal(120))


@jax.jit
def cp_queries(factors, weights, x, y):
    m = stx.cp_unfold(factors, weights, row_modes=(0, 1))
    gram = m.H @ m
    rhs = stx.compute(stx.apply(m.H, y), limits=MATRIX_FREE).value
    cg = stx.CG(rtol=1e-12, preconditioner=None)
    queries = (
        stx.apply(m, x),
        stx.norm(m),
        stx.diagonal(gram),
        stx.solve(gram + ridge * stx.identity(300), rhs, method=cg),
        stx.lstsq(m, y, method=stx.LSMR(rtol=1e-12)),
    )
    return [r.value for r in stx.compute(queries, limits=MATRIX_FREE)]


applied, frobenius, diagonal, ridge_fit, least_squares = cp_queries(factors, weights, x, y)
expected_ridge = np.linalg.solve(dense_m.T @ dense_m + ridge * np.eye(300), dense_m.T @ y)
checks = {
    "M x": np.abs(applied - dense_m @ x).max() / np.abs(dense_m @ x).max(),
    "‖M‖_F": abs(frobenius - np.linalg.norm(dense_m)) / np.linalg.norm(dense_m),
    "diag(Mᴴ M)": np.abs(diagonal - (dense_m**2).sum(0)).max() / (dense_m**2).sum(0).max(),
    "ridge fit": np.abs(ridge_fit - expected_ridge).max() / np.abs(expected_ridge).max(),
}
lstsq_ref = np.linalg.lstsq(dense_m, y, rcond=None)[0]
checks["least squares"] = np.abs(least_squares - lstsq_ref).max() / np.abs(lstsq_ref).max()
for name, error in checks.items():
    print(f"{name:>13} matches einsum to 1e-10: {bool(error < 1e-10)}")

# %% [markdown]
# The diagonal of $M^{\mathsf H}M$, the squared column norms, is assembled one column
# at a time; the other four queries use only actions of the factors.
#
# ## Gradients and batches
#
# The queries are differentiable in the factors. The gradient of the residual
# $\tfrac12 \lVert M x - y \rVert^2$ with respect to all four factor matrices agrees
# with the gradient of the same loss written with a dense `einsum`.


# %%
def loss(factors):
    m = stx.cp_unfold(factors, weights, row_modes=(0, 1))
    residual = stx.compute(stx.apply(m, x), limits=MATRIX_FREE).value - y
    return 0.5 * jnp.sum(residual**2)


def dense_loss(factors):
    t = jnp.einsum("r,ir,jr,kr,lr->ijkl", weights, *factors).reshape(120, 300)
    return 0.5 * jnp.sum((t @ x - y) ** 2)


grads = jax.jit(jax.grad(loss))(factors)
expected = jax.grad(dense_loss)(factors)
error = max(float(jnp.abs(g - e).max() / jnp.abs(e).max()) for g, e in zip(grads, expected))
print("gradient matches the dense loss to 1e-12:", bool(error < 1e-12))

# %% [markdown]
# `stx.batch` maps one query over a leading batch axis of its inputs. Here it computes
# the Frobenius norms of sixteen CP tensors of shape $6 \times 7 \times 8$ in one plan.

# %%
count = 16
stacked = [jnp.asarray(rng.standard_normal((count, n, 3))) for n in (6, 7, 8)]


def unfolded_norm(a, b, c):
    return stx.norm(stx.cp_unfold((a, b, c), row_modes=(2, 0)))


@jax.jit
def batched_norms(a, b, c):
    return stx.compute(stx.batch(unfolded_norm, a, b, c), limits=MATRIX_FREE).value


norms = batched_norms(*stacked)
dense_norms = np.linalg.norm(np.einsum("bir,bjr,bkr->bijk", *stacked).reshape(count, -1), axis=1)
print("batched norms:", norms.shape, "| match einsum:", bool(np.allclose(norms, dense_norms)))

# %% [markdown]
# ## A CP unfolding with 3.6 × 10¹⁰ entries
#
# With modes of sizes $(300, 400, 500, 600)$ and rank 8, $M$ is $120{,}000 \times
# 300{,}000$, about 290 GB in double precision, while its factors and weights hold 14,408 numbers.
# The action, norm, ridge fit and least-squares fit run with `Limits(form=0)`; the only
# long arrays are the vectors themselves. Raising each mode size tenfold makes them
# $3 \times 10^7$ entries long, 240 MB each, the scale at which a GPU runtime pays off;
# the defaults keep the CPU run short.

# %%
sizes, rank = (300, 400, 500, 600), 8
factors = [jnp.asarray(rng.standard_normal((n, rank)) / np.sqrt(n)) for n in sizes]
weights = jnp.asarray(rng.uniform(1.0, 2.0, rank))
x = jnp.asarray(rng.standard_normal(500 * 600))
y = jnp.asarray(rng.standard_normal(300 * 400))


@jax.jit
def large_cp(factors, weights, x, y):
    m = stx.cp_unfold(factors, weights, row_modes=(0, 1))
    rhs = stx.compute(stx.apply(m.H, y), limits=MATRIX_FREE).value
    cg = stx.CG(rtol=1e-10, preconditioner=None)
    queries = (
        stx.apply(m, x),
        stx.norm(m),
        stx.solve(m.H @ m + ridge * stx.identity(m.shape[1]), rhs, method=cg),
        stx.lstsq(m, y, method=stx.LSMR(rtol=1e-10)),
    )
    results = stx.compute(queries, limits=MATRIX_FREE)
    return [r.value for r in results], [r.ok for r in results]


values, oks = large_cp(factors, weights, x, y)
shape = (300 * 400, 500 * 600)
print("M:", shape, f"= {shape[0] * shape[1]:.1e} entries")
print("stored entries:", sum(f.size for f in factors) + weights.size)
print("all four queries ok:", all(bool(ok) for ok in oks))
print("ridge fit length:", values[2].shape[0], "| least-squares fit length:", values[3].shape[0])

# %% [markdown]
# ## Tucker unfoldings and their singular values
#
# A Tucker tensor $T = G \times_1 U_1 \times_2 U_2 \times_3 U_3$ has a small core $G$
# and one factor per mode. Its unfolding with mode 2 as rows is
# $U_2\, G_{(2)}\, (U_1 \otimes U_3)^{\top}$, which `stx.tucker_unfold` keeps as that
# product. When the factors have orthonormal columns, as in a higher-order SVD, they
# leave the singular values unchanged, so the singular values of the unfolding are
# those of the $6 \times 35$ core unfolding $G_{(2)}$. Passing the factors through
# `stx.orthonormal` states this promise. With mode sizes $(800, 900, 1000)$ the
# unfolding is $900 \times 800{,}000$.

# %%
sizes, core_shape = (800, 900, 1000), (5, 6, 7)
bases = [
    jnp.asarray(np.linalg.qr(rng.standard_normal((n, r)))[0]) for n, r in zip(sizes, core_shape)
]
core = jnp.asarray(rng.standard_normal(core_shape))


@jax.jit
def tucker_queries(core, bases):
    m = stx.tucker_unfold(core, [stx.orthonormal(u) for u in bases], row_modes=1)
    singular, frobenius = stx.compute((stx.svdvals(m), stx.norm(m)), limits=MATRIX_FREE)
    return singular.value, frobenius.value


singular, frobenius = tucker_queries(core, bases)
shape = (900, 800 * 1000)
core_unfolding = np.moveaxis(np.asarray(core), 1, 0).reshape(6, -1)
expected = np.linalg.svd(core_unfolding, compute_uv=False)
print("unfolding:", shape)
print("leading singular values:", " ".join(f"{s:.4f}" for s in singular[:6]))
print("equal to those of the core unfolding:", bool(np.allclose(singular[:6], expected)))
print("remaining singular values are zero:", bool(np.abs(singular[6:]).max() < 1e-12))
print("‖M‖_F equals ‖G‖_F:", bool(np.isclose(frobenius, np.linalg.norm(core))))

# %% [markdown]
# ## Reordering axes
#
# Unfoldings that differ only in the order of their row modes differ by a permutation of
# rows. `stx.axis_permutation(shape, axes)` is the operator taking a vector, reshaped
# to `shape`, to its transpose by `axes`, flattened again; it is applied by a reshape
# and a transpose, with no index array. For two axes it is the commutation matrix
# $K$ with $K \operatorname{vec}(X) = \operatorname{vec}(X^{\top})$, which also swaps
# Kronecker factors: $K (A \otimes B) K^{\top} = B \otimes A$.

# %%
a_small, b_small = rng.standard_normal((4, 4)), rng.standard_normal((5, 5))
commutation = stx.axis_permutation((4, 5), (1, 0))
swapped = commutation @ stx.kron(stx.dense(a_small), stx.dense(b_small)) @ commutation.T

f = [jnp.asarray(rng.standard_normal((n, 3))) for n in (6, 7, 8)]
rows_02 = stx.cp_unfold(f, row_modes=(0, 2))
rows_20 = stx.cp_unfold(f, row_modes=(2, 0))
reorder = stx.axis_permutation((6, 8), (1, 0))
v, w = rng.standard_normal(20), rng.standard_normal(7)
results = stx.compute(
    (stx.apply(swapped, v), stx.apply(reorder @ rows_02, w), stx.apply(rows_20, w)),
    limits=MATRIX_FREE,
)
swapped_v, permuted, direct = (r.value for r in results)
print("K (A ⊗ B) Kᵀ = B ⊗ A:", bool(np.allclose(swapped_v, np.kron(b_small, a_small) @ v)))
print("P M_(0,2) = M_(2,0):", bool(np.allclose(permuted, direct)))

# %% [markdown]
# ## What the factored forms store
#
# The figure compares entries stored by each operator in this notebook with the entries
# of the matrix it represents, as the number of sites or modes $d$ grows: on the left
# the AKLT density operator, on the right a $d$-way tensor with modes of size 50,
# unfolded with half of its modes as rows.

# %% tags=["figure"]
modes = np.arange(2, 41, 2)
ambient_rho, stored_rho, ambient_t, stored_cp, stored_tucker = [], [], [], [], []
for d in modes:
    cores = density_cores(mps_cores(int(d)))
    ambient_rho.append(float(stx.tensor_train(cores).shape[0]) ** 2)
    stored_rho.append(sum(c.size for c in cores))
    cp_f = [np.zeros((50, 8))] * int(d)
    cp = stx.cp_unfold(cp_f, row_modes=tuple(range(int(d) // 2)))
    ambient_t.append(float(cp.shape[0]) * float(cp.shape[1]))
    stored_cp.append(sum(m.size for m in cp_f))
    stored_tucker.append(4 ** int(d) + int(d) * 50 * 4)

figure = Figure(
    "tensor-storage",
    title="Stored entries against the entries of the represented matrix",
    subtitle="Counted from the operators built in this notebook",
    height=380,
)
left = figure.panel(
    xlabel="sites d", ylabel="entries", yscale="log", title="density operator, spin 1"
)
left.line(modes, ambient_rho, color="muted", label="matrix, 9ᵈ")
left.line(modes, stored_rho, color="blue", label="tensor train, bond 4")
left.legend = "upper left"
right = figure.panel(xlabel="modes d", yscale="log", title="unfolded tensor, mode size 50")
right.line(modes, ambient_t, color="muted", label="matrix, 50ᵈ")
right.line(modes, stored_tucker, color="orange", label="Tucker, core 4ᵈ")
right.line(modes, stored_cp, color="blue", label="CP, rank 8")
right.legend = "upper left"
show(figure)

# %% [markdown]
# Storage of the train and of the CP factors grows linearly in $d$, against the
# exponential growth of the matrix. A Tucker core grows exponentially too, at the
# smaller base of the core size.
#
# ## References
#
# - I. Affleck, T. Kennedy, E. H. Lieb and H. Tasaki, *Rigorous results on valence-bond
#   ground states in antiferromagnets*, Phys. Rev. Lett. 59 (1987).
# - M. Fannes, B. Nachtergaele and R. F. Werner, *Finitely correlated states on quantum
#   spin chains*, Commun. Math. Phys. 144 (1992).
# - H. Fan, V. Korepin and V. Roychowdhury, *Entanglement in a valence-bond solid
#   state*, Phys. Rev. Lett. 93 (2004).
# - T. G. Kolda and B. W. Bader, *Tensor decompositions and applications*, SIAM Rev.
#   51 (2009).
# - L. De Lathauwer, B. De Moor and J. Vandewalle, *A multilinear singular value
#   decomposition*, SIAM J. Matrix Anal. Appl. 21 (2000).
# - J. R. Magnus and H. Neudecker, *The commutation matrix: some properties and
#   applications*, Ann. Statist. 7 (1979).
