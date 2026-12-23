<!-- generated-from: notebooks/tensor_contractions.py -->

# Einsum, partial traces and tensor unfoldings

<div class="notebook-actions" markdown>

[Open in Colab](https://colab.research.google.com/github/nkiyohara/structax/blob/main/notebooks/tensor_contractions.ipynb){ .md-button .md-button--primary .notebook-colab target="_blank" rel="noopener" }
[Download .ipynb](https://raw.githubusercontent.com/nkiyohara/structax/main/notebooks/tensor_contractions.ipynb){ .md-button .notebook-download download="tensor_contractions.ipynb" }

</div>

Operators on a tensor product space $\mathbb{C}^{n_1} \otimes \cdots \otimes
\mathbb{C}^{n_d}$ have order $n_1 \cdots n_d$, and matrices built by flattening a
$d$-way tensor have as many entries as the tensor itself. Index notation describes
both without forming either: a contraction names the factors, the indices they share
and the indices left open. `stx.einsum` takes that notation and returns an operator,
and a `|` in the output splits the open indices into rows and columns. The planner
then reads the structure off the contraction: a Kronecker product written as an
`einsum` is solved as a Kronecker product, and a sum of outer products as a
low-rank update.

Two further operations recur on tensor objects. A *partial trace* sums out some
of the factors, leaving an operator on the rest: in quantum mechanics it turns the
state of a whole system into the state of a subsystem. An *unfolding*
(matricization) groups the modes of a tensor into rows and columns, the matrix
through which tensor decompositions are fitted and analysed. When the operator or
the tensor is stored in factored form, both can be carried out on the factors. This
notebook checks each result against a dense `einsum` on a small instance, and then
repeats it at sizes where the dense object could not be stored.

We use `stx.einsum` and `stx.kron` with `stx.tensor_ops.partial_trace`,
`stx.tensor_ops.cp_unfold`, `stx.tensor_ops.tucker_unfold` and
`stx.tensor_ops.axis_permutation`. We also use `stx.batch`, `stx.Limits` and the
`@stx.compute` decorator with its `plan`, `cost` and `diagram` (see the
[tensor operations](../reference/tensor_ops.md), [operator](../reference/operators.md),
[structure](../reference/structures.md), [linear algebra](../reference/linalg.md),
[query](../reference/queries.md) and [planning](../reference/planning.md)
references).

Every cell runs on a CPU in well under a minute, and a GPU is optional. A GPU
(in Colab, Runtime → Change runtime type) helps only if you raise the mode sizes in
the cell *A CP unfolding with 3.6 × 10¹⁰ entries*.

```python
from functools import reduce

import jax
import jax.numpy as jnp
import numpy as np

import structax as stx
from structax.structures import tensor_train

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
MATRIX_FREE = stx.Limits(max_dense_entries=0)
```

## Matrices written as contractions

The Kronecker product $K = A \otimes B$ has entries
$K_{(i,k),(j,l)} = A_{ij} B_{kl}$. In `einsum` notation that is `"ij,kl->ik|jl"`:
the output indices $i, k$ index the rows, $j, l$ the columns. Below, the same
solve and log determinant are asked of `stx.kron(A, B)` and of that contraction.
A function decorated with `@stx.compute` builds the queries and returns their
values; it also exposes the plan, its cost and its diagram for the same arguments.

```python
def spd(n):
    g = rng.standard_normal((n, n))
    return g @ g.T / n + np.eye(n)


a, b = spd(30), spd(40)
y = jnp.asarray(rng.standard_normal(30 * 40))


@stx.compute
def kronecker(a, b, y):
    K = stx.kron(stx.dense(a, stx.positive_definite), stx.dense(b, stx.positive_definite))
    return stx.inv(K) @ y, stx.logdet(K)


@stx.compute
def contraction(a, b, y):
    A, B = stx.dense(a, stx.positive_definite), stx.dense(b, stx.positive_definite)
    K = stx.einsum("ij,kl->ik|jl", A, B)
    return stx.inv(K) @ y, stx.logdet(K)


(x_kron, logdet_kron), (x_einsum, logdet_einsum) = kronecker(a, b, y), contraction(a, b, y)
print("same solve:", bool(np.allclose(x_kron, x_einsum, rtol=1e-12)))
print("same log determinant:", bool(np.isclose(logdet_kron, logdet_einsum, rtol=1e-12)))
print(kronecker.cost(a, b, y))
print(contraction.cost(a, b, y))
```

```text
same solve: True
same log determinant: True
stage       |  flops | stored entries | depth
factor      |  62985 |          27731 |    46
solve(K, y) | 176349 |          10726 |    47
logdet(K)   |    365 |            231 |    25
checks      | 118165 |          21996 |   127
stage       |  flops | stored entries | depth
factor      |  62985 |          27731 |    46
solve(K, y) | 176349 |          10726 |    47
logdet(K)   |    365 |            231 |    25
checks      | 118165 |          21996 |   127
```

Both plans share the $30 \times 30$ and $40 \times 40$ Cholesky factors between
the solve and the log determinant. Each residual check applies $K$ as written
and multiplies the two factors' lower bounds on the spectral norm. This gives
the same verification cost without forming the $1200 \times 1200$ matrix.
In the `einsum` plan, `disconnected_kronecker` recognises two independent
components and hands the planner the Kronecker product.

```python
print(contraction.plan(a, b, y).explain(brief=True))
```

```text
solve(K, y)
  through_a_form  (K)
    disconnected_kronecker  (K)
      sqrt_factor_kron  (K)  [shared by solve(K, y), logdet(K)]
        cholesky  (K.nodes[0].value)  [shared by solve(K, y), logdet(K)]
        cholesky  (K.nodes[1].value)  [shared by solve(K, y), logdet(K)]
    multiply_kronecker  (K)
      apply_kron  (K)
        apply_product  (K.nodes[0].value)
          solve_triangular  (the square-root factor of K.nodes[0].value)
          solve_triangular  (the square-root factor of K.nodes[0].value, adjoint)
        apply_product  (K.nodes[1].value)
          solve_triangular  (the square-root factor of K.nodes[1].value)
          solve_triangular  (the square-root factor of K.nodes[1].value, adjoint)
logdet(K)
  through_a_form  (K)
    sqrt_factor_kron  (K)  [shared]
    logdet_congruent  (K)
      logabsdet_kron  (the square-root factor of K)
        logabsdet_leaf  (the square-root factor of K.nodes[0].value)
        logabsdet_leaf  (the square-root factor of K.nodes[1].value)
residual check for solve(K, y)
  apply_wire_contraction  (K)  [contraction path 1 of K]
```

The same holds for other shapes of network. A sum of outer products
$\sum_r u_{ir} u_{jr}$ is `"ir,jr->i|j"`, a low-rank matrix, and added to a
diagonal it is solved by the Woodbury identity on an $r \times r$ core.

```python
n, r = 2000, 4
d, u = rng.uniform(1.0, 2.0, n), rng.standard_normal((n, r))
y = jnp.asarray(rng.standard_normal(n))


@stx.compute
def diagonal_plus_contraction(d, u, y):
    K = stx.diag(d, stx.positive_definite) + stx.einsum("ir,jr->i|j", u, u)
    K_inv = stx.inv(K)
    return K_inv @ y, stx.logdet(K)


x, logdet = diagonal_plus_contraction(d, u, y)
used = {rule.name for rule in diagonal_plus_contraction.plan(d, u, y).rules_used}
print("Woodbury and the determinant lemma:", {"woodbury", "logdet_lowrank_update"} <= used)
```

```text
Woodbury and the determinant lemma: True
```

??? success "Checked against a dense solve"

    ```python
    dense = np.diag(d) + u @ u.T
    print("solve matches:", bool(np.allclose(x, np.linalg.solve(dense, y), rtol=1e-10)))
    print("log determinant matches:", bool(np.isclose(logdet, np.linalg.slogdet(dense)[1])))
    ```

    ```text
    solve matches: True
    log determinant matches: True
    ```

## Contractions and their derivatives

A contraction with no open index is a number. The trace of a product of three
matrices is `"ij,jk,ki->"`, and `stx.compute` evaluates it along a contraction
path chosen by the planner. Its derivative with respect to one factor is the
network with that factor cut out, the *environment* of the hole it leaves:

$$
\frac{\partial}{\partial D_{jk}} \sum_{ijk} C_{ij} D_{jk} E_{ki} = (E C)_{kj}.
$$

Structax derives the reverse pass this way, as contractions of the remaining
factors, rather than by differentiating the contraction path step by step.

```python
c, dd, e = (jnp.asarray(rng.standard_normal(shape)) for shape in ((5, 6), (6, 7), (7, 5)))


@stx.compute
def trace_of_product(c, d, e):
    return stx.einsum("ij,jk,ki->", c, d, e)


gradient = jax.grad(trace_of_product, argnums=1)(c, dd, e)
print("value matches tr(CDE):", bool(np.isclose(trace_of_product(c, dd, e), jnp.trace(c @ dd @ e))))
print("∂/∂D matches (EC)ᵀ:", bool(np.allclose(gradient, (e @ c).T)))
print(trace_of_product.plan(c, dd, e).explain(brief=True, derivative="reverse"))
```

```text
value matches tr(CDE): True
∂/∂D matches (EC)ᵀ: True
Primal
tensor_entries(K)
  contract_network  (K)  [contraction path 1 of K]

Reverse mode (cost includes a 3× estimate for backend VJP work)
tensor_entries(K)
  contract_pullback  (K)
```

`contract_pullback` is the analytical rule: for each factor it contracts the
cotangent with the rest of the network. The diagram of the primal plan shows the
contraction path, the cost of each step and the checks that guard the result
(`! finite`). It is Mermaid source, which renders in GitHub, Jupyter and most
documentation sites.

```python
print(trace_of_product.diagram(c, dd, e))
```

```text
flowchart LR
  v0["c: f64[n, m]"]
  v1["d: f64[p, q]"]
  v2["e: f64[r, s]"]
  v3["einsum<br/>210 FLOPs"]:::hot
  v4["einsum<br/>30 FLOPs<br/>! finite"]
  v5["output 0"]
  v1 --> v3
  v2 --> v3
  v0 --> v4
  v3 --> v4
  v4 --> v5
  classDef hot fill:#ffdfac,stroke:#a45a00,stroke-width:2px
```

## The density operator of a spin chain

The AKLT state is a ground state of the spin-1 chain with Hamiltonian
$\sum_j \big[\mathbf{S}_j \cdot \mathbf{S}_{j+1} + \tfrac13 (\mathbf{S}_j \cdot
\mathbf{S}_{j+1})^2\big]$. It is a matrix product state of bond dimension 2: the
amplitude of the configuration $(i_1, \dots, i_L) \in \{+, 0, -\}^L$ is

$$
\psi_{i_1 \cdots i_L} = u^\top A^{i_1} A^{i_2} \cdots A^{i_L} u,
\qquad
A^{+} = \sqrt{\tfrac23}\,\sigma^{+}, \quad
A^{0} = -\sqrt{\tfrac13}\,\sigma^{z}, \quad
A^{-} = -\sqrt{\tfrac23}\,\sigma^{-},
$$

where $u = (1, 0)^\top$. On an open chain the ground space is fourfold degenerate, one
state for each choice of the two edge vectors, and $u$ picks one. The density
operator $\rho = \psi\psi^{\mathsf H}$ has order $3^L$, and its entries are again a
product of small matrices,
$\rho_{(i_1 \ldots i_L), (j_1 \ldots j_L)} = \prod_k \big(A^{i_k} \otimes
\overline{A^{j_k}}\big)$ contracted with the boundaries. That is a tensor train
(a matrix product operator) with $3 \times 3$ site blocks and bond dimension 4.

```python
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
    return tensor_train(cores, stx.hermitian, stx.positive_semidefinite)
```

## Partial traces, checked on eight sites

For a subsystem $K$ of the sites and its complement $B$, the reduced density operator
is

$$
\rho_K = \operatorname{tr}_B \rho,
\qquad
(\rho_K)_{k k'} = \sum_{b} \rho_{(k, b), (k', b)} .
$$

On a tensor train the sum over a traced site replaces its core by the $4 \times 4$
matrix $\sum_i W[:, i, i, :]$, so tracing out $L - \ell$ sites costs a product of
small matrices. `stx.tensor_ops.partial_trace(op, shape=..., axes=...)` takes the sizes of the
factors and the factors to trace out, which need not be contiguous. With $L = 8$
the state vector has $3^8 = 6561$ entries, and $\rho_K$ for $K = \{1, 2, 5\}$ (sites
numbered from 0) can be
formed directly from it with `einsum`.

```python
small = 8
kept = (1, 2, 5)
traced = tuple(i for i in range(small) if i not in kept)
psi = reduce(lambda x, y: np.tensordot(x, y, axes=1), mps_cores(small))[0, ..., 0]
moved = np.moveaxis(psi, kept, range(len(kept))).reshape(3 ** len(kept), -1)
reference = moved @ moved.conj().T


@jax.jit
@stx.compute(limits=stx.Limits(max_dense_entries=27**2))
def reduced_small():
    rho = density_operator(small)
    return stx.linalg.dense_entries(
        stx.tensor_ops.partial_trace(rho, shape=(3,) * small, axes=traced)
    )


print("ambient order:", density_operator(small).shape[0])
print("reduced order:", reference.shape[0])
error = np.abs(reduced_small() - reference).max() / np.abs(reference).max()
print("partial trace matches einsum to 1e-13:", bool(error < 1e-13))
```

```text
ambient order: 6561
reduced order: 27
partial trace matches einsum to 1e-13: True
```

`Limits(max_dense_entries=27**2)` let the plan form the $27 \times 27$ result and nothing
larger: no matrix of order $3^8$ was built.

## Forty sites

With $L = 40$ the density operator has order $3^{40} \approx 1.2 \times 10^{19}$. Its
trace, $\lVert \psi \rVert^2$, needs no formed matrix at all. The reduced state of a
block of $\ell$ consecutive sites in the middle of the chain has order $3^\ell$; for
$\ell \le 5$ we form it and take its full spectrum, so the largest matrix in the plan
has $3^{10}$ entries.

```python
length = 40
blocks = range(1, 6)


def middle(block):
    start = (length - block) // 2
    return tuple(range(start)) + tuple(range(start + block, length))


SPECTRA = stx.Limits(max_dense_entries=3 ** (2 * 5))


@jax.jit
@stx.compute(limits=MATRIX_FREE)
def chain_norm():
    return stx.trace(density_operator(length))


@jax.jit
@stx.compute(limits=SPECTRA)
def block_spectra(scale):
    rho = scale * density_operator(length)
    return [
        stx.eigvals(stx.tensor_ops.partial_trace(rho, shape=(3,) * length, axes=middle(ell)))
        for ell in blocks
    ]


norm = chain_norm()
spectra = [np.asarray(s) for s in block_spectra(1 / norm)]
print(f"order of ρ: 3^{length} = {3**length:.3e}")
print(f"trace of ψψᴴ: {float(norm):.6f}")
print("trace of each reduced state is 1:", all(abs(s.sum() - 1) < 1e-12 for s in spectra))
```

```text
order of ρ: 3^40 = 1.216e+19
trace of ψψᴴ: 0.500000
trace of each reduced state is 1: True
```

The rank of $\rho_\ell$ is at most $2^2 = 4$, one factor of 2 for each bond cut by the
block. Its four nonzero eigenvalues have a closed form in the bulk of the chain,

$$
\lambda_1 = \tfrac14\big(1 + 3q\big), \qquad
\lambda_{2,3,4} = \tfrac14\big(1 - q\big), \qquad q = \big(-\tfrac13\big)^{\ell},
$$

so the von Neumann entropy $S(\rho_\ell) = -\sum_k \lambda_k \ln \lambda_k$ tends to
$2 \ln 2$ as $\ell$ grows: a block's entanglement with the rest of the chain is set by
its two boundaries, not by its length.

```python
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
```

```text
 ℓ   largest eigenvalues                     S(ρ_ℓ)
 1   0.333333  0.333333  0.333333  0.000000   1.098612
 2   0.333333  0.222222  0.222222  0.222222   1.368922
 3   0.259259  0.259259  0.259259  0.222222   1.384182
 4   0.259259  0.246914  0.246914  0.246914   1.386068
 5   0.251029  0.251029  0.251029  0.246914   1.386269
2 ln 2 = 1.386294
eigenvalues match the closed form to 1e-8: True
```

## Mixed states: sums of Kronecker products

Mixing in white noise gives $\rho_p = (1 - p)\,\hat\rho + p\,(I_3/3)^{\otimes L}$,
where $\hat\rho = \rho / \operatorname{tr}\rho$. The second term is a Kronecker
product of 40 small matrices, and `stx.tensor_ops.partial_trace` maps a sum to the sum of the
traced terms, each in its own structure. For $p > 0$ the reduced state has full rank,
and its entropy grows with $\ell$ instead of saturating: it now counts the noise in
the block as well as its entanglement.

```python
noise = 0.05


def mixed_state(scale, p):
    noise_term = stx.kron(*[stx.identity(3) / 3.0] * length)
    return (1 - p) * scale * density_operator(length) + p * noise_term


@jax.jit
@stx.compute(limits=SPECTRA)
def mixed_spectra(scale):
    rho = mixed_state(scale, noise)
    return [
        stx.eigvals(stx.tensor_ops.partial_trace(rho, shape=(3,) * length, axes=middle(ell)))
        for ell in blocks
    ]


mixed_entropy, errors = [], []
for ell, values in zip(blocks, mixed_spectra(1 / norm)):
    values = np.sort(np.asarray(values))[::-1]
    mixed_entropy.append(-np.sum(values * np.log(values)))
    q = (-1 / 3) ** ell
    pure = leading([(1 + 3 * q) / 4] + [(1 - q) / 4] * 3, 3**ell)
    errors.append(np.abs(values - ((1 - noise) * pure + noise / 3**ell)).max())
print("mixed spectra equal (1 - p) λ + p / 3^ℓ to 1e-8:", max(errors) < 1e-8)
print("entropies:", " ".join(f"{s:.4f}" for s in mixed_entropy))
```

```text
mixed spectra equal (1 - p) λ + p / 3^ℓ to 1e-8: True
entropies: 1.0986 1.5033 1.6349 1.7178 1.7835
```

For $p > 0$ the reduced state is positive definite, and linear systems with it need
only its action. For a block of $\ell = 8$ sites, of order $3^8 = 6561$, the plan
applies $\rho_8$ through the contracted train and the traced Kronecker term, and
conjugate gradients runs under `Limits(max_dense_entries=0)`. The state is a multiple
of the identity plus a term of rank at most four, so in exact arithmetic CG terminates
within five steps. The cell measures the relative residual $\lVert \rho_8 x - b
\rVert / \lVert b \rVert$ itself, and `stx.results` returns the solve with its
status and iteration count.

```python
ell = 8
b = jnp.asarray(rng.standard_normal(3**ell))


@jax.jit
def mixed_solve(scale, b):
    rho = mixed_state(scale, noise)
    reduced = stx.tensor_ops.partial_trace(rho, shape=(3,) * length, axes=middle(ell))
    reduced = stx.assume(reduced, stx.positive_definite)
    method = stx.methods.CG(rtol=1e-10, preconditioner=None)
    # The plan cannot yet re-apply ρ₈ independently for its own backward-error check,
    # so the residual is measured here instead.
    solve = stx.solve(reduced, b, method=method)
    x = stx.results(solve, limits=MATRIX_FREE, verify_residuals=False)
    residual = stx.compute(reduced @ x.value, limits=MATRIX_FREE) - b
    return x.ok, x.diagnostics.iterations, jnp.linalg.norm(residual) / jnp.linalg.norm(b)


ok, iterations, residual = mixed_solve(1 / norm, b)
print("solve ok:", bool(ok), "| CG steps ≤ 5:", bool(iterations <= 5))
print("relative residual < 1e-10:", bool(residual < 1e-10))
```

```text
solve ok: True | CG steps ≤ 5: True
relative residual < 1e-10: True
```

![Reduced states of ℓ middle sites of a 40-site AKLT chain](../figures/examples/tensor-aklt-blocks-light.svg#only-light)
![Reduced states of ℓ middle sites of a 40-site AKLT chain](../figures/examples/tensor-aklt-blocks-dark.svg#only-dark)

## CP unfoldings

A rank-$R$ CP tensor $T_{ijkl} = \sum_{r} w_r\, a_{ir} b_{jr} c_{kr} d_{lr}$ is
stored as four factor matrices. Grouping modes $(1, 2)$ into rows and $(3, 4)$ into
columns gives the unfolding

$$
M = (A \odot B)\, \operatorname{diag}(w)\, (C \odot D)^{\top},
$$

where $\odot$ is the column-wise Kronecker (Khatri–Rao) product. `stx.tensor_ops.cp_unfold`
keeps $M$ as the factors. Its action passes through the $R$-dimensional coefficient
space, its Frobenius norm is
$\lVert M \rVert_F^2 = w^{\mathsf H} \big(A^{\mathsf H}A \ast B^{\mathsf H}B \ast
C^{\mathsf H}C \ast D^{\mathsf H}D\big)\, w$ with $\ast$ the entrywise product, and
the Gram operator $M^{\mathsf H} M$ is applied through an $R \times R$ matrix. A
ridge fit, $(M^{\mathsf H}M + \lambda I)\,x = M^{\mathsf H} y$, and a minimum-norm
least-squares fit use only these actions. With modes of sizes
$(10, 12, 15, 20)$, $M$ is $120 \times 300$ and can be checked against `einsum`.

```python
sizes, rank, ridge = (10, 12, 15, 20), 6, 1e-2
factors = [jnp.asarray(rng.standard_normal((n, rank)) / np.sqrt(n)) for n in sizes]
weights = jnp.asarray(rng.uniform(1.0, 2.0, rank))
dense_m = np.einsum("r,ir,jr,kr,lr->ijkl", weights, *factors).reshape(120, 300)
x = jnp.asarray(rng.standard_normal(300))
y = jnp.asarray(rng.standard_normal(120))


@jax.jit
def cp_queries(factors, weights, x, y):
    m = stx.tensor_ops.cp_unfold(factors, weights, row_modes=(0, 1))
    gram = m.H @ m
    rhs = stx.compute(m.H @ y, limits=MATRIX_FREE)
    cg = stx.methods.CG(rtol=1e-12, preconditioner=None)
    queries = (
        m @ x,
        stx.norm(m),
        stx.diagonal(gram),
        stx.solve(gram + ridge * stx.identity(300), rhs, method=cg),
        stx.lstsq(m, y, method=stx.methods.LSMR(rtol=1e-12)),
    )
    return stx.compute(queries, limits=MATRIX_FREE)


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
```

```text
          M x matches einsum to 1e-10: True
        ‖M‖_F matches einsum to 1e-10: True
   diag(Mᴴ M) matches einsum to 1e-10: True
    ridge fit matches einsum to 1e-10: True
least squares matches einsum to 1e-10: True
```

The diagonal of $M^{\mathsf H}M$, the squared column norms, is assembled one column
at a time; the other four queries use only actions of the factors.

## Gradients and batches

The queries are differentiable in the factors. The gradient of the residual
$\tfrac12 \lVert M x - y \rVert^2$ with respect to all four factor matrices agrees
with the gradient of the same loss written with a dense `einsum`.

```python
def loss(factors):
    m = stx.tensor_ops.cp_unfold(factors, weights, row_modes=(0, 1))
    residual = stx.compute(m @ x, limits=MATRIX_FREE) - y
    return 0.5 * jnp.sum(residual**2)


def dense_loss(factors):
    t = jnp.einsum("r,ir,jr,kr,lr->ijkl", weights, *factors).reshape(120, 300)
    return 0.5 * jnp.sum((t @ x - y) ** 2)


grads = jax.jit(jax.grad(loss))(factors)
expected = jax.grad(dense_loss)(factors)
error = max(float(jnp.abs(g - e).max() / jnp.abs(e).max()) for g, e in zip(grads, expected))
print("gradient matches the dense loss to 1e-12:", bool(error < 1e-12))
```

```text
gradient matches the dense loss to 1e-12: True
```

`stx.batch` maps one query over a leading batch axis of its inputs. Here it computes
the Frobenius norms of sixteen CP tensors of shape $6 \times 7 \times 8$ in one plan.

```python
count = 16
stacked = [jnp.asarray(rng.standard_normal((count, n, 3))) for n in (6, 7, 8)]


def unfolded_norm(a, b, c):
    return stx.norm(stx.tensor_ops.cp_unfold((a, b, c), row_modes=(2, 0)))


@jax.jit
@stx.compute(limits=MATRIX_FREE)
def batched_norms(a, b, c):
    return stx.batch(unfolded_norm, a, b, c)


norms = batched_norms(*stacked)
dense_norms = np.linalg.norm(np.einsum("bir,bjr,bkr->bijk", *stacked).reshape(count, -1), axis=1)
print("batched norms:", norms.shape, "| match einsum:", bool(np.allclose(norms, dense_norms)))
```

```text
batched norms: (16,) | match einsum: True
```

## A CP unfolding with 3.6 × 10¹⁰ entries

With modes of sizes $(300, 400, 500, 600)$ and rank 8, $M$ is $120{,}000 \times
300{,}000$, about 290 GB in double precision, while its factors and weights hold 14,408 numbers.
The action, norm, ridge fit and least-squares fit run with `MATRIX_FREE`; the only
long arrays are the vectors themselves. Raising each mode size tenfold makes them
$3 \times 10^7$ entries long, 240 MB each, the scale at which a GPU runtime pays off;
the defaults keep the CPU run short.

```python
sizes, rank = (300, 400, 500, 600), 8
factors = [jnp.asarray(rng.standard_normal((n, rank)) / np.sqrt(n)) for n in sizes]
weights = jnp.asarray(rng.uniform(1.0, 2.0, rank))
x = jnp.asarray(rng.standard_normal(500 * 600))
y = jnp.asarray(rng.standard_normal(300 * 400))


@jax.jit
def large_cp(factors, weights, x, y):
    m = stx.tensor_ops.cp_unfold(factors, weights, row_modes=(0, 1))
    rhs = stx.compute(m.H @ y, limits=MATRIX_FREE)
    cg = stx.methods.CG(rtol=1e-10, preconditioner=None)
    queries = (
        m @ x,
        stx.norm(m),
        stx.solve(m.H @ m + ridge * stx.identity(m.shape[1]), rhs, method=cg),
        stx.lstsq(m, y, method=stx.methods.LSMR(rtol=1e-10)),
    )
    results = stx.results(queries, limits=MATRIX_FREE)
    return [r.value for r in results], [r.ok for r in results]


values, oks = large_cp(factors, weights, x, y)
shape = (300 * 400, 500 * 600)
print("M:", shape, f"= {shape[0] * shape[1]:.1e} entries")
print("stored entries:", sum(f.size for f in factors) + weights.size)
print("all four queries ok:", all(bool(ok) for ok in oks))
print("ridge fit length:", values[2].shape[0], "| least-squares fit length:", values[3].shape[0])
```

```text
M: (120000, 300000) = 3.6e+10 entries
stored entries: 14408
all four queries ok: True
ridge fit length: 300000 | least-squares fit length: 300000
```

## Tucker unfoldings and their singular values

A Tucker tensor $T = G \times_1 U_1 \times_2 U_2 \times_3 U_3$ has a small core $G$
and one factor per mode. Its unfolding with mode 2 as rows is
$U_2\, G_{(2)}\, (U_1 \otimes U_3)^{\top}$, which `stx.tensor_ops.tucker_unfold` keeps as that
product. When the factors have orthonormal columns, as in a higher-order SVD, they
leave the singular values unchanged, so the singular values of the unfolding are
those of the $6 \times 35$ core unfolding $G_{(2)}$. Passing the factors through
`stx.orthonormal` states this promise. With mode sizes $(800, 900, 1000)$ the
unfolding is $900 \times 800{,}000$.

```python
sizes, core_shape = (800, 900, 1000), (5, 6, 7)
bases = [
    jnp.asarray(np.linalg.qr(rng.standard_normal((n, r)))[0]) for n, r in zip(sizes, core_shape)
]
core = jnp.asarray(rng.standard_normal(core_shape))


@jax.jit
@stx.compute(limits=MATRIX_FREE)
def tucker_queries(core, bases):
    m = stx.tensor_ops.tucker_unfold(core, [stx.orthonormal(u) for u in bases], row_modes=1)
    return stx.svdvals(m), stx.norm(m)


singular, frobenius = tucker_queries(core, bases)
shape = (900, 800 * 1000)
core_unfolding = np.moveaxis(np.asarray(core), 1, 0).reshape(6, -1)
expected = np.linalg.svd(core_unfolding, compute_uv=False)
print("unfolding:", shape)
print("leading singular values:", " ".join(f"{s:.4f}" for s in singular[:6]))
print("equal to those of the core unfolding:", bool(np.allclose(singular[:6], expected)))
print("remaining singular values are zero:", bool(np.abs(singular[6:]).max() < 1e-12))
print("‖M‖_F equals ‖G‖_F:", bool(np.isclose(frobenius, np.linalg.norm(core))))
```

```text
unfolding: (900, 800000)
leading singular values: 7.6937 6.8448 6.4069 5.6011 4.4829 4.3030
equal to those of the core unfolding: True
remaining singular values are zero: True
‖M‖_F equals ‖G‖_F: True
```

## Reordering axes

Unfoldings that differ only in the order of their row modes differ by a permutation of
rows. `stx.tensor_ops.axis_permutation(shape, axes)` is the operator taking a vector, reshaped
to `shape`, to its transpose by `axes`, flattened again; it is applied by a reshape
and a transpose, with no index array. For two axes it is the commutation matrix
$K$ with $K \operatorname{vec}(X) = \operatorname{vec}(X^{\top})$, which also swaps
Kronecker factors: $K (A \otimes B) K^{\top} = B \otimes A$.

```python
a_small, b_small = rng.standard_normal((4, 4)), rng.standard_normal((5, 5))
commutation = stx.tensor_ops.axis_permutation((4, 5), (1, 0))
swapped = commutation @ stx.kron(stx.dense(a_small), stx.dense(b_small)) @ commutation.T

f = [jnp.asarray(rng.standard_normal((n, 3))) for n in (6, 7, 8)]
rows_02 = stx.tensor_ops.cp_unfold(f, row_modes=(0, 2))
rows_20 = stx.tensor_ops.cp_unfold(f, row_modes=(2, 0))
reorder = stx.tensor_ops.axis_permutation((6, 8), (1, 0))
v, w = rng.standard_normal(20), rng.standard_normal(7)
swapped_v, permuted, direct = stx.compute(
    (swapped @ v, reorder @ rows_02 @ w, rows_20 @ w), limits=MATRIX_FREE
)
print("K (A ⊗ B) Kᵀ = B ⊗ A:", bool(np.allclose(swapped_v, np.kron(b_small, a_small) @ v)))
print("P M_(0,2) = M_(2,0):", bool(np.allclose(permuted, direct)))
```

```text
K (A ⊗ B) Kᵀ = B ⊗ A: True
P M_(0,2) = M_(2,0): True
```

## What the factored forms store

The figure compares entries stored by each operator in this notebook with the entries
of the matrix it represents, as the number of sites or modes $d$ grows: on the left
the AKLT density operator, on the right a $d$-way tensor with modes of size 50,
unfolded with half of its modes as rows.

![Stored entries against the entries of the represented matrix](../figures/examples/tensor-storage-light.svg#only-light)
![Stored entries against the entries of the represented matrix](../figures/examples/tensor-storage-dark.svg#only-dark)

Storage of the train and of the CP factors grows linearly in $d$, against the
exponential growth of the matrix. A Tucker core grows exponentially too, at the
smaller base of the core size.

## References

- I. Affleck, T. Kennedy, E. H. Lieb and H. Tasaki, *Rigorous results on valence-bond
  ground states in antiferromagnets*, Phys. Rev. Lett. 59 (1987).
- M. Fannes, B. Nachtergaele and R. F. Werner, *Finitely correlated states on quantum
  spin chains*, Commun. Math. Phys. 144 (1992).
- H. Fan, V. Korepin and V. Roychowdhury, *Entanglement in a valence-bond solid
  state*, Phys. Rev. Lett. 93 (2004).
- T. G. Kolda and B. W. Bader, *Tensor decompositions and applications*, SIAM Rev.
  51 (2009).
- L. De Lathauwer, B. De Moor and J. Vandewalle, *A multilinear singular value
  decomposition*, SIAM J. Matrix Anal. Appl. 21 (2000).
- J. R. Magnus and H. Neudecker, *The commutation matrix: some properties and
  applications*, Ann. Statist. 7 (1979).
