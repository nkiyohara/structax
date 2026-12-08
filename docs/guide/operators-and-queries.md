# Operators and queries

An operator is an expression for a linear map; a query is a quantity of one. Every
operator composes with every other through sums, products, Kronecker products and
blocks, and every query applies to the result.

## Operators

Each table lists a group of builders. The [API reference](../reference/operators.md)
has their signatures; this page shows how they combine.

Stored matrices hold their entries, or define them from a few numbers.

| Builder | Matrix |
|---|---|
| [`dense(M)`][structax.dense], [`diag(d)`][structax.diag], [`identity(n)`][structax.identity], [`identity_like(A)`][structax.identity_like] | A stored array, a diagonal, the identity |
| [`triangular(M)`][structax.triangular], [`orthonormal(Q)`][structax.orthonormal] | Triangular; orthonormal columns |
| [`permutation(p)`][structax.permutation], [`select(indices, n)`][structax.select], [`axis_permutation(shape, axes)`][structax.axis_permutation] | A permutation; rows of the identity; a transposition of tensor axes |
| [`low_rank(U, V)`][structax.low_rank] | $U V^{\mathsf H}$, or $U U^{\mathsf H}$ without `V` |
| [`sparse_sketch((m, n), key=key)`][structax.sparse_sketch] | A sparse random sign embedding |

Banded and displacement-structured matrices use linear storage when bandwidth, block
size and displacement rank remain fixed.

| Builder | Matrix |
|---|---|
| [`banded(bands, offsets)`][structax.banded] | Banded, one array per diagonal |
| [`toeplitz(c, row=r)`][structax.toeplitz], [`circulant(c)`][structax.circulant], [`hankel(c, row=r)`][structax.hankel] | Toeplitz; circulant; Hankel |
| [`tridiagonal_toeplitz(n, d, off)`][structax.tridiagonal_toeplitz], [`reflective_tridiagonal(n, d, off)`][structax.reflective_tridiagonal] | Symmetric tridiagonal stencils, with Dirichlet or reflecting ends |
| [`block_banded(...)`][structax.block_banded], [`block_tridiagonal(...)`][structax.block_tridiagonal] | Block-banded, with block Cholesky, LU and cyclic reduction |
| [`block_bidiagonal(diagonal, off_diagonal)`][structax.block_bidiagonal] | Block bidiagonal, from arrays or from structured blocks such as `diag + low_rank` and [`kron`][structax.kron] |
| [`block_toeplitz(column, row=...)`][structax.block_toeplitz], [`bttb(kernel, shape=...)`][structax.bttb], [`bccb(kernel)`][structax.bccb] | Block and multilevel Toeplitz and circulant |
| [`cauchy_like(...)`][structax.cauchy_like], [`toeplitz_to_cauchy_like(...)`][structax.toeplitz_to_cauchy_like] | Displacement structure, factored by pivoted GKO |

Composites build a larger operator from smaller ones without forming it.

| Builder | Matrix |
|---|---|
| `A + B`, `A @ B`, `c * A`, [`A.H`][structax.operators.Operator.H], [`A.T`][structax.operators.Operator.T], `A[rows, cols]` | Sum, product, scaling, adjoint, transpose, submatrix |
| [`kron(A, B, ...)`][structax.kron], [`kron_sum(A, B, ...)`][structax.kron_sum] | Kronecker product; Kronecker sum along separate axes |
| [`rowwise_kron(L, R)`][structax.operators.rowwise_kron.rowwise_kron] | Row $i$ is $L_{i,:} \otimes R_{i,:}$ |
| [`block([[A, B], [C, D]])`][structax.block], [`block_diag(A, B)`][structax.block_diag] | Block matrix; direct sum |
| [`direct_sum(f, *arrays)`][structax.direct_sum] | One small operator per index of a leading axis, as a direct sum |
| [`hadamard(A, B)`][structax.hadamard] | Entrywise product |
| [`inv(A)`][structax.inv], [`pinv(A)`][structax.pinv], [`null_space(A)`][structax.null_space], [`orth_complement(A)`][structax.orth_complement], [`polar(A)`][structax.polar] | Inverse, pseudoinverse, kernel and cokernel projectors, polar factor |
| [`sqrt(A)`][structax.sqrt], [`exp(A)`][structax.exp], [`log(A)`][structax.log], [`power(A, p)`][structax.power], [`singular_value_function(A, f)`][structax.singular_value_function] | [Functions](../reference/functions.md) of a square operator or of its singular values |
| [`partial_trace(A, shape=, axes=)`][structax.partial_trace], [`cp_unfold(...)`][structax.cp_unfold], [`tucker_unfold(...)`][structax.tucker_unfold] | A partial trace; CP and Tucker unfoldings, with `row_modes=` naming the row modes |

Sparse, state-space and hierarchical operators carry a pattern the planner can use.

| Builder | Matrix |
|---|---|
| [`sparse(values, rows, cols, shape)`][structax.sparse] | Coordinate sparse, applied by its entries |
| [`static_sparse(...)`][structax.static_sparse] | A fixed pattern with symbolic analysis: sparse Cholesky, $LDL^{\mathsf H}$, selected inversion |
| [`semiseparable(...)`][structax.semiseparable], [`causal_ssm(a, b, c, d)`][structax.causal_ssm] | Semiseparable; a time-varying causal state-space map, solved row by row or, with a static `chunk_size` such that 1 < `chunk_size` < n, in parallel blocks |
| [`block_causal_ssm(a, b, c, d)`][structax.block_causal_ssm] | A causal state-space map with a vector state and structured transitions |
| [`lti_ssm(transition, b, c, length=L)`][structax.lti_ssm] | A time-invariant state-space convolution |
| [`hodlr(...)`][structax.hodlr], [`hss(...)`][structax.hss] | Hierarchical low rank, with hierarchical Cholesky and ULV |

Matrix-free operators are known only by their action.

| Builder | Matrix |
|---|---|
| [`tiled_kernel(k, X, Y)`][structax.tiled_kernel] | $k(x_i, y_j)$, evaluated tile by tile, never stored |
| [`convolve(kernel, input_shape, boundary=...)`][structax.convolve] | Multidimensional convolution |
| [`fourier(n)`][structax.fourier], [`sine(n)`][structax.sine], [`cosine(n)`][structax.cosine], [`wavelet(n)`][structax.wavelet] | Unitary Fourier, sine, cosine and periodic wavelet transforms |
| [`linear(f, shape, dtype)`][structax.linear] | A linear function |
| [`jacobian(f, x)`][structax.jacobian], [`hessian(f, x)`][structax.hessian] | The Jacobian or Hessian of a function at a point |
| [`tensor_train(cores)`][structax.tensor_train] | A matrix product operator |

[`stx.assume(A, stx.positive_definite)`][structax.assume] adds a promise to any expression; the builders
take properties as trailing arguments, as in `stx.diag(d, stx.positive_definite)`.
[State space and control](state-space-and-control.md) covers the causal state-space
builders in depth.

## A diagonal plus a low-rank term

`stx.diag(d) + stx.low_rank(U)` is a sum of two operators. Nothing in Structax solves
"diagonal plus low rank" as one kind; the Woodbury identity is a rule about any sum
in which one term is a low-rank product, and the matrix determinant lemma is its
counterpart for [`logdet`][structax.logdet].

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
n, r = 500, 5
d = rng.uniform(1.0, 2.0, n)
U = rng.standard_normal((n, r))
y = jnp.asarray(rng.standard_normal(n))

K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)
queries = (stx.solve(K, y), stx.logdet(K))
x, logdet = stx.compute(queries)

dense = np.diag(d) + U @ U.T
np.testing.assert_allclose(x.value, np.linalg.solve(dense, y), rtol=1e-9)
np.testing.assert_allclose(logdet.value, np.linalg.slogdet(dense)[1], rtol=1e-12)
print(x.status_name, logdet.status_name)
print(stx.plan(queries).cost())
```

```text
OK OK
stage | flops | stored entries | depth
factor | 35672 | 12185 | 27
solve(K, y) | 7694 | 3144 | 31
logdet(K) | 2042 | 1039 | 28
checks | 27072 | 12597 | 102
```

The only matrix formed is the $r \times r$ capacitance matrix, and its Cholesky factor
serves both queries, so the work is linear in $n$.
[How it works](../concepts/how-it-works.md) prints this plan as a tree and reads it
line by line.

## A Kronecker product of a banded and a circulant matrix

Each factor of a Kronecker product is planned on its own terms: the banded factor by a
banded Cholesky, the circulant one by the Fourier transform. The log determinant reads
both off the same factorizations.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(1)
m, n = 20, 32
main, off = 4.0 + rng.uniform(0.0, 1.0, m), -np.ones(m - 1)
T = stx.banded((off, main, off), (-1, 0, 1), stx.positive_definite)
c = np.zeros(n)
c[[0, 1, -1]] = 3.0, -1.0, -1.0
C = stx.circulant(c, stx.positive_definite)
K = stx.kron(T, C)
y = jnp.asarray(rng.standard_normal(m * n))
queries = (stx.solve(K, y), stx.logdet(K))
x, logdet = stx.compute(queries)

dense_C = np.stack([np.roll(c, k) for k in range(n)], axis=1)
dense = np.kron(np.diag(main) + np.diag(off, 1) + np.diag(off, -1), dense_C)
np.testing.assert_allclose(x.value, np.linalg.solve(dense, y), rtol=1e-10)
np.testing.assert_allclose(logdet.value, np.linalg.slogdet(dense)[1], rtol=1e-12)
print(stx.explain(queries, names={K: "K", T: "T", C: "C"}, brief=True))
```

```text
solve(K, y)
  apply_kron  (K)
    through_a_form  (T)
      banded_cholesky  (T)  [shared by solve(K, y), logdet(K)]
      apply_product  (T)
        solve_banded_triangular  (the root of T)
        solve_banded_triangular  (the root of T, adjoint)
    through_a_form  (C)
      diagonalize_circulant  (C)  [shared by solve(K, y), logdet(K)]
      apply_product  (C)
        apply_leaf  (the eigenvectors of C, adjoint)
        solve_diagonal  (the eigenvalues of C)
        apply_leaf  (the eigenvectors of C)
logdet(K)
  logdet_kron  (K)
    logabsdet_from_slogdet  (T)
      slogdet_from_logdet  (T)
        through_a_form  (T)
          banded_cholesky  (T)  [shared]
          logdet_congruent  (T)
            logabsdet_banded_triangular  (the root of T)
              diagonal_structured  (the root of T)
              logabsdet_leaf  (within the root of T)
    logabsdet_from_slogdet  (C)
      slogdet_from_logdet  (C)
        through_a_form  (C)
          diagonalize_circulant  (C)  [shared]
          logdet_congruent  (C)
            logabsdet_unitary  (the eigenvectors of C)
```

## A block bidiagonal operator with structured blocks

[`stx.block_bidiagonal`][structax.block_bidiagonal] takes its diagonal and off-diagonal blocks as 3D arrays or as
operators. Diagonal blocks given as a 3D array are read like [`stx.triangular`][structax.triangular]: only the
triangle selected by `lower` is used. For full diagonal blocks, pass operators such as
[`stx.dense`][structax.dense]. With operators, each block keeps its own structure, and here the diagonal
blocks are diagonal and the couplings a diagonal plus a low-rank term, so nothing is
formed under [`stx.Limits(form=0)`][structax.Limits]:

```python
import jax
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
n, b, r = 4, 100, 2  # blocks, block size, rank of each coupling
diagonal = [stx.diag(rng.uniform(1.0, 2.0, b)) for _ in range(n)]
coupling = [
    stx.diag(rng.uniform(-0.3, 0.3, b))
    + stx.low_rank(rng.normal(size=(b, r)) / 10, rng.normal(size=(b, r)) / 10)
    for _ in range(n - 1)
]
A = stx.block_bidiagonal(diagonal, coupling, stx.invertible)  # lower by default
y = rng.normal(size=n * b)
queries = (stx.solve(A, y), stx.logabsdet(A))
x, logabsdet = stx.unwrap(stx.compute(queries, limits=stx.Limits(form=0)))

dense = stx.compute(stx.matrix(A), limits=stx.Limits(form=(n * b) ** 2)).value
np.testing.assert_allclose(x, np.linalg.solve(dense, y), rtol=1e-10)
np.testing.assert_allclose(logabsdet, np.linalg.slogdet(dense)[1], rtol=1e-12)
print(stx.explain(queries, limits=stx.Limits(form=0), names={A: "A"}, brief=True))
```

```text
solve(A, y)
  solve_dplr_block_bidiagonal  (A)
logabsdet(A)
  logabsdet_from_slogdet  (A)
    slogdet_structured_block_bidiagonal  (A)
      slogdet_leaf  (A.diagonal[0])
      slogdet_leaf  (A.diagonal[1])
      slogdet_leaf  (A.diagonal[2])
      slogdet_leaf  (A.diagonal[3])
```

The log determinant needs only the diagonal blocks. The solve depends on where it runs.
On a JAX GPU or TPU, with at least 64 blocks, diagonal pivots without promises and
diagonal-plus-low-rank couplings, it tries an exact structured cyclic reduction. That
reduction keeps the growing ranks exactly, with no truncation, and checks range and
residual at run time, falling back to substitution when a check fails. Everywhere else,
including the CPU, other backends, short chains such as the $n = 4$ here, and other
blocks such as [`kron`][structax.kron], [`banded`][structax.banded] or dense ones, the solve is block substitution, with
each diagonal block's own solve and each coupling's own product. Structured Jacobians of this shape also work
in [`implicit.find_root`](../reference/implicit.md) and [`implicit.minimize`][structax.implicit.minimize].

## Selections and axis permutations

[`stx.select(indices, n)`][structax.select] is the $k \times n$ matrix whose rows are rows of the identity,
so $S A S^{\mathsf H}$ is the submatrix of $A$ on those indices. With `distinct=True` the
indices are promised pairwise distinct, and a principal submatrix of a diagonal is
again diagonal; each execution checks the promise, and duplicate or out-of-range indices
give `VIOLATED`. Without it, repeated rows keep their off-diagonal correlations. A static
`slice(start, stop)` or `range(start, stop)` selects a contiguous block, and principal
slices of banded, Toeplitz and semiseparable operators keep their storage.

[`stx.axis_permutation(shape, axes)`][structax.axis_permutation] transposes the axes of a tensor flattened in
row-major order: for `shape=(m, n)` and `axes=(1, 0)` it is the commutation matrix,
$\operatorname{vec}(X) \mapsto \operatorname{vec}(X^{\mathsf T})$. It stores the
dimensions only and applies by reshape and transpose; it is orthogonal, so its
[`logabsdet`][structax.logabsdet] is exactly zero and its sign is the parity of the axis permutation.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(9)
d = rng.uniform(1.0, 2.0, 8)
D = stx.diag(d, stx.positive_definite)
S = stx.select(np.array([1, 4, 6]), 8, distinct=True)
B = S @ D @ S.H  # a principal submatrix of a diagonal is diagonal
query = stx.solve(B, jnp.ones(3))
x = stx.compute(query, limits=stx.Limits(form=0))
np.testing.assert_allclose(x.value, 1 / d[[1, 4, 6]])

P = stx.axis_permutation((3, 4), (1, 0))  # vec(X) to vec(Xᵀ), row-major
X = rng.standard_normal((3, 4))
y = stx.compute(stx.apply(P, jnp.asarray(X.ravel())), limits=stx.Limits(form=0))
np.testing.assert_allclose(y.value, X.T.ravel())
print(x.status_name, P.shape, float(stx.compute(stx.logabsdet(P)).value))
print(stx.explain(query, limits=stx.Limits(form=0), names={B: "B"}, brief=True))
```

```text
OK (12, 12) 0.0
solve(B, y)
  through_a_form  (B)
    select_diagonal  (B)
    solve_diagonal  (the diagonal of B)
```

Builders that take no arrays, such as `select` with a `slice`, use the selected
backend; for PyTorch, build them inside [`with stx.use_backend("torch"):`][structax.use_backend].

## Row-wise Kronecker products

[`stx.rowwise_kron(L, R)`][structax.operators.rowwise_kron.rowwise_kron] stores two arrays with $N$ rows and represents the
$N \times d_1 d_2$ matrix whose row $i$ is $L_{i,:} \otimes R_{i,:}$, with the right
index varying fastest (the face-splitting product, a transposed Khatri–Rao product).
Its actions contract the reshaped argument with both factors and never form the matrix.
The Gram action $R^{\mathsf H} W R$ with diagonal $W$, and the diagonals of
$R R^{\mathsf H}$ and $R^{\mathsf H} W R$, are read from the factors under
[`Limits(form=0)`][structax.Limits]:

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(10)
N, p, q = 1000, 3, 4
left, right = rng.standard_normal((N, p)), rng.standard_normal((N, q))
R = stx.rowwise_kron(jnp.asarray(left), jnp.asarray(right))  # row i is left[i] ⊗ right[i]
w = jnp.asarray(rng.uniform(1.0, 2.0, N))
W = stx.diag(w, stx.positive_definite)
queries = (stx.diagonal(R @ R.H), stx.diagonal(R.H @ W @ R))
scores, gram = stx.compute(queries, limits=stx.Limits(form=0))

dense = np.einsum("ni,nj->nij", left, right).reshape(N, p * q)
np.testing.assert_allclose(scores.value, np.sum(dense**2, axis=1), rtol=1e-12)
np.testing.assert_allclose(gram.value, np.einsum("n,ni,ni->i", w, dense, dense), rtol=1e-12)
print(R.shape, scores.status_name, gram.status_name)
```

```text
(1000, 12) OK OK
```

## Low-rank updates without forming them

For an isometric $U$ (columns promised orthonormal) and a scalar $\sigma$,

$$
A = \sigma I + U \operatorname{diag}(d)\, U^{\mathsf H}
$$

has eigenvalues $\sigma + d_i$ on the range of $U$ and $\sigma$ on its orthogonal
complement. Solves, log determinants, inverse diagonals and samples use this thin
spectrum and never form a square matrix, at $O(nr)$ per vector and $O(r)$ for the log
determinant. Log determinants, samples and the positive definite promise need
$\sigma > 0$ and $\sigma + d_i > 0$; solves and inverse diagonals accept any nonzero
real or complex shifted spectrum. Dynamic values are checked when the plan runs.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(11)
n, r = 2000, 4
Q, _ = np.linalg.qr(rng.standard_normal((n, r)))
U = stx.orthonormal(jnp.asarray(Q))
d = jnp.asarray(rng.uniform(1.0, 3.0, r))
A = stx.assume(0.5 * stx.identity(n) + U @ stx.diag(d) @ U.H, stx.positive_definite)
y = jnp.asarray(rng.standard_normal(n))
queries = (stx.solve(A, y), stx.logdet(A), stx.diagonal(stx.inv(A)))
x, logdet, variances = stx.compute(queries, limits=stx.Limits(form=0))

np.testing.assert_allclose(x.value, 2 * y - Q @ ((2 - 1 / (0.5 + d)) * (Q.T @ y)), rtol=1e-10)
np.testing.assert_allclose(logdet.value, (n - r) * np.log(0.5) + np.log(0.5 + d).sum(), rtol=1e-12)
print(x.status_name, logdet.status_name, variances.status_name)
print(stx.explain(queries[1], limits=stx.Limits(form=0), names={A: "A"}, brief=True))
```

```text
OK OK OK
logdet(A)
  logdet_shifted_thin  (A)
    diagonal_stored  (A.terms[1].factors[1])
```

When $A$ is invertible, the push-through identity

$$
(A + U C U^{\mathsf H})^{-1} U = A^{-1} U (I + C U^{\mathsf H} A^{-1} U)^{-1}
$$

solves a small $k \times k$ system instead of the $n \times n$ one, and the plan checks
the answer against the updated operator as written. The plan sees the identity only
while $U$ and the product with it remain symbolic: an array computed eagerly, such as
`X.T @ b`, has lost that structure. Write `U = stx.dense(X.T)` and keep `U @ b` in the
expression.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(12)
n, k = 500, 3
a = rng.uniform(1.0, 2.0, n)
A = stx.diag(jnp.asarray(a), stx.positive_definite)
X = rng.standard_normal((k, n))
U = stx.dense(jnp.asarray(X.T))  # n x k, kept symbolic
C = stx.diag(jnp.ones(k), stx.positive_definite)
b = jnp.asarray(rng.standard_normal(k))
query = stx.apply(stx.inv(A + U @ C @ U.H) @ U, b)
z = stx.compute(query, limits=stx.Limits(form=k * k))

dense = np.diag(a) + X.T @ X
np.testing.assert_allclose(z.value, np.linalg.solve(dense, X.T @ b), rtol=1e-10)
rule = stx.explain(query, limits=stx.Limits(form=k * k), brief=True).splitlines()[1].split()[0]
print(z.status_name, rule)
```

```text
OK apply_push_through
```

## Queries

| Query | Quantity |
|---|---|
| [`solve(A, b)`][structax.solve], [`lstsq(A, b)`][structax.lstsq] | $A^{-1} b$; minimum-norm least squares $A^{+} b$ |
| [`compatible_solve(A, b, kernel=N)`][structax.compatible_solve] | The solution of $A x = b$ with $N^{\mathsf H} x = 0$, for Hermitian $A$ with kernel basis $N$ |
| [`logdet(A)`][structax.logdet], [`logabsdet(A)`][structax.logabsdet], [`slogdet(A)`][structax.slogdet] | $\log\det A$; $\log\lvert\det A\rvert$; phase and $\log\lvert\det A\rvert$ |
| [`diagonal(A)`][structax.diagonal], [`trace(A)`][structax.trace] | Diagonal and trace of any expression, such as `diagonal(inv(K))` |
| [`matrix(A)`][structax.matrix], [`entries(A, rows, cols)`][structax.entries] | All entries of $A$, within the plan's limits; selected entries |
| [`quad(A, b)`][structax.quad] | $b^{\mathsf H} A b$, such as `quad(inv(K), y)` |
| [`norm(A, ord)`][structax.norm], [`cond(A, ord)`][structax.cond], [`rcond(A)`][structax.rcond] | Frobenius or spectral norm; condition number in the 1-norm or 2-norm |
| [`inertia(A)`][structax.inertia] | Numbers of positive, negative and zero eigenvalues of Hermitian $A$ |
| [`root(A)`][structax.root], [`sample(A, key, count=None)`][structax.sample] | A square $S$ with $A = S S^{\mathsf H}$; draws $S z$ from $\mathcal N(0, A)$ |
| [`eigvals(A)`][structax.eigvals], [`eigenpairs(A, k=None, metric=None)`][structax.eigenpairs] | Eigenvalues; eigenvalues and unit-norm right eigenvectors (orthonormal for Hermitian or normal problems; with `metric=M`, Hermitian $A$ and positive definite $M$, $A V = M V \Lambda$ and $V^{\mathsf H} M V = I$) |
| [`svdvals(A)`][structax.svdvals], [`singular_triplets(A, k=None, left_metric=M, right_metric=N)`][structax.singular_triplets] | Singular values; a thin SVD $(U, \sigma, V)$ with $U^{\mathsf H} M U = V^{\mathsf H} N V = I$ for positive definite metrics |
| [`generalized_schur(A, B)`][structax.generalized_schur], [`pencil_eigenpairs(A, B)`][structax.pencil_eigenpairs] | The QZ decomposition of the pencil $(A, B)$; its eigenvalues $\alpha / \beta$ and eigenvectors |
| [`principal_angles(U, V)`][structax.principal_angles] | The angles between the ranges of two orthonormal bases |
| [`krylov_projection(A, b, method=...)`][structax.krylov_projection] | $Q$, $H$ and $r$ with $A Q = Q H + r e_k^{\mathsf H}$, from Arnoldi or Lanczos |
| [`shifted_solves(A, b, shifts, method=...)`][structax.shifted_solves] | $(A + \sigma_i I)^{-1} b$ for several shifts, from one Krylov space |
| [`chebyshev_polys(A, b, coefficients, interval=...)`][structax.chebyshev_polys] | Several Chebyshev series in $A$ applied to $b$, sharing one recurrence |
| [`phi_action(A, B0, ..., Bp, method=TaylorExp())`][structax.phi_action] | $\varphi_0(A) B_0 + \dots + \varphi_p(A) B_p$ |
| [`det_poly(A, degree)`][structax.det_poly] | The coefficients of $\det(I + tA)$ through `degree` |

A query takes any operator, so the quantity is written as the mathematics states it:
the diagonal of an inverse is `diagonal(inv(K))`, and the trace term of a likelihood
gradient is `trace(inv(K) @ dK)`.

## A Gaussian log-likelihood

The quadratic form $y^{\mathsf H} K^{-1} y$ is [`quad(inv(K), y)`][structax.quad]. With a Toeplitz `K`,
the plan runs the Levinson recursion once and answers both terms from it.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(2)
n = 300
c = np.exp(-0.5 * (np.arange(n) / 10.0) ** 2)
c[0] += 0.1
K = stx.toeplitz(c, stx.positive_definite)
y = jnp.asarray(rng.standard_normal(n))
queries = (stx.quad(stx.inv(K), y), stx.logdet(K))
fit, logdet = stx.compute(queries)

dense = c[np.abs(np.subtract.outer(np.arange(n), np.arange(n)))]
np.testing.assert_allclose(fit.value, y @ np.linalg.solve(dense, y), rtol=1e-9)
np.testing.assert_allclose(logdet.value, np.linalg.slogdet(dense)[1], rtol=1e-10)
print(stx.explain(queries, names={K: "K"}, brief=True))
```

```text
quad(inv(K), y)
  quad_from_apply  (inv(K))
    through_a_form  (K)
      levinson  (K)  [shared by quad(inv(K), y), logdet(K)]
      solve_toeplitz  (the factorization of K)
logdet(K)
  through_a_form  (K)
    levinson  (K)  [shared]
    logdet_toeplitz  (the factorization of K)
```

## Sampling from a sum

A draw from $\mathcal N(0, D + U U^{\mathsf H})$ is the sum of independent draws from
$\mathcal N(0, D)$ and $\mathcal N(0, U U^{\mathsf H})$. The plan uses a square root of
each term and never forms the covariance. The same key gives the same draws.

```python
import jax
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(3)
d = rng.uniform(1.0, 2.0, 4)
U = rng.standard_normal((4, 2))
K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)
query = stx.sample(K, jax.random.key(0), count=200_000)
draws = stx.compute(query)

covariance = np.diag(d) + U @ U.T
np.testing.assert_allclose(np.cov(np.asarray(draws.value)), covariance, atol=0.05)
print(stx.explain(query, names={K: "K"}, brief=True))
```

```text
sample(K)
  sample_sum  (K)
    sample_from_root  (K.terms[0])
      root_diagonal  (K.terms[0])
      apply_leaf  (the root of K.terms[0])
    sample_congruent  (K.terms[1])
      sample_from_root  (within K.terms[1])
        apply_leaf  (within K.terms[1])
      apply_leaf  (K.terms[1].factors[0])
```

## Generalized eigenpairs

With `metric=M`, [`eigenpairs`][structax.eigenpairs] solves $K v = \lambda M v$ and returns eigenvectors
orthonormal in the $M$ inner product. Here $K$ is a finite-element stiffness matrix and
$M$ a lumped mass matrix. The exact plan forms both matrices, so it needs
[`stx.Limits(form=n * n)`][structax.Limits]; without it the planner refuses and says so.

```python
import jax
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(4)
n = 50
h = 1.0 / (n + 1)
off = -np.ones(n - 1) / h
K = stx.banded((off, 2 * np.ones(n) / h, off), (-1, 0, 1), stx.hermitian)
masses = h * rng.uniform(0.5, 1.5, n)
M = stx.diag(masses, stx.positive_definite)
pairs = stx.compute(stx.eigenpairs(K, metric=M), limits=stx.Limits(form=n * n))
values, vectors = pairs.value

dense = np.diag(2 * np.ones(n) / h) + np.diag(off, 1) + np.diag(off, -1)
np.testing.assert_allclose(dense @ vectors, masses[:, None] * vectors * values, atol=1e-9)
np.testing.assert_allclose(vectors.T @ (masses[:, None] * vectors), np.eye(n), atol=1e-10)
print(pairs.status_name, np.round(np.asarray(values[:3]), 4))
```

```text
OK [ 9.0766 36.2641 85.7619]
```

## Exponential integrators

[`phi_action`][structax.phi_action] evaluates $\varphi_0(tA) u_0 + \varphi_1(tA)(t f)$, one step of the
exponential Euler method for $u' = A u + f$, from products with $A$ only. Here $A$ is
a banded second-difference matrix scaled by $t$; the scaling is part of the expression.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(5)
n, t = 100, 0.5
ones = np.ones(n - 1)
A = stx.banded((ones, -2 * np.ones(n), ones), (-1, 0, 1))
u0 = jnp.asarray(np.sin(np.pi * np.arange(1, n + 1) / (n + 1)))
f = jnp.asarray(rng.standard_normal(n))
step = stx.compute(stx.phi_action(t * A, u0, t * f, method=stx.TaylorExp(rtol=1e-12)))

z, V = np.linalg.eigh(t * (np.diag(-2 * np.ones(n)) + np.diag(ones, 1) + np.diag(ones, -1)))
phi0, phi1 = np.exp(z), np.expm1(z) / z
expected = V @ (phi0 * (V.T @ u0) + phi1 * (V.T @ (t * f)))
np.testing.assert_allclose(step.value, expected, atol=1e-11)
print(step.status_name)
```

```text
OK
```

## Named methods

Iterative and randomized methods run only when you name one on a query, or when
[`stx.Approx()`][structax.Approx] permits the planner to choose one. A named iteration must meet its own
stopping tolerance on the operator as written, or its status is `NOT_CONVERGED`; a
probe estimator reports its sampling error as `diagnostics.standard_error`.

| Method | For | Reference |
|---|---|---|
| [`CG`][structax.CG] | [`solve`][structax.solve] with a positive definite operator | [Hestenes and Stiefel, 1952](https://doi.org/10.6028/jres.049.044) |
| [`MINRES`][structax.MINRES] | Hermitian indefinite `solve`, with a positive definite preconditioner | [Paige and Saunders, 1975](https://doi.org/10.1137/0712047) |
| [`GMRES`][structax.GMRES] | `solve` with any invertible operator | [Saad and Schultz, 1986](https://doi.org/10.1137/0907058) |
| [`LSMR`][structax.LSMR] | [`lstsq`][structax.lstsq] | [Fong and Saunders, 2011](https://doi.org/10.1137/10079687X) |
| [`Lanczos`][structax.Lanczos] | [`eigvals`][structax.eigvals], [`svdvals`][structax.svdvals], [`eigenpairs`][structax.eigenpairs], [`krylov_projection`][structax.krylov_projection] | [Lanczos, 1950](https://doi.org/10.6028/jres.045.026) |
| [`Arnoldi`][structax.Arnoldi] | `eigenpairs`, `krylov_projection` | |
| [`LOBPCG`][structax.LOBPCG] | `eigvals`, `eigenpairs` | [Knyazev, 2001](https://doi.org/10.1137/S1064827500366124) |
| [`LanczosFunction`][structax.LanczosFunction], [`ArnoldiFunction`][structax.ArnoldiFunction] | Matrix-function actions $f(A)\,b$, Hermitian and general | |
| [`ADI`][structax.ADI] | Sylvester and Lyapunov solves on Kronecker sums, with shifts or spectral bounds | [Peaceman and Rachford, 1955](https://doi.org/10.1137/0103003) |
| [`SLQ`][structax.SLQ] | [`logdet`][structax.logdet], by stochastic Lanczos quadrature | [Ubaru, Chen and Saad, 2017](https://doi.org/10.1137/16M1104974) |
| [`Hutchinson`][structax.Hutchinson] | [`trace`][structax.trace] and [`diagonal`][structax.diagonal], including offsets | [Hutchinson, 1989](https://doi.org/10.1080/03610918908812806) |
| [`HutchPP`][structax.HutchPP] | `trace` | [Meyer, Musco, Musco and Woodruff, 2021](https://arxiv.org/abs/2010.09649) |
| [`XTrace`][structax.XTrace], [`XDiag`][structax.XDiag] | `trace`; main `diagonal` | [Epperly, Tropp and Webber, 2024](https://doi.org/10.1137/23M1548323) |
| [`TaylorExp`][structax.TaylorExp] | `exp(A) @ b` and [`phi_action`][structax.phi_action] | [Al-Mohy and Higham, 2011](https://doi.org/10.1137/100788860) |

`stx.Approx()` offers `HutchPP` for traces, `Hutchinson` for diagonals and `MINRES` for
Hermitian indefinite solves. `XTrace` and `XDiag` are used only when you name them. The
[methods reference](../reference/methods.md) lists every method, preconditioner and
randomized approximation with its settings.

### A saddle-point system with MINRES

A constrained least-squares or optimization step solves a Karush–Kuhn–Tucker system
$\begin{bmatrix} H & J^{\mathsf H} \\ J & 0 \end{bmatrix}$, which is Hermitian but
indefinite, so Cholesky and CG do not apply. MINRES needs only its products, and
[`Limits(form=0)`][structax.Limits] confirms that nothing is formed.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(7)
H = stx.diag(jnp.arange(1.0, 201.0), stx.positive_definite)
J = stx.dense(jnp.asarray(rng.standard_normal((5, 200))))
kkt = stx.assume(stx.block([[H, J.H], [J, None]]), stx.hermitian)
rhs = jnp.asarray(rng.standard_normal(205))

x = stx.compute(stx.solve(kkt, rhs, method=stx.MINRES(rtol=1e-11)), limits=stx.Limits(form=0))
np.testing.assert_allclose(stx.to_dense(kkt) @ x.value, rhs, atol=1e-8)
print(x.status_name, int(x.diagnostics.iterations) <= 205)
```

```text
OK True
```

`None` in [`stx.block`][structax.block] is a zero block.

### The diagonal of a matrix-free operator with XDiag

XDiag estimates the main diagonal from products alone, with an exchangeable
leave-one-out sketch of rank `probes // 2` (it needs `probes >= 4`). Here the operator
is a Gauss–Newton matrix $J^{\mathsf H} J$ whose Jacobian is known only by its
products, as when the diagonal preconditions an optimizer. Its rank, 10, is below the
sketch rank, 16, so the estimate is exact to rounding. For an operator of higher rank,
XDiag also estimates the remainder and reports a `standard_error` for each entry.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(8)
W = jnp.asarray(rng.standard_normal((10, 300)) / 10)
theta = jnp.asarray(rng.standard_normal(300))


def outputs(theta):
    return jnp.tanh(W @ theta)


J = stx.jacobian(outputs, theta)  # 10 x 300, known only by its products
query = stx.diagonal(J.H @ J, method=stx.XDiag(32), key=jax.random.key(0))
estimate = stx.compute(query, limits=stx.Limits(form=0))

dense = np.asarray(jax.jacfwd(outputs)(theta))
np.testing.assert_allclose(estimate.value, np.sum(dense**2, axis=0), rtol=1e-8)
print(estimate.status_name, estimate.value.shape)
```

```text
OK (300,)
```

### CG and SLQ on a kernel matrix

CG and SLQ need only matrix products, so they suit a kernel matrix that is never
stored. [`stx.tiled_kernel(k, X)`][structax.tiled_kernel] evaluates $k(x_i, x_j)$ tile by tile, and while the two
iterations overlap the planner applies the kernel to both sets of vectors together.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(6)
n = 200
X = jnp.asarray(rng.uniform(0.0, 1.0, (n, 1)))


def rbf(a, b):
    return jnp.exp(-0.5 * jnp.sum((a[:, None] - b[None]) ** 2, axis=-1) / 0.1**2)


K = stx.assume(stx.tiled_kernel(rbf, X) + stx.diag(jnp.full(n, 0.5)), stx.positive_definite)
y = jnp.asarray(rng.standard_normal(n))
x, logdet = stx.compute(
    (
        stx.solve(K, y, method=stx.CG(rtol=1e-10, preconditioner=None)),
        stx.logdet(K, method=stx.SLQ(probes=64, steps=40), key=jax.random.key(0)),
    )
)

dense = np.asarray(rbf(X, X)) + 0.5 * np.eye(n)
np.testing.assert_allclose(x.value, np.linalg.solve(dense, y), atol=1e-8)
error = abs(logdet.value - np.linalg.slogdet(dense)[1])
assert error < 4 * logdet.diagnostics.standard_error
print(x.status_name, logdet.status_name)
```

```text
OK OK
```

A tiled kernel also supports evaluating only part of the matrix. For selection
operators `R` and `S`, `R @ K @ S.H` evaluates only the selected rows and columns, and
[`stx.hadamard(mask, K)`][structax.hadamard] evaluates only the pairs at the stored coordinates of a sparse
mask. The kernel function then needs to be defined only on that support. A stored zero
still selects its coordinate, and repeated coordinates add their weights.

The [Gaussian-process example](../examples/gaussian-processes.md) fits a marginal
likelihood with CG and SLQ. It sets `derivative="logdet", solve=cg` on SLQ, so that the
gradient of the log determinant is estimated on the same probes (see
[Derivatives](derivatives.md#samples-and-estimators)). The
[Poisson example](../examples/poisson.md) compares a sine transform, a sparse Cholesky
factorization and CG on one problem.
