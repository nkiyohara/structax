# Operators and queries

An operator is an expression for a linear map, and a query is a quantity derived from
one. Operators compose through sums, products, Kronecker products, blocks and inverses,
and a query can be written for any operator expression. The planner then searches for
a combination of rules that answers the queries within the limits. When the supported
rules give no such combination, for example for a structure with no applicable
factorization under the formation limit, planning fails with `stx.PlanningError`,
which lists what is missing and the options that would give a plan.

| Mathematics | Structax |
|---|---|
| $K = D + U U^{\mathsf T}$ | `K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)` |
| $K^{-1} y$ | `K_inv = stx.inv(K)`, then `K_inv @ y` |
| $\log\det K$ | `stx.logdet(K)` |
| $\operatorname{diag}(K^{-1})$ | `stx.diagonal(K_inv)` |
| $y^{\mathsf T} K^{-1} y$ | `stx.quadratic_form(K_inv, y)` |
| $\operatorname{tr}(K^{-1}\, \partial K)$ | `stx.trace(K_inv @ dK)` |

`K_inv @ y` with an array on the right is the same query as `stx.solve(K, y)`. With an
operator on the right, `K_inv @ dK` is another operator. Nothing is computed until
[`stx.compute`](../reference/planning.md) receives the queries, plans them together and
runs the plan.

## Several queries on a diagonal plus low-rank operator

`stx.diag(d) + stx.low_rank(U)` is a sum of two operators. No rule in Structax solves
"diagonal plus low rank" as one kind. The Woodbury identity is a rule about any sum in
which one term is a low-rank product, and the matrix determinant lemma is its
counterpart for the log determinant.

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
K_inv = stx.inv(K)
queries = (K_inv @ y, stx.logdet(K), stx.diagonal(K_inv))
x, logdet, variances = stx.compute(queries)
print(stx.plan(queries).cost())
```

```text
stage            | flops | stored entries | depth
factor           | 20673 |           7163 |    26
solve(K, y)      |  7189 |           2639 |    29
logdet(K)        |  2549 |           1048 |    34
diagonal(inv(K)) | 33000 |          11000 |    10
checks           | 23544 |           7556 |    59
```

The checks include a lower bound on the spectral norm used to verify each
solution column. For $K = D + U U^{\mathsf H}$, Structax tests $U$ and
$U^{\mathsf H}$ on coordinate vectors and $U$ on a normalized constant vector.
The largest squared length gives a lower bound on $\lVert U U^{\mathsf H}\rVert_2$.
The sum of squared column lengths gives an upper bound. By the reverse
triangle inequality, the distance from $\lVert D\rVert_2$ to this interval
bounds $\lVert K\rVert_2$ from below. These checks use the thin factor directly.

??? success "Checked against a dense computation"

    ```python
    dense = np.diag(d) + U @ U.T
    np.testing.assert_allclose(x, np.linalg.solve(dense, y), rtol=1e-9)
    np.testing.assert_allclose(logdet, np.linalg.slogdet(dense)[1], rtol=1e-12)
    np.testing.assert_allclose(variances, np.diag(np.linalg.inv(dense)), rtol=1e-9)
    ```

The only matrix formed is the $r \times r$ capacitance matrix
$I + U^{\mathsf T} D^{-1} U$, and its one Cholesky factor serves all three queries, so
the work is linear in $n$. [How it works](../concepts/how-it-works.md) prints this plan
as a tree and reads it line by line.

## Kronecker products of structured factors

Each factor of a Kronecker product is planned according to its own structure: the
banded factor by a banded Cholesky factorization, the circulant factor by the Fourier
transform. The log determinant is read from the same factorizations.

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
queries = (stx.inv(K) @ y, stx.logdet(K))
x, logdet = stx.compute(queries)

tree = stx.explain(queries, names={K: "K", T: "T", C: "C"}, brief=True)
print("\n".join(line for line in tree.splitlines() if "shared by" in line))
```

```text
      banded_cholesky  (T)  [shared by solve(K, y), logdet(K)]
      diagonalize_circulant  (C)  [shared by solve(K, y), logdet(K)]
```

??? success "Checked against a dense computation"

    ```python
    dense_C = np.stack([np.roll(c, k) for k in range(n)], axis=1)
    dense = np.kron(np.diag(main) + np.diag(off, 1) + np.diag(off, -1), dense_C)
    np.testing.assert_allclose(x, np.linalg.solve(dense, y), rtol=1e-10)
    np.testing.assert_allclose(logdet, np.linalg.slogdet(dense)[1], rtol=1e-12)
    ```

The full tree is longer. The two lines shown state that one banded Cholesky
factorization of $T$ and one diagonalization of $C$ serve both queries. No
$640 \times 640$ factorization is formed.

## A Gaussian log-likelihood

The quadratic form $y^{\mathsf T} K^{-1} y$ is `stx.quadratic_form(stx.inv(K), y)`.
With a Toeplitz `K`, the plan runs the Levinson recursion once and answers both terms
from it.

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
queries = (stx.quadratic_form(stx.inv(K), y), stx.logdet(K))
fit, logdet = stx.compute(queries)
print(stx.explain(queries, names={K: "K"}, brief=True))
```

```text
quadratic_form(inv(K), y)
  quadratic_form_from_apply  (inv(K))
    through_a_form  (K)
      levinson  (K)  [shared by quadratic_form(inv(K), y), logdet(K)]
      solve_toeplitz  (the factorization of K)
logdet(K)
  through_a_form  (K)
    levinson  (K)  [shared]
    logdet_toeplitz  (the factorization of K)
```

??? success "Checked against a dense computation"

    ```python
    dense = c[np.abs(np.subtract.outer(np.arange(n), np.arange(n)))]
    np.testing.assert_allclose(fit, y @ np.linalg.solve(dense, y), rtol=1e-9)
    np.testing.assert_allclose(logdet, np.linalg.slogdet(dense)[1], rtol=1e-10)
    ```

## A block-bidiagonal operator with structured blocks

[`stx.structures.block_bidiagonal`](../reference/structures.md) takes its diagonal and
off-diagonal blocks as 3D arrays or as operators. With operators, each block keeps its
own structure. Here the diagonal blocks are diagonal and the couplings are a diagonal
plus a low-rank term, so nothing is formed even under
`stx.Limits(max_dense_entries=0)`:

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
A = stx.structures.block_bidiagonal(diagonal, coupling, stx.invertible)  # lower by default
y = rng.normal(size=n * b)
queries = (stx.solve(A, y), stx.logabsdet(A))
no_dense = stx.Limits(max_dense_entries=0)
x, logabsdet = stx.compute(queries, limits=no_dense, errors="raise")
print(stx.explain(queries, limits=no_dense, names={A: "A"}, brief=True))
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

??? success "Checked against a dense computation"

    ```python
    dense = stx.to_dense(A, limits=stx.Limits(max_dense_entries=(n * b) ** 2))
    np.testing.assert_allclose(x, np.linalg.solve(dense, y), rtol=1e-10)
    np.testing.assert_allclose(logabsdet, np.linalg.slogdet(dense)[1], rtol=1e-12)
    ```

`errors="raise"` returns the arrays and raises if any answer failed, instead of masking
a failure with NaN. The log determinant needs only the diagonal blocks. The solve is
block substitution, with each diagonal block's own solve and each coupling's own
product. On a JAX GPU or TPU, with at least 64 blocks, it tries an exact structured
cyclic reduction instead, keeping the growing ranks exactly and checking range and
residual at run time.

## Selections and axis permutations

[`stx.selection(indices, n)`](../reference/operators.md) is the $k \times n$ matrix
whose rows are rows of the identity, so $S A S^{\mathsf H}$ is the submatrix of $A$ on
those indices. With `distinct=True` the indices are promised pairwise distinct, and a
principal submatrix of a diagonal is again diagonal; each execution checks the promise,
and duplicate or out-of-range indices give `VIOLATED`. A static `slice(start, stop)` or
`range(start, stop)` selects a contiguous block, and principal slices of banded,
Toeplitz and semiseparable operators keep their storage. With a step above one, as in
`slice(None, None, 2)`, a principal submatrix of a Toeplitz operator is again Toeplitz
on the lags that are multiples of the step, and one of a banded operator is again
banded. A saved plan keeps the spacing.

[`stx.tensor_ops.axis_permutation(shape, axes)`](../reference/operators.md) transposes the axes of
a tensor flattened in row-major order: for `shape=(m, n)` and `axes=(1, 0)` it is the
commutation matrix, $\operatorname{vec}(X) \mapsto \operatorname{vec}(X^{\mathsf T})$.
It stores the dimensions only and is orthogonal, so its log absolute determinant is
exactly zero.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(9)
d = rng.uniform(1.0, 2.0, 8)
D = stx.diag(d, stx.positive_definite)
S = stx.selection(np.array([1, 4, 6]), 8, distinct=True)
B = S @ D @ S.H  # a principal submatrix of a diagonal is diagonal
no_dense = stx.Limits(max_dense_entries=0)
x = stx.compute(stx.inv(B) @ jnp.ones(3), limits=no_dense)

P = stx.tensor_ops.axis_permutation((3, 4), (1, 0))  # vec(X) to vec(Xᵀ), row-major
X = rng.standard_normal((3, 4))
y = stx.compute(P @ jnp.asarray(X.ravel()), limits=no_dense)
print(np.allclose(x, 1 / d[[1, 4, 6]]), np.allclose(y, X.T.ravel()))
print(float(stx.compute(stx.logabsdet(P))))
print(stx.explain(stx.solve(B, jnp.ones(3)), limits=no_dense, names={B: "B"}, brief=True))
```

```text
True True
0.0
solve(B, y)
  through_a_form  (B)
    select_diagonal  (B)
    solve_diagonal  (the diagonal of B)
```

Builders that take no arrays, such as `selection` with a `slice`, use the selected
backend; for PyTorch, build them inside `with stx.use_backend("torch"):`.

## Row-wise Kronecker products

[`stx.tensor_ops.rowwise_kron(L, R)`](../reference/operators.md) stores two arrays with $N$ rows
and represents the $N \times d_1 d_2$ matrix whose row $i$ is
$L_{i,:} \otimes R_{i,:}$, with the right index varying fastest (the face-splitting
product). Its actions contract the reshaped argument with both factors and do not form
the matrix. The diagonals of $R R^{\mathsf H}$ and $R^{\mathsf H} W R$ with diagonal
$W$ are read from the factors with nothing formed:

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(10)
N, p, q = 1000, 3, 4
left, right = rng.standard_normal((N, p)), rng.standard_normal((N, q))
R = stx.tensor_ops.rowwise_kron(
    jnp.asarray(left), jnp.asarray(right)
)  # row i is left[i] ⊗ right[i]
w = jnp.asarray(rng.uniform(1.0, 2.0, N))
W = stx.diag(w, stx.positive_definite)
queries = (stx.diagonal(R @ R.H), stx.diagonal(R.H @ W @ R))
scores, gram = stx.compute(queries, limits=stx.Limits(max_dense_entries=0))
print(R.shape, scores.shape, gram.shape)
```

```text
(1000, 12) (1000,) (12,)
```

??? success "Checked against a dense computation"

    ```python
    dense = np.einsum("ni,nj->nij", left, right).reshape(N, p * q)
    np.testing.assert_allclose(scores, np.sum(dense**2, axis=1), rtol=1e-12)
    np.testing.assert_allclose(gram, np.einsum("n,ni,ni->i", w, dense, dense), rtol=1e-12)
    ```

## Inspecting an expression

Use `repr(op)` to see the expression and `op.shape` for the matrix dimensions.
`op.tensor_shape` retains the output and input tensor axes. These can differ from
the two flattened matrix dimensions. `op.dtype` describes the stored scalar type.
For an operator with no stored scalars it can be `None`. Check `op.bounded` before
asking for `op.norm_bound()`, a structural upper bound on the spectral norm.
The bound may be loose.

`op.properties` contains promises attached directly to this node. Ask
`stx.rules.infer(op, stx.api.default_rules)` for all facts derivable with the default
rules. Here the diagonal carries the positive-definite promise. Adding a Gram
matrix preserves it, so the sum needs no extra promise.

```python
import numpy as np

import structax as stx

with stx.use_backend("numpy"):
    U = 0.01 * np.arange(8.0)[:, None]
    D = stx.diag(np.arange(2.0, 10.0), stx.positive_definite)
    K = D + stx.low_rank(U)
    assert K.shape == K.tensor_shape == (8, 8)
    assert K.bounded and K.norm_bound() >= 9
    assert stx.positive_definite not in K.properties
    facts = stx.rules.infer(K, stx.api.default_rules)
    assert stx.positive_definite in facts
    for op in (K, D + stx.dense(U) @ stx.dense(U).T):
        assert stx.rules.infer(op, stx.api.default_rules) == facts
        query = stx.solve(op, np.ones(8))
        plan = stx.plan(query, limits=stx.Limits(max_dense_entries=1))
        assert "woodbury" in {rule.name for rule in plan.rules_used}
```

For array `U`, `stx.low_rank(U)` builds `stx.dense(U) @ stx.dense(U).H`.
With these real entries, `.T` gives the same facts and Woodbury solve. Complex
entries require the conjugate transpose `.H`. The one permitted dense entry
holds the rank-one inner system. Writing `stx.dense(U @ U.T)` would first allocate
the whole matrix and hide its factors from the planner.

## Low-rank updates and the push-through identity

For an isometric $U$ (columns promised orthonormal) and a scalar $\sigma$,

$$
A = \sigma I + U \operatorname{diag}(d)\, U^{\mathsf H}
$$

has eigenvalues $\sigma + d_i$ on the range of $U$ and $\sigma$ on its orthogonal
complement. Solves, log determinants, inverse diagonals and samples use this thin
spectrum and do not form a square matrix, at $O(nr)$ per vector and $O(r)$ for the log
determinant. Log determinants, samples and the positive definite promise need
$\sigma > 0$ and $\sigma + d_i > 0$; values are checked when the plan runs.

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
A_inv = stx.inv(A)
y = jnp.asarray(rng.standard_normal(n))
queries = (A_inv @ y, stx.logdet(A), stx.diagonal(A_inv))
x, logdet, variances = stx.compute(queries, limits=stx.Limits(max_dense_entries=0))
print(stx.explain(queries[1], limits=stx.Limits(max_dense_entries=0), names={A: "A"}, brief=True))
```

```text
logdet(A)
  logdet_shifted_thin  (A)
    diagonal_stored  (A.terms[1].factors[1])
```

??? success "Checked against the closed form"

    ```python
    np.testing.assert_allclose(x, 2 * y - Q @ ((2 - 1 / (0.5 + d)) * (Q.T @ y)), rtol=1e-10)
    np.testing.assert_allclose(logdet, (n - r) * np.log(0.5) + np.log(0.5 + d).sum(), rtol=1e-12)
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
U = stx.dense(jnp.asarray(X.T))  # n × k, kept symbolic
C = stx.diag(jnp.ones(k), stx.positive_definite)
b = jnp.asarray(rng.standard_normal(k))
query = stx.inv(A + U @ C @ U.H) @ U @ b
limits = stx.Limits(max_dense_entries=k * k)
z = stx.compute(query, limits=limits)
print(stx.explain(query, limits=limits, brief=True).splitlines()[1].split()[0])
```

```text
apply_push_through
```

??? success "Checked against a dense computation"

    ```python
    dense = np.diag(a) + X.T @ X
    np.testing.assert_allclose(z, np.linalg.solve(dense, X.T @ b), rtol=1e-10)
    ```

## Growing and shrinking a Cholesky factor

When rows and columns join or leave a positive definite matrix, a saved Cholesky factor
can follow without factoring the matrix again.
[`stx.factor_updates.append_cholesky(F, B, D)`](../reference/queries.md) factors

$$
\begin{bmatrix} A & B \\ B^{\mathsf H} & D \end{bmatrix}
$$

from a factor $F$ of $A$. It solves with the saved root and factors only the $k \times k$
Schur complement $D - B^{\mathsf H} A^{-1} B$, which takes $O(n^2 k + k^3)$ work.
`stx.factor_updates.delete_cholesky(F, indices)` removes rows and columns and updates
only the part of the factor that follows the first deleted index. For both calls in one
compiled loop, see [a sliding window](updating-factors.md#a-sliding-window).

Here a kernel matrix gains two points and then loses the oldest one:

```python
import jax
import jax.numpy as jnp

import structax as stx

jax.config.update("jax_enable_x64", True)
x = jnp.linspace(0.0, 1.0, 6)
K = jnp.exp(-0.5 * (x[:, None] - x) ** 2 / 0.3**2) + 0.1 * jnp.eye(6)
y = jnp.sin(4 * x)

F = stx.factor(stx.dense(K[:4, :4], stx.positive_definite))  # the first four points
grown = stx.factor_updates.append_cholesky(F, K[:4, 4:], K[4:, 4:])  # all six
window = stx.factor_updates.delete_cholesky(grown, 0)  # the last five

alpha, logdet = stx.compute((stx.solve(window, y[1:]), stx.logdet(window)))
print(grown.shape, window.shape, stx.Status(int(window.status)).name)
```

```text
(6, 6) (5, 5) OK
```

??? success "Checked against a new factorization"

    ```python
    import numpy as np

    np.testing.assert_allclose(alpha, np.linalg.solve(K[1:, 1:], y[1:]), rtol=1e-10)
    np.testing.assert_allclose(logdet, np.linalg.slogdet(K[1:, 1:])[1], rtol=1e-12)
    np.testing.assert_allclose(stx.compute(stx.solve(grown, y)), np.linalg.solve(K, y), rtol=1e-10)
    ```

Both functions return a factor that later queries and further updates accept. If the
enlarged matrix is not positive definite, its `status` is `VIOLATED` and the queries
on it give NaN. `stx.recover(grown, F)` needs operands of the same shape, so it does not
apply across an append; check `grown.status` instead. For a low-rank change at a fixed
size, write `F + stx.low_rank(U)`.

## Sampling from a sum

A query such as `stx.sample(K, key=0)` accepts an integer seed or a backend
key. Changing the seed reuses the same plan. Booleans are invalid seeds.
With NumPy or PyTorch you can also pass a native generator in eager code.
Building the query draws one key, so evaluating the same query again uses
the same draw. Pass an integer or an array key inside `jax.jit`,
`torch.compile` and `stx.batch` builders.

A draw from $\mathcal N(0, D + U U^{\mathsf H})$ is the sum of independent draws from
$\mathcal N(0, D)$ and $\mathcal N(0, U U^{\mathsf H})$. The plan uses a square-root
factor of each term and does not form the covariance. The same key gives the same draws.

```python
import jax
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(3)
d = rng.uniform(1.0, 2.0, 4)
U = rng.standard_normal((4, 2))
K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)
query = stx.sample(K, jax.random.key(0), num_samples=200_000)
draws = stx.compute(query)
print(draws.shape)
print(stx.explain(query, names={K: "K"}, brief=True))
```

```text
(4, 200000)
sample(K)
  sample_sum  (K)
    sample_from_sqrt_factor  (K.terms[0])
      sqrt_factor_diagonal  (K.terms[0])
      apply_leaf  (the square-root factor of K.terms[0])
    sample_congruent  (K.terms[1])
      sample_from_sqrt_factor  (intermediate of K.terms[1])
        apply_leaf  (intermediate of K.terms[1])
      apply_leaf  (K.terms[1].factors[0])
```

??? success "Checked against the covariance"

    ```python
    covariance = np.diag(d) + U @ U.T
    np.testing.assert_allclose(np.cov(np.asarray(draws)), covariance, atol=0.05)
    ```

## Linear constraints on a singular operator

The precision of an intrinsic Gaussian field and an elliptic operator with Neumann
boundary conditions are singular. Both are solved under an exact constraint $C x = d$,
such as a zero sum. `stx.linalg.constrained_solve` answers the leading part $x$ of

$$
\begin{bmatrix} A & C^{\mathsf H} \\ C & 0 \end{bmatrix}
\begin{bmatrix} x \\ \lambda \end{bmatrix} =
\begin{bmatrix} b \\ d \end{bmatrix},
$$

and `stx.linalg.restricted_logdet` the $\log\det(Z^{\mathsf H} A Z)$ that normalizes the density
on the constraint, where $Z$ is an orthonormal basis of $\ker C$. $A$ only has to be
positive definite on $\ker C$, so no jitter is added. Here $-\tau u'' = f$ with zero flux
at both ends keeps its band on 100,000 cells:

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
n = 100_000
main = jnp.full(n, 2.0).at[jnp.array([0, n - 1])].set(1.0)
off = -jnp.ones(n - 1)
exact = jnp.cos(jnp.pi * (jnp.arange(n) + 0.5) / n)
f = (jnp.pi / n) ** 2 * exact
mean = stx.dense(jnp.full((1, n), 1 / n))


def problem(tau):
    A = stx.banded((tau * main, tau * off, tau * off), (0, 1, -1), stx.positive_semidefinite)
    u = stx.linalg.constrained_solve(A, f, constraints=mean, values=jnp.array([3.0]))
    return u, stx.linalg.restricted_logdet(A, constraints=mean)


u, volume = stx.results(problem(1.0))
print(u.status_name, bool(jnp.max(jnp.abs(u.value - exact - 3)) < 1e-8))
print(abs(float(u.value.mean()) - 3) < 1e-12, round(float(volume.value), 6))
print(round(float(jax.grad(lambda tau: stx.compute(problem(tau)[1]))(2.0)), 3))

# Without one edge there are two chains, and a fixed mean leaves a null direction.
cut = off.at[n // 2].set(0.0)
ends = main.at[jnp.array([n // 2, n // 2 + 1])].set(1.0)
A = stx.banded((ends, cut, cut), (0, 1, -1), stx.positive_semidefinite)
broken = stx.results(stx.linalg.constrained_solve(A, f, constraints=mean))
print(bool(broken.ok), broken.value[:2])
```

```text
OK True
True 11.512925
49999.5
False [nan nan]
```

The two queries share one banded factorization. The nonzero eigenvalues of this chain
multiply to $n$, so `volume` is $\log n$, and its derivative is $(n - 1) / \tau$. A null
direction that the constraint does not remove is reported instead of regularized.

* The number of rows of $C$ is its promised rank. Pass `rank=r` for redundant rows.
  Values `d` outside the range of $C$, an $A$ that is indefinite on $\ker C$ and stored
  entries of $A$ that differ from their conjugates answer `VIOLATED`.
* With `stx.positive_semidefinite`, banded, sparse and block-diagonal operators keep
  their structure, and Kronecker products and sums use their factors. With only
  `stx.hermitian`, the dense matrix is formed within `max_dense_entries`.
* `method=stx.methods.CG()`, `stx.methods.MINRES()` or `stx.methods.GMRES()` only applies $A$. That $A$ is
  positive definite on $\ker C$ is then a promise.
* `stx.solve` and `stx.slogdet` of `stx.block([[A, C.H], [C, None]])` use the same rules
  when $A$ is declared positive semidefinite. Write the zero block as `None`. A stored
  block there can have any values, and $A$ is then eliminated without assuming that it is
  invertible.
* First derivatives in $A$, $C$, $b$ and $d$ hold the rank of $C$ fixed. Second
  derivatives raise `stx.Unsupported`. The gradient of `restricted_logdet` in the
  entries of a sparse $A$ applies one solve for each column.

## Generalized eigenpairs

With `metric=M`, [`stx.eigenpairs`](../reference/queries.md) solves
$K v = \lambda M v$ and returns eigenvectors orthonormal in the $M$ inner product. Here
$K$ is a finite-element stiffness matrix and $M$ a lumped mass matrix. The exact plan
forms both matrices, so it needs `stx.Limits(max_dense_entries=n * n)`; without it the
planner refuses and says so.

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
values, vectors = stx.compute(
    stx.eigenpairs(K, metric=M), limits=stx.Limits(max_dense_entries=n * n)
)
print(np.round(np.asarray(values[:3]), 4))
```

```text
[ 9.0766 36.2641 85.7619]
```

??? success "Checked against the definition"

    ```python
    dense = np.diag(2 * np.ones(n) / h) + np.diag(off, 1) + np.diag(off, -1)
    np.testing.assert_allclose(dense @ vectors, masses[:, None] * vectors * values, atol=1e-9)
    np.testing.assert_allclose(vectors.T @ (masses[:, None] * vectors), np.eye(n), atol=1e-10)
    ```

The full spectrum has first derivatives in both $K$ and $M$, also when $K$ is not
Hermitian. They are NaN where two eigenvalues are too close to separate.

The metric above is positive definite. For a general pencil the second matrix can be any square
matrix, also a singular one, and each eigenvalue is a pair $(\alpha, \beta)$ with
$\beta A v = \alpha B v$, so that $\lambda = \alpha / \beta$. An infinite eigenvalue is
the finite pair with $\beta = 0$:

```python
import jax
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
A = stx.dense(np.array([[2.0, 1.0], [0.0, 3.0]]))
B = stx.dense(np.array([[1.0, 1.0], [0.0, 0.0]]))
pairs, V = stx.compute(stx.linalg.generalized_eigenpairs(A, B))
alpha, beta = np.asarray(pairs)
finite = beta != 0
print("infinite eigenvalues:", np.sum(~finite))
print("finite eigenvalues:", np.round((alpha[finite] / beta[finite]).real, 4))
```

```text
infinite eigenvalues: 1
finite eigenvalues: [2.]
```

The columns of $V$ have unit norm, $\lvert\alpha\rvert = \lVert A v \rVert$ and
$\lvert\beta\rvert = \lVert B v \rVert$. If $\det(A - \lambda B) = 0$ for every
$\lambda$, some pair would be $(0, 0)$. The pencil is singular, and the answer is NaN with
status `UNRESOLVED`. That test is relative to the sizes of $A$ and $B$, so rescaling either
one does not change it.

`stx.linalg.generalized_schur(A, B)` is the QZ decomposition behind these pairs. It runs
in SciPy on the CPU, through a host callback under JAX and only eagerly in PyTorch. Two
triangular matrices of one orientation, two diagonal ones and a unitary $B$ do not need
it. Homogeneous pairs have first derivatives at separated eigenvalues, also at an
infinite eigenvalue. At a repeated eigenvalue the derivatives are NaN. The Schur factors
are not unique and have no derivative rules.

## Spectral projectors

[`stx.linalg.spectral_projector`](../reference/functions.md#structax.linalg.spectral_projector) is the
orthogonal projector $P$ onto selected eigenspaces of a Hermitian operator. An interval
$(a, b)$ selects the eigenvalues with $a \le \lambda < b$, and `rank=k` selects the $k$
largest, or the $k$ smallest with `which="smallest"`. $P$ is an operator, so it composes,
and its queries share one eigendecomposition. The Hamiltonian below has the eigenvalue 1
three times. The four lowest states are occupied, and their projector and energy are
differentiable although those eigenvectors are not unique.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(6)
Q, _ = np.linalg.qr(rng.standard_normal((6, 6)))
H = jnp.asarray((Q * np.array([0.0, 1.0, 1.0, 1.0, 3.0, 5.0])) @ Q.T)
B = rng.standard_normal((6, 6))
x = rng.standard_normal(6)


def energy(H):
    H = stx.dense((H + H.T) / 2, stx.hermitian)
    P = stx.linalg.spectral_projector(H, rank=4, which="smallest")
    return stx.compute(stx.trace(P @ H))


P = stx.linalg.spectral_projector(stx.dense(H, stx.hermitian), interval=(-1.0, 2.0))
occupied, count, response = stx.compute(
    (P @ x, stx.trace(P), (P @ stx.dense(B) @ P) @ x), limits=stx.Limits(max_dense_entries=0)
)
gradient = jax.grad(energy)(H)
print(float(count), np.allclose(gradient, stx.to_dense(P)))
split = stx.results(stx.linalg.spectral_projector(stx.dense(H, stx.hermitian), rank=4) @ x)
print(split.status_name)
```

```text
4.0 True
UNRESOLVED
```

The last query asks for the four largest eigenvalues, which would divide the triple
eigenvalue. No such projector is determined by $H$, so its value and derivatives are
NaN. The same happens when an eigenvalue coincides with a finite endpoint of an interval.

??? success "Checked against the dense projector"

    ```python
    V = Q[:, :4]
    np.testing.assert_allclose(occupied, V @ (V.T @ x), atol=1e-12)
    np.testing.assert_allclose(response, V @ (V.T @ B @ V) @ (V.T @ x), atol=1e-12)
    ```

With `method=stx.methods.LOBPCG()` or `method=stx.methods.Arnoldi()`, the projector onto $k$ extreme
eigenspaces needs only products with the operator. Pass a starting block with more than
$k$ columns and `separation`, a number that at most $k$ eigenvalues exceed. The
[functions reference](../reference/functions.md#spectral-subspaces) states what each
route establishes.

## Exponential integrators

[`stx.linalg.phi_sum`](../reference/functions.md) evaluates
$\varphi_0(tA) u_0 + \varphi_1(tA)(t f)$, one step of the exponential Euler method for
$u' = A u + f$, from products with $A$ only. Here $A$ is a banded second-difference
matrix scaled by $t$; the scaling is part of the expression.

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
step = stx.results(stx.linalg.phi_sum(t * A, u0, t * f, method=stx.methods.TaylorExp(rtol=1e-12)))
print(step.status_name)
```

```text
OK
```

??? success "Checked against an eigendecomposition"

    ```python
    z, V = np.linalg.eigh(t * (np.diag(-2 * np.ones(n)) + np.diag(ones, 1) + np.diag(ones, -1)))
    phi0, phi1 = np.exp(z), np.expm1(z) / z
    expected = V @ (phi0 * (V.T @ u0) + phi1 * (V.T @ (t * f)))
    np.testing.assert_allclose(step.value, expected, atol=1e-11)
    ```

[`stx.results`](../reference/planning.md) returns each answer with its status and
diagnostics instead of the bare array; see
[results and failures](results-and-failures.md).

For several times, import `exp_action` from `structax.functions.matrix_functions`.
Both `exp_action(A, b, times=ts, steps=m)` and `stx.linalg.phi_actions(A, b, order=k, times=ts, method=ArnoldiFunction(num_steps=m))`
return a tuple of queries in the order of `ts`, one per time with its own status.
Plan the tuples together to share an Arnoldi basis for the same inputs and step count.

## Queries

| Query | Quantity |
|---|---|
| `inv(A) @ b`, `solve(A, b)`, `lstsq(A, b)` | $A^{-1} b$; minimum-norm least squares $A^{+} b$ |
| `compatible_solve(A, b, kernel=N)` | The solution of $A x = b$ with $N^{\mathsf H} x = 0$, for Hermitian $A$ with kernel basis $N$ |
| `constrained_solve(A, b, constraints=C, values=d)` | The $x$ with $C x = d$ that solves $A x = b$ up to a force $C^{\mathsf H} \lambda$, for Hermitian $A$ |
| `logdet(A)`, `logabsdet(A)`, `slogdet(A)` | $\log\det A$; $\log\lvert\det A\rvert$; phase and $\log\lvert\det A\rvert$ |
| `log_pdet(B, rank=r)` | The log pseudo-determinant of $B B^{\mathsf H}$ for a factor $B$ of exact rank $r$ |
| `restricted_logdet(A, constraints=C)` | $\log\det(Z^{\mathsf H} A Z)$ for an orthonormal basis $Z$ of $\ker C$ |
| `diagonal(A)`, `trace(A)` | Diagonal and trace of any expression, such as `diagonal(inv(K))` |
| `dense_entries(A)`, `entries(A, rows, cols)` | All entries of $A$, within the plan's limits; selected entries |
| `quadratic_form(A, b)` | $b^{\mathsf H} A b$, such as `quadratic_form(inv(K), y)` |
| `norm(A, ord)`, `cond(A, ord=2)`, `rcond(A)` | Frobenius or spectral norm; condition number, in the 2-norm by default |
| `inertia(A)` | Numbers of positive, negative and zero eigenvalues of Hermitian $A$ |
| `sqrt_factor(A)`, `sample(A, key, num_samples=None)` | A square $S$ with $A = S S^{\mathsf H}$; draws $S z$ from $\mathcal N(0, A)$ |
| `eigvals(A, k=None, metric=None)`, `eigenpairs(A, k=None, metric=None)` | Eigenvalues; eigenvalues and eigenvectors, with unit norm in `metric` when given |
| `linalg.generalized_eigvals(A, B)`, `linalg.generalized_eigenpairs(A, B)` | The pairs $(\alpha, \beta)$ with $\beta A v = \alpha B v$ for any square $B$, including infinite eigenvalues |
| `svdvals(A)`, `singular_triplets(A, k=None, left_metric=M, right_metric=N)` | Singular values; a thin SVD $(U, \sigma, V)$ with $U^{\mathsf H} M U = V^{\mathsf H} N V = I$ |
| `generalized_schur(A, B)` | The QZ decomposition of the pencil $(A, B)$ |
| `principal_angles(U, V)` | The angles between the ranges of two orthonormal bases |
| `krylov_projection(A, b, method=...)` | $Q$, $H$ and $r$ with $A Q = Q H + r e_k^{\mathsf H}$, from Arnoldi or Lanczos |
| `shifted_solves(A, b, shifts, method=...)` | $(A + \sigma_i I)^{-1} b$ for several shifts, sharing a Krylov space with `CG(preconditioner=None)` |
| `chebyshev_actions(A, b, coefficients, interval=...)` | Several Chebyshev series in $A$ applied to $b$, sharing one recurrence |
| `rational_action(A, b, r)` | $c\,b + \sum_j w_j (A - \sigma_j I)^{-1} b$ for a `PartialFraction` $r$ with fixed poles |
| `rational_residuals(A, b, r)` | The residual norm of each shifted system in `rational_action` |
| `phi_sum(A, B0, ..., Bp, method=TaylorExp())` | $\varphi_0(A) B_0 + \dots + \varphi_p(A) B_p$ |
| `exp_action(A, b, times=ts, steps=m)`, `phi_actions(A, b, order=k, times=ts, method=ArnoldiFunction(num_steps=m))` | $e^{tA} b$ or $\varphi_k(tA)b$ for each $t$ in `ts` |
| `det_polynomial(A, degree)` | The coefficients of $\det(I + tA)$ through `degree` |

A query is written for an operator expression in the form the mathematics states it:
the diagonal of an inverse is `diagonal(inv(K))`, and the trace term of a likelihood
gradient is `trace(inv(K) @ dK)`. Whether a plan exists is decided when the queries
are planned. The [queries reference](../reference/queries.md) has
every signature.

## Named methods

Iterative and randomized methods run only when you name one on a query, or when
`method=stx.methods.Auto()` permits the planner to choose one. A named iteration must meet its
own stopping tolerance on the operator as written, or its status is `NOT_CONVERGED`; a
probe estimator reports its sampling error as `diagnostics.standard_error`.

| Method | For | Reference |
|---|---|---|
| `CG` | `solve` with a positive definite operator | [Hestenes and Stiefel, 1952](https://doi.org/10.6028/jres.049.044) |
| `MINRES` | Hermitian indefinite `solve`, with a positive definite preconditioner | [Paige and Saunders, 1975](https://doi.org/10.1137/0712047) |
| `GMRES` | `solve` with any invertible operator | [Saad and Schultz, 1986](https://doi.org/10.1137/0907058) |
| `LSMR` | `lstsq` | [Fong and Saunders, 2011](https://doi.org/10.1137/10079687X) |
| `Lanczos` | `eigvals`, `svdvals`, `eigenpairs`, `krylov_projection` | [Lanczos, 1950](https://doi.org/10.6028/jres.045.026) |
| `Arnoldi` | `eigenpairs`, `krylov_projection`, `spectral_projector` | |
| `LOBPCG` | `eigvals`, `eigenpairs`, `spectral_projector` | [Knyazev, 2001](https://doi.org/10.1137/S1064827500366124) |
| `LanczosFunction`, `ArnoldiFunction` | Matrix-function actions $f(A)\,b$, Hermitian and general | |
| `RationalKrylov` | `rational_action`, with every pole in one space | [Ruhe, 1984](https://doi.org/10.1016/0024-3795(84)90221-0) |
| `ADI` | Sylvester and Lyapunov solves on Kronecker sums | [Peaceman and Rachford, 1955](https://doi.org/10.1137/0103003) |
| `SLQ` | `logdet`, by stochastic Lanczos quadrature | [Ubaru, Chen and Saad, 2017](https://doi.org/10.1137/16M1104974) |
| `Hutchinson` | `trace` and `diagonal`, including offsets | [Hutchinson, 1989](https://doi.org/10.1080/03610918908812806) |
| `HutchPP` | `trace` | [Meyer, Musco, Musco and Woodruff, 2021](https://arxiv.org/abs/2010.09649) |
| `XTrace`, `XDiag` | `trace`; main `diagonal` | [Epperly, Tropp and Webber, 2024](https://doi.org/10.1137/23M1548323) |
| `TaylorExp` | `expm(A) @ b` and `phi_sum` | [Al-Mohy and Higham, 2011](https://doi.org/10.1137/100788860) |

Counts are spelled `num_probes=` and `num_steps=`; a method that uses another for its
inner solves takes it as `inner_method=`, as in
`stx.methods.SLQ(num_probes=64, inner_method=stx.methods.CG())`. The
[methods reference](../reference/methods.md) lists every method, preconditioner and
randomized approximation with its settings.

### A saddle-point system with MINRES

A constrained least-squares or optimization step solves a Karush–Kuhn–Tucker system
$\begin{bmatrix} H & J^{\mathsf H} \\ J & 0 \end{bmatrix}$, which is Hermitian but
indefinite, so Cholesky and CG do not apply. MINRES needs only its products, and
`max_dense_entries=0` confirms that nothing is formed. `None` in `stx.block` is a zero
block.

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

query = stx.solve(kkt, rhs, method=stx.methods.MINRES(rtol=1e-11))
x = stx.results(query, limits=stx.Limits(max_dense_entries=0))
print(x.status_name, int(x.diagnostics.iterations) <= 205)
```

```text
OK True
```

??? success "Checked against the operator"

    ```python
    np.testing.assert_allclose(stx.to_dense(kkt) @ x.value, rhs, atol=1e-8)
    ```

### The diagonal of a matrix-free operator with XDiag

XDiag estimates the main diagonal from products alone, with an exchangeable
leave-one-out sketch of up to `num_probes // 2` columns. When the budget
covers every coordinate and column loops are allowed, XDiag and XTrace use
one action per coordinate and report zero sampling error. An inner solver
still has its own numerical checks.

When a sweep is unavailable the randomized sketch uses at most
`max(1, n - 1)` columns. Leave-one-out samples share data. Even linearly
independent probes can give identical samples with a common error.
The sampling standard error is therefore unavailable (`NaN`).
`diagnostics.sample_spread` gives the sample standard deviation across those
leave-one-out values. It can be zero for an inaccurate estimate. The status
`OK` means that the actions and numerical checks succeeded.

Here the operator is a Gauss–Newton
matrix $J^{\mathsf H} J$ whose Jacobian is known only by its products, as when the
diagonal preconditions an optimizer. In this example every leave-one-out
sketch spans the rank-10 image, giving the diagonal to rounding accuracy. For an operator of higher rank, XDiag also estimates the
remainder. Use independent keys to study variation across runs.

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


J = stx.jacobian(outputs, theta)  # 10 × 300, known only by its products
query = stx.diagonal(J.H @ J, method=stx.methods.XDiag(num_probes=32), key=jax.random.key(0))
estimate = stx.compute(query, limits=stx.Limits(max_dense_entries=0))
print(estimate.shape)
```

```text
(300,)
```

??? success "Checked against the dense Jacobian"

    ```python
    dense = np.asarray(jax.jacfwd(outputs)(theta))
    np.testing.assert_allclose(estimate, np.sum(dense**2, axis=0), rtol=1e-8)
    ```

### An inverse square root by shifted solves

`stx.linalg.PartialFraction.inv_sqrt` chooses a rational function
$r(z) = \sum_j w_j / (z - \sigma_j)$ with $r(z) \approx z^{-1/2}$ on a positive interval.
`stx.linalg.rational_action` then needs only solves with $A - \sigma_j I$, here from one shared
CG basis. Two errors are reported separately: a bound on $|z^{-1/2} - r(z)|$ in exact
arithmetic, known before any solve, and a bound on the error of the solves, from each
residual.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
n = 400
A = stx.assume(
    stx.structures.tridiagonal_toeplitz(n, diagonal=2.1, off_diagonal=-1.0), stx.positive_definite
)
b = jnp.ones(n)

r = stx.linalg.PartialFraction.inv_sqrt((0.1, 4.1), num_poles=12)
method = stx.methods.CG(rtol=1e-10, preconditioner=None)
action, residuals = stx.results(
    (
        stx.linalg.rational_action(A, b, r, method=method),
        stx.linalg.rational_residuals(A, b, r, method=method),
    )
)
evidence = r.error_bounds(residuals)
print(action.status_name, r.error_bound < 1e-12, float(evidence.solve_error) < 1e-7)
```

```text
OK True True
```

The interval is a promise about the spectrum. A Rayleigh quotient or a Cholesky pivot
that refutes it gives the status `VIOLATED`, but passing those checks does not prove it.
With `method=None` each system has its own exact plan, and `stx.methods.RationalKrylov` projects
all of them onto one space. A prescribed `stx.linalg.PartialFraction(poles, weights)` applies to
any square operator. If no resolvent bound is known for a pole, `error_bounds` gives no
solve error and names the missing bound in `missing`.

??? success "Checked against the eigendecomposition"

    ```python
    values, vectors = np.linalg.eigh(stx.to_dense(A))
    exact = vectors @ ((vectors.T @ b) / np.sqrt(values))
    error = np.linalg.norm(action.value - exact)
    assert error <= r.error_bound * np.linalg.norm(b) + float(evidence.solve_error)
    ```

### CG and SLQ on a kernel matrix

CG and SLQ need only matrix products, so they suit a kernel matrix that is not
stored. [`stx.structures.tiled_kernel(k, X)`](../reference/structures.md) evaluates
$k(x_i, x_j)$ tile by tile, and while the two iterations overlap the planner applies
the kernel to both sets of vectors together.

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


kernel = stx.structures.tiled_kernel(rbf, X)
K = stx.assume(kernel + stx.diag(jnp.full(n, 0.5)), stx.positive_definite)
y = jnp.asarray(rng.standard_normal(n))
x, logdet = stx.results(
    (
        stx.solve(K, y, method=stx.methods.CG(rtol=1e-10, preconditioner=None)),
        stx.logdet(K, method=stx.methods.SLQ(num_probes=64, num_steps=40), key=jax.random.key(0)),
    )
)
print(x.status_name, logdet.status_name)
```

```text
OK OK
```

??? success "Checked against a dense computation"

    ```python
    dense = np.asarray(rbf(X, X)) + 0.5 * np.eye(n)
    np.testing.assert_allclose(x.value, np.linalg.solve(dense, y), atol=1e-8)
    error = abs(logdet.value - np.linalg.slogdet(dense)[1])
    assert error < 4 * logdet.diagnostics.standard_error
    ```

The [Gaussian-process example](../examples/gaussian-processes.md) fits a marginal
likelihood with CG and SLQ. It sets `derivative="logdet"` on SLQ, so that the gradient
of the log determinant is estimated on the same probes (see
[Derivatives](derivatives.md#samples-and-estimators)). The
[Poisson example](../examples/poisson.md) compares a sine transform, a sparse Cholesky
factorization and CG on one problem.

## Builders

Each group lists builders by what they store. The
[operators reference](../reference/operators.md) and the
[structured families reference](../reference/structures.md) have their signatures.
Builders take properties as trailing arguments, as in
`stx.diag(d, stx.positive_definite)`, and `stx.assume(A, stx.positive_definite)` adds a
promise to any expression.

| Group | Builders |
|---|---|
| Stored | `dense(M)`, `diag(d)`, `identity(n)`, `identity_like(A)`, `triangular(M, lower=, unit=)`, `orthonormal(Q)`, `permutation(p)`, `selection(indices, n)`, `low_rank(U, V=None)`, `sparse(values, rows, cols, shape)`, `positive_scalar(c)` |
| Banded and displacement | `banded(bands, offsets)`, `toeplitz(c, row=)`, `circulant(c)`, `hankel(c, row=)`, `tridiagonal_toeplitz(n, diagonal=d, off_diagonal=off)`, `reflective_tridiagonal(n, diagonal=d, off_diagonal=off)`; in `stx.structures`: `block_banded`, `block_tridiagonal`, `block_bidiagonal`, `block_toeplitz`, `bttb`, `bccb`, `cauchy_like` |
| Transforms and stencils | `dft(n)`, `dst(n)`, `dct(n)`, `wavelet(n)`, `symplectic_form(m)`; the size builders `reversal(n)`, `cyclic_shift(n, k)`, `zero_padding(n, before, after)`, `finite_difference(n)`, `prefix_sum(n)` |
| Composites | `A + B`, `A @ B`, `c * A`, `A.H`, `A.T`, `A[rows, cols]`, `kron(A, B, ...)`, `kron_sum(A, B, ...)`, `block([[A, B], [C, D]])`, `block_diag(A, B)`, `mapped_direct_sum(f, *arrays)`, `multi_dot([A, B, C])`, `rowwise_kron(L, R)` |
| Functions | `inv`, `pinv`, `null_space`, `orth_complement`, `polar`, `expm`, `logm`, `sqrtm`, `inv_sqrtm`, `fractional_matrix_power`, `sinm`, `cosm`, `sinhm`, `coshm`, `tanhm`, `matrix_function`, `singular_value_function`, `spectral_projector` |
| Tensors | `einsum`, `as_operator`, `partial_trace`, `axis_permutation`, `cp_unfold`, `tucker_unfold`; see [Tensors and networks](tensors-and-networks.md) |
| Sparse, hierarchical, state space | `stx.sparsity.static_sparse`, `stx.structures.hodlr`, `stx.structures.hss`, `stx.structures.tensor_train`, `stx.structures.causal_state_space`, `stx.structures.lti_state_space` |
| Matrix-free | `linear(f, shape, dtype)`, `jacobian(f, x)`, `hessian(f, x)`, `stx.structures.tiled_kernel(k, X, right=Y)`, `stx.structures.convolution(kernel, input_shape)`, `stx.randomized.sparse_sketch(shape, key=)` |

[State space and control](state-space-and-control.md) covers the causal state-space
builders in depth.
