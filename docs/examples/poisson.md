# Poisson's equation on a square with fast sine transforms

The five-point finite-difference Laplacian on an $n \times n$ interior grid with zero
boundary values is the Kronecker sum

$$
K = T \otimes I + I \otimes T, \qquad
T = \frac{1}{h^2}\operatorname{tridiag}(-1, 2, -1),
$$

and solving $Ku = f$ is the discrete Poisson problem. Every $T$ is diagonalized by the
same discrete sine transform, so both axes share one eigenbasis: the solve and the log
determinant cost a few fast transforms and a division. How you store $T$ decides whether
Structax can use that.

**You'll use:** `stx.tridiagonal_toeplitz`, `stx.kron_sum`, `stx.banded` and
`stx.static_sparse` ([Operators and queries](../guide/operators-and-queries.md)); planning
errors and `Limits` ([Planning and limits](../guide/planning-and-limits.md)); and
`plan.verified` ([Results and failures](../guide/results-and-failures.md)).

## Store the two coefficients: sine transforms

On a $255 \times 255$ grid, $K$ has $65{,}025$ rows. Stored densely it would need
$4.2 \times 10^9$ entries.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
n = 255
h = 1.0 / (n + 1)
T = stx.tridiagonal_toeplitz(n, 2.0 / h**2, -1.0 / h**2)
K = stx.kron_sum(T, T)
f = jnp.asarray(np.random.default_rng(0).standard_normal(n * n))

queries = stx.solve(K, f), stx.logdet(K)
plan = stx.plan(queries, limits=stx.Limits(form=0))
u, logdet = plan(queries)
print(plan.explain(brief=True))
print(plan.verified)
```

```text
solve(K, y)
  through_a_form  (K)
    separate_eigen_axes  (K)  [shared by solve(K, y), logdet(K)]
      separate_with_identity  (K.terms[0].factors[1], K.terms[0].factors[0])  [shared by solve(K, y), logdet(K)]
        diagonalize_tridiagonal_toeplitz  (K.terms[0].factors[0])  [shared by solve(K, y), logdet(K)]
      separate_with_identity  (K.terms[0].factors[1], K.terms[0].factors[0])  [shared]
    apply_product  (K)
      apply_kron  (the eigenvectors of K)
        apply_leaf  (the common basis of K.terms[0].factors[1] and K.terms[0].factors[0])
      solve_diagonal  (the eigenvalues of K)
logdet(K)
  through_a_form  (K)
    separate_eigen_axes  (K)  [shared]
    logdet_congruent  (K)
      logabsdet_unitary  (the eigenvectors of K)
(('K', positive_definite),)
```

**What Structax did.** It recognized that both terms of the Kronecker sum are
diagonalized by the same sine basis (`separate_eigen_axes`), so
$K = (S \otimes S)\,\Lambda\,(S \otimes S)^{-1}$ with $\Lambda$ diagonal. The solve is a
transform, a division and an inverse transform, $O(n^2 \log n)$; the log determinant is
$\sum_{ij} \log(\lambda_i + \lambda_j)$. The eigenvalues are all positive, which also
proves $K$ positive definite: `plan.verified` reports it, so no promise is needed.

??? success "The same by hand, with SciPy's DST-I"

    The type-I discrete sine transform diagonalizes $T$ with eigenvalues
    $\lambda_k = (2 - 2\cos(k\pi / (n + 1))) / h^2$.

    ```python
    from scipy.fft import dstn, idstn

    eigenvalues = (2 - 2 * np.cos(np.arange(1, n + 1) * np.pi * h)) / h**2
    grid = eigenvalues[:, None] + eigenvalues[None, :]
    expected = idstn(dstn(np.asarray(f).reshape(n, n), type=1) / grid, type=1)
    assert u.ok and logdet.ok
    np.testing.assert_allclose(u.value, expected.ravel(), rtol=1e-10, atol=1e-15)
    np.testing.assert_allclose(logdet.value, np.log(grid).sum(), rtol=1e-12)
    ```

## Store a band: an explicit refusal

Stored as a general band, $T$ carries no promise that a sine transform diagonalizes it.
An eigenbasis is still possible, but only after forming the $n \times n$ factor, and
`Limits(form=0)` forbids that. The planner refuses and says what would work.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
n = 255
main, off = np.full(n, 2.0), np.full(n - 1, -1.0)
T = stx.banded((off, main, off), (-1, 0, 1), stx.positive_definite)
K = stx.kron_sum(T, T)
f = jnp.asarray(np.random.default_rng(0).standard_normal(n * n))

try:
    stx.plan(stx.solve(K, f), limits=stx.Limits(form=0))
except stx.PlanningError as error:
    print(error)
u = stx.compute(stx.solve(K, f), limits=stx.Limits(form=n * n))
```

```text
cannot answer  solve(K, y)
  at       K.terms[0].factors[0], K.terms[0].factors[1]
  missing  pencil: forming the matrix needs 65025 entries; the limit is 0
  options  limits=stx.Limits(form=65025)
           limits=stx.Limits(form=4228250625)
           stx.solve(K, y, method=stx.BiCGSTAB())
           stx.solve(K, y, method=stx.Chebyshev())
           stx.solve(K, y, method=stx.FlexibleCG())
           stx.solve(K, y, method=stx.FlexibleGMRES())
           stx.solve(K, y, method=stx.BlockCG())
           stx.solve(K, y, method=stx.BlockGMRES())
           stx.solve(K, y, method=stx.CG())
           stx.solve(K, y, method=stx.MINRES())
           stx.solve(K, y, method=stx.GMRES())
```

**What Structax did.** With room to form one $n \times n$ factor
(`Limits(form=n * n)`), it forms $T$ once, takes its symmetric eigendecomposition and
separates both axes with it: $O(n^3)$ once, then $O(n^3)$ per solve through two
dense $n \times n$ products, still far from the $O(n^6)$ of a dense solve. Storing $T$
with `stx.tridiagonal_toeplitz`, as above, skips the eigendecomposition entirely.

??? success "The same by hand, with SciPy's DST-I"

    ```python
    from scipy.fft import dstn, idstn

    eigenvalues = 2 - 2 * np.cos(np.arange(1, n + 1) * np.pi / (n + 1))
    grid = eigenvalues[:, None] + eigenvalues[None, :]
    expected = idstn(dstn(np.asarray(f).reshape(n, n), type=1) / grid, type=1)
    assert u.ok
    np.testing.assert_allclose(u.value, expected.ravel(), atol=1e-10)
    ```

## Store a sparse pattern: sparse Cholesky under `jit`

As a coordinate sparse matrix, the same operator is factored by sparse Cholesky after a
fill-reducing ordering. The pattern is static and the values are traced, so the whole
computation compiles under `jit`, and one factor serves the solve, the log determinant
and the diagonal of the inverse.

```python
import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

import structax as stx

jax.config.update("jax_enable_x64", True)
n = 30
T = sp.diags_array([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], offsets=[-1, 0, 1])
L = (sp.kron(T, sp.eye(n)) + sp.kron(sp.eye(n), T)).tocoo()
f = jnp.asarray(np.random.default_rng(0).standard_normal(n * n))


def laplacian(values, ordering="nested_dissection"):
    return stx.static_sparse(
        values, L.row, L.col, L.shape, stx.positive_definite, ordering=ordering
    )


def queries(values):
    K = laplacian(values)
    return stx.solve(K, f), stx.logdet(K), stx.diagonal(stx.inv(K))


for ordering in ("natural", "amd", "nested_dissection"):
    print(ordering, stx.analyze_sparse(laplacian(L.data, ordering)).nnz)

compute = jax.jit(lambda values: stx.compute(queries(values), limits=stx.Limits(form=0)))
u, logdet, variances = compute(jnp.asarray(L.data))
```

```text
natural 27029
amd 12014
nested_dissection 10463
```

**What Structax did.** The orderings trade fill-in: the natural row-by-row order fills
the whole band of the factor, while nested dissection, which splits the grid by
separators recursively, keeps the factor about 2.6 times sparser. One sparse Cholesky
factor answers the solve and the log determinant, and selected inversion reads the
diagonal of $K^{-1}$ off the factor's pattern. Because only the values are traced, a
new set of values reuses the compiled program.

??? success "Checked against a dense computation"

    At $900$ unknowns the dense matrix is cheap.

    ```python
    dense = L.toarray()
    assert u.ok and logdet.ok and variances.ok
    np.testing.assert_allclose(u.value, np.linalg.solve(dense, f), rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(logdet.value, np.linalg.slogdet(dense)[1], rtol=1e-12)
    np.testing.assert_allclose(variances.value, np.diag(np.linalg.inv(dense)), rtol=1e-10)
    ```

## References

- B. L. Buzbee, G. H. Golub and C. W. Nielson, *On direct methods for solving Poisson's
  equations*, SIAM Journal on Numerical Analysis 1970.
  [doi:10.1137/0707049](https://doi.org/10.1137/0707049)
- R. J. LeVeque, *Finite Difference Methods for Ordinary and Partial Differential
  Equations*, SIAM 2007. [doi:10.1137/1.9780898717839](https://doi.org/10.1137/1.9780898717839)
- A. George, *Nested dissection of a regular finite element mesh*, SIAM Journal on
  Numerical Analysis 1973. [doi:10.1137/0710032](https://doi.org/10.1137/0710032)
- P. R. Amestoy, T. A. Davis and I. S. Duff, *An approximate minimum degree ordering
  algorithm*, SIAM Journal on Matrix Analysis and Applications 1996.
  [doi:10.1137/S0895479894278952](https://doi.org/10.1137/S0895479894278952)

## Next

- [Tensor trains](tensor-trains.md): the same Laplacian in ten dimensions, as a tensor
  train.
- [Sparse matrices](sparse-matrices.md): sparse Cholesky, selected inversion and
  orderings in more depth.
- [Planning and limits](../guide/planning-and-limits.md): reading a planning error and
  choosing a limit.
