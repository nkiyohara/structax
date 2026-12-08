# Solves, log determinants and variances of a sparse matrix

A Gaussian Markov random field on a grid has a sparse precision matrix: each value
interacts with its neighbors only. With the grid Laplacian L and a scale κ²,

$$
Q = L + \kappa^2 I,
$$

and with Q in hand you need three things: the mean Q⁻¹y, the log determinant for the
likelihood, and the marginal variances, the diagonal of Q⁻¹. SciPy's
`scipy.sparse.linalg.splu` gives a sparse LU factor, so log |det Q| can be read from the
diagonal of U, and the variances from n solves, one per column. SciPy has no sparse
Cholesky and no selected inversion. Structax factors Q once by sparse Cholesky, after an
approximate minimum degree ordering that limits fill-in, and answers the solve, the log
determinant and all the variances from that one factor: the variances come from the
selected inverse, which computes the entries of Q⁻¹ on the pattern of the factor and no
others, in one pass (Erisman and Tinney, 1975; Lin et al., 2011).

**You will use:** [`from_scipy`](../reference/interop.md) or `stx.static_sparse` with a
fixed pattern, three queries in one `stx.compute`, and `jax.grad` of a log determinant.

=== "JAX"

    ```python
    import jax
    import numpy as np
    import scipy.sparse as sp

    import structax as stx

    jax.config.update("jax_enable_x64", True)
    k = 20  # a k × k grid
    path = sp.diags_array([-np.ones(k - 1), 2 * np.ones(k), -np.ones(k - 1)], offsets=[-1, 0, 1])
    laplacian = sp.kronsum(path, path, format="csr").tocoo()
    y = np.random.default_rng(0).standard_normal(k * k)


    def precision(kappa2):
        L = laplacian
        values = L.data + kappa2 * (L.row == L.col)
        return stx.static_sparse(values, L.row, L.col, L.shape, stx.positive_definite)


    Q = precision(0.1)
    queries = (stx.solve(Q, y), stx.logdet(Q), stx.diagonal(stx.inv(Q)))
    mean, logdet, variances = stx.unwrap(stx.compute(queries, limits=stx.Limits(form=0)))

    # d log det Q / dκ² = tr(Q⁻¹), the sum of the variances.
    logdet_of = lambda kappa2: stx.compute(stx.logdet(precision(kappa2)), limits=stx.Limits(form=0))
    derivative = jax.jit(jax.grad(lambda kappa2: logdet_of(kappa2).value))(0.1)
    print(f"log det {logdet:.4f}, sum of variances {variances.sum():.4f}")
    print(f"derivative of log det in κ² {derivative:.4f}")
    ```

    ```text
    log det 494.6054, sum of variances 166.5816
    derivative of log det in κ² 166.5816
    ```

    ??? success "Checked against a dense computation"

        ```python
        dense = (laplacian + 0.1 * sp.eye_array(k * k)).toarray()
        np.testing.assert_allclose(mean, np.linalg.solve(dense, y), rtol=1e-10)
        np.testing.assert_allclose(logdet, np.linalg.slogdet(dense)[1], rtol=1e-12)
        np.testing.assert_allclose(variances, np.diag(np.linalg.inv(dense)), rtol=1e-10)
        np.testing.assert_allclose(derivative, np.trace(np.linalg.inv(dense)), rtol=1e-10)
        ```

=== "NumPy / SciPy"

    ```python
    import numpy as np
    import scipy.sparse as sp

    import structax as stx
    from structax.interop.scipy import from_scipy

    k = 20  # a k × k grid
    path = sp.diags_array([-np.ones(k - 1), 2 * np.ones(k), -np.ones(k - 1)], offsets=[-1, 0, 1])
    matrix = (sp.kronsum(path, path) + 0.1 * sp.eye_array(k * k)).tocsr()
    y = np.random.default_rng(0).standard_normal(k * k)

    with stx.use_backend("numpy"):
        Q = from_scipy(matrix, stx.positive_definite, static_pattern=True, asarray=np.asarray)
        queries = (stx.solve(Q, y), stx.logdet(Q), stx.diagonal(stx.inv(Q)))
        mean, logdet, variances = stx.unwrap(stx.compute(queries, limits=stx.Limits(form=0)))
    print(f"log det {logdet:.4f}, sum of variances {variances.sum():.4f}")
    print(type(variances).__name__)
    ```

    ```text
    log det 494.6054, sum of variances 166.5816
    ndarray
    ```

    ??? success "Checked against a dense computation"

        ```python
        dense = matrix.toarray()
        np.testing.assert_allclose(mean, np.linalg.solve(dense, y), rtol=1e-10)
        np.testing.assert_allclose(logdet, np.linalg.slogdet(dense)[1], rtol=1e-12)
        np.testing.assert_allclose(variances, np.diag(np.linalg.inv(dense)), rtol=1e-10)
        ```

`static_pattern=True` promises that the sparsity pattern is fixed, so the ordering and the
symbolic factorization are computed once from the pattern while the values stay
arrays: on JAX they can be traced, jitted and differentiated. On the NumPy backend,
`asarray=np.asarray` keeps the values as NumPy arrays, and every result is a NumPy
array.

## What Structax did

```python
import jax
import numpy as np
import scipy.sparse as sp

import structax as stx
from structax.interop.scipy import from_scipy

jax.config.update("jax_enable_x64", True)
k = 20
path = sp.diags_array([-np.ones(k - 1), 2 * np.ones(k), -np.ones(k - 1)], offsets=[-1, 0, 1])
matrix = sp.kronsum(path, path) + 0.1 * sp.eye_array(k * k)
Q = from_scipy(matrix, stx.positive_definite, static_pattern=True)
queries = (stx.solve(Q, np.ones(k * k)), stx.logdet(Q), stx.diagonal(stx.inv(Q)))
print(stx.explain(queries, limits=stx.Limits(form=0), names={Q: "Q"}, brief=True))
```

```text
solve(Q, y)
  through_a_form  (Q)
    sparse_cholesky  (Q)  [shared by solve(Q, y), logdet(Q), diagonal(inv(Q))]
    apply_product  (Q)
      apply_leaf  (factor 0 of the root of Q, adjoint)
      solve_sparse_triangular  (factor 1 of the root of Q)
      solve_sparse_triangular  (factor 1 of the root of Q, adjoint)
      apply_leaf  (factor 0 of the root of Q)
logdet(Q)
  through_a_form  (Q)
    sparse_cholesky  (Q)  [shared]
    logdet_congruent  (Q)
      logabsdet_product  (the root of Q)
        logabsdet_leaf  (factor 0 of the root of Q)
        logabsdet_from_slogdet  (factor 1 of the root of Q)
          slogdet_sparse_triangular  (factor 1 of the root of Q)
            diagonal_static_sparse  (factor 1 of the root of Q)
diagonal(inv(Q))
  selected_inverse_diagonal  (inv(Q))
    sparse_factors_with_selected_inverse  (Q)
      sparse_cholesky  (Q)  [shared]
```

`sparse_cholesky` runs once, `[shared by ...]` all three queries. Its factor is a
permutation (factor 0) times a sparse triangular matrix (factor 1). The solve is two
sparse triangular solves, the log determinant reads the diagonal of the factor, and the
variances come from the selected inverse on the factor's pattern. Under
`stx.Limits(form=0)` nothing dense is formed.

## When the factor is too large: conjugate gradients

On a fine grid the Cholesky factor fills in, and an iteration that only multiplies by Q
is cheaper. Name it, and the plan uses only the sparse product:

```python
import jax
import numpy as np
import scipy.sparse as sp

import structax as stx
from structax.interop.scipy import from_scipy

jax.config.update("jax_enable_x64", True)
k = 200  # 40,000 unknowns
path = sp.diags_array([-np.ones(k - 1), 2 * np.ones(k), -np.ones(k - 1)], offsets=[-1, 0, 1])
matrix = (sp.kronsum(path, path) + 0.1 * sp.eye_array(k * k)).tocsr()
Q = from_scipy(matrix, stx.positive_definite)
y = np.random.default_rng(0).standard_normal(k * k)

cg = stx.CG(rtol=1e-10, max_iterations=1000)
mean = stx.compute(stx.solve(Q, y, method=cg), limits=stx.Limits(form=0))
print(mean.status_name)
```

```text
OK
```

??? success "Checked by the residual"

    ```python
    residual = np.linalg.norm(matrix @ mean.value - y) / np.linalg.norm(y)
    assert residual < 1e-9
    ```

The status is `OK` only when CG reaches the tolerance you named, measured on Q as
written; otherwise it is `NOT_CONVERGED` and the value is NaN. Variances by iteration
are estimates, and the [operators guide](../guide/operators-and-queries.md) shows the
estimators, such as XDiag, that Structax provides for them.

## References

- Patrick R. Amestoy, Timothy A. Davis and Iain S. Duff, *An approximate minimum degree
  ordering algorithm*, SIAM Journal on Matrix Analysis and Applications 1996.
  [doi:10.1137/S0895479894278952](https://doi.org/10.1137/S0895479894278952)
- A. M. Erisman and W. F. Tinney, *On computing certain elements of the inverse of a
  sparse matrix*, Communications of the ACM 1975.
  [doi:10.1145/360680.360704](https://doi.org/10.1145/360680.360704)
- Lin Lin, Chao Yang, Juan C. Meza, Jianfeng Lu, Lexing Ying and Weinan E, *SelInv—an
  algorithm for selected inversion of a sparse symmetric matrix*, ACM Transactions on
  Mathematical Software 2011. [doi:10.1145/1916461.1916464](https://doi.org/10.1145/1916461.1916464)
- Håvard Rue and Leonhard Held, *Gaussian Markov Random Fields: Theory and
  Applications*, Chapman and Hall/CRC 2005.
  [doi:10.1201/9780203492024](https://doi.org/10.1201/9780203492024)
- Magnus R. Hestenes and Eduard Stiefel, *Methods of conjugate gradients for solving
  linear systems*, Journal of Research of the National Bureau of Standards 1952.
  [doi:10.6028/jres.049.044](https://doi.org/10.6028/jres.049.044)

## Next

- [Graphs](graphs.md): heat diffusion and effective resistances on a sparse graph.
- [Poisson equation](poisson.md): sparse Cholesky, a fast transform and CG on one PDE.
