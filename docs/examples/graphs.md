# Diffusion, resistances and spectral counts on a graph

For a graph with weighted adjacency matrix $W$ and degree matrix $D$, the Laplacian
$L = D - W$ answers questions that all look like matrix functions:

$$
u(t) = e^{-tL} b, \qquad R_{ij} = \Sigma_{ii} + \Sigma_{jj} - 2\Sigma_{ij} \ \
\text{with } \Sigma = (L + \delta I)^{-1}, \qquad
\#\{\lambda(L) < \sigma\}.
$$

Heat diffusion needs only products with $L$, so Lanczos computes it matrix-free. The
effective resistances need entries of an inverse, which a sparse Cholesky factor gives
by selected inversion. Counting eigenvalues below $\sigma$ needs only the signs of a
sparse $LDL^\top$ factor of $L - \sigma I$.

**You'll use:** `stx.sparse` and `stx.static_sparse`, `stx.exp` with
`stx.LanczosFunction`, `stx.selected_inverse_entries` and `stx.inertia`
([Operators and queries](../guide/operators-and-queries.md)); `jax.jit` over sparse values
([Results and failures](../guide/results-and-failures.md)).

All three sections use a grid graph with random shortcuts, a small-world network.

## Heat diffusion with Lanczos

On a $100 \times 100$ grid with 400 shortcuts, $L$ has $10{,}000$ rows. Diffuse a unit of
heat from the center for time $t = 2$.

```python
import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
w, shortcuts = 100, 400
n = w * w
path = sp.diags_array([np.ones(w - 1)], offsets=[1], shape=(w, w))
grid = sp.kron(sp.eye(w), path) + sp.kron(path, sp.eye(w))
extra = sp.coo_array((np.ones(shortcuts), rng.integers(0, n, (2, shortcuts))), (n, n))
edges = sp.triu(grid + extra + (grid + extra).T, 1).tocoo()
adjacency = sp.coo_array((np.ones(edges.nnz), (edges.row, edges.col)), (n, n))
adjacency = adjacency + adjacency.T
laplacian = (sp.diags_array(adjacency.sum(axis=1)) - adjacency).tocoo()

L = stx.sparse(laplacian.data, laplacian.row, laplacian.col, (n, n), stx.positive_semidefinite)
b = np.zeros(n)
b[n // 2 + w // 2] = 1.0
t = 2.0
query = stx.apply(stx.exp(-t * L), jnp.asarray(b), method=stx.LanczosFunction(steps=60, rtol=1e-10))
u = stx.compute(query, limits=stx.Limits(form=0))
print(stx.explain(query, limits=stx.Limits(form=0), brief=True))
```

```text
K.operand = -2.0 * A
apply(K, y, method=stx.LanczosFunction(steps=60, rtol=1e-10))
  apply_function_lanczos  (K)
    apply_sum  (K.operand)
      apply_leaf  (K.operand.terms[0])
```

**What Structax did.** Lanczos builds an orthonormal Krylov basis from products with
$L$, at most 60 of them, and evaluates the exponential of the small tridiagonal
projection. It stops early once the estimate meets `rtol`. Each product costs one pass
over the nonzeros of $L$, and nothing of size $n \times n$ is formed.

??? success "Checked against SciPy's `expm_multiply`"

    ```python
    from scipy.sparse.linalg import expm_multiply

    assert u.ok
    np.testing.assert_allclose(u.value, expm_multiply(-t * laplacian.tocsc(), b), atol=1e-12)
    ```

## Effective resistances by selected inversion

With the precision $Q = L + \delta I$, the effective resistance of an edge $(i, j)$ in
the graph grounded through $\delta$ is $\Sigma_{ii} + \Sigma_{jj} - 2\Sigma_{ij}$ with
$\Sigma = Q^{-1}$. Every edge lies in the pattern of the Cholesky factor, so the
Takahashi recursion reads these entries from the factor without forming $\Sigma$. The
plan depends only on the sparsity pattern, so it compiles once for all edge weights.

```python
import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
w, shortcuts, delta = 40, 40, 1e-2
n = w * w
path = sp.diags_array([np.ones(w - 1)], offsets=[1], shape=(w, w))
grid = sp.kron(sp.eye(w), path) + sp.kron(path, sp.eye(w))
extra = sp.coo_array((np.ones(shortcuts), rng.integers(0, n, (2, shortcuts))), (n, n))
edges = sp.triu(grid + extra + (grid + extra).T, 1).tocoo()
i, j = edges.row, edges.col
adjacency = sp.coo_array((rng.uniform(0.5, 2.0, i.size), (i, j)), (n, n))
adjacency = adjacency + adjacency.T
precision = (sp.diags_array(adjacency.sum(axis=1) + delta) - adjacency).tocoo()
rows, cols = np.concatenate([i, j, i]), np.concatenate([i, j, j])


@jax.jit
def resistances(values):
    Q = stx.static_sparse(values, precision.row, precision.col, (n, n), stx.positive_definite)
    entries = stx.compute(stx.selected_inverse_entries(Q, rows, cols), limits=stx.Limits(form=0))
    ii, jj, ij = jnp.split(entries.value, 3)
    return ii + jj - 2 * ij, entries.status


r, status = resistances(jnp.asarray(precision.data))
print(f"{i.size} edges, resistances from {r.min():.3f} to {r.max():.3f}")
```

```text
3159 edges, resistances from 0.281 to 0.863
```

**What Structax did.** One sparse Cholesky factor of $Q$ after a fill-reducing
ordering, then the Takahashi recursion over the factor's pattern, which contains every
requested $(i, j)$. Only entries in the factor's pattern are kept, so the storage is
proportional to the factor's nonzeros, and the work grows with the sum of the squares
of its column counts: far less than forming the dense $n \times n$ inverse.
The status is returned as an array, so it can leave `jax.jit`.

??? success "Checked against a dense inverse"

    At $n = 1600$ the dense inverse is cheap.

    ```python
    covariance = np.linalg.inv(precision.toarray())
    assert int(status) == stx.Status.OK
    expected = covariance[i, i] + covariance[j, j] - 2 * covariance[i, j]
    np.testing.assert_allclose(r, expected, rtol=1e-10)
    ```

## Counting eigenvalues with the inertia

`stx.inertia` returns the numbers of positive, negative and zero eigenvalues of a
Hermitian operator from the signs of the diagonal factor of a sparse $LDL^\top$
factorization; by Sylvester's law of inertia these are the signs of the eigenvalues.
For $L - \sigma I$, the negative count is the number of eigenvalues of $L$ below
$\sigma$, with no eigenvalue computed.

```python
import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
w, shortcuts, sigma = 40, 40, 0.5
n = w * w
path = sp.diags_array([np.ones(w - 1)], offsets=[1], shape=(w, w))
grid = sp.kron(sp.eye(w), path) + sp.kron(path, sp.eye(w))
extra = sp.coo_array((np.ones(shortcuts), rng.integers(0, n, (2, shortcuts))), (n, n))
edges = sp.triu(grid + extra + (grid + extra).T, 1).tocoo()
adjacency = sp.coo_array((np.ones(edges.nnz), (edges.row, edges.col)), (n, n))
adjacency = adjacency + adjacency.T
laplacian = sp.diags_array(adjacency.sum(axis=1)) - adjacency
shifted = (laplacian - sigma * sp.eye(n)).tocoo()


@jax.jit
def inertia(values):
    K = stx.static_sparse(values, shifted.row, shifted.col, (n, n), stx.hermitian)
    counts = stx.compute(stx.inertia(K), limits=stx.Limits(form=0))
    return counts.value, counts.status


counts, status = inertia(jnp.asarray(shifted.data))
print(counts)
```

```text
[1530   70    0]
```

**What Structax did.** One sparse $LDL^\top$ factorization of the indefinite matrix
$L - \sigma I$, and a count of the signs on the diagonal of $D$. Repeating this for a
few shifts $\sigma$ brackets eigenvalues by bisection, a standard way to count graph
eigenvalues in an interval without computing them.

??? success "Checked against dense eigenvalues"

    ```python
    eigenvalues = np.linalg.eigvalsh(laplacian.toarray())
    assert int(status) == stx.Status.OK
    assert int(counts[1]) == np.sum(eigenvalues < sigma)
    ```

## References

- Y. Saad, *Analysis of some Krylov subspace approximations to the matrix exponential
  operator*, SIAM Journal on Numerical Analysis 1992.
  [doi:10.1137/0729014](https://doi.org/10.1137/0729014)
- A. H. Al-Mohy and N. J. Higham, *Computing the action of the matrix exponential, with
  an application to exponential integrators*, SIAM Journal on Scientific Computing 2011.
  [doi:10.1137/100788860](https://doi.org/10.1137/100788860)
- D. J. Klein and M. Randić, *Resistance distance*, Journal of Mathematical Chemistry
  1993. [doi:10.1007/BF01164627](https://doi.org/10.1007/BF01164627)
- A. M. Erisman and W. F. Tinney, *On computing certain elements of the inverse of a
  sparse matrix*, Communications of the ACM 1975.
  [doi:10.1145/360680.360704](https://doi.org/10.1145/360680.360704)
- J. J. Sylvester, *A demonstration of the theorem that every homogeneous quadratic
  polynomial is reducible by real orthogonal substitutions to the form of a sum of
  positive and negative squares*, Philosophical Magazine 1852.
  [doi:10.1080/14786445208647087](https://doi.org/10.1080/14786445208647087)

## Next

- [Sparse matrices](sparse-matrices.md): sparse Cholesky, orderings and selected
  inversion from a SciPy matrix.
- [Poisson equation](poisson.md): the grid Laplacian with fast transforms instead of a
  sparse factor.
- [Operators and queries](../guide/operators-and-queries.md): matrix functions such as
  `stx.exp` and the methods that evaluate them.
