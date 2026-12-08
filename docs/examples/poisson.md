<!-- generated-from: notebooks/poisson.py -->

# Poisson's equation with fast sine transforms

<div class="notebook-actions" markdown>

[Open in Colab](https://colab.research.google.com/github/nkiyohara/structax/blob/main/notebooks/poisson.ipynb){ .md-button .md-button--primary .notebook-colab target="_blank" rel="noopener" }
[Download .ipynb](https://raw.githubusercontent.com/nkiyohara/structax/main/notebooks/poisson.ipynb){ .md-button .notebook-download download="poisson.ipynb" }

</div>

Hold the edges of a square metal plate at temperature zero and inject heat inside it
at a rate $f(x, y)$. Once the temperature $u$ stops changing, heat flowing out of
every small patch balances the heat put in, which is Poisson's equation

$$
-\Delta u = f \quad \text{on } (0, 1)^2, \qquad u = 0 \text{ on the boundary}.
$$

On an $n \times n$ grid of interior points with spacing $h = 1/(n + 1)$, the
five-point stencil replaces $-\Delta u$ at a point by four times its value minus its
four neighbours, divided by $h^2$. One row of the matrix per grid point, the whole
system is

$$
K u = f, \qquad
K = T \otimes I + I \otimes T, \qquad
T = \frac{1}{h^2}\operatorname{tridiag}(-1, 2, -1),
$$

a Kronecker sum: $T$ differences along one axis, and $I$ leaves the other alone.
$K$ has $n^2$ rows, so a $255 \times 255$ grid already has $65{,}025$ unknowns and
$4.2 \times 10^9$ matrix entries. The structure that makes it cheap is that every
$T$ is diagonalized by the same discrete sine transform: its eigenvectors are the
vibration modes $\sin(k\pi x)$ of a string with fixed ends. In that basis $K$ is
diagonal, and solving is a transform, a division and an inverse transform.

This notebook lets Structax find that route, checks it against SciPy's sine
transform, measures the discretization error as the grid is refined, compares it
with conjugate gradients on the same matrix, and shows what changes when $T$ is
stored as a general band or a sparse pattern instead.

**Hardware:** CPU. A GPU is optional, for larger problem sizes.

**You will use:** `stx.tridiagonal_toeplitz`, `stx.kron_sum`, `stx.banded`,
`stx.static_sparse`, `stx.analyze_sparse`, `stx.solve`, `stx.logdet` and
`stx.diagonal` of `stx.inv`, with `stx.CG` and `stx.Limits`
([Operators](../reference/operators.md), [Structures](../reference/structures.md),
[Queries](../reference/queries.md), [Methods](../reference/methods.md),
[Planning](../reference/planning.md)).

```python
import functools

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from scipy.fft import dstn, idstn

import structax as stx

jax.config.update("jax_enable_x64", True)
```

## A heated plate as a Kronecker sum

To know the right answer, pick the temperature first and work out the heat source
that produces it, a manufactured solution:

$$
u_\star(x, y) = e^{x + y} \sin(\pi x) \sin(\pi y), \qquad
f = -\Delta u_\star
= e^{x+y}\bigl[(2\pi^2 - 2)\, s - 2\pi\,(\cos\pi x \sin\pi y + \sin\pi x \cos\pi y)\bigr],
$$

with $s = \sin(\pi x)\sin(\pi y)$. `stx.tridiagonal_toeplitz` stores $T$ as its two
coefficients, and `stx.kron_sum` stores $K$ as the pair of factors.

```python
def exact(x, y):
    return np.exp(x + y) * np.sin(np.pi * x) * np.sin(np.pi * y)


def source(x, y):
    """-Δ of `exact`, worked out by hand."""
    s = np.sin(np.pi * x) * np.sin(np.pi * y)
    mixed = np.cos(np.pi * x) * np.sin(np.pi * y) + np.sin(np.pi * x) * np.cos(np.pi * y)
    return np.exp(x + y) * ((2 * np.pi**2 - 2) * s - 2 * np.pi * mixed)


def grid(n):
    x = np.arange(1, n + 1) / (n + 1)
    return np.meshgrid(x, x, indexing="ij")


def laplacian(n):
    h = 1.0 / (n + 1)
    T = stx.tridiagonal_toeplitz(n, 2.0 / h**2, -1.0 / h**2)
    return stx.kron_sum(T, T)


n = 255
X, Y = grid(n)
f = jnp.asarray(source(X, Y).ravel())
K = laplacian(n)
queries = stx.solve(K, f), stx.logdet(K)
plan = stx.plan(queries, limits=stx.Limits(form=0))
print("unknowns:", K.shape[0])
print(plan.explain(brief=True))
print(plan.verified)
```

```text
unknowns: 65025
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
$K = (S \otimes S)\,\Lambda\,(S \otimes S)^{-1}$ with $\Lambda$ diagonal. The solve
is a transform, a division and an inverse transform, $O(n^2 \log n)$; the log
determinant is $\sum_{ij} \log(\lambda_i + \lambda_j)$. The eigenvalues are all
positive, which also proves $K$ positive definite: `plan.verified` reports it, so no
promise was needed. `Limits(form=0)` forbade forming any matrix, so nothing of size
$n \times n$, let alone $n^2 \times n^2$, was built.

Wrapped in `jax.jit`, the same queries compile once into a single program; a new
source of the same size reuses it.

```python
@jax.jit
def poisson(f):
    K = laplacian(int(round(f.shape[0] ** 0.5)))
    return stx.compute((stx.solve(K, f), stx.logdet(K)), limits=stx.Limits(form=0))


u, logdet = poisson(f)
error = np.abs(np.asarray(u.value) - exact(X, Y).ravel()).max()
print("status:", u.status_name, logdet.status_name)
print(f"largest error against the exact temperature: {error:.1e}")
```

```text
status: OK OK
largest error against the exact temperature: 2.7e-05
```

??? success "The same by hand, with SciPy's DST-I"

    ```python
    # The type-I sine transform diagonalizes T, with eigenvalues (2 - 2 cos(kπh)) / h².
    h = 1.0 / (n + 1)
    eigenvalues = (2 - 2 * np.cos(np.arange(1, n + 1) * np.pi * h)) / h**2
    both = eigenvalues[:, None] + eigenvalues[None, :]
    expected = idstn(dstn(np.asarray(f).reshape(n, n), type=1) / both, type=1)
    assert u.ok and logdet.ok
    np.testing.assert_allclose(u.value, expected.ravel(), rtol=1e-10, atol=1e-15)
    np.testing.assert_allclose(logdet.value, np.log(both).sum(), rtol=1e-12)
    print("solve and log determinant match SciPy's DST-I: True")
    ```

    ```text
    solve and log determinant match SciPy's DST-I: True
    ```

## Refining the grid

The five-point stencil is second-order accurate: halving $h$ should divide the error
by four. Solve on grids from $7 \times 7$ to $255 \times 255$; each new size is a new
shape, so `poisson` compiles once per size.

```python
sizes = [7, 15, 31, 63, 127, 255]
errors, midlines = [], {}
for size in sizes:
    Xs, Ys = grid(size)
    solution, _ = poisson(jnp.asarray(source(Xs, Ys).ravel()))
    temperature = np.asarray(solution.value).reshape(size, size)
    errors.append(np.abs(temperature - exact(Xs, Ys)).max())
    midlines[size] = Xs[:, 0], temperature[:, size // 2]  # the line y = 1/2

spacings = 1.0 / (np.array(sizes) + 1)
order = np.polyfit(np.log(spacings), np.log(errors), 1)[0]
print(f"observed order of accuracy: {order:.2f}")
print("error divides by about 4 per halving:", bool(np.all(np.diff(np.log2(errors)) < -1.9)))
```

```text
observed order of accuracy: 1.99
error divides by about 4 per halving: True
```

![The five-point Poisson solution converges at second order](../figures/examples/poisson-refinement-light.svg#only-light)
![The five-point Poisson solution converges at second order](../figures/examples/poisson-refinement-dark.svg#only-dark)

On the left, even the $7 \times 7$ grid sits close to the exact temperature: the
error is a few percent of a degree, invisible at this scale. On the right the error
falls by a factor of four each time $h$ halves, parallel to the dashed $h^2$ line,
down to $3 \times 10^{-5}$ at $n = 255$. Smaller errors need finer grids, which is
where the cost of each solve starts to matter.

## Why not iterate? Conjugate gradients on the same matrix

$K$ is symmetric positive definite, so conjugate gradients (CG) applies, using only
products with $K$. Its convergence is governed by the condition number: the
eigenvalues of $K$ run from about $2\pi^2$ to $8/h^2$, so
$\kappa(K) \approx 4 / (\pi h)^2$ grows like $n^2$, and CG needs a number of
iterations proportional to $\sqrt{\kappa} \propto n$. Each iteration sweeps the
grid once, so CG costs $O(n^3)$ against $O(n^2 \log n)$ for the sine transforms.

CG needs the promise that $K$ is positive definite, given with `stx.assume`. Run it
to a range of tolerances: each `rtol` is a static setting, so it compiles a new
program, and the iteration count comes back in the diagnostics. The residual
$\|f - Ku\|/\|f\|$ is measured independently, with the stencil written out in NumPy.

```python
def stencil(u, size):
    """K u for the five-point Laplacian, written out with array shifts."""
    grid_u = np.pad(u.reshape(size, size), 1)
    neighbours = grid_u[:-2, 1:-1] + grid_u[2:, 1:-1] + grid_u[1:-1, :-2] + grid_u[1:-1, 2:]
    return ((4 * grid_u[1:-1, 1:-1] - neighbours) * (size + 1) ** 2).ravel()


@functools.partial(jax.jit, static_argnames="rtol")
def conjugate_gradients(f, rtol):
    K = stx.assume(laplacian(int(round(f.shape[0] ** 0.5))), stx.positive_definite)
    return stx.compute(stx.solve(K, f, method=stx.CG(rtol=rtol)), limits=stx.Limits(form=0))


tolerances = [1e-2, 1e-4, 1e-6, 1e-8, 1e-10]
cg_sizes = [15, 31, 63, 127]
cg_runs, direct_residual = {}, {}
for size in cg_sizes:
    Xs, Ys = grid(size)
    rhs = source(Xs, Ys).ravel()
    runs = []
    for rtol in tolerances:
        result = conjugate_gradients(jnp.asarray(rhs), rtol)
        residual = np.linalg.norm(rhs - stencil(np.asarray(result.value), size))
        runs.append((int(result.diagnostics.iterations), residual / np.linalg.norm(rhs)))
    cg_runs[size] = runs
    direct, _ = poisson(jnp.asarray(rhs))
    direct_residual[size] = np.linalg.norm(rhs - stencil(np.asarray(direct.value), size))
    direct_residual[size] /= np.linalg.norm(rhs)

to_1e8 = np.array([cg_runs[size][3][0] for size in cg_sizes])
print(
    "every CG run met its tolerance:",
    all(r <= t for s in cg_sizes for (_, r), t in zip(cg_runs[s], tolerances)),
)
print(
    "iterations to 1e-8 roughly double with n:",
    bool(np.all(np.abs(to_1e8[1:] / to_1e8[:-1] - 2) < 0.3)),
)
print(f"condition number of K at n = 127: {4 / (np.pi / 128) ** 2:.1e}")
print("sine-transform residuals below 1e-11:", all(r < 1e-11 for r in direct_residual.values()))
```

```text
every CG run met its tolerance: True
iterations to 1e-8 roughly double with n: True
condition number of K at n = 127: 6.6e+03
sine-transform residuals below 1e-11: True
```

![Conjugate gradients slows down as the grid is refined; the sine transform does not](../figures/examples/poisson-cg-light.svg#only-light)
![Conjugate gradients slows down as the grid is refined; the sine transform does not](../figures/examples/poisson-cg-dark.svg#only-dark)

Each CG curve is a straight line on the log scale, a fixed reduction per iteration,
and the slope halves every time $n$ doubles. On the right, the iteration count to
reach $10^{-8}$ tracks the dashed line proportional to $n$, as $\sqrt{\kappa}$
predicts. The sine-transform solve has no iterations to count: one pass reaches
rounding level, below the dashed horizontal line at every size here. (That level
itself grows like $\kappa$ times the machine precision, the accuracy any solver can
promise for the residual of an ill-conditioned matrix.) A good preconditioner
narrows the gap for CG, but only when the structure is known does the solve become
exact in $O(n^2 \log n)$.

## Store a band: an explicit refusal

The fast route depends on how $T$ is stored, not on its values. Stored as a general
band, $T$ carries no promise that a sine transform diagonalizes it. An eigenbasis is
still possible, but only after forming the $n \times n$ factor, and
`Limits(form=0)` forbids that. The planner refuses, and says what would work. A
$63 \times 63$ grid keeps the search short.

```python
k = 63
Xk, Yk = grid(k)
f_band = jnp.asarray(source(Xk, Yk).ravel())
main, off = np.full(k, 2.0 * (k + 1) ** 2), np.full(k - 1, -1.0 * (k + 1) ** 2)
T_band = stx.banded((off, main, off), (-1, 0, 1), stx.positive_definite)
K_band = stx.kron_sum(T_band, T_band)

try:
    stx.plan(stx.solve(K_band, f_band), limits=stx.Limits(form=0))
except stx.PlanningError as planning_error:
    print(planning_error)

banded_solve = jax.jit(lambda f: stx.compute(stx.solve(K_band, f), limits=stx.Limits(form=k * k)))
u_band = banded_solve(f_band)
print("status with Limits(form=k * k):", u_band.status_name)
```

```text
cannot answer  solve(K, y)
  at       K.terms[0].factors[0], K.terms[0].factors[1]
  missing  pencil: forming the matrix needs 3969 entries; the limit is 0
  options  limits=stx.Limits(form=3969)
           limits=stx.Limits(form=15752961)
           stx.solve(K, y, method=stx.BiCGSTAB())
           stx.solve(K, y, method=stx.Chebyshev())
           stx.solve(K, y, method=stx.FlexibleCG())
           stx.solve(K, y, method=stx.FlexibleGMRES())
           stx.solve(K, y, method=stx.BlockCG())
           stx.solve(K, y, method=stx.BlockGMRES())
           stx.solve(K, y, method=stx.CG())
           stx.solve(K, y, method=stx.MINRES())
           stx.solve(K, y, method=stx.GMRES())
status with Limits(form=k * k): OK
```

**What Structax did.** With room to form one $k \times k$ factor
(`Limits(form=k * k)`), it forms $T$ once, takes its symmetric eigendecomposition and
separates both axes with it: $O(k^3)$ once, then $O(k^3)$ per solve through two
dense $k \times k$ products, still far from the $O(k^6)$ of a dense solve. Storing
$T$ with `stx.tridiagonal_toeplitz`, as above, skips the eigendecomposition entirely.

??? success "The same as the sine-transform solve"

    ```python
    assert u_band.ok
    u_sine, _ = poisson(f_band)
    np.testing.assert_allclose(u_band.value, u_sine.value, rtol=1e-9, atol=1e-12)
    print("banded eigenbasis solve matches the sine-transform solve: True")
    ```

    ```text
    banded eigenbasis solve matches the sine-transform solve: True
    ```

## Store a sparse pattern: sparse Cholesky under `jit`

As a coordinate sparse matrix, the same operator is factored by sparse Cholesky
after a fill-reducing ordering. The pattern is static and the values are traced, so
the whole computation compiles under `jax.jit`, and one factor serves the solve, the
log determinant and the diagonal of the inverse. A $30 \times 30$ grid keeps the
dense check cheap.

```python
m = 30
T_sparse = sp.diags_array([-np.ones(m - 1), 2 * np.ones(m), -np.ones(m - 1)], offsets=[-1, 0, 1])
L = (sp.kron(T_sparse, sp.eye(m)) + sp.kron(sp.eye(m), T_sparse)).tocoo()
g = jnp.asarray(np.random.default_rng(0).standard_normal(m * m))


def sparse_laplacian(values, ordering="nested_dissection"):
    return stx.static_sparse(
        values, L.row, L.col, L.shape, stx.positive_definite, ordering=ordering
    )


for ordering in ("natural", "amd", "nested_dissection"):
    print(
        f"{ordering:>17}: factor nonzeros",
        stx.analyze_sparse(sparse_laplacian(L.data, ordering)).nnz,
    )


@jax.jit
def sparse_queries(values):
    K = sparse_laplacian(values)
    queries = stx.solve(K, g), stx.logdet(K), stx.diagonal(stx.inv(K))
    return stx.compute(queries, limits=stx.Limits(form=0))


u_sparse, logdet_sparse, variances = sparse_queries(jnp.asarray(L.data))
print("status:", u_sparse.status_name, logdet_sparse.status_name, variances.status_name)
```

```text
          natural: factor nonzeros 27029
              amd: factor nonzeros 12014
nested_dissection: factor nonzeros 10463
status: OK OK OK
```

**What Structax did.** The orderings trade fill-in: the natural row-by-row order
fills the whole band of the factor, while nested dissection, which splits the grid
by separators recursively, keeps the factor about 2.6 times sparser. One sparse
Cholesky factor answers the solve and the log determinant, and selected inversion
reads the diagonal of $K^{-1}$ off the factor's pattern. Because only the values are
traced, a new set of values reuses the compiled program.

??? success "Checked against a dense computation"

    ```python
    dense = L.toarray()
    assert u_sparse.ok and logdet_sparse.ok and variances.ok
    np.testing.assert_allclose(u_sparse.value, np.linalg.solve(dense, g), rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(logdet_sparse.value, np.linalg.slogdet(dense)[1], rtol=1e-12)
    np.testing.assert_allclose(variances.value, np.diag(np.linalg.inv(dense)), rtol=1e-10)
    print("solve, log determinant and diagonal of the inverse match NumPy: True")
    ```

    ```text
    solve, log determinant and diagonal of the inverse match NumPy: True
    ```

## References

- B. L. Buzbee, G. H. Golub and C. W. Nielson, *On direct methods for solving
  Poisson's equations*, SIAM J. Numer. Anal. 7 (1970).
  [doi:10.1137/0707049](https://doi.org/10.1137/0707049)
- R. J. LeVeque, *Finite Difference Methods for Ordinary and Partial Differential
  Equations*, SIAM (2007).
  [doi:10.1137/1.9780898717839](https://doi.org/10.1137/1.9780898717839)
- M. R. Hestenes and E. Stiefel, *Methods of conjugate gradients for solving linear
  systems*, J. Res. Natl. Bur. Stand. 49 (1952).
  [doi:10.6028/jres.049.044](https://doi.org/10.6028/jres.049.044)
- A. George, *Nested dissection of a regular finite element mesh*, SIAM J. Numer.
  Anal. 10 (1973). [doi:10.1137/0710032](https://doi.org/10.1137/0710032)
- P. R. Amestoy, T. A. Davis and I. S. Duff, *An approximate minimum degree ordering
  algorithm*, SIAM J. Matrix Anal. Appl. 17 (1996).
  [doi:10.1137/S0895479894278952](https://doi.org/10.1137/S0895479894278952)

**Next:** [Tensor trains](tensor-trains.md) for the same Laplacian in ten
dimensions, [Sparse matrices](sparse-matrices.md) for sparse Cholesky and orderings
in more depth, and [Planning and limits](../guide/planning-and-limits.md) for
reading a planning error.
