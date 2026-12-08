# Gaussian processes at scale without a dense Cholesky

A Gaussian-process regression model with covariance $K$ (kernel plus noise) and
observations $y$ is fitted by minimizing its negative log marginal likelihood

$$
\mathcal{L} = \tfrac12\left(y^\top K^{-1} y + \log\det K + n \log 2\pi\right).
$$

The textbook route is one dense Cholesky factor of $K$: $O(n^3)$ work and $n^2$ stored
entries. The inputs and the kernel usually give $K$ a structure with a cheaper route,
exact or iterative. Write that structure down, ask for the solve and the log determinant
together, and Structax picks the route and shares the work between the two.

**You'll use:** `stx.toeplitz`, `stx.tiled_kernel`, `stx.hodlr`, `stx.kron` and
`stx.low_rank` ([Operators and queries](../guide/operators-and-queries.md)); joint queries
that share one factor and `stx.cost` ([Planning and limits](../guide/planning-and-limits.md));
`jax.grad` through a plan ([Derivatives](../guide/derivatives.md)).

| Inputs and kernel | Structure of $K$ | Builder | Route |
|---|---|---|---|
| Regular 1-D grid, stationary kernel | Toeplitz | `stx.toeplitz` | superfast Schur factor, exact |
| Scattered points, any kernel | none; entries on demand | `stx.tiled_kernel` | CG and stochastic Lanczos quadrature |
| Sorted 1-D points, exponential kernel | HODLR with rank-one blocks | `stx.hodlr` | hierarchical Cholesky, exact |
| Product grid, separable kernel, plus a low-rank term | Kronecker plus low rank | `stx.kron`, `stx.low_rank` | Cholesky per axis and Woodbury, exact |

## A regular grid: Toeplitz

A stationary kernel on equally spaced inputs gives a Toeplitz covariance: entry $(i, j)$
depends only on $i - j$, so the first column describes the whole matrix. Here $n = 2048$.

```python
import jax
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
n, lengthscale, noise = 2048, 0.5, 0.1
t = np.linspace(0.0, 100.0, n)
column = np.exp(-0.5 * ((t - t[0]) / lengthscale) ** 2)
column[0] += noise
y = rng.normal(size=n)

K = stx.toeplitz(column, stx.positive_definite)
queries = stx.solve(K, y), stx.logdet(K)
plan = stx.plan(queries, limits=stx.Limits(form=0))
alpha, logdet = plan(queries)
nll = (y @ alpha.value + logdet.value + n * np.log(2 * np.pi)) / 2
print(plan.explain(brief=True))
print(plan.cost())
```

```text
solve(K, y)
  through_a_form  (K)
    superfast_toeplitz  (K)  [shared by solve(K, y), logdet(K)]
    solve_toeplitz  (the factorization of K)
logdet(K)
  through_a_form  (K)
    superfast_toeplitz  (K)  [shared]
    logdet_toeplitz  (the factorization of K)
stage | flops | stored entries | depth
factor | 2062265 | 241677 | 18
solve(K, y) | 497664 | 124929 | 33
logdet(K) | 4096 | 2049 | 2
checks | 210997 | 67658 | 91
```

**What Structax did.** It factored $K$ once with the superfast Schur algorithm,
$O(n \log^2 n)$, and answered both queries from that factor. The cost model counts
about $2.1 \times 10^6$ flops for the factor. A dense Cholesky factor of the same matrix
takes $n^3/3 \approx 2.9 \times 10^9$ flops and $n^2 \approx 4.2 \times 10^6$ stored
entries, and the gap widens with $n$. `Limits(form=0)` forbids forming any matrix, so the plan cannot fall back to
dense.

??? success "The same by hand, with Levinson–Durbin"

    The classical $O(n^2)$ route: SciPy's Levinson solver for $K^{-1} y$, and the Durbin
    recursion for $\log\det K$ as the sum of the logs of the prediction-error variances.

    ```python
    import scipy.linalg

    a, error = np.zeros(0), column[0]
    expected_logdet = np.log(error)
    for k in range(1, n):
        reflection = (column[k] - a @ column[k - 1 : 0 : -1]) / error
        a = np.concatenate([a - reflection * a[::-1], [reflection]])
        error *= 1 - reflection**2
        expected_logdet += np.log(error)

    assert alpha.ok and logdet.ok
    np.testing.assert_allclose(alpha.value, scipy.linalg.solve_toeplitz(column, y), atol=1e-10)
    np.testing.assert_allclose(logdet.value, expected_logdet, rtol=1e-11)
    ```

## Scattered points: the exact kernel, never stored

Scattered inputs in two dimensions give $K$ no structure. `stx.tiled_kernel` evaluates
the kernel tile by tile inside each product, so $K$ is used exactly but never stored.
Conjugate gradients (CG) answers the solve, and stochastic Lanczos quadrature (SLQ)
estimates the log determinant from random probes.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(1)
n, lengthscale, noise = 1000, 0.2, 0.1
x = jnp.asarray(rng.uniform(size=(n, 2)))
y = jnp.asarray(rng.normal(size=n))


def rbf(p, q, lengthscale):
    squared = jnp.sum((p[:, None, :] - q[None, :, :]) ** 2, axis=-1)
    return jnp.exp(-0.5 * squared / lengthscale**2)


kernel = stx.tiled_kernel(
    rbf, x, None, stx.positive_semidefinite, parameters=(lengthscale,), tile_size=256
)
K = stx.diag(jnp.full(n, noise), stx.positive_definite) + kernel
cg = stx.CG(rtol=1e-10, preconditioner=None)
slq = stx.SLQ(32, steps=30, solve=cg, derivative="logdet")
queries = stx.solve(K, y, method=cg), stx.logdet(K, method=slq, key=jax.random.key(0))
alpha, logdet = stx.compute(queries, limits=stx.Limits(form=0))
print(alpha.status_name, logdet.status_name, int(alpha.diagnostics.iterations))
print(f"log det K ≈ {logdet.value:.0f} ± {logdet.diagnostics.standard_error:.0f}")
```

```text
OK OK 113
log det K ≈ -2121 ± 9
```

**What Structax did.** One shared Krylov pass applies $K$ to the CG direction and all
32 Lanczos probes together, so each sweep over the kernel tiles serves both queries.
SLQ reports a standard error with its estimate. With `derivative="logdet"`, `jax.grad`
of this estimate uses Jacobi's formula $\operatorname{tr}(K^{-1}\,\mathrm{d}K)$ on the
same probes instead of differentiating the quadrature; see
[Derivatives](../guide/derivatives.md).

??? success "Checked against a dense computation"

    At $n = 1000$ the dense matrix is still cheap to form.

    ```python
    dense = rbf(x, x, lengthscale) + noise * jnp.eye(n)
    np.testing.assert_allclose(alpha.value, np.linalg.solve(dense, y), rtol=1e-7)
    exact = np.linalg.slogdet(dense)[1]
    assert abs(logdet.value - exact) < 3 * logdet.diagnostics.standard_error
    print(f"{exact:.0f}")
    ```

    ```text
    -2134
    ```

## Sorted points, exponential kernel: HODLR, exactly

On sorted 1-D inputs, the exponential (Ornstein–Uhlenbeck) kernel
$k(s, t) = e^{-|s - t| / \ell}$ has off-diagonal blocks of rank exactly one: for
$t_i \le \tau \le t_j$,

$$
e^{-(t_j - t_i)/\ell} = e^{-(\tau - t_i)/\ell}\, e^{-(t_j - \tau)/\ell}.
$$

So the hierarchically off-diagonal low-rank (HODLR) matrix below is the covariance
itself, not a compression of it, and the plan factors it by a hierarchical Cholesky.

```python
import jax
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(2)
leaf, levels, lengthscale, noise = 128, 3, 1.0, 0.1
n = leaf * 2**levels
t = np.sort(rng.uniform(0.0, 10.0, n))
y = rng.normal(size=n)

blocks = [
    np.exp(-np.abs(s[:, None] - s) / lengthscale) + noise * np.eye(leaf)
    for s in np.split(t, 2**levels)
]
off_diagonal = []
for level in range(levels):
    nodes = np.split(t, 2 ** (levels - level))
    off_diagonal.append(
        [
            (
                np.exp(-(right[0] - left) / lengthscale)[:, None],
                np.exp(-(right - right[0]) / lengthscale)[:, None],
            )
            for left, right in zip(nodes[::2], nodes[1::2])
        ]
    )
K = stx.hodlr(blocks, off_diagonal, stx.positive_definite)
queries = stx.solve(K, y), stx.logdet(K)
plan = stx.plan(queries, limits=stx.Limits(form=0))
alpha, logdet = plan(queries)
print(plan.explain(brief=True))
```

```text
solve(K, y)
  through_a_form  (K)
    hodlr_cholesky  (K)  [shared by solve(K, y), logdet(K)]
    apply_product  (K)
      solve_hodlr_root  (the root of K)
      solve_hodlr_root  (the root of K, adjoint)
logdet(K)
  through_a_form  (K)
    hodlr_cholesky  (K)  [shared]
    logdet_congruent  (K)
      logabsdet_from_slogdet  (the root of K)
        slogdet_hodlr_root  (the root of K)
```

**What Structax did.** One hierarchical Cholesky factor, shared by both queries, then
two triangular HODLR solves for $K^{-1} y$ and the log determinant read off the
factor's diagonal blocks. Only the eight $128 \times 128$ leaves and the rank-one
factors are stored.

??? success "The same by hand, through the Markov property"

    The Ornstein–Uhlenbeck process is Markov, so its covariance $C$ has a tridiagonal
    inverse $P$ with $\log\det C = \sum_i \log(1 - a_i^2)$, where
    $a_i = e^{-(t_{i+1} - t_i)/\ell}$. With $K = C + \sigma^2 I = C(I + \sigma^2 P)$, both
    answers come from a banded Cholesky factor of $I + \sigma^2 P$ in $O(n)$.

    ```python
    import scipy.linalg

    a = np.exp(-np.diff(t) / lengthscale)
    q = 1 - a**2
    main, off = np.r_[1.0, 1 / q] + np.r_[a**2 / q, 0.0], -a / q
    banded = np.stack([np.r_[0.0, noise * off], 1 + noise * main])
    root = scipy.linalg.cholesky_banded(banded)
    py = main * y + np.r_[off * y[1:], 0.0] + np.r_[0.0, off * y[:-1]]

    assert alpha.ok and logdet.ok
    np.testing.assert_allclose(alpha.value, scipy.linalg.cho_solve_banded((root, False), py))
    np.testing.assert_allclose(logdet.value, np.log(q).sum() + 2 * np.log(root[1]).sum())
    ```

## A separable kernel on a grid, plus a low-rank term

Observations on a $100 \times 120$ space–time grid with a separable kernel have the
covariance $K_s \otimes K_t$. A constant mean whose level has a Gaussian prior with
variance $c$, integrated out, adds the rank-one term $c\,\mathbf{1}\mathbf{1}^\top$. The
gradient of $\mathcal{L}$ with respect to $\log c$ fits that variance.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(3)
p, q = 100, 120  # sites, times
s, t = np.linspace(0.0, 1.0, p), np.linspace(0.0, 1.0, q)
Ks = np.exp(-0.5 * (s[:, None] - s) ** 2 / 0.1**2) + 0.1 * np.eye(p)
Kt = np.exp(-np.abs(t[:, None] - t) / 0.3) + 0.1 * np.eye(q)
y = jnp.asarray(rng.normal(size=p * q) + 1.0)
ones = jnp.ones((p * q, 1))
grid = stx.kron(stx.dense(Ks, stx.positive_definite), stx.dense(Kt, stx.positive_definite))


def nll(log_c):
    K = grid + stx.low_rank(jnp.exp(log_c / 2) * ones)
    alpha, logdet = stx.compute((stx.solve(K, y), stx.logdet(K)))
    return (y @ alpha.value + logdet.value + y.size * jnp.log(2 * jnp.pi)) / 2


value, gradient = jax.jit(jax.value_and_grad(nll))(0.0)
K = grid + stx.low_rank(ones)
print(stx.cost((stx.solve(K, y), stx.logdet(K))))
```

```text
stage | flops | stored entries | depth
factor | 6350212 | 172710 | 69
solve(K, y) | 10620022 | 144029 | 37
logdet(K) | 1133 | 704 | 47
checks | 3037719 | 240942 | 118
```

**What Structax did.** $K$ has $n = 12{,}000$ rows, but the plan factors only the
$100 \times 100$ and $120 \times 120$ blocks and a $1 \times 1$ core: Woodbury for the
solve, the matrix determinant lemma for the log determinant, and the same three Cholesky
factors for both. The gradient reuses them; nothing is backpropagated through a
factorization.

??? success "The same by hand, in the Kronecker eigenbasis"

    With $K_s = Q_s \Lambda_s Q_s^\top$ and $K_t = Q_t \Lambda_t Q_t^\top$, the
    Kronecker product is diagonal in the basis $Q_s \otimes Q_t$, and the rank-one term
    is a Sherman–Morrison update there. With $a = w^\top \Lambda^{-1} z$ and
    $b = w^\top \Lambda^{-1} w$, the gradient is
    $\tfrac{c}{2}\left(b / (1 + cb) - a^2 / (1 + cb)^2\right)$.

    ```python
    ls, Qs = np.linalg.eigh(Ks)
    lt, Qt = np.linalg.eigh(Kt)
    eigenvalues = np.outer(ls, lt).ravel()
    z = (Qs.T @ np.asarray(y).reshape(p, q) @ Qt).ravel()
    w = (Qs.T @ np.ones((p, q)) @ Qt).ravel()

    c = 1.0
    a, b = w @ (z / eigenvalues), w @ (w / eigenvalues)
    fit = z @ (z / eigenvalues) - c * a**2 / (1 + c * b)
    logdet = np.log(eigenvalues).sum() + np.log(1 + c * b)
    np.testing.assert_allclose(value, (fit + logdet + y.size * np.log(2 * np.pi)) / 2)
    np.testing.assert_allclose(gradient, c / 2 * (b / (1 + c * b) - a**2 / (1 + c * b) ** 2))
    ```

## References

- C. E. Rasmussen and C. K. I. Williams, *Gaussian Processes for Machine Learning*,
  MIT Press 2006. [doi:10.7551/mitpress/3206.001.0001](https://doi.org/10.7551/mitpress/3206.001.0001)
- G. S. Ammar and W. B. Gragg, *Superfast solution of real positive definite Toeplitz
  systems*, SIAM J. Matrix Anal. Appl. 1988.
  [doi:10.1137/0609005](https://doi.org/10.1137/0609005)
- S. Ubaru, J. Chen and Y. Saad, *Fast estimation of tr(f(A)) via stochastic Lanczos
  quadrature*, SIAM J. Matrix Anal. Appl. 2017.
  [doi:10.1137/16M1104974](https://doi.org/10.1137/16M1104974)
- J. R. Gardner, G. Pleiss, D. Bindel, K. Q. Weinberger and A. G. Wilson, *GPyTorch:
  Blackbox matrix-matrix Gaussian process inference with GPU acceleration*, NeurIPS 2018.
  [arXiv:1809.11165](https://arxiv.org/abs/1809.11165)
- S. Ambikasaran, D. Foreman-Mackey, L. Greengard, D. W. Hogg and M. O'Neil, *Fast
  direct methods for Gaussian processes*, IEEE TPAMI 2016.
  [doi:10.1109/TPAMI.2015.2448083](https://doi.org/10.1109/TPAMI.2015.2448083)
- E. Gilboa, Y. Saatçi and J. P. Cunningham, *Scaling multidimensional inference for
  structured Gaussian processes*, IEEE TPAMI 2015.
  [doi:10.1109/TPAMI.2013.192](https://doi.org/10.1109/TPAMI.2013.192)

## Next

- [Kalman smoothing](kalman-smoothing.md): a Gauss–Markov prior as a block tridiagonal
  precision, the state-space view of the HODLR check above.
- [GP hyperparameters](gp-hyperparameters.md): fit lengthscale, amplitude and noise by
  gradients of the marginal likelihood, in JAX, PyTorch or NumPy.
- [Gaussian models](gaussian-models.md): solves, variances and draws from one precision
  factor.
- [Planning and limits](../guide/planning-and-limits.md): reading `explain` and `cost`,
  and what `Limits(form=0)` forbids.
