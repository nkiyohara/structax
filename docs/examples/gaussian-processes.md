<!-- generated-from: notebooks/gaussian_processes.py -->

# Gaussian processes at scale without a dense Cholesky

<div class="notebook-actions" markdown>

[Open in Colab](https://colab.research.google.com/github/nkiyohara/structax/blob/main/notebooks/gaussian_processes.ipynb){ .md-button .md-button--primary .notebook-colab target="_blank" rel="noopener" }
[Download .ipynb](https://raw.githubusercontent.com/nkiyohara/structax/main/notebooks/gaussian_processes.ipynb){ .md-button .notebook-download download="gaussian_processes.ipynb" }

</div>

A Gaussian process puts a prior on an unknown function $f$: any finite set of
values $f(x_1), \dots, f(x_n)$ is jointly Gaussian with covariance
$k(x_i, x_j)$. Observe $y_i = f(x_i) + \varepsilon_i$ with noise variance
$\sigma^2$, and everything about the fit, the prediction, the uncertainty and the
choice of hyperparameters, runs through one $n \times n$ matrix,
$K = [k(x_i, x_j)] + \sigma^2 I$. Hyperparameters are chosen by minimizing the
negative log marginal likelihood

$$
\mathcal{L} = \tfrac12\left(y^\top K^{-1} y + \log\det K + n \log 2\pi\right),
$$

a solve and a log determinant of the same matrix. The textbook route is one dense
Cholesky factor of $K$: $O(n^3)$ work and $n^2$ stored entries, about
$3 \times 10^{14}$ flops and 80 GB at $n = 10^5$.

The inputs and the kernel usually give $K$ a structure with a cheaper route. A
stationary kernel on a regular grid makes $K$ constant along its diagonals; a Markov
kernel on sorted inputs makes its off-diagonal blocks rank one; a separable kernel on
a product grid makes it a Kronecker product. Write that structure down, ask for the
solve and the log determinant together, and Structax picks the route and shares the
work between the two. This notebook does that for four kinds of inputs, plots what
the fitted models look like and how the routes scale, and checks each result
against an independent computation.

| Inputs and kernel | Structure of $K$ | Route |
|---|---|---|
| Regular 1-D grid, stationary kernel | Toeplitz | superfast Schur factor, exact |
| Sorted 1-D points, exponential kernel | HODLR, rank-one blocks | hierarchical Cholesky, exact |
| Scattered points, any kernel | none; entries on demand | CG and Lanczos quadrature |
| Product grid, separable kernel | Kronecker plus low rank | Cholesky per axis, Woodbury |

Each computation below is a function decorated with `@stx.compute`: it writes the
model in the notation of the equations, $K^{-1} y$, $\log\det K$,
$\operatorname{diag}(K^{-1})$, and returns plain arrays. Wrapped in `jax.jit`, its
plan is chosen and compiled once, and later calls with new values reuse the compiled
program. For the same arguments, the function also answers `.explain`, `.cost` and
`.diagram` about its plan, and `.results` with each answer's status and diagnostics.

The notebook runs on a CPU. A GPU is optional, for larger problem sizes.

It uses `stx.toeplitz`, `stx.kron` and `stx.low_rank`
([Operators](../reference/operators.md)); `stx.structures.hodlr` and
`stx.structures.tiled_kernel` ([Structures](../reference/structures.md)); `stx.inv`,
`stx.logdet` and `stx.diagonal` ([Queries](../reference/queries.md));
`@stx.compute`, its `.explain`, `.diagram` and `.results`, and `stx.cost`
([Planning and limits](../guide/planning-and-limits.md)); and `jax.grad` through a
plan ([Derivatives](../guide/derivatives.md)).

```python
import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
limits = stx.Limits(max_dense_entries=0)  # never form a dense matrix: no O(n³) fallback


def signal(t):
    """The hidden function the one-dimensional examples try to recover."""
    return np.sin(1.3 * t) + 0.5 * np.cos(3.1 * t + 0.4)
```

## A regular grid: Toeplitz

A stationary kernel depends only on the distance between inputs,
$k(s, t) = k(s - t)$. On equally spaced inputs, entry $(i, j)$ of $K$ then depends
only on $i - j$: $K$ is Toeplitz, and its first column describes the whole matrix.
Here $n = 2048$ noisy samples of a hidden curve on $[0, 10]$, with a squared
exponential kernel of length scale $0.3$ and noise variance $\sigma^2 = 0.1$.

Besides the solve and the log determinant, ask for the diagonal of $K^{-1}$. With
$\alpha = K^{-1} y$, the posterior of $f$ at the inputs is

$$
\mathbb{E}[f] = y - \sigma^2 \alpha, \qquad
\operatorname{Var}[f_i] = \sigma^2 - \sigma^4 (K^{-1})_{ii},
$$

because $K - \sigma^2 I$ is the prior covariance of $f$. So the three queries give
the fit, its uncertainty and the marginal likelihood.

```python
noise, lengthscale = 0.1, 0.3
n = 2048
t_grid = np.linspace(0.0, 10.0, n)
y_grid = signal(t_grid) + np.sqrt(noise) * rng.normal(size=n)
column = np.exp(-0.5 * ((t_grid - t_grid[0]) / lengthscale) ** 2)
column[0] += noise


@stx.compute(limits=limits)
def toeplitz_gp(column, y):
    K = stx.toeplitz(column, stx.positive_definite)
    K_inv = stx.inv(K)
    return K_inv @ y, stx.logdet(K), stx.diagonal(K_inv)


alpha, logdet, inverse_diagonal = jax.jit(toeplitz_gp)(column, y_grid)
nll = (y_grid @ alpha + logdet + n * np.log(2 * np.pi)) / 2
print(f"negative log marginal likelihood: {nll:.1f}")
print(toeplitz_gp.plan(column, y_grid).explain(brief=True))
```

```text
negative log marginal likelihood: 638.8
solve(column, y)
  through_a_form  (column)
    superfast_toeplitz  (column)  [shared by solve(column, y), logdet(column), diagonal(inv(column))]
    solve_toeplitz  (the factorization of column)
logdet(column)
  through_a_form  (column)
    superfast_toeplitz  (column)  [shared]
    logdet_toeplitz  (the factorization of column)
diagonal(inv(column))
  through_a_form  (inv(column))
    superfast_toeplitz  (column)  [shared]
    diagonal_inverse_toeplitz  (inv(the factorization of column))
```

The plan factored $K$ once with the superfast Schur algorithm,
$O(n \log^2 n)$, and answered all three queries from that factor: the tree marks it
`[shared by …]` once and `[shared]` after. `Limits(max_dense_entries=0)` forbids
forming any matrix, so the plan cannot fall back to dense. The fit is read off the
answers directly.

```python
def posterior_at_inputs(y, alpha, inverse_diagonal):
    """The posterior mean and standard deviation of f at the inputs."""
    return y - noise * alpha, np.sqrt(noise - noise**2 * inverse_diagonal)


def report(t, mean, sd):
    error = mean - signal(t)
    print(f"RMS error against the hidden curve: {np.sqrt(np.mean(error**2)):.2f}")
    print("hidden curve within ± 2 sd at 90% of inputs:", bool(np.mean(abs(error) < 2 * sd) >= 0.9))


grid_mean, grid_sd = posterior_at_inputs(y_grid, alpha, inverse_diagonal)
report(t_grid, grid_mean, grid_sd)
```

```text
RMS error against the hidden curve: 0.05
hidden curve within ± 2 sd at 90% of inputs: True
```

??? success "The same by hand, with Levinson–Durbin"

    ```python
    # The classical O(n²) route: SciPy's Levinson solver for K⁻¹y, and the Durbin
    # recursion for log det K as the sum of the logs of the prediction-error variances.
    # The diagonal of K⁻¹ is checked against a dense inverse, still cheap at n = 2048.
    a, error = np.zeros(0), column[0]
    expected_logdet = np.log(error)
    for k in range(1, n):
        reflection = (column[k] - a @ column[k - 1 : 0 : -1]) / error
        a = np.concatenate([a - reflection * a[::-1], [reflection]])
        error *= 1 - reflection**2
        expected_logdet += np.log(error)

    dense_inverse = np.linalg.inv(scipy.linalg.toeplitz(column))
    np.testing.assert_allclose(alpha, scipy.linalg.solve_toeplitz(column, y_grid), atol=1e-9)
    np.testing.assert_allclose(logdet, expected_logdet, rtol=1e-11)
    np.testing.assert_allclose(inverse_diagonal, np.diag(dense_inverse), rtol=1e-8)
    print("Toeplitz answers match Levinson–Durbin and the dense inverse: True")
    ```

    ```text
    Toeplitz answers match Levinson–Durbin and the dense inverse: True
    ```

## Sorted points, exponential kernel: HODLR, exactly

Scatter $n = 1024$ inputs at random on the same interval and use the exponential
(Ornstein–Uhlenbeck) kernel $k(s, t) = e^{-|s - t| / \ell}$. The grid is gone, so
$K$ is no longer Toeplitz, but the kernel has a structure of its own: it is the
covariance of a Markov process, and on sorted inputs its off-diagonal blocks have rank
exactly one. For $t_i \le \tau \le t_j$,

$$
e^{-(t_j - t_i)/\ell} = e^{-(\tau - t_i)/\ell}\, e^{-(t_j - \tau)/\ell},
$$

the past and the future interact only through the state at $\tau$. So the
hierarchically off-diagonal low-rank (HODLR) matrix below, with $128 \times 128$
leaves and rank-one blocks above them, represents the covariance exactly, with
no compression error.

```python
def exponential_hodlr(t, lengthscale, noise, leaf=128):
    """K = exp(-|s - t| / ℓ) + σ² I on sorted inputs, as an exact HODLR matrix."""
    levels = int(np.log2(len(t) // leaf))
    blocks = [
        jnp.exp(-jnp.abs(s[:, None] - s) / lengthscale) + noise * jnp.eye(leaf)
        for s in jnp.split(t, 2**levels)
    ]
    off_diagonal = []
    for level in range(levels):
        nodes = jnp.split(t, 2 ** (levels - level))
        off_diagonal.append(
            [
                (
                    jnp.exp(-(right[0] - left) / lengthscale)[:, None],
                    jnp.exp(-(right - right[0]) / lengthscale)[:, None],
                )
                for left, right in zip(nodes[::2], nodes[1::2])
            ]
        )
    return stx.structures.hodlr(blocks, off_diagonal, stx.positive_definite)


@stx.compute(limits=limits)
def hodlr_gp(t, y):
    K = exponential_hodlr(t, 1.0, noise)
    K_inv = stx.inv(K)
    return K_inv @ y, stx.logdet(K), stx.diagonal(K_inv)


t_sorted = np.sort(rng.uniform(0.0, 10.0, 1024))
y_sorted = signal(t_sorted) + np.sqrt(noise) * rng.normal(size=t_sorted.size)

alpha_ou, logdet_ou, inverse_diagonal_ou = jax.jit(hodlr_gp)(t_sorted, y_sorted)
print(hodlr_gp.plan(t_sorted, y_sorted).explain(brief=True))
sorted_mean, sorted_sd = posterior_at_inputs(y_sorted, alpha_ou, inverse_diagonal_ou)
report(t_sorted, sorted_mean, sorted_sd)
```

```text
solve(K, y)
  through_a_form  (K)
    hodlr_cholesky  (K)  [shared by solve(K, y), logdet(K), diagonal(inv(K))]
    apply_product  (K)
      solve_hodlr_sqrt_factor  (the square-root factor of K)
      solve_hodlr_sqrt_factor  (the square-root factor of K, adjoint)
logdet(K)
  through_a_form  (K)
    hodlr_cholesky  (K)  [shared]
    logdet_congruent  (K)
      logabsdet_from_slogdet  (the square-root factor of K)
        slogdet_hodlr_sqrt_factor  (the square-root factor of K)
diagonal(inv(K))
  through_a_form  (inv(K))
    hodlr_cholesky  (K)  [shared]
    diagonal_inverse_sqrt_factor  (K)
RMS error against the hidden curve: 0.10
hidden curve within ± 2 sd at 90% of inputs: True
```

The plan uses one hierarchical Cholesky factor, shared by the three queries:
two triangular HODLR solves for $K^{-1} y$, the log determinant read off the factor's
diagonal blocks, and the diagonal of $K^{-1}$ from the inverse of the root. Only the
eight $128 \times 128$ leaves and the rank-one factors are stored.

??? success "The same by hand, through the Markov property"

    ```python
    # The Ornstein–Uhlenbeck process is Markov, so its covariance C has a tridiagonal
    # inverse P with log det C = Σ log(1 - a_i²), where a_i = exp(-(t_{i+1} - t_i)/ℓ).
    # With K = C + σ²I = C(I + σ²P), both answers come from a banded Cholesky factor of
    # I + σ²P in O(n). The diagonal of K⁻¹ is checked against a dense inverse.
    a = np.exp(-np.diff(t_sorted))
    q = 1 - a**2
    main, off = np.r_[1.0, 1 / q] + np.r_[a**2 / q, 0.0], -a / q
    banded = np.stack([np.r_[0.0, noise * off], 1 + noise * main])
    root = scipy.linalg.cholesky_banded(banded)
    py = main * y_sorted + np.r_[off * y_sorted[1:], 0.0] + np.r_[0.0, off * y_sorted[:-1]]
    dense = np.exp(-np.abs(t_sorted[:, None] - t_sorted)) + noise * np.eye(t_sorted.size)

    np.testing.assert_allclose(alpha_ou, scipy.linalg.cho_solve_banded((root, False), py))
    np.testing.assert_allclose(logdet_ou, np.log(q).sum() + 2 * np.log(root[1]).sum())
    np.testing.assert_allclose(inverse_diagonal_ou, np.diag(np.linalg.inv(dense)), rtol=1e-9)
    print("HODLR answers match the banded Markov factor and the dense inverse: True")
    ```

    ```text
    HODLR answers match the banded Markov factor and the dense inverse: True
    ```

The two fits side by side show what the kernel assumes. The squared exponential
kernel says the curve is very smooth, and its posterior mean is. The exponential
kernel says the curve is continuous but nowhere differentiable, like a random walk
pulled back to zero, and its posterior mean bends at every observation. That same
roughness is the Markov property that made $K$ hierarchical.

![Two kernels, two structures, one hidden curve](../figures/examples/gp-posteriors-light.svg#only-light)
![Two kernels, two structures, one hidden curve](../figures/examples/gp-posteriors-dark.svg#only-dark)

## How the exact routes scale

`stx.cost` reads the plan's cost model without running anything. Ask it, at
growing $n$, for the flops and the stored entries of the solve and the log
determinant through each structure, and compare with the textbook dense Cholesky:
$n^3/3$ flops for the factor and $n^2$ stored entries.

```python
def planned_work(K, y):
    work = stx.cost((stx.inv(K) @ y, stx.logdet(K)), limits=limits)
    stages = (work.factor, *work.queries.values())
    return sum(float(w.flops) for w in stages), sum(float(w.stored_entries) for w in stages)


sizes = 2 ** np.arange(8, 14)
toeplitz_work, hodlr_work = [], []
for size in sizes:
    t = np.linspace(0.0, 10.0, size)
    first = np.exp(-0.5 * ((t - t[0]) / lengthscale) ** 2) + noise * (t == t[0])
    toeplitz_work.append(planned_work(stx.toeplitz(first, stx.positive_definite), np.ones(size)))
    hodlr_work.append(planned_work(exponential_hodlr(t, 1.0, noise), np.ones(size)))
toeplitz_work, hodlr_work = np.array(toeplitz_work), np.array(hodlr_work)
dense_work = np.stack([sizes**3 / 3 + 2 * sizes**2, sizes**2.0], axis=1)

for name, work in (("Toeplitz", toeplitz_work), ("HODLR", hodlr_work), ("dense", dense_work)):
    slope = np.polyfit(np.log(sizes[-3:]), np.log(work[-3:, 0]), 1)[0]
    print(f"{name:8s} flops grow like n^{slope:.1f}")
ratio = dense_work[-1, 0] / toeplitz_work[-1, 0]
print(f"at n = {sizes[-1]}, dense needs over 10⁴ times the Toeplitz flops: {bool(ratio > 1e4)}")
```

```text
Toeplitz flops grow like n^1.2
HODLR    flops grow like n^1.0
dense    flops grow like n^3.0
at n = 8192, dense needs over 10⁴ times the Toeplitz flops: True
```

![What the structure buys: the planned work of a solve and a log determinant](../figures/examples/gp-cost-scaling-light.svg#only-light)
![What the structure buys: the planned work of a solve and a log determinant](../figures/examples/gp-cost-scaling-dark.svg#only-dark)

The dense count grows by a factor of 8 per doubling of $n$, the structured ones by
little more than 2. Both structured routes are exact: they compute the same numbers
as a dense Cholesky factor, in a different order.

## Scattered points: the exact kernel, never stored

Scattered inputs in two dimensions with a squared exponential kernel give $K$ no
structure to exploit. `stx.structures.tiled_kernel` evaluates the kernel tile by tile
inside each product, so $K$ is used exactly but never stored. Conjugate gradients (CG)
answers the solve, and stochastic Lanczos quadrature (SLQ) estimates the log
determinant from random probes, with a standard error.

```python
def rbf(p, q, lengthscale):
    squared = jnp.sum((p[:, None, :] - q[None, :, :]) ** 2, axis=-1)
    return jnp.exp(-0.5 * squared / lengthscale**2)


lengthscale_2d = 0.2
x = jnp.asarray(rng.uniform(size=(1000, 2)))
y = jnp.sin(4 * x[:, 0]) * jnp.cos(3 * x[:, 1]) + np.sqrt(noise) * rng.normal(size=1000)


@stx.compute(limits=limits)
def scattered_gp(x, y, key):
    kernel = stx.structures.tiled_kernel(
        rbf, x, stx.positive_semidefinite, right=None, parameters=(lengthscale_2d,), tile_size=256
    )
    K = stx.diag(jnp.full(x.shape[0], noise), stx.positive_definite) + kernel
    cg = stx.methods.CG(rtol=1e-10, preconditioner=None)
    slq = stx.methods.SLQ(num_probes=32, num_steps=30, inner_method=cg, derivative="logdet")
    return stx.solve(K, y, method=cg), stx.logdet(K, method=slq, key=key)


# The values alone would be `scattered_gp(x, y, key)`. Here the iteration count and the
# standard error matter, so ask for the checked results, which carry the diagnostics.
alpha_2d, logdet_2d = jax.jit(scattered_gp.results)(x, y, jax.random.key(0))
print("statuses:", alpha_2d.status_name, logdet_2d.status_name)
print("CG converged in under 200 iterations:", bool(alpha_2d.diagnostics.iterations < 200))
print(f"log det K ≈ {logdet_2d.value:.0f} ± {logdet_2d.diagnostics.standard_error:.0f}")
```

```text
statuses: OK OK
CG converged in under 200 iterations: True
log det K ≈ -2145 ± 7
```

One shared Krylov pass applies $K$ to the CG direction and all
32 Lanczos probes together, so each sweep over the kernel tiles serves both queries.
With `derivative="logdet"`, `jax.grad` of this estimate uses Jacobi's formula
$\operatorname{tr}(K^{-1}\,\mathrm{d}K)$ on the same probes instead of
differentiating the quadrature; see [Derivatives](../guide/derivatives.md).

??? success "Checked against a dense computation"

    ```python
    # At n = 1000 the dense matrix is still cheap to form.
    dense = rbf(x, x, lengthscale_2d) + noise * jnp.eye(1000)
    np.testing.assert_allclose(alpha_2d.value, np.linalg.solve(dense, y), rtol=1e-7)
    exact = np.linalg.slogdet(dense)[1]
    print(f"dense log det K = {exact:.0f}")
    print(
        "SLQ within 3 standard errors:",
        bool(abs(logdet_2d.value - exact) < 3 * logdet_2d.diagnostics.standard_error),
    )
    ```

    ```text
    dense log det K = -2133
    SLQ within 3 standard errors: True
    ```

## A separable kernel on a grid, plus a low-rank term

Observations on a $100 \times 120$ space–time grid with a separable kernel
$k((s, t), (s', t')) = k_s(s, s')\,k_t(t, t')$ have the covariance $K_s \otimes K_t$:
12,000 rows, but only $100^2 + 120^2$ distinct numbers. A constant mean whose level
has a Gaussian prior with variance $c$, integrated out, adds the rank-one term
$c\,\mathbf{1}\mathbf{1}^\top$. The gradient of $\mathcal{L}$ with respect to
$\log c$ fits that variance.

```python
p, q = 100, 120  # sites, times
s, t = np.linspace(0.0, 1.0, p), np.linspace(0.0, 1.0, q)
Ks = np.exp(-0.5 * (s[:, None] - s) ** 2 / 0.1**2) + 0.1 * np.eye(p)
Kt = np.exp(-np.abs(t[:, None] - t) / 0.3) + 0.1 * np.eye(q)
# Data drawn from the model itself: a separable field around a mean level of 1.
field = np.linalg.cholesky(Ks) @ rng.normal(size=(p, q)) @ np.linalg.cholesky(Kt).T
y = jnp.asarray(field.ravel() + 1.0)
ones = jnp.ones((p * q, 1))


@stx.compute
def separable_gp(Ks, Kt, u, y):
    K = stx.kron(stx.dense(Ks, stx.positive_definite), stx.dense(Kt, stx.positive_definite))
    K = K + stx.low_rank(u)  # + u uᵀ
    return stx.inv(K) @ y, stx.logdet(K)


def nll(log_c):
    alpha, logdet = separable_gp(Ks, Kt, jnp.exp(log_c / 2) * ones, y)
    return (y @ alpha + logdet + y.size * jnp.log(2 * jnp.pi)) / 2


value, gradient = jax.jit(jax.value_and_grad(nll))(0.0)
print(f"L = {value:.2f}, dL/dlog c = {gradient:.3f}")
print(separable_gp.cost(Ks, Kt, ones, y))
```

```text
L = -3721.49, dL/dlog c = -0.049
stage       |    flops | stored entries | depth
factor      |  6594843 |         368765 |   104
solve(K, y) | 10608021 |         132028 |    35
logdet(K)   |     1137 |            705 |    47
checks      |  2892050 |         180071 |    73
```

$K$ has $n = 12{,}000$ rows, but the plan factors only the
$100 \times 100$ and $120 \times 120$ blocks and a $1 \times 1$ core: Woodbury for the
solve, the matrix determinant lemma for the log determinant, and the same three
Cholesky factors for both. The gradient reuses them; nothing is backpropagated
through a factorization. A dense Cholesky factor of $K$ would take
$n^3/3 \approx 5.8 \times 10^{11}$ flops and $1.4 \times 10^8$ stored entries.

`.diagram` draws the compiled program as a Mermaid flowchart, one node per array
operation, with its flop count in symbolic sizes and the checks it carries. The full
chart has about seventy nodes; paste `str(diagram)` into any Mermaid viewer, or call
`diagram.save("plan.mmd")`. Printing only the inputs and the factorizations is enough
to see the structure at work. The diagram names sizes by its own symbols: $K_s$ is
$n \times n$, $K_t$ is $m \times m$, and $u$ has $p = nm$ rows and $q = 1$ column.
Each Cholesky factor costs $n^3/3$, $m^3/3$ or $q^3/3$; none has the size $nm$ of $K$.
The reverse-mode program, `derivative="reverse"`, reuses the two Kronecker factors
and adds one further factorization, of the $q \times q$ core.

```python
plan = separable_gp.plan(Ks, Kt, ones, y)
for label, diagram in (
    ("values", separable_gp.diagram(Ks, Kt, ones, y)),
    ("reverse derivative", plan.diagram(derivative="reverse")),
):
    print(f"{label}: {diagram!r}")
    for line in diagram.source.splitlines():
        if "cholesky" in line or ": f64[" in line and "seed" not in line:
            print("   ", line.strip())
```

```text
values: Diagram(format='mermaid', nodes=70)
    v0["Ks: f64[n, n]"]
    v1["Kt: f64[m, m]"]
    v2["u: f64[p, q]"]
    v3["y: f64[p]"]
    v6["cholesky<br/>1/3·n³ FLOPs<br/>! positive_definite<br/>! finite<br/>! hermitian"]
    v11["cholesky<br/>1/3·m³ FLOPs<br/>! positive_definite<br/>! finite<br/>! hermitian"]
    v33["cholesky<br/>1/3·q³ FLOPs<br/>! positive_definite<br/>! finite"]
reverse derivative: Diagram(format='mermaid', nodes=159)
    v0["K.terms[0].factors[0]: f64[n, n]"]
    v1["K.terms[0].factors[1]: f64[m, m]"]
    v2["K.terms[1].factors[1]: f64[p, q]"]
    v3["y: f64[r]"]
    v43["cholesky<br/>1/3·q³ FLOPs<br/>! positive_definite<br/>! finite"]
```

??? success "The same by hand, in the Kronecker eigenbasis"

    ```python
    # With Ks = Qs Λs Qsᵀ and Kt = Qt Λt Qtᵀ, the Kronecker product is diagonal in the
    # basis Qs ⊗ Qt, and the rank-one term is a Sherman–Morrison update there. With
    # a = wᵀΛ⁻¹z and b = wᵀΛ⁻¹w, the gradient is c/2 (b/(1 + cb) - a²/(1 + cb)²).
    ls, Qs = np.linalg.eigh(Ks)
    lt, Qt = np.linalg.eigh(Kt)
    eigenvalues = np.outer(ls, lt).ravel()
    z = (Qs.T @ np.asarray(y).reshape(p, q) @ Qt).ravel()
    w = (Qs.T @ np.ones((p, q)) @ Qt).ravel()

    c = 1.0
    a, b = w @ (z / eigenvalues), w @ (w / eigenvalues)
    fit = z @ (z / eigenvalues) - c * a**2 / (1 + c * b)
    expected_logdet = np.log(eigenvalues).sum() + np.log(1 + c * b)
    np.testing.assert_allclose(value, (fit + expected_logdet + y.size * np.log(2 * np.pi)) / 2)
    np.testing.assert_allclose(gradient, c / 2 * (b / (1 + c * b) - a**2 / (1 + c * b) ** 2))
    print("value and gradient match the eigenbasis formulas: True")
    ```

    ```text
    value and gradient match the eigenbasis formulas: True
    ```

## References

- C. E. Rasmussen and C. K. I. Williams, *Gaussian Processes for Machine Learning*,
  MIT Press 2006. [doi:10.7551/mitpress/3206.001.0001](https://doi.org/10.7551/mitpress/3206.001.0001)
- N. Levinson, *The Wiener RMS (root mean square) error criterion in filter design
  and prediction*, Journal of Mathematics and Physics 1946.
  [doi:10.1002/sapm1946251261](https://doi.org/10.1002/sapm1946251261)
- G. S. Ammar and W. B. Gragg, *Superfast solution of real positive definite Toeplitz
  systems*, SIAM J. Matrix Anal. Appl. 1988.
  [doi:10.1137/0609005](https://doi.org/10.1137/0609005)
- S. Ambikasaran, D. Foreman-Mackey, L. Greengard, D. W. Hogg and M. O'Neil, *Fast
  direct methods for Gaussian processes*, IEEE TPAMI 2016.
  [doi:10.1109/TPAMI.2015.2448083](https://doi.org/10.1109/TPAMI.2015.2448083)
- S. Ubaru, J. Chen and Y. Saad, *Fast estimation of tr(f(A)) via stochastic Lanczos
  quadrature*, SIAM J. Matrix Anal. Appl. 2017.
  [doi:10.1137/16M1104974](https://doi.org/10.1137/16M1104974)
- J. R. Gardner, G. Pleiss, D. Bindel, K. Q. Weinberger and A. G. Wilson, *GPyTorch:
  Blackbox matrix-matrix Gaussian process inference with GPU acceleration*, NeurIPS 2018.
  [arXiv:1809.11165](https://arxiv.org/abs/1809.11165)
- E. Gilboa, Y. Saatçi and J. P. Cunningham, *Scaling multidimensional inference for
  structured Gaussian processes*, IEEE TPAMI 2015.
  [doi:10.1109/TPAMI.2013.192](https://doi.org/10.1109/TPAMI.2013.192)

## Next

- [Kalman smoothing](kalman-smoothing.md): a Gauss–Markov prior as a block tridiagonal
  precision, the state-space view of the HODLR check above.
- [Continuous-time Gaussian processes as state-space models](state-space-gp.md): a
  Matérn process as a stochastic differential equation, in linear time.
- [GP hyperparameters](gp-hyperparameters.md): fit lengthscale, amplitude and noise by
  gradients of the marginal likelihood, in JAX, PyTorch or NumPy.
- [Gaussian models](gaussian-models.md): solves, variances and draws from one precision
  factor.
- [Planning and limits](../guide/planning-and-limits.md): reading `explain` and `cost`,
  and what `Limits(max_dense_entries=0)` forbids.
