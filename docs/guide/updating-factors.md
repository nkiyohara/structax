# Updating a factor

A factorization is often needed again after a small change: a point enters a data
window, or the numbers of a sparse matrix change while its pattern stays. The recipes on
this page reuse the earlier work in both cases, and check the result against a dense
computation. For a low-rank change of a matrix of fixed size, write
`F + stx.low_rank(U)` on a handle from `stx.factor`, as in
[reusing repeated work](planning-and-limits.md#finding-and-reusing-repeated-work).

| Change | Use | Work per change |
|---|---|---|
| $k$ rows and columns join | `stx.factor_updates.append_cholesky(F, B, D)` | $O(n^2 k + k^3)$ |
| $k$ rows and columns leave | `stx.factor_updates.delete_cholesky(F, indices)` | $O(n^2 k)$ |
| New values on one sparsity pattern | `stx.sparsity.sparse_factor_closure(template)` | The numerical factorization alone |

## A sliding window

A Gaussian process forecasts a time series from its last 20 points. At each step the
forecast comes first, then the new point joins the window and the oldest one leaves.
Refactoring the covariance would take $O(n^3)$ work per step. Here
[`append_cholesky`](../reference/queries.md) and `delete_cholesky` move the saved factor
along with the window in $O(n^2)$.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
window, noise = 20, 0.01
t = jnp.linspace(0.0, 6.0, 80)
y = jnp.sin(2 * t) + jnp.sqrt(noise) * jnp.asarray(np.random.default_rng(0).standard_normal(80))


def kernel(s, t):
    return jnp.exp(-0.5 * (s[:, None] - t) ** 2 / 0.5**2)


def covariance(t):
    return kernel(t, t) + noise * jnp.eye(len(t))


def advance(carry, new):
    root, times, values = carry
    time, value = new
    factor = stx.triangular(root)
    cross = kernel(times, time[None])
    forecast = cross[:, 0] @ stx.compute(stx.solve(factor @ factor.H, values))

    grown = stx.factor_updates.append_cholesky(factor, cross, 1.0 + noise)
    moved = stx.factor_updates.delete_cholesky(grown, 0)  # the oldest point
    root = stx.compute(stx.linalg.sqrt_factor(moved))
    return (root, jnp.append(times[1:], time), jnp.append(values[1:], value)), (
        forecast,
        moved.status,
    )


start = (jnp.linalg.cholesky(covariance(t[:window])), t[:window], y[:window])
(root, times, values), (forecasts, status) = jax.lax.scan(advance, start, (t[window:], y[window:]))
error = jnp.sqrt(jnp.mean((forecasts - jnp.sin(2 * t[window:])) ** 2))
print(forecasts.shape, stx.Status(int(status.max())).name, f"{error:.2f}")
```

```text
(60,) OK 0.10
```

??? success "Checked against a new factorization at every step"

    ```python
    np.testing.assert_allclose(root, np.linalg.cholesky(covariance(times)), atol=1e-12)
    for k, forecast in enumerate(forecasts):
        past = slice(k, k + window)
        weights = np.linalg.solve(covariance(t[past]), y[past])
        expected = kernel(t[past], t[window + k : window + k + 1])[:, 0] @ weights
        np.testing.assert_allclose(forecast, expected, rtol=1e-10)
    ```

The loop carries the triangular root as an array, because a `lax.scan` carry keeps one
structure. A factor returned by these functions also holds the bordered or reduced
operator as an expression, which grows with each call. Outside a compiled loop, pass the
returned factor to the next update or query directly, as in
[growing and shrinking a Cholesky factor](operators-and-queries.md#growing-and-shrinking-a-cholesky-factor).

Rounding errors of the updates add up over a long stream, so refactor the window from time
to time. If a new point makes the matrix numerically
singular, `status` is `UNRESOLVED` or `VIOLATED` and the queries on that factor give NaN.
Keep the previous carry in that case.

## One sparse analysis for many matrices

A Gaussian field on a 12 × 12 grid has the sparse precision matrix $Q(s) = sI + L$, where
$L$ is the graph Laplacian. Observations $y$ add independent noise of variance
$\sigma^2$. The negative log-likelihood of the shift $s$ needs two Cholesky factors, of
$Q(s)$ and of $Q(s) + \sigma^{-2} I$:

$$
\tfrac12\Big[\tfrac{1}{\sigma^2}\, y^{\mathsf T}(y - m) + \log\det\big(Q + \sigma^{-2} I\big)
- \log\det Q + n \log \sigma^2\Big], \qquad \big(Q + \sigma^{-2} I\big)\, m = \sigma^{-2} y .
$$

Both matrices have the same pattern for every $s$, so a single
[`sparse_factor_closure`](../reference/structures.md) serves the whole fit. The gradient
passes through the factors it returns.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
side, noise = 12, 0.1
n = side * side
node = np.arange(n).reshape(side, side)
i = np.concatenate([node[:, :-1].ravel(), node[:-1].ravel()])  # the edges of the grid
j = np.concatenate([node[:, 1:].ravel(), node[1:].ravel()])
rows = np.concatenate([np.arange(n), i, j])
cols = np.concatenate([np.arange(n), j, i])
degree = np.bincount(np.concatenate([i, j]))


def precision(shift):
    """The stored values of shift * I + L, in the order of `rows` and `cols`."""
    return jnp.concatenate([shift + degree, -np.ones(2 * len(i))])


template = stx.sparsity.static_sparse(precision(1.0), rows, cols, (n, n), stx.positive_definite)
closure = stx.sparsity.sparse_factor_closure(template)  # the symbolic analysis, once

Q = np.zeros((n, n))
Q[rows, cols] = precision(0.5)
rng = np.random.default_rng(0)
root = np.linalg.cholesky(np.linalg.inv(Q) + noise * np.eye(n))
y = jnp.asarray(root @ rng.standard_normal(n))


@jax.jit
@jax.value_and_grad
def nll(log_shift):
    shift = jnp.exp(log_shift)
    prior = closure.factor(precision(shift))
    posterior = closure.factor(precision(shift + 1 / noise))
    queries = (stx.solve(posterior, y / noise), stx.logdet(posterior), stx.logdet(prior))
    m, posterior_logdet, prior_logdet = stx.compute(queries)
    return 0.5 * (y @ (y - m) / noise + posterior_logdet - prior_logdet + n * jnp.log(noise))


log_shift = jnp.array(0.0)
for _ in range(15):
    value, slope = nll(log_shift)
    log_shift = log_shift - 0.1 * slope
print(f"shift = {float(jnp.exp(log_shift)):.3f}", bool(abs(slope) < 1e-4))
```

```text
shift = 0.918 True
```

??? success "Checked against a dense likelihood"

    ```python
    def dense_nll(log_shift):
        q = jnp.zeros((n, n)).at[rows, cols].set(precision(jnp.exp(log_shift)))
        covariance = jnp.linalg.inv(q) + noise * jnp.eye(n)
        fit = y @ jnp.linalg.solve(covariance, y)
        return 0.5 * (fit + jnp.linalg.slogdet(covariance)[1])


    for got, want in zip(nll(log_shift), jax.value_and_grad(dense_nll)(log_shift)):
        np.testing.assert_allclose(got, want, rtol=1e-8, atol=1e-10)
    ```

`closure.factor` takes the values in the order of the template, or a `static_sparse`
matrix with its pattern. It keeps no numbers between calls. A pattern or an ordering that
differs from the template raises `ValueError`. See
[reusing a symbolic analysis](planning-and-limits.md#reusing-a-symbolic-analysis-across-values)
for the kinds of factorization and the fill of the factor.
