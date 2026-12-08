# Kalman smoothing as one block-tridiagonal precision

In the linear-Gaussian state-space model
$x_t = A x_{t-1} + \varepsilon_t$, $y_t = H x_t + \eta_t$, the posterior over the
whole trajectory $x_1, \dots, x_n$ given $y_1, \dots, y_n$ is Gaussian, and its precision

$$
J = \Sigma_{\text{prior}}^{-1} + (I_n \otimes H)^\top (I_n \otimes R^{-1}) (I_n \otimes H)
$$

is block tridiagonal, because each state talks only to its neighbors in time. The
smoothed means, the marginal variances, the log determinant and posterior draws are
then queries on $J$. Asked for together, they share one block Cholesky factor, and they
agree with the Rauch–Tung–Striebel smoother.

**You'll use:** `stx.block_tridiagonal` and joint queries
([Operators and queries](../guide/operators-and-queries.md)), shared factors in
`stx.explain` ([Planning and limits](../guide/planning-and-limits.md)), and `jax.grad`
through a log likelihood ([Derivatives](../guide/derivatives.md)).

## The smoother as four queries

A rotating, decaying state of size 4 observed through 2 noisy channels for
$n = 2000$ steps: $J$ has $8000$ rows and $2000$ diagonal blocks of size $4 \times 4$.

```python
import jax
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
n, d, m = 2000, 4, 2  # time steps, state size, observation size
A = 0.95 * np.linalg.qr(rng.normal(size=(d, d)))[0]
H = rng.normal(size=(m, d))
P0, Q, R = np.eye(d), 0.1 * np.eye(d), 0.5 * np.eye(m)
x = [rng.multivariate_normal(np.zeros(d), P0)]
for _ in range(n - 1):
    x.append(A @ x[-1] + rng.multivariate_normal(np.zeros(d), Q))
y = np.array(x) @ H.T + rng.multivariate_normal(np.zeros(m), R, size=n)

# The blocks of J: the prior's precision plus the observations' information.
Qi, Ri = np.linalg.inv(Q), np.linalg.inv(R)
diag = np.repeat((Qi + A.T @ Qi @ A + H.T @ Ri @ H)[None], n, axis=0)
diag[0] += np.linalg.inv(P0) - Qi
diag[-1] -= A.T @ Qi @ A
diag = (diag + diag.transpose(0, 2, 1)) / 2  # symmetric to the last bit, as promised
lower = np.repeat((-Qi @ A)[None], n - 1, axis=0)
J = stx.block_tridiagonal(diag, lower, stx.positive_definite, upper=None)
b = (y @ Ri @ H).reshape(-1)
key = jax.random.key(1)

queries = stx.solve(J, b), stx.diagonal(stx.inv(J)), stx.logdet(J), stx.sample(stx.inv(J), key)
mean, variance, logdet, draw = (result.unwrap() for result in stx.compute(queries))
print(stx.explain(queries, names={J: "J"}, brief=True))
```

```text
solve(J, y)
  through_a_form  (J)
    block_tridiagonal_cholesky  (J)  [shared by solve(J, y), diagonal(inv(J)), logdet(J), sample(inv(J))]
    apply_product  (J)
      solve_block_bidiagonal  (the root of J)
      solve_block_bidiagonal  (the root of J, adjoint)
diagonal(inv(J))
  diagonal_inv_block_tridiagonal  (inv(J))
    block_tridiagonal_cholesky  (J)  [shared]
logdet(J)
  through_a_form  (J)
    block_tridiagonal_cholesky  (J)  [shared]
    logdet_congruent  (J)
      logabsdet_from_slogdet  (the root of J)
        slogdet_block_bidiagonal  (the root of J)
          slogdet_leaf  (within the root of J)
sample(inv(J))
  sample_from_root  (inv(J))
    root_inverse  (inv(J))
      block_tridiagonal_cholesky  (J)  [shared]
    solve_block_bidiagonal  (the root of J, adjoint)
```

**What Structax did.** One block Cholesky factor $J = LL^\top$, with $L$ block
bidiagonal, serves all four queries in $O(n d^3)$. The smoothed mean is a forward and a
backward block substitution, the same sweeps a Kalman filter and an RTS smoother make.
The variances come from the block-tridiagonal inverse recursion, and a posterior draw
is one backward substitution $L^{-\top}\xi$. You write the model's precision once and do
not derive the filter.

??? success "The same by hand, with Rauch–Tung–Striebel"

    A Kalman filter forward and the RTS smoother backward give the means and variances.
    The log determinant follows from the filter's innovation covariances $S_t$ by the
    matrix determinant lemma:
    $\log\det J = -\log\det P_0 - (n - 1)\log\det Q + \sum_t \log\det S_t - n \log\det R$.
    The draw is checked with a block Cholesky factor written out.

    ```python
    mf, Pf, mp, Pp = [], [], [np.zeros(d)], [P0]
    log_innovations = 0.0
    for t in range(n):
        if t:
            mp.append(A @ mf[-1])
            Pp.append(A @ Pf[-1] @ A.T + Q)
        S = H @ Pp[t] @ H.T + R
        K = Pp[t] @ H.T @ np.linalg.inv(S)
        mf.append(mp[t] + K @ (y[t] - H @ mp[t]))
        Pf.append(Pp[t] - K @ H @ Pp[t])
        log_innovations += np.linalg.slogdet(S)[1]
    ms, Ps = [mf[-1]], [Pf[-1]]
    for t in range(n - 2, -1, -1):
        G = Pf[t] @ A.T @ np.linalg.inv(Pp[t + 1])
        ms.insert(0, mf[t] + G @ (ms[0] - mp[t + 1]))
        Ps.insert(0, Pf[t] + G @ (Ps[0] - Pp[t + 1]) @ G.T)
    np.testing.assert_allclose(mean, np.concatenate(ms), rtol=1e-9)
    np.testing.assert_allclose(variance, np.concatenate([np.diag(S) for S in Ps]), rtol=1e-9)

    prior = np.linalg.slogdet(P0)[1] + (n - 1) * np.linalg.slogdet(Q)[1]
    expected = log_innovations - prior - n * np.linalg.slogdet(R)[1]
    np.testing.assert_allclose(logdet, expected, rtol=1e-12)

    roots, below = [], []
    for t in range(n):
        roots.append(np.linalg.cholesky(diag[t] - (below[-1] @ below[-1].T if t else 0)))
        if t < n - 1:
            below.append(np.linalg.solve(roots[t], lower[t].T).T)
    z = np.asarray(jax.random.normal(key, (n * d,))).reshape(n, d)
    expected = np.zeros((n, d))
    for t in range(n - 1, -1, -1):
        rhs = z[t] - (below[t].T @ expected[t + 1] if t < n - 1 else 0)
        expected[t] = np.linalg.solve(roots[t].T, rhs)
    np.testing.assert_allclose(draw, expected.ravel(), rtol=1e-9, atol=1e-12)
    ```

The prior part of $J$ is $L^\top \Lambda L$, where $\Lambda$ is block diagonal with
$P_0^{-1}$ and $Q^{-1}$, and $L$ maps the states to their innovations
$x_t - A x_{t-1}$. $L$ is block lower bidiagonal, with $I$ on the diagonal and $-A$
below it, and `stx.block_bidiagonal` builds it directly; solving with $L$ runs the model
forward. Its blocks may also be structured operators, such as `diag + low_rank`
([Operators and queries](../guide/operators-and-queries.md#a-block-bidiagonal-operator-with-structured-blocks)).

## The marginal likelihood and its gradient

The log marginal likelihood $\log p(y)$ is a solve and a log determinant of the same
precision. Here it is a function of the process-noise variance $q$, with
$x_1 \sim \mathcal{N}(0, I)$, $x_t = A x_{t-1} + \mathcal{N}(0, qI)$ and
$y_t = H x_t + \mathcal{N}(0, rI)$, and `jax.grad` differentiates it through the plan.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
n, d, m, r = 2000, 2, 1, 0.5  # time steps, state size, observation size, noise variance
A = np.array([[0.9, 0.2], [-0.2, 0.9]])
H = rng.normal(size=(m, d))
y = rng.normal(size=(n, m))


def log_likelihood(q):
    diag = jnp.tile((jnp.eye(d) + A.T @ A) / q + H.T @ H / r, (n, 1, 1))
    diag = diag.at[0].add(jnp.eye(d) - jnp.eye(d) / q).at[-1].add(-A.T @ A / q)
    diag = (diag + diag.transpose(0, 2, 1)) / 2
    J = stx.block_tridiagonal(
        diag, jnp.tile(-A / q, (n - 1, 1, 1)), stx.positive_definite, upper=None
    )
    b = (y @ H).reshape(-1) / r
    x, logdet = stx.compute((stx.solve(J, b), stx.logdet(J)))
    quadratic = jnp.sum(y**2) / r - b @ x.value
    logdets = (n - 1) * d * jnp.log(q) + n * m * jnp.log(r) + logdet.value
    return -(quadratic + logdets + n * m * jnp.log(2 * jnp.pi)) / 2


value, gradient = jax.jit(jax.value_and_grad(log_likelihood))(0.3)
print(f"log p(y) = {value:.4f}, d/dq = {gradient:.4f}")
```

```text
log p(y) = -3092.6948, d/dq = 71.6401
```

**What Structax did.** The solve and the log determinant share one block Cholesky
factor. The gradient is assembled from the derivative rules of the two queries,
$\mathrm{d}\log\det J = \operatorname{tr}(J^{-1}\mathrm{d}J)$ and
$\mathrm{d}(J^{-1}b) = -J^{-1}\,\mathrm{d}J\,J^{-1}b$, so the backward pass works with
$J$ and its factor instead of differentiating through the factorization.

??? success "The same by hand, with a Kalman filter in `lax.scan`"

    The prediction-error decomposition: $\log p(y) = \sum_t \log \mathcal{N}(y_t;
    H m_{t|t-1}, S_t)$ from a Kalman filter, differentiated by JAX through the scan.

    ```python
    def kalman_log_likelihood(q):
        def step(carry, y_t):
            mean, cov = carry
            S = H @ cov @ H.T + r * jnp.eye(m)
            gain = jnp.linalg.solve(S, H @ cov).T
            term = jax.scipy.stats.multivariate_normal.logpdf(y_t, H @ mean, S)
            mean, cov = mean + gain @ (y_t - H @ mean), cov - gain @ H @ cov
            return (A @ mean, A @ cov @ A.T + q * jnp.eye(d)), term

        _, terms = jax.lax.scan(step, (jnp.zeros(d), jnp.eye(d)), y)
        return terms.sum()


    expected = jax.jit(jax.value_and_grad(kalman_log_likelihood))(0.3)
    np.testing.assert_allclose((value, gradient), expected, rtol=1e-10)
    ```

## References

- R. E. Kalman, *A new approach to linear filtering and prediction problems*, Journal of
  Basic Engineering 1960. [doi:10.1115/1.3662552](https://doi.org/10.1115/1.3662552)
- H. E. Rauch, F. Tung and C. T. Striebel, *Maximum likelihood estimates of linear
  dynamic systems*, AIAA Journal 1965. [doi:10.2514/3.3166](https://doi.org/10.2514/3.3166)
- S. Särkkä and L. Svensson, *Bayesian Filtering and Smoothing*, 2nd edition, Cambridge
  University Press 2023. [doi:10.1017/9781108917407](https://doi.org/10.1017/9781108917407)

## Next

- [Gaussian models](gaussian-models.md): the same queries for a banded precision, and a
  Laplace approximation for binary data.
- [State-space layers](state-space-layers.md): linear state-space models as layers of a
  network, applied by FFT and inverted by a scan.
- [Derivatives](../guide/derivatives.md): which derivative rules a plan uses, and how
  they reuse its factors.
- [Distributions](../guide/distributions.md): the smoothing posterior as a Gaussian in
  precision form, with its log density and draws.
