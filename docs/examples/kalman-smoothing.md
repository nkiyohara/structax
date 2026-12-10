<!-- generated-from: notebooks/kalman_smoothing.py -->

# Kalman smoothing as one block-tridiagonal precision

<div class="notebook-actions" markdown>

[Open in Colab](https://colab.research.google.com/github/nkiyohara/structax/blob/main/notebooks/kalman_smoothing.ipynb){ .md-button .md-button--primary .notebook-colab target="_blank" rel="noopener" }
[Download .ipynb](https://raw.githubusercontent.com/nkiyohara/structax/main/notebooks/kalman_smoothing.ipynb){ .md-button .notebook-download download="kalman_smoothing.ipynb" }

</div>

In the linear-Gaussian state-space model

$$
x_t = A x_{t-1} + \varepsilon_t, \quad \varepsilon_t \sim \mathcal{N}(0, Q), \qquad
y_t = H x_t + \eta_t, \quad \eta_t \sim \mathcal{N}(0, R),
$$

a hidden state moves by known linear dynamics and is seen only through noisy, partial
measurements. Smoothing asks for the hidden trajectory $x_1, \dots, x_n$ given all the
measurements $y_1, \dots, y_n$, past and future. The classical answer is a pair of
recursions: a Kalman filter forward in time, then a Rauch–Tung–Striebel (RTS)
smoother backward.

There is a second way to see the same answer. Stack the whole trajectory into one
vector of $n d$ numbers. Its posterior is Gaussian, and its precision

$$
J = \Sigma_{\text{prior}}^{-1} + (I_n \otimes H)^\top (I_n \otimes R^{-1}) (I_n \otimes H)
$$

is block tridiagonal: under the Markov dynamics each state interacts only with the
states just before and after it, and each measurement touches only its own state.
The smoothed means, the marginal variances, the log determinant and posterior draws
are then queries on $J$. Asked for together, they share one block Cholesky factor,
and the forward and backward sweeps of that factor are the filter and the smoother.
You write the model's precision once and never derive the recursions.

Each computation below is a function decorated with `@stx.compute`, written in the
notation of the equations: $J^{-1} b$, $\operatorname{diag}(J^{-1})$, $\log\det J$.
It returns plain arrays. Wrapped in `jax.jit`, its plan is chosen and compiled once,
and later calls with new data reuse the compiled program.

**Hardware:** CPU. A GPU is optional, for larger problem sizes.

**You'll use:** `stx.structures.block_tridiagonal`
([Structures](../reference/structures.md)); `stx.inv`, `stx.diagonal`, `stx.logdet`
and `stx.sample` ([Queries](../reference/queries.md)); `@stx.compute` with its
`.explain` and `.diagram` ([Planning and limits](../guide/planning-and-limits.md));
and `jax.grad` through a log likelihood ([Derivatives](../guide/derivatives.md)).

```python
import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg
import scipy.optimize

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)


def rotation(angle):
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
```

## Two oscillators, half of each measured

The state holds two damped oscillators, a slow one with a period of 80 steps and a
fast one with a period of 25, each a point rotating and shrinking in its own plane:
$x = (x_1, x_2, x_3, x_4)$, with $(x_1, x_2)$ the slow pair and $(x_3, x_4)$ the fast
pair. Two noisy channels measure only $x_1$ and $x_3$. The other two coordinates are
never measured; the smoother has to infer them from how the measured ones move.
Over $n = 2000$ steps, $J$ has $8000$ rows and $2000$ diagonal blocks of size
$4 \times 4$.

```python
n, d, m = 2000, 4, 2  # time steps, state size, observation size
A = 0.97 * scipy.linalg.block_diag(rotation(2 * np.pi / 80), rotation(2 * np.pi / 25))
H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
P0, Q, R = np.eye(d), 0.1 * np.eye(d), 0.5 * np.eye(m)
x = [rng.multivariate_normal(np.zeros(d), P0)]
for _ in range(n - 1):
    x.append(A @ x[-1] + rng.multivariate_normal(np.zeros(d), Q))
x = np.array(x)
y = x @ H.T + rng.multivariate_normal(np.zeros(m), R, size=n)

# The blocks of J: the prior's precision plus the observations' information.
Qi, Ri = np.linalg.inv(Q), np.linalg.inv(R)
diag = np.repeat((Qi + A.T @ Qi @ A + H.T @ Ri @ H)[None], n, axis=0)
diag[0] += np.linalg.inv(P0) - Qi
diag[-1] -= A.T @ Qi @ A
diag = (diag + diag.transpose(0, 2, 1)) / 2  # symmetric to the last bit, as promised
lower = np.repeat((-Qi @ A)[None], n - 1, axis=0)
b = (y @ Ri @ H).reshape(-1)
key = jax.random.key(1)


@stx.compute
def smoother(diag, lower, b, key):
    J = stx.structures.block_tridiagonal(diag, lower, None, stx.positive_definite)
    J_inv = stx.inv(J)
    return J_inv @ b, stx.diagonal(J_inv), stx.logdet(J), stx.sample(J_inv, key)


mean, variance, logdet, draw = jax.jit(smoother)(diag, lower, b, key)
print(smoother.plan(diag, lower, b, key).explain(brief=True))
print("shapes:", mean.shape, variance.shape, draw.shape)
```

```text
solve(K, y)
  through_a_form  (K)
    block_tridiagonal_cholesky  (K)  [shared by solve(K, y), diagonal(inv(K)), logdet(K), sample(inv(K))]
    apply_product  (K)
      solve_block_bidiagonal  (the square-root factor of K)
      solve_block_bidiagonal  (the square-root factor of K, adjoint)
diagonal(inv(K))
  diagonal_inv_block_tridiagonal  (inv(K))
    block_tridiagonal_cholesky  (K)  [shared]
logdet(K)
  through_a_form  (K)
    block_tridiagonal_cholesky  (K)  [shared]
    logdet_congruent  (K)
      logabsdet_from_slogdet  (the square-root factor of K)
        slogdet_block_bidiagonal  (the square-root factor of K)
          slogdet_leaf  (intermediate of the square-root factor of K)
sample(inv(K))
  sample_from_sqrt_factor  (inv(K))
    sqrt_factor_inverse  (inv(K))
      block_tridiagonal_cholesky  (K)  [shared]
    solve_block_bidiagonal  (the square-root factor of K, adjoint)
shapes: (8000,) (8000,) (8000,)
```

**What Structax did.** One block Cholesky factor $J = LL^\top$, with $L$ block
bidiagonal, serves all four queries in $O(n d^3)$. The smoothed mean is a forward and
a backward block substitution, the same sweeps a Kalman filter and an RTS smoother
make. The variances come from the block-tridiagonal inverse recursion, and a posterior
draw is one backward substitution $L^{-\top}\xi$. (The explanation calls the operator
$K$, its generic name for the matrix of a query.)

`.diagram` shows the same plan one level down, as the program that runs: a Mermaid
flowchart of about a hundred array operations, each with its flop count in symbolic
sizes. Paste `str(diagram)` into a Mermaid viewer to see all of it. The work sits in
five scans over the $p$ diagonal blocks, each block $m \times m$ (the diagram's own
symbols; here $p = 2000$ and $m = 4$): one factors $J$, two make the forward and
backward substitutions, one runs the inverse recursion and one turns noise into a
draw. Every count is linear in $p$, which is the Kalman smoother's cost.

```python
diagram = smoother.diagram(diag, lower, b, key)
print(repr(diagram))
for line in diagram.source.splitlines():
    if "scan<br/>" in line:
        name, flops = line.split('"')[1].split("<br/>")[:2]
        print(f"  {name.strip('_'):26s} {flops}")
```

```text
Diagram(format='mermaid', nodes=104)
  semiseparable_factor_scan  7/3·m³·p + m²·p FLOPs
  semiseparable_scan         2·m²·p + m·p FLOPs
  semiseparable_scan         2·m²·p + m·p FLOPs
  semiseparable_scan         4·m³·p + m²·p FLOPs
  semiseparable_scan         2·m²·p + m·p FLOPs
```

The smoothed trajectory should track the truth within its own credible band, for the
measured coordinates and the hidden ones alike, and it should beat the raw
measurements, which carry the full noise of $R$.

```python
smoothed, sd = mean.reshape(n, d), np.sqrt(variance.reshape(n, d))
sampled = draw.reshape(n, d) + smoothed
covered = np.abs(x - smoothed) < 2 * sd
print("truth within ± 2 sd at 90% of steps:", (covered.mean(axis=0) >= 0.9).tolist())
rms_smoothed = np.sqrt(np.mean((smoothed[:, [0, 2]] - x[:, [0, 2]]) ** 2))
rms_raw = np.sqrt(np.mean((y - x[:, [0, 2]]) ** 2))
print(
    "smoothing at least halves the RMS error of the raw measurements:",
    bool(rms_smoothed < rms_raw / 2),
)
```

```text
truth within ± 2 sd at 90% of steps: [True, True, True, True]
smoothing at least halves the RMS error of the raw measurements: True
```

??? success "The same by hand, with Rauch–Tung–Striebel"

    ```python
    # A Kalman filter forward and the RTS smoother backward give the means and variances.
    # The log determinant follows from the filter's innovation covariances S_t by the
    # matrix determinant lemma:
    # log det J = -log det P0 - (n - 1) log det Q + Σ log det S_t - n log det R.
    # The draw is checked with a block Cholesky factor written out.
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
    np.testing.assert_allclose(mean, np.concatenate(ms), rtol=1e-9, atol=1e-12)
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
    print("means, variances, log det and draw match the Kalman filter and RTS smoother: True")
    ```

    ```text
    means, variances, log det and draw match the Kalman filter and RTS smoother: True
    ```

![The smoother sees what the sensors do not](../figures/examples/kalman-smoother-light.svg#only-light)
![The smoother sees what the sensors do not](../figures/examples/kalman-smoother-dark.svg#only-dark)

On the left the smoother averages the scattered measurements of $x_1$ into a curve
much closer to the truth than any one of them. On the right it recovers $x_2$, which
no sensor ever reads, from the rotation that links it to $x_1$; its band is wider
because that information is indirect. The posterior draw is a trajectory as plausible
as the truth itself, given the data.

The prior part of $J$ is $L^\top \Lambda L$, where $\Lambda$ is block diagonal with
$P_0^{-1}$ and $Q^{-1}$, and $L$ maps the states to their innovations
$x_t - A x_{t-1}$. $L$ is block lower bidiagonal, with $I$ on the diagonal and $-A$ below it,
and `stx.structures.block_bidiagonal` builds it directly; solving with $L$ runs the
model forward. Its blocks may also be structured operators, such as `diag + low_rank`
(see this
[example](../guide/operators-and-queries.md#a-block-bidiagonal-operator-with-structured-blocks)).

## The marginal likelihood and its gradient

The log marginal likelihood $\log p(y)$ scores how well a model explains the data,
with the hidden states integrated out. It is a solve and a log determinant of the
same precision. Here it is a function of the process-noise variance $q$, with
$x_1 \sim \mathcal{N}(0, I)$, $x_t = A x_{t-1} + \mathcal{N}(0, qI)$ and
$y_t = H x_t + \mathcal{N}(0, rI)$, for data simulated with $q = 0.3$. `jax.grad`
differentiates it through the plan, so a gradient-based optimizer can recover $q$.

```python
n, d, m, r, q_true = 2000, 2, 1, 0.5, 0.3  # time steps, sizes, noise variances
A = np.array([[0.9, 0.2], [-0.2, 0.9]])
H = rng.normal(size=(m, d))
states = [rng.normal(size=d)]
for _ in range(n - 1):
    states.append(A @ states[-1] + np.sqrt(q_true) * rng.normal(size=d))
y = np.array(states) @ H.T + np.sqrt(r) * rng.normal(size=(n, m))


@stx.compute
def precision_terms(diag, lower, b):
    J = stx.structures.block_tridiagonal(diag, lower, None, stx.positive_definite)
    return stx.inv(J) @ b, stx.logdet(J)


def log_likelihood(q):
    diag = jnp.tile((jnp.eye(d) + A.T @ A) / q + H.T @ H / r, (n, 1, 1))
    diag = diag.at[0].add(jnp.eye(d) - jnp.eye(d) / q).at[-1].add(-A.T @ A / q)
    diag = (diag + diag.transpose(0, 2, 1)) / 2
    b = (y @ H).reshape(-1) / r
    x, logdet = precision_terms(diag, jnp.tile(-A / q, (n - 1, 1, 1)), b)
    quadratic = jnp.sum(y**2) / r - b @ x
    logdets = (n - 1) * d * jnp.log(q) + n * m * jnp.log(r) + logdet
    return -(quadratic + logdets + n * m * jnp.log(2 * jnp.pi)) / 2


value_and_grad = jax.jit(jax.value_and_grad(log_likelihood))
value, gradient = value_and_grad(0.15)
print(f"at q = 0.15: log p(y) = {value:.2f}, d/dq = {gradient:.2f}")


def negative(log_q):
    value, slope = value_and_grad(jnp.exp(log_q[0]))
    return -float(value), -np.array([float(slope * jnp.exp(log_q[0]))])


fit = scipy.optimize.minimize(negative, np.log([0.15]), jac=True, method="L-BFGS-B")
q_hat = float(np.exp(fit.x[0]))
print("L-BFGS converged:", bool(fit.success))
print("maximum-likelihood q within 20% of the true 0.3:", bool(abs(q_hat - q_true) < 0.2 * q_true))
```

```text
at q = 0.15: log p(y) = -2841.45, d/dq = 896.83
L-BFGS converged: True
maximum-likelihood q within 20% of the true 0.3: True
```

**What Structax did.** The solve and the log determinant share one block Cholesky
factor. The gradient is assembled from the derivative rules of the two queries,
$\mathrm{d}\log\det J = \operatorname{tr}(J^{-1}\mathrm{d}J)$ and
$\mathrm{d}(J^{-1}b) = -J^{-1}\,\mathrm{d}J\,J^{-1}b$, so the backward pass works with
$J$ and its factor instead of differentiating through the factorization. The jitted
function compiles once; every L-BFGS step reuses it.

??? success "The same by hand, with a Kalman filter in lax.scan"

    ```python
    # The prediction-error decomposition: log p(y) = Σ log N(y_t; H m_{t|t-1}, S_t) from a
    # Kalman filter, differentiated by JAX through the scan.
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


    expected = jax.jit(jax.value_and_grad(kalman_log_likelihood))(0.15)
    np.testing.assert_allclose((value, gradient), expected, rtol=1e-10)
    print("value and gradient match the Kalman filter's prediction-error decomposition: True")
    ```

    ```text
    value and gradient match the Kalman filter's prediction-error decomposition: True
    ```

![Fitting the process noise by the gradient of log p(y)](../figures/examples/kalman-likelihood-light.svg#only-light)
![Fitting the process noise by the gradient of log p(y)](../figures/examples/kalman-likelihood-dark.svg#only-dark)

## References

- R. E. Kalman, *A new approach to linear filtering and prediction problems*, Journal of
  Basic Engineering 1960. [doi:10.1115/1.3662552](https://doi.org/10.1115/1.3662552)
- H. E. Rauch, F. Tung and C. T. Striebel, *Maximum likelihood estimates of linear
  dynamic systems*, AIAA Journal 1965. [doi:10.2514/3.3166](https://doi.org/10.2514/3.3166)
- F. C. Schweppe, *Evaluation of likelihood functions for Gaussian signals*, IEEE
  Transactions on Information Theory 1965.
  [doi:10.1109/TIT.1965.1053737](https://doi.org/10.1109/TIT.1965.1053737)
- B. M. Bell, *The iterated Kalman smoother as a Gauss–Newton method*, SIAM Journal on
  Optimization 1994. [doi:10.1137/0804035](https://doi.org/10.1137/0804035)
- S. Särkkä and L. Svensson, *Bayesian Filtering and Smoothing*, 2nd edition, Cambridge
  University Press 2023. [doi:10.1017/9781108917407](https://doi.org/10.1017/9781108917407)

## Next

- [Continuous-time Gaussian processes as state-space models](state-space-gp.md): the
  same smoother for a Matérn process on irregular times, with parallel filters.
- [Gaussian models](gaussian-models.md): the same queries for a banded precision, and a
  Laplace approximation for binary data.
- [State-space layers](state-space-layers.md): linear state-space models as layers of a
  network, applied by FFT and inverted by a scan.
- [Derivatives](../guide/derivatives.md): which derivative rules a plan uses, and how
  they reuse its factors.
- [Distributions](../guide/distributions.md): the smoothing posterior as a Gaussian in
  precision form, with its log density and draws.
