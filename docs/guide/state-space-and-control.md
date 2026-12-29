# State space and control

Linear state-space systems appear in two forms in Structax. As operators, a causal
recurrence maps an input sequence to an output sequence, and solves, log determinants
and derivatives of that map are planned like any other. As models,
`structax.state_space` filters, smooths and samples linear-Gaussian trajectories, and
`structax.riccati` solves the Lyapunov and Riccati equations of linear control. This
page also covers `structax.scaling`, which balances a structured positive kernel. The
domain modules are imported on their own; core Structax does not import them.

## Causal recurrences as operators

`stx.structures.causal_state_space(a, b, c, d)` is the linear map $u \mapsto y$ defined by

$$
h_{t+1} = A_t h_t + B_t u_t, \qquad y_t = C_t h_{t+1} + D_t u_t, \qquad h_0 = 0,
$$

with diagonal transitions given as a `(T, r)` array. Every causal builder uses this
convention: the state is updated, then read. `block_causal_state_space` takes vector
inputs and outputs and transitions given as operators, such as
`diagonal_low_rank_transitions`, `householder_transitions` or
`compact_wy_transitions`, and `lti_state_space(transition, b, c, length=L)` is the
time-invariant case, a causal convolution. All of them live in `stx.structures`. As a matrix, the map is lower triangular and
semiseparable: entry $(t, s)$ is $C_t A_t \cdots A_{s+1} B_s$ for $s < t$. A product
costs one scan, and a solve with an invertible direct term is a substitution, not a
dense factorization. The [state-space layers example](../examples/state-space-layers.md)
trains such layers with each framework.

## Streaming a recurrence in chunks

`stx.state_space.state_response(op, u, initial_state=h0)` asks for the outputs and the terminal
state together, from one scan. Passing the terminal state of one chunk as the initial
state of the next processes a long sequence piece by piece, with the same result as one
pass:

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
T, r = 200, 3
a = rng.uniform(0.5, 0.95, (T, r))  # diagonal transitions A_t
b, c = rng.standard_normal((T, r)), rng.standard_normal((T, r))
u = jnp.asarray(rng.standard_normal(T))
h0 = jnp.asarray(rng.standard_normal(r))


def chunk(lo, hi):
    return stx.structures.causal_state_space(a[lo:hi], b[lo:hi], c[lo:hi])


@stx.compute
def response(op, u, h):
    return stx.state_space.state_response(op, u, initial_state=h)


y1, h_mid = response(chunk(0, 120), u[:120], h0)
y2, h_end = response(chunk(120, T), u[120:], h_mid)
y, h_all = response(chunk(0, T), u, h0)

h, ys = np.asarray(h0), []  # the recurrence, step by step
for t in range(T):
    h = a[t] * h + b[t] * u[t]
    ys.append(c[t] @ h)
np.testing.assert_allclose(np.concatenate([y1, y2]), ys, rtol=1e-12)
np.testing.assert_allclose(h_end, h, rtol=1e-12)
print(y.shape, h_end.shape, bool(np.allclose(h_all, h_end, rtol=1e-12)))
```

```text
(200,) (3,) True
```

Each chunk must hold all of its transitions; empty chunks return the incoming state,
and with several right-hand-side columns the state has shape `(state_size, columns)`.
The query supports `compute`, `plan`, `explain` and `cost` under
`Limits(max_dense_entries=0)`, and
initial and terminal states take part in forward and reverse differentiation.

## Discretizing a linear SDE

For $\mathrm{d}x = A x\,\mathrm{d}t + \mathrm{d}w$ with
$\operatorname{Cov}(\mathrm{d}w) = Q\,\mathrm{d}t$, the exact transition over an
interval $\Delta t$ is

$$
F = e^{A \Delta t}, \qquad
Q_{\Delta t} = \int_0^{\Delta t} e^{A s} Q e^{A^{\mathsf H} s}\, \mathrm{d}s .
$$

`stx.state_space.van_loan_step(A, Q, dt)` computes both from one block exponential
([Van Loan, 1978](https://doi.org/10.1109/TAC.1978.1101743)) and returns `(F, Q_dt)`;
`van_loan_step.results(...)` returns them with their status. $Q$ is the instantaneous
covariance, not its square root, and must be Hermitian positive semidefinite. A vector of intervals gives a leading axis and one
status per interval. Stiff steps are evaluated on a shorter interval and composed by
covariance doubling; pass `scaling="none"` for the literal block exponential.

```python
import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm

import structax as stx

jax.config.update("jax_enable_x64", True)
A = jnp.array([[0.0, 1.0], [-4.0, -0.4]])  # a damped oscillator
Q = jnp.array([[0.0, 0.0], [0.0, 0.5]])  # white noise on the velocity
F, Qd = stx.state_space.van_loan_step(A, Q, jnp.array([0.1, 0.5]))
print(F.shape, Qd.shape)
```

```text
(2, 2, 2) (2, 2, 2)
```

??? success "Checked against SciPy's block exponential"

    ```python
    M = expm(np.block([[-np.asarray(A), np.asarray(Q)], [np.zeros((2, 2)), np.asarray(A).T]]) * 0.5)
    np.testing.assert_allclose(F[1], M[2:, 2:].T, rtol=1e-12)
    np.testing.assert_allclose(Qd[1], M[2:, 2:].T @ M[:2, 2:], rtol=1e-10, atol=1e-14)
    ```

`stx.state_space.bilinear_step` and `stx.state_space.zoh_step` discretize $\dot h = A h + B u$ for a
deterministic input, by the bilinear transform and by zero-order hold.

## Linear-Gaussian state-space models

`LinearGaussianStateSpace(F, Q, H, R, initial_mean, initial_covariance)` is the
model

$$
x_0 \sim \mathcal N(m_0, P_0), \qquad
x_{t+1} = F_t x_t + w_t,\; w_t \sim \mathcal N(0, Q_t), \qquad
y_t = H_t x_t + v_t,\; v_t \sim \mathcal N(0, R_t).
$$

Matrices without a leading time axis are shared by every step. Observation arrays
have $T$ entries and transitions $T - 1$ (or $T$, with the first unused). The initial mean
and covariance default to zero and the identity. The discrete covariances $P_0$,
$Q_t$ and $R_t$ must each be positive definite. No jitter is added.

This example filters and smooths a random walk observed in noise. It checks
the log likelihood against the same model written as one dense Gaussian over $y$.

```python
import jax
import jax.numpy as jnp
import numpy as np

from structax.state_space import LinearGaussianStateSpace

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(1)
T = 50
y = jnp.asarray(np.cumsum(rng.standard_normal(T))[:, None] + rng.standard_normal((T, 1)))
model = LinearGaussianStateSpace(
    jnp.eye(1),  # F: a random walk
    0.5 * jnp.eye(1),  # Q
    jnp.eye(1),  # H
    jnp.eye(1),  # R
    initial_covariance=2.0 * jnp.eye(1),
)
filtered = model.filter(y)
smoothed = model.smooth(y)

steps = np.arange(T)  # the same model as one dense Gaussian over y
cov = 2.0 + 0.5 * np.minimum.outer(steps, steps) + np.eye(T)
sign, logdet = np.linalg.slogdet(cov)
reference = -0.5 * (y[:, 0] @ np.linalg.solve(cov, y[:, 0]) + logdet + T * np.log(2 * np.pi))
np.testing.assert_allclose(model.log_likelihood(y), reference, rtol=1e-10)
print(model.smooth.results(y).status_name)
print(smoothed.means.shape, smoothed.covariances.shape)
```

```text
OK
(50, 1) (50, 1, 1)
```

`filter(y)` returns a `FilteringState` with the filtered moments and $\log p(y)$.
`filter(y, parallel=True)` combines time intervals in a balanced scan of depth
$O(\log T)$. Each merge checks both linear solves and carries the worst status
from the two intervals. Use `filter.results` to inspect that status. A failed
trajectory returns NaNs while independent trajectories retain their own results.

`smooth(y)` returns a `SmoothingState` whose `cross_covariances[t]` is
$\operatorname{Cov}(x_t, x_{t+1} \mid y)$. A boolean `mask` of shape `(T,)` or
`(T, m)` marks observed entries with `True`; missing entries, NaNs included, are
marginalized. `sample(key, num_samples=None)` draws `(states, observations)`, and
`bridge(start, end, length=...)` conditions a trajectory on both of its endpoints.
`LinearGaussianStateSpace.from_continuous(A, Q, times, H, R)` discretizes a linear SDE
at strictly increasing sample times with `van_loan_step`. Every plan inside honors the
model's `limits` and `rules`. The [Kalman smoothing example](../examples/kalman-smoothing.md)
works through a larger model.

### Correlated process and observation noise

Pass `cross_covariance=S` to pair the noise in $y_t$ with the increment leading
to $x_{t+1}$. The block $S_t=\mathbb E[w_t v_t^{\mathsf H}]$ has shape `(d, m)`
and follows the time convention for $F$. Different times remain independent.
For `from_continuous`, supply the covariance of each discretized increment with
the measurement noise at the start of its interval.

Conditioning on $y_t$ gives the next state an affine transition. With
$B_t=S_t R_t^{-1}$, its mean given $x_t,y_t$ and its covariance are

$$
(F_t-B_t H_t)x_t+B_t y_t,\qquad Q_t-B_t S_t^{\mathsf H}.
$$

Both filters use this transition. The backward information scan can smooth even
when the conditional process noise is singular. For missing data, only observed
coordinates enter the regression. The joint covariance of $(w_t,v_t)$ must be
positive semidefinite. Its Schur complement may be singular even though $Q_t$ and $R_t$
must each be positive definite. In that case exact samples remain available,
but sample derivatives return NaN because the covariance root has no unrestricted
derivative at the boundary. A failed model check gives a non-OK status and NaNs
for the result and its derivatives. Omitting `cross_covariance` or passing the
literal `0` keeps the independent-noise computation.

Use `filter(y, return_predictions=True)` to get `predicted_means` and
`predicted_covariances` conditional on `y[:t]` at each index `t`. The first
prediction is the initial law. The usual `means` and `covariances` include
the observation at that index.

### Filtering one observation at a time

`model.online()` starts at the initial prior with zero log likelihood. The
first `step` conditions that prior on $y_0$. Each later call predicts once
and updates. The following loop checks every prefix, including a gap.

```python
import numpy as np

import structax as stx
from structax.state_space import LinearGaussianStateSpace

with stx.use_backend("numpy"):
    I = np.eye(1)
    model = LinearGaussianStateSpace(I, 0.3 * I, I, I, cross_covariance=0.2 * I)
    y = np.array([[1.2], [np.nan], [0.7]])
    observed = np.isfinite(y)
    state = model.online()
    for n, row in enumerate(y, start=1):
        trial = state.step(row, mask=observed[n - 1])
        state = stx.recover(trial, state)
        batch = model.filter(y[:n], mask=observed[:n])
        assert trial.status == stx.Status.OK
        np.testing.assert_allclose(state.mean(), batch.means[-1])
        np.testing.assert_allclose(state.covariance, batch.covariances[-1])
        np.testing.assert_allclose(state.log_likelihood, batch.log_likelihood)
    belief = state.as_gaussian()
    np.testing.assert_allclose(belief.mean(), state.mean())
```

After observing $y_t$, `state.predict().update(y_next)` and
`state.step(y_next)` use the same transition. The prediction uses $S_t$
with the observation, mask, $H_t$ and $R_t$ from the preceding update.
Pass `cross_covariance=S_t` to that prediction or to the step receiving
$y_{t+1}$. A second prediction without an intervening observation uses
marginal process noise. After an explicit prediction, `step` only updates.

Time-varying model arrays advance on prediction. When only $F$, $Q$ or $S$
has a time axis, start with `model.online(length=T)` so the filter can
distinguish $T-1$ transitions from $T$ rows with an unused first entry.
Override a single transition
with `transitions=F`, `process_noise=Q` and an additive state `offset=b`.
For an extended Kalman filter, use the transition Jacobian and
$b=f(m)-Fm$. With observation Jacobian $H$ at predicted mean $a$, pass
`y - h(a) + H @ a` to `update` with `observation=H` and `noise=R`.
For independent noise, identity dynamics and $0 < \gamma < 1$, setting
`process_noise=(1 / gamma - 1) * state.covariance` gives predicted
covariance $P/\gamma$.

## Lyapunov and Riccati equations

`structax.riccati` solves the matrix equations of linear control. The residual of each
answer is measured against the equation as written, and first derivatives come from
one more linear matrix equation at the solution, not from the iteration. Each function returns the solution, NaN on failure, and its `.results(...)`
returns it with a status.

| Function | Equation |
|---|---|
| `solve_lyapunov_factor(A, B)` | $A P + P A^{\mathsf H} + B B^{\mathsf H} = 0$, returning $Z$ with $P = Z Z^{\mathsf H}$; `continuous=False` for $P - A P A^{\mathsf H} = B B^{\mathsf H}$ |
| `solve_continuous_are(A, B, Q, R)` | $A^{\mathsf H} X + X A - X B R^{-1} B^{\mathsf H} X + Q = 0$ |
| `solve_discrete_are(A, B, Q, R)` | $X = A^{\mathsf H} X A - A^{\mathsf H} X B (R + B^{\mathsf H} X B)^{-1} B^{\mathsf H} X A + Q$ |

`solve_lyapunov_factor` uses a Schur–Hammarling square-root solve for a stored dense
$A$ and low-rank ADI or Smith iteration, with only shifted solves and products, for a
structured one. The two Riccati solvers run Newton iterations in which every step is
a Lyapunov or Stein solve. An unstable $A$ needs a stabilizing `x0`.

For PyTorch, plans using Schur, Hessenberg or triangular Sylvester kernels require
eager CPU execution and SciPy. This includes dense Riccati solves that select
the Schur path. Passing CUDA tensors to that path raises `stx.Unsupported`.
Structax keeps the inputs on their original device.

```python
import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg

import structax as stx
from structax.riccati import solve_continuous_are, solve_discrete_are, solve_lyapunov_factor

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(2)
n, m = 6, 2
A = rng.standard_normal((n, n)) - 3 * np.eye(n)  # stable
B = rng.standard_normal((n, m))
Q, R = np.eye(n), np.eye(m)

Z = solve_lyapunov_factor(stx.dense(jnp.asarray(A)), jnp.asarray(B))  # A P + P Aᴴ + B Bᴴ = 0
X = solve_continuous_are(*map(jnp.asarray, (A, B, Q, R)))
Ad = A / 4 + 0.5 * np.eye(n)  # a discrete-time system
Xd = solve_discrete_are(*map(jnp.asarray, (Ad, B, Q, R)))
print(Z.shape, X.shape, Xd.shape)
```

```text
(6, 6) (6, 6) (6, 6)
```

??? success "Checked against SciPy"

    ```python
    P = Z @ Z.T
    expected = scipy.linalg.solve_continuous_lyapunov(A, -B @ B.T)
    np.testing.assert_allclose(P, expected, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(X, scipy.linalg.solve_continuous_are(A, B, Q, R), rtol=1e-9)
    np.testing.assert_allclose(Xd, scipy.linalg.solve_discrete_are(Ad, B, Q, R), rtol=1e-9)
    ```

`finite_horizon_lqr(A, B, Q, R, initial_state=x0, horizon=N)` minimizes
$\sum_t x_t^{\mathsf H} Q x_t + u_t^{\mathsf H} R u_t$ plus a terminal cost, subject
to $x_{t+1} = A_t x_t + B_t u_t$, by the backward Riccati recursion. Cross, linear and
offset terms are optional keywords. The result holds the value matrices, the feedback
gains $K_t$ of the optimal policy $u_t = -K_t x_t - k_t$, and, given `x0`, the optimal
states, controls and cost:

```python
import jax
import jax.numpy as jnp
import numpy as np

from structax.riccati import finite_horizon_lqr

jax.config.update("jax_enable_x64", True)
A = jnp.array([[1.0, 0.1], [0.0, 1.0]])  # position and velocity, time step 0.1
B = jnp.array([[0.0], [0.1]])
Q, R = jnp.eye(2), 0.1 * jnp.eye(1)
policy = finite_horizon_lqr(A, B, Q, R, initial_state=jnp.array([1.0, 0.0]), horizon=50)

x = np.array([1.0, 0.0])  # roll the policy out by hand
for gain in policy.gains:
    x = A @ x - B @ (gain @ x)
np.testing.assert_allclose(policy.states[-1], x, atol=1e-12)
print(policy.gains.shape, policy.states.shape, round(float(policy.cost), 6))
```

```text
(50, 1, 2) (51, 2) 13.825982
```

The [Lyapunov and Gramians example](../examples/lyapunov.md) computes controllability
Gramians of large structured systems without forming the $n^2 \times n^2$ equation.

## Matrix scaling

Given a positive kernel $K$ and positive marginals $r$ and $c$ of equal total mass,
`structax.scaling.matrix_scaling` finds $u, v > 0$ such that
$P = \operatorname{diag}(u)\, K \operatorname{diag}(v)$ has row sums $r$ and column
sums $c$, by alternating normalization in the log domain (Sinkhorn–Knopp). With a Gibbs
kernel $K_{ij} = e^{-\lVert x_i - y_j \rVert^2 / \varepsilon}$, $P$ is the entropic
optimal transport plan between the two point clouds. The kernel may be any operator
with an action, such as a `stx.structures.tiled_kernel` that is not stored, stored log entries, or a
callable that evaluates blocks of log entries:

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx
from structax.scaling import matrix_scaling

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(3)
n, m, epsilon = 300, 200, 0.05
x, y = jnp.asarray(rng.uniform(size=(n, 1))), jnp.asarray(rng.uniform(size=(m, 1)))


def gibbs(a, b):  # exp(-|a - b|² / ε), evaluated tile by tile
    return jnp.exp(-jnp.sum((a[:, None] - b[None]) ** 2, axis=-1) / epsilon)


K = stx.structures.tiled_kernel(gibbs, x, right=y)
r, c = jnp.full(n, 1.0 / n), jnp.full(m, 1.0 / m)
answer = matrix_scaling.results(r, c, kernel=K, rtol=1e-10)
solution = answer.value
print(answer.status_name, bool(solution.row_residual <= 1e-10))
```

```text
OK True
```

??? success "Checked against the scaled kernel"

    ```python
    P = np.exp(solution.log_u)[:, None] * np.asarray(gibbs(x, y)) * np.exp(solution.log_v)
    np.testing.assert_allclose(P.sum(axis=1), r, rtol=1e-8)
    np.testing.assert_allclose(P.sum(axis=0), c, rtol=1e-8)
    ```

The `ScalingSolution` holds the log potentials, normalized so that $\log v_0 = 0$, and
the balanced kernel's action; `entropic_cost(epsilon)` evaluates the transport cost.
Derivatives with respect to the marginals and the kernel parameters solve one linear
system at the solution, with CG by default.
