# State-space models

`stx.state_space` filters, smooths, samples and bridges linear-Gaussian state-space
models with work linear in the number of time steps. `stx.structures` exposes the causal and
semiseparable operators those computations are built from. `filter(parallel=True)`
replaces the sequential scan with an associative scan of logarithmic depth.

Guide → [State space and control](../guide/state-space-and-control.md)

The model is

$$
x_0 \sim \mathcal N(m_0, P_0), \qquad
x_{t+1} = F_t x_t + w_t,\; w_t \sim \mathcal N(0, Q_t), \qquad
y_t = H_t x_t + v_t,\; v_t \sim \mathcal N(0, R_t).
$$

Set `cross_covariance=S` for $S_t=\operatorname{Cov}(w_t,v_t)$, of shape
`(d, m)`, `(T-1, d, m)`, or `(T, d, m)` with the first block unused.
The Schur complement $Q_t-S_t R_t^{-1} S_t^{\mathsf H}$ must be positive
semidefinite, including at masked steps. The default is independent noise.

## Summary

| Symbol | Returns |
|---|---|
| [`LinearGaussianStateSpace`](#structax.state_space.LinearGaussianStateSpace)`(F, Q, H, R, m0, P0, cross_covariance=None)` | A model; invariant matrices broadcast over time |
| [`from_continuous`](#structax.state_space.LinearGaussianStateSpace.from_continuous)`(A, Q, times, H, R)` | A model discretized exactly at the sample times by `van_loan_step` |
| [`filter`](#structax.state_space.LinearGaussianStateSpace.filter)`(y, mask=, parallel=False, return_predictions=False)` | `FilteringState`: $p(x_t \mid y_{0:t})$, optional predictions given $y_{0:t-1}$ and $\log p(y)$ |
| [`online`](#structax.state_space.LinearGaussianStateSpace.online)`(length=None)` | [`OnlineFilter`](#structax.state_space.OnlineFilter) with `predict`, `update`, `step` and cumulative log likelihood |
| [`smooth`](#structax.state_space.LinearGaussianStateSpace.smooth)`(y, mask=, parallel=False)` | `SmoothingState`: $p(x_t \mid y_{0:T-1})$ and lag-one covariances |
| [`log_likelihood`](#structax.state_space.LinearGaussianStateSpace.log_likelihood)`(y, mask=, parallel=False)` | $\log p(y_{0:T-1})$ |
| [`sample`](#structax.state_space.LinearGaussianStateSpace.sample)`(key, num_samples=)` | Draws of `(states, observations)` |
| [`bridge`](#structax.state_space.LinearGaussianStateSpace.bridge)`(start, end, length=)` | `BridgeState`: the trajectory conditioned on both endpoints |
| [`FilteringState`](#structax.state_space.FilteringState), [`SmoothingState`](#structax.state_space.SmoothingState), [`BridgeState`](#structax.state_space.BridgeState) | Frozen records of means, covariances and the log density |
| [`causal_state_space`](#structax.structures.causal_state_space), [`block_causal_state_space`](#structax.structures.block_causal_state_space) | $h_{t+1} = A_t h_t + B_t u_t$, $y_t = C_t h_{t+1} + D_t u_t$, scalar or vector state |
| [`lti_state_space`](#structax.structures.lti_state_space) | A time-invariant causal map of length $L$ |
| [`diagonal_low_rank_transitions`](#structax.structures.diagonal_low_rank_transitions), [`compact_wy_transitions`](#structax.structures.compact_wy_transitions), [`householder_transitions`](#structax.structures.householder_transitions) | Structured transitions $A_t$ for `block_causal_state_space` |
| [`semiseparable`](#structax.structures.semiseparable), [`semiseparable_triangular`](#structax.structures.semiseparable_triangular) | Rank-$r$ generators for each strict triangle |
| [`state_response`](#structax.state_space.state_response) | A query for the outputs and the terminal state, from one scan |
| [`bilinear_step`](#structax.state_space.bilinear_step), [`zoh_step`](#structax.state_space.zoh_step) | Discretizations of $\dot h = A h + B u$ |
| [`van_loan_step`](#structax.state_space.van_loan_step) | Exact transition and diffusion covariance of a linear SDE |

A boolean mask of shape `(T,)` or `(T, m)` marks observed entries with `True`; missing
entries, including NaNs, are marginalized. The discrete marginal noise covariances
$Q_t$ and $R_t$ and the initial covariance $P_0$ must be positive definite.
No jitter is added. A singular Schur complement permits sampling with NaN
sample derivatives. Smoothed cross covariances are $\operatorname{Cov}(x_t, x_{t+1} \mid y)$.

::: structax.state_space
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: false

## Model

::: structax.state_space.LinearGaussianStateSpace
    options:
      heading_level: 3
      show_root_full_path: false

## Streaming filter

Pass `model.online(length=T)` when $H$ and $R$ are constant and any of
$F$, $Q$ or $S$ varies over time. The observation count $T$ distinguishes
a schedule of $T-1$ transitions from a padded schedule of $T$ rows whose
first row is unused. With time-varying $H$ or $R$, the model infers $T$.
For constant matrices, `model.online()` supports an open-ended stream.

`state.mean()` inherits the model's `errors` policy. Pass `errors=` to
override it for one call or use `state.mean.results()` to inspect the
value and status directly.

::: structax.state_space.OnlineFilter
    options:
      heading_level: 3
      show_root_full_path: false

## Results

::: structax.state_space.FilteringState
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.state_space.SmoothingState
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.state_space.BridgeState
    options:
      heading_level: 3
      show_root_full_path: false

## Causal and semiseparable operators

Every causal builder updates the state, then reads it:
$h_{t+1} = A_t h_t + B_t u_t$ and $y_t = C_t h_{t+1} + D_t u_t$, from $h_0 = 0$.
`state_response` returns `(outputs, terminal_state)` from one scan, so a long sequence
can be streamed in chunks. `stx.structures` exports the same builders.

::: structax.structures.causal_state_space
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.block_causal_state_space
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.lti_state_space
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.diagonal_low_rank_transitions
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.compact_wy_transitions
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.householder_transitions
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.semiseparable
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.semiseparable_triangular
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.state_space.state_response
    options:
      heading_level: 3
      show_root_full_path: false

## Discretization

`van_loan_step(drift, diffusion, dt)` gives the exact transition $e^{A\,\Delta t}$ and
the integrated diffusion covariance
$\int_0^{\Delta t} e^{A s} Q e^{A^{\mathsf H} s}\,\mathrm{d}s$ from one block matrix
exponential.

::: structax.state_space.bilinear_step
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.state_space.zoh_step
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.state_space.van_loan_step
    options:
      heading_level: 3
      show_root_full_path: false
