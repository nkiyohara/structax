# State-space models

`structax.state_space` gives linear-Gaussian state-space models, filtered, smoothed and
sampled through structured Structax plans. Its causal operators, such as `causal_ssm` and
`lti_ssm`, are on the [structures page](structures.md#semiseparable-and-causal-state-space).

Guide → [State space and control](../guide/state-space-and-control.md#linear-gaussian-state-space-models)

The model is

$$
x_0 \sim \mathcal N(m_0, P_0), \qquad
x_{t+1} = F_t x_t + w_t,\; w_t \sim \mathcal N(0, Q_t), \qquad
y_t = H_t x_t + v_t,\; v_t \sim \mathcal N(0, R_t).
$$

## Summary

| Symbol | Returns |
|---|---|
| [`LinearGaussianSSM`](#structax.state_space.LinearGaussianSSM)`(F, Q, H, R, m0, P0)` | A model; invariant matrices broadcast over time |
| [`from_continuous`](#structax.state_space.LinearGaussianSSM.from_continuous)`(A, Q, times, H, R)` | A model discretized exactly at the sample times by `van_loan_step` |
| [`filter`](#structax.state_space.LinearGaussianSSM.filter)`(y, mask=, parallel=False)` | `FilteringState`: $p(x_t \mid y_{1:t})$ and $\log p(y)$; `parallel=True` uses an associative scan |
| [`smooth`](#structax.state_space.LinearGaussianSSM.smooth)`(y, mask=)` | `SmoothingState`: $p(x_t \mid y_{1:T})$ and lag-one covariances |
| [`log_likelihood`](#structax.state_space.LinearGaussianSSM.log_likelihood)`(y, mask=)` | $\log p(y_{1:T})$ |
| [`sample`](#structax.state_space.LinearGaussianSSM.sample)`(key, count=)` | Draws of `(states, observations)` |
| [`bridge`](#structax.state_space.LinearGaussianSSM.bridge)`(start, end, length=)` | `BridgeState`: the trajectory conditioned on both endpoints |
| [`FilteringState`](#structax.state_space.FilteringState), [`SmoothingState`](#structax.state_space.SmoothingState), [`BridgeState`](#structax.state_space.BridgeState) | Frozen records of means, covariances and the log density |

A boolean mask of shape `(T,)` or `(T, m)` marks observed entries with `True`; missing
entries, including NaNs, are marginalized. Covariances must be positive definite; no
jitter is added. Smoothed cross covariances are $\operatorname{Cov}(x_t, x_{t+1} \mid y)$.

## Model

::: structax.state_space
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [LinearGaussianSSM]

## Results

::: structax.state_space
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [FilteringState, SmoothingState, BridgeState]
