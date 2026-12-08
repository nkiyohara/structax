# Riccati and Lyapunov equations

`structax.riccati` solves the matrix equations of linear control: Lyapunov equations for
Gramian factors, the continuous and discrete algebraic Riccati equations, and the
finite-horizon linear-quadratic regulator. Every solve is a sequence of Structax queries,
so the answers are checked `Result`s with implicit first derivatives.

Guide → [State space and control](../guide/state-space-and-control.md#lyapunov-and-riccati-equations)

## Summary

| Symbol | Solves |
|---|---|
| [`lyapunov_factor`](#structax.riccati.lyapunov_factor)`(A, B, continuous=True)` | $A P + P A^{\mathsf H} + B B^{\mathsf H} = 0$, or $P - A P A^{\mathsf H} = B B^{\mathsf H}$, returning $Z$ with $P = Z Z^{\mathsf H}$ |
| [`care`](#structax.riccati.care)`(A, B, Q, R)` | $A^{\mathsf H} X + X A - X B R^{-1} B^{\mathsf H} X + Q = 0$, by Newton–Kleinman |
| [`dare`](#structax.riccati.dare)`(A, B, Q, R)` | $X = A^{\mathsf H} X A - A^{\mathsf H} X B (R + B^{\mathsf H} X B)^{-1} B^{\mathsf H} X A + Q$ |
| [`finite_horizon_lqr`](#structax.riccati.finite_horizon_lqr)`(A, B, Q, R, horizon=)` | $\min_u \sum_t x_t^{\mathsf H} Q x_t + u_t^{\mathsf H} R u_t$ subject to $x_{t+1} = A_t x_t + B_t u_t$, by the backward Riccati recursion |
| [`FiniteHorizonLQR`](#structax.riccati.FiniteHorizonLQR) | Value matrices, feedback gains $K_t$ with $u_t = -K_t x_t - k_t$, and an optional rollout |

## Lyapunov equations

::: structax.riccati
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [lyapunov_factor]

## Algebraic Riccati equations

::: structax.riccati
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [care, dare]

## Finite-horizon LQR

::: structax.riccati
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [finite_horizon_lqr, FiniteHorizonLQR]
