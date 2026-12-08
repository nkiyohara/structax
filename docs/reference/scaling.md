# Matrix scaling

`structax.scaling` balances a positive kernel $K$ to prescribed row and column sums,
finding positive $u$ and $v$ with

$$
\operatorname{diag}(u)\, K \operatorname{diag}(v)\, \mathbf 1 = r, \qquad
\operatorname{diag}(v)\, K^{\mathsf T} \operatorname{diag}(u)\, \mathbf 1 = c,
\qquad \textstyle\sum_i r_i = \sum_j c_j,
$$

by alternating normalization in the log domain (Sinkhorn–Knopp). With
$K_{ij} = e^{-C_{ij}/\varepsilon}$ this is entropic optimal transport. The kernel may be
a structured operator, stored log entries, or a callable that evaluates blocks of log
entries, so it is never formed.

Guide → [State space and control: matrix scaling](../guide/state-space-and-control.md#matrix-scaling)

## Summary

| Symbol | Returns |
|---|---|
| [`matrix_scaling`](#structax.scaling.matrix_scaling)`(r, c, kernel=K)` or `(r, c, log_kernel=...)` | A `Result` holding a `ScalingSolution`; derivatives by one implicit solve |
| [`ScalingSolution`](#structax.scaling.ScalingSolution) | Log potentials $\log u$, $\log v$ with $\log v_0 = 0$, the balanced kernel's action (`apply`, `rmatvec`), and `entropic_cost` |

::: structax.scaling
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [matrix_scaling, ScalingSolution]
