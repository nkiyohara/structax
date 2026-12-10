# Matrix scaling

`stx.scaling` balances a positive kernel $K$ to prescribed row and column sums,
finding positive $u$ and $v$ with

$$
\operatorname{diag}(u)\, K \operatorname{diag}(v)\, \mathbf 1 = r, \qquad
\operatorname{diag}(v)\, K^{\mathsf T} \operatorname{diag}(u)\, \mathbf 1 = c,
\qquad \textstyle\sum_i r_i = \sum_j c_j,
$$

by alternating normalization in the log domain (Sinkhorn–Knopp). With
$K_{ij} = e^{-C_{ij}/\varepsilon}$ this is entropic optimal transport. The kernel may be
a structured operator, stored log entries, or a callable that evaluates blocks of log
entries, so it is never formed, and the derivative is one implicit solve rather than a
pass back through every iteration.

Guide → [State space and control](../guide/state-space-and-control.md)

## Summary

| Symbol | Returns |
|---|---|
| [`matrix_scaling`](#structax.scaling.matrix_scaling)`(r, c, kernel=K)` or `(r, c, log_kernel=...)` | A `ScalingSolution`; derivatives by one implicit solve |
| [`ScalingSolution`](#structax.scaling.ScalingSolution) | Log potentials $\log u$, $\log v$ with $\log v_0 = 0$, the balanced kernel's action, and the residuals |

::: structax.scaling
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: false

::: structax.scaling.matrix_scaling
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.scaling.ScalingSolution
    options:
      heading_level: 3
      show_root_full_path: false
