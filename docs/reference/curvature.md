# Curvature

`stx.curvature` builds the curvature matrices of second-order optimization and Laplace
approximations as operators, so `stx.solve`, `stx.logdet`, `stx.diagonal(stx.inv(H))`
and `stx.sample` apply to them. A K-FAC solve costs one eigendecomposition of each
Kronecker factor instead of a factorization of the $p \times p$ matrix, where $p$ is
the number of parameters, and a Gauss–Newton matrix is applied through its Jacobian
without being formed.

Guide → [Curvature](../guide/curvature.md)

## Summary

| Symbol | Operator |
|---|---|
| [`kfac`](#structax.curvature.kfac)`(A, G, damping=λ)` | $A \otimes G + \lambda I$ |
| [`factored_kfac`](#structax.curvature.factored_kfac)`(A, G, damping_a=α, damping_g=γ)` | $(A + \alpha I) \otimes (G + \gamma I)$ |
| [`ekfac`](#structax.curvature.ekfac)`(QA, QG, s, damping=λ)` | $Q \operatorname{diag}(s + \lambda) Q^{\mathsf H}$, $Q = Q_A \otimes Q_G$ |
| [`gauss_newton`](#structax.curvature.gauss_newton)`(J, weights=W, damping=λ)` | $J^{\mathsf H} W J + \lambda I$ |
| [`empirical_fisher`](#structax.curvature.empirical_fisher)`(U, damping=λ)` | $U U^{\mathsf H} / m + \lambda I$ for $m$ gradient columns |
| [`softmax_jacobian`](#structax.curvature.softmax_jacobian)`(p)`, [`softmax_fisher`](#structax.curvature.softmax_fisher)`(p)` | $\operatorname{diag}(p) - p p^{\mathsf T}$ |
| [`layer_norm_jacobian`](#structax.curvature.layer_norm_jacobian)`(x, eps=, weight=)` | Jacobian of $w \odot (x - \bar x) / \sqrt{\operatorname{var} x + \varepsilon}$ |
| [`rms_norm_jacobian`](#structax.curvature.rms_norm_jacobian)`(x, eps=, weight=)` | Jacobian of $w \odot x / \sqrt{\overline{x^2} + \varepsilon}$ |
| [`dirichlet_fisher`](#structax.curvature.dirichlet_fisher)`(α)` | $\operatorname{diag}(\psi_1(\alpha)) - \psi_1(\textstyle\sum_i \alpha_i)\, \mathbf 1 \mathbf 1^{\mathsf T}$ |
| [`bfgs`](#structax.curvature.bfgs)`(S, Y, scale=)` | The BFGS Hessian from step and gradient-change columns, a rank-$2m$ update of `scale * I` |
| [`bfgs_inverse`](#structax.curvature.bfgs_inverse)`(S, Y, scale=)` | The inverse BFGS Hessian, `scale * I + U V.T`, as the two-loop recursion applies it |

::: structax.curvature
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: false

## Builders

::: structax.curvature.kfac
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.curvature.factored_kfac
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.curvature.ekfac
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.curvature.gauss_newton
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.curvature.empirical_fisher
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.curvature.softmax_jacobian
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.curvature.softmax_fisher
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.curvature.layer_norm_jacobian
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.curvature.rms_norm_jacobian
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.curvature.dirichlet_fisher
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.curvature.bfgs
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.curvature.bfgs_inverse
    options:
      heading_level: 3
      show_root_full_path: false
