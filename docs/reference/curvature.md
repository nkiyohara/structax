# Curvature

`structax.curvature` builds the curvature matrices of second-order optimization and
Laplace approximations as operators, so `solve`, `logdet`, `diagonal(inv(H))` and
`sample` apply to them directly. Core Structax never imports this module.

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
| [`layernorm_jacobian`](#structax.curvature.layernorm_jacobian)`(x, eps=, weight=)` | Jacobian of $w \odot (x - \bar x) / \sqrt{\operatorname{var} x + \varepsilon}$ |
| [`rmsnorm_jacobian`](#structax.curvature.rmsnorm_jacobian)`(x, eps=, weight=)` | Jacobian of $w \odot x / \sqrt{\overline{x^2} + \varepsilon}$ |
| [`dirichlet_fisher`](#structax.curvature.dirichlet_fisher)`(α)` | $\operatorname{diag}(\psi_1(\alpha)) - \psi_1(\textstyle\sum_i \alpha_i)\, \mathbf 1 \mathbf 1^{\mathsf T}$ |
| [`bfgs`](#structax.curvature.bfgs)`(S, Y, scale=)` | The BFGS Hessian from step and gradient-change columns, a rank-$2m$ update of `scale * I` |
| [`bfgs_inverse`](#structax.curvature.bfgs_inverse)`(S, Y, scale=)` | The inverse BFGS Hessian, `scale * I + U V.T`, as the two-loop recursion applies it |

## Builders

::: structax.curvature
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [kfac, factored_kfac, ekfac, gauss_newton, empirical_fisher, softmax_jacobian, softmax_fisher, layernorm_jacobian, rmsnorm_jacobian, dirichlet_fisher, bfgs, bfgs_inverse]
