# Implicit functions

`structax.implicit` finds roots, stationary points and fixed points by iterations whose
linear steps are Structax solves with a structured Jacobian or Hessian. The iterations
are not differentiated: first derivatives come from the implicit function theorem, as
one more solve at the solution.

Guide → [Derivatives: roots and optima](../guide/derivatives.md#roots-and-optima)

## Summary

| Symbol | Solves | Derivative |
|---|---|---|
| [`find_root`](#structax.implicit.find_root)`(F, x0, *args, jacobian=)` | $F(x, \theta) = 0$ by damped Newton steps | $\partial_\theta x = -(\partial_x F)^{-1} \partial_\theta F$ |
| [`minimize`](#structax.implicit.minimize)`(f, x0, *args, hessian=)` | $\nabla_x f(x, \theta) = 0$, optionally subject to $A x = b$ | The same, with the Hessian (or KKT matrix) |
| [`fixed_point`](#structax.implicit.fixed_point)`(g, x0, *args)` | $x = g(x, \theta)$ by Anderson acceleration | $\partial_\theta x = (I - \partial_x g)^{-1} \partial_\theta g$ |
| [`BFGS`](#structax.implicit.BFGS), [`LBFGS`](#structax.implicit.LBFGS) | Quasi-Newton iterations for `minimize(method=...)` | The exact Hessian at the solution |

## Solvers

::: structax.implicit
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [find_root, minimize, fixed_point]

## Quasi-Newton methods

::: structax.implicit
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [BFGS, LBFGS]
