# Implicit functions

`stx.implicit` finds roots, stationary points and fixed points by iterations whose
linear steps are Structax solves with a structured Jacobian or Hessian. The iterations
are never differentiated: the first derivative is one more planned solve at the
solution, by the implicit function theorem, so memory does not grow with the number of
iterations.

Guide → [Derivatives](../guide/derivatives.md)

## Summary

| Symbol | Solves | Derivative |
|---|---|---|
| [`find_root`](#structax.implicit.find_root)`(F, x0, *args, jacobian=)` | $F(x, \theta) = 0$ by damped Newton steps | $\partial_\theta x = -(\partial_x F)^{-1} \partial_\theta F$ |
| [`minimize`](#structax.implicit.minimize)`(f, x0, *args, hessian=)` | $\nabla_x f(x, \theta) = 0$, optionally subject to $A x = b$ | The same, with the Hessian (or KKT matrix) |
| [`fixed_point`](#structax.implicit.fixed_point)`(g, x0, *args)` | $x = g(x, \theta)$ by Anderson acceleration | $\partial_\theta x = (I - \partial_x g)^{-1} \partial_\theta g$ |
| [`BFGS`](#structax.implicit.BFGS), [`LBFGS`](#structax.implicit.LBFGS) | Quasi-Newton iterations for `minimize(method=...)` | The exact Hessian at the solution |

::: structax.implicit
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: false

## Solvers

::: structax.implicit.find_root
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.implicit.minimize
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.implicit.fixed_point
    options:
      heading_level: 3
      show_root_full_path: false

## Quasi-Newton methods

::: structax.implicit.BFGS
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.implicit.LBFGS
    options:
      heading_level: 3
      show_root_full_path: false
