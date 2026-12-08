# Matrix functions

Functions of an operator, $f(A)$, and of its singular values, $U f(\Sigma) V^{\mathsf H}$,
as operators; and polynomial and $\varphi$-function actions as queries. A function of a
Hermitian or normal operator is applied through its eigenbasis, a general one through a
Schur–Parlett form, and a large one through a named Krylov or Taylor method.

Guide → [Operators and queries](../guide/operators-and-queries.md#exponential-integrators) ·
[Derivatives](../guide/derivatives.md#inverses-and-matrix-functions-inside-an-expression)

## Summary

| Symbol | Returns |
|---|---|
| [`exp`](#structax.operators.exp)`(A)` | $e^{A}$ |
| [`log`](#structax.operators.log)`(A)` | The principal logarithm, for positive real eigenvalues |
| [`power`](#structax.operators.power)`(A, p)` | $A^{p}$: any integer $p$; otherwise nonnegative real eigenvalues |
| [`sqrt`](#structax.operators.sqrt)`(A)`, [`inv_sqrt`](#structax.functions.matrix_functions.inv_sqrt)`(A)` | Principal $A^{1/2}$ and $A^{-1/2}$ |
| [`sin`](#structax.functions.matrix_functions.sin), [`cos`](#structax.functions.matrix_functions.cos), [`sinh`](#structax.functions.matrix_functions.sinh), [`cosh`](#structax.functions.matrix_functions.cosh), [`tanh`](#structax.functions.matrix_functions.tanh) | Trigonometric and hyperbolic functions of $A$ |
| [`scalar_function`](#structax.functions.matrix_functions.scalar_function)`(name, fn, derivative=...)` | A new $f$, callable on operators, with an optional derivative and domain |
| [`singular_value_function`](#structax.functions.polar.singular_value_function)`(A, f)` | $U \operatorname{diag}(f(\sigma)) V^{\mathsf H}$; needs $f(0) = 0$ for singular or rectangular $A$ |
| [`chebyshev_poly`](#structax.functions.matrix_functions.chebyshev_poly)`(A, b, c, interval=)` | $\sum_k c_k T_k(\hat A)\, b$, where $\hat A$ maps `interval` affinely onto $[-1, 1]$ |
| [`chebyshev_polys`](#structax.functions.matrix_functions.chebyshev_polys) | Several Chebyshev series sharing one three-term recurrence |
| [`phi_action`](#structax.functions.matrix_functions.phi_action)`(A, B0, ..., Bp, method=TaylorExp())` | $\sum_{j=0}^{p} \varphi_j(A) B_j$ with $\varphi_j(z) = \sum_k z^k / (k+j)!$ |

`stx.polar(A)` returns the polar factor $U_r V_r^{\mathsf H}$ and is on the
[operators page](operators.md#structax.operators.polar). Methods that evaluate a
function action, `LanczosFunction`, `ArnoldiFunction` and `TaylorExp`, are on the
[methods page](methods.md#matrix-function-actions).

## Functions of an operator

::: structax.operators
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [exp, log, power, sqrt]

::: structax.functions.matrix_functions
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [inv_sqrt, sin, cos, sinh, cosh, tanh, scalar_function]

## Functions of singular values

::: structax.functions.polar
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [singular_value_function]

::: structax.operators
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [SingularValueMap]

## Polynomial and exponential actions

The derivative of `phi_action` uses the block Fréchet identity at the Taylor degree and
scaling of the primal, with operator actions only; adaptive stopping choices are held
fixed. Raise `max_terms` or `scale` when the derivative needs more accuracy than the
value. See [derivatives of Krylov actions](../guide/derivatives.md#derivatives-of-krylov-and-taylor-actions).

::: structax.functions.matrix_functions
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [chebyshev_poly, chebyshev_polys, ChebyshevPolynomial, phi_action, PhiAction]
