# Matrix functions

Functions of an operator, $f(A)$, and of its singular values,
$U f(\Sigma) V^{\mathsf H}$, as operators; polynomial, rational and $\varphi$-function
actions as queries. Because $f(A)$ is an operator, `stx.expm(A) @ b` asks only for an action, and
the exponential of a Kronecker sum is applied as a Kronecker product of small
exponentials. A function of a Hermitian or normal operator is evaluated in its
eigenbasis, a general one through a Schur–Parlett form, and a large one by a named
Krylov or Taylor method.

Guide → [Operators and queries](../guide/operators-and-queries.md) ·
[Derivatives](../guide/derivatives.md)

## Summary

| Symbol | Returns |
|---|---|
| [`expm`](#structax.expm)`(A)` | $e^{A}$ |
| [`logm`](#structax.logm)`(A)` | The principal logarithm, for positive real eigenvalues |
| [`sqrtm`](#structax.sqrtm)`(A)`, [`inv_sqrtm`](#structax.inv_sqrtm)`(A)` | Principal $A^{1/2}$ and $A^{-1/2}$ |
| [`fractional_matrix_power`](#structax.fractional_matrix_power)`(A, p)` | $A^{p}$: any integer $p$; otherwise nonnegative real eigenvalues |
| [`sinm`](#structax.sinm), [`cosm`](#structax.cosm), [`sinhm`](#structax.sinhm), [`coshm`](#structax.coshm), [`tanhm`](#structax.tanhm) | Trigonometric and hyperbolic functions of $A$ |
| [`matrix_function`](#structax.matrix_function)`(name, fn, derivative=...)` | A new $f$, callable on operators, with an optional derivative and domain |
| [`singular_value_function`](#structax.singular_value_function)`(A, f)` | $U \operatorname{diag}(f(\sigma)) V^{\mathsf H}$; needs $f(0) = 0$ for singular or rectangular $A$ |
| [`spectral_projector`](#structax.spectral_projector)`(A, interval=(a, b))`, `(A, rank=k)` | The orthogonal projector onto the eigenspaces of Hermitian $A$ with $a \le \lambda < b$, or of its $k$ largest or smallest eigenvalues |
| [`chebyshev_action`](#structax.chebyshev_action)`(A, b, c, interval=)` | $\sum_k c_k T_k(\hat A)\, b$, where $\hat A$ maps `interval` affinely onto $[-1, 1]$ |
| [`chebyshev_actions`](#structax.chebyshev_actions) | Several Chebyshev series sharing one three-term recurrence |
| [`rational_action`](#structax.rational_action)`(A, b, r)` | $r(A)\,b = c\,b + \sum_j w_j (A - \sigma_j I)^{-1} b$ with fixed simple poles |
| [`rational_residuals`](#structax.rational_residuals)`(A, b, r)` | The residual norm of each shifted system |
| [`PartialFraction`](#structax.PartialFraction) | The poles and weights of $r$, prescribed or chosen for $z^{-1/2}$, $z^{p}$ or $\log z$ |
| [`exp_action`](#structax.functions.matrix_functions.exp_action)`(A, b, times=ts, steps=m)` | One $e^{tA}b$ query per time in `ts` |
| [`phi_action`](#structax.phi_action)`(A, b, k, times=ts, steps=m)` | One $\varphi_k(tA)b$ query per time in `ts` |
| [`phi_action`](#structax.phi_action)`(A, B0, ..., Bp, method=TaylorExp())` | $\sum_{j=0}^{p} \varphi_j(A) B_j$ with $\varphi_j(z) = \sum_k z^k / (k+j)!$ |

`stx.polar(A)` returns the polar factor $U_r V_r^{\mathsf H}$ and is on the
[operators page](operators.md). The methods that evaluate a function action,
`stx.LanczosFunction`, `stx.ArnoldiFunction`, `stx.RationalKrylov` and `stx.TaylorExp`,
are on the [methods page](methods.md).

## Functions of an operator

::: structax.expm
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.logm
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.sqrtm
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.inv_sqrtm
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.fractional_matrix_power
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.sinm
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.cosm
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.sinhm
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.coshm
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.tanhm
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.matrix_function
    options:
      heading_level: 3
      show_root_full_path: false

## Functions of singular values

::: structax.singular_value_function
    options:
      heading_level: 3
      show_root_full_path: false

## Spectral subspaces

The derivative of a spectral projector $P$ solves $A\,dP - dP\,A = P\,dA - dA\,P$
between the selected and unselected eigenspaces. It exists while the gap at the boundary
of the selection is open, and repeated eigenvalues on either side do not affect it.

| Evidence | Without a method | With `stx.LOBPCG` or `stx.Arnoldi` |
|---|---|---|
| Realization | The complete spectrum of $A$, or of its compression to the range of a low-rank $A$ | $k$ Ritz vectors, from products with $A$ |
| Selection | Read from the spectrum, with a resolved gap at every cut | Supported by `separation`, a bound on the other eigenvalues that you state |
| Accuracy | Exact up to rounding | $\lVert A V - V \Theta \rVert / \delta$, reported as `diagnostics.error_indicator` |

::: structax.spectral_projector
    options:
      heading_level: 3
      show_root_full_path: false

## Polynomial and exponential actions

With `times`, the derivatives of `exp_action` and `stx.phi_action` hold the Arnoldi
basis fixed. Import `exp_action` from `structax.functions.matrix_functions`.

With `stx.TaylorExp`, the derivative of `stx.phi_action` uses the block Fréchet identity
at the Taylor degree and scaling of the primal, with adaptive stopping choices held
fixed. Raise `max_terms` or `num_substeps` when the derivative needs more accuracy.

::: structax.chebyshev_action
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.chebyshev_actions
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.rational_action
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.rational_residuals
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.PartialFraction
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.functions.matrix_functions.exp_action
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.phi_action
    options:
      heading_level: 3
      show_root_full_path: false
