# Queries

Quantities of an operator. A query records what to compute; nothing runs until
`stx.compute` or a `Plan` answers it, and queries answered together share their work:
`K_inv = stx.inv(K)` then `K_inv @ y`, `stx.logdet(K)` and `stx.diagonal(K_inv)` cost
one factorization of `K`. A query is answered by an exact plan unless a `method` is
named, and a query with no exact plan within the limits raises `PlanningError`.

Guide → [Operators and queries](../guide/operators-and-queries.md) ·
[Results and failures](../guide/results-and-failures.md)

## Summary

| Symbol | Quantity |
|---|---|
| [`apply`](#structax.apply)`(A, b)` | $A b$; also written `A @ b` |
| [`solve`](#structax.solve)`(A, b)` | $A^{-1} b$; the same query as `stx.inv(A) @ b` |
| [`lstsq`](#structax.lstsq)`(A, b)` | $A^{+} b$, the minimum-norm least-squares solution |
| [`linalg.compatible_solve`](#structax.linalg.compatible_solve)`(A, b, kernel=N)` | $x$ with $A x = b$ and $N^{\mathsf H} x = 0$, for Hermitian singular $A$ |
| [`linalg.constrained_solve`](#structax.linalg.constrained_solve)`(A, b, constraints=C, values=d)` | $x$ with $C x = d$ and $A x + C^{\mathsf H} \lambda = b$ for some $\lambda$, for Hermitian $A$ |
| [`linalg.shifted_solves`](#structax.linalg.shifted_solves)`(A, b, shifts)` | $(A + \sigma_i I)^{-1} b$ for each shift, sharing a Krylov space with `CG(preconditioner=None)` |
| [`quadratic_form`](#structax.quadratic_form)`(A, b)` | $b^{\mathsf H} A b$ |
| [`linalg.dense_entries`](#structax.linalg.dense_entries)`(A)`, [`linalg.entries`](#structax.linalg.entries)`(A, rows, cols)` | All entries, within the formation limit; selected entries $A_{r_i c_i}$ |
| [`diagonal`](#structax.diagonal)`(A, offset=0)`, [`trace`](#structax.trace)`(A)` | A diagonal of $A$; $\operatorname{tr} A$ |
| [`logdet`](#structax.logdet)`(A)` | $\log\det A$ for positive definite $A$ |
| [`logabsdet`](#structax.logabsdet)`(A)`, [`slogdet`](#structax.slogdet)`(A)` | $\log\lvert\det A\rvert$; the phase and $\log\lvert\det A\rvert$ |
| [`linalg.log_pdet`](#structax.linalg.log_pdet)`(B, rank=r)` | $\log \operatorname{pdet}(B B^{\mathsf H})$, the sum of the logs of its $r$ nonzero eigenvalues |
| [`linalg.restricted_logdet`](#structax.linalg.restricted_logdet)`(A, constraints=C)` | $\log\det(Z^{\mathsf H} A Z)$ for an orthonormal basis $Z$ of $\ker C$ |
| [`linalg.det_polynomial`](#structax.linalg.det_polynomial)`(A, degree)` | Coefficients $e_0, \ldots, e_d$ of $\det(I + tA)$ |
| [`norm`](#structax.norm)`(A, ord="fro")` | $\lVert A \rVert_F$ or $\lVert A \rVert_2$ |
| [`linalg.cond`](#structax.linalg.cond)`(A)`, [`linalg.rcond`](#structax.linalg.rcond)`(A)` | $\kappa_2(A)$, or $\kappa_1(A)$ with `HagerHigham`; its reciprocal |
| [`linalg.inertia`](#structax.linalg.inertia)`(A, atol=0)` | Counts of positive, negative and zero eigenvalues of Hermitian $A$ |
| [`linalg.sqrt_factor`](#structax.linalg.sqrt_factor)`(A)` | A square $S$ with $A = S S^{\mathsf H}$ |
| [`sample`](#structax.sample)`(A, key, num_samples=None)` | Draws $S z$ from $\mathcal N(0, A)$ |
| [`eigvals`](#structax.eigvals)`(A, k=None)`, [`svdvals`](#structax.svdvals)`(A, k=None)` | Eigenvalues; singular values in decreasing order |
| [`eigenpairs`](#structax.eigenpairs)`(A, metric=M)` | $(\Lambda, V)$ with $A V = M V \Lambda$, unit $M$-norm columns |
| [`linalg.generalized_eigvals`](#structax.linalg.generalized_eigvals)`(A, B)` | $(\alpha, \beta)$, and $V$, with $\beta A v = \alpha B v$ for any square $B$. $\beta = 0$ is an infinite eigenvalue |
| [`singular_triplets`](#structax.singular_triplets)`(A, left_metric=M, right_metric=N)` | $(U, \sigma, V)$ with $A V = U \Sigma$ and $U^{\mathsf H} M U = V^{\mathsf H} N V = I$ |
| [`linalg.generalized_schur`](#structax.linalg.generalized_schur)`(A, B)` | $A = Q S Z^{\mathsf H}$, $B = Q T Z^{\mathsf H}$ with $S, T$ triangular (QZ) |
| [`linalg.generalized_eigenpairs`](#structax.linalg.generalized_eigenpairs)`(A, B)` | Homogeneous eigenvalues and unit-norm right eigenvectors |
| [`linalg.principal_angles`](#structax.linalg.principal_angles)`(U, V)` | Angles $\theta_i = \arccos \sigma_i(U^{\mathsf H} V)$ in $[0, \pi/2]$ |
| [`linalg.krylov_projection`](#structax.linalg.krylov_projection)`(A, b, method=)` | $(Q, H, r)$ with $A Q = Q H + r e_k^{\mathsf H}$ |
| [`update_cholesky`](#structax.factor_updates.update_cholesky) | $A \pm U U^{\mathsf H}$ from a saved Cholesky factor |
| [`append_cholesky`](#structax.factor_updates.append_cholesky), [`delete_cholesky`](#structax.factor_updates.delete_cholesky) | Bordered row/column append and principal-submatrix delete from a saved Cholesky factor |
| [`update_qr`](#structax.factor_updates.update_qr), [`update_factor`](#structax.factor_updates.update_factor) | $A + U V^{\mathsf H}$ from a saved QR; any saved factor and low-rank update |

Matrix-function actions such as `stx.linalg.phi_sum` are on the
[functions page](functions.md); selected entries of a sparse inverse,
`stx.sparsity.selected_inverse_entries`, on the [structures page](structures.md).

## Base type

::: structax.api.Query
    options:
      heading_level: 3
      show_root_full_path: false

## Products and solves

A direct solve is `OK` only after its backward error is checked against the operator as
written, not through the factors the plan used. A solve with a named iterative method
is `OK` only when it meets that method's tolerance. `method=stx.methods.Auto()` lets the planner
choose an approximate method when no exact one fits.

::: structax.apply
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.solve
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.lstsq
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.linalg.compatible_solve
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.linalg.constrained_solve
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.linalg.shifted_solves
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.quadratic_form
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.linalg.dense_entries
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.linalg.entries
    options:
      heading_level: 3
      show_root_full_path: false

## Determinants, traces and norms

::: structax.diagonal
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.trace
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.logdet
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.logabsdet
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.slogdet
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.linalg.log_pdet
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.linalg.restricted_logdet
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.linalg.det_polynomial
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.norm
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.linalg.cond
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.linalg.rcond
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.linalg.inertia
    options:
      heading_level: 3
      show_root_full_path: false

## Factors and samples

`sqrt_factor(A, method=stx.methods.QRCholesky())` factors a nonnegative diagonal plus a
positive semidefinite low-rank update by QR of the stacked square-root factors, without
forming the updated Gram matrix. A sample is $S z$ for the factor $S$ the plan chose;
the same key gives the same draws.

::: structax.linalg.sqrt_factor
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.sample
    options:
      heading_level: 3
      show_root_full_path: false

## Spectra

A full Hermitian spectrum is ascending; a general one is sorted by decreasing magnitude.
`k` with a named `Lanczos`, `LOBPCG`, `Arnoldi` or `RandomizedSVD` asks for a few values
at the end given by `which`, and needs a `key`.

::: structax.eigvals
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.svdvals
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.eigenpairs
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.singular_triplets
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.linalg.krylov_projection
    options:
      heading_level: 3
      show_root_full_path: false

## Pencils and subspaces

::: structax.linalg.generalized_schur
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.linalg.generalized_eigvals

::: structax.linalg.generalized_eigenpairs
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.linalg.principal_angles
    options:
      heading_level: 3
      show_root_full_path: false

## Factor updates

::: structax.factor_updates
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: false

::: structax.factor_updates.update_cholesky
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.factor_updates.append_cholesky
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.factor_updates.delete_cholesky
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.factor_updates.update_qr
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.factor_updates.update_factor
    options:
      heading_level: 3
      show_root_full_path: false
