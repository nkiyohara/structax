# Queries

Quantities of an operator. A query records what to compute; nothing runs until
`stx.compute` or a `Plan` answers it, and queries answered together share their work.
Each query is exact unless a `method` is named.

Guide → [Operators and queries](../guide/operators-and-queries.md#queries) ·
[Results and failures](../guide/results-and-failures.md)

## Summary

| Symbol | Quantity |
|---|---|
| [`apply`](#structax.queries.apply)`(A, b)` | $A b$ |
| [`solve`](#structax.queries.solve)`(A, b)` | $A^{-1} b$, the same query as `apply(inv(A), b)` |
| [`lstsq`](#structax.queries.lstsq)`(A, b)` | $A^{+} b$, the minimum-norm least-squares solution |
| [`compatible_solve`](#structax.functions.compatible.compatible_solve)`(A, b, kernel=N)` | $x$ with $A x = b$ and $N^{\mathsf H} x = 0$, for Hermitian singular $A$ |
| [`shifted_solves`](#structax.queries.shifted_solves)`(A, b, shifts)` | $(A + \sigma_i I)^{-1} b$ for each shift, from one Krylov space |
| [`quad`](#structax.queries.quad)`(A, b)` | $b^{\mathsf H} A b$ |
| [`matrix`](#structax.queries.matrix)`(A)`, [`entries`](#structax.queries.entries)`(A, rows, cols)` | All entries; selected entries $A_{r_i c_i}$ |
| [`diagonal`](#structax.queries.diagonal)`(A, offset=0)`, [`trace`](#structax.queries.trace)`(A)` | A diagonal of $A$; $\operatorname{tr} A$ |
| [`logdet`](#structax.queries.logdet)`(A)` | $\log\det A$ for positive definite $A$ |
| [`logabsdet`](#structax.queries.logabsdet)`(A)`, [`slogdet`](#structax.queries.slogdet)`(A)` | $\log\lvert\det A\rvert$; the phase and $\log\lvert\det A\rvert$ |
| [`det_poly`](#structax.queries.det_poly)`(A, degree)` | Coefficients $e_0, \ldots, e_d$ of $\det(I + tA)$ |
| [`norm`](#structax.queries.norm)`(A, ord="fro")` | $\lVert A \rVert_F$ or $\lVert A \rVert_2$ |
| [`cond`](#structax.queries.cond)`(A, ord=1)`, [`rcond`](#structax.queries.rcond) | $\kappa_1(A)$ or $\kappa_2(A)$; its reciprocal |
| [`inertia`](#structax.queries.inertia)`(A, atol=0)` | Counts of positive, negative and zero eigenvalues of Hermitian $A$ |
| [`root`](#structax.queries.root)`(A)` | A square $S$ with $A = S S^{\mathsf H}$ |
| [`sample`](#structax.queries.sample)`(A, key, count=None)` | Draws $S z$ from $\mathcal N(0, A)$ |
| [`eigvals`](#structax.queries.eigvals)`(A, k=None)`, [`svdvals`](#structax.queries.svdvals)`(A, k=None)` | Eigenvalues; singular values in decreasing order |
| [`eigenpairs`](#structax.functions.spectral.eigenpairs)`(A, metric=M)` | $(\Lambda, V)$ with $A V = M V \Lambda$, unit $M$-norm columns |
| [`singular_triplets`](#structax.functions.spectral.singular_triplets)`(A, left_metric=M, right_metric=N)` | $(U, \sigma, V)$ with $A V = U \Sigma$ and $U^{\mathsf H} M U = V^{\mathsf H} N V = I$ |
| [`generalized_schur`](#structax.functions.pencils.generalized_schur)`(A, B)` | $A = Q S Z^{\mathsf H}$, $B = Q T Z^{\mathsf H}$ with $S, T$ triangular (QZ) |
| [`pencil_eigenpairs`](#structax.functions.pencils.pencil_eigenpairs)`(A, B)` | $((\alpha, \beta), V)$ with $\beta A v = \alpha B v$ |
| [`principal_angles`](#structax.functions.subspaces.principal_angles)`(U, V)` | Angles $\theta_i = \arccos \sigma_i(U^{\mathsf H} V)$ in $[0, \pi/2]$ |
| [`krylov_projection`](#structax.functions.spectral.krylov_projection)`(A, b, method=)` | $(Q, H, r)$ with $A Q = Q H + r e_k^{\mathsf H}$ |
| [`selected_inverse_entries`](#structax.structures.sparse_direct.selected_inverse_entries)`(A, rows, cols)` | Entries of $A^{-1}$ inside the filled factor pattern |
| [`sparse_inverse_block`](#structax.structures.sparse_direct.sparse_inverse_block)`(A, B, C=None, rows=, cols=)` | A block of $B A^{-1} C^{\mathsf H}$ for static sparse $B$ and $C$, with $C = B$ by default |
| [`sparse_cholesky_update`](#structax.structures.sparse_direct.sparse_cholesky_update)`(L, U, alpha)` | The sparse Cholesky factor of $P + \alpha U U^{\mathsf H}$ from that of $P$ |
| [`update_cholesky`](#structax.rules.factor_updates.update_cholesky), [`downdate_cholesky`](#structax.rules.factor_updates.downdate_cholesky) | $A \pm U U^{\mathsf H}$ from a saved Cholesky factor |
| [`update_qr`](#structax.rules.factor_updates.update_qr), [`update_factor`](#structax.rules.factor_updates.update_factor) | $A + U V^{\mathsf H}$ from a saved QR; any saved factor and low-rank update |
| [`color_graph`](#structax.functions.probing.color_graph), [`probe_sparse`](#structax.functions.probing.probe_sparse) | Column coloring; entries in a known pattern from one product per color |

Matrix-function actions such as `phi_action` are on the [functions page](functions.md).

## Base types

::: structax.queries
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [Query, Entries, Inertia, ShiftedSolve, DetPoly]

## Products and solves

::: structax.queries
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [apply, solve, lstsq, shifted_solves, quad, matrix, entries]

::: structax.functions.compatible
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [compatible_solve]

## Determinants, traces and norms

::: structax.queries
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [diagonal, trace, logdet, logabsdet, slogdet, det_poly, norm, cond, rcond, inertia]

## Roots and samples

`root(A, method=stx.QRCholesky())` factors a nonnegative diagonal plus a positive
semidefinite low-rank update by QR of the stacked square-root factors, without forming
the updated Gram matrix. A sample is $S z$ for the root $S$ the plan chose; the same key
gives the same draws.

::: structax.queries
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [root, sample]

## Spectra

A full Hermitian spectrum is ascending; a general one is sorted by decreasing magnitude.
`k` with a named `Lanczos`, `LOBPCG`, `Arnoldi` or `RandomizedSVD` asks for a few values
at the end given by `which`, and needs a `key`.

::: structax.queries
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [eigvals, svdvals]

::: structax.functions.spectral
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [eigenpairs, Eigenpairs, singular_triplets, SingularTriplets, krylov_projection, KrylovProjection]

::: structax.functions.pencils
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [generalized_schur, GeneralizedSchur, pencil_eigenpairs, PencilEigenpairs]

::: structax.functions.subspaces
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [principal_angles, PrincipalAngles]

## Selected inverses and factor updates

::: structax.structures.sparse_direct
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [selected_inverse_entries, SelectedInverseEntries, sparse_inverse_block, SparseInverseBlock, sparse_cholesky_update, SparseCholeskyUpdate]

::: structax.rules.factor_updates
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [update_cholesky, downdate_cholesky, update_qr, update_factor]

## Sparse probing

`stx.GraphProbing` estimates a main diagonal with one product per color of a static
sparsity pattern; `probe_sparse` reads every entry of a pattern the same way, outside a
plan.

::: structax.functions.probing
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [GraphProbing, color_graph, probe_sparse]
