# Methods and preconditioners

Named algorithms for a query: Krylov solvers, eigensolvers, function actions,
randomized estimators, and the preconditioners and randomized approximations they use.
A method runs only when a query names it, as in `stx.solve(A, b, method=stx.methods.CG())`, or
when `method=stx.methods.Auto()` lets the planner choose one. A query that names no method is
answered by an exact plan or refused at planning time; the planner does not substitute
an iterative method. A named iteration is held to its tolerance on the operator as
written, or its status is `NOT_CONVERGED`.

Guide → [Operators and queries](../guide/operators-and-queries.md) ·
[Planning and limits](../guide/planning-and-limits.md) ·
[Derivatives](../guide/derivatives.md)

::: structax.methods
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: false

## Summary

| Symbol | For | Algorithm |
|---|---|---|
| [`Auto`](#structax.methods.Auto) | Any query | Lets the planner choose an exact rule or a suitable approximate method |
| [`QRCholesky`](#structax.methods.QRCholesky) | `sqrt_factor` of diagonal plus low rank | QR of stacked square-root factors |
| [`IterativeRefinement`](#structax.methods.IterativeRefinement) | `solve`, real dense positive definite | Cholesky with residual corrections |
| [`CG`](#structax.methods.CG) | `solve`, positive definite | Conjugate gradients |
| [`MINRES`](#structax.methods.MINRES) | `solve`, Hermitian indefinite | Minimum residual |
| [`GMRES`](#structax.methods.GMRES), [`BiCGSTAB`](#structax.methods.BiCGSTAB) | `solve`, invertible | Restarted GMRES; stabilized biconjugate gradients |
| [`FlexibleCG`](#structax.methods.FlexibleCG), [`FlexibleGMRES`](#structax.methods.FlexibleGMRES) | `solve` with a varying preconditioner | Flexible Krylov iterations |
| [`BlockCG`](#structax.methods.BlockCG), [`BlockGMRES`](#structax.methods.BlockGMRES) | `solve` with several right-hand sides | One shared block Krylov space |
| [`Chebyshev`](#structax.methods.Chebyshev) | `solve`, with spectral bounds | Chebyshev semi-iteration |
| [`LSMR`](#structax.methods.LSMR) | `lstsq` | Golub–Kahan bidiagonalization |
| [`ADI`](#structax.methods.ADI) | Sylvester $AX + XB^{\mathsf T} = C$ on a Kronecker sum | Alternating direction implicit |
| [`CirculantEmbedding`](#structax.methods.CirculantEmbedding) | Toeplitz and BTTB queries | A verified circulant of order $2m$ |
| [`Lanczos`](#structax.methods.Lanczos), [`LOBPCG`](#structax.methods.LOBPCG) | `eigvals`, `eigenpairs`, `svdvals` | A few extreme Hermitian eigenvalues |
| [`Arnoldi`](#structax.methods.Arnoldi) | `eigenpairs`, `krylov_projection` | Keyed, thick-restarted Arnoldi |
| [`RandomizedSVD`](#structax.methods.RandomizedSVD) | `svdvals`, `singular_triplets` | Range sketch with subspace iteration |
| [`LanczosFunction`](#structax.methods.LanczosFunction), [`ArnoldiFunction`](#structax.methods.ArnoldiFunction) | $f(A)\,b$ | $Q f(Q^{\mathsf H} A Q) Q^{\mathsf H} b$ on a Krylov basis |
| [`RationalKrylov`](#structax.methods.RationalKrylov) | `rational_action` | Galerkin projection of every pole onto one rational Krylov space |
| [`TaylorExp`](#structax.methods.TaylorExp) | `expm(A) @ b`, `phi_sum` | Scaled truncated Taylor series |
| [`Hutchinson`](#structax.methods.Hutchinson), [`HutchPP`](#structax.methods.HutchPP) | `trace`, `diagonal` | $\tfrac1m \sum_i z_i^{\mathsf H} A z_i$; with a low-rank deflation |
| [`XTrace`](#structax.methods.XTrace), [`XDiag`](#structax.methods.XDiag) | `trace`; main `diagonal` | Exchangeable leave-one-out sketches |
| [`SLQ`](#structax.methods.SLQ) | `logdet` | Stochastic Lanczos quadrature |
| [`HagerHigham`](#structax.methods.HagerHigham) | `cond`, `rcond` | Deterministic 1-norm estimate |
| [`CyclicReduction`](structures.md#structax.methods.CyclicReduction) | Block tridiagonal `solve` | Logarithmic-depth elimination |
| [`GraphProbing`](structures.md#structax.methods.GraphProbing) | Main `diagonal` of static sparse | One product per graph color |
| [`Nystrom`](#structax.methods.Nystrom), [`PivotedCholesky`](#structax.methods.PivotedCholesky) | Preconditioner for `CG`, `LOBPCG` | Randomized Nyström; pivoted partial Cholesky |
| [`circulant_preconditioner`](#structax.preconditioning.circulant_preconditioner) | Toeplitz | Circulant from central diagonals; nearest circulant in Frobenius norm |
| [`circulant_preconditioner`](#structax.preconditioning.circulant_preconditioner) | BTTB | Chan or Strang BCCB approximation |
| [`block_jacobi_preconditioner`](#structax.preconditioning.block_jacobi_preconditioner), [`block_schur_preconditioner`](#structax.preconditioning.block_schur_preconditioner) | Block systems | Diagonal blocks; a block Schur-complement preconditioner |
| [`kronecker_nearest_preconditioner`](#structax.preconditioning.kronecker_nearest_preconditioner) | Sums of Kronecker products | Nearest $B \otimes C$ by a rearrangement SVD |
| [`incomplete_cholesky_preconditioner`](#structax.preconditioning.incomplete_cholesky_preconditioner) | Static sparse, positive definite | Zero-fill incomplete Cholesky |
| [`adaptive_nystrom_preconditioner`](#structax.preconditioning.adaptive_nystrom_preconditioner) | Positive definite | Nyström sketch with adaptive rank |
| [`randomized_svd_operator`](#structax.randomized.randomized_svd_operator) | Approximation | $A \approx U \operatorname{diag}(s) V^{\mathsf H}$ |
| [`nystrom_operator`](#structax.randomized.nystrom_operator) | Approximation, PSD | Rank-$r$ Nyström $A \approx (A\Omega)(\Omega^{\mathsf H} A \Omega)^{+}(A\Omega)^{\mathsf H}$ |
| [`interpolative_decomposition`](#structax.randomized.interpolative_decomposition), [`cur_decomposition`](#structax.randomized.cur_decomposition) | Approximation | $A \approx A_{:,J} P$; $A \approx C U R$ |
| [`hodlr_compress`](#structax.randomized.hodlr_compress), [`hss_compress`](#structax.randomized.hss_compress) | Approximation | Hierarchical low-rank compression from operator actions |
| [`sparse_sketch`](#structax.randomized.sparse_sketch) | Sketching | A sparse random sign embedding |

`stx.methods.CyclicReduction` is documented with the block-banded family on the
[structures page](structures.md), and `stx.methods.GraphProbing` with static sparsity.

## Base types

::: structax.methods.Method
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.methods.Auto
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.methods.QRCholesky
    options:
      heading_level: 3
      show_root_full_path: false

## Linear solvers

::: structax.methods.IterativeRefinement
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.methods.CG
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.methods.MINRES
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.methods.GMRES
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.methods.BiCGSTAB
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.methods.LSMR
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.methods.Chebyshev
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.methods.FlexibleCG
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.methods.FlexibleGMRES
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.methods.BlockCG
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.methods.BlockGMRES
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.methods.ADI
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.methods.CirculantEmbedding
    options:
      heading_level: 3
      show_root_full_path: false

## Eigenvalue and singular value methods

::: structax.methods.Lanczos
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.methods.LOBPCG
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.methods.Arnoldi
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.methods.RandomizedSVD
    options:
      heading_level: 3
      show_root_full_path: false

## Matrix-function actions

`LanczosFunction` and `ArnoldiFunction` save the basis $Q$ and the small projection, and
differentiate $Q f(Q^{\mathsf H} A Q) Q^{\mathsf H} b$ with $Q$ held fixed. In exact
arithmetic this is the full derivative for a complete basis. Otherwise it is the
derivative of the projected model, and primal convergence alone does not certify
derivative convergence.

In floating point, the derivative of `ArnoldiFunction` can lose accuracy as `num_steps`
grows, even for a complete basis. Structax checks its conditioning for each right-hand
side and returns NaN when the check fails, without changing the value or its `Status`.
The check is an estimate, not an error bound. See
[derivatives of Krylov actions](../guide/derivatives.md#derivatives-of-krylov-and-taylor-actions)
for the remedies.

::: structax.methods.LanczosFunction
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.methods.ArnoldiFunction
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.methods.RationalKrylov
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.methods.TaylorExp
    options:
      heading_level: 3
      show_root_full_path: false

## Estimators

A probe estimator takes `num_probes` and the query's `key`, reports its sampling error
as `diagnostics.standard_error`, and gives the same estimate for the same key.

::: structax.methods.Hutchinson
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.methods.HutchPP
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.methods.XTrace
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.methods.XDiag
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.methods.SLQ
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.methods.HagerHigham
    options:
      heading_level: 3
      show_root_full_path: false

## Preconditioners

::: structax.preconditioning
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: false

::: structax.methods.Nystrom
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.methods.PivotedCholesky
    options:
      heading_level: 3
      show_root_full_path: false

    options:
      heading_level: 3
      show_root_full_path: false

::: structax.preconditioning.circulant_preconditioner
    options:
      heading_level: 3
      show_root_full_path: false

    options:
      heading_level: 3
      show_root_full_path: false

::: structax.preconditioning.block_jacobi_preconditioner
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.preconditioning.block_schur_preconditioner
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.preconditioning.kronecker_nearest_preconditioner
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.preconditioning.incomplete_cholesky_preconditioner
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.preconditioning.adaptive_nystrom_preconditioner
    options:
      heading_level: 3
      show_root_full_path: false

## Randomized approximations

::: structax.randomized
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: false

These return an operator that approximates their argument. They run only where they
are called, and the planner does not use one as an equality.

::: structax.randomized.randomized_svd_operator
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.randomized.nystrom_operator
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.randomized.interpolative_decomposition
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.randomized.cur_decomposition
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.randomized.hodlr_compress
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.randomized.hss_compress
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.randomized.sparse_sketch
    options:
      heading_level: 3
      show_root_full_path: false
