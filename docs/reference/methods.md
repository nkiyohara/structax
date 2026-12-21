# Methods and preconditioners

Named algorithms for a query: Krylov solvers, eigensolvers, function actions,
randomized estimators, and the preconditioners and randomized approximations they use.
A method runs only when a query names it, as in `stx.solve(A, b, method=stx.CG())`, or
when `method=stx.Auto()` lets the planner choose one. A query that names no method is
answered by an exact plan or refused at planning time; the planner does not substitute
an iterative method. A named iteration is held to its tolerance on the operator as
written, or its status is `NOT_CONVERGED`.

Guide → [Operators and queries](../guide/operators-and-queries.md) ·
[Planning and limits](../guide/planning-and-limits.md) ·
[Derivatives](../guide/derivatives.md)

## Summary

| Symbol | For | Algorithm |
|---|---|---|
| [`Auto`](#structax.Auto) | Any query | Lets the planner choose an exact rule or a suitable approximate method |
| [`QRCholesky`](#structax.QRCholesky) | `sqrt_factor` of diagonal plus low rank | QR of stacked square-root factors |
| [`IterativeRefinement`](#structax.IterativeRefinement) | `solve`, real dense positive definite | Cholesky with residual corrections |
| [`CG`](#structax.CG) | `solve`, positive definite | Conjugate gradients |
| [`MINRES`](#structax.MINRES) | `solve`, Hermitian indefinite | Minimum residual |
| [`GMRES`](#structax.GMRES), [`BiCGSTAB`](#structax.BiCGSTAB) | `solve`, invertible | Restarted GMRES; stabilized biconjugate gradients |
| [`FlexibleCG`](#structax.FlexibleCG), [`FlexibleGMRES`](#structax.FlexibleGMRES) | `solve` with a varying preconditioner | Flexible Krylov iterations |
| [`BlockCG`](#structax.BlockCG), [`BlockGMRES`](#structax.BlockGMRES) | `solve` with several right-hand sides | One shared block Krylov space |
| [`Chebyshev`](#structax.Chebyshev) | `solve`, with spectral bounds | Chebyshev semi-iteration |
| [`LSMR`](#structax.LSMR) | `lstsq` | Golub–Kahan bidiagonalization |
| [`ADI`](#structax.ADI) | Sylvester $AX + XB^{\mathsf T} = C$ on a Kronecker sum | Alternating direction implicit |
| [`CirculantEmbedding`](#structax.CirculantEmbedding) | Toeplitz and BTTB queries | A verified circulant of order $2m$ |
| [`Lanczos`](#structax.Lanczos), [`LOBPCG`](#structax.LOBPCG) | `eigvals`, `eigenpairs`, `svdvals` | A few extreme Hermitian eigenvalues |
| [`Arnoldi`](#structax.Arnoldi) | `eigenpairs`, `krylov_projection` | Keyed, thick-restarted Arnoldi |
| [`RandomizedSVD`](#structax.RandomizedSVD) | `svdvals`, `singular_triplets` | Range sketch with subspace iteration |
| [`LanczosFunction`](#structax.LanczosFunction), [`ArnoldiFunction`](#structax.ArnoldiFunction) | $f(A)\,b$ | $Q f(Q^{\mathsf H} A Q) Q^{\mathsf H} b$ on a Krylov basis |
| [`RationalKrylov`](#structax.RationalKrylov) | `rational_action` | Galerkin projection of every pole onto one rational Krylov space |
| [`TaylorExp`](#structax.TaylorExp) | `expm(A) @ b`, `phi_action` | Scaled truncated Taylor series |
| [`Hutchinson`](#structax.Hutchinson), [`HutchPP`](#structax.HutchPP) | `trace`, `diagonal` | $\tfrac1m \sum_i z_i^{\mathsf H} A z_i$; with a low-rank deflation |
| [`XTrace`](#structax.XTrace), [`XDiag`](#structax.XDiag) | `trace`; main `diagonal` | Exchangeable leave-one-out sketches |
| [`SLQ`](#structax.SLQ) | `logdet` | Stochastic Lanczos quadrature |
| [`HagerHigham`](#structax.HagerHigham) | `cond`, `rcond` | Deterministic 1-norm estimate |
| [`CyclicReduction`](structures.md#structax.methods.CyclicReduction) | Block tridiagonal `solve` | Logarithmic-depth elimination |
| [`GraphProbing`](structures.md#structax.sparsity.GraphProbing) | Main `diagonal` of static sparse | One product per graph color |
| [`Nystrom`](#structax.preconditioning.Nystrom), [`PivotedCholesky`](#structax.preconditioning.PivotedCholesky) | Preconditioner for `CG`, `LOBPCG` | Randomized Nyström; pivoted partial Cholesky |
| [`strang_preconditioner`](#structax.preconditioning.strang_preconditioner), [`chan_preconditioner`](#structax.preconditioning.chan_preconditioner) | Toeplitz | Circulant from central diagonals; nearest circulant in Frobenius norm |
| [`bccb_preconditioner`](#structax.preconditioning.bccb_preconditioner) | BTTB | Chan or Strang BCCB approximation |
| [`block_jacobi_preconditioner`](#structax.preconditioning.block_jacobi_preconditioner), [`block_schur_preconditioner`](#structax.preconditioning.block_schur_preconditioner) | Block systems | Diagonal blocks; a block Schur-complement preconditioner |
| [`kronecker_nearest_preconditioner`](#structax.preconditioning.kronecker_nearest_preconditioner) | Sums of Kronecker products | Nearest $B \otimes C$ by a rearrangement SVD |
| [`incomplete_cholesky_preconditioner`](#structax.preconditioning.incomplete_cholesky_preconditioner) | Static sparse, positive definite | Zero-fill incomplete Cholesky |
| [`adaptive_nystrom_preconditioner`](#structax.preconditioning.adaptive_nystrom_preconditioner) | Positive definite | Nyström sketch with adaptive rank |
| [`randomized_svd_operator`](#structax.randomized.randomized_svd_operator) | Approximation | $A \approx U \operatorname{diag}(s) V^{\mathsf H}$ |
| [`nystrom_operator`](#structax.randomized.nystrom_operator) | Approximation, PSD | Rank-$r$ Nyström $A \approx (A\Omega)(\Omega^{\mathsf H} A \Omega)^{+}(A\Omega)^{\mathsf H}$ |
| [`interpolative_decomposition`](#structax.randomized.interpolative_decomposition), [`cur_decomposition`](#structax.randomized.cur_decomposition) | Approximation | $A \approx A_{:,J} P$; $A \approx C U R$ |
| [`hodlr_compress`](#structax.randomized.hodlr_compress), [`hss_compress`](#structax.randomized.hss_compress) | Approximation | Hierarchical low-rank compression from operator actions |
| [`sparse_sketch`](#structax.randomized.sparse_sketch) | Sketching | A sparse random sign embedding |

`stx.structures.CyclicReduction` is documented with the block-banded family on the
[structures page](structures.md), and `stx.sparsity.GraphProbing` with static sparsity.

## Base types

::: structax.Method
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.Auto
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.QRCholesky
    options:
      heading_level: 3
      show_root_full_path: false

## Linear solvers

::: structax.IterativeRefinement
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.CG
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.MINRES
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.GMRES
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.BiCGSTAB
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.LSMR
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.Chebyshev
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.FlexibleCG
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.FlexibleGMRES
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.BlockCG
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.BlockGMRES
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.ADI
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.CirculantEmbedding
    options:
      heading_level: 3
      show_root_full_path: false

## Eigenvalue and singular value methods

::: structax.Lanczos
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.LOBPCG
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.Arnoldi
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.RandomizedSVD
    options:
      heading_level: 3
      show_root_full_path: false

## Matrix-function actions

`LanczosFunction` and `ArnoldiFunction` save the basis $Q$ and the small projection, and
differentiate $Q f(Q^{\mathsf H} A Q) Q^{\mathsf H} b$ with $Q$ held fixed. This is the
full derivative for a complete basis and the derivative of the projected model
otherwise; primal convergence alone does not certify derivative convergence.

::: structax.LanczosFunction
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.ArnoldiFunction
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.RationalKrylov
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.TaylorExp
    options:
      heading_level: 3
      show_root_full_path: false

## Estimators

A probe estimator takes `num_probes` and the query's `key`, reports its sampling error
as `diagnostics.standard_error`, and gives the same estimate for the same key.

::: structax.Hutchinson
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.HutchPP
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.XTrace
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.XDiag
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.SLQ
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.HagerHigham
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

::: structax.preconditioning.Nystrom
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.preconditioning.PivotedCholesky
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.preconditioning.strang_preconditioner
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.preconditioning.chan_preconditioner
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.preconditioning.bccb_preconditioner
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
