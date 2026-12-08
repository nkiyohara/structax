# Methods and preconditioners

Named algorithms for a query: Krylov solvers, eigensolvers, function actions, randomized
estimators, and the preconditioners and randomized low-rank approximations they use. A
method runs only when a query names it, as in `stx.solve(A, b, method=stx.CG())`, or when
`stx.Approx()` lets the planner choose one. A named iteration is held to its own
tolerance on the operator as written, or its status is `NOT_CONVERGED`.

Guide → [Operators and queries: named methods](../guide/operators-and-queries.md#named-methods) ·
[Planning and limits](../guide/planning-and-limits.md#choosing-a-cg-budget-from-spectral-bounds) ·
[Derivatives](../guide/derivatives.md#samples-and-estimators)

## Summary

| Symbol | For | Algorithm |
|---|---|---|
| [`Approx`](#structax.methods.Approx) | Any query | Lets the planner offer an approximate method beside the exact rules |
| [`QRCholesky`](#structax.methods.QRCholesky) | `root` of diagonal plus low rank | QR of stacked square-root factors |
| [`CG`](#structax.methods.CG) | `solve`, positive definite | Conjugate gradients |
| [`MINRES`](#structax.methods.MINRES) | `solve`, Hermitian indefinite | Minimum residual |
| [`GMRES`](#structax.methods.GMRES), [`BiCGSTAB`](#structax.methods.BiCGSTAB) | `solve`, invertible | Restarted GMRES; stabilized biconjugate gradients |
| [`FlexibleCG`](#structax.methods.FlexibleCG), [`FlexibleGMRES`](#structax.methods.FlexibleGMRES) | `solve` with a varying preconditioner | Flexible Krylov iterations |
| [`BlockCG`](#structax.methods.BlockCG), [`BlockGMRES`](#structax.methods.BlockGMRES) | `solve` with several right-hand sides | One shared block Krylov space |
| [`Chebyshev`](#structax.methods.Chebyshev) | `solve`, with spectral bounds | Chebyshev semi-iteration |
| [`LSMR`](#structax.methods.LSMR) | `lstsq` | Golub–Kahan bidiagonalization |
| [`ADI`](#structax.methods.ADI) | Sylvester $AX + XB^{\mathsf T} = C$ on a Kronecker sum | Alternating direction implicit |
| [`CyclicReduction`](#structax.methods.CyclicReduction) | Block tridiagonal `solve` | Logarithmic-depth elimination |
| [`CirculantEmbedding`](#structax.methods.CirculantEmbedding) | Toeplitz and BTTB queries | A verified circulant of order $2m$ |
| [`Lanczos`](#structax.methods.Lanczos), [`LOBPCG`](#structax.methods.LOBPCG) | `eigvals`, `eigenpairs`, `svdvals` | A few extreme Hermitian eigenvalues |
| [`Arnoldi`](#structax.methods.Arnoldi) | `eigenpairs`, `krylov_projection` | Keyed, thick-restarted Arnoldi |
| [`RandomizedSVD`](#structax.methods.RandomizedSVD) | `svdvals`, `singular_triplets` | Range sketch with subspace iteration |
| [`LanczosFunction`](#structax.methods.LanczosFunction), [`ArnoldiFunction`](#structax.methods.ArnoldiFunction) | $f(A)\,b$ | $Q f(Q^{\mathsf H} A Q) Q^{\mathsf H} b$ on a Krylov basis |
| [`TaylorExp`](#structax.methods.TaylorExp) | `exp(A) @ b`, `phi_action` | Scaled truncated Taylor series |
| [`Hutchinson`](#structax.methods.Hutchinson), [`HutchPP`](#structax.methods.HutchPP) | `trace`, `diagonal` | $\tfrac1m \sum_i z_i^{\mathsf H} A z_i$; with a low-rank deflation |
| [`XTrace`](#structax.methods.XTrace), [`XDiag`](#structax.methods.XDiag) | `trace`; main `diagonal` | Exchangeable leave-one-out sketches |
| [`SLQ`](#structax.methods.SLQ) | `logdet` | Stochastic Lanczos quadrature |
| [`HagerHigham`](#structax.methods.HagerHigham) | `cond`, `rcond` | Deterministic 1-norm estimate |
| [`GraphProbing`](queries.md#structax.functions.probing.GraphProbing) | Main `diagonal` of static sparse | One product per graph color |
| [`Nystrom`](#structax.methods.Nystrom), [`PivotedCholesky`](#structax.methods.PivotedCholesky) | Preconditioner for `CG`, `LOBPCG` | Randomized Nyström; pivoted partial Cholesky |
| [`strang_preconditioner`](#structax.preconditioning.strang_preconditioner), [`chan_preconditioner`](#structax.preconditioning.chan_preconditioner) | Toeplitz | Circulant from central diagonals; nearest circulant in Frobenius norm |
| [`block_jacobi_preconditioner`](#structax.preconditioning.block_jacobi_preconditioner), [`block_schur_preconditioner`](#structax.preconditioning.block_schur_preconditioner) | Block systems | Diagonal blocks; a block Schur-complement preconditioner |
| [`kronecker_nearest_preconditioner`](#structax.preconditioning.kronecker_nearest_preconditioner) | Sums of Kronecker products | Nearest $B \otimes C$ by a rearrangement SVD |
| [`ic0_preconditioner`](#structax.preconditioning.ic0_preconditioner) | Static sparse, positive definite | Zero-fill incomplete Cholesky |
| [`adaptive_nystrom`](#structax.preconditioning.adaptive_nystrom) | Positive definite | Nyström sketch with adaptive rank |
| [`randomized_svd_operator`](#structax.rules.randnla.randomized_svd_operator) | Approximation | $A \approx U \operatorname{diag}(s) V^{\mathsf H}$ |
| [`nystrom_operator`](#structax.rules.randnla.nystrom_operator) | Approximation, PSD | Rank-$r$ Nyström $A \approx (A\Omega)(\Omega^{\mathsf H} A \Omega)^{+}(A\Omega)^{\mathsf H}$ |
| [`interpolative_decomposition`](#structax.rules.randnla.interpolative_decomposition), [`cur_decomposition`](#structax.rules.randnla.cur_decomposition) | Approximation | $A \approx A_{:,J} P$; $A \approx C U R$ |

## Base types

::: structax.methods
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [Method, Approx, QRCholesky]

## Linear solvers

::: structax.methods
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [CG, MINRES, GMRES, LSMR, BiCGSTAB, Chebyshev, FlexibleCG, FlexibleGMRES, BlockCG, BlockGMRES, ADI, CyclicReduction, CirculantEmbedding]

## Eigenvalue and singular value methods

::: structax.methods
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [Lanczos, LOBPCG, Arnoldi, RandomizedSVD]

## Matrix-function actions

`LanczosFunction` and `ArnoldiFunction` save the basis $Q$ and the small projection, and
differentiate $Q f(Q^{\mathsf H} A Q) Q^{\mathsf H} b$ with $Q$ held fixed. This is the
full derivative for a complete basis and the derivative of the projected model
otherwise; primal convergence alone does not certify derivative convergence. See
[derivatives of Krylov actions](../guide/derivatives.md#derivatives-of-krylov-and-taylor-actions).

::: structax.methods
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [LanczosFunction, ArnoldiFunction, TaylorExp]

## Estimators

A probe estimator reports its sampling error as `diagnostics.standard_error` and takes
the query's `key`; the same key gives the same estimate.

::: structax.methods
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [Hutchinson, HutchPP, XTrace, XDiag, SLQ, HagerHigham]

## Preconditioners

Pass a preconditioner to an iterative method, as in
`stx.CG(preconditioner=stx.ic0_preconditioner(A))`. `Nystrom` and `PivotedCholesky` are
factories that build one from the operator when the plan runs.

::: structax.methods
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [Nystrom, PivotedCholesky]

::: structax.preconditioning
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [strang_preconditioner, chan_preconditioner, block_schur_preconditioner, block_jacobi_preconditioner, kronecker_nearest_preconditioner, ic0_preconditioner, adaptive_nystrom]

## Randomized low-rank approximations

These return an operator that approximates their argument; they are explicit and never
used by the planner as an equality.

::: structax.rules.randnla
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [randomized_svd_operator, nystrom_operator, interpolative_decomposition, cur_decomposition]
