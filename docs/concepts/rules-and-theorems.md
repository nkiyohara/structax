# Rules and theorems

Structax has 804 default rules, each one fact of numerical linear algebra,
and the planner combines them. Every name in a plan tree printed by `stx.explain` is a
row of this page. Each rule cites a Lean 4 theorem: 789 cite one of the
532 theorems in the Structax library under `lean/`, and 15 cite
Mathlib directly. The library has no `sorry` and no new axioms; see
[Lean proofs](lean-proofs.md).

This page is generated from `structax.rules.default_rules` and the Lean library.

| Kind | Rules | Meaning |
|---|---|---|
| `rewrite` | 30 | Offers an equal expression to choose from |
| `factorization` | 111 | Computes an equal operator of a named form |
| `reduction` | 404 | Answers a query from smaller queries |
| `fact` | 84 | Infers a property |
| `derivative` | 83 | Gives the cotangent of a query |
| `tangent` | 81 | Gives the tangent of a query |

## Lean modules

| Module | Theorems |
|---|---|
| `Structax.Algebra` | 25 |
| `Structax.AlgebraExtra` | 5 |
| `Structax.AxisPerm` | 7 |
| `Structax.BandedSpectral` | 12 |
| `Structax.BlockBanded` | 21 |
| `Structax.BlockBandedDeriv` | 4 |
| `Structax.BlockToeplitz` | 21 |
| `Structax.Boundary` | 2 |
| `Structax.Closure` | 61 |
| `Structax.CompatibleQZ` | 7 |
| `Structax.ConditionNumber` | 5 |
| `Structax.Dense` | 9 |
| `Structax.Derivatives` | 19 |
| `Structax.Diagonal` | 1 |
| `Structax.Displacement` | 8 |
| `Structax.Estimators` | 4 |
| `Structax.ExpClosures` | 6 |
| `Structax.FactorUpdates` | 3 |
| `Structax.Functions` | 12 |
| `Structax.Hierarchical` | 6 |
| `Structax.HierarchicalSelected` | 11 |
| `Structax.Hypergraph` | 2 |
| `Structax.InverseCancellation` | 2 |
| `Structax.Kron` | 1 |
| `Structax.KronBlock` | 3 |
| `Structax.KronMulti` | 8 |
| `Structax.Krylov` | 6 |
| `Structax.KrylovSolvers` | 8 |
| `Structax.LTI` | 6 |
| `Structax.OneSidedSchur` | 2 |
| `Structax.PhiDeriv` | 4 |
| `Structax.PolarSVD` | 6 |
| `Structax.PolarWY` | 6 |
| `Structax.Preconditioning` | 4 |
| `Structax.Protocols` | 15 |
| `Structax.PushThrough` | 6 |
| `Structax.RandNLA` | 1 |
| `Structax.SamplingLsq` | 4 |
| `Structax.Schur` | 6 |
| `Structax.SelectionLowRank` | 19 |
| `Structax.Semiseparable` | 13 |
| `Structax.SemiseparableMIMO` | 16 |
| `Structax.Separable` | 4 |
| `Structax.SoundnessExtra` | 16 |
| `Structax.Sparse` | 20 |
| `Structax.SparseQR` | 3 |
| `Structax.Spectral` | 18 |
| `Structax.SpectralDeriv` | 2 |
| `Structax.SpectralExtra` | 15 |
| `Structax.Structured` | 26 |
| `Structax.SymplecticAngles` | 15 |
| `Structax.TensorOps` | 8 |
| `Structax.TensorTrain` | 5 |
| `Structax.Tiled` | 5 |
| `Structax.Updates` | 8 |

## `structax.functions.compatible`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `compatible_pullback` | derivative | Solve one adjoint bordered system and pair its two rows with their variations. | `Structax.CompatibleQZ.sensitivity` |
| `definite_kernel_shift` | fact | The complete kernel shift of a positive semidefinite operator is positive definite. | `Structax.CompatibleQZ.definite_shift` |
| `hermitian_kernel_shift` | fact | Shifting the orthogonal kernel projector preserves Hermiticity. | `Structax.CompatibleQZ.hermitian_shift` |
| `apply_kernel_shift` | reduction | Apply the projector through its two thin factors. | `Structax.CompatibleQZ.compatible` |
| `diagonal_kernel_solve` | reduction | Divide on the nonzero diagonal and verify the dimension and supplied null frame. | `Structax.CompatibleQZ.full_rank` |
| `iterative_kernel_solve` | reduction | Use the requested iteration with the kernel shift applied matrix-free. | `Structax.CompatibleQZ.compatible` |
| `resolved_kernel_solve` | reduction | Certify that the shifted spectrum separates from zero before dividing. | `Structax.CompatibleQZ.full_rank` |
| `compatible_tangent` | tangent | Differentiate both bordered equations at the compatible solution (x, 0). | `Structax.CompatibleQZ.sensitivity` |

## `structax.functions.matrix_functions.arnoldi`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `arnoldi_function_pullback` | derivative | Transpose the held compression in the real inner product. | `Structax.PhiDeriv.projected_frechet` |
| `apply_function_arnoldi` | reduction | Evaluate f on the small Hessenberg projection for each RHS. | `Structax.ExpClosures.arnoldi_function_exact` |
| `arnoldi_function_tangent` | tangent | Apply the Fréchet derivative of the held compression. | `Structax.PhiDeriv.projected_frechet` |

## `structax.functions.matrix_functions.chebyshev`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `chebyshev_pullback` | derivative | Transpose the variation of the fixed Chebyshev polynomial action. | `Structax.SpectralExtra.chebyshev` |
| `read_chebyshev` | reduction | Read this polynomial from the shared Chebyshev recurrence. | `Structax.SpectralExtra.chebyshev` |
| `shared_chebyshev` | reduction | Stream all series through one Chebyshev three-term recurrence. | `Structax.SpectralExtra.chebyshev` |
| `chebyshev_tangent` | tangent | Differentiate the fixed Chebyshev polynomial action. | `Structax.SpectralExtra.chebyshev` |

## `structax.functions.matrix_functions.derivatives`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `lanczos_function_pullback` | derivative | Transpose the held-subspace Fréchet action in the real Hilbert pairing. | `Structax.PhiDeriv.projected_frechet` |
| `matrix_function_diagonal_pullback` | derivative | Transpose the requested entry contraction of the Fréchet derivative. | `Structax.Functions.frechet_block` |
| `matrix_function_pullback` | derivative | Transpose the Fréchet action with the spectral data held fixed. | `Structax.Derivatives.function` |
| `matrix_function_quad_pullback` | derivative | Transpose the requested entry contraction of the Fréchet derivative. | `Structax.Functions.frechet_block` |
| `matrix_function_trace_pullback` | derivative | Transpose the requested entry contraction of the Fréchet derivative. | `Structax.Functions.frechet_block` |
| `apply_function_variation` | reduction | Apply the upper-right block of f([A,E;0,A]), composing E recursively. | `Structax.Functions.frechet_horner` |
| `lanczos_function_tangent` | tangent | Differentiate the analytic action on the held Krylov subspace. | `Structax.PhiDeriv.projected_frechet` |
| `matrix_function_diagonal_tangent` | tangent | Take the requested entry contraction of the Fréchet derivative. | `Structax.Functions.frechet_block` |
| `matrix_function_quad_tangent` | tangent | Take the requested entry contraction of the Fréchet derivative. | `Structax.Functions.frechet_block` |
| `matrix_function_tangent` | tangent | Apply the Fréchet derivative, with the spectral data held fixed. | `Structax.Derivatives.function` |
| `matrix_function_trace_tangent` | tangent | Take the requested entry contraction of the Fréchet derivative. | `Structax.Functions.frechet_block` |

## `structax.functions.matrix_functions.exact`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `normal_schur_eigen` | factorization | A triangular normal matrix is diagonal, so a complex Schur form is an eigenform. | `Structax.Functions.normal_schur` |
| `scalar_function_of_eigen` | factorization | Apply the scalar function in the operand's unitary eigenbasis. | `Structax.Functions.of_eigen` |
| `matrix_function_eigen` | reduction | Answer in the operand's unitary eigenbasis. | `Structax.Functions.of_eigen` |
| `matrix_function_schur` | reduction | Evaluate f(A) in complex triangular Schur form. | `Structax.Functions.schur_parlett` |

## `structax.functions.matrix_functions.exp_closures`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `exponential_blocks_apply_pullback` | derivative | Transpose the reduced expression under the real Hilbert pairing. | `Structax.ExpClosures.exp_block_diag` |
| `exponential_blocks_diagonal_pullback` | derivative | Transpose the reduced expression under the real Hilbert pairing. | `Structax.ExpClosures.exp_block_diag` |
| `exponential_blocks_entries_pullback` | derivative | Transpose the reduced expression under the real Hilbert pairing. | `Structax.ExpClosures.exp_block_diag` |
| `exponential_blocks_quad_pullback` | derivative | Transpose the reduced expression under the real Hilbert pairing. | `Structax.ExpClosures.exp_block_diag` |
| `exponential_blocks_trace_pullback` | derivative | Transpose the reduced expression under the real Hilbert pairing. | `Structax.ExpClosures.exp_block_diag` |
| `exponential_low_rank_apply_pullback` | derivative | Transpose the reduced expression under the real Hilbert pairing. | `Structax.ExpClosures.exp_low_rank_action` |
| `inverse_exponential_apply_pullback` | derivative | Transpose the reduced expression under the real Hilbert pairing. | `Structax.ExpClosures.inv_exp` |
| `inverse_exponential_diagonal_pullback` | derivative | Transpose the reduced expression under the real Hilbert pairing. | `Structax.ExpClosures.inv_exp` |
| `inverse_exponential_entries_pullback` | derivative | Transpose the reduced expression under the real Hilbert pairing. | `Structax.ExpClosures.inv_exp` |
| `inverse_exponential_quad_pullback` | derivative | Transpose the reduced expression under the real Hilbert pairing. | `Structax.ExpClosures.inv_exp` |
| `inverse_exponential_trace_pullback` | derivative | Transpose the reduced expression under the real Hilbert pairing. | `Structax.ExpClosures.inv_exp` |
| `logabsdet_exp_pullback` | derivative | Pair the trace differential with the real scalar cotangent. | `Structax.ExpClosures.logabsdet_exp` |
| `exponential_invertible` | fact | A square exponential is a unit, with inverse exp(-A). | `Structax.ExpClosures.exp_invertible` |
| `exponential_blocks` | reduction | Evaluate the function on each square summand. | `Structax.ExpClosures.exp_block_diag` |
| `exponential_low_rank` | reduction | Apply I + U φ₁(Vᴴ U) Vᴴ with a rank-sized block exponential. | `Structax.ExpClosures.exp_low_rank_action` |
| `exponential_residual` | reduction | Apply the original positive exponential for the solve's backward error. | `Structax.ExpClosures.inv_exp` |
| `inverse_exponential` | reduction | Answer the original inverse query by applying the negative exponential. | `Structax.ExpClosures.inv_exp` |
| `exponential_blocks_apply_tangent` | tangent | Differentiate the exact reduced expression, including its RHS. | `Structax.ExpClosures.exp_block_diag` |
| `exponential_blocks_diagonal_tangent` | tangent | Differentiate the exact reduced expression, including its RHS. | `Structax.ExpClosures.exp_block_diag` |
| `exponential_blocks_entries_tangent` | tangent | Differentiate the exact reduced expression, including its RHS. | `Structax.ExpClosures.exp_block_diag` |
| `exponential_blocks_quad_tangent` | tangent | Differentiate the exact reduced expression, including its RHS. | `Structax.ExpClosures.exp_block_diag` |
| `exponential_blocks_trace_tangent` | tangent | Differentiate the exact reduced expression, including its RHS. | `Structax.ExpClosures.exp_block_diag` |
| `exponential_low_rank_apply_tangent` | tangent | Differentiate the exact reduced expression, including its RHS. | `Structax.ExpClosures.exp_low_rank_action` |
| `inverse_exponential_apply_tangent` | tangent | Differentiate the exact reduced expression, including its RHS. | `Structax.ExpClosures.inv_exp` |
| `inverse_exponential_diagonal_tangent` | tangent | Differentiate the exact reduced expression, including its RHS. | `Structax.ExpClosures.inv_exp` |
| `inverse_exponential_entries_tangent` | tangent | Differentiate the exact reduced expression, including its RHS. | `Structax.ExpClosures.inv_exp` |
| `inverse_exponential_quad_tangent` | tangent | Differentiate the exact reduced expression, including its RHS. | `Structax.ExpClosures.inv_exp` |
| `inverse_exponential_trace_tangent` | tangent | Differentiate the exact reduced expression, including its RHS. | `Structax.ExpClosures.inv_exp` |
| `logabsdet_exp_tangent` | tangent | Differentiate Re tr(A) with the trace plan's retained operands. | `Structax.ExpClosures.logabsdet_exp` |

## `structax.functions.matrix_functions.kronecker`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `power_kronecker_pullback` | derivative | Differentiate the small factors and transpose their tensor product rule. | `Structax.SpectralDeriv.power_kronecker` |
| `power_kronecker` | reduction | A real power of positive definite tensor factors is the tensor of their powers. | `Structax.SpectralDeriv.power_kronecker` |
| `power_kronecker_tangent` | tangent | Differentiate each power on its own axis, then apply the tensor product rule. | `Structax.SpectralDeriv.power_kronecker` |

## `structax.functions.matrix_functions.krylov`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `lanczos_hermitian_domain` | fact | Lanczos builds a Hermitian compression of its operand. | `Structax.Functions.lanczos_hermitian_domain` |
| `lanczos_nonnegative_domain` | fact | A compression of a positive semidefinite operand has nonnegative eigenvalues. | `Structax.Functions.lanczos_nonnegative_domain` |
| `lanczos_nonzero_domain` | fact | The spectrum of a Hermitian invertible operand is real and nonzero. | `Structax.Functions.lanczos_nonzero_domain` |
| `lanczos_positive_domain` | fact | A compression of a positive definite operand has positive eigenvalues. | `Structax.Functions.lanczos_positive_domain` |
| `apply_function_lanczos` | reduction | Use a Lanczos projection of f(A) with an indicator from successive projections. | `Structax.Functions.lanczos_action` |
| `trace_function_slq` | reduction | Estimate tr f(A) by Gauss quadrature of independent sign probes. | `Structax.Functions.slq_trace` |

## `structax.functions.matrix_functions.sparse_contractions`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `sparse_logabsdet_pullback` | derivative | Contract inverse entries on the transposed sparse support with its variation. | `Structax.Derivatives.slogdet` |
| `sparse_logdet_pullback` | derivative | Contract inverse entries on the transposed sparse support with its variation. | `Structax.Derivatives.logdet` |
| `sparse_slogdet_pullback` | derivative | Contract inverse entries on the transposed sparse support with its variation. | `Structax.Derivatives.slogdet` |
| `sparse_logabsdet_tangent` | tangent | Contract inverse entries on the transposed sparse support with its variation. | `Structax.Derivatives.slogdet` |
| `sparse_logdet_tangent` | tangent | Contract inverse entries on the transposed sparse support with its variation. | `Structax.Derivatives.logdet` |
| `sparse_slogdet_tangent` | tangent | Contract inverse entries on the transposed sparse support with its variation. | `Structax.Derivatives.slogdet` |

## `structax.functions.matrix_functions.taylor`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `phi_action_pullback` | derivative | Transpose the matrix-free Fréchet block action, using the real Hilbert pairing. | `Structax.PhiDeriv.phi_frechet` |
| `apply_taylor_exp` | reduction | Apply exp(A) with scaled Taylor steps and only actions of A. | `Structax.SpectralExtra.exp_action` |
| `augmented_phi_action` | reduction | Evaluate the φ-sum by a Taylor action of a block augmentation with a nilpotent shift. | `Structax.SpectralExtra.phi_power` |
| `phi_action_tangent` | tangent | Differentiate φ actions through the exact upper triangular Fréchet identity. | `Structax.PhiDeriv.phi_frechet` |

## `structax.functions.pencils`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `dense_qz` | reduction | Check both QZ reconstructions, triangularity and both unitary bases. | `Structax.CompatibleQZ.pencil` |
| `diagonal_pencil_eigenpairs` | reduction | The stored homogeneous diagonal pairs already have coordinate eigenvectors. | `Structax.CompatibleQZ.pencil` |
| `diagonal_qz` | reduction | A diagonal pencil is already in triangular coordinates. | `Structax.CompatibleQZ.pencil` |
| `homogeneous_eigenpairs` | reduction | Check β A v − α B v on the original operators, including infinite roots. | `Structax.CompatibleQZ.pencil` |
| `metric_eigenpairs` | reduction | Whiten with the structured metric factor, then back-solve for right eigenvectors. | `Structax.CompatibleQZ.metric` |

## `structax.functions.probing`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `inverse_graph_pullback` | derivative | Pair the same colored inverse probes with -A⁻¹ dA A⁻¹. | `Structax.Preconditioning.probe_inverse_pullback` |
| `diagonal_graph` | reduction | Exact diagonal under the supplied sparsity promise, with one product per color. | `Structax.Preconditioning.probe_sparse` |
| `diagonal_inverse_graph` | reduction | Approximate the inverse diagonal by probing the coefficient's graph. | `Structax.Preconditioning.probe_inverse` |
| `inverse_graph_tangent` | tangent | Recover each colored entry of -A⁻¹ dA A⁻¹ using equation-based solves. | `Structax.Preconditioning.probe_inverse_pullback` |

## `structax.functions.spectral.definite_pencils`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `hermitian_pencil` | fact | Both members of a Hermitian pencil are Hermitian. | `Structax.SpectralExtra.pencil` |
| `positive_pencil_metric` | fact | A definite pencil has a positive definite metric. | `Structax.SpectralExtra.pencil` |
| `generalized_eigenpairs` | reduction | Use a congruence pencil and back-transform to metric-orthonormal eigenvectors. | `Structax.SpectralExtra.pencil` |
| `generalized_lobpcg_eigenpairs` | reduction | Find the extreme generalized Ritz pairs using actions of both pencil members. | `Structax.SpectralExtra.pencil` |

## `structax.functions.spectral.derivatives`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `eigenpairs_pullback` | derivative | Transpose the Hermitian eigenpair variation in the real inner product. | `Structax.Derivatives.eigenpairs` |
| `metric_triplets_pullback` | derivative | Pair all three cotangents with the two-sided metric variation. | `Structax.PolarSVD.metric_velocity` |
| `singular_triplets_pullback` | derivative | Transpose the thin SVD variation in the real inner product. | `Structax.Derivatives.singular_triplets` |
| `eigenpairs_tangent` | tangent | Differentiate the Hermitian eigenpair equations with the eigenbasis held fixed. | `Structax.Derivatives.eigenpairs` |
| `metric_triplets_tangent` | tangent | Differentiate the paired singular equations and metric normalizations together. | `Structax.PolarSVD.metric_velocity` |
| `singular_triplets_tangent` | tangent | Differentiate the two singular-vector equations with both bases held fixed. | `Structax.Derivatives.singular_triplets` |

## `structax.functions.spectral.eigen`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `arnoldi_eigenpairs` | reduction | Find extreme Ritz pairs by Arnoldi or thick-restarted Krylov–Schur. | `Structax.Spectral.arnoldi_eigenpairs` |
| `general_eigenpairs` | reduction | Back-substitute Schur eigenvectors and check them on the original operator. | `Structax.Spectral.eigenpairs_schur` |
| `hermitian_eigenpairs` | reduction | Read an orthonormal eigenbasis, and check Hermiticity and the eigenpair equations. | `Structax.Dense.eigh` |
| `lanczos_eigenpairs` | reduction | Read the extreme Ritz pairs from the Hermitian Lanczos iteration. | `Structax.Spectral.lanczos_eigenpairs` |
| `lobpcg_eigenpairs` | reduction | Read the extreme Ritz pairs from a preconditioned Hermitian block iteration. | `Structax.Spectral.lobpcg_eigenpairs` |

## `structax.functions.spectral.krylov`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `project_arnoldi` | reduction | Verify the Arnoldi relation on the unrestarted, reorthogonalized basis. | `Structax.SpectralExtra.projection` |
| `project_lanczos` | reduction | Verify the Lanczos relation and tridiagonal structure on the active basis. | `Structax.SpectralExtra.projection` |

## `structax.functions.spectral.svd`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `positive_singular_metrics` | fact | Both inner products must be positive definite. | `Structax.PolarSVD.metric_equivalence` |
| `diagonal_metric_triplets` | reduction | Whiten the diagonal entries and normalize the coordinate vectors in each metric. | `Structax.PolarSVD.metric_equivalence` |
| `exact_singular_triplets` | reduction | Read the thin SVD and verify both singular-vector equations on the operator. | `Structax.Dense.svd` |
| `metric_singular_triplets` | reduction | Reduce C A D⁻¹ to an ordinary SVD using factor actions and triangular solves. | `Structax.PolarSVD.metric_equivalence` |
| `randomized_metric_triplets` | reduction | Sketch the transformed operator and verify the triplets in the original metrics. | `Structax.PolarSVD.metric_equivalence` |
| `randomized_singular_triplets` | reduction | Read the thin triplets of the same keyed projection used by randomized svdvals. | `Structax.Dense.svd` |

## `structax.functions.subspaces`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `principal_angles_pullback` | derivative | Transpose the singular-value variation in the real inner product. | `Structax.SymplecticAngles.principal_angles_variation` |
| `frame_principal_angles` | reduction | Match descending overlap singular values with ascending residual singular values. | `Structax.SymplecticAngles.principal_angles_complement` |
| `full_space_angles` | reduction | Every column of an orthonormal frame belongs to the full space. | `Structax.SymplecticAngles.principal_angles_complement` |
| `principal_angles_tangent` | tangent | Differentiate each selected singular value against its fixed singular vectors. | `Structax.SymplecticAngles.principal_angles_variation` |

## `structax.preconditioning`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `adi_pullback` | derivative | Solve the adjoint equation using conjugated shifts. | `Structax.Derivatives.apply` |
| `solve_adi` | reduction | Solve a weighted Kronecker sum by alternating shifted axis solves. | `Structax.Preconditioning.adi_step` |

## `structax.rules.banded_spectral`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `banded_logdet_pullback` | derivative | Jacobi's trace pairs band directions with selected inverse entries in O(n b²). | `Structax.BandedSpectral.selected_logdet_variation` |
| `compact_eigvals_pullback` | derivative | Recompute fixed directions and differentiate the spectral equation. | `Structax.BandedSpectral.spectral_variation` |
| `diagonalize_hermitian_banded` | factorization | Expose the unitary eigenbasis for eigenpairs and spectral equation derivatives. | `Structax.BandedSpectral.banded_eigenbasis` |
| `diagonalize_secular` | factorization | Retain the secular eigenbasis for equation-based spectral derivatives. | `Structax.BandedSpectral.secular_eigenbasis` |
| `eigvals_hermitian_banded` | reduction | Read the compact Hermitian spectrum without forming the matrix. | `Structax.BandedSpectral.banded_eigenvalues` |
| `eigvals_secular` | reduction | Update a diagonal spectrum by deflated bracketed secular equations. | `Structax.BandedSpectral.secular_eigenvalues` |
| `logdet_banded_cyclic` | reduction | Sum positive eliminated pivot logarithms. | `Structax.BandedSpectral.scalar_cyclic_det` |
| `slogdet_banded_cyclic` | reduction | The determinant multiplies the independent eliminated block pivots. | `Structax.BandedSpectral.scalar_cyclic_det` |
| `solve_banded_cyclic` | reduction | Group narrow scalar bands and eliminate independent odd block rows. | `Structax.BandedSpectral.scalar_cyclic_solve` |
| `banded_logdet_tangent` | tangent | Contract the band tangent with a fixed selected inverse. | `Structax.BandedSpectral.selected_logdet_variation` |
| `compact_eigvals_tangent` | tangent | Use qᴴ dA q with the compact solver's eigenvectors held fixed. | `Structax.BandedSpectral.spectral_variation` |

## `structax.rules.cancellation`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `cancel_inverse_product_query` | reduction | Cancel a general inverse pair while checking its determinant with planned work. | `Structax.InverseCancellation.cancel_inverse_product` |
| `cancel_inverse_product` | rewrite | Cancel adjacent inverse factors, retaining a runtime invertibility certificate. | `Structax.InverseCancellation.cancel_inverse_product` |
| `cancel_inverse_root_factor` | rewrite | Cancel a root or adjoint against an inverse root product or Gram product. | `Structax.InverseCancellation.cancel_inverse_root_factor` |

## `structax.rules.closure_apply`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `apply_block_diagonal` | reduction | (A ⊕ B) [x; y] = [A x; B y]. | `Structax.Closure.blockDiag_mulVec` |
| `apply_hadamard` | reduction | (A ∘ B) x through the stored matrix of the entrywise product, which is formed from stored A and B. | `Structax.Closure.hadamard_mulVec` |
| `apply_hadamard_diagonal` | reduction | A diagonal Hadamard operand annihilates all off-diagonal entries. | `Structax.Closure.apply_hadamard_diagonal` |
| `apply_hadamard_lowrank` | reduction | A Hadamard low-rank product is a sum of diagonally scaled actions of A. | `Structax.Closure.apply_hadamard_lowrank` |
| `apply_kron` | reduction | (A₁ ⊗ … ⊗ Aₖ) x: apply each factor along its own axis of x reshaped to a grid. | `Structax.Closure.kron_mulVec` |
| `apply_leaf` | reduction | A x by the definition of the leaf, in its orientation. | `Structax.Closure.apply_leaf` |
| `apply_product` | reduction | (A B) x = A (B x). | `Structax.Closure.mul_mulVec` |
| `apply_product_column` | reduction | (A u) x = (A u) · x for a stored column u: compute its image once for all RHS. | `Structax.Closure.mul_mulVec` |
| `apply_selected_kronecker` | reduction | Gather one row of R (⊗ Aᵢ) Sᴴ at a time using (⊗ Aᵢ)[r, s] = Πᵢ Aᵢ[rᵢ, sᵢ]. | `Structax.Closure.selected_kron_mulVec` |
| `apply_sum` | reduction | (Σ wₜ Aₜ) x = Σ wₜ (Aₜ x). | `Structax.Closure.add_mulVec` |
| `quad_from_apply` | reduction | bᴴ A b = bᴴ (A b). | `Matrix.dotProduct_mulVec` |
| `solve_diagonal` | reduction | diag(d)⁻¹ x = x / d. | `Structax.Closure.inv_diagonal` |
| `solve_permutation` | reduction | P⁻¹ x scatters x back: the inverse permutation. | `Structax.Closure.solve_permutation` |
| `solve_triangular` | reduction | T⁻¹ x by substitution, in the orientation of T. | `Structax.Closure.solve_triangular` |
| `solve_weighted` | reduction | A scalar multiple shares its operand's solve and factorization. | `Structax.Closure.solve_weighted` |

## `structax.rules.closure_det`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `logabsdet_congruent` | reduction | log \|det(X M Xᴴ)\| = 2 log \|det X\| + log \|det M\|. | `Structax.Closure.det_congr` |
| `logabsdet_exp` | reduction | The logarithm of the determinant magnitude of exp(A) is Re tr(A). | `Structax.ExpClosures.logabsdet_exp` |
| `logabsdet_from_slogdet` | reduction | log \|det A\| is the magnitude part of slogdet A. | `Structax.Closure.logabsdet_slogdet` |
| `logabsdet_inverse` | reduction | log \|det A⁻¹\| = −log \|det A\|. | `Structax.Closure.det_inv` |
| `logabsdet_kron` | reduction | log \|det(A ⊗ B)\| = n log \|det A\| + m log \|det B\| for A of order m and B of order n, and log \|det(A ⊕ B)\| = log \|det A\| + log \|det B\|. | `Structax.Closure.det_kron` |
| `logabsdet_leaf` | reduction | The log \|det\| of a diagonal or triangular matrix is the sum of the logs of the magnitudes of its diagonal; that of a permutation is zero. | `Structax.Closure.logabsdet_leaf` |
| `logabsdet_product` | reduction | log \|det(A B)\| = log \|det A\| + log \|det B\| for square factors. | `Structax.Closure.det_mul` |
| `logabsdet_unitary` | reduction | \|det Q\| = 1 for a unitary Q. | `Structax.Closure.logabsdet_unitary` |
| `logdet_block_diagonal` | reduction | The log determinant of a direct sum is the sum of the blocks' log determinants. | `Structax.Closure.logdet_blockDiag` |
| `logdet_congruent` | reduction | log det(X M Xᴴ) = log det M + 2 log \|det X\| for square invertible X, where M is a real diagonal (a congruence) or a direct sum of blocks (blockwise); with a diagonal M it also verifies definiteness, by Sylvester's law of inertia. | `Structax.Closure.inertia` |
| `logdet_congruent_product` | reduction | A square congruence needs only a planned finite log magnitude for its basis. | `Structax.Closure.inertia` |
| `logdet_exp` | reduction | The log determinant of a Hermitian exponential is its operand's real trace. | `Structax.Closure.logdet_exp` |
| `logdet_inverse` | reduction | log det(A⁻¹) = −log det A, for positive definite A⁻¹ and so A. | `Structax.Closure.logdet_inverse` |
| `logdet_kron` | reduction | log det(A₁ ⊗ … ⊗ A_k) = Σᵢ (N / nᵢ) log \|det Aᵢ\| when the product, of side N, is positive definite; nᵢ is the side of Aᵢ, and no factor need be positive definite. | `Structax.Closure.logdet_kron` |
| `logdet_power` | reduction | A real power of a positive matrix scales its log determinant. | `Structax.Closure.logdet_power` |
| `logdet_sum_of_inverses` | reduction | The positive inverse sum has determinant det(w₁ B + w₂ A)/(det A det B). | `Structax.Closure.logdet_sum_of_inverses` |
| `logdet_weighted` | reduction | Positive real scaling adds n log(w) to the positive log determinant. | `Structax.Closure.logdet_weighted` |
| `slogdet_congruent` | reduction | det(X M Xᴴ) = \|det X\|² det M: the phase is that of det M, and the log magnitude is that of M plus twice that of X. | `Structax.Closure.det_congr` |
| `slogdet_from_logdet` | reduction | For a positive definite A, det A > 0, so slogdet A = (1, log det A). | `Structax.Closure.slogdet_of_posdef` |
| `slogdet_inverse` | reduction | det(A⁻¹) = (det A)⁻¹. | `Structax.Closure.det_inv` |
| `slogdet_kron` | reduction | det(A ⊗ B) = (det A)ⁿ (det B)ᵐ for A of order m and B of order n, and det(A ⊕ B) = det A · det B. | `Structax.Closure.det_kron` |
| `slogdet_leaf` | reduction | The determinant of a diagonal or triangular matrix is the product of its diagonal, and that of a permutation is its sign. | `Structax.Closure.slogdet_leaf` |
| `slogdet_orthonormal` | reduction | A square matrix with orthonormal columns has \|det\| = 1 exactly; its phase is that of the determinant of the stored matrix. | `Structax.Closure.logabsdet_unitary` |
| `slogdet_power` | reduction | Integer powers raise the phase and multiply the log magnitude. | `Structax.Closure.slogdet_power` |
| `slogdet_product` | reduction | det(A B) = det A · det B for square factors. | `Structax.Closure.det_mul` |
| `slogdet_unit_block` | reduction | det [[I, 0], [C, I]] = det [[I, B], [0, I]] = 1. | `Structax.Closure.det_unit_block` |
| `slogdet_unitary_form` | reduction | Read the phase of a storage-free unitary transform from its budgeted dense form. | `Structax.Closure.logabsdet_unitary` |
| `slogdet_weighted` | reduction | det(c A) = cⁿ det A, for a sum of one term. | `Structax.Closure.det_smul` |

## `structax.rules.closure_diag`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `inverse_diagonal_form` | factorization | A reciprocal diagonal form lets diagonal algebra compose through Schur complements. | `Structax.Closure.diagonal_inverse_diagonal` |
| `diagonal_blocks` | reduction | Read each intersected diagonal block and fill gaps with zeros. | `Matrix.blockDiagonal'_apply` |
| `diagonal_by_columns` | reduction | A[i, j] = eᵢᵀ A eⱼ, one product per entry, as a map over the columns. | `Matrix.mulVec_single_one` |
| `diagonal_hadamard` | reduction | An entrywise product is the product of the two diagonals at the same offset. | `Matrix.hadamard_apply` |
| `diagonal_inverse_diagonal` | reduction | Reciprocate the checked diagonal, including composite diagonal expressions. | `Structax.Closure.diagonal_inverse_diagonal` |
| `diagonal_inverse_weighted` | reduction | diag((w A)⁻¹) = diag(A⁻¹) / w, retaining the operand's structured diagonal. | `Structax.Closure.solve_weighted` |
| `diagonal_kron` | reduction | For square parts, diag(A ⊗ B) = diag A ⊗ diag B, and diag(A ⊕ B) concatenates. | `Structax.Closure.diag_kron` |
| `diagonal_kron_entries` | reduction | Decode the rows and columns of an offset diagonal on their own Kronecker grids. | `Matrix.kronecker_apply` |
| `diagonal_outer` | reduction | Diagonal outer factors scale the corresponding entries of the inner diagonal. | `Structax.Closure.diagonal_outer` |
| `diagonal_permutation_conjugate` | reduction | A permutation conjugation permutes the diagonal in the same orientation. | `Structax.Closure.diag_selected_principal` |
| `diagonal_product_entries` | reduction | Contract each selected row and column of a product across one shared dimension. | `Matrix.mul_apply` |
| `diagonal_retained_product` | reduction | Expose retained factors and normalize nested products, keeping every status. | `Structax.AxisPerm.retained_sandwich` |
| `diagonal_sandwich` | reduction | diag(X D Y) = (X ∘ Yᵀ) d for a diagonal D, the inverse of one, or the identity. | `Structax.Closure.diag_sandwich` |
| `diagonal_selected_kronecker` | reduction | Multiply the axis entries at each paired pick. | `Structax.Closure.diag_selected_kron` |
| `diagonal_selected_principal` | reduction | Read the paired entries of A at the picks of R A Rᴴ, including repeats. | `Structax.Closure.diag_selected_principal` |
| `diagonal_selection` | reduction | An entry is 1 when the stored index at its row equals its column. | `Structax.Closure.diagonal_selection` |
| `diagonal_sparse` | reduction | Sum the stored entries whose column minus row equals the offset. | `Structax.Closure.diagonal_sparse` |
| `diagonal_stored` | reduction | The diagonal of a stored matrix is read off. | `Matrix.diag_apply` |
| `diagonal_sum` | reduction | A diagonal of a weighted sum is the weighted sum of those diagonals. | `Structax.Closure.diag_add` |
| `diagonal_thin_product` | reduction | Contract at the narrowest cut using thin r-row factors within Limits.form. | `Structax.Closure.diagonal_thin_product` |
| `trace_at_narrowest` | reduction | tr(A B) = tr(B A): rotate the product so that it is cut where it is narrowest. | `Structax.Closure.trace_mul_comm` |
| `trace_distribute` | reduction | tr(A (B + C)) = tr(A B) + tr(A C), for a sum among the factors. | `Structax.Closure.trace_mul_add` |
| `trace_from_diagonal` | reduction | tr A = Σ diag A. | `Structax.Closure.trace_from_diagonal` |
| `trace_from_eigen` | reduction | Similarity preserves trace, including eigen forms of inverse operators. | `Structax.Closure.trace_from_eigen` |
| `trace_kron` | reduction | tr(A ⊗ B) = tr A · tr B. | `Structax.Closure.trace_kron` |
| `trace_of_stored_product` | reduction | tr(A B) = Σᵢⱼ Aᵢⱼ Bⱼᵢ for two stored matrices, cut anywhere in the product. | `Structax.Closure.trace_mul` |
| `trace_sum` | reduction | tr(Σ wₜ Aₜ) = Σ wₜ tr Aₜ. | `Structax.Closure.trace_add` |
| `trace_with_diagonal` | reduction | tr(diag(d) M) = Σ d · diag M, after rotating a diagonal factor to the front. | `Structax.Closure.trace_diagonal_mul` |

## `structax.rules.closure_forms`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `eigvals_from_eigen` | reduction | The eigenvalues of A = X Λ X⁻¹ are the entries of Λ. | `Structax.Spectral.eigvals_from_eigen` |
| `matrix_from_dense` | reduction | A stored matrix gives all entries in its declared orientation. | `Matrix.ext_iff` |
| `through_a_form` | reduction | A query on A is the same query on any operator equal to A. | `Structax.Closure.through_a_form` |

## `structax.rules.closure_sample`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `sample_congruent` | reduction | X y is a draw from N(0, X M Xᴴ) when y is a draw from N(0, M). | `Structax.Closure.sample_congruent` |
| `sample_diagonal_congruence` | reduction | X √D z samples X D Xᴴ when D is positive diagonal and z is standard normal. | `Structax.Separable.root_congruence` |
| `sample_from_root` | reduction | S z is a draw from N(0, A) when A = S Sᴴ and z is standard normal. | `Structax.SamplingLsq.sample_from_root` |
| `sample_sum` | reduction | Σᵢ √wᵢ yᵢ is a draw from N(0, Σᵢ wᵢ Aᵢ) when the yᵢ are independent draws from N(0, Aᵢ) and the weights are positive. | `Structax.Closure.sample_sum` |

## `structax.rules.closure_updates`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `determinant_lemma` | reduction | det(A + w X Y) = det(A) · det(I + w Y A⁻¹ X) for a low-rank update. | `Structax.Updates.matrix_determinant_lemma` |
| `logdet_lowrank_update` | reduction | For positive definite A, put G = Uᴴ A⁻¹ U. | `Structax.Updates.logdet_update` |
| `sample_inverse_whitened_update` | reduction | Replace the sampled inverse-base coordinates along the whitened update by an independent draw from the inverse of the small core. | `Structax.Updates.sample_whitened_inverse` |
| `sample_whitened_update` | reduction | Replace the sampled base coordinates along the whitened update by an independent draw from the small covariance. | `Structax.Updates.sample_whitened` |
| `solve_whitened_update` | reduction | Woodbury with the Hermitian core M = I + H C H, H² = Uᴴ A⁻¹ U diagonal. | `Structax.Updates.woodbury` |

## `structax.rules.condition`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `cond_diagonal` | reduction | A diagonal's condition number is its largest magnitude divided by its smallest. | `Structax.ConditionNumber.cond_diagonal` |
| `cond_hager_higham` | reduction | Estimate κ₁ from actions and adjoint solves, sharing the planner's saved factors. | `Structax.ConditionNumber.cond_lower_bound_one` |
| `cond_hager_higham_hermitian` | reduction | A Hermitian operator shares its forward and adjoint estimator actions. | `Structax.ConditionNumber.cond_lower_bound_one` |
| `cond_identity` | reduction | The identity has condition number one in every induced norm. | `Structax.ConditionNumber.cond_identity_eq_one` |
| `cond_kronecker` | reduction | Induced 1- and 2-norm condition numbers multiply across Kronecker factors. | `Structax.ConditionNumber.cond_kronecker_mul` |
| `cond_spectral` | reduction | The spectral condition number is the ratio of extreme singular values. | `Structax.ConditionNumber.cond_diagonal` |
| `cond_unitary` | reduction | A unitary operator has spectral condition number one. | `Structax.ConditionNumber.cond_unitary_eq_one` |

## `structax.rules.derivatives`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `apply_pullback` | derivative | For y = A b: b̄ = Aᴴ ȳ, and the operator's cotangent is the gradient of Re⟨ȳ, A b⟩. | `Structax.Derivatives.nested_apply` |
| `diagonal_pullback` | derivative | Pair each cotangent with its entry of dA at the query's offset. | `Structax.Derivatives.diag` |
| `eigvals_pullback` | derivative | dλᵢ = (X⁻¹ dA X)ᵢᵢ for A = X Λ X⁻¹, so the scalar is Re tr(X diag(conj(λ̄)) X⁻¹ A) with X held fixed. | `Structax.Derivatives.eigvals` |
| `least_squares_pullback` | derivative | For the minimum-norm solution x = A⁺ b: b̄ = A⁺ᴴ x̄, and the operator's cotangent is the gradient of the three-term formula of Golub and Pereyra, written as products and least-squares queries with A held fixed. | `Structax.Derivatives.lstsq` |
| `logabsdet_pullback` | derivative | d log \|det K\| = Re tr(K⁻¹ dK) for nonsingular real or complex K. | `Structax.Derivatives.slogdet` |
| `logdet_pullback` | derivative | d log det K = tr(K⁻¹ dK), so the scalar is ℓ̄ · Re tr(K₀⁻¹ K) with K₀ the operator at the current values, its factors held fixed. | `Structax.Derivatives.logdet` |
| `matrix_pullback` | derivative | Pair the incoming matrix cotangent with dA in the Frobenius inner product. | `Matrix.ext_iff` |
| `nested_trace_pullback` | derivative | Contract the composed entrywise variation of a trace containing an inverse or function. | `Structax.Derivatives.nested_trace` |
| `null_space_pullback` | derivative | For Q = I − A⁺ A, the cotangent pairs with dQ = −A⁺ dA Q − Q dAᴴ A⁺ᴴ. | `Structax.Derivatives.null_projector` |
| `pseudoinverse_pullback` | derivative | Transpose the least-squares variation of A⁺ b at constant rank or a resolved cutoff. | `Structax.Derivatives.lstsq` |
| `quad_pullback` | derivative | For q = bᴴ A b, with x = A b and z = Aᴴ b: b̄ = conj(q̄) x + q̄ z, and the scalar is Re(conj(q̄) bᴴ A b). | `Structax.Derivatives.quad` |
| `sample_pullback` | derivative | For x = S z, the scalar is Re⟨x̄, S z⟩ with z fixed by the key and S the factor with A = S Sᴴ that the plan chose, recomputed from A: the reparameterization gradient. | `Structax.Derivatives.sample` |
| `sketch_diagonal_pullback` | derivative | Pair the cotangent with diag dA estimated on the held leave-one-out sketches. | `Structax.Derivatives.diag` |
| `sketch_trace_pullback` | derivative | Pair the cotangent with tr dA estimated on the held sketch and probes. | `Structax.Derivatives.trace` |
| `slogdet_pullback` | derivative | d log \|det K\| = Re tr(K⁻¹ dK), and the phase turns by Im tr(K⁻¹ dK). | `Structax.Derivatives.slogdet` |
| `slq_quadrature_pullback` | derivative | The variation of finite log quadrature pairs the fixed probe factors with dK. | `Structax.Derivatives.log_gauss_quadrature` |
| `svdvals_pullback` | derivative | dσᵢ = Re(uᵢᴴ dA vᵢ), so the scalar is Re tr(V diag(σ̄) Uᴴ A) with U and V held fixed. | `Structax.Derivatives.svals` |
| `trace_pullback` | derivative | For t = tr A, the scalar is Re(t̄ tr A). | `Structax.Derivatives.trace` |
| `normal_function_chain` | reduction | A chain of scalar matrix functions maps the eigenvalues in one unitary basis. | `Structax.Derivatives.function_chain` |
| `trace_normal_product` | reduction | Contract a single matrix function in a cyclic product in its unitary eigenbasis. | `Structax.Derivatives.trace_function_product` |

## `structax.rules.factor_updates`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `updated_cholesky` | factorization | A saved root plus a Hermitian low-rank term has an updated root when every pivot holds. | `Structax.FactorUpdates.cholesky_update` |
| `updated_qr` | factorization | A saved thin QR plus a low-rank term has a thin QR obtained by Givens rotations. | `Structax.FactorUpdates.qr_update` |
| `banded_qr_lstsq` | reduction | An orthonormal basis times an invertible banded core is fitted by R⁻¹ Qᴴ b. | `Structax.FactorUpdates.banded_qr_lstsq` |
| `matrix_triangular` | reduction | Read a stored triangle, including its orientation and unit diagonal. | `Matrix.ext_iff` |

## `structax.rules.factorizations`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `cholesky` | factorization | A = L Lᴴ with L lower triangular. | `Structax.Dense.cholesky` |
| `eigh` | factorization | A = Q Λ Qᴴ with Q unitary and Λ real, reading the lower triangle only. | `Structax.Dense.eigh` |
| `form_matrix` | factorization | Any operator with an action equals the stored matrix of that action. | `Structax.Dense.form` |
| `form_working_matrix` | factorization | Form the matrix of the operator acting on vectors in its working precision. | `Structax.Dense.form` |
| `lq` | factorization | A = L Qᴴ with L lower triangular and Q of orthonormal columns, for a wide matrix of full row rank. | `Structax.Dense.lq` |
| `lu` | factorization | A = P L U with partial pivoting, for a square matrix. | `Structax.Dense.lu` |
| `merge_diagonals` | factorization | Sums, products and Kronecker products of diagonal matrices are diagonal. | `Structax.Closure.diagonal_algebra` |
| `multiply_entrywise` | factorization | The entrywise product of two stored matrices is the stored matrix of their entrywise products. | `Structax.Dense.hadamard` |
| `pencil` | factorization | A = X Xᴴ and B = X Λ Xᴴ with one invertible X and Λ real. | `Structax.Dense.pencil` |
| `qr` | factorization | A = Q R with Q of orthonormal columns and R upper triangular, for a tall matrix of full column rank. | `Structax.Dense.qr` |
| `root_block_diagonal` | factorization | A₁ ⊕ … ⊕ A_k = S Sᴴ with S = S₁ ⊕ … ⊕ S_k when each Aᵢ = Sᵢ Sᵢᴴ, since the direct sum is multiplicative and commutes with the adjoint. | `Structax.Closure.root_direct_sum` |
| `root_diagonal` | factorization | diag(d) = S Sᴴ with S = diag(√d), for finite d > 0. | `Structax.Diagonal.root` |
| `root_inverse` | factorization | A⁻¹ = S⁻ᴴ S⁻¹ when A = S Sᴴ with S square and invertible, so S⁻ᴴ is a root of A⁻¹: the root of A serves its inverse, with no factorization of A⁻¹. | `Structax.Closure.root_inverse` |
| `root_kron` | factorization | kron(A₁, …, A_k) = S Sᴴ with S = kron(S₁, …, S_k) when each Aᵢ = Sᵢ Sᵢᴴ, since the Kronecker product is multiplicative and commutes with the adjoint. | `Structax.Kron.root` |
| `separate_axes` | factorization | Σₜ wₜ ⊗ₐ Mₜₐ = (⊗ₐ Xₐ) (Σₜ wₜ ⊗ₐ Dₜₐ) (⊗ₐ Xₐ)ᴴ when the factors on each axis reduce jointly, Mₜₐ = Xₐ Dₜₐ Xₐᴴ. | `Structax.Separable.separate_axes` |
| `separate_eigen_axes` | factorization | Joint unitary bases give the eigenvalues of a sum of Kronecker products. | `Structax.Separable.separate_axes` |
| `separate_one_axis` | factorization | Σₜ wₜ Mₜ ⊗ Nₜ = (X ⊗ I) (⊕ᵢ Σₜ wₜ dₜᵢ Nₜ) (X ⊗ I)ᴴ when the factors on one axis reduce jointly, Mₜ = X Dₜ Xᴴ with Dₜ = diag(dₜ). | `Structax.Separable.separate_one_axis` |
| `separate_repeated` | factorization | Repeating members of a jointly diagonalized family keeps the same common basis. | `Structax.Separable.separate_repeated` |
| `separate_with_identity` | factorization | A unitary eigenbasis also diagonalizes scalar identities and repeats of its operator. | `Structax.Dense.pencil` |
| `svd` | factorization | A = U Σ Vᴴ with U and V of orthonormal columns and Σ diagonal, nonnegative and decreasing, for a matrix of any shape and rank. | `Structax.Dense.svd` |
| `root_stored_gram` | reduction | Pad a thin Gram factor, or compress a wide factor using the QR of its adjoint. | `Structax.SelectionLowRank.root_read` |

## `structax.rules.facts`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `circulant_normal` | fact | A circulant is normal: the Fourier transform diagonalizes it. | `Structax.Structured.circulant_normal` |
| `diagonal_normal` | fact | A diagonal matrix is normal. | `Structax.Spectral.diagonal_normal` |
| `factored_hermitian` | fact | A factored operator is hermitian when its original is. | `Structax.Algebra.factored_properties` |
| `factored_invertible` | fact | A factored operator is invertible when its original is. | `Structax.Algebra.factored_properties` |
| `factored_positive_definite` | fact | A factored operator is positive definite when its original is. | `Structax.Algebra.factored_properties` |
| `factored_positive_semidefinite` | fact | A factored operator is positive semidefinite when its original is. | `Structax.Algebra.factored_properties` |
| `fourier_properties` | fact | The discrete Fourier transform is unitary and symmetric. | `Structax.Structured.fourier_unitary_symmetric` |
| `full_column_rank_stack` | fact | A stack of blocks is full column rank when its blocks are. | `Structax.Structured.stack_property` |
| `full_row_rank_stack` | fact | A stack of blocks is full row rank when its blocks are. | `Structax.Structured.stack_property` |
| `gram_is_positive_semidefinite` | fact | X Xᴴ is positive semidefinite. | `Structax.Algebra.mul_conjTranspose_posSemidef` |
| `hermitian_congruence` | fact | X A Xᴴ is Hermitian when A is. | `Structax.Algebra.hermitian_congruence` |
| `hermitian_stack` | fact | A stack of blocks is hermitian when its blocks are. | `Structax.Structured.stack_property` |
| `hermitian_sum` | fact | A real combination of Hermitian operators is Hermitian. | `Structax.Algebra.hermitian_sum` |
| `hermitian_through_products` | fact | A ⊗ B and A ⊕ B are hermitian when A and B are. | `Structax.Algebra.hermitian_through_products` |
| `identity_is_positive_definite` | fact | The identity is positive definite and unitary. | `Structax.Algebra.identity_properties` |
| `implicit_toeplitz_hermitian` | fact | A real Toeplitz matrix given without a row mirrors its column above the diagonal, so it is symmetric and Hermitian. | `Structax.Structured.toeplitz_hermitian` |
| `inverse_is_positive_definite` | fact | A⁻¹ is positive definite when A is. | `Structax.Algebra.inverse_posDef` |
| `invertible_product` | fact | A product of square invertible matrices is invertible. | `Structax.Algebra.invertible_mul` |
| `invertible_stack` | fact | A stack of blocks is invertible when its blocks are. | `Structax.Structured.stack_property` |
| `invertible_through_products` | fact | A ⊗ B and A ⊕ B are invertible when A and B are. | `Structax.Algebra.invertible_through_products` |
| `isometry_stack` | fact | A stack of blocks is isometry when its blocks are. | `Structax.Structured.stack_property` |
| `normal_function` | fact | A function of a normal matrix is normal in the same unitary basis. | `Structax.Functions.normal` |
| `normal_stack` | fact | A stack of blocks is normal when its blocks are. | `Structax.Structured.stack_property` |
| `normal_through_products` | fact | A ⊗ B and A ⊕ B are normal when A and B are. | `Structax.Algebra.normal_through_products` |
| `orthonormal_is_isometry` | fact | A matrix with orthonormal columns is an isometry. | `Structax.Algebra.orthonormal_isometry` |
| `positive_definite_function` | fact | Real powers and square roots preserve a strictly positive spectrum. | `Structax.Algebra.positive_function` |
| `positive_definite_stack` | fact | A stack of blocks is positive definite when its blocks are. | `Structax.Structured.stack_property` |
| `positive_definite_sum` | fact | A sum with positive weights is positive definite when every term is positive semidefinite and at least one is positive definite. | `Structax.Algebra.posDef_weighted_sum` |
| `positive_definite_through_products` | fact | A ⊗ B and A ⊕ B are positive definite when A and B are. | `Structax.Algebra.positive_definite_through_products` |
| `positive_hermitian_function` | fact | Exponential and hyperbolic cosine are strictly positive on the real spectrum. | `Structax.Algebra.positive_function` |
| `positive_semidefinite_congruence` | fact | X D Xᴴ is positive semidefinite when D is. | `Structax.Algebra.posSemidef_congruence` |
| `positive_semidefinite_sqrt` | fact | Square roots preserve a nonnegative spectrum. | `Structax.Algebra.nonnegative_function` |
| `positive_semidefinite_stack` | fact | A stack of blocks is positive semidefinite when its blocks are. | `Structax.Structured.stack_property` |
| `positive_semidefinite_sum` | fact | A sum with positive weights is positive semidefinite when every term is. | `Structax.Algebra.posSemidef_weighted_sum` |
| `positive_semidefinite_through_products` | fact | A ⊗ B and A ⊕ B are positive semidefinite when A and B are. | `Structax.Algebra.positive_semidefinite_through_products` |
| `real_diagonal_hermitian` | fact | A real diagonal matrix is Hermitian. | `Structax.Spectral.diagonal_hermitian` |
| `sine_properties` | fact | The discrete sine transform DST-I is real, orthogonal and symmetric, so it is unitary and Hermitian. | `Structax.Structured.sine_unitary_symmetric` |
| `symmetric_stack` | fact | A stack of blocks is symmetric when its blocks are. | `Structax.Structured.stack_property` |
| `unitary_leaf` | fact | A square matrix with orthonormal columns, and every permutation, is unitary. | `Structax.Algebra.unitary_of_orthonormal_square` |
| `unitary_product` | fact | A product of unitary matrices is unitary. | `Structax.Algebra.unitary_mul` |
| `unitary_stack` | fact | A stack of blocks is unitary when its blocks are. | `Structax.Structured.stack_property` |
| `unitary_through_products` | fact | A ⊗ B and A ⊕ B are unitary when A and B are. | `Structax.Algebra.unitary_through_products` |

## `structax.rules.identities`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `eliminate_block` | rewrite | [[A, B], [C, D]] = [[I, 0], [C A⁻¹, I]] (A ⊕ (D − C A⁻¹ B)) [[I, A⁻¹ B], [0, I]], and the same with the roles of A and D exchanged. | `Structax.Updates.block_ldu` |
| `factor_out_kronecker` | rewrite | A ⊗ B + A ⊗ C = A ⊗ (B + C), on any axis, for any two terms that agree on the other axes. | `Structax.Algebra.kron_add` |
| `factor_out_product` | rewrite | A B + A C = A (B + C) and B A + C A = (B + C) A, for any two terms that share a leading or trailing factor. | `Structax.Algebra.mul_add` |
| `invert_unit_block` | rewrite | [[I, 0], [C, I]]⁻¹ = [[I, 0], [−C, I]], and likewise for the upper form. | `Structax.Updates.inv_unit_block` |
| `multiply_kronecker` | rewrite | (A ⊗ B)(C ⊗ D) = (A C) ⊗ (B D), for neighbouring factors over the same axes. | `Structax.Algebra.kron_mul_kron` |
| `partition_block` | rewrite | Partition the first block row and column from a larger square block grid. | `Structax.Updates.partition_block` |
| `sum_of_inverses` | rewrite | Move both inverses outside a two-term sum, leaving a sum of their operands. | `Structax.Algebra.sum_of_inverses` |
| `woodbury` | rewrite | For A + w X Y, the inverse is A⁻¹ − w A⁻¹ X (I + w Y A⁻¹ X)⁻¹ Y A⁻¹. | `Structax.Updates.woodbury` |

## `structax.rules.kron_block`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `kron_diagonal_to_stack` | factorization | A diagonal Kronecker axis gives one block per coordinate on that axis. | `Structax.KronBlock.diagonal_kron_blockwise` |
| `diagonal_inverse_kron_multi` | reduction | Extract inverse entries one column at a time with linear workspace. | `Structax.KronMulti.inverse_diagonal` |
| `diagonal_inverse_kron_sum` | reduction | Mix shifted inverse diagonals by squared unitary eigenvector magnitudes. | `Structax.KronMulti.unitary_block_diagonal` |
| `eigvals_kron_multi` | reduction | The outer sum or product of the scalar Schur diagonals is the spectrum. | `Structax.KronMulti.spectrum` |
| `logdet_kron_multi` | reduction | Read a positive-definite tensor determinant from the Schur diagonal. | `Structax.KronMulti.spectrum` |
| `query_kron_blocks` | reduction | A permutation preserves determinants and moves the samples and diagonal entries of the direct sum back to the original order. | `Structax.KronBlock.permute_kron_diagonal_blockwise` |
| `slogdet_kron_multi` | reduction | Multiply phases and add log magnitudes of the tensor Schur pivots. | `Structax.KronMulti.spectrum` |
| `solve_kron_multi` | reduction | Schur reduction and tensor back substitution for shifted sums and products. | `Structax.KronMulti.solve` |
| `trace_inverse_kron_sum` | reduction | Unitary similarity preserves the sum of the shifted block inverse traces. | `Structax.KronMulti.unitary_block_trace` |
| `distribute_kron_lowrank_over_diagonal` | rewrite | Distribute one axis into a diagonal Kronecker term and explicit low-rank products. | `Structax.KronBlock.split_axis_lowrank` |

## `structax.rules.kronecker_exponential`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `kronecker_exponential_diagonal_pullback` | derivative | Transpose the tensor exponential product rule for a trace or diagonal. | `Structax.KronMulti.exponential` |
| `kronecker_exponential_pullback` | derivative | Transpose the product rule using the saved exponential factors. | `Structax.KronMulti.exponential` |
| `kronecker_exponential_trace_pullback` | derivative | Transpose the tensor exponential product rule for a trace or diagonal. | `Structax.KronMulti.exponential` |
| `exponential_kron_residual` | reduction | Check the original axis exponentials independently of the saved Schur forms. | `Structax.KronMulti.exponential` |
| `exponential_kronecker_sum` | reduction | The exponential of independent Kronecker-axis terms factors across the axes. | `Structax.KronMulti.exponential` |
| `query_exponential_kron_multi` | reduction | Read tensor exponential entries or solve using the negative exponent. | `Structax.KronMulti.exponential` |
| `kronecker_exponential_diagonal_tangent` | tangent | Contract the tensor exponential product rule with the requested entries. | `Structax.KronMulti.exponential` |
| `kronecker_exponential_tangent` | tangent | Differentiate each exponential on its own axis and apply the product rule. | `Structax.KronMulti.exponential` |
| `kronecker_exponential_trace_tangent` | tangent | Contract the tensor exponential product rule with the requested entries. | `Structax.KronMulti.exponential` |

## `structax.rules.least_squares`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `isometric_stack_global` | factorization | Expose each mapped singular basis to global cutoffs and their residual check. | `Structax.KronMulti.isometric_stack` |
| `lstsq_coupled_qr` | reduction | For [A B] with local columns B, solve the orthogonal remainder for x and then recover each local y by triangular substitution. | `Structax.SamplingLsq.coupled_qr` |
| `lstsq_global_tensor` | reduction | Apply one cutoff to the complete product or union of singular values. | `Structax.KronMulti.global_cutoff` |
| `lstsq_stack` | reduction | Keep the mapped full-rank solve when no truncation or global rank is requested. | `Structax.SamplingLsq.lstsq_stack` |
| `lstsq_stack_global` | reduction | Use one global singular-value threshold across every block of a stack. | `Structax.KronMulti.global_cutoff` |

## `structax.rules.lowrank`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `qr_root_pullback` | derivative | Differentiate S Sᴴ = A in its triangular gauge, using the original covariance. | `Structax.SelectionLowRank.root_differential` |
| `root_pullback` | derivative | Differentiate the explicitly chosen covariance factor, keeping its gauge. | `Structax.SelectionLowRank.root_differential` |
| `concat_lowrank` | factorization | Concatenate low-rank factors and place their weighted cores on a block diagonal. | `Structax.SelectionLowRank.concat_lowrank` |
| `contract_psd_diagonal` | factorization | B diag(w) Bᴴ = (B diag(√w)) (B diag(√w))ᴴ for w ≥ 0, including zeros. | `Structax.SelectionLowRank.psd_diagonal` |
| `qr_lowrank_root` | factorization | QR of [√C Uᴴ; √D] gives A = Rᴴ R without forming the updated Gram matrix. | `Structax.SelectionLowRank.qr_root` |
| `svd_concatenated_lowrank` | factorization | The concatenated low-rank factors supply a shared thin singular-value form. | `Structax.SelectionLowRank.thin_svd` |
| `thin_lowrank_svd` | factorization | Thin QR of the two factors and SVD of their small core give U Σ Vᴴ. | `Structax.SelectionLowRank.thin_svd` |
| `diagonal_shifted_thin_inverse` | reduction | Contract the squared thin eigenvectors; preserve offset diagonal semantics. | `Structax.PushThrough.shifted_inverse_diagonal` |
| `logdet_shifted_thin` | reduction | The complement contributes (n-r) log sigma without constructing a basis. | `Structax.PushThrough.shifted_logdet` |
| `lstsq_ridge` | reduction | A vertical diagonal penalty contributes Dᴴ D to the normal equations. | `Structax.SelectionLowRank.ridge_normal` |
| `lstsq_right_diagonal` | reduction | For a full-column-rank A and invertible D, (A D)⁺ b = D⁻¹ A⁺ b. | `Structax.SelectionLowRank.scaled_lstsq` |
| `root_from_form` | reduction | Read the square factor of A = S Sᴴ. | `Structax.SelectionLowRank.root_read` |
| `root_qr` | reduction | Explicit QRCholesky selects the stacked-root QR factorization. | `Structax.SelectionLowRank.root_read` |
| `sample_psd_contraction` | reduction | A checked PSD diagonal contraction samples through its safely scaled thin factor. | `Structax.SelectionLowRank.psd_diagonal` |
| `sample_psd_diagonal` | reduction | A PSD diagonal samples with a safe square root, including exact zero variances. | `Structax.SelectionLowRank.psd_diagonal` |
| `sample_shifted_thin` | reduction | Apply the principal root to one ambient standard normal draw in O(nr). | `Structax.PushThrough.shifted_root` |
| `solve_shifted_thin` | reduction | Invert the shifted eigenvalues and the scalar orthogonal complement. | `Structax.PushThrough.shifted_inverse` |
| `qr_root_tangent` | tangent | dS = S Φ(S⁻¹ dA S⁻ᴴ), so a zero central weight still contributes its exact dA. | `Structax.SelectionLowRank.root_differential` |
| `root_tangent` | tangent | Differentiate the chosen square-root factorization in forward mode. | `Structax.SelectionLowRank.root_differential` |

## `structax.rules.lowrank_complement`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `lowrank_complement_diagonal_pullback` | derivative | Send the negated diagonal cotangent to the inverse. | `Structax.AlgebraExtra.lowrank_inverse_complement` |
| `lowrank_complement_pullback` | derivative | Pair dA with the two inverse actions, using the complement for the RHS. | `Structax.AlgebraExtra.lowrank_inverse_complement` |
| `apply_push_through` | reduction | (A + U C Uᴴ)⁻¹ U b = A⁻¹ U (I + C Uᴴ A⁻¹ U)⁻¹ b. | `Structax.PushThrough.inverse_update` |
| `lowrank_inverse_complement` | rewrite | I − (I + V Vᴴ)⁻¹ = V (I + Vᴴ V)⁻¹ Vᴴ, using the smaller inverse. | `Structax.AlgebraExtra.lowrank_inverse_complement` |
| `lowrank_complement_diagonal_tangent` | tangent | The identity contributes zero to the diagonal tangent. | `Structax.AlgebraExtra.lowrank_inverse_complement` |
| `lowrank_complement_tangent` | tangent | d(C b) = C db + A⁻¹ dA A⁻¹ b, where C = I − A⁻¹. | `Structax.AlgebraExtra.lowrank_inverse_complement` |

## `structax.rules.named`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `conjugate_gradients` | reduction | A⁻¹ b by preconditioned conjugate gradients. | `Structax.Krylov.conjugate_gradients` |
| `diagonal_hutchinson` | reduction | A[i, j] = E[z̄[j] (A z)[i]] for independent random signs. | `Structax.Estimators.diagonal_hutchinson` |
| `diagonal_xdiag` | reduction | Estimate diag A from exchangeable leave-one-out range projectors. | `Structax.Estimators.control_variate` |
| `generalized_minimal_residual` | reduction | A⁻¹ b by restarted GMRES, preconditioned on the right. | `Structax.Krylov.generalized_minimal_residual` |
| `lanczos_eigenvalues` | reduction | The k extreme eigenvalues of a Hermitian operator by Lanczos iteration from a starting vector drawn with the query's key. | `Structax.Spectral.lanczos_eigenpairs` |
| `lanczos_singular_values` | reduction | The k largest singular values of A, as the square roots of the eigenvalues of Aᴴ A found by Lanczos iteration. | `Structax.Spectral.eigvals_gram` |
| `least_squares_minimal_residual` | reduction | The minimum-norm least-squares solution by LSMR, from products with A and Aᴴ. | `Structax.KrylovSolvers.right_preconditioned_lsmr_normal` |
| `lobpcg_eigenvalues` | reduction | The k extreme eigenvalues of a Hermitian operator by LOBPCG. | `Structax.Spectral.lobpcg_eigenpairs` |
| `logdet_slq` | reduction | log det A = tr log A = E[zᴴ log(A) z], and zᴴ log(A) z ≈ ‖z‖² Σ wᵢ log θᵢ, the Gauss quadrature from `steps` Lanczos steps started at z. | `Structax.Spectral.logdet_slq` |
| `randomized_singular_values` | reduction | Estimate the leading singular values by factoring the operator's projection. | `Structax.Dense.svd` |
| `shared_krylov` | reduction | Batch coefficient actions across independent Krylov columns. | `Structax.Krylov.shared_action` |
| `shared_shifted_gmres` | reduction | Share an unrestarted Arnoldi basis when every requested budget fits the restart. | `Structax.KrylovSolvers.shifted_operator_identity` |
| `solve_bicgstab` | reduction | Solve a nonsymmetric linear system by preconditioned BiCGSTAB iteration. | `Structax.KrylovSolvers.bicgstab_exact_solution` |
| `solve_block_cg` | reduction | Solve multiple positive-definite right-hand sides jointly by block CG. | `Structax.KrylovSolvers.block_cg_residual` |
| `solve_block_gmres` | reduction | Solve multiple general right-hand sides jointly by restarted block GMRES. | `Structax.KrylovSolvers.block_gmres_residual` |
| `solve_chebyshev` | reduction | Solve a positive-definite system with a Chebyshev polynomial iteration on [low, high]. | `Structax.KrylovSolvers.chebyshev_residual_identity` |
| `solve_flexible_cg` | reduction | Solve a positive-definite system with truncated-orthogonalization flexible CG. | `Structax.KrylovSolvers.flexible_cg_residual` |
| `solve_flexible_gmres` | reduction | Solve a general linear system with right-preconditioned flexible GMRES. | `Structax.KrylovSolvers.flexible_gmres_residual` |
| `solve_minres` | reduction | A⁻¹ b by MINRES with a positive definite preconditioner and a true residual check. | `Structax.Krylov.minres_rotation` |
| `trace_hutchinson` | reduction | tr A = E[zᴴ A z] for z of independent random signs, estimated by the mean over the probes. | `Structax.Estimators.trace_hutchinson` |
| `trace_hutchpp` | reduction | tr A = tr(Qᴴ A Q) + tr((I − Q Qᴴ) A (I − Q Qᴴ)) for Q an orthonormal basis of the range of A S, with S a third of the probes; the first term is exact and the second is Hutchinson's estimate from another third. | `Structax.Estimators.control_variate` |
| `trace_xtrace` | reduction | Estimate tr A from exchangeable leave-one-out range projectors. | `Structax.Estimators.projected_trace` |

## `structax.rules.network_rewrites`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `circulant_diagonalization` | network_rewrite | The Fourier basis diagonalizes a circulant matrix. | `Structax.Structured.circulant` |
| `diagonal_wire_fusion` | network_rewrite | A wire connecting matching boundaries represents a diagonal map. | `Structax.Hypergraph.weighted_spider_fuse` |
| `inverse_product_cancellation` | network_rewrite | Cancel inverse factors while retaining their validity checks. | `Structax.InverseCancellation.cancel_inverse_product` |
| `kronecker_factorization` | network_rewrite | Independent tensor components form a Kronecker product. | `Structax.Hypergraph.monoidal_interchange` |
| `query_lowering` | network_rewrite | Reuse a factorization across solves and determinant queries. | `Structax.Closure.inv_diagonal` |
| `shared_basis_congruence` | network_rewrite | Combine maps expressed in a common isometric basis. | `Structax.Algebra.hermitian_congruence` |
| `sylvester_schur` | network_rewrite | Reduce a Kronecker sum in the Schur bases of its factors. | `Structax.Schur.solve_sylvester_schur` |
| `tucker_action` | network_rewrite | Apply a tensor product in the smaller coordinates of the Tucker core. | `Structax.TensorOps.tucker_mode_product` |
| `wire_gram` | network_rewrite | Contract a star and its adjoint in rank coordinates. | `Structax.TensorOps.cp_gram` |
| `wire_variance` | network_rewrite | Compute a weighted Gram diagonal from the squared star factors. | `Structax.PushThrough.khatri_rao_diagonal` |
| `woodbury_inverse` | network_rewrite | Solve a low-rank update through its smaller capacitance matrix. | `Structax.Updates.woodbury` |

## `structax.rules.norms`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `norm_pullback` | derivative | d‖A‖F = Re tr((A/‖A‖F)ᴴ dA), with no differentiation of a factorization. | `Structax.SelectionLowRank.frobenius_differential` |
| `spectral_norm_pullback` | derivative | Use the analytic derivative of the leading, separated singular value. | `Structax.Derivatives.svals` |
| `norm_blocks` | reduction | Disjoint blocks contribute disjoint entries to the Frobenius sum of squares. | `Structax.SelectionLowRank.frobenius_blocks` |
| `norm_fallback` | reduction | Form a matrix within Limits.form, then compute its norm with safe scaling. | `Structax.SelectionLowRank.frobenius_entries` |
| `norm_isometry` | reduction | The Frobenius norm of a selection is √k and that of a unitary is √n. | `Structax.SelectionLowRank.frobenius_isometry` |
| `norm_kronecker` | reduction | Frobenius norms multiply over a Kronecker product, with binary rescaling. | `Structax.SelectionLowRank.frobenius_kron` |
| `norm_scaled` | reduction | The norm of w A is \|w\| times the norm of A. | `Structax.SelectionLowRank.frobenius_scale` |
| `norm_singular` | reduction | Isometric factors preserve the Frobenius norm; the largest singular value is the 2-norm. | `Structax.SelectionLowRank.frobenius_singular` |
| `norm_spectral` | reduction | The spectral norm is the largest singular value, zero for an empty operator. | `Structax.SelectionLowRank.frobenius_singular` |
| `norm_stored` | reduction | The Frobenius norm sums the squared magnitudes of actual entries with multiplicity. | `Structax.SelectionLowRank.frobenius_entries` |
| `norm_tangent` | tangent | The Frobenius tangent pairs the normalized original operator with its variation. | `Structax.SelectionLowRank.frobenius_differential` |
| `spectral_norm_tangent` | tangent | The spectral tangent uses only the leading singular direction and its gap. | `Structax.Derivatives.svals` |

## `structax.rules.periodic_circulant`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `blockwise_periodic_gram` | factorization | Group modes congruent modulo m into rank-one updates on d frequencies. | `Structax.AlgebraExtra.periodic_fourier_blocks` |
| `slogdet_periodic_gram` | reduction | The signed determinant is the product of the independent blocks' determinants. | `Structax.AlgebraExtra.periodic_fourier_blocks` |
| `subsample_circulant` | rewrite | Picking the same cyclic phase on both sides retains every dth column entry. | `Structax.AlgebraExtra.subsample_circulant` |

## `structax.rules.polar_wy`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `polar_pullback` | derivative | Transpose the polar variation with the singular bases and values fixed. | `Structax.PolarWY.sylvester` |
| `singular_map_entries_pullback` | derivative | Transpose the contraction of the singular-value differential in the real pairing. | `Structax.PolarSVD.loewner_blocks` |
| `singular_map_norm_pullback` | derivative | Transpose the contraction of the singular-value differential in the real pairing. | `Structax.PolarSVD.loewner_blocks` |
| `singular_map_pullback` | derivative | Transpose the real-linear singular-value differential with held bases. | `Structax.PolarSVD.loewner_blocks` |
| `singular_map_quad_pullback` | derivative | Transpose the contraction of the singular-value differential in the real pairing. | `Structax.PolarSVD.loewner_blocks` |
| `singular_map_spectral_norm_pullback` | derivative | Transpose the contraction of the singular-value differential in the real pairing. | `Structax.PolarSVD.loewner_blocks` |
| `singular_map_trace_pullback` | derivative | Transpose the contraction of the singular-value differential in the real pairing. | `Structax.PolarSVD.loewner_blocks` |
| `square_polar_unitary` | fact | A full square polar factor of an invertible map is unitary. | `Structax.PolarSVD.square_unitary` |
| `tall_polar_isometry` | fact | A full tall polar factor of a full-column-rank map has orthonormal columns. | `Structax.PolarSVD.compact_polar` |
| `cross_columns` | factorization | Multiply two packed panels as Vᴴ U. | `Structax.PolarWY.panel_cross` |
| `pack_columns` | factorization | Form a row of stored column blocks by concatenating its weighted columns. | `Structax.PolarWY.panel_entries` |
| `apply_compact_wy` | reduction | Apply I − U T Vᴴ with T the inverse of I + strictUpper(Vᴴ U). | `Structax.PolarWY.wy_append` |
| `apply_polar` | reduction | Apply the thin polar factor U Vᴴ of X without forming its Gram matrix. | `Structax.PolarWY.polar` |
| `apply_singular_map` | reduction | Scale paired singular coordinates, including only resolved retained modes. | `Structax.PolarSVD.singular_function` |
| `diagonal_singular_map` | reduction | Map the magnitudes of diagonal entries while retaining their complex phases. | `Structax.PolarSVD.singular_function` |
| `entries_singular_map` | reduction | Gather the requested basis rows and contract their singular coordinates. | `Structax.Protocols.entries_product` |
| `norm_singular_map` | reduction | Unitary invariance reduces both norms to the mapped singular values. | `Structax.SelectionLowRank.frobenius_singular` |
| `quad_singular_map` | reduction | Contract bᴴ U diag(f(s)) Vᴴ b in the paired bases. | `Matrix.dotProduct_mulVec` |
| `residual_singular_map` | reduction | Evaluate the defining singular map on the candidate solution. | `Structax.PolarSVD.singular_function` |
| `trace_singular_map` | reduction | Contract paired columns to read the trace in singular coordinates. | `Structax.PolarSVD.singular_function` |
| `trace_sqrt_gram` | reduction | The trace of the square root of a Gram matrix is the sum of the singular values. | `Structax.PolarWY.trace_sqrt_gram` |
| `polar_tangent` | tangent | Solve the polar Sylvester equation in the held singular bases. | `Structax.PolarWY.sylvester` |
| `singular_map_entries_tangent` | tangent | Contract the singular-value differential with the requested scalar or entry functional. | `Structax.PolarSVD.loewner_blocks` |
| `singular_map_norm_tangent` | tangent | Contract the singular-value differential with the requested scalar or entry functional. | `Structax.PolarSVD.loewner_blocks` |
| `singular_map_quad_tangent` | tangent | Contract the singular-value differential with the requested scalar or entry functional. | `Structax.PolarSVD.loewner_blocks` |
| `singular_map_spectral_norm_tangent` | tangent | Contract the singular-value differential with the requested scalar or entry functional. | `Structax.PolarSVD.loewner_blocks` |
| `singular_map_tangent` | tangent | Differentiate the scalar images and paired singular subspaces. | `Structax.PolarSVD.loewner_blocks` |
| `singular_map_trace_tangent` | tangent | Contract the singular-value differential with the requested scalar or entry functional. | `Structax.PolarSVD.loewner_blocks` |

## `structax.rules.protocols`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `entries_pullback` | derivative | Repeated coordinates add cotangents; inverse variations reuse saved forms. | `Structax.Protocols.entries_pairing` |
| `entries_apply` | reduction | Apply one selected basis vector per entry; resource limits still apply. | `Structax.Protocols.entries_apply` |
| `entries_blocks` | reduction | Read diagonal blocks, padding off-block entries with zero. | `Structax.Protocols.entries_blocks` |
| `entries_hadamard` | reduction | Entry extraction commutes with entrywise multiplication. | `Structax.Protocols.entries_hadamard` |
| `entries_kronecker` | reduction | Mixed-radix coordinates turn Kronecker entries into factor entries. | `Structax.Protocols.entries_kronecker` |
| `entries_product` | reduction | Contract selected rows and columns at the narrowest internal dimension. | `Structax.Protocols.entries_product` |
| `entries_stored` | reduction | Read stored coordinates, accounting for orientation and finite support. | `Structax.Protocols.entries_stored` |
| `entries_sum` | reduction | Entry extraction commutes with weighted addition. | `Structax.Protocols.entries_sum` |
| `inertia_blocks` | reduction | A direct sum concatenates spectra and adds their sign counts. | `Structax.Protocols.inertia_blocks` |
| `inertia_congruence` | reduction | An invertible congruence preserves inertia (Sylvester's law). | `Structax.Protocols.inertia_congruence` |
| `inertia_diagonal` | reduction | Diagonal signs are eigenvalue signs; check finite real diagonal entries. | `Structax.Protocols.inertia_diagonal` |
| `inertia_kronecker` | reduction | Eigenvalue products multiply equal-sign and opposite-sign counts. | `Structax.Protocols.inertia_kronecker` |
| `inertia_positive` | reduction | A positive sum of PSD terms with a PD term has only positive eigenvalues. | `Structax.Protocols.inertia_positive` |
| `inertia_scale` | reduction | A real nonzero scale preserves or reverses signs, and zero annihilates. | `Structax.Protocols.inertia_scale` |
| `inertia_spectral` | reduction | Count a Hermitian spectrum, using structured eigenforms or budgeted eigh. | `Structax.Protocols.inertia_spectral` |
| `entries_tangent` | tangent | Differentiate the requested entries with their integer coordinates fixed. | `Structax.Protocols.entries_pairing` |

## `structax.rules.randnla`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `trace_log_slq_pullback` | derivative | Differentiate the same fixed-key log quadrature through the operand. | `Structax.Derivatives.log_gauss_quadrature` |
| `shared_lanczos` | reduction | Reuse one Lanczos projection for log determinant variants with the same key. | `Structax.Spectral.logdet_slq` |
| `shared_probes` | reduction | Share the probe block and its image, retaining each query’s diagnostics. | `Structax.RandNLA.shared_probe_linearity` |
| `trace_log_slq` | reduction | Estimate tr(log A) with the same quadrature as logdet(A). | `Structax.Spectral.logdet_slq` |
| `trace_log_slq_tangent` | tangent | Forward variation of the same fixed-key log quadrature. | `Structax.Derivatives.log_gauss_quadrature` |

## `structax.rules.sampling`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `sample_precision` | reduction | If b has covariance P, then x = P⁻¹ b has covariance P⁻¹ for positive definite P. | `Structax.SamplingLsq.perturb_and_map` |

## `structax.rules.schur`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `hessenberg_factorization` | factorization | A = Q H Qᴴ by Householder reduction, with Q unitary. | `Structax.Schur.hessenberg` |
| `schur_factorization` | factorization | A = Q T Qᴴ by Schur decomposition, with Q unitary. | `Structax.Schur.schur` |
| `stein_schur_form` | factorization | Keep both Kronecker factors in the same Schur basis for further solves. | `Structax.Schur.stein_coefficient_schur` |
| `triangular_schur` | factorization | Use complex Schur so real conjugate eigenvalue pairs have scalar pivots. | `Structax.Schur.schur` |
| `eigvals_from_schur` | reduction | Read the complex Schur pivots, ordered by magnitude with deterministic ties. | `Structax.SoundnessExtra.eigvals_from_schur` |
| `logdet_one_sided_schur` | reduction | A positive definite coefficient has the log magnitude of its determinant. | `Structax.OneSidedSchur.determinant` |
| `slogdet_one_sided_schur` | reduction | Multiply phases and add log magnitudes of the structured diagonal blocks. | `Structax.OneSidedSchur.determinant` |
| `solve_one_sided_schur` | reduction | Triangular substitution on one Schur axis, with recursive structured solves. | `Structax.OneSidedSchur.solve` |
| `solve_stein_schur` | reduction | Reduce the row-major Stein equation to one Schur basis. | `Structax.Schur.solve_stein_schur` |
| `solve_sylvester_hessenberg_schur` | reduction | Hessenberg–Schur on either choice of Hessenberg axis of a Kronecker sum. | `Structax.Schur.solve_sylvester_hessenberg_schur` |
| `solve_sylvester_schur` | reduction | Bartels–Stewart on the Schur forms of both axes of a Kronecker sum. | `Structax.Schur.solve_sylvester_schur` |

## `structax.rules.selection`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `select_contiguous` | factorization | A contiguous principal submatrix retains its bands or displacement generators. | `Structax.SelectionLowRank.slice_entries` |
| `select_diagonal` | factorization | Distinct principal selection of a diagonal is the selected diagonal. | `Structax.SelectionLowRank.select_diagonal` |
| `select_lowrank` | factorization | R U C Vᴴ Sᴴ = (R U) C (S V)ᴴ; only thin selected factors are stored. | `Structax.SelectionLowRank.select_lowrank` |
| `selected_dense_form` | factorization | Store only selected rows/columns; a Kronecker slice reads factor entries. | `Structax.AxisPerm.select_dense` |
| `apply_sliced_kronecker` | reduction | Contract only selected Kronecker entries, with one row of workspace. | `Structax.AxisPerm.select_kronecker` |
| `entries_selected` | reduction | Map requested entries through checked selections before reading the source. | `Structax.AxisPerm.select_entries` |
| `query_selected_dense` | reduction | Use a selected dense form without applying the unsliced source. | `Structax.AxisPerm.select_dense` |
| `query_selected_diagonal` | reduction | Move diagonal scaling into selection space, including repeated picks. | `Structax.AxisPerm.select_diagonal_sides` |
| `query_selected_leaf` | reduction | Queries on a contiguous submatrix use the extracted structured leaf. | `Structax.SelectionLowRank.slice_entries` |
| `query_selected_stored` | reduction | Gather stored rows and columns before applying dense or thin low-rank factors. | `Structax.AxisPerm.select_dense` |
| `select_distributes` | rewrite | Selection distributes over weighted sums on either side. | `Structax.SelectionLowRank.select_distributes` |

## `structax.rules.shifted_spectral`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `shifted_solve_pullback` | derivative | Solve the adjoint shifted system and transpose the residual variation. | `Structax.SpectralExtra.shifted_variation` |
| `cosine_isometry` | fact | The normalized cosine transform preserves the inner product. | `Structax.SpectralExtra.cosine_isometry` |
| `reflective_is_hermitian` | fact | The real reflective stencil is symmetric. | `Structax.SpectralExtra.reflective_diagonalization` |
| `diagonalize_reflective` | factorization | The cosine eigenvalues are c + 2b − 4b sin²(kπ/(2n)). | `Structax.SpectralExtra.reflective_diagonalization` |
| `diagonalize_reflectives` | factorization | Reflective stencils of one order and scalar identities share the cosine basis. | `Structax.SpectralExtra.reflective_diagonalization` |
| `det_poly_constant` | reduction | The constant term is one, and the empty determinant is one. | `Structax.SpectralExtra.det_poly_constant` |
| `det_poly_diagonal` | reduction | Multiply the linear factors of a diagonal determinant polynomial. | `Structax.SpectralExtra.det_poly_spectrum` |
| `det_poly_direct_sum` | reduction | Multiply the determinant polynomials of the square blocks, truncating the product. | `Structax.SpectralExtra.det_poly_blocks` |
| `det_poly_hermitian` | reduction | Multiply 1 + tλ over the Hermitian spectrum. | `Structax.SpectralExtra.det_poly_spectrum` |
| `det_poly_schur` | reduction | Multiply the linear and quadratic factors of a Schur determinant polynomial. | `Structax.SpectralExtra.det_poly_similarity` |
| `det_poly_stack` | reduction | Multiply the determinant polynomials of a stack of identically shaped blocks. | `Structax.SpectralExtra.det_poly_blocks` |
| `det_poly_thin_gram` | reduction | A thin Gram product uses the spectrum of its smaller Gram matrix. | `Structax.SpectralExtra.det_poly_gram` |
| `least_squares_in_eigenbasis` | reduction | Solve the diagonal least-squares problem in a unitary eigenbasis. | `Structax.SpectralExtra.least_squares_eigenbasis` |
| `read_shifted_lanczos` | reduction | Verify each shifted residual against its own operator and tolerance. | `Structax.SpectralExtra.shifted_projection` |
| `shared_shifted_lanczos` | reduction | Use one Lanczos recurrence and a separate projected LDLᵀ solve for each shift. | `Structax.SpectralExtra.shifted_projection` |
| `solve_reflective` | reduction | Solve in cosine coordinates with the diagonal singularity check. | `Structax.SpectralExtra.reflective_diagonalization` |
| `shifted_solve_tangent` | tangent | Solve the shifted system against db − dA x. | `Structax.SpectralExtra.shifted_variation` |

## `structax.rules.soundness`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `cayley_unitary` | fact | The Cayley transform of a skew-Hermitian map is unitary. | `Structax.SoundnessExtra.cayley_unitary` |
| `dominant_permutation` | fact | A simultaneous permutation of rows and columns preserves strict dominance. | `Structax.SoundnessExtra.dominant_permutation` |
| `dominant_positive_definite` | fact | Hermitian strict diagonal dominance with positive diagonal implies positivity. | `Structax.SoundnessExtra.dominant_positive_definite` |
| `dominant_positive_scale` | fact | Positive scalar multiplication preserves strict diagonal dominance. | `Structax.SoundnessExtra.dominant_scale` |
| `exp_skew_hermitian` | fact | The exponential of a skew-Hermitian map is unitary. | `Structax.SoundnessExtra.exp_skew_unitary` |
| `imaginary_skew_hermitian` | fact | A purely imaginary combination of skew-Hermitian matrices is Hermitian. | `Structax.SoundnessExtra.imaginary_skew` |
| `skew_hermitian_congruence` | fact | X S Xᴴ is skew-Hermitian when S is. | `Structax.SoundnessExtra.skew_congruence` |
| `skew_hermitian_sum` | fact | Real linear combinations of skew-Hermitian matrices are skew-Hermitian. | `Structax.SoundnessExtra.skew_sum` |
| `skew_shift_invertible` | fact | Both I + S and I - S are invertible for skew-Hermitian S. | `Structax.SoundnessExtra.skew_shift_invertible` |
| `component_diagonal` | factorization | An entrywise component of a diagonal map remains diagonal. | `Structax.SoundnessExtra.component_diagonal` |
| `component_matrix` | factorization | Read a component of the stored entries in their actual orientation. | `Structax.SoundnessExtra.component_matrix` |
| `congruence_through_root` | factorization | Bᴴ K⁻¹ B = (L⁻¹ B)ᴴ (L⁻¹ B) for K = L Lᴴ; solve only thin columns. | `Structax.SoundnessExtra.congruence_through_root` |
| `apply_component` | reduction | Apply real and imaginary components using real right-hand sides. | `Structax.SoundnessExtra.component_apply` |
| `component_entries` | reduction | Diagonal extraction and trace commute with entrywise real or imaginary parts. | `Structax.SoundnessExtra.component_entries` |
| `diagonal_congruence` | reduction | diag(Bᴴ M B) consists of the column quadratic forms of M on B. | `Structax.SoundnessExtra.diagonal_congruence` |

## `structax.rules.spectral`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `eigen_direct_sum` | factorization | A₁ ⊕ … ⊕ A_k = X Λ X⁻¹ with X = X₁ ⊕ … ⊕ X_k and Λ = Λ₁ ⊕ … ⊕ Λ_k when each Aᵢ = Xᵢ Λᵢ Xᵢ⁻¹. | `Structax.Closure.eigvals_direct_sum` |
| `eigen_inverse` | factorization | A⁻¹ = X Λ⁻¹ X⁻¹ when A = X Λ X⁻¹ is invertible: the same eigenvectors, the reciprocal eigenvalues. | `Structax.Closure.eigvals_inverse` |
| `eigen_kron` | factorization | The tensor products of eigenvectors diagonalize the Kronecker product, with eigenvalues equal to the products of the factors' eigenvalues. | `Structax.Spectral.eigen_kron` |
| `isometric_direct_sum` | factorization | The direct sum of thin isometric forms gives a thin isometric form of the direct sum. | `Structax.Spectral.isometric_direct_sum` |
| `isometric_from_unitary_eigen` | factorization | Retain a unitary eigenbasis as singular subspaces for both derivative directions. | `Structax.Spectral.svdvals_from_unitary_eigen` |
| `isometric_kron` | factorization | Tensor products of the factors' thin isometric forms give a thin isometric form of their Kronecker product. | `Structax.Spectral.isometric_kron` |
| `apply_null_space` | reduction | The kernel projector is I − Vₖ Vₖᴴ, where Vₖ spans the kept right singular space. | `Structax.Spectral.null_projector` |
| `apply_pseudoinverse` | reduction | A⁺ b is the minimum-norm least-squares fit of A x to b. | `Structax.Spectral.lstsq_isometric` |
| `eigvals_gram` | reduction | The eigenvalues of X Xᴴ, or of Xᴴ X, are the squares of the singular values of X, with as many further zeros as the side exceeds their number. | `Structax.Spectral.eigvals_gram` |
| `least_squares_isometric` | reduction | The minimum-norm least-squares solution of A x ≈ b for A = U C Vᴴ is V C⁺ Uᴴ b. | `Structax.Spectral.lstsq_isometric` |
| `lstsq_direct_sum` | reduction | The pseudoinverse of a direct sum is the direct sum of the blocks' pseudoinverses. | `Structax.Spectral.pinv_direct_sum` |
| `lstsq_kron` | reduction | The pseudoinverse of a Kronecker product is the Kronecker product of its factors' pseudoinverses. | `Structax.Spectral.pinv_kron` |
| `svdvals_from_unitary_eigen` | reduction | The singular values in a unitary eigenbasis are the absolute eigenvalues. | `Structax.Spectral.svdvals_from_unitary_eigen` |
| `svdvals_isometric` | reduction | The singular values of A = U C Vᴴ are those of C: its diagonal when it is diagonal, and those of a small SVD when it is triangular. | `Structax.Spectral.svals_isometric` |

## `structax.rules.structured`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `banded_cholesky` | factorization | A = L Lᴴ with L lower triangular and of the same bandwidth. | `Structax.Structured.banded_cholesky` |
| `banded_lu` | factorization | A banded matrix as its pivoted LU factorization, of bandwidth lower + upper above the diagonal. | `Structax.Structured.banded_lu` |
| `combine_banded_expressions` | factorization | Combine banded products and shifts after their costed leaf forms are chosen. | `Structax.Structured.combine_terms` |
| `combine_terms` | factorization | A weighted sum of Toeplitz matrices of one order is the Toeplitz matrix of the weighted sums of their columns and rows; the same holds for circulant, diagonal and banded matrices of one shape, including diagonal and scalar identity shifts. | `Structax.Structured.combine_terms` |
| `contract_selection` | factorization | Rᴴ diag(d) R = diag(Σᵢ dᵢ e_{jᵢ}) for a selection R of indices j: entry k of the diagonal adds the dᵢ of every pick of k, a scatter-add, and Rᴴ R counts the picks. | `Structax.Structured.select_contraction` |
| `diagonalize_circulant` | factorization | C = Fᴴ diag(√n · F c) F, with F the unitary Fourier transform. | `Structax.Structured.circulant` |
| `diagonalize_circulants` | factorization | Circulants of one order, and multiples of the identity, are diagonalized by the same Fourier transform. | `Structax.Structured.circulant_family` |
| `diagonalize_tridiagonal_toeplitz` | factorization | tridiag(b, a, b) = S diag(a + 2b cos(kπ/(n+1))) S, with S the sine transform. | `Structax.Structured.sine` |
| `diagonalize_tridiagonal_toeplitzes` | factorization | Real symmetric tridiagonal Toeplitz matrices of one order, and multiples of the identity, are diagonalized by the same sine transform. | `Structax.Structured.sine_family` |
| `levinson` | factorization | The Levinson–Durbin recursion gives the last column of the inverse and the prediction error variances of a Hermitian positive definite Toeplitz matrix. | `Structax.Structured.levinson` |
| `multiply_banded` | factorization | Convolve the stored diagonals, clipping intermediate coordinates at boundaries. | `Structax.Structured.multiply_banded` |
| `stack_form` | factorization | A direct sum of blocks in the same root, congruence, solvable or eigen form has that form: the block bases and factors are taken in direct sum, and diagonal entries are concatenated. | `Structax.Structured.stack_form` |
| `through_banded_expression` | factorization | Use a combined band only when its requested factorization is cheaper. | `Structax.Structured.through_combined_leaf` |
| `through_combined_leaf` | factorization | A sum that combines into one leaf has every form that leaf has. | `Structax.Structured.through_combined_leaf` |
| `apply_selection_contraction` | reduction | Apply the disjoint diagonal selection contractions in a product by associativity. | `Structax.Structured.apply_selection_contraction` |
| `blockwise` | reduction | A query on a direct sum of blocks is the same query on each block, combined: a product is a product per block, a determinant a sum of logs, a diagonal a concatenation. | `Structax.Structured.blockwise` |
| `diagonal_inv_circulant` | reduction | Every inverse circulant diagonal entry is the mean reciprocal spectrum. | `Structax.Structured.diagonal_inv_circulant` |
| `diagonal_inverse_triangular` | reduction | The inverse triangle has reciprocal pivots, with the solve's pivot checks. | `Structax.Closure.diagonal_inverse_triangular` |
| `diagonal_stack` | reduction | Read diagonals inside the stacked blocks, with zeros between them. | `Matrix.blockDiagonal_apply` |
| `diagonal_structured` | reduction | Read the stored band or repeat the entry of a constant diagonal. | `Matrix.of_apply` |
| `hadamard_lowrank` | reduction | Row-wise tensor products of the two bases give rank r times s generators. | `Structax.Closure.hadamard_lowrank` |
| `logabsdet_banded_lu` | reduction | log \|det A\| is the sum of the logs of the magnitudes of the diagonal of U. | `Structax.Structured.banded_lu_det` |
| `logabsdet_banded_triangular` | reduction | The log \|det\| of a banded triangle is the sum of the logs of the magnitudes of its diagonal. | `Structax.Structured.banded_triangular_det` |
| `logdet_toeplitz` | reduction | log det T = Σ log σₖ², the prediction error variances of the Levinson–Durbin recursion. | `Structax.Structured.toeplitz_logdet` |
| `selected_inversion` | reduction | diag((L Lᴴ)⁻¹) for a banded lower triangular L, from the entries of the inverse within the band alone, in O(n w²). | `Structax.Structured.selected_inversion` |
| `slogdet_banded_lu` | reduction | det A is the product of the diagonal of U, with the sign of the row swaps. | `Structax.Structured.banded_lu_det` |
| `slogdet_banded_triangular` | reduction | The determinant of a banded triangle is the product of its diagonal. | `Structax.Structured.banded_triangular_det` |
| `solve_banded_lu` | reduction | A⁻¹ x from the pivoted banded LU factorization of A, in its orientation. | `Structax.Structured.banded_lu_solve` |
| `solve_banded_triangular` | reduction | T⁻¹ x by substitution with a banded triangular matrix, in O(n w) for bandwidth w, in the orientation of T. | `Structax.Closure.solve_triangular` |
| `solve_toeplitz` | reduction | T⁻¹ x for a Hermitian positive definite Toeplitz T, by the Gohberg–Semencul formula T⁻¹ = (L₁ L₁ᴴ − L₂ L₂ᴴ) / δ with triangular Toeplitz L₁ and L₂ built from the Levinson recursion: O(n²) once, then four convolutions per right-hand side. | `Structax.Structured.gohberg_semencul` |

## `structax.rules.symplectic`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `symplectic_exponential` | fact | The exponential of JH or HJ is symplectic when H is real symmetric. | `Structax.SymplecticAngles.symplectic_exp_hamiltonian` |
| `symplectic_form_properties` | fact | J is symplectic and orthogonal, with Jᵀ = −J and J² = −I. | `Structax.SymplecticAngles.symplectic_form_properties` |
| `symplectic_form_transpose` | fact | The transpose of the standard form is skew-symmetric and orthogonal. | `Structax.SymplecticAngles.symplectic_form_transpose` |
| `symplectic_identity` | fact | The real identity of even order is symplectic. | `Structax.SymplecticAngles.symplectic_identity` |
| `symplectic_inverse` | fact | The inverse of a symplectic operator preserves the form. | `Structax.SymplecticAngles.symplectic_inv` |
| `symplectic_invertible` | fact | A real symplectic operator is square, has even order, and is invertible. | `Structax.SymplecticAngles.symplectic_invertible` |
| `symplectic_negation` | fact | Negating a real symplectic operator preserves the form. | `Structax.SymplecticAngles.symplectic_neg` |
| `symplectic_product` | fact | A product of real symplectic operators preserves the same form. | `Structax.SymplecticAngles.symplectic_mul` |
| `transpose_symplectic_form` | fact | Over the reals, transposing the standard form preserves symplecticity. | `Structax.SymplecticAngles.symplectic_transpose` |
| `apply_symplectic_form` | reduction | Apply the standard form by swapping coordinate halves and negating one half. | `Structax.SymplecticAngles.symplectic_form_apply` |
| `logabsdet_symplectic` | reduction | The log absolute determinant of a real symplectic matrix is zero. | `Structax.SymplecticAngles.symplectic_det_abs_one` |
| `slogdet_symplectic` | reduction | A real symplectic matrix has determinant +1. | `Structax.SymplecticAngles.symplectic_det_one` |
| `solve_symplectic` | reduction | Apply S⁻¹ = −J Sᵀ J by one transpose action and two signed half-swaps. | `Structax.SymplecticAngles.symplectic_inv_formula` |

## `structax.rules.tangents`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `apply_tangent` | tangent | d(A b) = dA b + A db. | `Structax.Derivatives.nested_apply` |
| `diagonal_tangent` | tangent | Take the same diagonal of dA. | `Structax.Derivatives.diag` |
| `eigvals_tangent` | tangent | dλᵢ = (X⁻¹ dA X)ᵢᵢ for A = X Λ X⁻¹ with X held fixed. | `Structax.Derivatives.eigvals` |
| `logabsdet_tangent` | tangent | d log \|det K\| = Re tr(K₀⁻¹ dK). | `Structax.Derivatives.slogdet` |
| `logdet_tangent` | tangent | d log det K = tr(K₀⁻¹ dK), with K₀'s factors held. | `Structax.Derivatives.logdet` |
| `lstsq_tangent` | tangent | For x = A⁺ b with r = b − A x: dx = A⁺ (db − dA x) + (Aᴴ A)⁺ dAᴴ r + (I − A⁺ A) dAᴴ A⁺ᴴ x (Golub and Pereyra), as least-squares queries with A held fixed. | `Structax.Derivatives.lstsq` |
| `matrix_tangent` | tangent | Take the directional derivative of every entry of the matrix. | `Matrix.ext_iff` |
| `nested_trace_tangent` | tangent | d tr A for an expression containing a nested inverse or matrix function. | `Structax.Derivatives.nested_trace` |
| `null_space_tangent` | tangent | For Q = I − A⁺ A, d(Q b) = Q db − A⁺ dA (Q b) − Q dAᴴ (A⁺ᴴ b). | `Structax.Derivatives.null_projector` |
| `pseudoinverse_tangent` | tangent | Use the least-squares variation of A⁺ b at constant rank or a resolved cutoff. | `Structax.Derivatives.lstsq` |
| `quad_tangent` | tangent | d(bᴴ A b) = dbᴴ A b + bᴴ dA b + bᴴ A db. | `Structax.Derivatives.quad` |
| `sample_tangent` | tangent | For x = S z, dx = dS z with z fixed by the key and S the factor the plan chose, recomputed from A, as for the derivative of a sample. | `Structax.Derivatives.sample` |
| `sketch_diagonal_tangent` | tangent | Estimate diag dA with fixed leave-one-out projectors and inverse actions. | `Structax.Derivatives.diag` |
| `sketch_trace_tangent` | tangent | Estimate tr dA on the same fixed sketch bases as the reverse mode. | `Structax.Derivatives.trace` |
| `slogdet_tangent` | tangent | With t = tr(K₀⁻¹ dK): d log \|det K\| = Re t, and the phase φ turns by i φ Im t. | `Structax.Derivatives.slogdet` |
| `slq_quadrature_tangent` | tangent | The variation of finite log quadrature pairs the fixed probe factors with dK. | `Structax.Derivatives.log_gauss_quadrature` |
| `svdvals_tangent` | tangent | dσᵢ = Re(uᵢᴴ dA vᵢ) with U and V held fixed. | `Structax.Derivatives.svals` |
| `trace_tangent` | tangent | d tr A = tr dA, with dA as for the diagonal. | `Structax.Derivatives.trace` |

## `structax.rules.unitary_algebra`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `boundary_permutation_unitary` | fact | A bijection of the boundary axes preserves the inner product. | `Structax.AxisPerm.orthogonal` |
| `shared_unitary_basis` | fact | A product of conjugates and any scalar shifts share the unitary basis. | `Structax.AlgebraExtra.unitary_shift` |
| `unitary_adjoint_pair` | fact | A unitary and its adjoint are inverse factors. | `Structax.AlgebraExtra.unitary_cancel` |
| `cancel_unitary` | factorization | A unitary times its adjoint is the identity. | `Structax.AlgebraExtra.unitary_cancel` |
| `factor_shared_unitary_basis` | factorization | Multiply the diagonal cores of products and shift them by wI in the same basis. | `Structax.AlgebraExtra.unitary_shift` |
| `factor_transform_algebra` | factorization | Compose fixed unitary spectral diagonals, including identity shifts. | `Structax.AlgebraExtra.unitary_shift` |
| `apply_product_with_unitary_pair` | reduction | An adjacent unitary pair in a product acts as identity. | `Structax.AlgebraExtra.unitary_cancel` |
| `apply_unitary_cancellation` | reduction | U Uᴴ and Uᴴ U both act as identity for square unitary U. | `Structax.AlgebraExtra.unitary_cancel` |

## `structax.structures.block_bands.rules`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `inverse_blocks_pullback` | derivative | Transpose the selected inverse equation using adjoint block solves. | `Structax.BandedSpectral.selected_variation` |
| `logabsdet_block_banded_pullback` | derivative | Contract the determinant variation on the stored band support. | `Structax.BlockBandedDeriv.band_slogdet` |
| `logdet_block_banded_pullback` | derivative | Contract the determinant variation on the stored band support. | `Structax.BlockBandedDeriv.band_logdet` |
| `slogdet_block_banded_pullback` | derivative | Contract the determinant variation on the stored band support. | `Structax.BlockBandedDeriv.band_slogdet` |
| `banded_qr` | factorization | Eliminate subdiagonals with local rotations, keeping upper-band fill only. | `Structax.BlockBanded.banded_qr` |
| `block_closure_form` | factorization | An exact block closure inherits every factorization of the resulting operator. | `Structax.Structured.through_combined_leaf` |
| `block_tridiagonal_cholesky` | factorization | Eliminate one block at a time to factor A = L Lᴴ, with bidiagonal L. | `Structax.BlockBanded.cholesky` |
| `block_tridiagonal_lu` | factorization | Eliminate block rows with partial pivoting inside each diagonal block. | `Structax.BlockBanded.lu` |
| `combine_block_banded_terms` | factorization | Add compatible block bands and diagonal shifts on their union of offsets. | `Structax.BlockBanded.combine_bands` |
| `combine_block_diagonal_terms` | factorization | An aligned sum of direct sums adds its blocks independently. | `Structax.Sparse.assemble_sum` |
| `combine_stack_diagonal` | factorization | A scalar diagonal shift splits over the blocks of a stack. | `Structax.BlockBanded.combine_direct_sum` |
| `multiply_aligned_block_diagonal` | factorization | Products of aligned direct sums multiply their corresponding blocks. | `Structax.BlockBanded.multiply_direct_sum` |
| `multiply_block_banded` | factorization | Multiply packed block bands by convolving offsets over valid inner block indices. | `Structax.BlockBanded.multiply_bands` |
| `projected_inverse_qr` | factorization | Factor a narrow projected inverse update by applying it one column at a time. | `Structax.BlockBanded.projected_qr` |
| `solvable_banded_qr` | factorization | Use square banded QR as a product of an orthogonal and a triangular factor. | `Structax.BlockBanded.banded_qr` |
| `apply_structured_block_bidiagonal` | reduction | Apply each diagonal and adjacent block through its own planned action. | `Structax.BlockBanded.bidiagonal_apply` |
| `diagonal_block_bidiagonal` | reduction | The main diagonal of a block triangle concatenates its block diagonals. | `Structax.BlockBanded.bidiagonal_diagonal` |
| `diagonal_inv_block_bidiagonal` | reduction | The diagonal blocks of an inverse block triangle are the inverse diagonal blocks. | `Structax.BlockBanded.bidiagonal_inverse_diagonal` |
| `diagonal_inv_block_tridiagonal` | reduction | Recover the main inverse diagonal from successive trailing inverse blocks. | `Structax.BlockBanded.selected_inverse` |
| `inverse_blocks_from_root` | reduction | Recover selected covariances from the shared bidiagonal Cholesky root. | `Structax.BlockBanded.selected_inverse` |
| `least_squares_banded` | reduction | Use thin QR for a full-column-rank fit, or thin LQ for a full-row-rank fit. | `Structax.BlockBanded.banded_lstsq` |
| `logdet_block_cyclic` | reduction | Sum positive cyclic-reduction pivot logarithms. | `Structax.BandedSpectral.block_cyclic_det` |
| `logdet_structured_block_bidiagonal` | reduction | Positive definite block triangles have positive definite diagonal blocks. | `Structax.BlockBanded.structured_bidiagonal_det` |
| `selected_inverse_block_cyclic` | reduction | Extract scalar diagonals within the selected inverse block envelope. | `Structax.BandedSpectral.block_cyclic_selected` |
| `selected_inverse_blocks` | reduction | Return every inverse block on a requested diagonal of the band envelope. | `Structax.BandedSpectral.block_cyclic_selected` |
| `selected_inverse_entries` | reduction | Read a contiguous inverse slice lying inside the selected block envelope. | `Structax.BandedSpectral.block_cyclic_selected` |
| `slogdet_banded_q` | reduction | Each plane rotation has determinant one. | `Structax.BlockBanded.rotation_det` |
| `slogdet_block_bidiagonal` | reduction | The determinant is the product of the scalar triangular pivots. | `Structax.BlockBanded.bidiagonal_det` |
| `slogdet_block_cyclic` | reduction | Multiply all eliminated pivot determinants. | `Structax.BandedSpectral.block_cyclic_det` |
| `slogdet_structured_block_bidiagonal` | reduction | The determinant is the product of the diagonal-block determinants. | `Structax.BlockBanded.structured_bidiagonal_det` |
| `solve_block_bidiagonal` | reduction | Solve a block bidiagonal system by forward or backward substitution. | `Structax.BlockBanded.bidiagonal_solve` |
| `solve_block_cyclic_auto` | reduction | Cost odd-even elimination alongside sequential block substitution. | `Structax.BandedSpectral.block_cyclic_solve` |
| `solve_cyclic_reduction` | reduction | Eliminate all odd block rows together and recover them after solving the even rows. | `Structax.BlockBanded.cyclic_reduction` |
| `solve_dplr_block_bidiagonal` | reduction | Solve diagonal pivots with diagonal plus low-rank off-diagonal blocks. | `Structax.BlockBanded.structured_cyclic_reduction` |
| `solve_structured_block_bidiagonal` | reduction | Substitute using each block's own solve and action. | `Structax.BlockBanded.bidiagonal_solve` |
| `through_block_closure` | reduction | Evaluate a query on an equal packed band or aligned direct sum. | `Structax.Closure.through_a_form` |
| `trace_bidiagonal_inverse_product` | reduction | The trace of A⁻¹ B uses only their matching triangular diagonal blocks. | `Structax.BlockBanded.triangular_inverse_trace` |
| `trace_block_bidiagonal` | reduction | The trace of a block triangle sums the traces of its diagonal blocks. | `Structax.BlockBanded.bidiagonal_trace` |
| `empty_block_banded` | rewrite | The empty square map is the identity. | `Structax.Semiseparable.empty_eq_identity` |
| `inverse_blocks_tangent` | tangent | Differentiate A X = E on each requested block column. | `Structax.BandedSpectral.selected_variation` |
| `logabsdet_block_banded_tangent` | tangent | Contract the determinant variation on the stored band support. | `Structax.BlockBandedDeriv.band_slogdet` |
| `logdet_block_banded_tangent` | tangent | Contract the determinant variation on the stored band support. | `Structax.BlockBandedDeriv.band_logdet` |
| `slogdet_block_banded_tangent` | tangent | Contract the determinant variation on the stored band support. | `Structax.BlockBandedDeriv.band_slogdet` |

## `structax.structures.boundary`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `boundary_convolution_eigen` | factorization | An axis-even stencil acts diagonally on its cosine or sine modes. | `Structax.Boundary.spectral_form` |
| `diagonal_boundary_sandwich` | reduction | Apply squared sine/cosine basis entries by FFTs to the spectral diagonal. | `Structax.Boundary.diagonal_sandwich` |
| `diagonal_transform_sandwich` | reduction | Contract squared moduli of mixed Fourier, sine and cosine tensor modes. | `Structax.SpectralDeriv.diagonal_sandwich` |

## `structax.structures.displacement.rules`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `gko_lu` | factorization | Eliminate a Cauchy-like matrix with partial pivoting on its generators. | `Structax.Displacement.gko_lu` |
| `superfast_toeplitz` | factorization | Compute the Szegő polynomial and variances by FFT Schur doubling. | `Structax.Displacement.generalized_schur` |
| `diagonal_cauchy_like` | reduction | Evaluate the displacement formula at the requested pairs of nodes. | `Structax.Displacement.cauchy_diagonal` |
| `slogdet_fourier` | reduction | The unitary Fourier determinant is the phase of its Vandermonde product. | `Structax.Displacement.fourier_det` |
| `slogdet_gko` | reduction | Multiply the permutation sign and pivot phases, and sum log absolute pivots. | `Structax.Displacement.gko_det` |
| `solve_gko` | reduction | Substitute in the two implicit triangles and account for the row permutation. | `Structax.Displacement.gko_solve` |
| `trace_cauchy_like` | reduction | Sum the paired entries on the main diagonal. | `Structax.Displacement.cauchy_trace` |
| `heinig_toeplitz` | rewrite | Express a Toeplitz matrix using the Fourier transform of its displacement. | `Structax.Displacement.heinig` |

## `structax.structures.hierarchical.rules`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `hodlr_cholesky` | factorization | Whiten each sibling pair and factor the interaction in its thin QR bases. | `Structax.Hierarchical.hodlr_cholesky` |
| `hss_cholesky` | factorization | Eliminate the orthogonal complement of each nested interface symmetrically. | `Structax.HierarchicalSelected.hss_root` |
| `hss_ulv` | factorization | Eliminate nested sibling updates while retaining inverse interface maps. | `Structax.HierarchicalSelected.nested_factor` |
| `shifted_hierarchy_form` | factorization | A combined hierarchy inherits the hierarchy's exact forms. | `Structax.Structured.through_combined_leaf` |
| `sum_hodlr` | factorization | Combine matching HODLR partitions, including any diagonal shifts. | `Structax.HierarchicalSelected.hodlr_sum` |
| `sum_hodlr_diagonal` | factorization | Absorb a weighted diagonal shift into the diagonal leaves of a HODLR matrix. | `Structax.Hierarchical.absorb_diagonal` |
| `sum_hss_diagonal` | factorization | Absorb a weighted diagonal shift into the diagonal leaves of an HSS matrix. | `Structax.Hierarchical.absorb_diagonal` |
| `diagonal_hierarchical` | reduction | The main diagonal lies entirely in the stored diagonal blocks. | `Structax.Hierarchical.diagonal` |
| `diagonal_inverse_hss_ulv` | reduction | Propagate inverse interface corrections down a general HSS tree. | `Structax.HierarchicalSelected.general_inverse_diagonal` |
| `diagonal_inverse_root` | reduction | Select the inverse leaf blocks by the factor's tree recursion. | `Structax.HierarchicalSelected.inverse_diagonal` |
| `slogdet_hodlr_root` | reduction | Only the triangular leaf and core factors contribute to the determinant. | `Structax.Hierarchical.hodlr_root_det` |
| `slogdet_hss_root` | reduction | Sum the local pivot log determinants of the symmetric tree. | `Structax.HierarchicalSelected.hss_root_det` |
| `slogdet_hss_ulv` | reduction | Multiply pivot and unitary phases, and add local log-magnitudes. | `Structax.HierarchicalSelected.nested_det` |
| `solve_hodlr_root` | reduction | Invert each local triangular factor in reverse product order. | `Structax.Hierarchical.hodlr_root_solve` |
| `solve_hss_root` | reduction | Substitute through the shared symmetric elimination tree. | `Structax.HierarchicalSelected.hss_root_solve` |
| `solve_hss_ulv` | reduction | Sweep the local eliminations up to the root and recover the solution. | `Structax.HierarchicalSelected.nested_solve` |
| `through_shifted_hierarchy` | reduction | Evaluate a query after combining compatible hierarchical terms and diagonal shifts. | `Structax.Closure.through_a_form` |
| `trace_hierarchical` | reduction | Add the traces of the diagonal blocks. | `Structax.Hierarchical.trace` |
| `trace_inverse_hss_ulv` | reduction | Sum the selected diagonal of the shared general HSS factor. | `Structax.HierarchicalSelected.general_inverse_trace` |
| `trace_inverse_root` | reduction | Sum the selected inverse diagonal using the same root factor. | `Structax.HierarchicalSelected.inverse_trace` |

## `structax.structures.lti_state_space.rules`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `lti_diagonal_to_toeplitz` | factorization | Evaluate the diagonal transfer function with Cauchy-like products and invert the DFT. | `Structax.LTI.diagonal_transfer_fft` |
| `lti_dplr_to_toeplitz` | factorization | Evaluate the transfer function by diagonal elimination and invert the DFT. | `Structax.LTI.dplr_resolvent_woodbury` |
| `lti_impulse_to_toeplitz` | factorization | Evaluate the impulse response in one sweep to serve several right-hand sides. | `Structax.LTI.recurrence_toeplitz` |
| `apply_lti_scan` | reduction | Apply the finite state recurrence, reversing the time order for a transpose. | `Structax.LTI.recurrence_toeplitz` |
| `diagonal_lti` | reduction | A diagonal repeats one Markov parameter in the selected triangle. | `Structax.LTI.diagonal_constant` |
| `logabsdet_lti` | reduction | The log absolute determinant sums the logarithms of the constant pivots. | `Structax.LTI.triangular_det` |
| `query_lti_toeplitz` | reduction | Use the same impulse response for a query in any time orientation. | `Structax.LTI.recurrence_toeplitz` |
| `slogdet_lti` | reduction | The determinant of a finite recurrence is the product of its constant pivots. | `Structax.LTI.triangular_det` |
| `solve_lti_parallel` | reduction | Represent the inverse transition explicitly and compose it in logarithmic depth. | `Structax.SemiseparableMIMO.inverse_recurrence` |
| `solve_lti_scan` | reduction | Solve the triangular recurrence by dividing by its constant pivot. | `Structax.LTI.recurrence_toeplitz` |
| `trace_lti` | reduction | The trace is the main diagonal entry times the sequence length. | `Structax.LTI.trace_constant` |

## `structax.structures.semiseparable.rules`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `logabsdet_semiseparable_triangular_pullback` | derivative | Contract the determinant variation on the stored diagonal. | `Structax.BlockBandedDeriv.triangular_slogdet` |
| `logdet_semiseparable_pullback` | derivative | Pair generator variations with two linear-time Schur/adjoint sweeps. | `Structax.SemiseparableMIMO.logdet_derivative` |
| `logdet_semiseparable_triangular_pullback` | derivative | Contract the determinant variation on the stored diagonal. | `Structax.BlockBandedDeriv.triangular_logdet` |
| `recurrence_response_pullback` | derivative | Reverse the boundary recurrence and contract the operator variation. | `Structax.PhiDeriv.boundary_derivative` |
| `slogdet_semiseparable_triangular_pullback` | derivative | Contract the determinant variation on the stored diagonal. | `Structax.BlockBandedDeriv.triangular_slogdet` |
| `mirrored_semiseparable_is_hermitian` | fact | A real diagonal and adjoint strict triangles give a Hermitian matrix. | `Structax.Semiseparable.hermitian_of_mirrored` |
| `cholesky_semiseparable` | factorization | Compute L Lᴴ by carrying the rank-sized Gram matrix of the eliminated columns. | `Structax.Semiseparable.cholesky` |
| `combine_semiseparable_generators` | factorization | Direct-sum weighted generator spaces, absorbing low-rank updates on both sides. | `Structax.SemiseparableMIMO.generator_sum` |
| `combined_semiseparable_form` | factorization | A combined semiseparable sum retains the exact forms of its generator representation. | `Structax.SemiseparableMIMO.through_generators` |
| `factor_semiseparable_general` | factorization | Retain orthogonal factors of the banded generator-state equations. | `Structax.SemiseparableMIMO.augmented_solve` |
| `shifted_semiseparable_form` | factorization | A semiseparable matrix with its diagonal shift absorbed retains its exact forms. | `Structax.Structured.through_combined_leaf` |
| `sum_semiseparable_diagonal` | factorization | A diagonal shift changes only the diagonal of a semiseparable matrix. | `Structax.Semiseparable.absorb_diagonal` |
| `apply_block_semiseparable` | reduction | Apply the block recurrence by state actions or stored affine prefixes. | `Structax.SemiseparableMIMO.affine_prefix` |
| `apply_semiseparable_diagonal` | reduction | Apply the generators using associative composition of diagonal affine steps. | `Structax.Semiseparable.affine_scan_assoc` |
| `apply_semiseparable_structured` | reduction | Apply diagonal-minus-low-rank transitions by compact block elimination. | `Structax.SemiseparableMIMO.ut_chunk_transition` |
| `diagonal_block_semiseparable` | reduction | Flatten the scalar diagonals of the diagonal blocks in time order. | `Structax.SemiseparableMIMO.block_diagonal` |
| `diagonal_inv_block_semiseparable` | reduction | Only inverses of diagonal blocks contribute to the main inverse diagonal. | `Structax.SemiseparableMIMO.block_inverse_diagonal` |
| `diagonal_inv_semiseparable` | reduction | Accumulate the squared norms of columns of L⁻¹ with a backward state Gramian. | `Structax.Semiseparable.inverse_diagonal` |
| `diagonal_inv_semiseparable_general` | reduction | Stream coordinate solves through one shared orthogonal factorization. | `Structax.SemiseparableMIMO.inverse_diagonal` |
| `diagonal_semiseparable` | reduction | The main diagonal is stored directly. | `Structax.Semiseparable.diagonal` |
| `logabsdet_semiseparable_triangular` | reduction | The log absolute determinant is the sum of the log absolute pivots. | `Structax.Semiseparable.triangular_det` |
| `logdet_block_semiseparable` | reduction | A positive block triangle has positive diagonal blocks. | `Structax.SemiseparableMIMO.block_logdet` |
| `logdet_semiseparable` | reduction | Sum the logarithms of Schur pivots, retaining the original generators. | `Structax.SemiseparableMIMO.logdet_pivots` |
| `logdet_semiseparable_triangular` | reduction | A Hermitian triangle is diagonal, with log det given by its positive pivots. | `Structax.Semiseparable.triangular_logdet` |
| `recurrence_response` | reduction | Read the outputs and terminal boundary from the same affine state scan. | `Structax.PhiDeriv.boundary_append` |
| `slogdet_block_semiseparable` | reduction | Multiply determinant phases and sum log magnitudes of the diagonal blocks. | `Structax.SemiseparableMIMO.block_determinant` |
| `slogdet_semiseparable_general` | reduction | The augmented band has the same determinant as its scalar Schur complement. | `Structax.SemiseparableMIMO.orthogonal_determinant` |
| `slogdet_semiseparable_qr` | reduction | Unit-determinant rotations leave only the upper-band pivots. | `Structax.SemiseparableMIMO.orthogonal_determinant` |
| `slogdet_semiseparable_triangular` | reduction | The determinant of a triangle is the product of its pivots. | `Structax.Semiseparable.triangular_det` |
| `solve_block_semiseparable` | reduction | Close the state feedback through the instantaneous diagonal block. | `Structax.SemiseparableMIMO.inverse_recurrence` |
| `solve_semiseparable_general` | reduction | Solve with orthogonal factors without assuming positive leading pivots. | `Structax.SemiseparableMIMO.augmented_solve` |
| `solve_semiseparable_parallel` | reduction | Use associative feedback transitions for a logarithmic-depth triangular solve. | `Structax.SemiseparableMIMO.inverse_recurrence` |
| `solve_semiseparable_qr` | reduction | Reuse saved rotations for any transpose or adjoint of the factorization. | `Structax.SemiseparableMIMO.augmented_solve` |
| `solve_semiseparable_triangular` | reduction | Eliminate local blocks, then propagate their rank-sized boundary states. | `Structax.Semiseparable.chunked_triangular_solve` |
| `substitute_semiseparable_triangular` | reduction | Substitute row by row when no chunk decomposition was requested. | `Structax.Semiseparable.triangular_solve` |
| `through_combined_semiseparable` | reduction | Use the same combined generators for actions, inverses and scalar queries. | `Structax.SemiseparableMIMO.through_generators` |
| `through_shifted_semiseparable` | reduction | Evaluate a query on a semiseparable matrix with the shift absorbed. | `Structax.Closure.through_a_form` |
| `trace_semiseparable` | reduction | Sum the stored diagonal. | `Structax.Semiseparable.trace` |
| `empty_semiseparable` | rewrite | The unique linear map on the zero-dimensional space is the identity. | `Structax.Semiseparable.empty_eq_identity` |
| `fuse_semiseparable_bands` | rewrite | Add bands to the diagonal and independent generator states for the two sides. | `Structax.Semiseparable.add_banded` |
| `hadamard_semiseparable` | rewrite | Kronecker generator spaces multiply corresponding matrix entries. | `Structax.SemiseparableMIMO.hadamard_generators` |
| `select_semiseparable` | rewrite | Contract transition intervals between strictly ascending selected coordinates. | `Structax.SemiseparableMIMO.subsequence_contraction` |
| `logabsdet_semiseparable_triangular_tangent` | tangent | Contract the determinant variation on the stored diagonal. | `Structax.BlockBandedDeriv.triangular_slogdet` |
| `logdet_semiseparable_triangular_tangent` | tangent | Contract the determinant variation on the stored diagonal. | `Structax.BlockBandedDeriv.triangular_logdet` |
| `recurrence_response_tangent` | tangent | Vary the complete recurrence, including its initial and terminal boundaries. | `Structax.PhiDeriv.boundary_derivative` |
| `slogdet_semiseparable_triangular_tangent` | tangent | Contract the determinant variation on the stored diagonal. | `Structax.BlockBandedDeriv.triangular_slogdet` |

## `structax.structures.sparse_direct.analysis`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `diagonal_static_sparse` | reduction | Gather the stored diagonal and fill absent entries with zeros. | `Structax.Sparse.diagonal` |

## `structax.structures.sparse_direct.factor`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `sparse_pinv_pullback` | derivative | Use the optimality derivative of the checked full-rank least-squares solve. | `Structax.SparseQR.optimality_variation` |
| `sparse_cholesky` | factorization | Eliminate the permuted Hermitian matrix by sparse Cholesky. | `Structax.Sparse.cholesky` |
| `sparse_ldlt` | factorization | Eliminate a Hermitian matrix by unpivoted sparse LDLᴴ. | `Structax.Sparse.ldlt` |
| `sparse_ldlt_root` | factorization | Use X diag(√D) as a root of X D Xᴴ when D is positive. | `Structax.Sparse.ldlt_root` |
| `sparse_lu` | factorization | Eliminate a general matrix using structural matching and fixed permutations. | `Structax.Sparse.lu` |
| `sparse_qr` | factorization | Factor a tall pattern or the adjoint of a wide one by sparse unitary rotations. | `Structax.SparseQR.factorization` |
| `inertia_from_congruence` | reduction | A congruence with an invertible basis preserves the signs of the spectrum. | `Structax.Closure.inertia` |
| `lstsq_sparse_qr` | reduction | Solve with R and apply Q directly, retaining the same QR for adjoint queries. | `Structax.SparseQR.least_squares` |
| `slogdet_sparse_triangular` | reduction | The determinant of a sparse triangular factor is the product of its diagonal. | `Structax.Sparse.triangular_det` |
| `solve_sparse_qr` | reduction | A square QR solves through the same checked least-squares route. | `Structax.SparseQR.least_squares` |
| `solve_sparse_triangular` | reduction | Substitute once over the stored entries, in the factor's orientation. | `Structax.Sparse.triangular_solve` |
| `assemble_sparse_product` | rewrite | Accumulate each static product along its matching inner coordinates. | `Structax.Sparse.assemble_product` |
| `assemble_sparse_sum` | rewrite | Assemble weighted sums and block grids on their union of static supports. | `Structax.Sparse.assemble_structures` |
| `sparse_pinv_tangent` | tangent | Differentiate the least-squares equation with the sparse QR held fixed. | `Structax.SparseQR.optimality_variation` |

## `structax.structures.sparse_direct.selected_inverse`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `selected_inverse_pullback` | derivative | Pair the cotangent with the selected entries of −A⁻¹ dA A⁻¹. | `Structax.Sparse.selected_inverse_derivative` |
| `sparse_inverse_block_pullback` | derivative | Pair the block cotangent with the variation of the sandwich. | `Structax.Sparse.inverse_contraction_derivative` |
| `sparse_factors_with_selected_inverse` | factorization | Attach selected inverse entries to a sparse direct factor for shared use. | `Structax.Sparse.selected_inverse_lu` |
| `diagonal_sparse_inverse_sandwich` | reduction | Contract the selected inverse entries needed by each pair of sparse rows. | `Structax.Sparse.inverse_contraction` |
| `read_selected_inverse_entries` | reduction | Read entries on the filled pattern of a sparse direct factor. | `Structax.Sparse.selected_inverse_entries` |
| `selected_inverse_diagonal` | reduction | Read a main or supported off-diagonal by sparse selected inversion. | `Structax.Sparse.selected_inverse_diagonal` |
| `selected_sparse_inverse_block` | reduction | Contract each row and column pair in the requested block. | `Structax.Sparse.inverse_contraction` |
| `solved_sparse_inverse_block` | reduction | Apply the sandwich to each requested column and gather the requested rows. | `Structax.Sparse.block_from_columns` |
| `selected_inverse_tangent` | tangent | Read the selected entries of −A⁻¹ dA A⁻¹, with both factors held. | `Structax.Sparse.selected_inverse_derivative` |
| `sparse_inverse_block_tangent` | tangent | Vary the row operators and inverse equation while holding the factor. | `Structax.Sparse.inverse_contraction_derivative` |

## `structax.structures.sparse_direct.updates`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `update_sparse_cholesky` | reduction | Propagate one rank-one modification through the columns of the existing factor. | `Structax.Sparse.cholesky_update` |
| `update_sparse_cholesky_columns` | reduction | Update the factor on a static fill envelope using the carried rank-k correction. | `Structax.Sparse.cholesky_multiple_update` |

## `structax.structures.tensor_ops`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `tucker_singular_values_pullback` | derivative | Pair the cotangent with the variation projected onto the held singular directions. | `Structax.Derivatives.svals` |
| `apply_spider_map` | reduction | Apply a permutation or a single-spider map directly to batched inputs. | `Structax.TensorOps.cp_unfold` |
| `apply_tucker_normal` | reduction | Apply the reduced core and its adjoint after cancellation of isometric bases. | `Structax.TensorOps.tucker_isometric_gram` |
| `trace_partial_trace` | reduction | Tracing the retained coordinates completes the original trace. | `Structax.TensorOps.partialTrace_adjoint` |
| `tucker_frobenius_norm` | reduction | Isometric Tucker factors preserve the Frobenius norm of the unfolded core. | `Structax.TensorOps.tucker_isometric_frobenius` |
| `tucker_singular_values` | reduction | Read the singular values from the unfolded core and pad to the ambient size. | `Structax.TensorOps.tucker_isometric_restriction` |
| `contract_partial_trace` | rewrite | Contract subsystem indices directly in the stored matrix or train cores. | `Structax.TensorOps.partialTrace_eq_sum` |
| `unfold_tucker_modes` | rewrite | Apply the row and column bases to the stored core in its requested unfolding. | `Structax.TensorOps.tucker_mode_product` |
| `tucker_singular_values_tangent` | tangent | Project the tangent onto the held singular directions and pad structural zeros. | `Structax.Derivatives.svals` |

## `structax.structures.tensor_trains`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `combine_tensor_train_terms` | factorization | A weighted tensor-train sum is an exact direct sum of its bond spaces. | `Structax.TensorTrain.add` |
| `multiply_tensor_train_terms` | factorization | Multiply matching tensor-train modes exactly, pairing their bond spaces. | `Structax.TensorTrain.matmul` |
| `diagonal_tensor_train` | reduction | Contract the bonds of the mode diagonals, retaining every physical index. | `Structax.TensorTrain.diagonal` |
| `through_tensor_train_closure` | reduction | Contract an exact tensor-train closure when cheaper than its separate actions. | `Structax.Closure.through_a_form` |
| `trace_tensor_train` | reduction | Sum each core over its mode diagonal, then contract the transfer matrices. | `Structax.TensorTrain.trace` |
| `trace_tensor_train_product` | reduction | Contract a two-train trace through a two-bond environment without forming product cores. | `Structax.TensorTrain.trace_product` |

## `structax.structures.tiled`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `hermitian_selected_kernel` | fact | A principal restriction preserves Hermitian symmetry. | `Structax.Algebra.hermitian_congruence` |
| `positive_semidefinite_selected_kernel` | fact | A principal restriction preserves positive semidefiniteness. | `Structax.Algebra.posSemidef_congruence` |
| `diagonal_fourier_sandwich` | reduction | Read a Fourier sandwich at the paired row and column displacements. | `Structax.Tiled.diagonal_fourier_sandwich` |
| `diagonal_tiled_kernel` | reduction | Read k(xᵢ, yⱼ) at the paired indices of the requested diagonal. | `Structax.Tiled.diagonal_kernel` |
| `logdet_periodic_convolution` | reduction | Read the determinant from the spectrum with a rounding-level Hermitian check. | `Structax.Sparse.spectral_determinant` |
| `trace_tiled_kernel` | reduction | Sum paired diagonal entries in tiles, retaining scalar partial sums. | `Structax.Tiled.trace_kernel` |
| `select_tiled_kernel` | rewrite | Expose the point kernel on its selected row and column grids. | `Structax.Tiled.select_kernel` |
| `sparse_hadamard_tiled_kernel` | rewrite | Multiply the sparse entries by the paired kernel entries before summing duplicates. | `Structax.Tiled.sparse_hadamard_kernel` |

## `structax.structures.toeplitz.rules`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `hermitian_hadamard_toeplitz` | fact | Entrywise products of Hermitian lag matrices remain Hermitian. | `Matrix.IsHermitian.hadamard` |
| `positive_hadamard_toeplitz` | fact | The Schur product of two positive definite matrices is positive definite. | `Structax.BlockToeplitz.hadamard_posDef` |
| `semidefinite_hadamard_toeplitz` | fact | The Schur product of two positive semidefinite matrices is positive semidefinite. | `Structax.BlockToeplitz.hadamard_posSemidef` |
| `symmetric_hadamard_toeplitz` | fact | Entrywise products of symmetric lag matrices remain symmetric. | `Structax.BlockToeplitz.hadamard_symmetric` |
| `diagonal_grid` | reduction | The diagonal reads the corresponding signed or periodic lag entries. | `Structax.BlockToeplitz.lag_diagonal` |
| `diagonal_inverse_bccb` | reduction | Each inverse diagonal block is the average of the inverse Fourier blocks. | `Structax.BlockToeplitz.fourier_inverse_diagonal` |
| `diagonal_inverse_toeplitz` | reduction | Two endpoint solves and linear prefix sums give the main inverse diagonal. | `Structax.BlockToeplitz.inverse_diagonal` |
| `eigvals_bccb` | reduction | The multiset of eigenvalues is the union of the Fourier block spectra. | `Structax.BlockToeplitz.fourier_eigenvalues` |
| `logdet_bccb` | reduction | Positive Fourier blocks give log determinant as a sum of log eigenvalues. | `Structax.BlockToeplitz.fourier_det` |
| `norm_grid` | reduction | The Frobenius norm counts the multiplicity of every lag. | `Structax.BlockToeplitz.lag_frobenius` |
| `sample_bccb` | reduction | Apply Hermitian positive Fourier block square roots to isotropic noise. | `Structax.BlockToeplitz.fourier_covariance` |
| `sample_embedding` | reduction | Sample a verified positive circulant embedding and retain its leading coordinates. | `Structax.BlockToeplitz.embedding_covariance` |
| `sample_inverse_embedding` | reduction | A checked solve maps a covariance sample to an inverse-covariance sample. | `Structax.BlockToeplitz.precision_covariance` |
| `sample_toeplitz` | reduction | Apply the exact innovations root or adjoint whitening root, without a dense factor. | `Structax.BlockToeplitz.innovations_covariance` |
| `slogdet_bccb` | reduction | The determinant is the product of the Fourier block determinants. | `Structax.BlockToeplitz.fourier_det` |
| `solve_bccb` | reduction | Solve independent Fourier blocks and transform back to grid coordinates. | `Structax.BlockToeplitz.fourier_solve` |
| `svdvals_bccb` | reduction | The singular values are the sorted union of the Fourier block singular values. | `Structax.BlockToeplitz.fourier_singular_values` |
| `trace_grid` | reduction | The trace sums the zero-lag block diagonal once per grid point. | `Structax.BlockToeplitz.lag_trace` |
| `trace_inverse_bccb` | reduction | Sum the repeated inverse diagonal blocks. | `Structax.BlockToeplitz.inverse_trace` |
| `trace_inverse_toeplitz` | reduction | Sum the linear-time Gohberg–Semencul diagonal. | `Structax.BlockToeplitz.inverse_trace` |
| `add_bccb` | rewrite | Sums of matching periodic grids and scalar identities preserve Fourier blocks. | `Structax.BlockToeplitz.fourier_add` |
| `hadamard_grid` | rewrite | Matching signed or periodic lag grids close under entrywise products. | `Structax.BlockToeplitz.hadamard_lags` |
| `hadamard_toeplitz` | rewrite | Multiply the oriented first columns and rows without forming either matrix. | `Structax.BlockToeplitz.hadamard_toeplitz` |
| `multiply_bccb` | rewrite | Matching periodic grids multiply their Fourier blocks in order. | `Structax.BlockToeplitz.fourier_product` |
