# Rules and theorems

Structax has 526 default rules, each one fact of numerical linear algebra,
and the planner combines them. Every name in a plan tree printed by `sx.explain` is a
row of this page. Each rule cites a Lean 4 theorem: 514 cite one of the
375 theorems in the Structax library under `lean/`, and 12 cite
Mathlib directly. The library has no `sorry` and no new axioms; see
[Lean proofs](lean-proofs.md).

This page is generated from `structax.rules.default_rules` and the Lean library.

| Kind | Rules | Meaning |
|---|---|---|
| `rewrite` | 22 | Offers an equal expression to choose from |
| `factorization` | 97 | Computes an equal operator of a named form |
| `reduction` | 268 | Answers a query from smaller queries |
| `fact` | 62 | Infers a property |
| `derivative` | 39 | Gives the cotangent of a query |
| `tangent` | 38 | Gives the tangent of a query |

## Lean modules

| Module | Theorems |
|---|---|
| `Structax.Algebra` | 25 |
| `Structax.AlgebraExtra` | 6 |
| `Structax.BlockBanded` | 21 |
| `Structax.Closure` | 61 |
| `Structax.ConditionNumber` | 5 |
| `Structax.Dense` | 9 |
| `Structax.Derivatives` | 19 |
| `Structax.Diagonal` | 1 |
| `Structax.Displacement` | 8 |
| `Structax.Estimators` | 3 |
| `Structax.Functions` | 11 |
| `Structax.Hierarchical` | 10 |
| `Structax.InverseCancellation` | 2 |
| `Structax.Kron` | 1 |
| `Structax.KronBlock` | 3 |
| `Structax.Krylov` | 6 |
| `Structax.KrylovSolvers` | 8 |
| `Structax.LTI` | 6 |
| `Structax.PolarWY` | 6 |
| `Structax.Preconditioning` | 4 |
| `Structax.RandNLA` | 1 |
| `Structax.SamplingLsq` | 4 |
| `Structax.Schur` | 6 |
| `Structax.SelectionLowRank` | 19 |
| `Structax.Semiseparable` | 13 |
| `Structax.Separable` | 4 |
| `Structax.SoundnessExtra` | 16 |
| `Structax.Sparse` | 20 |
| `Structax.Spectral` | 18 |
| `Structax.SpectralExtra` | 15 |
| `Structax.Structured` | 26 |
| `Structax.TensorTrain` | 5 |
| `Structax.Tiled` | 5 |
| `Structax.Updates` | 8 |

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
| `matrix_function_diagonal_pullback` | derivative | Transpose the requested entry contraction of the Fréchet derivative. | `Structax.Functions.frechet_block` |
| `matrix_function_pullback` | derivative | Transpose the Fréchet action with the spectral data held fixed. | `Structax.Derivatives.function` |
| `matrix_function_quad_pullback` | derivative | Transpose the requested entry contraction of the Fréchet derivative. | `Structax.Functions.frechet_block` |
| `matrix_function_trace_pullback` | derivative | Transpose the requested entry contraction of the Fréchet derivative. | `Structax.Functions.frechet_block` |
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

## `structax.functions.matrix_functions.krylov`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `lanczos_hermitian_domain` | fact | Lanczos builds a Hermitian compression of its operand. | `Structax.Functions.lanczos_hermitian_domain` |
| `lanczos_nonnegative_domain` | fact | A compression of a positive semidefinite operand has nonnegative eigenvalues. | `Structax.Functions.lanczos_nonnegative_domain` |
| `lanczos_nonzero_domain` | fact | The spectrum of a Hermitian invertible operand is real and nonzero. | `Structax.Functions.lanczos_nonzero_domain` |
| `lanczos_positive_domain` | fact | A compression of a positive definite operand has positive eigenvalues. | `Structax.Functions.lanczos_positive_domain` |
| `apply_function_lanczos` | reduction | Use a Lanczos projection of f(A) with an indicator from successive projections. | `Structax.Functions.lanczos_action` |
| `trace_function_slq` | reduction | Estimate tr f(A) by Gauss quadrature of independent sign probes. | `Structax.Functions.slq_trace` |

## `structax.functions.matrix_functions.taylor`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `apply_taylor_exp` | reduction | Apply exp(A) with scaled Taylor steps and only actions of A. | `Structax.SpectralExtra.exp_action` |
| `augmented_phi_action` | reduction | Evaluate the φ-sum by a Taylor action of a block augmentation with a nilpotent shift. | `Structax.SpectralExtra.phi_power` |

## `structax.functions.spectral`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `eigenpairs_pullback` | derivative | Transpose the Hermitian eigenpair variation in the real inner product. | `Structax.Derivatives.eigenpairs` |
| `singular_triplets_pullback` | derivative | Transpose the thin SVD variation in the real inner product. | `Structax.Derivatives.singular_triplets` |
| `hermitian_pencil` | fact | Both members of a Hermitian pencil are Hermitian. | `Structax.SpectralExtra.pencil` |
| `positive_pencil_metric` | fact | A definite pencil has a positive definite metric. | `Structax.SpectralExtra.pencil` |
| `arnoldi_eigenpairs` | reduction | Find extreme Ritz pairs by Arnoldi or thick-restarted Krylov–Schur. | `Structax.Spectral.arnoldi_eigenpairs` |
| `exact_singular_triplets` | reduction | Read the thin SVD and verify both singular-vector equations on the operator. | `Structax.Dense.svd` |
| `general_eigenpairs` | reduction | Back-substitute Schur eigenvectors and check them on the original operator. | `Structax.Spectral.eigenpairs_schur` |
| `generalized_eigenpairs` | reduction | Use a congruence pencil and back-transform to metric-orthonormal eigenvectors. | `Structax.SpectralExtra.pencil` |
| `generalized_lobpcg_eigenpairs` | reduction | Find the extreme generalized Ritz pairs using actions of both pencil members. | `Structax.SpectralExtra.pencil` |
| `hermitian_eigenpairs` | reduction | Read an orthonormal eigenbasis, and check Hermiticity and the eigenpair equations. | `Structax.Dense.eigh` |
| `lanczos_eigenpairs` | reduction | Read the extreme Ritz pairs from the Hermitian Lanczos iteration. | `Structax.Spectral.lanczos_eigenpairs` |
| `lobpcg_eigenpairs` | reduction | Read the extreme Ritz pairs from a preconditioned Hermitian block iteration. | `Structax.Spectral.lobpcg_eigenpairs` |
| `project_arnoldi` | reduction | Verify the Arnoldi relation on the unrestarted, reorthogonalized basis. | `Structax.SpectralExtra.projection` |
| `project_lanczos` | reduction | Verify the Lanczos relation and tridiagonal structure on the active basis. | `Structax.SpectralExtra.projection` |
| `randomized_singular_triplets` | reduction | Read the thin triplets of the same keyed projection used by randomized svdvals. | `Structax.Dense.svd` |
| `eigenpairs_tangent` | tangent | Differentiate the Hermitian eigenpair equations with the eigenbasis held fixed. | `Structax.Derivatives.eigenpairs` |
| `singular_triplets_tangent` | tangent | Differentiate the two singular-vector equations with both bases held fixed. | `Structax.Derivatives.singular_triplets` |

## `structax.preconditioning`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `adi_pullback` | derivative | Solve the adjoint equation using conjugated shifts. | `Structax.Derivatives.apply` |
| `inverse_graph_pullback` | derivative | Pair the same colored inverse probes with -A⁻¹ dA A⁻¹. | `Structax.Preconditioning.probe_inverse_pullback` |
| `diagonal_graph` | reduction | Exact diagonal under the supplied sparsity promise, with one product per color. | `Structax.Preconditioning.probe_sparse` |
| `diagonal_inverse_graph` | reduction | Approximate the inverse diagonal by probing the coefficient's graph. | `Structax.Preconditioning.probe_inverse` |
| `solve_adi` | reduction | Solve a weighted Kronecker sum by alternating shifted axis solves. | `Structax.Preconditioning.adi_step` |
| `inverse_graph_tangent` | tangent | Recover each colored entry of -A⁻¹ dA A⁻¹ using equation-based solves. | `Structax.Preconditioning.probe_inverse_pullback` |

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
| `slogdet_weighted` | reduction | det(c A) = cⁿ det A, for a sum of one term. | `Structax.Closure.det_smul` |

## `structax.rules.closure_diag`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `inverse_diagonal_form` | factorization | A reciprocal diagonal form lets diagonal algebra compose through Schur complements. | `Structax.Closure.diagonal_inverse_diagonal` |
| `diagonal_blocks` | reduction | Read each intersected diagonal block and fill gaps with zeros. | `Matrix.blockDiagonal'_apply` |
| `diagonal_by_columns` | reduction | A[i, j] = eᵢᵀ A eⱼ, one product per entry, as a map over the columns. | `Matrix.mulVec_single_one` |
| `diagonal_hadamard` | reduction | An entrywise product is the product of the two diagonals at the same offset. | `Matrix.hadamard_apply` |
| `diagonal_inverse_diagonal` | reduction | Reciprocate the checked diagonal, including composite diagonal expressions. | `Structax.Closure.diagonal_inverse_diagonal` |
| `diagonal_kron` | reduction | For square parts, diag(A ⊗ B) = diag A ⊗ diag B, and diag(A ⊕ B) concatenates. | `Structax.Closure.diag_kron` |
| `diagonal_kron_entries` | reduction | Decode the rows and columns of an offset diagonal on their own Kronecker grids. | `Matrix.kronecker_apply` |
| `diagonal_outer` | reduction | Diagonal outer factors scale the corresponding entries of the inner diagonal. | `Structax.Closure.diagonal_outer` |
| `diagonal_permutation_conjugate` | reduction | A permutation conjugation permutes the diagonal in the same orientation. | `Structax.Closure.diag_selected_principal` |
| `diagonal_product_entries` | reduction | Contract each selected row and column of a product across one shared dimension. | `Matrix.mul_apply` |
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

## `structax.rules.kron_block`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `kron_diagonal_to_stack` | factorization | A diagonal Kronecker axis gives one block per coordinate on that axis. | `Structax.KronBlock.diagonal_kron_blockwise` |
| `query_kron_blocks` | reduction | A permutation preserves determinants and moves the samples and diagonal entries of the direct sum back to the original order. | `Structax.KronBlock.permute_kron_diagonal_blockwise` |
| `distribute_kron_lowrank_over_diagonal` | rewrite | Distribute one axis into a diagonal Kronecker term and explicit low-rank products. | `Structax.KronBlock.split_axis_lowrank` |

## `structax.rules.kronecker_exponential`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `kronecker_exponential_pullback` | derivative | Transpose the product rule using the same two fixed exponential factors. | `Structax.AlgebraExtra.exp_kronecker_sum` |
| `exponential_kronecker_sum` | reduction | The exponential of independent Kronecker-axis terms factors across the axes. | `Structax.AlgebraExtra.exp_kronecker_sum` |
| `kronecker_exponential_tangent` | tangent | Differentiate each exponential on its own axis and apply the product rule. | `Structax.AlgebraExtra.exp_kronecker_sum` |

## `structax.rules.least_squares`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `lstsq_coupled_qr` | reduction | For [A B] with local columns B, solve the orthogonal remainder for x and then recover each local y by triangular substitution. | `Structax.SamplingLsq.coupled_qr` |
| `lstsq_stack` | reduction | Fit each block of the rectangular direct sum to its rows of the right-hand side. | `Structax.SamplingLsq.lstsq_stack` |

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
| `lstsq_ridge` | reduction | A vertical diagonal penalty contributes Dᴴ D to the normal equations. | `Structax.SelectionLowRank.ridge_normal` |
| `lstsq_right_diagonal` | reduction | For a full-column-rank A and invertible D, (A D)⁺ b = D⁻¹ A⁺ b. | `Structax.SelectionLowRank.scaled_lstsq` |
| `root_from_form` | reduction | Read the square factor of A = S Sᴴ. | `Structax.SelectionLowRank.root_read` |
| `root_qr` | reduction | Explicit QRCholesky selects the stacked-root QR factorization. | `Structax.SelectionLowRank.root_read` |
| `sample_psd_contraction` | reduction | A checked PSD diagonal contraction samples through its safely scaled thin factor. | `Structax.SelectionLowRank.psd_diagonal` |
| `sample_psd_diagonal` | reduction | A PSD diagonal samples with a safe square root, including exact zero variances. | `Structax.SelectionLowRank.psd_diagonal` |
| `qr_root_tangent` | tangent | dS = S Φ(S⁻¹ dA S⁻ᴴ), so a zero central weight still contributes its exact dA. | `Structax.SelectionLowRank.root_differential` |
| `root_tangent` | tangent | Differentiate the chosen square-root factorization in forward mode. | `Structax.SelectionLowRank.root_differential` |

## `structax.rules.lowrank_complement`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `lowrank_complement_diagonal_pullback` | derivative | Send the negated diagonal cotangent to the inverse. | `Structax.AlgebraExtra.lowrank_inverse_complement` |
| `lowrank_complement_pullback` | derivative | Pair dA with the two inverse actions, using the complement for the RHS. | `Structax.AlgebraExtra.lowrank_inverse_complement` |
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
| `solve_bicgstab` | reduction |  | `Structax.KrylovSolvers.bicgstab_exact_solution` |
| `solve_block_cg` | reduction |  | `Structax.KrylovSolvers.block_cg_residual` |
| `solve_block_gmres` | reduction |  | `Structax.KrylovSolvers.block_gmres_residual` |
| `solve_chebyshev` | reduction |  | `Structax.KrylovSolvers.chebyshev_residual_identity` |
| `solve_flexible_cg` | reduction |  | `Structax.KrylovSolvers.flexible_cg_residual` |
| `solve_flexible_gmres` | reduction |  | `Structax.KrylovSolvers.flexible_gmres_residual` |
| `solve_minres` | reduction | A⁻¹ b by MINRES with a positive definite preconditioner and a true residual check. | `Structax.Krylov.minres_rotation` |
| `trace_hutchinson` | reduction | tr A = E[zᴴ A z] for z of independent random signs, estimated by the mean over the probes. | `Structax.Estimators.trace_hutchinson` |
| `trace_hutchpp` | reduction | tr A = tr(Qᴴ A Q) + tr((I − Q Qᴴ) A (I − Q Qᴴ)) for Q an orthonormal basis of the range of A S, with S a third of the probes; the first term is exact and the second is Hutchinson's estimate from another third. | `Structax.Estimators.control_variate` |
| `trace_xtrace` | reduction | Estimate tr A from exchangeable leave-one-out range projectors. | `Structax.Estimators.control_variate` |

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
| `cross_columns` | factorization | Multiply two packed panels as Vᴴ U. | `Structax.PolarWY.panel_cross` |
| `pack_columns` | factorization | Form a row of stored column blocks by concatenating its weighted columns. | `Structax.PolarWY.panel_entries` |
| `apply_compact_wy` | reduction | Apply I − U T Vᴴ with T the inverse of I + strictUpper(Vᴴ U). | `Structax.PolarWY.wy_append` |
| `apply_polar` | reduction | Apply the thin polar factor U Vᴴ of X without forming its Gram matrix. | `Structax.PolarWY.polar` |
| `trace_sqrt_gram` | reduction | The trace of the square root of a Gram matrix is the sum of the singular values. | `Structax.PolarWY.trace_sqrt_gram` |
| `polar_tangent` | tangent | Solve the polar Sylvester equation in the held singular bases. | `Structax.PolarWY.sylvester` |

## `structax.rules.randnla`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `trace_log_slq_pullback` | derivative | Differentiate the same fixed-key log quadrature through the operand. | `Structax.Derivatives.log_gauss_quadrature` |
| `shared_lanczos` | reduction | Reuse one Lanczos projection for log determinant variants with the same key. | `Structax.Spectral.logdet_slq` |
| `shared_probes` | reduction | Share the probe block and its image, retaining each query’s diagnostics. | `Structax.RandNLA.shared_probe_linearity` |
| `trace_log_slq` | reduction | Estimate tr(log A) with the same quadrature as logdet(A). | `Structax.Spectral.logdet_slq` |
| `trace_log_slq_tangent` | tangent | Forward variation of the same fixed-key log quadrature. | `Structax.Derivatives.log_gauss_quadrature` |

## `structax.rules.rewrites`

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
| `solve_stein_schur` | reduction | Reduce the row-major Stein equation to one Schur basis. | `Structax.Schur.solve_stein_schur` |
| `solve_sylvester_hessenberg_schur` | reduction | Hessenberg–Schur on either choice of Hessenberg axis of a Kronecker sum. | `Structax.Schur.solve_sylvester_hessenberg_schur` |
| `solve_sylvester_schur` | reduction | Bartels–Stewart on the Schur forms of both axes of a Kronecker sum. | `Structax.Schur.solve_sylvester_schur` |

## `structax.rules.selection`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `select_contiguous` | factorization | A contiguous principal submatrix retains its bands or displacement generators. | `Structax.SelectionLowRank.slice_entries` |
| `select_diagonal` | factorization | Distinct principal selection of a diagonal is the selected diagonal. | `Structax.SelectionLowRank.select_diagonal` |
| `select_lowrank` | factorization | R U C Vᴴ Sᴴ = (R U) C (S V)ᴴ; only thin selected factors are stored. | `Structax.SelectionLowRank.select_lowrank` |
| `query_selected_leaf` | reduction | Queries on a contiguous submatrix use the extracted structured leaf. | `Structax.SelectionLowRank.slice_entries` |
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
| `shared_unitary_basis` | fact | A product of conjugates and any scalar shifts share the unitary basis. | `Structax.AlgebraExtra.unitary_shift` |
| `unitary_adjoint_pair` | fact | A unitary and its adjoint are inverse factors. | `Structax.AlgebraExtra.unitary_cancel` |
| `cancel_unitary` | factorization | A unitary times its adjoint is the identity. | `Structax.AlgebraExtra.unitary_cancel` |
| `factor_shared_unitary_basis` | factorization | Multiply the diagonal cores of products and shift them by wI in the same basis. | `Structax.AlgebraExtra.unitary_shift` |
| `apply_product_with_unitary_pair` | reduction | An adjacent unitary pair in a product acts as identity. | `Structax.AlgebraExtra.unitary_cancel` |
| `apply_unitary_cancellation` | reduction | U Uᴴ and Uᴴ U both act as identity for square unitary U. | `Structax.AlgebraExtra.unitary_cancel` |

## `structax.structures.block_banded.rules`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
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
| `least_squares_banded` | reduction | Use thin QR for a full-column-rank fit, or thin LQ for a full-row-rank fit. | `Structax.BlockBanded.banded_lstsq` |
| `logdet_structured_block_bidiagonal` | reduction | Positive definite block triangles have positive definite diagonal blocks. | `Structax.BlockBanded.structured_bidiagonal_det` |
| `slogdet_banded_q` | reduction | Each plane rotation has determinant one. | `Structax.BlockBanded.rotation_det` |
| `slogdet_block_bidiagonal` | reduction | The determinant is the product of the scalar triangular pivots. | `Structax.BlockBanded.bidiagonal_det` |
| `slogdet_structured_block_bidiagonal` | reduction | The determinant is the product of the diagonal-block determinants. | `Structax.BlockBanded.structured_bidiagonal_det` |
| `solve_block_bidiagonal` | reduction | Solve a block bidiagonal system by forward or backward substitution. | `Structax.BlockBanded.bidiagonal_solve` |
| `solve_cyclic_reduction` | reduction | Eliminate all odd block rows together and recover them after solving the even rows. | `Structax.BlockBanded.cyclic_reduction` |
| `solve_dplr_block_bidiagonal` | reduction | Solve diagonal pivots with diagonal plus low-rank off-diagonal blocks. | `Structax.BlockBanded.structured_cyclic_reduction` |
| `solve_structured_block_bidiagonal` | reduction | Substitute using each block's own solve and action. | `Structax.BlockBanded.bidiagonal_solve` |
| `through_block_closure` | reduction | Evaluate a query on an equal packed band or aligned direct sum. | `Structax.Closure.through_a_form` |
| `trace_bidiagonal_inverse_product` | reduction | The trace of A⁻¹ B uses only their matching triangular diagonal blocks. | `Structax.BlockBanded.triangular_inverse_trace` |
| `trace_block_bidiagonal` | reduction | The trace of a block triangle sums the traces of its diagonal blocks. | `Structax.BlockBanded.bidiagonal_trace` |
| `empty_block_banded` | rewrite | The empty square map is the identity. | `Structax.Semiseparable.empty_eq_identity` |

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
| `hss_ulv` | factorization | Rotate away the external column basis, then eliminate the decoupled rows. | `Structax.Hierarchical.hss_ulv` |
| `shifted_hierarchy_form` | factorization | A hierarchy with an absorbed diagonal shift inherits the hierarchy's exact forms. | `Structax.Structured.through_combined_leaf` |
| `sum_hodlr_diagonal` | factorization | Absorb a weighted diagonal shift into the diagonal leaves of a HODLR matrix. | `Structax.Hierarchical.absorb_diagonal` |
| `sum_hss_diagonal` | factorization | Absorb a weighted diagonal shift into the diagonal leaves of an HSS matrix. | `Structax.Hierarchical.absorb_diagonal` |
| `diagonal_hierarchical` | reduction | The main diagonal lies entirely in the stored diagonal blocks. | `Structax.Hierarchical.diagonal` |
| `logdet_hss` | reduction | Factor the exact sibling bases to check positive definiteness for logdet. | `Structax.Hierarchical.hss_logdet` |
| `slogdet_hodlr_root` | reduction | Only the triangular leaf and core factors contribute to the determinant. | `Structax.Hierarchical.hodlr_root_det` |
| `slogdet_hss_ulv` | reduction | Multiply pivot and unitary phases, and add local log-magnitudes. | `Structax.Hierarchical.hss_ulv_det` |
| `solve_hodlr_root` | reduction | Invert each local triangular factor in reverse product order. | `Structax.Hierarchical.hodlr_root_solve` |
| `solve_hss_ulv` | reduction | Sweep the local eliminations up to the root and recover the solution. | `Structax.Hierarchical.hss_ulv_solve` |
| `through_shifted_hierarchy` | reduction | Evaluate a query on the hierarchy after absorbing its diagonal shift. | `Structax.Closure.through_a_form` |
| `trace_hierarchical` | reduction | Add the traces of the diagonal blocks. | `Structax.Hierarchical.trace` |

## `structax.structures.lti_ssm.rules`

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
| `solve_lti_scan` | reduction | Solve the triangular recurrence by dividing by its constant pivot. | `Structax.LTI.recurrence_toeplitz` |
| `trace_lti` | reduction | The trace is the main diagonal entry times the sequence length. | `Structax.LTI.trace_constant` |

## `structax.structures.semiseparable.rules`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `mirrored_semiseparable_is_hermitian` | fact | A real diagonal and adjoint strict triangles give a Hermitian matrix. | `Structax.Semiseparable.hermitian_of_mirrored` |
| `cholesky_semiseparable` | factorization | Compute L Lᴴ by carrying the rank-sized Gram matrix of the eliminated columns. | `Structax.Semiseparable.cholesky` |
| `shifted_semiseparable_form` | factorization | A semiseparable matrix with its diagonal shift absorbed retains its exact forms. | `Structax.Structured.through_combined_leaf` |
| `sum_semiseparable_diagonal` | factorization | A diagonal shift changes only the diagonal of a semiseparable matrix. | `Structax.Semiseparable.absorb_diagonal` |
| `apply_semiseparable_diagonal` | reduction | Apply the generators using associative composition of diagonal affine steps. | `Structax.Semiseparable.affine_scan_assoc` |
| `diagonal_inv_semiseparable` | reduction | Accumulate the squared norms of columns of L⁻¹ with a backward state Gramian. | `Structax.Semiseparable.inverse_diagonal` |
| `diagonal_semiseparable` | reduction | The main diagonal is stored directly. | `Structax.Semiseparable.diagonal` |
| `logabsdet_semiseparable_triangular` | reduction | The log absolute determinant is the sum of the log absolute pivots. | `Structax.Semiseparable.triangular_det` |
| `logdet_semiseparable_triangular` | reduction | A Hermitian triangle is diagonal, with log det given by its positive pivots. | `Structax.Semiseparable.triangular_logdet` |
| `slogdet_semiseparable_triangular` | reduction | The determinant of a triangle is the product of its pivots. | `Structax.Semiseparable.triangular_det` |
| `solve_semiseparable_triangular` | reduction | Eliminate local blocks, then propagate their rank-sized boundary states. | `Structax.Semiseparable.chunked_triangular_solve` |
| `substitute_semiseparable_triangular` | reduction | Substitute row by row when no chunk decomposition was requested. | `Structax.Semiseparable.triangular_solve` |
| `through_shifted_semiseparable` | reduction | Evaluate a query on a semiseparable matrix with the shift absorbed. | `Structax.Closure.through_a_form` |
| `trace_semiseparable` | reduction | Sum the stored diagonal. | `Structax.Semiseparable.trace` |
| `empty_semiseparable` | rewrite | The unique linear map on the zero-dimensional space is the identity. | `Structax.Semiseparable.empty_eq_identity` |
| `fuse_semiseparable_bands` | rewrite | Add bands to the diagonal and independent generator states for the two sides. | `Structax.Semiseparable.add_banded` |

## `structax.structures.sparse_direct.analysis`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `diagonal_static_sparse` | reduction | Gather the stored diagonal and fill absent entries with zeros. | `Structax.Sparse.diagonal` |

## `structax.structures.sparse_direct.factor`

| Rule | Kind | Statement | Lean theorem |
|---|---|---|---|
| `sparse_cholesky` | factorization | Eliminate the permuted Hermitian matrix by sparse Cholesky. | `Structax.Sparse.cholesky` |
| `sparse_ldlt` | factorization | Eliminate a Hermitian matrix by unpivoted sparse LDLᴴ. | `Structax.Sparse.ldlt` |
| `sparse_ldlt_root` | factorization | Use X diag(√D) as a root of X D Xᴴ when D is positive. | `Structax.Sparse.ldlt_root` |
| `sparse_lu` | factorization | Eliminate a general matrix using structural matching and fixed permutations. | `Structax.Sparse.lu` |
| `inertia_from_congruence` | reduction | A congruence with an invertible basis preserves the signs of the spectrum. | `Structax.Closure.inertia` |
| `slogdet_sparse_triangular` | reduction | The determinant of a sparse triangular factor is the product of its diagonal. | `Structax.Sparse.triangular_det` |
| `solve_sparse_triangular` | reduction | Substitute once over the stored entries, in the factor's orientation. | `Structax.Sparse.triangular_solve` |
| `assemble_sparse_product` | rewrite | Accumulate each static product along its matching inner coordinates. | `Structax.Sparse.assemble_product` |
| `assemble_sparse_sum` | rewrite | Assemble weighted sums and block grids on their union of static supports. | `Structax.Sparse.assemble_structures` |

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

## `structax.structures.tensor_train`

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
| `diagonal_fourier_sandwich` | reduction | Read a Fourier sandwich at the paired row and column displacements. | `Structax.Tiled.diagonal_fourier_sandwich` |
| `diagonal_tiled_kernel` | reduction | Read k(xᵢ, yⱼ) at the paired indices of the requested diagonal. | `Structax.Tiled.diagonal_kernel` |
| `logdet_periodic_convolution` | reduction | Read the determinant from the spectrum with a rounding-level Hermitian check. | `Structax.Sparse.spectral_determinant` |
| `trace_tiled_kernel` | reduction | Sum paired diagonal entries in tiles, retaining scalar partial sums. | `Structax.Tiled.trace_kernel` |
| `select_tiled_kernel` | rewrite | Expose the point kernel on its selected row and column grids. | `Structax.Tiled.select_kernel` |
| `sparse_hadamard_tiled_kernel` | rewrite | Multiply the sparse entries by the paired kernel entries before summing duplicates. | `Structax.Tiled.sparse_hadamard_kernel` |
