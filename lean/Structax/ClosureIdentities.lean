module

public import Structax.Closure
public import Structax.Updates

public section

/-!
# Gaussian conditioning, Laplace cores and factored traces

The posterior covariance `K - K Xᴴ (X K Xᴴ + R)⁻¹ X K` of a Gaussian process or Kalman
update is the inverse of the precision update `K⁻¹ + Xᴴ R⁻¹ X`, and the pathwise
(Matheron) update `f + K Xᴴ (X K Xᴴ + R)⁻¹ (ε - X f)` of independent draws `f` and `ε`
has exactly that covariance. With `W = S Sᴴ`, the nonsymmetric Laplace matrix
`α I + β K W` has the determinant and inverse of the Hermitian core `I + (β / α) Sᴴ K S`.
A trace `tr(A⁻¹ M)` reads the eigenbasis or the Cholesky factor of `A` without forming
its inverse.
-/

open scoped Matrix Kronecker

namespace Structax.ClosureIdentities

variable {𝕜 n m r : Type*} [RCLike 𝕜]
variable [Fintype n] [DecidableEq n] [Fintype m] [DecidableEq m] [Fintype r] [DecidableEq r]

section Conditioning

/-- The covariance downdate is the inverse of the precision update. -/
theorem reverse_woodbury (K : Matrix n n 𝕜) (X : Matrix m n 𝕜) (R : Matrix m m 𝕜)
    (hK : IsUnit K.det) (hR : IsUnit R.det) (hS : IsUnit (X * K * Xᴴ + R)) :
    K - K * Xᴴ * (X * K * Xᴴ + R)⁻¹ * X * K = (K⁻¹ + Xᴴ * R⁻¹ * X)⁻¹ := by
  have hK' : IsUnit K⁻¹ := (Matrix.isUnit_iff_isUnit_det _).mpr (K.isUnit_nonsing_inv_det hK)
  have hR' : IsUnit R⁻¹ := (Matrix.isUnit_iff_isUnit_det _).mpr (R.isUnit_nonsing_inv_det hR)
  have hcore : IsUnit (R⁻¹⁻¹ + X * K⁻¹⁻¹ * Xᴴ) := by
    rwa [Matrix.nonsing_inv_nonsing_inv K hK, Matrix.nonsing_inv_nonsing_inv R hR, add_comm]
  rw [Matrix.add_mul_mul_inv_eq_sub K⁻¹ Xᴴ R⁻¹ X hK' hR' hcore,
    Matrix.nonsing_inv_nonsing_inv K hK, Matrix.nonsing_inv_nonsing_inv R hR, add_comm R]

/-- With independent `f ~ N(0, K)` and `ε ~ N(0, R)`, the pathwise update
`f + G (ε - X f)` for `G = K Xᴴ (X K Xᴴ + R)⁻¹` has covariance
`(I - G X) K (I - G X)ᴴ + G R Gᴴ`, which is the posterior covariance. -/
theorem matheron_covariance (K : Matrix n n 𝕜) (X : Matrix m n 𝕜) (R : Matrix m m 𝕜)
    (hK : K.IsHermitian) (hR : R.IsHermitian) (hS : IsUnit (X * K * Xᴴ + R).det) :
    (1 - K * Xᴴ * (X * K * Xᴴ + R)⁻¹ * X) * K * (1 - K * Xᴴ * (X * K * Xᴴ + R)⁻¹ * X)ᴴ +
        K * Xᴴ * (X * K * Xᴴ + R)⁻¹ * R * (K * Xᴴ * (X * K * Xᴴ + R)⁻¹)ᴴ =
      K - K * Xᴴ * (X * K * Xᴴ + R)⁻¹ * X * K := by
  set S := X * K * Xᴴ + R with hSdef
  set G := K * Xᴴ * S⁻¹ with hGdef
  have hSH : Sᴴ = S := by
    simp only [hSdef, Matrix.conjTranspose_add, Matrix.conjTranspose_mul,
      Matrix.conjTranspose_conjTranspose, hK.eq, hR.eq, Matrix.mul_assoc]
  have hGS : G * S = K * Xᴴ := by
    rw [hGdef, Matrix.mul_assoc (K * Xᴴ), Matrix.nonsing_inv_mul S hS, Matrix.mul_one]
  have hGX : (G * X)ᴴ = Xᴴ * Gᴴ := Matrix.conjTranspose_mul G X
  have hsplit : G * S * Gᴴ = G * X * K * Xᴴ * Gᴴ + G * R * Gᴴ := by
    rw [hSdef]
    simp only [Matrix.mul_add, Matrix.add_mul, Matrix.mul_assoc]
  calc (1 - G * X) * K * (1 - G * X)ᴴ + G * R * Gᴴ
      = K - G * X * K - K * Xᴴ * Gᴴ + (G * X * K * Xᴴ * Gᴴ + G * R * Gᴴ) := by
        rw [Matrix.conjTranspose_sub, Matrix.conjTranspose_one, hGX]
        simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one,
          Matrix.mul_assoc]
        abel
    _ = K - G * X * K := by
        rw [← hsplit, hGS]
        abel
    _ = K - K * Xᴴ * S⁻¹ * X * K := rfl

end Conditioning

section Laplace

omit [Fintype n] in
private lemma scale_identity (α β : 𝕜) (hα : α ≠ 0) (A : Matrix n n 𝕜) :
    α • (1 : Matrix n n 𝕜) + β • A = α • (1 + (β / α) • A) := by
  have h : α * (β / α) = β := by field_simp
  rw [smul_add, smul_smul, h]

private lemma det_right_core (K : Matrix n n 𝕜) (S : Matrix n r 𝕜) (c : 𝕜) :
    (1 + c • (K * (S * Sᴴ))).det = (1 + c • (Sᴴ * K * S)).det := by
  have h := Matrix.det_one_add_mul_comm (c • (K * S)) Sᴴ
  simpa only [Matrix.smul_mul, Matrix.mul_smul, Matrix.mul_assoc] using h

private lemma det_left_core (K : Matrix n n 𝕜) (S : Matrix n r 𝕜) (c : 𝕜) :
    (1 + c • (S * Sᴴ * K)).det = (1 + c • (Sᴴ * K * S)).det := by
  have h := Matrix.det_one_add_mul_comm (c • S) (Sᴴ * K)
  simpa only [Matrix.smul_mul, Matrix.mul_smul, Matrix.mul_assoc] using h

/-- Sylvester's determinant identity turns `α I + β K S Sᴴ` and `α I + β S Sᴴ K` into
the Hermitian core `I + (β / α) Sᴴ K S`, which is positive definite when `K` is
positive semidefinite and `β / α > 0`. -/
theorem sylvester_det (K : Matrix n n 𝕜) (S : Matrix n r 𝕜) (α β : 𝕜) (hα : α ≠ 0) :
    (α • 1 + β • (K * (S * Sᴴ))).det =
        α ^ Fintype.card n * (1 + (β / α) • (Sᴴ * K * S)).det ∧
      (α • 1 + β • (S * Sᴴ * K)).det =
        α ^ Fintype.card n * (1 + (β / α) • (Sᴴ * K * S)).det := by
  refine ⟨?_, ?_⟩
  · rw [scale_identity α β hα, Matrix.det_smul, det_right_core]
  · rw [scale_identity α β hα, Matrix.det_smul, det_left_core]

/-- The inverse of `α I + β K S Sᴴ` and of `α I + β S Sᴴ K` through the Hermitian core
`T = I + (β / α) Sᴴ K S`. -/
theorem sylvester_inverse (K : Matrix n n 𝕜) (S : Matrix n r 𝕜) (α β : 𝕜) (hα : α ≠ 0)
    (hT : IsUnit (1 + (β / α) • (Sᴴ * K * S)).det) :
    (α • 1 + β • (K * (S * Sᴴ)))⁻¹ =
        α⁻¹ • (1 - (β / α) • (K * S * (1 + (β / α) • (Sᴴ * K * S))⁻¹ * Sᴴ)) ∧
      (α • 1 + β • (S * Sᴴ * K))⁻¹ =
        α⁻¹ • (1 - (β / α) • (S * (1 + (β / α) • (Sᴴ * K * S))⁻¹ * Sᴴ * K)) := by
  have hT' : IsUnit (1 + (β / α) • (Sᴴ * K * S)) := (Matrix.isUnit_iff_isUnit_det _).mpr hT
  refine ⟨?_, ?_⟩
  · have hA : IsUnit (1 + (β / α) • (K * (S * Sᴴ))).det := by rwa [det_right_core]
    have w := Matrix.add_mul_mul_inv_eq_sub (1 : Matrix n n 𝕜) ((β / α) • (K * S))
      (1 : Matrix r r 𝕜) Sᴴ isUnit_one isUnit_one
      (by simpa only [inv_one, Matrix.mul_one, Matrix.mul_smul, Matrix.mul_assoc] using hT')
    rw [scale_identity α β hα, Structax.Closure.solve_weighted _ α hα hA]
    congr 1
    simpa only [inv_one, Matrix.mul_one, Matrix.one_mul, Matrix.smul_mul, Matrix.mul_smul,
      Matrix.mul_assoc] using w
  · have hA : IsUnit (1 + (β / α) • (S * Sᴴ * K)).det := by rwa [det_left_core]
    have w := Matrix.add_mul_mul_inv_eq_sub (1 : Matrix n n 𝕜) ((β / α) • S)
      (1 : Matrix r r 𝕜) (Sᴴ * K) isUnit_one isUnit_one
      (by simpa only [inv_one, Matrix.mul_one, Matrix.mul_smul, Matrix.mul_assoc] using hT')
    rw [scale_identity α β hα, Structax.Closure.solve_weighted _ α hα hA]
    congr 1
    simpa only [inv_one, Matrix.mul_one, Matrix.one_mul, Matrix.smul_mul, Matrix.mul_smul,
      Matrix.mul_assoc] using w

end Laplace

section Trace

/-- In an invertible eigenbasis, `tr(A⁻¹ M)` weights the diagonal of `X⁻¹ M X` by the
reciprocal eigenvalues. -/
theorem trace_in_eigenbasis (X M : Matrix n n 𝕜) (d : n → 𝕜) (hX : IsUnit X.det)
    (hd : ∀ i, d i ≠ 0) :
    ((X * Matrix.diagonal d * X⁻¹)⁻¹ * M).trace = ∑ i, (d i)⁻¹ * (X⁻¹ * M * X) i i := by
  have hinv : (X * Matrix.diagonal d * X⁻¹)⁻¹ =
      X * Matrix.diagonal (fun i ↦ (d i)⁻¹) * X⁻¹ := by
    apply Matrix.inv_eq_right_inv
    have hone : Matrix.diagonal d * Matrix.diagonal (fun i ↦ (d i)⁻¹) = 1 := by
      rw [Matrix.diagonal_mul_diagonal, ← Matrix.diagonal_one]
      congr 1
      funext i
      exact mul_inv_cancel₀ (hd i)
    calc X * Matrix.diagonal d * X⁻¹ * (X * Matrix.diagonal (fun i ↦ (d i)⁻¹) * X⁻¹)
        = X * (Matrix.diagonal d * (X⁻¹ * X) * Matrix.diagonal (fun i ↦ (d i)⁻¹)) * X⁻¹ := by
          simp only [Matrix.mul_assoc]
      _ = 1 := by
          rw [Matrix.nonsing_inv_mul X hX, Matrix.mul_one, hone, Matrix.mul_one,
            Matrix.mul_nonsing_inv X hX]
  rw [hinv]
  calc (X * Matrix.diagonal (fun i ↦ (d i)⁻¹) * X⁻¹ * M).trace
      = (X * (Matrix.diagonal (fun i ↦ (d i)⁻¹) * (X⁻¹ * M))).trace := by
        simp only [Matrix.mul_assoc]
    _ = (Matrix.diagonal (fun i ↦ (d i)⁻¹) * (X⁻¹ * M * X)).trace := by
        rw [Matrix.trace_mul_comm X]
        simp only [Matrix.mul_assoc]
    _ = ∑ i, (d i)⁻¹ * (X⁻¹ * M * X) i i := by
        rw [Structax.Closure.trace_diagonal_mul]
        rfl

/-- A unitary eigenbasis reads the diagonal of `Qᴴ M Q`. -/
theorem trace_in_unitary_eigenbasis (Q M : Matrix n n 𝕜) (d : n → 𝕜) (hQ : Qᴴ * Q = 1)
    (hd : ∀ i, d i ≠ 0) :
    ((Q * Matrix.diagonal d * Qᴴ)⁻¹ * M).trace = ∑ i, (d i)⁻¹ * (Qᴴ * M * Q) i i := by
  have hinv : Q⁻¹ = Qᴴ := Matrix.inv_eq_left_inv hQ
  simpa only [hinv] using
    trace_in_eigenbasis Q M d (Matrix.isUnit_det_of_left_inverse hQ) hd

omit [DecidableEq n] [DecidableEq m] [DecidableEq r] in
private lemma trace_conjTranspose_mul (A B : Matrix n m 𝕜) :
    (Aᴴ * B).trace = ∑ i, ∑ j, star (A i j) * B i j := by
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.conjTranspose_apply]
  exact Finset.sum_comm

omit [DecidableEq m] [DecidableEq r] in
/-- With `A = L Lᴴ`, `tr(A⁻¹ R Rᴴ) = ‖L⁻¹ R‖²_F`, one triangular solve per column of `R`. -/
theorem trace_cholesky_gram (L : Matrix n n 𝕜) (R : Matrix n r 𝕜) :
    ((L * Lᴴ)⁻¹ * (R * Rᴴ)).trace = ∑ i, ∑ j, star ((L⁻¹ * R) i j) * (L⁻¹ * R) i j := by
  have h : L⁻¹ᴴ * L⁻¹ * (R * Rᴴ) = L⁻¹ᴴ * (L⁻¹ * R) * Rᴴ := by
    simp only [Matrix.mul_assoc]
  rw [Matrix.mul_inv_rev, ← Matrix.conjTranspose_nonsing_inv, h,
    Matrix.trace_mul_comm (L⁻¹ᴴ * (L⁻¹ * R)) Rᴴ, ← Matrix.mul_assoc,
    ← Matrix.conjTranspose_mul, trace_conjTranspose_mul]

end Trace

end Structax.ClosureIdentities
