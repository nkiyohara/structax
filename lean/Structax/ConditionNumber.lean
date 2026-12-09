module

public import Mathlib.Analysis.CStarAlgebra.Basic
public import Mathlib.Analysis.CStarAlgebra.Matrix
public import Mathlib.Tactic

public section

/-! # Algebra of induced condition numbers

The norm hypotheses are explicit: a unitary has norm one in the spectral norm,
not in every induced norm. Tensor multiplicativity likewise applies to induced
1- and 2-norms, rather than arbitrary submultiplicative norms.
-/

namespace Structax.ConditionNumber

/-- The condition number associated with a norm and a supplied inverse. -/
def condition {M : Type*} (N : M → ℝ) (A B : M) : ℝ := N A * N B

/-- In a nontrivial C⋆-algebra (in particular for the spectral operator norm),
a unitary and its inverse have condition number one. -/
theorem cond_unitary_eq_one {M : Type*} [NormedRing M] [StarRing M]
    [CStarRing M] [Nontrivial M] (U : unitary M) :
    condition norm (U : M) (star (U : M)) = 1 := by
  simp [condition, norm_star, CStarRing.norm_coe_unitary]

/-- A normalized induced norm assigns condition number one to the identity. -/
theorem cond_identity_eq_one {M : Type*} [One M] (N : M → ℝ)
    (h : N 1 = 1) : condition N 1 1 = 1 := by
  simp [condition, h]

/-- Submultiplicativity and a right inverse imply the lower bound one. -/
theorem cond_lower_bound_one {M : Type*} [Monoid M] (N : M → ℝ)
    (hn : N 1 = 1) (hm : ∀ A B, N (A * B) ≤ N A * N B)
    (A B : M) (hi : A * B = 1) : 1 ≤ condition N A B := by
  have h := hm A B
  simpa [condition, hi, hn] using h

/-- Scaling the matrix and inverse by reciprocal nonzero real magnitudes cancels. -/
lemma cond_scale_invariant {M : Type*} [MulAction ℝ M]
    (N : M → ℝ) (hN : ∀ c A, N (c • A) = |c| * N A)
    (c : ℝ) (hc : c ≠ 0) (A B : M) :
    condition N (c • A) (c⁻¹ • B) = condition N A B := by
  simp only [condition, hN, abs_inv]
  have ha : |c| ≠ 0 := abs_ne_zero.mpr hc
  field_simp

/-- Multiplicative tensor norms give multiplicative condition numbers whenever
both the operator and inverse factor as tensor products. -/
theorem cond_kronecker_mul {M N P : Type*}
    (nm : M → ℝ) (nn : N → ℝ) (np : P → ℝ) (tensor : M → N → P)
    (h : ∀ A B, np (tensor A B) = nm A * nn B)
    (A Ainv : M) (B Binv : N) :
    condition np (tensor A B) (tensor Ainv Binv) =
      condition nm A Ainv * condition nn B Binv := by
  simp only [condition, h]
  ring

/-- Extreme diagonal magnitudes give the norm and inverse norm ratio. -/
lemma cond_diagonal (largest smallest : ℝ) :
    largest * smallest⁻¹ = largest / smallest := by
  rw [div_eq_mul_inv]

open scoped Matrix

variable {𝕜 n : Type*} [RCLike 𝕜] [Fintype n] [DecidableEq n]

private lemma inverse_diagonal (d : n → 𝕜) (hd : ∀ i, d i ≠ 0) :
    (Matrix.diagonal d)⁻¹ = Matrix.diagonal (fun i ↦ (d i)⁻¹) := by
  apply Matrix.inv_eq_left_inv
  rw [Matrix.diagonal_mul_diagonal, ← Matrix.diagonal_one]
  congr 1
  funext i
  exact inv_mul_cancel₀ (hd i)

omit [DecidableEq n] in
private lemma diagonal_extrema (d : n → 𝕜) (imin imax : n) (hmin : d imin ≠ 0)
    (lo : ∀ i, ‖d imin‖ ≤ ‖d i‖) (hi : ∀ i, ‖d i‖ ≤ ‖d imax‖) :
    ‖d‖ * ‖fun i ↦ (d i)⁻¹‖ = ‖d imax‖ / ‖d imin‖ := by
  have hpos : 0 < ‖d imin‖ := norm_pos_iff.mpr hmin
  have hn : ‖d‖ = ‖d imax‖ :=
    le_antisymm ((pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 hi) (norm_le_pi_norm d imax)
  have hr : ‖fun i ↦ (d i)⁻¹‖ = ‖d imin‖⁻¹ := by
    rw [← norm_inv]
    refine le_antisymm ((pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i ↦ ?_)
      (norm_le_pi_norm (fun i ↦ (d i)⁻¹) imin)
    simp only [norm_inv]
    exact inv_anti₀ hpos (lo i)
  rw [hn, hr, cond_diagonal]

open scoped Matrix.Norms.Operator in
/-- The induced 1-norm is the operator infinity-norm of the transpose. -/
noncomputable def inducedOneNorm (A : Matrix n n 𝕜) : ℝ := ‖Aᵀ‖

open scoped Matrix.Norms.L2Operator in
/-- The induced 1- and 2-norms give the same condition number on a diagonal:
both the matrix and its inverse reduce to vector maxima. -/
theorem cond_diagonal_norms (d : n → 𝕜) (imin imax : n) (hmin : d imin ≠ 0)
    (lo : ∀ i, ‖d imin‖ ≤ ‖d i‖) (hi : ∀ i, ‖d i‖ ≤ ‖d imax‖) :
    let A := Matrix.diagonal d
    condition inducedOneNorm A A⁻¹ = ‖d imax‖ / ‖d imin‖ ∧
      condition norm A A⁻¹ = ‖d imax‖ / ‖d imin‖ := by
  have hd (i : n) : d i ≠ 0 := norm_pos_iff.mp ((norm_pos_iff.mpr hmin).trans_le (lo i))
  dsimp only
  simp only [condition, inducedOneNorm, inverse_diagonal d hd, Matrix.diagonal_transpose,
    Matrix.linfty_opNorm_diagonal, Matrix.l2_opNorm_diagonal, and_self]
  exact diagonal_extrema d imin imax hmin lo hi

open scoped Matrix.Norms.L2Operator in
/-- The induced 2-norm and inverse norm in a square singular-value
factorization are the largest magnitude and the reciprocal smallest one. -/
theorem cond_spectral (U V : unitary (Matrix n n 𝕜)) (d : n → 𝕜)
    (imin imax : n) (hmin : d imin ≠ 0)
    (lo : ∀ i, ‖d imin‖ ≤ ‖d i‖) (hi : ∀ i, ‖d i‖ ≤ ‖d imax‖) :
    let A := (U : Matrix n n 𝕜) * Matrix.diagonal d * (star V : unitary (Matrix n n 𝕜))
    condition norm A A⁻¹ = ‖d imax‖ / ‖d imin‖ := by
  have hd (i : n) : d i ≠ 0 := norm_pos_iff.mp ((norm_pos_iff.mpr hmin).trans_le (lo i))
  have hU : (U : Matrix n n 𝕜)⁻¹ = (star U : unitary (Matrix n n 𝕜)) :=
    Matrix.inv_eq_left_inv U.property.1
  have hV : ((star V : unitary (Matrix n n 𝕜)) : Matrix n n 𝕜)⁻¹ = V :=
    Matrix.inv_eq_left_inv V.property.2
  dsimp only
  simp only [condition, Matrix.mul_inv_rev, hU, hV, inverse_diagonal d hd,
    CStarRing.norm_mul_coe_unitary, CStarRing.norm_coe_unitary_mul, Matrix.l2_opNorm_diagonal]
  exact diagonal_extrema d imin imax hmin lo hi

end Structax.ConditionNumber
