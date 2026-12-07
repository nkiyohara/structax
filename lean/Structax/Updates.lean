module

public import Mathlib.Analysis.RCLike.Basic
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.LinearAlgebra.Matrix.SchurComplement

public section

/-!
# Low-rank updates and block elimination

Inverses and determinants of `A + U C W` from those of `A` and of the small core
`I + W A⁻¹ U C`. Neither needs `C` to be invertible.
-/

open scoped Matrix

section Block

variable {R m n : Type*} [CommRing R]
variable [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n]

/-- A unit triangular block matrix is inverted by negating the off-diagonal block. -/
theorem Structax.Updates.inv_unit_block :
    (∀ B : Matrix m n R, (Matrix.fromBlocks (1 : Matrix m m R) B 0 (1 : Matrix n n R))⁻¹ =
      Matrix.fromBlocks 1 (-B) 0 1) ∧
    (∀ C : Matrix n m R, (Matrix.fromBlocks (1 : Matrix m m R) 0 C (1 : Matrix n n R))⁻¹ =
      Matrix.fromBlocks 1 0 (-C) 1) := by
  constructor <;> intro X <;> apply Matrix.inv_eq_left_inv <;>
    simp only [Matrix.fromBlocks_multiply, Matrix.one_mul, Matrix.mul_one, Matrix.zero_mul,
      Matrix.mul_zero, zero_add, add_zero, neg_add_cancel, add_neg_cancel, Matrix.fromBlocks_one]

/-- Block elimination with either invertible diagonal pivot gives a Schur complement. -/
theorem Structax.Updates.block_ldu
    (A : Matrix m m R) (B : Matrix m n R) (C : Matrix n m R) (D : Matrix n n R) :
    (IsUnit A → Matrix.fromBlocks A B C D =
      Matrix.fromBlocks 1 0 (C * A⁻¹) 1 * Matrix.fromBlocks A 0 0 (D - C * A⁻¹ * B) *
        Matrix.fromBlocks 1 (A⁻¹ * B) 0 1) ∧
    (IsUnit D → Matrix.fromBlocks A B C D =
      Matrix.fromBlocks 1 (B * D⁻¹) 0 1 * Matrix.fromBlocks (A - B * D⁻¹ * C) 0 0 D *
        Matrix.fromBlocks 1 0 (D⁻¹ * C) 1) := by
  constructor
  · intro hA
    let := hA.invertible
    simpa only [Matrix.invOf_eq_nonsing_inv] using Matrix.fromBlocks_eq_of_invertible₁₁ A B C D
  · intro hD
    let := hD.invertible
    simpa only [Matrix.invOf_eq_nonsing_inv] using Matrix.fromBlocks_eq_of_invertible₂₂ A B C D

end Block

variable {𝕜 n r : Type*} [RCLike 𝕜]
variable [Fintype n] [DecidableEq n] [Fintype r] [DecidableEq r]

/-- The Woodbury identity. -/
theorem Structax.Updates.woodbury {s : Type*} [Fintype s]
    (A : Matrix n n 𝕜) (U : Matrix n s 𝕜) (C : Matrix s r 𝕜) (W : Matrix r n 𝕜)
    (hA : IsUnit A) (hcore : IsUnit (1 + W * A⁻¹ * U * C)) :
    (A + U * C * W)⁻¹ = A⁻¹ - A⁻¹ * U * C * (1 + W * A⁻¹ * U * C)⁻¹ * W * A⁻¹ := by
  simpa [Matrix.mul_assoc] using Matrix.add_mul_mul_inv_eq_sub' A (U * C) 1 W hA
    (by simpa [Matrix.mul_assoc] using hcore)

variable (A : Matrix n n 𝕜) (U : Matrix n r 𝕜) (C : Matrix r r 𝕜) (W : Matrix r n 𝕜)

/-- The matrix determinant lemma. -/
theorem Structax.Updates.matrix_determinant_lemma (hA : IsUnit A.det) :
    (A + U * C * W).det = A.det * (1 + W * A⁻¹ * U * C).det := by
  simpa only [Matrix.mul_assoc] using Matrix.det_add_mul (U * C) W hA

/-- Taking logs in the determinant lemma gives the base log determinant plus
the log determinant of the Gram-root core, including a singular Gram root. -/
theorem Structax.Updates.logdet_update (R : Matrix r r 𝕜) (hA : A.det ≠ 0)
    (hR : R * R = Uᴴ * A⁻¹ * U) (hcore : (1 + R * C * R).det ≠ 0) :
    Real.log ‖(A + U * C * Uᴴ).det‖ =
      Real.log ‖A.det‖ + Real.log ‖(1 + R * C * R).det‖ := by
  rw [Structax.Updates.matrix_determinant_lemma A U C Uᴴ (isUnit_iff_ne_zero.mpr hA),
    ← hR, Matrix.mul_assoc R R C, Matrix.det_one_add_mul_comm R (R * C),
    norm_mul, Real.log_mul (norm_ne_zero_iff.mpr hA) (norm_ne_zero_iff.mpr hcore)]

omit [DecidableEq r] in
private lemma complement_self {W : Matrix n r 𝕜} (hW : W * Wᴴ * W = W) :
    let P := 1 - W * Wᴴ
    P * Pᴴ = P := by
  dsimp
  have h : W * Wᴴ * (W * Wᴴ) = W * Wᴴ := by rw [← Matrix.mul_assoc, hW]
  simp only [Matrix.conjTranspose_sub, Matrix.conjTranspose_one, Matrix.conjTranspose_mul,
    Matrix.conjTranspose_conjTranspose, Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul,
    Matrix.mul_one, h, sub_self, sub_zero]

/-- Independent noise in the projected base and the replaced core coordinates
has the covariance of the whitened update after applying the base root. -/
theorem Structax.Updates.sample_whitened
    (L : Matrix n n 𝕜) (W : Matrix n r 𝕜) (C T : Matrix r r 𝕜)
    (hW : W * Wᴴ * W = W) (hT : T * Tᴴ = 1 + C) :
    let P := 1 - W * Wᴴ
    (L * P) * (L * P)ᴴ + (L * W * T) * (L * W * T)ᴴ =
      L * Lᴴ + (L * W) * C * (L * W)ᴴ := by
  dsimp
  simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc]
  rw [← Matrix.mul_assoc (1 - W * Wᴴ) (1 - W * Wᴴ)ᴴ, complement_self hW,
    ← Matrix.mul_assoc T Tᴴ, hT]
  simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.add_mul, Matrix.mul_add,
    Matrix.mul_assoc]
  abel

/-- Replacing the core draw by its inverse-root draw produces the inverse
covariance. The support projection commutes with the core, including when some
columns of the whitened update are inactive. -/
theorem Structax.Updates.sample_whitened_inverse
    (L : Matrix n n 𝕜) (W : Matrix n r 𝕜) (T : Matrix r r 𝕜)
    (hW : W * Wᴴ * W = W) (hT : IsUnit T.det)
    (hcomm : Commute (Wᴴ * W) (T * Tᴴ)) :
    let P := 1 - W * Wᴴ
    let B := (Lᴴ)⁻¹
    let S := (Tᴴ)⁻¹
    (B * P) * (B * P)ᴴ + (B * W * S) * (B * W * S)ᴴ =
      (L * (P + W * (T * Tᴴ) * Wᴴ) * Lᴴ)⁻¹ := by
  let P := 1 - W * Wᴴ
  let D := T * Tᴴ
  let S := (Tᴴ)⁻¹
  let B := (Lᴴ)⁻¹
  have hP : P * P = P := by
    have hp : Pᴴ = P := by simp [P, Matrix.conjTranspose_sub, Matrix.conjTranspose_mul]
    have h : P * Pᴴ = P := complement_self hW
    simpa only [hp] using h
  have hPW : P * W = 0 := by simp [P, Matrix.sub_mul, hW]
  have hWP : Wᴴ * P = 0 := by
    simpa [P, Matrix.conjTranspose_sub, Matrix.conjTranspose_mul] using
      congrArg Matrix.conjTranspose hPW
  have hT' : IsUnit (Tᴴ).det := by
    rw [Matrix.det_conjTranspose]
    exact hT.map (starRingEnd 𝕜)
  have hD : D⁻¹ * D = 1 := Matrix.nonsing_inv_mul _ (by
    change IsUnit (T * Tᴴ).det
    rw [Matrix.det_mul]
    exact hT.mul hT')
  have hcore : (P + W * D * Wᴴ)⁻¹ = P + W * D⁻¹ * Wᴴ := by
    apply Matrix.inv_eq_left_inv
    have h₁ : P * (W * D * Wᴴ) = 0 := by
      simp [← Matrix.mul_assoc, hPW]
    have h₂ : (W * D⁻¹ * Wᴴ) * P = 0 := by
      rw [Matrix.mul_assoc, hWP, Matrix.mul_zero]
    have h₃ : (W * D⁻¹ * Wᴴ) * (W * D * Wᴴ) = W * Wᴴ := by
      simp only [Matrix.mul_assoc]
      rw [← Matrix.mul_assoc Wᴴ W, ← Matrix.mul_assoc (Wᴴ * W) D, hcomm.eq,
        Matrix.mul_assoc D, ← Matrix.mul_assoc D⁻¹ D, hD, Matrix.one_mul,
        ← Matrix.mul_assoc W (Wᴴ * W),
        ← Matrix.mul_assoc W Wᴴ, hW]
    rw [Matrix.add_mul, Matrix.mul_add, Matrix.mul_add, hP, h₁, h₂, h₃,
      add_zero, zero_add, sub_add_cancel]
  have hS : S * Sᴴ = D⁻¹ := by
    simp [S, D, Matrix.mul_inv_rev, Matrix.conjTranspose_nonsing_inv]
  dsimp
  change (B * P) * (B * P)ᴴ + (B * W * S) * (B * W * S)ᴴ = (L * (P + W * D * Wᴴ) * Lᴴ)⁻¹
  rw [Matrix.mul_inv_rev, Matrix.mul_inv_rev, hcore]
  simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc]
  have hp : P * Pᴴ = P := complement_self hW
  rw [← Matrix.mul_assoc P Pᴴ, hp, ← Matrix.mul_assoc S Sᴴ, hS]
  simp [B, Matrix.conjTranspose_nonsing_inv, Matrix.mul_assoc, Matrix.add_mul, Matrix.mul_add]

/-- Partitioning a block grid just groups its indices; it preserves every entry. -/
theorem Structax.Updates.partition_block {R a b : Type*}
    (M : Matrix (a ⊕ b) (a ⊕ b) R) :
    M = Matrix.fromBlocks (M.submatrix Sum.inl Sum.inl) (M.submatrix Sum.inl Sum.inr)
      (M.submatrix Sum.inr Sum.inl) (M.submatrix Sum.inr Sum.inr) := by
  ext i j
  cases i <;> cases j <;> rfl
