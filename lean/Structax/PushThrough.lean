module

public import Structax.Updates
public import Mathlib.LinearAlgebra.Matrix.Hadamard
public import Mathlib.Tactic

public section

open scoped Matrix

namespace Structax.PushThrough

variable {K n r : Type*} [RCLike K]
variable [Fintype n] [DecidableEq n] [Fintype r] [DecidableEq r]

/-- Pushing an inverse update through its range avoids the Woodbury subtraction. -/
theorem inverse_update (A : Matrix n n K) (U : Matrix n r K) (C : Matrix r r K)
    (hA : IsUnit A.det) (hB : IsUnit (1 + C * Uᴴ * A⁻¹ * U).det) :
    (A + U * C * Uᴴ)⁻¹ * U = A⁻¹ * U * (1 + C * Uᴴ * A⁻¹ * U)⁻¹ := by
  have hQ : IsUnit (A + U * C * Uᴴ).det := by
    rw [Structax.Updates.matrix_determinant_lemma A U C Uᴴ hA]
    apply hA.mul
    rw [Matrix.det_one_add_mul_comm (Uᴴ * A⁻¹ * U) C]
    simpa only [Matrix.mul_assoc] using hB
  have h : (A + U * C * Uᴴ) * (A⁻¹ * U) = U * (1 + C * Uᴴ * A⁻¹ * U) := by
    simp [Matrix.add_mul, Matrix.mul_add, ← Matrix.mul_assoc, Matrix.mul_nonsing_inv A hA]
  calc
    _ = (A + U * C * Uᴴ)⁻¹ * U *
        ((1 + C * Uᴴ * A⁻¹ * U) * (1 + C * Uᴴ * A⁻¹ * U)⁻¹) := by
      rw [Matrix.mul_nonsing_inv _ hB, Matrix.mul_one]
    _ = (A + U * C * Uᴴ)⁻¹ *
        ((A + U * C * Uᴴ) * (A⁻¹ * U)) * (1 + C * Uᴴ * A⁻¹ * U)⁻¹ := by
      rw [h]; simp only [Matrix.mul_assoc]
    _ = _ := by
      rw [← Matrix.mul_assoc _ (A + U * C * Uᴴ), Matrix.nonsing_inv_mul _ hQ,
        Matrix.one_mul]

/-- Multiplication in a thin isometric basis includes its scalar complement. -/
theorem shifted_mul (U : Matrix n r K) (hU : Uᴴ * U = 1)
    (D E : Matrix r r K) (s t : K) :
    (s • (1 : Matrix n n K) + U * D * Uᴴ) * (t • 1 + U * E * Uᴴ) =
      (s * t) • 1 + U * (s • E + t • D + D * E) * Uᴴ := by
  simp only [Matrix.add_mul, Matrix.mul_add, Matrix.smul_mul, Matrix.mul_smul,
    Matrix.one_mul, Matrix.mul_one, Matrix.mul_assoc]
  rw [← Matrix.mul_assoc Uᴴ U, hU, Matrix.one_mul]
  simp only [smul_add, smul_smul]
  rw [mul_comm t s]
  abel

/-- The inverse has the reciprocal shift on the orthogonal complement. -/
theorem shifted_inverse (U : Matrix n r K) (hU : Uᴴ * U = 1) (s : K) (d : r → K)
    (hs : s ≠ 0) (hd : ∀ i, s + d i ≠ 0) :
    (s • (1 : Matrix n n K) + U * Matrix.diagonal d * Uᴴ)⁻¹ =
      s⁻¹ • 1 + U * Matrix.diagonal (fun i ↦ (s + d i)⁻¹ - s⁻¹) * Uᴴ := by
  apply Matrix.inv_eq_right_inv
  rw [shifted_mul U hU]
  have h : s • Matrix.diagonal (fun i ↦ (s + d i)⁻¹ - s⁻¹) +
      s⁻¹ • Matrix.diagonal d +
      Matrix.diagonal d * Matrix.diagonal (fun i ↦ (s + d i)⁻¹ - s⁻¹) = 0 := by
    rw [Matrix.diagonal_mul_diagonal]
    ext i j
    by_cases hij : i = j
    · subst j
      simp only [Matrix.add_apply, Matrix.smul_apply, Matrix.diagonal_apply_eq,
        smul_eq_mul, Matrix.zero_apply]
      field_simp [hs, hd i]
      ring
    · simp [hij]
  rw [h, Matrix.mul_zero, Matrix.zero_mul, add_zero, mul_inv_cancel₀ hs, one_smul]

omit [Fintype n] in
/-- Diagonal extraction of a thin correction requires only squared basis entries. -/
theorem shifted_diagonal (U : Matrix n r K) (s : K) (d : r → K) (i : n) :
    (s • (1 : Matrix n n K) + U * Matrix.diagonal d * Uᴴ) i i =
      s + ∑ j, d j * (U i j * star (U i j)) := by
  rw [Matrix.add_apply, Matrix.smul_apply, Matrix.one_apply_eq, smul_eq_mul,
    mul_one, Matrix.mul_apply]
  simp only [Matrix.mul_diagonal, Matrix.conjTranspose_apply]
  congr 1
  apply Finset.sum_congr rfl
  intro j _
  ring

/-- The inverse diagonal combines the reciprocal complement and thin correction. -/
theorem shifted_inverse_diagonal (U : Matrix n r K) (hU : Uᴴ * U = 1)
    (s : K) (d : r → K) (hs : s ≠ 0) (hd : ∀ j, s + d j ≠ 0) (i : n) :
    (s • (1 : Matrix n n K) + U * Matrix.diagonal d * Uᴴ)⁻¹ i i =
      s⁻¹ + ∑ j, ((s + d j)⁻¹ - s⁻¹) * (U i j * star (U i j)) := by
  rw [shifted_inverse U hU s d hs hd, shifted_diagonal]

/-- A thin square-root correction has exactly the prescribed shifted covariance. -/
theorem shifted_root (U : Matrix n r K) (hU : Uᴴ * U = 1)
    (s t : K) (d e : r → K) (ht : star t = t) (he : ∀ i, star (e i) = e i)
    (hs : t * t = s) (hd : ∀ i, t * e i + t * e i + e i * e i = d i) :
    let S := t • (1 : Matrix n n K) + U * Matrix.diagonal e * Uᴴ
    S * Sᴴ = s • 1 + U * Matrix.diagonal d * Uᴴ := by
  dsimp
  have he' : star e = e := funext he
  have herm : (t • (1 : Matrix n n K) + U * Matrix.diagonal e * Uᴴ)ᴴ =
      t • 1 + U * Matrix.diagonal e * Uᴴ := by
    simp only [Matrix.conjTranspose_add, Matrix.conjTranspose_smul, Matrix.conjTranspose_mul,
      Matrix.conjTranspose_one, Matrix.conjTranspose_conjTranspose,
      Matrix.diagonal_conjTranspose, ht, he', Matrix.mul_assoc]
  rw [herm, shifted_mul U hU, hs]
  have h : t • Matrix.diagonal e + t • Matrix.diagonal e +
      Matrix.diagonal e * Matrix.diagonal e = Matrix.diagonal d := by
    rw [Matrix.diagonal_mul_diagonal]
    ext i j
    by_cases hij : i = j
    · subst j; simpa using hd i
    · simp [hij]
  rw [h]

/-- Sylvester's determinant identity accounts for the scalar complement. -/
theorem shifted_determinant (U : Matrix n r K) (hU : Uᴴ * U = 1)
    (s : K) (d : r → K) (hs : s ≠ 0) :
    (s • (1 : Matrix n n K) + U * Matrix.diagonal d * Uᴴ).det =
      s ^ Fintype.card n * ∏ i, (1 + s⁻¹ * d i) := by
  have hbase : IsUnit (s • (1 : Matrix n n K)).det := by
    simp only [Matrix.det_smul, Matrix.det_one, mul_one]
    exact isUnit_iff_ne_zero.mpr (pow_ne_zero _ hs)
  rw [Structax.Updates.matrix_determinant_lemma _ _ _ _ hbase]
  have hinv : (s • (1 : Matrix n n K))⁻¹ = s⁻¹ • 1 := by
    apply Matrix.inv_eq_right_inv
    simp [smul_smul, hs]
  simp only [Matrix.det_smul, Matrix.det_one, mul_one, hinv,
    Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul]
  rw [hU, Matrix.one_mul]
  have h : (1 : Matrix r r K) + s⁻¹ • Matrix.diagonal d =
      Matrix.diagonal (fun i ↦ 1 + s⁻¹ * d i) := by
    ext i j
    by_cases hij : i = j
    · subst j; simp
    · simp [hij]
  rw [h, Matrix.det_diagonal]

/-- The weighted feature Gram diagonal of a row-wise tensor product separates. -/
theorem khatri_rao_diagonal {p q : Type*} [Fintype p] [Fintype q]
    (L : Matrix n p K) (R : Matrix n q K) (w : n → K) (a : p) (b : q) :
    let T : Matrix n (p × q) K := fun i j ↦ L i j.1 * R i j.2
    (Tᴴ * Matrix.diagonal w * T) (a, b) (a, b) =
      ∑ i, w i * (star (L i a) * L i a) * (star (R i b) * R i b) := by
  let T : Matrix n (p × q) K := fun i j ↦ L i j.1 * R i j.2
  change (Tᴴ * Matrix.diagonal w * T) (a, b) (a, b) = _
  rw [Matrix.mul_apply]
  simp only [Matrix.mul_diagonal]
  apply Finset.sum_congr rfl
  intro i _
  change star (L i a * R i b) * w i * (L i a * R i b) = _
  rw [star_mul]
  ring

end Structax.PushThrough

namespace Structax.PushThrough

variable {K n r : Type*} [RCLike K]
variable [Fintype n] [DecidableEq n] [Fintype r] [DecidableEq r]

/-- Factoring out the thin eigenvalue scaling leaves precisely n-r complement modes. -/
theorem shifted_determinant_complement (U : Matrix n r K) (hU : Uᴴ * U = 1)
    (s : K) (d : r → K) (hs : s ≠ 0) (hr : Fintype.card r ≤ Fintype.card n) :
    (s • (1 : Matrix n n K) + U * Matrix.diagonal d * Uᴴ).det =
      s ^ (Fintype.card n - Fintype.card r) * ∏ i, (s + d i) := by
  rw [shifted_determinant U hU s d hs]
  have h : ∀ i, 1 + s⁻¹ * d i = (s + d i) / s := by
    intro i
    field_simp
  simp_rw [h]
  rw [Finset.prod_div_distrib, Finset.prod_const, Finset.card_univ,
    ← mul_div_assoc, ← div_mul_eq_mul_div, div_eq_mul_inv, ← pow_sub₀ s hs hr]

/-- Log determinant magnitude is a thin sum plus the scalar complement.
For positive real shift and shifted eigenvalues these norms are the values themselves. -/
theorem shifted_logdet (U : Matrix n r K) (hU : Uᴴ * U = 1)
    (s : K) (d : r → K) (hs : s ≠ 0) (hd : ∀ i, s + d i ≠ 0)
    (hr : Fintype.card r ≤ Fintype.card n) :
    Real.log ‖(s • (1 : Matrix n n K) + U * Matrix.diagonal d * Uᴴ).det‖ =
      (Fintype.card n - Fintype.card r : ℕ) * Real.log ‖s‖ +
        ∑ i, Real.log ‖s + d i‖ := by
  rw [shifted_determinant_complement U hU s d hs hr, norm_mul, norm_pow, norm_prod,
    Real.log_mul (pow_ne_zero _ (norm_ne_zero_iff.mpr hs))
      (Finset.prod_ne_zero_iff.mpr (fun i _ ↦ norm_ne_zero_iff.mpr (hd i))),
    Real.log_pow, Real.log_prod (fun i _ ↦ norm_ne_zero_iff.mpr (hd i))]

end Structax.PushThrough
