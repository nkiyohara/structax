module

public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
public import Mathlib.Analysis.Matrix.PosDef
public import Mathlib.Tactic

public section

open scoped Matrix

variable {n m : Type*} [Fintype n] [DecidableEq n]

/-- A square invertible matrix cancels on the right of its inverse. -/
lemma Structax.InverseCancellation.inv_mul_self (A : Matrix n n ℂ) (hA : IsUnit A) : A⁻¹ * A = 1 :=
  Matrix.nonsing_inv_mul A (Matrix.isUnit_iff_isUnit_det A |>.mp hA)

/-- A square invertible matrix cancels on the left of its inverse. -/
lemma Structax.InverseCancellation.self_mul_inv (A : Matrix n n ℂ) (hA : IsUnit A) : A * A⁻¹ = 1 :=
  Matrix.mul_nonsing_inv A (Matrix.isUnit_iff_isUnit_det A |>.mp hA)

/-- Both orientations of adjacent inverse cancellation. -/
theorem Structax.InverseCancellation.cancel_inverse_product (A : Matrix n n ℂ) (hA : IsUnit A) :
    A⁻¹ * A = 1 ∧ A * A⁻¹ = 1 :=
  ⟨Structax.InverseCancellation.inv_mul_self A hA, Structax.InverseCancellation.self_mul_inv A hA⟩

/-- Inverse root product times its root leaves only an inverse adjoint. -/
lemma Structax.InverseCancellation.inv_root_factor_left (L : Matrix n n ℂ) (hL : IsUnit L) :
    (L * Lᴴ)⁻¹ * L = (Lᴴ)⁻¹ := by
  rw [Matrix.mul_inv_rev, Matrix.mul_assoc,
    Structax.InverseCancellation.inv_mul_self L hL, Matrix.mul_one]

/-- An adjoint root cancels the first inverse root-product factor. -/
lemma Structax.InverseCancellation.inv_root_factor_right (L : Matrix n n ℂ) (hL : IsUnit L) :
    Lᴴ * (L * Lᴴ)⁻¹ = L⁻¹ := by
  have h := congrArg Matrix.conjTranspose (Structax.InverseCancellation.inv_mul_self L hL)
  simp only [Matrix.conjTranspose_mul, Matrix.conjTranspose_one] at h
  rw [Matrix.mul_inv_rev, ← Matrix.mul_assoc, ← Matrix.conjTranspose_nonsing_inv, h,
    Matrix.one_mul]

/-- Inverse Gram times the adjoint root leaves the inverse root. -/
lemma Structax.InverseCancellation.inv_gram_factor_left (L : Matrix n n ℂ) (hL : IsUnit L) :
    (Lᴴ * L)⁻¹ * Lᴴ = L⁻¹ := by
  have h := congrArg Matrix.conjTranspose (Structax.InverseCancellation.self_mul_inv L hL)
  simp only [Matrix.conjTranspose_mul, Matrix.conjTranspose_one] at h
  rw [Matrix.mul_inv_rev, Matrix.mul_assoc, ← Matrix.conjTranspose_nonsing_inv, h,
    Matrix.mul_one]

/-- A root on the left of the inverse Gram leaves its inverse adjoint. -/
lemma Structax.InverseCancellation.inv_gram_factor_right (L : Matrix n n ℂ) (hL : IsUnit L) :
    L * (Lᴴ * L)⁻¹ = (Lᴴ)⁻¹ := by
  rw [Matrix.mul_inv_rev, ← Matrix.mul_assoc,
    Structax.InverseCancellation.self_mul_inv L hL, Matrix.one_mul]

/-- The four shrinking root and Gram cancellations. -/
theorem Structax.InverseCancellation.cancel_inverse_root_factor (L : Matrix n n ℂ) (hL : IsUnit L) :
    (L * Lᴴ)⁻¹ * L = (Lᴴ)⁻¹ ∧ Lᴴ * (L * Lᴴ)⁻¹ = L⁻¹ ∧
    (Lᴴ * L)⁻¹ * Lᴴ = L⁻¹ ∧ L * (Lᴴ * L)⁻¹ = (Lᴴ)⁻¹ :=
  ⟨Structax.InverseCancellation.inv_root_factor_left L hL,
    Structax.InverseCancellation.inv_root_factor_right L hL,
    Structax.InverseCancellation.inv_gram_factor_left L hL,
    Structax.InverseCancellation.inv_gram_factor_right L hL⟩
