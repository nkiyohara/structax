module

public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
public import Mathlib.Analysis.Matrix.PosDef
public import Mathlib.Tactic

public section

open scoped Matrix

variable {n m : Type*} [Fintype n] [DecidableEq n]

/-- A square invertible matrix cancels on the right of its inverse. -/
theorem Structax.InverseCancellation.inv_mul_self (A : Matrix n n ℂ) (hA : IsUnit A) : A⁻¹ * A = 1 :=
  Matrix.nonsing_inv_mul A (Matrix.isUnit_iff_isUnit_det A |>.mp hA)

/-- A square invertible matrix cancels on the left of its inverse. -/
theorem Structax.InverseCancellation.self_mul_inv (A : Matrix n n ℂ) (hA : IsUnit A) : A * A⁻¹ = 1 :=
  Matrix.mul_nonsing_inv A (Matrix.isUnit_iff_isUnit_det A |>.mp hA)

/-- Both orientations of adjacent inverse cancellation. -/
theorem Structax.InverseCancellation.cancel_inverse_product (A : Matrix n n ℂ) (hA : IsUnit A) :
    A⁻¹ * A = 1 ∧ A * A⁻¹ = 1 :=
  ⟨Structax.InverseCancellation.inv_mul_self A hA, Structax.InverseCancellation.self_mul_inv A hA⟩

/-- Inverse root product times its root leaves only an inverse adjoint. -/
theorem Structax.InverseCancellation.inv_root_factor_left (L : Matrix n n ℂ) (hL : IsUnit L) :
    (L * Lᴴ)⁻¹ * L = (Lᴴ)⁻¹ := by
  rw [Matrix.mul_inv_rev, Matrix.mul_assoc,
    Structax.InverseCancellation.inv_mul_self L hL, Matrix.mul_one]

/-- An adjoint root cancels the first inverse root-product factor. -/
theorem Structax.InverseCancellation.inv_root_factor_right (L : Matrix n n ℂ) (hL : IsUnit L) :
    Lᴴ * (L * Lᴴ)⁻¹ = L⁻¹ := by
  have h := congrArg Matrix.conjTranspose (Structax.InverseCancellation.inv_mul_self L hL)
  simp only [Matrix.conjTranspose_mul, Matrix.conjTranspose_one] at h
  rw [Matrix.mul_inv_rev, ← Matrix.mul_assoc, ← Matrix.conjTranspose_nonsing_inv, h,
    Matrix.one_mul]

/-- Inverse Gram times the adjoint root leaves the inverse root. -/
theorem Structax.InverseCancellation.inv_gram_factor_left (L : Matrix n n ℂ) (hL : IsUnit L) :
    (Lᴴ * L)⁻¹ * Lᴴ = L⁻¹ := by
  have h := congrArg Matrix.conjTranspose (Structax.InverseCancellation.self_mul_inv L hL)
  simp only [Matrix.conjTranspose_mul, Matrix.conjTranspose_one] at h
  rw [Matrix.mul_inv_rev, Matrix.mul_assoc, ← Matrix.conjTranspose_nonsing_inv, h,
    Matrix.mul_one]

/-- A root on the left of the inverse Gram leaves its inverse adjoint. -/
theorem Structax.InverseCancellation.inv_gram_factor_right (L : Matrix n n ℂ) (hL : IsUnit L) :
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

/-- Precision is an inverse-root congruence of the whitened precision.
This algebraic identity does not require positivity of the middle matrix. -/
theorem Structax.InverseCancellation.root_whitened_precision [Fintype m]
    (L : Matrix n n ℂ) (W : Matrix m m ℂ) (H : Matrix m n ℂ) (hL : IsUnit L) :
    (L * Lᴴ)⁻¹ + Hᴴ * W * H =
      (Lᴴ)⁻¹ * (1 + (H * L)ᴴ * W * (H * L)) * L⁻¹ := by
  have h := congrArg Matrix.conjTranspose (Structax.InverseCancellation.self_mul_inv L hL)
  simp only [Matrix.conjTranspose_mul, Matrix.conjTranspose_one] at h
  simp only [Matrix.mul_inv_rev, Matrix.conjTranspose_mul, Matrix.mul_add,
    Matrix.add_mul, Matrix.mul_one, Matrix.mul_assoc]
  rw [← Matrix.conjTranspose_nonsing_inv, ← Matrix.mul_assoc L⁻¹ᴴ Lᴴ, h,
    Matrix.one_mul, Structax.InverseCancellation.self_mul_inv L hL, Matrix.mul_one]

/-- Transport the whitened inverse precision through the root.
The stronger algebraic identity allows arbitrary W, including positive invertible W. -/
theorem Structax.InverseCancellation.root_whitened_posterior_covariance [Fintype m]
    (L : Matrix n n ℂ) (W : Matrix m m ℂ) (H : Matrix m n ℂ) (hL : IsUnit L) :
    ((L * Lᴴ)⁻¹ + Hᴴ * W * H)⁻¹ =
      L * (1 + (H * L)ᴴ * W * (H * L))⁻¹ * Lᴴ := by
  have hd := (Matrix.isUnit_iff_isUnit_det L).mp hL
  rw [Structax.InverseCancellation.root_whitened_precision L W H hL,
    Matrix.mul_inv_rev, Matrix.mul_inv_rev,
    Matrix.nonsing_inv_nonsing_inv L hd, ← Matrix.conjTranspose_nonsing_inv,
    ← Matrix.conjTranspose_nonsing_inv, Matrix.nonsing_inv_nonsing_inv L hd]
  simp only [Matrix.mul_assoc]

/-- Naming B = H L leaves the same transported covariance. -/
theorem Structax.InverseCancellation.root_whitened_posterior_covariance_basis [Fintype m]
    (L : Matrix n n ℂ) (W : Matrix m m ℂ) (H B : Matrix m n ℂ) (hL : IsUnit L)
    (hB : B = H * L) :
    ((L * Lᴴ)⁻¹ + Hᴴ * W * H)⁻¹ = L * (1 + Bᴴ * W * B)⁻¹ * Lᴴ := by
  subst B
  exact Structax.InverseCancellation.root_whitened_posterior_covariance L W H hL

/-- Determinants split into inverse root-product and whitened core determinants. -/
theorem Structax.InverseCancellation.root_whitened_precision_determinant [Fintype m]
    (L : Matrix n n ℂ) (W : Matrix m m ℂ) (H : Matrix m n ℂ) (hL : IsUnit L) :
    ((L * Lᴴ)⁻¹ + Hᴴ * W * H).det =
      (L * Lᴴ).det⁻¹ * (1 + (H * L)ᴴ * W * (H * L)).det := by
  rw [Structax.InverseCancellation.root_whitened_precision L W H hL]
  simp only [Matrix.det_mul, Matrix.det_nonsing_inv, Ring.inverse_eq_inv]
  ring
