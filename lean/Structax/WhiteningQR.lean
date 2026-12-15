module

public import Structax.SelectionLowRank

public section

open scoped Matrix

namespace Structax.WhiteningQR

variable {𝕜 m n : Type*} [RCLike 𝕜] [Fintype n] [DecidableEq n]

/-- Whiten a precision plus a Hermitian update using the covariance root. -/
theorem whiten (L G : Matrix n n 𝕜) (hL : IsUnit L) :
    (L * Lᴴ)⁻¹ + G = (L⁻¹)ᴴ * (1 + Lᴴ * G * L) * L⁻¹ := by
  have h := L.mul_nonsing_inv (L.isUnit_iff_isUnit_det.mp hL)
  rw [Matrix.mul_inv_rev, ← Matrix.conjTranspose_nonsing_inv,
    Matrix.mul_add, Matrix.mul_one, Matrix.add_mul]
  simp only [Matrix.mul_assoc, h, Matrix.mul_one]
  rw [← Matrix.mul_assoc (L⁻¹)ᴴ Lᴴ, ← Matrix.conjTranspose_mul, h, Matrix.conjTranspose_one,
    Matrix.one_mul]

/-- A spectral decomposition in root coordinates gives both pencil factors. -/
theorem pencil_from_root (S B Q D : Matrix n n 𝕜) (hS : IsUnit S)
    (hQ : Q * Qᴴ = 1) (hB : S⁻¹ * B * (S⁻¹)ᴴ = Q * D * Qᴴ) :
    S * Sᴴ = (S * Q) * (S * Q)ᴴ ∧ B = (S * Q) * D * (S * Q)ᴴ := by
  have h := S.mul_nonsing_inv (S.isUnit_iff_isUnit_det.mp hS)
  constructor
  · simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc]
    rw [← Matrix.mul_assoc Q Qᴴ, hQ, Matrix.one_mul]
  · calc
      B = S * (S⁻¹ * B * (S⁻¹)ᴴ) * Sᴴ := by
        simp only [Matrix.mul_assoc]
        rw [← Matrix.mul_assoc S S⁻¹, h, Matrix.one_mul, ← Matrix.conjTranspose_mul,
          h, Matrix.conjTranspose_one, Matrix.mul_one]
      _ = _ := by simp only [hB, Matrix.conjTranspose_mul, Matrix.mul_assoc]

variable [Fintype m]

/-- No rank assumption is needed to compress a penalized Gram matrix. -/
theorem stacked_qr (X : Matrix m n 𝕜) (D P R : Matrix n n 𝕜)
    (Q : Matrix (m ⊕ n) n 𝕜) (hD : Pᴴ * P = D)
    (hQ : Qᴴ * Q = 1) (h : Matrix.fromRows X P = Q * R) :
    Xᴴ * X + D = Rᴴ * R := by
  simpa only [Matrix.conjTranspose_fromRows_eq_fromCols_conjTranspose,
    Matrix.fromCols_mul_fromRows, hD] using
    Structax.SelectionLowRank.qr_root _ Q R hQ h

/-- The SVD of R lifts through the thin Q even at deficient rank. -/
theorem ridge_svd (X : Matrix m n 𝕜) (P R U D V : Matrix n n 𝕜)
    (Q : Matrix (m ⊕ n) n 𝕜) (hQ : Qᴴ * Q = 1) (hU : Uᴴ * U = 1)
    (h : Matrix.fromRows X P = Q * R) (hr : R = U * D * Vᴴ) :
    Matrix.fromRows X P = (Q * U) * D * Vᴴ ∧ (Q * U)ᴴ * (Q * U) = 1 := by
  constructor
  · simp only [h, hr, Matrix.mul_assoc]
  · rw [Matrix.conjTranspose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc Qᴴ Q,
      hQ, Matrix.one_mul, hU]

/-- The right singular vectors diagonalize the Gram matrix with squared values. -/
theorem gram_svd (X U : Matrix m n 𝕜) (D V : Matrix n n 𝕜)
    (hU : Uᴴ * U = 1) (h : X = U * D * Vᴴ) :
    Xᴴ * X = V * (Dᴴ * D) * Vᴴ := by
  simp only [h, Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose, Matrix.mul_assoc]
  rw [← Matrix.mul_assoc Uᴴ U, hU, Matrix.one_mul]

end Structax.WhiteningQR
