module

public import Structax.SamplingLsq
import all Structax.SamplingLsq

public section

open scoped Matrix BigOperators
open Structax.SamplingLsq (energy)

namespace Structax.SparseQR

variable {K m n : Type*} [RCLike K]
variable [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]

omit [Fintype m] [DecidableEq m] in
/-- Restoring the column permutation of a rectangular QR recovers the design. -/
theorem factorization (A Q : Matrix m n K) (R P : Matrix n n K)
    (hP : P * Pᴴ = 1) (hQR : A * P = Q * R) :
    A = Q * R * Pᴴ := by
  rw [← hQR, Matrix.mul_assoc, hP, Matrix.mul_one]

/-- Unitary rotations preserve squared Euclidean residuals. -/
lemma energy_unitary (U : Matrix m m K) (hU : Uᴴ * U = 1) (v : m → K) :
    energy (U *ᵥ v) = energy v := by
  have h : dotProduct (star (U *ᵥ v)) (U *ᵥ v) = dotProduct (star v) v := by
    rw [Matrix.star_mulVec, ← Matrix.dotProduct_mulVec, Matrix.mulVec_mulVec, hU,
      Matrix.one_mulVec]
  have eq_energy (w : m → K) : RCLike.re (dotProduct (star w) w) = energy w := by
    simp [dotProduct, energy, RCLike.norm_sq_eq_def]
  simpa only [eq_energy] using congrArg RCLike.re h

/-- The orthogonal residual splits into the triangular residual and the untouched
    tail. Solving the triangular equations therefore minimizes the original norm,
    with the column permutation restored. This also applies to augmented row QR. -/
theorem least_squares {t : Type*} [Fintype t] [DecidableEq t]
    (A : Matrix (n ⊕ t) n K) (U : Matrix (n ⊕ t) (n ⊕ t) K)
    (R P : Matrix n n K) (b : n ⊕ t → K) (c : n → K) (d : t → K)
    (hU : Uᴴ * U = 1) (hP : P * Pᴴ = 1)
    (hA : ∀ z, U *ᵥ (A *ᵥ (P *ᵥ z)) = Sum.elim (R *ᵥ z) 0)
    (hb : U *ᵥ b = Sum.elim c d) (y : n → K) (hy : R *ᵥ y = c) :
    ∀ x, energy (A *ᵥ (P *ᵥ y) - b) ≤ energy (A *ᵥ x - b) := by
  have split (z : n → K) :
      energy (A *ᵥ (P *ᵥ z) - b) = energy (R *ᵥ z - c) + energy d := by
    rw [← energy_unitary U hU, Matrix.mulVec_sub, hA, hb]
    simp [energy, Fintype.sum_sum_type]
  intro x
  have restore : P *ᵥ (Pᴴ *ᵥ x) = x := by
    rw [Matrix.mulVec_mulVec, hP, Matrix.one_mulVec]
  conv_rhs => rw [← restore]
  rw [split y, split (Pᴴ *ᵥ x), hy, sub_self]
  simp only [energy, Pi.zero_apply, norm_zero, zero_pow (by decide : 2 ≠ 0),
    Finset.sum_const_zero, zero_add]
  exact le_add_of_nonneg_left (Finset.sum_nonneg fun _ _ ↦ sq_nonneg _)

omit [DecidableEq m] in
/-- Differentiating the full-column-rank optimality equation determines dx by
    two triangular solves. This algebraic identity needs no derivative of Q or R. -/
theorem optimality_variation (A dA : Matrix m n K) (R : Matrix n n K)
    (x dx : n → K) (b db : m → K) (hR : IsUnit R.det)
    (hQR : Aᴴ * A = Rᴴ * R)
    (h : dAᴴ *ᵥ (A *ᵥ x - b) + Aᴴ *ᵥ (dA *ᵥ x + A *ᵥ dx - db) = 0) :
    dx = R⁻¹ *ᵥ ((Rᴴ)⁻¹ *ᵥ
      (Aᴴ *ᵥ (db - dA *ᵥ x) - dAᴴ *ᵥ (A *ᵥ x - b))) := by
  have equation : (Rᴴ * R) *ᵥ dx =
      Aᴴ *ᵥ (db - dA *ᵥ x) - dAᴴ *ᵥ (A *ᵥ x - b) := by
    rw [← hQR, ← Matrix.mulVec_mulVec]
    simp only [Matrix.mulVec_sub, Matrix.mulVec_add] at h
    simp only [Matrix.mulVec_sub]
    linear_combination h
  rw [← equation]
  have hRH : IsUnit (Rᴴ).det := by
    rw [Matrix.det_conjTranspose]
    exact hR.star
  simp only [Matrix.mulVec_mulVec]
  rw [Matrix.nonsing_inv_mul_cancel_left _ _ hRH, Matrix.nonsing_inv_mul _ hR,
    Matrix.one_mulVec]

end Structax.SparseQR
