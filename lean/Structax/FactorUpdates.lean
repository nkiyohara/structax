module

public import Structax.Dense

public section

/-! # Saved factor modifications

The rule theorems state the existence and defining equations of the updated
forms under their checked hypotheses. They do not assert floating-point
accuracy. The rotation lemmas isolate the algebraic invariant of each sweep.
-/

open scoped Matrix ComplexOrder

namespace Structax.FactorUpdates

variable {𝕜 m n k : Type*} [RCLike 𝕜]
  [Fintype m] [Fintype n] [Fintype k]

/-- Signed diagonal weights include both updates and downdates. Positive
 definiteness is required of the modified matrix, not inferred from its base. -/
theorem cholesky_update [DecidableEq k] [LinearOrder n] [LocallyFiniteOrderBot n]
    (L : Matrix n n 𝕜) (U : Matrix n k 𝕜) (w : k → ℝ)
    (h : (L * Lᴴ + U * Matrix.diagonal (RCLike.ofReal ∘ w) * Uᴴ).PosDef) :
    ∃ T : Matrix n n 𝕜,
      L * Lᴴ + U * Matrix.diagonal (RCLike.ofReal ∘ w) * Uᴴ = T * Tᴴ ∧
      T.IsLowerTriangular ∧ (∀ i, ∃ r : ℝ, 0 < r ∧ T i i = RCLike.ofReal r) := by
  exact Structax.Dense.cholesky _ h

/-- A full-column-rank modification has a thin QR with an orthonormal basis
 and an upper triangular core. This covers square and tall matrices. -/
theorem qr_update [LinearOrder n] [LocallyFiniteOrderBot n]
    (Q : Matrix m n 𝕜) (R : Matrix n n 𝕜)
    (U : Matrix m k 𝕜) (V : Matrix n k 𝕜)
    (h : Function.Injective (Q * R + U * Vᴴ).mulVec) :
    ∃ (S : Matrix m n 𝕜) (T : Matrix n n 𝕜),
      Q * R + U * Vᴴ = S * T ∧ Sᴴ * S = 1 ∧ T.IsUpperTriangular ∧
      (∀ i, ∃ r : ℝ, 0 < r ∧ T i i = RCLike.ofReal r) := by
  exact Structax.Dense.qr _ h

omit [Fintype m] in
/-- A left rotation of R and the inverse rotation of Q preserve their product. -/
lemma rotation_product [DecidableEq n]
    (Q : Matrix m n 𝕜) (R G : Matrix n n 𝕜) (hG : Gᴴ * G = 1) :
    (Q * Gᴴ) * (G * R) = Q * R := by
  simp only [Matrix.mul_assoc]
  rw [← Matrix.mul_assoc Gᴴ G, hG, Matrix.one_mul]

/-- Right unitary rotations preserve the orthonormality of a thin basis. -/
lemma rotation_orthonormal [DecidableEq n]
    (Q : Matrix m n 𝕜) (G : Matrix n n 𝕜)
    (hQ : Qᴴ * Q = 1) (hG : G * Gᴴ = 1) :
    (Q * Gᴴ)ᴴ * (Q * Gᴴ) = 1 := by
  simp only [Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose,
    Matrix.mul_assoc]
  rw [← Matrix.mul_assoc Qᴴ Q, hQ, Matrix.one_mul, hG]

omit [Fintype m] in
/-- A transformation preserving a signed metric preserves the corresponding
 Gram matrix. Ordinary and hyperbolic rotations are instances of this identity. -/
lemma signed_gram_invariant (X : Matrix m n 𝕜) (J G : Matrix n n 𝕜)
    (hG : G * J * Gᴴ = J) :
    (X * G) * J * (X * G)ᴴ = X * J * Xᴴ := by
  simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc]
  have h := congrArg (fun A => X * A * Xᴴ) hG
  simpa only [Matrix.mul_assoc] using h

/-- The first scalar downdate pivot must be strictly positive. -/
lemma downdate_pivot (d t : ℝ) (hd : 0 < d) (ht : 0 ≤ t) :
    0 < d ^ 2 - t ^ 2 ↔ t < d := by
  constructor <;> intro h <;> nlinarith

/-- Solving the banded upper core after projection gives a left inverse and
 satisfies the least-squares normal equation. Bandwidth does not affect the identity. -/
theorem banded_qr_lstsq [DecidableEq n]
    (Q : Matrix m n 𝕜) (R : Matrix n n 𝕜)
    (hQ : Qᴴ * Q = 1) (hR : IsUnit R) :
    (R⁻¹ * Qᴴ) * (Q * R) = 1 ∧
      (Q * R)ᴴ * (Q * R) * (R⁻¹ * Qᴴ) = (Q * R)ᴴ := by
  have hleft : R⁻¹ * R = 1 := R.nonsing_inv_mul (R.isUnit_iff_isUnit_det.mp hR)
  have hright : R * R⁻¹ = 1 := R.mul_nonsing_inv (R.isUnit_iff_isUnit_det.mp hR)
  constructor
  · simp only [Matrix.mul_assoc]
    rw [← Matrix.mul_assoc Qᴴ Q, hQ, Matrix.one_mul, hleft]
  · simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc]
    rw [← Matrix.mul_assoc R R⁻¹, hright, Matrix.one_mul,
      ← Matrix.mul_assoc Qᴴ Q, hQ, Matrix.one_mul]

end Structax.FactorUpdates
