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

/-- Solving the banded upper core after projection gives a left inverse and
 satisfies the least-squares normal equation. Bandwidth does not affect the identity. -/
lemma banded_qr_lstsq [DecidableEq n]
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

/-- Projecting a right-hand side and solving the upper core leaves a residual
orthogonal to every column of the represented matrix. -/
theorem banded_qr_lstsq_residual [DecidableEq n]
    (Q : Matrix m n 𝕜) (R : Matrix n n 𝕜) (b : m → 𝕜)
    (hQ : Qᴴ * Q = 1) (hR : IsUnit R) :
    let x := R⁻¹ *ᵥ (Qᴴ *ᵥ b)
    (Q * R)ᴴ *ᵥ ((Q * R) *ᵥ x - b) = 0 := by
  dsimp only
  have h := (banded_qr_lstsq Q R hQ hR).2
  simp only [Matrix.mulVec_sub, Matrix.mulVec_mulVec, Matrix.mul_assoc] at *
  rw [h, sub_self]

omit [Fintype n] in
/-- Expand triangular storage by masking the unused half and replacing the
stored diagonal with ones when the triangular leaf is declared unit. -/
theorem matrix_triangular [LinearOrder n] (A : Matrix n n 𝕜) (lower unit : Bool) :
    let B := Matrix.of fun i j ↦
      if (if lower then j < i else i < j) ∨ (unit = false ∧ i = j) then A i j else 0
    (if unit then B + 1 else B) = Matrix.of fun i j ↦
      if i = j then (if unit then 1 else A i i)
      else if (if lower then j < i else i < j) then A i j else 0 := by
  ext i j
  by_cases h : i = j
  · subst j
    cases lower <;> cases unit <;> simp
  · cases lower <;> cases unit <;> simp [h]

end Structax.FactorUpdates
