module

public import Structax.Algebra

public section

/-! # Covariance propagation and the Bellman quadratic -/

open scoped ComplexOrder Matrix

namespace Structax.ControlGramians

variable {𝕜 n m : Type*} [RCLike 𝕜]

/-- The sum of independent innovation covariance and transported covariance is PSD.
This applies to both forward propagation and the gain of a backward smoother. -/
theorem propagate_posSemidef [Fintype n] (A : Matrix m n 𝕜)
    {P : Matrix n n 𝕜} {Q : Matrix m m 𝕜} (hP : P.PosSemidef) (hQ : Q.PosSemidef) :
    (A * P * Aᴴ + Q).PosSemidef :=
  (hP.mul_mul_conjTranspose_same A).add hQ

/-- Two equal covariance steps have transition A A and innovation covariance
A Q Aᴴ + Q. The propagated covariance is exact for every initial P. -/
theorem covariance_doubling [Fintype n] (A P Q : Matrix n n 𝕜) :
    A * (A * P * Aᴴ + Q) * Aᴴ + Q =
      (A * A) * P * (A * A)ᴴ + (A * Q * Aᴴ + Q) := by
  simp only [Matrix.conjTranspose_mul, Matrix.mul_add, Matrix.add_mul, Matrix.mul_assoc, add_assoc]

/-- Completing the Bellman square in a feedback matrix. The state can include a
constant coordinate for affine feedback. Any solution of M K = N minimizes
the quadratic in the positive-semidefinite order. -/
theorem bellman_minimum [Fintype m] (D : Matrix n n 𝕜) (M : Matrix m m 𝕜)
    (N K F : Matrix m n 𝕜) (hM : M.PosSemidef) (hK : M * K = N) :
    let cost := fun G : Matrix m n 𝕜 ↦ D - Nᴴ * G - Gᴴ * N + Gᴴ * M * G
    cost F - cost K = (F - K)ᴴ * M * (F - K) ∧ (cost F - cost K).PosSemidef := by
  dsimp only
  subst N
  have square : (D - (M * K)ᴴ * F - Fᴴ * (M * K) + Fᴴ * M * F) -
      (D - (M * K)ᴴ * K - Kᴴ * (M * K) + Kᴴ * M * K) =
      (F - K)ᴴ * M * (F - K) := by
    simp only [Matrix.conjTranspose_sub, Matrix.conjTranspose_mul, hM.isHermitian.eq,
      Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_assoc]
    abel
  exact ⟨square, square ▸ hM.conjTranspose_mul_mul_same (F - K)⟩

end Structax.ControlGramians
