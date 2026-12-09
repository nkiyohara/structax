module

public import Structax.PolarWY

public section

/-! # Paired singular bases and two metric inner products -/

open scoped Matrix

namespace Structax.PolarSVD

variable {𝕜 m n r : Type*} [RCLike 𝕜]

private lemma cancel {i j k : Type*} [Fintype i] [Fintype r] [DecidableEq r]
    (A : Matrix k r 𝕜) (Q : Matrix i r 𝕜) (B : Matrix r j 𝕜) (h : Qᴴ * Q = 1) :
    (A * Qᴴ) * (Q * B) = A * B := by
  rw [Matrix.mul_assoc, ← Matrix.mul_assoc Qᴴ Q B, h, Matrix.one_mul]

/-- The compact polar factor times the positive factor reconstructs the map.
Its two Gram matrices are the projectors onto the singular subspaces. -/
theorem compact_polar [Fintype m] [Fintype n] [Fintype r] [DecidableEq r]
    (U : Matrix m r 𝕜) (V : Matrix n r 𝕜) (S : Matrix r r 𝕜)
    (hu : Uᴴ * U = 1) (hv : Vᴴ * V = 1) :
    let P := U * Vᴴ
    P * (V * S * Vᴴ) = U * S * Vᴴ ∧ Pᴴ * P = V * Vᴴ ∧ P * Pᴴ = U * Uᴴ := by
  dsimp
  refine ⟨?_, ?_, ?_⟩
  · simpa only [Matrix.mul_assoc] using cancel U V (S * Vᴴ) hv
  · simpa only [Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose] using
      cancel V U Vᴴ hu
  · simpa only [Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose] using
      cancel U V Uᴴ hv

/-- For complete square singular bases both projectors are identities. -/
theorem square_unitary [Fintype n] [DecidableEq n] (U V : Matrix n n 𝕜)
    (hu : Uᴴ * U = 1) (hv : Vᴴ * V = 1) :
    (U * Vᴴ)ᴴ * (U * Vᴴ) = 1 ∧ (U * Vᴴ) * (U * Vᴴ)ᴴ = 1 := by
  obtain ⟨_, h₁, h₂⟩ := compact_polar U V 1 hu hv
  exact ⟨h₁.trans (mul_eq_one_comm.mp hv), h₂.trans (mul_eq_one_comm.mp hu)⟩

section Readouts

variable [Fintype r] [DecidableEq r]

/-- Gather a row of each of the paired singular bases and contract with the mapped weights. -/
theorem singular_entry (U : Matrix m r 𝕜) (V : Matrix n r 𝕜) (w : r → 𝕜)
    (i : m) (j : n) :
    (U * Matrix.diagonal w * Vᴴ) i j = ∑ k, U i k * w k * star (V j k) := by
  rw [Matrix.mul_apply]
  simp only [Matrix.mul_diagonal, Matrix.conjTranspose_apply]

/-- Trace contracts paired basis entries at the same row. -/
theorem singular_trace [Fintype n] (U V : Matrix n r 𝕜) (w : r → 𝕜) :
    (U * Matrix.diagonal w * Vᴴ).trace = ∑ i, ∑ k, U i k * w k * star (V i k) := by
  unfold Matrix.trace Matrix.diag
  simp only [singular_entry]

/-- The quadratic form projects the vector into the right basis, weights each
coordinate, lifts through the left basis, and pairs with the original vector. -/
theorem singular_quad [Fintype n] (U V : Matrix n r 𝕜) (w : r → 𝕜) (b : n → 𝕜) :
    star b ⬝ᵥ ((U * Matrix.diagonal w * Vᴴ) *ᵥ b) =
      star b ⬝ᵥ (U *ᵥ (fun j ↦ w j * (Vᴴ *ᵥ b) j)) := by
  simp only [← Matrix.mulVec_mulVec]
  exact congrArg (fun x ↦ star b ⬝ᵥ (U *ᵥ x)) (funext (Matrix.mulVec_diagonal w (Vᴴ *ᵥ b)))

end Readouts

/-- A common unitary rotation inside equal-value blocks commutes with the
mapped diagonal. Independent choices on the null spaces contribute zero. -/
theorem singular_function {z : Type*} [Fintype r] [DecidableEq r] [Fintype z] [DecidableEq z]
    (U : Matrix m r 𝕜) (V : Matrix n r 𝕜) (Q : Matrix r r 𝕜)
    (s : r → ℝ) (f : ℝ → 𝕜)
    (hq : Q * Qᴴ = 1) (support : ∀ i j, s i ≠ s j → Q i j = 0)
    (U₀ : Matrix m z 𝕜) (V₀ : Matrix n z 𝕜) :
    let F := Matrix.diagonal (f ∘ s)
    (U * Q) * F * (V * Q)ᴴ = U * F * Vᴴ ∧
      (f 0 = 0 → (U * Q) * F * (V * Q)ᴴ + U₀ * Matrix.diagonal (fun _ : z ↦ f 0) * V₀ᴴ =
        U * F * Vᴴ) := by
  intro F
  have comm : Q * F = F * Q := by
    ext i j
    simp only [F, Matrix.mul_diagonal, Matrix.diagonal_mul, Function.comp_apply]
    by_cases h : s i = s j
    · rw [h, mul_comm]
    · simp [support i j h]
  have invariant : (U * Q) * F * (V * Q)ᴴ = U * F * Vᴴ := by
    simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc]
    rw [← Matrix.mul_assoc Q F, comm, Matrix.mul_assoc, ← Matrix.mul_assoc Q Qᴴ, hq, Matrix.one_mul]
  refine ⟨invariant, fun hf ↦ ?_⟩
  simpa only [hf, Matrix.diagonal_zero, Matrix.mul_zero, Matrix.zero_mul, add_zero] using invariant

/-- In paired singular coordinates the symmetric and skew parts of a pair
of basis velocities carry the difference and sum divided differences. -/
theorem loewner_blocks (s t f g l h x y : 𝕜)
    (diff : l * (t - s) = g - f) (add : h * (t + s) = g + f) :
    l * ((t - s) * (x + y) / 2) + h * ((t + s) * (x - y) / 2) = g * x - f * y := by
  linear_combination (x + y) / 2 * diff + (x - y) / 2 * add

/-- With B D = C A and invertible coordinate factors, ordinary triplets of B
are precisely the metric triplets of A in the pulled-back inner products. -/
theorem metric_equivalence [Fintype m] [Fintype n] [Fintype r] [DecidableEq r]
    [DecidableEq m] [DecidableEq n]
    (A B : Matrix m n 𝕜) (C Ci : Matrix m m 𝕜) (D Di : Matrix n n 𝕜)
    (U : Matrix m r 𝕜) (V : Matrix n r 𝕜) (S : Matrix r r 𝕜)
    (hc : Ci * C = 1) (hd : D * Di = 1) (hb : B * D = C * A) :
    ((C * U)ᴴ * (C * U) = 1 ∧ (D * V)ᴴ * (D * V) = 1 ∧
      B * (D * V) = (C * U) * S ∧ Bᴴ * (C * U) = (D * V) * S) ↔
    (Uᴴ * (Cᴴ * C) * U = 1 ∧ Vᴴ * (Dᴴ * D) * V = 1 ∧
      A * V = U * S ∧ Aᴴ * (Cᴴ * C) * U = (Dᴴ * D) * V * S) := by
  have forward : B * (D * V) = C * (A * V) := by
    rw [← Matrix.mul_assoc, hb, Matrix.mul_assoc]
  have adj := congrArg Matrix.conjTranspose hb
  simp only [Matrix.conjTranspose_mul] at adj
  have backward : Dᴴ * (Bᴴ * (C * U)) = Aᴴ * (Cᴴ * (C * U)) := by
    rw [← Matrix.mul_assoc, adj, Matrix.mul_assoc]
  have hd' := congrArg Matrix.conjTranspose hd
  simp only [Matrix.conjTranspose_mul, Matrix.conjTranspose_one] at hd'
  simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc, forward, and_congr_right_iff]
  intro _ _
  constructor
  · rintro ⟨h₁, h₂⟩
    exact ⟨by simpa only [← Matrix.mul_assoc Ci C, hc, Matrix.one_mul] using
              congrArg (Ci * ·) h₁,
           by rw [← backward, h₂]⟩
  · rintro ⟨h₁, h₂⟩
    refine ⟨by rw [h₁], ?_⟩
    rw [← backward] at h₂
    simpa only [← Matrix.mul_assoc Diᴴ Dᴴ, hd', Matrix.one_mul, Matrix.mul_assoc] using
      congrArg (Diᴴ * ·) h₂

/-- At a diagonal singular core, the half-Gram velocities of the two metrics
convert orthonormal-frame rotations into the original basis velocities.
This is the differentiated equation A V = U S in paired coordinates. -/
theorem metric_velocity (e g h s t x y ds : 𝕜)
    (balanced : e + (g * t - s * h) / 2 = x * t + ds - s * y) :
    e = (x - g / 2) * t + ds - s * (y - h / 2) := by
  linear_combination balanced

end Structax.PolarSVD
