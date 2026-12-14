module

public import Structax.ErrorBounds.Solve
public import Mathlib.Analysis.CStarAlgebra.Matrix

public section

/-! # The exact rational check on the bits returned by a diagonal solve -/

namespace Structax.ErrorBounds

open scoped Matrix.Norms.L2Operator
open Matrix WithLp

/-- The arguments are squared magnitudes. The sign test before squaring the
excess is essential, particularly when the residual vanishes. -/
def within (ε r a b : ℝ) : Prop :=
  let excess := r - ε ^ 2 * (a + b)
  excess ≤ 0 ∨ excess ^ 2 ≤ 4 * ε ^ 4 * a * b

lemma within_iff {ε r a b : ℝ} (he : 0 ≤ ε) (hr : 0 ≤ r) (ha : 0 ≤ a) (hb : 0 ≤ b) :
    within ε (r ^ 2) (a ^ 2) (b ^ 2) ↔ r ≤ ε * (a + b) := by
  let t := 2 * ε ^ 2 * a * b
  have ht : 0 ≤ t := by unfold t; positivity
  rw [← sq_le_sq₀ hr (by positivity)]
  unfold within
  dsimp only
  rw [show 4 * ε ^ 4 * a ^ 2 * b ^ 2 = t ^ 2 by unfold t; ring]
  constructor
  · rintro (h | h)
    · unfold t at ht
      linarith
    · have h' := Real.le_sqrt_of_sq_le h
      rw [Real.sqrt_sq ht] at h'
      unfold t at h'
      linarith
  · intro h
    by_cases hs : r ^ 2 - ε ^ 2 * (a ^ 2 + b ^ 2) ≤ 0
    · exact Or.inl hs
    right
    rw [sq_le_sq₀ (le_of_not_ge hs) ht]
    unfold t
    linarith

variable {n : ℕ}

def residualSq (d b y : Fin n → ℝ) : ℝ :=
  ∑ i, (d i * y i - b i) ^ 2

/-- The predicate evaluated by the independent rational pass on each successful
column. The norm of a function on a finite type is the maximum absolute entry. -/
def accepted (ε : ℝ) (d b y : Fin n → ℝ) : Prop :=
  within ε (residualSq d b y) (‖d‖ ^ 2 * ∑ i, y i ^ 2) (∑ i, b i ^ 2)

/-- The two claims refer to the same original system and returned column. -/
def guarantees (ε : ℝ) (d b y x : Fin n → ℝ) : Prop :=
  let A := toEuclideanCLM (n := Fin n) (𝕜 := ℝ) (diagonal d)
  let rhs : EuclideanSpace ℝ (Fin n) := toLp 2 b
  let out : EuclideanSpace ℝ (Fin n) := toLp 2 y
  (∃ (dA : EuclideanSpace ℝ (Fin n) →L[ℝ] EuclideanSpace ℝ (Fin n)) (db : EuclideanSpace ℝ (Fin n)),
    (A + dA) out = rhs + db ∧ ‖dA‖ ≤ ε * ‖A‖ ∧ ‖db‖ ≤ ε * ‖rhs‖) ∧
  ‖out - toLp 2 x‖ ^ 2 ≤ ‖d⁻¹‖ ^ 2 * residualSq d b y

theorem diagonal_bounds {d b y x : Fin n → ℝ} {ε : ℝ}
    (hd : ∀ i, d i ≠ 0) (hx : ∀ i, d i * x i = b i)
    (he : 0 ≤ ε) (hc : accepted ε d b y) : guarantees ε d b y x := by
  let A := toEuclideanCLM (n := Fin n) (𝕜 := ℝ) (diagonal d)
  let B := toEuclideanCLM (n := Fin n) (𝕜 := ℝ) (diagonal d⁻¹)
  let rhs : EuclideanSpace ℝ (Fin n) := toLp 2 b
  let out : EuclideanSpace ℝ (Fin n) := toLp 2 y
  have hr : ‖rhs - A out‖ ^ 2 = residualSq d b y := by
    rw [norm_sub_rev]
    simp only [EuclideanSpace.real_norm_sq_eq, residualSq, PiLp.sub_apply, A,
      ofLp_toEuclideanCLM, mulVec_diagonal, rhs, out]
  constructor
  · apply joint_backward A rhs out he
    rw [← within_iff he (norm_nonneg _) (by positivity) (norm_nonneg _), hr, mul_pow]
    simpa only [accepted, A, l2_opNorm_toEuclideanCLM, l2_opNorm_diagonal,
      EuclideanSpace.real_norm_sq_eq, out, rhs, PiLp.toLp_apply] using hc
  · have left : Function.LeftInverse B A := by
      intro v
      ext i
      simp [A, B, ofLp_toEuclideanCLM, mulVec_diagonal, hd]
    have sol : A (toLp 2 x) = rhs := by
      ext i
      simp [A, rhs, mulVec_diagonal, hx]
    have hm : ‖B‖ ≤ ‖d⁻¹‖ := by
      unfold B
      rw [l2_opNorm_toEuclideanCLM, l2_opNorm_diagonal]
    have hf := forward A rhs out _ sol B left hm
    rw [← hr, ← mul_pow]
    exact pow_le_pow_left₀ (norm_nonneg _) hf 2

end Structax.ErrorBounds
