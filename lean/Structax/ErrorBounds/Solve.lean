module

public import Mathlib.Analysis.InnerProductSpace.LinearMap
public import Mathlib.Tactic

public section

/-! # What a residual on the original system implies

Each statement concerns a single returned column `y`. The operator norm is induced
by the inner product. The perturbation may depend on the column and need not
preserve the structure of the input operator.
-/

namespace Structax.ErrorBounds

open InnerProductSpace

variable {𝕜 E : Type*} [RCLike 𝕜] [NormedAddCommGroup E] [InnerProductSpace 𝕜 E]
variable (A : E →L[𝕜] E) (b y : E) {ε : ℝ}

theorem rhs_backward (h : ‖b - A y‖ ≤ ε * ‖b‖) :
    ∃ db : E, A y = b + db ∧ ‖db‖ ≤ ε * ‖b‖ :=
  ⟨-(b - A y), by abel, by rwa [norm_neg]⟩

/-- Map the returned vector to the required correction by a rank-one update. -/
noncomputable def correction (𝕜 : Type*) [RCLike 𝕜] [InnerProductSpace 𝕜 E] (y r : E) :
    E →L[𝕜] E :=
  ((‖y‖ : 𝕜) ^ 2)⁻¹ • rankOne 𝕜 r y

lemma correction_spec (hy : y ≠ 0) (r : E) :
    correction 𝕜 y r y = r ∧ ‖correction 𝕜 y r‖ = ‖r‖ / ‖y‖ := by
  have hn := norm_pos_iff.mpr hy
  constructor
  · have hn' : (‖y‖ : 𝕜) ≠ 0 := by exact_mod_cast hn.ne'
    simp only [correction, smul_apply, rankOne_apply,
      inner_self_eq_norm_sq_to_K, smul_smul, inv_mul_cancel₀ (pow_ne_zero 2 hn'), one_smul]
  · simp only [correction, norm_smul, norm_inv, norm_pow, RCLike.norm_ofReal,
      abs_of_nonneg hn.le, norm_rankOne]
    field_simp

theorem matrix_backward (hy : y ≠ 0) :
    let dA := correction 𝕜 y (b - A y)
    (A + dA) y = b ∧ ‖dA‖ = ‖b - A y‖ / ‖y‖ := by
  obtain ⟨act, size⟩ := correction_spec (𝕜 := 𝕜) y hy (b - A y)
  exact ⟨by rw [add_apply, act, add_sub_cancel], size⟩

theorem matrix_relative (hy : y ≠ 0) (h : ‖b - A y‖ ≤ ε * ‖A‖ * ‖y‖) :
    ∃ dA : E →L[𝕜] E, (A + dA) y = b ∧ ‖dA‖ ≤ ε * ‖A‖ := by
  obtain ⟨act, size⟩ := matrix_backward A b y hy
  exact ⟨_, act, size.le.trans ((div_le_iff₀ (norm_pos_iff.mpr hy)).mpr h)⟩

/-- A relative residual with denominator `‖b‖` entails a weaker matrix bound. -/
theorem matrix_of_rhs (hy : y ≠ 0) (hε : 0 ≤ ε) (hlt : ε < 1)
    (h : ‖b - A y‖ ≤ ε * ‖b‖) :
    ∃ dA : E →L[𝕜] E, (A + dA) y = b ∧ ‖dA‖ ≤ ε / (1 - ε) * ‖A‖ := by
  apply matrix_relative A b y hy
  have hb : ‖b‖ ≤ ‖b - A y‖ + ‖A‖ * ‖y‖ := by
    simpa using (norm_add_le (b - A y) (A y)).trans (add_le_add_right (A.le_opNorm y) _)
  rw [div_mul_eq_mul_div, div_mul_eq_mul_div, le_div_iff₀ (sub_pos.mpr hlt)]
  linarith [mul_le_mul_of_nonneg_left hb hε]

/-- Splitting the residual in proportion to the two contributions to the
denominator gives simultaneous relative perturbations. -/
theorem joint_backward (hε : 0 ≤ ε) (h : ‖b - A y‖ ≤ ε * (‖A‖ * ‖y‖ + ‖b‖)) :
    ∃ (dA : E →L[𝕜] E) (db : E), (A + dA) y = b + db ∧
      ‖dA‖ ≤ ε * ‖A‖ ∧ ‖db‖ ≤ ε * ‖b‖ := by
  by_cases he : b = A y
  · exact ⟨0, 0, by simp [he], by simp; positivity, by simp; positivity⟩
  have hr := norm_pos_iff.mpr (sub_ne_zero.mpr he)
  let D := ‖A‖ * ‖y‖ + ‖b‖
  have hd : 0 < D := pos_of_mul_pos_right (hr.trans_le h) hε
  by_cases hy : y = 0
  · obtain ⟨db, act, size⟩ := rhs_backward A b y (ε := ε) (by simpa [hy] using h)
    exact ⟨0, db, by simp [act], by simp; positivity, size⟩
  let part (t : ℝ) := ((t / D : ℝ) : 𝕜) • (b - A y)
  have bound (t : ℝ) (ht : 0 ≤ t) : ‖part t‖ ≤ ε * t := by
    have hp := div_nonneg ht hd.le
    rw [show part t = _ from rfl, norm_smul, RCLike.norm_ofReal, abs_of_nonneg hp]
    exact (mul_le_mul_of_nonneg_left h hp).trans_eq (by change t / D * (ε * D) = _; field_simp)
  have split : part (‖A‖ * ‖y‖) + part ‖b‖ = b - A y := by
    unfold part
    rw [← add_smul, ← RCLike.ofReal_add, ← add_div, div_self hd.ne', RCLike.ofReal_one, one_smul]
  obtain ⟨act, size⟩ := correction_spec (𝕜 := 𝕜) y hy (part (‖A‖ * ‖y‖))
  refine ⟨correction 𝕜 y (part (‖A‖ * ‖y‖)), -part ‖b‖, ?_, ?_, ?_⟩
  · rw [add_apply, act, ← sub_eq_add_neg, eq_sub_iff_add_eq, add_assoc, split, add_sub_cancel]
  · rw [size, div_le_iff₀ (norm_pos_iff.mpr hy), mul_assoc]
    exact bound _ (by positivity)
  · rw [norm_neg]
    exact bound _ (norm_nonneg _)

/-- A left inverse is sufficient for a forward bound. -/
theorem forward (x : E) (hx : A x = b) (B : E →L[𝕜] E) (hi : Function.LeftInverse B A)
    {M : ℝ} (hM : ‖B‖ ≤ M) : ‖y - x‖ ≤ M * ‖b - A y‖ := by
  rw [norm_sub_rev, ← hx]
  simpa only [map_sub, hi x, hi y] using B.le_of_opNorm_le hM (A x - A y)

/-- A lower bound on the Hermitian part suffices, including the case A ≽ α I. -/
theorem forward_coercive (x : E) (hx : A x = b)
    {α : ℝ} (hα : 0 < α) (h : ∀ z, α * ‖z‖ ^ 2 ≤ RCLike.re (inner 𝕜 z (A z))) :
    ‖y - x‖ ≤ (1 / α) * ‖b - A y‖ := by
  rw [norm_sub_rev, ← hx, ← map_sub, one_div, le_inv_mul_iff₀ hα]
  by_cases hz : x - y = 0
  · simp [hz]
  apply le_of_mul_le_mul_right _ (norm_pos_iff.mpr hz)
  rw [mul_assoc, ← sq, mul_comm ‖A _‖]
  exact (h _).trans (re_inner_le_norm _ _)

end Structax.ErrorBounds
