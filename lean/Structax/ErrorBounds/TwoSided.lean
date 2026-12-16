module

public import Structax.ErrorBounds.Solve
public import Structax.ErrorBounds.Stability
public import Mathlib.Tactic

@[expose] public section

/-!
# Two-sided errors of a returned solution

`ErrorBounds.Solve` bounds the errors of a column from above. The theorems here add the
lower sides, so a test can also prove that a tolerance is exceeded. A tolerance strictly
between the two sides leaves the question open, and `unresolved_iff` states that no
other argument from the same enclosure could settle it.

The forward bounds read the residual `b - A y` of the original system. The lower side
divides by an upper norm bound. The upper side needs stability evidence, and a lower
norm bound cannot replace it.
-/

namespace Structax.ErrorBounds.TwoSided

open Stability

/-! ## Decisions from an enclosure -/

theorem certified_pass {lo hi tol v : ℝ} (hv : v ∈ Set.Icc lo hi) (h : hi ≤ tol) : v ≤ tol :=
  hv.2.trans h

theorem certified_fail {lo hi tol v : ℝ} (hv : v ∈ Set.Icc lo hi) (h : tol < lo) : ¬ v ≤ tol :=
  (h.trans_le hv.1).not_ge

/-- Neither decision applies exactly when the enclosure admits both answers. -/
theorem unresolved_iff {lo hi tol : ℝ} (h : lo ≤ hi) :
    (¬ hi ≤ tol ∧ ¬ tol < lo) ↔
      (∃ v ∈ Set.Icc lo hi, v ≤ tol) ∧ ∃ v ∈ Set.Icc lo hi, ¬ v ≤ tol := by
  constructor
  · rintro ⟨hp, hf⟩
    exact ⟨⟨lo, ⟨le_rfl, h⟩, not_lt.mp hf⟩, hi, ⟨h, le_rfl⟩, hp⟩
  · rintro ⟨⟨v, hv, pass⟩, w, hw, fail⟩
    exact ⟨fun hp => fail (certified_pass hw hp), fun hf => certified_fail hv hf pass⟩

/-- Rational bounds on a square bound the magnitude itself. -/
theorem root_enclosure {lo hi v : ℝ} (hv : 0 ≤ v) (hh : 0 ≤ hi) (hl : lo ^ 2 ≤ v ^ 2)
    (hu : v ^ 2 ≤ hi ^ 2) : v ∈ Set.Icc lo hi :=
  ⟨abs_le_of_sq_le_sq' hl hv |>.2, abs_le_of_sq_le_sq' hu hh |>.2⟩

variable {𝕜 E F : Type*} [RCLike 𝕜]
variable [NormedAddCommGroup E] [InnerProductSpace 𝕜 E]
variable [NormedAddCommGroup F] [InnerProductSpace 𝕜 F]

/-! ## Forward error -/

/-- A residual forces an error of at least its size over the norm. -/
theorem forward_lower {A : E →L[𝕜] F} {b : F} {x y : E} (hx : A x = b) (N : NormBounds A)
    {r : ℝ} (hr : r ≤ ‖b - A y‖) : r / N.upper ≤ ‖y - x‖ := by
  refine div_le_of_le_mul₀ N.upper_nonneg (norm_nonneg _) (hr.trans ?_)
  rw [← hx, ← map_sub, norm_sub_rev y x, mul_comm]
  exact A.le_of_opNorm_le N.le_upper _

theorem forward_upper {A : E →L[𝕜] F} {b : F} {x y : E} (hx : A x = b) (S : MinSingular A)
    (hS : 0 < S.lower) {r : ℝ} (hr : ‖b - A y‖ ≤ r) : ‖y - x‖ ≤ 1 / S.lower * r := by
  rw [one_div, ← div_eq_inv_mul, le_div_iff₀ hS, mul_comm, norm_sub_rev]
  refine (S.bound (x - y)).trans ?_
  rwa [map_sub, hx]

theorem forward_enclosure {A : E →L[𝕜] F} {b : F} {x y : E} (hx : A x = b) (N : NormBounds A)
    (S : MinSingular A) (hS : 0 < S.lower) {lo hi : ℝ} (hr : ‖b - A y‖ ∈ Set.Icc lo hi) :
    ‖y - x‖ ∈ Set.Icc (lo / N.upper) (1 / S.lower * hi) :=
  ⟨forward_lower hx N hr.1, forward_upper hx S hS hr.2⟩

/-! ## Joint normwise backward error -/

variable {A : E →L[𝕜] E} {b y : E}

/-- The returned column solves a system within a relative distance `η` of the original. -/
def Explains (A : E →L[𝕜] E) (b y : E) (η : ℝ) : Prop :=
  ∃ (dA : E →L[𝕜] E) (db : E), (A + dA) y = b + db ∧ ‖dA‖ ≤ η * ‖A‖ ∧ ‖db‖ ≤ η * ‖b‖

/-- Division gives `0 / 0 = 0`, and a zero denominator forces a zero residual. -/
noncomputable def backwardError (A : E →L[𝕜] E) (b y : E) : ℝ :=
  ‖b - A y‖ / (‖A‖ * ‖y‖ + ‖b‖)

lemma residual_le_scale : ‖b - A y‖ ≤ ‖A‖ * ‖y‖ + ‖b‖ := by
  rw [add_comm]
  exact (norm_sub_le _ _).trans (add_le_add le_rfl (A.le_opNorm y))

lemma residual_of_explains {η : ℝ} (h : Explains A b y η) :
    ‖b - A y‖ ≤ η * (‖A‖ * ‖y‖ + ‖b‖) := by
  obtain ⟨dA, db, e, hA, hb⟩ := h
  have r : b - A y = dA y - db := by
    rw [add_apply] at e
    rw [sub_eq_sub_iff_add_eq_add, add_comm (dA y), e]
  rw [r]
  calc ‖dA y - db‖ ≤ ‖dA y‖ + ‖db‖ := norm_sub_le _ _
    _ ≤ η * ‖A‖ * ‖y‖ + η * ‖b‖ := add_le_add (dA.le_of_opNorm_le hA y) hb
    _ = η * (‖A‖ * ‖y‖ + ‖b‖) := by ring

/-- No smaller relative perturbation explains the column, and this one does. -/
theorem explains_iff {η : ℝ} (hη : 0 ≤ η) : Explains A b y η ↔ backwardError A b y ≤ η := by
  have hD : 0 ≤ ‖A‖ * ‖y‖ + ‖b‖ := by positivity
  constructor
  · exact fun h => div_le_of_le_mul₀ hD hη (residual_of_explains h)
  · intro h
    refine joint_backward A b y hη ?_
    obtain hz | hp := hD.eq_or_lt
    · exact residual_le_scale.trans (by rw [← hz, mul_zero])
    · exact (div_le_iff₀ hp).mp h

/-- On a nondegenerate column the quotient is the least admissible tolerance. -/
theorem backward_isLeast (hD : 0 < ‖A‖ * ‖y‖ + ‖b‖) :
    IsLeast {η | Explains A b y η} (backwardError A b y) :=
  ⟨(explains_iff (by unfold backwardError; positivity)).mpr le_rfl,
    fun _ h => (div_le_iff₀ hD).mpr (residual_of_explains h)⟩

/-- The trivial correction `dA = -A`, `db = -b` explains every column. -/
theorem backward_le_one : backwardError A b y ≤ 1 :=
  div_le_one_of_le₀ residual_le_scale (by positivity)

/-- The lower side divides by an upper scale and the upper side by a lower scale.
`NormBounds.lower` is the only norm evidence that may enter the second one. -/
theorem backward_enclosure (N : NormBounds A) {rl ru yl yu bl bu : ℝ} (hy : 0 ≤ yl)
    (hr : ‖b - A y‖ ∈ Set.Icc rl ru) (ny : ‖y‖ ∈ Set.Icc yl yu) (nb : ‖b‖ ∈ Set.Icc bl bu)
    (hD : 0 < N.lower * yl + bl) :
    backwardError A b y ∈ Set.Icc (rl / (N.upper * yu + bu)) (ru / (N.lower * yl + bl)) := by
  have low : N.lower * yl + bl ≤ ‖A‖ * ‖y‖ + ‖b‖ :=
    add_le_add (mul_le_mul N.lower_le ny.1 hy (norm_nonneg _)) nb.1
  have high : ‖A‖ * ‖y‖ + ‖b‖ ≤ N.upper * yu + bu :=
    add_le_add (mul_le_mul N.le_upper ny.2 (norm_nonneg _) N.upper_nonneg) nb.2
  have hp := hD.trans_le low
  exact ⟨(div_le_div_of_nonneg_right hr.1 (hp.le.trans high)).trans
      (div_le_div_of_nonneg_left (norm_nonneg _) hp high),
    div_le_div₀ ((norm_nonneg _).trans hr.2) hr.2 hD low⟩

/-- A certified failure excludes every joint perturbation within the tolerance. -/
theorem backward_refuted {lo hi tol : ℝ} (h : backwardError A b y ∈ Set.Icc lo hi)
    (ht : 0 ≤ tol) (hf : tol < lo) : ¬ Explains A b y tol := by
  rw [explains_iff ht]
  exact certified_fail h hf

/-- An upper scale cannot support the upper side. With an upper norm bound of ten in
place of one, the quotient falls below the true backward error. -/
theorem upper_scale_alone :
    ¬ ∀ (A : ℝ →L[ℝ] ℝ) (b y u : ℝ), ‖A‖ ≤ u →
      backwardError A b y ≤ ‖b - A y‖ / (u * ‖y‖ + ‖b‖) := by
  intro h
  have hq := h (ContinuousLinearMap.id ℝ ℝ) 1 (7 / 8) 10 (by norm_num)
  norm_num [backwardError, abs_of_pos] at hq

end Structax.ErrorBounds.TwoSided
