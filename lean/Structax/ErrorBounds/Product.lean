module

public import Mathlib.Analysis.Normed.Ring.Basic
public import Mathlib.Tactic.Ring

public section

namespace Structax.ErrorBounds

/-- The upper bounds concern the exact factors. The same approximation may
occur in both positions. No independence or commutativity is required. -/
theorem product {R : Type*} [NormedRing R] {A B a b : R} {u v e f : ℝ}
    (hu : ‖A‖ ≤ u) (hv : ‖B‖ ≤ v) (he : ‖a - A‖ ≤ e) (hf : ‖b - B‖ ≤ f) :
    ‖a * b - A * B‖ ≤ e * v + u * f + e * f := by
  have hb : ‖b‖ ≤ v + f := by
    simpa using (norm_add_le B (b - B)).trans (add_le_add hv hf)
  calc
    _ = ‖(a - A) * b + A * (b - B)‖ := by rw [sub_mul, mul_sub, sub_add_sub_cancel]
    _ ≤ ‖(a - A) * b‖ + ‖A * (b - B)‖ := norm_add_le _ _
    _ ≤ e * (v + f) + u * f := add_le_add
      ((norm_mul_le _ _).trans (mul_le_mul he hb (norm_nonneg _) ((norm_nonneg _).trans he)))
      ((norm_mul_le _ _).trans (mul_le_mul hu hf (norm_nonneg _) ((norm_nonneg _).trans hu)))
    _ = _ := by ring

end Structax.ErrorBounds
