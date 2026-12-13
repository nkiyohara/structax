import Structax.ErrorBounds.Product
import Structax.ErrorBounds.Diagonal

open Structax.ErrorBounds
open ContinuousLinearMap

-- The relative residual is exactly 1/8. The unique matrix correction is 1/7.
example : |(1 : ℝ) - 1 * (7/8)| ≤ (1/8) * |1| ∧
    (∀ δ : ℝ, (1 + δ) * (7/8) = 1 → δ = 1/7 ∧ |δ| > 1/8) := by
  refine ⟨by norm_num, fun δ h => ?_⟩
  have hd : δ = 1/7 := by linarith
  norm_num [hd]

-- A loose upper bound of 10 in place of the actual norm 1 falsely passes.
example : within (1/16) ((1 - 7/8)^2) ((10 * (7/8))^2) (1^2) ∧
    ¬ within (1/16) ((1 - 7/8)^2) ((1 * (7/8))^2) (1^2) := by
  norm_num [within]

-- The zero denominator and zero returned vector require no division.
example (A : ℂ →L[ℂ] ℂ) :
    ∃ (dA : ℂ →L[ℂ] ℂ) (db : ℂ), (A + dA) 0 = 0 + db ∧
      ‖dA‖ ≤ 0 * ‖A‖ ∧ ‖db‖ ≤ 0 * ‖(0 : ℂ)‖ :=
  joint_backward A 0 0 le_rfl (by simp)

-- The complex correction must use the conjugate of the returned coordinate.
example (A : ℂ →L[ℂ] ℂ) (b : ℂ) :
    (A + correction ℂ Complex.I (b - A Complex.I)) Complex.I = b ∧
      ‖correction ℂ Complex.I (b - A Complex.I)‖ = ‖b - A Complex.I‖ := by
  simpa using matrix_backward A b Complex.I Complex.I_ne_zero

example (A : ℝ →L[ℝ] ℝ) (b y : ℝ) (hy : y ≠ 0) (h : ‖b - A y‖ ≤ 1/8 * ‖b‖) :
    ∃ dA : ℝ →L[ℝ] ℝ, (A + dA) y = b ∧ ‖dA‖ ≤ 1/7 * ‖A‖ := by
  convert matrix_of_rhs A b y hy (by norm_num : (0 : ℝ) ≤ 1/8) (by norm_num) h using 4
  norm_num

example (A : ℂ →L[ℂ] ℂ) (b y x : ℂ) (hx : A x = b)
    (h : ∀ z, 2 * ‖z‖ ^ 2 ≤ (inner ℂ z (A z)).re) :
    ‖y - x‖ ≤ (1/2) * ‖b - A y‖ :=
  forward_coercive A b y x hx (by norm_num) h

-- The same approximation is used twice. The quadratic contribution is necessary.
example : ‖(2 : ℝ) * 2 - 1 * 1‖ ≤ 1 * 1 + 1 * 1 + 1 * 1 ∧
    ¬ ‖(2 : ℝ) * 2 - 1 * 1‖ ≤ 1 * 1 + 1 * 1 := by
  constructor
  · apply product <;> norm_num [Real.norm_eq_abs]
  · norm_num [Real.norm_eq_abs]
