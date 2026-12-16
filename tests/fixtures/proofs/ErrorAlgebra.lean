import Structax.ErrorBounds.Composition

open Structax.ErrorBounds
open Stability TwoSided Composition
open ContinuousLinearMap Matrix
open scoped Kronecker

section

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

-- The two kinds of evidence enter at their own sides.
example (A : E →L[ℝ] E) (x y b : E) (hx : A x = b) (N : NormBounds A) (S : MinSingular A)
    (hS : 0 < S.lower) : ‖y - x‖ ∈ Set.Icc (‖b - A y‖ / N.upper) (1 / S.lower * ‖b - A y‖) :=
  forward_enclosure hx N S hS ⟨le_rfl, le_rfl⟩

-- A negative coercivity constant is evidence for a sum, though not for an inverse.
example (A B : E →L[ℝ] E) (C : Coercivity A) (D : Coercivity B) (hC : C.lower = -1)
    (hD : D.lower = 3) (z : E) : 2 * ‖z‖ ^ 2 ≤ inner ℝ z ((A + B) z) := by
  have h := add_coercive C.bound D.bound z
  rw [hC, hD] at h
  norm_num at h
  exact h

end

-- The zero column of a zero system is degenerate. Its backward error is zero.
example : backwardError (0 : ℝ →L[ℝ] ℝ) 0 0 = 0 ∧ Explains (0 : ℝ →L[ℝ] ℝ) 0 0 0 := by
  have h : backwardError (0 : ℝ →L[ℝ] ℝ) 0 0 = 0 := by simp [backwardError]
  exact ⟨h, (explains_iff le_rfl).mpr h.le⟩

-- The least tolerance of a concrete column. Any smaller one is refuted.
example : backwardError (.id ℝ ℝ) 1 (7/8) = 1/15 ∧ ¬ Explains (.id ℝ ℝ) (1 : ℝ) (7/8) (1/16) := by
  have h : backwardError (.id ℝ ℝ) 1 (7/8) = 1/15 := by norm_num [backwardError, abs_of_pos]
  refine ⟨h, backward_refuted (lo := 1/15) (hi := 1/15) ⟨h.ge, h.le⟩ (by norm_num) (by norm_num)⟩

-- Weights make a badly scaled matrix dominant. The Hermitian part alone decides coercivity.
example (z : EuclideanSpace ℝ (Fin 2)) :
    (1/2) * ‖z‖ ^ 2 ≤ RCLike.re (inner ℝ z (op !![1, 4; 0, 16] z)) := by
  refine gershgorin_coercive (w := ![4, 1]) (by intro i; fin_cases i <;> norm_num) ?_ z
  intro i
  fin_cases i <;> simp [Finset.sum_erase_eq_sub, Fin.sum_univ_two] <;> norm_num

-- The smallest singular values multiply and the coercivity constants add.
example (A B : Matrix (Fin 2) (Fin 2) ℂ) (S : MinSingular (op A)) (T : MinSingular (op B))
    (C : Coercivity (op A)) (D : Coercivity (op B)) :
    (kronStability S T).lower = S.lower * T.lower ∧
      (kronSumCoercivity C D).lower = C.lower + D.lower := ⟨rfl, rfl⟩
