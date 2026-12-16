import Structax.ErrorBounds.Dyadic

open Structax.ErrorBounds Dyadic

-- Patterns of 1, -1.5 and the largest finite number.
example : binary64.value 0x3FF0000000000000 = ⟨2 ^ 52, -52⟩ := by decide +kernel
example : binary32.value 0xBFC00000 = ⟨-(3 * 2 ^ 22), -23⟩ := by decide +kernel
example : binary64.value 0x7FEFFFFFFFFFFFFF = ⟨2 ^ 53 - 1, 971⟩ := by decide +kernel

-- The smallest subnormal and normal numbers, and both zeros.
example : binary64.value 1 = ⟨1, -1074⟩ ∧ binary32.value 1 = ⟨1, -149⟩ := by decide +kernel
example : binary64.value 0x0010000000000000 = ⟨2 ^ 52, -1074⟩ := by decide +kernel
example : (binary32.value 0).man = 0 ∧ (binary32.value 0x80000000).man = 0 := by decide +kernel
example : binary32.finite 0x80000000 ∧ binary32.finite 0x7F7FFFFF := by decide +kernel

-- Infinities, NaN and patterns that are too long.
example : ¬ binary32.finite 0x7F800000 ∧ ¬ binary32.finite 0xFF800000 ∧
    ¬ binary32.finite 0x7FC00000 ∧ ¬ binary32.finite 0x100000000 := by decide +kernel
example : ¬ binary64.finite 0x7FF0000000000000 ∧ ¬ binary64.finite 0x7FF8000000000000 ∧
    ¬ binary64.finite (2 ^ 64) := by decide +kernel

-- Exact sums and products shift integers, and equal numbers can have different fields.
example : (⟨1, -1074⟩ + ⟨1, 3⟩ : Number) = ⟨2 ^ 1077 + 1, -1074⟩ := by decide +kernel
example : (⟨6, -1⟩ : Number) ≤ ⟨3, 0⟩ ∧ (⟨3, 0⟩ : Number) ≤ ⟨6, -1⟩ := by decide +kernel

-- The equation 3 x = 1 with the answer 1/4. Its error is 1/12, which is not dyadic.
abbrev three (_ : ℕ) : ℕ := 0x4008000000000000
abbrev one (_ : ℕ) : ℕ := 0x3FF0000000000000
abbrev quarter (_ : ℕ) : ℕ := 0x3FD0000000000000
abbrev claim (upper : Number) : Bool :=
  diagonalCheck binary64 1 three one quarter (fun _ => ⟨5, -6⟩) (fun _ => upper)
    ⟨⟨1, -2⟩, ⟨1, -2⟩, ⟨5, -6⟩, upper⟩

example (x : EuclideanSpace ℝ (Fin 1))
    (hx : Stability.op (Matrix.diagonal fun i : Fin 1 => (binary64.value (three i)).toReal) x =
      vector binary64 1 one) :
    ‖vector binary64 1 quarter - x‖ ∈ Set.Icc (5 / 64) (3 / 32) := by
  have h := (diagonal_sound (by decide +kernel : claim ⟨3, -5⟩ = true)).2 x hx
  norm_num [Number.toReal, zpow_neg] at h
  exact h

-- A twelfth rounded down is no upper bound.
example : claim ⟨5, -6⟩ = false := by decide +kernel

-- A shift of one and the factor one leave the defect zero for the matrix two.
example (z : EuclideanSpace ℝ (Fin 1)) :
    ‖z‖ ^ 2 ≤ inner ℝ z (Stability.op (band binary64 1 0 fun _ _ => 0x4000000000000000) z) := by
  have h := defect_coercive (by decide +kernel : defectCheck binary64 1 0
    (fun _ _ => 0x4000000000000000) (fun _ _ => ⟨1, 0⟩) ⟨1, 0⟩ ⟨0, 0⟩ = true) z
  rw [show (⟨1, 0⟩ - ⟨0, 0⟩ : Number) = ⟨1, 0⟩ by decide +kernel] at h
  simpa [Number.toReal] using h
