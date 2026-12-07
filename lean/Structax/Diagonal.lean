module

public import Mathlib.Analysis.RCLike.Basic
public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.LinearAlgebra.Matrix.Symmetric

public section

/-! # Roots of diagonal matrices -/

open scoped Matrix

/-- Taking entrywise square roots gives a root of a nonnegative real diagonal matrix. -/
theorem Structax.Diagonal.root {n : Type*} [Fintype n] [DecidableEq n]
    (d : n → ℝ) (hd : ∀ i, 0 ≤ d i) :
    Matrix.diagonal (fun i ↦ √(d i)) * (Matrix.diagonal (fun i ↦ √(d i)))ᴴ =
      Matrix.diagonal d := by
  rw [Matrix.diagonal_conjTranspose, Matrix.diagonal_mul_diagonal]
  congr
  funext i
  exact Real.mul_self_sqrt (hd i)
