module

public import Mathlib.Analysis.Calculus.FDeriv.Mul
public import Mathlib.Analysis.Calculus.FDeriv.Prod

public section

open ContinuousLinearMap

/-- Each coordinate of a real diagonal action, with both stored inputs free.
No positivity or invertibility premise is needed for multiplication. -/
theorem Structax.Diagonal.action_derivative (d b : ℝ) :
    HasFDerivAt (fun p : ℝ × ℝ => p.1 * p.2)
      (d • snd ℝ ℝ ℝ + b • fst ℝ ℝ ℝ) (d, b) :=
  (hasFDerivAt_fst (𝕜 := ℝ) (p := (d, b))).mul (hasFDerivAt_snd (p := (d, b)))
