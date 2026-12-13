module

public import Mathlib.Basic.Real.Basic

public section

namespace Structax.CheckedSolve

open scoped Classical

/-- The independent query contract for a diagonal solve with multiple right-hand sides.
The last two flags describe the runtime residual and finite-result checks on a column.
They are arbitrary so that no numerical accuracy assumption is needed to prove the
exact equation. Success must be possible whenever all three checks pass. -/
noncomputable def Solves (entry : ℝ → ℝ → ℝ) (status : Bool → Bool → Bool → ℕ) : Prop :=
  ∀ {n m : ℕ} (d : Fin n → ℝ) (b : Fin n → Fin m → ℝ)
    (residual finite : Fin m → Bool) (j : Fin m),
    let valid := ∀ i, d i ≠ 0
    let ok := status (decide valid) (residual j) (finite j) = 0
    (ok ↔ valid ∧ residual j = true ∧ finite j = true) ∧
    (ok → ∀ i, d i * entry (d i) (b i j) = b i j)

end Structax.CheckedSolve
