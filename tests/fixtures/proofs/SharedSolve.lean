import Std

namespace Structax.Experiments

abbrev Vector (n : Nat) := Fin n → Int
abbrev Action (n : Nat) := Vector n → Vector n

/-- The provider's solve kernel applies a right inverse on the stated domain. -/
def KernelOK {n : Nat} (A solve : Action n) : Prop :=
  ∀ rhs, A (solve rhs) = rhs

/-- One factor can serve both uses of A in the composed system A B A. -/
theorem sharedSolve {n : Nat} (A B : Action n) {F : Type} (factor : F)
    (solve : F → Action n) (inner : Action n) (valid : F → Prop)
    (premise : valid factor) (provider : ∀ f, valid f → KernelOK A (solve f))
    (middle : KernelOK B inner) (rhs : Vector n) :
    let apply := solve factor
    A (B (A (apply (inner (apply rhs))))) = rhs := by
  have outer := provider factor premise
  dsimp
  rw [outer, middle, outer]

/-- A per-coordinate bound on the measured residual plus action error bounds
the corresponding residual of the original system. -/
theorem originalResidual {n : Nat} (A computed : Action n) (x rhs : Vector n)
    (tolerance error : Int)
    (measured : ∀ i, -(tolerance) ≤ computed x i - rhs i ∧ computed x i - rhs i ≤ tolerance)
    (accuracy : ∀ i, -error ≤ A x i - computed x i ∧ A x i - computed x i ≤ error) :
    ∀ i, -(tolerance + error) ≤ A x i - rhs i ∧ A x i - rhs i ≤ tolerance + error := by
  intro i
  have m := measured i
  have e := accuracy i
  omega

end Structax.Experiments
