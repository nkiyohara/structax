module

public import Structax.IR.Kernel
import all Structax.IR
import all Structax.IR.Kernel

@[expose] public section

/-!
# Diagonal division as a premise-bearing kernel

`Structax.IR.Expr` has no pointwise division and needs none. A diagonal solve
calls a reciprocal kernel on a guarded divisor and binds the returned entries,
as a diagonal matrix, ahead of the original inputs. The program then only
multiplies registers. The kernel's exact equation is a premise. It is needed
only where the divisor check succeeds, and a failed check requires nothing of
the returned entries. Passing the check discharges the premise for the exact
interpretation of the guarded kernel, so a successful column needs no
assumption about division at all.
-/

namespace Structax.IR

variable {K : Type} [RCLike K] {n : ℕ}

/-- The entries returned by the reciprocal kernel for one divisor. -/
structure Reciprocal (n : ℕ) (K : Type) where
  entries : Fin n → K

namespace Reciprocal

/-- The kernel contract: every returned entry inverts the divisor exactly. -/
def Contracts (w : Reciprocal n K) (d : Fin n → K) : Prop := ∀ i, d i * w.entries i = 1

/-- The guard replaces a zero divisor entry by one before dividing. -/
noncomputable def protect (d : Fin n → K) (i : Fin n) : K := if d i ≠ 0 then d i else 1

/-- The exact interpretation of the reciprocal of a guarded divisor. -/
noncomputable def guarded (d : Fin n → K) : Reciprocal n K := ⟨fun i => (protect d i)⁻¹⟩

/-- The register bound in the start scope of a program. -/
def matrix (w : Reciprocal n K) : Mat n n K := Matrix.diagonal w.entries

/-- On a nonzero entry the guard is the identity and the kernel returns the inverse. -/
lemma guarded_entries {d : Fin n → K} {i : Fin n} (h : d i ≠ 0) :
    (guarded d).entries i = (d i)⁻¹ := by
  simp [guarded, protect, h]

/-- Passing the divisor check discharges the kernel premise. -/
theorem guarded_contracts {d : Fin n → K} (hd : ∀ i, d i ≠ 0) : (guarded d).Contracts d :=
  fun i => by rw [guarded_entries (hd i), mul_inv_cancel₀ (hd i)]

/-- The premise cannot hold vacuously: it forces a nonzero divisor. -/
theorem ne_zero {w : Reciprocal n K} {d : Fin n → K} (h : w.Contracts d) (i : Fin n) :
    d i ≠ 0 := by
  intro zero
  have := h i
  rw [zero, zero_mul] at this
  exact zero_ne_one this

end Reciprocal

end Structax.IR
