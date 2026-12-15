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

variable {K : Type} [RCLike K] {n m : ℕ}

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

/-- The pointwise product of two kernel results. -/
def mul (v w : Reciprocal n K) : Reciprocal n K := ⟨fun i => v.entries i * w.entries i⟩

/-- The register bound in the start scope of a program. -/
def matrix (w : Reciprocal n K) : Mat n n K := Matrix.diagonal w.entries

lemma protect_ne_zero (d : Fin n → K) (i : Fin n) : protect d i ≠ 0 := by
  unfold protect
  split_ifs with h
  · exact h
  · exact one_ne_zero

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

/-- The returned entries are determined by the premise. -/
theorem entries_eq {w : Reciprocal n K} {d : Fin n → K} (h : w.Contracts d) (i : Fin n) :
    w.entries i = (d i)⁻¹ :=
  eq_inv_of_mul_eq_one_right (h i)

/-- Kernel results for two divisors invert their pointwise product. -/
theorem mul_contracts {v w : Reciprocal n K} {d e : Fin n → K} (hv : v.Contracts d)
    (hw : w.Contracts e) : (v.mul w).Contracts (fun i => d i * e i) := by
  intro i
  calc d i * e i * (v.entries i * w.entries i)
      = (d i * v.entries i) * (e i * w.entries i) := by ring
    _ = 1 := by rw [hv i, hw i, one_mul]

/-- The original diagonal cancels the bound register on the left. -/
theorem cancel {w : Reciprocal n K} {d : Fin n → K} (h : w.Contracts d) :
    Matrix.diagonal d * w.matrix = 1 := by
  have one : (fun i => d i * w.entries i) = fun _ => 1 := funext h
  rw [matrix, Matrix.diagonal_mul_diagonal, one, Matrix.diagonal_one]

/-- Every column of the divided right-hand side solves the original diagonal system. -/
theorem solve {w : Reciprocal n K} {d : Fin n → K} (h : w.Contracts d) (b : Mat n m K)
    (j : Fin m) : Matrix.diagonal d * col (w.matrix * b) j = col b j := by
  rw [col_mul, ← Matrix.mul_assoc, cancel h, Matrix.one_mul]

end Reciprocal

end Structax.IR
