module

public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse

public section

/-! # ADI and probing -/

open scoped Matrix

variable {R m n : Type*} [Field R] [Fintype n]

/-- Eliminating the half step gives the ADI error propagation factor. The
operators here are the actions of the two axes on the full vector space. -/
theorem Structax.Preconditioning.adi_step {V : Type*} [AddCommGroup V] [Module R V]
    (A B : Module.End R V) (p q : R) (x xhalf xnext exactSolution rhs : V)
    (h : A exactSolution + B exactSolution = rhs)
    (hhalf : A xhalf - q • xhalf = rhs - (B x + q • x))
    (hnext : B xnext + p • xnext = rhs - (A xhalf - p • xhalf)) :
    A (xhalf - exactSolution) - q • (xhalf - exactSolution) =
      -(B (x - exactSolution) + q • (x - exactSolution)) ∧
    B (xnext - exactSolution) + p • (xnext - exactSolution) =
      -(A (xhalf - exactSolution) - p • (xhalf - exactSolution)) := by
  rw [← h] at hhalf hnext
  simp only [map_sub, smul_sub]
  constructor
  · rw [sub_sub_sub_comm, hhalf]
    abel
  · rw [sub_add_sub_comm, hnext]
    abel

/-- A color probe recovers an entry exactly when the remaining entries of that
color vanish in its row. -/
theorem Structax.Preconditioning.probe_sparse {C : Type*} [DecidableEq C]
    (A : Matrix m n R) (color : n → C) (i : m) (j : n)
    (h : ∀ k, k ≠ j → color k = color j → A i k = 0) :
    (A *ᵥ (fun k ↦ if color k = color j then 1 else 0)) i = A i j := by
  rw [Matrix.mulVec, dotProduct, Finset.sum_eq_single j]
  · simp
  · intro k _ hk
    by_cases hc : color k = color j <;> simp [hc, h k hk]
  · simp

/-- An inverse color probe consists of the diagonal plus the same-color
off-diagonal contamination. -/
theorem Structax.Preconditioning.probe_inverse {C : Type*} [DecidableEq C]
    [DecidableEq n] (A : Matrix n n R) (color : n → C) (i : n) :
    (A⁻¹ *ᵥ (fun k ↦ if color k = color i then 1 else 0)) i =
      A⁻¹ i i + ∑ k ∈ Finset.univ.erase i, if color k = color i then A⁻¹ i k else 0 := by
  simp only [Matrix.mulVec, dotProduct, mul_ite, mul_one, mul_zero]
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
  simp

/-- The left cotangent solve and the right probe solve pair to the variation of
the same inverse probe. -/
theorem Structax.Preconditioning.probe_inverse_pullback
    [DecidableEq n] (A dA : Matrix n n R) (probe cotangent : n → R) :
    cotangent ⬝ᵥ (- (A⁻¹ *ᵥ (dA *ᵥ (A⁻¹ *ᵥ probe)))) =
      -((cotangent ᵥ* A⁻¹) ⬝ᵥ (dA *ᵥ (A⁻¹ *ᵥ probe))) := by
  rw [dotProduct_neg, Matrix.dotProduct_mulVec]
