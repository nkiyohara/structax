module

public import Mathlib.LinearAlgebra.Matrix.Trace

public section

/-! # Tensor-train contractions -/

open scoped Matrix BigOperators

variable {R m n a b c : Type*} [Semiring R] [Fintype b]

/-- Fusing adjacent cores and then reading the diagonal is equivalent to
restricting each core to its mode diagonal before contracting the common bond. -/
theorem Structax.TensorTrain.diagonal
    (X : m → m → Matrix a b R) (Y : n → n → Matrix b c R) (l : a) (r : c) :
    let A : Matrix (m × n) (m × n) R := Matrix.of fun i j ↦ (X i.1 j.1 * Y i.2 j.2) l r
    A.diag = fun i ↦ ∑ k, X i.1 i.1 l k * Y i.2 i.2 k r :=
  rfl

/-- The transfer matrix of two fused cores is the product of their transfer
matrices. Applying this at each bond gives the trace contraction. -/
theorem Structax.TensorTrain.trace [Fintype m] [Fintype n]
    (X : m → m → Matrix a b R) (Y : n → n → Matrix b c R) (l : a) (r : c) :
    let A : Matrix (m × n) (m × n) R := Matrix.of fun i j ↦ (X i.1 j.1 * Y i.2 j.2) l r
    A.trace = ((∑ i, X i i) * (∑ j, Y j j)) l r := by
  dsimp only [Matrix.trace, Matrix.diag, Matrix.of_apply]
  rw [Fintype.sum_prod_type]
  simp_rw [Matrix.sum_mul, Matrix.mul_sum, Matrix.sum_apply]
