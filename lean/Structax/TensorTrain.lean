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

/-- Direct-sum bond spaces add the two independent contractions exactly. -/
theorem Structax.TensorTrain.add {p : Type*} [Fintype p]
    (x : b → R) (y : p → R) (u : b → R) (v : p → R) :
    (∑ k : b ⊕ p, Sum.elim x y k * Sum.elim u v k) =
      (∑ k, x k * u k) + ∑ k, y k * v k := by
  simp [Fintype.sum_sum_type]

/-- Paired bonds distribute the product of the independent finite contractions. -/
theorem Structax.TensorTrain.matmul {R : Type*} [CommSemiring R]
    {a b : Type*} [Fintype a] [Fintype b] (x u : a → R) (y v : b → R) :
    (∑ i, x i * u i) * (∑ j, y j * v j) =
      ∑ k : a × b, (x k.1 * y k.2) * (u k.1 * v k.2) := by
  rw [Fintype.sum_prod_type, Finset.sum_mul]
  simp_rw [Finset.mul_sum]
  congr 1
  funext i
  congr 1
  funext j
  ac_rfl

/-- Trace of a product contracts the physical indices in opposite order;
associativity permits carrying only the two incoming bond indices at each mode. -/
theorem Structax.TensorTrain.trace_product [Fintype m]
    (X : Matrix m b R) (Y : Matrix b m R) :
    (X * Y).trace = ∑ i, ∑ j, X i j * Y j i := by
  rfl
