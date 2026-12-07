module

public import Mathlib.LinearAlgebra.Matrix.Hadamard
public import Mathlib.LinearAlgebra.Matrix.Kronecker
public import Mathlib.LinearAlgebra.Matrix.Block
public import Mathlib.LinearAlgebra.QuadraticForm.Signature
public import Mathlib.LinearAlgebra.Matrix.PosDef

public section

open scoped Matrix Kronecker

namespace Structax.Protocols

/-- Stored diagonal entries and adjoint orientation are coordinate identities. -/
theorem entries_stored {R m n : Type*} [Zero R] [Star R] [DecidableEq n]
    (A : Matrix m n R) (d : n → R) (i : m) (j l : n) :
    Aᴴ j i = star (A i j) ∧ Matrix.diagonal d j l = if j = l then d j else 0 := by
  exact ⟨rfl, by simp [Matrix.diagonal_apply]⟩

/-- Indexed entries distribute through weighted sums. -/
theorem entries_sum {R m n : Type*} [Semiring R]
    (a b : R) (A B : Matrix m n R) (i : m) (j : n) :
    (a • A + b • B) i j = a * A i j + b * B i j := rfl

/-- Hadamard multiplication acts independently at each requested coordinate. -/
theorem entries_hadamard {R m n : Type*} [Mul R]
    (A B : Matrix m n R) (i : m) (j : n) :
    (A ⊙ B) i j = A i j * B i j := rfl

/-- Kronecker coordinates split into factor coordinates. -/
theorem entries_kronecker {R m n p q : Type*} [Mul R]
    (A : Matrix m n R) (B : Matrix p q R) (i : m × p) (j : n × q) :
    (A ⊗ₖ B) i j = A i.1 j.1 * B i.2 j.2 := rfl

/-- Off-diagonal blocks of a direct sum vanish; diagonal blocks retain their entries. -/
theorem entries_blocks {R m n : Type*} [Zero R]
    (A : Matrix m m R) (B : Matrix n n R) (i j : m) (k : n) :
    Matrix.fromBlocks A 0 0 B (.inl i) (.inl j) = A i j ∧
    Matrix.fromBlocks A 0 0 B (.inl i) (.inr k) = 0 := ⟨rfl, rfl⟩

/-- Product entries contract over the internal dimension, which may be thin. -/
theorem entries_product {R m n p : Type*} [Fintype n] [Semiring R]
    (A : Matrix m n R) (B : Matrix n p R) (i : m) (j : p) :
    (A * B) i j = ∑ t, A i t * B t j := rfl

/-- Applying a selected basis vector reads one matrix column. -/
theorem entries_apply {R m n : Type*} [Fintype n] [DecidableEq n] [Semiring R]
    (A : Matrix m n R) (i : m) (j : n) :
    (A *ᵥ Pi.single j 1) i = A i j := by
  simp [Matrix.mulVec, dotProduct, Pi.single_apply]

/-- Entry extraction is linear, including repeated requested coordinates. -/
theorem entries_pairing {R m n s : Type*} [Semiring R]
    (A B : Matrix m n R) (rows : s → m) (cols : s → n) (w : R) :
    (fun t ↦ (A + w • B) (rows t) (cols t)) =
      (fun t ↦ A (rows t) (cols t) + w * B (rows t) (cols t)) := rfl

/-- The signs of a real diagonal are the signature of its quadratic form. -/
theorem inertia_diagonal {ι : Type*} [Fintype ι] (d : ι → ℝ) :
    sigPos (QuadraticMap.weightedSumSquares ℝ d) = {i | 0 < d i}.ncard ∧
    sigNeg (QuadraticMap.weightedSumSquares ℝ d) = {i | d i < 0}.ncard :=
  ⟨QuadraticForm.sigPos_weightedSumSquares, QuadraticForm.sigNeg_weightedSumSquares⟩

/-- Signs of a direct sum are counted on the disjoint union of its spectra. -/
theorem inertia_blocks {m n : Type*} [Fintype m] [Fintype n]
    (a : m → ℝ) (b : n → ℝ) (t : ℝ) :
    (∑ i : m ⊕ n, if t < Sum.elim a b i then (1 : ℕ) else 0) =
      (∑ i, if t < a i then (1 : ℕ) else 0) +
      (∑ j, if t < b j then (1 : ℕ) else 0) := by
  exact Fintype.sum_sum_type _

/-- A nonzero real scale preserves signs if positive and reverses them if negative. -/
theorem inertia_scale (w x : ℝ) :
    (0 < w * x ↔ (0 < w ∧ 0 < x) ∨ (w < 0 ∧ x < 0)) ∧
    (w * x < 0 ↔ (0 < w ∧ x < 0) ∨ (w < 0 ∧ 0 < x)) ∧
    (w * x = 0 ↔ w = 0 ∨ x = 0) := by
  exact ⟨mul_pos_iff, mul_neg_iff, mul_eq_zero⟩

/-- Positive definite sums remain positive definite. -/
theorem inertia_positive {n : Type*} [Fintype n]
    (A B : Matrix n n ℝ) (hA : A.PosDef) (hB : B.PosSemidef) :
    (A + B).PosDef := hA.add_posSemidef hB

lemma product_sign_indicators (a b : ℝ) :
    (if 0 < a * b then (1 : ℕ) else 0) =
      (if 0 < a then 1 else 0) * (if 0 < b then 1 else 0) +
      (if a < 0 then 1 else 0) * (if b < 0 then 1 else 0) ∧
    (if a * b < 0 then (1 : ℕ) else 0) =
      (if 0 < a then 1 else 0) * (if b < 0 then 1 else 0) +
      (if a < 0 then 1 else 0) * (if 0 < b then 1 else 0) := by
  rcases lt_trichotomy a 0 with ha | ha | ha <;>
    rcases lt_trichotomy b 0 with hb | hb | hb <;>
    simp_all [mul_pos_iff, mul_neg_iff] <;> grind

/-- Kronecker spectra multiply equal-sign and opposite-sign eigenvalue counts. -/
theorem inertia_kronecker {m n : Type*} [Fintype m] [Fintype n]
    (a : m → ℝ) (b : n → ℝ) :
    (∑ i : m × n, if 0 < a i.1 * b i.2 then (1 : ℕ) else 0) =
      (∑ i, if 0 < a i then (1 : ℕ) else 0) * (∑ j, if 0 < b j then (1 : ℕ) else 0) +
      (∑ i, if a i < 0 then (1 : ℕ) else 0) * (∑ j, if b j < 0 then (1 : ℕ) else 0) ∧
    (∑ i : m × n, if a i.1 * b i.2 < 0 then (1 : ℕ) else 0) =
      (∑ i, if 0 < a i then (1 : ℕ) else 0) * (∑ j, if b j < 0 then (1 : ℕ) else 0) +
      (∑ i, if a i < 0 then (1 : ℕ) else 0) * (∑ j, if 0 < b j then (1 : ℕ) else 0) := by
  constructor
  · simp only [(product_sign_indicators _ _).1, Fintype.sum_prod_type,
      Finset.sum_add_distrib, Finset.mul_sum, Finset.sum_mul]
    congr 1 <;> apply Finset.sum_comm
  · simp only [(product_sign_indicators _ _).2, Fintype.sum_prod_type,
      Finset.sum_add_distrib, Finset.mul_sum, Finset.sum_mul]
    congr 1 <;> apply Finset.sum_comm

/-- Sylvester's law: an invertible change of coordinates preserves both sign indices. -/
theorem inertia_congruence {M N : Type*} [AddCommGroup M] [AddCommGroup N]
    [Module ℝ M] [Module ℝ N] (Q : QuadraticForm ℝ M) (P : QuadraticForm ℝ N)
    (h : QuadraticMap.Equivalent Q P) : sigPos Q = sigPos P ∧ sigNeg Q = sigNeg P :=
  ⟨h.sigPos_eq, h.sigNeg_eq⟩

/-- A spectral diagonalization computes inertia from diagonal weights. -/
theorem inertia_spectral {M ι : Type*} [AddCommGroup M] [Module ℝ M] [Fintype ι]
    (Q : QuadraticForm ℝ M) (d : ι → ℝ)
    (h : QuadraticMap.Equivalent Q (QuadraticMap.weightedSumSquares ℝ d)) :
    sigPos Q = {i | 0 < d i}.ncard ∧ sigNeg Q = {i | d i < 0}.ncard :=
  ⟨QuadraticForm.sigPos_of_equiv_weightedSumSquares h,
    QuadraticForm.sigNeg_of_equiv_weightedSumSquares h⟩

end Structax.Protocols
