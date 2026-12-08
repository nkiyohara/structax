module

public import Mathlib.LinearAlgebra.Matrix.Kronecker
public import Mathlib.LinearAlgebra.Matrix.Block
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse

public section

/-! # One-sided triangular reduction of Kronecker shifts and sums

The common coefficient is `A ⊗ L + I ⊗ M`. A shift uses `L = -w • J`
and `M = I`; a sum uses `L = I` and `M = J`. Only `A` changes basis.
The other factor is an arbitrary matrix; no factorization of it is assumed.
-/

open scoped Matrix Kronecker

namespace Structax.OneSidedSchur

variable {R m n : Type*} [Field R]
variable [Fintype m] [DecidableEq m] [LinearOrder m]
variable [Fintype n] [DecidableEq n]

lemma upper_sum (T : Matrix m m R) (hT : T.IsUpperTriangular) (f : m → R) (i : m) :
    ∑ j, T i j * f j = T i i * f i + ∑ j ∈ Finset.univ.filter (i < ·), T i j * f j := by
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
  congr 1
  symm
  apply Finset.sum_subset
  · intro j hj
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hj
    simp [ne_of_gt hj]
  · intro j hj hn
    have hne : j ≠ i := (Finset.mem_erase.mp hj).1
    have hle : j ≤ i := by simpa using hn
    rw [hT (lt_of_le_of_ne hle hne), zero_mul]

omit [LinearOrder m] [DecidableEq n] in
lemma row_action (T : Matrix m m R) (L M : Matrix n n R) (z : m → n → R) (i : m) (k : n) :
    ((T ⊗ₖ L + (1 : Matrix m m R) ⊗ₖ M) *ᵥ Function.uncurry z) (i, k) =
      (∑ j, T i j * (L *ᵥ z j) k) + (M *ᵥ z i) k := by
  simp [Matrix.mulVec, dotProduct, Fintype.sum_prod_type,
    Finset.sum_add_distrib, add_mul, mul_assoc, Finset.mul_sum, Matrix.one_apply]
  rw [Finset.sum_comm]
  simp

omit [DecidableEq n] in
lemma triangular_substitution (T : Matrix m m R) (hT : T.IsUpperTriangular)
    (L M : Matrix n n R) (z b : m → n → R)
    (hz : ∀ i, (T i i • L + M) *ᵥ z i =
      b i - ∑ j ∈ Finset.univ.filter (i < ·), T i j • (L *ᵥ z j)) :
    (T ⊗ₖ L + (1 : Matrix m m R) ⊗ₖ M) *ᵥ Function.uncurry z = Function.uncurry b := by
  funext ⟨i, k⟩
  rw [row_action, upper_sum T hT]
  have hi := congrFun (hz i) k
  simp only [Matrix.add_mulVec, Matrix.smul_mulVec, Pi.add_apply, Pi.smul_apply,
    smul_eq_mul, Pi.sub_apply, Finset.sum_apply] at hi
  change _ = b i k
  calc
    _ = (T i i * (L *ᵥ z i) k + (M *ᵥ z i) k) +
        ∑ j ∈ Finset.univ.filter (i < ·), T i j * (L *ᵥ z j) k := by abel
    _ = b i k := by rw [hi, sub_add_cancel]

omit [LinearOrder m] in
lemma intertwine (A Q T : Matrix m m R) (L M : Matrix n n R) (h : A * Q = Q * T) :
    (A ⊗ₖ L + (1 : Matrix m m R) ⊗ₖ M) * (Q ⊗ₖ (1 : Matrix n n R)) =
      (Q ⊗ₖ (1 : Matrix n n R)) * (T ⊗ₖ L + (1 : Matrix m m R) ⊗ₖ M) := by
  simp only [Matrix.add_mul, Matrix.mul_add, ← Matrix.mul_kronecker_mul,
    Matrix.mul_one, Matrix.one_mul, h]

/-- Solving the structured diagonal blocks by reverse substitution and applying
the small basis gives a solution of the original Kronecker equation. -/
theorem solve (A Q T : Matrix m m R) (L M : Matrix n n R)
    (h : A * Q = Q * T) (hT : T.IsUpperTriangular) (z b : m → n → R)
    (hz : ∀ i, (T i i • L + M) *ᵥ z i =
      b i - ∑ j ∈ Finset.univ.filter (i < ·), T i j • (L *ᵥ z j)) :
    (A ⊗ₖ L + (1 : Matrix m m R) ⊗ₖ M) *ᵥ
        ((Q ⊗ₖ (1 : Matrix n n R)) *ᵥ Function.uncurry z) =
      (Q ⊗ₖ (1 : Matrix n n R)) *ᵥ Function.uncurry b := by
  rw [Matrix.mulVec_mulVec, intertwine A Q T L M h, ← Matrix.mulVec_mulVec,
    triangular_substitution T hT L M z b hz]

omit [LinearOrder m] in
lemma recover_rhs [StarRing R] (Q : Matrix m m R) (hQ : Qᴴ * Q = 1) (b : m × n → R) :
    (Q ⊗ₖ (1 : Matrix n n R)) *ᵥ ((Qᴴ ⊗ₖ (1 : Matrix n n R)) *ᵥ b) = b := by
  rw [Matrix.mulVec_mulVec, ← Matrix.mul_kronecker_mul, mul_eq_one_comm.mp hQ,
    Matrix.mul_one, Matrix.one_kronecker_one, Matrix.one_mulVec]

omit [LinearOrder m] [DecidableEq m] [DecidableEq n] in
lemma swap_equation (K : Matrix (m × n) (m × n) R) (x b : m × n → R)
    (h : K *ᵥ x = b) :
    K.submatrix Prod.swap Prod.swap *ᵥ (x ∘ Prod.swap) = b ∘ Prod.swap := by
  change K.submatrix Prod.swap (Equiv.prodComm n m) *ᵥ (x ∘ Prod.swap) = _
  rw [Matrix.submatrix_mulVec_equiv]
  simpa [Function.comp_def] using congrArg (fun f ↦ f ∘ Prod.swap) h

omit [Fintype m] [Fintype n] [DecidableEq n] in
lemma triangular_blocks (T : Matrix m m R) (hT : T.IsUpperTriangular) (L M : Matrix n n R) :
    (T ⊗ₖ L + (1 : Matrix m m R) ⊗ₖ M).BlockTriangular Prod.fst := by
  intro ⟨i, k⟩ ⟨j, l⟩ hij
  have ht : T i j = 0 := hT hij
  simp [ht, ne_of_gt hij]

omit [LinearOrder m] in
lemma diagonal_block (T : Matrix m m R) (L M : Matrix n n R) (i : m) :
    ((T ⊗ₖ L + (1 : Matrix m m R) ⊗ₖ M).toSquareBlock Prod.fst i).det =
      (T i i • L + M).det := by
  let e : n ≃ {p : m × n // p.1 = i} :=
    { toFun := fun k ↦ ⟨(i, k), rfl⟩
      invFun := fun p ↦ p.val.2
      left_inv := fun _ ↦ rfl
      right_inv := fun ⟨⟨j, k⟩, hj⟩ ↦ by dsimp at hj; subst j; rfl }
  rw [← Matrix.det_submatrix_equiv_self e]
  congr 1
  ext k l
  simp [Matrix.toSquareBlock, Matrix.toSquareBlockProp, Matrix.toBlock, Matrix.submatrix, e]

/-- Similarity on one axis and the block triangular determinant identity give
the product of determinants of the structured scalar shifts. -/
theorem determinant [StarRing R] (A Q T : Matrix m m R) (L M : Matrix n n R)
    (hQ : Qᴴ * Q = 1) (h : A * Q = Q * T) (hT : T.IsUpperTriangular) :
    (A ⊗ₖ L + (1 : Matrix m m R) ⊗ₖ M).det = ∏ i, (T i i • L + M).det := by
  let W := Q ⊗ₖ (1 : Matrix n n R)
  have hW : Wᴴ * W = 1 := by
    simp [W, Matrix.conjTranspose_kronecker, ← Matrix.mul_kronecker_mul, hQ]
  have hw : W.det ≠ 0 := by
    have hd := congrArg Matrix.det hW
    rw [Matrix.det_mul, Matrix.det_one] at hd
    exact fun hz ↦ by rw [hz, mul_zero] at hd; exact zero_ne_one hd
  have hd := congrArg Matrix.det (intertwine A Q T L M h)
  simp only [Matrix.det_mul] at hd
  have he : (A ⊗ₖ L + (1 : Matrix m m R) ⊗ₖ M).det =
      (T ⊗ₖ L + (1 : Matrix m m R) ⊗ₖ M).det := by
    apply mul_right_cancel₀ hw
    simpa only [W, mul_comm] using hd
  rw [he, (triangular_blocks T hT L M).det_fintype]
  exact Finset.prod_congr rfl fun i _ ↦ diagonal_block T L M i

omit [Fintype m] [Fintype n] [DecidableEq n] [LinearOrder m] in
/-- Swapping the grid coordinates puts a small second axis first. -/
lemma swap_axes (A : Matrix m m R) (L M : Matrix n n R) :
    (L ⊗ₖ A + M ⊗ₖ (1 : Matrix m m R)).submatrix Prod.swap Prod.swap =
      A ⊗ₖ L + (1 : Matrix m m R) ⊗ₖ M := by
  ext ⟨i, k⟩ ⟨j, l⟩
  simp [Matrix.submatrix, Prod.swap, mul_comm]

/-- A coordinate permutation preserves the determinant, so the same diagonal
blocks handle the small second axis as well. -/
lemma determinant_second [StarRing R] (A Q T : Matrix m m R) (L M : Matrix n n R)
    (hQ : Qᴴ * Q = 1) (h : A * Q = Q * T) (hT : T.IsUpperTriangular) :
    (L ⊗ₖ A + M ⊗ₖ (1 : Matrix m m R)).det = ∏ i, (T i i • L + M).det := by
  rw [← Matrix.det_submatrix_equiv_self (Equiv.prodComm m n)]
  change ((L ⊗ₖ A + M ⊗ₖ (1 : Matrix m m R)).submatrix Prod.swap Prod.swap).det = _
  rw [swap_axes]
  exact determinant A Q T L M hQ h hT

end Structax.OneSidedSchur
