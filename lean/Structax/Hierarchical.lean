module

public import Mathlib.LinearAlgebra.Matrix.SchurComplement
public import Mathlib.LinearAlgebra.Matrix.Block
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Mathlib.LinearAlgebra.Matrix.Hermitian

public section

/-! # Hierarchical low-rank operators and direct factorizations -/

open scoped Matrix

variable {R m n r : Type*} [Field R] [StarRing R]
variable [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n] [Fintype r] [DecidableEq r]

omit [Field R] [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n] [StarRing R] in
/-- The diagonal of a hierarchical block matrix depends only on its diagonal blocks. -/
theorem Structax.Hierarchical.diagonal
    (D1 : Matrix m m R) (B : Matrix m n R) (C : Matrix n m R) (D2 : Matrix n n R) :
    Matrix.diag (Matrix.fromBlocks D1 B C D2) = Sum.elim (Matrix.diag D1) (Matrix.diag D2) := by
  ext x
  cases x <;> rfl

omit [DecidableEq m] [DecidableEq n] [StarRing R] in
/-- The trace of a hierarchical block matrix sums the traces of its diagonal blocks. -/
theorem Structax.Hierarchical.trace
    (D1 : Matrix m m R) (B : Matrix m n R) (C : Matrix n m R) (D2 : Matrix n n R) :
    (Matrix.fromBlocks D1 B C D2).trace = D1.trace + D2.trace := by
  simp [Matrix.trace, Matrix.diag]

omit [DecidableEq m] in
/-- One level of HODLR hierarchical Cholesky factors two sibling leaves and absorbs
their whitened low-rank coupling into the trailing Schur complement factor. -/
theorem Structax.Hierarchical.hodlr_cholesky
    (L1 : Matrix m m R) (L2 : Matrix n n R) (W : Matrix m n R) (S : Matrix n n R)
    (hS : S * Sᴴ = 1 - Wᴴ * W) :
    let F := Matrix.fromBlocks L1 0 (L2 * Wᴴ) (L2 * S)
    Matrix.fromBlocks (L1 * L1ᴴ) (L1 * W * L2ᴴ) (L2 * Wᴴ * L1ᴴ) (L2 * L2ᴴ) = F * Fᴴ := by
  dsimp only
  simp only [Matrix.fromBlocks_conjTranspose, Matrix.conjTranspose_zero, Matrix.fromBlocks_multiply,
    Matrix.mul_zero, Matrix.zero_mul, add_zero, Matrix.conjTranspose_mul,
    Matrix.conjTranspose_conjTranspose, Matrix.mul_assoc]
  congr 1
  calc
    L2 * L2ᴴ = L2 * (Wᴴ * W + (1 - Wᴴ * W)) * L2ᴴ := by simp [add_sub_cancel]
    _ = L2 * (Wᴴ * W + S * Sᴴ) * L2ᴴ := by rw [hS]
    _ = L2 * (Wᴴ * (W * L2ᴴ)) + L2 * (S * (Sᴴ * L2ᴴ)) := by
          simp [Matrix.mul_add, Matrix.add_mul, Matrix.mul_assoc]

omit [StarRing R] in
/-- Forward substitution on a hierarchical lower-triangular root solves both blocks
in one leaf-to-root pass. -/
theorem Structax.Hierarchical.hodlr_root_solve
    (L1 : Matrix m m R) (K : Matrix n m R) (L2 : Matrix n n R)
    (a : m → R) (b : n → R)
    (hL1 : IsUnit L1) (hL2 : IsUnit L2) :
    let x := L1⁻¹ *ᵥ a
    Matrix.fromBlocks L1 0 K L2 *ᵥ Sum.elim x (L2⁻¹ *ᵥ (b - K *ᵥ x)) = Sum.elim a b := by
  dsimp only
  simp [Matrix.fromBlocks_mulVec, Function.comp_def, Matrix.mulVec_mulVec,
    Matrix.mul_nonsing_inv _ (L1.isUnit_iff_isUnit_det.mp hL1),
    Matrix.mul_nonsing_inv _ (L2.isUnit_iff_isUnit_det.mp hL2), add_sub_cancel]

omit [StarRing R] in
/-- The determinant of a hierarchical root factor multiplies the determinants of
its sibling diagonal factors. -/
theorem Structax.Hierarchical.hodlr_root_det
    (L1 : Matrix m m R) (K : Matrix n m R) (L2 : Matrix n n R) :
    (Matrix.fromBlocks L1 0 K L2).det = L1.det * L2.det :=
  Matrix.det_fromBlocks_zero₁₂ L1 K L2

omit [StarRing R] [Fintype m] [Fintype n] [Fintype r] [DecidableEq r] in
/-- At every level a weighted diagonal shift changes the two diagonal children
and scales the sibling interactions. Recursing reaches precisely the leaf blocks. -/
theorem Structax.Hierarchical.absorb_diagonal
    (A : Matrix m m R) (B : Matrix m n R) (C : Matrix n m R) (D : Matrix n n R)
    (d : m → R) (e : n → R) (w : R) :
    w • Matrix.fromBlocks A B C D + Matrix.diagonal (Sum.elim d e) =
      Matrix.fromBlocks (w • A + Matrix.diagonal d) (w • B) (w • C)
        (w • D + Matrix.diagonal e) := by
  ext i j
  cases i <;> cases j <;> simp [Matrix.fromBlocks, Matrix.diagonal]
