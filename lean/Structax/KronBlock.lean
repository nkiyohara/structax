module

public import Mathlib.LinearAlgebra.Matrix.Kronecker

public section

/-! # Direct sums along a Kronecker axis -/

open scoped Matrix Kronecker

variable {R m n t : Type*} [Field R]

/-- When the first axis is diagonal, the blocks already occur in row-major order.
The full-grid diagonal may have arbitrary entries. -/
theorem Structax.KronBlock.diagonal_kron_blockwise [DecidableEq m] [DecidableEq n] (s : Finset t)
    (w : t → R) (d : t → m → R) (B : t → Matrix n n R) (e : m × n → R) :
    (∑ k ∈ s, w k • (Matrix.diagonal (d k) ⊗ₖ B k)) + Matrix.diagonal e =
      (Matrix.blockDiagonal fun i ↦
        (∑ k ∈ s, (w k * d k i) • B k) + Matrix.diagonal (fun j ↦ e (i, j))).submatrix
        Prod.swap Prod.swap := by
  ext ⟨i, j⟩ ⟨p, q⟩
  by_cases h : i = p
  · subst p
    simp [Matrix.sum_apply, Matrix.submatrix_apply,
      Matrix.blockDiagonal_apply, Matrix.diagonal_apply, mul_assoc]
  · simp [Matrix.sum_apply, Matrix.submatrix_apply, Matrix.blockDiagonal_apply, h]

/-- When the second axis is diagonal, swapping the two coordinates collects the
blocks. The permutation maps their coordinates back to the original grid. -/
theorem Structax.KronBlock.permute_kron_diagonal_blockwise
    [StarRing R] [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n] (s : Finset t)
    (w : t → R) (A : t → Matrix m m R) (d : t → n → R) (e : m × n → R) :
    let P : Matrix (m × n) (n × m) R :=
      (1 : Matrix (m × n) (m × n) R).submatrix id (Equiv.prodComm n m)
    let blocks := (Matrix.blockDiagonal fun j ↦
      (∑ k ∈ s, (w k * d k j) • A k) + Matrix.diagonal (fun i ↦ e (i, j))).submatrix
      Prod.swap Prod.swap
    (∑ k ∈ s, w k • (A k ⊗ₖ Matrix.diagonal (d k))) + Matrix.diagonal e =
      P * blocks * Pᴴ := by
  dsimp only
  rw [Matrix.conjTranspose_submatrix, Matrix.conjTranspose_one, Matrix.one_submatrix_mul,
    Matrix.mul_submatrix_one]
  ext ⟨i, j⟩ ⟨p, q⟩
  by_cases h : j = q
  · subst q
    simp [Matrix.sum_apply, Matrix.submatrix_apply,
      Matrix.blockDiagonal_apply, Matrix.diagonal_apply, mul_left_comm, mul_comm]
  · simp [Matrix.sum_apply, Matrix.submatrix_apply, Matrix.blockDiagonal_apply, h]

/-- Distributing on either axis lifts each low-rank product's outer factors with
identities and applies the untouched axis through its middle. The products may
have different inner dimensions. -/
theorem Structax.KronBlock.split_axis_lowrank {l p : t → Type*}
    [StarRing R] [Fintype n] [DecidableEq n] [∀ k, Fintype (l k)] [∀ k, Fintype (p k)]
    (s : Finset t) (w : t → R) (D : Matrix m m R) (B : Matrix n n R)
    (U : ∀ k, Matrix m (l k) R) (C : ∀ k, Matrix (l k) (p k) R) (V : ∀ k, Matrix m (p k) R) :
    let I : Matrix n n R := 1
    let A := D + ∑ k ∈ s, w k • (U k * C k * (V k)ᴴ)
    (A ⊗ₖ B = (D ⊗ₖ B) + ∑ k ∈ s, w k •
      ((U k ⊗ₖ I) * (C k ⊗ₖ B) * ((V k)ᴴ ⊗ₖ I))) ∧
    (B ⊗ₖ A = (B ⊗ₖ D) + ∑ k ∈ s, w k •
      ((I ⊗ₖ U k) * (B ⊗ₖ C k) * (I ⊗ₖ (V k)ᴴ))) := by
  classical
  dsimp only
  constructor
  · simp_rw [← Matrix.mul_kronecker_mul, Matrix.one_mul, Matrix.mul_one, Matrix.add_kronecker]
    congr 1
    induction s using Finset.induction_on with
    | empty => simp
    | insert k s hk ih =>
      simp [Finset.sum_insert hk, Matrix.add_kronecker, Matrix.smul_kronecker, ih]
  · simp_rw [← Matrix.mul_kronecker_mul, Matrix.one_mul, Matrix.mul_one, Matrix.kronecker_add]
    congr 1
    induction s using Finset.induction_on with
    | empty => simp
    | insert k s hk ih =>
      simp [Finset.sum_insert hk, Matrix.kronecker_add, Matrix.kronecker_smul, ih]
