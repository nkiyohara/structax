module

public import Mathlib.LinearAlgebra.Matrix.Kronecker

public section

/-! # Separating sums of Kronecker products -/

open scoped Matrix Kronecker

variable {R m n t : Type*} [CommRing R] [StarRing R]
  [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n]

/-- Two jointly diagonalized axes give a tensor basis and a weighted sum of
pairwise products of the diagonal entries. More axes follow by grouping axes. -/
theorem Structax.Separable.separate_axes (s : Finset t) (w : t → R)
    (X : Matrix m m R) (Y : Matrix n n R) (d : t → m → R) (e : t → n → R) :
    (∑ i ∈ s, w i • ((X * Matrix.diagonal (d i) * Xᴴ) ⊗ₖ
      (Y * Matrix.diagonal (e i) * Yᴴ))) =
      (X ⊗ₖ Y) * Matrix.diagonal (fun j ↦ ∑ i ∈ s, w i * (d i j.1 * e i j.2)) *
        (X ⊗ₖ Y)ᴴ := by
  have hd : (∑ i ∈ s, w i • Matrix.diagonal (fun j : m × n ↦ d i j.1 * e i j.2)) =
      Matrix.diagonal (fun j ↦ ∑ i ∈ s, w i * (d i j.1 * e i j.2)) := by
    ext j k
    by_cases h : j = k <;> simp [Matrix.sum_apply, h]
  simp_rw [Matrix.mul_kronecker_mul, Matrix.diagonal_kronecker_diagonal,
    ← Matrix.conjTranspose_kronecker, Matrix.mul_assoc]
  calc
    _ = ∑ i ∈ s, (X ⊗ₖ Y) * (w i • Matrix.diagonal (fun j ↦ d i j.1 * e i j.2) *
        (X ⊗ₖ Y)ᴴ) := by simp_rw [Matrix.smul_mul, Matrix.mul_smul]
    _ = _ := by rw [← Matrix.mul_sum, ← Matrix.sum_mul, hd]

/-- Separating just one axis leaves a direct sum of blocks on all remaining axes.
The product coordinates put the remaining axes first, so the block index is last. -/
theorem Structax.Separable.separate_one_axis (s : Finset t) (w : t → R)
    (X : Matrix m m R) (d : t → m → R) (A : t → Matrix n n R) :
    (∑ i ∈ s, w i • (A i ⊗ₖ (X * Matrix.diagonal (d i) * Xᴴ))) =
      ((1 : Matrix n n R) ⊗ₖ X) *
      (Matrix.blockDiagonal fun j ↦ ∑ i ∈ s, (w i * d i j) • A i) *
      ((1 : Matrix n n R) ⊗ₖ X)ᴴ := by
  have h (i : t) : A i ⊗ₖ (X * Matrix.diagonal (d i) * Xᴴ) =
      ((1 : Matrix n n R) ⊗ₖ X) * (A i ⊗ₖ Matrix.diagonal (d i)) *
        ((1 : Matrix n n R) ⊗ₖ X)ᴴ := by
    rw [Matrix.conjTranspose_kronecker, Matrix.conjTranspose_one,
      ← Matrix.mul_kronecker_mul, ← Matrix.mul_kronecker_mul, Matrix.one_mul, Matrix.mul_one]
  have hb : (∑ i ∈ s, w i • (A i ⊗ₖ Matrix.diagonal (d i))) =
      Matrix.blockDiagonal (fun j ↦ ∑ i ∈ s, (w i * d i j) • A i) := by
    ext ⟨j, k⟩ ⟨l, q⟩
    by_cases hh : k = q <;>
      simp [Matrix.sum_apply, Matrix.blockDiagonal_apply, Matrix.kroneckerMap_apply,
        hh, mul_left_comm, mul_comm]
  simp_rw [h, Matrix.mul_assoc]
  calc
    _ = ∑ i ∈ s, ((1 : Matrix n n R) ⊗ₖ X) *
        (w i • (A i ⊗ₖ Matrix.diagonal (d i)) * ((1 : Matrix n n R) ⊗ₖ X)ᴴ) := by
      simp_rw [Matrix.smul_mul, Matrix.mul_smul]
    _ = _ := by rw [← Matrix.mul_sum, ← Matrix.sum_mul, hb]

/-- Repeating members preserves a joint diagonalization. -/
theorem Structax.Separable.separate_repeated {ι : Type*}
    (A : ι → Matrix m m R) (X : Matrix m m R) (d : ι → m → R)
    (h : ∀ i, A i = X * Matrix.diagonal (d i) * Xᴴ) (f : t → ι) :
    ∀ j, A (f j) = X * Matrix.diagonal (d (f j)) * Xᴴ := by
  intro j
  exact h (f j)

/-- A unitary diagonalizing basis also represents every scalar identity. -/
theorem Structax.Separable.separate_with_identity (X : Matrix m m R) (w : R)
    (hX : X * Xᴴ = 1) :
    X * Matrix.diagonal (fun _ ↦ w) * Xᴴ = w • (1 : Matrix m m R) := by
  have hd : Matrix.diagonal (fun _ : m ↦ w) = w • (1 : Matrix m m R) := by
    ext i j
    by_cases h : i = j <;> simp [h]
  rw [hd, Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul, hX]

omit [DecidableEq m] in
/-- A root of the middle gives a root of its congruence. -/
theorem Structax.Separable.root_congruence (X D S : Matrix m m R)
    (h : D = S * Sᴴ) : X * D * Xᴴ = (X * S) * (X * S)ᴴ := by
  rw [h, Matrix.conjTranspose_mul]
  simp only [Matrix.mul_assoc]
