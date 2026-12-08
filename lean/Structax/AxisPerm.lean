module

public import Mathlib.LinearAlgebra.Matrix.Permutation
public import Mathlib.LinearAlgebra.Matrix.Kronecker
public import Mathlib.Logic.Equiv.Basic
public import Mathlib.Tactic

public section

open scoped Matrix Kronecker

/-- Axis transposition is a bijection even when the axis lengths differ. -/
@[expose] def Structax.AxisPerm.coordinates {ι : Type*} (shape : ι → Type*)
    (axes : Equiv.Perm ι) :
    (∀ i, shape i) ≃ (∀ i, shape (axes i)) :=
  (Equiv.piCongrLeft shape axes).symm

/-- Transpose reads each input coordinate in the requested axis order. -/
theorem Structax.AxisPerm.coordinates_apply {ι : Type*} (shape : ι → Type*)
    (axes : Equiv.Perm ι) (x : ∀ i, shape i) (i : ι) :
    coordinates shape axes x i = x (axes i) := rfl

/-- Applying the inverse coordinate permutation undoes the transpose exactly. -/
theorem Structax.AxisPerm.coordinates_inverse {ι : Type*} (shape : ι → Type*)
    (axes : Equiv.Perm ι) (x : ∀ i, shape i) :
    (coordinates shape axes).symm (coordinates shape axes x) = x :=
  (coordinates shape axes).symm_apply_apply x

/-- Input and output row-major enumerations turn axis transposition into a square
permutation. The row of the matrix names the coordinate after transposition. -/
@[expose] def Structax.AxisPerm.flatten {ι : Type*} {N : ℕ} (shape : ι → Type*)
    (axes : Equiv.Perm ι) (input : Fin N ≃ (∀ i, shape i))
    (output : Fin N ≃ (∀ i, shape (axes i))) : Equiv.Perm (Fin N) :=
  output.trans ((coordinates shape axes).symm.trans input.symm)

variable {R m n p q : Type*} [CommRing R]

/-- Flattened coordinate permutations act by reindexing, without matrix formation. -/
theorem Structax.AxisPerm.apply [Fintype n] [DecidableEq n]
    (σ : Equiv.Perm n) (x : n → R) :
    σ.permMatrix R *ᵥ x = x ∘ σ := Matrix.permMatrix_mulVec σ

/-- The flattened matrix action agrees with reshape, tensor transpose, and flatten. -/
theorem Structax.AxisPerm.tensor_apply {ι : Type*} {N : ℕ} (shape : ι → Type*)
    (axes : Equiv.Perm ι) (input : Fin N ≃ (∀ i, shape i))
    (output : Fin N ≃ (∀ i, shape (axes i))) (x : Fin N → R) (i : Fin N) :
    ((flatten shape axes input output).permMatrix R *ᵥ x) i =
      x (input.symm ((coordinates shape axes).symm (output i))) := by
  rw [apply]
  rfl

/-- The adjoint permutation is the inverse coordinate permutation. -/
theorem Structax.AxisPerm.adjoint [DecidableEq n] [StarRing R] (σ : Equiv.Perm n) :
    (σ.permMatrix R)ᴴ = (σ⁻¹).permMatrix R := Matrix.conjTranspose_permMatrix σ

/-- Axis transposition is orthogonal over either the real or complex field. -/
theorem Structax.AxisPerm.orthogonal [Fintype n] [DecidableEq n] [StarRing R]
    (σ : Equiv.Perm n) :
    (σ.permMatrix R)ᴴ * σ.permMatrix R = 1 ∧
      σ.permMatrix R * (σ.permMatrix R)ᴴ = 1 := by
  simp only [Structax.AxisPerm.adjoint, ← Matrix.permMatrix_mul, mul_inv_cancel,
    inv_mul_cancel, Matrix.permMatrix_one, and_self]

/-- Its determinant is exactly the sign of the flattened permutation. -/
theorem Structax.AxisPerm.determinant [Fintype n] [DecidableEq n] (σ : Equiv.Perm n) :
    Matrix.det (σ.permMatrix R) = Equiv.Perm.sign σ := Matrix.det_permutation σ

/-- Selecting rows and columns reads the corresponding stored entries, with repeats. -/
theorem Structax.AxisPerm.select_dense [Fintype m] [Fintype n]
    [DecidableEq m] [DecidableEq n] (A : Matrix m n R) (rows : p → m) (cols : q → n) :
    (1 : Matrix m m R).submatrix rows id * A *
      (1 : Matrix n n R).submatrix id cols = A.submatrix rows cols := by
  have h : (1 : Matrix m m R).submatrix rows id * A = A.submatrix rows id := by
    simpa using Matrix.one_submatrix_mul rows (Equiv.refl m) A
  rw [h]
  simpa using Matrix.mul_submatrix_one (Equiv.refl n) cols (A.submatrix rows id)

omit [CommRing R] in
/-- A selected entry can be read before constructing the selected operator. -/
theorem Structax.AxisPerm.select_entries (A : Matrix m n R) (rows : p → m)
    (cols : q → n) (i : p) (j : q) :
    A.submatrix rows cols i j = A (rows i) (cols j) := rfl

/-- One-sided diagonal selections scale in the selected coordinates. -/
theorem Structax.AxisPerm.select_diagonal_sides [Fintype m] [DecidableEq m]
    [Fintype p] [DecidableEq p] (d : m → R) (rows : p → m) :
    (Matrix.diagonal d).submatrix rows id =
      Matrix.diagonal (d ∘ rows) * (1 : Matrix m m R).submatrix rows id := by
  ext i j
  simp [Matrix.diagonal_mul, Matrix.submatrix_apply, Matrix.diagonal_apply,
    Matrix.one_apply, Function.comp_def]

/-- Selected Kronecker entries need only the corresponding factor entries. -/
theorem Structax.AxisPerm.select_kronecker {a b : Type*} (A : Matrix m n R)
    (B : Matrix p q R) (rows : a → m × p) (cols : b → n × q) (i : a) (j : b) :
    (A ⊗ₖ B).submatrix rows cols i j =
      A (rows i).1 (cols j).1 * B (rows i).2 (cols j).2 := rfl

/-- Substitute a retained equality inside a sandwich. Runtime status is carried
separately as a guard, including when the retained form has no arrays. -/
theorem Structax.AxisPerm.retained_sandwich [Fintype m] [Fintype n]
    (X : Matrix p m R) (A F : Matrix m n R) (Y : Matrix n q R) (h : A = F) :
    X * A * Y = X * F * Y := by rw [h]
