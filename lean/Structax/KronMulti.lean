module

public import Structax.AlgebraExtra
public import Mathlib.LinearAlgebra.Matrix.Charpoly.Basic
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse

public section

/-! # Tensor Schur equations and a common spectral cutoff

The change-of-basis statement is independent of the number of tensor axes.
The two-axis identities can be iterated with either index itself a product.
-/

open scoped Matrix Kronecker

namespace Structax.KronMulti

variable {R m n : Type*} [Field R]
variable [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n]

omit [DecidableEq n] in
/-- An intertwining basis transports a triangular tensor solve. -/
theorem solve (A Q T : Matrix n n R) (h : A * Q = Q * T)
    (x b : n → R) (hx : T *ᵥ x = b) : A *ᵥ (Q *ᵥ x) = Q *ᵥ b := by
  rw [Matrix.mulVec_mulVec, h, ← Matrix.mulVec_mulVec, hx]

/-- A triangular Schur core gives both the determinant and characteristic polynomial. -/
theorem spectrum [LinearOrder n] (T : Matrix n n R) (h : T.IsUpperTriangular) :
    T.det = ∏ i, T i i ∧
      T.charpoly = ∏ i, (Polynomial.X - Polynomial.C (T i i)) := by
  exact ⟨Matrix.det_of_isUpperTriangular h, Matrix.charpoly_of_isUpperTriangular T h⟩

/-- Computing one inverse column at a time recovers its diagonal exactly. -/
theorem inverse_diagonal (A : Matrix n n R) (i : n) :
    (A⁻¹ *ᵥ (Pi.single i 1)) i = A⁻¹ i i := by
  simp [Matrix.mulVec, dotProduct, Pi.single_apply]

/-- Weighted shifted tensor products transport through the product of axis bases. -/
lemma product_intertwine (A U S : Matrix m m R) (B V T : Matrix n n R)
    (hA : A * U = U * S) (hB : B * V = V * T) (s w : R) :
    (s • 1 + w • (A ⊗ₖ B)) * (U ⊗ₖ V) =
      (U ⊗ₖ V) * (s • 1 + w • (S ⊗ₖ T)) := by
  simp only [Matrix.add_mul, Matrix.mul_add, Matrix.smul_mul, Matrix.mul_smul,
    Matrix.one_mul, Matrix.mul_one, ← Matrix.mul_kronecker_mul, hA, hB]

/-- A shifted sum transports through the product basis, recursively on any axis. -/
lemma sum_intertwine (A U S : Matrix m m R) (B V T : Matrix n n R)
    (hA : A * U = U * S) (hB : B * V = V * T) (s w v : R) :
    (s • 1 + w • (A ⊗ₖ 1) + v • (1 ⊗ₖ B)) * (U ⊗ₖ V) =
      (U ⊗ₖ V) * (s • 1 + w • (S ⊗ₖ 1) + v • (1 ⊗ₖ T)) := by
  simp only [Matrix.add_mul, Matrix.mul_add, Matrix.smul_mul, Matrix.mul_smul,
    Matrix.one_mul, Matrix.mul_one, ← Matrix.mul_kronecker_mul, hA, hB]

omit [Fintype m] [Fintype n] in
/-- The diagonal recurrence used for any number of weighted sum axes. -/
lemma sum_diagonal (A : Matrix m m R) (B : Matrix n n R) (s w v : R) (i : m × n) :
    (s • (1 : Matrix (m × n) (m × n) R) + w • (A ⊗ₖ (1 : Matrix n n R)) +
      v • ((1 : Matrix m m R) ⊗ₖ B)) i i =
        s + w * A i.1 i.1 + v * B i.2 i.2 := by
  simp

omit [Fintype m] [Fintype n] in
/-- The diagonal recurrence used for any number of shifted product axes. -/
lemma product_diagonal (A : Matrix m m R) (B : Matrix n n R) (s w : R) (i : m × n) :
    (s • 1 + w • (A ⊗ₖ B)) i i = s + w * (A i.1 i.1 * B i.2 i.2) := by
  simp

/-- The independent-axis exponential identity iterates over product index types. -/
theorem exponential (A : Matrix m m ℂ) (B : Matrix n n ℂ) :
    NormedSpace.exp (A ⊗ₖ (1 : Matrix n n ℂ) + (1 : Matrix m m ℂ) ⊗ₖ B) =
      NormedSpace.exp A ⊗ₖ NormedSpace.exp B :=
  Structax.AlgebraExtra.exp_kronecker_sum A B

omit [DecidableEq m] in
/-- One absolute threshold is applied to the complete singular spectrum before mapping back.
The spectrum may be an outer product (tensor) or a union (direct sum). -/
theorem global_cutoff {p : Type*} [Fintype p]
    (U : Matrix m n ℂ) (V : Matrix p n ℂ) (s : n → ℝ) (τ : ℝ) (b : m → ℂ) :
    (V * Matrix.diagonal (fun i ↦ if τ < s i then (s i : ℂ)⁻¹ else 0) * Uᴴ) *ᵥ b =
      V *ᵥ (fun i ↦ (if τ < s i then (s i : ℂ)⁻¹ else 0) * (Uᴴ *ᵥ b) i) := by
  rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec]
  congr 1
  ext i
  exact Matrix.mulVec_diagonal _ _ _

/-- Products of axis maxima bound every tensor singular value. -/
lemma tensor_singular_bound {d : Type*} [Fintype d] (s M : d → ℝ)
    (nonnegative : ∀ k, 0 ≤ s k) (bounded : ∀ k, s k ≤ M k) :
    ∏ k, s k ≤ ∏ k, M k := by
  exact Finset.prod_le_prod₀ (fun k _ ↦ nonnegative k) (fun k _ ↦ bounded k)

/-- At the tuple of maximizing coordinates the bound is attained. -/
lemma tensor_singular_max {d : Type*} [Fintype d] {ι : d → Type*}
    (s : ∀ k, ι k → ℝ) (M : d → ℝ) (i : ∀ k, ι k) (maximizes : ∀ k, s k (i k) = M k) :
    ∏ k, s k (i k) = ∏ k, M k := by
  simp only [maximizes]

/-- Stacking block factorizations keeps their left and right bases block diagonal. -/
theorem isometric_stack {ι : Type*} [Fintype ι] [DecidableEq ι]
    {r c k : ι → Type*} [∀ i, Fintype (k i)]
    (U : ∀ i, Matrix (r i) (k i) R) (C : ∀ i, Matrix (k i) (k i) R)
    (V : ∀ i, Matrix (c i) (k i) R) [StarRing R] :
    Matrix.blockDiagonal' (fun i ↦ U i * C i * (V i)ᴴ) =
      Matrix.blockDiagonal' U * Matrix.blockDiagonal' C * (Matrix.blockDiagonal' V)ᴴ := by
  simp only [Matrix.blockDiagonal'_conjTranspose, ← Matrix.blockDiagonal'_mul]


/-- The diagonal of a block inverse in a unitary tensor basis contracts only the
block diagonals, weighted by squared magnitudes of the basis entries. -/
theorem unitary_block_diagonal [StarRing R]
    (Q : Matrix m m R) (D : m → Matrix n n R) (p : m) (q : n) :
    ((Q ⊗ₖ (1 : Matrix n n R)) *
      (Matrix.blockDiagonal D).submatrix Prod.swap Prod.swap *
      (Q ⊗ₖ (1 : Matrix n n R))ᴴ) (p, q) (p, q) =
        ∑ i, (Q p i * star (Q p i)) * D i q q := by
  simp [Matrix.mul_apply, Fintype.sum_prod_type, Matrix.one_apply, apply_ite star,
    Matrix.submatrix_apply, Matrix.blockDiagonal_apply, Matrix.conjTranspose_apply,
    mul_assoc, mul_comm, mul_left_comm]

/-- Summing the contracted diagonal removes the unitary weights column by column. -/
theorem unitary_block_trace [StarRing R]
    (Q : Matrix m m R) (D : m → Matrix n n R) (hQ : Qᴴ * Q = 1) :
    ((Q ⊗ₖ (1 : Matrix n n R)) *
      (Matrix.blockDiagonal D).submatrix Prod.swap Prod.swap *
      (Q ⊗ₖ (1 : Matrix n n R))ᴴ).trace = ∑ i, (D i).trace := by
  have hcol (i : m) : ∑ p, Q p i * star (Q p i) = 1 := by
    have h := congrArg (fun M : Matrix m m R ↦ M i i) hQ
    simpa [Matrix.mul_apply, Matrix.conjTranspose_apply, mul_comm] using h
  simp only [Matrix.trace, Matrix.diag, Fintype.sum_prod_type, unitary_block_diagonal]
  rw [Finset.sum_comm]
  conv_rhs => rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro q _
  rw [Finset.sum_comm]
  simp_rw [← Finset.sum_mul, hcol, one_mul]

end Structax.KronMulti
