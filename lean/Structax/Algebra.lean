module

public import Mathlib.Analysis.RCLike.Basic
public import Mathlib.Analysis.Matrix.Order
public import Mathlib.LinearAlgebra.Matrix.Block
public import Mathlib.LinearAlgebra.Matrix.Kronecker
public import Mathlib.LinearAlgebra.Matrix.Permutation
public import Mathlib.LinearAlgebra.Matrix.PosDef
public import Mathlib.LinearAlgebra.UnitaryGroup

public section

/-!
# Identities between expressions

Distributivity, Kronecker multiplication, and properties inferred from structure.
-/

open scoped ComplexOrder Matrix Kronecker

/-- Matrix multiplication distributes over addition on either side. -/
theorem Structax.Algebra.mul_add {R l m n : Type*} [Fintype m] [NonUnitalNonAssocSemiring R] :
    (∀ (A : Matrix l m R) (B C : Matrix m n R), A * (B + C) = A * B + A * C) ∧
    (∀ (A B : Matrix l m R) (C : Matrix m n R), (A + B) * C = A * C + B * C) :=
  ⟨Matrix.mul_add, Matrix.add_mul⟩

/-- The Kronecker product distributes over addition on either axis. -/
theorem Structax.Algebra.kron_add {R l m n p : Type*} [Distrib R] :
    (∀ (A : Matrix l m R) (B C : Matrix n p R), A ⊗ₖ (B + C) = (A ⊗ₖ B) + (A ⊗ₖ C)) ∧
    (∀ (A B : Matrix l m R) (C : Matrix n p R), (A + B) ⊗ₖ C = (A ⊗ₖ C) + (B ⊗ₖ C)) :=
  ⟨Matrix.kronecker_add, Matrix.add_kronecker⟩

/-- Neighbouring Kronecker products multiply factor by factor. -/
theorem Structax.Algebra.kron_mul_kron {R l m n p q r : Type*}
    [Fintype m] [Fintype q] [CommSemiring R]
    (A : Matrix l m R) (B : Matrix p q R) (C : Matrix m n R) (D : Matrix q r R) :
    (A ⊗ₖ B) * (C ⊗ₖ D) = (A * C) ⊗ₖ (B * D) :=
  (Matrix.mul_kronecker_mul A C B D).symm

section Unitary

variable {R n : Type*} [CommRing R] [StarRing R] [Fintype n] [DecidableEq n]

/-- Square matrices with orthonormal columns and permutation matrices are unitary. -/
theorem Structax.Algebra.unitary_of_orthonormal_square :
    (∀ A : Matrix n n R, Aᴴ * A = 1 → A ∈ Matrix.unitaryGroup n R) ∧
    (∀ σ : Equiv.Perm n, σ.permMatrix R ∈ Matrix.unitaryGroup n R) := by
  refine ⟨fun _ h ↦ Matrix.mem_unitaryGroup_iff'.mpr h, ?_⟩
  intro σ
  apply Matrix.mem_unitaryGroup_iff'.mpr
  change (σ.permMatrix R)ᴴ * σ.permMatrix R = 1
  rw [Matrix.conjTranspose_permMatrix, ← Matrix.permMatrix_mul, mul_inv_cancel, Matrix.permMatrix_one]

/-- The product of unitary matrices is unitary. -/
theorem Structax.Algebra.unitary_mul {A B : Matrix n n R}
    (hA : A ∈ Matrix.unitaryGroup n R) (hB : B ∈ Matrix.unitaryGroup n R) :
    A * B ∈ Matrix.unitaryGroup n R :=
  mul_mem hA hB

end Unitary

/-- The product of invertible square matrices is invertible. -/
theorem Structax.Algebra.invertible_mul {R n : Type*} [Semiring R] [Fintype n] [DecidableEq n]
    {A B : Matrix n n R} (hA : IsUnit A) (hB : IsUnit B) : IsUnit (A * B) :=
  hA.mul hB

variable {𝕜 m n ι : Type*} [RCLike 𝕜]

/-- Every Gram matrix `X Xᴴ` is positive semidefinite. -/
theorem Structax.Algebra.mul_conjTranspose_posSemidef [Fintype n] (X : Matrix m n 𝕜) :
    (X * Xᴴ).PosSemidef :=
  Matrix.posSemidef_self_mul_conjTranspose X

/-- `X D Xᴴ` is positive semidefinite when `D` is, for any rectangular `X`. -/
theorem Structax.Algebra.posSemidef_congruence [Fintype n]
    (X : Matrix m n 𝕜) {D : Matrix n n 𝕜} (hD : D.PosSemidef) :
    (X * D * Xᴴ).PosSemidef :=
  hD.mul_mul_conjTranspose_same X

/-- A sum with positive weights is positive semidefinite when every term is. -/
theorem Structax.Algebra.posSemidef_weighted_sum
    (s : Finset ι) (w : ι → ℝ) (A : ι → Matrix n n 𝕜)
    (hw : ∀ i ∈ s, 0 < w i) (hA : ∀ i ∈ s, (A i).PosSemidef) :
    (∑ i ∈ s, (w i : 𝕜) • A i).PosSemidef :=
  Matrix.posSemidef_sum s fun i hi ↦ (hA i hi).smul (RCLike.ofReal_nonneg.mpr (hw i hi).le)

/-- A sum with positive weights is positive definite when every term is positive
semidefinite and one is positive definite. -/
theorem Structax.Algebra.posDef_weighted_sum
    (s : Finset ι) (w : ι → ℝ) (A : ι → Matrix n n 𝕜)
    (hw : ∀ i ∈ s, 0 < w i) (hA : ∀ i ∈ s, (A i).PosSemidef)
    (hpos : ∃ j ∈ s, (A j).PosDef) :
    (∑ i ∈ s, (w i : 𝕜) • A i).PosDef := by
  classical
  obtain ⟨j, hj, hAj⟩ := hpos
  rw [← s.add_sum_erase (fun i ↦ (w i : 𝕜) • A i) hj]
  apply (hAj.smul (RCLike.ofReal_pos.mpr (hw j hj))).add_posSemidef
  exact Structax.Algebra.posSemidef_weighted_sum (s.erase j) w A
    (fun i hi ↦ hw i (Finset.mem_of_mem_erase hi)) (fun i hi ↦ hA i (Finset.mem_of_mem_erase hi))

/-- The identity is both positive definite and unitary. -/
theorem Structax.Algebra.identity_properties [Fintype n] [DecidableEq n] :
    (1 : Matrix n n 𝕜).PosDef ∧ (1 : Matrix n n 𝕜) ∈ Matrix.unitaryGroup n 𝕜 :=
  ⟨Matrix.PosDef.one, one_mem _⟩

/-- Orthonormal columns preserve the Hermitian inner product of all inputs. -/
theorem Structax.Algebra.orthonormal_isometry [Fintype m] [Fintype n] [DecidableEq n]
    (Q : Matrix m n 𝕜) (hQ : Qᴴ * Q = 1) (x y : n → 𝕜) :
    star (Q *ᵥ x) ⬝ᵥ (Q *ᵥ y) = star x ⬝ᵥ y := by
  rw [Matrix.star_mulVec, ← Matrix.dotProduct_mulVec, Matrix.mulVec_mulVec, hQ,
    Matrix.one_mulVec]

/-- Congruence by any rectangular matrix preserves Hermitian symmetry. -/
theorem Structax.Algebra.hermitian_congruence [Fintype n]
    (X : Matrix m n 𝕜) {A : Matrix n n 𝕜} (hA : A.IsHermitian) :
    (X * A * Xᴴ).IsHermitian := by
  change (X * A * Xᴴ)ᴴ = _
  simp only [Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose, hA.eq,
    Matrix.mul_assoc]

/-- Real weighted sums preserve Hermitian symmetry. -/
theorem Structax.Algebra.hermitian_sum (s : Finset ι) (w : ι → ℝ)
    (A : ι → Matrix n n 𝕜) (hA : ∀ i ∈ s, (A i).IsHermitian) :
    (∑ i ∈ s, (w i : 𝕜) • A i).IsHermitian := by
  change (∑ i ∈ s, (w i : 𝕜) • A i)ᴴ = _
  simp only [Matrix.conjTranspose_sum, Matrix.conjTranspose_smul,
    RCLike.star_def, RCLike.conj_ofReal]
  exact Finset.sum_congr rfl fun i hi ↦ congrArg ((w i : 𝕜) • ·) (hA i hi).eq

/-- An inverse of a positive definite matrix is positive definite. -/
theorem Structax.Algebra.inverse_posDef [Fintype n] [DecidableEq n]
    {A : Matrix n n 𝕜} (hA : A.PosDef) : A⁻¹.PosDef := hA.inv

/-- A factorization equality transfers each property from the original matrix. -/
theorem Structax.Algebra.factored_properties [Fintype n] [DecidableEq n]
    {A F : Matrix n n 𝕜} (h : A = F) :
    (A.IsHermitian → F.IsHermitian) ∧ (IsUnit A → IsUnit F) ∧
      (A.PosDef → F.PosDef) ∧ (A.PosSemidef → F.PosSemidef) := by
  subst F
  exact ⟨id, id, id, id⟩

section Products

variable [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n]

omit [DecidableEq m] [DecidableEq n] in
/-- Tensor products and direct sums preserve normality. -/
theorem Structax.Algebra.normal_through_products (A : Matrix m m 𝕜) (B : Matrix n n 𝕜)
    (hA : IsStarNormal A) (hB : IsStarNormal B) :
    IsStarNormal (A ⊗ₖ B) ∧ IsStarNormal (Matrix.fromBlocks A 0 0 B) := by
  simp only [isStarNormal_iff, commute_iff_eq, Matrix.star_eq_conjTranspose] at hA hB ⊢
  constructor
  · simp only [Matrix.conjTranspose_kronecker, ← Matrix.mul_kronecker_mul, hA, hB]
  · simp [Matrix.fromBlocks_conjTranspose, Matrix.fromBlocks_multiply, hA, hB]

omit [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n] in
/-- Tensor products and direct sums preserve Hermitian symmetry. -/
theorem Structax.Algebra.hermitian_through_products (A : Matrix m m 𝕜) (B : Matrix n n 𝕜)
    (hA : A.IsHermitian) (hB : B.IsHermitian) :
    (A ⊗ₖ B).IsHermitian ∧ (Matrix.fromBlocks A 0 0 B).IsHermitian := by
  constructor <;> change _ᴴ = _
  · simp [Matrix.conjTranspose_kronecker, hA.eq, hB.eq]
  · simp [Matrix.fromBlocks_conjTranspose, hA.eq, hB.eq]

/-- Tensor products and direct sums of invertible matrices are invertible. -/
theorem Structax.Algebra.invertible_through_products (A : Matrix m m 𝕜) (B : Matrix n n 𝕜)
    (hA : IsUnit A) (hB : IsUnit B) :
    IsUnit (A ⊗ₖ B) ∧ IsUnit (Matrix.fromBlocks A 0 0 B) := by
  refine ⟨Matrix.IsUnit.kronecker hA hB, ?_⟩
  rw [Matrix.isUnit_iff_isUnit_det, Matrix.det_fromBlocks_zero₂₁]
  exact (A.isUnit_iff_isUnit_det.mp hA).mul (B.isUnit_iff_isUnit_det.mp hB)

/-- Tensor products and direct sums of unitary matrices are unitary. -/
theorem Structax.Algebra.unitary_through_products (A : Matrix m m 𝕜) (B : Matrix n n 𝕜)
    (hA : A ∈ Matrix.unitaryGroup m 𝕜) (hB : B ∈ Matrix.unitaryGroup n 𝕜) :
    (A ⊗ₖ B) ∈ Matrix.unitaryGroup (m × n) 𝕜 ∧
      Matrix.fromBlocks A 0 0 B ∈ Matrix.unitaryGroup (m ⊕ n) 𝕜 := by
  have ha := Matrix.mem_unitaryGroup_iff'.mp hA
  have hb := Matrix.mem_unitaryGroup_iff'.mp hB
  simp only [Matrix.star_eq_conjTranspose] at ha hb
  constructor <;> apply Matrix.mem_unitaryGroup_iff'.mpr <;> change _ᴴ * _ = 1
  · rw [Matrix.conjTranspose_kronecker, ← Matrix.mul_kronecker_mul, ha, hb,
      Matrix.one_kronecker_one]
  · simp [Matrix.fromBlocks_conjTranspose, Matrix.fromBlocks_multiply, ha, hb]

omit [DecidableEq m] [DecidableEq n] in
/-- Tensor products and direct sums preserve positive semidefiniteness. -/
theorem Structax.Algebra.positive_semidefinite_through_products
    (A : Matrix m m 𝕜) (B : Matrix n n 𝕜) (hA : A.PosSemidef) (hB : B.PosSemidef) :
    (A ⊗ₖ B).PosSemidef ∧ (Matrix.fromBlocks A 0 0 B).PosSemidef := by
  refine ⟨hA.kronecker hB, Matrix.posSemidef_iff_dotProduct_mulVec.mpr ⟨?_, ?_⟩⟩
  · exact (Structax.Algebra.hermitian_through_products A B hA.isHermitian hB.isHermitian).2
  · intro x
    have h := add_nonneg (hA.dotProduct_mulVec_nonneg (x ∘ Sum.inl))
      (hB.dotProduct_mulVec_nonneg (x ∘ Sum.inr))
    simpa [Matrix.fromBlocks_mulVec, dotProduct, Fintype.sum_sum_type] using h

/-- Tensor products and direct sums preserve positive definiteness. -/
theorem Structax.Algebra.positive_definite_through_products
    (A : Matrix m m 𝕜) (B : Matrix n n 𝕜) (hA : A.PosDef) (hB : B.PosDef) :
    (A ⊗ₖ B).PosDef ∧ (Matrix.fromBlocks A 0 0 B).PosDef := by
  refine ⟨hA.kronecker hB, ?_⟩
  exact (Structax.Algebra.positive_semidefinite_through_products A B
    hA.posSemidef hB.posSemidef).2.posDef_iff_isUnit.mpr
      (Structax.Algebra.invertible_through_products A B hA.isUnit hB.isUnit).2

end Products

/-- Weighted inverse sums factor into two inverses around an ordinary sum. -/
theorem Structax.Algebra.sum_of_inverses {R n : Type*} [Field R] [Fintype n]
    [DecidableEq n] (A B : Matrix n n R) (u v : R)
    (hA : IsUnit A.det) (hB : IsUnit B.det) :
    u • A⁻¹ + v • B⁻¹ = A⁻¹ * (u • B + v • A) * B⁻¹ := by
  simp [Matrix.mul_add, Matrix.add_mul, Matrix.mul_assoc,
    Matrix.mul_nonsing_inv B hB, Matrix.nonsing_inv_mul A hA]

/-- Strict positivity of a scalar spectral function gives a positive definite matrix. -/
theorem Structax.Algebra.positive_function {𝕜 n : Type*} [RCLike 𝕜]
    [Fintype n] [DecidableEq n] (U : Matrix n n 𝕜) (d : n → ℝ) (f : ℝ → ℝ)
    (hU : IsUnit U) (hf : ∀ i, 0 < f (d i)) :
    (U * Matrix.diagonal (fun i ↦ (f (d i) : 𝕜)) * Uᴴ).PosDef := by
  exact (Matrix.IsUnit.posDef_star_right_conjugate_iff hU).mpr
    (Matrix.PosDef.diagonal fun i ↦ RCLike.ofReal_pos.mpr (hf i))

/-- Nonnegative scalar spectral functions preserve positive semidefiniteness. -/
theorem Structax.Algebra.nonnegative_function {𝕜 n : Type*} [RCLike 𝕜]
    [Fintype n] [DecidableEq n] (U : Matrix n n 𝕜) (d : n → ℝ) (f : ℝ → ℝ)
    (hf : ∀ i, 0 ≤ f (d i)) :
    (U * Matrix.diagonal (fun i ↦ (f (d i) : 𝕜)) * Uᴴ).PosSemidef := by
  exact (Matrix.PosSemidef.diagonal (fun i ↦
    RCLike.ofReal_nonneg.mpr (hf i))).mul_mul_conjTranspose_same U

/-- Over the real field, conjugate transpose and transpose coincide. -/
theorem Structax.Algebra.real_hermitian_iff_symmetric {n : Type*} (A : Matrix n n ℝ) :
    A.IsHermitian ↔ A.IsSymm :=
  Matrix.isHermitian_iff_isSymm

/-- Reading a generator at its stored matrix cut preserves predicates on its entries. -/
theorem Structax.Algebra.matrix_cut_property {R : Type*}
    {A B : Matrix m n R} (h : A = B) (P : Matrix m n R → Prop) (hA : P A) : P B :=
  h ▸ hA

/-- Every diagonal matrix is symmetric. -/
theorem Structax.Algebra.diagonal_symmetric {R : Type*} [Zero R] [DecidableEq n] (d : n → R) :
    (Matrix.diagonal d).IsSymm := by
  show (Matrix.diagonal d)ᵀ = Matrix.diagonal d
  simp

/-- A diagonal matrix with strictly positive real entries is positive definite. -/
theorem Structax.Algebra.positive_definite_diagonal [Fintype n] [DecidableEq n]
    (d : n → ℝ) (hd : ∀ i, 0 < d i) : (Matrix.diagonal fun i ↦ (d i : 𝕜)).PosDef :=
  Matrix.PosDef.diagonal fun i ↦ RCLike.ofReal_pos.mpr (hd i)

/-- A congruence by an invertible matrix preserves positive definiteness. -/
theorem Structax.Algebra.posDef_congruence [Fintype n] [DecidableEq n]
    (X : Matrix n n 𝕜) {A : Matrix n n 𝕜} (hX : IsUnit X) (hA : A.PosDef) :
    (X * A * Xᴴ).PosDef :=
  (Matrix.IsUnit.posDef_star_right_conjugate_iff hX).mpr hA

/-- Congruence by any rectangular matrix preserves transpose symmetry. -/
theorem Structax.Algebra.symmetric_congruence [Fintype n]
    {R : Type*} [CommSemiring R] (X : Matrix m n R) {A : Matrix n n R} (hA : A.IsSymm) :
    (X * A * Xᵀ).IsSymm := by
  change (X * A * Xᵀ)ᵀ = _
  change Aᵀ = A at hA
  simp only [Matrix.transpose_mul, Matrix.transpose_transpose, hA, Matrix.mul_assoc]

/-- Tensor products of symmetric matrices are symmetric. -/
theorem Structax.Algebra.symmetric_through_products {R : Type*} [Mul R]
    {p : Type*} (A : Matrix m m R) (B : Matrix p p R)
    (hA : A.IsSymm) (hB : B.IsSymm) : (A ⊗ₖ B).IsSymm := by
  change (A ⊗ₖ B)ᵀ = _
  change Aᵀ = A at hA
  change Bᵀ = B at hB
  ext ⟨i, k⟩ ⟨j, l⟩
  change A j i * B l k = A i j * B k l
  rw [show A j i = A i j from congrFun (congrFun hA i) j,
      show B l k = B k l from congrFun (congrFun hB k) l]

/-- Tensor products of maps with orthonormal columns have orthonormal columns. -/
theorem Structax.Algebra.isometry_through_products {p q : Type*}
    [Fintype m] [Fintype p] [DecidableEq n] [DecidableEq q]
    (A : Matrix m n 𝕜) (B : Matrix p q 𝕜) (hA : Aᴴ * A = 1) (hB : Bᴴ * B = 1) :
    (A ⊗ₖ B)ᴴ * (A ⊗ₖ B) = 1 := by
  rw [Matrix.conjTranspose_kronecker, ← Matrix.mul_kronecker_mul, hA, hB,
    Matrix.one_kronecker_one]

/-- A cut followed by a transformation preserves a property invariant under that map. -/
theorem Structax.Algebra.matrix_cut_invariant {α β : Type*} {A : α} {B : β}
    (transform : α → β) (h : transform A = B) {P : α → Prop} {Q : β → Prop}
    (preserves : ∀ a, P a → Q (transform a)) (hA : P A) : Q B :=
  h ▸ preserves A hA

/-- Positive real scaling preserves positive definiteness of the identity. -/
theorem Structax.Algebra.positive_scaled_identity [Fintype n] [DecidableEq n]
    (c : ℝ) (hc : 0 < c) : ((c : 𝕜) • (1 : Matrix n n 𝕜)).PosDef :=
  Matrix.PosDef.one.smul (RCLike.ofReal_pos.mpr hc)
