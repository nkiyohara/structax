module

public import Mathlib.Analysis.RCLike.Basic
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.LinearAlgebra.Matrix.PosDef
public import Mathlib.LinearAlgebra.UnitaryGroup
public import Mathlib.LinearAlgebra.Matrix.Block
public import Mathlib.LinearAlgebra.Matrix.Hadamard
public import Mathlib.LinearAlgebra.Matrix.Kronecker
public import Mathlib.LinearAlgebra.Matrix.SchurComplement
public import Mathlib.LinearAlgebra.Matrix.Permutation
public import Mathlib.Order.WithBot
public import Structax.Structured
public import Structax.Algebra

public section

/-! # Queries on sums, products, Kronecker products, and direct sums -/

open scoped Matrix Kronecker ComplexOrder

section Apply

variable {R l m n p : Type*}

/-- On a grid, a Kronecker product applies one factor along each axis. -/
theorem Structax.Closure.kron_mulVec [CommSemiring R] [Fintype m] [Fintype p]
    (A : Matrix l m R) (B : Matrix n p R) (x : Matrix m p R) :
    (A ⊗ₖ B) *ᵥ (fun j ↦ x j.1 j.2) = fun i ↦ (A * x * Bᵀ) i.1 i.2 := by
  funext ⟨i, j⟩
  simp only [Matrix.mulVec, dotProduct, Fintype.sum_prod_type, Matrix.kronecker_apply,
    Matrix.mul_apply, Matrix.transpose_apply]
  rw [Finset.sum_comm]
  simp only [Finset.sum_mul]
  congr with a
  congr with b
  ring

/-- A block matrix applies its blocks to the matching pieces and adds along rows. -/
theorem Structax.Closure.blockDiag_mulVec {q : Type*}
    [NonUnitalNonAssocSemiring R] [Fintype m] [Fintype p]
    (A : Matrix l m R) (B : Matrix l p R) (C : Matrix q m R) (D : Matrix q p R)
    (x : m ⊕ p → R) :
    Matrix.fromBlocks A B C D *ᵥ x =
      Sum.elim (A *ᵥ (x ∘ Sum.inl) + B *ᵥ (x ∘ Sum.inr))
        (C *ᵥ (x ∘ Sum.inl) + D *ᵥ (x ∘ Sum.inr)) :=
  Matrix.fromBlocks_mulVec A B C D x

end Apply

section Sampling

variable {𝕜 m n k ι : Type*} [RCLike 𝕜] [Fintype k]

/-- Applying a basis to a draw composes the factors and transforms its covariance
by congruence, including for a rectangular basis. -/
theorem Structax.Closure.sample_congruent [Fintype n]
    (X : Matrix m n 𝕜) (S : Matrix n k 𝕜) (z : k → 𝕜) :
    X *ᵥ (S *ᵥ z) = (X * S) *ᵥ z ∧ (X * S) * (X * S)ᴴ = X * (S * Sᴴ) * Xᴴ := by
  exact ⟨Matrix.mulVec_mulVec _ _ _, by simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc]⟩

/-- Independent standardized draws occupy disjoint input spaces, so the cross
covariances of the embedded factors vanish. Scaling each draw by the square
root of its weight gives the weighted sum of its covariance matrices. -/
theorem Structax.Closure.sample_sum
    (s : Finset ι) (w : ι → ℝ) (S : ι → Matrix n k 𝕜)
    (hw : ∀ i ∈ s, 0 ≤ w i) (hcross : ∀ i ∈ s, ∀ j ∈ s, i ≠ j → S i * (S j)ᴴ = 0) :
    let L := ∑ i ∈ s, (RCLike.ofReal (√(w i)) : 𝕜) • S i
    L * Lᴴ = ∑ i ∈ s, (w i : 𝕜) • (S i * (S i)ᴴ) := by
  classical
  dsimp
  simp only [Matrix.conjTranspose_sum, Matrix.sum_mul, Matrix.mul_sum]
  refine Finset.sum_congr rfl fun i hi ↦ ?_
  rw [Finset.sum_eq_single_of_mem i hi]
  · simp only [Matrix.conjTranspose_smul, RCLike.star_def, RCLike.conj_ofReal,
      Matrix.smul_mul, Matrix.mul_smul, smul_smul, ← RCLike.ofReal_mul, Real.mul_self_sqrt (hw i hi)]
  · intro j hj hji
    simp only [Matrix.conjTranspose_smul, Matrix.smul_mul, Matrix.mul_smul,
      hcross j hj i hi hji, smul_zero]

end Sampling

section Determinant

variable {R m n : Type*} [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n]

/-- The determinant of an inverse is the reciprocal of the determinant. -/
theorem Structax.Closure.det_inv [Field R] (A : Matrix n n R) :
    A⁻¹.det = A.det⁻¹ := by
  rw [Matrix.det_nonsing_inv, Ring.inverse_eq_inv]

/-- Determinants of Kronecker products and of direct sums. -/
theorem Structax.Closure.det_kron [CommRing R] (A : Matrix m m R) (B : Matrix n n R) :
    (A ⊗ₖ B).det = A.det ^ Fintype.card n * B.det ^ Fintype.card m ∧
    (Matrix.fromBlocks A 0 0 B).det = A.det * B.det :=
  ⟨Matrix.det_kronecker A B, Matrix.det_fromBlocks_zero₂₁ A 0 B⟩

/-- Congruence scales the determinant by the squared magnitude of the basis determinant. -/
theorem Structax.Closure.det_congr [RCLike R] (X A : Matrix n n R) :
    (X * A * Xᴴ).det = (↑(‖X.det‖ ^ 2) : R) * A.det := by
  rw [Matrix.det_mul, Matrix.det_mul, Matrix.det_conjTranspose, mul_right_comm]
  simpa only [RCLike.star_def, RCLike.ofReal_pow] using
    congrArg (· * A.det) (RCLike.mul_conj X.det)

/-- An invertible congruence preserves positive definiteness and adds twice the
log magnitude of the basis determinant to the log determinant. -/
theorem Structax.Closure.inertia [RCLike R] (X M : Matrix n n R) (hX : IsUnit X) :
    ((X * M * Xᴴ).PosDef ↔ M.PosDef) ∧
    (M.PosDef → Real.log (RCLike.re (X * M * Xᴴ).det) =
      Real.log (RCLike.re M.det) + 2 * Real.log ‖X.det‖) := by
  refine ⟨?_, ?_⟩
  · simpa only [Matrix.star_eq_conjTranspose] using
      (Matrix.IsUnit.posDef_star_right_conjugate_iff (x := M) hX)
  · intro hM
    have hm := (RCLike.pos_iff.mp hM.det_pos).1
    have hx : ‖X.det‖ ≠ 0 :=
      norm_ne_zero_iff.mpr (isUnit_iff_ne_zero.mp (X.isUnit_iff_isUnit_det.mp hX))
    rw [Structax.Closure.det_congr, RCLike.re_ofReal_mul, Real.log_mul (pow_ne_zero _ hx) hm.ne',
      Real.log_pow]
    simp only [Nat.cast_ofNat, add_comm]

/-- Scaling a matrix scales its determinant by the corresponding power. -/
theorem Structax.Closure.det_smul [CommRing R] (A : Matrix n n R) (w : R) :
    (w • A).det = w ^ Fintype.card n * A.det :=
  Matrix.det_smul A w

/-- Both forms of a unit triangular block matrix have determinant one. -/
theorem Structax.Closure.det_unit_block [CommRing R] (B : Matrix m n R) (C : Matrix n m R) :
    (Matrix.fromBlocks (1 : Matrix m m R) B 0 (1 : Matrix n n R)).det = 1 ∧
    (Matrix.fromBlocks (1 : Matrix m m R) 0 C (1 : Matrix n n R)).det = 1 := by
  simp

end Determinant

section Diagonal

variable {R m n ι : Type*}

/-- A weighted sum distributes over any paired row and column picks. -/
theorem Structax.Closure.diagonal_weighted_sum [Semiring R] {k : Type*}
    (s : Finset ι) (w : ι → R) (A : ι → Matrix m n R) (row : k → m) (col : k → n) :
    (fun j ↦ (∑ i ∈ s, w i • A i) (row j) (col j)) =
      fun j ↦ ∑ i ∈ s, w i * A i (row j) (col j) := by
  funext j
  simp only [Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul]

/-- Taking the main diagonal commutes with a weighted sum. -/
lemma Structax.Closure.diag_add [Semiring R]
    (s : Finset ι) (w : ι → R) (A : ι → Matrix n n R) :
    (∑ i ∈ s, w i • A i).diag = ∑ i ∈ s, w i • (A i).diag := by
  simp only [Matrix.diag_sum, Matrix.diag_smul]

/-- The diagonal of a Kronecker product multiplies the diagonals along separate axes,
and the diagonal of a direct sum concatenates them. -/
theorem Structax.Closure.diag_kron [MulZeroClass R] (A : Matrix m m R) (B : Matrix n n R) :
    (A ⊗ₖ B).diag = (fun i ↦ A.diag i.1 * B.diag i.2) ∧
    (Matrix.fromBlocks A 0 0 B).diag = Sum.elim A.diag B.diag := by
  refine ⟨rfl, ?_⟩
  funext i
  cases i <;> rfl

/-- A diagonal sandwich is evaluated by applying an entrywise product to the diagonal. -/
theorem Structax.Closure.diag_sandwich [CommSemiring R] [Fintype m] [DecidableEq m]
    (X : Matrix n m R) (Y : Matrix m n R) (d : m → R) :
    (X * Matrix.diagonal d * Y).diag = (X ⊙ Yᵀ) *ᵥ d := by
  funext i
  rw [Matrix.diag_apply, Matrix.mul_apply, Matrix.mulVec, dotProduct]
  simp only [Matrix.mul_diagonal, Matrix.hadamard_apply, Matrix.transpose_apply, mul_right_comm]

end Diagonal

section Trace

variable {R m n ι : Type*} [Fintype m] [Fintype n]

/-- Taking the trace commutes with a weighted sum. -/
theorem Structax.Closure.trace_add [Semiring R]
    (s : Finset ι) (w : ι → R) (A : ι → Matrix n n R) :
    (∑ i ∈ s, w i • A i).trace = ∑ i ∈ s, w i * (A i).trace := by
  simp only [Matrix.trace_sum, Matrix.trace_smul, smul_eq_mul]

/-- The trace of a Kronecker product multiplies the traces of its factors. -/
theorem Structax.Closure.trace_kron [Semiring R] (A : Matrix m m R) (B : Matrix n n R) :
    (A ⊗ₖ B).trace = A.trace * B.trace :=
  Matrix.trace_kronecker A B

/-- A weighted sum at any position in a product distributes through its trace. -/
theorem Structax.Closure.trace_mul_add {p q : Type*} [Fintype p] [Fintype q] [CommSemiring R]
    (L : Matrix n p R) (M : Matrix q n R)
    (s : Finset ι) (w : ι → R) (A : ι → Matrix p q R) :
    (L * (∑ i ∈ s, w i • A i) * M).trace = ∑ i ∈ s, w i * (L * A i * M).trace := by
  simp only [Matrix.mul_sum, Matrix.sum_mul, Matrix.mul_smul, Matrix.smul_mul,
    Matrix.trace_sum, Matrix.trace_smul, smul_eq_mul]

/-- The trace of a product sums all matching pairs of entries. -/
theorem Structax.Closure.trace_mul [NonUnitalNonAssocSemiring R]
    (A : Matrix m n R) (B : Matrix n m R) :
    (A * B).trace = ∑ i, ∑ j, A i j * B j i :=
  rfl

/-- A diagonal factor scales the matching diagonal entries in a trace. -/
theorem Structax.Closure.trace_diagonal_mul [NonUnitalNonAssocSemiring R] [DecidableEq n]
    (d : n → R) (A : Matrix n n R) :
    (Matrix.diagonal d * A).trace = ∑ i, d i * A.diag i := by
  simp only [Matrix.trace, Matrix.diag_apply, Matrix.diagonal_mul]

/-- Rotating a product across a cut preserves its trace, even for rectangular factors. -/
theorem Structax.Closure.trace_mul_comm [NonUnitalCommSemiring R]
    (A : Matrix m n R) (B : Matrix n m R) :
    (A * B).trace = (B * A).trace :=
  Matrix.trace_mul_comm A B

end Trace

section Structured

variable {R m n ι : Type*}

/-- Application of a stored entrywise product multiplies and sums matching entries. -/
theorem Structax.Closure.hadamard_mulVec [NonUnitalNonAssocSemiring R] [Fintype n]
    (A B : Matrix m n R) (x : n → R) :
    (A ⊙ B) *ᵥ x = fun i ↦ ∑ j, A i j * B i j * x j :=
  rfl

/-- Each entry of a selection matrix tests whether its row picks its column.
Transposing a selection swaps the two coordinates before that test. -/
theorem Structax.Closure.selection_entry [Zero R] [One R] [DecidableEq n]
    (f : m → n) (i : m) (j : n) :
    (Structax.selectionMatrix f : Matrix m n R) i j = (if f i = j then 1 else 0) ∧
    (Structax.selectionMatrix f : Matrix m n R)ᵀ j i = (if f i = j then 1 else 0) :=
  ⟨rfl, rfl⟩

/-- A selection has ones at the fixed indices on its main diagonal. -/
lemma Structax.Closure.diagonal_selection {m n : ℕ} [Zero R] [One R]
    (f : Fin m → Fin n) :
    (fun i : Fin (min m n) ↦
      (fun (j : Fin m) (k : Fin n) ↦ if f j = k then (1 : R) else 0)
        (i.castLE (Nat.min_le_left m n)) (i.castLE (Nat.min_le_right m n))) =
      fun i ↦ if (f (i.castLE (Nat.min_le_left m n))).val = i.val then 1 else 0 := by
  funext i
  simp only [Fin.ext_iff, Fin.val_castLE]

/-- A principal selection reads entries at the paired picks, including repeats. -/
theorem Structax.Closure.selected_principal_entry {R k n : Type*} [Semiring R]
    [Fintype n] [DecidableEq n] (f : k → n) (A : Matrix n n R) (i j : k) :
    (Structax.selectionMatrix f * A * (Structax.selectionMatrix f)ᵀ : Matrix k k R) i j =
      A (f i) (f j) := by
  simp [Matrix.mul_apply, Structax.selectionMatrix, ite_mul, mul_ite, eq_comm]

/-- The main diagonal of a principal selection reads the same picked diagonal coordinates. -/
lemma Structax.Closure.diag_selected_principal {R k n : Type*} [Semiring R]
    [Fintype n] [DecidableEq n] (f : k → n) (A : Matrix n n R) :
    (Structax.selectionMatrix f * A * (Structax.selectionMatrix f)ᵀ).diag = A.diag ∘ f :=
  funext fun i ↦ Structax.Closure.selected_principal_entry f A i i

/-- The diagonal of a selected Kronecker product reads a pair of axis entries at each pick. -/
theorem Structax.Closure.selected_kron_entry {R k s l m n p : Type*} [CommSemiring R]
    [Fintype m] [Fintype p] [DecidableEq m] [DecidableEq p]
    [Fintype l] [Fintype n] [DecidableEq l] [DecidableEq n]
    (A : Matrix l m R) (B : Matrix n p R) (f : k → l × n) (g : s → m × p) (i : k) (j : s) :
    (Structax.selectionMatrix f * (A ⊗ₖ B) * (Structax.selectionMatrix g)ᵀ : Matrix k s R) i j =
      A (f i).1 (g j).1 * B (f i).2 (g j).2 := by
  simp [Matrix.mul_apply, Structax.selectionMatrix, ite_mul, mul_ite, eq_comm]

/-- On the main diagonal, the left and right selections share a picked position. -/
lemma Structax.Closure.diag_selected_kron {R k l m n p : Type*} [CommSemiring R]
    [Fintype m] [Fintype p] [DecidableEq m] [DecidableEq p]
    [Fintype l] [Fintype n] [DecidableEq l] [DecidableEq n]
    (A : Matrix l m R) (B : Matrix n p R) (f : k → l × n) (g : k → m × p) :
    (Structax.selectionMatrix f * (A ⊗ₖ B) * (Structax.selectionMatrix g)ᵀ).diag =
      fun i ↦ A (f i).1 (g i).1 * B (f i).2 (g i).2 :=
  funext fun i ↦ Structax.Closure.selected_kron_entry A B f g i i

/-- A selected Kronecker application sums over the picked columns, counting repeats. -/
theorem Structax.Closure.selected_kron_mulVec {R k s l m n p : Type*} [CommSemiring R]
    [Fintype m] [Fintype p] [DecidableEq m] [DecidableEq p]
    [Fintype l] [Fintype n] [DecidableEq l] [DecidableEq n] [Fintype s]
    (A : Matrix l m R) (B : Matrix n p R) (f : k → l × n) (g : s → m × p) (x : s → R) :
    (Structax.selectionMatrix f * (A ⊗ₖ B) * (Structax.selectionMatrix g)ᵀ) *ᵥ x =
      fun i ↦ ∑ j, A (f i).1 (g j).1 * B (f i).2 (g j).2 * x j := by
  funext i
  simp [Matrix.mulVec, dotProduct, Matrix.mul_apply, Structax.selectionMatrix, ite_mul,
    mul_ite, eq_comm]

/-- Sparse storage sums all coordinates matching a picked row and column,
even for rectangular matrices or offset diagonals. -/
theorem Structax.Closure.sparse_entry [AddCommMonoid R] [Fintype ι]
    [DecidableEq m] [DecidableEq n] (row : ι → m) (col : ι → n) (v : ι → R)
    (i : m) (j : n) :
    (∑ k, Matrix.of (fun a b ↦ if row k = a ∧ col k = b then v k else 0)) i j =
      ∑ k ∈ Finset.univ.filter (fun k ↦ row k = i ∧ col k = j), v k := by
  simp only [Matrix.sum_apply, Matrix.of_apply, Finset.sum_filter]

/-- On the main diagonal, matching indices must have the same row and column. -/
lemma Structax.Closure.diagonal_sparse [AddCommMonoid R] [Fintype ι] [DecidableEq n]
    (row col : ι → n) (v : ι → R) :
    Matrix.diag (∑ k, Matrix.of (fun i j ↦ if row k = i ∧ col k = j then v k else 0)) =
      fun i ↦ ∑ k, if row k = col k ∧ row k = i then v k else 0 := by
  rw [Matrix.diag_sum]
  funext i
  simp only [Finset.sum_apply, Matrix.diag_apply, Matrix.of_apply]
  congr with k
  by_cases h : row k = i <;> simp [h, eq_comm]

/-- Addition, multiplication and Kronecker products preserve diagonal form. -/
theorem Structax.Closure.diagonal_algebra [CommSemiring R] [Fintype n] [DecidableEq n]
    [DecidableEq m] (u v : R) (a b : n → R) (c : m → R) :
    u • Matrix.diagonal a + v • Matrix.diagonal b =
      Matrix.diagonal (fun i ↦ u * a i + v * b i) ∧
    Matrix.diagonal a * Matrix.diagonal b = Matrix.diagonal (fun i ↦ a i * b i) ∧
    Matrix.diagonal a ⊗ₖ Matrix.diagonal c = Matrix.diagonal (fun i ↦ a i.1 * c i.2) := by
  refine ⟨?_, Matrix.diagonal_mul_diagonal a b, Matrix.diagonal_kronecker_diagonal a c⟩
  rw [← Matrix.diagonal_smul, ← Matrix.diagonal_smul, Matrix.diagonal_add]
  rfl

/-- Direct sums of root factors give a root of the direct sum. -/
theorem Structax.Closure.root_direct_sum {p q : Type*} [NonUnitalNonAssocSemiring R] [StarAddMonoid R]
    [Fintype p] [Fintype q] (S : Matrix m p R) (T : Matrix n q R) :
    Matrix.fromBlocks S 0 0 T * (Matrix.fromBlocks S 0 0 T)ᴴ =
      Matrix.fromBlocks (S * Sᴴ) 0 0 (T * Tᴴ) := by
  simp [Matrix.fromBlocks_conjTranspose, Matrix.fromBlocks_multiply]

end Structured

section LogDeterminant

variable {R m n : Type*} [RCLike R] [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n]

/-- The magnitude projected from the phase and log-magnitude pair is log |det A|,
with negative infinity at a zero determinant. -/
theorem Structax.Closure.logabsdet_slogdet (A : Matrix n n R) :
    ((if A.det = 0 then (0, ⊥) else (A.det / (‖A.det‖ : R), ↑(Real.log ‖A.det‖))) :
      R × WithBot ℝ).2 = (if A.det = 0 then ⊥ else ↑(Real.log ‖A.det‖)) := by
  split <;> rfl

private lemma unitary_det_norm (A : Matrix n n R) (hA : A ∈ Matrix.unitaryGroup n R) :
    ‖A.det‖ = 1 := by
  have h := (Matrix.det_of_mem_unitary hA).1
  rw [RCLike.star_def, RCLike.conj_mul] at h
  have hs : ‖A.det‖ ^ 2 = 1 := by exact_mod_cast h
  nlinarith [norm_nonneg A.det]

/-- A unitary determinant has norm one and log-magnitude zero. -/
theorem Structax.Closure.logabsdet_unitary (A : Matrix n n R) (hA : A ∈ Matrix.unitaryGroup n R) :
    Real.log ‖A.det‖ = 0 := by
  rw [unitary_det_norm A hA, Real.log_one]

/-- The phase of a unitary determinant is the determinant itself. -/
theorem Structax.Closure.slogdet_unitary (A : Matrix n n R) (hA : A ∈ Matrix.unitaryGroup n R) :
    (A.det / (‖A.det‖ : R), Real.log ‖A.det‖) = (A.det, 0) := by
  rw [unitary_det_norm A hA, RCLike.ofReal_one, div_one, Real.log_one]

/-- The log-magnitude of a block-diagonal determinant adds over its blocks. -/
theorem Structax.Closure.logdet_blockDiag (A : Matrix m m R) (B : Matrix n n R)
    (hA : A.det ≠ 0) (hB : B.det ≠ 0) :
    Real.log ‖(Matrix.fromBlocks A 0 0 B).det‖ = Real.log ‖A.det‖ + Real.log ‖B.det‖ := by
  rw [Matrix.det_fromBlocks_zero₂₁, norm_mul, Real.log_mul (norm_ne_zero_iff.mpr hA)
    (norm_ne_zero_iff.mpr hB)]

/-- Inversion negates the log-magnitude of an invertible determinant. -/
theorem Structax.Closure.logdet_inverse (A : Matrix n n R) :
    Real.log ‖A⁻¹.det‖ = -Real.log ‖A.det‖ := by
  rw [Structax.Closure.det_inv, norm_inv, Real.log_inv]

/-- Each axis contributes its log-magnitude once per index on the other axis. -/
theorem Structax.Closure.logdet_kron (A : Matrix m m R) (B : Matrix n n R)
    (hA : A.det ≠ 0) (hB : B.det ≠ 0) :
    Real.log ‖(A ⊗ₖ B).det‖ =
      Fintype.card n * Real.log ‖A.det‖ + Fintype.card m * Real.log ‖B.det‖ := by
  rw [Matrix.det_kronecker, norm_mul, norm_pow, norm_pow,
    Real.log_mul (pow_ne_zero _ (norm_ne_zero_iff.mpr hA))
      (pow_ne_zero _ (norm_ne_zero_iff.mpr hB)), Real.log_pow, Real.log_pow]

/-- A nonzero triangular determinant has log-magnitude equal to the sum over its pivots. -/
theorem Structax.Closure.logabsdet_leaf (A : Matrix n n R) [LinearOrder n]
    (h : A.IsUpperTriangular ∨ A.IsLowerTriangular) (hd : ∀ i, A i i ≠ 0) :
    Real.log ‖A.det‖ = ∑ i, Real.log ‖A i i‖ := by
  have hdet := h.elim Matrix.det_of_isUpperTriangular (Matrix.det_of_isLowerTriangular A)
  rw [hdet, norm_prod, Real.log_prod]
  exact fun i _ ↦ norm_ne_zero_iff.mpr (hd i)

/-- A real positive definite matrix has positive phase and its usual log determinant. -/
theorem Structax.Closure.slogdet_of_posdef (A : Matrix n n ℝ) (hA : A.PosDef) :
    (A.det / ‖A.det‖, Real.log ‖A.det‖) = (1, Real.log A.det) := by
  rw [Real.norm_of_nonneg hA.det_pos.le, div_self hA.det_pos.ne']

end LogDeterminant

section Inverse

variable {R m n : Type*} [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n]

/-- Inverting a root factor and taking its adjoint gives a root of the inverse. -/
theorem Structax.Closure.root_inverse [CommRing R] [StarRing R] (S : Matrix n n R) :
    (S * Sᴴ)⁻¹ = Sᴴ⁻¹ * (Sᴴ⁻¹)ᴴ := by
  rw [Matrix.mul_inv_rev, ← Matrix.conjTranspose_nonsing_inv, Matrix.conjTranspose_conjTranspose]

/-- An invertible eigendecomposition gives reciprocal eigenvalues in the same basis. -/
theorem Structax.Closure.eigvals_inverse [Field R] (X : Matrix n n R) (d : n → R)
    (hX : IsUnit X) (hd : ∀ i, d i ≠ 0) :
    (X * Matrix.diagonal d * X⁻¹)⁻¹ = X * Matrix.diagonal (fun i ↦ (d i)⁻¹) * X⁻¹ := by
  have h : (Matrix.diagonal d)⁻¹ = Matrix.diagonal (fun i ↦ (d i)⁻¹) := by
    apply Matrix.inv_eq_left_inv
    rw [Matrix.diagonal_mul_diagonal, ← Matrix.diagonal_one]
    congr
    funext i
    exact inv_mul_cancel₀ (hd i)
  rw [Matrix.mul_inv_rev, Matrix.mul_inv_rev,
    Matrix.nonsing_inv_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det X).mp hX), h, Matrix.mul_assoc]

/-- Direct sums of eigendecompositions concatenate the eigenvalues and combine the bases. -/
theorem Structax.Closure.eigvals_direct_sum [CommRing R] (X : Matrix m m R) (Y : Matrix n n R)
    (a : m → R) (b : n → R) (hX : IsUnit X) (hY : IsUnit Y) :
    Matrix.fromBlocks (X * Matrix.diagonal a * X⁻¹) 0 0 (Y * Matrix.diagonal b * Y⁻¹) =
      Matrix.fromBlocks X 0 0 Y * Matrix.diagonal (Sum.elim a b) *
        (Matrix.fromBlocks X 0 0 Y)⁻¹ := by
  have h : (Matrix.fromBlocks X 0 0 Y)⁻¹ = Matrix.fromBlocks X⁻¹ 0 0 Y⁻¹ := by
    apply Matrix.inv_eq_left_inv
    simp [Matrix.fromBlocks_multiply, Matrix.nonsing_inv_mul _ ((Matrix.isUnit_iff_isUnit_det X).mp hX),
      Matrix.nonsing_inv_mul _ ((Matrix.isUnit_iff_isUnit_det Y).mp hY)]
  rw [h, ← Matrix.fromBlocks_diagonal]
  simp only [Matrix.fromBlocks_multiply, Matrix.mul_zero, Matrix.zero_mul, add_zero, zero_add]

end Inverse

/-- The whitened Woodbury correction uses the inverse of the Hermitian core.
The reciprocal of the Gram root is needed only on the support of the update. -/
theorem Structax.Closure.solve_whitened_update {𝕜 n r : Type*} [Field 𝕜] [StarRing 𝕜]
    [Fintype n] [DecidableEq n] [Fintype r] [DecidableEq r]
    (A : Matrix n n 𝕜) (U : Matrix n r 𝕜) (C H P : Matrix r r 𝕜)
    (hA : IsUnit A.det) (hH : H * H = Uᴴ * A⁻¹ * U) (hP : H * P * Uᴴ = Uᴴ)
    (hK : IsUnit (1 + H * C * H).det) :
    let K := 1 + H * C * H
    (A + U * C * Uᴴ)⁻¹ = A⁻¹ - A⁻¹ * U * C * H * K⁻¹ * P * Uᴴ * A⁻¹ := by
  let K := 1 + H * C * H
  let B := A + U * C * Uᴴ
  change B⁻¹ = A⁻¹ - A⁻¹ * U * C * H * K⁻¹ * P * Uᴴ * A⁻¹
  apply Matrix.inv_eq_right_inv
  have hAA := Matrix.mul_nonsing_inv A hA
  have hKK := Matrix.mul_nonsing_inv K hK
  have hbase : B * A⁻¹ = 1 + U * C * Uᴴ * A⁻¹ := by
    dsimp only [B]
    rw [Matrix.add_mul, hAA]
  have hpush : B * (A⁻¹ * U * C * H) = U * C * H * K := by
    calc
      _ = (B * A⁻¹) * U * C * H := by simp only [Matrix.mul_assoc]
      _ = U * C * H + U * C * (Uᴴ * A⁻¹ * U) * C * H := by
        simp only [hbase, Matrix.add_mul, Matrix.one_mul, Matrix.mul_assoc]
      _ = U * C * H * K := by
        simp only [K, ← hH, Matrix.mul_add, Matrix.mul_one, Matrix.mul_assoc]
  have hcorrection :
      B * (A⁻¹ * U * C * H * K⁻¹ * P * Uᴴ * A⁻¹) = U * C * Uᴴ * A⁻¹ := by
    calc
      _ = (B * (A⁻¹ * U * C * H)) * K⁻¹ * P * Uᴴ * A⁻¹ := by
        simp only [Matrix.mul_assoc]
      _ = U * C * H * (K * K⁻¹) * P * Uᴴ * A⁻¹ := by
        rw [hpush]
        simp only [Matrix.mul_assoc]
      _ = U * C * Uᴴ * A⁻¹ := by
        rw [hKK, Matrix.mul_one]
        simpa only [Matrix.mul_assoc] using congrArg (fun X ↦ U * C * X * A⁻¹) hP
  rw [Matrix.mul_sub, hbase, hcorrection, add_sub_cancel_right]

section BasicQueries

variable {𝕜 m n p ι : Type*} [RCLike 𝕜]

/-- A leaf action contracts its stored entries with the input. -/
theorem Structax.Closure.apply_leaf [Fintype n] (A : Matrix m n 𝕜) (x : n → 𝕜) :
    A *ᵥ x = fun i ↦ ∑ j, A i j * x j := rfl

/-- Application distributes over a finite weighted sum. -/
theorem Structax.Closure.add_mulVec [Fintype n]
    (s : Finset ι) (w : ι → 𝕜) (A : ι → Matrix m n 𝕜) (x : n → 𝕜) :
    (∑ i ∈ s, w i • A i) *ᵥ x = ∑ i ∈ s, w i • (A i *ᵥ x) := by
  simp only [Matrix.sum_mulVec, Matrix.smul_mulVec]

/-- A product acts by applying the right factor first. -/
theorem Structax.Closure.mul_mulVec [Fintype n] [Fintype p]
    (A : Matrix m n 𝕜) (B : Matrix n p 𝕜) (x : p → 𝕜) :
    (A * B) *ᵥ x = A *ᵥ (B *ᵥ x) := (Matrix.mulVec_mulVec x A B).symm

/-- The four dense storage orientations read the corresponding stored entries. -/
theorem Structax.Closure.matrix_from_dense (A : Matrix m n 𝕜) (i : m) (j : n) :
    (Matrix.of (fun a b ↦ A a b)) i j = A i j ∧ Aᵀ j i = A i j ∧
    Aᴴ j i = star (A i j) ∧ (Aᴴ)ᵀ i j = star (A i j) :=
  ⟨rfl, rfl, rfl, rfl⟩

omit [RCLike 𝕜] in
/-- A diagonal query reads entries at paired rows and columns. This includes
offset diagonals and rectangular storage. -/
theorem Structax.Closure.diagonal_stored (A : Matrix m n 𝕜)
    (row : ι → m) (col : ι → n) :
    (A.submatrix row col).diag = fun i ↦ A (row i) (col i) := rfl

/-- For a quadratic form the left contraction uses the conjugate of the input. -/
theorem Structax.Closure.quad_from_apply [Fintype n] (A : Matrix n n 𝕜) (b : n → 𝕜) :
    (star b ᵥ* A) ⬝ᵥ b = ∑ i, star (b i) * (A *ᵥ b) i := by
  rw [← Matrix.dotProduct_mulVec]
  rfl

/-- An invertible diagonal solves by dividing each coordinate by its pivot. -/
theorem Structax.Closure.inv_diagonal [Fintype n] [DecidableEq n]
    (d : n → 𝕜) (hd : ∀ i, d i ≠ 0) (b : n → 𝕜) :
    (Matrix.diagonal d)⁻¹ *ᵥ b = fun i ↦ b i / d i := by
  have hi : (Matrix.diagonal d)⁻¹ = Matrix.diagonal (fun i ↦ (d i)⁻¹) := by
    apply Matrix.inv_eq_left_inv
    rw [Matrix.diagonal_mul_diagonal, ← Matrix.diagonal_one]
    congr 1
    funext i
    exact inv_mul_cancel₀ (hd i)
  rw [hi]
  ext i
  simp [Matrix.mulVec_diagonal, div_eq_mul_inv, mul_comm]

omit [RCLike 𝕜] in
/-- Every query is invariant under replacing its matrix by an equal form. -/
theorem Structax.Closure.through_a_form {V : Type*}
    (query : Matrix m n 𝕜 → V) {A B : Matrix m n 𝕜} (h : A = B) :
    query A = query B := congrArg query h

omit [RCLike 𝕜] in
/-- An operator inherits a factorization found through an equal intermediate form. -/
theorem Structax.Closure.factor_through_form {A B F : Matrix m n 𝕜}
    (hForm : A = B) (hFactor : B = F) : A = F :=
  hForm.trans hFactor

/-- Trace is the sum of the diagonal entries. -/
theorem Structax.Closure.trace_from_diagonal [Fintype n] (A : Matrix n n 𝕜) :
    A.trace = ∑ i, A.diag i := rfl

/-- The permutation inverse is its adjoint, so solving scatters by that adjoint. -/
theorem Structax.Closure.solve_permutation [Fintype n] [DecidableEq n]
    (σ : Equiv.Perm n) (b : n → 𝕜) :
    (σ.permMatrix 𝕜)⁻¹ *ᵥ b = (σ.permMatrix 𝕜)ᴴ *ᵥ b := by
  congr 1
  apply Matrix.inv_eq_left_inv
  rw [Matrix.conjTranspose_permMatrix, ← Matrix.permMatrix_mul, mul_inv_cancel,
    Matrix.permMatrix_one]

/-- Permuting both matrix axes permutes the main diagonal by the same action. -/
theorem Structax.Closure.diagonal_permutation_conjugate [Fintype n] [DecidableEq n]
    (σ : Equiv.Perm n) (A : Matrix n n 𝕜) :
    (σ.permMatrix 𝕜 * A * (σ.permMatrix 𝕜)ᴴ).diag =
      σ.permMatrix 𝕜 *ᵥ A.diag := by
  funext i
  simp [Matrix.diag, Matrix.mulVec, dotProduct, Matrix.mul_apply,
    ite_mul, mul_ite, eq_comm, Equiv.eq_symm_apply]

/-- Determinants multiply; the phase multiplies and the finite log-magnitude adds. -/
theorem Structax.Closure.det_mul [Fintype n] [DecidableEq n]
    (A B : Matrix n n 𝕜) (hA : A.det ≠ 0) (hB : B.det ≠ 0) :
    (A * B).det = A.det * B.det ∧
    (A * B).det / (‖(A * B).det‖ : 𝕜) =
      (A.det / (‖A.det‖ : 𝕜)) * (B.det / (‖B.det‖ : 𝕜)) ∧
    Real.log ‖(A * B).det‖ = Real.log ‖A.det‖ + Real.log ‖B.det‖ := by
  refine ⟨Matrix.det_mul A B, ?_, ?_⟩
  · rw [Matrix.det_mul, norm_mul, RCLike.ofReal_mul, div_mul_div_comm]
  · rw [Matrix.det_mul, norm_mul, Real.log_mul (norm_ne_zero_iff.mpr hA)
      (norm_ne_zero_iff.mpr hB)]

/-- A triangular determinant is its pivot product, and a permutation determinant is its sign. -/
theorem Structax.Closure.slogdet_leaf [Fintype n] [LinearOrder n]
    (A : Matrix n n 𝕜) (d : n → 𝕜) (σ : Equiv.Perm n)
    (h : A.IsUpperTriangular ∨ A.IsLowerTriangular) :
    A.det = ∏ i, A i i ∧ (Matrix.diagonal d).det = ∏ i, d i ∧
      (σ.permMatrix 𝕜).det = (Equiv.Perm.sign σ : 𝕜) ∧ (1 : Matrix n n 𝕜).det = 1 := by
  exact ⟨h.elim Matrix.det_of_isUpperTriangular (Matrix.det_of_isLowerTriangular A),
    Matrix.det_diagonal, Matrix.det_permutation σ, Matrix.det_one⟩

end BasicQueries

/-- Substitution on a lower triangular matrix with nonzero pivots solves its
inverse action. Only the already computed coordinates enter each row. -/
theorem Structax.Closure.solve_triangular {𝕜 n : Type*} [RCLike 𝕜]
    [Fintype n] [LinearOrder n] (T : Matrix n n 𝕜) (b x : n → 𝕜)
    (hT : T.IsLowerTriangular) (hd : ∀ i, T i i ≠ 0)
    (hx : ∀ i, x i = (b i - ∑ j ∈ Finset.univ.filter (· < i), T i j * x j) / T i i) :
    T⁻¹ *ᵥ b = x := by
  have he : T *ᵥ x = b := by
    ext i
    have hi := (eq_div_iff (hd i)).mp (hx i)
    have hs : ∑ j, T i j * x j = T i i * x i +
        ∑ j ∈ Finset.univ.filter (· < i), T i j * x j := by
      rw [← Finset.sum_filter_add_sum_filter_not (s := Finset.univ) (p := (· < i))]
      have hr : ∑ j ∈ Finset.univ.filter (fun j ↦ ¬j < i), T i j * x j = T i i * x i := by
        apply Finset.sum_eq_single i
        · intro j hj hji
          have hij : i < j := lt_of_le_of_ne (le_of_not_gt (Finset.mem_filter.mp hj).2) hji.symm
          rw [hT hij, zero_mul]
        · simp
      rw [hr, add_comm]
    change ∑ j, T i j * x j = b i
    rw [hs]
    linear_combination hi
  have hu : IsUnit T.det := by
    rw [Matrix.det_of_isLowerTriangular T hT]
    exact isUnit_iff_ne_zero.mpr (Finset.prod_ne_zero_iff.mpr fun i _ ↦ hd i)
  rw [← he, Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul T hu, Matrix.one_mulVec]

section WaveOne
variable {R m n r s : Type*} [Field R] [Fintype n] [DecidableEq n]

/-- All entries of a diagonal inverse are reciprocal diagonal entries. -/
theorem Structax.Closure.diagonal_inverse_diagonal (d : n → R) (hd : ∀ i, d i ≠ 0) :
    (Matrix.diagonal d)⁻¹ = Matrix.diagonal (fun i ↦ (d i)⁻¹) := by
  apply Matrix.inv_eq_left_inv
  rw [Matrix.diagonal_mul_diagonal, ← Matrix.diagonal_one]
  congr 1
  funext i
  exact inv_mul_cancel₀ (hd i)

/-- Diagonal factors on either side scale only the corresponding diagonal entry. -/
theorem Structax.Closure.diagonal_outer [Fintype m] [DecidableEq m]
    (d : m → R) (e : n → R) (A : Matrix m n R) :
    Matrix.diagonal d * A * Matrix.diagonal e = Matrix.of (fun i j ↦ d i * e j * A i j) := by
  ext i j
  simp [Matrix.mul_diagonal, Matrix.diagonal_mul, mul_comm, mul_left_comm]

omit [Fintype n] [DecidableEq n] in
/-- The diagonal contracts over the inner dimension, even when it is much narrower. -/
theorem Structax.Closure.diagonal_thin_product [Fintype r]
    (U : Matrix n r R) (V : Matrix r n R) :
    (U * V).diag = fun i ↦ ∑ k, U i k * V k i := rfl

/-- Trace in any invertible eigenbasis is the sum of the eigenvalues. -/
theorem Structax.Closure.trace_from_eigen (X : Matrix n n R) (d : n → R)
    (hX : IsUnit X.det) :
    (X * Matrix.diagonal d * X⁻¹).trace = ∑ i, d i := by
  rw [Matrix.trace_mul_cycle, Matrix.nonsing_inv_mul X hX, Matrix.one_mul,
    Matrix.trace_diagonal]

/-- A nonzero scalar multiple has the same inverse factor, scaled reciprocally. -/
theorem Structax.Closure.solve_weighted (A : Matrix n n R) (w : R)
    (hw : w ≠ 0) (hA : IsUnit A.det) : (w • A)⁻¹ = w⁻¹ • A⁻¹ := by
  apply Matrix.inv_eq_left_inv
  simp [smul_smul, Matrix.nonsing_inv_mul A hA, hw]

/-- A low-rank Hadamard multiplier is a sum of left and right diagonal scalings. -/
theorem Structax.Closure.apply_hadamard_lowrank [Fintype r]
    (A : Matrix n n R) (U : Matrix n r R) (V : Matrix r n R) :
    A ⊙ (U * V) = ∑ k, Matrix.diagonal (fun i ↦ U i k) * A *
      Matrix.diagonal (fun j ↦ V k j) := by
  ext i j
  simp only [Matrix.hadamard_apply, Matrix.sum_apply, Matrix.mul_diagonal, Matrix.diagonal_mul]
  simp only [Matrix.mul_apply, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro k hk
  ring

omit [Fintype n] [DecidableEq n] in
/-- The row tensor product of low-rank generators multiplies ranks, not matrix sizes. -/
theorem Structax.Closure.hadamard_lowrank [Fintype r] [Fintype s]
    (U : Matrix n r R) (V : Matrix r m R) (P : Matrix n s R) (Q : Matrix s m R) :
    (U * V) ⊙ (P * Q) =
      (Matrix.of fun i (k : r × s) ↦ U i k.1 * P i k.2) *
      (Matrix.of fun (k : r × s) j ↦ V k.1 j * Q k.2 j) := by
  ext i j
  simp only [Matrix.hadamard_apply, Matrix.mul_apply, Matrix.of_apply,
    Fintype.sum_prod_type, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro k hk
  apply Finset.sum_congr rfl
  intro l hl
  ring

end WaveOne

/-- The diagonal of an inverse triangle is the reciprocal pivot diagonal. -/
theorem Structax.Closure.diagonal_inverse_triangular {R n : Type*} [Field R]
    [Fintype n] [LinearOrder n] (T : Matrix n n R) [Invertible T]
    (hT : T.IsUpperTriangular) : T⁻¹.diag = fun i ↦ (T i i)⁻¹ := by
  have hi : T⁻¹.IsUpperTriangular := Matrix.blockTriangular_inv_of_blockTriangular hT
  have hmul := Matrix.mul_nonsing_inv T (Matrix.isUnit_det_of_invertible T)
  funext i
  have hentry := congrArg (fun A : Matrix n n R ↦ A i i) hmul
  have hs : (T * T⁻¹) i i = T i i * T⁻¹ i i := by
    rw [Matrix.mul_apply]
    apply Finset.sum_eq_single i
    · intro j _ hji
      rcases lt_or_gt_of_ne hji with h | h
      · rw [hT h, zero_mul]
      · rw [hi h, mul_zero]
    · simp
  rw [hs, Matrix.one_apply_eq] at hentry
  exact (eq_inv_of_mul_eq_one_right hentry)

/-- Positive scaling adds the scalar log determinant. -/
theorem Structax.Closure.logdet_weighted {n : Type*} [Fintype n] [DecidableEq n]
    (A : Matrix n n ℝ) (w : ℝ) (hw : 0 < w) (hA : A.det ≠ 0) :
    Real.log |(w • A).det| = Fintype.card n * Real.log w + Real.log |A.det| := by
  rw [Matrix.det_smul, abs_mul, abs_pow, abs_of_pos hw,
    Real.log_mul (pow_ne_zero _ hw.ne') (abs_ne_zero.mpr hA), Real.log_pow]

/-- On a real Hermitian spectrum, log det exp is the real trace. -/
theorem Structax.Closure.logdet_exp {n : Type*} [Fintype n] [DecidableEq n]
    (d : n → ℝ) : Real.log (Matrix.diagonal (fun i ↦ Real.exp (d i))).det =
      (Matrix.diagonal d).trace := by
  rw [Matrix.det_diagonal, Real.log_prod (fun i _ ↦ (Real.exp_pos (d i)).ne'),
    Matrix.trace_diagonal]
  simp

/-- Real powers multiply the sum of logarithms on a positive spectrum. -/
theorem Structax.Closure.logdet_power {n : Type*} [Fintype n]
    (d : n → ℝ) (p : ℝ) (hd : ∀ i, 0 < d i) :
    ∑ i, Real.log (d i ^ p) = p * ∑ i, Real.log (d i) := by
  simp_rw [Real.log_rpow (hd _), Finset.mul_sum]

/-- Integer powers raise the determinant, with inverses for negative powers. -/
theorem Structax.Closure.slogdet_power {R n : Type*} [Field R] [Fintype n]
    [DecidableEq n] (A : Matrix n n R) (p : ℕ) :
    (A ^ p).det = A.det ^ p ∧ ((A⁻¹) ^ p).det = (A.det)⁻¹ ^ p := by
  simp [Matrix.det_pow, Matrix.det_nonsing_inv]

/-- The determinant identity for inverse sums gives their logarithmic magnitude. -/
theorem Structax.Closure.logdet_sum_of_inverses {R n : Type*} [RCLike R]
    [Fintype n] [DecidableEq n] (A B : Matrix n n R) (u v : R)
    (hA : IsUnit A.det) (hB : IsUnit B.det) (hM : (u • B + v • A).det ≠ 0) :
    Real.log ‖(u • A⁻¹ + v • B⁻¹).det‖ =
      Real.log ‖(u • B + v • A).det‖ - Real.log ‖A.det‖ - Real.log ‖B.det‖ := by
  rw [Structax.Algebra.sum_of_inverses A B u v hA hB]
  have ha : ‖A.det‖ ≠ 0 := norm_ne_zero_iff.mpr (isUnit_iff_ne_zero.mp hA)
  have hb : ‖B.det‖ ≠ 0 := norm_ne_zero_iff.mpr (isUnit_iff_ne_zero.mp hB)
  have hm : ‖(u • B + v • A).det‖ ≠ 0 := norm_ne_zero_iff.mpr hM
  simp only [Matrix.det_mul, Matrix.det_nonsing_inv, Ring.inverse_eq_inv, norm_mul, norm_inv,
    Real.log_mul (mul_ne_zero (inv_ne_zero ha) hm) (inv_ne_zero hb),
    Real.log_mul (inv_ne_zero ha) hm, Real.log_inv]
  ring

/-- A diagonal Hadamard operand keeps only the corresponding diagonal entries. -/
theorem Structax.Closure.apply_hadamard_diagonal {R n : Type*} [Semiring R]
    [DecidableEq n] (d : n → R) (A : Matrix n n R) :
    Matrix.diagonal d ⊙ A = Matrix.diagonal (fun i ↦ d i * A i i) := by
  ext i j
  by_cases h : i = j
  · subst j
    simp
  · simp [Matrix.hadamard_apply, Matrix.diagonal_apply_ne _ h]
