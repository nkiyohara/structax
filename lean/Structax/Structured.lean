module

public import Mathlib.LinearAlgebra.Matrix.Block
public import Mathlib.Analysis.Fourier.ZMod
public import Mathlib.LinearAlgebra.Matrix.Circulant
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
public import Mathlib.LinearAlgebra.Matrix.Permutation
public import Mathlib.LinearAlgebra.Matrix.SchurComplement
public import Structax.Dense

public section

/-! # Selections, structured storage, and block queries -/

open scoped Matrix ComplexOrder

/-- Diagonal storage is indexed by column minus row. An absent band is zero.
For Toeplitz and circulant storage the entry is independent of the row; a
transpose reverses the offset and reads the original row coordinate. -/
theorem Structax.Structured.stored_diagonal {R : Type*} [Zero R] [Star R]
    (band : ℤ → Option (ℤ → R)) (i k : ℤ) :
    let A : Matrix ℤ ℤ R := Matrix.of fun i j ↦ ((band (j - i)).map (· i)).getD 0
    A i (i + k) = ((band k).map (· i)).getD 0 ∧
    Aᵀ i (i + k) = ((band (-k)).map (· (i + k))).getD 0 ∧
    A.map star i (i + k) = star (((band k).map (· i)).getD 0) ∧
    Aᴴ i (i + k) = star (((band (-k)).map (· (i + k))).getD 0) := by
  have h₁ : i + k - i = k := by omega
  have h₂ : i - (i + k) = -k := by omega
  simp [Matrix.transpose_apply, Matrix.conjTranspose_apply, h₁, h₂]

/-- The matrix which gathers the entries indexed by `f`, including repeated picks. -/
@[expose] def Structax.selectionMatrix {R k n : Type*} [Zero R] [One R] [DecidableEq n]
    (f : k → n) : Matrix k n R :=
  Matrix.of fun i j ↦ if f i = j then 1 else 0

/-- The selection transpose scatters the diagonal weights, summing repeated picks. -/
theorem Structax.Structured.select_contraction {R k n : Type*} [Semiring R]
    [Fintype k] [DecidableEq k] [DecidableEq n] (f : k → n) (d : k → R) :
    (Structax.selectionMatrix f)ᵀ * Matrix.diagonal d * Structax.selectionMatrix f =
      Matrix.diagonal (fun j ↦ ∑ i, if f i = j then d i else 0) := by
  ext j l
  by_cases h : j = l
  · subst l
    rw [Matrix.mul_apply, Matrix.diagonal_apply_eq]
    simp only [Matrix.mul_diagonal, Matrix.transpose_apply, Structax.selectionMatrix,
      Matrix.of_apply]
    congr with i
    by_cases hi : f i = j <;> simp [hi]
  · rw [Matrix.diagonal_apply_ne _ h, Matrix.mul_apply]
    refine Finset.sum_eq_zero fun i _ ↦ ?_
    simp only [Matrix.mul_diagonal, Matrix.transpose_apply, Structax.selectionMatrix,
      Matrix.of_apply]
    by_cases hji : f i = j
    · simp [hji, h]
    · simp [hji]

/-- Apply the selection contraction between rectangular outer factors by scattering once. -/
theorem Structax.Structured.apply_selection_contraction {R k n m p : Type*} [Semiring R]
    [Fintype k] [DecidableEq k] [Fintype n] [DecidableEq n] [Fintype p]
    (f : k → n) (d : k → R) (A : Matrix m n R) (B : Matrix n p R) (x : p → R) :
    (A * ((Structax.selectionMatrix f : Matrix k n R)ᵀ * Matrix.diagonal d *
        Structax.selectionMatrix f) * B) *ᵥ x =
      A *ᵥ (fun j ↦ (∑ i, if f i = j then d i else 0) * (B *ᵥ x) j) := by
  rw [Structax.Structured.select_contraction]
  simp only [← Matrix.mulVec_mulVec]
  congr 1
  funext j
  rw [Matrix.mulVec_diagonal]

/-- A fixed coordinate map reads entries from the weighted sum of the storage arrays. -/
theorem Structax.Structured.combine_terms {R m n k ι : Type*} [Semiring R]
    (s : Finset ι) (w : ι → R) (data : ι → k → R) (entry : m → n → Option k) :
    (∑ t ∈ s, w t • Matrix.of (fun i j ↦ ((entry i j).map (data t)).getD 0)) =
      Matrix.of (fun i j ↦ ((entry i j).map (fun k ↦ ∑ t ∈ s, w t * data t k)).getD 0) := by
  ext i j
  cases h : entry i j <;> simp [h, Matrix.sum_apply]

/-- A weighted sum assembled entry by entry can inherit any form of that matrix. -/
theorem Structax.Structured.through_combined_leaf {R m n k ι : Type*} [Semiring R]
    (s : Finset ι) (w : ι → R) (data : ι → k → R) (entry : m → n → Option k)
    (form : Matrix m n R)
    (h : form =
      Matrix.of (fun i j ↦ ((entry i j).map (fun k ↦ ∑ t ∈ s, w t * data t k)).getD 0)) :
    (∑ t ∈ s, w t • Matrix.of (fun i j ↦ ((entry i j).map (data t)).getD 0)) = form :=
  (Structax.Structured.combine_terms s w data entry).trans h.symm

private lemma mulVec_blockDiagonal {R m n k : Type*} [Semiring R]
    [Fintype n] [Fintype k] [DecidableEq k]
    (A : k → Matrix m n R) (x : n × k → R) :
    Matrix.blockDiagonal A *ᵥ x = fun i ↦ (A i.2 *ᵥ fun j ↦ x (j, i.2)) i.1 := by
  funext i
  simp [Matrix.mulVec, dotProduct, Fintype.sum_prod_type, Matrix.blockDiagonal_apply, ite_mul]

private lemma isometry_blockDiagonal {R m n k : Type*} [Semiring R] [StarRing R]
    [Fintype m] [Fintype k] [DecidableEq n] [DecidableEq k]
    (C : k → Matrix m n R) (h : ∀ i, (C i)ᴴ * C i = 1) :
    (Matrix.blockDiagonal C)ᴴ * Matrix.blockDiagonal C = 1 := by
  rw [Matrix.blockDiagonal_conjTranspose, ← Matrix.blockDiagonal_mul]
  rw [show (fun i ↦ (C i)ᴴ * C i) = 1 from funext h, Matrix.blockDiagonal_one]

private lemma injective_mulVec_blockDiagonal {R m n k : Type*} [Semiring R]
    [Fintype n] [Fintype k] [DecidableEq k]
    (C : k → Matrix m n R) (h : ∀ i, Function.Injective (C i).mulVec) :
    Function.Injective (Matrix.blockDiagonal C).mulVec := by
  intro x y hxy
  rw [mulVec_blockDiagonal, mulVec_blockDiagonal] at hxy
  funext ⟨j, i⟩
  have hi : C i *ᵥ (fun a ↦ x (a, i)) = C i *ᵥ (fun a ↦ y (a, i)) :=
    funext fun a ↦ congrFun hxy (a, i)
  exact congrFun (h i hi) j

/-- A direct sum applies each block independently, reads diagonals blockwise, sums
traces, and multiplies determinants. -/
theorem Structax.Structured.blockwise {R n k : Type*} [CommRing R]
    [Fintype n] [DecidableEq n] [Fintype k] [DecidableEq k]
    (A : k → Matrix n n R) (x : n × k → R) :
    Matrix.blockDiagonal A *ᵥ x = (fun i ↦ (A i.2 *ᵥ fun j ↦ x (j, i.2)) i.1) ∧
      (Matrix.blockDiagonal A).diag = (fun i ↦ (A i.2).diag i.1) ∧
      (Matrix.blockDiagonal A).trace = ∑ i, (A i).trace ∧
      (Matrix.blockDiagonal A).det = ∏ i, (A i).det := by
  refine ⟨mulVec_blockDiagonal A x, ?_, Matrix.trace_blockDiagonal A, Matrix.det_blockDiagonal A⟩
  funext ⟨i, k⟩
  simp

/-- Blocks in a stack preserve the listed square-matrix properties. For
rectangular blocks, column isometry and either full-rank property are preserved. -/
theorem Structax.Structured.stack_property {𝕜 m n k : Type*} [RCLike 𝕜]
    [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n] [Fintype k] [DecidableEq k]
    (A : k → Matrix m n 𝕜) (B : k → Matrix n n 𝕜) :
    let S := Matrix.blockDiagonal A
    let T := Matrix.blockDiagonal B
    ((∀ i, (A i)ᴴ * A i = 1) → Sᴴ * S = 1) ∧
    ((∀ i, Function.Injective (A i).mulVec) → Function.Injective S.mulVec) ∧
    ((∀ i, Function.Injective (A i)ᴴ.mulVec) → Function.Injective Sᴴ.mulVec) ∧
    ((∀ i, (B i).IsHermitian) → T.IsHermitian) ∧
    ((∀ i, (B i).IsSymm) → T.IsSymm) ∧
    ((∀ i, IsStarNormal (B i)) → IsStarNormal T) ∧
    ((∀ i, IsUnit (B i)) → IsUnit T) ∧
    ((∀ i, B i ∈ Matrix.unitaryGroup n 𝕜) → T ∈ Matrix.unitaryGroup (n × k) 𝕜) ∧
    ((∀ i, (B i).PosSemidef) → T.PosSemidef) ∧
    ((∀ i, (B i).PosDef) → T.PosDef) := by
  dsimp only
  have herm (h : ∀ i, (B i).IsHermitian) : (Matrix.blockDiagonal B).IsHermitian := by
    change (Matrix.blockDiagonal B)ᴴ = _
    rw [Matrix.blockDiagonal_conjTranspose, show (fun i ↦ (B i)ᴴ) = B from funext fun i ↦ (h i).eq]
  have quad (x : n × k → 𝕜) :
      star x ⬝ᵥ (Matrix.blockDiagonal B *ᵥ x) =
        ∑ i : k, star (fun j ↦ x (j, i)) ⬝ᵥ (B i *ᵥ fun j ↦ x (j, i)) := by
    rw [mulVec_blockDiagonal]
    simp [dotProduct, Fintype.sum_prod_type_right]
  refine ⟨isometry_blockDiagonal A, injective_mulVec_blockDiagonal A, ?_, herm, ?_, ?_, ?_,
    ?_, ?_, ?_⟩
  · rw [Matrix.blockDiagonal_conjTranspose]
    exact injective_mulVec_blockDiagonal _
  · intro h
    change (Matrix.blockDiagonal B)ᵀ = _
    rw [Matrix.blockDiagonal_transpose, show (fun i ↦ (B i)ᵀ) = B from funext fun i ↦ (h i).eq]
  · intro h
    simp only [isStarNormal_iff, commute_iff_eq, Matrix.star_eq_conjTranspose] at h
    simp only [isStarNormal_iff, commute_iff_eq, Matrix.star_eq_conjTranspose, Matrix.blockDiagonal_conjTranspose,
      ← Matrix.blockDiagonal_mul]
    exact congrArg Matrix.blockDiagonal (funext h)
  · intro h
    rw [(Matrix.blockDiagonal B).isUnit_iff_isUnit_det, Matrix.det_blockDiagonal,
      isUnit_iff_ne_zero, Finset.prod_ne_zero_iff]
    exact fun i _ ↦ isUnit_iff_ne_zero.mp ((B i).isUnit_iff_isUnit_det.mp (h i))
  · intro h
    exact Matrix.mem_unitaryGroup_iff'.mpr
      (isometry_blockDiagonal B fun i ↦ Matrix.mem_unitaryGroup_iff'.mp (h i))
  · intro h
    refine Matrix.PosSemidef.of_dotProduct_mulVec_nonneg (herm fun i ↦ (h i).isHermitian) fun x ↦ ?_
    rw [quad]
    exact Finset.sum_nonneg fun i _ ↦ (h i).dotProduct_mulVec_nonneg _
  · intro h
    refine Matrix.PosDef.of_dotProduct_mulVec_pos (herm fun i ↦ (h i).isHermitian) fun x hx ↦ ?_
    rw [quad]
    have hn : ∃ i : k, (fun j ↦ x (j, i)) ≠ 0 := by
      by_contra! hall
      exact hx (funext fun ⟨j, i⟩ ↦ congrFun (hall i) j)
    obtain ⟨i, hi⟩ := hn
    exact Finset.sum_pos' (fun j _ ↦ (h j).posSemidef.dotProduct_mulVec_nonneg _)
      ⟨i, Finset.mem_univ _, (h i).dotProduct_mulVec_pos hi⟩

/-- For a band on either side of the diagonal, only the main diagonal enters the determinant. -/
theorem Structax.Structured.banded_triangular_det {R n : Type*} [CommRing R]
    [Fintype n] [LinearOrder n] (A : Matrix n n R)
    (h : A.IsUpperTriangular ∨ A.IsLowerTriangular) : A.det = ∏ i, A i i :=
  h.elim Matrix.det_of_isUpperTriangular (Matrix.det_of_isLowerTriangular A)

/-- Solving a triangular factorization consists of the two solves in reverse order. -/
theorem Structax.Structured.banded_lu_solve {R n : Type*} [Field R]
    [Fintype n] [DecidableEq n] (L U : Matrix n n R) (b : n → R) :
    (L * U)⁻¹ *ᵥ b = U⁻¹ *ᵥ (L⁻¹ *ᵥ b) := by
  rw [Matrix.mul_inv_rev, Matrix.mulVec_mulVec]

/-- A product of banded triangular factors has determinant given by their diagonals. -/
theorem Structax.Structured.banded_lu_det {R n : Type*} [CommRing R]
    [Fintype n] [LinearOrder n] (L U : Matrix n n R)
    (hL : L.IsLowerTriangular) (hU : U.IsUpperTriangular) :
    (L * U).det = (∏ i, L i i) * ∏ i, U i i := by
  rw [Matrix.det_mul, Matrix.det_of_isLowerTriangular L hL, Matrix.det_of_isUpperTriangular hU]

/-- A pivoted unit-lower factorization contributes the permutation sign and
the product of upper-triangular pivots. -/
theorem Structax.Structured.pivoted_banded_lu_det {R n : Type*} [CommRing R]
    [Fintype n] [LinearOrder n] (σ : Equiv.Perm n) (L U : Matrix n n R)
    (hL : L.IsLowerTriangular) (hU : U.IsUpperTriangular) (hd : ∀ i, L i i = 1) :
    (σ.permMatrix R * (L * U)).det = (Equiv.Perm.sign σ : R) * ∏ i, U i i := by
  rw [Matrix.det_mul, Matrix.det_permutation, Structax.Structured.banded_lu_det L U hL hU]
  simp [hd]

/-- A blockwise factorization assembles by taking direct sums of the bases and
concatenating the diagonal entries. Taking every entry to be one gives the root form. -/
theorem Structax.Structured.stack_form {R n k : Type*} [CommRing R] [StarRing R]
    [Fintype n] [DecidableEq n] [Fintype k] [DecidableEq k]
    (X Y : k → Matrix n n R) (d : k → n → R) :
    (Matrix.blockDiagonal fun i ↦ X i * Matrix.diagonal (d i) * (Y i)ᴴ) =
      Matrix.blockDiagonal X * Matrix.diagonal (fun j ↦ d j.2 j.1) *
        (Matrix.blockDiagonal Y)ᴴ := by
  rw [← Matrix.blockDiagonal_diagonal, Matrix.blockDiagonal_conjTranspose,
    Matrix.blockDiagonal_mul, Matrix.blockDiagonal_mul]

/-- Cholesky elimination preserves the lower bandwidth of a positive definite matrix. -/
theorem Structax.Structured.banded_cholesky {𝕜 : Type*} [RCLike 𝕜] {n : ℕ}
    (A : Matrix (Fin n) (Fin n) 𝕜) (hA : A.PosDef) (w : ℕ)
    (hband : ∀ i j : Fin n, j.val + w < i.val → A i j = 0) :
    ∃ L : Matrix (Fin n) (Fin n) 𝕜, A = L * Lᴴ ∧ L.IsLowerTriangular ∧
      (∀ i, ∃ r : ℝ, 0 < r ∧ L i i = RCLike.ofReal r) ∧
      ∀ i j : Fin n, j.val + w < i.val → L i j = 0 := by
  obtain ⟨L, h, hL, hd⟩ := Structax.Dense.cholesky A hA
  refine ⟨L, h, hL, hd, ?_⟩
  suffices hs : ∀ j i : Fin n, j.val + w < i.val → L i j = 0 from
    fun i j ↦ hs j i
  intro j
  induction j using WellFoundedLT.induction with
  | ind j ih =>
    intro i hij
    have hv := hband i j hij
    rw [h, Matrix.mul_apply, Finset.sum_eq_single j] at hv
    · obtain ⟨r, hr, he⟩ := hd j
      rw [Matrix.conjTranspose_apply, he, RCLike.star_def, RCLike.conj_ofReal] at hv
      exact (mul_eq_zero.mp hv).resolve_right (by exact_mod_cast hr.ne')
    · intro k _ hkj
      rcases lt_or_gt_of_ne hkj with hk | hk
      · rw [ih k hk i (by change k.val < j.val at hk; omega), zero_mul]
      · have hz : L j k = 0 := hL (show j < k from hk)
        rw [Matrix.conjTranspose_apply, hz, star_zero, mul_zero]
    · simp

/-- In the selected-inverse sweep, the trailing inverse stays fixed. For the new
column `w`, the cross block is `-Zw` and the new diagonal block adds `wᴴZw`.
When `w` is supported in a band, these entries use only the corresponding
submatrix of `Z`. -/
theorem Structax.Structured.selected_inversion {R m n : Type*} [Field R] [StarRing R]
    [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n]
    (D : Matrix m m R) (C : Matrix n m R) (L : Matrix n n R)
    (hD : IsUnit D) (hL : IsUnit L) :
    let B := Matrix.fromBlocks D 0 C L
    let W := C * D⁻¹
    let Z := (L * Lᴴ)⁻¹
    (B * Bᴴ)⁻¹ =
      Matrix.fromBlocks ((Dᴴ)⁻¹ * D⁻¹ + Wᴴ * Z * W) (-(Wᴴ * Z)) (-(Z * W)) Z := by
  dsimp
  rw [Matrix.mul_inv_rev, ← Matrix.conjTranspose_nonsing_inv,
    Matrix.inv_fromBlocks_zero₁₂_of_isUnit_iff D C L (iff_of_true hD hL),
    Matrix.fromBlocks_conjTranspose, Matrix.fromBlocks_multiply]
  simp only [Matrix.conjTranspose_zero, Matrix.conjTranspose_neg, Matrix.conjTranspose_mul,
    Matrix.zero_mul, Matrix.mul_zero, zero_add, Matrix.neg_mul, Matrix.mul_neg, neg_neg,
    Matrix.mul_inv_rev, ← Matrix.conjTranspose_nonsing_inv, Matrix.mul_assoc]

section Fourier

variable (N : ℕ) [NeZero N]

/-- The unitary discrete Fourier transform, with the negative exponent convention. -/
@[expose] noncomputable def Structax.fourierMatrix : Matrix (ZMod N) (ZMod N) ℂ :=
  Matrix.of fun i j ↦ ((√(N : ℝ))⁻¹ : ℝ) • ZMod.stdAddChar (-(i * j))

private lemma char_star (x : ZMod N) : star (ZMod.stdAddChar x) = ZMod.stdAddChar (-x) := by
  rw [ZMod.stdAddChar_apply, ZMod.stdAddChar_apply, AddChar.map_neg_eq_inv,
    Circle.coe_inv_eq_conj]
  rfl

private lemma fourier_adjoint_apply (i j : ZMod N) :
    (Structax.fourierMatrix N)ᴴ i j = ((√(N : ℝ))⁻¹ : ℝ) • ZMod.stdAddChar (j * i) := by
  change star (((√(N : ℝ))⁻¹ : ℝ) • ZMod.stdAddChar (-(j * i))) = _
  rw [star_smul, star_trivial, char_star, neg_neg]

private lemma char_sum (x : ZMod N) :
    ∑ j : ZMod N, ZMod.stdAddChar (x * j) = if x = 0 then (N : ℂ) else 0 := by
  split_ifs with h
  · simp [h, ZMod.card]
  · exact AddChar.sum_eq_zero_of_ne_one (ZMod.isPrimitive_stdAddChar N h)

/-- The normalized Fourier matrix is symmetric and unitary. -/
theorem Structax.Structured.fourier_unitary_symmetric :
    (Structax.fourierMatrix N)ᵀ = Structax.fourierMatrix N ∧
      (Structax.fourierMatrix N)ᴴ * Structax.fourierMatrix N = 1 := by
  constructor
  · ext i j
    simp [Structax.fourierMatrix, mul_comm]
  · ext i j
    have hN : (N : ℝ) ≠ 0 := by exact_mod_cast NeZero.ne N
    let r : ℝ := (√(N : ℝ))⁻¹
    have hr : r * r * (N : ℝ) = 1 := by
      have hs : √(N : ℝ) ≠ 0 := Real.sqrt_ne_zero'.mpr (by positivity)
      dsimp [r]
      rw [← mul_inv, Real.mul_self_sqrt (by positivity)]
      exact inv_mul_cancel₀ hN
    calc
      _ = (r * r) • ∑ k : ZMod N, ZMod.stdAddChar ((i - j) * k) := by
        rw [Finset.smul_sum, Matrix.mul_apply]
        refine Finset.sum_congr rfl fun k _ ↦ ?_
        rw [fourier_adjoint_apply]
        simp only [Structax.fourierMatrix, Matrix.of_apply, Complex.real_smul]
        have hk : (i - j) * k = i * k + -(k * j) := by ring
        rw [hk, AddChar.map_add_eq_mul, Complex.ofReal_mul, mul_comm k i]
        dsimp [r]
        ring
      _ = _ := by
        rw [char_sum, Matrix.one_apply]
        by_cases h : i = j
        · simp only [h, sub_self, ite_true, Complex.real_smul, ← Complex.ofReal_natCast,
            ← Complex.ofReal_mul]
          exact_mod_cast hr
        · simp [h, sub_ne_zero.mpr h]

/-- The Fourier spectrum of the first column diagonalizes a circulant. -/
theorem Structax.Structured.circulant (c : ZMod N → ℂ) :
    Matrix.circulant c = (Structax.fourierMatrix N)ᴴ *
      Matrix.diagonal (ZMod.dft c) * Structax.fourierMatrix N := by
  let F := Structax.fourierMatrix N
  have hF : Fᴴ * F = 1 := (Structax.Structured.fourier_unitary_symmetric N).2
  have h : Matrix.circulant c * Fᴴ = Fᴴ * Matrix.diagonal (ZMod.dft c) := by
    ext i j
    rw [Matrix.mul_diagonal, fourier_adjoint_apply, Matrix.mul_apply]
    simp only [Matrix.circulant_apply, F, fourier_adjoint_apply, ZMod.dft_apply, smul_eq_mul,
      Complex.real_smul, Finset.mul_sum]
    refine Fintype.sum_equiv (Equiv.subLeft i) _ _ fun k ↦ ?_
    have hk : j * k = j * i + -((i - k) * j) := by ring
    rw [Equiv.subLeft_apply, hk, AddChar.map_add_eq_mul]
    ring
  calc
    Matrix.circulant c = (Matrix.circulant c * Fᴴ) * F := by rw [Matrix.mul_assoc, hF, Matrix.mul_one]
    _ = _ := by rw [h]

/-- All circulants of one order, including scalar identities, share the Fourier basis. -/
theorem Structax.Structured.circulant_family {ι : Type*} (c : ι → ZMod N → ℂ)
    (a : ℂ) :
    (∀ t, Matrix.circulant (c t) = (Structax.fourierMatrix N)ᴴ *
      Matrix.diagonal (ZMod.dft (c t)) * Structax.fourierMatrix N) ∧
    a • (1 : Matrix (ZMod N) (ZMod N) ℂ) =
      (Structax.fourierMatrix N)ᴴ * Matrix.diagonal (fun _ ↦ a) * Structax.fourierMatrix N := by
  refine ⟨fun t ↦ Structax.Structured.circulant N (c t), ?_⟩
  have h : Matrix.diagonal (fun _ : ZMod N ↦ a) = a • 1 := by
    ext i j
    by_cases hij : i = j <;> simp [hij]
  rw [h, Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul,
    (Structax.Structured.fourier_unitary_symmetric N).2]

/-- A circulant commutes with its adjoint. -/
theorem Structax.Structured.circulant_normal (c : ZMod N → ℂ) :
    IsStarNormal (Matrix.circulant c) := by
  rw [isStarNormal_iff, Matrix.star_eq_conjTranspose, Matrix.conjTranspose_circulant]
  exact Matrix.circulant_mul_comm _ _

end Fourier

/-- The real Toeplitz matrix stored by its column alone mirrors the column above the diagonal. -/
theorem Structax.Structured.toeplitz_hermitian {n : ℕ} (c : ℕ → ℝ) :
    let A : Matrix (Fin n) (Fin n) ℝ := Matrix.of fun i j ↦ c ((i.val - j.val + (j.val - i.val)))
    A.IsSymm ∧ A.IsHermitian := by
  have h : (Matrix.of fun i j : Fin n ↦ c ((i.val - j.val + (j.val - i.val)))).IsSymm := by
    ext i j
    exact congrArg c (Nat.add_comm _ _)
  exact ⟨h, by simpa [Matrix.IsHermitian, Matrix.IsSymm] using h⟩

section Sine

/-- The angle of a DST-I mode, with zero-based enumeration. -/
@[expose] noncomputable def Structax.sineAngle {n : ℕ} (k : Fin n) : ℝ :=
  ((k.val : ℝ) + 1) * Real.pi / ((n : ℝ) + 1)

open Structax (sineAngle)

/-- The orthonormal discrete sine transform of type I. -/
@[expose] noncomputable def Structax.sineMatrix (n : ℕ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun i k ↦ √(2 / ((n : ℝ) + 1)) * Real.sin ((((i.val + 1 : ℕ) : ℝ)) * sineAngle k)

/-- A symmetric tridiagonal Toeplitz matrix with diagonal `a` and off-diagonal `b`. -/
@[expose] def Structax.tridiagonalToeplitz (n : ℕ) (a b : ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun i j ↦ (if i = j then a else 0) +
    (if j.val + 1 = i.val then b else 0) + (if i.val + 1 = j.val then b else 0)

private lemma sine_right_boundary {n : ℕ} (k : Fin n) :
    Real.sin (((n : ℝ) + 1) * sineAngle k) = 0 := by
  have h : ((n : ℝ) + 1) * sineAngle k = ((k.val + 1 : ℕ) : ℝ) * Real.pi := by
    unfold sineAngle
    push_cast
    field_simp
  rw [h, Real.sin_nat_mul_pi]

private lemma sine_eigen {n : ℕ} (a b : ℝ) :
    Structax.tridiagonalToeplitz n a b * Structax.sineMatrix n =
      Structax.sineMatrix n * Matrix.diagonal (fun k ↦ a + 2 * b * Real.cos (sineAngle k)) := by
  ext i k
  let s (j : ℕ) := √(2 / ((n : ℝ) + 1)) * Real.sin ((j : ℝ) * sineAngle k)
  have hleft : (∑ j : Fin n, (if j.val + 1 = i.val then b else 0) * s (j.val + 1)) =
      b * s i.val := by
    by_cases hi : i.val = 0
    · simp [hi, s]
    · let j : Fin n := ⟨i.val - 1, by omega⟩
      have hj : j.val + 1 = i.val := by dsimp [j]; omega
      rw [Finset.sum_eq_single j]
      · simp [hj]
      · intro l _ hl
        have : l.val + 1 ≠ i.val := fun h ↦ hl (Fin.ext (by omega))
        simp [this]
      · simp
  have hright : (∑ j : Fin n, (if i.val + 1 = j.val then b else 0) * s (j.val + 1)) =
      b * s (i.val + 2) := by
    by_cases hi : i.val + 1 < n
    · let j : Fin n := ⟨i.val + 1, hi⟩
      rw [Finset.sum_eq_single j]
      · simp [j]
      · intro l _ hl
        have : i.val + 1 ≠ l.val := fun h ↦ hl (Fin.ext h.symm)
        simp [this]
      · simp
    · have hj (j : Fin n) : i.val + 1 ≠ j.val := by omega
      have hk : i.val + 2 = n + 1 := by omega
      simp [hj, hk, s, sine_right_boundary]
  have hdiag : (∑ j : Fin n, (if i = j then a else 0) * s (j.val + 1)) =
      a * s (i.val + 1) := by simp [ite_mul]
  rw [Matrix.mul_diagonal, Matrix.mul_apply]
  change (∑ j : Fin n, ((if i = j then a else 0) + (if j.val + 1 = i.val then b else 0) +
      (if i.val + 1 = j.val then b else 0)) * s (j.val + 1)) =
        s (i.val + 1) * (a + 2 * b * Real.cos (sineAngle k))
  simp only [add_mul, Finset.sum_add_distrib, hdiag, hleft, hright]
  let x := ((i.val : ℝ) + 1) * sineAngle k
  let θ := sineAngle k
  have hx : (i.val : ℝ) * sineAngle k = x - θ := by dsimp [x, θ]; ring
  have hy : ((i.val : ℝ) + 2) * sineAngle k = x + θ := by dsimp [x, θ]; ring
  simp only [s, Nat.cast_add, Nat.cast_one, Nat.cast_ofNat]
  rw [hx, hy, Real.sin_sub, Real.sin_add]
  change _ = √(2 / ((n : ℝ) + 1)) * Real.sin x * (a + 2 * b * Real.cos θ)
  ring

private lemma sine_column_norm {n : ℕ} (k : Fin n) :
    ∑ i : Fin n, Structax.sineMatrix n i k ^ 2 = 1 := by
  let N := n + 1
  let j : ZMod N := (k.val + 1 : ℕ)
  have hj : j ≠ 0 := by
    intro h
    have hv := ZMod.val_natCast_of_lt (show k.val + 1 < N by omega)
    change j.val = k.val + 1 at hv
    rw [h, ZMod.val_zero] at hv
    omega
  have hsum := char_sum N j
  simp only [hj, ite_false] at hsum
  have hcos : (∑ i : Fin N, Real.cos (2 * (i.val : ℝ) * sineAngle k)) = 0 := by
    have h (i : Fin N) :
        ZMod.stdAddChar (j * (ZMod.finEquiv N i)) =
          Complex.exp ((2 * (i.val : ℝ) * sineAngle k : ℝ) * Complex.I) := by
      have hi : ZMod.finEquiv N i = (i.val : ZMod N) := by
        apply ZMod.val_injective N
        rw [ZMod.val_natCast_of_lt i.isLt]
        rfl
      rw [hi]
      change ZMod.stdAddChar (((k.val + 1 : ℕ) : ZMod N) * (i.val : ZMod N)) = _
      rw [← Nat.cast_mul, ← Int.cast_natCast, ZMod.stdAddChar_coe]
      simp only [Nat.cast_add, Nat.cast_one, sineAngle, N,
        Complex.ofReal_mul, Complex.ofReal_div, Complex.ofReal_natCast, Complex.ofReal_add,
        Complex.ofReal_one, Complex.ofReal_ofNat]
      congr 1
      push_cast
      ring
    calc
      _ = (∑ i : Fin N, ZMod.stdAddChar (j * (ZMod.finEquiv N i))).re := by
        rw [Complex.re_sum]
        exact Finset.sum_congr rfl fun i _ ↦ by
          rw [h, Complex.exp_ofReal_mul_I_re]
      _ = 0 := by
        change (∑ i : Fin N, ZMod.stdAddChar (j * (ZMod.finEquiv N).toEquiv i)).re = 0
        rw [(ZMod.finEquiv N).toEquiv.sum_comp (fun x ↦ ZMod.stdAddChar (j * x)), hsum,
          Complex.zero_re]
  have hsin : ∑ i : Fin n, Real.sin (((i.val : ℝ) + 1) * sineAngle k) ^ 2 =
      ((n : ℝ) + 1) / 2 := by
    have hc := hcos
    rw [Fin.sum_univ_succ] at hc
    simp only [Fin.val_zero, Nat.cast_zero, mul_zero, zero_mul, Real.cos_zero,
      Fin.val_succ, Nat.cast_add, Nat.cast_one] at hc
    have hc' : (∑ i : Fin n, Real.cos (2 * (((i.val : ℝ) + 1) * sineAngle k))) = -1 := by
      have he : (∑ i : Fin n, Real.cos (2 * (((i.val : ℝ) + 1) * sineAngle k))) =
          ∑ i : Fin n, Real.cos (2 * ((i.val : ℝ) + 1) * sineAngle k) := by
        refine Finset.sum_congr rfl fun i _ ↦ congrArg Real.cos (by ring)
      rw [he]
      linarith
    simp_rw [Real.sin_sq_eq_half_sub]
    rw [Finset.sum_sub_distrib]
    simp_rw [← Finset.sum_div]
    change (∑ _ : Fin n, (1 : ℝ)) / 2 -
      (∑ i : Fin n, Real.cos (2 * (((i.val : ℝ) + 1) * sineAngle k))) / 2 = _
    rw [hc']
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    ring
  simp only [Structax.sineMatrix, Matrix.of_apply, Nat.cast_add, Nat.cast_one,
    mul_pow, ← Finset.mul_sum]
  rw [Real.sq_sqrt (by positivity), hsin]
  field_simp

/-- The normalized DST-I is real, symmetric and orthogonal. -/
theorem Structax.Structured.sine_unitary_symmetric (n : ℕ) :
    (Structax.sineMatrix n)ᵀ = Structax.sineMatrix n ∧
      (Structax.sineMatrix n)ᴴ = Structax.sineMatrix n ∧
      (Structax.sineMatrix n)ᴴ * Structax.sineMatrix n = 1 := by
  let S := Structax.sineMatrix n
  have hs : Sᵀ = S := by
    ext i j
    simp only [S, Matrix.transpose_apply, Structax.sineMatrix, Matrix.of_apply, Nat.cast_add, Nat.cast_one, sineAngle]
    congr 2
    ring
  have hh : Sᴴ = S := by simpa using hs
  refine ⟨hs, hh, ?_⟩
  let A := Structax.tridiagonalToeplitz n 0 1
  let d : Fin n → ℝ := fun k ↦ 0 + 2 * 1 * Real.cos (sineAngle k)
  have ha : Aᵀ = A := by
    ext i j
    simp only [A, Matrix.transpose_apply, Structax.tridiagonalToeplitz, Matrix.of_apply]
    by_cases h : i = j <;> simp [eq_comm, add_comm]
  have he : A * S = S * Matrix.diagonal d := sine_eigen 0 1
  have ht : S * A = Matrix.diagonal d * S := by
    simpa only [Matrix.transpose_mul, ha, hs, Matrix.diagonal_transpose] using
      congrArg Matrix.transpose he
  have hcomm : Matrix.diagonal d * (S * S) = (S * S) * Matrix.diagonal d := by
    rw [← Matrix.mul_assoc, ← ht, Matrix.mul_assoc, he, Matrix.mul_assoc]
  have hd : Function.Injective d := by
    intro i j hij
    have hpos (k : Fin n) : sineAngle k ∈ Set.Icc 0 Real.pi := by
      refine ⟨by dsimp [sineAngle]; positivity, ?_⟩
      rw [sineAngle, div_le_iff₀ (by positivity)]
      have hk : (k.val : ℝ) + 1 ≤ (n : ℝ) + 1 := by exact_mod_cast Nat.succ_le_succ k.isLt.le
      simpa [mul_comm] using mul_le_mul_of_nonneg_right hk Real.pi_pos.le
    have hθ := Real.strictAntiOn_cos.injOn (hpos i) (hpos j)
      (by dsimp [d] at hij; linarith)
    apply Fin.ext
    unfold sineAngle at hθ
    have h := (div_left_inj₀ (show (n : ℝ) + 1 ≠ 0 by positivity)).mp hθ
    have h' := (mul_left_inj' Real.pi_ne_zero).mp h
    exact_mod_cast (add_right_cancel h' : (i.val : ℝ) = (j.val : ℝ))
  rw [hh]
  ext i j
  by_cases hij : i = j
  · subst j
    rw [Matrix.one_apply_eq, Matrix.mul_apply]
    simpa only [← Matrix.transpose_apply S _ i, hs, S, ← pow_two] using sine_column_norm i
  · rw [Matrix.one_apply_ne hij]
    have h := congrFun (congrFun hcomm i) j
    simp only [Matrix.diagonal_mul, Matrix.mul_diagonal] at h
    exact (mul_eq_zero.mp (show (d i - d j) * (S * S) i j = 0 by nlinarith)).resolve_left
      (sub_ne_zero.mpr (fun h ↦ hij (hd h)))

/-- DST-I diagonalizes the symmetric tridiagonal Toeplitz matrix with the
eigenvalue `a + 2 b cos(kπ/(n+1))` at mode `k = 1, …, n`. -/
theorem Structax.Structured.sine (n : ℕ) (a b : ℝ) :
    Structax.tridiagonalToeplitz n a b = Structax.sineMatrix n *
      Matrix.diagonal (fun k ↦ a + 2 * b * Real.cos (sineAngle k)) * (Structax.sineMatrix n)ᴴ := by
  let S := Structax.sineMatrix n
  have ⟨_, hs, hS⟩ := Structax.Structured.sine_unitary_symmetric n
  have h : S * Sᴴ = 1 := by
    change Structax.sineMatrix n * (Structax.sineMatrix n)ᴴ = 1
    simpa only [hs] using hS
  rw [← sine_eigen, Matrix.mul_assoc, h, Matrix.mul_one]

/-- Symmetric tridiagonal Toeplitz matrices and scalar identities share the sine basis. -/
theorem Structax.Structured.sine_family (n : ℕ) (a b : ℝ) (c : ℝ) :
    Structax.tridiagonalToeplitz n a b = Structax.sineMatrix n *
      Matrix.diagonal (fun k ↦ a + 2 * b * Real.cos (sineAngle k)) * (Structax.sineMatrix n)ᴴ ∧
    c • (1 : Matrix (Fin n) (Fin n) ℝ) = Structax.sineMatrix n *
      Matrix.diagonal (fun _ ↦ c) * (Structax.sineMatrix n)ᴴ := by
  refine ⟨Structax.Structured.sine n a b, ?_⟩
  have h : Matrix.diagonal (fun _ : Fin n ↦ c) = c • 1 := by
    ext i j
    by_cases hij : i = j <;> simp [hij]
  have ⟨_, hs, hS⟩ := Structax.Structured.sine_unitary_symmetric n
  rw [h, Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul, hs]
  rw [hs] at hS
  rw [hS]

end Sine

/-- The elimination multiplier does not extend the upper bandwidth past
the union of the original row support and that of the pivot row. With a pivot
at most the lower bandwidth away, that union lies in the enlarged upper band. -/
theorem Structax.Structured.banded_lu {R : Type*} [Ring R]
    (row pivot : ℕ → R) (l : R) (i p lower upper : ℕ) (hp : p ≤ i + lower)
    (hrow : ∀ j, i + upper < j → row j = 0)
    (hpivot : ∀ j, p + upper < j → pivot j = 0) :
    ∀ j, i + lower + upper < j → row j - l * pivot j = 0 := by
  intro j hj
  rw [hrow j (by omega), hpivot j (by omega), mul_zero, sub_zero]

/-- Every diagonal of a flat unitary spectral form is the mean of its spectrum.
Applied to reciprocal eigenvalues, this is the inverse circulant diagonal. -/
theorem Structax.Structured.diagonal_inv_circulant {n : Type*} [Fintype n]
    [DecidableEq n] (U : Matrix n n ℂ) (d : n → ℂ)
    (hU : ∀ i j, U i j * star (U i j) = (Fintype.card n : ℂ)⁻¹) :
    (U * Matrix.diagonal d * Uᴴ).diag = fun _ ↦ (∑ j, d j) / Fintype.card n := by
  funext i
  change (U * Matrix.diagonal d * Uᴴ) i i = _
  rw [Matrix.mul_apply]
  simp only [Matrix.mul_diagonal, Matrix.conjTranspose_apply]
  simp only [mul_right_comm _ (d _) _, hU]
  rw [← Finset.mul_sum]
  simp [div_eq_mul_inv, mul_comm]

/-- Stored bands multiply by summing over their common intermediate coordinate;
out-of-range entries vanish, and their offsets add. -/
theorem Structax.Structured.multiply_banded {R : Type*} [CommSemiring R] {n : ℕ}
    (a b : ℤ → Fin n → R) (s t : Finset ℤ) (i j : Fin n) :
    ((∑ k ∈ s, Matrix.of (fun (i j : Fin n) ↦ if (j : ℤ) - i = k then a k i else 0)) *
      (∑ l ∈ t, Matrix.of (fun (i j : Fin n) ↦ if (j : ℤ) - i = l then b l i else 0))) i j =
      ∑ k ∈ s, ∑ l ∈ t, ∑ m : Fin n,
        if (m : ℤ) - i = k ∧ (j : ℤ) - m = l then a k i * b l m else 0 := by
  simp only [Matrix.sum_mul, Matrix.mul_sum]
  simp only [Matrix.sum_apply, Matrix.mul_apply, Matrix.of_apply]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro k hk
  apply Finset.sum_congr rfl
  intro l hl
  apply Finset.sum_congr rfl
  intro m hm
  split_ifs <;> simp_all
