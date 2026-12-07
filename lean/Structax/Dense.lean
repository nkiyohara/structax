module

public import Mathlib.Analysis.Matrix.Spectrum
public import Mathlib.LinearAlgebra.Matrix.Permutation
public import Mathlib.LinearAlgebra.Matrix.Block
public import Mathlib.Analysis.Matrix.PosDef
public import Mathlib.Analysis.InnerProductSpace.GramSchmidtOrtho
public import Mathlib.LinearAlgebra.Matrix.Hadamard
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse

public section

/-! # Dense matrix factorizations -/

open scoped Matrix ComplexOrder

/-- Whitening with an invertible factor and diagonalizing the Hermitian matrix
gives one congruence basis for both matrices. -/
theorem Structax.Dense.pencil {𝕜 n : Type*} [RCLike 𝕜] [Fintype n] [DecidableEq n]
    (L B : Matrix n n 𝕜) (hL : IsUnit L) (hB : B.IsHermitian) :
    ∃ (Y : Matrix n n 𝕜) (d : n → ℝ), IsUnit Y ∧
      L * Lᴴ = Y * Yᴴ ∧ B = Y * Matrix.diagonal (RCLike.ofReal ∘ d) * Yᴴ := by
  let W := L⁻¹ * B * (L⁻¹)ᴴ
  have hW : W.IsHermitian := by
    change Wᴴ = W
    simp [W, Matrix.conjTranspose_mul, hB.eq, Matrix.mul_assoc]
  let Q : Matrix n n 𝕜 := hW.eigenvectorUnitary
  have hQ : Q * Qᴴ = 1 := Unitary.coe_mul_star_self hW.eigenvectorUnitary
  have hspec : W = Q * Matrix.diagonal (RCLike.ofReal ∘ hW.eigenvalues) * Qᴴ := by
    simpa only [Q, Unitary.conjStarAlgAut_apply, Matrix.star_eq_conjTranspose, Matrix.mul_assoc]
      using hW.spectral_theorem
  refine ⟨L * Q, hW.eigenvalues, hL.mul Unitary.isUnit_coe, ?_, ?_⟩
  · simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc]
    rw [← Matrix.mul_assoc Q Qᴴ, hQ, Matrix.one_mul]
  · have hinv := L.mul_nonsing_inv (L.isUnit_iff_isUnit_det.mp hL)
    calc
      B = L * W * Lᴴ := by
        simp only [W, Matrix.mul_assoc]
        rw [← Matrix.mul_assoc L L⁻¹, hinv, Matrix.one_mul,
          ← Matrix.conjTranspose_mul, hinv, Matrix.conjTranspose_one, Matrix.mul_one]
      _ = L * (Q * Matrix.diagonal (RCLike.ofReal ∘ hW.eigenvalues) * Qᴴ) * Lᴴ :=
        congrArg (fun M ↦ L * M * Lᴴ) hspec
      _ = _ := by simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc]

/-- A Hermitian matrix has a unitary eigenbasis with real eigenvalues. -/
theorem Structax.Dense.eigh {𝕜 n : Type*} [RCLike 𝕜] [Fintype n] [DecidableEq n]
    (A : Matrix n n 𝕜) (hA : A.IsHermitian) :
    ∃ (Q : Matrix n n 𝕜) (d : n → ℝ), Q * Qᴴ = 1 ∧
      A = Q * Matrix.diagonal (RCLike.ofReal ∘ d) * Qᴴ := by
  refine ⟨hA.eigenvectorUnitary, hA.eigenvalues, Unitary.coe_mul_star_self _, ?_⟩
  simpa only [Unitary.conjStarAlgAut_apply, Matrix.star_eq_conjTranspose, Matrix.mul_assoc]
    using hA.spectral_theorem

/-- Forming the Hadamard product multiplies the entries at matching indices. -/
theorem Structax.Dense.hadamard {R m n : Type*} [Mul R] (A B : Matrix m n R) :
    Matrix.hadamard A B = Matrix.of (fun i j ↦ A i j * B i j) := rfl

section Triangular

open InnerProductSpace Submodule

variable {𝕜 m n : Type*} [RCLike 𝕜] [Fintype m] [Fintype n]
  [LinearOrder n] [LocallyFiniteOrderBot n]

/-- A full-column-rank matrix has a thin QR factorization with positive real pivots. -/
theorem Structax.Dense.qr (A : Matrix m n 𝕜) (hA : Function.Injective A.mulVec) :
    ∃ (Q : Matrix m n 𝕜) (R : Matrix n n 𝕜), A = Q * R ∧ Qᴴ * Q = 1 ∧
      R.IsUpperTriangular ∧ (∀ i, ∃ r : ℝ, 0 < r ∧ R i i = RCLike.ofReal r) := by
  let f (i : n) : EuclideanSpace 𝕜 m := WithLp.toLp 2 (A.col i)
  let q := gramSchmidtNormed 𝕜 f
  let Q : Matrix m n 𝕜 := Matrix.of fun i j ↦ q j i
  let R : Matrix n n 𝕜 := Matrix.of fun i j ↦ inner 𝕜 (q i) (f j)
  have hf : LinearIndependent 𝕜 f :=
    (Matrix.mulVec_injective_iff.mp hA).map' (EuclideanSpace.equiv m 𝕜).symm.toLinearMap
      (LinearMap.ker_eq_bot.mpr (EuclideanSpace.equiv m 𝕜).symm.injective)
  have hq : Orthonormal 𝕜 q := gramSchmidtNormed_orthonormal hf
  have horth (i j : n) (h : j < i) : R i j = 0 := by
    change inner 𝕜 ((‖gramSchmidt 𝕜 f i‖ : 𝕜)⁻¹ • gramSchmidt 𝕜 f i) (f j) = 0
    rw [inner_smul_left, gramSchmidt_inv_triangular 𝕜 f h, mul_zero]
  refine ⟨Q, R, ?_, ?_, fun _ _ h ↦ horth _ _ h, ?_⟩
  · ext i j
    have hm : f j ∈ span 𝕜 (Set.range q) := by
      rw [span_gramSchmidtNormed_range, span_gramSchmidt]
      exact subset_span (Set.mem_range_self j)
    rw [mem_span_range_iff_exists_fun] at hm
    obtain ⟨c, hc⟩ := hm
    have hcr (a : n) : c a = R a j :=
      (hq.inner_right_fintype c a).symm.trans (congrArg (inner 𝕜 (q a)) hc)
    rw [Matrix.mul_apply]
    have he := congrArg (EuclideanSpace.projₗ (𝕜 := 𝕜) i) hc
    simp only [map_sum, map_smul, EuclideanSpace.projₗ, PiLp.projₗ_apply, smul_eq_mul,
      hcr, f, Matrix.col_apply] at he
    simpa only [Q, Matrix.of_apply, mul_comm] using he.symm
  · ext i j
    rw [Matrix.one_apply, ← orthonormal_iff_ite.mp hq i j,
      EuclideanSpace.inner_eq_star_dotProduct, dotProduct_comm]
    rfl
  · intro i
    let g := gramSchmidt 𝕜 f i
    have hg : 0 < ‖g‖ := norm_pos_iff.mpr (gramSchmidt_ne_zero i hf)
    have hscale : (‖g‖ : 𝕜) • q i = g :=
      smul_inv_smul₀ (by exact_mod_cast hg.ne') _
    have hdiag : inner 𝕜 (q i) (f i) = inner 𝕜 (q i) g := by
      conv_lhs => rw [gramSchmidt_def'' 𝕜 f i]
      rw [inner_add_right, inner_sum]
      simp only [inner_smul_right]
      rw [Finset.sum_eq_zero, add_zero]
      intro j hj
      have hji := Finset.mem_Iio.mp hj
      change _ * inner 𝕜 ((‖g‖ : 𝕜)⁻¹ • g) (gramSchmidt 𝕜 f j) = 0
      rw [inner_smul_left, gramSchmidt_orthogonal 𝕜 f hji.ne', mul_zero, mul_zero]
    refine ⟨‖g‖, hg, ?_⟩
    change inner 𝕜 (q i) (f i) = (‖g‖ : 𝕜)
    rw [hdiag, ← hscale, inner_smul_right, orthonormal_iff_ite.mp hq i i, ite_eq_left rfl,
      mul_one, hscale]

/-- Applying thin QR to the adjoint gives LQ for a full-row-rank matrix. -/
theorem Structax.Dense.lq (A : Matrix n m 𝕜) (hA : Function.Injective Aᴴ.mulVec) :
    ∃ (L : Matrix n n 𝕜) (Q : Matrix m n 𝕜), A = L * Qᴴ ∧ Qᴴ * Q = 1 ∧
      L.IsLowerTriangular ∧ (∀ i, ∃ r : ℝ, 0 < r ∧ L i i = RCLike.ofReal r) := by
  obtain ⟨Q, R, h, hQ, hR, hd⟩ := Structax.Dense.qr Aᴴ hA
  refine ⟨Rᴴ, Q, ?_, hQ, ?_, ?_⟩
  · simpa only [Matrix.conjTranspose_conjTranspose, Matrix.conjTranspose_mul] using
      congrArg Matrix.conjTranspose h
  · intro i j hij
    have hz : R j i = 0 := hR (show i < j from hij)
    simp [Matrix.conjTranspose_apply, hz]
  · intro i
    obtain ⟨r, hr, hir⟩ := hd i
    exact ⟨r, hr, by simp [Matrix.conjTranspose_apply, hir, RCLike.star_def]⟩

/-- Every positive definite Hermitian matrix has a lower Cholesky factor with
positive real pivots. -/
theorem Structax.Dense.cholesky (A : Matrix n n 𝕜) (hA : A.PosDef) :
    ∃ L : Matrix n n 𝕜, A = L * Lᴴ ∧ L.IsLowerTriangular ∧
      (∀ i, ∃ r : ℝ, 0 < r ∧ L i i = RCLike.ofReal r) := by
  let Q : Matrix n n 𝕜 := hA.isHermitian.eigenvectorUnitary
  let d (i : n) : 𝕜 := RCLike.ofReal (√(hA.isHermitian.eigenvalues i))
  let D := Matrix.diagonal d
  let B := D * Qᴴ
  have hD : Dᴴ = D := by
    rw [Matrix.diagonal_conjTranspose]
    congr 1
    funext i
    simp [d, RCLike.star_def]
  have hB : Bᴴ * B = A := by
    have hdd : D * D = Matrix.diagonal (RCLike.ofReal ∘ hA.isHermitian.eigenvalues) := by
      rw [Matrix.diagonal_mul_diagonal]
      congr 1
      funext i
      simp [d, ← RCLike.ofReal_mul, Real.mul_self_sqrt (hA.eigenvalues_pos i).le]
    rw [Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose, hD]
    simp only [B, Matrix.mul_assoc]
    rw [← Matrix.mul_assoc D D, hdd]
    simpa only [Q, Unitary.conjStarAlgAut_apply, Matrix.star_eq_conjTranspose, Matrix.mul_assoc]
      using hA.isHermitian.spectral_theorem.symm
  have hb : Function.Injective B.mulVec := by
    intro x y hxy
    apply hA.mulVec_injective
    simpa only [← hB, ← Matrix.mulVec_mulVec] using congrArg Bᴴ.mulVec hxy
  obtain ⟨U, R, h, hU, hR, hd⟩ := Structax.Dense.qr B hb
  refine ⟨Rᴴ, ?_, ?_, ?_⟩
  · rw [← hB, h, Matrix.conjTranspose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc Uᴴ U,
      hU, Matrix.one_mul, Matrix.conjTranspose_conjTranspose]
  · intro i j hij
    have hz : R j i = 0 := hR (show i < j from hij)
    simp [Matrix.conjTranspose_apply, hz]
  · intro i
    obtain ⟨r, hr, hir⟩ := hd i
    exact ⟨r, hr, by simp [Matrix.conjTranspose_apply, hir, RCLike.star_def]⟩

end Triangular

section SingularValues

open InnerProductSpace

variable {𝕜 : Type*} [RCLike 𝕜] {m n : ℕ}

private lemma svd_tall (A : Matrix (Fin m) (Fin n) 𝕜) (h : n ≤ m) :
    ∃ (U : Matrix (Fin m) (Fin n) 𝕜) (V : Matrix (Fin n) (Fin n) 𝕜) (s : Fin n → ℝ),
      A = U * Matrix.diagonal (RCLike.ofReal ∘ s) * Vᴴ ∧ Uᴴ * U = 1 ∧ Vᴴ * V = 1 ∧
        (∀ i, 0 ≤ s i) ∧ Antitone s := by
  let hG := Matrix.isHermitian_conjTranspose_mul_self A
  let Q : Matrix (Fin n) (Fin n) 𝕜 := hG.eigenvectorUnitary
  let e₀ : Fin (Fintype.card (Fin n)) ≃ Fin n := Fintype.equivOfCardEq (Fintype.card_fin _)
  let cast : Fin n ≃ Fin (Fintype.card (Fin n)) := finCongr (Fintype.card_fin n).symm
  let e := cast.trans e₀
  let d : Fin n → ℝ := hG.eigenvalues ∘ e
  let s (i : Fin n) := √(d i)
  let V := Q.submatrix id e
  let W := A * V
  have hd₀ : ∀ i, 0 ≤ d i := fun i ↦ Matrix.eigenvalues_conjTranspose_mul_self_nonneg A (e i)
  have hds : Antitone d := by
    intro i j hij
    change hG.eigenvalues₀ (e₀.symm (e₀ (cast j))) ≤ hG.eigenvalues₀ (e₀.symm (e₀ (cast i)))
    simpa only [Equiv.symm_apply_apply] using
      hG.eigenvalues₀_antitone (show cast i ≤ cast j from hij)
  have hdiag : Qᴴ * (Aᴴ * A) * Q = Matrix.diagonal (RCLike.ofReal ∘ hG.eigenvalues) := by
    simpa only [Q, Unitary.conjStarAlgAut_star_apply, Matrix.star_eq_conjTranspose, Matrix.mul_assoc]
      using hG.conjStarAlgAut_star_eigenvectorUnitary
  have hV : Vᴴ * V = 1 := by
    dsimp only [V]
    rw [Matrix.conjTranspose_submatrix]
    change Qᴴ.submatrix e (Equiv.refl _) * Q.submatrix (Equiv.refl _) e = 1
    rw [Matrix.submatrix_mul_equiv,
      show Qᴴ * Q = 1 from Unitary.coe_star_mul_self hG.eigenvectorUnitary,
      Matrix.submatrix_one_equiv]
  have hW : Wᴴ * W = Matrix.diagonal (RCLike.ofReal ∘ d) := by
    have hv : (Qᴴ * (Aᴴ * A) * Q).submatrix e e =
        Vᴴ * (Aᴴ * A) * V := by
      dsimp only [V]
      rw [Matrix.conjTranspose_submatrix]
      change (Qᴴ * (Aᴴ * A) * Q).submatrix e e =
        Qᴴ.submatrix e (Equiv.refl _) * (Aᴴ * A).submatrix (Equiv.refl _) (Equiv.refl _) *
          Q.submatrix (Equiv.refl _) e
      rw [Matrix.submatrix_mul_equiv, Matrix.submatrix_mul_equiv]
    simpa only [W, Matrix.conjTranspose_mul, Matrix.mul_assoc] using
      hv.symm.trans (by rw [hdiag, Matrix.submatrix_diagonal_equiv]; rfl)
  let q (i : Fin n) : EuclideanSpace 𝕜 (Fin m) := WithLp.toLp 2 (W.col i)
  have hinner (i j : Fin n) : inner 𝕜 (q i) (q j) = (Wᴴ * W) i j := by
    rw [EuclideanSpace.inner_eq_star_dotProduct, dotProduct_comm]
    rfl
  have hn (i : Fin n) : ‖q i‖ = s i := by
    have he := hinner i i
    rw [inner_self_eq_norm_sq_to_K, hW, Matrix.diagonal_apply_eq, ← RCLike.ofReal_pow] at he
    change ((‖q i‖ ^ 2 : ℝ) : 𝕜) = (d i : 𝕜) at he
    unfold s
    rw [← RCLike.ofReal_injective he, Real.sqrt_sq (norm_nonneg _)]
  let f (i : Fin m) : EuclideanSpace 𝕜 (Fin m) := if hi : i.val < n then q ⟨i.val, hi⟩ else 0
  have hf : Pairwise fun i j ↦ inner 𝕜 (f i) (f j) = 0 := by
    intro i j hij
    unfold f
    split
    · split
      · rw [hinner, hW, Matrix.diagonal_apply_ne]
        exact fun eq ↦ hij (Fin.ext (congrArg (Fin.val : Fin n → ℕ) eq))
      · exact inner_zero_right _
    · exact inner_zero_left _
  let basis := gramSchmidtOrthonormalBasis (finrank_euclideanSpace (𝕜 := 𝕜) (ι := Fin m)) f
  let U : Matrix (Fin m) (Fin n) 𝕜 := Matrix.of fun i j ↦ basis (Fin.castLE h j) i
  have hU : Uᴴ * U = 1 := by
    ext i j
    rw [Matrix.one_apply]
    have he := orthonormal_iff_ite.mp basis.orthonormal (Fin.castLE h i) (Fin.castLE h j)
    rw [EuclideanSpace.inner_eq_star_dotProduct, dotProduct_comm] at he
    change (star (basis (Fin.castLE h i)).ofLp ⬝ᵥ (basis (Fin.castLE h j)).ofLp) = _
    simpa only [Fin.castLE_inj] using he
  have hfactor : W = U * Matrix.diagonal (RCLike.ofReal ∘ s) := by
    ext i j
    rw [Matrix.mul_diagonal]
    have hfj : f (Fin.castLE h j) = q j := by simp [f, j.isLt]
    have he : (s j : 𝕜) • basis (Fin.castLE h j) = q j := by
      by_cases hz : q j = 0
      · have hs : s j = 0 := by rw [← hn, hz, norm_zero]
        simp [hs, hz]
      · have hne : f (Fin.castLE h j) ≠ 0 := hfj ▸ hz
        dsimp only [basis]
        rw [gramSchmidtOrthonormalBasis_apply_of_orthogonal _ hf hne, hfj, ← hn]
        exact smul_inv_smul₀ (by simpa using hz) _
    have hei := congrArg (EuclideanSpace.projₗ (𝕜 := 𝕜) i) he
    simpa only [EuclideanSpace.projₗ, PiLp.projₗ_apply, map_smul, smul_eq_mul, q,
      Matrix.col_apply, U, Matrix.of_apply, Function.comp_apply, mul_comm] using hei.symm
  have hV' : V * Vᴴ = 1 := mul_eq_one_comm.mp hV
  refine ⟨U, V, s, ?_, hU, hV, fun _ ↦ Real.sqrt_nonneg _, fun _ _ hij ↦ Real.sqrt_le_sqrt (hds hij)⟩
  rw [← hfactor]
  change A = (A * V) * Vᴴ
  rw [Matrix.mul_assoc, hV', Matrix.mul_one]

/-- Every rectangular matrix has a thin singular value decomposition, including
at zero singular values, with nonnegative singular values in decreasing order. -/
theorem Structax.Dense.svd (A : Matrix (Fin m) (Fin n) 𝕜) :
    let k := min m n
    ∃ (U : Matrix (Fin m) (Fin k) 𝕜) (V : Matrix (Fin n) (Fin k) 𝕜) (s : Fin k → ℝ),
      A = U * Matrix.diagonal (RCLike.ofReal ∘ s) * Vᴴ ∧ Uᴴ * U = 1 ∧ Vᴴ * V = 1 ∧
        (∀ i, 0 ≤ s i) ∧ Antitone s := by
  dsimp
  by_cases h : n ≤ m
  · rw [Nat.min_eq_right h]
    exact svd_tall A h
  · have h' : m ≤ n := Nat.le_of_lt (Nat.lt_of_not_ge h)
    rw [Nat.min_eq_left h']
    obtain ⟨V, U, s, hf, hV, hU, hs, hm⟩ := svd_tall Aᴴ h'
    refine ⟨U, V, s, ?_, hU, hV, hs, hm⟩
    have hd : (Matrix.diagonal (RCLike.ofReal ∘ s) : Matrix (Fin m) (Fin m) 𝕜)ᴴ =
        Matrix.diagonal (RCLike.ofReal ∘ s) := by
      rw [Matrix.diagonal_conjTranspose]
      congr 1
      funext i
      simp [RCLike.star_def]
    simpa only [Matrix.conjTranspose_conjTranspose, Matrix.conjTranspose_mul, hd, Matrix.mul_assoc]
      using congrArg Matrix.conjTranspose hf

end SingularValues

/-- Forming columns by applying to coordinate vectors recovers the matrix.
Forming the adjoint first and transposing back recovers the same rectangular matrix. -/
theorem Structax.Dense.form {𝕜 m n : Type*} [RCLike 𝕜]
    [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n] (A : Matrix m n 𝕜) :
    (Matrix.of fun i j ↦ (A *ᵥ Pi.single j 1) i) = A ∧
    (Matrix.of fun i j ↦ (Aᴴ *ᵥ Pi.single j 1) i)ᴴ = A := by
  simp only [Matrix.mulVec_single_one]
  exact ⟨rfl, Matrix.conjTranspose_conjTranspose A⟩

/-- A pivoted elimination step reconstructs `P L U` from the factorization
of its Schur complement. The zero-column branch permits a zero pivot. -/
theorem Structax.Dense.lu {𝕜 n : Type*} [RCLike 𝕜] [Fintype n] [DecidableEq n]
    (A : Matrix (Unit ⊕ n) (Unit ⊕ n) 𝕜) (σ : Equiv.Perm (Unit ⊕ n))
    (a : 𝕜) (b c : n → 𝕜) (D L U : Matrix n n 𝕜)
    (hpivot : a ≠ 0 ∨ c = 0)
    (hrows : σ.permMatrix 𝕜 * A = Matrix.fromBlocks (Matrix.of fun _ _ ↦ a)
      (Matrix.of fun _ j ↦ b j) (Matrix.of fun i _ ↦ c i) D)
    (hschur : L * U = D - Matrix.of (fun i j ↦ c i / a * b j)) :
    A = (σ⁻¹).permMatrix 𝕜 *
      Matrix.fromBlocks (1 : Matrix Unit Unit 𝕜) 0 (Matrix.of fun i _ ↦ c i / a) L *
      Matrix.fromBlocks (Matrix.of fun _ _ ↦ a) (Matrix.of fun _ j ↦ b j) 0 U := by
  have hc (i : n) : c i / a * a = c i := by
    rcases hpivot with ha | hc
    · exact div_mul_cancel₀ _ ha
    · simp [hc]
  have hblock :
      Matrix.fromBlocks (1 : Matrix Unit Unit 𝕜) 0 (Matrix.of fun i _ ↦ c i / a) L *
        Matrix.fromBlocks (Matrix.of fun _ _ ↦ a) (Matrix.of fun _ j ↦ b j) 0 U =
      Matrix.fromBlocks (Matrix.of fun _ _ ↦ a) (Matrix.of fun _ j ↦ b j) (Matrix.of fun i _ ↦ c i) D := by
    rw [Matrix.fromBlocks_multiply]
    simp only [Matrix.one_mul, Matrix.zero_mul, Matrix.mul_zero, add_zero, hschur]
    congr 1
    · ext i j
      simpa [Matrix.mul_apply] using hc i
    · ext i j
      simp [Matrix.mul_apply]
  rw [Matrix.mul_assoc, hblock, ← hrows, ← Matrix.mul_assoc, ← Matrix.permMatrix_mul,
    mul_inv_cancel, Matrix.permMatrix_one, Matrix.one_mul]
