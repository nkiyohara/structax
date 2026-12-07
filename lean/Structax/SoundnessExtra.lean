module

public import Mathlib.LinearAlgebra.Matrix.Gershgorin
public import Mathlib.LinearAlgebra.Matrix.Charpoly.Basic
public import Mathlib.Analysis.Matrix.PosDef
public import Mathlib.Analysis.Normed.Algebra.MatrixExponential

public section

open scoped Matrix ComplexOrder
open Matrix

variable {n m : Type*} [Fintype n] [DecidableEq n] [Fintype m] [DecidableEq m]

/-- Schur similarity preserves the entire characteristic polynomial, including
multiplicities, without assuming a complete basis of eigenvectors. -/
theorem Structax.SoundnessExtra.eigvals_from_schur [LinearOrder n]
    (Q T : Matrix n n ℂ) (hQ : Qᴴ * Q = 1) (hT : T.IsUpperTriangular) :
    (Q * T * Qᴴ).charpoly = ∏ i, (Polynomial.X - Polynomial.C (T i i)) := by
  rw [Matrix.charpoly_mul_comm, ← Matrix.mul_assoc, hQ, Matrix.one_mul,
    Matrix.charpoly_of_isUpperTriangular T hT]

omit [Fintype n] [DecidableEq n] [Fintype m] [DecidableEq m] in
/-- Entrywise component extraction commutes with reading a stored entry. -/
theorem Structax.SoundnessExtra.component_matrix (A : Matrix m n ℂ) (f : ℂ → ℝ) (i : m) (j : n) :
    A.map f i j = f (A i j) := rfl

omit [DecidableEq n] [Fintype m] [DecidableEq m] in
/-- Components of a complex action on a real vector are real matrix actions. -/
theorem Structax.SoundnessExtra.component_apply (A : Matrix m n ℂ) (x : n → ℝ) :
    (A.map Complex.re) *ᵥ x = (fun i ↦ (A *ᵥ (fun j ↦ (x j : ℂ))) i |>.re) ∧
    (A.map Complex.im) *ᵥ x = (fun i ↦ (A *ᵥ (fun j ↦ (x j : ℂ))) i |>.im) := by
  constructor <;> ext i <;> simp [Matrix.mulVec, dotProduct, Complex.mul_re, Complex.mul_im]

omit [DecidableEq n] in
/-- Entrywise additive maps commute with diagonal entries and their trace sum. -/
theorem Structax.SoundnessExtra.component_entries (A : Matrix n n ℂ) (f : ℂ →+ ℝ) :
    (∀ i, A.map f i i = f (A i i)) ∧ (A.map f).trace = f A.trace := by
  constructor
  · intro i; rfl
  · simp [Matrix.trace, map_sum]

omit [Fintype n] in
/-- Both real and imaginary extraction commute with constructing a diagonal. -/
theorem Structax.SoundnessExtra.component_diagonal (d : n → ℂ) (f : ℂ → ℝ) (h : f 0 = 0) :
    (Matrix.diagonal d).map f = Matrix.diagonal (f ∘ d) := by
  ext i j
  by_cases hij : i = j <;> simp [hij, h]

omit [DecidableEq n] [Fintype m] [DecidableEq m] in
/-- The diagonal of a congruence is the columnwise quadratic form. -/
theorem Structax.SoundnessExtra.diagonal_congruence (M : Matrix n n ℂ) (B : Matrix n m ℂ) (j : m) :
    (Bᴴ * M * B) j j = star (B.col j) ⬝ᵥ (M *ᵥ B.col j) := by
  rw [Matrix.mul_assoc]
  simp [Matrix.mul_apply, Matrix.mulVec, dotProduct, Matrix.col,
    Matrix.conjTranspose_apply]

omit [Fintype m] [DecidableEq m] in
/-- A thin inverse congruence needs only the inverse root applied to the thin basis. -/
theorem Structax.SoundnessExtra.congruence_through_root (L : Matrix n n ℂ) (B : Matrix n m ℂ) :
    Bᴴ * (L * Lᴴ)⁻¹ * B = (L⁻¹ * B)ᴴ * (L⁻¹ * B) := by
  simp only [Matrix.mul_inv_rev, Matrix.conjTranspose_mul, Matrix.conjTranspose_nonsing_inv]
  simp only [Matrix.mul_assoc]

omit [Fintype n] [DecidableEq n] in
/-- A real weighted sum preserves skew-adjointness. -/
theorem Structax.SoundnessExtra.skew_sum {ι : Type*} (s : Finset ι) (w : ι → ℝ) (A : ι → Matrix n n ℂ)
    (h : ∀ i ∈ s, (A i)ᴴ = -A i) :
    (∑ i ∈ s, w i • A i)ᴴ = -(∑ i ∈ s, w i • A i) := by
  simp only [Matrix.conjTranspose_sum, Matrix.conjTranspose_smul, star_trivial,
    ← Finset.sum_neg_distrib]
  exact Finset.sum_congr rfl fun i hi ↦ by rw [h i hi, smul_neg]

omit [DecidableEq n] in
/-- Skew-Hermitian maps are normal. -/
lemma Structax.SoundnessExtra.skew_normal (S : Matrix n n ℂ) (h : Sᴴ = -S) : Sᴴ * S = S * Sᴴ := by
  rw [h, neg_mul, mul_neg]

omit [DecidableEq n] [Fintype m] [DecidableEq m] in
/-- Congruence preserves skew-Hermitian structure. -/
theorem Structax.SoundnessExtra.skew_congruence (S : Matrix n n ℂ) (X : Matrix m n ℂ) (h : Sᴴ = -S) :
    (X * S * Xᴴ)ᴴ = -(X * S * Xᴴ) := by
  simp [Matrix.conjTranspose_mul, h, Matrix.mul_assoc]

omit [Fintype n] [DecidableEq n] in
/-- Purely imaginary scaling turns a skew-Hermitian map into a Hermitian map. -/
theorem Structax.SoundnessExtra.imaginary_skew (S : Matrix n n ℂ) (c : ℂ) (hc : star c = -c)
    (h : Sᴴ = -S) : (c • S).IsHermitian := by
  show (c • S)ᴴ = c • S
  simp [Matrix.conjTranspose_smul, hc, h]

/-- Exponentiation maps skew-Hermitian matrices to the unitary group. -/
theorem Structax.SoundnessExtra.exp_skew_unitary (S : Matrix n n ℂ) (h : Sᴴ = -S) :
    (NormedSpace.exp S)ᴴ * NormedSpace.exp S = 1 := by
  rw [← Matrix.exp_conjTranspose, h, ← Matrix.exp_add_of_commute (-S) S (by
    show (-S) * S = S * (-S)
    simp)]
  simp

/-- A real unit shift of a skew-Hermitian matrix is invertible. The opposite
shift follows by applying this theorem to -S. -/
theorem Structax.SoundnessExtra.skew_shift_invertible (S : Matrix n n ℂ) (h : Sᴴ = -S) : IsUnit (1 + S) := by
  have hp : (1 + Sᴴ * S).PosDef := Matrix.PosDef.one.add_posSemidef
    (Matrix.posSemidef_conjTranspose_mul_self S)
  have he : (1 - S) * (1 + S) = 1 + Sᴴ * S := by rw [h]; noncomm_ring
  have hd := hp.isUnit
  rw [← he, Matrix.isUnit_iff_isUnit_det, Matrix.det_mul] at hd
  exact (Matrix.isUnit_iff_isUnit_det _).mpr (isUnit_of_mul_isUnit_right hd)

/-- The Cayley transform of a skew-Hermitian map is unitary. -/
theorem Structax.SoundnessExtra.cayley_unitary (S : Matrix n n ℂ) (h : Sᴴ = -S) :
    ((1 - S)⁻¹ * (1 + S))ᴴ * ((1 - S)⁻¹ * (1 + S)) = 1 := by
  let X := (1 : Matrix n n ℂ) - S
  let Y := (1 : Matrix n n ℂ) + S
  have hx : IsUnit X := by
    simpa [X, sub_eq_add_neg] using Structax.SoundnessExtra.skew_shift_invertible (-S) (by simp [h])
  have hd := (Matrix.isUnit_iff_isUnit_det _).mp hx
  have hc : X * Y = Y * X := by dsimp [X, Y]; noncomm_ring
  have hi : X⁻¹ * Y = Y * X⁻¹ := by
    calc
      X⁻¹ * Y = X⁻¹ * (Y * X) * X⁻¹ := by
        simp only [Matrix.mul_assoc, Matrix.mul_nonsing_inv _ hd, Matrix.mul_one]
      _ = X⁻¹ * (X * Y) * X⁻¹ := by rw [hc]
      _ = Y * X⁻¹ := by
        rw [← Matrix.mul_assoc, Matrix.nonsing_inv_mul _ hd, Matrix.one_mul]
  have hg : Yᴴ * Y = Xᴴ * X := by
    dsimp [X, Y]
    simp only [Matrix.conjTranspose_add, Matrix.conjTranspose_sub, Matrix.conjTranspose_one, h]
    noncomm_ring
  change (X⁻¹ * Y)ᴴ * (X⁻¹ * Y) = 1
  rw [hi, Matrix.conjTranspose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc Yᴴ, hg,
    ← Matrix.mul_assoc, ← Matrix.mul_assoc X⁻¹ᴴ Xᴴ X,
    ← Matrix.conjTranspose_mul, Matrix.mul_nonsing_inv _ hd,
    Matrix.conjTranspose_one, Matrix.one_mul, Matrix.mul_nonsing_inv _ hd]

/-- Strict row diagonal dominance excludes zero from every Gershgorin disk. -/
lemma Structax.SoundnessExtra.dominant_invertible (A : Matrix n n ℂ)
    (h : ∀ i, ∑ j ∈ Finset.univ.erase i, ‖A i j‖ < ‖A i i‖) : IsUnit A := by
  rw [Matrix.isUnit_iff_isUnit_det, isUnit_iff_ne_zero]
  exact det_ne_zero_of_sum_row_lt_diag h

/-- Gershgorin localization, in the same row convention as the runtime check. -/
lemma Structax.SoundnessExtra.gershgorin (A : Matrix n n ℂ) (z : ℂ)
    (hz : Module.End.HasEigenvalue (Matrix.toLin' A) z) :
    ∃ i, ‖A i i - z‖ ≤ ∑ j ∈ Finset.univ.erase i, ‖A i j‖ := by
  simpa only [mem_closedBall_iff_norm'] using eigenvalue_mem_ball hz

/-- For a Hermitian matrix with positive diagonal, strict row dominance
places its real eigenvalues strictly to the right of zero. -/
theorem Structax.SoundnessExtra.dominant_positive_definite (A : Matrix n n ℂ) (hA : A.IsHermitian)
    (hdiag : ∀ i, ∃ d : ℝ, 0 < d ∧ A i i = (d : ℂ))
    (hdom : ∀ i, ∑ j ∈ Finset.univ.erase i, ‖A i j‖ < ‖A i i‖) : A.PosDef := by
  rw [hA.posDef_iff_eigenvalues_pos]
  intro i
  have he : Module.End.HasEigenvalue (Matrix.toLin' A) (hA.eigenvalues i : ℂ) := by
    apply Module.End.hasEigenvalue_of_hasEigenvector
      (x := fun j ↦ hA.eigenvectorBasis i j)
    constructor
    · apply Module.End.mem_eigenspace_iff.mpr
      ext j
      simpa [Matrix.toLin'_apply, Pi.smul_apply, Complex.real_smul] using
        congrFun (hA.mulVec_eigenvectorBasis i) j
    · intro hz
      apply hA.eigenvectorBasis.orthonormal.ne_zero i
      ext j
      exact congrFun hz j
  obtain ⟨j, hj⟩ := Structax.SoundnessExtra.gershgorin A _ he
  obtain ⟨d, hd, hentry⟩ := hdiag j
  have hr := hdom j
  rw [hentry, Complex.norm_real, Real.norm_eq_abs, abs_of_pos hd] at hr
  rw [hentry, ← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs] at hj
  have := le_abs_self (d - hA.eigenvalues i)
  linarith

/-- Positive scaling preserves strict row diagonal dominance. -/
theorem Structax.SoundnessExtra.dominant_scale (A : Matrix n n ℂ) (c : ℝ) (hc : 0 < c)
    (h : ∀ i, ∑ j ∈ Finset.univ.erase i, ‖A i j‖ < ‖A i i‖) :
    ∀ i, ∑ j ∈ Finset.univ.erase i, ‖(c • A) i j‖ < ‖(c • A) i i‖ := by
  intro i
  simp only [Matrix.smul_apply, norm_smul, Real.norm_eq_abs, abs_of_pos hc,
    ← Finset.mul_sum]
  exact mul_lt_mul_of_pos_left (h i) hc

/-- Simultaneous row and column permutations preserve the strict row margins. -/
theorem Structax.SoundnessExtra.dominant_permutation (A : Matrix n n ℂ) (e : n ≃ n)
    (h : ∀ i, ∑ j ∈ Finset.univ.erase i, ‖A i j‖ < ‖A i i‖) :
    ∀ i, ∑ j ∈ Finset.univ.erase i, ‖A (e i) (e j)‖ < ‖A (e i) (e i)‖ := by
  intro i
  have hs : ∑ j ∈ Finset.univ.erase i, ‖A (e i) (e j)‖ =
      ∑ j ∈ Finset.univ.erase (e i), ‖A (e i) j‖ := by
    apply Finset.sum_bij (fun j _ ↦ e j)
    · intro j hj
      simpa using hj
    · intro j hj k hk he
      exact e.injective he
    · intro j hj
      refine ⟨e.symm j, ?_, e.apply_symm_apply j⟩
      simp only [Finset.mem_erase, Finset.mem_univ, and_true] at hj ⊢
      intro he
      apply hj
      exact (e.apply_symm_apply j).symm.trans (congrArg e he)
    · simp
  rw [hs]
  exact h (e i)
