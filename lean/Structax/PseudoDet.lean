module

public import Structax.Derivatives
public import Mathlib.LinearAlgebra.Matrix.Charpoly.Eigs
public import Mathlib.LinearAlgebra.Matrix.Rank
import Structax.PhiDeriv
import Mathlib.Analysis.Calculus.Deriv.Prod
import Mathlib.Analysis.Complex.Polynomial.Basic
import Mathlib.Analysis.InnerProductSpace.Calculus
import Mathlib.Analysis.SpecialFunctions.Log.Deriv

public section

open Matrix
open scoped Matrix ComplexOrder Topology

namespace Structax.PseudoDet

open Structax (HasMatrixDerivAt)
open Structax.PhiDeriv (deriv_mul deriv_const)

section Value

open Polynomial

variable {R : Type*} [CommRing R] [IsDomain R] [DecidableEq R]
variable {m n : Type*} [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n]

/-- The pseudo-determinant: the product of the nonzero eigenvalues, with multiplicity. -/
@[expose] noncomputable def pdet (A : Matrix n n R) : R :=
  (A.charpoly.roots.filter (· ≠ 0)).prod

/-- A rectangular product and its reverse have the same nonzero eigenvalues. -/
private lemma pdet_mul_comm (A : Matrix m n R) (B : Matrix n m R) :
    pdet (A * B) = pdet (B * A) := by
  have hzero (k : ℕ) : ((X ^ k : R[X]).roots.filter (· ≠ 0)) = 0 := by
    rw [roots_X_pow, Multiset.filter_eq_nil]
    intro a ha
    simpa using Multiset.mem_of_mem_nsmul ha
  have hsplit (k : ℕ) (p : R[X]) (hp : p.Monic) :
      ((X ^ k * p).roots.filter (· ≠ 0)) = p.roots.filter (· ≠ 0) := by
    rw [roots_mul (mul_ne_zero (pow_ne_zero _ X_ne_zero) hp.ne_zero), Multiset.filter_add,
      hzero, zero_add]
  rw [pdet, pdet, ← hsplit (Fintype.card n) _ (charpoly_monic _),
    Matrix.charpoly_mul_comm', hsplit _ _ (charpoly_monic _)]

private lemma pdet_diagonal (d : n → R) :
    pdet (diagonal d) = ∏ i, if d i ≠ 0 then d i else 1 := by
  have hroots : (∏ i, (X - C (d i))).roots = Finset.univ.val.map d := by
    rw [← roots_multiset_prod_X_sub_C (Finset.univ.val.map d), Multiset.map_map]
    rfl
  rw [pdet, charpoly_diagonal, hroots, Multiset.filter_map, ← Finset.prod_filter]
  rfl

end Value

variable {m n k r : Type*} [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n]
variable [Fintype k] [DecidableEq k] [Fintype r] [DecidableEq r]

omit [DecidableEq n] in
/-- A thin SVD gives the log pseudo-determinant of the covariance `B Bᴴ` as twice the sum
of the logarithms of the nonzero singular values of `B`. -/
theorem log_pdet_svd {K : Type*} [RCLike K] [DecidableEq K]
    (U : Matrix m k K) (V : Matrix n k K) (σ : k → ℝ)
    (hU : Uᴴ * U = 1) (hV : Vᴴ * V = 1) :
    let B := U * diagonal (fun i ↦ (σ i : K)) * Vᴴ
    Real.log ‖pdet (B * Bᴴ)‖ = 2 * ∑ i with σ i ≠ 0, Real.log |σ i| := by
  intro B
  have hB : B * Bᴴ = U * (diagonal (fun i ↦ ((σ i ^ 2 : ℝ) : K)) * Uᴴ) := by
    have hd : (diagonal fun i ↦ (σ i : K))ᴴ = diagonal fun i ↦ (σ i : K) := by
      rw [diagonal_conjTranspose]
      congr 1
      funext i
      simp
    simp only [B, conjTranspose_mul, conjTranspose_conjTranspose, hd, Matrix.mul_assoc]
    rw [← Matrix.mul_assoc Vᴴ V, hV, Matrix.one_mul, ← Matrix.mul_assoc (diagonal _) (diagonal _),
      diagonal_mul_diagonal]
    simp [pow_two]
  rw [hB, pdet_mul_comm, Matrix.mul_assoc, hU, Matrix.mul_one, pdet_diagonal, norm_prod,
    Real.log_prod, Finset.mul_sum, Finset.sum_filter]
  · apply Finset.sum_congr rfl
    intro i _
    by_cases h : σ i = 0 <;> simp [h]
  · intro i _
    by_cases h : σ i = 0 <;> simp [h]

/-- An invertible reverse product carries every nonzero eigenvalue. -/
private lemma pdet_mul_of_det (A : Matrix m r ℂ) (B : Matrix r m ℂ) (h : (B * A).det ≠ 0) :
    pdet (A * B) = (B * A).det := by
  rw [pdet_mul_comm, pdet, det_eq_prod_roots_charpoly, Multiset.filter_eq_self.mpr]
  rintro a ha rfl
  exact h (by rw [det_eq_prod_roots_charpoly]; exact Multiset.prod_eq_zero ha)

omit [DecidableEq m] in
/-- A matrix is recovered from its rows and columns in any frames where its full rank is seen. -/
private lemma cross_factor (B : Matrix m n ℂ) (P : Matrix r m ℂ) (Q : Matrix n r ℂ)
    (hrank : B.rank = Fintype.card r) (hC : (P * B * Q).det ≠ 0) :
    B = B * Q * ((P * B * Q)⁻¹ * (P * B)) := by
  have hunit : IsUnit (P * B * Q).det := isUnit_iff_ne_zero.mpr hC
  have hle : LinearMap.range (B * Q).mulVecLin ≤ LinearMap.range B.mulVecLin := by
    rw [mulVecLin_mul]
    exact LinearMap.range_comp_le_range _ _
  have hfin : Module.finrank ℂ (LinearMap.range B.mulVecLin) ≤
      Module.finrank ℂ (LinearMap.range (B * Q).mulVecLin) := by
    change B.rank ≤ (B * Q).rank
    rw [hrank, ← rank_of_isUnit _ ((isUnit_iff_isUnit_det _).mpr hunit), Matrix.mul_assoc]
    exact rank_mul_le_right _ _
  have hrange := Submodule.eq_of_le_of_finrank_le hle hfin
  have hcol (j : n) : ∃ y, (B * Q) *ᵥ y = B.col j := by
    have hj : B.col j ∈ LinearMap.range B.mulVecLin :=
      ⟨Pi.single j 1, by simp⟩
    rw [← hrange] at hj
    exact hj
  choose y hy using hcol
  let Y : Matrix r n ℂ := of fun i j ↦ y j i
  have hY : B = B * Q * Y := by
    ext i j
    exact (congrFun (hy j) i).symm
  have hCY : P * B = P * B * Q * Y := by
    conv_lhs => rw [hY]
    simp only [Matrix.mul_assoc]
  have hinv : (P * B * Q)⁻¹ * (P * B) = Y :=
    (congrArg ((P * B * Q)⁻¹ * ·) hCY).trans (nonsing_inv_mul_cancel_left _ _ hunit)
  rw [hinv]
  exact hY

/-- At full cross rank the pseudo-determinant splits into ordinary determinants. -/
private lemma log_pdet_cross (B : Matrix m n ℂ) (P : Matrix r m ℂ) (Q : Matrix n r ℂ)
    (hrank : B.rank = Fintype.card r) (hC : (P * B * Q).det ≠ 0)
    (hL : ((P * B) * (P * B)ᴴ).det ≠ 0) (hR : ((B * Q)ᴴ * (B * Q)).det ≠ 0) :
    Real.log ‖pdet (B * Bᴴ)‖ =
      Real.log ‖((P * B) * (P * B)ᴴ).det‖ + Real.log ‖((B * Q)ᴴ * (B * Q)).det‖ -
        2 * Real.log ‖(P * B * Q).det‖ := by
  let C := P * B * Q
  have hfactor := cross_factor B P Q hrank hC
  have hgram : B * Bᴴ =
      (B * Q) * (C⁻¹ * ((P * B) * (P * B)ᴴ) * (C⁻¹)ᴴ * (B * Q)ᴴ) := by
    conv_lhs => rw [hfactor]
    simp only [C, conjTranspose_mul, Matrix.mul_assoc]
  have hdet : (C⁻¹ * ((P * B) * (P * B)ᴴ) * (C⁻¹)ᴴ * (B * Q)ᴴ * (B * Q)).det =
      C.det⁻¹ * ((P * B) * (P * B)ᴴ).det * star C.det⁻¹ * ((B * Q)ᴴ * (B * Q)).det := by
    rw [Matrix.mul_assoc _ (B * Q)ᴴ, det_mul, det_mul, det_mul, det_conjTranspose,
      det_nonsing_inv, Ring.inverse_eq_inv']
  have hC' : C.det ≠ 0 := hC
  have hne := mul_ne_zero (mul_ne_zero (mul_ne_zero (inv_ne_zero hC') hL)
    (star_ne_zero.mpr (inv_ne_zero hC'))) hR
  have nC := inv_ne_zero (norm_ne_zero_iff.mpr hC')
  have nL := norm_ne_zero_iff.mpr hL
  have nR := norm_ne_zero_iff.mpr hR
  rw [hgram, pdet_mul_of_det _ _ (hdet ▸ hne), hdet, norm_mul, norm_mul, norm_mul, norm_star,
    norm_inv, Real.log_mul (mul_ne_zero (mul_ne_zero nC nL) nC) nR,
    Real.log_mul (mul_ne_zero nC nL) nC, Real.log_mul nC nL, Real.log_inv]
  ring

/-- Jacobi's formula for the log magnitude along any differentiable curve. -/
private lemma log_det_curve (A : ℝ → Matrix r r ℂ) (D : Matrix r r ℂ) (t : ℝ)
    (hA : HasMatrixDerivAt A D t) (h : (A t).det ≠ 0) :
    HasDerivAt (fun u ↦ Real.log ‖(A u).det‖) ((A t)⁻¹ * D).trace.re t := by
  let f : (r → r → ℂ) → ℝ := fun M ↦ Real.log ‖(of M).det‖
  let curve : ℝ → r → r → ℂ := A
  let change : r → r → ℂ := D
  have hdet : Differentiable ℝ (fun M : r → r → ℂ ↦ (of M).det) := by
    simp only [det_apply', of_apply]
    fun_prop
  have hf : DifferentiableAt ℝ f (curve t) :=
    ((hdet (curve t)).norm ℝ h).log (norm_ne_zero_iff.mpr h)
  have hcurve : HasDerivAt curve change t :=
    hasDerivAt_pi.mpr fun i ↦ hasDerivAt_pi.mpr fun j ↦ hA i j
  have hline : HasDerivAt (fun u : ℝ ↦ curve t + u • change) change 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const change).const_add (curve t)
  have hat : curve t + (0 : ℝ) • change = curve t := by rw [zero_smul, add_zero]
  have hvalue : fderiv ℝ f (curve t) change = ((A t)⁻¹ * D).trace.re :=
    (HasFDerivAt.comp_hasDerivAt_of_eq 0 hf.hasFDerivAt hline hat.symm).unique
      (Structax.Derivatives.slogdet (A t) D h).1
  rw [← hvalue]
  exact hf.hasFDerivAt.comp_hasDerivAt t hcurve

omit [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n] in
private lemma deriv_adjoint {A : ℝ → Matrix m n ℂ} {D : Matrix m n ℂ} {t : ℝ}
    (h : HasMatrixDerivAt A D t) : HasMatrixDerivAt (fun u ↦ (A u)ᴴ) Dᴴ t :=
  fun i j ↦ (h j i).star

private lemma trace_diagonal_mul (d : r → ℂ) (M : Matrix r r ℂ) :
    (diagonal d * M).trace = ∑ i, d i * M i i := by
  simp [trace, diagonal_mul]

omit [DecidableEq k] in
private lemma sum_active {M : Type*} [AddCommMonoid M] (σ : k → ℝ) (f : k → M)
    (h : ∀ i, σ i = 0 → f i = 0) : ∑ i : {i // σ i ≠ 0}, f i = ∑ i, f i :=
  (Finset.sum_subtype (Finset.univ.filter fun i ↦ σ i ≠ 0) (by simp) f).symm.trans
    (Finset.sum_filter_of_ne fun i _ hf h0 ↦ hf (h i h0))

/-- The differential at a factor written with exactly its active singular triplets. -/
private lemma active_differential
    (B : ℝ → Matrix m n ℂ) (D : Matrix m n ℂ) (t : ℝ)
    (P : Matrix r m ℂ) (Q : Matrix n r ℂ) (σ : r → ℝ) (hσ : ∀ i, σ i ≠ 0)
    (hP : P * Pᴴ = 1) (hQ : Qᴴ * Q = 1)
    (hsvd : B t = Pᴴ * (diagonal (fun i ↦ (σ i : ℂ)) * Qᴴ))
    (hB : HasMatrixDerivAt B D t)
    (hrank : ∀ᶠ u in 𝓝 t, (B u).rank = (B t).rank) :
    HasDerivAt (fun u ↦ Real.log ‖pdet (B u * (B u)ᴴ)‖)
      (2 * ∑ i, (σ i)⁻¹ * ((P * D * Q) i i).re) t := by
  let S : Matrix r r ℂ := diagonal fun i ↦ (σ i : ℂ)
  let E : Matrix r r ℂ := P * D * Q
  have hs (i : r) : (σ i : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr (hσ i)
  have hstar : Sᴴ = S := by
    simp only [S, diagonal_conjTranspose]
    congr 1
    funext i
    exact Complex.conj_ofReal _
  have hPB : P * B t = S * Qᴴ := by
    rw [hsvd, ← Matrix.mul_assoc, hP, Matrix.one_mul]
  have hBQ : B t * Q = Pᴴ * S := by
    rw [hsvd, Matrix.mul_assoc, Matrix.mul_assoc, hQ, Matrix.mul_one]
  have hC : P * B t * Q = S := by rw [hPB, Matrix.mul_assoc, hQ, Matrix.mul_one]
  have hL : (P * B t) * (P * B t)ᴴ = S * S := by
    rw [hPB, conjTranspose_mul, conjTranspose_conjTranspose, hstar, Matrix.mul_assoc,
      ← Matrix.mul_assoc Qᴴ, hQ, Matrix.one_mul]
  have hR : (B t * Q)ᴴ * (B t * Q) = S * S := by
    rw [hBQ, conjTranspose_mul, conjTranspose_conjTranspose, hstar, Matrix.mul_assoc,
      ← Matrix.mul_assoc P, hP, Matrix.one_mul]
  have hSdet : S.det ≠ 0 := by
    rw [det_diagonal]
    exact Finset.prod_ne_zero_iff.mpr fun i _ ↦ hs i
  have hrank₀ : (B t).rank = Fintype.card r := by
    apply le_antisymm
    · rw [hsvd]
      exact (rank_mul_le_left _ _).trans (rank_le_card_width _)
    · rw [← rank_of_isUnit S ((isUnit_iff_isUnit_det _).mpr (isUnit_iff_ne_zero.mpr hSdet)), ← hC]
      exact (rank_mul_le_left _ _).trans (rank_mul_le_right _ _)
  have dPB : HasMatrixDerivAt (fun u ↦ P * B u) (P * D) t := by
    simpa using deriv_mul (deriv_const P t) hB
  have dBQ : HasMatrixDerivAt (fun u ↦ B u * Q) (D * Q) t := by
    simpa using deriv_mul hB (deriv_const Q t)
  have dC : HasMatrixDerivAt (fun u ↦ P * B u * Q) E t := by
    simpa [E] using deriv_mul dPB (deriv_const Q t)
  have dL := deriv_mul dPB (deriv_adjoint dPB)
  have dR := deriv_mul (deriv_adjoint dBQ) dBQ
  have eL : P * D * (P * B t)ᴴ + P * B t * (P * D)ᴴ = E * S + S * Eᴴ := by
    rw [hPB]
    simp only [conjTranspose_mul, conjTranspose_conjTranspose, hstar, E, Matrix.mul_assoc]
  have eR : (D * Q)ᴴ * (B t * Q) + (B t * Q)ᴴ * (D * Q) = Eᴴ * S + S * E := by
    rw [hBQ]
    simp only [conjTranspose_mul, conjTranspose_conjTranspose, hstar, E, Matrix.mul_assoc]
  have hSS : (S * S).det ≠ 0 := by
    rw [det_mul]
    exact mul_ne_zero hSdet hSdet
  have lL := log_det_curve _ _ t dL (by rw [hL]; exact hSS)
  have lR := log_det_curve _ _ t dR (by rw [hR]; exact hSS)
  have lC := log_det_curve _ _ t dC (by rw [hC]; exact hSdet)
  have near {A : ℝ → Matrix r r ℂ} {F : Matrix r r ℂ} (h : HasMatrixDerivAt A F t)
      (h0 : (A t).det ≠ 0) : ∀ᶠ u in 𝓝 t, (A u).det ≠ 0 := by
    have hij (i j : r) : ContinuousAt (fun u ↦ A u i j) t := (h i j).continuousAt
    have hdet : ContinuousAt (fun u ↦ (A u).det) t := by
      simp only [det_apply']
      fun_prop
    exact hdet.eventually_ne h0
  have heq : (fun u ↦ Real.log ‖pdet (B u * (B u)ᴴ)‖) =ᶠ[𝓝 t] fun u ↦
      Real.log ‖((P * B u) * (P * B u)ᴴ).det‖ + Real.log ‖((B u * Q)ᴴ * (B u * Q)).det‖ -
        2 * Real.log ‖(P * B u * Q).det‖ := by
    filter_upwards [hrank, near dC (by rw [hC]; exact hSdet),
      near dL (by rw [hL]; exact hSS), near dR (by rw [hR]; exact hSS)] with u h₁ h₂ h₃ h₄
    exact log_pdet_cross (B u) P Q (h₁.trans hrank₀) h₂ h₃ h₄
  refine HasDerivAt.congr_of_eventuallyEq ?_ heq
  convert (lL.add lR).sub (lC.const_mul 2) using 1
  have hSinv : S⁻¹ = diagonal (fun i ↦ (σ i : ℂ)⁻¹) := by
    apply inv_eq_left_inv
    rw [diagonal_mul_diagonal, ← diagonal_one]
    congr 1
    funext i
    exact inv_mul_cancel₀ (hs i)
  have hside (F : Matrix r r ℂ) : ((S * S)⁻¹ * (F * S + S * Fᴴ)).trace.re =
      2 * ∑ i, (σ i)⁻¹ * (F i i).re := by
    rw [Matrix.mul_inv_rev, hSinv, diagonal_mul_diagonal, trace_diagonal_mul, Complex.re_sum,
      Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    have h : (σ i : ℂ)⁻¹ * (σ i : ℂ)⁻¹ * (F * S + S * Fᴴ) i i =
        ((σ i)⁻¹ : ℝ) * (F i i + star (F i i)) := by
      rw [Matrix.add_apply, mul_diagonal, diagonal_mul, conjTranspose_apply, Complex.ofReal_inv]
      field_simp [hs i]
    rw [h, Complex.re_ofReal_mul]
    simp
    ring
  have hcore : (S⁻¹ * E).trace.re = ∑ i, (σ i)⁻¹ * (E i i).re := by
    rw [hSinv, trace_diagonal_mul, Complex.re_sum]
    apply Finset.sum_congr rfl
    intro i _
    rw [← Complex.re_ofReal_mul, Complex.ofReal_inv]
  have hside' := hside Eᴴ
  rw [conjTranspose_conjTranspose] at hside'
  rw [eL, eR, hL, hR, hC, hside E, hcore, hside']
  simp only [conjTranspose_apply, RCLike.star_def, Complex.conj_re]
  ring

omit [DecidableEq m] [Fintype k] in
private lemma active_columns (W : Matrix m k ℂ) (σ : k → ℝ) (hW : Wᴴ * W = 1) :
    (W.submatrix id (Subtype.val : {i // σ i ≠ 0} → k))ᴴ *
      W.submatrix id (Subtype.val : {i // σ i ≠ 0} → k) = 1 := by
  ext i j
  simpa [Matrix.mul_apply, Matrix.one_apply, Subtype.ext_iff] using
    congrFun (congrFun hW i.1) j.1

/-- The log pseudo-determinant of `B Bᴴ` at constant rank has differential
`2 Re tr(B⁺ dB)`, where a thin SVD of `B` gives `B⁺`. Singular values may repeat or vanish:
no spectral gap enters. The pullback pairs the trace with the same real scalar seed. -/
theorem log_pdet_differential
    (B : ℝ → Matrix m n ℂ) (D : Matrix m n ℂ) (t bar : ℝ)
    (U : Matrix m k ℂ) (V : Matrix n k ℂ) (σ : k → ℝ)
    (hU : Uᴴ * U = 1) (hV : Vᴴ * V = 1)
    (hsvd : B t = U * diagonal (fun i ↦ (σ i : ℂ)) * Vᴴ)
    (hB : HasMatrixDerivAt B D t)
    (hrank : ∀ᶠ u in 𝓝 t, (B u).rank = (B t).rank) :
    HasDerivAt (fun u ↦ bar * Real.log ‖pdet (B u * (B u)ᴴ)‖)
      (bar * (2 * (V * diagonal (fun i ↦ ((σ i)⁻¹ : ℂ)) * Uᴴ * D).trace.re)) t := by
  apply HasDerivAt.const_mul
  have hthin : B t = ((U.submatrix id (Subtype.val : {i // σ i ≠ 0} → k))ᴴ)ᴴ *
      (diagonal (fun i : {i // σ i ≠ 0} ↦ (σ i : ℂ)) * (V.submatrix id Subtype.val)ᴴ) := by
    rw [hsvd, Matrix.mul_assoc, conjTranspose_conjTranspose]
    ext i j
    rw [Matrix.mul_apply, Matrix.mul_apply]
    simp only [diagonal_mul, submatrix_apply, conjTranspose_apply, id]
    exact (sum_active σ (fun l ↦ U i l * ((σ l : ℂ) * star (V j l)))
      fun l hl ↦ by simp [hl]).symm
  have h := active_differential B D t _ _ _ (fun i : {i // σ i ≠ 0} ↦ i.2)
    (by rw [conjTranspose_conjTranspose]; exact active_columns U σ hU) (active_columns V σ hV) hthin hB hrank
  convert h using 2
  rw [Matrix.mul_assoc, Matrix.mul_assoc, trace_mul_comm, Matrix.mul_assoc,
    trace_diagonal_mul, Complex.re_sum]
  refine Eq.trans ?_ (sum_active σ (fun i ↦ (σ i)⁻¹ * ((Uᴴ * D * V) i i).re)
    fun i hi ↦ by simp [hi]).symm
  apply Finset.sum_congr rfl
  intro i _
  rw [← Complex.ofReal_inv, Complex.re_ofReal_mul]

section Support

variable {K : Type*} [Field K] [StarRing K]

omit [DecidableEq m] [DecidableEq n] in
/-- A Moore–Penrose inverse `P` of a factor `B` gives the one of its covariance as `Pᴴ P`.
The precision quadratic form on the support is then the squared norm of `P c`. -/
theorem gram_pinv (B : Matrix m n K) (P : Matrix n m K)
    (h₁ : B * P * B = B) (h₂ : P * B * P = P)
    (h₃ : (B * P)ᴴ = B * P) (h₄ : (P * B)ᴴ = P * B) (c : m → K) :
    let A := B * Bᴴ
    let G := Pᴴ * P
    A * G * A = A ∧ G * A * G = G ∧ (A * G)ᴴ = A * G ∧ (G * A)ᴴ = G * A ∧
      star c ⬝ᵥ (G *ᵥ c) = star (P *ᵥ c) ⬝ᵥ (P *ᵥ c) := by
  intro A G
  have hAG : A * G = B * P := by
    calc
      _ = B * (P * B)ᴴ * P := by simp only [A, G, conjTranspose_mul, Matrix.mul_assoc]
      _ = B * P * B * P := by rw [h₄]; simp only [Matrix.mul_assoc]
      _ = _ := by rw [h₁]
  have hGA : G * A = B * P := by
    have h := congrArg conjTranspose hAG
    simpa [A, G, h₃, Matrix.mul_assoc] using h
  refine ⟨?_, ?_, by rw [hAG, h₃], by rw [hGA, h₃], ?_⟩
  · rw [hAG]
    simp only [A, ← Matrix.mul_assoc, h₁]
  · rw [hGA]
    calc
      _ = (P * (B * P)ᴴ)ᴴ * P := by simp only [G, conjTranspose_mul, conjTranspose_conjTranspose,
        Matrix.mul_assoc]
      _ = _ := by rw [h₃, ← Matrix.mul_assoc, h₂]
  · rw [star_mulVec, ← dotProduct_mulVec, mulVec_mulVec]

omit [DecidableEq m] in
/-- Conditioning a low-rank prior `B z` on `G z + noise`, with `G = H B`, needs only the
coordinate precision `M = 1 + Gᴴ R⁻¹ G`. Its inverse gives the gain and the covariance,
and a factor `M = L Lᴴ` gives the covariance factor `B L⁻ᴴ`. -/
theorem condition_coordinates {p : Type*} [Fintype p] [DecidableEq p]
    (B : Matrix m n K) (H : Matrix p m K) (N : Matrix p p K) (L : Matrix n n K)
    (hN : IsUnit N.det)
    (hM : IsUnit (1 + (H * B)ᴴ * N⁻¹ * (H * B)).det)
    (hS : IsUnit (H * (B * Bᴴ) * Hᴴ + N).det)
    (hL : 1 + (H * B)ᴴ * N⁻¹ * (H * B) = L * Lᴴ) :
    let M := 1 + (H * B)ᴴ * N⁻¹ * (H * B)
    let gain := B * Bᴴ * Hᴴ * (H * (B * Bᴴ) * Hᴴ + N)⁻¹
    B * (M⁻¹ * ((H * B)ᴴ * N⁻¹)) = gain ∧
      (B * (Lᴴ)⁻¹) * (B * (Lᴴ)⁻¹)ᴴ = B * Bᴴ - gain * (H * (B * Bᴴ)) := by
  intro M gain
  let G := H * B
  have hS' : H * (B * Bᴴ) * Hᴴ + N = G * Gᴴ + N := by
    simp only [G, conjTranspose_mul, Matrix.mul_assoc]
  have push : Gᴴ * N⁻¹ * (G * Gᴴ + N) = M * Gᴴ := by
    simp only [M, G, Matrix.mul_add, Matrix.add_mul, Matrix.one_mul, Matrix.mul_assoc,
      nonsing_inv_mul _ hN, Matrix.mul_one]
    rw [add_comm]
  have hgain : M⁻¹ * (Gᴴ * N⁻¹) = Gᴴ * (G * Gᴴ + N)⁻¹ := by
    rw [hS'] at hS
    calc
      _ = M⁻¹ * (Gᴴ * N⁻¹ * (G * Gᴴ + N)) * (G * Gᴴ + N)⁻¹ := by
        rw [Matrix.mul_assoc, Matrix.mul_assoc, mul_nonsing_inv _ hS, Matrix.mul_one]
      _ = _ := by rw [push, nonsing_inv_mul_cancel_left _ _ hM]
  have h₁ : B * (M⁻¹ * (Gᴴ * N⁻¹)) = gain := by
    rw [hgain]
    simp only [gain, G, conjTranspose_mul, Matrix.mul_assoc]
  refine ⟨h₁, ?_⟩
  have hinv : M⁻¹ = 1 - M⁻¹ * (Gᴴ * N⁻¹) * G := by
    have h : M⁻¹ * M = 1 := nonsing_inv_mul _ hM
    have e : M⁻¹ * M = M⁻¹ + M⁻¹ * (Gᴴ * N⁻¹) * G := by
      simp only [M, G, Matrix.mul_add, Matrix.mul_one, Matrix.mul_assoc]
    rw [eq_sub_iff_add_eq, ← e, h]
  have hfactor : (B * (Lᴴ)⁻¹) * (B * (Lᴴ)⁻¹)ᴴ = B * M⁻¹ * Bᴴ := by
    rw [show M = L * Lᴴ from hL, Matrix.mul_inv_rev, conjTranspose_mul, conjTranspose_nonsing_inv,
      conjTranspose_conjTranspose]
    simp only [Matrix.mul_assoc]
  rw [hfactor, hinv, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, ← h₁]
  simp only [G, Matrix.mul_assoc]

end Support

end Structax.PseudoDet
