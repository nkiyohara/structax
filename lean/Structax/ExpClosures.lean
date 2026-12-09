module

public import Structax.Functions
public import Structax.AlgebraExtra
public import Mathlib.Analysis.Normed.Algebra.MatrixExponential
import Mathlib.Analysis.Matrix.Normed
import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Calculus.FDeriv.Analytic
import Mathlib.LinearAlgebra.Matrix.Bilinear

public section

open Matrix NormedSpace
open scoped Matrix

namespace Structax.ExpClosures

variable {n r : Type*} [Fintype n] [DecidableEq n] [Fintype r] [DecidableEq r]

variable {K : Type*} [RCLike K]

theorem inv_exp (A : Matrix n n K) : (exp A)⁻¹ = exp (-A) :=
  (Matrix.exp_neg A).symm

theorem exp_invertible (A : Matrix n n K) : IsUnit (exp A) := Matrix.isUnit_exp A

theorem exp_block_diag {s : r → Type*} [∀ i, Fintype (s i)] [∀ i, DecidableEq (s i)]
    (A : ∀ i, Matrix (s i) (s i) K) :
    exp (blockDiagonal' A) = blockDiagonal' (fun i ↦ exp (A i)) := by
  rw [Matrix.exp_blockDiagonal']
  congr 1
  funext i
  open scoped Norms.Operator in exact Pi.coe_exp A i

private lemma det_exp_deriv (A : Matrix n n ℂ) (t : ℂ) :
    HasDerivAt (fun z : ℂ ↦ (exp (z • A)).det) (A.trace * (exp (t • A)).det) t := by
  let X := exp (t • A)
  let D : ContinuousMultilinearMap ℂ (fun _ : n ↦ n → ℂ) ℂ :=
    ⟨detRowAlternating.toMultilinearMap, (show Continuous (det : Matrix n n ℂ → ℂ) by fun_prop)⟩
  let curve (z : ℂ) : n → n → ℂ := (exp (z • A) : Matrix n n ℂ)
  have h : HasDerivAt curve (A * X) t := by
    apply hasDerivAt_iff_tendsto_slope.mpr
    open scoped Norms.Operator in exact (hasDerivAt_exp_smul_const' A t).tendsto_slope
  have hd := (D.hasFDerivAt (curve t)).comp_hasDerivAt t h
  change HasDerivAt (D ∘ curve) _ t
  convert hd using 1
  trans ∑ i, D (Function.update (curve t) i ((A * X) i))
  swap
  · exact (D.linearDeriv_apply (curve t) (A * X)).symm
  rw [Matrix.trace, Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro i _
  have row : (A * X) i = ∑ j, A i j • X j := by ext j; simp [Matrix.mul_apply]
  rw [row]
  exact (det_updateRow_sum X i (A i)).symm

/-- Jacobi's formula along the exponential curve, integrated with a scalar factor. -/
lemma det_exp_eq_exp_trace (A : Matrix n n ℂ) : (exp A).det = Complex.exp A.trace := by
  let f (z : ℂ) := (exp (z • A)).det * Complex.exp (-(z * A.trace))
  have hf (z : ℂ) : HasDerivAt f 0 z := by
    have h := (det_exp_deriv A z).mul (((hasDerivAt_id z).mul_const A.trace).neg.cexp)
    convert h using 1
    · rfl
    · dsimp
      ring
  have h := is_const_of_deriv_eq_zero (fun z ↦ (hf z).differentiableAt)
    (fun z ↦ (hf z).deriv) 1 0
  simpa [f, Complex.exp_neg, ← div_eq_mul_inv, div_eq_one_iff_eq (Complex.exp_ne_zero _)] using h

theorem logabsdet_exp (A : Matrix n n ℂ) : Real.log ‖(exp A).det‖ = A.trace.re := by
  rw [det_exp_eq_exp_trace, Complex.norm_exp, Real.log_exp]

open Structax (HasMatrixDerivAt)
open Structax.AlgebraExtra (apply_curve matrix_hasDerivAt matrix_entries_curve real_curve)

/-- The log-determinant differential is the real trace differential. The
pullback pairs the trace with the same real scalar seed. -/
theorem logabsdet_exp_differential (A : ℝ → Matrix n n ℂ) (D : Matrix n n ℂ)
    (t bar : ℝ) (hA : HasMatrixDerivAt A D t) :
    HasDerivAt (fun u ↦ Real.log ‖(exp (A u)).det‖) D.trace.re t ∧
    HasDerivAt (fun u ↦ bar * Real.log ‖(exp (A u)).det‖) (bar * D.trace.re) t := by
  simp only [logabsdet_exp]
  have h := real_curve (Structax.Derivatives.trace_curve A D t hA)
  exact ⟨h, h.const_mul bar⟩

/-- The tangent and real pullback contractions for the queries forwarded to
an exponential closure. A fixed entry selection includes offset diagonals. -/
structure QueryDifferential {i : Type*} [Fintype i] (M : ℝ → Matrix i i K)
    (D : Matrix i i K) (t : ℝ) : Prop where
  apply (b : ℝ → i → K) (db bar : i → K)
      (hb : ∀ j, HasDerivAt (fun u ↦ b u j) (db j) t) :
    let δ := D *ᵥ b t + M t *ᵥ db
    (∀ j, HasDerivAt (fun u ↦ (M u *ᵥ b u) j) (δ j) t) ∧
    RCLike.re (star bar ⬝ᵥ δ) =
      RCLike.re (star bar ⬝ᵥ (D *ᵥ b t)) + RCLike.re (star ((M t)ᴴ *ᵥ bar) ⬝ᵥ db)
  quad (b : ℝ → i → K) (db : i → K) (bar : K)
      (hb : ∀ j, HasDerivAt (fun u ↦ b u j) (db j) t) :
    let δ := star db ⬝ᵥ (M t *ᵥ b t) + star (b t) ⬝ᵥ (D *ᵥ b t) +
      star (b t) ⬝ᵥ (M t *ᵥ db)
    let z := star bar • (M t *ᵥ b t) + bar • ((M t)ᴴ *ᵥ b t)
    HasDerivAt (fun u ↦ star (b u) ⬝ᵥ (M u *ᵥ b u)) δ t ∧
    RCLike.re (star bar * δ) =
      RCLike.re (star z ⬝ᵥ db) + RCLike.re (star bar * (star (b t) ⬝ᵥ (D *ᵥ b t)))
  entries {k : Type} [Fintype k] (row col : k → i) (bar : k → K) :
    (∀ j, HasDerivAt (fun u ↦ M u (row j) (col j)) (D (row j) (col j)) t) ∧
    HasDerivAt (fun u ↦ RCLike.re (∑ j, star (bar j) * M u (row j) (col j)))
      (RCLike.re (∑ j, star (bar j) * D (row j) (col j))) t
  trace (bar : K) :
    HasDerivAt (fun u ↦ (M u).trace) D.trace t ∧
    HasDerivAt (fun u ↦ RCLike.re (star bar * (M u).trace)) (RCLike.re (star bar * D.trace)) t

private lemma query_differential {i : Type*} [Fintype i] (M : ℝ → Matrix i i K)
    (D : Matrix i i K) (t : ℝ) (hM : HasMatrixDerivAt M D t) : QueryDifferential M D t := by
  constructor
  · intro b db bar hb
    refine ⟨apply_curve M b D db t hM hb, ?_⟩
    rw [(Structax.Derivatives.apply_pullback _ _ (b t) db bar 0 0 0).1, map_add]
  · intro b db bar hb
    refine ⟨?_, Structax.Derivatives.quad_pullback (M t) D (b t) db bar⟩
    simpa only [dotProduct, Pi.star_apply, Pi.add_apply, Pi.mul_apply, mul_add, Finset.sum_add_distrib,
      add_comm, add_left_comm, add_assoc] using
      HasDerivAt.fun_sum fun j (_ : j ∈ Finset.univ) ↦
        (hb j).star.mul (apply_curve M b D db t hM hb j)
  · intro k _ row col bar
    have h := Structax.Derivatives.selected_entries M D t hM row col bar
    exact ⟨h.1, real_curve h.2⟩
  · intro bar
    have h := Structax.Derivatives.trace_curve M D t hM
    exact ⟨h, real_curve (h.const_mul (star bar))⟩

open scoped Norms.Operator in
/-- Differentiate the inverse queries using the exponential derivative at
the negative coefficient, applied to the negative coefficient direction. -/
theorem inv_exp_differential (A : ℝ → Matrix n n K) (H : Matrix n n K) (t : ℝ)
    (hA : HasMatrixDerivAt A H t) (L : Matrix n n K →L[ℝ] Matrix n n K)
    (h : HasFDerivAt exp L (-A t)) :
    QueryDifferential (fun u ↦ (exp (A u))⁻¹) (L (-H)) t := by
  have hneg : HasMatrixDerivAt (fun u ↦ -A u) (-H) t := fun i j ↦ (hA i j).neg
  have hd := matrix_entries_curve (h.comp_hasDerivAt t (matrix_hasDerivAt hneg))
  apply query_differential
  intro i j
  simp only [inv_exp]
  exact hd i j

/-- Differentiate the exponential blockwise. Cross-block selections have
zero variation, and the query contractions use the block-diagonal direction. -/
theorem exp_block_diag_differential {s : r → Type*} [∀ i, Fintype (s i)]
    [∀ i, DecidableEq (s i)] (A : ℝ → ∀ i, Matrix (s i) (s i) K)
    (D : ∀ i, Matrix (s i) (s i) K) (t : ℝ)
    (h : ∀ i, HasMatrixDerivAt (fun u ↦ exp (A u i)) (D i) t) :
    QueryDifferential (fun u ↦ exp (blockDiagonal' (A u))) (blockDiagonal' D) t := by
  apply query_differential
  rintro ⟨i, p⟩ ⟨j, q⟩
  simp only [exp_block_diag]
  by_cases hij : i = j
  · subst j
    simpa only [blockDiagonal'_apply_eq] using h i p q
  · simpa only [blockDiagonal'_apply_ne _ _ _ hij] using (hasDerivAt_const t (0 : K))

open scoped Norms.Operator

/-- The entire function φ₁, including its value at a singular argument. -/
noncomputable def phiOne (G : Matrix r r ℂ) : Matrix r r ℂ :=
  ∑' k : ℕ, ((k + 1).factorial : ℂ)⁻¹ • G ^ k

private lemma phi_summable (G : Matrix r r ℂ) :
    Summable fun k : ℕ ↦ ((k + 1).factorial : ℂ)⁻¹ • G ^ k := by
  apply (norm_expSeries_summable' (𝕂 := ℂ) G).of_norm_bounded
  intro k
  simp only [norm_smul, norm_inv, Complex.norm_natCast]
  gcongr
  exact Nat.le_succ k

/-- The upper-right block of the augmented exponential is the entire φ₁,
including when the compressed argument is singular. -/
private lemma phiOne_eq_block_exp (G : Matrix r r ℂ) :
    phiOne G = (exp (fromBlocks G (1 : Matrix r r ℂ) (0 : Matrix r r ℂ) 0)).toBlocks₁₂ := by
  let T := fromBlocks G (1 : Matrix r r ℂ) (0 : Matrix r r ℂ) 0
  let project : Matrix (r ⊕ r) (r ⊕ r) ℂ →L[ℂ] Matrix r r ℂ :=
    ⟨{ toFun := toBlocks₁₂, map_add' := fun _ _ ↦ rfl, map_smul' := fun _ _ ↦ rfl },
      continuous_id.matrix_submatrix Sum.inl Sum.inr⟩
  have hpow (k : ℕ) : T ^ (k + 1) = fromBlocks (G ^ (k + 1)) (G ^ k) 0 0 := by
    induction k with
    | zero => simp [T]
    | succ k ih => rw [pow_succ, ih, fromBlocks_multiply]; simp [pow_succ]
  have hsum : HasSum (fun k : ℕ ↦ project ((k.factorial : ℂ)⁻¹ • T ^ k))
      (project (∑' k : ℕ, (k.factorial : ℂ)⁻¹ • T ^ k)) :=
    (expSeries_summable' (𝕂 := ℂ) T).hasSum.map project.toAddMonoidHom project.continuous
  change phiOne G = project (exp T)
  rw [exp_eq_tsum ℂ, ← hsum.tsum_eq, hsum.summable.tsum_eq_zero_add]
  have hz : project (1 : Matrix (r ⊕ r) (r ⊕ r) ℂ) = 0 := by
    change (1 : Matrix (r ⊕ r) (r ⊕ r) ℂ).toBlocks₁₂ = 0
    rw [← fromBlocks_one, toBlocks_fromBlocks₁₂]
  simp only [Nat.factorial_zero, Nat.cast_one, inv_one, one_smul, pow_zero,
    hz, zero_add, phiOne]
  apply tsum_congr
  intro k
  rw [map_smul, hpow]
  rfl

private lemma thin_power (U : Matrix n r ℂ) (W : Matrix r n ℂ) (k : ℕ) :
    (U * W) ^ (k+1) = U * (W * U)^k * W := by
  induction k with
  | zero => simp
  | succ k ih => rw [pow_succ _ (k+1), ih, pow_succ]; simp only [Matrix.mul_assoc]

private lemma exp_low_rank_matrix (U : Matrix n r ℂ) (W : Matrix r n ℂ) :
    exp (U * W) = 1 + U * phiOne (W * U) * W := by
  let L := (mulRightLinearMap n ℂ W).comp (mulLeftLinearMap r ℂ U)
  have hc : Continuous L := (continuous_const.matrix_mul continuous_id).matrix_mul continuous_const
  have hs := ((phi_summable (W * U)).hasSum.map L.toAddMonoidHom hc).tsum_eq
  rw [exp_eq_tsum ℂ]
  dsimp only
  apply (expSeries_summable' (𝕂 := ℂ) (U * W)).tsum_eq_zero_add.trans
  simp only [Nat.factorial_zero, Nat.cast_one, inv_one, one_smul, pow_zero]
  congr 1
  apply Eq.trans _ hs
  apply tsum_congr
  intro k
  change _ = U * (_ • (W * U) ^ k) * W
  rw [thin_power, Matrix.mul_smul, Matrix.smul_mul]

theorem exp_low_rank_action (U V : Matrix n r ℂ) (b : n → ℂ) :
    exp (U * Vᴴ) *ᵥ b = b + U *ᵥ (phiOne (Vᴴ * U) *ᵥ (Vᴴ *ᵥ b)) := by
  rw [exp_low_rank_matrix, Matrix.add_mulVec, Matrix.one_mulVec,
    ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec]

/-- Differentiate both thin factors and the small φ₁ along the product W U.
The action varies its right-hand side, whose pullback uses the held exponential
adjoint. The identity in the reduced form has zero matrix variation. -/
theorem exp_low_rank_action_differential (U : ℝ → Matrix n r ℂ) (W : ℝ → Matrix r n ℂ)
    (dU : Matrix n r ℂ) (dW : Matrix r n ℂ) (t : ℝ)
    (hU : HasMatrixDerivAt U dU t) (hW : HasMatrixDerivAt W dW t)
    (L : Matrix r r ℂ →L[ℝ] Matrix r r ℂ)
    (hphi : HasFDerivAt (fun G ↦
      (exp (fromBlocks G (1 : Matrix r r ℂ) (0 : Matrix r r ℂ) 0)).toBlocks₁₂)
      L (W t * U t))
    (b : ℝ → n → ℂ) (db bar : n → ℂ) (hb : ∀ j, HasDerivAt (fun u ↦ b u j) (db j) t) :
    let P := phiOne (W t * U t)
    let dP := L (dW * U t + W t * dU)
    let D := dU * P * W t + U t * dP * W t + U t * P * dW
    let M := fun u ↦ exp (U u * W u)
    let δ := D *ᵥ b t + M t *ᵥ db
    (∀ j, HasDerivAt (fun u ↦ (M u *ᵥ b u) j) (δ j) t) ∧
    RCLike.re (star bar ⬝ᵥ δ) =
      RCLike.re (star bar ⬝ᵥ (D *ᵥ b t)) + RCLike.re (star ((M t)ᴴ *ᵥ bar) ⬝ᵥ db) := by
  dsimp only
  have hG := Structax.PhiDeriv.deriv_mul hW hU
  have hp : HasFDerivAt phiOne L (W t * U t) := by
    simpa only [← phiOne_eq_block_exp] using hphi
  have hdP := matrix_entries_curve (hp.comp_hasDerivAt t (matrix_hasDerivAt hG))
  have hM := Structax.PhiDeriv.deriv_add (Structax.PhiDeriv.deriv_const (1 : Matrix n n ℂ) t)
    (Structax.PhiDeriv.deriv_mul (Structax.PhiDeriv.deriv_mul hU hdP) hW)
  constructor
  · intro j
    have hj := apply_curve _ b _ db t hM hb j
    simp only [Function.comp_apply, zero_add, Matrix.add_mul, ← exp_low_rank_matrix] at hj
    exact hasDerivAt_iff_tendsto_slope.mpr hj.tendsto_slope
  · rw [(Structax.Derivatives.apply_pullback _ _ (b t) db bar 0 0 0).1, map_add]

/-- Intertwining passes to limits of common polynomial approximations. In finite
dimension a common Hermite interpolant also gives a constant such sequence for
any primary analytic function on the two spectra, including defective cores. -/
theorem arnoldi_function_exact (A : Matrix n n ℂ) (Q : Matrix n r ℂ) (H : Matrix r r ℂ)
    (h : A * Q = Q * H) (p : ℕ → Polynomial ℂ)
    (F : Matrix n n ℂ) (G : Matrix r r ℂ)
    (hF : Filter.Tendsto (fun k ↦ Polynomial.aeval A (p k)) Filter.atTop (nhds F))
    (hG : Filter.Tendsto (fun k ↦ Polynomial.aeval H (p k)) Filter.atTop (nhds G))
    (c : r → ℂ) : F *ᵥ (Q *ᵥ c) = Q *ᵥ (G *ᵥ c) := by
  have hf := (continuous_id.matrix_mul (continuous_const (y := Q))).continuousAt.tendsto.comp hF
  have hg : Continuous (fun X : Matrix r r ℂ ↦ Q * X) := continuous_const.matrix_mul continuous_id
  have he : F * Q = Q * G := by
    apply tendsto_nhds_unique hf
    convert hg.continuousAt.tendsto.comp hG using 1
    ext1 k
    exact Structax.Functions.lanczos_action A Q H h (p k)
  rw [Matrix.mulVec_mulVec, he, ← Matrix.mulVec_mulVec]

end Structax.ExpClosures
