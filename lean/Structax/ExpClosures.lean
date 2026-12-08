module

public import Structax.Functions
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

private lemma thin_power (U : Matrix n r ℂ) (W : Matrix r n ℂ) (k : ℕ) :
    (U * W) ^ (k+1) = U * (W * U)^k * W := by
  induction k with
  | zero => simp
  | succ k ih => rw [pow_succ _ (k+1), ih, pow_succ]; simp only [Matrix.mul_assoc]

theorem exp_low_rank_action (U V : Matrix n r ℂ) (b : n → ℂ) :
    exp (U * Vᴴ) *ᵥ b = b + U *ᵥ (phiOne (Vᴴ * U) *ᵥ (Vᴴ *ᵥ b)) := by
  let L := (mulRightLinearMap n ℂ Vᴴ).comp (mulLeftLinearMap r ℂ U)
  have hc : Continuous L := (continuous_const.matrix_mul continuous_id).matrix_mul continuous_const
  have hs := ((phi_summable (Vᴴ * U)).hasSum.map L.toAddMonoidHom hc).tsum_eq
  have he : exp (U * Vᴴ) = 1 + U * phiOne (Vᴴ * U) * Vᴴ := by
    rw [exp_eq_tsum ℂ]
    dsimp only
    apply (expSeries_summable' (𝕂 := ℂ) (U * Vᴴ)).tsum_eq_zero_add.trans
    simp only [Nat.factorial_zero, Nat.cast_one, inv_one, one_smul, pow_zero]
    congr 1
    apply Eq.trans _ hs
    apply tsum_congr
    intro k
    change _ = U * (_ • (Vᴴ * U) ^ k) * Vᴴ
    rw [thin_power, Matrix.mul_smul, Matrix.smul_mul]
  rw [he, Matrix.add_mulVec, Matrix.one_mulVec, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec]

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
