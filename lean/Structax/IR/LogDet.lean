module

public import Structax.IR.Woodbury
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.LinearAlgebra.Matrix.SchurComplement
public import Mathlib.LinearAlgebra.Matrix.PosDef
public import Mathlib.LinearAlgebra.Matrix.Block
import Mathlib.Algebra.Order.Star.Real
import all Structax.IR.Woodbury

public section

/-! # Log determinant from the factors of the selected Woodbury system

The diagonal and the permutation are read from the *same* factorization
witness used for substitution. No inverse or triangular solve is required on
the determinant path. In particular nonsingular pivots follow from the
positive determinant and the factorization, even when every RHS fails.
-/

namespace Structax.IR.Woodbury.Joint

open scoped Matrix

variable {Γ Δ Ω : List Shape} {n r m : ℕ} {G : Type}

/-- Scalar reductions at the two possible factorization boundaries. -/
inductive Scalar where
  | literal (z : ℤ)
  | logBase | logPositive | logLower | logUpper
  | phaseBase | phaseUpper | parity
  | add (x y : Scalar) | mul (x y : Scalar)
  deriving DecidableEq

noncomputable def phase (d : Fin n → ℝ) : ℝ :=
  ∏ i, d i / (if 0 < |d i| then |d i| else 1)

noncomputable def parity (w : PivotedSolve r m ℝ) : ℝ :=
  ((Equiv.Perm.sign w.rows : ℤ) : ℝ)

noncomputable def Scalar.eval (d : Fin n → ℝ) (w : PivotedSolve r m ℝ) : Scalar → ℝ
  | .literal z => z
  | .logBase => ∑ i, Real.log |d i|
  | .logPositive => ∑ i, Real.log (if 0 < d i then d i else 1)
  | .logLower => ∑ i, Real.log |w.lower i i|
  | .logUpper => ∑ i, Real.log |w.upper i i|
  | .phaseBase => phase d
  | .phaseUpper => phase w.upper.diag
  | .parity => Joint.parity w
  | .add x y => x.eval d w + y.eval d w
  | .mul x y => x.eval d w * y.eval d w

inductive Method where
  | lu | chol
  deriving DecidableEq

def Method.logValue : Method → Scalar
  | .lu => .add .logBase (.add (.literal 0) .logUpper)
  | .chol => .add (.add (.literal 0) .logPositive) (.mul (.literal 2) .logLower)

def Method.signTest : Method → Option Scalar
  | .lu => some (.mul .phaseBase (.mul (.mul .parity (.literal 1)) .phaseUpper))
  | .chol => none

/-- The LU query promises positivity of the full matrix. The Gram query
only promises a positive base. Its update must be a checked transpose pair. -/
def Method.admits (method : Method) (q : Query Γ n r m) : Bool :=
  match method with
  | .lu => true
  | .chol => decide (q.right.normalize = q.left.trans.normalize)

def FactorSpec (method : Method) (q : Query Γ n r m) (p : Plan Γ Δ Ω n r m G)
    (ρ : Env (Val ℝ) Γ) (w : PivotedSolve r m ℝ) : Prop :=
  let core := p.prepare.run (initial q ρ) p.core
  w.lower * w.upper = core.submatrix w.rows id ∧ w.lower.IsLowerTriangular ∧
    match method with
    | .lu => (coefficient q ρ).PosDef ∧ (∀ i, diagonal q ρ i ≠ 0) ∧
        (∀ i, w.lower i i = 1) ∧ w.upper.IsUpperTriangular
    | .chol => (∀ i, 0 < diagonal q ρ i) ∧ w.rows = 1 ∧ w.upper = w.lowerᵀ

private lemma det_core (q : Query Γ n r m) (p : Plan Γ Δ Ω n r m G)
    (accepted : arithmetic q p = true) (ρ : Env (Val ℝ) Γ) (hd : ∀ i, diagonal q ρ i ≠ 0) :
    (coefficient q ρ).det =
      (∏ i, diagonal q ρ i) * (p.prepare.run (initial q ρ) p.core).det := by
  have h : IsUnit (Matrix.diagonal (diagonal q ρ)).det := by
    rw [Matrix.det_diagonal, isUnit_iff_ne_zero, Finset.prod_ne_zero_iff]
    exact fun i _ => hd i
  have inv : Matrix.diagonal (diagonal q ρ) *
      Matrix.diagonal (fun i => (diagonal q ρ i)⁻¹) = 1 := by
    rw [Matrix.diagonal_mul_diagonal]
    simp only [mul_inv_cancel₀ (hd _), Matrix.diagonal_one]
  rw [coefficient, Matrix.det_add_mul _ _ h, Matrix.det_diagonal,
    Matrix.inv_eq_right_inv inv, Matrix.mul_assoc, core_eq q p accepted]

private lemma phase_prod (d : Fin n → ℝ) (h : ∀ i, d i ≠ 0) :
    phase d = (∏ i, d i) / |∏ i, d i| := by
  simp only [phase, ite_eq_left (abs_pos.mpr (h _)), Finset.prod_div_distrib, Finset.abs_prod]

private lemma log_diag (d : Fin n → ℝ) (h : ∀ i, d i ≠ 0) :
    (∑ i, Real.log |d i|) = Real.log (∏ i, d i) := by
  rw [Real.log_prod (fun i _ => h i)]
  simp only [Real.log_abs]

private lemma lu_sign (d : Fin n → ℝ) (w : PivotedSolve r m ℝ)
    (hd : ∀ i, d i ≠ 0) (hu : ∀ i, w.upper i i ≠ 0)
    (hp : |parity w| = 1)
    (pos : 0 < (∏ i, d i) * (parity w * ∏ i, w.upper i i)) :
    phase d * (parity w * phase w.upper.diag) = 1 := by
  rw [phase_prod d hd, phase_prod w.upper.diag hu]
  have e := div_self (ne_of_gt pos)
  nth_rw 2 [← abs_of_pos pos] at e
  rw [abs_mul, abs_mul (parity w), hp, one_mul] at e
  rw [← mul_div_assoc, div_mul_div_comm]
  exact e

/-- Magnitude and sign of the scalar reduction, without assuming the
determinant lemma, the determinant of the core or a successful solve. -/
theorem logdet (method : Method) (q : Query Γ n r m) (p : Plan Γ Δ Ω n r m G)
    (accepted : arithmetic q p = true) (admitted : method.admits q = true)
    (ρ : Env (Val ℝ) Γ) (w : PivotedSolve r m ℝ) (h : FactorSpec method q p ρ w) :
    (coefficient q ρ).PosDef ∧
    method.logValue.eval (diagonal q ρ) w = Real.log (coefficient q ρ).det ∧
    ∀ test ∈ method.signTest, test.eval (diagonal q ρ) w = 1 := by
  obtain ⟨factored, hl, spec⟩ := h
  have factor := congrArg Matrix.det factored
  rw [Matrix.det_mul, Matrix.det_of_isLowerTriangular _ hl] at factor
  cases method with
  | lu =>
    obtain ⟨pd, hd, unit, upper⟩ := spec
    have hp : |parity w| = 1 := by
      rcases Int.units_eq_one_or (Equiv.Perm.sign w.rows) with e | e <;> simp [parity, e]
    have hsq : parity w * parity w = 1 := by
      rw [← sq, ← sq_abs, hp, one_pow]
    rw [Matrix.det_permute, Matrix.det_of_isUpperTriangular upper] at factor
    simp only [unit, Finset.prod_const_one, one_mul] at factor
    have det := det_core q p accepted ρ hd
    rw [← one_mul (p.prepare.run (initial q ρ) p.core).det, ← hsq, mul_assoc (parity w),
      show parity w * _ = _ from factor.symm] at det
    have pos := pd.det_pos
    rw [det] at pos
    have hu : ∀ i, w.upper i i ≠ 0 := by
      have nz := (mul_ne_zero_iff.mp (mul_ne_zero_iff.mp (ne_of_gt pos)).2).2
      exact fun i => Finset.prod_ne_zero_iff.mp nz i (Finset.mem_univ i)
    refine ⟨pd, ?_, ?_⟩
    · have nz := mul_ne_zero_iff.mp (ne_of_gt pos)
      rw [det, Real.log_mul nz.1 nz.2, Real.log_mul (mul_ne_zero_iff.mp nz.2).1
        (mul_ne_zero_iff.mp nz.2).2, ← Real.log_abs (parity w), hp]
      simp only [Method.logValue, Scalar.eval, Int.cast_zero, Real.log_one, zero_add,
        log_diag _ hd, log_diag _ hu]
    · simpa [Method.signTest, Scalar.eval] using lu_sign _ w hd hu hp pos
  | chol =>
    obtain ⟨positive, rows, trans⟩ := spec
    have hd := fun i => ne_of_gt (positive i)
    have adj : q.right.eval ρ = (q.left.eval ρ)ᴴ := by
      have eq := Expr.match_sound _ _ (of_decide_eq_true admitted) ρ
      simpa only [Expr.eval, Matrix.conjTranspose_eq_transpose_of_trivial] using eq
    have pd : (coefficient q ρ).PosDef := by
      rw [coefficient, adj]
      exact (Matrix.PosDef.diagonal positive).add_posSemidef
        (Matrix.posSemidef_self_mul_conjTranspose _)
    rw [rows, trans, Matrix.det_transpose, Matrix.det_of_isLowerTriangular _ hl,
      Matrix.det_permute, Equiv.Perm.sign_one] at factor
    simp only [Units.val_one, Int.cast_one, one_mul, ← sq] at factor
    have det := det_core q p accepted ρ hd
    rw [← factor] at det
    have pos := pd.det_pos
    rw [det] at pos
    have nz := mul_ne_zero_iff.mp (ne_of_gt pos)
    have hl' : ∀ i, w.lower i i ≠ 0 := by
      have nonzero : (∏ i, w.lower i i) ≠ 0 := fun e => nz.2 (by rw [e, sq, zero_mul])
      exact fun i => Finset.prod_ne_zero_iff.mp nonzero i (Finset.mem_univ i)
    refine ⟨pd, ?_, by simp [Method.signTest]⟩
    rw [det, Real.log_mul nz.1 nz.2, Real.log_pow, ← log_diag _ hl',
      Real.log_prod (fun i _ => hd i)]
    simp only [Method.logValue, Scalar.eval, ite_eq_left (positive _), Int.cast_zero, zero_add,
      Int.cast_ofNat, Nat.cast_ofNat]

end Structax.IR.Woodbury.Joint
