module

public import Structax.ErrorBounds.Product
public import Mathlib.Analysis.CStarAlgebra.Matrix
public import Mathlib.Tactic

public section

/-! # Diagonal products with observed intermediate results

Input slots belong to the query. Witness indices refer to arithmetic results
in the final program. A shared result has the same index at every use.
The norm on a finite vector of entries is the induced 2-norm of its diagonal.
-/

namespace Structax.CheckedProduct

open scoped Classical Matrix.Norms.L2Operator

variable {k w n : ℕ}

structure Factor (k : ℕ) where
  slot : Fin k
  inverse : Bool

abbrev Inputs (k n : ℕ) := Fin k → Fin n → ℝ

noncomputable def target (query : List (Factor k)) (d : Inputs k n) : Fin n → ℝ :=
  (query.map fun f => if f.inverse then (d f.slot)⁻¹ else d f.slot).prod

inductive Term (k w : ℕ) where
  | input (i : Fin k)
  | reciprocal (id : Fin w) (i : Fin k)
  | mul (id : Fin w) (left right : Term k w)

def Term.factors : Term k w → List (Factor k)
  | .input i => [⟨i, false⟩]
  | .reciprocal _ i => [⟨i, true⟩]
  | .mul _ a b => a.factors ++ b.factors

noncomputable def Term.exact (p : Term k w) (d : Inputs k n) : Fin n → ℝ :=
  match p with
  | .input i => d i
  | .reciprocal _ i => (d i)⁻¹
  | .mul _ a b => a.exact d * b.exact d

def Term.read (p : Term k w) (d : Inputs k n) (observed : Inputs w n) : Fin n → ℝ :=
  match p with
  | .input i => d i
  | .reciprocal id _ | .mul id _ _ => observed id

structure Budget where
  upper : ℝ
  error : ℝ

/-- Local error is measured against the actual operands of the multiply.
It includes the discrepancy between exact and returned multiplication. -/
noncomputable def Budget.mul (a b : Budget) (localError : ℝ) : Budget :=
  ⟨a.upper * b.upper,
    localError + (a.error * b.upper + a.upper * b.error + a.error * b.error)⟩

noncomputable def Term.budget (p : Term k w) (d : Inputs k n) (obs : Inputs w n) : Budget :=
  match p with
  | .input i => ⟨‖d i‖, 0⟩
  | .reciprocal id i => ⟨‖(d i)⁻¹‖, ‖obs id - (d i)⁻¹‖⟩
  | .mul id a b =>
    (a.budget d obs).mul (b.budget d obs) ‖obs id - a.read d obs * b.read d obs‖

lemma Term.exact_eq_target (p : Term k w) (d : Inputs k n) :
    p.exact d = target p.factors d := by
  induction p with
  | input i | reciprocal _ i => simp [exact, target, factors]
  | mul _ a b ha hb => simp [exact, factors, ha, hb, target]

lemma Term.sound (p : Term k w) (d : Inputs k n) (obs : Inputs w n) :
    ‖p.exact d‖ ≤ (p.budget d obs).upper ∧
    ‖p.read d obs - p.exact d‖ ≤ (p.budget d obs).error := by
  induction p with
  | input i | reciprocal _ i => simp [budget, exact, read]
  | mul id a b ha hb =>
    dsimp only [budget, Budget.mul, exact, read]
    constructor
    · exact (norm_mul_le _ _).trans
        (mul_le_mul ha.1 hb.1 (norm_nonneg _) ((norm_nonneg _).trans ha.1))
    · exact (norm_sub_le_norm_sub_add_norm_sub _ (a.read d obs * b.read d obs) _).trans
        (add_le_add le_rfl (ErrorBounds.product ha.1 hb.1 ha.2 hb.2))

abbrev Status (k : ℕ) := (Fin k → Bool) → Bool → ℕ

def Implements (query : List (Factor k)) (p : Term k w) (status : Status k) : Prop :=
  p.factors = query ∧ ∀ valid finite, status valid finite = 0 ↔
    (∀ f ∈ query, f.inverse = true → valid f.slot = true) ∧ finite = true

/-- The returned vector has to be the observed output of the same program.
The trace is arbitrary, including intermediate and final rounding errors. -/
def Bounds (query : List (Factor k)) (p : Term k w) (status : Status k) : Prop :=
  ∀ {n : ℕ} (d : Inputs k n) (obs : Inputs w n) (finite : Bool),
    status (fun s => decide (∀ i, d s i ≠ 0)) finite = 0 →
    (∀ f ∈ query, f.inverse = true → ∀ i, d f.slot i ≠ 0) ∧ finite = true ∧
    p.exact d = target query d ∧
    ‖Matrix.diagonal (target query d)‖ ≤ (p.budget d obs).upper ∧
    ‖Matrix.diagonal (p.read d obs - target query d)‖ ≤ (p.budget d obs).error

theorem bounds_of_product {query : List (Factor k)} {p : Term k w} {status : Status k}
    (proof : Implements query p status) : Bounds query p status := by
  intro n d obs finite ok
  obtain ⟨valid, hfin⟩ := (proof.2 _ _).mp ok
  have exactValue : p.exact d = target query d := by rw [← proof.1, p.exact_eq_target]
  refine ⟨fun f hf hi => of_decide_eq_true (valid f hf hi), hfin, exactValue, ?_⟩
  rw [← exactValue, Matrix.l2_opNorm_diagonal, Matrix.l2_opNorm_diagonal]
  exact p.sound d obs

end Structax.CheckedProduct
