module

public import Structax.IR.DiagonalKernel
public import Structax.CheckedSolve
public import Structax.CheckedProduct
import all Structax.IR
import all Structax.IR.Kernel
import all Structax.IR.DiagonalKernel
import all Structax.ErrorBounds.Diagonal
import all Structax.CheckedSolve
import all Structax.CheckedProduct

@[expose] public section

/-!
# Composing exact agreement with checks on the returned bits

A numerical guarantee about a returned column combines two independent facts.
Exact agreement says that, on a successful column, the program value solves the
original query. The rational check says that the actual returned bits have a
small residual on the original system. Neither fact implies the other, and the
check alone is not enough: `accepted_alone` refutes it for a returned column
that is not tied to the program.

`Boundary` names the three values exposed at the query boundary. The coefficient
and the right-hand side come from the original inputs and the exact entries from
the returned register. `compose` joins agreement on success with the check.

`Solve` instantiates the boundary with a program in `Structax.IR`. The reciprocal
kernel of `Structax.IR.DiagonalKernel` is bound ahead of the inputs. Shared
execution through `Program.run` and `IR.Agrees` supplies the exact entries, so
neither the equation nor the returned register is assumed.

`solve_bounds` and `product_bounds` derive the frozen specifications
`CheckedSolve.Bounds` and `CheckedProduct.Bounds` through this core, without
using `bounds_of_solve` or `bounds_of_product`.
-/

namespace Structax.IR.MBridge

open Structax.ErrorBounds
open scoped Matrix.Norms.L2Operator

variable {n m : ℕ}

/-- One column at the query boundary. The coefficient and the right-hand side
are read from the original inputs. The exact entries are those of the returned
register of the same program. -/
structure Boundary (n : ℕ) where
  coefficient : Fin n → ℝ
  rhs : Fin n → ℝ
  exact : Fin n → ℝ

/-- Exact agreement: a nonzero coefficient and the original diagonal equation. -/
def Boundary.Solves (c : Boundary n) : Prop :=
  (∀ i, c.coefficient i ≠ 0) ∧ ∀ i, c.coefficient i * c.exact i = c.rhs i

/-- Exact agreement on a successful column and the rational check on any returned
column give both guarantees for the original system. -/
theorem compose {c : Boundary n} {status : ℕ} {ε : ℝ} (agrees : status = 0 → c.Solves)
    (ok : status = 0) (he : 0 ≤ ε) {y : Fin n → ℝ} (hc : accepted ε c.coefficient c.rhs y) :
    guarantees ε c.coefficient c.rhs y c.exact :=
  diagonal_bounds (agrees ok).1 (agrees ok).2 he hc

/-- The rational check alone cannot replace agreement. Here a returned column of
zeros passes it exactly, yet its distance to an unrelated exact value is one. -/
theorem accepted_alone :
    ¬ ∀ (c : Boundary 1) (y : Fin 1 → ℝ), accepted 0 c.coefficient c.rhs y →
      guarantees 0 c.coefficient c.rhs y c.exact := by
  intro h
  have hg := h ⟨fun _ => 1, 0, fun _ => 1⟩ 0 (by simp [accepted, within, residualSq])
  simp only [guarantees] at hg
  have hf := hg.2
  simp [EuclideanSpace.real_norm_sq_eq, residualSq] at hf
  linarith

/-- One diagonal product at the query boundary. The target is the query value
on the original inputs, the exact entries are those of the program and `read`
is the returned vector of the observed execution. -/
structure Observed (n : ℕ) where
  target : Fin n → ℝ
  exact : Fin n → ℝ
  read : Fin n → ℝ
  budget : CheckedProduct.Budget

/-- The numerical transfer through the observed trace. It holds regardless of
the reported status. -/
def Observed.Transfers (o : Observed n) : Prop :=
  ‖o.exact‖ ≤ o.budget.upper ∧ ‖o.read - o.exact‖ ≤ o.budget.error

/-- Agreement on success and the observed transfer bound the returned product. -/
theorem compose_product {o : Observed n} {status : ℕ} (agrees : status = 0 → o.exact = o.target)
    (ok : status = 0) (transfer : o.Transfers) :
    ‖Matrix.diagonal o.target‖ ≤ o.budget.upper ∧
      ‖Matrix.diagonal (o.read - o.target)‖ ≤ o.budget.error := by
  rw [Matrix.l2_opNorm_diagonal, Matrix.l2_opNorm_diagonal, ← agrees ok]
  exact transfer

/-- The transfer alone says nothing about the query value. -/
theorem transfer_alone :
    ¬ ∀ o : Observed 1, o.Transfers → ‖Matrix.diagonal (o.read - o.target)‖ ≤ o.budget.error := by
  intro h
  have hb := h ⟨fun _ => 1, 0, 0, ⟨0, 0⟩⟩ (by simp [Observed.Transfers])
  rw [Matrix.l2_opNorm_diagonal] at hb
  have hz := congrFun (norm_le_zero_iff.mp hb) 0
  norm_num at hz

/-- The frozen diagonal solve specification, derived through the boundary. -/
theorem solve_bounds {k : ℕ} {entry : CheckedSolve.Entry k} {status : CheckedSolve.Status k}
    (proof : CheckedSolve.Solves entry status) : CheckedSolve.Bounds entry status := by
  intro n m d b y residual finite j ε a ok he hc
  obtain ⟨checks, equation⟩ := proof d b residual finite j
  have hn (i : Fin n) : a i ≠ 0 := by
    unfold a CheckedSolve.coefficient
    apply List.prod_ne_zero
    simpa only [List.mem_map, not_exists, not_and] using
      (fun s (_ : s ∈ entry.factors) => (checks.mp ok).1 s i)
  exact compose (c := ⟨a, fun i => b i j, fun i => entry.value (fun s => d s i) (b i j)⟩)
    (fun h => ⟨hn, equation h⟩) ok he hc

/-- The frozen diagonal product specification, derived through the boundary. -/
theorem product_bounds {k w : ℕ} {query : List (CheckedProduct.Factor k)}
    {p : CheckedProduct.Term k w} {status : CheckedProduct.Status k}
    (proof : CheckedProduct.Implements query p status) : CheckedProduct.Bounds query p status := by
  intro n d obs finite ok
  obtain ⟨valid, hfin⟩ := (proof.2 _ _).mp ok
  have exactValue : p.exact d = CheckedProduct.target query d := by
    rw [← proof.1, p.exact_eq_target]
  refine ⟨fun f hf hi => of_decide_eq_true (valid f hf hi), hfin, exactValue, ?_⟩
  exact compose_product (o := ⟨CheckedProduct.target query d, p.exact d, p.read d obs,
    p.budget d obs⟩) (fun _ => exactValue) ok (p.sound d obs)

/-! ## A diagonal solve in `Structax.IR` -/

namespace Solve

variable {Γ Δ : List Shape} {K : Type} [RCLike K]

/-- The query reads only original input slots: the diagonal factors of the
coefficient in order, with repetitions, and the right-hand side. -/
structure Query (Γ : List Shape) (n m : ℕ) where
  factors : List (Ref Γ ⟨n, none⟩)
  rhs : Ref Γ (rect n m)

/-- The reciprocal kernel's register precedes the original inputs. -/
abbrev Start (Γ : List Shape) (n : ℕ) := rect n n :: Γ

/-- The diagonal of the original coefficient. -/
noncomputable def Query.coefficient {n m : ℕ} (q : Query Γ n m) (ρ : Env (Val K) Γ)
    (i : Fin n) : K :=
  (q.factors.map fun f => ρ f i 0).prod

/-- The solution reads the kernel register and the original right-hand side. -/
def Query.solution {n m : ℕ} (q : Query Γ n m) : Expr (Start Γ n) (rect n m) :=
  .mul (.input .here) (.input (.prev q.rhs))

/-- Bind the kernel result ahead of the original inputs. -/
noncomputable def initial (ρ : Env (Val K) Γ) (w : Reciprocal n K) : Env (Val K) (Start Γ n) :=
  Env.bind (s := rect n n) ρ w.matrix

/-- The program and its one returned output with guard, status and mask. -/
structure Plan (Γ Δ : List Shape) (n m : ℕ) where
  program : Program (Start Γ n) Δ
  output : Output Δ (rect n m)

/-- The shared checker of `Structax.IR` decides agreement with the solution. -/
def check {n m : ℕ} (q : Query Γ n m) (p : Plan Γ Δ n m) : Bool :=
  Structax.IR.check p.program (.cons q.solution .nil) (.cons p.output .nil)

/-- The divisor and residual tests of one column. -/
structure Tests where
  valid : Bool
  residual : Bool

def Tests.code (t : Tests) : ℕ := if t.valid && t.residual then 0 else 2

/-- The column status joins both tests with the finite-result status of the
returned register in the final program. -/
def code {n m : ℕ} (t : Tests) (p : Plan Γ Δ n m) (tests : FiniteTests Δ) (j : Fin m) : ℕ :=
  max t.code (p.output.status.eval tests j)

/-- The boundary of one column: inputs on one side, the returned register on the other. -/
noncomputable def boundary {n m : ℕ} (q : Query Γ n m) (p : Plan Γ Δ n m) (ρ : Env (Val ℝ) Γ)
    (w : Reciprocal n ℝ) (j : Fin m) : Boundary n :=
  ⟨q.coefficient ρ, fun i => ρ q.rhs i j, fun i => p.program.run (initial ρ w) p.output.value i j⟩

lemma tests_of_code {n m : ℕ} {t : Tests} {p : Plan Γ Δ n m} {tests : FiniteTests Δ} {j : Fin m}
    (ok : code t p tests j = 0) : t.valid = true ∧ p.output.status.eval tests j = 0 := by
  have h1 : t.code = 0 := Nat.eq_zero_of_le_zero ((le_max_left _ _).trans ok.le)
  refine ⟨?_, Nat.eq_zero_of_le_zero ((le_max_right _ _).trans ok.le)⟩
  unfold Tests.code at h1
  cases hv : t.valid <;> simp_all

/-- A successful column reports the exact register entries unmasked. -/
theorem observed {n m : ℕ} (q : Query Γ n m) (p : Plan Γ Δ n m) (ρ : Env (Val K) Γ)
    (w : Reciprocal n K) (tests : FiniteTests Δ) (t : Tests)
    (agrees : Agrees p.program (initial ρ w) tests (.cons q.solution .nil) (.cons p.output .nil))
    (j : Fin m) (ok : code t p tests j = 0) :
    p.output.column (p.program.run (initial ρ w)) tests j =
      ⟨0, 0, some (fun i => p.program.run (initial ρ w) p.output.value i j)⟩ := by
  obtain ⟨value, columns, -⟩ := agrees
  have status := (tests_of_code ok).2
  have hc := columns j
  have finite : tests p.output.value j = true := by
    have h := congrArg Structax.IR.Column.status hc
    simp only [Output.column, Expr.column] at h
    by_contra hf
    simp only [Bool.not_eq_true] at hf
    simp [hf, status] at h
  rw [hc]
  simp only [Expr.column, finite, ite_true, value]

/-- IR agreement, a successful status and the rational check on the returned bits
give both guarantees for the original diagonal system. The kernel's exact
equation is needed only when the divisor test passes. -/
theorem guarantees_of_agrees {n m : ℕ} (q : Query Γ n m) (p : Plan Γ Δ n m)
    (ρ : Env (Val ℝ) Γ) (w : Reciprocal n ℝ) (tests : FiniteTests Δ) (t : Tests)
    (agrees : Agrees p.program (initial ρ w) tests (.cons q.solution .nil) (.cons p.output .nil))
    (premise : t.valid = true → w.Contracts (q.coefficient ρ))
    (j : Fin m) (ok : code t p tests j = 0) {ε : ℝ} (he : 0 ≤ ε) (y : Fin n → ℝ)
    (hc : accepted ε (q.coefficient ρ) (fun i => ρ q.rhs i j) y) :
    guarantees ε (q.coefficient ρ) (fun i => ρ q.rhs i j) y
      (fun i => p.program.run (initial ρ w) p.output.value i j) := by
  refine compose (c := boundary q p ρ w j) (status := code t p tests j) (fun h => ?_) ok he hc
  have hw := premise (tests_of_code h).1
  obtain ⟨value, -, -⟩ := agrees
  refine ⟨Reciprocal.ne_zero hw, fun i => ?_⟩
  have e : p.program.run (initial ρ w) p.output.value i j = w.entries i * ρ q.rhs i j :=
    (congrFun (congrFun value i) j).trans (Matrix.diagonal_mul w.entries (ρ q.rhs) i j)
  change q.coefficient ρ i * p.program.run (initial ρ w) p.output.value i j = ρ q.rhs i j
  rw [e, ← mul_assoc, hw i, one_mul]

/-- From the decided check alone: the divisor test is the actual predicate on the
inputs and the guarded kernel discharges its own premise. -/
theorem guarantees_of_check {n m : ℕ} (q : Query Γ n m) (p : Plan Γ Δ n m)
    (hq : check q p = true) (ρ : Env (Val ℝ) Γ) (tests : FiniteTests Δ) (residual : Bool)
    (j : Fin m) (ok : code ⟨decide (∀ i, q.coefficient ρ i ≠ 0), residual⟩ p tests j = 0)
    {ε : ℝ} (he : 0 ≤ ε) (y : Fin n → ℝ)
    (hc : accepted ε (q.coefficient ρ) (fun i => ρ q.rhs i j) y) :
    guarantees ε (q.coefficient ρ) (fun i => ρ q.rhs i j) y
      (fun i => p.program.run (initial ρ (Reciprocal.guarded (q.coefficient ρ)))
        p.output.value i j) :=
  guarantees_of_agrees q p ρ _ tests _ (Structax.IR.sound _ _ _ hq _ tests)
    (fun h => Reciprocal.guarded_contracts (of_decide_eq_true h)) j ok he y hc

end Solve

end Structax.IR.MBridge
