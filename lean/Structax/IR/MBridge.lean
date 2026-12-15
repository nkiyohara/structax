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
neither the equation nor the returned register is assumed. `Product` lowers a
diagonal product term to one multiplication per node over diagonal and
reciprocal kernel registers.

`solve_bounds` and `product_bounds` derive the frozen specifications
`CheckedSolve.Bounds` and `CheckedProduct.Bounds` through these programs. The
solve uses only the status half of `CheckedSolve.Solves` and the kernel
identification of the executed value. The equation comes from `Structax.IR.sound`
and the kernel contract. The product uses the factor list and the status of
`CheckedProduct.Implements`. Its exact value comes from `Structax.IR.sound` on
the lowered term, not from `CheckedProduct.Term.exact_eq_target`.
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

/-! ### At every size -/

/-- The original coefficient diagonal and right-hand side of a solve of any size. -/
abbrev Inputs (n m : ℕ) : List Shape := [⟨n, none⟩, rect n m]

/-- The query reads the coefficient once and the right-hand side. -/
def query (n m : ℕ) : Query (Inputs n m) n m := ⟨[.here], .prev .here⟩

/-- The kernel register times the right-hand side, with the finite-result check
on the returned register. -/
def plan (n m : ℕ) : Plan (Inputs n m) (rect n m :: Start (Inputs n m) n) n m :=
  ⟨Program.inputs.bind (.mul (n := n) (k := some m) .here (.prev (.prev .here))),
    ⟨.here, .finite .zero .here 2, .finite .zero .here 2, .finite .zero .here 2⟩⟩

lemma plan_check (n m : ℕ) : check (query n m) (plan n m) = true := by
  simp [check, Structax.IR.check, plan, query, Query.solution, Program.expand,
    Op.expand, Env.bind, Expr.normalize, Expr.act, Status.check, Status.initial]

variable {k : ℕ}

/-- The status half of `CheckedSolve.Solves`: success exactly when the divisor,
residual and finite-result checks pass. -/
def Accepts (status : CheckedSolve.Status k) : Prop :=
  ∀ {n m : ℕ} (d : Fin k → Fin n → ℝ) (residual finite : Fin m → Bool) (j : Fin m),
    status (fun s => decide (∀ i, d s i ≠ 0)) (residual j) (finite j) = 0 ↔
      (∀ s i, d s i ≠ 0) ∧ residual j = true ∧ finite j = true

/-- The status half follows from the frozen contract. -/
theorem Accepts.of_solves {entry : CheckedSolve.Entry k} {status : CheckedSolve.Status k}
    (proof : CheckedSolve.Solves entry status) : Accepts status :=
  fun d residual finite j => (proof d 0 residual finite j).1

/-- On rows that pass the divisor test, the executed value is the reciprocal of
the coefficient times the right-hand side. This identifies the reciprocal kernel
and does not state the solving equation. -/
def Kernel (entry : CheckedSolve.Entry k) : Prop :=
  ∀ (d : Fin k → ℝ) (b : ℝ), (∀ s, d s ≠ 0) →
    entry.value d b = (CheckedSolve.coefficient entry.factors d)⁻¹ * b

lemma coefficient_ne_zero {factors : List (Fin k)} {d : Fin k → ℝ} (hd : ∀ s, d s ≠ 0) :
    CheckedSolve.coefficient factors d ≠ 0 := by
  unfold CheckedSolve.coefficient
  apply List.prod_ne_zero
  simpa only [List.mem_map, not_exists, not_and] using fun s (_ : s ∈ factors) => hd s

/-- The original inputs of one column at its size, with the coefficient in one slot. -/
noncomputable def inputs {n m : ℕ} (a : Fin n → ℝ) (b : Mat n m ℝ) : Env (Val ℝ) (Inputs n m) :=
  Env.bind (Env.bind (fun r => nomatch r) b) (fun i _ => a i)

end Solve

/-! ## A diagonal product in `Structax.IR` -/

namespace Product

open CheckedProduct (Factor)

variable {k w n : ℕ}

/-- The `i`-th of `l` registers of one shape. -/
def slot {s : Shape} : {l : ℕ} → Fin l → Ref (List.replicate l s) s
  | _ + 1, ⟨0, _⟩ => .here
  | _ + 1, ⟨i + 1, h⟩ => .prev (slot ⟨i, Nat.lt_of_succ_lt_succ h⟩)

/-- Bind `l` values of one shape in slot order. -/
def bindAll {F : Shape → Type} {s : Shape} : {l : ℕ} → (Fin l → F s) → Env F (List.replicate l s)
  | 0, _ => fun r => nomatch r
  | _ + 1, f => Env.bind (bindAll fun i => f i.succ) (f 0)

lemma bindAll_slot {F : Shape → Type} {s : Shape} :
    ∀ {l : ℕ} (f : Fin l → F s) (i : Fin l), bindAll f (slot i) = f i
  | _ + 1, _, ⟨0, _⟩ => rfl
  | _ + 1, f, ⟨i + 1, h⟩ => bindAll_slot (fun i => f i.succ) ⟨i, Nat.lt_of_succ_lt_succ h⟩

/-- Each input slot has a diagonal register and a reciprocal kernel register. -/
abbrev Inputs (k n : ℕ) : List Shape := List.replicate (k + k) (rect n n)

/-- The register of one factor of the query. -/
def register (f : Factor k) : Ref (Inputs k n) (rect n n) :=
  slot (if f.inverse then Fin.natAdd k f.slot else Fin.castAdd k f.slot)

/-- One factor as an operator on the registers. -/
def atom (f : Factor k) : Expr (Inputs k n) (rect n n) := .input (register f)

/-- The query: the product of its factors in order. -/
def chain : Factor k → List (Factor k) → Expr (Inputs k n) (rect n n)
  | f, [] => atom f
  | f, g :: gs => .mul (atom f) (chain g gs)

lemma act_chain (g : Factor k) (gs : List (Factor k)) :
    ∀ (f : Factor k) (fs : List (Factor k)),
      (chain (n := n) f fs).act (chain g gs) = chain f (fs ++ g :: gs)
  | f, [] => by simp [chain, atom, Expr.act]
  | f, f' :: fs => by simp [chain, atom, Expr.act, act_chain g gs f' fs]

lemma normalize_chain : ∀ (f : Factor k) (fs : List (Factor k)),
    (chain (n := n) f fs).normalize = chain f fs
  | f, [] => by simp [chain, atom, Expr.normalize]
  | f, g :: gs => by simp [chain, atom, Expr.normalize, Expr.act, normalize_chain g gs]

/-- The diagonal of each slot, then the reciprocal kernel of each slot. -/
noncomputable def registers (d : CheckedProduct.Inputs k n) : Env (Val ℝ) (Inputs k n) :=
  bindAll (Fin.append (α := Val ℝ (rect n n)) (fun i => Matrix.diagonal (d i))
    fun i => (Reciprocal.guarded (d i)).matrix)

/-- The value of one factor. -/
noncomputable def value (d : CheckedProduct.Inputs k n) (f : Factor k) : Fin n → ℝ :=
  if f.inverse then (d f.slot)⁻¹ else d f.slot

lemma eval_atom {d : CheckedProduct.Inputs k n} {f : Factor k}
    (hf : f.inverse = true → ∀ i, d f.slot i ≠ 0) :
    (atom f).eval (registers d) = Matrix.diagonal (value d f) := by
  simp only [atom, register, registers, value, Expr.eval, bindAll_slot]
  cases hi : f.inverse
  · simp [Fin.append_left]
  · simp only [ite_true, Fin.append_right, Reciprocal.matrix]
    congr 1
    funext i
    exact Reciprocal.guarded_entries (hf hi i)

lemma eval_chain {d : CheckedProduct.Inputs k n} :
    ∀ (f : Factor k) (fs : List (Factor k)),
      (∀ g ∈ f :: fs, g.inverse = true → ∀ i, d g.slot i ≠ 0) →
      (chain f fs).eval (registers d) = Matrix.diagonal (CheckedProduct.target (f :: fs) d)
  | f, [], h => by
    show (atom f).eval (registers d) = _
    rw [eval_atom (h f (by simp))]
    simp [CheckedProduct.target, value]
  | f, g :: gs, h => by
    show (atom f).eval (registers d) * (chain g gs).eval (registers d) = _
    rw [eval_atom (h f (by simp)), eval_chain g gs (fun x hx => h x (by simp [hx])),
      Matrix.diagonal_mul_diagonal]
    congr 1

/-- Every product term lowers to a program in `Structax.IR` that extends a given
one by a multiplication per product node. The returned register expands to the
product of the factors of the term in order, and it evaluates to the exact term
on the diagonal and reciprocal kernel registers. -/
lemma lowering : ∀ (p : CheckedProduct.Term k w) {Δ : List Shape} (P : Program (Inputs k n) Δ)
    (e : ∀ {t : Shape}, Ref (Inputs k n) t → Ref Δ t),
    (∀ {t : Shape} (r : Ref (Inputs k n) t), P.expand (e r) = .input r) →
    ∃ (Δ' : List Shape) (P' : Program (Inputs k n) Δ') (lift : ∀ {t : Shape}, Ref Δ t → Ref Δ' t)
      (out : Ref Δ' (rect n n)), (∀ {t : Shape} (r : Ref Δ t), P'.expand (lift r) = P.expand r) ∧
      ∃ f fs, p.factors = f :: fs ∧ (P'.expand out).normalize = chain f fs ∧
        ∀ d : CheckedProduct.Inputs k n, (∀ g ∈ p.factors, g.inverse = true → ∀ i, d g.slot i ≠ 0) →
          (P'.expand out).eval (registers d) = Matrix.diagonal (p.exact d)
  | .input i, Δ, P, e, he => by
    refine ⟨Δ, P, fun r => r, e (register ⟨i, false⟩), fun _ => rfl, ⟨i, false⟩, [], rfl,
      by rw [he]; rfl, fun d _ => ?_⟩
    rw [he]
    show (atom _).eval (registers d) = _
    rw [eval_atom (fun hi => absurd hi (by simp))]
    simp [value, CheckedProduct.Term.exact]
  | .reciprocal _ i, Δ, P, e, he => by
    refine ⟨Δ, P, fun r => r, e (register ⟨i, true⟩), fun _ => rfl, ⟨i, true⟩, [], rfl,
      by rw [he]; rfl, fun d h => ?_⟩
    rw [he]
    show (atom _).eval (registers d) = _
    rw [eval_atom (h ⟨i, true⟩ (by simp [CheckedProduct.Term.factors]))]
    simp [value, CheckedProduct.Term.exact]
  | .mul _ a b, _, P, e, he => by
    obtain ⟨ΔA, PA, liftA, outA, hA, f, fs, hf, nA, eA⟩ := lowering a P e he
    obtain ⟨ΔB, PB, liftB, outB, hB, g, gs, hg, nB, eB⟩ :=
      lowering b PA (fun r => liftA (e r)) (fun r => (hA (e r)).trans (he r))
    have hx : (PB.bind (.mul (liftB outA) outB)).expand .here =
        Expr.mul (PA.expand outA) (PB.expand outB) := by
      show Expr.mul (PB.expand (liftB outA)) (PB.expand outB) = _
      rw [hB]
    refine ⟨rect n n :: ΔB, PB.bind (.mul (liftB outA) outB), fun r => .prev (liftB (liftA r)),
      .here, fun r => (hB (liftA r)).trans (hA r), f, fs ++ g :: gs,
      by simp [CheckedProduct.Term.factors, hf, hg], ?_, fun d h => ?_⟩
    · rw [hx]
      show Expr.act (PA.expand outA).normalize (PB.expand outB).normalize = _
      rw [nA, nB, act_chain]
    · rw [hx]
      show (PA.expand outA).eval (registers d) * (PB.expand outB).eval (registers d) = _
      rw [eA d (fun g hg => h g (by simp [CheckedProduct.Term.factors, hg])),
        eB d (fun g hg => h g (by simp [CheckedProduct.Term.factors, hg])),
        Matrix.diagonal_mul_diagonal]
      rfl

/-- The executed term equals the query value. Exact agreement comes from the
decided check of the lowered program and shared execution through `Program.run`. -/
lemma exact_eq {query : List (Factor k)} {p : CheckedProduct.Term k w} (hq : p.factors = query)
    {d : CheckedProduct.Inputs k n} (hv : ∀ f ∈ query, f.inverse = true → ∀ i, d f.slot i ≠ 0) :
    p.exact d = CheckedProduct.target query d := by
  subst hq
  obtain ⟨Δ, P, -, out, -, f, fs, hp, hn, he⟩ := lowering (n := n) p .inputs (fun r => r) fun _ => rfl
  have hc : Structax.IR.check P (.cons (chain f fs) .nil)
      (.cons (⟨out, .finite .zero out 2, .finite .zero out 2, .finite .zero out 2⟩ :
        Output Δ (rect n n)) .nil) = true := by
    simp [Structax.IR.check, Status.check, Status.initial, normalize_chain, hn]
  obtain ⟨same, -, -⟩ := Structax.IR.sound _ _ _ hc (registers d) (fun _ _ => true)
  have run : P.run (registers d) out = Matrix.diagonal (p.exact d) :=
    (congrFun (congrFun (Program.eval_expand P (registers d)) _) out).symm.trans (he d hv)
  rw [hp] at hv ⊢
  apply Matrix.diagonal_injective
  rw [← run, same, eval_chain f fs hv]

end Product

/-- The frozen diagonal solve specification, derived through the generic plan.
The solving equation comes from `Structax.IR.sound` and the reciprocal kernel
contract, not from `CheckedSolve.Solves`. -/
theorem solve_bounds {k : ℕ} {entry : CheckedSolve.Entry k} {status : CheckedSolve.Status k}
    (accepts : Solve.Accepts status) (kernel : Solve.Kernel entry) :
    CheckedSolve.Bounds entry status := by
  intro n m d b y residual finite j ε a ok he hc
  obtain ⟨valid, res, fin⟩ := (accepts d residual finite j).mp ok
  have hn (i : Fin n) : a i ≠ 0 := Solve.coefficient_ne_zero fun s => valid s i
  have hcoef : (Solve.query n m).coefficient (Solve.inputs a b) = a :=
    funext fun i => mul_one (a i)
  have g := Solve.guarantees_of_check (Solve.query n m) (Solve.plan n m) (Solve.plan_check n m)
    (Solve.inputs a b) (fun _ c => if h : c.val < m then finite ⟨c.val, h⟩ else true) (residual j) j
    (by simp [hcoef, Solve.code, Solve.Tests.code, Solve.plan, Status.eval, hn, res, fin])
    he (fun i => y i j) (by rw [hcoef]; exact hc)
  rw [hcoef] at g
  have hx : (fun i => entry.value (fun s => d s i) (b i j)) = fun i =>
      (Solve.plan n m).program.run (Solve.initial (Solve.inputs a b) (Reciprocal.guarded a))
        (Solve.plan n m).output.value i j := by
    funext i
    rw [kernel _ _ fun s => valid s i]
    show (a i)⁻¹ * b i j = (Matrix.diagonal (Reciprocal.guarded a).entries * @id (Mat n m ℝ) b) i j
    rw [Matrix.diagonal_mul, Reciprocal.guarded_entries (hn i)]
    rfl
  rw [hx]
  exact g

/-- The frozen diagonal product specification. The exact value comes from the
lowered program through `Structax.IR.sound`, and the observed trace bounds the
returned vector. -/
theorem product_bounds {k w : ℕ} {query : List (CheckedProduct.Factor k)}
    {p : CheckedProduct.Term k w} {status : CheckedProduct.Status k}
    (proof : CheckedProduct.Implements query p status) : CheckedProduct.Bounds query p status := by
  intro n d obs finite ok
  obtain ⟨valid, hfin⟩ := (proof.2 _ _).mp ok
  have hv : ∀ f ∈ query, f.inverse = true → ∀ i, d f.slot i ≠ 0 :=
    fun f hf hi => of_decide_eq_true (valid f hf hi)
  have exactValue := Product.exact_eq proof.1 hv
  refine ⟨hv, hfin, exactValue, ?_⟩
  exact compose_product (o := ⟨CheckedProduct.target query d, p.exact d, p.read d obs,
    p.budget d obs⟩) (fun _ => exactValue) ok (p.sound d obs)

end Structax.IR.MBridge
