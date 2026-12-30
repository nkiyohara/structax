module

public import Structax.IR.Block
public import Structax.IR.DiagonalKernel
public import Structax.IR.KroneckerPencil
import all Structax.IR
import all Structax.IR.Kernel
import all Structax.IR.Factor
import all Structax.IR.Block
import all Structax.IR.DiagonalKernel
import all Structax.IR.KroneckerPencil

@[expose] public section

/-! Relational SSA semantics, unified `success_cone`, and local derivation contracts. -/
namespace Structax.IR.Relational
open scoped Matrix
open Block (blocks stack upperRows lowerRows col_stack col_upperRows col_lowerRows
  blocks_mul_stack stack_rows)
open KroneckerPencil (Cast Claim Machine View flatPage leadPage turnedPage flat_to_lead
  lead_to_turned turned_to_flat leadPage_mul turnedPage_mul flatPage_kron kron skip)
variable {S Ω : List Shape} {K : Type}
abbrev toMat {r c : ℕ} (x : Val K (rect r c)) : Mat r c K := x
def Program.Holds [RCLike K] :
    {Δ : List Shape} → Program S Δ → Env (Val K) S → Env (Val K) Δ → Prop
  | _, .inputs, σ, env => ∀ {s} (r : Ref S s), env r = σ r
  | _, .bind prev op, σ, env =>
      Program.Holds prev σ (fun r => env (.prev r)) ∧ env .here = op.run (fun r => env (.prev r))
theorem Program.holds_iff {Δ : List Shape} [RCLike K]
    (p : Program S Δ) (σ : Env (Val K) S) (env : Env (Val K) Δ) :
    Program.Holds p σ env ↔ @Eq (Env (Val K) Δ) env (p.run σ) := by
  induction p with
  | inputs => exact ⟨fun h => funext fun _ => funext fun r => h r, fun h _ r => by rw [h]; rfl⟩
  | bind prev op ih =>
    constructor
    · rintro ⟨hprev, hhere⟩
      have prevEq : @Eq (Env (Val K) _) (fun {s} r => env (.prev r)) (prev.run σ) := (ih _).mp hprev
      funext s r; cases r with
      | here => dsimp only at hhere; rw [hhere, prevEq]; rfl
      | prev r => exact congrFun (congrFun prevEq _) r
    · intro h
      have h' : ∀ {s} (r : Ref _ s), env r = (prev.bind op).run σ r := fun r => congrFun (congrFun h _) r
      have heq : @Eq (Env (Val K) _) (fun {s} r => env (.prev r)) (prev.run σ) := funext fun _ => funext fun r => h' (.prev r)
      exact ⟨(ih _).mpr heq, by dsimp only; rw [heq]; exact h' .here⟩
noncomputable def success_cone_read [RCLike K] :
    {Δ : List Shape} → Program S Δ → Env (Val K) S → {s : Shape} → Ref Δ s → Val K s
  | _, .inputs, σ, _, r => σ r
  | _, .bind prev op, σ, _, .here => op.run (prev.run σ)
  | _, .bind prev _, σ, _, .prev r => success_cone_read prev σ r
theorem success_cone_read_eq {Δ : List Shape} [RCLike K] {s : Shape}
    (p : Program S Δ) (σ : Env (Val K) S) (r : Ref Δ s) : success_cone_read p σ r = p.run σ r := by
  induction p with | inputs => rfl | bind prev _ ih => cases r with | here => rfl | prev r => exact ih r
theorem holds_eq [RCLike K] {M : Machine S Ω} {σ : Env (Val K) S} {env : Env (Val K) Ω}
    {s : Shape} {r : Ref Ω s} {e : Expr S s}
    (holds : Program.Holds M.program σ env) (ok : M.agrees ⟨s, r, [e]⟩ = true) : env r = e.eval σ := by
  rw [congrFun (congrFun ((Relational.Program.holds_iff M.program σ env).mp holds) s) r]; exact M.value_one ok σ

structure Site where
  id : ℕ
  deriving DecidableEq
def coneCode (sites : List Site) (obs : Site → ℕ) : ℕ := sites.toFinset.sup obs
def covers (outer inner : List Site) : Bool := inner.all (· ∈ outer)
private lemma coneCode_zero_mem {sites : List Site} {obs : Site → ℕ}
    (h : coneCode sites obs = 0) {s : Site} (hs : s ∈ sites) : obs s = 0 := by
  have := Finset.le_sup (f := obs) (List.mem_toFinset.mpr hs)
  change obs s ≤ coneCode sites obs at this; omega
private lemma covers_mem {outer inner : List Site} (h : covers outer inner = true)
    {s : Site} (hs : s ∈ inner) : s ∈ outer := by
  simp only [covers, List.all_eq_true, decide_eq_true_eq] at h; exact h s hs
structure OutputGate where
  (prior guard status mask : List Site)
  finite : Site
structure OutputPort (Δ : List Shape) (s : Shape) where
  (value tested : Ref Δ s)
  gate : OutputGate
def OutputGate.check (g : OutputGate) (cone : List Site) : Bool :=
  decide (g.finite ∉ cone) && decide (g.prior.toFinset = cone.toFinset) &&
    decide (g.guard.toFinset = (g.finite :: cone).toFinset) &&
    decide (g.status.toFinset = (g.finite :: cone).toFinset) &&
    decide (g.mask.toFinset = (g.finite :: cone).toFinset)
def OutputPort.check {Δ : List Shape} {s : Shape} (port : OutputPort Δ s) (cone : List Site) : Bool :=
  decide (port.tested = port.value) && port.gate.check cone
def OutputPort.Agrees {Δ : List Shape} {s : Shape}
    (port : OutputPort Δ s) (cone : List Site) (obs : Site → ℕ) : Prop :=
  coneCode port.gate.prior obs = coneCode cone obs ∧
    coneCode port.gate.guard obs = coneCode (port.gate.finite :: cone) obs ∧
    coneCode port.gate.status obs = coneCode (port.gate.finite :: cone) obs ∧
    coneCode port.gate.mask obs = coneCode (port.gate.finite :: cone) obs
theorem success_cone {Δ : List Shape} [RCLike K] {s : Shape}
    {p : Program S Δ} {σ : Env (Val K) S} {env : Env (Val K) Δ}
    {port : OutputPort Δ s} {cone : List Site}
    (holds : Program.Holds p σ env) (okPort : port.check cone = true) (obs : Site → ℕ) :
    port.Agrees cone obs ∧
      (coneCode port.gate.status obs = 0 →
        obs port.gate.finite = 0 ∧ (∀ site ∈ cone, obs site = 0) ∧
        env port.value = success_cone_read p σ port.value ∧ port.tested = port.value) := by
  simp only [OutputPort.check, OutputGate.check, Bool.and_eq_true, decide_eq_true_eq] at okPort
  obtain ⟨hTested, ⟨⟨⟨⟨_, hPrior⟩, hGuard⟩, hStatus⟩, hMask⟩⟩ := okPort
  have hAgrees : port.Agrees cone obs := by
    simp only [OutputPort.Agrees, coneCode, hPrior, hGuard, hStatus, hMask, and_self]
  refine ⟨hAgrees, fun hOk => ?_⟩; rw [hAgrees.2.2.1] at hOk
  refine ⟨coneCode_zero_mem hOk (List.mem_cons_self ..),
    fun site hs => coneCode_zero_mem hOk (List.mem_cons_of_mem _ hs), ?_, hTested⟩
  rw [congrFun (congrFun ((Relational.Program.holds_iff p σ env).mp holds) s) port.value, success_cone_read_eq]
def Solves [RCLike K] {n m : ℕ} (A : Mat n n K) (x b : Mat n m K) (j : Fin m) : Prop := A * col x j = col b j
def SolvesAll [RCLike K] {n m : ℕ} (A : Mat n n K) (X B : Mat n m K) : Prop := A * X = B
private lemma solvesAll_of_cols [RCLike K] {n m : ℕ} {A : Mat n n K} {X B : Mat n m K}
    (h : ∀ c, Solves A X B c) : SolvesAll A X B := by
  ext r c; have hc := h c; rw [Solves, ← col_mul] at hc; exact congrFun (congrFun hc r) ()
structure FactorStep (Ω : List Shape) (r : ℕ) where
  matrix : Ref Ω (rect r r)
  step : ℕ
  (factorSite pivotSite : Site)
  guard : List Site
def FactorStep.sites {r : ℕ} (f : FactorStep Ω r) : List Site := [f.factorSite, f.pivotSite]
structure SolveStep (S Ω : List Shape) (r c : ℕ) where
  slot : Ref S (rect r c)
  rhs : Ref Ω (rect r c)
  step : ℕ
  guard : List Site
def SolveStep.check {r c : ℕ} (f : FactorStep Ω r) (u : SolveStep S Ω r c) (cone : List Site) : Bool :=
  decide (f.step < u.step) && decide (f.factorSite ≠ f.pivotSite) &&
    covers u.guard f.sites && covers u.guard f.guard &&
    covers cone f.sites && covers cone f.guard && covers cone u.guard

theorem factors_solves [RCLike K] {r c : ℕ} {σ : Env (Val K) S} {env : Env (Val K) Ω}
    {f : FactorStep Ω r} {u : SolveStep S Ω r c} {cone : List Site} {obs : Site → ℕ}
    (okStep : u.check f cone = true) (hCone : ∀ s ∈ cone, obs s = 0) (w : Factorization r K) {j : Fin c}
    (hKern : (∀ s ∈ f.sites, obs s = 0) → (∀ s ∈ u.guard, obs s = 0) →
      w.Factors (toMat (env f.matrix)) ∧ ∃ y, w.Substitutes ⟨y, toMat (σ u.slot)⟩ (toMat (env u.rhs)) j) :
    Solves (toMat (env f.matrix)) (toMat (σ u.slot)) (toMat (env u.rhs)) j := by
  simp only [SolveStep.check, Bool.and_eq_true] at okStep
  obtain ⟨⟨⟨⟨⟨⟨_, _⟩, _⟩, _⟩, hF⟩, _⟩, hU⟩ := okStep
  obtain ⟨hf, y, hy⟩ := hKern (fun s hs => hCone s (covers_mem hF hs)) (fun s hs => hCone s (covers_mem hU hs))
  exact w.solve hf hy
theorem factors_solves_all [RCLike K] {r c : ℕ} {σ : Env (Val K) S} {env : Env (Val K) Ω}
    {f : FactorStep Ω r} {u : SolveStep S Ω r c} {cone : List Site} {obs : Site → ℕ}
    (okStep : u.check f cone = true) (hCone : ∀ s ∈ cone, obs s = 0) (w : Factorization r K)
    (hKern : (∀ s ∈ f.sites, obs s = 0) → (∀ s ∈ u.guard, obs s = 0) →
      w.Factors (toMat (env f.matrix)) ∧ ∀ j, ∃ y, w.Substitutes ⟨y, toMat (σ u.slot)⟩ (toMat (env u.rhs)) j) :
    SolvesAll (toMat (env f.matrix)) (toMat (σ u.slot)) (toMat (env u.rhs)) :=
  solvesAll_of_cols fun j => factors_solves okStep hCone w fun hf hu => let ⟨hfac, hsub⟩ := hKern hf hu; ⟨hfac, hsub j⟩

structure DiagStep (S Ω : List Shape) (n c : ℕ) where
  divisor : Ref Ω ⟨n, none⟩
  inverse : Ref S (rect n n)
  (rhs answer : Ref Ω (rect n c))
  (invStep mulStep : ℕ)
  divisorSite : Site
  guard : List Site
def DiagStep.check {n c : ℕ} (M : Machine S Ω) (d : DiagStep S Ω n c) (cone : List Site) : Bool :=
  decide (d.invStep < d.mulStep) &&
    M.agrees ⟨_, d.answer, [.mul (.input d.inverse) (M.program.expand d.rhs)]⟩ &&
    covers d.guard [d.divisorSite] && covers cone [d.divisorSite] && covers cone d.guard
theorem diag_solves_all [RCLike K] {n c : ℕ} {M : Machine S Ω} {σ : Env (Val K) S}
    {env : Env (Val K) Ω} {d : DiagStep S Ω n c} {cone : List Site} {obs : Site → ℕ}
    (holds : Program.Holds M.program σ env) (okStep : d.check M cone = true)
    (hCone : ∀ s ∈ cone, obs s = 0)
    (hKern : obs d.divisorSite = 0 → (∀ s ∈ d.guard, obs s = 0) →
      ∃ w : Reciprocal n K, toMat (σ d.inverse) = w.matrix ∧ w.Contracts fun i => env d.divisor i 0) :
    SolvesAll (Matrix.diagonal fun i => env d.divisor i 0) (toMat (env d.answer)) (toMat (env d.rhs)) := by
  simp only [DiagStep.check, Bool.and_eq_true] at okStep
  obtain ⟨⟨⟨⟨_, hMul⟩, _⟩, hDiv⟩, hGuard⟩ := okStep
  obtain ⟨w, hInv, hCont⟩ := hKern (hCone _ (covers_mem hDiv (List.mem_cons_self ..)))
    (fun s hs => hCone s (covers_mem hGuard hs))
  have hp := (Relational.Program.holds_iff M.program σ env).mp holds
  have hAns : toMat (env d.answer) = w.matrix * toMat (env d.rhs) := by
    have he := holds_eq holds hMul
    change toMat (env d.answer) = toMat (σ d.inverse) * (M.program.expand d.rhs).eval σ at he
    rw [he, hInv, congrFun (congrFun (M.program.eval_expand σ) _) d.rhs, ← congrFun (congrFun hp _) d.rhs]
  rw [SolvesAll, hAns, ← Matrix.mul_assoc, Reciprocal.matrix, Matrix.diagonal_mul_diagonal]
  have hone : Matrix.diagonal (fun i => env d.divisor i 0 * w.entries i) = 1 := by
    rw [← Matrix.diagonal_one]; exact congrArg Matrix.diagonal (funext hCont)
  rw [hone, Matrix.one_mul]
theorem diag_solves [RCLike K] {n c : ℕ} {M : Machine S Ω} {σ : Env (Val K) S}
    {env : Env (Val K) Ω} {d : DiagStep S Ω n c} {cone : List Site} {obs : Site → ℕ}
    (holds : Program.Holds M.program σ env) (okStep : d.check M cone = true)
    (hCone : ∀ s ∈ cone, obs s = 0)
    (hKern : obs d.divisorSite = 0 → (∀ s ∈ d.guard, obs s = 0) →
      ∃ w : Reciprocal n K, toMat (σ d.inverse) = w.matrix ∧
        w.Contracts fun i => env d.divisor i 0) (j : Fin c) :
    Solves (Matrix.diagonal fun i => env d.divisor i 0) (toMat (env d.answer)) (toMat (env d.rhs)) j := by
  have hall := diag_solves_all holds okStep hCone hKern; rw [Solves, ← col_mul, hall]

def sliceRows [Zero K] {N c r : ℕ} (first : ℕ) (x : Val K (rect N r)) : Val K (rect c r) :=
  fun i j => if h : first + i < N then x ⟨first + i, h⟩ j else 0
structure SplitView (S Ω : List Shape) (p q m : ℕ) where
  source : Ref Ω (rect (p + q) m)
  upperSlot : Ref S (rect p m)
  lowerSlot : Ref S (rect q m)
  (upperFirst lowerFirst step : ℕ)
def SplitView.check {p q m : ℕ} (v : SplitView S Ω p q m) : Bool :=
  decide (v.upperFirst = 0) && decide (v.lowerFirst = p)
def SplitView.Holds [Zero K] {p q m : ℕ} (v : SplitView S Ω p q m)
    (σ : Env (Val K) S) (env : Env (Val K) Ω) : Prop :=
  toMat (σ v.upperSlot) = sliceRows v.upperFirst (toMat (env v.source)) ∧
    toMat (σ v.lowerSlot) = sliceRows v.lowerFirst (toMat (env v.source))
private lemma SplitView.upper_lower [Zero K] {p q m : ℕ} {v : SplitView S Ω p q m}
    {σ : Env (Val K) S} {env : Env (Val K) Ω} (ok : v.check = true) (h : v.Holds σ env) :
    toMat (σ v.upperSlot) = upperRows (toMat (env v.source)) ∧
      toMat (σ v.lowerSlot) = lowerRows (toMat (env v.source)) := by
  simp only [SplitView.check, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨h0, hp⟩ := ok; obtain ⟨hu, hl⟩ := h; constructor
  · rw [hu, h0]; ext i j; dsimp [sliceRows, upperRows]
    rw [Nat.zero_add, dite_eq_left (Nat.lt_add_right q i.isLt)]; rfl
  · rw [hl, hp]; ext i j; dsimp [sliceRows, lowerRows]
    rw [dite_eq_left (Nat.add_lt_add_left i.isLt p)]; rfl
structure StackView (S Ω : List Shape) (p q m : ℕ) where
  upper : Ref Ω (rect p m)
  lower : Ref Ω (rect q m)
  slot : Ref S (rect (p + q) m)
  step : ℕ
def StackView.Holds {p q m : ℕ} (v : StackView S Ω p q m) (σ : Env (Val K) S) (env : Env (Val K) Ω) : Prop :=
  toMat (σ v.slot) = stack (toMat (env v.upper)) (toMat (env v.lower))

private lemma neg_one_smul_mat [RCLike K] {n c : ℕ} (x : Mat n c K) : ((-1 : ℚ) : K) • x = -x := by
  rw [Rat.cast_neg, Rat.cast_one, neg_one_smul]
private lemma holds_expand [RCLike K] {M : Machine S Ω} {σ : Env (Val K) S} {env : Env (Val K) Ω}
    (holds : Program.Holds M.program σ env) {s : Shape} (x : Ref Ω s) : (M.program.expand x).eval σ = env x := by
  rw [congrFun (congrFun ((Relational.Program.holds_iff M.program σ env).mp holds) s) x]
  exact congrFun (congrFun (M.program.eval_expand σ) s) x
private lemma holds_addEither [RCLike K] {M : Machine S Ω} {σ : Env (Val K) S} {env : Env (Val K) Ω}
    {s : Shape} {r : Ref Ω s} {a b : Expr S s} (holds : Program.Holds M.program σ env)
    (ok : M.agrees ⟨s, r, [.add a b, .add b a]⟩ = true) : env r = a.eval σ + b.eval σ := by
  rw [congrFun (congrFun ((Relational.Program.holds_iff M.program σ env).mp holds) s) r]
  obtain ⟨e, mem, he⟩ := M.value _ ok σ
  rcases List.mem_cons.mp mem with rfl | mem
  · exact he
  · rw [List.mem_singleton.mp mem] at he; exact he.trans (add_comm _ _)

structure WoodburyRule (S Ω : List Shape) (n r m : ℕ) where
  eye : Ref S (rect r r)
  left : Ref Ω (rect n r)
  right : Ref Ω (rect r n)
  rhs : Ref Ω (rect n m)
  baseU : Ref Ω (rect n r)
  baseB : Ref Ω (rect n m)
  core : Ref Ω (rect r r)
  (projected coreSol : Ref Ω (rect r m))
  answer : Ref Ω (rect n m)
  (baseUStep baseBStep coreStep answerStep : ℕ)
def WoodburyRule.check {n r m : ℕ} (M : Machine S Ω) (w : WoodburyRule S Ω n r m) : Bool :=
  let v := M.program.expand w.right; let bu := M.program.expand w.baseU
  let bb := M.program.expand w.baseB; let z := M.program.expand w.coreSol
  decide (w.baseUStep < w.coreStep) && decide (w.baseBStep < w.coreStep) &&
    decide (w.coreStep < w.answerStep) &&
    M.agrees ⟨_, w.core, [.add (.input w.eye) (.mul v bu), .add (.mul v bu) (.input w.eye)]⟩ &&
    M.agrees ⟨_, w.projected, [.mul v bb]⟩ &&
    M.agrees ⟨_, w.answer, [.add bb (.scale (-1) (.mul bu z)), .add (.scale (-1) (.mul bu z)) bb]⟩
theorem woodbury_solves [RCLike K] {n r m : ℕ} {M : Machine S Ω} {σ : Env (Val K) S}
    {env : Env (Val K) Ω} {w : WoodburyRule S Ω n r m} {base : Mat n n K} {j : Fin m}
    (holds : Program.Holds M.program σ env) (ok : w.check M = true) (hEye : toMat (σ w.eye) = 1)
    (hBaseU : SolvesAll base (toMat (env w.baseU)) (toMat (env w.left)))
    (hBaseB : Solves base (toMat (env w.baseB)) (toMat (env w.rhs)) j)
    (hCore : Solves (toMat (env w.core)) (toMat (env w.coreSol)) (toMat (env w.projected)) j) :
    Solves (base + toMat (env w.left) * toMat (env w.right)) (toMat (env w.answer)) (toMat (env w.rhs)) j := by
  simp only [WoodburyRule.check, Bool.and_eq_true] at ok
  obtain ⟨⟨⟨⟨⟨_, _⟩, _⟩, hCoreEq⟩, hProjEq⟩, hAnsEq⟩ := ok
  have hrun := fun {s} (x : Ref Ω s) => holds_expand holds x
  have hc : toMat (env w.core) = 1 + toMat (env w.right) * toMat (env w.baseU) := by
    have e := holds_addEither holds hCoreEq; simp only [Expr.eval, hrun] at e
    exact e.trans (congrArg (· + _) hEye)
  have hp' : toMat (env w.projected) = toMat (env w.right) * toMat (env w.baseB) := by
    have e := holds_eq holds hProjEq; simp only [Expr.eval, hrun] at e; exact e
  have ha : toMat (env w.answer) = toMat (env w.baseB) - toMat (env w.baseU) * toMat (env w.coreSol) := by
    have e := holds_addEither holds hAnsEq
    simp only [Expr.eval, hrun, neg_one_smul_mat, ← sub_eq_add_neg] at e; exact e
  rw [Solves, hc, hp', col_mul, Matrix.add_mul, Matrix.one_mul, Matrix.mul_assoc] at hCore
  have hV : toMat (env w.right) * (col (toMat (env w.baseB)) j - toMat (env w.baseU) * col (toMat (env w.coreSol)) j) =
      col (toMat (env w.coreSol)) j := by rw [Matrix.mul_sub, ← hCore, add_sub_cancel_right]
  have hCol : col (toMat (env w.answer)) j = col (toMat (env w.baseB)) j - toMat (env w.baseU) * col (toMat (env w.coreSol)) j := by
    rw [ha, ← col_mul]; rfl
  rw [Solves, hCol, Matrix.add_mul, Matrix.mul_assoc (toMat (env w.left)), hV, Matrix.mul_sub,
    ← Matrix.mul_assoc base, hBaseU, hBaseB, sub_add_cancel]
theorem woodbury_solves_all [RCLike K] {n r m : ℕ} {M : Machine S Ω} {σ : Env (Val K) S}
    {env : Env (Val K) Ω} {w : WoodburyRule S Ω n r m} {base : Mat n n K}
    (holds : Program.Holds M.program σ env) (ok : w.check M = true) (hEye : toMat (σ w.eye) = 1)
    (hBaseU : SolvesAll base (toMat (env w.baseU)) (toMat (env w.left)))
    (hBaseB : SolvesAll base (toMat (env w.baseB)) (toMat (env w.rhs)))
    (hCore : SolvesAll (toMat (env w.core)) (toMat (env w.coreSol)) (toMat (env w.projected))) :
    SolvesAll (base + toMat (env w.left) * toMat (env w.right)) (toMat (env w.answer)) (toMat (env w.rhs)) :=
  solvesAll_of_cols fun j => woodbury_solves holds ok hEye hBaseU
    (by rw [Solves, ← col_mul, hBaseB]) (by rw [Solves, ← col_mul, hCore])
structure SchurRule (S Ω : List Shape) (p q m : ℕ) where
  b : Ref Ω (rect p q)
  c : Ref Ω (rect q p)
  d : Ref Ω (rect q q)
  rhsSplit : SplitView S Ω p q m
  coupling : Ref Ω (rect q p)
  forward : Ref Ω (rect q m)
  (schurRhs other : Ref Ω (rect p m))
  (back pivotRows : Ref Ω (rect q m))
  outStack : StackView S Ω p q m
  answer : Ref Ω (rect (p + q) m)
  (pivotStep schurStep backStep : ℕ)
def SchurRule.check {p q m : ℕ} (M : Machine S Ω) (sc : SchurRule S Ω p q m) : Bool :=
  let eb := M.program.expand sc.b; let ew := M.program.expand sc.forward
  let et := M.program.expand sc.back
  sc.rhsSplit.check && decide (sc.rhsSplit.step < sc.pivotStep) &&
    decide (sc.pivotStep < sc.schurStep) && decide (sc.schurStep < sc.backStep) &&
    decide (sc.backStep < sc.outStack.step) &&
    M.agrees ⟨_, sc.schurRhs, [.add (.input sc.rhsSplit.upperSlot) (.scale (-1) (.mul eb ew)),
       .add (.scale (-1) (.mul eb ew)) (.input sc.rhsSplit.upperSlot)]⟩ &&
    M.agrees ⟨_, sc.pivotRows, [.add ew (.scale (-1) et), .add (.scale (-1) et) ew]⟩ &&
    decide (sc.outStack.upper = sc.other) && decide (sc.outStack.lower = sc.pivotRows) &&
    M.agrees ⟨_, sc.answer, [.input sc.outStack.slot]⟩
theorem back_direct [RCLike K] {p q m : ℕ} {M : Machine S Ω} {σ : Env (Val K) S}
    {env : Env (Val K) Ω} {coupling : Ref Ω (rect q p)} {other : Ref Ω (rect p m)}
    {back : Ref Ω (rect q m)} (holds : Program.Holds M.program σ env)
    (ok : M.agrees ⟨_, back, [.mul (M.program.expand coupling) (M.program.expand other)]⟩ = true)
    (j : Fin m) : col (toMat (env back)) j = toMat (env coupling) * col (toMat (env other)) j := by
  have he := holds_eq holds ok; have hrun := fun {s} (x : Ref Ω s) => holds_expand holds x
  simp only [Expr.eval, hrun] at he; rw [toMat, he, col_mul]

theorem schur_solves [RCLike K] {p q m : ℕ} {M : Machine S Ω} {σ : Env (Val K) S}
    {env : Env (Val K) Ω} {sc : SchurRule S Ω p q m} {A : Mat p p K} {j : Fin m}
    (holds : Program.Holds M.program σ env) (ok : sc.check M = true)
    (hSplit : sc.rhsSplit.Holds σ env) (hStack : sc.outStack.Holds σ env)
    (hCoupling : SolvesAll (toMat (env sc.d)) (toMat (env sc.coupling)) (toMat (env sc.c)))
    (hForward : Solves (toMat (env sc.d)) (toMat (env sc.forward)) (toMat (σ sc.rhsSplit.lowerSlot)) j)
    (hSchur : Solves (A - toMat (env sc.b) * toMat (env sc.coupling))
      (toMat (env sc.other)) (toMat (env sc.schurRhs)) j)
    (hBack : col (toMat (env sc.back)) j = toMat (env sc.coupling) * col (toMat (env sc.other)) j) :
    Solves (blocks A (toMat (env sc.b)) (toMat (env sc.c)) (toMat (env sc.d)))
      (toMat (env sc.answer)) (toMat (env sc.rhsSplit.source)) j := by
  simp only [SchurRule.check, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨hSplitOk, _⟩, _⟩, _⟩, _⟩, hSrhs⟩, hPiv⟩, hUp⟩, hLo⟩, hAns⟩ := ok
  obtain ⟨hUpper, hLower⟩ := SplitView.upper_lower hSplitOk hSplit
  have hrun := fun {s} (x : Ref Ω s) => holds_expand holds x
  have hSrhsEq : toMat (env sc.schurRhs) =
      upperRows (toMat (env sc.rhsSplit.source)) - toMat (env sc.b) * toMat (env sc.forward) := by
    have e := holds_addEither holds hSrhs
    simp only [Expr.eval, hrun, neg_one_smul_mat, ← sub_eq_add_neg] at e
    exact e.trans (congrArg (· - _) hUpper)
  have hPivEq : toMat (env sc.pivotRows) = toMat (env sc.forward) - toMat (env sc.back) := by
    have e := holds_addEither holds hPiv
    simp only [Expr.eval, hrun, neg_one_smul_mat, ← sub_eq_add_neg] at e; exact e
  have hAnsEq : toMat (env sc.answer) = stack (toMat (env sc.other)) (toMat (env sc.pivotRows)) := by
    have e := holds_eq holds hAns; simp only [Expr.eval] at e
    exact e.trans (by rw [← hUp, ← hLo]; exact hStack)
  have hColPiv : col (toMat (env sc.pivotRows)) j =
      col (toMat (env sc.forward)) j - toMat (env sc.coupling) * col (toMat (env sc.other)) j := by
    rw [hPivEq, ← hBack]; rfl
  rw [Solves, hSrhsEq] at hSchur
  have hRow1 : A * col (toMat (env sc.other)) j + toMat (env sc.b) * col (toMat (env sc.pivotRows)) j =
      col (upperRows (toMat (env sc.rhsSplit.source))) j := by
    rw [hColPiv, Matrix.mul_sub, ← Matrix.mul_assoc (toMat (env sc.b))]; rw [Matrix.sub_mul] at hSchur
    have hSub : col (upperRows (toMat (env sc.rhsSplit.source)) - toMat (env sc.b) * toMat (env sc.forward)) j =
        col (upperRows (toMat (env sc.rhsSplit.source))) j - toMat (env sc.b) * col (toMat (env sc.forward)) j := by
      rw [← col_mul]; rfl
    rw [hSub] at hSchur
    calc A * col (toMat (env sc.other)) j + (toMat (env sc.b) * col (toMat (env sc.forward)) j -
            toMat (env sc.b) * toMat (env sc.coupling) * col (toMat (env sc.other)) j)
        = (A * col (toMat (env sc.other)) j - toMat (env sc.b) * toMat (env sc.coupling) * col (toMat (env sc.other)) j) +
          toMat (env sc.b) * col (toMat (env sc.forward)) j := by abel
      _ = col (upperRows (toMat (env sc.rhsSplit.source))) j := by rw [hSchur, sub_add_cancel]
  have hRow2 : toMat (env sc.c) * col (toMat (env sc.other)) j + toMat (env sc.d) * col (toMat (env sc.pivotRows)) j =
      col (lowerRows (toMat (env sc.rhsSplit.source))) j := by
    rw [hColPiv, Matrix.mul_sub, ← Matrix.mul_assoc (toMat (env sc.d)), hCoupling]
    rw [Solves, hLower] at hForward; rw [hForward]; abel
  rw [Solves, hAnsEq, col_stack, blocks_mul_stack, hRow1, hRow2, col_upperRows, col_lowerRows, stack_rows]
theorem schur_solves_all [RCLike K] {p q m : ℕ} {M : Machine S Ω} {σ : Env (Val K) S}
    {env : Env (Val K) Ω} {sc : SchurRule S Ω p q m} {A : Mat p p K}
    (holds : Program.Holds M.program σ env) (ok : sc.check M = true)
    (hSplit : sc.rhsSplit.Holds σ env) (hStack : sc.outStack.Holds σ env)
    (hCoupling : SolvesAll (toMat (env sc.d)) (toMat (env sc.coupling)) (toMat (env sc.c)))
    (hForward : SolvesAll (toMat (env sc.d)) (toMat (env sc.forward)) (toMat (σ sc.rhsSplit.lowerSlot)))
    (hSchur : SolvesAll (A - toMat (env sc.b) * toMat (env sc.coupling)) (toMat (env sc.other)) (toMat (env sc.schurRhs)))
    (hBack : ∀ j, col (toMat (env sc.back)) j = toMat (env sc.coupling) * col (toMat (env sc.other)) j) :
    SolvesAll (blocks A (toMat (env sc.b)) (toMat (env sc.c)) (toMat (env sc.d)))
      (toMat (env sc.answer)) (toMat (env sc.rhsSplit.source)) :=
  solvesAll_of_cols fun j => schur_solves holds ok hSplit hStack hCoupling
    (by rw [Solves, ← col_mul, hForward]) (by rw [Solves, ← col_mul, hSchur]) (hBack j)

structure BlockDiagRule (S Ω : List Shape) (p q m : ℕ) where
  rhsSplit : SplitView S Ω p q m
  (upper : Ref Ω (rect p m))
  (lower : Ref Ω (rect q m))
  outStack : StackView S Ω p q m
  answer : Ref Ω (rect (p + q) m)
  (upperStep lowerStep : ℕ)
def BlockDiagRule.check {p q m : ℕ} (M : Machine S Ω) (bd : BlockDiagRule S Ω p q m) : Bool :=
  bd.rhsSplit.check && decide (bd.rhsSplit.step < bd.upperStep) &&
    decide (bd.rhsSplit.step < bd.lowerStep) && decide (bd.upperStep < bd.outStack.step) &&
    decide (bd.lowerStep < bd.outStack.step) && decide (bd.outStack.upper = bd.upper) &&
    decide (bd.outStack.lower = bd.lower) && M.agrees ⟨_, bd.answer, [.input bd.outStack.slot]⟩
theorem block_diag_solves [RCLike K] {p q m : ℕ} {M : Machine S Ω} {σ : Env (Val K) S}
    {env : Env (Val K) Ω} {bd : BlockDiagRule S Ω p q m} {A : Mat p p K} {D : Mat q q K} {j : Fin m}
    (holds : Program.Holds M.program σ env) (ok : bd.check M = true)
    (hSplit : bd.rhsSplit.Holds σ env) (hStack : bd.outStack.Holds σ env)
    (hUpper : Solves A (toMat (env bd.upper)) (toMat (σ bd.rhsSplit.upperSlot)) j)
    (hLower : Solves D (toMat (env bd.lower)) (toMat (σ bd.rhsSplit.lowerSlot)) j) :
    Solves (blocks A 0 0 D) (toMat (env bd.answer)) (toMat (env bd.rhsSplit.source)) j := by
  simp only [BlockDiagRule.check, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨⟨⟨⟨⟨⟨⟨hSplitOk, _⟩, _⟩, _⟩, _⟩, hUp⟩, hLo⟩, hAns⟩ := ok
  obtain ⟨hU, hL⟩ := SplitView.upper_lower hSplitOk hSplit
  have hAnsEq : toMat (env bd.answer) = stack (toMat (env bd.upper)) (toMat (env bd.lower)) := by
    have e := holds_eq holds hAns; simp only [Expr.eval] at e
    exact e.trans (by rw [← hUp, ← hLo]; exact hStack)
  rw [Solves, hU] at hUpper; rw [Solves, hL] at hLower
  rw [Solves, hAnsEq, col_stack, blocks_mul_stack, hUpper, hLower,
    Matrix.zero_mul, Matrix.zero_mul, add_zero, zero_add, col_upperRows, col_lowerRows, stack_rows]
structure KronRule (S Ω : List Shape) (m n p q r : ℕ) where
  left : Ref Ω (rect m p)
  right : Ref Ω (rect n q)
  operand : Ref Ω (rect (p * q) r)
  start : Cast S Ω (rect (p * q) r) (rect p (q * r))
  turn : Cast S Ω (rect m (q * r)) (rect q (m * r))
  flat : Cast S Ω (rect n (m * r)) (rect (m * n) r)
  output : Ref Ω (rect (m * n) r)
  (startStep turnStep flatStep : ℕ)
def KronRule.check {m n p q r : ℕ} (M : Machine S Ω) (k : KronRule S Ω m n p q r) : Bool :=
  decide (k.startStep < k.turnStep) && decide (k.turnStep < k.flatStep) &&
    decide (k.start.view = .reshape) && decide (k.turn.view = .swap m q r) &&
    decide (k.flat.view = .swap n m r) &&
    M.agrees ⟨_, k.start.source, [M.program.expand k.operand]⟩ &&
    M.agrees ⟨_, k.turn.source, [.mul (M.program.expand k.left) (.input k.start.slot)]⟩ &&
    M.agrees ⟨_, k.flat.source, [.mul (M.program.expand k.right) (.input k.turn.slot)]⟩ &&
    M.agrees ⟨_, k.output, [.input k.flat.slot]⟩
theorem kron_action_holds [RCLike K] {m n p q r : ℕ} {M : Machine S Ω} {σ : Env (Val K) S}
    {env : Env (Val K) Ω} {k : KronRule S Ω m n p q r} (holds : Program.Holds M.program σ env)
    (ok : k.check M = true) (hStart : k.start.Holds M σ) (hTurn : k.turn.Holds M σ)
    (hFlat : k.flat.Holds M σ) :
    toMat (env k.output) = kron (toMat (env k.left)) (toMat (env k.right)) * toMat (env k.operand) := by
  simp only [KronRule.check, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨_, _⟩, hV1⟩, hV2⟩, hV3⟩, hC1⟩, hC2⟩, hC3⟩, hC4⟩ := ok
  have hp := (Relational.Program.holds_iff M.program σ env).mp holds
  have hrun := fun {s} (x : Ref Ω s) => holds_expand holds x
  have hOut : toMat (env k.output) = toMat (σ k.flat.slot) := holds_eq holds hC4
  have hS : M.program.run σ k.start.source = toMat (env k.operand) := by
    rw [← congrFun (congrFun hp _) k.start.source, holds_eq holds hC1, hrun]
  have hT : M.program.run σ k.turn.source = toMat (env k.left) * toMat (σ k.start.slot) := by
    rw [← congrFun (congrFun hp _) k.turn.source, holds_eq holds hC2]; simp only [Expr.eval, hrun]
  have hF : M.program.run σ k.flat.source = toMat (env k.right) * toMat (σ k.turn.slot) := by
    rw [← congrFun (congrFun hp _) k.flat.source, holds_eq holds hC3]; simp only [Expr.eval, hrun]
  rw [hOut]; ext idx j; obtain ⟨⟨a, b⟩, rfl⟩ := finProdFinEquiv.surjective idx
  have page : flatPage (toMat (σ k.flat.slot)) j =
      toMat (env k.left) * flatPage (toMat (env k.operand)) j * (toMat (env k.right))ᵀ := by
    have e3 : toMat (σ k.flat.slot) = _ := hFlat; have e2 : toMat (σ k.turn.slot) = _ := hTurn
    have e1 : toMat (σ k.start.slot) = _ := hStart
    rw [e3, hV3, turned_to_flat (k := some r), hF, turnedPage_mul, e2, hV2, lead_to_turned, hT,
      leadPage_mul, e1, hV1, flat_to_lead (k := some r), hS]
  exact congrFun (congrFun (page.trans (flatPage_kron (toMat (env k.left)) (toMat (env k.right)) (toMat (env k.operand)) j).symm) a) b
end Structax.IR.Relational
