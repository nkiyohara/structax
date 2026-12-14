module

public import Mathlib.Analysis.RCLike.Basic
public import Mathlib.Data.Matrix.Mul
public import Mathlib.LinearAlgebra.Matrix.ConjTranspose

public section

/-!
# Translation validation for dense actions

The query is a tree over the original input scope. The program binds one
instruction at a time and may share any preceding value. Both have semantics
at arbitrary finite dimensions. Validation uses syntax and rational constants
only. In particular it never tests equality of sampled arrays.
-/

namespace Structax.IR

/-- A vector has no second axis. It is distinct from a one-column matrix. -/
structure Shape where
  rows : ℕ
  columns : Option ℕ
  deriving DecidableEq

abbrev Shape.width (s : Shape) := match s.columns with | none => 1 | some n => n
abbrev Val (K : Type) (s : Shape) := Matrix (Fin s.rows) (Fin s.width) K

/-- A well-scoped register. The newest binding is at position zero. -/
inductive Ref : List Shape → Shape → Type where
  | here {s Γ} : Ref (s :: Γ) s
  | prev {s t Γ} (r : Ref Γ s) : Ref (t :: Γ) s
  deriving DecidableEq

variable {Γ Δ Ω : List Shape} {s : Shape} {K : Type} [RCLike K]

def reg (Γ : List Shape) (i : ℕ) (h : i < Γ.length := by decide) : Ref Γ Γ[i] :=
  match Γ, i with
  | _ :: _, 0 => .here
  | _ :: rest, i + 1 => .prev (reg rest i (Nat.lt_of_succ_lt_succ h))

abbrev Env (F : Shape → Type) (Γ : List Shape) := ∀ {s}, Ref Γ s → F s

def Env.bind {F : Shape → Type} (ρ : Env F Γ) (x : F s) : Env F (s :: Γ)
  | _, .here => x
  | _, .prev r => ρ r

/-- Operator and action specification. No program temporaries occur here. -/
inductive Expr (Γ : List Shape) : Shape → Type where
  | input {s : Shape} (r : Ref Γ s) : Expr Γ s
  | mul {m n k} (a : Expr Γ ⟨m, some n⟩) (b : Expr Γ ⟨n, k⟩) : Expr Γ ⟨m, k⟩
  | add {s : Shape} (a b : Expr Γ s) : Expr Γ s
  | scale {s : Shape} (c : ℚ) (x : Expr Γ s) : Expr Γ s
  | trans {m n} (a : Expr Γ ⟨m, some n⟩) : Expr Γ ⟨n, some m⟩
  | conj {s : Shape} (a : Expr Γ s) : Expr Γ s
  deriving DecidableEq

noncomputable def Expr.eval {s : Shape} (x : Expr Γ s) (ρ : Env (Val K) Γ) : Val K s :=
  match x with
  | .input r => ρ r
  | .mul a b => a.eval ρ * b.eval ρ
  | .add a b => a.eval ρ + b.eval ρ
  | .scale c a => (c : K) • a.eval ρ
  | .trans a => (a.eval ρ).transpose
  | .conj a => (a.eval ρ).map star

variable {m n : ℕ} {k : Option ℕ}

/-- Push the right operand through a product, sum or scalar multiple. -/
def Expr.act {m n : ℕ} (a : Expr Γ ⟨m, some n⟩) (b : Expr Γ ⟨n, k⟩) : Expr Γ ⟨m, k⟩ :=
  match a with
  | .mul x y => x.act (y.act b)
  | .add x y => .add (x.act b) (y.act b)
  | .scale c x => .scale c (x.act b)
  | x => .mul x b

lemma Expr.eval_act (a : Expr Γ ⟨m, some n⟩) (b : Expr Γ ⟨n, k⟩) (ρ : Env (Val K) Γ) :
    (a.act b).eval ρ = a.eval ρ * b.eval ρ := by
  fun_induction act a b <;>
    simp_all only [eval, Matrix.mul_assoc, Matrix.add_mul, Matrix.smul_mul]

def Expr.normalize {s : Shape} (x : Expr Γ s) : Expr Γ s :=
  match x with
  | .input r => .input r
  | .mul a b => a.normalize.act b.normalize
  | .add a b => .add a.normalize b.normalize
  | .scale c a => .scale c a.normalize
  | .trans a => .trans a.normalize
  | .conj a => .conj a.normalize

lemma Expr.eval_normalize (x : Expr Γ s) (ρ : Env (Val K) Γ) :
    x.normalize.eval ρ = x.eval ρ := by
  induction x <;> simp_all only [normalize, eval, eval_act]

/-- Each operand is a register in the scope before this instruction. -/
inductive Op (Δ : List Shape) : Shape → Type where
  | mul {m n : ℕ} {k : Option ℕ} (a : Ref Δ ⟨m, some n⟩) (b : Ref Δ ⟨n, k⟩) : Op Δ ⟨m, k⟩
  | add {s : Shape} (a b : Ref Δ s) : Op Δ s
  | scale {s : Shape} (c : ℚ) (a : Ref Δ s) : Op Δ s
  | trans {m n : ℕ} (a : Ref Δ ⟨m, some n⟩) : Op Δ ⟨n, some m⟩
  | conj {s : Shape} (a : Ref Δ s) : Op Δ s

noncomputable def Op.run (op : Op Δ s) (env : Env (Val K) Δ) : Val K s :=
  match op with
  | .mul a b => env a * env b
  | .add a b => env a + env b
  | .scale c a => (c : K) • env a
  | .trans a => (env a).transpose
  | .conj a => (env a).map star

def Op.expand (op : Op Δ s) (env : Env (Expr Γ) Δ) : Expr Γ s :=
  match op with
  | .mul a b => .mul (env a) (env b)
  | .add a b => .add (env a) (env b)
  | .scale c a => .scale c (env a)
  | .trans a => .trans (env a)
  | .conj a => .conj (env a)

lemma Op.eval_expand (op : Op Δ s) (env : Env (Expr Γ) Δ) (ρ : Env (Val K) Γ) :
    (op.expand env).eval ρ = op.run (fun r => (env r).eval ρ) := by
  cases op <;> rfl

/-- The final scope records each instruction's result shape, in reverse order. -/
inductive Program (Γ : List Shape) : List Shape → Type where
  | inputs : Program Γ Γ
  | bind {Δ : List Shape} {s : Shape} (p : Program Γ Δ) (op : Op Δ s) : Program Γ (s :: Δ)

noncomputable def Program.run {Δ : List Shape} (p : Program Γ Δ) (ρ : Env (Val K) Γ) :
    Env (Val K) Δ :=
  match p with
  | .inputs => ρ
  | .bind prev op =>
    let env : Env (Val K) _ := prev.run ρ
    Env.bind env (op.run env)

def Program.expand {Δ : List Shape} (p : Program Γ Δ) : Env (Expr Γ) Δ :=
  match p with
  | .inputs => fun r => .input r
  | .bind prev op =>
    let env : Env (Expr Γ) _ := prev.expand
    Env.bind env (op.expand env)

lemma Program.eval_expand (p : Program Γ Δ) (ρ : Env (Val K) Γ) :
    (fun {s} (r : Ref Δ s) => (p.expand r).eval ρ) = (fun {s} (r : Ref Δ s) => p.run ρ r) := by
  induction p with
  | inputs => rfl
  | bind prev op ih =>
    funext s r
    cases r with
    | here =>
      simp only [Program.expand, Program.run, Env.bind, Op.eval_expand]
      rw [ih]
    | prev r => exact congrFun (congrFun ih _) r

/-- Opaque observations on concrete registers. Each column can fail independently. -/
abbrev FiniteTests (Δ : List Shape) := ∀ {s}, Ref Δ s → Fin s.width → Bool

/-- The finite-result check runs only when the prior status is successful. -/
inductive Status (Δ : List Shape) (s : Shape) where
  | zero
  | join (a b : Status Δ s)
  | finite (prior : Status Δ s) (tested : Ref Δ s) (failure : ℕ)

def Status.eval (t : Status Δ s) (tests : FiniteTests Δ) (j : Fin s.width) : ℕ :=
  match t with
  | .zero => 0
  | .join a b => max (a.eval tests j) (b.eval tests j)
  | .finite prior tested failure =>
      if prior.eval tests j = 0 then (if tests tested j then 0 else failure) else 0

def Status.initial : Status Δ s → Bool
  | .zero => true
  | .join a b => a.initial && b.initial
  | .finite .. => false

lemma Status.initial_sound (t : Status Δ s) (h : t.initial = true)
    (tests : FiniteTests Δ) (j : Fin s.width) : t.eval tests j = 0 := by
  induction t with
  | zero => rfl
  | join a b ha hb =>
    obtain ⟨h₁, h₂⟩ := Bool.and_eq_true _ _ |>.mp h
    rw [eval, ha h₁, hb h₂, max_self]
  | finite => contradiction

def Status.check (t : Status Δ s) (r : Ref Δ s) : Bool :=
  match t with
  | .finite prior tested failure => prior.initial && decide (tested = r) && decide (failure = 2)
  | _ => false

lemma Status.check_sound (t : Status Δ s) (r : Ref Δ s) (h : t.check r = true)
    (tests : FiniteTests Δ) (j : Fin s.width) :
    t.eval tests j = if tests r j then 0 else 2 := by
  cases t with
  | finite prior tested failure =>
    simp only [check, Bool.and_eq_true, decide_eq_true_eq] at h
    rw [eval, initial_sound _ h.1.1, h.1.2, h.2, ite_eq_left rfl]
  | _ => contradiction

/-- The guards on the raw value, the reported status and the output mask
are separate edges of the final SSA graph. -/
structure Output (Δ : List Shape) (s : Shape) where
  value : Ref Δ s
  guard : Status Δ s
  status : Status Δ s
  mask : Status Δ s

structure Column (K : Type) (rows : ℕ) where
  guard : ℕ
  status : ℕ
  value : Option (Fin rows → K)

def Output.column (o : Output Δ s) (env : Env (Val K) Δ) (tests : FiniteTests Δ)
    (j : Fin s.width) : Column K s.rows :=
  ⟨o.guard.eval tests j, o.status.eval tests j,
    if o.mask.eval tests j = 0 then some (fun i => env o.value i j) else none⟩

noncomputable def Expr.column (q : Expr Γ s) (ρ : Env (Val K) Γ)
    (j : Fin s.width) (finite : Bool) : Column K s.rows :=
  if finite then ⟨0, 0, some (fun i => q.eval ρ i j)⟩ else ⟨2, 2, none⟩

/-- A heterogeneous tuple keeps the exact output order and shape of each use. -/
inductive Tuple (F : Shape → Type) : List Shape → Type where
  | nil : Tuple F []
  | cons {s : Shape} {Ω : List Shape} (head : F s) (tail : Tuple F Ω) : Tuple F (s :: Ω)

def check (p : Program Γ Δ) {Ω : List Shape} (q : Tuple (Expr Γ) Ω)
    (out : Tuple (Output Δ) Ω) : Bool :=
  match q, out with
  | .nil, .nil => true
  | .cons x xs, .cons o os =>
    decide (x.normalize = (p.expand o.value).normalize) &&
      o.guard.check o.value && o.status.check o.value && o.mask.check o.value && check p xs os

/-- Equality of all raw values and the observable behavior of each column.
The observations range over the final program's registers, including shared ones. -/
def Agrees (p : Program Γ Δ) (ρ : Env (Val K) Γ) (tests : FiniteTests Δ)
    {Ω : List Shape} (q : Tuple (Expr Γ) Ω) (out : Tuple (Output Δ) Ω) : Prop :=
  match q, out with
  | .nil, .nil => True
  | .cons x xs, .cons o os =>
    p.run ρ o.value = x.eval ρ ∧
    (∀ j, o.column (p.run ρ) tests j = x.column ρ j (tests o.value j)) ∧
    Agrees p ρ tests xs os

/-- Acceptance implies the original query semantics for every input and
every pattern of finite-result observations, at arbitrary finite sizes. -/
theorem sound (p : Program Γ Δ) (q : Tuple (Expr Γ) Ω) (out : Tuple (Output Δ) Ω)
    (accepted : check p q out = true) (ρ : Env (Val K) Γ) (tests : FiniteTests Δ) :
    Agrees p ρ tests q out := by
  induction q with
  | nil => cases out; trivial
  | cons x xs ih =>
    cases out with
    | cons o os =>
      simp only [check, Bool.and_eq_true, decide_eq_true_eq] at accepted
      obtain ⟨⟨⟨⟨same, guard⟩, status⟩, mask⟩, tail⟩ := accepted
      have exactValue : p.run ρ o.value = x.eval ρ := by
        have eq := congrArg (fun e => Expr.eval e ρ) same
        simp only [Expr.eval_normalize] at eq
        exact (congrFun (congrFun (p.eval_expand ρ) _) o.value).symm.trans eq.symm
      refine ⟨exactValue, ?_, ih os tail⟩
      intro j
      rw [Output.column, Expr.column, exactValue, o.guard.check_sound _ guard,
        o.status.check_sound _ status, o.mask.check_sound _ mask]
      dsimp only
      by_cases ok : tests o.value j = true <;> simp [ok]

end Structax.IR
