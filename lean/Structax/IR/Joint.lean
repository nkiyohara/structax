module

public import Structax.IR.LogDet
import all Structax.IR.Woodbury
import all Structax.IR.LogDet

public section

/-! # A joint solve and logdet certificate

A status join is the maximum over the tests it reads. The final finite
test observes its own output under the preceding status. Validate that
status as well as the guard, public status and NaN mask. Scalar logdet
observations have no column index and cannot depend on solve failures.
-/

namespace Structax.IR.Woodbury.Joint

inductive Site where
  | base | factors | lower | upper | residual | finiteSolve
  | domain | finiteBase | finiteDiag | logCore | positive | finiteLog
  deriving DecidableEq

/-- Each site denotes the result code of a checked numerical predicate.
Only the residual and finite solution checks can differ between columns. -/
structure Observations (m : ℕ) where
  scalar : Site → ℕ
  residual : Fin m → ℕ
  finite : Fin m → ℕ

def Observations.column {m} (t : Observations m) (j : Fin m) : Site → ℕ
  | .residual => t.residual j
  | .finiteSolve => t.finite j
  | s => t.scalar s

def Method.solveSites : Method → List Site
  | .lu => [.base, .factors, .upper, .residual]
  | .chol => [.base, .factors, .lower, .upper, .residual]

def Method.logSites : Method → List Site
  | .lu => [.base, .factors, .domain, .finiteBase, .finiteDiag, .positive]
  | .chol => [.base, .factors, .domain, .finiteBase, .finiteDiag, .logCore, .positive]

structure Wires where
  prior : List Site
  guard : List Site
  status : List Site
  mask : List Site

def code (sites : List Site) (t : Site → ℕ) := sites.toFinset.sup t

def Wires.check (g : Wires) (prior : List Site) (last : Site) : Bool :=
  let all := (last :: prior).toFinset
  decide (g.prior.toFinset = prior.toFinset ∧ g.guard.toFinset = all ∧
    g.status.toFinset = all ∧ g.mask.toFinset = all)

def Wires.Agrees (g : Wires) (prior : List Site) (last : Site) (t : Site → ℕ) : Prop :=
  let expected := code (last :: prior) t
  code g.prior t = code prior t ∧ code g.guard t = expected ∧
    code g.status t = expected ∧ code g.mask t = expected

private lemma wires {g : Wires} {prior : List Site} {last : Site}
    (h : g.check prior last = true) (t : Site → ℕ) : g.Agrees prior last t := by
  obtain ⟨a, b, c, d⟩ := of_decide_eq_true h
  simp only [Wires.Agrees, code, a, b, c, d, and_self]

structure Outputs where
  magnitude : Scalar
  phase : Option Scalar
  solve : Wires
  logdet : Wires

variable {Γ Δ Ω : List Shape} {n r m : ℕ}

abbrev Selected (Γ Δ Ω : List Shape) (n r m : ℕ) := Plan Γ Δ Ω n r m Outputs

def check (method : Method) (q : Query Γ n r m) (p : Selected Γ Δ Ω n r m) : Bool :=
  arithmetic q p && method.admits q &&
    decide (p.gates.magnitude = method.logValue ∧ p.gates.phase = method.signTest) &&
    p.gates.solve.check method.solveSites .finiteSolve &&
    p.gates.logdet.check method.logSites .finiteLog

def Agrees (method : Method) (q : Query Γ n r m) (p : Selected Γ Δ Ω n r m)
    (ρ : Env (Val ℝ) Γ) (w : PivotedSolve r m ℝ) (t : Observations m) : Prop :=
  let env : Env (Val ℝ) Ω := finalEnv q p ρ w
  let g := p.gates
  (∀ j, g.solve.Agrees method.solveSites .finiteSolve (t.column j) ∧
    (code g.solve.status (t.column j) = 0 →
      coefficient q ρ * col (env p.answer) j = col (ρ q.rhs) j ∧
      col (env p.reapplied) j = col (ρ q.rhs) j)) ∧
  g.logdet.Agrees method.logSites .finiteLog t.scalar ∧
  (code g.logdet.status t.scalar = 0 →
    (coefficient q ρ).PosDef ∧
    g.magnitude.eval (diagonal q ρ) w = Real.log (coefficient q ρ).det ∧
    ∀ test ∈ g.phase, test.eval (diagonal q ρ) w = 1)

/-- A single witness supplies both the triangular substitutions and the scalar
reductions. Neither output needs a successful observation of the other. -/
theorem sound (method : Method) (q : Query Γ n r m) (p : Selected Γ Δ Ω n r m)
    (accepted : check method q p = true) (ρ : Env (Val ℝ) Γ)
    (w : PivotedSolve r m ℝ) (t : Observations m)
    (hs : ∀ j, code (.finiteSolve :: method.solveSites) (t.column j) = 0 → Premises q p ρ w j)
    (hd : code (.finiteLog :: method.logSites) t.scalar = 0 → FactorSpec method q p ρ w) :
    Agrees method q p ρ w t := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq] at accepted
  obtain ⟨⟨⟨⟨arith, admitted⟩, value, sign⟩, solve⟩, det⟩ := accepted
  have scalar := wires det t.scalar
  refine ⟨fun j => ?_, scalar, fun ok => ?_⟩
  · have column := wires solve (t.column j)
    exact ⟨column, fun ok => solve_column q p arith ρ w j (hs j (column.2.2.1.symm.trans ok))⟩
  · rw [value, sign]
    exact logdet method q p arith admitted ρ w (hd (scalar.2.2.1.symm.trans ok))

end Structax.IR.Woodbury.Joint
