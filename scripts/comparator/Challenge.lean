import Structax.CheckedProduct
import Structax.CheckedSolve
import Structax.IR
import Structax.IR.Joint

/-!
These are the statements and definitions of four example outputs at d950540.
The two diagonal outputs share a slot. The two matrix actions exercise the
coordinate and symbolic interpretations. The proofs here are witnesses only.
-/

namespace Output0

open Structax.CheckedSolve
open scoped Classical

noncomputable def program : Term (k := 1) .matrix :=
  let b := Term.rhs (k := 1)
  let v0 := Term.protectedDiagonal (⟨0, by decide⟩ : Fin 1)
  let v1 := Term.expand v0
  let v2 := b / v1
  v2

noncomputable def entry : Entry 1 := ⟨[⟨0, by decide⟩], program.eval⟩

def status (valid : Fin 1 → Bool) (residual finite : Bool) : ℕ :=
  let s0 : ℕ := if valid ⟨0, by decide⟩ then 0 else 2
  let s1 : ℕ := if residual then 0 else 2
  let s2 : ℕ := max s0 s1
  let s3 : ℕ := if (if s2 = 0 then finite else true) then 0 else 2
  let s4 : ℕ := max s2 s3
  s4

theorem checked : Solves entry status := by
  have accepts (a : Fin 1 → Bool) (b c : Bool) :
      status a b c = 0 ↔ (∀ i, a i = true) ∧ b ∧ c := by
    simp [status, Fin.forall_fin_succ]
    grind
  have solves (d : Fin 1 → ℝ) (b : ℝ) (hd : ∀ s, d s ≠ 0) :
      coefficient entry.factors d * entry.value d b = b := by
    dsimp only [entry, coefficient, List.map, List.prod_cons, List.prod_nil, mul_one]
    conv => lhs; rhs; arg 1; dsimp only [program, HAdd.hAdd, HSub.hSub, HMul.hMul, HDiv.hDiv]
    dsimp only [Term.eval]
    simp only [ite_eq_left (hd _)]
    field_simp [hd]
  intro n m d b residual finite j
  dsimp only
  simp only [accepts, decide_eq_true_eq]
  exact ⟨True.intro, fun h i ↦ solves _ _ (fun s => h.1 s i)⟩

theorem bounded : Bounds entry status := bounds_of_solve checked

end Output0

namespace Output1

open Structax.CheckedProduct

def query : List (Factor 3) := [⟨⟨2, by decide⟩, true⟩, ⟨⟨0, by decide⟩, true⟩]

def program : Term 3 118 :=
  let v12 : Term 3 118 := .reciprocal ⟨12, by decide⟩ ⟨2, by decide⟩
  let v20 : Term 3 118 := .reciprocal ⟨20, by decide⟩ ⟨0, by decide⟩
  let v22 : Term 3 118 := .mul ⟨22, by decide⟩ v12 v20
  v22

def status (valid : Fin 3 → Bool) (finite : Bool) : ℕ :=
  let s0 : ℕ := if valid ⟨2, by decide⟩ then 0 else 2
  let s1 : ℕ := if valid ⟨0, by decide⟩ then 0 else 2
  let s2 : ℕ := max s0 s1
  let s3 : ℕ := if (if s2 = 0 then finite else true) then 0 else 2
  let s4 : ℕ := s3
  let s5 : ℕ := max s2 s4
  s5

theorem checked : Implements query program status := by
  constructor
  · rfl
  · intro valid finite
    simp [query]
    unfold status
    grind

theorem bounded : Bounds query program status := bounds_of_product checked

end Output1

open scoped Matrix

-- The query multiplies two matrices first. The chosen SSA applies them in turn.
theorem plan_certificate_0 {𝕜 : Type} [RCLike 𝕜]
    (x0 : Fin 2 → Fin 2 → ℝ) (x1 : Fin 2 → Fin 2 → ℝ) (x2 : Fin 2 → ℝ) :
    (![
      ((x0 0 0 : 𝕜) * (x1 0 0 : 𝕜) + (x0 0 1 : 𝕜) * (x1 1 0 : 𝕜)) * (x2 0 : 𝕜) +
      ((x0 0 0 : 𝕜) * (x1 0 1 : 𝕜) + (x0 0 1 : 𝕜) * (x1 1 1 : 𝕜)) * (x2 1 : 𝕜),
      ((x0 1 0 : 𝕜) * (x1 0 0 : 𝕜) + (x0 1 1 : 𝕜) * (x1 1 0 : 𝕜)) * (x2 0 : 𝕜) +
      ((x0 1 0 : 𝕜) * (x1 0 1 : 𝕜) + (x0 1 1 : 𝕜) * (x1 1 1 : 𝕜)) * (x2 1 : 𝕜)]
      : Fin 2 → 𝕜) =
    (![
      (x0 0 0 : 𝕜) * ((x1 0 0 : 𝕜) * (x2 0 : 𝕜) + (x1 0 1 : 𝕜) * (x2 1 : 𝕜)) +
      (x0 0 1 : 𝕜) * ((x1 1 0 : 𝕜) * (x2 0 : 𝕜) + (x1 1 1 : 𝕜) * (x2 1 : 𝕜)),
      (x0 1 0 : 𝕜) * ((x1 0 0 : 𝕜) * (x2 0 : 𝕜) + (x1 0 1 : 𝕜) * (x2 1 : 𝕜)) +
      (x0 1 1 : 𝕜) * ((x1 1 0 : 𝕜) * (x2 0 : 𝕜) + (x1 1 1 : 𝕜) * (x2 1 : 𝕜))]
      : Fin 2 → 𝕜) := by
  funext i
  fin_cases i <;> simp <;> ring

def plan_equality_obligation_1 (x0 : Matrix (Fin 20) (Fin 20) ℝ) (x1 : Fin 20 → ℝ) : Prop :=
    let v0 : Fin 20 → ℝ := (fun i0 i1 ↦ ((x0 i0 i1) : ℝ)) *ᵥ (fun i0 ↦ ((x1 i0) : ℝ))
    ((fun i0 i1 ↦ ((x0 i0 i1) : ℝ)) *ᵥ (fun i0 ↦ ((x1 i0) : ℝ))) = v0

theorem symbolic_action (A : Matrix (Fin 20) (Fin 20) ℝ) (x : Fin 20 → ℝ) :
    plan_equality_obligation_1 A x := rfl

/- Independent typed interpretation of the same two actions. At the input
scope the slots are A, B, x, M, y. The final scope prepends M y, A (B x), B x.
Each result's own register must control all three of its status edges. -/
namespace Typed
open Structax.IR

def inputs : List Shape := [⟨2, some 2⟩, ⟨2, some 2⟩, ⟨2, none⟩, ⟨20, some 20⟩, ⟨20, none⟩]
def result : List Shape := [⟨2, none⟩, ⟨20, none⟩]
def query : Tuple (Expr inputs) result :=
  .cons (.mul (.mul (.input (reg inputs 0)) (.input (reg inputs 1))) (.input (reg inputs 2)))
    (.cons (.mul (.input (reg inputs 3)) (.input (reg inputs 4))) .nil)

def scope : List Shape := [⟨20, none⟩, ⟨2, none⟩, ⟨2, none⟩] ++ inputs
def program : Program inputs scope :=
  let args : Program inputs inputs := .inputs
  let bx := args.bind (.mul (reg _ 1) (reg _ 2))
  let abx := bx.bind (.mul (reg _ 1) (reg _ 0))
  let my := abx.bind (.mul (reg _ 5) (reg _ 6))
  my

def outputs : Tuple (Output scope) result :=
  .cons ⟨reg scope 1, .finite .zero (reg scope 1) 2, .finite .zero (reg scope 1) 2,
      .finite .zero (reg scope 1) 2⟩
    (.cons ⟨reg scope 0, .finite .zero (reg scope 0) 2, .finite .zero (reg scope 0) 2,
      .finite .zero (reg scope 0) 2⟩ .nil)

theorem checked {K : Type} [RCLike K] (ρ : Env (Val K) inputs) (tests : FiniteTests scope) :
    Agrees program ρ tests query outputs :=
  sound program query outputs (by decide +kernel) ρ tests

end Typed

/- D + U W with three independent right-hand sides. The two regions share
D⁻¹ B. Check the operands on both sides of the rank-two kernel boundary. -/
namespace Update

open Structax.IR
open Structax.IR.Woodbury

def inputs : List Shape := [⟨8, none⟩, ⟨8, some 2⟩, ⟨2, some 8⟩, ⟨8, some 3⟩]
def query : Query inputs 8 2 3 :=
  ⟨reg inputs 0, .input (reg inputs 1), .input (reg inputs 2), reg inputs 3⟩

-- I₂, D⁻¹, D, d, U, W, B
def start := Start inputs 8 2
def prepared : List Shape :=
  [⟨2, some 3⟩, ⟨8, some 3⟩, ⟨2, some 2⟩, ⟨2, some 2⟩, ⟨8, some 2⟩] ++ start
def prepare : Program start prepared :=
  let args : Program start start := .inputs
  let invU := args.bind (.mul (reg _ 1) (reg _ 4))
  let gram := invU.bind (.mul (reg _ 6) (reg _ 0))
  let core := gram.bind (.add (reg _ 2) (reg _ 0))
  let invB := core.bind (.mul (reg _ 4) (reg _ 9))
  let projected := invB.bind (.mul (reg _ 9) (reg _ 0))
  projected

def solved := rect 2 3 :: prepared
def finished : List Shape :=
  [⟨8, some 3⟩, ⟨8, some 3⟩, ⟨2, some 3⟩, ⟨8, some 3⟩,
   ⟨8, some 3⟩, ⟨8, some 3⟩, ⟨8, some 3⟩, ⟨8, some 3⟩] ++ solved
def finish : Program solved finished :=
  let args : Program solved solved := .inputs
  let uz := args.bind (.mul (reg _ 10) (reg _ 0))
  let correction := uz.bind (.mul (reg _ 8) (reg _ 0))
  let neg := correction.bind (.scale (-1) (reg _ 0))
  let x := neg.bind (.add (reg _ 5) (reg _ 0))
  let dx := x.bind (.mul (reg _ 12) (reg _ 0))
  let wx := dx.bind (.mul (reg _ 16) (reg _ 1))
  let uwx := wx.bind (.mul (reg _ 16) (reg _ 0))
  let ax := uwx.bind (.add (reg _ 2) (reg _ 0))
  ax

def signals (t : Tests) : ℕ × ℕ × ℕ :=
  let base : ℕ := if t.base then 0 else 2
  let factors : ℕ := if t.factors then 0 else 2
  let pivots : ℕ := if t.pivots then 0 else 2
  let residual : ℕ := if t.residual then 0 else 2
  let lu := max base factors
  let system := max lu pivots
  let prior := max system residual
  let finite : ℕ := if (if prior = 0 then t.finite else true) then 0 else 2
  let status := max prior finite
  (max (max (max (max base factors) pivots) residual) finite, status, status)

def gates : Gates :=
  ⟨fun t => (signals t).1, fun t => (signals t).2.1, fun t => (signals t).2.2⟩

def program : Plan inputs prepared finished 8 2 3 :=
  ⟨prepare, reg prepared 2, reg prepared 0, finish, reg finished 4, reg finished 0, gates⟩

theorem checked {K : Type} [RCLike K] (ρ : Env (Val K) inputs)
    (w : PivotedSolve 2 3 K) (t : Tests) (j : Fin 3)
    (h : t.code = 0 → Premises query program ρ w j) :
    Woodbury.Agrees query program ρ w t j :=
  Woodbury.sound query program (by decide +kernel) ρ w t j h

end Update

/- The LU query uses the same two regions as Update. Its sign must read
the parity of the RHS permutation. Both outputs share base and factors. -/
namespace LUPair

open Structax.IR
open Structax.IR.Woodbury

def inputs : List Shape := [⟨8, none⟩, ⟨8, some 2⟩, ⟨2, some 8⟩, ⟨8, some 3⟩]
def query : Query inputs 8 2 3 :=
  ⟨reg inputs 0, .input (reg inputs 1), .input (reg inputs 2), reg inputs 3⟩

-- I₂, D⁻¹, D, d, U, W, B
def start := Start inputs 8 2
def prepared : List Shape :=
  [⟨2, some 3⟩, ⟨8, some 3⟩, ⟨2, some 2⟩, ⟨2, some 2⟩, ⟨8, some 2⟩] ++ start
def prepare : Program start prepared :=
  let args : Program start start := .inputs
  let invU := args.bind (.mul (reg _ 1) (reg _ 4))
  let gram := invU.bind (.mul (reg _ 6) (reg _ 0))
  let core := gram.bind (.add (reg _ 2) (reg _ 0))
  let invB := core.bind (.mul (reg _ 4) (reg _ 9))
  let projected := invB.bind (.mul (reg _ 9) (reg _ 0))
  projected

def solved := rect 2 3 :: prepared
def finished : List Shape :=
  [⟨8, some 3⟩, ⟨8, some 3⟩, ⟨2, some 3⟩, ⟨8, some 3⟩,
   ⟨8, some 3⟩, ⟨8, some 3⟩, ⟨8, some 3⟩, ⟨8, some 3⟩] ++ solved
def finish : Program solved finished :=
  let args : Program solved solved := .inputs
  let uz := args.bind (.mul (reg _ 10) (reg _ 0))
  let correction := uz.bind (.mul (reg _ 8) (reg _ 0))
  let neg := correction.bind (.scale (-1) (reg _ 0))
  let x := neg.bind (.add (reg _ 5) (reg _ 0))
  let dx := x.bind (.mul (reg _ 12) (reg _ 0))
  let wx := dx.bind (.mul (reg _ 16) (reg _ 1))
  let uwx := wx.bind (.mul (reg _ 16) (reg _ 0))
  let ax := uwx.bind (.add (reg _ 2) (reg _ 0))
  ax

open Structax.IR.Woodbury.Joint

def method : Method := .lu
def program : Selected inputs prepared finished 8 2 3 :=
  ⟨prepare, reg prepared 2, reg prepared 0, finish, reg finished 4, reg finished 0,
   ⟨.add .logBase (.add (.literal 0) .logUpper),
    some (.mul .phaseBase (.mul (.mul .parity (.literal 1)) .phaseUpper)),
    ⟨[.base, .factors, .upper, .residual],
     [.base, .factors, .upper, .residual, .finiteSolve],
     [.base, .factors, .upper, .residual, .finiteSolve],
     [.base, .factors, .upper, .residual, .finiteSolve]⟩,
    ⟨[.finiteBase, .base, .factors, .finiteDiag, .domain, .positive],
     [.finiteBase, .base, .factors, .finiteDiag, .domain, .positive, .finiteLog],
     [.finiteBase, .base, .factors, .finiteDiag, .domain, .positive, .finiteLog],
     [.finiteBase, .base, .factors, .finiteDiag, .domain, .positive, .finiteLog]⟩⟩⟩

theorem checked (ρ : Env (Val ℝ) inputs) (w : PivotedSolve 2 3 ℝ)
    (t : Observations 3)
    (hs : ∀ j, code (.finiteSolve :: method.solveSites) (t.column j) = 0 →
      Premises query program ρ w j)
    (hd : code (.finiteLog :: method.logSites) t.scalar = 0 → FactorSpec method query program ρ w) :
    Joint.Agrees method query program ρ w t :=
  Joint.sound method query program (by decide +kernel) ρ w t hs hd

end LUPair

/- For a positive base and a Gram update the only thin input is U.
The log determinant must read twice the log diagonal of the lower factor. -/
namespace GramPair
open Structax.IR
open Structax.IR.Woodbury
open Structax.IR.Woodbury.Joint

def inputs : List Shape := [⟨8, none⟩, ⟨8, some 2⟩, ⟨8, some 3⟩]
def query : Query inputs 8 2 3 :=
  ⟨reg inputs 0, .input (reg inputs 1), .trans (.input (reg inputs 1)), reg inputs 2⟩

def start := Start inputs 8 2
def prepared : List Shape :=
  [⟨2, some 3⟩, ⟨8, some 3⟩, ⟨2, some 2⟩, ⟨2, some 2⟩, ⟨8, some 2⟩, ⟨2, some 8⟩] ++ start
def prepare : Program start prepared :=
  let args : Program start start := .inputs
  let ut := args.bind (.trans (reg _ 4))
  let invU := ut.bind (.mul (reg _ 2) (reg _ 5))
  let gram := invU.bind (.mul (reg _ 1) (reg _ 0))
  let core := gram.bind (.add (reg _ 3) (reg _ 0))
  let invB := core.bind (.mul (reg _ 5) (reg _ 9))
  let projected := invB.bind (.mul (reg _ 4) (reg _ 0))
  projected

def solved := rect 2 3 :: prepared
def finished : List Shape :=
  [⟨8, some 3⟩, ⟨8, some 3⟩, ⟨2, some 3⟩, ⟨8, some 3⟩,
   ⟨8, some 3⟩, ⟨8, some 3⟩, ⟨8, some 3⟩, ⟨8, some 3⟩] ++ solved
def finish : Program solved finished :=
  let args : Program solved solved := .inputs
  let uz := args.bind (.mul (reg _ 11) (reg _ 0))
  let correction := uz.bind (.mul (reg _ 9) (reg _ 0))
  let neg := correction.bind (.scale (-1) (reg _ 0))
  let x := neg.bind (.add (reg _ 5) (reg _ 0))
  let dx := x.bind (.mul (reg _ 13) (reg _ 0))
  let utx := dx.bind (.mul (reg _ 11) (reg _ 1))
  let uutx := utx.bind (.mul (reg _ 17) (reg _ 0))
  let ax := uutx.bind (.add (reg _ 2) (reg _ 0))
  ax

def method : Method := .chol
def program : Selected inputs prepared finished 8 2 3 :=
  ⟨prepare, reg prepared 2, reg prepared 0, finish, reg finished 4, reg finished 0,
   ⟨.add (.add (.literal 0) .logPositive) (.mul (.literal 2) .logLower), none,
    ⟨[.base, .factors, .lower, .upper, .residual],
     [.base, .factors, .lower, .upper, .residual, .finiteSolve],
     [.base, .factors, .lower, .upper, .residual, .finiteSolve],
     [.base, .factors, .lower, .upper, .residual, .finiteSolve]⟩,
    ⟨[.domain, .finiteBase, .base, .factors, .finiteDiag, .logCore, .positive],
     [.domain, .finiteBase, .base, .factors, .finiteDiag, .logCore, .positive, .finiteLog],
     [.domain, .finiteBase, .base, .factors, .finiteDiag, .logCore, .positive, .finiteLog],
     [.domain, .finiteBase, .base, .factors, .finiteDiag, .logCore, .positive, .finiteLog]⟩⟩⟩

theorem checked (ρ : Env (Val ℝ) inputs) (w : PivotedSolve 2 3 ℝ)
    (t : Observations 3)
    (hs : ∀ j, code (.finiteSolve :: method.solveSites) (t.column j) = 0 →
      Premises query program ρ w j)
    (hd : code (.finiteLog :: method.logSites) t.scalar = 0 → FactorSpec method query program ρ w) :
    Joint.Agrees method query program ρ w t :=
  Joint.sound method query program (by decide +kernel) ρ w t hs hd

end GramPair
