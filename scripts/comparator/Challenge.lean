import Structax.CheckedProduct
import Structax.CheckedSolve
import Structax.IR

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

def program : Term 3 108 :=
  let v12 : Term 3 108 := .reciprocal ⟨12, by decide⟩ ⟨2, by decide⟩
  let v20 : Term 3 108 := .reciprocal ⟨20, by decide⟩ ⟨0, by decide⟩
  let v22 : Term 3 108 := .mul ⟨22, by decide⟩ v12 v20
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
