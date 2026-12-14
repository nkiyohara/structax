module

public import Structax.ErrorBounds.Diagonal

public section

namespace Structax.CheckedSolve

open scoped Classical

variable {k : ℕ}

/-- Input roles come from the query. A slot can occur more than once in
the original operator even when the program shares its validity check. -/
structure Entry (k : ℕ) where
  factors : List (Fin k)
  value : (Fin k → ℝ) → ℝ → ℝ

def coefficient (factors : List (Fin k)) (d : Fin k → ℝ) : ℝ := (factors.map d).prod

abbrev Status (k : ℕ) := (Fin k → Bool) → Bool → Bool → ℕ

/-- Independent query contract. Both numerical checks on a column are arbitrary.
Success must be possible whenever all diagonal and numerical checks pass. -/
def Solves (entry : Entry k) (status : Status k) : Prop :=
  ∀ {n m : ℕ} (d : Fin k → Fin n → ℝ) (b : Fin n → Fin m → ℝ)
    (residual finite : Fin m → Bool) (j : Fin m),
    let ok := status (fun s => decide (∀ i, d s i ≠ 0)) (residual j) (finite j) = 0
    (ok ↔ (∀ s i, d s i ≠ 0) ∧ residual j = true ∧ finite j = true) ∧
    (ok → ∀ i, coefficient entry.factors (fun s => d s i) *
      entry.value (fun s => d s i) (b i j) = b i j)

/-- The four ranks of the pointwise fragment. A vector does not broadcast
directly to a matrix, even if the number of rows happens to equal the width. -/
inductive Shape where
  | scalar | vector | column | matrix | invalid

def Shape.broadcast : Shape → Shape → Shape
  | .scalar, s | s, .scalar => s
  | .vector, .vector => .vector
  | .column, .column => .column
  | .matrix, .matrix | .matrix, .column | .column, .matrix => .matrix
  | _, _ => .invalid

/-- A row program is a typed term with exactly two distinct input roles.
Every binary instruction computes its output shape. An illegal broadcast
stays invalid all the way to the root. -/
inductive Term {k : ℕ} : Shape → Type where
  | diagonal : Fin k → Term .vector
  | rhs : Term .matrix
  | literal : ℝ → Term .scalar
  | protectedDiagonal : Fin k → Term .vector
  | expand : Term .vector → Term .column
  | add {s t} : Term s → Term t → Term (s.broadcast t)
  | sub {s t} : Term s → Term t → Term (s.broadcast t)
  | mul {s t} : Term s → Term t → Term (s.broadcast t)
  | div {s t} : Term s → Term t → Term (s.broadcast t)

instance {s t} : HAdd (Term (k := k) s) (Term (k := k) t) (Term (k := k) (s.broadcast t)) := ⟨Term.add⟩
instance {s t} : HSub (Term (k := k) s) (Term (k := k) t) (Term (k := k) (s.broadcast t)) := ⟨Term.sub⟩
instance {s t} : HMul (Term (k := k) s) (Term (k := k) t) (Term (k := k) (s.broadcast t)) := ⟨Term.mul⟩
instance {s t} : HDiv (Term (k := k) s) (Term (k := k) t) (Term (k := k) (s.broadcast t)) := ⟨Term.div⟩

/-- Interpret at arbitrary row i and column j, with d = dᵢ and b = bᵢⱼ.
Every real input is finite. Only the nonzero part of the mask remains. -/
noncomputable def Term.eval {s} (v : Term (k := k) s) (d : Fin k → ℝ) (b : ℝ) : ℝ :=
  match v with
  | .diagonal i => d i
  | .rhs => b
  | .literal k => k
  | .protectedDiagonal i => if d i ≠ 0 then d i else 1
  | .expand x => x.eval d b
  | .add x y => x.eval d b + y.eval d b
  | .sub x y => x.eval d b - y.eval d b
  | .mul x y => x.eval d b * y.eval d b
  | .div x y => x.eval d b / y.eval d b

open Structax.ErrorBounds

/-- For any actual returned column y (including rounded results), compare with
the exact value of this program at the same diagonal and right-hand side. -/
def Bounds (entry : Entry k) (status : Status k) : Prop :=
  ∀ {n m : ℕ} (d : Fin k → Fin n → ℝ) (b y : Fin n → Fin m → ℝ)
    (residual finite : Fin m → Bool) (j : Fin m) (ε : ℝ),
    let a := fun i => coefficient entry.factors (fun s => d s i)
    status (fun s => decide (∀ i, d s i ≠ 0)) (residual j) (finite j) = 0 →
    0 ≤ ε → accepted ε a (fun i => b i j) (fun i => y i j) →
    guarantees ε a (fun i => b i j) (fun i => y i j)
      (fun i => entry.value (fun s => d s i) (b i j))

theorem bounds_of_solve {entry : Entry k} {status : Status k}
    (proof : Solves entry status) : Bounds entry status := by
  intro n m d b y residual finite j ε a ok he hc
  obtain ⟨checks, equation⟩ := proof d b residual finite j
  have hn (i : Fin n) : a i ≠ 0 := by
    unfold a coefficient
    apply List.prod_ne_zero
    simpa only [List.mem_map, not_exists, not_and] using
      (fun s (_ : s ∈ entry.factors) => (checks.mp ok).1 s i)
  exact diagonal_bounds hn (equation ok) he hc

end Structax.CheckedSolve
