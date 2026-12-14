module

public import Structax.IR
import all Structax.IR

public section

/-!
# Connecting straight-line regions across a kernel

Substitution connects the register file after a call to expressions before it.
A pivoted solve is specified by a bijective row map, a factorization and two
triangular equations. Neither triangular equation mentions the other columns.
-/

namespace Structax.IR

variable {Γ Δ : List Shape} {s : Shape} {K : Type} [RCLike K]

def Expr.subst (σ : Env (Expr Γ) Δ) {s : Shape} : Expr Δ s → Expr Γ s
  | .input r => σ r
  | .mul a b => .mul (subst σ a) (subst σ b)
  | .add a b => .add (subst σ a) (subst σ b)
  | .scale c a => .scale c (subst σ a)
  | .trans a => .trans (subst σ a)
  | .conj a => .conj (subst σ a)

lemma Expr.eval_subst (σ : Env (Expr Γ) Δ) (x : Expr Δ s) (ρ : Env (Val K) Γ) :
    (x.subst σ).eval ρ = x.eval (fun r => (σ r).eval ρ) := by
  induction x <;> simp_all only [subst, eval]

lemma Expr.match_sound (a b : Expr Γ s) (h : a.normalize = b.normalize)
    (ρ : Env (Val K) Γ) : a.eval ρ = b.eval ρ := by
  simpa only [eval_normalize] using congrArg (fun e => e.eval ρ) h

abbrev Mat (n m : ℕ) (K : Type) := Matrix (Fin n) (Fin m) K
abbrev rect (n m : ℕ) : Shape := ⟨n, some m⟩

variable {m n r : ℕ}

def col (x : Mat n m K) (j : Fin m) := x.submatrix id (fun _ : Unit => j)

lemma col_mul (a : Mat n r K) (x : Mat r m K) (j : Fin m) :
    col (a * x) j = a * col x j := by
  ext i k
  simp only [col, Matrix.mul_apply, Matrix.submatrix_apply, id_eq]

/-- Exact interpretations of the packed factors, pivot gather and two solves.
The row map selects input rows in the order returned by the LU kernel. -/
structure PivotedSolve (r m : ℕ) (K : Type) where
  rows : Equiv.Perm (Fin r)
  lower : Mat r r K
  upper : Mat r r K
  intermediate : Mat r m K
  solution : Mat r m K

namespace PivotedSolve

def Contracts (w : PivotedSolve r m K) (a : Mat r r K) (b : Mat r m K) (j : Fin m) : Prop :=
  w.lower * w.upper = a.submatrix w.rows id ∧
  w.lower * col w.intermediate j = col (b.submatrix w.rows id) j ∧
  w.upper * col w.solution j = col w.intermediate j

/-- Row pivoting cancels only when the projected RHS uses the same permutation. -/
theorem solve (w : PivotedSolve r m K) {a : Mat r r K} {b : Mat r m K} {j : Fin m}
    (h : w.Contracts a b j) : a * col w.solution j = col b j := by
  obtain ⟨factors, forward, backward⟩ := h
  rw [← backward, ← Matrix.mul_assoc, factors] at forward
  ext i k
  have e := congrArg (fun z => z (w.rows.symm i) k) forward
  simpa only [col, Matrix.mul_apply, Matrix.submatrix_apply, id_eq, Equiv.apply_symm_apply] using e

end PivotedSolve

end Structax.IR
