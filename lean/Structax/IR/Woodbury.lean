module

public import Structax.IR.Kernel
import all Structax.IR
import all Structax.IR.Kernel

public section

/-!
# Translation validation for a diagonal base with a low-rank update

The call to the small pivoted solve splits the selected arithmetic into two
straight-line regions. The first region cannot read the result of the solve.
The second shares *all* earlier registers. The final residual must apply the
original coefficient to the actual returned register.
-/

namespace Structax.IR.Woodbury

variable {Γ Δ Ω : List Shape} {n r m : ℕ} {K : Type} [RCLike K]

/-- The query reads only the original input slots. -/
structure Query (Γ : List Shape) (n r m : ℕ) where
  diagonal : Ref Γ ⟨n, none⟩
  left : Expr Γ (rect n r)
  right : Expr Γ (rect r n)
  rhs : Ref Γ (rect n m)

/-- A scalar pivot failure affects every column. The last two tests are local. -/
structure Tests where
  base : Bool
  factors : Bool
  pivots : Bool
  residual : Bool
  finite : Bool

def Tests.code (t : Tests) : ℕ :=
  if t.base && t.factors && t.pivots && t.residual && t.finite then 0 else 2

structure Gates where
  guard : Tests → ℕ
  status : Tests → ℕ
  mask : Tests → ℕ

def Gates.matches (g : Gates) (t : Tests) : Bool :=
  g.guard t == t.code && g.status t == t.code && g.mask t == t.code

def Gates.check (g : Gates) : Bool :=
  decide (∀ a b c d e : Bool, g.matches ⟨a, b, c, d, e⟩ = true)

/-- The first three slots are symbolic actions, never formed n × n arrays. -/
abbrev Start (Γ : List Shape) (n r : ℕ) := rect r r :: rect n n :: rect n n :: Γ

structure Plan (Γ Δ Ω : List Shape) (n r m : ℕ) (G : Type := Gates) where
  prepare : Program (Start Γ n r) Δ
  core : Ref Δ (rect r r)
  projected : Ref Δ (rect r m)
  finish : Program (rect r m :: Δ) Ω
  answer : Ref Ω (rect n m)
  reapplied : Ref Ω (rect n m)
  gates : G

variable {G : Type}

def original : Env (Expr (Start Γ n r)) Γ :=
  fun x => .input (.prev (.prev (.prev x)))

def liftExpr {s : Shape} : Env (Expr (s :: Γ)) Γ := fun x => .input (.prev x)

/-- Reuse the expressions from the first region below a fresh solve result. -/
def Plan.after (p : Plan Γ Δ Ω n r m G) :
    Env (Expr (rect r m :: Start Γ n r)) (rect r m :: Δ) :=
  Env.bind (fun x => (p.prepare.expand x).subst liftExpr) (.input .here)

def arithmetic (q : Query Γ n r m) (p : Plan Γ Δ Ω n r m G) : Bool :=
  let eye : Expr (Start Γ n r) (rect r r) := .input .here
  let inv : Expr (Start Γ n r) (rect n n) := .input (.prev .here)
  let base : Expr (Start Γ n r) (rect n n) := .input (.prev (.prev .here))
  let u := q.left.subst (original (n := n) (r := r))
  let w := q.right.subst (original (n := n) (r := r))
  let rhs := Expr.mul inv (original q.rhs)
  let core := eye.add (w.mul (inv.mul u))
  let z : Expr (rect r m :: Start Γ n r) (rect r m) := .input .here
  let correction := ((inv.mul u).subst liftExpr).mul z
  let expected := (rhs.subst liftExpr).add (.scale (-1) correction)
  let x := (p.finish.expand p.answer).subst p.after
  let ax := (p.finish.expand p.reapplied).subst p.after
  let coefficient := base.add (u.mul w)
  decide ((p.prepare.expand p.core).normalize = core.normalize) &&
    decide ((p.prepare.expand p.projected).normalize = (w.mul rhs).normalize) &&
    decide (x.normalize = expected.normalize) &&
    decide (ax.normalize = ((coefficient.subst liftExpr).mul x).normalize)

def check (q : Query Γ n r m) (p : Plan Γ Δ Ω n r m) : Bool :=
  arithmetic q p && p.gates.check

abbrev diagonal (q : Query Γ n r m) (ρ : Env (Val K) Γ) := fun i => ρ q.diagonal i 0

noncomputable def initial (q : Query Γ n r m) (ρ : Env (Val K) Γ) :
    Env (Val K) (Start Γ n r) :=
  Env.bind (s := rect r r)
    (Env.bind (s := rect n n)
      (Env.bind (s := rect n n) ρ (Matrix.diagonal (diagonal q ρ)))
      (Matrix.diagonal (fun i => (diagonal q ρ i)⁻¹))) 1

noncomputable def coefficient (q : Query Γ n r m) (ρ : Env (Val K) Γ) : Mat n n K :=
  Matrix.diagonal (diagonal q ρ) + q.left.eval ρ * q.right.eval ρ

noncomputable def finalEnv (q : Query Γ n r m) (p : Plan Γ Δ Ω n r m G)
    (ρ : Env (Val K) Γ) (w : PivotedSolve r m K) : Env (Val K) Ω :=
  p.finish.run (Env.bind (s := rect r m) (p.prepare.run (initial q ρ)) w.solution)

/-- No assumption about a failed column's arithmetic is needed. -/
def Premises (q : Query Γ n r m) (p : Plan Γ Δ Ω n r m G) (ρ : Env (Val K) Γ)
    (w : PivotedSolve r m K) (j : Fin m) : Prop :=
  let pre : Env (Val K) Δ := p.prepare.run (initial q ρ)
  (∀ i, diagonal q ρ i ≠ 0) ∧ w.Contracts (pre p.core) (pre p.projected) j

def Agrees (q : Query Γ n r m) (p : Plan Γ Δ Ω n r m) (ρ : Env (Val K) Γ)
    (w : PivotedSolve r m K) (t : Tests) (j : Fin m) : Prop :=
  let env : Env (Val K) Ω := finalEnv q p ρ w
  p.gates.guard t = t.code ∧ p.gates.status t = t.code ∧ p.gates.mask t = t.code ∧
  (p.gates.status t = 0 →
    coefficient q ρ * col (env p.answer) j = col (ρ q.rhs) j ∧
    col (env p.reapplied) j = col (ρ q.rhs) j)

private lemma region (q : Query Γ n r m) (p : Plan Γ Δ Ω n r m G)
    (ρ : Env (Val K) Γ) (w : PivotedSolve r m K) {s : Shape} (x : Ref Ω s) :
    ((p.finish.expand x).subst p.after).eval
      (Env.bind (s := rect r m) (initial q ρ) w.solution) = finalEnv q p ρ w x := by
  rw [Expr.eval_subst]
  have h : (fun {s} (a : Ref (rect r m :: Δ) s) =>
      (p.after a).eval (Env.bind (s := rect r m) (initial q ρ) w.solution)) =
      (fun {s} (a : Ref (rect r m :: Δ) s) =>
        Env.bind (s := rect r m) (p.prepare.run (initial q ρ)) w.solution a) := by
    funext s a
    cases a with
    | here => rfl
    | prev b =>
      simp only [Plan.after, Env.bind, Expr.eval_subst, liftExpr, Expr.eval]
      exact congrFun (congrFun (p.prepare.eval_expand (initial q ρ)) _) b
  rw [h]
  exact congrFun (congrFun (p.finish.eval_expand _) _) x

private lemma correction (d e : Mat n n K) (u : Mat n r K) (v : Mat r n K)
    (b : Matrix (Fin n) Unit K) (z : Matrix (Fin r) Unit K)
    (inverse : d * e = 1) (core : (1 + v * (e * u)) * z = v * (e * b)) :
    (d + u * v) * (e * b - e * u * z) = b := by
  rw [Matrix.add_mul, Matrix.one_mul, Matrix.mul_assoc v] at core
  have step : v * (e * b - e * u * z) = z := by
    rw [Matrix.mul_sub, ← core, add_sub_cancel_right]
  rw [Matrix.add_mul, Matrix.mul_assoc u, step, Matrix.mul_sub, ← Matrix.mul_assoc,
    inverse, Matrix.one_mul, ← Matrix.mul_assoc d, ← Matrix.mul_assoc d, inverse,
    Matrix.one_mul, sub_add_cancel]

lemma core_eq (q : Query Γ n r m) (p : Plan Γ Δ Ω n r m G)
    (accepted : arithmetic q p = true) (ρ : Env (Val K) Γ) :
    p.prepare.run (initial q ρ) p.core =
      1 + q.right.eval ρ * (Matrix.diagonal (fun i => (diagonal q ρ i)⁻¹) * q.left.eval ρ) := by
  simp only [arithmetic, Bool.and_eq_true, decide_eq_true_eq] at accepted
  have c := Expr.match_sound _ _ accepted.1.1.1 (initial q ρ)
  rw [congrFun (congrFun (p.prepare.eval_expand (initial q ρ)) _) p.core] at c
  simpa only [Expr.eval, Expr.eval_subst, original, initial, Env.bind] using c

lemma solve_column (q : Query Γ n r m) (p : Plan Γ Δ Ω n r m G)
    (accepted : arithmetic q p = true) (ρ : Env (Val K) Γ)
    (w : PivotedSolve r m K) (j : Fin m) (h : Premises q p ρ w j) :
    coefficient q ρ * col (finalEnv q p ρ w p.answer) j = col (ρ q.rhs) j ∧
    col (finalEnv q p ρ w p.reapplied) j = col (ρ q.rhs) j := by
  have c := core_eq q p accepted ρ
  simp only [arithmetic, Bool.and_eq_true, decide_eq_true_eq] at accepted
  obtain ⟨⟨⟨_, rhs⟩, answer⟩, action⟩ := accepted
  obtain ⟨hd, lu⟩ := h
  have b := Expr.match_sound _ _ rhs (initial q ρ)
  have a := Expr.match_sound _ _ answer (Env.bind (s := rect r m) (initial q ρ) w.solution)
  have y := Expr.match_sound _ _ action (Env.bind (s := rect r m) (initial q ρ) w.solution)
  rw [region] at a
  rw [region, Expr.eval, region] at y
  rw [congrFun (congrFun (p.prepare.eval_expand (initial q ρ)) _) p.projected] at b
  simp only [c, b] at lu
  simp only [Expr.eval_subst, Expr.eval, original, liftExpr, initial, Env.bind,
    Rat.cast_neg, Rat.cast_one, neg_one_smul, ← sub_eq_add_neg] at lu a y
  have eqn := w.solve lu
  rw [col_mul, col_mul] at eqn
  have inv : Matrix.diagonal (diagonal q ρ) *
      Matrix.diagonal (fun i => (diagonal q ρ i)⁻¹) = 1 := by
    rw [Matrix.diagonal_mul_diagonal]
    simp only [mul_inv_cancel₀ (hd _), Matrix.diagonal_one]
  suffices ok : coefficient q ρ * col (finalEnv q p ρ w p.answer) j = col (ρ q.rhs) j by
    exact ⟨ok, by rw [y, col_mul]; exact ok⟩
  have col_sub (x y : Mat n m K) : col (x - y) j = col x j - col y j := rfl
  rw [a, col_sub, col_mul, col_mul]
  exact correction _ _ _ _ _ _ inv eqn

/-- For every input, pivot map and column, acceptance enforces all three
status edges. On a successful column, the local kernel equations imply that
the returned value solves the original system and the residual uses its RHS. -/
theorem sound (q : Query Γ n r m) (p : Plan Γ Δ Ω n r m) (accepted : check q p = true)
    (ρ : Env (Val K) Γ) (w : PivotedSolve r m K) (t : Tests) (j : Fin m)
    (h : t.code = 0 → Premises q p ρ w j) : Agrees q p ρ w t j := by
  obtain ⟨equations, status⟩ := Bool.and_eq_true _ _ |>.mp accepted
  unfold Gates.check at status
  have wires := of_decide_eq_true status t.base t.factors t.pivots t.residual t.finite
  change p.gates.matches t = true at wires
  simp only [Gates.matches, Bool.and_eq_true, beq_iff_eq] at wires
  exact ⟨wires.1.1, wires.1.2, wires.2, fun ok =>
    solve_column q p equations ρ w j (h (wires.1.2.symm.trans ok))⟩

end Structax.IR.Woodbury
