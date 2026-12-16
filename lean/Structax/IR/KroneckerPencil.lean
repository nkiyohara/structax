module

public import Structax.IR.DiagonalKernel
public import Mathlib.LinearAlgebra.Matrix.Kronecker
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import all Structax.IR
import all Structax.IR.Kernel
import all Structax.IR.DiagonalKernel

@[expose] public section

/-!
# Kronecker pencils through finite index casts

The query is `w₁ A₁ ⊗ B₁ + w₂ A₂ ⊗ B₂` over the original input slots, with
rectangular factors. The plan never forms it. It stores the operand as a grid
and multiplies one axis at a time, and it solves a definite square pencil in the
joint eigenbasis of each axis.

An array cast moves entries and computes nothing. Its result is a slot of the
start scope and its *view* states which row-major position each entry came from.
Every view is compared with the one its role needs, so a cast that keeps the
shape but changes the order is rejected, even when both axes have one size. The
arithmetic between casts is one frozen `Program`.

Three layouts of one column of the operand share the page `Fin m → Fin n → K`:
the flat column of length `m * n`, the first axis leading and the second axis
leading. Each kernel result is a slot too. Its exact equation is a premise of a
successful column only.
-/

namespace Structax.IR.KroneckerPencil

open scoped Matrix Kronecker

variable {Γ S Ω : List Shape} {m n p q w : ℕ} {k : Option ℕ} {K : Type}

/-! ## Row-major positions -/

/-- The columns of an operand. A vector has one. -/
abbrev cols (k : Option ℕ) : ℕ := match k with | none => 1 | some r => r

/-- The row-major index of a pair. -/
def pair (a : Fin m) (b : Fin n) : Fin (m * n) := finProdFinEquiv (a, b)

lemma pair_val (a : Fin m) (b : Fin n) : (pair a b : ℕ) = a * n + b := by
  simp [pair, finProdFinEquiv, add_comm, mul_comm]

/-- Where an array cast reads each entry. Without an exchange it is a reshape.
With one it reads its source as `x × y × z` and exchanges the first two axes. -/
structure View where
  exchange : Option (ℕ × ℕ × ℕ)
  deriving DecidableEq

namespace View

def reshape : View := ⟨none⟩
def swap (x y z : ℕ) : View := ⟨some (x, y, z)⟩

/-- The source position of a target position. -/
def position (v : View) (i : ℕ) : ℕ :=
  match v.exchange with
  | none => i
  | some (x, y, z) => (i / z % x * y + i / z / x) * z + i % z

/-- The executable meaning of a cast between any two shapes. -/
def apply [Zero K] (v : View) {s t : Shape} (a : Val K s) : Val K t := fun i j =>
  if h : v.position (i * t.width + j) / s.width < s.rows ∧
      v.position (i * t.width + j) % s.width < s.width then
    a ⟨_, h.1⟩ ⟨_, h.2⟩
  else 0

private lemma div_mod {a b c : ℕ} (h : c < b) : (a * b + c) / b = a ∧ (a * b + c) % b = c := by
  have pos : 0 < b := by omega
  constructor
  · rw [mul_comm, Nat.mul_add_div pos, Nat.div_eq_of_lt h, add_zero]
  · rw [mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt h]

lemma apply_at [Zero K] (v : View) {s t : Shape} (a : Val K s) (i : Fin t.rows)
    (j : Fin t.width) (r : Fin s.rows) (c : Fin s.width)
    (h : v.position (i * t.width + j) = r * s.width + c) :
    (v.apply a : Val K t) i j = a r c := by
  obtain ⟨d, e⟩ := div_mod (a := r) c.isLt
  have bound : v.position (i * t.width + j) / s.width < s.rows ∧
      v.position (i * t.width + j) % s.width < s.width := by
    rw [h, d, e]
    exact ⟨r.isLt, c.isLt⟩
  rw [apply, dite_eq_left bound]
  congr 1 <;> ext <;> simp [h, d, e]

lemma position_swap {x y z a b c : ℕ} (ha : a < x) (hc : c < z) :
    (swap x y z).position ((b * x + a) * z + c) = (a * y + b) * z + c := by
  obtain ⟨d, e⟩ := div_mod (a := b * x + a) hc
  obtain ⟨f, g⟩ := div_mod (a := b) ha
  simp only [position, swap, d, e, f, g]

end View

/-! ## Three layouts of one page -/

/-- The grid of one flat column. -/
def flatPage (x : Matrix (Fin (m * n)) (Fin w) K) (j : Fin w) : Mat m n K :=
  Matrix.of fun a b => x (pair a b) j

/-- The grid when the first axis indexes the rows. -/
def leadPage (x : Mat m (n * w) K) (j : Fin w) : Mat m n K :=
  Matrix.of fun a b => x a (pair b j)

/-- The grid when the second axis indexes the rows. -/
def turnedPage (x : Mat n (m * w) K) (j : Fin w) : Mat m n K :=
  Matrix.of fun a b => x b (pair a j)

lemma flatPage_ext {x y : Mat (m * n) w K} {j : Fin w} (h : flatPage x j = flatPage y j) :
    col x j = col y j := by
  ext i u
  obtain ⟨⟨a, b⟩, rfl⟩ := finProdFinEquiv.surjective i
  exact congrFun (congrFun h a) b

section Casts

variable [Zero K]

/-- Reshape a flat operand so that the first axis leads. -/
lemma flat_to_lead (x : Val K ⟨m * n, k⟩) (j : Fin (cols k)) :
    leadPage (View.reshape.apply x : Val K (rect m (n * cols k))) j = flatPage x j := by
  ext a b
  refine View.apply_at (s := ⟨m * n, k⟩) (t := rect m (n * cols k)) _ _ _ _ (pair a b) j ?_
  change (a : ℕ) * (n * cols k) + (pair b j : ℕ) = (pair a b : ℕ) * cols k + j
  rw [pair_val, pair_val]
  ring

/-- Reshape a grid with the first axis leading to a flat operand. -/
lemma lead_to_flat (x : Val K (rect m (n * cols k))) (j : Fin (cols k)) :
    flatPage (View.reshape.apply x : Val K ⟨m * n, k⟩) j = leadPage x j := by
  ext a b
  refine View.apply_at (s := rect m (n * cols k)) (t := ⟨m * n, k⟩) _ _ _ _ a (pair b j) ?_
  change (pair a b : ℕ) * cols k + j = (a : ℕ) * (n * cols k) + (pair b j : ℕ)
  rw [pair_val, pair_val]
  ring

/-- Read a grid as a vector. -/
lemma grid_to_flat (x : Val K (rect m n)) :
    flatPage (View.reshape.apply x : Val K ⟨m * n, none⟩) (0 : Fin 1) = x := by
  ext a b
  refine View.apply_at (s := rect m n) (t := ⟨m * n, none⟩) _ _ _ _ a b ?_
  change (pair a b : ℕ) * 1 + 0 = (a : ℕ) * n + b
  rw [pair_val]
  ring

/-- Exchange the axes so that the second one leads. -/
lemma lead_to_turned (x : Val K (rect m (n * w))) (j : Fin w) :
    turnedPage ((View.swap m n w).apply x : Val K (rect n (m * w))) j = leadPage x j := by
  ext a b
  refine View.apply_at (s := rect m (n * w)) (t := rect n (m * w)) _ _ _ _ a (pair b j) ?_
  change (View.swap m n w).position ((b : ℕ) * (m * w) + (pair a j : ℕ)) =
    (a : ℕ) * (n * w) + (pair b j : ℕ)
  rw [pair_val, pair_val, show (b : ℕ) * (m * w) + (a * w + j) = (b * m + a) * w + j by ring,
    View.position_swap a.isLt j.isLt]
  ring

/-- Exchange the axes back so that the first one leads. -/
lemma turned_to_lead (x : Val K (rect n (m * w))) (j : Fin w) :
    leadPage ((View.swap n m w).apply x : Val K (rect m (n * w))) j = turnedPage x j := by
  ext a b
  refine View.apply_at (s := rect n (m * w)) (t := rect m (n * w)) _ _ _ _ b (pair a j) ?_
  change (View.swap n m w).position ((a : ℕ) * (n * w) + (pair b j : ℕ)) =
    (b : ℕ) * (m * w) + (pair a j : ℕ)
  rw [pair_val, pair_val, show (a : ℕ) * (n * w) + (b * w + j) = (a * n + b) * w + j by ring,
    View.position_swap b.isLt j.isLt]
  ring

/-- Exchange the axes back and flatten. -/
lemma turned_to_flat (x : Val K (rect n (m * cols k))) (j : Fin (cols k)) :
    flatPage ((View.swap n m (cols k)).apply x : Val K ⟨m * n, k⟩) j = turnedPage x j := by
  ext a b
  refine View.apply_at (s := rect n (m * cols k)) (t := ⟨m * n, k⟩) _ _ _ _ b (pair a j) ?_
  change (View.swap n m (cols k)).position ((pair a b : ℕ) * cols k + j) =
    (b : ℕ) * (m * cols k) + (pair a j : ℕ)
  rw [pair_val, pair_val, View.position_swap b.isLt j.isLt]
  ring

end Casts

/-- The Kronecker product in row-major order, as a matrix of the full size. -/
def kron [Mul K] (a : Mat m p K) (b : Mat n q K) : Mat (m * n) (p * q) K :=
  (a ⊗ₖ b).submatrix finProdFinEquiv.symm finProdFinEquiv.symm

variable [RCLike K]

lemma leadPage_mul (a : Mat m p K) (x : Mat p (n * w) K) (j : Fin w) :
    leadPage (a * x) j = a * leadPage x j := by
  ext i b
  simp [leadPage, Matrix.mul_apply]

lemma turnedPage_mul (b : Mat n q K) (x : Mat q (m * w) K) (j : Fin w) :
    turnedPage (b * x) j = turnedPage x j * bᵀ := by
  ext a i
  simp [turnedPage, Matrix.mul_apply, mul_comm]

/-- The product of a Kronecker product with a flat operand, one axis at a time. -/
lemma flatPage_kron (a : Mat m p K) (b : Mat n q K) (x : Matrix (Fin (p * q)) (Fin w) K)
    (j : Fin w) : flatPage (kron a b * x) j = a * flatPage x j * bᵀ := by
  ext i l
  simp only [flatPage, kron, pair, Matrix.of_apply, Matrix.mul_apply, Matrix.submatrix_apply,
    Equiv.symm_apply_apply, Matrix.transpose_apply, Finset.sum_mul]
  rw [← finProdFinEquiv.sum_comp, Fintype.sum_prod_type_right]
  refine Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun d _ => ?_
  rw [Equiv.symm_apply_apply, Matrix.kroneckerMap_apply]
  ring

/-! ## The query -/

/-- One weighted Kronecker product of input expressions. -/
structure Term (Γ : List Shape) (m n p q : ℕ) where
  weight : ℚ
  left : Expr Γ (rect m p)
  right : Expr Γ (rect n q)

/-- The original coefficient. It names no cast, layout or factorization. -/
structure Pencil (Γ : List Shape) (m n p q : ℕ) where
  first : Term Γ m n p q
  second : Term Γ m n p q

noncomputable def Term.matrix (t : Term Γ m n p q) (ρ : Env (Val K) Γ) :
    Mat (m * n) (p * q) K :=
  (t.weight : K) • kron (t.left.eval ρ) (t.right.eval ρ)

noncomputable def Pencil.matrix (Q : Pencil Γ m n p q) (ρ : Env (Val K) Γ) :
    Mat (m * n) (p * q) K :=
  Q.first.matrix ρ + Q.second.matrix ρ

/-- The page of one weighted term applied to a page. -/
noncomputable def Term.page (t : Term Γ m n p q) (ρ : Env (Val K) Γ) (x : Mat p q K) :
    Mat m n K :=
  (t.weight : K) • (t.left.eval ρ * x * (t.right.eval ρ)ᵀ)

lemma Pencil.flatPage_mul (Q : Pencil Γ m n p q) (ρ : Env (Val K) Γ)
    (x : Matrix (Fin (p * q)) (Fin w) K) (j : Fin w) :
    flatPage (Q.matrix ρ * x) j =
      Q.first.page ρ (flatPage x j) + Q.second.page ρ (flatPage x j) := by
  have each (t : Term Γ m n p q) :
      flatPage (t.matrix ρ * x) j = t.page ρ (flatPage x j) := by
    rw [Term.matrix, Term.page, ← flatPage_kron, Matrix.smul_mul]
    rfl
  rw [Pencil.matrix, Matrix.add_mul, ← each, ← each]
  rfl

/-- Reach an original slot below the cast, kernel and constant slots. -/
def skip : (pre : List Shape) → {s : Shape} → Ref Γ s → Ref (pre ++ Γ) s
  | [], _, r => r
  | _ :: pre, _, r => .prev (skip pre r)

/-- The same query over a longer start scope. -/
def Term.lift (pre : List Shape) (t : Term Γ m n p q) : Term (pre ++ Γ) m n p q :=
  ⟨t.weight, t.left.subst fun r => .input (skip pre r), t.right.subst fun r => .input (skip pre r)⟩

def Pencil.lift (pre : List Shape) (Q : Pencil Γ m n p q) : Pencil (pre ++ Γ) m n p q :=
  ⟨Q.first.lift pre, Q.second.lift pre⟩

lemma Term.page_lift (pre : List Shape) (t : Term Γ m n p q) (σ : Env (Val K) (pre ++ Γ))
    (x : Mat p q K) : (t.lift pre).page σ x = t.page (fun r => σ (skip pre r)) x := by
  rw [Term.page, Term.lift, Expr.eval_subst, Expr.eval_subst]
  rfl

/-! ## Registers and their roles -/

/-- A register and the expressions its role allows, up to association. -/
structure Claim (S Ω : List Shape) where
  shape : Shape
  register : Ref Ω shape
  allowed : List (Expr S shape)

/-- The frozen arithmetic between casts and kernels. -/
structure Machine (S Ω : List Shape) where
  program : Program S Ω

def Machine.agrees (M : Machine S Ω) (c : Claim S Ω) : Bool :=
  c.allowed.any fun e => decide ((M.program.expand c.register).normalize = e.normalize)

lemma Machine.value (M : Machine S Ω) (c : Claim S Ω) (h : M.agrees c = true)
    (σ : Env (Val K) S) : ∃ e ∈ c.allowed, M.program.run σ c.register = e.eval σ := by
  obtain ⟨e, mem, same⟩ := List.any_eq_true.mp h
  refine ⟨e, mem, ?_⟩
  rw [← Expr.match_sound _ _ (of_decide_eq_true same) σ]
  exact (congrFun (congrFun (M.program.eval_expand σ) _) c.register).symm

lemma Machine.value_one (M : Machine S Ω) {s : Shape} {r : Ref Ω s} {e : Expr S s}
    (h : M.agrees ⟨s, r, [e]⟩ = true) (σ : Env (Val K) S) :
    M.program.run σ r = e.eval σ := by
  obtain ⟨e', mem, same⟩ := M.value _ h σ
  rw [List.mem_singleton.mp mem] at same
  exact same

/-- One array cast: the register it reads, the slot that holds its result and
the view the executable applies. -/
structure Cast (S Ω : List Shape) (s t : Shape) where
  source : Ref Ω s
  slot : Ref S t
  view : View

/-- The slot holds exactly the moved entries. -/
def Cast.Holds {s t : Shape} (c : Cast S Ω s t) (M : Machine S Ω) (σ : Env (Val K) S) : Prop :=
  σ c.slot = (c.view.apply (M.program.run σ c.source) : Val K t)

/-! ## Applying the pencil one axis at a time -/

/-- One term: multiply the first axis, exchange, multiply the second, flatten. -/
structure Branch (S Ω : List Shape) (m n q : ℕ) (k : Option ℕ) where
  turn : Cast S Ω (rect m (q * cols k)) (rect q (m * cols k))
  flat : Cast S Ω (rect n (m * cols k)) ⟨m * n, k⟩

/-- Both terms read one shared grid of the operand. -/
structure Grid (S Ω : List Shape) (m n p q : ℕ) (k : Option ℕ) where
  lead : Ref S (rect p (q * cols k))
  first : Branch S Ω m n q k
  second : Branch S Ω m n q k
  value : Ref Ω ⟨m * n, k⟩

def Branch.views (b : Branch S Ω m n q k) : Bool :=
  decide (b.turn.view = .swap m q (cols k)) && decide (b.flat.view = .swap n m (cols k))

/-- A unit weight may be left out. -/
def Branch.weighted (b : Branch S Ω m n q k) (t : Term S m n p q) : List (Expr S ⟨m * n, k⟩) :=
  .scale t.weight (.input b.flat.slot) :: if t.weight = 1 then [.input b.flat.slot] else []

def Grid.views (G : Grid S Ω m n p q k) : Bool := G.first.views && G.second.views

/-- The operand of each cast and the sum, in the order of the query. -/
def Grid.claims (G : Grid S Ω m n p q k) (Q : Pencil S m n p q) : List (Claim S Ω) :=
  [⟨_, G.first.turn.source, [.mul Q.first.left (.input G.lead)]⟩,
    ⟨_, G.first.flat.source, [.mul Q.first.right (.input G.first.turn.slot)]⟩,
    ⟨_, G.second.turn.source, [.mul Q.second.left (.input G.lead)]⟩,
    ⟨_, G.second.flat.source, [.mul Q.second.right (.input G.second.turn.slot)]⟩,
    ⟨_, G.value, (G.first.weighted Q.first).flatMap fun x =>
      (G.second.weighted Q.second).map fun y => .add x y⟩]

def Branch.Casts (b : Branch S Ω m n q k) (M : Machine S Ω) (σ : Env (Val K) S) : Prop :=
  b.turn.Holds M σ ∧ b.flat.Holds M σ

def Grid.Casts (G : Grid S Ω m n p q k) (M : Machine S Ω) (σ : Env (Val K) S) : Prop :=
  G.first.Casts M σ ∧ G.second.Casts M σ

private lemma Branch.weighted_eval (b : Branch S Ω m n q k) (t : Term S m n p q)
    (σ : Env (Val K) S) {e : Expr S ⟨m * n, k⟩} (h : e ∈ b.weighted t) :
    e.eval σ = (t.weight : K) • σ b.flat.slot := by
  rcases List.mem_cons.mp h with rfl | h
  · rfl
  · split at h
    next one =>
      rw [List.mem_singleton.mp h, one, Rat.cast_one, one_smul]
      rfl
    next => simp at h

private lemma Branch.page (b : Branch S Ω m n q k) (t : Term S m n p q) (M : Machine S Ω)
    (lead : Ref S (rect p (q * cols k))) (views : b.views = true)
    (left : M.agrees ⟨_, b.turn.source, [.mul t.left (.input lead)]⟩ = true)
    (right : M.agrees ⟨_, b.flat.source, [.mul t.right (.input b.turn.slot)]⟩ = true)
    (σ : Env (Val K) S) (casts : b.Casts M σ) (j : Fin (cols k)) :
    flatPage (σ b.flat.slot) j = t.left.eval σ * leadPage (σ lead) j * (t.right.eval σ)ᵀ := by
  obtain ⟨h₁, h₂⟩ := casts
  obtain ⟨v₁, v₂⟩ := Bool.and_eq_true _ _ |>.mp views
  have e₁ : σ b.turn.slot = _ := h₁
  have e₂ : σ b.flat.slot = _ := h₂
  have l : M.program.run σ b.turn.source = t.left.eval σ * σ lead := M.value_one left σ
  have r : M.program.run σ b.flat.source = t.right.eval σ * σ b.turn.slot :=
    M.value_one right σ
  rw [e₂, of_decide_eq_true v₂, turned_to_flat, r, turnedPage_mul, e₁, of_decide_eq_true v₁,
    lead_to_turned, l, leadPage_mul]

/-- The sum applies both original terms to the page held by the shared grid. -/
lemma Grid.page (G : Grid S Ω m n p q k) (Q : Pencil S m n p q) (M : Machine S Ω)
    (views : G.views = true) (arith : (G.claims Q).all M.agrees = true)
    (σ : Env (Val K) S) (casts : G.Casts M σ) (j : Fin (cols k)) :
    flatPage (M.program.run σ G.value) j =
      Q.first.page σ (leadPage (σ G.lead) j) + Q.second.page σ (leadPage (σ G.lead) j) := by
  obtain ⟨v₁, v₂⟩ := Bool.and_eq_true _ _ |>.mp views
  simp only [claims, List.all_cons, List.all_nil, Bool.and_true, Bool.and_eq_true] at arith
  obtain ⟨l₁, r₁, l₂, r₂, sum⟩ := arith
  obtain ⟨e, mem, same⟩ := M.value _ sum σ
  obtain ⟨x, hx, mem⟩ := List.mem_flatMap.mp mem
  obtain ⟨y, hy, rfl⟩ := List.mem_map.mp mem
  have same : M.program.run σ G.value = x.eval σ + y.eval σ := same
  rw [same, G.first.weighted_eval _ σ hx, G.second.weighted_eval _ σ hy, Term.page, Term.page,
    ← G.first.page Q.first M G.lead v₁ l₁ r₁ σ casts.1 j,
    ← G.second.page Q.second M G.lead v₂ l₂ r₂ σ casts.2 j]
  rfl

/-- An action of the original pencil on one input. -/
structure ActionQuery (Γ : List Shape) (m n p q : ℕ) (k : Option ℕ) where
  pencil : Pencil Γ m n p q
  operand : Ref Γ ⟨p * q, k⟩

/-- The original product. -/
noncomputable def ActionQuery.eval (Q : ActionQuery Γ m n p q k) (ρ : Env (Val K) Γ) :
    Matrix (Fin (m * n)) (Fin (cols k)) K :=
  Q.pencil.matrix ρ * (ρ Q.operand : Matrix (Fin (p * q)) (Fin (cols k)) K)

/-- The final program of an action with its casts and public output. -/
structure Action (Γ Ω : List Shape) (m n p q : ℕ) (k : Option ℕ) where
  extra : List Shape
  program : Program (extra ++ Γ) Ω
  start : Cast (extra ++ Γ) Ω ⟨p * q, k⟩ (rect p (q * cols k))
  grid : Grid (extra ++ Γ) Ω m n p q k
  output : Output Ω ⟨m * n, k⟩

namespace Action

def machine (P : Action Γ Ω m n p q k) : Machine (P.extra ++ Γ) Ω := ⟨P.program⟩

def inputs (P : Action Γ Ω m n p q k) (σ : Env (Val K) (P.extra ++ Γ)) : Env (Val K) Γ :=
  fun r => σ (skip P.extra r)

/-- Every index cast is the one its role needs. -/
def views (P : Action Γ Ω m n p q k) : Bool :=
  decide (P.start.view = .reshape) && decide (P.grid.lead = P.start.slot) && P.grid.views

/-- Every operand, weight and sum is the one the query names. -/
def arithmetic (P : Action Γ Ω m n p q k) (Q : ActionQuery Γ m n p q k) : Bool :=
  P.machine.agrees ⟨_, P.start.source, [.input (skip P.extra Q.operand)]⟩ &&
    (P.grid.claims (Q.pencil.lift P.extra)).all P.machine.agrees

/-- The public output is the sum and all three status edges test it. -/
def gates (P : Action Γ Ω m n p q k) : Bool :=
  decide (P.output.value = P.grid.value) && P.output.guard.check P.output.value &&
    P.output.status.check P.output.value && P.output.mask.check P.output.value

/-- Every cast slot holds the entries its executable cast moves. -/
def Casts (P : Action Γ Ω m n p q k) (σ : Env (Val K) (P.extra ++ Γ)) : Prop :=
  P.start.Holds P.machine σ ∧ P.grid.Casts P.machine σ

/-- The public output is the original product, and each column reports its own
finite test. -/
def Agrees (P : Action Γ Ω m n p q k) (Q : ActionQuery Γ m n p q k)
    (σ : Env (Val K) (P.extra ++ Γ)) (tests : FiniteTests Ω) : Prop :=
  P.program.run σ P.output.value = Q.eval (P.inputs σ) ∧
    ∀ j : Fin (cols k), P.output.column (P.program.run σ) tests j =
      if tests P.output.value j then ⟨0, 0, some fun i => Q.eval (P.inputs σ) i j⟩
      else ⟨2, 2, none⟩

theorem sound (Q : ActionQuery Γ m n p q k) (P : Action Γ Ω m n p q k)
    (views : P.views = true) (arith : P.arithmetic Q = true) (gates : P.gates = true)
    (σ : Env (Val K) (P.extra ++ Γ)) (casts : P.Casts σ) (tests : FiniteTests Ω) :
    P.Agrees Q σ tests := by
  simp only [Action.views, Bool.and_eq_true, decide_eq_true_eq] at views
  obtain ⟨⟨view, lead⟩, views⟩ := views
  obtain ⟨source, claims⟩ := Bool.and_eq_true _ _ |>.mp arith
  simp only [Action.gates, Bool.and_eq_true, decide_eq_true_eq] at gates
  obtain ⟨⟨⟨same, guard⟩, status⟩, mask⟩ := gates
  obtain ⟨start, casts⟩ := casts
  have start : σ P.start.slot = _ := start
  have exact : P.program.run σ P.output.value = Q.eval (P.inputs σ) := by
    ext i j
    obtain ⟨⟨a, b⟩, rfl⟩ := finProdFinEquiv.surjective i
    have page := P.grid.page _ P.machine views claims σ casts j
    rw [lead, start, view, flat_to_lead, P.machine.value_one source σ] at page
    change _ = (Q.pencil.first.lift P.extra).page σ _ +
      (Q.pencil.second.lift P.extra).page σ _ at page
    rw [Term.page_lift, Term.page_lift] at page
    have page := page.trans (Q.pencil.flatPage_mul (P.inputs σ)
      (P.inputs σ Q.operand : Matrix (Fin (p * q)) (Fin (cols k)) K) j).symm
    rw [same]
    exact congrFun (congrFun page a) b
  refine ⟨exact, fun j => ?_⟩
  rw [Output.column, exact, P.output.guard.check_sound _ guard,
    P.output.status.check_sound _ status, P.output.mask.check_sound _ mask]
  by_cases ok : tests P.output.value j = true <;> simp [ok]

end Action

/-! ## Status sites -/

/-- One checked numerical predicate. Two axes that share a factorization share
its sites. -/
structure Site where
  index : ℕ
  deriving DecidableEq

/-- The result code of each predicate. The residual and finite tests separate
the columns. Every other test stops all of them. -/
structure Observations (r : ℕ) where
  shared : Site → ℕ
  residual : Fin r → ℕ
  finite : Fin r → ℕ

/-- A status join is the maximum over the codes it reads. -/
def code (sites : List Site) (t : Site → ℕ) : ℕ := sites.toFinset.sup t

/-- The finite test reads the prior status. The guard, public status and NaN
mask are separate edges and each must read every site. -/
structure Wires where
  prior : List Site
  guard : List Site
  status : List Site
  mask : List Site

/-! ## Solving in the joint eigenbasis of each axis -/

/-- The two factors of one axis, in the order of the terms. -/
structure Pair (S : List Shape) (n : ℕ) where
  first : Expr S (rect n n)
  second : Expr S (rect n n)

def Pencil.leading (Q : Pencil Γ m n m n) : Pair Γ m := ⟨Q.first.left, Q.second.left⟩
def Pencil.trailing (Q : Pencil Γ m n m n) : Pair Γ n := ⟨Q.first.right, Q.second.right⟩

/-- The slots of one axis. `lower` factors the metric, which is the first factor
unless `swapped`. `half` and `whitened` hold the two substitutions that reduce the
other factor. `vectors` and `values` diagonalize the result. -/
structure Axis (S Ω : List Shape) (n : ℕ) where
  swapped : Bool
  lower : Ref S (rect n n)
  half : Ref S (rect n n)
  whitened : Ref S (rect n n)
  vectors : Ref S (rect n n)
  values : Ref S (rect n 1)
  ones : Ref S (rect n 1)
  factored : Ref Ω (rect n n)
  halfRhs : Ref Ω (rect n n)
  whitenedRhs : Ref Ω (rect n n)
  /-- The checks of both inputs, the factorization and the eigendecomposition. -/
  kernels : List Site
  /-- The pivot checks of the two orientations of `lower`. -/
  forward : Site
  adjoint : Site
  /-- The checks that guard the published factors. -/
  guard : List Site

namespace Axis

/-- The factor with the Cholesky factorization. -/
def metric (a : Axis S Ω n) (F : Pair S n) : Expr S (rect n n) :=
  if a.swapped then F.second else F.first

/-- The factor with the eigenvalues. -/
def other (a : Axis S Ω n) (F : Pair S n) : Expr S (rect n n) :=
  if a.swapped then F.first else F.second

/-- The diagonal of the first and second factor in the joint basis. -/
def firstDiagonal (a : Axis S Ω n) : Ref S (rect n 1) := if a.swapped then a.values else a.ones
def secondDiagonal (a : Axis S Ω n) : Ref S (rect n 1) := if a.swapped then a.ones else a.values

/-- What each kernel of this axis reads. -/
def claims (a : Axis S Ω n) (F : Pair S n) : List (Claim S Ω) :=
  [⟨_, a.factored, [a.metric F]⟩, ⟨_, a.halfRhs, [a.other F]⟩,
    ⟨_, a.whitenedRhs, [.trans (.input a.half)]⟩]

/-- The exact equations of the factorization, the two substitutions and the
eigendecomposition. -/
def Kernels (a : Axis S Ω n) (M : Machine S Ω) (σ : Env (Val ℝ) S) : Prop :=
  let l : Mat n n ℝ := σ a.lower
  let v : Mat n n ℝ := σ a.vectors
  l * lᵀ = M.program.run σ a.factored ∧ l * σ a.half = M.program.run σ a.halfRhs ∧
    l * σ a.whitened = M.program.run σ a.whitenedRhs ∧ vᵀ * v = 1 ∧
    σ a.whitened = v * Matrix.diagonal (fun i => σ a.values i 0) * vᵀ

/-- The joint basis of the axis. -/
noncomputable def basis (a : Axis S Ω n) (σ : Env (Val ℝ) S) : Mat n n ℝ :=
  σ a.lower * σ a.vectors

/-- A root of the metric and the eigenvectors of the whitened other factor give a
basis in which both are diagonal. -/
private lemma joint {l v h w a b : Mat n n ℝ} {μ : Fin n → ℝ} (orthogonal : vᵀ * v = 1)
    (factor : l * lᵀ = a) (half : l * h = b) (whitened : l * w = hᵀ)
    (eigen : w = v * Matrix.diagonal μ * vᵀ) :
    a = l * v * (l * v)ᵀ ∧ b = l * v * Matrix.diagonal μ * (l * v)ᵀ := by
  have complete : v * vᵀ = 1 := mul_eq_one_comm.mp orthogonal
  have split : h = wᵀ * lᵀ := by
    rw [← Matrix.transpose_mul, whitened, Matrix.transpose_transpose]
  constructor
  · rw [← factor, Matrix.transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc v, complete,
      Matrix.one_mul]
  · rw [← half, split, eigen]
    simp only [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.diagonal_transpose,
      Matrix.mul_assoc]

/-- Both factors are diagonal in the joint basis. -/
lemma reduces (a : Axis S Ω n) (F : Pair S n) (M : Machine S Ω)
    (arith : (a.claims F).all M.agrees = true) (σ : Env (Val ℝ) S)
    (ones : ∀ i, σ a.ones i 0 = 1) (h : a.Kernels M σ) :
    F.first.eval σ = a.basis σ * Matrix.diagonal (fun i => σ a.firstDiagonal i 0) *
        (a.basis σ)ᵀ ∧
      F.second.eval σ = a.basis σ * Matrix.diagonal (fun i => σ a.secondDiagonal i 0) *
        (a.basis σ)ᵀ := by
  simp only [claims, List.all_cons, List.all_nil, Bool.and_true, Bool.and_eq_true] at arith
  obtain ⟨c₁, c₂, c₃⟩ := arith
  obtain ⟨factor, half, whitened, orthogonal, eigen⟩ := h
  have unit : Matrix.diagonal (fun i => σ a.ones i 0) = (1 : Mat n n ℝ) := by
    rw [← Matrix.diagonal_one]
    exact congrArg _ (funext ones)
  obtain ⟨metric, other⟩ := joint orthogonal (factor.trans (M.value_one c₁ σ))
    (half.trans (M.value_one c₂ σ)) (whitened.trans (M.value_one c₃ σ)) eigen
  have metric : (a.metric F).eval σ = a.basis σ * Matrix.diagonal (fun i => σ a.ones i 0) *
      (a.basis σ)ᵀ := by
    rw [unit, Matrix.mul_one]
    exact metric
  have other : (a.other F).eval σ = a.basis σ * Matrix.diagonal (fun i => σ a.values i 0) *
      (a.basis σ)ᵀ := other
  cases h : a.swapped <;>
    simp only [Axis.metric, Axis.other, firstDiagonal, secondDiagonal, h, ite_true, ite_false,
      Bool.false_eq_true] at metric other ⊢
  · exact ⟨metric, other⟩
  · exact ⟨other, metric⟩

def sites (a : Axis S Ω n) : List Site := a.forward :: a.adjoint :: a.kernels

/-- The checks of one axis are separate predicates and guard every factor. -/
def gates (a : Axis S Ω n) : Bool :=
  decide (a.kernels.length = 4) && decide a.sites.Nodup &&
    a.kernels.all (· ∈ a.guard)

end Axis

/-- A substitution in a triangular factor: the slot of its solution, the
register it reads and the checks guarding it. -/
structure Use (S Ω : List Shape) (r c : ℕ) where
  slot : Ref S (rect r c)
  rhs : Ref Ω (rect r c)
  guard : List Site

/-- The substitution solves one column exactly. -/
def Use.Solves {r c : ℕ} (u : Use S Ω r c) (M : Machine S Ω) (σ : Env (Val ℝ) S)
    (a : Mat r r ℝ) (j : Fin c) : Prop :=
  a * col (σ u.slot) j = col (M.program.run σ u.rhs) j

private lemma Use.lead {m n w : ℕ} (u : Use S Ω m (n * w)) (M : Machine S Ω)
    (σ : Env (Val ℝ) S) (a : Mat m m ℝ) (j : Fin w) (h : ∀ b, u.Solves M σ a (pair b j)) :
    a * leadPage (σ u.slot) j = leadPage (M.program.run σ u.rhs) j := by
  rw [← leadPage_mul]
  ext i b
  exact congrFun (congrFun ((col_mul _ _ _).trans (h b)) i) ()

private lemma Use.turned {m n w : ℕ} (u : Use S Ω n (m * w)) (M : Machine S Ω)
    (σ : Env (Val ℝ) S) (a : Mat n n ℝ) (j : Fin w) (h : ∀ b, u.Solves M σ a (pair b j)) :
    turnedPage (σ u.slot) j * aᵀ = turnedPage (M.program.run σ u.rhs) j := by
  rw [← turnedPage_mul]
  ext b i
  exact congrFun (congrFun ((col_mul _ _ _).trans (h b)) i) ()

/-- A linear solve with the original square pencil. -/
structure SolveQuery (Γ : List Shape) (m n r : ℕ) where
  pencil : Pencil Γ m n m n
  rhs : Ref Γ (rect (m * n) r)

/-- The final program of a solve with every cast, kernel result and gate. -/
structure Solve (Γ Ω : List Shape) (m n r : ℕ) where
  extra : List Shape
  program : Program (extra ++ Γ) Ω
  leading : Axis (extra ++ Γ) Ω m
  trailing : Axis (extra ++ Γ) Ω n
  /-- The grid of each term in the joint basis, read as a vector. -/
  firstGrid : Cast (extra ++ Γ) Ω (rect m n) ⟨m * n, none⟩
  secondGrid : Cast (extra ++ Γ) Ω (rect m n) ⟨m * n, none⟩
  divisor : Ref Ω ⟨m * n, none⟩
  inverse : Ref (extra ++ Γ) (rect (m * n) (m * n))
  inverseGuard : List Site
  /-- Into the joint basis: one axis, an exchange, the other axis. -/
  start : Cast (extra ++ Γ) Ω (rect (m * n) r) (rect m (n * r))
  forwardLeading : Use (extra ++ Γ) Ω m (n * r)
  turn : Cast (extra ++ Γ) Ω (rect m (n * r)) (rect n (m * r))
  forwardTrailing : Use (extra ++ Γ) Ω n (m * r)
  spectral : Cast (extra ++ Γ) Ω (rect n (m * r)) (rect (m * n) r)
  /-- Back to the original basis through the adjoint factors. -/
  scaled : Cast (extra ++ Γ) Ω (rect (m * n) r) (rect m (n * r))
  adjointLeading : Use (extra ++ Γ) Ω m (n * r)
  turnBack : Cast (extra ++ Γ) Ω (rect m (n * r)) (rect n (m * r))
  adjointTrailing : Use (extra ++ Γ) Ω n (m * r)
  answer : Cast (extra ++ Γ) Ω (rect n (m * r)) (rect (m * n) r)
  /-- The residual reapplies the pencil to the returned answer. -/
  again : Cast (extra ++ Γ) Ω (rect n (m * r)) (rect m (n * r))
  residual : Grid (extra ++ Γ) Ω m n m n (some r)
  value : Ref Ω (rect (m * n) r)
  divisorSite : Site
  residualSite : Site
  finiteSite : Site
  wires : Wires

namespace Solve

def machine {r : ℕ} (P : Solve Γ Ω m n r) : Machine (P.extra ++ Γ) Ω := ⟨P.program⟩

def inputs {r : ℕ} (P : Solve Γ Ω m n r) (σ : Env (Val ℝ) (P.extra ++ Γ)) : Env (Val ℝ) Γ :=
  fun r => σ (skip P.extra r)

variable {r : ℕ}

/-- Every index cast is the one its role needs. The residual reads the same
register as the answer. -/
def views (P : Solve Γ Ω m n r) : Bool :=
  decide (P.firstGrid.view = .reshape) && decide (P.secondGrid.view = .reshape) &&
    decide (P.start.view = .reshape) && decide (P.turn.view = .swap m n r) &&
    decide (P.spectral.view = .swap n m r) && decide (P.scaled.view = .reshape) &&
    decide (P.turnBack.view = .swap m n r) && decide (P.answer.view = .swap n m r) &&
    decide (P.again.view = .swap n m r) && decide (P.residual.lead = P.again.slot) &&
    P.residual.views

/-- The operand of every cast, kernel and gate. -/
def claims (P : Solve Γ Ω m n r) (Q : SolveQuery Γ m n r) : List (Claim (P.extra ++ Γ) Ω) :=
  [⟨_, P.firstGrid.source,
      [.mul (.input P.leading.firstDiagonal) (.trans (.input P.trailing.firstDiagonal))]⟩,
    ⟨_, P.secondGrid.source,
      [.mul (.input P.leading.secondDiagonal) (.trans (.input P.trailing.secondDiagonal))]⟩,
    ⟨_, P.divisor, [.add (.scale Q.pencil.first.weight (.input P.firstGrid.slot))
      (.scale Q.pencil.second.weight (.input P.secondGrid.slot))]⟩,
    ⟨_, P.start.source, [.input (skip P.extra Q.rhs)]⟩,
    ⟨_, P.forwardLeading.rhs, [.input P.start.slot]⟩,
    ⟨_, P.turn.source, [.mul (.trans (.input P.leading.vectors)) (.input P.forwardLeading.slot)]⟩,
    ⟨_, P.forwardTrailing.rhs, [.input P.turn.slot]⟩,
    ⟨_, P.spectral.source,
      [.mul (.trans (.input P.trailing.vectors)) (.input P.forwardTrailing.slot)]⟩,
    ⟨_, P.scaled.source, [.mul (.input P.inverse) (.input P.spectral.slot)]⟩,
    ⟨_, P.adjointLeading.rhs, [.mul (.input P.leading.vectors) (.input P.scaled.slot)]⟩,
    ⟨_, P.turnBack.source, [.input P.adjointLeading.slot]⟩,
    ⟨_, P.adjointTrailing.rhs, [.mul (.input P.trailing.vectors) (.input P.turnBack.slot)]⟩,
    ⟨_, P.answer.source, [.input P.adjointTrailing.slot]⟩,
    ⟨_, P.again.source, [.input P.adjointTrailing.slot]⟩,
    ⟨_, P.value, [.input P.answer.slot]⟩]

/-- Every operand, weight and sum is the one the query names. -/
def arithmetic (P : Solve Γ Ω m n r) (Q : SolveQuery Γ m n r) : Bool :=
  let F := Q.pencil.lift P.extra
  (P.leading.claims F.leading).all P.machine.agrees &&
    (P.trailing.claims F.trailing).all P.machine.agrees &&
    (P.claims Q).all P.machine.agrees && (P.residual.claims F).all P.machine.agrees

/-- The checks that precede each step of the solve. -/
def forwardSites (P : Solve Γ Ω m n r) : List Site := P.leading.forward :: P.leading.kernels
def gridSites (P : Solve Γ Ω m n r) : List Site :=
  P.trailing.forward :: (P.trailing.kernels ++ P.forwardSites)
def divisorSites (P : Solve Γ Ω m n r) : List Site := P.divisorSite :: P.gridSites
def adjointSites (P : Solve Γ Ω m n r) : List Site := P.leading.adjoint :: P.divisorSites
def kernelSites (P : Solve Γ Ω m n r) : List Site := P.trailing.adjoint :: P.adjointSites
def solveSites (P : Solve Γ Ω m n r) : List Site := P.residualSite :: P.kernelSites
def allSites (P : Solve Γ Ω m n r) : List Site := P.finiteSite :: P.solveSites

/-- Each kernel result is guarded by every check before it. The public output,
status and mask read all of them. -/
def gates (P : Solve Γ Ω m n r) : Bool :=
  let covers := fun (g need : List Site) => need.all (· ∈ g)
  P.leading.gates && P.trailing.gates &&
    decide (P.divisorSite :: P.residualSite :: [P.finiteSite]).Nodup &&
    [P.divisorSite, P.residualSite, P.finiteSite].all
      (· ∉ P.leading.sites ++ P.trailing.sites) &&
    covers P.forwardLeading.guard P.forwardSites && covers P.forwardTrailing.guard P.gridSites &&
    covers P.inverseGuard P.divisorSites && covers P.adjointLeading.guard P.adjointSites &&
    covers P.adjointTrailing.guard P.kernelSites &&
    decide (P.wires.prior.toFinset = P.solveSites.toFinset) &&
    decide (P.wires.guard.toFinset = P.allSites.toFinset) &&
    decide (P.wires.status.toFinset = P.allSites.toFinset) &&
    decide (P.wires.mask.toFinset = P.allSites.toFinset)

/-- The constant slots and every cast. These hold for all inputs. -/
def Casts (P : Solve Γ Ω m n r) (σ : Env (Val ℝ) (P.extra ++ Γ)) : Prop :=
  (∀ i, σ P.leading.ones i 0 = 1) ∧ (∀ i, σ P.trailing.ones i 0 = 1) ∧
    P.firstGrid.Holds P.machine σ ∧ P.secondGrid.Holds P.machine σ ∧
    P.start.Holds P.machine σ ∧ P.turn.Holds P.machine σ ∧ P.spectral.Holds P.machine σ ∧
    P.scaled.Holds P.machine σ ∧ P.turnBack.Holds P.machine σ ∧ P.answer.Holds P.machine σ ∧
    P.again.Holds P.machine σ ∧ P.residual.Casts P.machine σ

/-- The exact kernel equations that output column `j` needs. A substitution is
read only in the columns that belong to `j`. -/
def Premises (P : Solve Γ Ω m n r) (σ : Env (Val ℝ) (P.extra ++ Γ)) (j : Fin r) : Prop :=
  P.leading.Kernels P.machine σ ∧ P.trailing.Kernels P.machine σ ∧
    (∃ w : Reciprocal (m * n) ℝ, σ P.inverse = w.matrix ∧
      w.Contracts fun i => P.program.run σ P.divisor i (0 : Fin 1)) ∧
    (∀ b, P.forwardLeading.Solves P.machine σ (σ P.leading.lower) (pair b j)) ∧
    (∀ a, P.forwardTrailing.Solves P.machine σ (σ P.trailing.lower) (pair a j)) ∧
    (∀ b, P.adjointLeading.Solves P.machine σ (σ P.leading.lower : Mat m m ℝ)ᵀ (pair b j)) ∧
    (∀ a, P.adjointTrailing.Solves P.machine σ (σ P.trailing.lower : Mat n n ℝ)ᵀ (pair a j))

/-- The code of each predicate as column `j` reads it. -/
def column (P : Solve Γ Ω m n r) (t : Observations r) (j : Fin r) (s : Site) : ℕ :=
  if s = P.residualSite then t.residual j
  else if s = P.finiteSite then t.finite j else t.shared s

/-- The guard, status and mask all report every check. A column with status
zero solves the original system, and the residual reapplies the pencil to it. -/
def Agrees (P : Solve Γ Ω m n r) (Q : SolveQuery Γ m n r) (σ : Env (Val ℝ) (P.extra ++ Γ))
    (t : Observations r) (j : Fin r) : Prop :=
  (code P.wires.prior (P.column t j) = code P.solveSites (P.column t j) ∧
    code P.wires.guard (P.column t j) = code P.allSites (P.column t j) ∧
    code P.wires.status (P.column t j) = code P.allSites (P.column t j) ∧
    code P.wires.mask (P.column t j) = code P.allSites (P.column t j)) ∧
  (code P.wires.status (P.column t j) = 0 →
    Q.pencil.matrix (P.inputs σ) * col (P.program.run σ P.value) j = col (P.inputs σ Q.rhs) j ∧
      col (P.program.run σ P.residual.value) j = col (P.inputs σ Q.rhs) j)

/-- The page algebra of the solve, free of registers. -/
private lemma solve_page {a₁ a₂ l₁ v₁ : Mat m m ℝ} {b₁ b₂ l₂ v₂ : Mat n n ℝ}
    {α₁ α₂ : Fin m → ℝ} {β₁ β₂ : Fin n → ℝ} {w₁ w₂ : ℝ} {u t x f s' s b : Mat m n ℝ}
    (ha₁ : a₁ = l₁ * v₁ * Matrix.diagonal α₁ * (l₁ * v₁)ᵀ)
    (ha₂ : a₂ = l₁ * v₁ * Matrix.diagonal α₂ * (l₁ * v₁)ᵀ)
    (hb₁ : b₁ = l₂ * v₂ * Matrix.diagonal β₁ * (l₂ * v₂)ᵀ)
    (hb₂ : b₂ = l₂ * v₂ * Matrix.diagonal β₂ * (l₂ * v₂)ᵀ)
    (o₁ : v₁ᵀ * v₁ = 1) (o₂ : v₂ᵀ * v₂ = 1)
    (hu : l₁ * u = b) (hf : f * l₂ᵀ = v₁ᵀ * u) (hs : s = f * v₂)
    (hd : ∀ i j, (w₁ * (α₁ i * β₁ j) + w₂ * (α₂ i * β₂ j)) * s' i j = s i j)
    (ht : l₁ᵀ * t = v₁ * s') (hx : x * l₂ = t * v₂ᵀ) :
    w₁ • (a₁ * x * b₁ᵀ) + w₂ • (a₂ * x * b₂ᵀ) = b := by
  have c₁ : v₁ * v₁ᵀ = 1 := mul_eq_one_comm.mp o₁
  have c₂ : v₂ * v₂ᵀ = 1 := mul_eq_one_comm.mp o₂
  have inner : (l₁ * v₁)ᵀ * x * (l₂ * v₂) = s' := by
    calc (l₁ * v₁)ᵀ * x * (l₂ * v₂) = v₁ᵀ * (l₁ᵀ * ((x * l₂) * v₂)) := by
          simp only [Matrix.transpose_mul, Matrix.mul_assoc]
      _ = v₁ᵀ * (l₁ᵀ * t) := by rw [hx, Matrix.mul_assoc t, o₂, Matrix.mul_one]
      _ = s' := by rw [ht, ← Matrix.mul_assoc, o₁, Matrix.one_mul]
  have term (α : Fin m → ℝ) (β : Fin n → ℝ) :
      l₁ * v₁ * Matrix.diagonal α * (l₁ * v₁)ᵀ * x *
          (l₂ * v₂ * Matrix.diagonal β * (l₂ * v₂)ᵀ)ᵀ =
        l₁ * v₁ * (Matrix.diagonal α * s' * Matrix.diagonal β) * (l₂ * v₂)ᵀ := by
    rw [← inner]
    simp only [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.diagonal_transpose,
      Matrix.mul_assoc]
  have sum : w₁ • (Matrix.diagonal α₁ * s' * Matrix.diagonal β₁) +
      w₂ • (Matrix.diagonal α₂ * s' * Matrix.diagonal β₂) = s := by
    ext i j
    rw [← hd i j]
    simp only [Matrix.add_apply, Matrix.smul_apply, Matrix.mul_diagonal, Matrix.diagonal_mul,
      smul_eq_mul]
    ring
  have whole : w₁ • (l₁ * v₁ * (Matrix.diagonal α₁ * s' * Matrix.diagonal β₁) * (l₂ * v₂)ᵀ) +
      w₂ • (l₁ * v₁ * (Matrix.diagonal α₂ * s' * Matrix.diagonal β₂) * (l₂ * v₂)ᵀ) =
        l₁ * v₁ * s * (l₂ * v₂)ᵀ := by
    simp only [← sum, Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul]
  rw [ha₁, ha₂, hb₁, hb₂, term, term, whole, hs]
  calc l₁ * v₁ * (f * v₂) * (l₂ * v₂)ᵀ = l₁ * (v₁ * (f * (v₂ * v₂ᵀ) * l₂ᵀ)) := by
        simp only [Matrix.transpose_mul, Matrix.mul_assoc]
    _ = l₁ * u := by rw [c₂, Matrix.mul_one, hf, ← Matrix.mul_assoc v₁, c₁, Matrix.one_mul]
    _ = b := hu

/-- For every start environment and observation pattern, acceptance fixes every
status edge. On a successful column the kernel equations imply the original
system for the returned register. -/
theorem sound (Q : SolveQuery Γ m n r) (P : Solve Γ Ω m n r) (views : P.views = true)
    (arith : P.arithmetic Q = true) (gates : P.gates = true) (σ : Env (Val ℝ) (P.extra ++ Γ))
    (casts : P.Casts σ) (t : Observations r) (j : Fin r)
    (h : code P.wires.status (P.column t j) = 0 → P.Premises σ j) : P.Agrees Q σ t j := by
  simp only [Solve.gates, Bool.and_eq_true, decide_eq_true_eq] at gates
  refine ⟨?_, fun ok => ?_⟩
  · simp only [code, gates.1.1.1.2, gates.1.1.2, gates.1.2, gates.2, and_self]
  obtain ⟨k₁, k₂, ⟨w, inverse, contracts⟩, f₁, f₂, g₁, g₂⟩ := h ok
  simp only [Solve.views, Bool.and_eq_true, decide_eq_true_eq] at views
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨w₁, w₂⟩, w₃⟩, w₄⟩, w₅⟩, w₆⟩, w₇⟩, w₈⟩, w₉⟩, lead⟩, grid⟩ := views
  obtain ⟨one₁, one₂, h₁, h₂, h₃, h₄, h₅, h₆, h₇, h₈, h₉, h₁₀⟩ := casts
  simp only [Solve.arithmetic, Bool.and_eq_true] at arith
  obtain ⟨⟨⟨axis₁, axis₂⟩, roles⟩, reapply⟩ := arith
  simp only [Solve.claims, List.all_cons, List.all_nil, Bool.and_true, Bool.and_eq_true] at roles
  obtain ⟨c₁, c₂, c₃, c₄, c₅, c₆, c₇, c₈, c₉, c₁₀, c₁₁, c₁₂, c₁₃, c₁₄, c₁₅⟩ := roles
  have inverse : σ P.inverse = w.matrix := inverse
  set M := P.machine
  have one {s : Shape} {x : Ref Ω s} {e : Expr (P.extra ++ Γ) s}
      (h : M.agrees ⟨s, x, [e]⟩ = true) : P.program.run σ x = e.eval σ := M.value_one h σ
  have h₁ : σ P.firstGrid.slot = P.firstGrid.view.apply (P.program.run σ P.firstGrid.source) := h₁
  have h₂ : σ P.secondGrid.slot =
    P.secondGrid.view.apply (P.program.run σ P.secondGrid.source) := h₂
  have h₃ : σ P.start.slot = P.start.view.apply (P.program.run σ P.start.source) := h₃
  have h₄ : σ P.turn.slot = P.turn.view.apply (P.program.run σ P.turn.source) := h₄
  have h₅ : σ P.spectral.slot = P.spectral.view.apply (P.program.run σ P.spectral.source) := h₅
  have h₆ : σ P.scaled.slot = P.scaled.view.apply (P.program.run σ P.scaled.source) := h₆
  have h₇ : σ P.turnBack.slot = P.turnBack.view.apply (P.program.run σ P.turnBack.source) := h₇
  have h₈ : σ P.answer.slot = P.answer.view.apply (P.program.run σ P.answer.source) := h₈
  have h₉ : σ P.again.slot = P.again.view.apply (P.program.run σ P.again.source) := h₉
  rw [w₁, one c₁] at h₁
  rw [w₂, one c₂] at h₂
  rw [w₃, one c₄] at h₃
  rw [w₄, one c₆] at h₄
  rw [w₅, one c₈] at h₅
  rw [w₆, one c₉] at h₆
  rw [w₇, one c₁₁] at h₇
  rw [w₈, one c₁₃] at h₈
  rw [w₉, one c₁₄] at h₉
  obtain ⟨ra₁, ra₂⟩ := P.leading.reduces _ M axis₁ σ one₁ k₁
  obtain ⟨rb₁, rb₂⟩ := P.trailing.reduces _ M axis₂ σ one₂ k₂
  set l₁ : Mat m m ℝ := σ P.leading.lower
  set v₁ : Mat m m ℝ := σ P.leading.vectors
  set l₂ : Mat n n ℝ := σ P.trailing.lower
  set v₂ : Mat n n ℝ := σ P.trailing.vectors
  -- The pages of the operand, of both sweeps and of the returned answer.
  have forward : l₁ * leadPage (σ P.forwardLeading.slot) j = flatPage (P.inputs σ Q.rhs) j := by
    rw [P.forwardLeading.lead M σ l₁ j f₁]
    change leadPage (P.program.run σ P.forwardLeading.rhs) j = _
    rw [one c₅]
    change leadPage (σ P.start.slot) j = _
    rw [h₃]
    exact flat_to_lead (k := some r) _ j
  have turned : turnedPage (σ P.forwardTrailing.slot) j * l₂ᵀ =
      v₁ᵀ * leadPage (σ P.forwardLeading.slot) j := by
    rw [P.forwardTrailing.turned M σ l₂ j f₂]
    change turnedPage (P.program.run σ P.forwardTrailing.rhs) j = _
    rw [one c₇]
    change turnedPage (σ P.turn.slot) j = _
    rw [h₄, lead_to_turned, ← leadPage_mul]
    rfl
  have spectral : flatPage (σ P.spectral.slot) j = turnedPage (σ P.forwardTrailing.slot) j * v₂ := by
    rw [h₅]
    refine (turned_to_flat (k := some r) _ j).trans ?_
    change turnedPage (v₂ᵀ * σ P.forwardTrailing.slot) j = _
    rw [turnedPage_mul, Matrix.transpose_transpose]
  have scaled (a : Fin m) (b : Fin n) : leadPage (σ P.scaled.slot) j a b =
      w.entries (pair a b) * flatPage (σ P.spectral.slot) j a b := by
    rw [h₆, flat_to_lead (k := some r)]
    change (σ P.inverse * σ P.spectral.slot : Mat (m * n) r ℝ) (pair a b) j = _
    rw [inverse, Reciprocal.matrix, Matrix.diagonal_mul]
    rfl
  have divisor (a : Fin m) (b : Fin n) : P.program.run σ P.divisor (pair a b) (0 : Fin 1) =
      (Q.pencil.first.weight : ℝ) *
          (σ P.leading.firstDiagonal a 0 * σ P.trailing.firstDiagonal b 0) +
        (Q.pencil.second.weight : ℝ) *
          (σ P.leading.secondDiagonal a 0 * σ P.trailing.secondDiagonal b 0) := by
    have e₁ := congrFun (congrFun (grid_to_flat (K := ℝ)
      (σ P.leading.firstDiagonal * (σ P.trailing.firstDiagonal : Mat n 1 ℝ)ᵀ)) a) b
    have e₂ := congrFun (congrFun (grid_to_flat (K := ℝ)
      (σ P.leading.secondDiagonal * (σ P.trailing.secondDiagonal : Mat n 1 ℝ)ᵀ)) a) b
    rw [one c₃]
    change (Q.pencil.first.weight : ℝ) * σ P.firstGrid.slot (pair a b) (0 : Fin 1) +
      (Q.pencil.second.weight : ℝ) * σ P.secondGrid.slot (pair a b) (0 : Fin 1) = _
    rw [h₁, h₂]
    refine congrArg₂ _ (congrArg _ (e₁.trans ?_)) (congrArg _ (e₂.trans ?_)) <;>
      simp [Matrix.mul_apply]
  have back : l₁ᵀ * leadPage (σ P.adjointLeading.slot) j =
      v₁ * leadPage (σ P.scaled.slot) j := by
    rw [P.adjointLeading.lead M σ _ j g₁]
    change leadPage (P.program.run σ P.adjointLeading.rhs) j = _
    rw [one c₁₀, ← leadPage_mul]
    rfl
  have last : turnedPage (σ P.adjointTrailing.slot) j * l₂ =
      leadPage (σ P.adjointLeading.slot) j * v₂ᵀ := by
    have e := P.adjointTrailing.turned M σ l₂ᵀ j g₂
    rw [Matrix.transpose_transpose] at e
    rw [e]
    change turnedPage (P.program.run σ P.adjointTrailing.rhs) j = _
    rw [one c₁₂]
    change turnedPage (v₂ * σ P.turnBack.slot) j = _
    rw [turnedPage_mul, h₇, lead_to_turned]
    rfl
  have page := solve_page (w₁ := Q.pencil.first.weight) (w₂ := Q.pencil.second.weight)
    ra₁ ra₂ rb₁ rb₂ k₁.2.2.2.1 k₂.2.2.2.1 forward turned spectral
    (fun a b => by
      rw [scaled, ← divisor, ← mul_assoc, contracts (pair a b), one_mul]) back last
  have page : Q.pencil.first.page (P.inputs σ) (turnedPage (σ P.adjointTrailing.slot) j) +
      Q.pencil.second.page (P.inputs σ) (turnedPage (σ P.adjointTrailing.slot) j) =
        flatPage (P.inputs σ Q.rhs) j := by
    have e₁ := Term.page_lift P.extra Q.pencil.first σ (turnedPage (σ P.adjointTrailing.slot) j)
    have e₂ := Term.page_lift P.extra Q.pencil.second σ (turnedPage (σ P.adjointTrailing.slot) j)
    change _ = Q.pencil.first.page (P.inputs σ) _ at e₁
    change _ = Q.pencil.second.page (P.inputs σ) _ at e₂
    rw [← e₁, ← e₂]
    exact page
  have answer : flatPage (P.program.run σ P.value) j = turnedPage (σ P.adjointTrailing.slot) j := by
    rw [one c₁₅]
    change flatPage (σ P.answer.slot) j = _
    rw [h₈]
    exact turned_to_flat (k := some r) _ j
  refine ⟨?_, ?_⟩
  · rw [← col_mul]
    refine flatPage_ext ?_
    rw [Pencil.flatPage_mul, answer]
    exact page
  · refine flatPage_ext ?_
    have e := P.residual.page _ M grid reapply σ h₁₀ j
    rw [lead, h₉, turned_to_lead] at e
    change _ = (Q.pencil.first.lift P.extra).page σ _ +
      (Q.pencil.second.lift P.extra).page σ _ at e
    rw [Term.page_lift, Term.page_lift] at e
    exact e.trans page

end Solve

end Structax.IR.KroneckerPencil
