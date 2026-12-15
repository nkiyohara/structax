module

public import Structax.IR.Factor
import all Structax.IR
import all Structax.IR.Kernel
import all Structax.IR.Factor

@[expose] public section

/-!
# Block elimination through two shared factorizations

The query is the original 2 × 2 block system over the input slots. The plan
eliminates one diagonal block, the *pivot*, and factors the Schur complement
of the remaining block. Every kernel result is a slot of the start scope, read
by one frozen `Program`. Each slot is the solution of a substitution through
one of two factorization witnesses. The exact triangular equations of each
use, the factorizations and nonzero pivots are premises on a successful column.

The rows of the right-hand side enter through finite index maps. Only the
pivot factorization must be regular. The Schur complement factorization is
only used for its substitution.
-/

namespace Structax.IR.Block

open scoped Matrix

variable {Γ Ω : List Shape} {p q l k m : ℕ} {K : Type}

/-! ## Finite index maps of a two-block partition -/

section Rows

variable {ι : Type}

/-- The first `p` rows of a stacked matrix. -/
def upperRows (x : Matrix (Fin (p + q)) ι K) : Matrix (Fin p) ι K :=
  x.submatrix (Fin.castAdd q) id

/-- The last `q` rows of a stacked matrix. -/
def lowerRows (x : Matrix (Fin (p + q)) ι K) : Matrix (Fin q) ι K :=
  x.submatrix (Fin.natAdd p) id

/-- Stack two row blocks. -/
def stack (x : Matrix (Fin p) ι K) (y : Matrix (Fin q) ι K) : Matrix (Fin (p + q)) ι K :=
  Matrix.of fun i j => Fin.addCases (motive := fun _ => K) (fun i => x i j) (fun i => y i j) i

lemma stack_rows (x : Matrix (Fin (p + q)) ι K) : stack (upperRows x) (lowerRows x) = x := by
  ext i j
  refine Fin.addCases (fun i => ?_) (fun i => ?_) i <;> simp [upperRows, lowerRows, stack]

end Rows

/-- The original block coefficient, independent of the elimination order. -/
def blocks (a : Mat p p K) (b : Mat p q K) (c : Mat q p K) (d : Mat q q K) :
    Mat (p + q) (p + q) K :=
  (Matrix.fromBlocks a b c d).submatrix finSumFinEquiv.symm finSumFinEquiv.symm

lemma col_stack (x : Mat p m K) (y : Mat q m K) (j : Fin m) :
    col (stack x y) j = stack (col x j) (col y j) := by
  ext i u
  refine Fin.addCases (fun i => ?_) (fun i => ?_) i <;> simp [col, stack]

lemma col_upperRows (x : Mat (p + q) m K) (j : Fin m) :
    col (upperRows x) j = upperRows (col x j) := by
  ext i u
  rfl

lemma col_lowerRows (x : Mat (p + q) m K) (j : Fin m) :
    col (lowerRows x) j = lowerRows (col x j) := by
  ext i u
  rfl

variable [RCLike K]

lemma blocks_mul_stack {ι : Type} (a : Mat p p K) (b : Mat p q K) (c : Mat q p K)
    (d : Mat q q K) (x : Matrix (Fin p) ι K) (y : Matrix (Fin q) ι K) :
    blocks a b c d * stack x y = stack (a * x + b * y) (c * x + d * y) := by
  ext i j
  refine Fin.addCases (fun i => ?_) (fun i => ?_) i <;>
    simp [blocks, stack, Matrix.mul_apply, Fin.sum_univ_add]

/-! ## Status sites -/

/-- A checked numerical predicate. Only the last two differ between columns. -/
structure Site where
  index : Fin 6
  deriving DecidableEq

namespace Site
def pivotFactors : Site := ⟨0⟩
def pivotPivots : Site := ⟨1⟩
def schurFactors : Site := ⟨2⟩
def schurPivots : Site := ⟨3⟩
def residual : Site := ⟨4⟩
def finiteSolve : Site := ⟨5⟩
end Site

/-- The result code of each checked predicate. -/
structure Observations (m : ℕ) where
  scalar : Fin 4 → ℕ
  residual : Fin m → ℕ
  finite : Fin m → ℕ

def Observations.column (t : Observations m) (j : Fin m) (s : Site) : ℕ :=
  if h : s.index.val < 4 then t.scalar ⟨s.index.val, h⟩
  else if s.index.val = 4 then t.residual j else t.finite j

/-- A status join is the maximum over the codes it reads. -/
def code (sites : List Site) (t : Site → ℕ) : ℕ := sites.toFinset.sup t

def pivotSites : List Site := [.pivotFactors, .pivotPivots]
def schurSites : List Site := [.pivotFactors, .pivotPivots, .schurFactors, .schurPivots]
def solveSites : List Site := .residual :: schurSites
def allSites : List Site := .finiteSolve :: solveSites

/-- The finite test reads the prior status. The guard, public status and NaN
mask are separate edges and each must read every site. -/
structure Wires where
  prior : List Site
  guard : List Site
  status : List Site
  mask : List Site

def Wires.check (g : Wires) : Bool :=
  decide (g.prior.toFinset = solveSites.toFinset ∧ g.guard.toFinset = allSites.toFinset ∧
    g.status.toFinset = allSites.toFinset ∧ g.mask.toFinset = allSites.toFinset)

def Wires.Agrees (g : Wires) (t : Site → ℕ) : Prop :=
  code g.prior t = code solveSites t ∧ code g.guard t = code allSites t ∧
    code g.status t = code allSites t ∧ code g.mask t = code allSites t

lemma Wires.agrees {g : Wires} (h : g.check = true) (t : Site → ℕ) : g.Agrees t := by
  obtain ⟨a, b, c, d⟩ := of_decide_eq_true h
  simp only [Wires.Agrees, code, a, b, c, d, and_self]

/-! ## Queries and plans -/

/-- The block query reads only original input slots. -/
structure Query (Γ : List Shape) (p q m : ℕ) where
  a : Expr Γ (rect p p)
  b : Expr Γ (rect p q)
  c : Expr Γ (rect q p)
  d : Expr Γ (rect q q)
  rhs : Ref Γ (rect (p + q) m)

/-- The remaining block, its two couplings and the pivot block. -/
structure Oriented (Γ : List Shape) (l k : ℕ) where
  other : Expr Γ (rect l l)
  upper : Expr Γ (rect l k)
  lower : Expr Γ (rect k l)
  pivot : Expr Γ (rect k k)

/-- Eliminate the lower-right block `d`. -/
def Query.lowerPivot (Q : Query Γ p q m) : Oriented Γ p q := ⟨Q.a, Q.b, Q.c, Q.d⟩

/-- Eliminate the upper-left block `a`. -/
def Query.upperPivot (Q : Query Γ p q m) : Oriented Γ q p := ⟨Q.d, Q.c, Q.b, Q.a⟩

/-- A substitution through a shared factorization: the start slot holding its
solution, the register gathered as its RHS and the checks guarding it. -/
structure Use (S Ω : List Shape) (r c : ℕ) where
  slot : Ref S (rect r c)
  rhs : Ref Ω (rect r c)
  guard : List Site

/-- Reach an original slot below the kernel and constant slots. -/
def skip : (pre : List Shape) → {s : Shape} → Ref Γ s → Ref (pre ++ Γ) s
  | [], _, r => r
  | _ :: pre, _, r => .prev (skip pre r)

/-- The frozen program over the start scope and the role of each register.
Two uses may share a slot when an implementation does not recompute it. -/
structure Plan (Γ Ω : List Shape) (l k m : ℕ) where
  extra : List Shape
  program : Program (extra ++ Γ) Ω
  eye : Ref (extra ++ Γ) (rect l l)
  zeroPivot : List (Ref (extra ++ Γ) (rect k m))
  zeroOther : List (Ref (extra ++ Γ) (rect l m))
  rowsOther : Ref (extra ++ Γ) (rect l m)
  rowsPivot : Ref (extra ++ Γ) (rect k m)
  pivot : Ref Ω (rect k k)
  schur : Ref Ω (rect l l)
  schurGuard : List Site
  coupling : Use (extra ++ Γ) Ω k l
  forward : Use (extra ++ Γ) Ω k m
  interior : Use (extra ++ Γ) Ω l m
  repeated : Use (extra ++ Γ) Ω k m
  back : Use (extra ++ Γ) Ω k m
  other : Ref Ω (rect l m)
  pivotRows : Ref Ω (rect k m)
  reOther : Ref Ω (rect l m)
  rePivot : Ref Ω (rect k m)
  wires : Wires

namespace Plan

def lift (P : Plan Γ Ω l k m) : Env (Expr (P.extra ++ Γ)) Γ := fun r => .input (skip P.extra r)

/-- Compare normal forms of each role with its algorithm. A sum may appear in
either order and a zero summand may pad an exact copy. -/
def arithmetic (E : Oriented Γ l k) (P : Plan Γ Ω l k m) : Bool :=
  let key : {s : Shape} → Ref Ω s → Expr (P.extra ++ Γ) s := fun x =>
    (P.program.expand x).normalize
  let either : {s : Shape} → Expr (P.extra ++ Γ) s → Expr (P.extra ++ Γ) s →
      Expr (P.extra ++ Γ) s → Bool := fun e x y =>
    decide (e = (Expr.add x y).normalize) || decide (e = (Expr.add y x).normalize)
  let padded : {s : Shape} → Expr (P.extra ++ Γ) s → Expr (P.extra ++ Γ) s →
      List (Ref (P.extra ++ Γ) s) → Bool := fun e x zs =>
    decide (e = x.normalize) || zs.any fun z => either e x (.input z)
  let o := E.other.subst P.lift
  let u := E.upper.subst P.lift
  let w := E.lower.subst P.lift
  let v := E.pivot.subst P.lift
  let eye : Expr (P.extra ++ Γ) (rect l l) := .input P.eye
  let coupling : Expr (P.extra ++ Γ) (rect k l) := .input P.coupling.slot
  let forward : Expr (P.extra ++ Γ) (rect k m) := .input P.forward.slot
  let interior : Expr (P.extra ++ Γ) (rect l m) := .input P.interior.slot
  let repeated : Expr (P.extra ++ Γ) (rect k m) := .input P.repeated.slot
  let back : Expr (P.extra ++ Γ) (rect k m) := .input P.back.slot
  let xo := P.program.expand P.other
  let xp := P.program.expand P.pivotRows
  decide (key P.pivot = v.normalize) &&
    (decide (key P.coupling.rhs = (w.mul eye).normalize) ||
      decide (key P.coupling.rhs = w.normalize)) &&
    padded (key P.forward.rhs) (.input P.rowsPivot) P.zeroPivot &&
    padded (key P.repeated.rhs) (.input P.rowsPivot) P.zeroPivot &&
    (either (key P.schur) (o.mul eye) (.scale (-1) (u.mul coupling)) ||
      either (key P.schur) o (.scale (-1) (u.mul coupling))) &&
    either (key P.interior.rhs) (.input P.rowsOther) (.scale (-1) (u.mul forward)) &&
    decide (key P.back.rhs = (w.mul interior).normalize) &&
    padded (key P.other) interior P.zeroOther &&
    either (key P.pivotRows) repeated (.scale (-1) back) &&
    either (key P.reOther) (o.mul xo) (u.mul xp) &&
    either (key P.rePivot) (w.mul xo) (v.mul xp)

/-- A use through the pivot reads its checks. A use after the Schur
factorization also reads its checks. -/
def guards (P : Plan Γ Ω l k m) : Bool :=
  let covers := fun (g need : List Site) => need.all (· ∈ g)
  covers P.schurGuard pivotSites && covers P.coupling.guard pivotSites &&
    covers P.forward.guard pivotSites && covers P.repeated.guard pivotSites &&
    covers P.interior.guard schurSites && covers P.back.guard schurSites && P.wires.check

/-- The original input slots of a start environment. -/
def inputs (P : Plan Γ Ω l k m) (σ : Env (Val K) (P.extra ++ Γ)) : Env (Val K) Γ :=
  fun r => σ (skip P.extra r)

/-- The constant slots and the finite index maps of the RHS. -/
def Base (P : Plan Γ Ω l k m) (σ : Env (Val K) (P.extra ++ Γ)) (ro : Mat l m K)
    (rp : Mat k m K) : Prop :=
  (σ P.eye : Mat l l K) = 1 ∧ (∀ z ∈ P.zeroPivot, σ z = 0) ∧ (∀ z ∈ P.zeroOther, σ z = 0) ∧
    σ P.rowsOther = ro ∧ σ P.rowsPivot = rp

end Plan

/-- Exact factorization witnesses for the pivot block and the Schur complement. -/
structure Witness (l k : ℕ) (K : Type) where
  pivot : Factorization k K
  schur : Factorization l K

namespace Plan

/-- Exact kernel equations for one successful column. The coupling solve
reads every column of its RHS. -/
def Premises (P : Plan Γ Ω l k m) (σ : Env (Val K) (P.extra ++ Γ)) (f : Witness l k K)
    (j : Fin m) : Prop :=
  let env : Env (Val K) Ω := P.program.run σ
  f.pivot.Factors (env P.pivot) ∧ f.pivot.Regular ∧ f.schur.Factors (env P.schur) ∧
    (∀ c, ∃ y, f.pivot.Substitutes ⟨y, σ P.coupling.slot⟩ (env P.coupling.rhs) c) ∧
    (∃ y, f.pivot.Substitutes ⟨y, σ P.forward.slot⟩ (env P.forward.rhs) j) ∧
    (∃ y, f.schur.Substitutes ⟨y, σ P.interior.slot⟩ (env P.interior.rhs) j) ∧
    (∃ y, f.pivot.Substitutes ⟨y, σ P.repeated.slot⟩ (env P.repeated.rhs) j) ∧
    (∃ y, f.pivot.Substitutes ⟨y, σ P.back.slot⟩ (env P.back.rhs) j)

lemma value (P : Plan Γ Ω l k m) {s : Shape} (x : Ref Ω s) (t : Expr (P.extra ++ Γ) s)
    (h : (P.program.expand x).normalize = t.normalize) (σ : Env (Val K) (P.extra ++ Γ)) :
    P.program.run σ x = t.eval σ := by
  rw [← Expr.match_sound _ _ h σ]
  exact (congrFun (congrFun (P.program.eval_expand σ) _) x).symm

lemma value_either (P : Plan Γ Ω l k m) {s : Shape} (x : Ref Ω s)
    (a b : Expr (P.extra ++ Γ) s)
    (h : (decide ((P.program.expand x).normalize = (Expr.add a b).normalize) ||
      decide ((P.program.expand x).normalize = (Expr.add b a).normalize)) = true)
    (σ : Env (Val K) (P.extra ++ Γ)) : P.program.run σ x = a.eval σ + b.eval σ := by
  rcases Bool.or_eq_true _ _ |>.mp h with h | h
  · rw [P.value x _ (of_decide_eq_true h) σ]
    rfl
  · rw [P.value x _ (of_decide_eq_true h) σ]
    exact add_comm _ _

lemma value_padded (P : Plan Γ Ω l k m) {s : Shape} (x : Ref Ω s)
    (a : Expr (P.extra ++ Γ) s) (zs : List (Ref (P.extra ++ Γ) s))
    (h : (decide ((P.program.expand x).normalize = a.normalize) || zs.any fun z =>
      decide ((P.program.expand x).normalize = (Expr.add a (.input z)).normalize) ||
        decide ((P.program.expand x).normalize = (Expr.add (.input z) a).normalize)) = true)
    (σ : Env (Val K) (P.extra ++ Γ)) (zero : ∀ z ∈ zs, σ z = 0) :
    P.program.run σ x = a.eval σ := by
  rcases Bool.or_eq_true _ _ |>.mp h with h | h
  · exact P.value x _ (of_decide_eq_true h) σ
  · obtain ⟨z, mem, hz⟩ := List.any_eq_true.mp h
    rw [P.value_either x _ _ hz σ]
    change a.eval σ + σ z = a.eval σ
    rw [zero z mem, add_zero]

lemma eval_lift (P : Plan Γ Ω l k m) {s : Shape} (e : Expr Γ s)
    (σ : Env (Val K) (P.extra ++ Γ)) : (e.subst P.lift).eval σ = e.eval (P.inputs σ) := by
  rw [Expr.eval_subst]
  rfl

lemma run_expand (P : Plan Γ Ω l k m) {s : Shape} (x : Ref Ω s)
    (σ : Env (Val K) (P.extra ++ Γ)) : (P.program.expand x).eval σ = P.program.run σ x :=
  congrFun (congrFun (P.program.eval_expand σ) _) x

omit [RCLike K] in
private lemma of_cols {n c : ℕ} {a b : Mat n c K} (h : ∀ i, col a i = col b i) : a = b := by
  ext r i
  exact congrFun (congrFun (h i) r) ()

private lemma neg_one_smul' {n c : ℕ} (x : Mat n c K) : ((-1 : ℚ) : K) • x = -x := by
  rw [Rat.cast_neg, Rat.cast_one, neg_one_smul]

/-- Elimination of one pivot block. Each answer row block solves its block row
and each residual block uses the returned registers. -/
lemma eliminate (E : Oriented Γ l k) (P : Plan Γ Ω l k m) (accepted : P.arithmetic E = true)
    (σ : Env (Val K) (P.extra ++ Γ)) {ro : Mat l m K} {rp : Mat k m K}
    (base : P.Base σ ro rp) (f : Witness l k K) (j : Fin m) (h : P.Premises σ f j) :
    E.other.eval (P.inputs σ) * col (P.program.run σ P.other) j +
        E.upper.eval (P.inputs σ) * col (P.program.run σ P.pivotRows) j = col ro j ∧
      E.lower.eval (P.inputs σ) * col (P.program.run σ P.other) j +
        E.pivot.eval (P.inputs σ) * col (P.program.run σ P.pivotRows) j = col rp j ∧
      col (P.program.run σ P.reOther) j = col ro j ∧
      col (P.program.run σ P.rePivot) j = col rp j := by
  obtain ⟨eye, zp, zo, hro, hrp⟩ := base
  obtain ⟨fp, regular, fs, hc, ⟨y₁, h₁⟩, ⟨y₂, h₂⟩, ⟨y₃, h₃⟩, ⟨y₄, h₄⟩⟩ := h
  have eye : (σ P.eye : Mat l l K) = 1 := eye
  have zp : ∀ z ∈ P.zeroPivot, σ z = 0 := zp
  have zo : ∀ z ∈ P.zeroOther, σ z = 0 := zo
  have hro : σ P.rowsOther = ro := hro
  have hrp : σ P.rowsPivot = rp := hrp
  have fs : f.schur.Factors (P.program.run σ P.schur) := fs
  simp only [arithmetic, Bool.and_eq_true] at accepted
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨piv, cpl⟩, fwd⟩, rep⟩, sch⟩, intr⟩, bck⟩, oth⟩, prw⟩, reo⟩, rep'⟩ :=
    accepted
  set O := E.other.eval (P.inputs σ)
  set U := E.upper.eval (P.inputs σ)
  set L := E.lower.eval (P.inputs σ)
  set V := E.pivot.eval (P.inputs σ)
  have ev : ∀ {s : Shape} (e : Expr Γ s), (e.subst P.lift).eval σ = e.eval (P.inputs σ) :=
    fun e => P.eval_lift e σ
  -- The pivot register is the pivot block.
  have hv : P.program.run σ P.pivot = V := by
    rw [P.value _ _ (of_decide_eq_true piv) σ, ev]
  have fp : f.pivot.Factors V := by
    rw [← hv]
    exact fp
  -- The coupling solve reads every column of the coupling block.
  have hl : P.program.run σ P.coupling.rhs = L := by
    rcases Bool.or_eq_true _ _ |>.mp cpl with c | c
    · rw [P.value _ _ (of_decide_eq_true c) σ]
      change (E.lower.subst P.lift).eval σ * σ P.eye = L
      rw [ev, eye, Matrix.mul_one]
    · rw [P.value _ _ (of_decide_eq_true c) σ, ev]
  have hw : V * σ P.coupling.slot = L := by
    refine of_cols fun c => ?_
    obtain ⟨y, hy⟩ := hc c
    have e : V * col (σ P.coupling.slot) c = col (P.program.run σ P.coupling.rhs) c :=
      f.pivot.solve fp hy
    rw [col_mul, e, hl]
  -- Both copies of the pivot solve of the pivot rows.
  have hfwd : P.program.run σ P.forward.rhs = rp := by
    rw [P.value_padded _ _ _ fwd σ zp]
    exact hrp
  have hrep : P.program.run σ P.repeated.rhs = rp := by
    rw [P.value_padded _ _ _ rep σ zp]
    exact hrp
  have s₁ : V * col (σ P.forward.slot) j = col rp j := by
    have e : V * col (σ P.forward.slot) j = col (P.program.run σ P.forward.rhs) j :=
      f.pivot.solve fp h₁
    rw [e, hfwd]
  have s₃ : V * col (σ P.repeated.slot) j = col rp j := by
    have e : V * col (σ P.repeated.slot) j = col (P.program.run σ P.repeated.rhs) j :=
      f.pivot.solve fp h₃
    rw [e, hrep]
  have same : col (σ P.repeated.slot) j = col (σ P.forward.slot) j :=
    Factorization.cancel f.pivot fp regular (s₃.trans s₁.symm)
  -- The Schur complement of the pivot.
  have hs : P.program.run σ P.schur = O - U * σ P.coupling.slot := by
    rcases Bool.or_eq_true _ _ |>.mp sch with c | c
    · rw [P.value_either _ _ _ c σ]
      change (E.other.subst P.lift).eval σ * σ P.eye +
        ((-1 : ℚ) : K) • ((E.upper.subst P.lift).eval σ * σ P.coupling.slot) = _
      rw [ev, ev, eye, Matrix.mul_one, neg_one_smul', ← sub_eq_add_neg]
    · rw [P.value_either _ _ _ c σ]
      change (E.other.subst P.lift).eval σ +
        ((-1 : ℚ) : K) • ((E.upper.subst P.lift).eval σ * σ P.coupling.slot) = _
      rw [ev, ev, neg_one_smul', ← sub_eq_add_neg]
  have hi : P.program.run σ P.interior.rhs = ro - U * σ P.forward.slot := by
    rw [P.value_either _ _ _ intr σ]
    change σ P.rowsOther + ((-1 : ℚ) : K) • ((E.upper.subst P.lift).eval σ *
      σ P.forward.slot) = _
    rw [ev, neg_one_smul', ← sub_eq_add_neg, hro]
  have s₂ : (O - U * σ P.coupling.slot) * col (σ P.interior.slot) j =
      col ro j - U * col (σ P.forward.slot) j := by
    have e : P.program.run σ P.schur * col (σ P.interior.slot) j =
        col (P.program.run σ P.interior.rhs) j := f.schur.solve fs h₂
    rw [hs, hi] at e
    rw [e, ← col_mul]
    rfl
  -- The back substitution through the pivot equals the coupling times the interior.
  have hb : P.program.run σ P.back.rhs = L * σ P.interior.slot := by
    rw [P.value _ _ (of_decide_eq_true bck) σ]
    change (E.lower.subst P.lift).eval σ * σ P.interior.slot = _
    rw [ev]
  have s₄ : V * col (σ P.back.slot) j = V * (σ P.coupling.slot * col (σ P.interior.slot) j) := by
    have e : V * col (σ P.back.slot) j = col (P.program.run σ P.back.rhs) j :=
      f.pivot.solve fp h₄
    rw [hb, col_mul] at e
    rw [e, ← Matrix.mul_assoc, hw]
  have back : col (σ P.back.slot) j = σ P.coupling.slot * col (σ P.interior.slot) j :=
    Factorization.cancel f.pivot fp regular s₄
  -- The answer registers.
  have xo : P.program.run σ P.other = σ P.interior.slot := P.value_padded _ _ _ oth σ zo
  have xp : P.program.run σ P.pivotRows = σ P.repeated.slot - σ P.back.slot := by
    rw [P.value_either _ _ _ prw σ]
    change σ P.repeated.slot + ((-1 : ℚ) : K) • σ P.back.slot = _
    rw [neg_one_smul', ← sub_eq_add_neg]
  have cxp : col (P.program.run σ P.pivotRows) j =
      col (σ P.forward.slot) j - σ P.coupling.slot * col (σ P.interior.slot) j := by
    rw [xp, ← back, ← same]
    rfl
  have first : O * col (P.program.run σ P.other) j + U * col (P.program.run σ P.pivotRows) j =
      col ro j := by
    rw [xo, cxp, Matrix.mul_sub, ← Matrix.mul_assoc U]
    rw [Matrix.sub_mul] at s₂
    calc O * col (σ P.interior.slot) j +
          (U * col (σ P.forward.slot) j - U * σ P.coupling.slot * col (σ P.interior.slot) j)
        = (O * col (σ P.interior.slot) j - U * σ P.coupling.slot * col (σ P.interior.slot) j) +
          U * col (σ P.forward.slot) j := by abel
      _ = col ro j := by rw [s₂, sub_add_cancel]
  have second : L * col (P.program.run σ P.other) j + V * col (P.program.run σ P.pivotRows) j =
      col rp j := by
    rw [xo, cxp, Matrix.mul_sub, s₁, ← Matrix.mul_assoc, hw]
    abel
  refine ⟨first, second, ?_, ?_⟩
  · rw [P.value_either _ _ _ reo σ]
    change col ((E.other.subst P.lift).eval σ * (P.program.expand P.other).eval σ +
      (E.upper.subst P.lift).eval σ * (P.program.expand P.pivotRows).eval σ) j = _
    rw [ev, ev, P.run_expand, P.run_expand, ← first]
    rfl
  · rw [P.value_either _ _ _ rep' σ]
    change col ((E.lower.subst P.lift).eval σ * (P.program.expand P.other).eval σ +
      (E.pivot.subst P.lift).eval σ * (P.program.expand P.pivotRows).eval σ) j = _
    rw [ev, ev, P.run_expand, P.run_expand, ← second]
    rfl

end Plan

/-- The block coefficient of the original query. -/
noncomputable def Query.coefficient (Q : Query Γ p q m) (ρ : Env (Val K) Γ) :
    Mat (p + q) (p + q) K :=
  blocks (Q.a.eval ρ) (Q.b.eval ρ) (Q.c.eval ρ) (Q.d.eval ρ)

/-- The returned column solves the original system and the residual reapplies it. -/
def Query.Solves (Q : Query Γ p q m) (ρ : Env (Val K) Γ) (x re : Mat (p + q) m K)
    (j : Fin m) : Prop :=
  Q.coefficient ρ * col x j = col (ρ Q.rhs) j ∧ col re j = col (ρ Q.rhs) j

omit [RCLike K] in
private lemma stack_col {x : Mat (p + q) m K} {j : Fin m} {a : Matrix (Fin p) Unit K}
    {b : Matrix (Fin q) Unit K} (ha : a = col (upperRows x) j) (hb : b = col (lowerRows x) j) :
    stack a b = col x j := by
  rw [ha, hb, col_upperRows, col_lowerRows, stack_rows]

/-! ## Elimination of the lower-right block `d` -/

namespace Lower

def check (Q : Query Γ p q m) (P : Plan Γ Ω p q m) : Bool := P.arithmetic Q.lowerPivot && P.guards

def Base (Q : Query Γ p q m) (P : Plan Γ Ω p q m) (σ : Env (Val K) (P.extra ++ Γ)) : Prop :=
  P.Base σ (upperRows (σ (skip P.extra Q.rhs))) (lowerRows (σ (skip P.extra Q.rhs)))

noncomputable def answer (P : Plan Γ Ω p q m) (σ : Env (Val K) (P.extra ++ Γ)) :
    Mat (p + q) m K :=
  stack (P.program.run σ P.other) (P.program.run σ P.pivotRows)

noncomputable def reapplied (P : Plan Γ Ω p q m) (σ : Env (Val K) (P.extra ++ Γ)) :
    Mat (p + q) m K :=
  stack (P.program.run σ P.reOther) (P.program.run σ P.rePivot)

def Agrees (Q : Query Γ p q m) (P : Plan Γ Ω p q m) (σ : Env (Val K) (P.extra ++ Γ))
    (t : Observations m) (j : Fin m) : Prop :=
  P.wires.Agrees (t.column j) ∧ (code P.wires.status (t.column j) = 0 →
    Q.Solves (P.inputs σ) (answer P σ) (reapplied P σ) j)

/-- For every start environment, factorization pair and observation pattern,
acceptance enforces all status edges. On a successful column the kernel
equations imply the original block equation for the returned registers. -/
theorem sound (Q : Query Γ p q m) (P : Plan Γ Ω p q m) (accepted : check Q P = true)
    (σ : Env (Val K) (P.extra ++ Γ)) (f : Witness p q K) (t : Observations m) (j : Fin m)
    (base : Base Q P σ) (h : code P.wires.status (t.column j) = 0 → P.Premises σ f j) :
    Agrees Q P σ t j := by
  obtain ⟨arith, gates⟩ := Bool.and_eq_true _ _ |>.mp accepted
  have wires := Wires.agrees (by
    simp only [Plan.guards, Bool.and_eq_true] at gates
    exact gates.2) (t.column j)
  refine ⟨wires, fun ok => ?_⟩
  obtain ⟨e₁, e₂, e₃, e₄⟩ := P.eliminate Q.lowerPivot arith σ base f j (h ok)
  refine ⟨?_, ?_⟩
  · rw [Query.coefficient, answer, col_stack, blocks_mul_stack]
    exact stack_col e₁ e₂
  · rw [reapplied, col_stack]
    exact stack_col e₃ e₄

end Lower

/-! ## Elimination of the upper-left block `a` -/

namespace Upper

def check (Q : Query Γ p q m) (P : Plan Γ Ω q p m) : Bool := P.arithmetic Q.upperPivot && P.guards

def Base (Q : Query Γ p q m) (P : Plan Γ Ω q p m) (σ : Env (Val K) (P.extra ++ Γ)) : Prop :=
  P.Base σ (lowerRows (σ (skip P.extra Q.rhs))) (upperRows (σ (skip P.extra Q.rhs)))

noncomputable def answer (P : Plan Γ Ω q p m) (σ : Env (Val K) (P.extra ++ Γ)) :
    Mat (p + q) m K :=
  stack (P.program.run σ P.pivotRows) (P.program.run σ P.other)

noncomputable def reapplied (P : Plan Γ Ω q p m) (σ : Env (Val K) (P.extra ++ Γ)) :
    Mat (p + q) m K :=
  stack (P.program.run σ P.rePivot) (P.program.run σ P.reOther)

def Agrees (Q : Query Γ p q m) (P : Plan Γ Ω q p m) (σ : Env (Val K) (P.extra ++ Γ))
    (t : Observations m) (j : Fin m) : Prop :=
  P.wires.Agrees (t.column j) ∧ (code P.wires.status (t.column j) = 0 →
    Q.Solves (P.inputs σ) (answer P σ) (reapplied P σ) j)

/-- The same contract with the roles of the diagonal blocks exchanged. -/
theorem sound (Q : Query Γ p q m) (P : Plan Γ Ω q p m) (accepted : check Q P = true)
    (σ : Env (Val K) (P.extra ++ Γ)) (f : Witness q p K) (t : Observations m) (j : Fin m)
    (base : Base Q P σ) (h : code P.wires.status (t.column j) = 0 → P.Premises σ f j) :
    Agrees Q P σ t j := by
  obtain ⟨arith, gates⟩ := Bool.and_eq_true _ _ |>.mp accepted
  have wires := Wires.agrees (by
    simp only [Plan.guards, Bool.and_eq_true] at gates
    exact gates.2) (t.column j)
  refine ⟨wires, fun ok => ?_⟩
  obtain ⟨e₁, e₂, e₃, e₄⟩ := P.eliminate Q.upperPivot arith σ base f j (h ok)
  refine ⟨?_, ?_⟩
  · rw [Query.coefficient, answer, col_stack, blocks_mul_stack]
    exact stack_col ((add_comm _ _).trans e₂) ((add_comm _ _).trans e₁)
  · rw [reapplied, col_stack]
    exact stack_col e₄ e₃

end Upper

end Structax.IR.Block
