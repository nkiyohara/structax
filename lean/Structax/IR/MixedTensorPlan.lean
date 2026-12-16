module

public import Structax.ErrorBounds.Composition
public import Structax.IR.Block
public import Structax.IR.KroneckerPencil
import all Structax.IR
import all Structax.IR.Kernel
import all Structax.IR.DiagonalKernel
import all Structax.IR.Factor
import all Structax.IR.Block
import all Structax.IR.KroneckerPencil

@[expose] public section

/-!
# A tensor contraction shared with a structured solve

One frozen program returns two outputs, `Y = (A ⊗ B) X` and the solution of
`(diag d ⊕ T) Z = (A ⊗ B) X`. Both read one register of the contraction. The public
output returns it. The solve cuts it into the rows of each diagonal block, divides the
first region by `d`, solves the second through one pivoted factorization of `T` and
stacks the results.

The query names only original input slots. The plan names one start slot for each array
cast, row region, kernel result and stacked answer. `views` compares where each slot
reads its entries, `arithmetic` compares every register with its role and `gates`
compares the checks that each output reports. A status belongs to the register that it
tests, so it cannot move to the other output.

`sound` is conditional arithmetic: exact kernel equations are premises of a successful
column. `Query.transfer` bounds the error of the returned numbers. It reads the residual
of the original system and stability evidence for both blocks, and assumes nothing of a
kernel. `intermediate_alone` shows that an exact shared register certifies no solution.
-/

namespace Structax.IR.MixedTensorPlan

open scoped Matrix Kronecker
open KroneckerPencil (Branch Cast Claim Machine Site Term Wires code kron skip)
open Block (blocks stack upperRows lowerRows)

variable {Γ S Ω : List Shape} {m n p q a b r N c : ℕ} {K : Type}

/-! ## Row regions of a shared register -/

/-- Consecutive rows from `first`. A row outside of the source reads zero. -/
def rows [Zero K] (first : ℕ) (x : Val K (rect N r)) : Val K (rect c r) := fun i j =>
  if h : first + i < N then x ⟨first + i, h⟩ j else 0

/-- One slice: the register it reads, the slot of its result and its first row. -/
structure Region (S Ω : List Shape) (N c r : ℕ) where
  source : Ref Ω (rect N r)
  slot : Ref S (rect c r)
  first : ℕ

/-- Two row blocks and the slot that holds them in order. -/
structure Stack (S Ω : List Shape) (a b r : ℕ) where
  upper : Ref Ω (rect a r)
  lower : Ref Ω (rect b r)
  slot : Ref S (rect (a + b) r)

/-! ## The query -/

/-- The contraction and the structured coefficient over original slots. `fit` says that
the two blocks partition the rows of the contraction. -/
structure Query (Γ : List Shape) (m n p q a b r : ℕ) where
  left : Expr Γ (rect m p)
  right : Expr Γ (rect n q)
  operand : Ref Γ (rect (p * q) r)
  diagonal : Ref Γ ⟨a, none⟩
  block : Expr Γ (rect b b)
  fit : a + b = m * n

/-- An output with its finite test and the checks on its four status edges. -/
structure Port (Ω : List Shape) (s : Shape) where
  value : Ref Ω s
  tested : Ref Ω s
  site : Site
  wires : Wires

/-- The finite test reads the returned register after exactly the checks in `before`.
The guard, status and mask report those checks and that test, and nothing else. -/
def Port.gates {s : Shape} (P : Port Ω s) (before : List Site) : Bool :=
  decide (P.tested = P.value) && decide (P.wires.prior.toFinset = before.toFinset) &&
    decide (P.wires.guard.toFinset = (P.site :: before).toFinset) &&
    decide (P.wires.status.toFinset = (P.site :: before).toFinset) &&
    decide (P.wires.mask.toFinset = (P.site :: before).toFinset)

/-- What one column of an output reports for any result code of each check. -/
def Port.Reports {s : Shape} (P : Port Ω s) (before : List Site) (t : Site → ℕ) : Prop :=
  code P.wires.prior t = code before t ∧ code P.wires.guard t = code (P.site :: before) t ∧
    code P.wires.status t = code (P.site :: before) t ∧
    code P.wires.mask t = code (P.site :: before) t

lemma Port.reports {s : Shape} {P : Port Ω s} {before : List Site} (h : P.gates before = true)
    (t : Site → ℕ) : P.Reports before t := by
  simp only [Port.gates, Bool.and_eq_true, decide_eq_true_eq] at h
  simp only [Port.Reports, KroneckerPencil.code, h.1.1.1.2, h.1.1.2, h.1.2, h.2, and_self]

/-- The final program with both public outputs and every internal slot. -/
structure Plan (Γ Ω : List Shape) (m n p q a b r : ℕ) where
  extra : List Shape
  program : Program (extra ++ Γ) Ω
  start : Cast (extra ++ Γ) Ω (rect (p * q) r) (rect p (q * r))
  branch : Branch (extra ++ Γ) Ω m n q (some r)
  contraction : Port Ω (rect (m * n) r)
  upper : Region (extra ++ Γ) Ω (m * n) a r
  lower : Region (extra ++ Γ) Ω (m * n) b r
  divisor : Ref Ω ⟨a, none⟩
  inverse : Ref (extra ++ Γ) (rect a a)
  core : Ref Ω (rect b b)
  rhs : Ref Ω (rect b r)
  solution : Ref (extra ++ Γ) (rect b r)
  answer : Stack (extra ++ Γ) Ω a b r
  solve : Port Ω (rect (a + b) r)
  divisorSite : Site
  factorSite : Site
  pivotSite : Site
  /-- The checks that guard the quotient, the packed factors and the substitution. -/
  quotientGuard : List Site
  factorGuard : List Site
  solutionGuard : List Site

/-! ## What Lean decides -/

namespace Plan

def machine (P : Plan Γ Ω m n p q a b r) : Machine (P.extra ++ Γ) Ω := ⟨P.program⟩

/-- Every cast and region reads the entries that its role needs. -/
def views (P : Plan Γ Ω m n p q a b r) : Bool :=
  decide (P.start.view = .reshape) && P.branch.views && decide (P.upper.first = 0) &&
    decide (P.lower.first = a)

/-- The contraction as one term with a unit weight. -/
def term (P : Plan Γ Ω m n p q a b r) (Q : Query Γ m n p q a b r) :
    Term (P.extra ++ Γ) m n p q := (⟨1, Q.left, Q.right⟩ : Term Γ m n p q).lift P.extra

/-- The role of every register. All four uses of the contraction name its one slot, so
a second computation of the same expression is not accepted in its place. -/
def claims (P : Plan Γ Ω m n p q a b r) (Q : Query Γ m n p q a b r) :
    List (Claim (P.extra ++ Γ) Ω) :=
  [⟨_, P.start.source, [.input (skip P.extra Q.operand)]⟩,
    ⟨_, P.branch.turn.source, [.mul (P.term Q).left (.input P.start.slot)]⟩,
    ⟨_, P.branch.flat.source, [.mul (P.term Q).right (.input P.branch.turn.slot)]⟩,
    ⟨_, P.contraction.value, [.input P.branch.flat.slot]⟩,
    ⟨_, P.upper.source, [.input P.branch.flat.slot]⟩,
    ⟨_, P.lower.source, [.input P.branch.flat.slot]⟩,
    ⟨_, P.divisor, [.input (skip P.extra Q.diagonal)]⟩,
    ⟨_, P.answer.upper, [.mul (.input P.inverse) (.input P.upper.slot)]⟩,
    ⟨_, P.core, [Q.block.subst fun x => .input (skip P.extra x)]⟩,
    ⟨_, P.rhs, [.input P.lower.slot]⟩,
    ⟨_, P.answer.lower, [.input P.solution]⟩,
    ⟨_, P.solve.value, [.input P.answer.slot]⟩]

def arithmetic (P : Plan Γ Ω m n p q a b r) (Q : Query Γ m n p q a b r) : Bool :=
  (P.claims Q).all P.machine.agrees

/-- The checks of the solve that precede its own finite test. -/
def solveSites (P : Plan Γ Ω m n p q a b r) : List Site :=
  [P.divisorSite, P.factorSite, P.pivotSite]

/-- Every kernel result waits for its checks. The contraction reports only its own
test, and the solve reports only the checks of its blocks and its own test. -/
def gates (P : Plan Γ Ω m n p q a b r) : Bool :=
  decide (P.contraction.site :: P.solve.site :: P.solveSites).Nodup &&
    decide (P.divisorSite ∈ P.quotientGuard) && decide (P.factorSite ∈ P.factorGuard) &&
    decide (P.factorSite ∈ P.solutionGuard) && decide (P.pivotSite ∈ P.solutionGuard) &&
    P.contraction.gates [] && P.solve.gates P.solveSites

variable [RCLike K]

def inputs (P : Plan Γ Ω m n p q a b r) (σ : Env (Val K) (P.extra ++ Γ)) : Env (Val K) Γ :=
  fun x => σ (skip P.extra x)

/-- The slots that only move entries. These hold for all inputs. -/
def Casts (P : Plan Γ Ω m n p q a b r) (σ : Env (Val K) (P.extra ++ Γ)) : Prop :=
  P.start.Holds P.machine σ ∧ P.branch.Casts P.machine σ ∧
    σ P.upper.slot = rows P.upper.first (P.program.run σ P.upper.source) ∧
    σ P.lower.slot = rows P.lower.first (P.program.run σ P.lower.source) ∧
    σ P.answer.slot = (stack (P.program.run σ P.answer.upper : Mat a r K)
      (P.program.run σ P.answer.lower : Mat b r K) : Mat (a + b) r K)

/-- The exact kernel equations that column `j` of the solve needs. -/
def Premises (P : Plan Γ Ω m n p q a b r) (σ : Env (Val K) (P.extra ++ Γ)) (j : Fin r) : Prop :=
  (∃ w : Reciprocal a K, σ P.inverse = w.matrix ∧
      w.Contracts fun i => P.program.run σ P.divisor i 0) ∧
    ∃ (f : Factorization b K) (y : Mat b r K), f.Factors (P.program.run σ P.core) ∧
      f.Substitutes ⟨y, σ P.solution⟩ (P.program.run σ P.rhs) j

end Plan

/-! ## Conditional arithmetic -/

namespace Query

variable [RCLike K]

/-- The tensor contraction through the Kronecker product of both factors. -/
noncomputable def contraction (Q : Query Γ m n p q a b r) (ρ : Env (Val K) Γ) : Mat (m * n) r K :=
  kron (Q.left.eval ρ) (Q.right.eval ρ) * (ρ Q.operand : Mat (p * q) r K)

/-- The diagonal and the stored block on the diagonal of one matrix. -/
noncomputable def coefficient (Q : Query Γ m n p q a b r) (ρ : Env (Val K) Γ) :
    Mat (a + b) (a + b) K :=
  blocks (Matrix.diagonal fun i => ρ Q.diagonal i 0) 0 0 (Q.block.eval ρ)

/-- The right-hand side of the solve: the contraction, with its rows as `a + b`. -/
noncomputable def target (Q : Query Γ m n p q a b r) (ρ : Env (Val K) Γ) : Mat (a + b) r K :=
  (Q.contraction ρ).submatrix (finCongr Q.fit) id

end Query

namespace Plan

variable [RCLike K]

/-- The contraction is exact for every input. Both outputs report exactly their own
checks. A successful column of the solve satisfies the original system. -/
def Agrees (P : Plan Γ Ω m n p q a b r) (Q : Query Γ m n p q a b r)
    (σ : Env (Val K) (P.extra ++ Γ)) (t : Site → Fin r → ℕ) (j : Fin r) : Prop :=
  P.program.run σ P.contraction.value = Q.contraction (P.inputs σ) ∧
    P.contraction.Reports [] (t · j) ∧ P.solve.Reports P.solveSites (t · j) ∧
    (code P.solve.wires.status (t · j) = 0 →
      Q.coefficient (P.inputs σ) * col (P.program.run σ P.solve.value) j =
        col (Q.target (P.inputs σ)) j)

/-- For every start environment and pattern of result codes, acceptance fixes the value
of the contraction and the status edges of both outputs. The kernel equations are needed
only for a successful column of the solve. -/
theorem sound (Q : Query Γ m n p q a b r) (P : Plan Γ Ω m n p q a b r) (views : P.views = true)
    (arith : P.arithmetic Q = true) (gates : P.gates = true) (σ : Env (Val K) (P.extra ++ Γ))
    (casts : P.Casts σ) (t : Site → Fin r → ℕ) (j : Fin r)
    (h : code P.solve.wires.status (t · j) = 0 → P.Premises σ j) : P.Agrees Q σ t j := by
  simp only [Plan.views, Bool.and_eq_true, decide_eq_true_eq] at views
  obtain ⟨⟨⟨reshape, exchanges⟩, top⟩, bottom⟩ := views
  simp only [Plan.arithmetic, Plan.claims, List.all_cons, List.all_nil, Bool.and_true,
    Bool.and_eq_true] at arith
  obtain ⟨c₁, c₂, c₃, c₄, c₅, c₆, c₇, c₈, c₉, c₁₀, c₁₁, c₁₂⟩ := arith
  simp only [Plan.gates, Bool.and_eq_true] at gates
  obtain ⟨start, branch, upper, lower, answer⟩ := casts
  have one {s : Shape} {x : Ref Ω s} {e : Expr (P.extra ++ Γ) s}
      (h : P.machine.agrees ⟨s, x, [e]⟩ = true) : P.program.run σ x = e.eval σ :=
    P.machine.value_one h σ
  have lifted {s : Shape} (e : Expr Γ s) :
      (e.subst fun x => .input (skip P.extra x)).eval σ = e.eval (P.inputs σ) := by
    rw [Expr.eval_subst]
    rfl
  have shared : σ P.branch.flat.slot = Q.contraction (P.inputs σ) := by
    ext i k
    obtain ⟨⟨x, y⟩, rfl⟩ := finProdFinEquiv.surjective i
    have page := P.branch.page (P.term Q) P.machine P.start.slot exchanges c₂ c₃ σ branch k
    have first : σ P.start.slot = P.start.view.apply (P.program.run σ P.start.source) := start
    rw [first, reshape, KroneckerPencil.flat_to_lead (k := some r), one c₁] at page
    have page := page.trans (congrArg₂ (fun u v => u * KroneckerPencil.flatPage
      (P.inputs σ Q.operand : Matrix (Fin (p * q)) (Fin r) K) k * vᵀ)
        (lifted Q.left) (lifted Q.right))
    have page := page.trans (KroneckerPencil.flatPage_kron _ _ _ k).symm
    exact congrFun (congrFun page x) y
  refine ⟨(one c₄).trans shared, Port.reports gates.1.2 _, Port.reports gates.2 _, fun ok => ?_⟩
  obtain ⟨⟨w, inverse, contracts⟩, f, y, factors, substitutes⟩ := h ok
  have region (first : ℕ) {d : ℕ} (bound : first + d ≤ a + b) (i : Fin d) (k : Fin r) :
      rows first (Q.contraction (P.inputs σ)) i k =
        Q.target (P.inputs σ) ⟨first + i, by omega⟩ k := by
    have fit := Q.fit
    have inside : first + (i : ℕ) < m * n := by omega
    exact dite_eq_left inside
  have upper : σ P.upper.slot = upperRows (Q.target (P.inputs σ)) := by
    refine upper.trans ?_
    rw [one c₅, top]
    refine (congrArg _ shared).trans (Matrix.ext fun i k => ?_)
    exact (region 0 (show 0 + a ≤ a + b by omega) i k).trans
      (congrArg (Q.target (P.inputs σ) · k) (Fin.ext (Nat.zero_add _)))
  have lower : σ P.lower.slot = lowerRows (Q.target (P.inputs σ)) := by
    refine lower.trans ?_
    rw [one c₆, bottom]
    exact (congrArg _ shared).trans (Matrix.ext fun i k => region a le_rfl i k)
  have divided : Matrix.diagonal (fun i => P.inputs σ Q.diagonal i 0) *
      col (P.program.run σ P.answer.upper) j = col (upperRows (Q.target (P.inputs σ))) j := by
    have e : P.program.run σ P.answer.upper = w.matrix * upperRows (Q.target (P.inputs σ)) := by
      rw [← upper, ← inverse]
      exact one c₈
    have d (i : Fin a) : P.inputs σ Q.diagonal i 0 * w.entries i = 1 := by
      have := contracts i
      rwa [one c₇] at this
    rw [e, col_mul, ← Matrix.mul_assoc, Reciprocal.matrix, Matrix.diagonal_mul_diagonal]
    simp only [d, Matrix.diagonal_one, Matrix.one_mul]
  have solved : Q.block.eval (P.inputs σ) * col (P.program.run σ P.answer.lower) j =
      col (lowerRows (Q.target (P.inputs σ))) j := by
    have e := f.solve factors substitutes
    rw [one c₉, one c₁₀, lifted] at e
    rw [one c₁₁, ← lower]
    exact e
  have value : P.program.run σ P.solve.value = (stack (P.program.run σ P.answer.upper : Mat a r K)
      (P.program.run σ P.answer.lower : Mat b r K) : Mat (a + b) r K) := (one c₁₂).trans answer
  rw [value, Block.col_stack, Query.coefficient, Block.blocks_mul_stack, divided, solved,
    Matrix.zero_mul, Matrix.zero_mul, add_zero, zero_add, Block.col_upperRows,
    Block.col_lowerRows, Block.stack_rows]

end Plan

/-! ## Error transfer to the returned numbers -/

section Transfer

open WithLp
open ErrorBounds.Stability (MinSingular NormBounds op op_apply block_norm_le diagonal_stable
  gershgorin_stable)
open ErrorBounds.Composition (blockStability)
open ErrorBounds.TwoSided (forward_enclosure)

/-- The block of a row and its position in that block. -/
def side (i : Fin (a + b)) : Σ k : Bool, Fin (cond k b a) :=
  Fin.addCases (motive := fun _ => Σ k : Bool, Fin (cond k b a)) (fun i => ⟨false, i⟩)
    (fun i => ⟨true, i⟩) i

lemma side_upper (i : Fin a) : side (Fin.castAdd b i) = ⟨false, i⟩ := Fin.addCases_left i

lemma side_lower (i : Fin b) : side (Fin.natAdd a i) = ⟨true, i⟩ := Fin.addCases_right i

/-- The rows of both blocks as one sigma type, as `Matrix.blockDiagonal'` reads them. -/
def sides (a b : ℕ) : Fin (a + b) ≃ Σ k : Bool, Fin (cond k b a) where
  toFun := side
  invFun
    | ⟨false, i⟩ => Fin.castAdd b i
    | ⟨true, i⟩ => Fin.natAdd a i
  left_inv i := by
    refine Fin.addCases (fun i => ?_) (fun i => ?_) i
    · rw [side_upper]
    · rw [side_lower]
  right_inv := by
    rintro ⟨_ | _, i⟩
    · exact side_upper i
    · exact side_lower i

section Rename

variable {ι κ : Type} [Fintype ι] [Fintype κ] [DecidableEq ι] [DecidableEq κ]

/-- Renaming rows and columns renames the entries of the image. -/
lemma op_rename (A : Matrix κ κ ℝ) (e : ι ≃ κ) (z : EuclideanSpace ℝ ι) :
    ‖op (A.submatrix e e) z‖ = ‖op A (LinearIsometryEquiv.piLpCongrLeft 2 ℝ ℝ e z)‖ := by
  rw [← LinearIsometryEquiv.norm_map (LinearIsometryEquiv.piLpCongrLeft 2 ℝ ℝ e)]
  congr 1
  ext i
  simp [op_apply, ← e.sum_comp, LinearIsometryEquiv.piLpCongrLeft_apply,
    Equiv.piCongrLeft'_apply]

end Rename

/-- Both diagonal blocks, indexed as the rows in `sides`. -/
def parts (d : Fin a → ℝ) (t : Mat b b ℝ) :
    (k : Bool) → Matrix (Fin (cond k b a)) (Fin (cond k b a)) ℝ
  | false => Matrix.diagonal d
  | true => t

lemma sides_upper (i : Fin a) : sides a b (Fin.castAdd b i) = ⟨false, i⟩ := side_upper i

lemma sides_lower (i : Fin b) : sides a b (Fin.natAdd a i) = ⟨true, i⟩ := side_lower i

lemma blocks_parts (d : Fin a → ℝ) (t : Mat b b ℝ) :
    blocks (Matrix.diagonal d) 0 0 t =
      (Matrix.blockDiagonal' (parts d t)).submatrix (sides a b) (sides a b) := by
  ext i j
  refine Fin.addCases (fun i => ?_) (fun i => ?_) i <;>
    refine Fin.addCases (fun j => ?_) (fun j => ?_) j <;>
      simp only [blocks, Matrix.submatrix_apply, sides_upper, sides_lower,
        finSumFinEquiv_symm_apply_castAdd, finSumFinEquiv_symm_apply_natAdd,
        Matrix.fromBlocks_apply₁₁, Matrix.fromBlocks_apply₁₂, Matrix.fromBlocks_apply₂₁,
        Matrix.fromBlocks_apply₂₂]
  · exact (Matrix.blockDiagonal'_apply_eq (parts d t) false i j).symm
  · exact (Matrix.blockDiagonal'_apply_ne (parts d t) _ _ Bool.false_ne_true).symm
  · exact (Matrix.blockDiagonal'_apply_ne (parts d t) _ _ Bool.true_eq_false.mp).symm
  · exact (Matrix.blockDiagonal'_apply_eq (parts d t) true i j).symm

/-- Evidence read from the entries of both blocks: the least magnitude on the diagonal,
Gershgorin dominance of the stored block and an upper norm bound of each. -/
structure Evidence (d : Fin a → ℝ) (t : Mat b b ℝ) where
  least : ℝ
  dominance : ℝ
  upper : ℝ
  least_pos : 0 < least
  dominance_pos : 0 < dominance
  diagonal : ∀ i, least ≤ |d i|
  block : ∀ i, dominance + (∑ j ∈ Finset.univ.erase i, (|t i j| + |t j i|)) / 2 ≤ |t i i|
  diagonal_upper : ‖op (Matrix.diagonal d)‖ ≤ upper
  block_upper : ‖op t‖ ≤ upper

namespace Evidence

variable {d : Fin a → ℝ} {t : Mat b b ℝ}

/-- The smaller constant of the two blocks bounds the assembled coefficient from below. -/
lemma stable (h : Evidence d t) (z : EuclideanSpace ℝ (Fin (a + b))) :
    min h.least h.dominance * ‖z‖ ≤ ‖op (blocks (Matrix.diagonal d) 0 0 t) z‖ := by
  let S : (k : Bool) → MinSingular (op (parts d t k))
    | false => ⟨h.least, h.least_pos.le, diagonal_stable h.diagonal⟩
    | true => ⟨h.dominance, h.dominance_pos.le,
      gershgorin_stable (A := t) (w := fun _ => 1) (fun _ => one_pos) fun i => by
        simpa only [mul_one, Real.norm_eq_abs] using h.block i⟩
  have least : min h.least h.dominance ≤ (blockStability S).lower :=
    Finset.le_inf' Finset.univ_nonempty (fun k => (S k).lower) fun
      | false, _ => min_le_left _ _
      | true, _ => min_le_right _ _
  rw [blocks_parts, op_rename,
    ← LinearIsometryEquiv.norm_map (LinearIsometryEquiv.piLpCongrLeft 2 ℝ ℝ (sides a b)) z]
  exact (mul_le_mul_of_nonneg_right least (norm_nonneg _)).trans ((blockStability S).bound _)

/-- The larger norm of the two blocks bounds the assembled coefficient from above. -/
lemma norm_le (h : Evidence d t) : ‖op (blocks (Matrix.diagonal d) 0 0 t)‖ ≤ h.upper := by
  have nonneg := (norm_nonneg _).trans h.diagonal_upper
  refine ContinuousLinearMap.opNorm_le_bound _ nonneg fun z => ?_
  rw [blocks_parts, op_rename,
    ← LinearIsometryEquiv.norm_map (LinearIsometryEquiv.piLpCongrLeft 2 ℝ ℝ (sides a b)) z]
  exact ContinuousLinearMap.le_of_opNorm_le _ (block_norm_le nonneg fun
    | false => h.diagonal_upper
    | true => h.block_upper) _

end Evidence

/-- One column in the norm of the bounds. -/
def column (x : Mat c r ℝ) (j : Fin r) : EuclideanSpace ℝ (Fin c) := toLp 2 fun i => x i j

/-- Every returned column `z` against the original system. The exact solution exists and is
unique, and the residual of `z` encloses its distance from both sides. -/
def Query.Bounds (Q : Query Γ m n p q a b r) (ρ : Env (Val ℝ) Γ) : Prop :=
  ∀ (j : Fin r) (h : Evidence (fun i => ρ Q.diagonal i 0) (Q.block.eval ρ))
    (z : EuclideanSpace ℝ (Fin (a + b))) (lo hi : ℝ),
    ‖column (Q.target ρ) j - op (Q.coefficient ρ) z‖ ∈ Set.Icc lo hi →
      ∃ x, (∀ w, op (Q.coefficient ρ) w = column (Q.target ρ) j ↔ w = x) ∧
        ‖z - x‖ ∈ Set.Icc (lo / h.upper) (1 / min h.least h.dominance * hi)

/-- No kernel equation is assumed. The residual belongs to the original system, so evidence
for the contraction alone cannot supply it. -/
theorem Query.transfer (Q : Query Γ m n p q a b r) (ρ : Env (Val ℝ) Γ) : Q.Bounds ρ := by
  intro j h z lo hi residual
  have positive := lt_min h.least_pos h.dominance_pos
  have injective : Function.Injective (op (Q.coefficient ρ)) := fun v w same => by
    have bound := h.stable (v - w)
    have zero : op (Q.coefficient ρ) (v - w) = 0 := by rw [map_sub, same, sub_self]
    rw [← Query.coefficient, zero, norm_zero] at bound
    exact sub_eq_zero.mp (norm_le_zero_iff.mp (nonpos_of_mul_nonpos_right bound positive))
  obtain ⟨x, solves⟩ := (LinearMap.injective_iff_surjective
    (f := (op (Q.coefficient ρ)).toLinearMap)).mp injective (column (Q.target ρ) j)
  have solves : op (Q.coefficient ρ) x = column (Q.target ρ) j := solves
  refine ⟨x, fun w => ⟨fun e => injective (e.trans solves.symm), fun e => e ▸ solves⟩, ?_⟩
  exact forward_enclosure solves ⟨0, h.upper, le_rfl, norm_nonneg _, h.norm_le⟩
    ⟨_, positive.le, h.stable⟩ positive residual

/-- Agreement on a successful column and the transfer meet at the original system: the
program's exact value is the solution that the enclosure measures from. -/
theorem Plan.compose {Q : Query Γ m n p q a b r} {P : Plan Γ Ω m n p q a b r}
    {σ : Env (Val ℝ) (P.extra ++ Γ)} {t : Site → Fin r → ℕ} {j : Fin r} (agrees : P.Agrees Q σ t j)
    (ok : KroneckerPencil.code P.solve.wires.status (t · j) = 0)
    (h : Evidence (fun i => P.inputs σ Q.diagonal i 0) (Q.block.eval (P.inputs σ)))
    (z : EuclideanSpace ℝ (Fin (a + b))) {lo hi : ℝ}
    (residual : ‖column (Q.target (P.inputs σ)) j - op (Q.coefficient (P.inputs σ)) z‖ ∈
      Set.Icc lo hi) :
    ‖z - column (P.program.run σ P.solve.value) j‖ ∈
      Set.Icc (lo / h.upper) (1 / min h.least h.dominance * hi) := by
  obtain ⟨x, unique, bound⟩ := Q.transfer (P.inputs σ) j h z _ _ residual
  rwa [(unique (column (P.program.run σ P.solve.value) j)).mp]
  ext i
  exact congrFun (congrFun (agrees.2.2.2 ok) i) 0

/-- An exact shared contraction with full stability evidence does not bound the solve.
Here the shared register is returned without error and the solution is off by one. -/
theorem intermediate_alone :
    ¬ ∀ (d : Fin 1 → ℝ) (t : Mat 1 1 ℝ) (_ : Evidence d t)
      (shared returned exact solution : EuclideanSpace ℝ (Fin (1 + 1))),
      op (blocks (Matrix.diagonal d) 0 0 t) exact = shared → ‖returned - shared‖ = 0 →
        ‖solution - exact‖ = 0 := by
  intro h
  have one : ‖op (1 : Mat 1 1 ℝ)‖ ≤ 1 :=
    ContinuousLinearMap.opNorm_le_bound _ zero_le_one fun z => by
      rw [one_mul]
      refine le_of_eq (congrArg norm (PiLp.ext fun i => ?_))
      rw [op_apply, Fin.sum_univ_one, Fin.fin_one_eq_zero i, Matrix.one_apply_eq, one_mul]
  have e := h (fun _ => 1) 1 ⟨1, 1, 1, one_pos, one_pos, by simp, by simp, by simpa using one, one⟩
    0 0 0 (EuclideanSpace.single 0 1) (map_zero _) (by simp)
  simp at e

end Transfer

end Structax.IR.MixedTensorPlan
