module

public import Structax.ErrorBounds.Stability
public import Structax.ErrorBounds.TwoSided
public import Structax.IR.Woodbury
import all Structax.IR
import all Structax.IR.Kernel
import all Structax.IR.Woodbury

@[expose] public section

/-!
# Errors of a returned column of `D + U U*`

A positive diagonal base makes `A = D + U U*` coercive with the constant `min d`, whatever
`U` is. `Evidence` lists what a checker evaluates for one returned column: numbers read
from `d` and `U`, and an enclosure of the residual `b - A y` of the original system. No
number depends on an entry of `U U*`, on the small core system or on the program that
computed `y`. `certifies` then gives a unique solution and both sides of the two errors.

`of_query` states the same for the coefficient of a query in `Structax.IR.Woodbury` whose
two update factors are transposes of one another.

The residual of the core system is no substitute, as `core_residual_alone` shows.
-/

namespace Structax.ErrorBounds.WoodburyCertificate

open Matrix WithLp Stability TwoSided
open scoped InnerProduct

section Matrices

variable {𝕜 : Type*} [RCLike 𝕜] {n r : Type*} [Fintype n] [Fintype r]
variable [DecidableEq n] [DecidableEq r]

/-- The real diagonal base plus the Gram of the update factor. -/
noncomputable def update (d : n → ℝ) (U : Matrix n r 𝕜) : Matrix n n 𝕜 :=
  diagonal (fun i => (d i : 𝕜)) + U * Uᴴ

lemma op_gram (U : Matrix n r 𝕜) : op (U * Uᴴ) = op U ∘L (op U)† := by
  have adj : op Uᴴ = (op U)† := by
    refine (ContinuousLinearMap.eq_adjoint_iff _ _).mpr fun x y => ?_
    simp only [PiLp.inner_apply, RCLike.inner_apply, op_apply, conjTranspose_apply, map_sum,
      Finset.mul_sum, Finset.sum_mul, map_mul, RCLike.star_def, RCLike.conj_conj]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  rw [← adj]
  ext z i
  simp only [ContinuousLinearMap.comp_apply, op_apply, Matrix.mul_apply, Finset.sum_mul,
    Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring

lemma op_update (d : n → ℝ) (U : Matrix n r 𝕜) :
    op (update d U) = op (diagonal fun i => (d i : 𝕜)) + op U ∘L (op U)† := by
  rw [update, op_add, op_gram]

/-- The smallest diagonal entry is a coercivity constant of the updated matrix. -/
theorem update_coercive {d : n → ℝ} {α : ℝ} (hd : ∀ i, α ≤ d i) (U : Matrix n r 𝕜)
    (z : EuclideanSpace 𝕜 n) :
    α * ‖z‖ ^ 2 ≤ RCLike.re (inner 𝕜 z (op (update d U) z)) := by
  rw [op_update]
  exact lowrank_coercive (diagonal_coercive fun i => by rw [RCLike.ofReal_re]; exact hd i) _ z

theorem update_norm_le {d : n → ℝ} {δ v : ℝ} (hδ : 0 ≤ δ) (hd : ∀ i, |d i| ≤ δ)
    {U : Matrix n r 𝕜} (hU : ‖op U‖ ≤ v) : ‖op (update d U)‖ ≤ δ + v * v := by
  rw [op_update]
  refine lowrank_norm_le (norm_le_schur (r := δ) (c := δ) hδ hδ (fun i => ?_) (fun j => ?_)
    (sq δ).ge) hU
  · rw [Finset.sum_eq_single i (fun j _ hj => by rw [diagonal_apply_ne' _ hj, norm_zero])
      (by simp), diagonal_apply_eq, RCLike.norm_ofReal]
    exact hd i
  · rw [Finset.sum_eq_single j (fun i _ hi => by rw [diagonal_apply_ne _ hi, norm_zero])
      (by simp), diagonal_apply_eq, RCLike.norm_ofReal]
    exact hd j

/-- Coercivity makes the system solvable, so a forward error always refers to one solution. -/
theorem existsUnique_solution {A : Matrix n n 𝕜} {α : ℝ} (hα : 0 < α)
    (h : ∀ z, α * ‖z‖ ^ 2 ≤ RCLike.re (inner 𝕜 z (op A z))) (b : EuclideanSpace 𝕜 n) :
    ∃! x, op A x = b := by
  have inj : Function.Injective (op A) := fun x y e => by
    have hz := coercive_stable h (x - y)
    rw [map_sub, e, sub_self, norm_zero] at hz
    exact sub_eq_zero.mp (norm_le_zero_iff.mp (nonpos_of_mul_nonpos_right hz hα))
  have surj : Function.Surjective (op A) :=
    (LinearMap.injective_iff_surjective (f := (op A).toLinearMap)).mp inj
  exact (show Function.Bijective (op A) from ⟨inj, surj⟩).existsUnique b

/-- What a checker evaluates for one returned column. `diagonal` and `factor` bound the
norms of the base and of `U` from above. The last three pairs enclose the norms of the
original residual, the returned column and the right-hand side. -/
structure Evidence (d : n → ℝ) (U : Matrix n r 𝕜) (b y : EuclideanSpace 𝕜 n) where
  coercivity : ℝ
  diagonal : ℝ
  factor : ℝ
  residual : ℝ × ℝ
  answer : ℝ × ℝ
  rhs : ℝ × ℝ
  positive : 0 < coercivity
  least : ∀ i, coercivity ≤ d i
  greatest : ∀ i, |d i| ≤ diagonal
  factor_le : ‖op U‖ ≤ factor
  answer_nonneg : 0 ≤ answer.1
  residual_mem : ‖b - op (update d U) y‖ ∈ Set.Icc residual.1 residual.2
  answer_mem : ‖y‖ ∈ Set.Icc answer.1 answer.2
  rhs_mem : ‖b‖ ∈ Set.Icc rhs.1 rhs.2

variable {d : n → ℝ} {U : Matrix n r 𝕜} {b y : EuclideanSpace 𝕜 n}

/-- Both sides of the norm of the updated matrix, without an entry of `U U*`. -/
noncomputable def Evidence.norm [Nonempty n] (e : Evidence d U b y) :
    NormBounds (op (update d U)) where
  lower := e.coercivity
  upper := e.diagonal + e.factor * e.factor
  nonneg := e.positive.le
  lower_le := stable_le_norm (coercive_stable (update_coercive e.least U))
  le_upper := update_norm_le ((abs_nonneg _).trans (e.greatest (Classical.arbitrary n)))
    e.greatest e.factor_le

/-- The claims about one column of a system with the coefficient `A`. The backward error of
a column with `b = y = 0` is zero by definition, and its scale vanishes. -/
def Evidence.Certifies [Nonempty n] (e : Evidence d U b y)
    (A : EuclideanSpace 𝕜 n →L[𝕜] EuclideanSpace 𝕜 n) : Prop :=
  (∃! x, A x = b) ∧
  (∀ x, A x = b → ‖y - x‖ ∈
    Set.Icc (e.residual.1 / e.norm.upper) (1 / e.coercivity * e.residual.2)) ∧
  (0 < e.norm.lower * e.answer.1 + e.rhs.1 → backwardError A b y ∈
    Set.Icc (e.residual.1 / (e.norm.upper * e.answer.2 + e.rhs.2))
      (e.residual.2 / (e.norm.lower * e.answer.1 + e.rhs.1)))

/-- The evaluated numbers imply the claims for the original system. The upper forward side
is `ErrorBounds.forward_coercive`. -/
theorem certifies [Nonempty n] (e : Evidence d U b y) : e.Certifies (op (update d U)) :=
  ⟨existsUnique_solution e.positive (update_coercive e.least U) b,
    fun x hx => ⟨forward_lower hx e.norm e.residual_mem.1,
      (forward_coercive _ b y x hx e.positive (update_coercive e.least U)).trans
        (mul_le_mul_of_nonneg_left e.residual_mem.2 (one_div_pos.mpr e.positive).le)⟩,
    fun hD => backward_enclosure e.norm e.answer_nonneg e.residual_mem e.answer_mem e.rhs_mem hD⟩

end Matrices

/-! ## The residual of the core system -/

/-- The core residual `s - C z` of `C = 1 + u d⁻¹ u` and `s = u d⁻¹ b` cannot replace the
original one. With `d = 9`, `u = 3`, `b = 9` and `z = 0` the returned value is off by `1/2`,
while the core residual over `d` is only `1/3`. -/
theorem core_residual_alone :
    ¬ ∀ d u b z x : ℝ, 0 < d → (d + u * u) * x = b →
      |d⁻¹ * (b - u * z) - x| ≤ 1 / d * |u * (d⁻¹ * b) - (1 + u * (d⁻¹ * u)) * z| := by
  intro h
  have hz := h 9 3 9 0 (1 / 2) (by norm_num) (by norm_num)
  norm_num [abs_of_pos] at hz

/-! ## The coefficient of a query -/

section Query

open Structax.IR Structax.IR.Woodbury

variable {Γ : List Shape} {n r m : ℕ}

/-- One column of the right-hand side as a vector. -/
noncomputable def rhsColumn (q : Query Γ n r m) (ρ : Env (Val ℝ) Γ) (j : Fin m) :
    EuclideanSpace ℝ (Fin n) :=
  toLp 2 fun i => ρ q.rhs i j

/-- Over the reals a query with transposed update factors has the coefficient `D + U U*`. -/
theorem coefficient_eq (q : Query Γ n r m)
    (gram : q.right = .trans q.left ∨ q.left = .trans q.right) (ρ : Env (Val ℝ) Γ) :
    coefficient q ρ = update (Woodbury.diagonal q ρ) (q.left.eval ρ) := by
  have h : q.right.eval ρ = (q.left.eval ρ)ᴴ := by
    rw [conjTranspose_eq_transpose_of_trivial]
    obtain e | e := gram
    · rw [e]; rfl
    · rw [e]; rfl
  rw [coefficient, update, h]
  rfl

/-- The returned bits of one column and the original inputs of the query suffice. The exact
registers of the program and its kernel premises do not appear. -/
theorem of_query [NeZero n] (q : Query Γ n r m)
    (gram : q.right = .trans q.left ∨ q.left = .trans q.right) (ρ : Env (Val ℝ) Γ) (j : Fin m)
    (y : EuclideanSpace ℝ (Fin n))
    (e : Evidence (Woodbury.diagonal q ρ) (q.left.eval ρ) (rhsColumn q ρ j) y) :
    e.Certifies (op (coefficient q ρ)) := by
  rw [coefficient_eq q gram ρ]
  exact certifies e

end Query

end Structax.ErrorBounds.WoodburyCertificate
