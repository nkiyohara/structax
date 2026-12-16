module

public import Structax.ConditionNumber
public import Mathlib.Analysis.CStarAlgebra.Matrix
public import Mathlib.Analysis.InnerProductSpace.Adjoint
public import Mathlib.Analysis.InnerProductSpace.Positive
public import Mathlib.Analysis.Matrix.Order
public import Mathlib.Tactic

@[expose] public section

/-!
# Norm evidence, stability evidence and how structure propagates them

`NormBounds` encloses `‖A‖`. `MinSingular` and `Coercivity` bound how far `A` is from
being singular. They are separate types, because a lower bound on `‖A‖` says nothing about the
inverse: `norm_lower_alone` is a counterexample. Only the converse holds.

Each law below computes the evidence of a composite operator from that of its parts.
None evaluates an entry of the composite.
-/

namespace Structax.ErrorBounds.Stability

open scoped InnerProduct

section Operators

variable {𝕜 E F G : Type*} [RCLike 𝕜]
variable [NormedAddCommGroup E] [InnerProductSpace 𝕜 E]
variable [NormedAddCommGroup F] [InnerProductSpace 𝕜 F]
variable [NormedAddCommGroup G] [InnerProductSpace 𝕜 G]

/-- Both sides of the operator norm. The lower side belongs in the denominator of a
backward error and is never a premise about the inverse. -/
structure NormBounds (A : E →L[𝕜] F) where
  lower : ℝ
  upper : ℝ
  nonneg : 0 ≤ lower
  lower_le : lower ≤ ‖A‖
  le_upper : ‖A‖ ≤ upper

/-- A lower bound on the smallest singular value. -/
structure MinSingular (A : E →L[𝕜] F) where
  lower : ℝ
  nonneg : 0 ≤ lower
  bound : ∀ z, lower * ‖z‖ ≤ ‖A z‖

/-- `A ≽ lower • 1` for the Hermitian part of `A`. The number may be negative. -/
structure Coercivity (A : E →L[𝕜] E) where
  lower : ℝ
  bound : ∀ z, lower * ‖z‖ ^ 2 ≤ RCLike.re (inner 𝕜 z (A z))

lemma NormBounds.upper_nonneg {A : E →L[𝕜] F} (N : NormBounds A) : 0 ≤ N.upper :=
  (norm_nonneg A).trans N.le_upper

/-! ## From one kind of evidence to another -/

lemma le_of_form {α s t : ℝ} (ht : 0 ≤ t) (hs : 0 ≤ s) (h : α * t ^ 2 ≤ t * s) : α * t ≤ s := by
  obtain rfl | hp := ht.eq_or_lt
  · simpa using hs
  · exact le_of_mul_le_mul_left (by linarith [h, sq t, mul_comm α t, mul_left_comm t α t]) hp

theorem coercive_stable {A : E →L[𝕜] E} {α : ℝ}
    (h : ∀ z, α * ‖z‖ ^ 2 ≤ RCLike.re (inner 𝕜 z (A z))) (z : E) : α * ‖z‖ ≤ ‖A z‖ :=
  le_of_form (norm_nonneg _) (norm_nonneg _) ((h z).trans (re_inner_le_norm _ _))

theorem inverse_norm_le {A : E →L[𝕜] F} {σ : ℝ} (hσ : 0 < σ) (h : ∀ z, σ * ‖z‖ ≤ ‖A z‖)
    (B : F →L[𝕜] E) (hi : Function.RightInverse B A) : ‖B‖ ≤ 1 / σ := by
  refine B.opNorm_le_bound (by positivity) fun z => ?_
  rw [one_div, ← div_eq_inv_mul, le_div_iff₀ hσ, mul_comm]
  simpa only [hi z] using h (B z)

/-- A bound on the inverse is stability evidence. -/
theorem stable_of_inverse {A : E →L[𝕜] F} {N : ℝ} (hN : 0 < N) (B : F →L[𝕜] E)
    (hi : Function.LeftInverse B A) (hB : ‖B‖ ≤ N) (z : E) : 1 / N * ‖z‖ ≤ ‖A z‖ := by
  rw [one_div, ← div_eq_inv_mul, div_le_iff₀ hN, mul_comm]
  simpa only [hi z] using B.le_of_opNorm_le hB (A z)

/-- The upper norm bound of `A` is stability evidence for its inverse. -/
theorem inverse_stable {A : E →L[𝕜] F} {u : ℝ} (hu : 0 < u) (hA : ‖A‖ ≤ u) (B : F →L[𝕜] E)
    (hi : Function.RightInverse B A) (z : F) : 1 / u * ‖z‖ ≤ ‖B z‖ :=
  stable_of_inverse hu A hi hA z

/-- Stability bounds the norm from below. The converse fails. -/
theorem stable_le_norm [Nontrivial E] {A : E →L[𝕜] F} {σ : ℝ}
    (h : ∀ z, σ * ‖z‖ ≤ ‖A z‖) : σ ≤ ‖A‖ := by
  obtain ⟨z, hz⟩ := exists_ne (0 : E)
  exact le_of_mul_le_mul_right ((h z).trans (A.le_opNorm z)) (norm_pos_iff.mpr hz)

/-! ## Sums, low-rank updates and compositions -/

theorem add_coercive {A B : E →L[𝕜] E} {α β : ℝ}
    (hA : ∀ z, α * ‖z‖ ^ 2 ≤ RCLike.re (inner 𝕜 z (A z)))
    (hB : ∀ z, β * ‖z‖ ^ 2 ≤ RCLike.re (inner 𝕜 z (B z))) (z : E) :
    (α + β) * ‖z‖ ^ 2 ≤ RCLike.re (inner 𝕜 z ((A + B) z)) := by
  rw [add_apply, inner_add_right, map_add, add_mul]
  exact add_le_add (hA z) (hB z)

theorem gram_form [CompleteSpace E] [CompleteSpace F] (U : F →L[𝕜] E) (z : E) :
    RCLike.re (inner 𝕜 z ((U ∘L U†) z)) = ‖(U†) z‖ ^ 2 := by
  rw [ContinuousLinearMap.comp_apply, ← ContinuousLinearMap.adjoint_inner_left,
    inner_self_eq_norm_sq]

/-- `D ≽ α` implies `D + U U* ≽ α`, whatever `U` is. -/
theorem lowrank_coercive [CompleteSpace E] [CompleteSpace F] {D : E →L[𝕜] E} {α : ℝ}
    (hD : ∀ z, α * ‖z‖ ^ 2 ≤ RCLike.re (inner 𝕜 z (D z))) (U : F →L[𝕜] E) (z : E) :
    α * ‖z‖ ^ 2 ≤ RCLike.re (inner 𝕜 z ((D + U ∘L U†) z)) := by
  simpa only [add_zero] using add_coercive hD (B := U ∘L U†) (β := 0)
    (fun w => by rw [gram_form, zero_mul]; positivity) z

/-- Coercivity is needed. An indefinite operator with singular values one can become
singular after a low-rank update. -/
theorem lowrank_stable_alone :
    ¬ ∀ D U : ℝ →L[ℝ] ℝ, (∀ z, 1 * ‖z‖ ≤ ‖D z‖) →
      ∃ σ > 0, ∀ z, σ * ‖z‖ ≤ ‖(D + U ∘L U†) z‖ := by
  intro h
  obtain ⟨σ, hσ, bound⟩ := h (-.id ℝ ℝ) (.id ℝ ℝ) (by simp)
  have e : (ContinuousLinearMap.id ℝ ℝ)† = .id ℝ ℝ := star_one (ℝ →L[ℝ] ℝ)
  have hz := bound 1
  rw [e] at hz
  simp at hz
  linarith

theorem lowrank_norm_le [CompleteSpace E] [CompleteSpace F] {D : E →L[𝕜] E} {U : F →L[𝕜] E}
    {u v : ℝ} (hD : ‖D‖ ≤ u) (hU : ‖U‖ ≤ v) : ‖D + U ∘L U†‖ ≤ u + v * v := by
  refine (norm_add_le _ _).trans (add_le_add hD ((ContinuousLinearMap.opNorm_comp_le _ _).trans ?_))
  rw [LinearIsometryEquiv.norm_map]
  exact mul_le_mul hU hU (norm_nonneg _) ((norm_nonneg _).trans hU)

theorem comp_stable {A : F →L[𝕜] G} {B : E →L[𝕜] F} {σ τ : ℝ} (hσ : 0 ≤ σ)
    (hA : ∀ z, σ * ‖z‖ ≤ ‖A z‖) (hB : ∀ z, τ * ‖z‖ ≤ ‖B z‖) (z : E) :
    σ * τ * ‖z‖ ≤ ‖(A ∘L B) z‖ := by
  rw [mul_assoc]
  exact (mul_le_mul_of_nonneg_left (hB z) hσ).trans (hA (B z))

/-- A product keeps a lower norm bound only through the stability of its left factor. -/
theorem comp_norm_ge {A : F →L[𝕜] G} {B : E →L[𝕜] F} {σ m : ℝ} (hσ : 0 ≤ σ)
    (hA : ∀ z, σ * ‖z‖ ≤ ‖A z‖) (hB : m ≤ ‖B‖) : σ * m ≤ ‖A ∘L B‖ := by
  refine (mul_le_mul_of_nonneg_left hB hσ).trans ?_
  have h : ‖(σ : 𝕜) • B‖ ≤ ‖A ∘L B‖ := ContinuousLinearMap.opNorm_le_bound _ (norm_nonneg _)
    fun z => by
      rw [smul_apply, norm_smul, RCLike.norm_ofReal, abs_of_nonneg hσ]
      exact (hA (B z)).trans ((A ∘L B).le_opNorm z)
  rwa [norm_smul, RCLike.norm_ofReal, abs_of_nonneg hσ] at h

end Operators

/-! ## Matrices -/

section Matrices

open Matrix WithLp
open scoped Kronecker ComplexOrder

variable {𝕜 : Type*} [RCLike 𝕜]
variable {m n p q : Type*} [Fintype m] [Fintype n] [Fintype p] [Fintype q]
variable [DecidableEq m] [DecidableEq n] [DecidableEq p] [DecidableEq q]

/-- The operator whose norm is the induced 2-norm of a matrix. -/
noncomputable def op (A : Matrix m n 𝕜) : EuclideanSpace 𝕜 n →L[𝕜] EuclideanSpace 𝕜 m :=
  LinearMap.toContinuousLinearMap (toEuclideanLin A)

omit [DecidableEq m] in
lemma op_apply (A : Matrix m n 𝕜) (v : EuclideanSpace 𝕜 n) (i : m) :
    op A v i = ∑ j, A i j * v j := rfl

lemma op_square (A : Matrix n n 𝕜) : op A = toEuclideanCLM (n := n) (𝕜 := 𝕜) A := rfl

omit [DecidableEq m] in
lemma op_sub (A B : Matrix m n 𝕜) : op (A - B) = op A - op B := by
  simp only [op, map_sub]

omit [DecidableEq m] in
lemma op_add (A B : Matrix m n 𝕜) : op (A + B) = op A + op B := by
  simp only [op, map_add]

open scoped Matrix.Norms.L2Operator in
omit [DecidableEq m] in
theorem norm_op (A : Matrix m n 𝕜) : ‖op A‖ = ‖A‖ := rfl

/-! ### Leaves -/

omit [DecidableEq m] in
/-- The norm of a column bounds the operator norm from below. -/
theorem column_le_norm (A : Matrix m n 𝕜) (j : n) :
    ‖(toLp 2 fun i => A i j : EuclideanSpace 𝕜 m)‖ ≤ ‖op A‖ := by
  have h := (op A).le_opNorm (EuclideanSpace.single j 1)
  rw [PiLp.norm_single, norm_one, mul_one] at h
  refine le_of_eq_of_le (congrArg norm ?_) h
  ext i
  simp [op_apply, PiLp.single_apply]

omit [DecidableEq m] in
/-- The Schur test. The largest row and column sums bound the squared norm. -/
theorem norm_le_schur {A : Matrix m n 𝕜} {r c u : ℝ} (hu : 0 ≤ u) (hr : 0 ≤ r)
    (rows : ∀ i, ∑ j, ‖A i j‖ ≤ r) (cols : ∀ j, ∑ i, ‖A i j‖ ≤ c) (h : r * c ≤ u ^ 2) :
    ‖op A‖ ≤ u := by
  refine (op A).opNorm_le_bound hu fun z => ?_
  rw [← sq_le_sq₀ (norm_nonneg _) (by positivity), mul_pow]
  have entry (i : m) : ‖op A z i‖ ^ 2 ≤ r * ∑ j, ‖A i j‖ * ‖z j‖ ^ 2 := by
    have tri : ‖op A z i‖ ≤ ∑ j, ‖A i j‖ * ‖z j‖ := by
      rw [op_apply]
      exact (norm_sum_le _ _).trans_eq (Finset.sum_congr rfl fun j _ => norm_mul _ _)
    refine (pow_le_pow_left₀ (norm_nonneg _) tri 2).trans ?_
    refine (Finset.sum_sq_le_sum_mul_sum_of_sq_le_mul Finset.univ
      (f := fun j => ‖A i j‖) (g := fun j => ‖A i j‖ * ‖z j‖ ^ 2)
      (fun j _ => norm_nonneg _) (fun j _ => by positivity) (fun j _ => le_of_eq (by ring))).trans ?_
    exact mul_le_mul_of_nonneg_right (rows i) (Finset.sum_nonneg fun j _ => by positivity)
  calc ‖op A z‖ ^ 2 = ∑ i, ‖op A z i‖ ^ 2 := EuclideanSpace.norm_sq_eq _
    _ ≤ ∑ i, r * ∑ j, ‖A i j‖ * ‖z j‖ ^ 2 := Finset.sum_le_sum fun i _ => entry i
    _ = r * ∑ j, (∑ i, ‖A i j‖) * ‖z j‖ ^ 2 := by
      rw [← Finset.mul_sum, Finset.sum_comm]
      simp only [Finset.sum_mul]
    _ ≤ r * ∑ j, c * ‖z j‖ ^ 2 := mul_le_mul_of_nonneg_left
      (Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_right (cols j) (by positivity)) hr
    _ = r * c * ‖z‖ ^ 2 := by rw [← Finset.mul_sum, ← EuclideanSpace.norm_sq_eq, mul_assoc]
    _ ≤ u ^ 2 * ‖z‖ ^ 2 := mul_le_mul_of_nonneg_right h (by positivity)

omit [DecidableEq m] in
/-- The sum of squared entries bounds the squared norm. -/
theorem norm_le_frobenius {A : Matrix m n 𝕜} {u : ℝ} (hu : 0 ≤ u)
    (h : ∑ i, ∑ j, ‖A i j‖ ^ 2 ≤ u ^ 2) : ‖op A‖ ≤ u := by
  refine (op A).opNorm_le_bound hu fun z => ?_
  rw [← sq_le_sq₀ (norm_nonneg _) (by positivity), mul_pow]
  calc ‖op A z‖ ^ 2 = ∑ i, ‖op A z i‖ ^ 2 := EuclideanSpace.norm_sq_eq _
    _ ≤ ∑ i, (∑ j, ‖A i j‖ ^ 2) * ‖z‖ ^ 2 := Finset.sum_le_sum fun i _ => by
      rw [op_apply, EuclideanSpace.norm_sq_eq]
      refine (pow_le_pow_left₀ (norm_nonneg _) (norm_sum_le _ _) 2).trans ?_
      simp only [norm_mul]
      exact Finset.sum_mul_sq_le_sq_mul_sq _ _ _
    _ = (∑ i, ∑ j, ‖A i j‖ ^ 2) * ‖z‖ ^ 2 := by rw [Finset.sum_mul]
    _ ≤ u ^ 2 * ‖z‖ ^ 2 := mul_le_mul_of_nonneg_right h (by positivity)

/-! ### Gershgorin discs with positive weights -/

lemma weighted_young {x y s t : ℝ} (hs : 0 < s) (ht : 0 < t) :
    x * y ≤ (t / s * x ^ 2 + s / t * y ^ 2) / 2 := by
  have h : 0 ≤ (t * x - s * y) ^ 2 / (s * t) := by positivity
  have e : (t * x - s * y) ^ 2 / (s * t) = t / s * x ^ 2 + s / t * y ^ 2 - 2 * (x * y) := by
    field_simp
    ring
  linarith

/-- Off-diagonal entries move the form by at most half of the weighted sum of their row
and column. The factors `p` select the part of the diagonal that counts. -/
theorem gershgorin_form {A : Matrix n n 𝕜} {p : n → 𝕜} {w : n → ℝ} {α : ℝ}
    (hp : ∀ i, ‖p i‖ ≤ 1) (hw : ∀ i, 0 < w i)
    (h : ∀ i, α * w i + (∑ j ∈ Finset.univ.erase i, (‖A i j‖ + ‖A j i‖) * w j) / 2 ≤
      RCLike.re (star (p i) * A i i) * w i) (z : EuclideanSpace 𝕜 n) :
    α * ‖z‖ ^ 2 ≤ RCLike.re (inner 𝕜 (toLp 2 fun i => p i * z i : EuclideanSpace 𝕜 n) (op A z)) := by
  let off (i j : n) : ℝ := if j = i then 0 else ‖A i j‖
  let d (i : n) : ℝ := RCLike.re (star (p i) * A i i)
  have off_nonneg (i j) : 0 ≤ off i j := by unfold off; split <;> positivity
  have radius (i : n) : ∑ j ∈ Finset.univ.erase i, (‖A i j‖ + ‖A j i‖) * w j =
      ∑ j, (off i j + off j i) * w j := by
    rw [← Finset.sum_erase Finset.univ (f := fun j => (off i j + off j i) * w j) (a := i)
      (by simp [off])]
    refine Finset.sum_congr rfl fun j hj => ?_
    have hne := Finset.ne_of_mem_erase hj
    simp [off, hne, hne.symm]
  have entry (i j : n) : (if j = i then d i * ‖z i‖ ^ 2 else 0) -
      off i j * ((w j / w i * ‖z i‖ ^ 2 + w i / w j * ‖z j‖ ^ 2) / 2) ≤
      RCLike.re (A i j * z j * star (p i * z i)) := by
    by_cases e : j = i
    · subst e
      have : A j j * z j * star (p j * z j) = star (p j) * A j j * ((‖z j‖ ^ 2 : ℝ) : 𝕜) := by
        rw [star_mul']
        have hz : z j * star (z j) = ((‖z j‖ ^ 2 : ℝ) : 𝕜) := by
          rw [RCLike.star_def, RCLike.mul_conj]; push_cast; rfl
        rw [← hz]
        ring
      rw [this, RCLike.re_mul_ofReal]
      simp [off, d]
    · simp only [ite_eq_right e, off]
      have size : ‖A i j * z j * star (p i * z i)‖ ≤ ‖A i j‖ * (‖z i‖ * ‖z j‖) := by
        rw [norm_mul, norm_mul, norm_star, norm_mul]
        calc ‖A i j‖ * ‖z j‖ * (‖p i‖ * ‖z i‖) ≤ ‖A i j‖ * ‖z j‖ * (1 * ‖z i‖) := by
              gcongr; exact hp i
          _ = _ := by ring
      have young := mul_le_mul_of_nonneg_left
        (weighted_young (x := ‖z i‖) (y := ‖z j‖) (hw i) (hw j)) (norm_nonneg (A i j))
      have low := (abs_le.mp ((RCLike.abs_re_le_norm _).trans size)).1
      linarith
  have form : RCLike.re (inner 𝕜 (toLp 2 fun i => p i * z i : EuclideanSpace 𝕜 n) (op A z)) =
      ∑ i, ∑ j, RCLike.re (A i j * z j * star (p i * z i)) := by
    rw [PiLp.inner_apply, map_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [RCLike.inner_apply, op_apply, Finset.sum_mul, map_sum]
    rfl
  rw [form]
  refine le_trans ?_ (Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => entry i j)
  have swap : ∑ i, ∑ j, off i j * (w i / w j * ‖z j‖ ^ 2) =
      ∑ i, ∑ j, off j i * (w j / w i * ‖z i‖ ^ 2) := Finset.sum_comm
  have total : ∑ i, ∑ j, ((if j = i then d i * ‖z i‖ ^ 2 else 0) -
      off i j * ((w j / w i * ‖z i‖ ^ 2 + w i / w j * ‖z j‖ ^ 2) / 2)) =
      ∑ i, (d i - (∑ j, (off i j + off j i) * w j) / 2 / w i) * ‖z i‖ ^ 2 := by
    have split : ∑ i, ∑ j, off i j * ((w j / w i * ‖z i‖ ^ 2 + w i / w j * ‖z j‖ ^ 2) / 2) =
        ∑ i, ∑ j, (off i j + off j i) * (w j / w i * ‖z i‖ ^ 2) / 2 := by
      have l : ∑ i, ∑ j, off i j * ((w j / w i * ‖z i‖ ^ 2 + w i / w j * ‖z j‖ ^ 2) / 2) =
          (∑ i, ∑ j, off i j * (w j / w i * ‖z i‖ ^ 2) +
            ∑ i, ∑ j, off i j * (w i / w j * ‖z j‖ ^ 2)) / 2 := by
        simp only [← Finset.sum_add_distrib, Finset.sum_div]
        exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
      rw [l, swap]
      simp only [← Finset.sum_add_distrib, Finset.sum_div]
      exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
    simp only [Finset.sum_sub_distrib, split, sub_mul]
    congr 1
    · exact Finset.sum_congr rfl fun i _ => by simp
    · refine Finset.sum_congr rfl fun i _ => ?_
      simp only [Finset.sum_div, Finset.sum_mul]
      exact Finset.sum_congr rfl fun j _ => by ring
  rw [total, EuclideanSpace.norm_sq_eq, Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_right ?_ (by positivity)
  have hi := h i
  rw [radius] at hi
  rw [le_sub_iff_add_le, ← le_sub_iff_add_le', div_le_iff₀ (hw i)]
  linarith [show (d i - α) * w i = d i * w i - α * w i from sub_mul _ _ _]

/-- Weighted diagonal dominance of the Hermitian part gives coercivity. -/
theorem gershgorin_coercive {A : Matrix n n 𝕜} {w : n → ℝ} {α : ℝ} (hw : ∀ i, 0 < w i)
    (h : ∀ i, α * w i + (∑ j ∈ Finset.univ.erase i, (‖A i j‖ + ‖A j i‖) * w j) / 2 ≤
      RCLike.re (A i i) * w i) (z : EuclideanSpace 𝕜 n) :
    α * ‖z‖ ^ 2 ≤ RCLike.re (inner 𝕜 z (op A z)) := by
  simpa using gershgorin_form (p := fun _ => 1) (by simp) hw (by simpa using h) z

/-- The moduli of the diagonal suffice for the smallest singular value. No sign or
symmetry is required. -/
theorem gershgorin_stable {A : Matrix n n 𝕜} {w : n → ℝ} {σ : ℝ} (hw : ∀ i, 0 < w i)
    (h : ∀ i, σ * w i + (∑ j ∈ Finset.univ.erase i, (‖A i j‖ + ‖A j i‖) * w j) / 2 ≤
      ‖A i i‖ * w i) (z : EuclideanSpace 𝕜 n) : σ * ‖z‖ ≤ ‖op A z‖ := by
  let p (i : n) : 𝕜 := ((‖A i i‖⁻¹ : ℝ) : 𝕜) * A i i
  have hp (i : n) : ‖p i‖ ≤ 1 := by
    unfold p
    rw [norm_mul, RCLike.norm_ofReal, abs_of_nonneg (by positivity)]
    exact inv_mul_le_one
  have phase (i : n) : RCLike.re (star (p i) * A i i) = ‖A i i‖ := by
    have : star (p i) * A i i = ((‖A i i‖⁻¹ * ‖A i i‖ ^ 2 : ℝ) : 𝕜) := by
      unfold p
      rw [star_mul', RCLike.star_def, RCLike.conj_ofReal, mul_assoc, ← RCLike.star_def,
        RCLike.star_def, RCLike.conj_mul]
      push_cast
      rfl
    rw [this, RCLike.ofReal_re]
    by_cases hz : ‖A i i‖ = 0
    · simp [hz]
    · field_simp
  have short : ‖(toLp 2 fun i => p i * z i : EuclideanSpace 𝕜 n)‖ ≤ ‖z‖ := by
    rw [← sq_le_sq₀ (norm_nonneg _) (norm_nonneg _), EuclideanSpace.norm_sq_eq,
      EuclideanSpace.norm_sq_eq]
    refine Finset.sum_le_sum fun i _ => pow_le_pow_left₀ (norm_nonneg _) ?_ 2
    rw [norm_mul]
    exact mul_le_of_le_one_left (norm_nonneg _) (hp i)
  refine le_of_form (norm_nonneg _) (norm_nonneg _) ?_
  exact (gershgorin_form hp hw (by simpa only [phase] using h) z).trans
    ((re_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_right short (norm_nonneg _)))

theorem diagonal_coercive {d : n → 𝕜} {α : ℝ} (h : ∀ i, α ≤ RCLike.re (d i))
    (z : EuclideanSpace 𝕜 n) : α * ‖z‖ ^ 2 ≤ RCLike.re (inner 𝕜 z (op (diagonal d) z)) := by
  refine gershgorin_coercive (w := fun _ => 1) (by simp) (fun i => ?_) z
  rw [Finset.sum_eq_zero fun j hj => by
    simp [diagonal_apply_ne _ (Finset.ne_of_mem_erase hj), diagonal_apply_ne' _
      (Finset.ne_of_mem_erase hj)]]
  simpa using h i

theorem diagonal_stable {d : n → 𝕜} {σ : ℝ} (h : ∀ i, σ ≤ ‖d i‖)
    (z : EuclideanSpace 𝕜 n) : σ * ‖z‖ ≤ ‖op (diagonal d) z‖ := by
  refine gershgorin_stable (w := fun _ => 1) (by simp) (fun i => ?_) z
  rw [Finset.sum_eq_zero fun j hj => by
    simp [diagonal_apply_ne _ (Finset.ne_of_mem_erase hj), diagonal_apply_ne' _
      (Finset.ne_of_mem_erase hj)]]
  simpa using h i

/-- A norm can be large while the matrix is singular. Evidence of one kind never
replaces the other. -/
theorem norm_lower_alone :
    ¬ ∀ (d : Fin 2 → ℝ) (σ : ℝ), σ ≤ ‖op (diagonal d)‖ →
      ∀ z, σ * ‖z‖ ≤ ‖op (diagonal d) z‖ := by
  intro h
  have large : (1 : ℝ) ≤ ‖op (diagonal (![1, 0] : Fin 2 → ℝ))‖ := by
    refine le_trans ?_ (column_le_norm _ 0)
    rw [← sq_le_sq₀ zero_le_one (norm_nonneg _), EuclideanSpace.norm_sq_eq]
    simp [Fin.sum_univ_two]
  have hz := h _ 1 large (EuclideanSpace.single 1 1)
  have zero : op (diagonal (![1, 0] : Fin 2 → ℝ)) (EuclideanSpace.single 1 1) = 0 := by
    ext i
    rw [op_apply]
    fin_cases i <;> simp [PiLp.single_apply]
  rw [zero, norm_zero, PiLp.norm_single] at hz
  norm_num at hz

/-! ### Block diagonal matrices -/

section Block

variable {o : Type*} [Fintype o] [DecidableEq o] {r c : o → Type*}
variable [∀ k, Fintype (r k)] [∀ k, Fintype (c k)] [∀ k, DecidableEq (c k)]

/-- The part of a vector that belongs to one block. -/
noncomputable def slice (v : EuclideanSpace 𝕜 (Σ k, c k)) (k : o) : EuclideanSpace 𝕜 (c k) :=
  toLp 2 fun i => v ⟨k, i⟩

omit [DecidableEq o] [∀ k, DecidableEq (c k)] in
lemma norm_slices (v : EuclideanSpace 𝕜 (Σ k, c k)) : ‖v‖ ^ 2 = ∑ k, ‖slice v k‖ ^ 2 := by
  simp only [EuclideanSpace.norm_sq_eq, slice, Fintype.sum_sigma]

omit [DecidableEq o] [∀ k, DecidableEq (c k)] in
lemma inner_slices (v w : EuclideanSpace 𝕜 (Σ k, c k)) :
    inner 𝕜 v w = ∑ k, inner 𝕜 (slice v k) (slice w k) := by
  simp only [PiLp.inner_apply, slice, Fintype.sum_sigma]

lemma block_slice (A : ∀ k, Matrix (r k) (c k) 𝕜) (v : EuclideanSpace 𝕜 (Σ k, c k)) (k : o) :
    slice (op (blockDiagonal' A) v) k = op (A k) (slice v k) := by
  ext i
  simp only [slice, op_apply, Fintype.sum_sigma]
  rw [Finset.sum_eq_single k (fun l _ hl => Finset.sum_eq_zero fun j _ => by
    rw [blockDiagonal'_apply_ne _ _ _ hl.symm, zero_mul]) (by simp)]
  simp only [blockDiagonal'_apply_eq]

theorem block_norm_le {A : ∀ k, Matrix (r k) (c k) 𝕜} {u : ℝ} (hu : 0 ≤ u)
    (h : ∀ k, ‖op (A k)‖ ≤ u) : ‖op (blockDiagonal' A)‖ ≤ u := by
  refine (op (blockDiagonal' A)).opNorm_le_bound hu fun z => ?_
  rw [← sq_le_sq₀ (norm_nonneg _) (by positivity), mul_pow, norm_slices, norm_slices z,
    Finset.mul_sum]
  refine Finset.sum_le_sum fun k _ => ?_
  rw [block_slice, ← mul_pow]
  exact pow_le_pow_left₀ (norm_nonneg _) ((op (A k)).le_of_opNorm_le (h k) _) 2

/-- Every block attains its own norm inside the assembled matrix. -/
theorem block_norm_ge (A : ∀ k, Matrix (r k) (c k) 𝕜) (k : o) :
    ‖op (A k)‖ ≤ ‖op (blockDiagonal' A)‖ := by
  refine (op (A k)).opNorm_le_bound (norm_nonneg _) fun z => ?_
  let w : EuclideanSpace 𝕜 (Σ k, c k) :=
    toLp 2 fun s => (Pi.single k (ofLp z) : ∀ l, c l → 𝕜) s.1 s.2
  have hw : slice w k = z := by ext i; simp [slice, w]
  have size : ‖w‖ = ‖z‖ := by
    rw [← sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _), norm_slices,
      Finset.sum_eq_single k (fun l _ hl => ?_) (by simp), hw]
    have : slice w l = 0 := by ext i; simp [slice, w, Pi.single_eq_of_ne hl]
    simp [this]
  rw [← size]
  refine le_trans ?_ ((op (blockDiagonal' A)).le_opNorm w)
  rw [← sq_le_sq₀ (norm_nonneg _) (norm_nonneg _), norm_slices, ← hw, ← block_slice]
  exact Finset.single_le_sum (f := fun l => ‖slice (op (blockDiagonal' A) w) l‖ ^ 2)
    (fun l _ => by positivity) (Finset.mem_univ k)

theorem block_stable {A : ∀ k, Matrix (r k) (c k) 𝕜} {σ : ℝ} (hσ : 0 ≤ σ)
    (h : ∀ k z, σ * ‖z‖ ≤ ‖op (A k) z‖) (z : EuclideanSpace 𝕜 (Σ k, c k)) :
    σ * ‖z‖ ≤ ‖op (blockDiagonal' A) z‖ := by
  rw [← sq_le_sq₀ (by positivity) (norm_nonneg _), mul_pow, norm_slices z, norm_slices,
    Finset.mul_sum]
  refine Finset.sum_le_sum fun k _ => ?_
  rw [block_slice, ← mul_pow]
  exact pow_le_pow_left₀ (by positivity) (h k _) 2

theorem block_coercive {A : ∀ k, Matrix (c k) (c k) 𝕜} {α : ℝ}
    (h : ∀ k z, α * ‖z‖ ^ 2 ≤ RCLike.re (inner 𝕜 z (op (A k) z)))
    (z : EuclideanSpace 𝕜 (Σ k, c k)) :
    α * ‖z‖ ^ 2 ≤ RCLike.re (inner 𝕜 z (op (blockDiagonal' A) z)) := by
  rw [norm_slices, inner_slices, map_sum, Finset.mul_sum]
  exact Finset.sum_le_sum fun k _ => by rw [block_slice]; exact h k _

end Block

/-! ### Kronecker products and sums -/

/-- One row or one column of a vector indexed by pairs. -/
noncomputable def row (v : EuclideanSpace 𝕜 (n × q)) (i : n) : EuclideanSpace 𝕜 q :=
  toLp 2 fun j => v (i, j)

@[inherit_doc row]
noncomputable def col (v : EuclideanSpace 𝕜 (n × q)) (j : q) : EuclideanSpace 𝕜 n :=
  toLp 2 fun i => v (i, j)

omit [DecidableEq n] [DecidableEq q] in
lemma norm_rows (v : EuclideanSpace 𝕜 (n × q)) : ‖v‖ ^ 2 = ∑ i, ‖row v i‖ ^ 2 := by
  simp only [EuclideanSpace.norm_sq_eq, row, Fintype.sum_prod_type]

omit [DecidableEq n] [DecidableEq q] in
lemma norm_cols (v : EuclideanSpace 𝕜 (n × q)) : ‖v‖ ^ 2 = ∑ j, ‖col v j‖ ^ 2 := by
  simp only [EuclideanSpace.norm_sq_eq, col, Fintype.sum_prod_type_right]

omit [DecidableEq p] in
lemma row_right (B : Matrix p q 𝕜) (v : EuclideanSpace 𝕜 (n × q)) (i : n) :
    row (op ((1 : Matrix n n 𝕜) ⊗ₖ B) v) i = op B (row v i) := by
  ext j
  simp only [row, op_apply, Fintype.sum_prod_type, kronecker_apply, Matrix.one_apply, ite_mul, one_mul,
    zero_mul]
  rw [Finset.sum_eq_single i (fun l _ hl => by simp [hl.symm]) (by simp)]
  simp

omit [DecidableEq m] in
lemma col_left (A : Matrix m n 𝕜) (v : EuclideanSpace 𝕜 (n × q)) (j : q) :
    col (op (A ⊗ₖ (1 : Matrix q q 𝕜)) v) j = op A (col v j) := by
  ext i
  simp [col, op_apply, Fintype.sum_prod_type, Matrix.one_apply]

omit [DecidableEq m] in
lemma kron_split (A : Matrix m n 𝕜) (B : Matrix p q 𝕜) (v : EuclideanSpace 𝕜 (n × q)) :
    op (A ⊗ₖ B) v = op (A ⊗ₖ (1 : Matrix p p 𝕜)) (op ((1 : Matrix n n 𝕜) ⊗ₖ B) v) := by
  have e : A ⊗ₖ B = (A ⊗ₖ (1 : Matrix p p 𝕜)) * ((1 : Matrix n n 𝕜) ⊗ₖ B) := by
    rw [← mul_kronecker_mul, Matrix.mul_one, Matrix.one_mul]
  rw [e]
  exact congrArg (toLp 2) (mulVec_mulVec (ofLp v) _ _).symm

omit [DecidableEq m] in
lemma left_le {A : Matrix m n 𝕜} {u : ℝ} (hu : 0 ≤ u) (h : ‖op A‖ ≤ u)
    (v : EuclideanSpace 𝕜 (n × q)) : ‖op (A ⊗ₖ (1 : Matrix q q 𝕜)) v‖ ≤ u * ‖v‖ := by
  rw [← sq_le_sq₀ (norm_nonneg _) (by positivity), mul_pow, norm_cols, norm_cols v, Finset.mul_sum]
  refine Finset.sum_le_sum fun j _ => ?_
  rw [col_left, ← mul_pow]
  exact pow_le_pow_left₀ (norm_nonneg _) ((op A).le_of_opNorm_le h _) 2

omit [DecidableEq p] in
lemma right_le {B : Matrix p q 𝕜} {u : ℝ} (hu : 0 ≤ u) (h : ‖op B‖ ≤ u)
    (v : EuclideanSpace 𝕜 (n × q)) : ‖op ((1 : Matrix n n 𝕜) ⊗ₖ B) v‖ ≤ u * ‖v‖ := by
  rw [← sq_le_sq₀ (norm_nonneg _) (by positivity), mul_pow, norm_rows, norm_rows v, Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [row_right, ← mul_pow]
  exact pow_le_pow_left₀ (norm_nonneg _) ((op B).le_of_opNorm_le h _) 2

omit [DecidableEq m] in
lemma left_stable {A : Matrix m n 𝕜} {σ : ℝ} (hσ : 0 ≤ σ) (h : ∀ z, σ * ‖z‖ ≤ ‖op A z‖)
    (v : EuclideanSpace 𝕜 (n × q)) : σ * ‖v‖ ≤ ‖op (A ⊗ₖ (1 : Matrix q q 𝕜)) v‖ := by
  rw [← sq_le_sq₀ (by positivity) (norm_nonneg _), mul_pow, norm_cols, norm_cols (op _ _),
    Finset.mul_sum]
  refine Finset.sum_le_sum fun j _ => ?_
  rw [col_left, ← mul_pow]
  exact pow_le_pow_left₀ (by positivity) (h _) 2

omit [DecidableEq p] in
lemma right_stable {B : Matrix p q 𝕜} {σ : ℝ} (hσ : 0 ≤ σ) (h : ∀ z, σ * ‖z‖ ≤ ‖op B z‖)
    (v : EuclideanSpace 𝕜 (n × q)) : σ * ‖v‖ ≤ ‖op ((1 : Matrix n n 𝕜) ⊗ₖ B) v‖ := by
  rw [← sq_le_sq₀ (by positivity) (norm_nonneg _), mul_pow, norm_rows, norm_rows (op _ _),
    Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [row_right, ← mul_pow]
  exact pow_le_pow_left₀ (by positivity) (h _) 2

omit [DecidableEq m] in
/-- The smallest singular values multiply. -/
theorem kron_stable {A : Matrix m n 𝕜} {B : Matrix p q 𝕜} {σ τ : ℝ} (hσ : 0 ≤ σ) (hτ : 0 ≤ τ)
    (hA : ∀ z, σ * ‖z‖ ≤ ‖op A z‖) (hB : ∀ z, τ * ‖z‖ ≤ ‖op B z‖)
    (v : EuclideanSpace 𝕜 (n × q)) : σ * τ * ‖v‖ ≤ ‖op (A ⊗ₖ B) v‖ := by
  rw [kron_split, mul_assoc]
  exact (mul_le_mul_of_nonneg_left (right_stable hτ hB v) hσ).trans (left_stable hσ hA _)

/-- The vector whose entries are the products of the entries of two vectors. -/
noncomputable def tensor (x : EuclideanSpace 𝕜 n) (y : EuclideanSpace 𝕜 q) :
    EuclideanSpace 𝕜 (n × q) := toLp 2 fun s => x s.1 * y s.2

omit [DecidableEq n] [DecidableEq q] in
lemma norm_tensor (x : EuclideanSpace 𝕜 n) (y : EuclideanSpace 𝕜 q) :
    ‖tensor x y‖ = ‖x‖ * ‖y‖ := by
  rw [← sq_eq_sq₀ (norm_nonneg _) (by positivity), mul_pow]
  simp only [tensor, EuclideanSpace.norm_sq_eq, Fintype.sum_prod_type, norm_mul, mul_pow,
    Finset.sum_mul_sum]

omit [DecidableEq m] in
/-- The induced 2-norm of a Kronecker product is the product of the norms. -/
theorem kron_norm (A : Matrix m n 𝕜) (B : Matrix p q 𝕜) : ‖op (A ⊗ₖ B)‖ = ‖op A‖ * ‖op B‖ := by
  have upper : ‖op (A ⊗ₖ B)‖ ≤ ‖op A‖ * ‖op B‖ := by
    refine ContinuousLinearMap.opNorm_le_bound _ (by positivity) fun v => ?_
    rw [kron_split, mul_assoc]
    exact (left_le (norm_nonneg _) le_rfl _).trans
      (mul_le_mul_of_nonneg_left (right_le (norm_nonneg _) le_rfl v) (norm_nonneg _))
  refine le_antisymm upper ?_
  have image (x y) : op (A ⊗ₖ B) (tensor x y) = tensor (op A x) (op B y) := by
    ext ⟨i, j⟩
    simp only [tensor, op_apply, Fintype.sum_prod_type, kronecker_apply, Finset.sum_mul_sum]
    exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun l _ => by ring
  have split (x y) : ‖op A x‖ * ‖op B y‖ ≤ ‖op (A ⊗ₖ B)‖ * (‖x‖ * ‖y‖) := by
    rw [← norm_tensor, ← norm_tensor, ← image]
    exact ContinuousLinearMap.le_opNorm _ _
  have first (y) : ‖op A‖ * ‖op B y‖ ≤ ‖op (A ⊗ₖ B)‖ * ‖y‖ := by
    have h : ‖((‖op B y‖ : ℝ) : 𝕜) • op A‖ ≤ ‖op (A ⊗ₖ B)‖ * ‖y‖ :=
      ContinuousLinearMap.opNorm_le_bound _ (by positivity) fun x => by
        rw [smul_apply, norm_smul, RCLike.norm_ofReal, abs_of_nonneg (norm_nonneg _)]
        linarith [split x y]
    rw [norm_smul, RCLike.norm_ofReal, abs_of_nonneg (norm_nonneg _)] at h
    linarith
  have h : ‖((‖op A‖ : ℝ) : 𝕜) • op B‖ ≤ ‖op (A ⊗ₖ B)‖ :=
    ContinuousLinearMap.opNorm_le_bound _ (norm_nonneg _) fun y => by
      rw [smul_apply, norm_smul, RCLike.norm_ofReal, abs_of_nonneg (norm_nonneg _)]
      exact first y
  rwa [norm_smul, RCLike.norm_ofReal, abs_of_nonneg (norm_nonneg _)] at h

open scoped Matrix.Norms.L2Operator in
/-- The norm hypothesis of `ConditionNumber.cond_kronecker_mul` holds for the induced
2-norm, so condition numbers of Kronecker products multiply. -/
theorem kron_condition (A Ainv : Matrix n n 𝕜) (B Binv : Matrix q q 𝕜) :
    ConditionNumber.condition norm (A ⊗ₖ B) (Ainv ⊗ₖ Binv) =
      ConditionNumber.condition norm A Ainv * ConditionNumber.condition norm B Binv :=
  ConditionNumber.cond_kronecker_mul norm norm norm _ kron_norm A Ainv B Binv

/-- The coercivity constants add, including negative ones. For Hermitian terms these
are lower bounds on the smallest eigenvalues. -/
theorem kron_sum_coercive {A : Matrix n n 𝕜} {B : Matrix q q 𝕜} {α β : ℝ}
    (hA : ∀ z, α * ‖z‖ ^ 2 ≤ RCLike.re (inner 𝕜 z (op A z)))
    (hB : ∀ z, β * ‖z‖ ^ 2 ≤ RCLike.re (inner 𝕜 z (op B z))) (v : EuclideanSpace 𝕜 (n × q)) :
    (α + β) * ‖v‖ ^ 2 ≤
      RCLike.re (inner 𝕜 v (op (A ⊗ₖ (1 : Matrix q q 𝕜) + (1 : Matrix n n 𝕜) ⊗ₖ B) v)) := by
  rw [op_add]
  refine add_coercive (fun v => ?_) (fun v => ?_) v
  · have e (w : EuclideanSpace 𝕜 (n × q)) : inner 𝕜 v w = ∑ j, inner 𝕜 (col v j) (col w j) := by
      simp only [PiLp.inner_apply, col, Fintype.sum_prod_type_right]
    rw [e, norm_cols, map_sum, Finset.mul_sum]
    exact Finset.sum_le_sum fun j _ => by rw [col_left]; exact hA _
  · have e (w : EuclideanSpace 𝕜 (n × q)) : inner 𝕜 v w = ∑ i, inner 𝕜 (row v i) (row w i) := by
      simp only [PiLp.inner_apply, row, Fintype.sum_prod_type]
    rw [e, norm_rows, map_sum, Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => by rw [row_right]; exact hB _

theorem kron_sum_norm_le {A : Matrix n n 𝕜} {B : Matrix q q 𝕜} {u v : ℝ} (hA : ‖op A‖ ≤ u)
    (hB : ‖op B‖ ≤ v) : ‖op (A ⊗ₖ (1 : Matrix q q 𝕜) + (1 : Matrix n n 𝕜) ⊗ₖ B)‖ ≤ u + v := by
  have hu := (norm_nonneg _).trans hA
  have hv := (norm_nonneg _).trans hB
  rw [op_add]
  exact (norm_add_le _ _).trans (add_le_add
    (ContinuousLinearMap.opNorm_le_bound _ hu (left_le hu hA))
    (ContinuousLinearMap.opNorm_le_bound _ hv (right_le hv hB)))

/-! ### The Loewner order -/

/-- For a Hermitian matrix the form bound is the order relation `A ≽ α • 1`. -/
theorem coercive_iff_posSemidef {A : Matrix n n 𝕜} (hA : A.IsHermitian) {α : ℝ} :
    (∀ z, α * ‖z‖ ^ 2 ≤ RCLike.re (inner 𝕜 z (op A z))) ↔
      (A - (α : 𝕜) • (1 : Matrix n n 𝕜)).PosSemidef := by
  have shifted (z : EuclideanSpace 𝕜 n) :
      RCLike.re (inner 𝕜 z (op (A - (α : 𝕜) • (1 : Matrix n n 𝕜)) z)) =
        RCLike.re (inner 𝕜 z (op A z)) - α * ‖z‖ ^ 2 := by
    have e : op (A - (α : 𝕜) • (1 : Matrix n n 𝕜)) z = op A z - (α : 𝕜) • z := by
      ext i
      simp [op_apply, sub_mul, Matrix.one_apply]
    rw [e, inner_sub_right, inner_smul_right, map_sub, RCLike.re_ofReal_mul,
      inner_self_eq_norm_sq]
  have herm : (A - (α : 𝕜) • (1 : Matrix n n 𝕜)).IsHermitian :=
    hA.sub (by simp [IsHermitian, conjTranspose_smul])
  rw [← isPositive_toEuclideanLin_iff]
  constructor
  · intro h
    refine ⟨isSymmetric_toEuclideanLin_iff.mpr herm, fun z => ?_⟩
    rw [inner_re_symm]
    exact (sub_nonneg.mpr (h z)).trans_eq (shifted z).symm
  · intro h z
    have hz := h.2 z
    rw [inner_re_symm] at hz
    exact sub_nonneg.mp (hz.trans_eq (shifted z))

/-- Coercivity constants of Hermitian matrices multiply in a Kronecker product. -/
theorem kron_coercive {A : Matrix n n 𝕜} {B : Matrix q q 𝕜} (hA : A.IsHermitian)
    (hB : B.IsHermitian) {α β : ℝ} (ha : 0 ≤ α) (hb : 0 ≤ β)
    (cA : ∀ z, α * ‖z‖ ^ 2 ≤ RCLike.re (inner 𝕜 z (op A z)))
    (cB : ∀ z, β * ‖z‖ ^ 2 ≤ RCLike.re (inner 𝕜 z (op B z))) (v : EuclideanSpace 𝕜 (n × q)) :
    α * β * ‖v‖ ^ 2 ≤ RCLike.re (inner 𝕜 v (op (A ⊗ₖ B) v)) := by
  have hK : (A ⊗ₖ B).IsHermitian := by rw [IsHermitian, conjTranspose_kronecker, hA.eq, hB.eq]
  refine (coercive_iff_posSemidef hK).mpr ?_ v
  have pB : B.PosSemidef := by
    simpa using (coercive_iff_posSemidef hB (α := 0)).mp
      fun z => le_trans (by rw [zero_mul]; positivity) (cB z)
  have sA := (coercive_iff_posSemidef hA).mp cA
  have sB := (coercive_iff_posSemidef hB).mp cB
  have e : A ⊗ₖ B - ((α * β : ℝ) : 𝕜) • (1 : Matrix (n × q) (n × q) 𝕜) =
      (A - (α : 𝕜) • (1 : Matrix n n 𝕜)) ⊗ₖ B +
        (α : 𝕜) • ((1 : Matrix n n 𝕜) ⊗ₖ (B - (β : 𝕜) • (1 : Matrix q q 𝕜))) := by
    ext ⟨i, j⟩ ⟨k, l⟩
    simp only [Matrix.sub_apply, Matrix.add_apply, Matrix.smul_apply, kronecker_apply, Matrix.one_apply,
      Prod.mk.injEq, smul_eq_mul, RCLike.ofReal_mul]
    by_cases hi : i = k <;> by_cases hj : j = l <;> simp [hi, hj] <;> ring
  rw [e]
  exact (sA.kronecker pB).add ((PosSemidef.one.kronecker sB).smul (by exact_mod_cast ha))

/-- The Hermitian premise is needed. A matrix can have coercivity one while the
form of its Kronecker square is negative. -/
theorem kron_coercive_alone :
    ¬ ∀ A : Matrix (Fin 2) (Fin 2) ℝ, (∀ z, 1 * ‖z‖ ^ 2 ≤ RCLike.re (inner ℝ z (op A z))) →
      ∀ v, 0 ≤ RCLike.re (inner ℝ v (op (A ⊗ₖ A) v)) := by
  intro h
  have hv := h !![1, -2; 2, 1] (fun z => by
    refine le_of_eq ?_
    simp only [EuclideanSpace.norm_sq_eq, PiLp.inner_apply, op_apply, Fin.sum_univ_two]
    simp
    ring) (toLp 2 fun s => if s = (0, 0) then 1 else if s = (1, 1) then -1 else 0)
  simp [PiLp.inner_apply, op_apply, Fintype.sum_prod_type, Fin.sum_univ_two] at hv
  norm_num at hv

end Matrices

end Structax.ErrorBounds.Stability
