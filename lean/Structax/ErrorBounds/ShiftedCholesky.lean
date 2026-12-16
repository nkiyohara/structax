module

public import Structax.ErrorBounds.Dyadic
public import Mathlib.Tactic

@[expose] public section

/-!
# Errors of a definite solve from a shifted Cholesky factor

Let `A` be Hermitian and let every absolute row sum of `A - σ - L Lᴴ` be at most `ρ`. Then
`A ≽ (σ - ρ) • 1`, since `L Lᴴ` is positive semidefinite for every `L`. Nothing is assumed
about the factor, so a rounded or failed factorization can only make `ρ` larger. With
`σ - ρ > 0` the system has one solution for each right-hand side, and the residual of the
original system bounds the error of any returned column.

`ErrorBounds.Dyadic` checks such a row sum on the bits of one triangle. `stored_eq` and
`dense_eq` extend it to the matrix that a query stores, with both of its triangles.
`certifies` and `dense_certifies` collect what the checks of one call imply for a column.
-/

namespace Structax.ErrorBounds.ShiftedCholesky

open Structax.ErrorBounds.Dyadic Stability TwoSided Matrix WithLp
open scoped ComplexOrder

/-! ## Hermitian matrices -/

section Matrices

variable {𝕜 m n : Type*} [RCLike 𝕜] [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]
variable {A : Matrix n n 𝕜} {L : Matrix n m 𝕜} {σ ρ : ℝ}

/-- The largest absolute row sum of a Hermitian matrix bounds its 2-norm. -/
theorem hermitian_norm_le (hA : A.IsHermitian) (hρ : 0 ≤ ρ) (h : ∀ i, ∑ j, ‖A i j‖ ≤ ρ) :
    ‖op A‖ ≤ ρ := by
  refine norm_le_schur hρ hρ h (fun j => ?_) (sq ρ).ge
  refine le_of_eq_of_le (Finset.sum_congr rfl fun i _ => ?_) (h j)
  rw [← hA.apply i j, norm_star]

/-- The order relation `A ≽ (σ - ρ) • 1` for any factor and either sign of `σ - ρ`. -/
theorem shifted_posSemidef (hA : A.IsHermitian) (hρ : 0 ≤ ρ)
    (h : ∀ i, ∑ j, ‖(A - (σ : 𝕜) • (1 : Matrix n n 𝕜) - L * Lᴴ) i j‖ ≤ ρ) :
    (A - ((σ - ρ : ℝ) : 𝕜) • (1 : Matrix n n 𝕜)).PosSemidef := by
  have shifted : (A - (σ : 𝕜) • (1 : Matrix n n 𝕜)).IsHermitian :=
    hA.sub (by simp [IsHermitian, conjTranspose_smul])
  exact (coercive_iff_posSemidef hA).mp (shifted_coercive (hermitian_norm_le
    (shifted.sub (isHermitian_mul_conjTranspose_self L)) hρ h))

/-- A known lower bound `c` on the eigenvalues of `L Lᴴ` adds to the shift. -/
theorem tightened_coercive {c : ℝ} (hL : (L * Lᴴ - (c : 𝕜) • (1 : Matrix n n 𝕜)).PosSemidef)
    (h : ‖op (A - (σ : 𝕜) • (1 : Matrix n n 𝕜) - L * Lᴴ)‖ ≤ ρ) (z : EuclideanSpace 𝕜 n) :
    (σ + c - ρ) * ‖z‖ ^ 2 ≤ RCLike.re (inner 𝕜 z (op A z)) := by
  have rest := shifted_coercive (A := A - L * Lᴴ) (L := (0 : Matrix n m 𝕜)) (σ := σ) (ρ := ρ)
    (by rw [Matrix.zero_mul, sub_zero, sub_right_comm]; exact h)
  have gram := (coercive_iff_posSemidef (isHermitian_mul_conjTranspose_self L)).mpr hL
  have total := add_coercive rest gram z
  rwa [← op_add, sub_add_cancel, ← add_sub_right_comm] at total

/-- A direction without positive energy rules out a positive margin for every factor, so a
singular or indefinite matrix has no certificate. -/
theorem margin_nonpos {z : EuclideanSpace 𝕜 n} (hz : z ≠ 0)
    (hA : RCLike.re (inner 𝕜 z (op A z)) ≤ 0)
    (h : ‖op (A - (σ : 𝕜) • (1 : Matrix n n 𝕜) - L * Lᴴ)‖ ≤ ρ) : σ - ρ ≤ 0 :=
  nonpos_of_mul_nonpos_left ((shifted_coercive h z).trans hA) (pow_pos (norm_pos_iff.mpr hz) 2)

/-- A coercive system has one solution for each right-hand side. -/
theorem solvable {α : ℝ} (hα : 0 < α)
    (h : ∀ z, α * ‖z‖ ^ 2 ≤ RCLike.re (inner 𝕜 z (op A z))) (b : EuclideanSpace 𝕜 n) :
    ∃! x, op A x = b := by
  have inj : Function.Injective (op A).toLinearMap := fun x y e => by
    have hz := coercive_stable h (x - y)
    rw [map_sub, show op A x = op A y from e, sub_self, norm_zero] at hz
    exact sub_eq_zero.mp (norm_le_zero_iff.mp (nonpos_of_mul_nonpos_right hz hα))
  exact (show Function.Bijective (op A).toLinearMap from
    ⟨inj, LinearMap.injective_iff_surjective.mp inj⟩).existsUnique b

/-- One positive margin serves every column, through `ErrorBounds.forward_coercive`. Each
column needs only the enclosure of its own residual. -/
theorem columns {u : ℝ} (hA : A.IsHermitian) (hρ : 0 ≤ ρ) (hσ : ρ < σ)
    (h : ∀ i, ∑ j, ‖(A - (σ : 𝕜) • (1 : Matrix n n 𝕜) - L * Lᴴ) i j‖ ≤ ρ) (hu : ‖op A‖ ≤ u)
    {ι : Type*} {B Y : ι → EuclideanSpace 𝕜 n} {lo hi : ι → ℝ}
    (hr : ∀ j, ‖B j - op A (Y j)‖ ∈ Set.Icc (lo j) (hi j)) (j : ι) :
    (∃! x, op A x = B j) ∧
      ∀ x, op A x = B j → ‖Y j - x‖ ∈ Set.Icc (lo j / u) (1 / (σ - ρ) * hi j) := by
  have pos := sub_pos.mpr hσ
  have form := (coercive_iff_posSemidef hA).mpr (shifted_posSemidef hA hρ h)
  exact ⟨solvable pos form (B j), fun x hx =>
    ⟨forward_lower hx ⟨0, u, le_rfl, norm_nonneg _, hu⟩ (hr j).1,
      (forward_coercive _ _ _ x hx pos form).trans
        (mul_le_mul_of_nonneg_left (hr j).2 (one_div_pos.mpr pos).le)⟩⟩

end Matrices

/-- The residual of the shifted system cannot replace the original one. With `a = 2`,
`σ = 1` and `b = 2` the value `y = 2` solves `(a - σ) y = b` and is off by one. -/
theorem shifted_residual_alone :
    ¬ ∀ a σ ρ b x y : ℝ, 0 < σ - ρ → σ - ρ ≤ a → a * x = b →
      |y - x| ≤ 1 / (σ - ρ) * |b - (a - σ) * y| := by
  intro h
  have := h 2 1 0 2 1 2 (by norm_num) (by norm_num) (by norm_num)
  norm_num at this

/-! ## The matrix that a query stores -/

/-- A matrix with stored bands on both sides. `low p j` is the entry of row `j + p` and
column `j`, and `up p i` that of row `i` and column `i + p`. The diagonal is `low 0`. -/
noncomputable def stored (f : Format) (n width : ℕ) (low up : ℕ → ℕ → ℕ) :
    Matrix (Fin n) (Fin n) ℝ := fun i j =>
  if (j : ℕ) ≤ i then if (i : ℕ) - j ≤ width then (f.value (low (i - j) j)).toReal else 0
  else if (j : ℕ) - i ≤ width then (f.value (up (j - i) i)).toReal else 0

/-- Both sides hold the same numbers. Two zeros of opposite sign decode to one number. -/
def mirrorCheck (f : Format) (n width : ℕ) (low up : ℕ → ℕ → ℕ) : Bool :=
  decide (∀ p < width, ∀ i < n, i + p + 1 < n → f.value (low (p + 1) i) = f.value (up (p + 1) i))

/-- A mirrored matrix is the symmetric one that the checks on the lower band describe. -/
theorem stored_eq {f : Format} {n width : ℕ} {low up : ℕ → ℕ → ℕ}
    (h : mirrorCheck f n width low up = true) :
    stored f n width low up = band f n width low := by
  ext i j
  unfold stored band symmetric
  by_cases lower : (j : ℕ) ≤ i
  · rw [ite_eq_left lower, ite_eq_left lower]
  · rw [ite_eq_right lower, ite_eq_right lower]
    by_cases hw : (j : ℕ) - i ≤ width
    · have e := of_decide_eq_true h ((j : ℕ) - i - 1) (by omega) i i.isLt (by omega)
      rw [show (j : ℕ) - i - 1 + 1 = j - i by omega] at e
      rw [ite_eq_left hw, ite_eq_left hw]
      exact (congrArg Number.toReal e).symm
    · rw [ite_eq_right hw, ite_eq_right hw]

/-- A dense array is a band matrix of the largest width. -/
theorem dense_eq (f : Format) (n : ℕ) (a : ℕ → ℕ → ℕ) :
    dense f n n a = stored f n (n - 1) (fun p j => a (j + p) j) fun p i => a i (i + p) := by
  ext i j
  unfold dense stored
  by_cases lower : (j : ℕ) ≤ i
  · rw [ite_eq_left lower, ite_eq_left (by omega)]
    simp only [Nat.add_sub_cancel' lower]
  · rw [ite_eq_right lower, ite_eq_left (by omega)]
    simp only [Nat.add_sub_cancel' (Nat.le_of_not_le lower)]

/-! ## The backward error of a column -/

/-- Claimed sides of the backward error, with the norms in its scale. `normLower` bounds the
matrix from below through the norm of its column `column`. -/
structure Scale where
  column : ℕ
  normLower : Number
  answerLower : Number
  answerUpper : Number
  rhsLower : Number
  rhsUpper : Number
  backwardLower : Number
  backwardUpper : Number

/-- The lower side divides by an upper scale and the upper side by a lower scale. The other
alternatives cover a zero scale and the trivial bounds zero and one. -/
def backwardCheck (f : Format) (n width : ℕ) (a : ℕ → ℕ → ℕ) (b y : ℕ → ℕ) (norm : Number)
    (w : Bounds) (s : Scale) : Bool :=
  let low := s.normLower * s.answerLower + s.rhsLower
  let high := norm * s.answerUpper + s.rhsUpper
  decide (s.column < n ∧ 0 ≤ s.normLower ∧
    s.normLower * s.normLower ≤
      row n width (fun p j _ => f.value (a p j) * f.value (a p j)) s.column ∧
    Encloses s.answerLower s.answerUpper (total (fun i => f.value (y i) * f.value (y i)) n) ∧
    Encloses s.rhsLower s.rhsUpper (total (fun i => f.value (b i) * f.value (b i)) n) ∧
    (s.backwardLower ≤ 0 ∨ 0 < high.man ∧ s.backwardLower * high ≤ w.residualLower) ∧
    ((w.residualUpper ≤ 0 ∧ 0 ≤ s.backwardUpper) ∨ (⟨1, 0⟩ : Number) ≤ s.backwardUpper ∨
      0 < low.man ∧ w.residualUpper ≤ s.backwardUpper * low))

lemma column_lower {f : Format} {n width : ℕ} {a : ℕ → ℕ → ℕ} {u : Number} (c : Fin n)
    (h : u * u ≤ row n width (fun p j _ => f.value (a p j) * f.value (a p j)) c) :
    u.toReal ≤ ‖op (band f n width a)‖ := by
  let v : EuclideanSpace ℝ (Fin n) := toLp 2 fun i => band f n width a i c
  refine (abs_le_of_sq_le_sq' (?_ : u.toReal ^ 2 ≤ ‖v‖ ^ 2) (norm_nonneg v)).2.trans
    (column_le_norm (band f n width a) c)
  rw [Number.le_iff, Number.mul_toReal, ← sq, row_toReal c.isLt,
    ← Fin.sum_univ_eq_sum_range fun i => if i ≤ (c : ℕ) then
      if (c : ℕ) - i ≤ width then (f.value (a (c - i) i) * f.value (a (c - i) i)).toReal else 0
      else if i - (c : ℕ) ≤ width then
        (f.value (a (i - c) c) * f.value (a (i - c) c)).toReal else 0] at h
  refine h.trans (le_of_eq ?_)
  rw [EuclideanSpace.real_norm_sq_eq]
  refine Finset.sum_congr rfl fun i _ => ?_
  change _ = band f n width a i c ^ 2
  unfold band
  rw [symmetric_comm]
  unfold symmetric
  split_ifs <;> simp [sq]

lemma vector_mem {f : Format} {n : ℕ} {v : ℕ → ℕ} {lo hi : Number}
    (h : Encloses lo hi (total (fun i => f.value (v i) * f.value (v i)) n)) :
    ‖vector f n v‖ ∈ Set.Icc lo.toReal hi.toReal :=
  norm_mem (fun _ => le_rfl) (fun _ => le_rfl) h.2.2.1 h.2.2.2 h.2.1

theorem backward_sound {f : Format} {n width : ℕ} {a : ℕ → ℕ → ℕ} {b y : ℕ → ℕ} {norm : Number}
    {w : Bounds} {s : Scale} (hA : ‖op (band f n width a)‖ ≤ norm.toReal)
    (hr : ‖vector f n b - op (band f n width a) (vector f n y)‖ ∈
      Set.Icc w.residualLower.toReal w.residualUpper.toReal)
    (h : backwardCheck f n width a b y norm w s = true) :
    backwardError (op (band f n width a)) (vector f n b) (vector f n y) ∈
      Set.Icc s.backwardLower.toReal s.backwardUpper.toReal := by
  obtain ⟨hc, hn, column, answer, rhs, low, high⟩ := of_decide_eq_true h
  have hy := vector_mem answer
  have hb := vector_mem rhs
  have y0 := answer.1
  rw [Number.le_iff, Number.zero_toReal] at hn y0
  let N : NormBounds (op (band f n width a)) :=
    ⟨s.normLower.toReal, norm.toReal, hn, column_lower ⟨_, hc⟩ column, hA⟩
  have nonneg : 0 ≤ backwardError (op (band f n width a)) (vector f n b) (vector f n y) := by
    unfold backwardError
    positivity
  constructor
  · by_cases trivial : s.backwardLower.toReal ≤ 0
    · exact trivial.trans nonneg
    obtain low | ⟨pos, low⟩ := low
    · rw [Number.le_iff, Number.zero_toReal] at low
      exact absurd low trivial
    have pos := Number.toReal_pos pos
    rw [Number.le_iff, Number.mul_toReal] at low
    have claimed := not_le.mp trivial
    have size := low.trans hr.1
    unfold backwardError
    rw [le_div_iff₀ (((mul_pos claimed pos).trans_le size).trans_le residual_le_scale)]
    refine (mul_le_mul_of_nonneg_left ?_ claimed.le).trans size
    rw [Number.add_toReal, Number.mul_toReal]
    exact add_le_add (mul_le_mul hA hy.2 (norm_nonneg _) N.upper_nonneg) hb.2
  · obtain ⟨zero, hi⟩ | one | ⟨pos, high⟩ := high
    · rw [Number.le_iff, Number.zero_toReal] at zero hi
      unfold backwardError
      rw [le_antisymm (hr.2.trans zero) (norm_nonneg _), zero_div]
      exact hi
    · rw [Number.le_iff] at one
      refine backward_le_one.trans (le_of_eq_of_le ?_ one)
      simp [Number.toReal]
    · have pos := Number.toReal_pos pos
      rw [Number.le_iff, Number.mul_toReal] at high
      rw [Number.add_toReal, Number.mul_toReal] at pos high
      exact (backward_enclosure N y0 hr hy hb pos).2.trans ((div_le_iff₀ pos).mpr high)

/-! ## One call -/

/-- What one accepted column of `A x = b` establishes: a single solution, both sides of the
residual and of the error, and both sides of the least relative perturbation. -/
def Certified {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) (b y : EuclideanSpace ℝ (Fin n))
    (w : Bounds) (s : Scale) : Prop :=
  (∃! x, op A x = b) ∧ Guaranteed A b y w ∧
    backwardError (op A) b y ∈ Set.Icc s.backwardLower.toReal s.backwardUpper.toReal

/-- The first two checks read no right-hand side, so every column shares them. The last two
concern one column and the original matrix. -/
theorem certifies {f : Format} {n width : ℕ} {low up : ℕ → ℕ → ℕ} {l : ℕ → ℕ → Number}
    {σ δ norm : Number} (mirror : mirrorCheck f n width low up = true)
    (shift : defectCheck f n width low l σ δ = true) {b y : ℕ → ℕ} {w : Bounds} {s : Scale}
    (column : columnCheck f n width low b y norm (σ - δ) w = true)
    (scale : backwardCheck f n width low b y norm w s = true) :
    Certified (stored f n width low up) (vector f n b) (vector f n y) w s := by
  rw [stored_eq mirror]
  have bounds := band_sound shift column
  obtain ⟨-, rows, -, forward⟩ := of_decide_eq_true column
  obtain ⟨hn, hs, -⟩ := of_decide_eq_true forward
  have nonneg : (0 : Number) ≤ norm := by
    rw [Number.le_iff, Number.zero_toReal]
    exact (Number.toReal_pos hn).le
  exact ⟨solvable (Number.toReal_pos hs) (defect_coercive shift) _, bounds,
    backward_sound (symmetric_norm_le nonneg rows) bounds.1 scale⟩

/-- The same for a dense array, whose two triangles are compared. -/
theorem dense_certifies {f : Format} {n : ℕ} {a : ℕ → ℕ → ℕ} {l : ℕ → ℕ → Number}
    {σ δ norm : Number}
    (mirror : mirrorCheck f n (n - 1) (fun p j => a (j + p) j) (fun p i => a i (i + p)) = true)
    (shift : defectCheck f n (n - 1) (fun p j => a (j + p) j) l σ δ = true) {b y : ℕ → ℕ}
    {w : Bounds} {s : Scale}
    (column : columnCheck f n (n - 1) (fun p j => a (j + p) j) b y norm (σ - δ) w = true)
    (scale : backwardCheck f n (n - 1) (fun p j => a (j + p) j) b y norm w s = true) :
    Certified (dense f n n a) (vector f n b) (vector f n y) w s := by
  rw [dense_eq]
  exact certifies mirror shift column scale

end Structax.ErrorBounds.ShiftedCholesky
