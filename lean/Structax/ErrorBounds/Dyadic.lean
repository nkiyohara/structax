module

public import Structax.ErrorBounds.TwoSided
public import Mathlib.Tactic

@[expose] public section

/-!
# An exact checker on the bits of floating-point arrays

A finite binary floating-point number is `man * 2 ^ exp` with integers `man` and `exp`.
Sums, products and comparisons of such numbers are integer operations after a shift, so
no greatest common divisor is needed. Each check below is a Boolean function of bit
patterns and of a witness. A soundness theorem turns the value `true` into bounds on real
norms. The witness carries no trust: a wrong one makes the check fail.

A quotient of two such numbers usually has no such form. No check divides. A witness
proposes a bound on a quotient, and the check multiplies it by the denominator.
`truncated_reciprocal_alone` shows why a rounded reciprocal cannot replace this.
-/

namespace Structax.ErrorBounds.Dyadic

open Stability TwoSided Matrix WithLp
open scoped ComplexOrder
open Finset (range)

/-! ## Integers times powers of two -/

/-- `man * 2 ^ exp`. Different fields can denote the same number. -/
structure Number where
  man : ℤ
  exp : ℤ
deriving DecidableEq

namespace Number

noncomputable def toReal (x : Number) : ℝ := x.man * 2 ^ x.exp

/-- The multiple of `2 ^ e` that equals `x`, for an exponent `e` of at most `x.exp`. -/
def align (x : Number) (e : ℤ) : ℤ := x.man * ((2 ^ (x.exp - e).toNat : ℕ) : ℤ)

instance : Zero Number := ⟨⟨0, 0⟩⟩

instance : Neg Number := ⟨fun x => ⟨-x.man, x.exp⟩⟩

instance : Add Number := ⟨fun x y =>
  ⟨x.align (min x.exp y.exp) + y.align (min x.exp y.exp), min x.exp y.exp⟩⟩

instance : Sub Number := ⟨fun x y => x + -y⟩

instance : Mul Number := ⟨fun x y => ⟨x.man * y.man, x.exp + y.exp⟩⟩

protected def abs (x : Number) : Number := ⟨(x.man.natAbs : ℤ), x.exp⟩

instance : LE Number := ⟨fun x y => x.align (min x.exp y.exp) ≤ y.align (min x.exp y.exp)⟩

instance : DecidableLE Number := fun _ _ => Int.decLe _ _

lemma align_toReal (x : Number) {e : ℤ} (h : e ≤ x.exp) : (x.align e : ℝ) * 2 ^ e = x.toReal := by
  have shift : (2 : ℝ) ^ x.exp = 2 ^ (x.exp - e).toNat * 2 ^ e := by
    rw [← zpow_natCast, Int.toNat_of_nonneg (sub_nonneg.mpr h), ← zpow_add₀ two_ne_zero,
      sub_add_cancel]
  unfold align toReal
  rw [shift]
  push_cast
  ring

@[simp] lemma zero_toReal : (0 : Number).toReal = 0 := by
  change ((0 : ℤ) : ℝ) * 2 ^ (0 : ℤ) = 0
  simp

@[simp] lemma neg_toReal (x : Number) : (-x).toReal = -x.toReal := by
  change ((-x.man : ℤ) : ℝ) * 2 ^ x.exp = -(x.man * 2 ^ x.exp)
  push_cast
  ring

@[simp] lemma add_toReal (x y : Number) : (x + y).toReal = x.toReal + y.toReal := by
  rw [← x.align_toReal (min_le_left x.exp y.exp), ← y.align_toReal (min_le_right x.exp y.exp),
    ← add_mul, ← Int.cast_add]
  rfl

@[simp] lemma sub_toReal (x y : Number) : (x - y).toReal = x.toReal - y.toReal := by
  rw [sub_eq_add_neg, ← neg_toReal, ← add_toReal]
  rfl

@[simp] lemma mul_toReal (x y : Number) : (x * y).toReal = x.toReal * y.toReal := by
  change ((x.man * y.man : ℤ) : ℝ) * 2 ^ (x.exp + y.exp) =
    (x.man : ℝ) * 2 ^ x.exp * ((y.man : ℝ) * 2 ^ y.exp)
  rw [zpow_add₀ two_ne_zero]
  push_cast
  ring

@[simp] lemma abs_toReal (x : Number) : x.abs.toReal = |x.toReal| := by
  change (((x.man.natAbs : ℤ)) : ℝ) * 2 ^ x.exp = |(x.man : ℝ) * 2 ^ x.exp|
  rw [abs_mul, abs_of_pos (zpow_pos (two_pos : (0 : ℝ) < 2) x.exp), Int.natCast_natAbs, Int.cast_abs]

lemma le_iff (x y : Number) : x ≤ y ↔ x.toReal ≤ y.toReal := by
  rw [← x.align_toReal (min_le_left x.exp y.exp), ← y.align_toReal (min_le_right x.exp y.exp),
    mul_le_mul_iff_left₀ (zpow_pos two_pos _), Int.cast_le]
  rfl

lemma toReal_pos {x : Number} (h : 0 < x.man) : 0 < x.toReal :=
  mul_pos (Int.cast_pos.mpr h) (zpow_pos two_pos _)

lemma toReal_ne_zero {x : Number} (h : x.man ≠ 0) : x.toReal ≠ 0 :=
  mul_ne_zero (Int.cast_ne_zero.mpr h) (zpow_pos two_pos _).ne'

end Number

/-- The sum of `f 0` to `f (n - 1)`. -/
def total (f : ℕ → Number) : ℕ → Number
  | 0 => 0
  | n + 1 => total f n + f n

lemma total_toReal (f : ℕ → Number) (n : ℕ) :
    (total f n).toReal = ∑ i ∈ range n, (f i).toReal := by
  induction n with
  | zero => simp [total]
  | succ n h => rw [total, Number.add_toReal, h, Finset.sum_range_succ]

/-- A rounded reciprocal proves nothing. The quarter is below a third, and multiplying by
it in place of a division by three gives a false upper bound. -/
theorem truncated_reciprocal_alone :
    ¬ ∀ d v : Number, 0 < d.man → (v * d).toReal ≤ 1 → ∀ r : ℝ, 0 ≤ r →
      r / d.toReal ≤ r * v.toReal := by
  intro h
  have := h ⟨3, 0⟩ ⟨1, -2⟩ (by decide)
    (by rw [Number.mul_toReal]; norm_num [Number.toReal, _root_.zpow_neg]) 1 zero_le_one
  norm_num [Number.toReal, _root_.zpow_neg] at this

/-! ## Bit patterns -/

/-- A binary interchange format of IEEE 754, by the widths of its two unsigned fields. The
pattern is a sign bit, `exponent` bits of biased exponent and `fraction` bits. -/
structure Format where
  fraction : ℕ
  exponent : ℕ

def binary32 : Format := ⟨23, 8⟩

def binary64 : Format := ⟨52, 11⟩

namespace Format

variable (f : Format) (bits : ℕ)

def bias : ℤ := 2 ^ (f.exponent - 1) - 1

def significand : ℕ := bits % 2 ^ f.fraction

def biased : ℕ := bits / 2 ^ f.fraction % 2 ^ f.exponent

def negative : Prop := 2 ^ (f.fraction + f.exponent) ≤ bits

/-- The largest biased exponent encodes the infinities and every NaN. -/
def finite : Prop :=
  bits < 2 ^ (f.fraction + f.exponent + 1) ∧ f.biased bits + 1 ≠ 2 ^ f.exponent

instance : Decidable (f.negative bits) := Nat.decLe _ _

instance : Decidable (f.finite bits) := inferInstanceAs (Decidable (_ ∧ _))

/-- The value of a finite pattern. Both zeros have the value zero. -/
def value : Number :=
  let man : ℤ := f.significand bits + if f.biased bits = 0 then 0 else 2 ^ f.fraction
  ⟨if f.negative bits then -man else man, max 1 (f.biased bits : ℤ) - f.bias - f.fraction⟩

end Format

/-- The sign, the power of the unbiased exponent and the significand with its implicit one. -/
theorem decode_normal (f : Format) {bits : ℕ} (h : f.biased bits ≠ 0) :
    (f.value bits).toReal = (if f.negative bits then -1 else 1) *
      2 ^ ((f.biased bits : ℤ) - f.bias) * (1 + f.significand bits / 2 ^ f.fraction) := by
  have e : max 1 (f.biased bits : ℤ) = f.biased bits := max_eq_right (by omega)
  simp only [Format.value, Number.toReal, ite_eq_right h, e]
  rw [zpow_sub₀ two_ne_zero _ (f.fraction : ℤ), zpow_natCast]
  split <;> push_cast <;> field_simp <;> ring

/-- A biased exponent of zero has no implicit one and the exponent of the smallest normal
numbers. -/
theorem decode_subnormal (f : Format) {bits : ℕ} (h : f.biased bits = 0) :
    (f.value bits).toReal = (if f.negative bits then -1 else 1) *
      2 ^ (1 - f.bias) * (f.significand bits / 2 ^ f.fraction) := by
  simp only [Format.value, Number.toReal, h, ite_true, Nat.cast_zero, add_zero]
  rw [max_eq_left zero_le_one, zpow_sub₀ two_ne_zero _ (f.fraction : ℤ), zpow_natCast]
  split <;> push_cast <;> field_simp

/-! ## Residuals and solution errors -/

/-- Claimed sides of the residual norm and of the solution error. -/
structure Bounds where
  residualLower : Number
  residualUpper : Number
  forwardLower : Number
  forwardUpper : Number

/-- Two-sided errors of `y` as a solution of `A x = b`. The second part covers every
solution, so it needs no argument that one exists. -/
def Guaranteed {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) (b y : EuclideanSpace ℝ (Fin n))
    (w : Bounds) : Prop :=
  ‖b - op A y‖ ∈ Set.Icc w.residualLower.toReal w.residualUpper.toReal ∧
  ∀ x, op A x = b → ‖y - x‖ ∈ Set.Icc w.forwardLower.toReal w.forwardUpper.toReal

/-- `lo` and `hi` enclose the square root of `s`. -/
def Encloses (lo hi s : Number) : Prop := 0 ≤ lo ∧ 0 ≤ hi ∧ lo * lo ≤ s ∧ s ≤ hi * hi

instance (lo hi s : Number) : Decidable (Encloses lo hi s) := inferInstanceAs (Decidable (_ ∧ _))

lemma norm_mem {n : ℕ} {v : EuclideanSpace ℝ (Fin n)} {lo hi : Number} {r t : ℕ → Number}
    (hl : ∀ i : Fin n, |(r i).toReal| ≤ |v i|) (hu : ∀ i : Fin n, |v i| ≤ |(t i).toReal|)
    (low : lo * lo ≤ total (fun i => r i * r i) n)
    (high : total (fun i => t i * t i) n ≤ hi * hi) (h : 0 ≤ hi) :
    ‖v‖ ∈ Set.Icc lo.toReal hi.toReal := by
  rw [Number.le_iff, total_toReal, ← Fin.sum_univ_eq_sum_range fun i => ((r i * r i).toReal)] at low
  rw [Number.le_iff, total_toReal,
    ← Fin.sum_univ_eq_sum_range fun i => ((t i * t i).toReal)] at high
  simp only [Number.mul_toReal, ← sq] at low high
  rw [Number.le_iff, Number.zero_toReal] at h
  refine root_enclosure (norm_nonneg _) h ?_ ?_ <;> rw [EuclideanSpace.real_norm_sq_eq]
  · exact low.trans (Finset.sum_le_sum fun i _ => sq_le_sq.mpr (hl i))
  · exact (Finset.sum_le_sum fun i _ => sq_le_sq.mpr (hu i)).trans high

/-- A stored vector. -/
noncomputable def vector (f : Format) (n : ℕ) (v : ℕ → ℕ) : EuclideanSpace ℝ (Fin n) :=
  toLp 2 fun i => (f.value (v i)).toReal

/-- A stored matrix, by row and column. -/
noncomputable def dense (f : Format) (m n : ℕ) (a : ℕ → ℕ → ℕ) : Matrix (Fin m) (Fin n) ℝ :=
  fun i j => (f.value (a i j)).toReal

def residual (f : Format) (n : ℕ) (a : ℕ → ℕ → ℕ) (b y : ℕ → ℕ) (i : ℕ) : Number :=
  f.value (b i) - total (fun j => f.value (a i j) * f.value (y j)) n

def residualCheck (f : Format) (m n : ℕ) (a : ℕ → ℕ → ℕ) (b y : ℕ → ℕ) (lo hi : Number) : Bool :=
  decide ((∀ i < m, f.finite (b i) ∧ ∀ j < n, f.finite (a i j)) ∧ (∀ j < n, f.finite (y j)) ∧
    Encloses lo hi (total (fun i => residual f n a b y i * residual f n a b y i) m))

/-- A matrix of any shape. Nothing is said about a solution. -/
theorem residual_sound {f : Format} {m n : ℕ} {a : ℕ → ℕ → ℕ} {b y : ℕ → ℕ} {lo hi : Number}
    (h : residualCheck f m n a b y lo hi = true) :
    ‖vector f m b - op (dense f m n a) (vector f n y)‖ ∈ Set.Icc lo.toReal hi.toReal := by
  obtain ⟨-, -, -, h0, low, high⟩ := of_decide_eq_true h
  have e (i : Fin m) : (residual f n a b y i).toReal =
      (vector f m b - op (dense f m n a) (vector f n y)) i := by
    rw [PiLp.sub_apply, op_apply, residual, Number.sub_toReal, total_toReal,
      ← Fin.sum_univ_eq_sum_range fun j => ((f.value (a i j) * f.value (y j)).toReal)]
    simp only [Number.mul_toReal]
    rfl
  exact norm_mem (fun i => (congrArg _ (e i)).le) (fun i => (congrArg _ (e i)).ge) low high h0

/-- Both divisions of a forward bound, by an upper norm bound and by a stability bound. -/
def forwardCheck (w : Bounds) (norm stable : Number) : Bool :=
  decide (0 < norm.man ∧ 0 < stable.man ∧ w.forwardLower * norm ≤ w.residualLower ∧
    w.residualUpper ≤ w.forwardUpper * stable)

/-- Stability evidence from any source turns an enclosed residual into an enclosed error. -/
theorem forward_sound {𝕜 E F : Type*} [RCLike 𝕜] [NormedAddCommGroup E] [InnerProductSpace 𝕜 E]
    [NormedAddCommGroup F] [InnerProductSpace 𝕜 F] {A : E →L[𝕜] F} {b : F} {x y : E} {w : Bounds}
    {norm stable : Number} (hx : A x = b) (hA : ‖A‖ ≤ norm.toReal)
    (hS : ∀ z, stable.toReal * ‖z‖ ≤ ‖A z‖)
    (hr : ‖b - A y‖ ∈ Set.Icc w.residualLower.toReal w.residualUpper.toReal)
    (h : forwardCheck w norm stable = true) :
    ‖y - x‖ ∈ Set.Icc w.forwardLower.toReal w.forwardUpper.toReal := by
  obtain ⟨hn, hs, low, high⟩ := of_decide_eq_true h
  rw [Number.le_iff, Number.mul_toReal] at low high
  have pos := Number.toReal_pos hs
  obtain ⟨l, u⟩ := forward_enclosure hx ⟨0, _, le_rfl, norm_nonneg _, hA⟩ ⟨_, pos.le, hS⟩ pos hr
  refine ⟨((le_div_iff₀ (Number.toReal_pos hn)).mpr low).trans l, u.trans ?_⟩
  rwa [one_div, ← div_eq_inv_mul, div_le_iff₀ pos]

/-! ## Diagonal systems -/

/-- Each row has its own two-sided error, so no condition number enters. Multiplying by
`|d i|` replaces the division `|r i| / |d i|`. -/
def diagonalCheck (f : Format) (n : ℕ) (d b y : ℕ → ℕ) (lower upper : ℕ → Number)
    (w : Bounds) : Bool :=
  let r i := f.value (b i) - f.value (d i) * f.value (y i)
  decide ((∀ i < n, (f.finite (d i) ∧ f.finite (b i) ∧ f.finite (y i)) ∧ (f.value (d i)).man ≠ 0 ∧
      0 ≤ lower i ∧ lower i * (f.value (d i)).abs ≤ (r i).abs ∧
      (r i).abs ≤ upper i * (f.value (d i)).abs) ∧
    Encloses w.residualLower w.residualUpper (total (fun i => r i * r i) n) ∧
    0 ≤ w.forwardUpper ∧
    w.forwardLower * w.forwardLower ≤ total (fun i => lower i * lower i) n ∧
    total (fun i => upper i * upper i) n ≤ w.forwardUpper * w.forwardUpper)

theorem diagonal_sound {f : Format} {n : ℕ} {d b y : ℕ → ℕ} {lower upper : ℕ → Number}
    {w : Bounds} (h : diagonalCheck f n d b y lower upper w = true) :
    Guaranteed (diagonal fun i : Fin n => (f.value (d i)).toReal) (vector f n b) (vector f n y)
      w := by
  obtain ⟨rows, ⟨-, r0, rl, ru⟩, f0, fl, fu⟩ := of_decide_eq_true h
  have act (z : EuclideanSpace ℝ (Fin n)) (i : Fin n) :
      op (diagonal fun i : Fin n => (f.value (d i)).toReal) z i =
        (f.value (d i)).toReal * z i := by
    simp [op_apply, diagonal_apply]
  have e (i : Fin n) : (f.value (b i) - f.value (d i) * f.value (y i)).toReal =
      (vector f n b - op (diagonal fun i : Fin n => (f.value (d i)).toReal) (vector f n y)) i := by
    rw [PiLp.sub_apply, act, Number.sub_toReal, Number.mul_toReal]
    rfl
  refine ⟨norm_mem (fun i => (congrArg _ (e i)).le) (fun i => (congrArg _ (e i)).ge) rl ru r0,
    fun x hx => ?_⟩
  have row (i : Fin n) : (lower i).toReal ≤ |(vector f n y - x) i| ∧ 0 ≤ (lower i).toReal ∧
      |(vector f n y - x) i| ≤ (upper i).toReal := by
    obtain ⟨-, hd, l0, hl, hu⟩ := rows i i.isLt
    have size := abs_pos.mpr (Number.toReal_ne_zero hd)
    have split : |(f.value (b i) - f.value (d i) * f.value (y i)).toReal| =
        |(vector f n y - x) i| * |(f.value (d i)).toReal| := by
      rw [e, ← hx, PiLp.sub_apply, act, act, ← mul_sub, abs_mul, abs_sub_comm, mul_comm]
      rfl
    rw [Number.le_iff, Number.mul_toReal, Number.abs_toReal, Number.abs_toReal, split] at hl hu
    rw [Number.le_iff, Number.zero_toReal] at l0
    exact ⟨le_of_mul_le_mul_right hl size, l0, le_of_mul_le_mul_right hu size⟩
  exact norm_mem (fun i => (abs_of_nonneg (row i).2.1).trans_le (row i).1)
    (fun i => (row i).2.2.trans (le_abs_self _)) fl fu f0

/-! ## Symmetric band matrices

Lower band storage holds the entry of row `j + p` and column `j` at `(p, j)`. With a
bandwidth of `n - 1` it holds any symmetric matrix. -/

/-- The symmetric matrix of a lower band. -/
def symmetric (n width : ℕ) (s : ℕ → ℕ → ℝ) : Matrix (Fin n) (Fin n) ℝ := fun i j =>
  if (j : ℕ) ≤ i then if (i : ℕ) - j ≤ width then s (i - j) j else 0
  else if (j : ℕ) - i ≤ width then s (j - i) i else 0

/-- The lower triangular matrix of a lower band. -/
def triangular (n width : ℕ) (s : ℕ → ℕ → ℝ) : Matrix (Fin n) (Fin n) ℝ := fun i j =>
  if (j : ℕ) ≤ i ∧ (i : ℕ) - j ≤ width then s (i - j) j else 0

lemma symmetric_comm (n width : ℕ) (s : ℕ → ℕ → ℝ) (i j : Fin n) :
    symmetric n width s i j = symmetric n width s j i := by
  unfold symmetric
  obtain h | h | h := lt_trichotomy (i : ℕ) j
  · rw [ite_eq_right h.not_ge, ite_eq_left h.le]
  · rw [Fin.ext h]
  · rw [ite_eq_left h.le, ite_eq_right h.not_ge]

/-- The sum over row `i` of a term for each stored entry `(p, j)` and its column. It visits
the band only, so the cost does not depend on `n`. -/
def row (n width : ℕ) (g : ℕ → ℕ → ℕ → Number) (i : ℕ) : Number :=
  total (fun p => if p ≤ i then g p (i - p) (i - p) else 0) (width + 1) +
    total (fun p => if i + p + 1 < n then g (p + 1) i (i + p + 1) else 0) width

lemma sum_swap (a b : ℕ) (g : ℕ → ℝ) :
    ∑ p ∈ range a, (if p < b then g p else 0) = ∑ p ∈ range b, if p < a then g p else 0 := by
  rw [← Finset.sum_filter, ← Finset.sum_filter]
  refine Finset.sum_congr (Finset.ext fun p => ?_) fun _ _ => rfl
  simp only [Finset.mem_filter, Finset.mem_range, and_comm]

lemma row_toReal {n width i : ℕ} (hi : i < n) (g : ℕ → ℕ → ℕ → Number) :
    (row n width g i).toReal = ∑ c ∈ range n,
      if c ≤ i then if i - c ≤ width then (g (i - c) c c).toReal else 0
      else if c - i ≤ width then (g (c - i) i c).toReal else 0 := by
  rw [← Finset.sum_range_add_sum_Ico _ (Nat.succ_le_of_lt hi), Finset.sum_Ico_eq_sum_range, row,
    Number.add_toReal, total_toReal, total_toReal]
  congr 1
  · rw [← Finset.sum_range_reflect _ i.succ]
    trans ∑ p ∈ range (width + 1), if p < i + 1 then (g p (i - p) (i - p)).toReal else 0
    · refine Finset.sum_congr rfl fun p _ => ?_
      rw [apply_ite Number.toReal, Number.zero_toReal]
      simp only [Nat.lt_succ_iff]
    rw [sum_swap]
    refine Finset.sum_congr rfl fun p hp => ?_
    have hp := Finset.mem_range.mp hp
    rw [show i.succ - 1 - p = i - p by omega, ite_eq_left (by omega : i - p ≤ i),
      show i - (i - p) = p by omega]
    simp only [Nat.lt_succ_iff]
  · trans ∑ p ∈ range width, if p < n - (i + 1) then (g (p + 1) i (i + p + 1)).toReal else 0
    · refine Finset.sum_congr rfl fun p _ => ?_
      rw [apply_ite Number.toReal, Number.zero_toReal]
      exact if_congr (by omega) rfl rfl
    rw [sum_swap]
    refine Finset.sum_congr rfl fun p _ => ?_
    rw [ite_eq_right (by omega : ¬ i + 1 + p ≤ i), show i + 1 + p - i = p + 1 by omega,
      show i + 1 + p = i + p + 1 by omega]
    exact if_congr Nat.lt_iff_add_one_le rfl rfl

/-- The largest absolute row sum of a symmetric matrix bounds its 2-norm. -/
lemma symmetric_norm_le {n width : ℕ} {s : ℕ → ℕ → Number} {u : Number} (hu : 0 ≤ u)
    (h : ∀ i < n, row n width (fun p j _ => (s p j).abs) i ≤ u) :
    ‖op (symmetric n width fun p j => (s p j).toReal)‖ ≤ u.toReal := by
  rw [Number.le_iff, Number.zero_toReal] at hu
  have rows (i : Fin n) :
      ∑ j, ‖symmetric n width (fun p j => (s p j).toReal) i j‖ ≤ u.toReal := by
    refine le_of_eq_of_le ?_ ((Number.le_iff _ _).mp (h i i.isLt))
    rw [row_toReal i.isLt, ← Fin.sum_univ_eq_sum_range fun c =>
      if c ≤ (i : ℕ) then if (i : ℕ) - c ≤ width then ((s (i - c) c).abs).toReal else 0
      else if c - (i : ℕ) ≤ width then ((s (c - i) i).abs).toReal else 0]
    refine Finset.sum_congr rfl fun j _ => ?_
    unfold symmetric
    split_ifs <;> simp
  refine norm_le_schur hu hu rows (fun j => ?_) (sq _).ge
  simpa only [symmetric_comm n width _ j] using rows j

/-! ## Shifted Cholesky factors -/

/-- A shift, a Gram matrix and a small remainder. No property of the factor is used, so it
can come from a rounded factorization. -/
theorem shifted_coercive {𝕜 m n : Type*} [RCLike 𝕜] [Fintype m] [Fintype n] [DecidableEq m]
    [DecidableEq n] {A : Matrix n n 𝕜} {L : Matrix n m 𝕜} {σ ρ : ℝ}
    (h : ‖op (A - (σ : 𝕜) • (1 : Matrix n n 𝕜) - L * Lᴴ)‖ ≤ ρ) (z : EuclideanSpace 𝕜 n) :
    (σ - ρ) * ‖z‖ ^ 2 ≤ RCLike.re (inner 𝕜 z (op A z)) := by
  have gram (z : EuclideanSpace 𝕜 n) : 0 * ‖z‖ ^ 2 ≤ RCLike.re (inner 𝕜 z (op (L * Lᴴ) z)) :=
    (coercive_iff_posSemidef (isHermitian_mul_conjTranspose_self L)).mpr
      (by simpa using posSemidef_self_mul_conjTranspose L) z
  have shift (z : EuclideanSpace 𝕜 n) :
      σ * ‖z‖ ^ 2 ≤ RCLike.re (inner 𝕜 z (op ((σ : 𝕜) • (1 : Matrix n n 𝕜)) z)) := by
    have e : op ((σ : 𝕜) • (1 : Matrix n n 𝕜)) z = (σ : 𝕜) • z := by
      ext i
      simp [op_apply, Matrix.one_apply]
    rw [e, inner_smul_right, RCLike.re_ofReal_mul, inner_self_eq_norm_sq]
  have small {F : Matrix n n 𝕜} (hF : ‖op F‖ ≤ ρ) (z : EuclideanSpace 𝕜 n) :
      -ρ * ‖z‖ ^ 2 ≤ RCLike.re (inner 𝕜 z (op F z)) := by
    have size := (norm_inner_le_norm (𝕜 := 𝕜) z (op F z)).trans
      (mul_le_mul_of_nonneg_left ((op F).le_of_opNorm_le hF z) (norm_nonneg z))
    have low := (abs_le.mp ((RCLike.abs_re_le_norm _).trans size)).1
    linarith
  have split : A = (σ : 𝕜) • (1 : Matrix n n 𝕜) + L * Lᴴ +
      (A - (σ : 𝕜) • (1 : Matrix n n 𝕜) - L * Lᴴ) := by abel
  have total := add_coercive (add_coercive shift gram) (small h) z
  rw [← op_add, ← op_add, ← split] at total
  linarith

/-- The band of `A - σ - L Lᵀ`. -/
def defect (width : ℕ) (a l : ℕ → ℕ → Number) (σ : Number) (p j : ℕ) : Number :=
  a p j - (if p = 0 then σ else 0) -
    total (fun q => if q ≤ j ∧ p + q ≤ width then l (p + q) (j - q) * l q (j - q) else 0)
      (width + 1)

lemma defect_eq (n width : ℕ) (a l : ℕ → ℕ → Number) (σ : Number) :
    symmetric n width (fun p j => (defect width a l σ p j).toReal) =
      symmetric n width (fun p j => (a p j).toReal) - σ.toReal • (1 : Matrix (Fin n) (Fin n) ℝ) -
        triangular n width (fun p j => (l p j).toReal) *
          (triangular n width fun p j => (l p j).toReal)ᴴ := by
  let t := triangular n width fun p j => (l p j).toReal
  have gram (i j : Fin n) (h : (j : ℕ) ≤ i) : (t * tᴴ) i j = ∑ q ∈ range (width + 1),
      if q ≤ (j : ℕ) ∧ (i : ℕ) - j + q ≤ width then
        (l (i - j + q) (j - q)).toReal * (l q (j - q)).toReal else 0 := by
    let g (k : ℕ) : ℝ :=
      (if k ≤ (i : ℕ) ∧ (i : ℕ) - k ≤ width then (l (i - k) k).toReal else 0) *
        if k ≤ (j : ℕ) ∧ (j : ℕ) - k ≤ width then (l (j - k) k).toReal else 0
    have outside : ∑ k ∈ Finset.Ico ((j : ℕ) + 1) n, g k = 0 := Finset.sum_eq_zero fun k hk => by
      have := Finset.mem_Ico.mp hk
      unfold g
      rw [ite_eq_right (by omega : ¬ (k ≤ (j : ℕ) ∧ (j : ℕ) - k ≤ width)), mul_zero]
    calc (t * tᴴ) i j = ∑ k : Fin n, g k := by
          rw [Matrix.mul_apply]
          rfl
      _ = ∑ k ∈ range ((j : ℕ) + 1), g k := by
          rw [Fin.sum_univ_eq_sum_range g,
            ← Finset.sum_range_add_sum_Ico g (Nat.succ_le_of_lt j.isLt), outside, add_zero]
      _ = ∑ q ∈ range ((j : ℕ) + 1), if q < width + 1 then
            (if (i : ℕ) - j + q ≤ width then
              (l (i - j + q) (j - q)).toReal * (l q (j - q)).toReal else 0) else 0 := by
          rw [← Finset.sum_range_reflect]
          refine Finset.sum_congr rfl fun q hq => ?_
          have hq := Finset.mem_range.mp hq
          unfold g
          rw [show (j : ℕ) + 1 - 1 - q = j - q by omega, show (j : ℕ) - (j - q) = q by omega,
            show (i : ℕ) - (j - q) = i - j + q by omega]
          by_cases hw : (i : ℕ) - j + q ≤ width
          · rw [ite_eq_left ⟨by omega, hw⟩, ite_eq_left ⟨by omega, by omega⟩, ite_eq_left (by omega), ite_eq_left hw]
          · rw [ite_eq_right (by omega), ite_eq_right hw, zero_mul, ite_self]
      _ = _ := by
          rw [sum_swap]
          refine Finset.sum_congr rfl fun q _ => ?_
          by_cases hq : q ≤ (j : ℕ)
          · simp [hq]
          · rw [ite_eq_right (by omega), ite_eq_right (by tauto)]
  have lower (i j : Fin n) (h : (j : ℕ) ≤ i) :
      symmetric n width (fun p j => (defect width a l σ p j).toReal) i j =
        (symmetric n width (fun p j => (a p j).toReal) -
          σ.toReal • (1 : Matrix (Fin n) (Fin n) ℝ) - t * tᴴ) i j := by
    rw [Matrix.sub_apply, Matrix.sub_apply, gram i j h, Matrix.smul_apply, Matrix.one_apply]
    unfold symmetric defect
    rw [ite_eq_left h, ite_eq_left h]
    by_cases hw : (i : ℕ) - j ≤ width
    · simp only [ite_eq_left hw, Number.sub_toReal, total_toReal]
      congr 1
      · by_cases e : i = j
        · simp [e]
        · have : (i : ℕ) - j ≠ 0 := fun hz => e (Fin.ext (by omega))
          simp [e, this]
      · refine Finset.sum_congr rfl fun q _ => ?_
        split_ifs <;> simp
    · have : i ≠ j := fun e => hw (by rw [e]; omega)
      rw [ite_eq_right hw, ite_eq_right hw, ite_eq_right this, Finset.sum_eq_zero fun q _ => ite_eq_right (by omega)]
      simp
  ext i j
  obtain h | h := le_total (j : ℕ) i
  · exact lower i j h
  · rw [symmetric_comm, lower j i h]
    simp only [Matrix.sub_apply, Matrix.smul_apply, Matrix.one_apply, eq_comm (a := j),
      symmetric_comm n width _ j i, Matrix.mul_apply, Matrix.conjTranspose_apply, star_trivial, t]
    simp only [mul_comm]

/-- The stored band of `a`, the candidate factor `l` and a claimed bound `δ` on the largest
absolute row sum of `A - σ - L Lᵀ`. -/
def defectCheck (f : Format) (n width : ℕ) (a : ℕ → ℕ → ℕ) (l : ℕ → ℕ → Number)
    (σ δ : Number) : Bool :=
  decide (0 ≤ δ ∧ (∀ p < width + 1, ∀ j < n, j + p < n → f.finite (a p j)) ∧
    ∀ i < n, row n width
      (fun p j _ => (defect width (fun p j => f.value (a p j)) l σ p j).abs) i ≤ δ)

/-- The symmetric matrix of a stored band. -/
noncomputable def band (f : Format) (n width : ℕ) (a : ℕ → ℕ → ℕ) : Matrix (Fin n) (Fin n) ℝ :=
  symmetric n width fun p j => (f.value (a p j)).toReal

theorem defect_sound {f : Format} {n width : ℕ} {a : ℕ → ℕ → ℕ} {l : ℕ → ℕ → Number}
    {σ δ : Number} (h : defectCheck f n width a l σ δ = true) :
    let L := triangular n width fun p j => (l p j).toReal
    ‖op (band f n width a - σ.toReal • (1 : Matrix (Fin n) (Fin n) ℝ) - L * Lᴴ)‖ ≤ δ.toReal := by
  obtain ⟨h0, -, rows⟩ := of_decide_eq_true h
  intro L
  unfold band L
  rw [← defect_eq n width (fun p j => f.value (a p j)) l σ]
  exact symmetric_norm_le h0 rows

/-- The shift less the defect is a coercivity constant. It can be negative. -/
theorem defect_coercive {f : Format} {n width : ℕ} {a : ℕ → ℕ → ℕ} {l : ℕ → ℕ → Number}
    {σ δ : Number} (h : defectCheck f n width a l σ δ = true) (z : EuclideanSpace ℝ (Fin n)) :
    (σ - δ).toReal * ‖z‖ ^ 2 ≤ RCLike.re (inner ℝ z (op (band f n width a) z)) := by
  rw [Number.sub_toReal]
  exact shifted_coercive (defect_sound h) z

def bandResidual (f : Format) (n width : ℕ) (a : ℕ → ℕ → ℕ) (b y : ℕ → ℕ) (i : ℕ) : Number :=
  f.value (b i) - row n width (fun p j c => f.value (a p j) * f.value (y c)) i

/-- The part of the check that belongs to one column. `norm` bounds the 2-norm of `A`. -/
def columnCheck (f : Format) (n width : ℕ) (a : ℕ → ℕ → ℕ) (b y : ℕ → ℕ)
    (norm stable : Number) (w : Bounds) : Bool :=
  decide ((∀ i < n, f.finite (b i) ∧ f.finite (y i)) ∧
    (∀ i < n, row n width (fun p j _ => (f.value (a p j)).abs) i ≤ norm) ∧
    Encloses w.residualLower w.residualUpper
      (total (fun i => bandResidual f n width a b y i * bandResidual f n width a b y i) n) ∧
    forwardCheck w norm stable = true)

/-- One defect serves every column of a symmetric system. -/
theorem band_sound {f : Format} {n width : ℕ} {a : ℕ → ℕ → ℕ} {l : ℕ → ℕ → Number}
    {σ δ norm : Number} {b y : ℕ → ℕ} {w : Bounds} (h : defectCheck f n width a l σ δ = true)
    (hc : columnCheck f n width a b y norm (σ - δ) w = true) :
    Guaranteed (band f n width a) (vector f n b) (vector f n y) w := by
  obtain ⟨-, rows, ⟨-, r0, rl, ru⟩, hf⟩ := of_decide_eq_true hc
  have positive : (0 : Number) ≤ norm := by
    rw [Number.le_iff, Number.zero_toReal]
    exact (Number.toReal_pos (of_decide_eq_true hf).1).le
  have e (i : Fin n) : (bandResidual f n width a b y i).toReal =
      (vector f n b - op (band f n width a) (vector f n y)) i := by
    rw [PiLp.sub_apply, op_apply, bandResidual, Number.sub_toReal, row_toReal i.isLt,
      ← Fin.sum_univ_eq_sum_range fun c => if c ≤ (i : ℕ) then
        if (i : ℕ) - c ≤ width then (f.value (a (i - c) c) * f.value (y c)).toReal else 0
        else if c - (i : ℕ) ≤ width then (f.value (a (c - i) i) * f.value (y c)).toReal else 0]
    refine congrArg _ (Finset.sum_congr rfl fun j _ => ?_)
    unfold band symmetric vector
    split_ifs <;> simp
  have residual := norm_mem (fun i => (congrArg _ (e i)).le) (fun i => (congrArg _ (e i)).ge)
    rl ru r0
  exact ⟨residual, fun x hx => forward_sound hx (symmetric_norm_le positive rows)
    (coercive_stable (defect_coercive h)) residual hf⟩

end Structax.ErrorBounds.Dyadic
