module

public import Mathlib.Tactic

@[expose] public section

/-!
# Floating point residuals

We work over the reals. The backend supplies the local relative and absolute
rounding model, including the underflow allowance. The splitting identities
below require exact operations on representable pieces. None of these hardware
premises follows from a solver status.
-/

namespace Structax.ErrorBounds.FloatingPoint

noncomputable def gamma (k : ℕ) (u : ℝ) := k * u / (1 - k * u)

variable {k : ℕ} {u η : ℝ}

theorem accumulation (hu : 0 ≤ u) (hk : k * u < 1) :
    (1 + u) ^ k - 1 ≤ gamma k u := by
  have h : (1 + u) ^ k * (1 - k * u) ≤ 1 := by
    clear hk
    induction k with
    | zero => simp
    | succ n ih =>
      rw [pow_succ, mul_assoc, Nat.cast_succ]
      refine le_trans (mul_le_mul_of_nonneg_left ?_ (by positivity)) ih
      nlinarith [mul_nonneg (show (0 : ℝ) ≤ n by positivity) (sq_nonneg u)]
  exact (le_div_iff₀ (sub_pos.mpr hk)).mpr (by linarith)

/-- One path in a reduction tree. A fused operation can have a shorter path. -/
inductive Path (u : ℝ) : ℕ → ℝ → Prop
  | start : Path u 0 1
  | step {n : ℕ} {p δ : ℝ} : Path u n p → |δ| ≤ u → Path u (n + 1) (p * (1 + δ))

theorem path_error {p : ℝ} (h : Path u k p) (hu : 0 ≤ u) :
    |p - 1| ≤ (1 + u) ^ k - 1 := by
  induction h with
  | start => simp
  | @step n p δ _ hd ih =>
    have hp : |p| ≤ (1 + u) ^ n := by
      have := abs_add_le (p - 1) 1
      rw [sub_add_cancel, abs_one] at this
      linarith
    rw [show p * (1 + δ) - 1 = p - 1 + p * δ by ring, pow_succ]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul]
    nlinarith [mul_le_mul hp hd (abs_nonneg δ) (by positivity)]

/-- Expand a rounded dot along the paths from its products and its rounding
sites. Each absolute error travels through the rest of the same reduction. -/
theorem dot_error {m n : ℕ} (a x p : Fin n → ℝ) (e q : Fin m → ℝ)
    (hu : 0 ≤ u) (hk : k * u < 1) (he : ∀ j, |e j| ≤ η)
    (hp : ∀ i, Path u k (p i)) (hq : ∀ j, Path u k (q j)) :
    |((∑ i, a i * x i * p i) + ∑ j, e j * q j) - ∑ i, a i * x i| ≤
      gamma k u * (∑ i, |a i * x i|) + m * (η * (1 + gamma k u)) := by
  have bound {v : ℝ} (hv : Path u k v) := (path_error hv hu).trans (accumulation hu hk)
  rw [add_sub_right_comm, ← Finset.sum_sub_distrib, Finset.mul_sum]
  refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
  · refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => ?_)
    rw [← mul_sub_one, abs_mul, mul_comm (gamma k u)]
    exact mul_le_mul_of_nonneg_left (bound (hp i)) (abs_nonneg _)
  · refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    calc
      _ ≤ ∑ _j : Fin m, η * (1 + gamma k u) := by
        refine Finset.sum_le_sum fun j _ => ?_
        have h := abs_add_le (q j - 1) 1
        rw [sub_add_cancel, abs_one] at h
        rw [abs_mul]
        exact mul_le_mul (he j) (by linarith [bound (hq j)]) (abs_nonneg _)
          ((abs_nonneg _).trans (he j))
      _ = _ := by simp

/-- Recover an upper bound on the absolute dot from its rounded evaluation. -/
theorem magnitude {s t g f : ℝ} (hg : g < 1) (h : |t - s| ≤ g * s + f) :
    s ≤ (t + f) / (1 - g) := by
  apply (le_div_iff₀ (sub_pos.mpr hg)).mpr
  linarith [(abs_le.mp h).1]

/-- Apply the dot estimate row by row and allow one more rounded subtraction. -/
theorem matvec_residual {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) (x : Fin n → ℝ)
    (b d r radius : Fin m → ℝ) (hd : ∀ i, |d i - ∑ j, A i j * x j| ≤ radius i)
    (hr : ∀ i, |r i - (b i - d i)| ≤ u * |b i - d i| + η) (i : Fin m) :
    |r i - (b i - ∑ j, A i j * x j)| ≤ u * |b i - d i| + η + radius i := by
  rw [show r i - (b i - ∑ j, A i j * x j) =
    (r i - (b i - d i)) - (d i - ∑ j, A i j * x j) by ring]
  exact (abs_sub _ _).trans (add_le_add (hr i) (hd i))

/-- Knuth's reconstructed high parts sum to s. The two low differences
and their sum must be representable. -/
theorem twoSum {a b s z v da db e : ℝ} (hv : v = s - z)
    (ha : da = a - v) (hb : db = b - z) (he : e = da + db) :
    s + e = a + b := by
  linarith

/-- Dekker's split product. The four partial products and the three
residual subtractions are exact in the safe exponent range. -/
theorem twoProd {a b ah al bh bl p t v w e : ℝ}
    (ha : a = ah + al) (hb : b = bh + bl)
    (ht : t = p - ah * bh) (hv : v = t - al * bh)
    (hw : w = v - ah * bl) (he : e = al * bl - w) :
    p + e = a * b := by
  rw [ha, hb, he, hw, hv, ht]
  ring

/-- A compensated reduction node passes its two incoming uncertainties
and only the error in accumulating the low parts to the parent. -/
theorem compensated {a b x y s e c l r t : ℝ}
    (hx : |x - a| ≤ l) (hy : |y - b| ≤ r)
    (hs : s + e = x + y) (hc : |c - e| ≤ t) :
    |(s + c) - (a + b)| ≤ l + r + t := by
  rw [show s + c - (a + b) = (x - a + (y - b)) + (c - e) by linarith]
  exact (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add hx hy)) hc)

/-- The two low sums have tails f and g. This is the node used in the
pairwise reduction, with arbitrary errors in the child expansions. -/
theorem compensated_node {a b x y dx dy s e v f c g l r : ℝ}
    (hx : |x + dx - a| ≤ l) (hy : |y + dy - b| ≤ r)
    (hs : s + e = x + y) (hv : v + f = dx + dy) (hc : c + g = v + e) :
    |s + c - (a + b)| ≤ l + r + (|f| + |g|) := by
  apply compensated (e := e + (dx + dy)) hx hy (by linarith)
  rw [show c - (e + (dx + dy)) = -(f + g) by linarith, abs_neg]
  exact abs_add_le _ _

/-- A two-term residual has its own exact subtraction tail. -/
theorem residual_tail {a b x y s e l r : ℝ}
    (hx : |x - a| ≤ l) (hy : |y - b| ≤ r) (hs : s + e = x - y) :
    |s - (a - b)| ≤ l + r + |e| := by
  rw [show s - (a - b) = (x - a - (y - b)) - e by linarith]
  exact (abs_sub _ _).trans
    (add_le_add ((abs_sub _ _).trans (add_le_add hx hy)) le_rfl)

end Structax.ErrorBounds.FloatingPoint
