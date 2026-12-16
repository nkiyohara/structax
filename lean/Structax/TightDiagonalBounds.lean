module

public import Structax.CheckedProduct
public import Structax.CheckedSolve
import all Structax.CheckedProduct
import all Structax.CheckedSolve
import all Structax.ErrorBounds.Diagonal

@[expose] public section

/-!
# Sharper consequences of the diagonal contracts

`CheckedSolve.bounds_of_solve` and `CheckedProduct.bounds_of_product` keep their
statements. The theorems here add quantities evaluated row by row on the same
returned bits.

* A diagonal system fixes the error of each row. The forward error is therefore an
  equality. The bound `‖d⁻¹‖² ‖r‖²` can exceed it by the squared condition number.
* `componentwise` is the smallest relative perturbation of each entry of `d` and
  `b` that explains a returned column. It perturbs the composed coefficient and
  keeps it diagonal. Perturbations of its factors are a different question. A
  repeated factor amplifies, and a factor has one value for every column.
* `directError` compares a returned product with the query on each row. The
  observed budget multiplies norms that different rows can attain.
-/

namespace Structax.TightDiagonalBounds

open Structax.ErrorBounds WithLp
open CheckedSolve (Entry coefficient Solves)
open CheckedProduct (Budget Factor Implements Inputs target)
open scoped Classical Matrix.Norms.L2Operator

variable {k w n : ℕ}

/-! ## The error of a diagonal solve -/

/-- The signed error of one row, from the residual on the original system. -/
noncomputable def rowError (d b y : Fin n → ℝ) (i : Fin n) : ℝ :=
  (d i * y i - b i) / d i

/-- The sum of `rᵢ² / dᵢ²`. -/
noncomputable def forwardSq (d b y : Fin n → ℝ) : ℝ := ∑ i, rowError d b y i ^ 2

theorem row_error {d b y x : Fin n → ℝ} {i : Fin n} (hd : d i ≠ 0) (hx : d i * x i = b i) :
    y i - x i = rowError d b y i := by
  rw [rowError, eq_div_iff hd, ← hx]
  ring

/-- The squared forward error of a returned column, with no norm of the inverse. -/
theorem forward_eq {d b y x : Fin n → ℝ} (hd : ∀ i, d i ≠ 0) (hx : ∀ i, d i * x i = b i) :
    ‖(toLp 2 y : EuclideanSpace ℝ (Fin n)) - toLp 2 x‖ ^ 2 = forwardSq d b y := by
  simp only [EuclideanSpace.real_norm_sq_eq, PiLp.sub_apply, forwardSq]
  exact Finset.sum_congr rfl fun i _ => by rw [row_error (hd i) (hx i)]

/-- The exact value never exceeds the bound in `ErrorBounds.guarantees`. -/
theorem forward_le (d b y : Fin n → ℝ) : forwardSq d b y ≤ ‖d⁻¹‖ ^ 2 * residualSq d b y := by
  unfold forwardSq residualSq
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [rowError, div_eq_inv_mul, mul_pow]
  refine mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)
  rw [← sq_abs]
  exact pow_le_pow_left₀ (abs_nonneg _) (norm_le_pi_norm d⁻¹ i) 2

/-- The bound exceeds the exact value by at most the squared condition number. -/
theorem forward_gap {d : Fin n → ℝ} (hd : ∀ i, d i ≠ 0) (b y : Fin n → ℝ) :
    ‖d⁻¹‖ ^ 2 * residualSq d b y ≤ (‖d‖ * ‖d⁻¹‖) ^ 2 * forwardSq d b y := by
  rw [mul_pow, mul_comm (‖d‖ ^ 2), mul_assoc]
  refine mul_le_mul_of_nonneg_left ?_ (sq_nonneg _)
  unfold forwardSq residualSq
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  have e : d i * y i - b i = d i * rowError d b y i := by
    rw [rowError, mul_div_cancel₀ _ (hd i)]
  rw [e, mul_pow]
  refine mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)
  rw [← sq_abs]
  exact pow_le_pow_left₀ (abs_nonneg _) (norm_le_pi_norm d i) 2

/-! ## Componentwise backward error -/

/-- The largest `|rᵢ| / (|dᵢ| |yᵢ| + |bᵢ|)`. Division gives `0 / 0 = 0`, and a zero
denominator forces a zero residual. -/
noncomputable def componentwise (d b y : Fin n → ℝ) : ℝ :=
  ‖fun i => |d i * y i - b i| / (|d i| * |y i| + |b i|)‖

/-- The returned column solves a diagonal system whose entries all lie within a
relative distance `ε` of the original ones. -/
def Perturbs (ε : ℝ) (d b y : Fin n → ℝ) : Prop :=
  ∃ δd δb : Fin n → ℝ, ∀ i,
    (d i + δd i) * y i = b i + δb i ∧ |δd i| ≤ ε * |d i| ∧ |δb i| ≤ ε * |b i|

lemma row_perturbs {ε d b y : ℝ} (hε : 0 ≤ ε) :
    |d * y - b| / (|d| * |y| + |b|) ≤ ε ↔
      ∃ δd δb, (d + δd) * y = b + δb ∧ |δd| ≤ ε * |d| ∧ |δb| ≤ ε * |b| := by
  have hD : 0 ≤ |d| * |y| + |b| := by positivity
  constructor
  · intro h
    obtain hz | hp := hD.eq_or_lt
    · have hm := mul_nonneg (abs_nonneg d) (abs_nonneg y)
      have hb : b = 0 := abs_eq_zero.mp (by linarith [abs_nonneg b])
      have hy : d * y = 0 := abs_eq_zero.mp (by rw [abs_mul]; linarith [abs_nonneg b])
      exact ⟨0, 0, by simp [hb, hy], by simp; positivity, by simp; positivity⟩
    obtain ⟨s, hs, hy⟩ : ∃ s : ℝ, |s| ≤ 1 ∧ s * y = |y| := by
      rcases abs_cases y with ⟨h, -⟩ | ⟨h, -⟩
      · exact ⟨1, by simp, by rw [h, one_mul]⟩
      · exact ⟨-1, by simp, by rw [h]; ring⟩
    let t := (d * y - b) / (|d| * |y| + |b|)
    have ht : |t| ≤ ε := by rwa [abs_div, abs_of_pos hp]
    refine ⟨-(t * |d| * s), t * |b|, ?_, ?_, ?_⟩
    · have e : t * (|d| * |y| + |b|) = d * y - b := div_mul_cancel₀ _ hp.ne'
      have e' : t * |d| * s * y = t * |d| * |y| := by rw [mul_assoc, hy]
      linear_combination -e - e'
    · rw [abs_neg, abs_mul, abs_mul, abs_abs]
      exact (mul_le_of_le_one_right (by positivity) hs).trans
        (mul_le_mul_of_nonneg_right ht (abs_nonneg d))
    · rw [abs_mul, abs_abs]
      exact mul_le_mul_of_nonneg_right ht (abs_nonneg b)
  · rintro ⟨δd, δb, e, hd, hb⟩
    refine div_le_of_le_mul₀ hD hε ?_
    rw [show d * y - b = δb - δd * y by linear_combination e]
    calc |δb - δd * y| ≤ |δb| + |δd| * |y| := by rw [← abs_mul]; exact abs_sub _ _
      _ ≤ ε * |b| + ε * |d| * |y| := add_le_add hb (mul_le_mul_of_nonneg_right hd (abs_nonneg y))
      _ = ε * (|d| * |y| + |b|) := by ring

/-- The metric is the smallest admissible tolerance, so it is a backward error and
no smaller number is one. -/
theorem componentwise_iff {d b y : Fin n → ℝ} {ε : ℝ} (hε : 0 ≤ ε) :
    componentwise d b y ≤ ε ↔ Perturbs ε d b y := by
  have row (i : Fin n) : ‖|d i * y i - b i| / (|d i| * |y i| + |b i|)‖ =
      |d i * y i - b i| / (|d i| * |y i| + |b i|) := by
    rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
  simp only [componentwise, pi_norm_le_iff_of_nonneg hε, row, row_perturbs hε, Perturbs,
    Classical.skolem]

/-! ### The composed coefficient and its factors -/

lemma coefficient_perturbed {ε : ℝ} (hε : 0 ≤ ε) {e δ : Fin k → ℝ} (h : ∀ s, |δ s| ≤ ε * |e s|) :
    ∀ factors : List (Fin k),
      |coefficient factors (fun s => e s + δ s) - coefficient factors e| ≤
        ((1 + ε) ^ factors.length - 1) * |coefficient factors e|
  | [] => by simp [coefficient]
  | s :: rest => by
    have ih := coefficient_perturbed hε h rest
    have split : ∀ f : Fin k → ℝ, coefficient (s :: rest) f = f s * coefficient rest f :=
      fun f => by simp [coefficient]
    rw [split, split, List.length_cons]
    generalize coefficient rest (fun s => e s + δ s) = q at ih ⊢
    generalize coefficient rest e = p at ih ⊢
    have he : |e s + δ s| ≤ (1 + ε) * |e s| := (abs_add_le _ _).trans (by linarith [h s])
    calc |(e s + δ s) * q - e s * p| = |(e s + δ s) * (q - p) + δ s * p| := by congr 1; ring
      _ ≤ |e s + δ s| * |q - p| + |δ s| * |p| := by
        rw [← abs_mul, ← abs_mul]; exact abs_add_le _ _
      _ ≤ (1 + ε) * |e s| * (((1 + ε) ^ rest.length - 1) * |p|) + ε * |e s| * |p| :=
        add_le_add (mul_le_mul he ih (abs_nonneg _) (by positivity))
          (mul_le_mul_of_nonneg_right (h s) (abs_nonneg _))
      _ = ((1 + ε) ^ (rest.length + 1) - 1) * |e s * p| := by rw [abs_mul]; ring

/-- A perturbation of the factors is one of the composed coefficient with an
amplified tolerance. The exponent counts every use of a shared factor. -/
theorem composed_of_factorwise {factors : List (Fin k)} (hf : factors ≠ []) {ε : ℝ} (hε : 0 ≤ ε)
    {e δ : Fin k → Fin n → ℝ} {b δb y : Fin n → ℝ} (h : ∀ s i, |δ s i| ≤ ε * |e s i|)
    (hb : ∀ i, |δb i| ≤ ε * |b i|)
    (solves : ∀ i, coefficient factors (fun s => e s i + δ s i) * y i = b i + δb i) :
    componentwise (fun i => coefficient factors (fun s => e s i)) b y ≤
      (1 + ε) ^ factors.length - 1 := by
  have grow : ε ≤ (1 + ε) ^ factors.length - 1 := by
    have := le_self_pow₀ (by linarith : 1 ≤ 1 + ε) (List.length_pos_iff.mpr hf).ne'
    linarith
  refine (componentwise_iff (hε.trans grow)).mpr ⟨fun i =>
    coefficient factors (fun s => e s i + δ s i) - coefficient factors (fun s => e s i), δb,
    fun i => ⟨?_, coefficient_perturbed hε (fun s => h s i) factors,
      (hb i).trans (mul_le_mul_of_nonneg_right grow (abs_nonneg _))⟩⟩
  rw [add_sub_cancel]
  exact solves i

/-- The amplification is real. One shared factor used twice and a right-hand side
move by a half, and the composed coefficient needs more than a half. -/
theorem factorwise_alone :
    ¬ ∀ e δ b δb y : Fin 1 → ℝ, (∀ i, |δ i| ≤ 1 / 2 * |e i|) → (∀ i, |δb i| ≤ 1 / 2 * |b i|) →
      (∀ i, coefficient [(0 : Fin 1), 0] (fun _ => e i + δ i) * y i = b i + δb i) →
      componentwise (fun i => coefficient [(0 : Fin 1), 0] (fun _ => e i)) b y ≤ 1 / 2 := by
  intro h
  have hc := h (fun _ => 1) (fun _ => 1 / 2) (fun _ => 9) (fun _ => -(9 / 2)) (fun _ => 2)
    (fun _ => by norm_num [abs_of_pos]) (fun _ => by norm_num [abs_of_pos])
    (fun _ => by norm_num [coefficient])
  have hr := (norm_le_pi_norm (fun _ : Fin 1 => |(coefficient [(0 : Fin 1), 0] fun _ => (1 : ℝ)) * 2
    - 9| / (|coefficient [(0 : Fin 1), 0] fun _ => (1 : ℝ)| * |(2 : ℝ)| + |(9 : ℝ)|)) 0).trans hc
  norm_num [coefficient, abs_of_pos, abs_of_neg] at hr

/-- Each column has its own perturbation. Two columns within a half of the same
diagonal need not share one perturbed diagonal within a half. -/
theorem column_alone :
    ¬ ∀ (d : Fin 1 → ℝ) (b y : Fin 1 → Fin 2 → ℝ),
      (∀ j, componentwise d (fun i => b i j) (fun i => y i j) ≤ 1 / 2) →
      ∃ δd : Fin 1 → ℝ, (∀ i, |δd i| ≤ 1 / 2 * |d i|) ∧ ∀ j, ∃ δb : Fin 1 → ℝ,
        ∀ i, (d i + δd i) * y i j = b i j + δb i ∧ |δb i| ≤ 1 / 2 * |b i j| := by
  intro h
  obtain ⟨δd, -, columns⟩ := h (fun _ => 1) (fun _ => ![3, 1]) (fun _ => ![1, 3]) (by
    intro j
    rw [componentwise, pi_norm_le_iff_of_nonneg (by norm_num)]
    intro i
    fin_cases j <;> norm_num [abs_of_pos, abs_of_neg])
  obtain ⟨β, first⟩ := columns 0
  obtain ⟨γ, second⟩ := columns 1
  obtain ⟨e, hβ⟩ := first 0
  obtain ⟨f, hγ⟩ := second 0
  norm_num at e f hβ hγ
  linarith [(abs_le.mp hβ).1, (abs_le.mp hγ).2]

/-- What a successful column of a checked solve adds to `CheckedSolve.Bounds`. Both
claims refer to the original coefficient and to the actual returned bits. -/
def SolveBounds (entry : Entry k) (status : CheckedSolve.Status k) : Prop :=
  ∀ {n m : ℕ} (d : Fin k → Fin n → ℝ) (b y : Fin n → Fin m → ℝ)
    (residual finite : Fin m → Bool) (j : Fin m),
    let a := fun i => coefficient entry.factors (fun s => d s i)
    let x := fun i => entry.value (fun s => d s i) (b i j)
    let rhs := fun i => b i j
    let out := fun i => y i j
    status (fun s => decide (∀ i, d s i ≠ 0)) (residual j) (finite j) = 0 →
    (∀ i, out i - x i = rowError a rhs out i) ∧
    ‖(toLp 2 out : EuclideanSpace ℝ (Fin n)) - toLp 2 x‖ ^ 2 = forwardSq a rhs out ∧
    ∀ ε, 0 ≤ ε → (componentwise a rhs out ≤ ε ↔ Perturbs ε a rhs out)

theorem of_solve {entry : Entry k} {status : CheckedSolve.Status k}
    (proof : Solves entry status) : SolveBounds entry status := by
  intro n m d b y residual finite j a x rhs out ok
  obtain ⟨checks, equation⟩ := proof d b residual finite j
  have hn (i : Fin n) : a i ≠ 0 := by
    unfold a coefficient
    apply List.prod_ne_zero
    simpa only [List.mem_map, not_exists, not_and] using
      (fun s (_ : s ∈ entry.factors) => (checks.mp ok).1 s i)
  exact ⟨fun i => row_error (hn i) (equation ok i), forward_eq hn (equation ok),
    fun ε hε => componentwise_iff hε⟩

/-! ## The error of a diagonal product -/

/-- One row of the query: the product of its factors or their reciprocals. -/
noncomputable def rowTarget (query : List (Factor k)) (d : Inputs k n) (i : Fin n) : ℝ :=
  (query.map fun f => if f.inverse then (d f.slot i)⁻¹ else d f.slot i).prod

lemma target_row (d : Inputs k n) (i : Fin n) :
    ∀ query : List (Factor k), target query d i = rowTarget query d i
  | [] => by simp [target, rowTarget]
  | f :: rest => by
    have ih := target_row d i rest
    simp only [target, rowTarget, List.map_cons, List.prod_cons, Pi.mul_apply] at ih ⊢
    rw [ih]
    split <;> rfl

/-- The largest error over the rows of a returned vector. -/
noncomputable def directError (query : List (Factor k)) (d : Inputs k n) (y : Fin n → ℝ) : ℝ :=
  ‖fun i => y i - rowTarget query d i‖

/-- What a successful checked product adds to `CheckedProduct.Bounds`. The term enters
through its observed output and its budget, so `CheckedProduct` alone interprets it. -/
def ProductBounds (query : List (Factor k)) (read : ∀ {n : ℕ}, Inputs k n → Inputs w n → Fin n → ℝ)
    (budget : ∀ {n : ℕ}, Inputs k n → Inputs w n → Budget)
    (status : CheckedProduct.Status k) : Prop :=
  ∀ {n : ℕ} (d : Inputs k n) (obs : Inputs w n) (finite : Bool),
    status (fun s => decide (∀ i, d s i ≠ 0)) finite = 0 →
    ‖Matrix.diagonal (read d obs - target query d)‖ = directError query d (read d obs) ∧
    directError query d (read d obs) ≤ (budget d obs).error

theorem of_product {query : List (Factor k)} {p : CheckedProduct.Term k w}
    {status : CheckedProduct.Status k} (proof : Implements query p status) :
    ProductBounds query p.read p.budget status := by
  intro n d obs finite ok
  have same : ‖Matrix.diagonal (p.read d obs - target query d)‖ =
      directError query d (p.read d obs) := by
    rw [Matrix.l2_opNorm_diagonal, directError]
    congr 1
    funext i
    rw [Pi.sub_apply, target_row]
  obtain ⟨-, -, -, -, bound⟩ := CheckedProduct.bounds_of_product proof d obs finite ok
  exact ⟨same, same ▸ bound⟩

end Structax.TightDiagonalBounds
