module

public import Structax.Structured
public import Mathlib.LinearAlgebra.Vandermonde
public import Mathlib.Algebra.BigOperators.Intervals

public section

open Complex Finset Matrix
open scoped Matrix

namespace Structax.Displacement

private lemma swap_triangle {n : ℕ} (f : Fin n → Fin n → ℕ) :
    (∑ i, ∑ j ∈ Ioi i, f i j) = ∑ j, ∑ i ∈ Iio j, f i j :=
  Finset.sum_comm' fun _ _ ↦ by simp

private lemma pair_exponents (n : ℕ) :
    (∑ i : Fin n, (Ioi i).card) = n * (n - 1) / 2 ∧
    (∑ i : Fin n, ∑ j ∈ Ioi i, (i.val + j.val)) =
      (n - 1) * (n * (n - 1) / 2) := by
  have hsum : (∑ i : Fin n, i.val) = n * (n - 1) / 2 := by
    rw [← Finset.sum_range_id, ← Fin.sum_univ_eq_sum_range]
  have hcount := swap_triangle (n := n) (fun _ _ ↦ 1)
  constructor
  · simpa [Fin.card_Iio, hsum] using hcount
  · simp_rw [sum_add_distrib]
    rw [swap_triangle (fun _ j ↦ j.val), ← sum_add_distrib, ← hsum, mul_sum]
    apply sum_congr rfl
    intro i _
    simp only [sum_const, nsmul_eq_mul, Fin.card_Ioi, Fin.card_Iio, ← add_mul]
    congr 1
    simp only [Nat.cast_id]
    have := i.isLt
    omega

private noncomputable def halfRoot (n : ℕ) : ℂ := exp (-(Real.pi : ℂ) / n * I)

private noncomputable def chord {n : ℕ} (i j : Fin n) : ℝ :=
  2 * Real.sin (Real.pi * (j.val - (i.val : ℝ)) / n)

private lemma root_difference {n : ℕ} (i j : Fin n) (h : i < j) :
    0 < chord i j ∧
      halfRoot n ^ (2 * j.val) - halfRoot n ^ (2 * i.val) =
        (chord i j : ℂ) * (-I * halfRoot n ^ (i.val + j.val)) := by
  let θ := Real.pi * (j.val - (i.val : ℝ)) / n
  have hn : 0 < (n : ℝ) := by exact_mod_cast (Nat.zero_lt_of_lt j.isLt)
  have hθ : 0 < θ := by
    apply div_pos (mul_pos Real.pi_pos ?_) hn
    exact sub_pos.mpr (by exact_mod_cast h)
  have hπ : θ < Real.pi := by
    apply (div_lt_iff₀ hn).2
    apply mul_lt_mul_of_pos_left _ Real.pi_pos
    have hj : (j.val : ℝ) < n := by exact_mod_cast j.isLt
    linarith [Nat.cast_nonneg (α := ℝ) i.val]
  change 0 < 2 * Real.sin θ ∧ _ = ((2 * Real.sin θ : ℝ) : ℂ) * _
  refine ⟨by positivity [Real.sin_pos_of_pos_of_lt_pi hθ hπ], ?_⟩
  unfold halfRoot
  simp only [← exp_nat_mul, Nat.cast_mul, Nat.cast_ofNat, Nat.cast_add]
  let center : ℂ := ((i.val : ℂ) + j.val) * (-(Real.pi : ℂ) / n * I)
  have hz : (θ : ℂ) = (Real.pi : ℂ) * (j.val - (i.val : ℂ)) / n := by
    dsimp [θ]
    push_cast
    rfl
  have hj : (2 * (j.val : ℂ)) * (-(Real.pi : ℂ) / n * I) = center + -(θ : ℂ) * I := by
    rw [hz]; dsimp [center]; ring
  have hi : (2 * (i.val : ℂ)) * (-(Real.pi : ℂ) / n * I) = center + (θ : ℂ) * I := by
    rw [hz]; dsimp [center]; ring
  rw [hj, hi, exp_add, exp_add, exp_mul_I, exp_mul_I]
  simp only [cos_neg, sin_neg, ofReal_mul, ofReal_ofNat, ofReal_sin]
  change _ = _ * (-I * exp center)
  ring

private lemma halfRoot_power (n : ℕ) [NeZero n] :
    halfRoot n ^ ((n - 1) * (n * (n - 1) / 2)) = (-I) ^ ((n - 1) ^ 2) := by
  have h := sum_range_id_mul_two n
  rw [sum_range_id] at h
  have hp : ((n * (n - 1) / 2 : ℕ) : ℂ) * 2 = (n : ℂ) * ((n - 1 : ℕ) : ℂ) := by
    exact_mod_cast h
  rw [halfRoot, ← exp_neg_pi_div_two_mul_I, ← exp_nat_mul, ← exp_nat_mul]
  congr 1
  push_cast
  rw [eq_div_of_mul_eq (by norm_num : (2 : ℂ) ≠ 0) hp]
  field_simp [show (n : ℂ) ≠ 0 by exact_mod_cast NeZero.ne n]

/-- The unitary forward Fourier matrix has a fourth root of unity as its determinant.
The argument is the sum of the arguments of all Vandermonde differences. -/
private lemma forward_phase (n : ℕ) [NeZero n] :
    (Structax.fourierMatrix n).det = (-I) ^ ((n * (n - 1) / 2 + (n - 1) ^ 2) % 4) := by
  have hn : 0 < (n : ℝ) := by exact_mod_cast Nat.pos_of_ne_zero (NeZero.ne n)
  let F := Structax.fourierMatrix n
  let c : ℝ := (Real.sqrt n)⁻¹
  let v (i : Fin n) := halfRoot n ^ (2 * i.val)
  let e := (ZMod.finEquiv n).toEquiv
  have hF : F.submatrix e e = (c : ℂ) • vandermonde v := by
    have he (i : Fin n) : e i = (i.val : ZMod n) := by
      apply ZMod.val_injective n
      rw [ZMod.val_natCast_of_lt i.isLt]
      change (ZMod.finEquiv n i).val = i.val
      cases n with
      | zero => exact i.elim0
      | succ k => rfl
    apply Matrix.ext
    intro i j
    change (c : ℝ) • ZMod.stdAddChar (-(e i * e j)) =
      (c : ℂ) * (halfRoot n ^ (2 * i.val)) ^ j.val
    rw [he, he, show -((i.val : ZMod n) * (j.val : ZMod n)) =
        ((-((i.val : ℤ) * (j.val : ℤ)) : ℤ) : ZMod n) by push_cast; rfl,
      ZMod.stdAddChar_coe, Complex.real_smul, ← pow_mul, halfRoot, ← exp_nat_mul]
    congr 2
    push_cast
    ring
  have hd : F.det = (c : ℂ) ^ n * ∏ i : Fin n, ∏ j ∈ Ioi i, (v j - v i) := by
    rw [← det_submatrix_equiv_self e F, hF, det_smul, det_vandermonde, Fintype.card_fin]
  let mag := c ^ n * ∏ i : Fin n, ∏ j ∈ Ioi i, chord i j
  let phase := (-I) ^ (n * (n - 1) / 2 + (n - 1) ^ 2)
  have heq : F.det = (mag : ℂ) * phase := by
    rw [hd]
    have hpair (i : Fin n) :
        (∏ j ∈ Ioi i, (v j - v i)) =
          (∏ j ∈ Ioi i, (chord i j : ℂ)) *
            ((-I) ^ (Ioi i).card * halfRoot n ^ (∑ j ∈ Ioi i, (i.val + j.val))) := by
      rw [← prod_const, ← prod_pow_eq_pow_sum, ← prod_mul_distrib, ← prod_mul_distrib]
      exact prod_congr rfl fun j hj ↦ (root_difference i j (mem_Ioi.mp hj)).2
    simp_rw [hpair, prod_mul_distrib, prod_pow_eq_pow_sum, (pair_exponents n).1,
      (pair_exponents n).2, halfRoot_power]
    simp [mag, phase, pow_add, mul_assoc]
  have hmag : 0 < mag := mul_pos (pow_pos (by dsimp [c]; positivity) _) <|
    prod_pos fun i _ ↦ prod_pos fun j hj ↦ (root_difference i j (mem_Ioi.mp hj)).1
  have hnorm : ‖F.det‖ = 1 := by
    have h := congrArg (fun A : Matrix (ZMod n) (ZMod n) ℂ ↦ ‖A.det‖)
      (Structax.Structured.fourier_unitary_symmetric n).2
    simp only [det_mul, det_conjTranspose, norm_mul, norm_star, det_one, norm_one] at h
    change ‖F.det‖ * ‖F.det‖ = 1 at h
    nlinarith [norm_nonneg F.det]
  rw [heq, norm_mul] at hnorm
  simp [phase, Real.norm_eq_abs, abs_of_pos hmag] at hnorm
  rw [heq, hnorm]
  simp only [ofReal_one, one_mul]
  exact pow_eq_pow_mod _ (by norm_num [pow_succ, Complex.I_mul_I] : (-I) ^ 4 = 1)

/-- The normalized transform on finite array indices, including the empty matrix. -/
noncomputable def fourierArray : (n : ℕ) → Matrix (Fin n) (Fin n) ℂ
  | 0 => 1
  | n + 1 =>
    let e := (ZMod.finEquiv (n + 1)).toEquiv
    (Structax.fourierMatrix (n + 1)).submatrix e e

/-- Transpose preserves the forward phase; conjugation and adjoint conjugate it.
All four orientations have zero log magnitude, including at order zero. -/
theorem fourier_phase (n : ℕ) :
    let F := fourierArray n
    let p := if n = 0 then 1 else (-I) ^ ((n * (n - 1) / 2 + (n - 1) ^ 2) % 4)
    F.det = p ∧ Fᵀ.det = p ∧ Fᴴ.det = star p ∧ (Fᴴ)ᵀ.det = star p ∧
      Real.log ‖p‖ = 0 ∧ Real.log ‖star p‖ = 0 := by
  dsimp only
  cases n with
  | zero => simp [fourierArray]
  | succ n =>
    have hd : (fourierArray (n + 1)).det = _ :=
      (det_submatrix_equiv_self (ZMod.finEquiv (n + 1)).toEquiv _).trans (forward_phase (n + 1))
    simp only [det_transpose, det_conjTranspose, hd]
    simp

end Structax.Displacement
