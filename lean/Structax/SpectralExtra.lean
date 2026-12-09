module

public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.LinearAlgebra.Matrix.SchurComplement
public import Mathlib.LinearAlgebra.Matrix.PosDef
public import Mathlib.LinearAlgebra.Matrix.Block
public import Mathlib.Algebra.Polynomial.Coeff
public import Mathlib.Tactic
public import Structax.Spectral

public section

open scoped Matrix
open Matrix Polynomial

/-- Projecting the action on an orthonormal basis leaves an orthogonal remainder. -/
theorem Structax.SpectralExtra.projection {R n k : Type*} [Ring R] [StarRing R]
    [Fintype n] [Fintype k] [DecidableEq k]
    (Q : Matrix n k R) (Y : Matrix n k R) (hQ : Qᴴ * Q = 1) :
    let H := Qᴴ * Y
    let E := Y - Q * H
    Y = Q * H + E ∧ Qᴴ * E = 0 := by
  dsimp
  constructor
  · abel
  · rw [Matrix.mul_sub, ← Matrix.mul_assoc, hQ, Matrix.one_mul, sub_self]

section
open scoped ComplexOrder

/-- A pencil with Hermitian coefficients is Hermitian at every real shift.
The shifts zero and one recover the two coefficient conditions. -/
theorem Structax.SpectralExtra.hermitian_pencil {n 𝕜 : Type*} [RCLike 𝕜]
    (A B : Matrix n n 𝕜) :
    (A.IsHermitian ∧ B.IsHermitian) ↔ ∀ t : ℝ, (A - t • B).IsHermitian := by
  constructor
  · rintro ⟨hA, hB⟩ t
    exact hA.sub (hB.smul (IsSelfAdjoint.all t))
  · intro h
    have hA : A.IsHermitian := by simpa using h 0
    have hAB : (A - B).IsHermitian := by simpa using h 1
    exact ⟨hA, by simpa using hA.sub hAB⟩

/-- Positive definite left and right metrics give positive squared lengths in both spaces. -/
theorem Structax.SpectralExtra.positive_singular_metrics {m n 𝕜 : Type*} [RCLike 𝕜]
    [Fintype m] [Fintype n] {L : Matrix m m 𝕜} {R : Matrix n n 𝕜} :
    (L.PosDef ∧ R.PosDef) ↔
      (L.IsHermitian ∧ ∀ x : m → 𝕜, x ≠ 0 → 0 < star x ⬝ᵥ (L *ᵥ x)) ∧
      (R.IsHermitian ∧ ∀ y : n → 𝕜, y ≠ 0 → 0 < star y ⬝ᵥ (R *ᵥ y)) := by
  simp only [Matrix.posDef_iff_dotProduct_mulVec]

end

/-- The inverse adjoint of the congruence basis gives the generalized eigenvectors. -/
theorem Structax.SpectralExtra.pencil {R n : Type*} [Ring R] [StarRing R]
    [Fintype n] [DecidableEq n] (X V D : Matrix n n R)
    (h : Xᴴ * V = 1) (hv : Vᴴ * X = 1) :
    (X * D * Xᴴ) * V = ((X * Xᴴ) * V) * D ∧
      Vᴴ * (X * Xᴴ) * V = 1 := by
  constructor
  · simp [mul_assoc, h]
  · calc
      Vᴴ * (X * Xᴴ) * V = (Vᴴ * X) * (Xᴴ * V) := by simp [mul_assoc]
      _ = 1 := by simp [h, hv]

/-- All scalar shifts have the same basis and shift only the diagonal of the core. -/
theorem Structax.SpectralExtra.shifted_projection {R n k : Type*} [CommRing R]
    [Fintype n] [Fintype k] [DecidableEq n] [DecidableEq k]
    (A : Matrix n n R) (Q : Matrix n k R) (H : Matrix k k R)
    (E : Matrix n k R) (s : R) (h : A * Q = Q * H + E) :
    (A + s • 1) * Q = Q * (H + s • 1) + E := by
  rw [Matrix.add_mul, Matrix.smul_mul, Matrix.one_mul, h, Matrix.mul_add, Matrix.mul_smul, Matrix.mul_one]
  abel

/-- The Chebyshev recurrence commutes with polynomial evaluation, including
evaluation on upper triangular blocks carrying the first variation. -/
theorem Structax.SpectralExtra.chebyshev {R S : Type*} [CommRing R] [Ring S]
    (f : R[X] →+* S) (u v : R[X]) :
    f (2 * X * v - u) = 2 * f X * f v - f u := by
  simp [show (2 : R[X]) = 1 + 1 by norm_num, show (1 : S) + 1 = 2 by norm_num]

namespace Structax.SpectralExtra
/-- Evaluating the same recurrence on upper triangular blocks propagates the
polynomial in the diagonal and its first variation in the upper right block. -/
lemma chebyshev_variation {𝕜 n : Type*} [CommRing 𝕜] [Fintype n] [DecidableEq n]
    (f : 𝕜[X] →+* Matrix (n ⊕ n) (n ⊕ n) 𝕜) (u v : 𝕜[X])
    (A dA U dU V dV : Matrix n n 𝕜)
    (hA : f X = Matrix.fromBlocks A dA 0 A)
    (hU : f u = Matrix.fromBlocks U dU 0 U)
    (hV : f v = Matrix.fromBlocks V dV 0 V) :
    (f (2 * X * v - u)).toBlocks₁₂ = (2 : ℕ) • (A * dV + dA * V) - dU := by
  rw [two_nsmul, chebyshev, hA, hU, hV, mul_assoc, two_mul, Matrix.fromBlocks_multiply]
  ext i j
  simp [Matrix.toBlocks₁₂]
/-- The adjoint of a weighted Chebyshev action conjugates every coefficient
and applies the adjoints of the same basis matrices to the output seed. -/
lemma chebyshev_pullback {𝕜 k n : Type*} [RCLike 𝕜] [Fintype k] [Fintype n]
    (c : k → 𝕜) (T : k → Matrix n n 𝕜) (z v : n → 𝕜) :
    star z ⬝ᵥ ((∑ i, c i • T i) *ᵥ v) =
      star ((∑ i, star (c i) • (T i)ᴴ) *ᵥ z) ⬝ᵥ v := by
  rw [Matrix.star_mulVec, Matrix.dotProduct_mulVec]
  simp only [Matrix.conjTranspose_sum, Matrix.conjTranspose_smul, star_star,
    Matrix.conjTranspose_conjTranspose]

end Structax.SpectralExtra

/-- A scaled Taylor action multiplies the current term by the scaled operator. -/
theorem Structax.SpectralExtra.exp_action {R n : Type*} [Field R] [Fintype n] [DecidableEq n]
    (A : Matrix n n R) (scale : R) (j : ℕ) (x : n → R) :
    ((scale⁻¹ • A) ^ (j + 1)) *ᵥ x =
      scale⁻¹ • (A *ᵥ ((scale⁻¹ • A) ^ j *ᵥ x)) := by
  rw [pow_succ', ← Matrix.mulVec_mulVec, Matrix.smul_mulVec]

/-- The upper-right block of an augmented power advances by multiplication on
the left and injection from the next auxiliary state. -/
theorem Structax.SpectralExtra.phi_power {R n p : Type*} [Semiring R]
    [Fintype n] [Fintype p]
    (A K : Matrix n n R) (B F : Matrix n p R) (J T : Matrix p p R) :
    Matrix.fromBlocks A B 0 J * Matrix.fromBlocks K F 0 T =
      Matrix.fromBlocks (A * K) (A * F + B * T) 0 (J * T) := by
  simp [Matrix.fromBlocks_multiply]

/-- The constant coefficient of the determinant polynomial is one. -/
theorem Structax.SpectralExtra.det_poly_constant {R n : Type*}
    [CommRing R] [Fintype n] [DecidableEq n] (A : Matrix n n R) :
    (1 + (0 : R) • A).det = 1 := by
  simp

/-- Rectangular Gram factors can be reversed before taking the determinant. -/
theorem Structax.SpectralExtra.det_poly_gram {R n k : Type*}
    [CommRing R] [Fintype n] [Fintype k] [DecidableEq n] [DecidableEq k]
    (U : Matrix n k R) (V : Matrix k n R) (t : R) :
    (1 + t • (U * V)).det = (1 + t • (V * U)).det := by
  rw [← Matrix.smul_mul, Matrix.det_one_add_mul_comm, Matrix.mul_smul]

/-- Multiplying by an elementary factor uses the old coefficient of the preceding degree. -/
theorem Structax.SpectralExtra.det_poly_spectrum {R : Type*} [CommRing R]
    (P : R[X]) (s : R) (j : ℕ) :
    (P * (1 + C s * X)).coeff (j + 1) = P.coeff (j + 1) + P.coeff j * s := by
  rw [mul_add, mul_one, coeff_add, ← mul_assoc, coeff_mul_X, coeff_mul_C]

/-- The determinant polynomial of two direct-sum blocks is the product of theirs. -/
theorem Structax.SpectralExtra.det_poly_blocks {R n k : Type*}
    [CommRing R] [Fintype n] [Fintype k] [DecidableEq n] [DecidableEq k]
    (A : Matrix n n R) (B : Matrix k k R) (t : R) :
    (1 + t • Matrix.fromBlocks A 0 0 B).det = (1 + t • A).det * (1 + t • B).det := by
  rw [← Matrix.fromBlocks_one, Matrix.fromBlocks_smul]
  simp only [smul_zero]
  simp only [Matrix.fromBlocks_add, add_zero, Matrix.det_fromBlocks_zero₂₁]

noncomputable def Structax.SpectralExtra.angle {n : ℕ} (k : Fin n) : ℝ :=
  (k.val : ℝ) * Real.pi / n

open Structax.SpectralExtra (angle)

private noncomputable def weight {n : ℕ} (k : Fin n) : ℝ :=
  √((if k.val = 0 then 1 else 2) / (n : ℝ))

noncomputable def Structax.SpectralExtra.cosineMatrix (n : ℕ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun i k ↦ weight k * Real.cos (((i.val : ℝ) + 1 / 2) * angle k)

open Structax.SpectralExtra (cosineMatrix)

private lemma scaled_cosine_sum (θ : ℝ) (n : ℕ) :
    2 * Real.sin (θ / 2) * (∑ i ∈ Finset.range n, Real.cos (((i : ℝ) + 1 / 2) * θ)) =
      Real.sin ((n : ℝ) * θ) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ, mul_add, ih, Nat.cast_succ]
    let x := ((n : ℝ) + 1 / 2) * θ
    have h₁ : (n : ℝ) * θ = x - θ / 2 := by dsimp [x]; ring
    have h₂ : ((n : ℝ) + 1) * θ = x + θ / 2 := by dsimp [x]; ring
    rw [h₁, h₂, Real.sin_sub, Real.sin_add]
    change _ + 2 * Real.sin (θ / 2) * Real.cos x = _
    ring

private lemma cosine_sum {n : ℕ} (hn : n ≠ 0) (d : ℤ)
    (h₁ : -(2 * (n : ℤ)) < d) (h₂ : d < 2 * (n : ℤ)) (hd : d ≠ 0) :
    (∑ i : Fin n, Real.cos (((i.val : ℝ) + 1 / 2) * (d * Real.pi / n))) = 0 := by
  let θ : ℝ := d * Real.pi / n
  have hn' : (0 : ℝ) < n := by exact_mod_cast Nat.pos_of_ne_zero hn
  have hl : -Real.pi < θ / 2 := by
    have h : -(2 * (n : ℝ)) < d := by exact_mod_cast h₁
    dsimp [θ]
    rw [lt_div_iff₀ (by norm_num : (0 : ℝ) < 2), lt_div_iff₀ hn']
    nlinarith [mul_lt_mul_of_pos_right h Real.pi_pos]
  have hu : θ / 2 < Real.pi := by
    have h : (d : ℝ) < 2 * n := by exact_mod_cast h₂
    dsimp [θ]
    rw [div_lt_iff₀ (by norm_num : (0 : ℝ) < 2), div_lt_iff₀ hn']
    nlinarith [mul_lt_mul_of_pos_right h Real.pi_pos]
  have hθ : θ / 2 ≠ 0 := by
    have hd' : (d : ℝ) ≠ 0 := by exact_mod_cast hd
    dsimp [θ]
    exact div_ne_zero (div_ne_zero (mul_ne_zero hd' Real.pi_ne_zero) hn'.ne') (by norm_num)
  have hs : Real.sin (θ / 2) ≠ 0 := by
    rcases lt_or_gt_of_ne hθ with h | h
    · have hpos := Real.sin_pos_of_pos_of_lt_pi (x := -(θ / 2)) (by linarith) (by linarith)
      rw [Real.sin_neg] at hpos
      linarith
    · exact (Real.sin_pos_of_pos_of_lt_pi h hu).ne'
  have hnθ : (n : ℝ) * θ = d * Real.pi := by dsimp [θ]; field_simp
  have h := scaled_cosine_sum θ n
  rw [hnθ, Real.sin_int_mul_pi] at h
  rw [Fin.sum_univ_eq_sum_range (fun i : ℕ ↦ Real.cos (((i : ℝ) + 1 / 2) * θ))]
  exact (mul_eq_zero.mp h).resolve_left (mul_ne_zero (by norm_num) hs)

private lemma cosine_product_sum {n : ℕ} (k l : Fin n) :
    (∑ i : Fin n,
      Real.cos (((i.val : ℝ) + 1 / 2) * angle k) *
        Real.cos (((i.val : ℝ) + 1 / 2) * angle l)) =
      if k = l then if k.val = 0 then (n : ℝ) else (n : ℝ) / 2 else 0 := by
  have hn : n ≠ 0 := by have := k.isLt; omega
  have hs (d : ℤ) (h₁ : -(2 * (n : ℤ)) < d) (h₂ : d < 2 * (n : ℤ)) :
      (∑ i : Fin n, Real.cos (((i.val : ℝ) + 1 / 2) * (d * Real.pi / n))) =
        if d = 0 then (n : ℝ) else 0 := by
    split_ifs with hd
    · simp [hd]
    · exact cosine_sum hn d h₁ h₂ hd
  have hp (x y : ℝ) :
      Real.cos x * Real.cos y = (Real.cos (x - y) + Real.cos (x + y)) / 2 := by
    rw [Real.cos_sub, Real.cos_add]
    ring
  have hsplit (i : Fin n) :
      Real.cos (((i.val : ℝ) + 1 / 2) * angle k) *
        Real.cos (((i.val : ℝ) + 1 / 2) * angle l) =
      (Real.cos (((i.val : ℝ) + 1 / 2) * (((k.val : ℤ) - l.val : ℤ) * Real.pi / n)) +
       Real.cos (((i.val : ℝ) + 1 / 2) * (((k.val : ℤ) + l.val : ℤ) * Real.pi / n))) / 2 := by
    rw [hp]
    have ha : ((i.val : ℝ) + 1 / 2) * angle k - ((i.val : ℝ) + 1 / 2) * angle l =
        ((i.val : ℝ) + 1 / 2) * (((k.val : ℤ) - l.val : ℤ) * Real.pi / n) := by
      dsimp [angle]
      push_cast
      ring
    have hb : ((i.val : ℝ) + 1 / 2) * angle k + ((i.val : ℝ) + 1 / 2) * angle l =
        ((i.val : ℝ) + 1 / 2) * (((k.val : ℤ) + l.val : ℤ) * Real.pi / n) := by
      dsimp [angle]
      push_cast
      ring
    rw [ha, hb]
  simp_rw [hsplit, ← Finset.sum_div, Finset.sum_add_distrib]
  have hk := k.isLt
  have hl := l.isLt
  rw [hs _ (by omega) (by omega), hs _ (by omega) (by omega)]
  by_cases hkl : k = l
  · subst l
    by_cases h : k.val = 0
    · simp [h]
    · have hnz : (k.val : ℤ) + k.val ≠ 0 := by omega
      simp [h, hnz]
  · have h : k.val ≠ l.val := fun h ↦ hkl (Fin.ext h)
    have hd : (k.val : ℤ) - l.val ≠ 0 := by omega
    have hp : (k.val : ℤ) + l.val ≠ 0 := by omega
    simp [hkl, hd, hp]

/-- The columns of the real inverse DCT-II have unit norms and are mutually orthogonal. -/
theorem Structax.SpectralExtra.cosine_isometry (n : ℕ) :
    (cosineMatrix n)ᵀ * cosineMatrix n = 1 := by
  ext k l
  have hn : (0 : ℝ) < n := by exact_mod_cast Nat.zero_lt_of_lt k.isLt
  rw [Matrix.mul_apply]
  change (∑ i : Fin n, (weight k * Real.cos (((i.val : ℝ) + 1 / 2) * angle k)) *
      (weight l * Real.cos (((i.val : ℝ) + 1 / 2) * angle l))) = _
  have h (i : Fin n) : (weight k * Real.cos (((i.val : ℝ) + 1 / 2) * angle k)) *
      (weight l * Real.cos (((i.val : ℝ) + 1 / 2) * angle l)) =
      (weight k * weight l) * (Real.cos (((i.val : ℝ) + 1 / 2) * angle k) *
      Real.cos (((i.val : ℝ) + 1 / 2) * angle l)) := by ring
  simp_rw [h, ← Finset.mul_sum, cosine_product_sum]
  by_cases hkl : k = l
  · subst l
    rw [Matrix.one_apply_eq, ite_eq_left rfl, ← pow_two]
    unfold weight
    split_ifs <;> rw [Real.sq_sqrt (by positivity)] <;> field_simp
  · simp [hkl, Matrix.one_apply_ne]

def Structax.SpectralExtra.reflectiveMatrix (n : ℕ) (a b : ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun i j ↦
    (if i = j then a + (if i.val = 0 then b else 0) + (if i.val + 1 = n then b else 0) else 0) +
      (if j.val + 1 = i.val then b else 0) + (if i.val + 1 = j.val then b else 0)

open Structax.SpectralExtra (reflectiveMatrix)

private lemma reflective_eigen {n : ℕ} (a b : ℝ) :
    reflectiveMatrix n a b * cosineMatrix n =
      cosineMatrix n * Matrix.diagonal (fun k ↦ a + 2 * b * Real.cos (angle k)) := by
  ext i k
  let θ := angle k
  let x := ((i.val : ℝ) + 1 / 2) * θ
  let col (j : Fin n) := weight k * Real.cos (((j.val : ℝ) + 1 / 2) * θ)
  have hn : (n : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt (Nat.zero_lt_of_lt k.isLt))
  have hleft : (∑ j : Fin n, (if j.val + 1 = i.val then b else 0) * col j) +
        (if i.val = 0 then b else 0) * col i = b * (weight k * Real.cos (x - θ)) := by
    by_cases hi : i.val = 0
    · have h : x - θ = -x := by dsimp [x]; rw [hi]; push_cast; ring
      rw [h, Real.cos_neg]
      simp [hi, col, x]
    · let j : Fin n := ⟨i.val - 1, by omega⟩
      have hj : j.val + 1 = i.val := by dsimp [j]; omega
      have h : ((j.val : ℝ) + 1 / 2) * θ = x - θ := by
        have hj' : (j.val : ℝ) + 1 = i.val := by exact_mod_cast hj
        dsimp [x]
        rw [← hj']
        ring
      rw [Finset.sum_eq_single j]
      · simp only [hj, ite_true, hi, ite_false, zero_mul, add_zero]
        unfold col
        rw [h]
      · intro l _ hl
        have : l.val + 1 ≠ i.val := fun h ↦ hl (Fin.ext (by omega))
        simp [this]
      · simp
  have hright : (∑ j : Fin n, (if i.val + 1 = j.val then b else 0) * col j) +
        (if i.val + 1 = n then b else 0) * col i = b * (weight k * Real.cos (x + θ)) := by
    by_cases hi : i.val + 1 < n
    · let j : Fin n := ⟨i.val + 1, hi⟩
      have h : ((j.val : ℝ) + 1 / 2) * θ = x + θ := by dsimp [j, x]; push_cast; ring
      rw [Finset.sum_eq_single j]
      · have hj : i.val + 1 = j.val := rfl
        rw [ite_eq_left hj, ite_eq_right (Nat.ne_of_lt hi), zero_mul, add_zero]
        unfold col
        rw [h]
      · intro l _ hl
        have : i.val + 1 ≠ l.val := fun h ↦ hl (Fin.ext h.symm)
        simp [this]
      · simp
    · have hj (j : Fin n) : i.val + 1 ≠ j.val := by omega
      have he : i.val + 1 = n := by have := i.isLt; omega
      have he' : (i.val : ℝ) + 1 = n := by exact_mod_cast he
      have ht : (n : ℝ) * θ = (k.val : ℝ) * Real.pi := by dsimp [θ, angle]; field_simp
      have h : x + θ = (k.val : ℝ) * (2 * Real.pi) - x := by
        dsimp [x]
        calc
          (↑i.val + 1 / 2) * θ + θ = 2 * ((↑i.val + 1) * θ) - (↑i.val + 1 / 2) * θ := by ring
          _ = (k.val : ℝ) * (2 * Real.pi) - (↑i.val + 1 / 2) * θ := by
            rw [show 2 * (((i.val : ℝ) + 1) * θ) =
                (k.val : ℝ) * (2 * Real.pi) from by rw [he', ht]; ring]
      rw [h, Real.cos_nat_mul_two_pi_sub]
      have hz (j : Fin n) : n ≠ j.val := by have := j.isLt; omega
      simp [he, hz, col, x]
  have hdiag : (∑ j : Fin n,
      (if i = j then a + (if i.val = 0 then b else 0) + (if i.val + 1 = n then b else 0) else 0)
        * col j) = (a + (if i.val = 0 then b else 0) + (if i.val + 1 = n then b else 0)) * col i := by
    simp [ite_mul]
  rw [Matrix.mul_diagonal, Matrix.mul_apply]
  change (∑ j : Fin n,
    ((if i = j then a + (if i.val = 0 then b else 0) + (if i.val + 1 = n then b else 0) else 0) +
      (if j.val + 1 = i.val then b else 0) + (if i.val + 1 = j.val then b else 0)) * col j) =
        col i * (a + 2 * b * Real.cos θ)
  simp only [add_mul, Finset.sum_add_distrib, hdiag]
  rw [show Real.cos (x - θ) = Real.cos x * Real.cos θ + Real.sin x * Real.sin θ from Real.cos_sub _ _] at hleft
  rw [Real.cos_add] at hright
  change _ = (weight k * Real.cos x) * (a + 2 * b * Real.cos θ)
  linear_combination hleft + hright

/-- The normalized inverse DCT-II diagonalizes the cell-centered reflective stencil. -/
theorem Structax.SpectralExtra.reflective_diagonalization (n : ℕ) (a b : ℝ) :
    reflectiveMatrix n a b =
      cosineMatrix n * Matrix.diagonal (fun k ↦ a + 2 * b * Real.cos (angle k)) *
        (cosineMatrix n)ᵀ := by
  have h := Structax.SpectralExtra.cosine_isometry n
  have h' : cosineMatrix n * (cosineMatrix n)ᵀ = 1 :=
    mul_eq_one_comm.mp h
  rw [← reflective_eigen, Matrix.mul_assoc, h', mul_one]

/-- Similarity preserves the determinant polynomial and therefore its coefficients. -/
theorem Structax.SpectralExtra.det_poly_similarity {R n : Type*}
    [CommRing R] [Fintype n] [DecidableEq n]
    (Q V T : Matrix n n R) (t : R) (h : Q * V = 1) :
    (1 + t • (Q * T * V)).det = (1 + t • T).det := by
  have h' : V * Q = 1 := mul_eq_one_comm.mp h
  rw [show t • (Q * T * V) = Q * (t • T * V) by
    simp only [Matrix.smul_mul, Matrix.mul_smul, Matrix.mul_assoc]]
  rw [Matrix.det_one_add_mul_comm, Matrix.mul_assoc, h', mul_one]

/-- A unitary change of coordinates preserves the four Moore–Penrose equations. -/
theorem Structax.SpectralExtra.least_squares_eigenbasis {R n : Type*}
    [Field R] [StarRing R] [Fintype n] [DecidableEq n]
    (Q D P : Matrix n n R) (hQ : Qᴴ * Q = 1)
    (hD : D * P * D = D) (hP : P * D * P = P)
    (hDP : (D * P)ᴴ = D * P) (hPD : (P * D)ᴴ = P * D) (b : n → R) :
    let A := Q * D * Qᴴ
    let B := Q * P * Qᴴ
    A * B * A = A ∧ B * A * B = B ∧ (A * B)ᴴ = A * B ∧ (B * A)ᴴ = B * A ∧
      B *ᵥ b = Q *ᵥ (P *ᵥ (Qᴴ *ᵥ b)) :=
  Structax.Spectral.lstsq_isometric Q Q D P hQ hQ hD hP hDP hPD b

/-- The constant shift drops out of the linearized coefficient, so the variation
solves against the right-hand-side variation less the coefficient variation. -/
theorem Structax.SpectralExtra.shifted_variation {R n p : Type*} [CommRing R]
    [Fintype n] [DecidableEq n]
    (A dA V : Matrix n n R) (s : R) (X dX dB : Matrix n p R)
    (hV : V * (A + s • 1) = 1) (h : (A + s • 1) * dX + dA * X = dB) :
    dX = V * (dB - dA * X) := by
  rw [← h, add_sub_cancel_right, ← Matrix.mul_assoc, hV, Matrix.one_mul]
