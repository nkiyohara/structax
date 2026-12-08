module

public import Mathlib.Analysis.Normed.Algebra.MatrixExponential
public import Mathlib.Analysis.Matrix.Normed
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.InverseDeriv
public import Mathlib.LinearAlgebra.SymplecticGroup

public section

open Matrix NormedSpace

namespace Structax.SymplecticAngles

variable {m : Type*} [Fintype m] [DecidableEq m]

/-- Structax uses the opposite sign from Mathlib's canonical form. -/
abbrev form (m : Type*) [DecidableEq m] : Matrix (m ⊕ m) (m ⊕ m) ℝ :=
  -Matrix.J m ℝ

abbrev Symplectic (S : Matrix (m ⊕ m) (m ⊕ m) ℝ) : Prop :=
  Sᵀ * form m * S = form m

private lemma mem_iff {S : Matrix (m ⊕ m) (m ⊕ m) ℝ} :
    S ∈ Matrix.symplecticGroup m ℝ ↔ Symplectic S := by
  rw [SymplecticGroup.mem_iff']
  change _ ↔ Sᵀ * (-Matrix.J m ℝ) * S = -Matrix.J m ℝ
  simp

theorem symplectic_inv_formula {S : Matrix (m ⊕ m) (m ⊕ m) ℝ} (h : Symplectic S) :
    S * (-form m * Sᵀ * form m) = 1 ∧ (-form m * Sᵀ * form m) * S = 1 := by
  have hm := mem_iff.mpr h
  have hinv : S⁻¹ = -form m * Sᵀ * form m := by
    simpa [form] using SymplecticGroup.inv_eq_symplectic_inv S hm
  rw [← hinv]
  exact ⟨Matrix.mul_nonsing_inv S (SymplecticGroup.symplectic_det hm),
    Matrix.nonsing_inv_mul S (SymplecticGroup.symplectic_det hm)⟩

theorem symplectic_invertible {S : Matrix (m ⊕ m) (m ⊕ m) ℝ} (h : Symplectic S) :
    IsUnit S ∧ Fintype.card (m ⊕ m) = 2 * Fintype.card m := by
  exact ⟨isUnit_iff_exists_inv.mpr ⟨_, (symplectic_inv_formula h).1⟩, by
    rw [Fintype.card_sum, two_mul]⟩

theorem symplectic_mul {S T : Matrix (m ⊕ m) (m ⊕ m) ℝ}
    (hS : Symplectic S) (hT : Symplectic T) : Symplectic (S * T) :=
  mem_iff.mp (mul_mem (mem_iff.mpr hS) (mem_iff.mpr hT))

theorem symplectic_inv {S : Matrix (m ⊕ m) (m ⊕ m) ℝ} (h : Symplectic S) :
    Symplectic S⁻¹ := by
  let s : Matrix.symplecticGroup m ℝ := ⟨S, mem_iff.mpr h⟩
  exact mem_iff.mp (SymplecticGroup.coe_inv' s ▸ (s⁻¹).property)

theorem symplectic_transpose {S : Matrix (m ⊕ m) (m ⊕ m) ℝ} (h : Symplectic S) :
    Symplectic Sᵀ :=
  mem_iff.mp (SymplecticGroup.transpose_mem (mem_iff.mpr h))

theorem symplectic_neg {S : Matrix (m ⊕ m) (m ⊕ m) ℝ} (h : Symplectic S) :
    Symplectic (-S) :=
  mem_iff.mp (SymplecticGroup.neg_mem (mem_iff.mpr h))

theorem symplectic_identity : Symplectic (1 : Matrix (m ⊕ m) (m ⊕ m) ℝ) :=
  mem_iff.mp (one_mem _)

theorem symplectic_form_properties :
    (form m)ᵀ * form m = 1 ∧ form m * form m = -1 ∧ (form m)ᵀ = -form m ∧
      Symplectic (form m) := by
  refine ⟨?_, ?_, ?_, mem_iff.mp (SymplecticGroup.neg_mem (SymplecticGroup.J_mem m ℝ))⟩
  · simp [form, Matrix.J_squared]
  · simp [form, Matrix.J_squared]
  · simp [form]

theorem symplectic_form_transpose :
    form m * (form m)ᵀ = 1 ∧ (form m)ᵀ = -form m ∧ Symplectic (form m)ᵀ := by
  obtain ⟨_, h₂, hT, hJ⟩ := symplectic_form_properties (m := m)
  exact ⟨by rw [hT, Matrix.mul_neg, h₂, neg_neg], hT, symplectic_transpose hJ⟩

theorem symplectic_form_apply (x y : m → ℝ) :
    form m *ᵥ Sum.elim x y = Sum.elim y (-x) := by
  ext i
  cases i <;> simp [form, Matrix.J, Matrix.mulVec, dotProduct, Fintype.sum_sum_type, Matrix.one_apply]

theorem symplectic_det_one {S : Matrix (m ⊕ m) (m ⊕ m) ℝ} (h : Symplectic S) :
    S.det = 1 :=
  SymplecticGroup.det_eq_one (mem_iff.mpr h)

theorem symplectic_det_abs_one {S : Matrix (m ⊕ m) (m ⊕ m) ℝ} (h : Symplectic S) :
    S.det ^ 2 = 1 ∧ Real.log |S.det| = 0 := by
  simp [symplectic_det_one h]

open scoped Matrix.Norms.Operator in
private lemma exp_left_form {H : Matrix (m ⊕ m) (m ⊕ m) ℝ} (h : Hᵀ = H) :
    Symplectic (exp (form m * H)) := by
  let J := form m
  let A := J * H
  have hJ : Jᵀ = -J := symplectic_form_properties.2.2.1
  have hJ₂ : J * J = -1 := symplectic_form_properties.2.1
  have hA : Aᵀ * J = J * (-A) := by
    simp only [A, Matrix.transpose_mul, h, hJ, Matrix.mul_neg, Matrix.neg_mul]
    rw [Matrix.mul_assoc H J J, ← Matrix.mul_assoc J J H, hJ₂]
    simp
  have he := (show SemiconjBy J (-A) Aᵀ from hA.symm).exp_right
  change (exp A)ᵀ * J * exp A = J
  have he' : exp Aᵀ * J = J * exp (-A) := he.eq.symm
  rw [← Matrix.exp_transpose]
  calc
    exp Aᵀ * J * exp A = (J * exp (-A)) * exp A :=
      congrArg (fun B ↦ B * exp A) he'
    _ = J := by
      rw [Matrix.mul_assoc,
        ← Matrix.exp_add_of_commute _ _ (Commute.refl A).neg_left]
      simp

theorem symplectic_exp_hamiltonian {H : Matrix (m ⊕ m) (m ⊕ m) ℝ} (h : Hᵀ = H) :
    Symplectic (exp (form m * H)) ∧ Symplectic (exp ((form m)ᵀ * H)) ∧
      Symplectic (exp (H * form m)) ∧ Symplectic (exp (H * (form m)ᵀ)) := by
  have hJ : (form m)ᵀ = -form m := symplectic_form_properties.2.2.1
  have left := exp_left_form h
  have leftT : Symplectic (exp ((form m)ᵀ * H)) := by
    have hn : (-H)ᵀ = -H := by simp [h]
    simpa [hJ] using exp_left_form hn
  refine ⟨left, leftT, ?_, ?_⟩
  · simpa only [← Matrix.exp_transpose, Matrix.transpose_mul, transpose_transpose, h] using
      symplectic_transpose leftT
  · simpa only [← Matrix.exp_transpose, Matrix.transpose_mul, h] using
      symplectic_transpose left

variable {𝕜 n p q : Type*} [CommRing 𝕜] [StarRing 𝕜]
  [Fintype n] [Fintype p] [DecidableEq n] [DecidableEq q]

theorem principal_angles_complement [DecidableEq p] (U : Matrix n p 𝕜) (V : Matrix n q 𝕜)
    (hU : Uᴴ * U = 1) (hV : Vᴴ * V = 1) :
    let C := Uᴴ * V
    let R := (1 - U * Uᴴ) * V
    Cᴴ * C + Rᴴ * R = 1 := by
  let P : Matrix n n 𝕜 := 1 - U * Uᴴ
  have hQ : (U * Uᴴ) * (U * Uᴴ) = U * Uᴴ := by
    rw [Matrix.mul_assoc U Uᴴ, ← Matrix.mul_assoc Uᴴ U Uᴴ, hU]
    simp
  have hP : P * P = P := by
    dsimp [P]
    noncomm_ring [hQ]
  have hPt : Pᴴ = P := by simp [P, Matrix.conjTranspose_mul]
  change (Uᴴ * V)ᴴ * (Uᴴ * V) + (P * V)ᴴ * (P * V) = 1
  rw [Matrix.conjTranspose_mul, Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose, hPt]
  calc
    _ = Vᴴ * (U * Uᴴ) * V + Vᴴ * P * V := by
      simp only [Matrix.mul_assoc]
      rw [← Matrix.mul_assoc P P V, hP]
    _ = Vᴴ * V := by
      rw [← Matrix.add_mul, ← Matrix.mul_add]
      simp [P]
    _ = 1 := hV

omit [DecidableEq n] in
/-- A right singular vector of one cross-Gram matrix is an eigenvector of the
other Gram matrix with the complementary squared singular value. -/
lemma paired_singular_values {C : Matrix p q ℝ} {R : Matrix n q ℝ} [Fintype q]
    {v : q → ℝ} (hv : v ≠ 0) {σ μ : ℝ}
    (h : Cᴴ * C + Rᴴ * R = 1)
    (hc : (Cᴴ * C) *ᵥ v = σ ^ 2 • v) (hr : (Rᴴ * R) *ᵥ v = μ ^ 2 • v) :
    σ ^ 2 + μ ^ 2 = 1 := by
  obtain ⟨i, hi⟩ := Function.ne_iff.mp hv
  have hv' := congrArg (fun A : Matrix q q ℝ ↦ (A *ᵥ v) i) h
  simp only [Matrix.add_mulVec, Matrix.one_mulVec, hc, hr, Pi.add_apply, Pi.smul_apply,
    smul_eq_mul] at hv'
  apply (mul_right_cancel₀ hi : (σ ^ 2 + μ ^ 2) * v i = 1 * v i → _)
  simpa [add_mul] using hv'

theorem principal_angles_variation (s c : ℝ → ℝ) (ds dc t : ℝ)
    (hs : HasDerivAt s ds t) (hc : HasDerivAt c dc t)
    (hs₁ : s t ≠ -1) (hs₂ : s t ≠ 1) (hc₁ : c t ≠ -1) (hc₂ : c t ≠ 1) :
    HasDerivAt (fun x ↦ Real.arcsin (s x)) (ds / √(1 - s t ^ 2)) t ∧
    HasDerivAt (fun x ↦ Real.arccos (c x)) (-dc / √(1 - c t ^ 2)) t := by
  constructor
  · simpa [Function.comp_def, div_eq_mul_inv, mul_comm] using (Real.hasDerivAt_arcsin hs₁ hs₂).comp t hs
  · simpa [Function.comp_def, div_eq_mul_inv, mul_comm] using (Real.hasDerivAt_arccos hc₁ hc₂).comp t hc

end Structax.SymplecticAngles
