module

public import Structax.Derivatives
public import Structax.Structured

public section

open scoped Matrix

namespace Structax.BlockBandedDeriv

variable {n : Type*} [Fintype n]

/-- Only inverse entries opposite the support of the direction contribute to Jacobi's trace. -/
lemma supported_trace (A H : Matrix n n ℂ) (support : n → n → Prop)
    [DecidableRel support] (hH : ∀ i j, ¬ support i j → H i j = 0) :
    (A * H).trace = ∑ i, ∑ j ∈ Finset.univ.filter (fun j ↦ support j i), A i j * H j i := by
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply]
  apply Finset.sum_congr rfl
  intro i _
  symm
  apply Finset.sum_filter_of_ne
  intro j _ h
  by_contra hs
  exact h (by rw [hH j i hs, mul_zero])

/-- A band-supported direction needs only selected inverse entries for the real log determinant. -/
theorem band_logdet [DecidableEq n] (A H : Matrix n n ℂ) (support : n → n → Prop)
    [DecidableRel support] (hH : ∀ i j, ¬ support i j → H i j = 0)
    (hreal : A.det.im = 0) (hpos : 0 < A.det.re) :
    HasDerivAt (fun t : ℝ ↦ Real.log (A + t • H).det.re)
      (∑ i, ∑ j ∈ Finset.univ.filter (fun j ↦ support j i), A⁻¹ i j * H j i).re 0 := by
  simpa only [supported_trace A⁻¹ H support hH] using Structax.Derivatives.logdet A H hreal hpos

/-- The same selected entries give both log magnitude and complex unit-phase derivatives. -/
theorem band_slogdet [DecidableEq n] (A H : Matrix n n ℂ) (support : n → n → Prop)
    [DecidableRel support] (hH : ∀ i j, ¬ support i j → H i j = 0) (hA : A.det ≠ 0) :
    let d := fun t : ℝ ↦ (A + t • H).det
    let v := ∑ i, ∑ j ∈ Finset.univ.filter (fun j ↦ support j i), A⁻¹ i j * H j i
    HasDerivAt (fun t ↦ Real.log ‖d t‖) v.re 0 ∧
    HasDerivAt (fun t ↦ d t / (‖d t‖ : ℂ))
      ((A.det / (‖A.det‖ : ℂ)) * Complex.I * (v.im : ℂ)) 0 := by
  simpa only [supported_trace A⁻¹ H support hH] using Structax.Derivatives.slogdet A H hA

lemma triangular_curve_det [LinearOrder n] (A H : Matrix n n ℂ)
    (h : (A.IsUpperTriangular ∧ H.IsUpperTriangular) ∨
      (A.IsLowerTriangular ∧ H.IsLowerTriangular)) (t : ℝ) :
    (A + t • H).det = (Matrix.diagonal A.diag + t • Matrix.diagonal H.diag).det := by
  have ht : (A + t • H).IsUpperTriangular ∨ (A + t • H).IsLowerTriangular := by
    rcases h with ⟨ha, hh⟩ | ⟨ha, hh⟩
    · left
      intro i j hij
      simp [ha hij, hh hij]
    · right
      intro i j hij
      simp [ha hij, hh hij]
  rw [Structax.Structured.banded_triangular_det _ ht]
  rw [← Matrix.diagonal_smul, Matrix.diagonal_add, Matrix.det_diagonal]
  rfl

lemma diagonal_trace [DecidableEq n] (A H : Matrix n n ℂ) (hd : ∀ i, A i i ≠ 0) :
    ((Matrix.diagonal A.diag)⁻¹ * Matrix.diagonal H.diag).trace =
      ∑ i, H i i / A i i := by
  have hi : (Matrix.diagonal A.diag)⁻¹ = Matrix.diagonal (fun i ↦ (A i i)⁻¹) := by
    apply Matrix.inv_eq_left_inv
    simp [Matrix.diagonal_mul_diagonal, Matrix.diag, hd]
  rw [hi]
  simp [Matrix.trace, div_eq_mul_inv, mul_comm, Matrix.diag]

/-- A triangular log determinant varies only through its diagonal, in either orientation. -/
theorem triangular_logdet [LinearOrder n] (A H : Matrix n n ℂ)
    (h : (A.IsUpperTriangular ∧ H.IsUpperTriangular) ∨
      (A.IsLowerTriangular ∧ H.IsLowerTriangular))
    (hreal : A.det.im = 0) (hpos : 0 < A.det.re) :
    HasDerivAt (fun t : ℝ ↦ Real.log (A + t • H).det.re)
      (∑ i, H i i / A i i).re 0 := by
  have h0 : A.det = (Matrix.diagonal A.diag).det := by
    simpa using triangular_curve_det A H h 0
  have hz : A.det ≠ 0 := fun hz ↦ hpos.ne' (by simp [hz])
  have hd : ∀ i, A i i ≠ 0 := by
    simpa [Matrix.det_diagonal, Matrix.diag, Finset.prod_ne_zero_iff] using
      (h0 ▸ hz : (Matrix.diagonal A.diag).det ≠ 0)
  simpa only [← triangular_curve_det A H h, diagonal_trace A H hd] using
    Structax.Derivatives.logdet (Matrix.diagonal A.diag) (Matrix.diagonal H.diag)
      (h0 ▸ hreal) (h0 ▸ hpos)

/-- Triangular log magnitude and phase derivatives require only diagonal ratios. -/
theorem triangular_slogdet [LinearOrder n] (A H : Matrix n n ℂ)
    (h : (A.IsUpperTriangular ∧ H.IsUpperTriangular) ∨
      (A.IsLowerTriangular ∧ H.IsLowerTriangular)) (hA : A.det ≠ 0) :
    let d := fun t : ℝ ↦ (A + t • H).det
    let v := ∑ i, H i i / A i i
    HasDerivAt (fun t ↦ Real.log ‖d t‖) v.re 0 ∧
    HasDerivAt (fun t ↦ d t / (‖d t‖ : ℂ))
      ((A.det / (‖A.det‖ : ℂ)) * Complex.I * (v.im : ℂ)) 0 := by
  have h0 : A.det = (Matrix.diagonal A.diag).det := by
    simpa using triangular_curve_det A H h 0
  have hd : ∀ i, A i i ≠ 0 := by
    simpa [Matrix.det_diagonal, Matrix.diag, Finset.prod_ne_zero_iff] using
      (h0 ▸ hA : (Matrix.diagonal A.diag).det ≠ 0)
  simpa only [← triangular_curve_det A H h, ← h0, diagonal_trace A H hd] using
    Structax.Derivatives.slogdet (Matrix.diagonal A.diag) (Matrix.diagonal H.diag)
      (h0 ▸ hA : (Matrix.diagonal A.diag).det ≠ 0)

end Structax.BlockBandedDeriv
