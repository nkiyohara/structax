module

public import Structax.BlockBanded
public import Structax.Dense
public import Structax.Spectral
public import Structax.Derivatives

public section

/-! # Odd-even elimination and compact Hermitian spectra

The elimination identities apply after permuting into even and odd block rows.
They justify each stage independently of the number of levels or the block size.
-/

open scoped Matrix Topology

namespace Structax.BandedSpectral

variable {R m n : Type*} [Field R]
variable [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n]

omit [DecidableEq m] in
/-- Independent odd pivots and the even Schur complement solve the original system. -/
theorem block_cyclic_solve
    (A : Matrix m m R) (B : Matrix m n R) (C : Matrix n m R) (D : Matrix n n R)
    (a x : m → R) (b : n → R) (hD : IsUnit D)
    (h : (A - B * D⁻¹ * C) *ᵥ x = a - B *ᵥ (D⁻¹ *ᵥ b)) :
    Matrix.fromBlocks A B C D *ᵥ Sum.elim x (D⁻¹ *ᵥ (b - C *ᵥ x)) = Sum.elim a b :=
  Structax.BlockBanded.cyclic_reduction A B C D a x b hD h

omit [DecidableEq m] in
/-- Reblocking scalar bands uses the identical odd-even solve identity. -/
theorem scalar_cyclic_solve
    (A : Matrix m m R) (B : Matrix m n R) (C : Matrix n m R) (D : Matrix n n R)
    (a x : m → R) (b : n → R) (hD : IsUnit D)
    (h : (A - B * D⁻¹ * C) *ᵥ x = a - B *ᵥ (D⁻¹ *ᵥ b)) :
    Matrix.fromBlocks A B C D *ᵥ Sum.elim x (D⁻¹ *ᵥ (b - C *ᵥ x)) = Sum.elim a b :=
  block_cyclic_solve A B C D a x b hD h

/-- The determinant multiplies the odd pivots and the even Schur determinant. -/
theorem block_cyclic_det
    (A : Matrix m m R) (B : Matrix m n R) (C : Matrix n m R) (D : Matrix n n R)
    [Invertible D] :
    (Matrix.fromBlocks A B C D).det = D.det * (A - B * ⅟D * C).det :=
  Matrix.det_fromBlocks₂₂ A B C D

/-- The same determinant identity holds for groups of scalar rows. -/
theorem scalar_cyclic_det
    (A : Matrix m m R) (B : Matrix m n R) (C : Matrix n m R) (D : Matrix n n R)
    [Invertible D] :
    (Matrix.fromBlocks A B C D).det = D.det * (A - B * ⅟D * C).det :=
  block_cyclic_det A B C D

/-- The reverse pass recovers both diagonal and off-diagonal inverse blocks. -/
theorem block_cyclic_selected
    (A : Matrix m m R) (B : Matrix m n R) (C : Matrix n m R) (D : Matrix n n R)
    [Invertible D] [Invertible (A - B * ⅟D * C)]
    [Invertible (Matrix.fromBlocks A B C D)] :
    ⅟(Matrix.fromBlocks A B C D) =
      Matrix.fromBlocks (⅟(A - B * ⅟D * C)) (-(⅟(A - B * ⅟D * C) * B * ⅟D))
        (-(⅟D * C * ⅟(A - B * ⅟D * C)))
        (⅟D + ⅟D * C * ⅟(A - B * ⅟D * C) * B * ⅟D) :=
  Matrix.invOf_fromBlocks₂₂_eq A B C D

/-- Compact band reduction preserves the full diagonal spectrum. -/
theorem banded_eigenvalues {𝕜 : Type*} [RCLike 𝕜]
    (Q : Matrix n n 𝕜) (d : n → 𝕜) (hQ : IsUnit Q) :
    (Q * Matrix.diagonal d * Q⁻¹).charpoly =
      ∏ i, (Polynomial.X - Polynomial.C (d i)) :=
  Structax.Spectral.eigvals_from_eigen Q d hQ

/-- A Hermitian band operator has a real spectrum and a unitary basis. -/
theorem banded_eigenbasis {𝕜 : Type*} [RCLike 𝕜]
    (A : Matrix n n 𝕜) (hA : A.IsHermitian) :
    ∃ (Q : Matrix n n 𝕜) (d : n → ℝ), Q * Qᴴ = 1 ∧
      A = Q * Matrix.diagonal (RCLike.ofReal ∘ d) * Qᴴ :=
  Structax.Dense.eigh A hA

omit [DecidableEq n] in
/-- A root of the secular equation supplies an eigenvector of the rank-one update.
The premise `(dᵢ - λ) vᵢ = zᵢ` is the rational eigenvector formula off the poles. -/
theorem secular_eigenvalues [StarRing R]
    (d z v : n → R) (ρ e : R)
    (hv : ∀ i, (d i - e) * v i = z i)
    (hroot : 1 + ρ * ∑ j, star (z j) * v j = 0) :
    (fun i ↦ d i * v i + ρ * z i * (∑ j, star (z j) * v j)) =
      (fun i ↦ e * v i) := by
  funext i
  have hz : ρ * ∑ j, star (z j) * v j = -1 := by
    exact eq_neg_of_add_eq_zero_right hroot
  calc
    d i * v i + ρ * z i * (∑ j, star (z j) * v j) =
        d i * v i + z i * (ρ * ∑ j, star (z j) * v j) := by ring
    _ = d i * v i - z i := by rw [hz]; ring
    _ = e * v i := by rw [← hv i]; ring

/-- Once secular columns satisfy the spectral equation, a unitary basis reconstructs
both positive and negative Hermitian rank updates. -/
theorem secular_eigenbasis [StarRing R]
    (A Q : Matrix n n R) (d : n → R)
    (hQ : Q * Qᴴ = 1) (hAQ : A * Q = Q * Matrix.diagonal d) :
    A = Q * Matrix.diagonal d * Qᴴ := by
  rw [← hAQ, Matrix.mul_assoc, hQ, Matrix.mul_one]

/-- The inverse equation differentiates to minus the inverse sandwich. -/
theorem selected_variation (A H : Matrix n n R) (hA : IsUnit A) :
    A * (-(A⁻¹ * H * A⁻¹)) + H * A⁻¹ = 0 := by
  rw [Matrix.mul_neg, ← Matrix.mul_assoc, ← Matrix.mul_assoc,
    Matrix.mul_nonsing_inv A (A.isUnit_iff_isUnit_det.mp hA), Matrix.one_mul,
    neg_add_cancel]


/-- Jacobi's formula needs only inverse entries paired with nonzero band directions.
The selected entries may be recovered by the block cyclic reverse recurrence. -/
theorem selected_logdet_variation (A H S : Matrix n n ℂ)
    (hreal : A.det.im = 0) (hpos : 0 < A.det.re)
    (hselected : ∀ i j, H j i ≠ 0 → S i j = A⁻¹ i j) :
    HasDerivAt (fun t : ℝ ↦ Real.log (A + t • H).det.re) (S * H).trace.re 0 := by
  have heq : (S * H).trace = (A⁻¹ * H).trace := by
    unfold Matrix.trace Matrix.diag
    apply Finset.sum_congr rfl
    intro i _
    simp only [Matrix.mul_apply]
    apply Finset.sum_congr rfl
    intro j _
    by_cases h : H j i = 0
    · simp [h]
    · rw [hselected i j h]
  rw [heq]
  exact Structax.Derivatives.logdet A H hreal hpos


omit [DecidableEq n] in
/-- Eigenvalue derivatives follow the spectral equation, not numerical iterations. -/
theorem spectral_variation {𝕜 : Type*} [RCLike 𝕜]
    (A : ℝ → Matrix n n 𝕜) (x : ℝ → n → 𝕜) (e : ℝ → 𝕜) (t : ℝ)
    (dA : Matrix n n 𝕜) (dx z : n → 𝕜) (de : 𝕜)
    (hA : HasMatrixDerivAt A dA t) (hx : ∀ i, HasDerivAt (fun u ↦ x u i) (dx i) t)
    (he : HasDerivAt e de t)
    (hr : ∀ᶠ u in 𝓝 t, A u *ᵥ x u = e u • x u)
    (hl : z ᵥ* A t = e t • z) (hz : z ⬝ᵥ x t = 1) :
    HasDerivAt e (z ⬝ᵥ (dA *ᵥ x t)) t :=
  Structax.Derivatives.eigvals A x e t dA dx z de hA hx he hr hl hz

end Structax.BandedSpectral
