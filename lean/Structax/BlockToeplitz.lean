module

public import Structax.Toeplitz
public import Mathlib.Analysis.Matrix.Order
public import Structax.Spectral
public import Structax.SamplingLsq
public import Mathlib.LinearAlgebra.Matrix.Charpoly.Basic
public import Mathlib.Algebra.BigOperators.Intervals

public section

/-! # Multilevel Toeplitz actions and inverse statistics

The Fourier identities below are stated for a unitary transform and its block
symbol, so they apply to a tensor product DFT with arbitrary matrix blocks.
The innovations identities use a whitening factor and its covariance equation.
The inverse-diagonal identity assumes a bilinear Gohberg–Semencul representation.
`Structax.Toeplitz` proves the Hermitian specialization.
-/

open scoped Matrix BigOperators ComplexOrder

namespace Structax.BlockToeplitz

/-- Diagonal entries of a Gohberg–Semencul representation are differences of
products of paired triangle rows; triangular support reduces these to prefixes. -/
theorem inverse_diagonal {R n : Type*} [Field R] [Fintype n] [DecidableEq n]
    (T L U M V : Matrix n n R) (d : R)
    (hGS : T⁻¹ = d • (L * U - M * V)) (i : n) :
    T⁻¹ i i = d * ∑ j, (L i j * U j i - M i j * V j i) := by
  rw [hGS]
  simp only [Matrix.smul_apply, Matrix.sub_apply, Matrix.mul_apply, smul_eq_mul,
    Finset.sum_sub_distrib]

/-- The inverse trace is the sum of the inverse diagonal, without constructing
any of its off-diagonal entries. -/
theorem inverse_trace {R n : Type*} [CommRing R] [Fintype n] [DecidableEq n]
    (T : Matrix n n R) (d : n → R) (hd : ∀ i, T⁻¹ i i = d i) :
    T⁻¹.trace = ∑ i, d i := by
  simp only [Matrix.trace, Matrix.diag_apply, hd]

/-- If W whitens T, its inverse is an exact covariance root, and Wᴴ is an
inverse covariance root. This is the algebra used by the innovations recurrence. -/
theorem innovations_covariance {R n : Type*} [Field R] [StarRing R]
    [Fintype n] [DecidableEq n] (W T : Matrix n n R)
    (hW : IsUnit W) (hwhite : W * T * Wᴴ = 1) :
    W⁻¹ * W⁻¹ᴴ = T ∧ Wᴴ * W = T⁻¹ := by
  have hleft : W⁻¹ * W = 1 := Matrix.nonsing_inv_mul _ (W.isUnit_iff_isUnit_det.mp hW)
  have hright : W * W⁻¹ = 1 := Matrix.mul_nonsing_inv _ (W.isUnit_iff_isUnit_det.mp hW)
  have hstar : Wᴴ * W⁻¹ᴴ = 1 := by
    simpa using congrArg Matrix.conjTranspose hleft
  have hcov : W⁻¹ * W⁻¹ᴴ = T := by
    calc
      W⁻¹ * W⁻¹ᴴ = W⁻¹ * (W * T * Wᴴ) * W⁻¹ᴴ := by rw [hwhite]; simp
      _ = T := by simp only [Matrix.mul_assoc, hstar, Matrix.mul_one]; rw [← Matrix.mul_assoc, hleft, Matrix.one_mul]
  refine ⟨hcov, ?_⟩
  symm
  apply Matrix.inv_eq_left_inv
  calc
    Wᴴ * W * T = Wᴴ * W * (W⁻¹ * W⁻¹ᴴ) := by rw [hcov]
    _ = Wᴴ * (W * W⁻¹) * W⁻¹ᴴ := by simp [Matrix.mul_assoc]
    _ = 1 := by rw [hright, Matrix.mul_one, hstar]

/-- Restricting an embedding root restricts its covariance to the principal block. -/
theorem embedding_covariance {R m n : Type*} [CommRing R] [StarRing R]
    [Fintype m] [Fintype n] (P : Matrix m n R) (S C : Matrix n n R)
    (hC : S * Sᴴ = C) :
    (P * S) * (P * S)ᴴ = P * C * Pᴴ := by
  simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc]
  rw [← Matrix.mul_assoc S, hC]

/-- Applying an inverse covariance to a covariance perturbation samples precision. -/
theorem precision_covariance {R n : Type*} [CommRing R] [StarRing R]
    [Fintype n] [DecidableEq n] (T : Matrix n n R)
    (hT : T.IsHermitian) (hdet : IsUnit T.det) :
    T⁻¹ * T * T⁻¹ᴴ = T⁻¹ :=
  Structax.SamplingLsq.perturb_and_map T hT hdet

/-- Lag zero supplies every diagonal block, for signed and modular coordinates. -/
theorem lag_diagonal {G b R : Type*} [AddGroup G]
    (h : G → Matrix b b R) (i : G) (j : b) :
    h (i - i) j j = h 0 j j := by rw [sub_self]

/-- The trace repeats the zero-lag block trace once at each grid coordinate. -/
theorem lag_trace {G b R : Type*} [AddGroup G] [Fintype G] [Fintype b]
    [AddCommMonoid R] (h : G → Matrix b b R) :
    (Matrix.of fun i j : G × b ↦ h (i.1 - j.1) i.2 j.2).trace =
      Fintype.card G • (h 0).trace := by
  simp [Matrix.trace, Fintype.sum_prod_type]

/-- Regrouping squared entries by lag gives the multiplicity-weighted Frobenius
norm. The finite domain may be a rectangle or a periodic grid. -/
theorem lag_frobenius {I G : Type*} [Fintype I] [Fintype G] [DecidableEq G]
    (lag : I → G) (energy : G → ℝ) :
    (∑ i, energy (lag i)) = ∑ g, (Finset.univ.filter fun i ↦ lag i = g).card * energy g := by
  classical
  have h := Finset.sum_fiberwise (s := (Finset.univ : Finset I)) lag (fun i ↦ energy (lag i))
  rw [← h]
  apply Finset.sum_congr rfl
  intro g _
  simp only [Finset.sum_filter]
  have he : ∀ i, (if lag i = g then energy (lag i) else 0) =
      if lag i = g then energy g else 0 := by intro i; split_ifs with hi <;> simp_all
  simp_rw [he]
  rw [← Finset.sum_filter]
  simp

/-- Inverse Fourier blocks solve the original operator after unitary changes of basis. -/
theorem fourier_solve {R n : Type*} [Field R] [StarRing R]
    [Fintype n] [DecidableEq n] (F D : Matrix n n R)
    (hF : Fᴴ * F = 1) (hD : IsUnit D) :
    (Fᴴ * D * F) * (Fᴴ * D⁻¹ * F) = 1 := by
  have hFF : F * Fᴴ = 1 := mul_eq_one_comm.mp hF
  have hDD : D * D⁻¹ = 1 := Matrix.mul_nonsing_inv _ (D.isUnit_iff_isUnit_det.mp hD)
  calc
    (Fᴴ * D * F) * (Fᴴ * D⁻¹ * F) = Fᴴ * D * (F * Fᴴ) * D⁻¹ * F := by simp [Matrix.mul_assoc]
    _ = Fᴴ * (D * D⁻¹) * F := by rw [hFF]; simp [Matrix.mul_assoc]
    _ = 1 := by rw [hDD]; simpa using hF

/-- A unitary change of basis preserves the determinant. -/
theorem fourier_det {R n : Type*} [CommRing R] [StarRing R]
    [Fintype n] [DecidableEq n] (F D : Matrix n n R) (hF : Fᴴ * F = 1) :
    (Fᴴ * D * F).det = D.det := by
  have hd := congrArg Matrix.det hF
  simp only [Matrix.det_mul, Matrix.det_one] at hd
  rw [Matrix.det_mul, Matrix.det_mul]
  calc
    Fᴴ.det * D.det * F.det = D.det * (Fᴴ.det * F.det) := by ring
    _ = D.det := by rw [hd, mul_one]

/-- Flat Fourier magnitudes turn the inverse diagonal into a frequency average. -/
theorem fourier_inverse_diagonal {R n : Type*} [CommRing R] [StarRing R]
    [Fintype n] [DecidableEq n] (F : Matrix n n R) (d : n → R) (w : R)
    (hflat : ∀ i j, star (F j i) * F j i = w) (i : n) :
    (Fᴴ * Matrix.diagonal d * F) i i = w * ∑ j, d j := by
  rw [Matrix.mul_apply]
  simp only [Matrix.mul_diagonal, Matrix.conjTranspose_apply]
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro j _
  calc
    star (F j i) * d j * F j i = (star (F j i) * F j i) * d j := by ring
    _ = w * d j := by rw [hflat]

/-- Fourier root blocks give the covariance after transforming back. -/
theorem fourier_covariance {R n : Type*} [CommRing R] [StarRing R]
    [Fintype n] [DecidableEq n] (F S D : Matrix n n R)
    (hF : Fᴴ * F = 1) (hS : S * Sᴴ = D) :
    (Fᴴ * S * F) * (Fᴴ * S * F)ᴴ = Fᴴ * D * F := by
  have hFF : F * Fᴴ = 1 := mul_eq_one_comm.mp hF
  simp only [Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose]
  rw [← Matrix.mul_assoc Fᴴ Sᴴ F]
  calc
    Fᴴ * S * F * (Fᴴ * Sᴴ * F) = Fᴴ * S * (F * Fᴴ) * Sᴴ * F := by simp [Matrix.mul_assoc]
    _ = Fᴴ * (S * Sᴴ) * F := by rw [hFF]; simp [Matrix.mul_assoc]
    _ = Fᴴ * D * F := by rw [hS]

/-- A unitary Fourier change of basis preserves the characteristic polynomial. -/
theorem fourier_eigenvalues {R n : Type*} [CommRing R] [StarRing R]
    [Fintype n] [DecidableEq n] (F D : Matrix n n R) (hF : Fᴴ * F = 1) :
    (Fᴴ * D * F).charpoly = D.charpoly := by
  have hFF : F * Fᴴ = 1 := mul_eq_one_comm.mp hF
  rw [Matrix.charpoly_mul_comm, ← Matrix.mul_assoc, hFF, Matrix.one_mul]

/-- Fourier block diagonalization preserves the squared singular spectrum. -/
theorem fourier_singular_values {R n : Type*} [CommRing R] [StarRing R]
    [Fintype n] [DecidableEq n] (F D : Matrix n n R) (hF : Fᴴ * F = 1) :
    ((Fᴴ * D * F)ᴴ * (Fᴴ * D * F)).charpoly = (Dᴴ * D).charpoly := by
  have hFF : F * Fᴴ = 1 := mul_eq_one_comm.mp hF
  have hgram : (Fᴴ * D * F)ᴴ * (Fᴴ * D * F) = Fᴴ * (Dᴴ * D) * F := by
    simp only [Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose]
    rw [← Matrix.mul_assoc Fᴴ Dᴴ F]
    calc
      Fᴴ * Dᴴ * F * (Fᴴ * D * F) = Fᴴ * Dᴴ * (F * Fᴴ) * D * F := by simp [Matrix.mul_assoc]
      _ = Fᴴ * (Dᴴ * D) * F := by rw [hFF]; simp [Matrix.mul_assoc]
  rw [hgram]
  exact fourier_eigenvalues F (Dᴴ * D) hF

/-- Addition of operators in a common Fourier basis adds their symbols. -/
theorem fourier_add {R n : Type*} [Semiring R] [StarRing R] [Fintype n]
    (F A B : Matrix n n R) :
    Fᴴ * A * F + Fᴴ * B * F = Fᴴ * (A + B) * F := by
  simp [Matrix.mul_add, Matrix.add_mul]

/-- Products of operators in a common Fourier basis multiply their symbols. -/
theorem fourier_product {R n : Type*} [CommRing R] [StarRing R]
    [Fintype n] [DecidableEq n] (F A B : Matrix n n R) (hF : Fᴴ * F = 1) :
    (Fᴴ * A * F) * (Fᴴ * B * F) = Fᴴ * (A * B) * F := by
  have hFF : F * Fᴴ = 1 := mul_eq_one_comm.mp hF
  calc
    (Fᴴ * A * F) * (Fᴴ * B * F) = Fᴴ * A * (F * Fᴴ) * B * F := by simp [Matrix.mul_assoc]
    _ = Fᴴ * (A * B) * F := by rw [hFF]; simp [Matrix.mul_assoc]

/-- Entrywise multiplication multiplies signed Toeplitz lag coordinates. -/
theorem hadamard_toeplitz {R : Type*} [Mul R] (c d : ℤ → R) (n : ℕ) :
    (Structax.toeplitzMatrix c n) ⊙ (Structax.toeplitzMatrix d n) =
      Structax.toeplitzMatrix (fun lag ↦ c lag * d lag) n := rfl

/-- Any common lag map, including signed and modular multilevel block lags,
commutes with entrywise multiplication. -/
theorem hadamard_lags {R m n L : Type*} [Mul R]
    (lag : m → n → L) (c d : L → R) :
    (Matrix.of fun i j ↦ c (lag i j)) ⊙ (Matrix.of fun i j ↦ d (lag i j)) =
      Matrix.of (fun i j ↦ c (lag i j) * d (lag i j)) := rfl

/-- Transpose symmetry is preserved by entrywise multiplication. -/
theorem hadamard_symmetric {R n : Type*} [Mul R] (A B : Matrix n n R)
    (hA : A.IsSymm) (hB : B.IsSymm) : (A ⊙ B).IsSymm := by
  change (A ⊙ B)ᵀ = A ⊙ B
  rw [Matrix.transpose_hadamard, hA.eq, hB.eq]

/-- The Schur product theorem: a Hadamard product is a principal submatrix
of the Kronecker product along the diagonal coordinate embedding. -/
theorem hadamard_posSemidef {𝕜 n : Type*} [RCLike 𝕜]
    (A B : Matrix n n 𝕜) (hA : A.PosSemidef) (hB : B.PosSemidef) :
    (A ⊙ B).PosSemidef := by
  exact (hA.kronecker hB).submatrix (fun i ↦ (i, i))

/-- The same coordinate embedding is injective, preserving strict positivity. -/
theorem hadamard_posDef {𝕜 n : Type*} [RCLike 𝕜]
    (A B : Matrix n n 𝕜) (hA : A.PosDef) (hB : B.PosDef) :
    (A ⊙ B).PosDef := by
  exact (hA.kronecker hB).submatrix (e := fun i : n ↦ (i, i))
    (fun _ _ h ↦ congrArg Prod.fst h)

end Structax.BlockToeplitz
