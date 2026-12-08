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
The inverse-diagonal identity consumes the general bilinear Gohberg–Semencul
representation proved below; the Hermitian specialization is also available in
`Structax.Toeplitz`.
-/

open scoped Matrix BigOperators ComplexOrder

namespace Structax.BlockToeplitz

/-- Reversing a finite prefix does not change its sum. -/
lemma prefix_reverse {R : Type*} [AddCommMonoid R] (f : ℕ → R) (i : ℕ) :
    (∑ j ∈ Finset.range (i + 1), f (i - j)) = ∑ j ∈ Finset.range (i + 1), f j := by
  simpa using Finset.sum_range_reflect f (i + 1)

/-- A first entry and successive differences determine the prefix-sum diagonal. -/
lemma diagonal_prefix {R : Type*} [AddCommMonoid R] (d f : ℕ → R)
    (hzero : d 0 = f 0) (hstep : ∀ i, d (i + 1) = d i + f (i + 1)) (i : ℕ) :
    d i = ∑ j ∈ Finset.range (i + 1), f j := by
  induction i with
  | zero => simpa using hzero
  | succ i ih =>
      rw [hstep, ih]
      exact (Finset.sum_range_succ f (i + 1)).symm

lemma deleted_inverse {R : Type*} [Field R] {n : ℕ}
    (T X : Matrix (Fin (n + 1)) (Fin (n + 1)) R) (hTX : T * X = 1)
    (e : Fin (n + 1)) (f : Fin n → Fin (n + 1)) (hf : Function.Injective f)
    (he : ∀ i, f i ≠ e) (hx : X e e ≠ 0)
    (hsum : ∀ g : Fin (n + 1) → R, ∑ i, g i = g e + ∑ i, g (f i)) :
    (T.submatrix f f)⁻¹ =
      Matrix.of fun i j ↦ X (f i) (f j) - X (f i) e / X e e * X e (f j) := by
  apply Matrix.inv_eq_right_inv
  ext i j
  have hc : (∑ k : Fin n, T (f i) (f k) * X (f k) e) = -(T (f i) e * X e e) := by
    have h := congrFun (congrFun hTX (f i)) e
    rw [Matrix.mul_apply, hsum, Matrix.one_apply_ne (he i)] at h
    exact eq_neg_of_add_eq_zero_right h
  have hr := congrFun (congrFun hTX (f i)) (f j)
  rw [Matrix.mul_apply, hsum] at hr
  simp only [Matrix.one_apply, hf.eq_iff] at hr
  rw [Matrix.mul_apply, Matrix.one_apply]
  simp only [Matrix.submatrix_apply, Matrix.of_apply, mul_sub, Finset.sum_sub_distrib]
  simp_rw [div_eq_mul_inv, ← mul_assoc]
  rw [← Finset.sum_mul, ← Finset.sum_mul, hc, ← hr]
  field_simp
  ring

/-- Toeplitz inverses are persymmetric, including for complex non-Hermitian entries. -/
lemma inverse_persymmetric {R : Type*} [Field R] (c : ℤ → R) (n : ℕ) :
    let X := (Structax.toeplitzMatrix c n)⁻¹
    ∀ i j, X i j = X j.rev i.rev := by
  dsimp only
  have h : (Structax.toeplitzMatrix c n).transpose.submatrix Fin.revPerm Fin.revPerm =
      Structax.toeplitzMatrix c n := by
    ext i j
    change c ((j.rev.val : ℤ) - i.rev.val) = c ((i.val : ℤ) - j.val)
    congr 1
    simp only [Fin.val_rev]
    omega
  have hi := congrArg (fun A : Matrix (Fin n) (Fin n) R ↦ A⁻¹) h
  rw [Matrix.inv_submatrix_equiv, ← Matrix.transpose_nonsing_inv] at hi
  intro i j
  exact (congrFun (congrFun hi i) j).symm

/-- A product of lower and upper Toeplitz triangles has a rank-one diagonal shift. -/
lemma triangle_product_step {R : Type*} [Semiring R] {n : ℕ}
    (x y : Fin (n + 1) → R) (i j : Fin n) :
    (Structax.lowerToeplitz x * (Structax.lowerToeplitz y)ᵀ) i.succ j.succ =
      (Structax.lowerToeplitz x * (Structax.lowerToeplitz y)ᵀ) i.castSucc j.castSucc +
      x i.succ * y j.succ := by
  have hshift (p : Fin (n + 1) → R) (a b : Fin n) :
      Structax.lowerToeplitz p a.succ b.succ = Structax.lowerToeplitz p a.castSucc b.castSucc := by
    have hle : b.succ ≤ a.succ ↔ b.castSucc ≤ a.castSucc := by
      change b.val + 1 ≤ a.val + 1 ↔ b.val ≤ a.val
      omega
    simp [Structax.lowerToeplitz, hle, Nat.add_sub_add_right]
  have hlast (p : Fin (n + 1) → R) (a : Fin n) :
      Structax.lowerToeplitz p a.castSucc (Fin.last n) = 0 := by
    simp [Structax.lowerToeplitz]
  have hfirst (p : Fin (n + 1) → R) (a : Fin (n + 1)) :
      Structax.lowerToeplitz p a 0 = p a := by simp [Structax.lowerToeplitz]
  rw [Matrix.mul_apply, Fin.sum_univ_succ, Matrix.mul_apply, Fin.sum_univ_castSucc]
  simp only [Matrix.transpose_apply, hfirst, hshift, hlast, zero_mul, zero_add, add_comm]

/-- The bilinear Gohberg–Semencul formula; no Hermitian assumption is needed.
The second upper triangle starts with zero followed by x[n-1], ..., x[1]. -/
lemma general_gohberg_semencul {R : Type*} [Field R] {n : ℕ} (c : ℤ → R)
    (hT : IsUnit (Structax.toeplitzMatrix c (n + 1)))
    (hx : (Structax.toeplitzMatrix c (n + 1))⁻¹ 0 0 ≠ 0) :
    let X := (Structax.toeplitzMatrix c (n + 1))⁻¹
    let x := X.col 0
    let y := X.col (Fin.last n)
    let u := fun i : Fin (n + 1) ↦ y i.rev
    let q := Fin.cons 0 (fun i : Fin n ↦ y i.castSucc)
    let v := Fin.cons 0 (fun i : Fin n ↦ x i.castSucc.rev)
    X = (x 0)⁻¹ • (Structax.lowerToeplitz x * (Structax.lowerToeplitz u)ᵀ -
      Structax.lowerToeplitz q * (Structax.lowerToeplitz v)ᵀ) := by
  dsimp only
  let T := Structax.toeplitzMatrix c (n + 1)
  let X := T⁻¹
  let x := X.col 0
  let y := X.col (Fin.last n)
  let u := fun i : Fin (n + 1) ↦ y i.rev
  let q : Fin (n + 1) → R := Fin.cons 0 (fun i ↦ y i.castSucc)
  let v : Fin (n + 1) → R := Fin.cons 0 (fun i ↦ x i.castSucc.rev)
  let d := (x 0)⁻¹
  let F := d • (Structax.lowerToeplitz x * (Structax.lowerToeplitz u)ᵀ -
      Structax.lowerToeplitz q * (Structax.lowerToeplitz v)ᵀ)
  have hpers (i j) : X i j = X j.rev i.rev := inverse_persymmetric c (n + 1) i j
  have hlast : X (Fin.last n) (Fin.last n) = x 0 := by
    simpa [x] using hpers (Fin.last n) (Fin.last n)
  have hrow (j) : X 0 j = u j := by simpa [u, y] using hpers 0 j
  have hrowlast (j) : X (Fin.last n) j = x j.rev := by
    simpa [x] using hpers (Fin.last n) j
  have hu : u 0 = x 0 := by simpa [x] using (hrow 0).symm
  have hx' : x 0 ≠ 0 := hx
  have hTX : T * X = 1 := Matrix.mul_nonsing_inv _ (T.isUnit_iff_isUnit_det.mp hT)
  have hminor : T.submatrix Fin.succ Fin.succ = T.submatrix Fin.castSucc Fin.castSucc := by
    ext i j
    change c (((i.val + 1 : ℕ) : ℤ) - ((j.val + 1 : ℕ) : ℤ)) = c ((i.val : ℤ) - j.val)
    congr 1
    push_cast
    ring
  have hstep (i j : Fin n) :
      X i.succ j.succ - X i.castSucc j.castSucc =
        d * (x i.succ * u j.succ - q i.succ * v j.succ) := by
    have hfirstCut := deleted_inverse T X hTX 0 Fin.succ (Fin.succ_injective n)
      Fin.succ_ne_zero hx Fin.sum_univ_succ
    have hlastCut := deleted_inverse T X hTX (Fin.last n) Fin.castSucc
      (Fin.castSucc_injective n) Fin.castSucc_ne_last (by rwa [hlast])
      (fun g ↦ (Fin.sum_univ_castSucc g).trans (add_comm _ _))
    rw [hminor, hlastCut] at hfirstCut
    have h := congrFun (congrFun hfirstCut i) j
    simp only [Matrix.of_apply, hlast, hrow, hrowlast, hu] at h
    change X i.castSucc j.castSucc - y i.castSucc / x 0 * x j.castSucc.rev =
      X i.succ j.succ - x i.succ / x 0 * u j.succ at h
    change X i.succ j.succ - X i.castSucc j.castSucc =
      (x 0)⁻¹ * (x i.succ * u j.succ - y i.castSucc * x j.castSucc.rev)
    simp only [div_eq_mul_inv] at h
    linear_combination -h
  have hfirst (p r : Fin (n + 1) → R) (i) :
      (Structax.lowerToeplitz p * (Structax.lowerToeplitz r)ᵀ) i 0 = p i * r 0 := by
    rw [Matrix.mul_apply, Fin.sum_univ_succ]
    simp [Structax.lowerToeplitz, not_le.mpr (Fin.succ_pos _)]
  have hfirstrow (p r : Fin (n + 1) → R) (j) :
      (Structax.lowerToeplitz p * (Structax.lowerToeplitz r)ᵀ) 0 j = p 0 * r j := by
    rw [Matrix.mul_apply, Fin.sum_univ_succ]
    simp [Structax.lowerToeplitz, not_le.mpr (Fin.succ_pos _)]
  have hcol0 (i) : X i 0 = F i 0 := by
    simp only [F, Matrix.smul_apply, Matrix.sub_apply, smul_eq_mul, hfirst]
    simp only [v, Fin.cons_zero, mul_zero, sub_zero, hu, d]
    change x i = (x 0)⁻¹ * (x i * x 0)
    field_simp
  have hrow0 (j) : X 0 j = F 0 j := by
    simp only [F, Matrix.smul_apply, Matrix.sub_apply, smul_eq_mul, hfirstrow]
    simp only [q, Fin.cons_zero, zero_mul, sub_zero, d, hrow]
    rw [← mul_assoc, inv_mul_cancel₀ hx', one_mul]
  have hmove (i j : Fin n) :
      F i.succ j.succ - F i.castSucc j.castSucc =
        d * (x i.succ * u j.succ - q i.succ * v j.succ) := by
    simp only [F, Matrix.smul_apply, Matrix.sub_apply, smul_eq_mul, triangle_product_step]
    ring
  change X = F
  ext i j
  induction i using WellFoundedLT.induction generalizing j with
  | ind i ih =>
    cases i using Fin.cases with
    | zero => exact hrow0 j
    | succ i =>
      cases j using Fin.cases with
      | zero => exact hcol0 i.succ
      | succ j =>
        have h := (hstep i j).trans (hmove i j).symm
        rw [ih i.castSucc (by change i.val < i.val + 1; omega) j.castSucc] at h
        exact sub_left_inj.mp h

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
