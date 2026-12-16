module

public import Mathlib.Algebra.Polynomial.Roots
public import Mathlib.LinearAlgebra.Matrix.Block
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
public import Mathlib.LinearAlgebra.Matrix.ToLinearEquiv
public import Mathlib.Tactic

public section

open scoped Matrix
open Matrix

namespace Structax.MatrixPencils

variable {𝕜 n : Type*} [Field 𝕜] [Fintype n] [DecidableEq n]

section Schur

variable [StarRing 𝕜]

/-- A reordering `σ` that puts both members in upper triangular position, followed by
unit phases, gives a generalized Schur form. The identity serves two upper triangles and
the reversal two lower ones. No iteration is needed. -/
theorem triangular_qz [LinearOrder n] (A B : Matrix n n 𝕜) (σ : Equiv.Perm n) (phase : n → 𝕜)
    (hu : ∀ i, star (phase i) * phase i = 1)
    (hA : ∀ i j, j < i → A (σ i) (σ j) = 0) (hB : ∀ i j, j < i → B (σ i) (σ j) = 0) :
    let Z := (1 : Matrix n n 𝕜).submatrix id σ
    let Q := Z * diagonal phase
    let S := diagonal (star phase) * A.submatrix σ σ
    let T := diagonal (star phase) * B.submatrix σ σ
    Zᴴ * Z = 1 ∧ Qᴴ * Q = 1 ∧ A = Q * S * Zᴴ ∧ B = Q * T * Zᴴ ∧
      S.BlockTriangular id ∧ T.BlockTriangular id := by
  intro Z Q S T
  have hZ : Zᴴ * Z = 1 := by
    ext i j
    simp [Z, Matrix.mul_apply, Matrix.one_apply, apply_ite, eq_comm]
  have hZ' : Z * Zᴴ = 1 := mul_eq_one_comm.mp hZ
  have hD : diagonal phase * diagonal (star phase) = (1 : Matrix n n 𝕜) := by
    rw [diagonal_mul_diagonal, ← diagonal_one]
    exact congrArg diagonal (funext fun i ↦ by simpa [mul_comm] using hu i)
  have hD' : diagonal (star phase) * diagonal phase = (1 : Matrix n n 𝕜) :=
    mul_eq_one_comm.mp hD
  have back (X : Matrix n n 𝕜) : X = Q * (diagonal (star phase) * X.submatrix σ σ) * Zᴴ := by
    have hX : X.submatrix σ σ = Zᴴ * X * Z := by
      ext i j
      simp [Z, Matrix.mul_apply, Matrix.one_apply, apply_ite, eq_comm]
    calc X = (Z * Zᴴ) * X * (Z * Zᴴ) := by rw [hZ', one_mul, mul_one]
      _ = Z * (diagonal phase * diagonal (star phase)) * (Zᴴ * X * Z) * Zᴴ := by
        rw [hD, mul_one]; simp only [mul_assoc]
      _ = _ := by rw [hX]; simp only [Q, mul_assoc]
  refine ⟨hZ, ?_, back A, back B, fun i j hij ↦ ?_, fun i j hij ↦ ?_⟩
  · rw [conjTranspose_mul, diagonal_conjTranspose, mul_assoc, ← mul_assoc Zᴴ, hZ, one_mul, hD']
  · simp [S, diagonal_mul, hA i j hij]
  · simp [T, diagonal_mul, hB i j hij]

/-- For unitary `B`, a Schur form of `Bᴴ A` is a generalized Schur form with `T = 1`. -/
theorem unitary_metric (A B S Z : Matrix n n 𝕜) (hB : Bᴴ * B = 1) (hZ : Zᴴ * Z = 1)
    (hS : Bᴴ * A = Z * S * Zᴴ) :
    (B * Z)ᴴ * (B * Z) = 1 ∧ A = B * Z * S * Zᴴ ∧ B = B * Z * 1 * Zᴴ := by
  have hB' : B * Bᴴ = 1 := mul_eq_one_comm.mp hB
  have hZ' : Z * Zᴴ = 1 := mul_eq_one_comm.mp hZ
  refine ⟨?_, ?_, by rw [mul_one, mul_assoc, hZ', mul_one]⟩
  · rw [conjTranspose_mul, mul_assoc, ← mul_assoc Bᴴ, hB, one_mul, hZ]
  · rw [mul_assoc B, mul_assoc B, ← hS, ← mul_assoc, hB', one_mul]

end Schur

section Spectrum

variable [LinearOrder n]

private theorem det_member (S T : Matrix n n 𝕜) (hS : S.BlockTriangular id)
    (hT : T.BlockTriangular id) (c d : 𝕜) :
    (c • S - d • T).det = ∏ i, (c * S i i - d * T i i) := by
  have h : (c • S - d • T).BlockTriangular id := fun i j hij ↦ by simp [hS hij, hT hij]
  rw [det_of_isUpperTriangular h]
  simp

/-- A triangular pencil is singular, with `det (c S − d T) = 0` for every `c` and `d`,
exactly when some homogeneous eigenvalue is `(0, 0)`. One nonsingular member is therefore
a proof that no pair is `(0, 0)`. -/
theorem singular_pencil [Infinite 𝕜] (S T : Matrix n n 𝕜) (hS : S.BlockTriangular id)
    (hT : T.BlockTriangular id) :
    (∀ c d : 𝕜, (c • S - d • T).det = 0) ↔ ∃ i, S i i = 0 ∧ T i i = 0 := by
  simp only [det_member S T hS hT]
  constructor
  · intro h
    by_contra hn
    push Not at hn
    have hp : (∏ i, (Polynomial.X * Polynomial.C (S i i) - Polynomial.C (T i i))) ≠ 0 := by
      refine Finset.prod_ne_zero_iff.mpr fun i _ hi ↦ ?_
      have h1 := congrArg (fun f : Polynomial 𝕜 ↦ f.coeff 1) hi
      have h0 := congrArg (fun f : Polynomial 𝕜 ↦ f.coeff 0) hi
      simp [Polynomial.coeff_C] at h0 h1
      exact hn i h1 h0
    refine hp (Polynomial.funext fun c ↦ ?_)
    have hc := h c 1
    simp only [one_mul, mul_comm c] at hc
    simpa [Polynomial.eval_prod] using hc
  · rintro ⟨i, hs, ht⟩ c d
    exact Finset.prod_eq_zero (Finset.mem_univ i) (by simp [hs, ht])

/-- When one member `c S − d T` of a generalized Schur form is nonsingular, every diagonal
pair differs from `(0, 0)` and has a nonzero right eigenvector of the original pencil. The
case `T i i = 0` is an infinite eigenvalue. -/
theorem homogeneous_eigenpairs [StarRing 𝕜] (A B Q S T Z : Matrix n n 𝕜)
    (hA : A = Q * S * Zᴴ) (hB : B = Q * T * Zᴴ) (hZ : Zᴴ * Z = 1)
    (hS : S.BlockTriangular id) (hT : T.BlockTriangular id)
    (c d : 𝕜) (regular : (c • S - d • T).det ≠ 0) (i : n) :
    ¬(S i i = 0 ∧ T i i = 0) ∧
      ∃ v, v ≠ 0 ∧ T i i • (A *ᵥ v) = S i i • (B *ᵥ v) := by
  rw [det_member S T hS hT, Finset.prod_ne_zero_iff] at regular
  refine ⟨fun h ↦ regular i (Finset.mem_univ i) (by simp [h.1, h.2]), ?_⟩
  have hz : (T i i • S - S i i • T).det = 0 := by
    rw [det_member S T hS hT]
    exact Finset.prod_eq_zero (Finset.mem_univ i) (by ring)
  obtain ⟨w, hw, h⟩ := Matrix.exists_mulVec_eq_zero_iff.mpr hz
  refine ⟨Z *ᵥ w, fun h0 ↦ hw ?_, ?_⟩
  · simpa [Matrix.mulVec_mulVec, hZ] using congrArg (Zᴴ *ᵥ ·) h0
  · have hAv : A *ᵥ (Z *ᵥ w) = Q *ᵥ (S *ᵥ w) := by
      simp only [hA, Matrix.mulVec_mulVec, mul_assoc, hZ, mul_one]
    have hBv : B *ᵥ (Z *ᵥ w) = Q *ᵥ (T *ᵥ w) := by
      simp only [hB, Matrix.mulVec_mulVec, mul_assoc, hZ, mul_one]
    rw [Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.smul_mulVec, sub_eq_zero] at h
    rw [hAv, hBv]
    simpa only [Matrix.mulVec_smul] using congrArg (Q *ᵥ ·) h

end Spectrum

section Velocity

variable [StarRing 𝕜]

/-- The linearized equations of `A V = U diag (r p)` and `B V = U diag (r q)` with unit
columns `u`, at `dV = V C`. Eliminating both eigenvalue velocities gives every
off-diagonal coefficient of `C`, also at an infinite eigenvalue, where `q i = 0`. The
velocity of each pair is then read off in the direction `u`. The term `(Uᴴ dU) i i`
turns `α` and `β` by a common phase. -/
theorem homogeneous_velocity (A B dA dB V U dU C : Matrix n n 𝕜) (p q r dα dβ : n → 𝕜)
    (hU : IsUnit U.det) (unit : ∀ i, (Uᴴ * U) i i = 1)
    (hA : A * V = U * diagonal (r * p)) (hB : B * V = U * diagonal (r * q))
    (hdA : dA * V + A * (V * C) = dU * diagonal (r * p) + U * diagonal dα)
    (hdB : dB * V + B * (V * C) = dU * diagonal (r * q) + U * diagonal dβ) :
    (∀ i j, j ≠ i → (p j * q i - q j * p i) * (r j * C j i) =
        -(U⁻¹ * (dA * V * diagonal q - dB * V * diagonal p)) j i) ∧
      ∀ i, dα i = (Uᴴ * (dA * V + A * (V * C))) i i - (Uᴴ * dU) i i * (r i * p i) ∧
        dβ i = (Uᴴ * (dB * V + B * (V * C))) i i - (Uᴴ * dU) i i * (r i * q i) := by
  constructor
  · intro i j hij
    have key : dA * V * diagonal q - dB * V * diagonal p =
        U * (diagonal dα * diagonal q - diagonal dβ * diagonal p
          - diagonal (r * p) * C * diagonal q + diagonal (r * q) * C * diagonal p) := by
      have turn : dU * diagonal (r * p) * diagonal q = dU * diagonal (r * q) * diagonal p := by
        simp only [mul_assoc, diagonal_mul_diagonal]
        congr 2
        funext k
        simp only [Pi.mul_apply]
        ring
      rw [eq_sub_of_add_eq hdA, eq_sub_of_add_eq hdB, ← mul_assoc A, ← mul_assoc B, hA, hB]
      simp only [sub_mul, add_mul, mul_add, mul_sub, turn, mul_assoc]
      abel
    rw [key, Matrix.nonsing_inv_mul_cancel_left _ _ hU]
    simp only [Matrix.add_apply, Matrix.sub_apply, diagonal_mul_diagonal, mul_diagonal,
      diagonal_mul, diagonal_apply_ne _ hij, Pi.mul_apply]
    ring
  · have read (X : Matrix n n 𝕜) (s dx : n → 𝕜) (h : X = dU * diagonal s + U * diagonal dx)
        (i : n) : dx i = (Uᴴ * X) i i - (Uᴴ * dU) i i * s i := by
      rw [h, mul_add, ← mul_assoc, ← mul_assoc, Matrix.add_apply, mul_diagonal, mul_diagonal,
        unit i]
      ring
    exact fun i ↦ ⟨read _ _ _ hdA i, read _ _ _ hdB i⟩

/-- The linearized equation of `K V = M V diag l` at `dV = V C`. The inverse of `M V` gives
the eigenvalue velocities and the off-diagonal coefficients. The linearized normalization
`(Vᴴ M V) i i = 1` gives the Hermitian part of each diagonal coefficient. -/
theorem metric_velocity (K M dK dM V C : Matrix n n 𝕜) (l dl : n → 𝕜)
    (hG : IsUnit (M * V).det) (hM : Mᴴ = M) (hK : K * V = M * V * diagonal l)
    (hdK : dK * V + K * (V * C) =
      dM * V * diagonal l + M * (V * C) * diagonal l + M * V * diagonal dl)
    (normalized : ∀ i, ((V * C)ᴴ * M * V + Vᴴ * dM * V + Vᴴ * M * (V * C)) i i = 0) :
    let R := (M * V)⁻¹ * (dK * V - dM * V * diagonal l)
    (∀ i, dl i = R i i) ∧ (∀ i j, j ≠ i → (l i - l j) * C j i = R j i) ∧
      ∀ i, star ((Vᴴ * M * V * C) i i) + (Vᴴ * M * V * C) i i = -(Vᴴ * dM * V) i i := by
  intro R
  have hR : R = C * diagonal l - diagonal l * C + diagonal dl := by
    have key : dK * V - dM * V * diagonal l =
        M * V * (C * diagonal l - diagonal l * C + diagonal dl) := by
      rw [eq_sub_of_add_eq hdK, ← mul_assoc K, hK]
      simp only [mul_add, mul_sub, mul_assoc]
      abel
    simp only [R]
    rw [key, Matrix.nonsing_inv_mul_cancel_left _ _ hG]
  refine ⟨fun i ↦ ?_, fun i j hij ↦ ?_, fun i ↦ ?_⟩
  · simp [hR, mul_diagonal, diagonal_mul, mul_comm]
  · simp only [hR, Matrix.add_apply, Matrix.sub_apply, mul_diagonal, diagonal_mul,
      diagonal_apply_ne _ hij]
    ring
  · have h := normalized i
    have adj : (V * C)ᴴ * M * V = (Vᴴ * M * V * C)ᴴ := by
      simp only [conjTranspose_mul, conjTranspose_conjTranspose, hM, mul_assoc]
    rw [adj, Matrix.add_apply, Matrix.add_apply, conjTranspose_apply] at h
    simp only [← mul_assoc] at h ⊢
    linear_combination h

end Velocity

end Structax.MatrixPencils
