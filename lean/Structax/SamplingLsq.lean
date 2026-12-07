module

public import Mathlib.Analysis.RCLike.Basic
public import Mathlib.Data.Matrix.Block
public import Mathlib.LinearAlgebra.Matrix.Hermitian
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse

public section

open scoped Matrix BigOperators

/-- Applying an inverse precision to a perturbation of covariance P gives
covariance P⁻¹. Hermitian invertibility is the part of positive definiteness
needed by the covariance identity. -/
theorem Structax.SamplingLsq.perturb_and_map {K n : Type*} [CommRing K] [StarRing K]
    [Fintype n] [DecidableEq n] (P : Matrix n n K)
    (hP : P.IsHermitian) (h : IsUnit P.det) :
    P⁻¹ * P * (P⁻¹)ᴴ = P⁻¹ := by
  rw [Matrix.nonsing_inv_mul _ h, Matrix.one_mul, Matrix.conjTranspose_nonsing_inv, hP.eq]

/-- The squared Euclidean norm of a vector. -/
def Structax.SamplingLsq.energy {K i : Type*} [RCLike K] [Fintype i] (v : i → K) : ℝ :=
  ∑ j, ‖v j‖ ^ 2

open Structax.SamplingLsq (energy)

private theorem direct_sum_mulVec {K m n ι : Type*} [RCLike K] [Fintype n] [Fintype ι]
    [DecidableEq ι] (A : ι → Matrix m n K) (x : n × ι → K) (i : m) (s : ι) :
    (Matrix.blockDiagonal A *ᵥ x) (i, s) = (A s *ᵥ fun j ↦ x (j, s)) i := by
  simp [Matrix.mulVec, dotProduct, Matrix.blockDiagonal_apply, Fintype.sum_prod_type]

/-- The minimum-norm least-squares solution of a rectangular direct sum is the
assembly of the minimum-norm solutions of its blocks. -/
theorem Structax.SamplingLsq.lstsq_stack {K m n ι : Type*}
    [RCLike K] [Fintype m] [Fintype n] [Fintype ι]
    [DecidableEq ι] (A : ι → Matrix m n K) (b : m × ι → K) (x : n × ι → K)
    (fit : ∀ s (z : n → K),
      energy (A s *ᵥ (fun j ↦ x (j, s)) - fun i ↦ b (i, s)) ≤
        energy (A s *ᵥ z - fun i ↦ b (i, s)))
    (minNorm : ∀ s (z : n → K),
      energy (A s *ᵥ (fun j ↦ x (j, s)) - fun i ↦ b (i, s)) =
        energy (A s *ᵥ z - fun i ↦ b (i, s)) →
        energy (fun j ↦ x (j, s)) ≤ energy z) :
    let residual := fun z ↦ energy (Matrix.blockDiagonal A *ᵥ z - b)
    (∀ z, residual x ≤ residual z) ∧ (∀ z, residual x = residual z → energy x ≤ energy z) := by
  dsimp
  have split (z : n × ι → K) :
      energy (Matrix.blockDiagonal A *ᵥ z - b) =
        ∑ s, energy (A s *ᵥ (fun j ↦ z (j, s)) - fun i ↦ b (i, s)) := by
    simp only [energy, Fintype.sum_prod_type_right, Pi.sub_apply, direct_sum_mulVec]
  have le (z : n × ι → K) (s : ι) := fit s (fun j ↦ z (j, s))
  constructor
  · intro z
    rw [split x, split z]
    exact Finset.sum_le_sum fun s _ ↦ le z s
  · intro z hz
    rw [split x, split z] at hz
    have each := (Finset.sum_eq_sum_iff_of_le fun s _ ↦ le z s).mp hz
    simp only [energy, Fintype.sum_prod_type_right]
    exact Finset.sum_le_sum fun s hs ↦ minNorm s (fun j ↦ z (j, s)) (each s hs)

private theorem energy_unitary {K m : Type*} [RCLike K] [Fintype m] [DecidableEq m]
    (U : Matrix m m K) (hU : Uᴴ * U = 1) (v : m → K) :
    energy (U *ᵥ v) = energy v := by
  have h : dotProduct (star (U *ᵥ v)) (U *ᵥ v) = dotProduct (star v) v := by
    rw [Matrix.star_mulVec, ← Matrix.dotProduct_mulVec, Matrix.mulVec_mulVec, hU,
      Matrix.one_mulVec]
  have eq_energy (w : m → K) : RCLike.re (dotProduct (star w) w) = energy w := by
    simp [dotProduct, energy, RCLike.norm_sq_eq_def]
  simpa only [eq_energy] using congrArg RCLike.re h

/-- After a unitary row transformation, the local columns have top block R and
zero bottom block. Minimizing the bottom residual in x and solving the top
system for y gives a minimizer of the original coupled problem. -/
theorem Structax.SamplingLsq.coupled_qr {K t u n l : Type*} [RCLike K] [Fintype t] [Fintype u]
    [Fintype n] [Fintype l] [DecidableEq t] [DecidableEq u]
    (U : Matrix (t ⊕ u) (t ⊕ u) K) (hU : Uᴴ * U = 1)
    (A : Matrix (t ⊕ u) n K) (B : Matrix (t ⊕ u) l K)
    (C : Matrix t n K) (D : Matrix u n K) (R : Matrix t l K)
    (b : t ⊕ u → K) (c : t → K) (d : u → K)
    (hA : ∀ x, U *ᵥ (A *ᵥ x) = Sum.elim (C *ᵥ x) (D *ᵥ x))
    (hB : ∀ y, U *ᵥ (B *ᵥ y) = Sum.elim (R *ᵥ y) 0)
    (hb : U *ᵥ b = Sum.elim c d)
    (x : n → K) (y : l → K)
    (fit : ∀ z, energy (D *ᵥ x - d) ≤ energy (D *ᵥ z - d))
    (recover : R *ᵥ y = c - C *ᵥ x) :
    ∀ z w, energy (A *ᵥ x + B *ᵥ y - b) ≤ energy (A *ᵥ z + B *ᵥ w - b) := by
  have split (z : n → K) (w : l → K) :
      energy (A *ᵥ z + B *ᵥ w - b) =
        energy (C *ᵥ z + R *ᵥ w - c) + energy (D *ᵥ z - d) := by
    rw [← energy_unitary U hU, Matrix.mulVec_sub, Matrix.mulVec_add, hA, hB, hb]
    simp [energy, Fintype.sum_sum_type]
  intro z w
  have top : C *ᵥ x + R *ᵥ y - c = 0 := by rw [recover]; abel
  rw [split x y, split z w, top]
  simp only [energy, Pi.zero_apply, norm_zero, zero_pow (by decide : 2 ≠ 0),
    Finset.sum_const_zero, zero_add]
  exact (fit z).trans (le_add_of_nonneg_left (Finset.sum_nonneg fun _ _ ↦ sq_nonneg _))

/-- A centered standardized draw transformed by a root has the root covariance.
Columns encode outcomes and the diagonal weights encode their probabilities. -/
theorem Structax.SamplingLsq.sample_from_root {𝕜 m n k : Type*} [RCLike 𝕜]
    [Fintype m] [Fintype n] [Fintype k] [DecidableEq n] [DecidableEq k]
    (S : Matrix m n 𝕜) (Z : Matrix n k 𝕜) (w : k → 𝕜)
    (hmean : Z *ᵥ w = 0) (hcov : Z * Matrix.diagonal w * Zᴴ = 1) :
    (S * Z) *ᵥ w = 0 ∧
      (S * Z) * Matrix.diagonal w * (S * Z)ᴴ = S * Sᴴ := by
  constructor
  · rw [← Matrix.mulVec_mulVec, hmean, Matrix.mulVec_zero]
  · simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc]
    rw [← Matrix.mul_assoc Z (Matrix.diagonal w), ← Matrix.mul_assoc (Z * Matrix.diagonal w),
      hcov, Matrix.one_mul]
