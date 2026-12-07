module

public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.Analysis.RCLike.Basic
public import Mathlib.LinearAlgebra.Matrix.ConjTranspose
public import Mathlib.Data.Matrix.ColumnRowPartitioned
public import Mathlib.Tactic.Module

public section

/-! # CG and Lanczos -/

/-- A joint coefficient action returns the separate images of the search directions
and the Lanczos vectors in their original column order. -/
theorem Structax.Krylov.shared_action {m n s k R : Type*} [Semiring R] [Fintype n]
    (A : Matrix m n R) (P : Matrix n s R) (Q : Matrix n k R) :
    let Y := A * Matrix.fromCols P Q
    Y.toCols₁ = A * P ∧ Y.toCols₂ = A * Q := by
  simp

/-- Eliminating the consecutive CG search directions gives the signed
tridiagonal recurrence for the normalized residuals. The minus signs disappear
with alternating signs on the Lanczos basis. -/
theorem Structax.Krylov.cgJacobi {V : Type*} [AddCommGroup V] [Module ℝ V]
    (A : V →ₗ[ℝ] V) (r₀ r₁ r₂ p₀ p₁ : V)
    (α₀ α₁ β₀ β₁ s₀ s₁ s₂ : ℝ)
    (hα₀ : α₀ ≠ 0) (hα₁ : α₁ ≠ 0) (hs₁ : s₁ ≠ 0)
    (h₀ : r₀ - r₁ = α₀ • A p₀) (h₁ : r₁ - r₂ = α₁ • A p₁)
    (hp : p₁ = r₁ + β₀ • p₀)
    (hn₀ : s₁ = Real.sqrt β₀ * s₀) (hn₁ : s₂ = Real.sqrt β₁ * s₁)
    (hβ : 0 ≤ β₀) :
    A (s₁⁻¹ • r₁) =
      (1 / α₁ + β₀ / α₀) • (s₁⁻¹ • r₁) -
      (Real.sqrt β₀ / α₀) • (s₀⁻¹ • r₀) -
      (Real.sqrt β₁ / α₁) • (s₂⁻¹ • r₂)
      ∨ s₂ = 0 := by
  by_cases hs₂ : s₂ = 0
  · exact Or.inr hs₂
  left
  have hs₀ : s₀ ≠ 0 := by
    intro h
    exact hs₁ (by simp [hn₀, h])
  have hb : Real.sqrt β₀ ≠ 0 := by
    intro h
    exact hs₁ (by simp [hn₀, h])
  have hb₂ := Real.sq_sqrt hβ
  have he₀ : A p₀ = α₀⁻¹ • (r₀ - r₁) := by
    rw [h₀, smul_smul, inv_mul_cancel₀ hα₀, one_smul]
  have he₁ : A p₁ = α₁⁻¹ • (r₁ - r₂) := by
    rw [h₁, smul_smul, inv_mul_cancel₀ hα₁, one_smul]
  have he : A r₁ = A p₁ - β₀ • A p₀ := by
    rw [hp, map_add, map_smul, add_sub_cancel_right]
  have hcoeff₀ : s₁⁻¹ * (β₀ * α₀⁻¹) = Real.sqrt β₀ / α₀ * s₀⁻¹ := by
    rw [hn₀]
    field_simp
    exact hb₂.symm
  have hcoeff₂ : s₁⁻¹ * α₁⁻¹ = Real.sqrt β₁ / α₁ * s₂⁻¹ := by
    field_simp
    simpa [mul_comm] using hn₁
  rw [map_smul, he, he₀, he₁]
  simp only [smul_sub, smul_smul, div_eq_mul_inv, one_mul, add_mul]
  simp only [div_eq_mul_inv] at hcoeff₀ hcoeff₂
  rw [← hcoeff₀, ← hcoeff₂]
  module

/-- The MINRES plane rotation eliminates the subdiagonal and preserves the
squared residual norm. The recurrence chooses c = a / ρ and s = b / ρ. -/
theorem Structax.Krylov.minres_rotation (a b c s ρ : ℝ)
    (hc : c * ρ = a) (hs : s * ρ = b) (hunit : c ^ 2 + s ^ 2 = 1) :
    s * a - c * b = 0 ∧ (c * a + s * b) ^ 2 = a ^ 2 + b ^ 2 := by
  constructor
  · rw [← hc, ← hs]
    ring
  · rw [← hc, ← hs]
    calc
      (c * (c * ρ) + s * (s * ρ)) ^ 2 = (c ^ 2 + s ^ 2) ^ 2 * ρ ^ 2 := by ring
      _ = (c ^ 2 + s ^ 2) * ρ ^ 2 := by rw [hunit]; ring
      _ = (c * ρ) ^ 2 + (s * ρ) ^ 2 := by ring

section Residuals

open scoped Matrix

/-- The CG step updates the true residual and makes it orthogonal to the
search direction when the step length is the residual projection divided by
its curvature. -/
theorem Structax.Krylov.conjugate_gradients {n : Type*} [Fintype n]
    (A : Matrix n n ℝ) (b x p : n → ℝ) (h : p ⬝ᵥ (A *ᵥ p) ≠ 0) :
    let r := b - A *ᵥ x
    let α := (p ⬝ᵥ r) / (p ⬝ᵥ (A *ᵥ p))
    b - A *ᵥ (x + α • p) = r - α • (A *ᵥ p) ∧
      p ⬝ᵥ (b - A *ᵥ (x + α • p)) = 0 := by
  dsimp only
  have he (α : ℝ) : b - A *ᵥ (x + α • p) = (b - A *ᵥ x) - α • (A *ᵥ p) := by
    rw [Matrix.mulVec_add, Matrix.mulVec_smul]
    abel
  refine ⟨he _, ?_⟩
  rw [he, dotProduct_sub, dotProduct_smul, smul_eq_mul, div_mul_cancel₀ _ h, sub_self]

/-- The Arnoldi relation identifies every GMRES trial residual with the
small Hessenberg residual in an orthonormal basis, preserving its norm. -/
theorem Structax.Krylov.generalized_minimal_residual {𝕜 m n k : Type*} [RCLike 𝕜]
    [Fintype m] [Fintype n] [Fintype k] [DecidableEq k]
    (A : Matrix m m 𝕜) (V : Matrix m n 𝕜) (Q : Matrix m k 𝕜)
    (H : Matrix k n 𝕜) (b x : m → 𝕜) (c : k → 𝕜) (y : n → 𝕜)
    (hA : A * V = Q * H) (hr : b - A *ᵥ x = Q *ᵥ c) (hQ : Qᴴ * Q = 1) :
    let r := b - A *ᵥ (x + V *ᵥ y)
    r = Q *ᵥ (c - H *ᵥ y) ∧
      star r ⬝ᵥ r = star (c - H *ᵥ y) ⬝ᵥ (c - H *ᵥ y) := by
  dsimp only
  have he : b - A *ᵥ (x + V *ᵥ y) = Q *ᵥ (c - H *ᵥ y) := by
    rw [Matrix.mulVec_add, ← sub_sub, hr, Matrix.mulVec_mulVec, hA,
      ← Matrix.mulVec_mulVec, ← Matrix.mulVec_sub]
  refine ⟨he, ?_⟩
  rw [he, Matrix.star_mulVec, ← Matrix.dotProduct_mulVec, Matrix.mulVec_mulVec, hQ,
    Matrix.one_mulVec]

/-- Golub–Kahan relations reduce the LSMR normal residual to its small
bidiagonal problem. Thus the minimized residual is that of the original
normal equations. -/
theorem Structax.Krylov.least_squares_minimal_residual
    {𝕜 m n k l p : Type*} [RCLike 𝕜]
    [Fintype m] [Fintype n] [Fintype k] [Fintype l] [Fintype p]
    (A : Matrix m n 𝕜) (U : Matrix m k 𝕜) (V : Matrix n l 𝕜) (W : Matrix n p 𝕜)
    (B : Matrix k l 𝕜) (C : Matrix p k 𝕜) (b : m → 𝕜) (c : k → 𝕜) (y : l → 𝕜)
    (hA : A * V = U * B) (hAH : Aᴴ * U = W * C) (hb : b = U *ᵥ c) :
    Aᴴ *ᵥ (b - A *ᵥ (V *ᵥ y)) = W *ᵥ (C *ᵥ (c - B *ᵥ y)) := by
  rw [hb, Matrix.mulVec_mulVec, hA, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_sub,
    Matrix.mulVec_mulVec, hAH, ← Matrix.mulVec_mulVec]

end Residuals
