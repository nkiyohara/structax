module

public import Mathlib.LinearAlgebra.Matrix.ConjTranspose
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
public import Mathlib.Tactic.Module

public section

namespace Structax.KrylovSolvers

variable {R V W : Type*} [Field R] [AddCommGroup V] [Module R V]
  [AddCommGroup W] [Module R W]

/-- A warm start changes the residual, not the linear system. -/
theorem warm_start_residual_shift (A : V →ₗ[R] W) (x₀ dx : V) (b : W) :
    A (x₀ + dx) = b ↔ A dx = b - A x₀ := by
  rw [map_add]
  rw [eq_sub_iff_add_eq]
  simp only [add_comm]

/-- Right preconditioning is composition with the inverse equivalence. -/
theorem right_preconditioned_solve (A : V →ₗ[R] W) (M : V ≃ₗ[R] V) (y : V) (b : W) :
    A (M.symm y) = b ↔ (A.comp M.symm.toLinearMap) y = b := Iff.rfl

/-- An invertible left factor does not change a normal equation's zero set. -/
theorem right_preconditioned_lsmr_normal (A : V →ₗ[R] W) (AH : W →ₗ[R] V)
    (M : V ≃ₗ[R] V) (MH : V ≃ₗ[R] V) (y : V) (b : W) :
    MH.symm (AH (A (M.symm y) - b)) = 0 ↔ AH (A (M.symm y) - b) = 0 := by
  exact MH.symm.map_eq_zero_iff

/-- The two BiCGSTAB corrections maintain the true residual exactly. -/
theorem bicgstab_exact_solution (A : V →ₗ[R] V) (b x p q : V) (α ω : R) :
    b - A (x + α • p + ω • q) = (b - A x) - α • A p - ω • A q := by
  simp only [map_add, map_smul]
  module

/-- A polynomial correction maintains the original operator's residual. -/
theorem chebyshev_residual_identity (A : V →ₗ[R] V) (b x p : V) :
    b - A (x + p) = (b - A x) - A p := by
  rw [map_add]
  module

/-- Flexible directions may be chosen nonlinearly; the residual update stays linear. -/
theorem flexible_cg_residual (A : V →ₗ[R] V) (b x p : V) (α : R) :
    b - A (x + α • p) = (b - A x) - α • A p := by
  simp only [map_add, map_smul]
  module

/-- GMRES stores the actual right-preconditioned direction, irrespective of its origin. -/
theorem flexible_gmres_residual (A : V →ₗ[R] V) (b x z : V) (α : R) :
    b - A (x + α • z) = (b - A x) - α • A z := flexible_cg_residual A b x z α

/-- Block Galerkin corrections preserve each column's original residual. -/
theorem block_cg_residual {m n k : Type*} [Fintype n] [Fintype k]
    (A : Matrix m n R) (X : Matrix n k R) (P : Matrix n k R) (C : Matrix k k R)
    (rhs : Matrix m k R) :
    rhs - A * (X + P * C) = (rhs - A * X) - (A * P) * C := by
  simp only [Matrix.mul_add, Matrix.mul_assoc]
  abel

/-- Block minimum-residual corrections use the same matrix residual identity. -/
theorem block_gmres_residual {m n k : Type*} [Fintype n] [Fintype k]
    (A : Matrix m n R) (X P : Matrix n k R) (C : Matrix k k R) (rhs : Matrix m k R) :
    rhs - A * (X + P * C) = (rhs - A * X) - (A * P) * C := by
  simp only [Matrix.mul_add, Matrix.mul_assoc]
  abel

/-- Shifted residuals are checked against A plus the specified scalar identity. -/
theorem shifted_operator_identity (A : V →ₗ[R] V) (σ : R) (x b : V) :
    (A + σ • (LinearMap.id : V →ₗ[R] V)) x = b ↔ A x + σ • x = b := by
  simp

end Structax.KrylovSolvers
