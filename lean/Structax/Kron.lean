module

public import Mathlib.LinearAlgebra.Matrix.Kronecker

public section

/-! # Roots of Kronecker products -/

open scoped Matrix Kronecker

/-- The Kronecker product of root factors gives a root of the Kronecker product. -/
theorem Structax.Kron.root {R l m n p : Type*} [CommSemiring R] [StarRing R]
    [Fintype m] [Fintype p] (S : Matrix l m R) (T : Matrix n p R) :
    (S ⊗ₖ T) * (S ⊗ₖ T)ᴴ = (S * Sᴴ) ⊗ₖ (T * Tᴴ) := by
  rw [Matrix.conjTranspose_kronecker, Matrix.mul_kronecker_mul]
