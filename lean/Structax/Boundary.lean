module

public import Structax.Functions
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

public section

open scoped Matrix

/-- Reconstruction from orthonormal modes and their stencil eigenvalues. The
trigonometric extension identity is the premise `hmodes`; this theorem does not
assert that an arbitrary symmetric finite Toeplitz matrix has these modes. -/
theorem Structax.Boundary.spectral_form {R n : Type*} [CommRing R] [StarRing R]
    [Fintype n] [DecidableEq n] (A Q : Matrix n n R) (d : n → R)
    (hQ : Q * Qᴴ = 1) (hmodes : A * Q = Q * Matrix.diagonal d) :
    A = Q * Matrix.diagonal d * Qᴴ := by
  rw [← hmodes, Matrix.mul_assoc, hQ, Matrix.mul_one]

/-- The diagonal in a real orthogonal basis is the action of its entrywise
square. This is valid for complex spectral weights as well. -/
theorem Structax.Boundary.diagonal_sandwich {R n : Type*} [CommRing R]
    [Fintype n] [DecidableEq n] (Q : Matrix n n R) (d : n → R) (i : n) :
    (Q * Matrix.diagonal d * Qᵀ) i i = ∑ k, (Q i k * Q i k) * d k := by
  rw [Matrix.mul_apply]
  simp only [Matrix.mul_diagonal, Matrix.transpose_apply]
  apply Finset.sum_congr rfl
  intro k _
  ring

/-- Squared cosine modes are a constant mode plus a doubled frequency. -/
lemma Structax.Boundary.cosine_square (x : ℝ) :
    Real.cos x * Real.cos x = (1 + Real.cos (2 * x)) / 2 := by
  rw [Real.cos_two_mul]
  ring

/-- Squared sine modes are a constant mode minus a doubled frequency. -/
lemma Structax.Boundary.sine_square (x : ℝ) :
    Real.sin x * Real.sin x = (1 - Real.cos (2 * x)) / 2 := by
  have h := Real.sin_sq_add_cos_sq x
  rw [Real.cos_two_mul]
  nlinarith
