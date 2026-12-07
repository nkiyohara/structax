module

public import Mathlib.Data.Matrix.ColumnRowPartitioned
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Mathlib.Analysis.RCLike.Basic

public section

/-! # Polar factors and products of rank-one updates -/

open scoped Matrix

variable {𝕜 m n r s : Type*} [RCLike 𝕜]

/-- The inverse root in the corresponding singular basis cancels the singular core. -/
theorem Structax.PolarWY.polar [Fintype m] [Fintype n] [Fintype r] [DecidableEq r]
    (U : Matrix m r 𝕜) (V : Matrix n r 𝕜) (S R : Matrix r r 𝕜)
    (hU : Uᴴ * U = 1) (hV : Vᴴ * V = 1) (hSR : S * R = 1) (hRS : R * S = 1) :
    (U * S * Vᴴ) * (V * R * Vᴴ) = U * Vᴴ ∧
    (U * R * Uᴴ) * (U * S * Vᴴ) = U * Vᴴ := by
  constructor
  · rw [← Matrix.mul_assoc, ← Matrix.mul_assoc, Matrix.mul_assoc (U * S) Vᴴ V,
      hV, Matrix.mul_one, Matrix.mul_assoc U S R, hSR, Matrix.mul_one]
  · rw [← Matrix.mul_assoc, ← Matrix.mul_assoc, Matrix.mul_assoc (U * R) Uᴴ U,
      hU, Matrix.mul_one, Matrix.mul_assoc U R S, hRS, Matrix.mul_one]

/-- The positive Gram root has the trace of the singular core in a thin basis. -/
theorem Structax.PolarWY.trace_sqrt_gram [Fintype m] [Fintype r] [DecidableEq r]
    (U : Matrix m r 𝕜) (s : r → 𝕜) (hU : Uᴴ * U = 1) :
    (U * Matrix.diagonal s * Uᴴ).trace = ∑ i, s i := by
  rw [Matrix.mul_assoc, Matrix.trace_mul_comm U, Matrix.mul_assoc, hU,
    Matrix.mul_one, Matrix.trace_diagonal]

/-- The Sylvester equation for the skew polar variation divides by sums of singular values. -/
theorem Structax.PolarWY.sylvester [Fintype r] [DecidableEq r] (s : r → 𝕜) (Y Ω : Matrix r r 𝕜)
    (nonzero : ∀ i j, s i + s j ≠ 0)
    (h : Matrix.diagonal s * Ω + Ω * Matrix.diagonal s = Y - Yᴴ) :
    ∀ i j, Ω i j = (Y i j - star (Y j i)) / (s i + s j) := by
  intro i j
  apply (eq_div_iff (nonzero i j)).mpr
  have hij := congrFun (congrFun h i) j
  simp only [Matrix.add_apply, Matrix.diagonal_mul, Matrix.mul_diagonal,
    Matrix.sub_apply, Matrix.conjTranspose_apply] at hij
  rw [mul_add, mul_comm (Ω i j) (s i), hij]

omit [RCLike 𝕜] in
/-- A packed panel contains the original column entries. -/
theorem Structax.PolarWY.panel_entries (U : Matrix m r 𝕜) (u : Matrix m s 𝕜) :
    (∀ i j, Matrix.fromCols U u i (Sum.inl j) = U i j) ∧
    (∀ i j, Matrix.fromCols U u i (Sum.inr j) = u i j) :=
  ⟨fun _ _ ↦ rfl, fun _ _ ↦ rfl⟩

/-- A cross product on packed panels has the corresponding block products as entries. -/
theorem Structax.PolarWY.panel_cross [Fintype m]
    (V : Matrix r m 𝕜) (v : Matrix s m 𝕜) (U : Matrix m r 𝕜) (u : Matrix m s 𝕜) :
    Matrix.fromRows V v * Matrix.fromCols U u =
      Matrix.fromBlocks (V * U) (V * u) (v * U) (v * u) := by
  simp

/-- Appending an update enlarges the compact factor by one block column.
The stored unit upper triangle is the inverse of the enlarged compact factor. -/
theorem Structax.PolarWY.wy_append [Fintype m] [DecidableEq m] [Fintype r] [DecidableEq r]
    [Fintype s] [DecidableEq s]
    (U : Matrix m r 𝕜) (V : Matrix r m 𝕜) (T M : Matrix r r 𝕜)
    (u : Matrix m s 𝕜) (v : Matrix s m 𝕜) (hT : T * M = 1) :
    let next := Matrix.fromBlocks T (-(T * (V * u))) 0 1
    (1 - U * T * V) * (1 - u * v) =
      1 - Matrix.fromCols U u * next * Matrix.fromRows V v ∧
    next * Matrix.fromBlocks M (V * u) 0 1 = 1 := by
  dsimp
  constructor
  · simp only [Matrix.fromCols_mul_fromBlocks, Matrix.fromCols_mul_fromRows,
      Matrix.mul_zero, Matrix.mul_neg, Matrix.mul_one, add_zero, Matrix.sub_mul,
      Matrix.mul_sub, Matrix.add_mul, Matrix.neg_mul, Matrix.one_mul, Matrix.mul_assoc]
    abel
  · simp [Matrix.fromBlocks_multiply, Matrix.fromBlocks_one, hT]
