module

public import Mathlib.Analysis.RCLike.Basic
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Mathlib.Tactic

public section

/-- A fixed range projector splits an operator into an exact control variate
and its residual. Taking the trace or a diagonal preserves this identity. -/
theorem Structax.Estimators.control_variate {n R : Type*} [Fintype n]
    [DecidableEq n] [Ring R] (A P : Matrix n n R) :
    P * A + (1 - P) * A = A := by
  rw [sub_mul, one_mul]
  abel

/-- An idempotent projector splits the trace into its projected part and a
two-sided residual. Orthogonal projectors give the XTrace control variate. -/
theorem Structax.Estimators.projected_trace {n R : Type*} [Fintype n]
    [DecidableEq n] [CommRing R] (A P : Matrix n n R) (hP : P * P = P) :
    (P * A).trace + ((1 - P) * A * (1 - P)).trace = A.trace := by
  have hQ : (1 - P) * (1 - P) = 1 - P := by
    noncomm_ring [hP]
  have htrace : ((1 - P) * A * (1 - P)).trace = ((1 - P) * A).trace := by
    rw [Matrix.trace_mul_comm, ← Matrix.mul_assoc, hQ]
  rw [htrace, ← Matrix.trace_add, Structax.Estimators.control_variate]

section Probes

open scoped Matrix

variable {𝕜 m n s : Type*} [RCLike 𝕜] [Fintype n] [Fintype s] [DecidableEq n]

/-- Standardized probe second moments recover every entry, including off-diagonals. -/
theorem Structax.Estimators.diagonal_hutchinson
    (A : Matrix m n 𝕜) (z : s → n → 𝕜) (w : s → 𝕜)
    (hz : ∀ j k, ∑ a, w a * (star (z a j) * z a k) = if j = k then 1 else 0)
    (i : m) (j : n) :
    ∑ a, w a * (star (z a j) * (A *ᵥ z a) i) = A i j := by
  simp only [Matrix.mulVec, dotProduct, Finset.mul_sum]
  rw [Finset.sum_comm]
  have h (k : n) : ∑ a, w a * (star (z a j) * (A i k * z a k)) =
      A i k * ∑ a, w a * (star (z a j) * z a k) := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ ↦ by ring
  simp_rw [h, hz]
  simp

/-- Summing unbiased diagonal probe contractions gives the trace estimator. -/
theorem Structax.Estimators.trace_hutchinson
    (A : Matrix n n 𝕜) (z : s → n → 𝕜) (w : s → 𝕜)
    (hz : ∀ j k, ∑ a, w a * (star (z a j) * z a k) = if j = k then 1 else 0) :
    ∑ a, w a * (star (z a) ⬝ᵥ (A *ᵥ z a)) = A.trace := by
  simp only [dotProduct, Pi.star_apply, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun i _ ↦ Structax.Estimators.diagonal_hutchinson A z w hz i i

end Probes
