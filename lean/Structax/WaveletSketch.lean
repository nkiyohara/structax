module

public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.Data.Matrix.Block
public import Mathlib.LinearAlgebra.Matrix.Circulant
public import Mathlib.LinearAlgebra.Matrix.Permutation

public section

open scoped BigOperators Matrix
open Matrix

namespace Structax.WaveletSketch

variable {R n : Type*} [CommRing R] [Fintype n] [DecidableEq n]

lemma orthogonal_mul (A B : Matrix n n R) (hA : Aᵀ * A = 1) (hB : Bᵀ * B = 1) :
    (A * B)ᵀ * (A * B) = 1 := by
  rw [transpose_mul, Matrix.mul_assoc Bᵀ, ← Matrix.mul_assoc Aᵀ, hA, Matrix.one_mul, hB]

/-- A coarser level acts on the approximations and leaves the detail subspace alone. -/
lemma orthogonal_with_identity {m : Type*} [Fintype m] [DecidableEq m]
    (A : Matrix n n R) (hA : Aᵀ * A = 1) :
    let W := fromBlocks A 0 0 (1 : Matrix m m R)
    Wᵀ * W = 1 := by
  simp [fromBlocks_transpose, fromBlocks_multiply, hA]

/-- After embedding each level on its approximation subspace, the full analysis
is the product of the levels and synthesis applies their transposes in reverse. -/
lemma orthogonal_levels (levels : List (Matrix n n R))
    (h : ∀ A ∈ levels, Aᵀ * A = 1) : levels.prodᵀ * levels.prod = 1 := by
  induction levels with
  | nil => simp
  | cons A rest ih =>
    rw [List.prod_cons]
    exact orthogonal_mul A rest.prod (h A (by simp)) (ih fun B hB => h B (by simp [hB]))

section Periodic

variable [AddCommGroup n]

/-- In even/odd input order the low-pass blocks are the two circulants of the
polyphase taps. Reversal and alternating sign switch and transpose the blocks
with a minus on the odd block. The cyclic shift restores the tap origin. -/
def periodicQMF (even odd : n → R) (delay : n) : Matrix (n ⊕ n) (n ⊕ n) R :=
  let A := circulant even
  let B := circulant odd
  let P := (Equiv.addRight delay).permMatrix R
  fromBlocks 1 0 0 P * fromBlocks A B Bᵀ (-Aᵀ)

/-- The even-shift autocorrelation condition on the low-pass taps ensures
orthogonality of periodic QMF analysis. Its transpose is exact synthesis. -/
lemma wavelet_unitary (even odd : n → R) (delay : n)
    (hnorm : circulant even * (circulant even)ᵀ + circulant odd * (circulant odd)ᵀ = 1) :
    (periodicQMF even odd delay)ᵀ * periodicQMF even odd delay = 1 := by
  let A := circulant even
  let B := circulant odd
  let P := (Equiv.addRight delay).permMatrix R
  let W := fromBlocks A B Bᵀ (-Aᵀ)
  have hP : Pᵀ * P = 1 := by
    dsimp only [P]
    rw [transpose_permMatrix, ← permMatrix_mul, mul_inv_cancel, permMatrix_one]
  have hShift : (fromBlocks (1 : Matrix n n R) 0 0 P)ᵀ * fromBlocks 1 0 0 P = 1 := by
    simp [fromBlocks_transpose, fromBlocks_multiply, hP]
  have cross : A * B = B * A := circulant_mul_comm even odd
  have cross' : Bᵀ * Aᵀ = Aᵀ * Bᵀ := by
    simpa only [transpose_mul] using congrArg transpose cross
  have hA : Aᵀ * A = A * Aᵀ := by
    simp only [A, transpose_circulant]
    exact circulant_mul_comm _ _
  have hB : Bᵀ * B = B * Bᵀ := by
    simp only [B, transpose_circulant]
    exact circulant_mul_comm _ _
  have hrows : W * Wᵀ = 1 := by
    change A * Aᵀ + B * Bᵀ = 1 at hnorm
    simp [W, fromBlocks_transpose, fromBlocks_multiply, hnorm, cross, cross', hA, hB,
      add_comm (B * Bᵀ)]
  exact orthogonal_mul _ W hShift (mul_eq_one_comm.mp hrows)

/-- The length-two Haar filters meet the autocorrelation condition exactly. -/
lemma haar_unitary :
    let a : n → ℝ := Pi.single 0 (Real.sqrt (1 / 2))
    (periodicQMF a a 0)ᵀ * periodicQMF a a 0 = 1 := by
  dsimp only
  apply wavelet_unitary
  rw [circulant_single]
  have hs : (scalar n (Real.sqrt (1 / 2)))ᵀ = scalar n (Real.sqrt (1 / 2)) := by
    ext i j
    simp [scalar, diagonal, eq_comm]
  rw [hs, ← map_mul, ← map_add, ← sq, Real.sq_sqrt (by norm_num : 0 ≤ (1 / 2 : ℝ))]
  norm_num

end Periodic

omit [DecidableEq n] in
/-- Scatter adds each signed contribution to its bucket. Gathering those buckets
with the same weights and summing over the slots is the transpose action. The
identity allows collisions and arbitrary weights, including scaled signs. -/
lemma sparse_sketch_adjoint {m s : Type*} [Fintype m] [DecidableEq m] [Fintype s]
    (bucket : n → s → m) (weight : n → s → R) (x : n → R) (y : m → R) :
    (∑ i, (∑ j, ∑ k, if bucket j k = i then weight j k * x j else 0) * y i) =
      ∑ j, x j * ∑ k, weight j k * y (bucket j k) := by
  simp_rw [Finset.sum_mul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro j _
  rw [Finset.sum_comm, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro k _
  simp_rw [ite_mul, zero_mul]
  rw [Finset.sum_ite_eq, ite_eq_left (Finset.mem_univ _)]
  ring

end Structax.WaveletSketch
