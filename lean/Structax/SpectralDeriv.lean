module

public import Structax.Spectral
public import Mathlib.Analysis.SpecialFunctions.Pow.Real

public section

open scoped Matrix Kronecker

/-- Squared moduli of unitary modes contract a spectral diagonal. -/
theorem Structax.SpectralDeriv.diagonal_sandwich
    {R n : Type*} [CommRing R] [StarRing R] [Fintype n] [DecidableEq n]
    (Q : Matrix n n R) (d : n → R) (i : n) :
    (Q * Matrix.diagonal d * Qᴴ) i i = ∑ k, (Q i k * star (Q i k)) * d k := by
  rw [Matrix.mul_apply]
  simp only [Matrix.mul_diagonal, Matrix.conjTranspose_apply]
  apply Finset.sum_congr rfl
  intro k _
  ring

/-- Real powers distribute over positive tensor spectra. Combined with the tensor
product eigenbasis, this evaluates each matrix power on its own axis. -/
theorem Structax.SpectralDeriv.power_kronecker
    {𝕜 m n : Type*} [RCLike 𝕜] [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]
    (U : Matrix m m 𝕜) (V : Matrix n n 𝕜) (d : m → ℝ) (e : n → ℝ)
    (hd : ∀ i, 0 ≤ d i) (he : ∀ j, 0 ≤ e j) (p : ℝ) :
    (U ⊗ₖ V) * Matrix.diagonal (fun ij => algebraMap ℝ 𝕜 ((d ij.1 * e ij.2) ^ p)) *
      (Uᴴ ⊗ₖ Vᴴ) =
    (U * Matrix.diagonal (fun i => algebraMap ℝ 𝕜 (d i ^ p)) * Uᴴ) ⊗ₖ
      (V * Matrix.diagonal (fun j => algebraMap ℝ 𝕜 (e j ^ p)) * Vᴴ) := by
  rw [Matrix.mul_kronecker_mul, Matrix.mul_kronecker_mul,
    Matrix.diagonal_kronecker_diagonal]
  congr 2
  apply congrArg Matrix.diagonal
  funext ij
  rw [Real.mul_rpow (hd ij.1) (he ij.2), map_mul]
