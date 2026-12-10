module

public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
public import Mathlib.Data.Matrix.Block
public import Mathlib.Tactic

public section

open scoped Matrix

namespace Structax.RandNLA

/-- The SVD of the sampled adjoint action gives the Gram spectrum of the
projected approximation. A lifted triplet satisfies its adjoint equation
exactly, and its other residual is the component outside the sampled range. -/
theorem randomized_svd_projection {𝕜 m n k : Type*} [CommRing 𝕜] [StarRing 𝕜]
    [Fintype m] [Fintype n] [Fintype k] [DecidableEq m] [DecidableEq k]
    (A : Matrix m n 𝕜) (Q : Matrix m k 𝕜) (hQ : Qᴴ * Q = 1)
    (v : n → 𝕜) (w : k → 𝕜) (s : 𝕜) :
    let B := Aᴴ * Q
    (Q * Bᴴ)ᴴ * (Q * Bᴴ) = B * Bᴴ ∧
    (B *ᵥ w = s • v → Aᴴ *ᵥ (Q *ᵥ w) = s • v) ∧
    (Bᴴ *ᵥ v = s • w →
      A *ᵥ v - s • (Q *ᵥ w) = (1 - Q * Qᴴ) *ᵥ (A *ᵥ v)) := by
  dsimp only
  refine ⟨?_, ?_, ?_⟩
  · simp only [Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose]
    rw [Matrix.mul_assoc, ← Matrix.mul_assoc Qᴴ Q, hQ, Matrix.one_mul]
  · rw [Matrix.mulVec_mulVec]
    exact id
  · intro h
    simp only [Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose,
      ← Matrix.mulVec_mulVec] at h
    rw [Matrix.sub_mulVec, Matrix.one_mulVec, ← Matrix.mulVec_mulVec, h, Matrix.mulVec_smul]

variable {R m n r s : Type*} [Field R]

/-- On the range A = C D, a sketch whose cross Gram has a right inverse
reconstructs A. This includes A = U Λ Uᴴ with C = A Ω and a square
invertible range-coordinate sketch; oversized sketches require a pseudoinverse. -/
lemma nystrom_reconstruction [Fintype n] [Fintype r] [DecidableEq r]
    (A : Matrix n n R) (Ω : Matrix n r R) (ΩH : Matrix r n R)
    (D : Matrix r n R) (Ginv : Matrix r r R)
    (hspan : A = (A * Ω) * D)
    (hinv : Ginv * (ΩH * A * Ω) = 1) :
    A * Ω * Ginv * ΩH * A = A := by
  calc
    A * Ω * Ginv * ΩH * A = (A * Ω) * (Ginv * (ΩH * A)) := by
      simp only [Matrix.mul_assoc]
    _ = (A * Ω) * (Ginv * (ΩH * ((A * Ω) * D))) := by
      conv_rhs => rw [← hspan]
    _ = (A * Ω) * ((Ginv * (ΩH * A * Ω)) * D) := by
      simp only [Matrix.mul_assoc]
    _ = A := by rw [hinv, Matrix.one_mul, ← hspan]

/-- Nyström with the actual cross-Gram inverse is exact when the sampled
columns span A. For a Hermitian matrix ΩH is Ωᴴ. An invertible cross Gram
forces the sketch width to equal the rank; oversampled sketches use a
pseudoinverse instead. -/
theorem nystrom_exact_on_range [Fintype n] [Fintype r] [DecidableEq r]
    (A : Matrix n n R) (Ω : Matrix n r R) (ΩH : Matrix r n R)
    (D : Matrix r n R) (hspan : A = (A * Ω) * D)
    (hgram : IsUnit (ΩH * A * Ω).det) :
    A * Ω * (ΩH * A * Ω)⁻¹ * ΩH * A = A := by
  exact nystrom_reconstruction A Ω ΩH D _ hspan (Matrix.nonsing_inv_mul _ hgram)

/-- An exact column range with a left inverse gives the ID interpolation. -/
theorem id_projection_exact [Fintype n] [Fintype r] [DecidableEq r]
    (C : Matrix m r R) (Cplus : Matrix r m R) (P : Matrix r n R)
    [Fintype m] (hleft : Cplus * C = 1) :
    C * (Cplus * (C * P)) = C * P := by
  rw [← Matrix.mul_assoc Cplus, hleft, Matrix.one_mul]

/-- CUR is exact when the column and row projectors fix A. Moore–Penrose
inverses satisfy these hypotheses whenever their ranges contain A. -/
theorem cur_projection_exact [Fintype m] [Fintype n] [Fintype r] [Fintype s]
    (A : Matrix m n R) (C : Matrix m r R) (Cplus : Matrix r m R)
    (B : Matrix s n R) (Bplus : Matrix n s R)
    (hcol : C * Cplus * A = A) (hrow : A * Bplus * B = A) :
    C * (Cplus * A * Bplus) * B = A := by
  calc
    C * (Cplus * A * Bplus) * B = (C * Cplus * A) * Bplus * B := by
      simp only [Matrix.mul_assoc]
    _ = A := by rw [hcol, hrow]

/-- The block diagonal of inverse blocks is the inverse of the block diagonal. -/
theorem block_jacobi_inverse_diagonal [Fintype m] [Fintype n]
    [DecidableEq m] [DecidableEq n]
    (A Ainv : Matrix m m R) (B Binv : Matrix n n R)
    (ha : A * Ainv = 1) (hb : B * Binv = 1) :
    (Matrix.fromBlocks A 0 0 B)⁻¹ = Matrix.fromBlocks Ainv 0 0 Binv := by
  apply Matrix.inv_eq_right_inv
  simp [Matrix.fromBlocks_multiply, ha, hb, Matrix.fromBlocks_one]

/-- A shared probe is linear before averaging, so fusion preserves each
trace/diagonal sample and its expectation. Independence is not needed here. -/
theorem shared_probe_linearity [Fintype n]
    (A B : Matrix m n R) (z : n → R) (u v : R) :
    (u • A + v • B) *ᵥ z = u • (A *ᵥ z) + v • (B *ᵥ z) := by
  simp [Matrix.add_mulVec, Matrix.smul_mulVec]

/-- An IC(0) off-diagonal update satisfies its retained entry equation. -/
theorem ic0_entry (a correction pivot : R) (hp : pivot ≠ 0) :
    ((a - correction) / pivot) * pivot + correction = a := by
  field_simp
  ring

end Structax.RandNLA
