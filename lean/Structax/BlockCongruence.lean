module

public import Structax.BlockToeplitz
public import Structax.Updates

public section

open scoped Matrix ComplexOrder

namespace Structax.BlockCongruence

variable {𝕜 m n : Type*} [RCLike 𝕜]

/-- Adjoint pairing on each pair of index sets includes Hermitian diagonal blocks. -/
theorem hermitian_blocks {ι : Type*} {s : ι → Type*}
    (M : Matrix (Sigma s) (Sigma s) 𝕜)
    (h : ∀ i j, (M.submatrix (Sigma.mk i) (Sigma.mk j))ᴴ =
      M.submatrix (Sigma.mk j) (Sigma.mk i)) : M.IsHermitian := by
  ext ⟨i, a⟩ ⟨j, b⟩
  exact congrFun (congrFun (h j i) a) b

/-- Full row rank suffices even for rectangular X. -/
theorem full_rank_gram [Fintype m] [Fintype n] (X : Matrix m n 𝕜)
    (hX : Function.Injective X.vecMul) : (X * Xᴴ).PosDef :=
  Matrix.PosDef.mul_conjTranspose_self X hX

/-- The Gram premise expresses injectivity of the adjoint. -/
theorem full_rank [Fintype m] [Fintype n] (X : Matrix m n 𝕜)
    (D : Matrix n n 𝕜) (hX : (X * Xᴴ).PosDef) (hD : D.PosDef) :
    (X * D * Xᴴ).PosDef :=
  by
    have hinj : Function.Injective Xᴴ.mulVec := by
      intro x y h
      apply hX.mulVec_injective
      simp only [← Matrix.mulVec_mulVec, h]
    simpa only [Matrix.conjTranspose_conjTranspose] using
      hD.conjTranspose_mul_mul_same hinj

/-- Restrict the positive Kronecker product to the paired indices. -/
theorem schur_product (A B : Matrix n n 𝕜) (hA : A.PosDef) (hB : B.PosDef) :
    (A ⊙ B).PosDef :=
  Structax.BlockToeplitz.hadamard_posDef A B hA hB

variable [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n]

/-- The two triangular multipliers in Hermitian elimination are adjoints. -/
theorem block_ldl (A : Matrix m m 𝕜) (B : Matrix m n 𝕜) (D : Matrix n n 𝕜)
    (ha : A.IsHermitian) (hu : IsUnit A) :
    let X := Matrix.fromBlocks (1 : Matrix m m 𝕜) 0 (Bᴴ * A⁻¹) (1 : Matrix n n 𝕜)
    Matrix.fromBlocks A B Bᴴ D =
      X * Matrix.fromBlocks A 0 0 (D - Bᴴ * A⁻¹ * B) * Xᴴ := by
  simpa [Matrix.fromBlocks_conjTranspose, ha.inv.eq] using
    (Structax.Updates.block_ldu A B Bᴴ D).1 hu

/-- The diagonal blocks after applying the inverse unit triangular factors. -/
theorem inverse_diagonal (P : Matrix m m 𝕜) (Q : Matrix n n 𝕜) (F : Matrix n m 𝕜) :
    let Y := Matrix.fromBlocks (1 : Matrix m m 𝕜) 0 (-F) (1 : Matrix n n 𝕜)
    Matrix.diag (Yᴴ * Matrix.fromBlocks P 0 0 Q * Y) =
      Sum.elim (Matrix.diag (P + Fᴴ * Q * F)) (Matrix.diag Q) := by
  simp only [Matrix.fromBlocks_conjTranspose, Matrix.fromBlocks_multiply,
    Matrix.conjTranspose_one, Matrix.conjTranspose_zero, Matrix.conjTranspose_neg,
    Matrix.one_mul, Matrix.mul_one, Matrix.zero_mul, Matrix.mul_zero,
    zero_add, add_zero, Matrix.neg_mul, Matrix.mul_neg, neg_neg]
  funext i
  cases i <;> rfl

end Structax.BlockCongruence
