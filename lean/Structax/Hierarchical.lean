module

public import Mathlib.LinearAlgebra.Matrix.SchurComplement
public import Mathlib.LinearAlgebra.Matrix.Block
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Mathlib.LinearAlgebra.Matrix.Hermitian

public section

/-! # Hierarchical low-rank operators and direct factorizations -/

open scoped Matrix

variable {R m n r : Type*} [Field R] [StarRing R]
variable [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n] [Fintype r] [DecidableEq r]

omit [Field R] [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n] [StarRing R] in
/-- The diagonal of a hierarchical block matrix depends only on its diagonal blocks. -/
theorem Structax.Hierarchical.diagonal
    (D1 : Matrix m m R) (B : Matrix m n R) (C : Matrix n m R) (D2 : Matrix n n R) :
    Matrix.diag (Matrix.fromBlocks D1 B C D2) = Sum.elim (Matrix.diag D1) (Matrix.diag D2) := by
  ext x
  cases x <;> rfl

omit [DecidableEq m] [DecidableEq n] [StarRing R] in
/-- The trace of a hierarchical block matrix sums the traces of its diagonal blocks. -/
theorem Structax.Hierarchical.trace
    (D1 : Matrix m m R) (B : Matrix m n R) (C : Matrix n m R) (D2 : Matrix n n R) :
    (Matrix.fromBlocks D1 B C D2).trace = D1.trace + D2.trace := by
  simp [Matrix.trace, Matrix.diag]

omit [DecidableEq m] in
/-- One level of HODLR hierarchical Cholesky factors two sibling leaves and absorbs
their whitened low-rank coupling into the trailing Schur complement factor. -/
theorem Structax.Hierarchical.hodlr_cholesky
    (L1 : Matrix m m R) (L2 : Matrix n n R) (W : Matrix m n R) (S : Matrix n n R)
    (hS : S * Sᴴ = 1 - Wᴴ * W) :
    let F := Matrix.fromBlocks L1 0 (L2 * Wᴴ) (L2 * S)
    Matrix.fromBlocks (L1 * L1ᴴ) (L1 * W * L2ᴴ) (L2 * Wᴴ * L1ᴴ) (L2 * L2ᴴ) = F * Fᴴ := by
  dsimp only
  simp only [Matrix.fromBlocks_conjTranspose, Matrix.conjTranspose_zero, Matrix.fromBlocks_multiply,
    Matrix.mul_zero, Matrix.zero_mul, add_zero, Matrix.conjTranspose_mul,
    Matrix.conjTranspose_conjTranspose, Matrix.mul_assoc]
  congr 1
  calc
    L2 * L2ᴴ = L2 * (Wᴴ * W + (1 - Wᴴ * W)) * L2ᴴ := by simp [add_sub_cancel]
    _ = L2 * (Wᴴ * W + S * Sᴴ) * L2ᴴ := by rw [hS]
    _ = L2 * (Wᴴ * (W * L2ᴴ)) + L2 * (S * (Sᴴ * L2ᴴ)) := by
          simp [Matrix.mul_add, Matrix.add_mul, Matrix.mul_assoc]

omit [StarRing R] in
/-- Forward substitution on a hierarchical lower-triangular root solves both blocks
in one leaf-to-root pass. -/
theorem Structax.Hierarchical.hodlr_root_solve
    (L1 : Matrix m m R) (K : Matrix n m R) (L2 : Matrix n n R)
    (a : m → R) (b : n → R)
    (hL1 : IsUnit L1) (hL2 : IsUnit L2) :
    let x := L1⁻¹ *ᵥ a
    Matrix.fromBlocks L1 0 K L2 *ᵥ Sum.elim x (L2⁻¹ *ᵥ (b - K *ᵥ x)) = Sum.elim a b := by
  dsimp only
  simp [Matrix.fromBlocks_mulVec, Function.comp_def, Matrix.mulVec_mulVec,
    Matrix.mul_nonsing_inv _ (L1.isUnit_iff_isUnit_det.mp hL1),
    Matrix.mul_nonsing_inv _ (L2.isUnit_iff_isUnit_det.mp hL2), add_sub_cancel]

omit [StarRing R] in
/-- The determinant of a hierarchical root factor multiplies the determinants of
its sibling diagonal factors. -/
theorem Structax.Hierarchical.hodlr_root_det
    (L1 : Matrix m m R) (K : Matrix n m R) (L2 : Matrix n n R) :
    (Matrix.fromBlocks L1 0 K L2).det = L1.det * L2.det :=
  Matrix.det_fromBlocks_zero₁₂ L1 K L2

/-- The determinant of a positive-definite HSS matrix factored as `L Lᴴ` equals the
squared modulus of the product of its hierarchical root determinants. -/
theorem Structax.Hierarchical.hss_logdet
    (L1 : Matrix m m R) (K : Matrix n m R) (L2 : Matrix n n R) :
    let F := Matrix.fromBlocks L1 0 K L2
    (F * Fᴴ).det = (L1.det * star L1.det) * (L2.det * star L2.det) := by
  dsimp only
  rw [Matrix.det_mul, Matrix.det_conjTranspose, Matrix.det_fromBlocks_zero₁₂, star_mul]
  ring

/-- One ULV node step compresses the local basis by a unitary rotation `Q` and
eliminates the decoupled leading block against the reduced Schur complement. -/
theorem Structax.Hierarchical.hss_ulv
    (Q : Matrix (m ⊕ n) (m ⊕ n) R) (A : Matrix (m ⊕ n) (m ⊕ n) R)
    (D11 : Matrix m m R) (D12 : Matrix m n R) (D21 : Matrix n m R) (D22 : Matrix n n R)
    (hQ : Qᴴ * Q = 1) (hD11 : IsUnit D11)
    (hrot : Qᴴ * A * Q = Matrix.fromBlocks D11 D12 D21 D22) :
    let L := Matrix.fromBlocks (1 : Matrix m m R) 0 (D21 * D11⁻¹) 1
    let U := Matrix.fromBlocks (1 : Matrix m m R) (D11⁻¹ * D12) 0 1
    let S := D22 - D21 * D11⁻¹ * D12
    A = Q * (L * Matrix.fromBlocks D11 0 0 S * U) * Qᴴ := by
  dsimp only
  have hQ' : Q * Qᴴ = 1 := mul_eq_one_comm.mp hQ
  have hDdet : IsUnit D11.det := D11.isUnit_iff_isUnit_det.mp hD11
  have hblk : Matrix.fromBlocks D11 D12 D21 D22 =
      Matrix.fromBlocks (1 : Matrix m m R) 0 (D21 * D11⁻¹) 1 *
        Matrix.fromBlocks D11 0 0 (D22 - D21 * D11⁻¹ * D12) *
        Matrix.fromBlocks (1 : Matrix m m R) (D11⁻¹ * D12) 0 1 := by
    simp only [Matrix.fromBlocks_multiply, Matrix.one_mul, Matrix.mul_one, Matrix.zero_mul,
      Matrix.mul_zero, add_zero, zero_add]
    rw [Matrix.mul_nonsing_inv_cancel_left _ _ hDdet,
      Matrix.mul_assoc D21 D11⁻¹ D11, Matrix.nonsing_inv_mul _ hDdet, Matrix.mul_one,
      Matrix.mul_assoc D21 D11⁻¹ D12, add_sub_cancel]
  calc
    A = (Q * Qᴴ) * A * (Q * Qᴴ) := by rw [hQ', Matrix.one_mul, Matrix.mul_one]
    _ = Q * (Qᴴ * A * Q) * Qᴴ := by simp [Matrix.mul_assoc]
    _ = Q * (Matrix.fromBlocks D11 D12 D21 D22) * Qᴴ := by rw [hrot]
    _ = Q * (Matrix.fromBlocks (1 : Matrix m m R) 0 (D21 * D11⁻¹) 1 *
          Matrix.fromBlocks D11 0 0 (D22 - D21 * D11⁻¹ * D12) *
          Matrix.fromBlocks (1 : Matrix m m R) (D11⁻¹ * D12) 0 1) * Qᴴ := by rw [hblk]

/-- Applying the inverse of an HSS ULV factorization rotates by `Qᴴ`, solves the
triangular and reduced core factors, and rotates back by `Q`. -/
theorem Structax.Hierarchical.hss_ulv_solve
    (Q L C U : Matrix n n R) (b : n → R)
    (hQ : Qᴴ * Q = 1) (hL : IsUnit L) (hC : IsUnit C) (hU : IsUnit U) :
    (Q * (L * C * U) * Qᴴ) *ᵥ (Q *ᵥ (U⁻¹ *ᵥ (C⁻¹ *ᵥ (L⁻¹ *ᵥ (Qᴴ *ᵥ b))))) = b := by
  have hQ' : Q * Qᴴ = 1 := mul_eq_one_comm.mp hQ
  have hLmul : L * L⁻¹ = 1 := Matrix.mul_nonsing_inv _ (L.isUnit_iff_isUnit_det.mp hL)
  have hCmul : C * C⁻¹ = 1 := Matrix.mul_nonsing_inv _ (C.isUnit_iff_isUnit_det.mp hC)
  have hUmul : U * U⁻¹ = 1 := Matrix.mul_nonsing_inv _ (U.isUnit_iff_isUnit_det.mp hU)
  simp only [Matrix.mulVec_mulVec, Matrix.mul_assoc]
  have hstep : Q * (L * (C * (U * (Qᴴ * (Q * (U⁻¹ * (C⁻¹ * (L⁻¹ * Qᴴ)))))))) = 1 := by
    calc
      Q * (L * (C * (U * (Qᴴ * (Q * (U⁻¹ * (C⁻¹ * (L⁻¹ * Qᴴ))))))))
        = Q * (L * (C * (U * ((Qᴴ * Q) * (U⁻¹ * (C⁻¹ * (L⁻¹ * Qᴴ))))))) := by
            simp [Matrix.mul_assoc]
      _ = Q * (L * (C * ((U * U⁻¹) * (C⁻¹ * (L⁻¹ * Qᴴ))))) := by
            rw [hQ, Matrix.one_mul]; simp [Matrix.mul_assoc]
      _ = Q * (L * ((C * C⁻¹) * (L⁻¹ * Qᴴ))) := by
            rw [hUmul, Matrix.one_mul]; simp [Matrix.mul_assoc]
      _ = Q * ((L * L⁻¹) * Qᴴ) := by
            rw [hCmul, Matrix.one_mul]; simp [Matrix.mul_assoc]
      _ = Q * Qᴴ := by rw [hLmul, Matrix.one_mul]
      _ = 1 := hQ'
  rw [hstep, Matrix.one_mulVec]

/-- Unitary ULV rotations preserve the determinant, leaving the product of the
decoupled diagonal block determinant and the reduced Schur complement determinant. -/
theorem Structax.Hierarchical.hss_ulv_det
    (Q : Matrix (m ⊕ n) (m ⊕ n) R) (A : Matrix (m ⊕ n) (m ⊕ n) R)
    (D11 : Matrix m m R) (D12 : Matrix m n R) (D21 : Matrix n m R) (D22 : Matrix n n R)
    (hQ : Qᴴ * Q = 1) (hD11 : IsUnit D11)
    (hrot : Qᴴ * A * Q = Matrix.fromBlocks D11 D12 D21 D22) :
    A.det = D11.det * (D22 - D21 * D11⁻¹ * D12).det := by
  have hQdet : Q.det * star Q.det = 1 := by
    have h := congrArg Matrix.det (mul_eq_one_comm.mp hQ)
    rw [Matrix.det_mul, Matrix.det_conjTranspose, Matrix.det_one] at h
    exact h
  have hstep := Structax.Hierarchical.hss_ulv Q A D11 D12 D21 D22 hQ hD11 hrot
  dsimp only at hstep
  have hdet := congrArg Matrix.det hstep
  rw [Matrix.det_mul, Matrix.det_mul, Matrix.det_mul, Matrix.det_mul,
    Matrix.det_conjTranspose, Matrix.det_fromBlocks_zero₁₂, Matrix.det_fromBlocks_zero₁₂,
    Matrix.det_fromBlocks_zero₂₁, Matrix.det_one, Matrix.det_one] at hdet
  calc
    A.det = Q.det * (1 * 1 * (D11.det * (D22 - D21 * D11⁻¹ * D12).det) * (1 * 1)) * star Q.det :=
      hdet
    _ = (Q.det * star Q.det) * (D11.det * (D22 - D21 * D11⁻¹ * D12).det) := by ring
    _ = D11.det * (D22 - D21 * D11⁻¹ * D12).det := by rw [hQdet, one_mul]

omit [StarRing R] [Fintype m] [Fintype n] [Fintype r] [DecidableEq r] in
/-- At every level a weighted diagonal shift changes the two diagonal children
and scales the sibling interactions. Recursing reaches precisely the leaf blocks. -/
theorem Structax.Hierarchical.absorb_diagonal
    (A : Matrix m m R) (B : Matrix m n R) (C : Matrix n m R) (D : Matrix n n R)
    (d : m → R) (e : n → R) (w : R) :
    w • Matrix.fromBlocks A B C D + Matrix.diagonal (Sum.elim d e) =
      Matrix.fromBlocks (w • A + Matrix.diagonal d) (w • B) (w • C)
        (w • D + Matrix.diagonal e) := by
  ext i j
  cases i <;> cases j <;> simp [Matrix.fromBlocks, Matrix.diagonal]
