module

public import Mathlib.LinearAlgebra.Matrix.SchurComplement
public import Mathlib.LinearAlgebra.Matrix.Block
public import Mathlib.LinearAlgebra.Matrix.Trace

public section

/-! # Block elimination and rotations -/

open scoped Matrix

variable {R m n : Type*} [Field R] [StarRing R]
variable [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n]

omit [DecidableEq m] [DecidableEq n] in
/-- A diagonal Cholesky block and its adjacent off-diagonal block leave a
Schur complement on the remaining rows. -/
theorem Structax.BlockBanded.cholesky
    (L : Matrix m m R) (C : Matrix n m R) (D : Matrix n n R) :
    let W := Matrix.fromBlocks L 0 C (0 : Matrix n n R)
    Matrix.fromBlocks (L * Lᴴ) (L * Cᴴ) (C * Lᴴ) D =
      W * Wᴴ + Matrix.fromBlocks 0 0 0 (D - C * Cᴴ) := by
  dsimp only
  simp only [Matrix.fromBlocks_conjTranspose, Matrix.conjTranspose_zero, Matrix.fromBlocks_multiply,
    Matrix.mul_zero, add_zero]
  rw [Matrix.fromBlocks_add]
  simp [add_sub_cancel]

omit [StarRing R] in
/-- Block LU takes one Schur step; a row permutation can be absorbed into the
left diagonal factor of the pivot before this identity is applied. -/
theorem Structax.BlockBanded.lu
    (L U : Matrix m m R) (B : Matrix m n R) (C : Matrix n m R) (D : Matrix n n R)
    (hL : IsUnit L) (hU : IsUnit U) :
    Matrix.fromBlocks (L * U) B C D =
      Matrix.fromBlocks L 0 (C * U⁻¹) (1 : Matrix n n R) *
        Matrix.fromBlocks U (L⁻¹ * B) 0 (D - C * U⁻¹ * (L⁻¹ * B)) := by
  simp only [Matrix.fromBlocks_multiply, Matrix.zero_mul, Matrix.mul_zero, add_zero,
    Matrix.one_mul, Matrix.mul_assoc]
  rw [Matrix.mul_nonsing_inv_cancel_left _ _ (L.isUnit_iff_isUnit_det.mp hL),
    Matrix.nonsing_inv_mul _ (U.isUnit_iff_isUnit_det.mp hU),
    Matrix.mul_one, add_sub_cancel]

omit [StarRing R] [DecidableEq m] [DecidableEq n] in
/-- A block bidiagonal action is the sum of its diagonal and adjacent block actions,
for both lower and upper orientations. -/
theorem Structax.BlockBanded.bidiagonal_apply
    (A : Matrix m m R) (B : Matrix m n R) (C : Matrix n m R) (D : Matrix n n R)
    (x : m → R) (y : n → R) :
    (Matrix.fromBlocks A 0 C D *ᵥ Sum.elim x y =
      Sum.elim (A *ᵥ x) (C *ᵥ x + D *ᵥ y)) ∧
    (Matrix.fromBlocks A B 0 D *ᵥ Sum.elim x y =
      Sum.elim (A *ᵥ x + B *ᵥ y) (D *ᵥ y)) := by
  simp [Matrix.fromBlocks_mulVec, Function.comp_def]

omit [StarRing R] in
/-- One forward substitution step solves a block bidiagonal system. -/
theorem Structax.BlockBanded.bidiagonal_solve
    (A : Matrix m m R) (C : Matrix n m R) (D : Matrix n n R)
    (a : m → R) (b : n → R)
    (hA : IsUnit A) (hD : IsUnit D) :
    let x := A⁻¹ *ᵥ a
    Matrix.fromBlocks A 0 C D *ᵥ Sum.elim x (D⁻¹ *ᵥ (b - C *ᵥ x)) = Sum.elim a b := by
  dsimp only
  simp [Matrix.fromBlocks_mulVec, Function.comp_def, Matrix.mulVec_mulVec,
    Matrix.mul_nonsing_inv _ (A.isUnit_iff_isUnit_det.mp hA),
    Matrix.mul_nonsing_inv _ (D.isUnit_iff_isUnit_det.mp hD), add_sub_cancel]

omit [StarRing R] in
/-- The determinant of a block bidiagonal triangle multiplies the pivot-block determinants. -/
theorem Structax.BlockBanded.bidiagonal_det [LinearOrder m] [LinearOrder n]
    (A : Matrix m m R) (C : Matrix n m R) (D : Matrix n n R)
    (hA : A.IsLowerTriangular) (hD : D.IsLowerTriangular) :
    (Matrix.fromBlocks A 0 C D).det = (∏ i, A i i) * ∏ j, D j j := by
  rw [Matrix.det_fromBlocks_zero₁₂, Matrix.det_of_isLowerTriangular A hA,
    Matrix.det_of_isLowerTriangular D hD]

omit [StarRing R] in
/-- The leading selected inverse block is recovered from the trailing inverse
of the two bidiagonal factors. -/
theorem Structax.BlockBanded.selected_inverse
    (L U : Matrix m m R) (C : Matrix n m R) (B : Matrix m n R)
    (X Y : Matrix n n R) (hL : IsUnit L) (hU : IsUnit U)
    (hX : IsUnit X) (hY : IsUnit Y) :
    let A := Matrix.fromBlocks L 0 C X * Matrix.fromBlocks U B 0 Y
    (A⁻¹).toBlocks₁₁ = U⁻¹ * (1 + B * (X * Y)⁻¹ * C) * L⁻¹ := by
  dsimp only
  rw [Matrix.mul_inv_rev, Matrix.inv_fromBlocks_zero₂₁_of_isUnit_iff U B Y (iff_of_true hU hY),
    Matrix.inv_fromBlocks_zero₁₂_of_isUnit_iff L C X (iff_of_true hL hX),
    Matrix.fromBlocks_multiply, Matrix.toBlocks_fromBlocks₁₁, Matrix.mul_inv_rev]
  simp only [Matrix.mul_add, Matrix.add_mul, Matrix.mul_one, Matrix.neg_mul, Matrix.mul_neg,
    neg_neg, Matrix.mul_assoc]

omit [StarRing R] [DecidableEq m] in
/-- Group the even and odd rows. Solving the reduced even system and
back-substituting with the odd diagonal block solves the original system. -/
theorem Structax.BlockBanded.cyclic_reduction
    (A : Matrix m m R) (B : Matrix m n R) (C : Matrix n m R) (D : Matrix n n R)
    (a x : m → R) (b : n → R) (hD : IsUnit D)
    (h : (A - B * D⁻¹ * C) *ᵥ x = a - B *ᵥ (D⁻¹ *ᵥ b)) :
    Matrix.fromBlocks A B C D *ᵥ Sum.elim x (D⁻¹ *ᵥ (b - C *ᵥ x)) = Sum.elim a b := by
  rw [Matrix.sub_mulVec, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec] at h
  have he : A *ᵥ x + B *ᵥ (D⁻¹ *ᵥ b) - B *ᵥ (D⁻¹ *ᵥ (C *ᵥ x)) = a := by
    rw [add_sub_right_comm, h, sub_add_cancel]
  rw [Matrix.fromBlocks_mulVec]
  simp only [Function.comp_def, Sum.elim_inl, Sum.elim_inr, Matrix.mulVec_sub]
  congr 1
  · rw [← add_sub_assoc]
    exact he
  · simp [Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ (D.isUnit_iff_isUnit_det.mp hD),
      Matrix.mul_nonsing_inv_cancel_left _ _ (D.isUnit_iff_isUnit_det.mp hD)]

/-- A unitary plane reduction transports the factorization of the reduced
matrix back to the original rows. -/
theorem Structax.BlockBanded.banded_qr
    (G : Matrix m m R) (A Q : Matrix m n R) (T : Matrix n n R)
    (hG : Gᴴ * G = 1) (hA : G * A = Q * T) (hQ : Qᴴ * Q = 1) :
    A = (Gᴴ * Q) * T ∧ (Gᴴ * Q)ᴴ * (Gᴴ * Q) = 1 := by
  constructor
  · rw [Matrix.mul_assoc, ← hA, ← Matrix.mul_assoc, hG, Matrix.one_mul]
  · have hh := mul_eq_one_comm.mp hG
    rw [Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose,
      ← Matrix.mul_assoc, Matrix.mul_assoc Qᴴ, hh, Matrix.mul_one, hQ]

omit [DecidableEq m] in
/-- Thin QR gives the orthogonal residual equation for the least-squares
solution obtained by solving with the triangular factor. -/
theorem Structax.BlockBanded.banded_lstsq
    (Q : Matrix m n R) (T : Matrix n n R) (b : m → R)
    (hQ : Qᴴ * Q = 1) (hT : IsUnit T) :
    let A := Q * T
    let x := T⁻¹ *ᵥ (Qᴴ *ᵥ b)
    Aᴴ *ᵥ (A *ᵥ x - b) = 0 := by
  dsimp only
  simp only [Matrix.conjTranspose_mul, Matrix.mulVec_sub, Matrix.mulVec_mulVec]
  rw [Matrix.mul_assoc Q T, Matrix.mul_nonsing_inv_cancel_left _ _ (T.isUnit_iff_isUnit_det.mp hT),
    Matrix.mul_assoc Tᴴ, ← Matrix.mul_assoc Qᴴ Q, hQ, Matrix.one_mul, sub_self]

/-- The complementary column of a complex plane rotation gives determinant one. -/
theorem Structax.BlockBanded.rotation_det (a b : R)
    (h : star a * a + star b * b = 1) :
    (!![a, -star b; b, star a] : Matrix (Fin 2) (Fin 2) R).det = 1 := by
  simpa [Matrix.det_fin_two, mul_comm] using h

/-- Applying a fixed sequence of rotations to individual columns is the
same as multiplying the projected operator by their product. -/
theorem Structax.BlockBanded.projected_qr
    (A Q T : Matrix n n R) (hQ : Qᴴ * Q = 1)
    (hcols : ∀ j, Qᴴ *ᵥ (A.col j) = T.col j) :
    A = Q * T := by
  have h : Qᴴ * A = T := by
    ext i j
    exact congrFun (hcols j) i
  rw [← h, ← Matrix.mul_assoc, mul_eq_one_comm.mp hQ, Matrix.one_mul]


omit [StarRing R] in
/-- A finite block triangle has the product of its diagonal-block determinants.
The order on the block indices can be reversed for a lower triangle. -/
theorem Structax.BlockBanded.structured_bidiagonal_det
    {ι : Type*} [Fintype ι] [DecidableEq ι] [LinearOrder ι]
    (M : Matrix m m R) (block : m → ι) (h : M.BlockTriangular block) :
    M.det = ∏ i : ι, (M.toSquareBlock block i).det := by
  exact h.det_fintype


omit [StarRing R] [DecidableEq m] [DecidableEq n] in
/-- Cyclic elimination composes affine steps; the transfer product retains
its diagonal part and both exact low-rank updates. -/
theorem Structax.BlockBanded.structured_cyclic_reduction
    (D E : Matrix m m R) (U X : Matrix m n R) (V Y : Matrix n m R) (a b x : m → R) :
    ((E + X * Y) *ᵥ ((D + U * V) *ᵥ x + a) + b =
      ((E + X * Y) * (D + U * V)) *ᵥ x + ((E + X * Y) *ᵥ a + b)) ∧
    ((E + X * Y) * (D + U * V) =
      E * D + ((E + X * Y) * U) * V + X * (Y * D)) := by
  constructor
  · rw [Matrix.mulVec_add, Matrix.mulVec_mulVec, add_assoc]
  · simp only [Matrix.add_mul, Matrix.mul_add, Matrix.mul_assoc]
    abel

omit [StarRing R] in
/-- The trace of an inverse triangle times a matching triangle depends only
on their diagonal blocks, for both lower and upper triangles. -/
theorem Structax.BlockBanded.triangular_inverse_trace
    (A E : Matrix m m R) (D F : Matrix n n R)
    (C G : Matrix n m R) (B H : Matrix m n R) (hA : IsUnit A) (hD : IsUnit D) :
    ((Matrix.fromBlocks A 0 C D)⁻¹ * Matrix.fromBlocks E 0 G F).trace =
      (A⁻¹ * E).trace + (D⁻¹ * F).trace ∧
    ((Matrix.fromBlocks A B 0 D)⁻¹ * Matrix.fromBlocks E H 0 F).trace =
      (A⁻¹ * E).trace + (D⁻¹ * F).trace := by
  constructor
  · rw [Matrix.inv_fromBlocks_zero₁₂_of_isUnit_iff A C D (iff_of_true hA hD)]
    simp [Matrix.fromBlocks_multiply, Matrix.trace, Fintype.sum_sum_type]
  · rw [Matrix.inv_fromBlocks_zero₂₁_of_isUnit_iff A B D (iff_of_true hA hD)]
    simp [Matrix.fromBlocks_multiply, Matrix.trace, Fintype.sum_sum_type]

omit [Field R] [StarRing R] [DecidableEq m] [DecidableEq n] [Fintype m] [Fintype n] in
/-- A block triangle's main diagonal is exactly the concatenated block diagonals. -/
theorem Structax.BlockBanded.bidiagonal_diagonal
    (A : Matrix m m R) (B : Matrix m n R) (C : Matrix n m R) (D : Matrix n n R) :
    (Matrix.fromBlocks A B C D).diag = Sum.elim A.diag D.diag := by
  funext i
  cases i <;> rfl

omit [StarRing R] [DecidableEq m] [DecidableEq n] in
/-- The trace ignores all off-diagonal blocks. -/
theorem Structax.BlockBanded.bidiagonal_trace
    (A : Matrix m m R) (B : Matrix m n R) (C : Matrix n m R) (D : Matrix n n R) :
    (Matrix.fromBlocks A B C D).trace = A.trace + D.trace := by
  simp [Matrix.trace, Matrix.diag]

omit [StarRing R] in
/-- Inverting either block triangle inverts its diagonal blocks independently. -/
theorem Structax.BlockBanded.bidiagonal_inverse_diagonal
    (A : Matrix m m R) (B : Matrix m n R) (C : Matrix n m R) (D : Matrix n n R)
    (hA : IsUnit A) (hD : IsUnit D) :
    ((Matrix.fromBlocks A 0 C D)⁻¹).diag = Sum.elim A⁻¹.diag D⁻¹.diag ∧
    ((Matrix.fromBlocks A B 0 D)⁻¹).diag = Sum.elim A⁻¹.diag D⁻¹.diag := by
  constructor
  · rw [Matrix.inv_fromBlocks_zero₁₂_of_isUnit_iff A C D (iff_of_true hA hD)]
    exact Structax.BlockBanded.bidiagonal_diagonal _ _ _ _
  · rw [Matrix.inv_fromBlocks_zero₂₁_of_isUnit_iff A B D (iff_of_true hA hD)]
    exact Structax.BlockBanded.bidiagonal_diagonal _ _ _ _

omit [StarRing R] [DecidableEq m] [DecidableEq n] [Fintype m] [Fintype n] in
/-- Weighted band assembly commutes with reading every block entry. -/
theorem Structax.BlockBanded.combine_bands {ι : Type*} [Fintype ι]
    (w : ι → R) (A : ι → Matrix m n R) (i : m) (j : n) :
    (∑ t, w t • A t) i j = ∑ t, w t * A t i j := by
  simp [Matrix.sum_apply]

omit [StarRing R] [DecidableEq m] [DecidableEq n] [Fintype m] in
/-- Block-offset convolution is matrix multiplication with the inner index split
into its block and within-block coordinates; zero bands contribute zero summands. -/
theorem Structax.BlockBanded.multiply_bands {p q r s : Type*} [Fintype p]
    (A : Matrix (m × q) (n × p) R) (B : Matrix (n × p) (r × s) R)
    (i : m × q) (j : r × s) :
    (A * B) i j = ∑ k, ∑ t, A i (k, t) * B (k, t) j := by
  exact Fintype.sum_prod_type _

omit [StarRing R] [DecidableEq m] [DecidableEq n] [Fintype m] [Fintype n] in
/-- Adding direct sums and diagonal shifts adds each independent block. -/
theorem Structax.BlockBanded.combine_direct_sum
    (A E : Matrix m m R) (D F : Matrix n n R) (w v : R) :
    w • Matrix.fromBlocks A 0 0 D + v • Matrix.fromBlocks E 0 0 F =
      Matrix.fromBlocks (w • A + v • E) 0 0 (w • D + v • F) := by
  ext i j
  cases i <;> cases j <;> simp [Matrix.fromBlocks]

omit [StarRing R] [DecidableEq m] [DecidableEq n] [Fintype m] [Fintype n] in
/-- Aligned direct sums multiply block by block, including rectangular blocks. -/
theorem Structax.BlockBanded.multiply_direct_sum {p q r s : Type*}
    (A : Matrix m p R) (D : Matrix n q R) (B : Matrix p r R) (E : Matrix q s R)
    [Fintype p] [Fintype q] :
    Matrix.fromBlocks A 0 0 D * Matrix.fromBlocks B 0 0 E =
      Matrix.fromBlocks (A * B) 0 0 (D * E) := by
  simp [Matrix.fromBlocks_multiply]
