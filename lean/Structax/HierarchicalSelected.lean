module

public import Structax.Hierarchical

public section

open scoped Matrix

variable {R m n : Type*} [Field R] [StarRing R]
variable [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n]

omit [StarRing R] in
/-- The block Schur selected-inverse identity; only its two diagonal blocks
are needed at the next level of the hierarchy. -/
theorem Structax.HierarchicalSelected.inverse_diagonal
    (A : Matrix m m R) (B : Matrix m n R) (C : Matrix n m R) (D : Matrix n n R)
    [Invertible A] [Invertible (D - C * ⅟A * B)]
    [Invertible (Matrix.fromBlocks A B C D)] :
    Matrix.diag (⅟(Matrix.fromBlocks A B C D)) =
      Sum.elim (Matrix.diag (⅟A + ⅟A * B * ⅟(D - C * ⅟A * B) * C * ⅟A))
        (Matrix.diag (⅟(D - C * ⅟A * B))) := by
  rw [Matrix.invOf_fromBlocks₁₁_eq]
  exact Structax.Hierarchical.diagonal _ _ _ _

omit [StarRing R] in
/-- Trace reduction sums the Schur selected-inverse diagonal blocks. -/
theorem Structax.HierarchicalSelected.inverse_trace
    (A : Matrix m m R) (B : Matrix m n R) (C : Matrix n m R) (D : Matrix n n R)
    [Invertible A] [Invertible (D - C * ⅟A * B)]
    [Invertible (Matrix.fromBlocks A B C D)] :
    (⅟(Matrix.fromBlocks A B C D)).trace =
      (⅟A + ⅟A * B * ⅟(D - C * ⅟A * B) * C * ⅟A).trace +
        (⅟(D - C * ⅟A * B)).trace := by
  rw [Matrix.invOf_fromBlocks₁₁_eq]
  exact Structax.Hierarchical.trace _ _ _ _

omit [DecidableEq m] [DecidableEq n] in
/-- One symmetric elimination step preserves the represented positive matrix.
The active Schur root is shared by sampling, solving and selected inversion. -/
theorem Structax.HierarchicalSelected.hss_root
    (L : Matrix m m R) (C : Matrix n m R) (S : Matrix n n R) :
    let F := Matrix.fromBlocks L 0 C S
    F * Fᴴ = Matrix.fromBlocks (L * Lᴴ) (L * Cᴴ) (C * Lᴴ) (C * Cᴴ + S * Sᴴ) := by
  simp [Matrix.fromBlocks_conjTranspose, Matrix.fromBlocks_multiply]

omit [StarRing R] in
/-- Substitution through a symmetric elimination root solves the represented map. -/
theorem Structax.HierarchicalSelected.hss_root_solve
    (L : Matrix m m R) (C : Matrix n m R) (S : Matrix n n R)
    (a : m → R) (b : n → R) (hL : IsUnit L) (hS : IsUnit S) :
    Matrix.fromBlocks L 0 C S *ᵥ Sum.elim (L⁻¹ *ᵥ a)
      (S⁻¹ *ᵥ (b - C *ᵥ (L⁻¹ *ᵥ a))) = Sum.elim a b :=
  Structax.Hierarchical.hodlr_root_solve L C S a b hL hS

omit [StarRing R] in
/-- Unitary basis changes have unit determinant modulus; the triangular
elimination root contributes only its local pivot determinants. -/
theorem Structax.HierarchicalSelected.hss_root_det
    (Q : Matrix (m ⊕ n) (m ⊕ n) R)
    (L : Matrix m m R) (C : Matrix n m R) (S : Matrix n n R) :
    (Q * Matrix.fromBlocks L 0 C S).det = Q.det * (L.det * S.det) := by
  rw [Matrix.det_mul, Matrix.det_fromBlocks_zero₁₂]

/-- The local selected-inverse propagation used at each symmetric HSS node.
`T` lifts the surviving coordinates and `D` is the eliminated inverse block. -/
lemma Structax.HierarchicalSelected.selected_congruence
    (D : Matrix m m R) (T : Matrix m n R) (G : Matrix n n R) :
    Matrix.fromBlocks (1 : Matrix m m R) T 0 (1 : Matrix n n R) *
      Matrix.fromBlocks D 0 0 G *
      (Matrix.fromBlocks (1 : Matrix m m R) T 0 (1 : Matrix n n R))ᴴ =
      Matrix.fromBlocks (D + T * G * Tᴴ) (T * G) (G * Tᴴ) G := by
  simp [Matrix.fromBlocks_conjTranspose, Matrix.fromBlocks_multiply]


omit [StarRing R] in
/-- The general nested elimination selects the same inverse Schur blocks,
without assuming that the upper and lower sibling couplings are adjoints. -/
theorem Structax.HierarchicalSelected.general_inverse_diagonal
    (A : Matrix m m R) (B : Matrix m n R) (C : Matrix n m R) (D : Matrix n n R)
    [Invertible A] [Invertible (D - C * ⅟A * B)]
    [Invertible (Matrix.fromBlocks A B C D)] :
    Matrix.diag (⅟(Matrix.fromBlocks A B C D)) =
      Sum.elim (Matrix.diag (⅟A + ⅟A * B * ⅟(D - C * ⅟A * B) * C * ⅟A))
        (Matrix.diag (⅟(D - C * ⅟A * B))) :=
  Structax.HierarchicalSelected.inverse_diagonal A B C D

omit [StarRing R] in
/-- General HSS trace queries reuse the selected inverse blocks. -/
theorem Structax.HierarchicalSelected.general_inverse_trace
    (A : Matrix m m R) (B : Matrix m n R) (C : Matrix n m R) (D : Matrix n n R)
    [Invertible A] [Invertible (D - C * ⅟A * B)]
    [Invertible (Matrix.fromBlocks A B C D)] :
    (⅟(Matrix.fromBlocks A B C D)).trace =
      (⅟A + ⅟A * B * ⅟(D - C * ⅟A * B) * C * ⅟A).trace +
        (⅟(D - C * ⅟A * B)).trace :=
  Structax.HierarchicalSelected.inverse_trace A B C D

omit [StarRing R] in
/-- The determinant lemma is the internal factorization identity used by
nested Woodbury elimination. Its interface is at most the stored ranks. -/
theorem Structax.HierarchicalSelected.nested_det
    (A : Matrix m m R) (U : Matrix m n R) (V : Matrix n m R)
    (hA : IsUnit A.det) :
    (A + U * V).det = A.det * (1 + V * A⁻¹ * U).det :=
  Matrix.det_add_mul U V hA


omit [StarRing R] in
/-- The inverse interface update at a nested HSS node is the Woodbury
identity with the sibling coupling absorbed into its column basis. -/
theorem Structax.HierarchicalSelected.nested_factor
    (A : Matrix m m R) (U : Matrix m n R) (V : Matrix n m R)
    (hA : IsUnit A) (hS : IsUnit (1 + V * A⁻¹ * U)) :
    (A + U * V)⁻¹ = A⁻¹ - A⁻¹ * U * (1 + V * A⁻¹ * U)⁻¹ * V * A⁻¹ := by
  simpa using Matrix.add_mul_mul_inv_eq_sub A U (1 : Matrix n n R) V hA isUnit_one
    (by simpa using hS)

omit [StarRing R] in
/-- Applying the stored inverse interface correction solves the full sibling
system, including nonsymmetric and complex couplings. -/
theorem Structax.HierarchicalSelected.nested_solve
    (A : Matrix m m R) (U : Matrix m n R) (V : Matrix n m R) (b : m → R)
    (hA : IsUnit A) (hS : IsUnit (1 + V * A⁻¹ * U)) (hB : IsUnit (A + U * V)) :
    (A + U * V) *ᵥ ((A⁻¹ - A⁻¹ * U * (1 + V * A⁻¹ * U)⁻¹ * V * A⁻¹) *ᵥ b) = b := by
  rw [← Structax.HierarchicalSelected.nested_factor A U V hA hS,
    Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ ((A + U * V).isUnit_iff_isUnit_det.mp hB),
    Matrix.one_mulVec]
