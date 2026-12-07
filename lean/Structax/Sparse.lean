module

public import Structax.Structured

public section

/-! # Sparse triangular elimination and selected inversion -/

open scoped Matrix BigOperators

variable {R n m k : Type*} [Field R] [StarRing R]
variable [Fintype n] [DecidableEq n] [Fintype m] [DecidableEq m]

omit [StarRing R] [Fintype n] in
/-- The diagonal of a sparse matrix sums the contributions at the requested coordinate,
including repeated entries. -/
theorem Structax.Sparse.diagonal [Fintype k]
    (row col : k → n) (v : k → R) (i : n) :
    (∑ p, Matrix.single (row p) (col p) (v p)).diag i =
      ∑ p, if row p = i ∧ col p = i then v p else 0 := by
  simp [Matrix.diag, Matrix.single, eq_comm]

/-- A sparse Cholesky factor in permuted coordinates gives a root in the
original coordinates by applying the inverse permutation to its rows. -/
theorem Structax.Sparse.cholesky (A P L : Matrix n n R) (hP : Pᴴ * P = 1)
    (h : P * A * Pᴴ = L * Lᴴ) :
    A = (Pᴴ * L) * (Pᴴ * L)ᴴ := by
  calc
    A = Pᴴ * (P * A * Pᴴ) * P := by
      simp only [← Matrix.mul_assoc, hP, Matrix.one_mul, Matrix.mul_assoc A, Matrix.mul_one]
    _ = _ := by rw [h, Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose,
      Matrix.mul_assoc, Matrix.mul_assoc, Matrix.mul_assoc]

/-- The unpivoted LDL step restores the eliminated column with a scalar pivot
and updates the trailing block by the corresponding rank-one term. -/
theorem Structax.Sparse.ldlt
    (d : Matrix m m R) (w : Matrix n m R) (A : Matrix n n R) :
    let L := Matrix.fromBlocks (1 : Matrix m m R) 0 w (1 : Matrix n n R)
    Matrix.fromBlocks d (d * wᴴ) (w * d) A =
      L * Matrix.fromBlocks d 0 0 (A - w * d * wᴴ) * Lᴴ := by
  dsimp only
  simp [Matrix.fromBlocks_conjTranspose, Matrix.fromBlocks_multiply, add_sub_cancel]

/-- Taking square roots of the diagonal pivots in a congruence gives a root. -/
theorem Structax.Sparse.ldlt_root
    (L : Matrix n n R) (d s : n → R) (hs : ∀ i, s i * star (s i) = d i) :
    L * Matrix.diagonal d * Lᴴ =
      (L * Matrix.diagonal s) * (L * Matrix.diagonal s)ᴴ := by
  simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc, Matrix.diagonal_conjTranspose,
    ← Matrix.mul_assoc (Matrix.diagonal s), Matrix.diagonal_mul_diagonal]
  exact congrArg (fun v : n → R ↦ L * (Matrix.diagonal v * Lᴴ)) (funext hs).symm

omit [StarRing R] in
/-- A sparse substitution row reads only the support supplied for that row.
Solving for the diagonal pivot gives the original row equation. -/
theorem Structax.Sparse.triangular_solve
    (L : Matrix n n R) (x b : n → R) (i : n) (s : Finset n)
    (hi : i ∉ s) (hL : L i i ≠ 0) (hs : ∀ j, j ≠ i → j ∉ s → L i j = 0)
    (hx : x i = (b i - ∑ j ∈ s, L i j * x j) / L i i) :
    (L *ᵥ x) i = b i := by
  have hsum : (∑ j, L i j * x j) = ∑ j ∈ insert i s, L i j * x j :=
    (Finset.sum_subset (Finset.subset_univ _) fun j _ hj ↦
      mul_eq_zero.mpr (Or.inl (hs j (fun h ↦ hj (h ▸ Finset.mem_insert_self _ _))
        (fun h ↦ hj (Finset.mem_insert_of_mem h))))).symm
  change (∑ j, L i j * x j) = b i
  rw [hsum, Finset.sum_insert hi, hx]
  field_simp
  ring

omit [StarRing R] in
/-- A sparse triangular determinant depends only on the stored diagonal. -/
theorem Structax.Sparse.triangular_det {ι : Type*} [Fintype ι] [LinearOrder ι]
    (T : Matrix ι ι R) (d : ι → R) (hd : T.diag = d)
    (hT : T.IsUpperTriangular ∨ T.IsLowerTriangular) :
    T.det = ∏ i, d i := by
  rw [← hd]
  exact Structax.Structured.banded_triangular_det T hT

omit [StarRing R] in
/-- For a unit lower factor, the inverse diagonal is the inverse pivot
minus the dot product of the selected inverse column with the multipliers. -/
theorem Structax.Sparse.selected_inverse_diagonal
    (Z L : Matrix n n R) (d : n → R) (j : n)
    (h : (Z * L) j j = d j) (hL : L j j = 1) :
    Z j j = d j - ∑ r ∈ Finset.univ.erase j, Z j r * L r j := by
  rw [Matrix.mul_apply, ← Finset.add_sum_erase _ _ (Finset.mem_univ j), hL, mul_one] at h
  rw [← h, add_sub_cancel_right]

omit [StarRing R] in
/-- When the corresponding entry of the inverse upper factor vanishes,
the off-diagonal entry uses only the selected trailing entries in the column's support. -/
theorem Structax.Sparse.selected_inverse_entries
    (Z L : Matrix n n R) (i j : n) (s : Finset n)
    (hj : j ∉ s) (h : (Z * L) i j = 0) (hL : L j j = 1)
    (hs : ∀ r, r ≠ j → r ∉ s → L r j = 0) :
    Z i j = -(∑ r ∈ s, Z i r * L r j) := by
  have hsum : (∑ r, Z i r * L r j) = ∑ r ∈ insert j s, Z i r * L r j :=
    (Finset.sum_subset (Finset.subset_univ _) fun r _ hr ↦
      mul_eq_zero.mpr (Or.inr (hs r (fun e ↦ hr (e ▸ Finset.mem_insert_self _ _))
        (fun e ↦ hr (Finset.mem_insert_of_mem e))))).symm
  rw [Matrix.mul_apply, hsum, Finset.sum_insert hj, hL, mul_one] at h
  exact eq_neg_of_add_eq_zero_left h

omit [StarRing R] in
/-- The linearized inverse equation determines every selected entry of its
derivative through two solves with the original coefficient. -/
theorem Structax.Sparse.selected_inverse_derivative
    (A dA dZ : Matrix n n R) (hA : IsUnit A)
    (h : A * dZ + dA * A⁻¹ = 0) (i j : n) :
    dZ i j = (-(A⁻¹ * dA * A⁻¹)) i j := by
  have e := congrArg (fun M : Matrix n n R ↦ A⁻¹ * M) h
  rw [Matrix.mul_add, Matrix.nonsing_inv_mul_cancel_left _ _ (A.isUnit_iff_isUnit_det.mp hA),
    Matrix.mul_zero, ← Matrix.mul_assoc] at e
  exact congrFun (congrFun (eq_neg_of_add_eq_zero_left e) i) j

/-- The column update leaves a rescaled rank-one modification of the
trailing Schur complement. The equation applies to every pair of tail entries. -/
theorem Structax.Sparse.cholesky_update
    (x y w z t β ρ : R) (hβ : star β = β) (hρstar : star ρ = ρ)
    (hρ : ρ ^ 2 = 1 + β * t * star t) (hn : ρ ≠ 0) :
    ((x + β * w * star t) / ρ) * star ((y + β * z * star t) / ρ) +
      (β / ρ ^ 2) * (w - x * t) * star (z - y * t) =
      x * star y + β * w * star z := by
  simp only [star_div₀, star_add, star_mul, star_sub, star_star, hβ, hρstar]
  field_simp
  rw [hρ]
  ring

omit [StarRing R] [Fintype n] [DecidableEq n] [Fintype m] [DecidableEq m] in
/-- Static sum assembly adds each weighted contribution at its coordinate. -/
theorem Structax.Sparse.assemble_sum [Fintype k]
    (w : k → R) (A : k → Matrix n m R) (i : n) (j : m) :
    (∑ a, w a • A a) i j = ∑ a, w a * A a i j := by
  simp [Matrix.sum_apply, Matrix.smul_apply]

omit [StarRing R] [Fintype n] [DecidableEq n] [DecidableEq m] in
/-- Static product assembly can omit any inner index whose contribution vanishes. -/
theorem Structax.Sparse.assemble_product
    (A : Matrix n m R) (B : Matrix m k R) (i : n) (j : k) (s : Finset m)
    (hs : ∀ p, p ∉ s → A i p = 0 ∨ B p j = 0) :
    (A * B) i j = ∑ p ∈ s, A i p * B p j := by
  rw [Matrix.mul_apply]
  exact (Finset.sum_subset (Finset.subset_univ s)
    (fun p _ hp ↦ mul_eq_zero.mpr (hs p hp))).symm

omit [StarRing R] in
/-- One LU elimination step restores its pivot row and the updated Schur complement. -/
theorem Structax.Sparse.lu
    (d : Matrix m m R) (l : Matrix n m R) (u : Matrix m n R) (A : Matrix n n R) :
    Matrix.fromBlocks d u (l * d) A =
      Matrix.fromBlocks (1 : Matrix m m R) 0 l (1 : Matrix n n R) *
      Matrix.fromBlocks d u 0 (A - l * u) := by
  simp [Matrix.fromBlocks_multiply, add_sub_cancel]

omit [StarRing R] in
/-- The two triangular equations determine the lower and upper selected inverse entries. -/
theorem Structax.Sparse.selected_inverse_lu
    (Z L U : Matrix n n R) (i j : n) (s : Finset n) (hj : j ∉ s)
    (hl : (Z * L) i j = 0) (hu : (U * Z) j i = 0)
    (hL : L j j = 1) (hU : U j j = 1)
    (hsL : ∀ r, r ≠ j → r ∉ s → L r j = 0)
    (hsU : ∀ r, r ≠ j → r ∉ s → U j r = 0) :
    Z i j = -(∑ r ∈ s, Z i r * L r j) ∧
    Z j i = -(∑ r ∈ s, U j r * Z r i) := by
  refine ⟨Structax.Sparse.selected_inverse_entries Z L i j s hj hl hL hsL, ?_⟩
  have h : (Zᵀ * Uᵀ) i j = 0 := by
    rw [← Matrix.transpose_mul]
    exact hu
  simpa [mul_comm] using
    Structax.Sparse.selected_inverse_entries Zᵀ Uᵀ i j s hj h hU hsU

omit [Fintype n] [DecidableEq n] [DecidableEq m] in
/-- The weighted selected entries give an arbitrary row pair of the sandwich. -/
theorem Structax.Sparse.inverse_contraction
    (B C : Matrix n m R) (Z : Matrix m m R) (i j : n) :
    (B * Z * Cᴴ) i j = ∑ c, ∑ r, B i r * Z r c * star (C j c) := by
  simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, Finset.sum_mul]

omit [StarRing R] [Fintype n] [DecidableEq n] in
/-- Applying a matrix to a unit column reads the requested block's column. -/
theorem Structax.Sparse.block_from_columns
    (A : Matrix n m R) (i : n) (j : m) :
    (A *ᵥ Pi.single j 1) i = A i j := by
  simp

omit [StarRing R] [Fintype n] [DecidableEq n] [Fintype m] [DecidableEq m] in
/-- In a batched Schur update, the updated factor column and the new metric
recover each entry of the original trailing block plus the low-rank correction. -/
theorem Structax.Sparse.cholesky_multiple_update
    (x y a b c s ρ : R) (hρ : ρ ^ 2 = 1 + s) (hn : ρ ≠ 0) :
    ((x + b) / ρ) * ((y + c) / ρ) +
        (a - x * c - b * y + x * y * s - (b - x * s) * (c - s * y) / ρ ^ 2) =
      x * y + a := by
  field_simp
  rw [hρ]
  ring

omit [StarRing R] in
/-- A spectral similarity has determinant equal to the product of its eigenvalues. -/
theorem Structax.Sparse.spectral_determinant
    (X Y : Matrix n n R) (d : n → R) (h : Y * X = 1) :
    (X * Matrix.diagonal d * Y).det = ∏ i, d i := by
  rw [Matrix.det_mul, Matrix.det_mul, Matrix.det_diagonal]
  have hdet := congrArg Matrix.det h
  rw [Matrix.det_mul, Matrix.det_one] at hdet
  rw [mul_comm X.det, mul_assoc, mul_comm X.det, hdet, mul_one]

omit [Fintype n] [DecidableEq n] in
/-- The product rule and the linearized inverse equation give the variation
of the complete sandwich, from which a block can be read. -/
theorem Structax.Sparse.inverse_contraction_derivative
    (A dA dZ : Matrix m m R) (B dB C dC : Matrix n m R) (hA : IsUnit A)
    (h : A * dZ + dA * A⁻¹ = 0) :
    dB * A⁻¹ * Cᴴ + B * dZ * Cᴴ + B * A⁻¹ * dCᴴ =
      dB * A⁻¹ * Cᴴ - B * (A⁻¹ * dA * A⁻¹) * Cᴴ + B * A⁻¹ * dCᴴ := by
  have hz : dZ = -(A⁻¹ * dA * A⁻¹) :=
    Matrix.ext fun i j ↦ Structax.Sparse.selected_inverse_derivative A dA dZ hA h i j
  rw [hz, Matrix.mul_neg, Matrix.neg_mul, sub_eq_add_neg]

omit [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n] in
/-- Static assembly respects both entrywise sums and coordinate-shifted block
placement; recursively applying these identities assembles nested sparse blocks. -/
theorem Structax.Sparse.assemble_structures
    (A E : Matrix m m R) (B F : Matrix m n R) (C G : Matrix n m R)
    (D H : Matrix n n R) :
    (Matrix.fromBlocks A B C D + Matrix.fromBlocks E F G H =
      Matrix.fromBlocks (A + E) (B + F) (C + G) (D + H)) ∧
    (A.IsHermitian → Bᴴ = C → D.IsHermitian → (Matrix.fromBlocks A B C D).IsHermitian) := by
  constructor
  · exact Matrix.fromBlocks_add _ _ _ _ _ _ _ _
  · intro hA hBC hD
    exact hA.fromBlocks hBC hD
