module

public import Mathlib.Data.Matrix.ColumnRowPartitioned
public import Structax.Dense
public import Structax.Spectral
public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.LinearAlgebra.Matrix.Kronecker
public import Mathlib.Tactic

public section

open scoped Matrix


section Algebra
variable {R m n r s p q : Type*} [CommRing R]

/-- Selection is linear on each side, including scalar weights. -/
theorem Structax.SelectionLowRank.select_distributes [StarRing R] [Fintype m] [Fintype n]
    (L : Matrix p m R) (A B : Matrix m n R) (S : Matrix q n R) (u v : R) :
    L * (u • A + v • B) * Sᴴ = u • (L * A * Sᴴ) + v • (L * B * Sᴴ) := by
  simp [Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul]

/-- A selected low-rank product only selects the two outer factors. -/
theorem Structax.SelectionLowRank.select_lowrank [StarRing R] [Fintype m] [Fintype n]
    [Fintype r] [Fintype s] (L : Matrix p m R) (U : Matrix m r R) (C : Matrix r s R)
    (V : Matrix n s R) (S : Matrix q n R) :
    L * (U * C * Vᴴ) * Sᴴ = (L * U) * C * (S * V)ᴴ := by
  simp [Matrix.conjTranspose_mul, Matrix.mul_assoc]

/-- An injective principal selection has no off-diagonal collisions. -/
theorem Structax.SelectionLowRank.select_diagonal [DecidableEq m] [DecidableEq p]
    (d : m → R) (f : p → m) (hf : Function.Injective f) :
    (Matrix.diagonal d).submatrix f f = Matrix.diagonal (d ∘ f) := by
  ext i j
  by_cases h : i = j
  · subst j; simp
  · have hij : f i ≠ f j := fun e ↦ h (hf e)
    simp [Matrix.submatrix_apply, h, hij]

/-- Translating both indices preserves the diagonal offset of a stored slice. -/
theorem Structax.SelectionLowRank.slice_entries (start i j : ℤ) :
    (start + j) - (start + i) = j - i := by ring

/-- Thin QR factors move all non-isometric work into a small core. -/
theorem Structax.SelectionLowRank.thin_svd [StarRing R] [Fintype r] [Fintype s]
    [Fintype p] [Fintype q] (U : Matrix m r R) (V : Matrix n s R) (C : Matrix r s R)
    (Qu : Matrix m r R) (Qv : Matrix n s R) (Ru : Matrix r r R) (Rv : Matrix s s R)
    (X : Matrix r p R) (D : Matrix p q R) (Y : Matrix s q R)
    (hu : U = Qu * Ru) (hv : V = Qv * Rv) (hc : Ru * C * Rvᴴ = X * D * Yᴴ) :
    U * C * Vᴴ = (Qu * X) * D * (Qv * Y)ᴴ := by
  subst U; subst V
  simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc]
  have h := congrArg (fun M ↦ Qu * M * Qvᴴ) hc
  simpa only [Matrix.conjTranspose_mul, Matrix.mul_assoc] using h

/-- Horizontal and vertical concatenation multiply to the sum of their products. -/
theorem Structax.SelectionLowRank.concat_lowrank [Fintype r] [Fintype s]
    (U : Matrix m r R) (V : Matrix r n R) (X : Matrix m s R) (Y : Matrix s n R) :
    Matrix.fromCols U X * Matrix.fromRows V Y = U * V + X * Y := by
  exact Matrix.fromCols_mul_fromRows U X V Y

/-- A factored nonnegative diagonal gives the same Gram operator, including zero entries. -/
theorem Structax.SelectionLowRank.psd_diagonal [StarRing R] [Fintype n] [DecidableEq n]
    (B : Matrix m n R) (w t : n → R) (ht : ∀ i, t i * star (t i) = w i) :
    (B * Matrix.diagonal t) * (B * Matrix.diagonal t)ᴴ = B * Matrix.diagonal w * Bᴴ := by
  have h : Matrix.diagonal t * (Matrix.diagonal t)ᴴ = Matrix.diagonal w := by
    rw [Matrix.diagonal_conjTranspose, Matrix.diagonal_mul_diagonal]
    congr 1
    funext i
    exact ht i
  simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc]
  rw [← Matrix.mul_assoc (Matrix.diagonal t), h]

/-- The normal equation of a vertically stacked design has additive Gram and RHS terms. -/
theorem Structax.SelectionLowRank.ridge_normal [StarRing R] [Fintype m] [Fintype n] [Fintype r]
    (A : Matrix m n R) (D : Matrix r n R) (b : Matrix m p R) (c : Matrix r p R) :
    (Matrix.fromRows A D)ᴴ * Matrix.fromRows A D = Aᴴ * A + Dᴴ * D ∧
    (Matrix.fromRows A D)ᴴ * Matrix.fromRows b c = Aᴴ * b + Dᴴ * c := by
  simp [Matrix.conjTranspose_fromRows_eq_fromCols_conjTranspose, Matrix.fromCols_mul_fromRows]

/-- An invertible right scaling transports a normal-equation solution. Uniqueness
is supplied by the full-column-rank condition on the original design. -/
theorem Structax.SelectionLowRank.scaled_lstsq [StarRing R] [Fintype m] [Fintype n] [DecidableEq n]
    (A : Matrix m n R) (D E : Matrix n n R) (x : Matrix n p R) (b : Matrix m p R)
    (hDE : D * E = 1) (hx : Aᴴ * (A * x - b) = 0) :
    (A * D)ᴴ * ((A * D) * (E * x) - b) = 0 := by
  simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc]
  rw [← Matrix.mul_assoc D E, hDE, Matrix.one_mul, hx, Matrix.mul_zero]

/-- If a stacked root is QR, its Gram is RᴴR; no Gram is needed to compute R. -/
theorem Structax.SelectionLowRank.qr_root [StarRing R] [Fintype m] [Fintype r] [DecidableEq r]
    (S : Matrix m n R) (Q : Matrix m r R) (T : Matrix r n R)
    (hQ : Qᴴ * Q = 1) (hS : S = Q * T) :
    Sᴴ * S = Tᴴ * T := by
  subst S
  simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc]
  rw [← Matrix.mul_assoc Qᴴ Q, hQ, Matrix.one_mul]

/-- Reading a root returns a factor with the declared covariance. -/
theorem Structax.SelectionLowRank.root_read [StarRing R] [Fintype n]
    (A : Matrix m m R) (S : Matrix m n R) (h : A = S * Sᴴ) :
    S * Sᴴ = A := h.symm
end Algebra

/-- Frobenius norm is the Euclidean length of the entries. -/
noncomputable def Structax.SelectionLowRank.frobenius {m n : Type*} [Fintype m] [Fintype n]
    (A : Matrix m n ℂ) : ℝ :=
  Real.sqrt (∑ i, ∑ j, Complex.normSq (A i j))

/-- Binary rescaling before a sum of squares preserves its exact-real length. -/
theorem Structax.SelectionLowRank.frobenius_entries {ι : Type*} [Fintype ι] (x : ι → ℝ) (s : ℝ)
    (hs : 0 < s) :
    Real.sqrt (∑ i, (s * x i) ^ 2) = s * Real.sqrt (∑ i, x i ^ 2) := by
  have h : (∑ i, (s * x i) ^ 2) = s ^ 2 * ∑ i, x i ^ 2 := by
    simp only [mul_pow, Finset.mul_sum]
  rw [h, Real.sqrt_mul (sq_nonneg s), Real.sqrt_sq hs.le]

/-- A matrix with k unit entries and all other entries zero has Frobenius norm √k. -/
theorem Structax.SelectionLowRank.frobenius_isometry {ι : Type*} [Fintype ι] :
    Real.sqrt (∑ _ : ι, (1 : ℝ)) = Real.sqrt (Fintype.card ι) := by simp

/-- Disjoint storage combines by summing the squared block norms. -/
theorem Structax.SelectionLowRank.frobenius_blocks {ι κ : Type*} [Fintype ι] [Fintype κ]
    (x : ι → ℝ) (y : κ → ℝ) :
    (∑ i : Sum ι κ, (Sum.elim x y i) ^ 2) = (∑ i, x i ^ 2) + ∑ j, y j ^ 2 := by
  simp [Fintype.sum_sum_type]

/-- Absolute scalar weights scale the Euclidean length. -/
theorem Structax.SelectionLowRank.frobenius_scale {ι : Type*} [Fintype ι] (x : ι → ℝ) (s : ℝ) :
    Real.sqrt (∑ i, (s * x i) ^ 2) = |s| * Real.sqrt (∑ i, x i ^ 2) := by
  simp only [mul_pow, ← Finset.mul_sum]
  rw [Real.sqrt_mul (sq_nonneg s), Real.sqrt_sq_eq_abs]

/-- Isometric multiplication preserves the Gram trace, hence the Frobenius norm. -/
theorem Structax.SelectionLowRank.frobenius_singular {m n r : Type*} [Fintype m] [Fintype r]
    [DecidableEq r] (Q : Matrix m r ℂ) (C : Matrix r n ℂ) (hQ : Qᴴ * Q = 1) :
    (Q * C)ᴴ * (Q * C) = Cᴴ * C := by
  simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc]
  rw [← Matrix.mul_assoc Qᴴ Q, hQ, Matrix.one_mul]

/-- The Frobenius norm of a complex Kronecker product is the product of the norms. -/
theorem Structax.SelectionLowRank.frobenius_kron {m n p q : Type*}
    [Fintype m] [Fintype n] [Fintype p] [Fintype q]
    (A : Matrix m n ℂ) (B : Matrix p q ℂ) :
    Structax.SelectionLowRank.frobenius (Matrix.kronecker A B) =
      Structax.SelectionLowRank.frobenius A * Structax.SelectionLowRank.frobenius B := by
  unfold Structax.SelectionLowRank.frobenius
  have h : (∑ i : m × p, ∑ j : n × q, Complex.normSq ((Matrix.kronecker A B) i j)) =
      (∑ i, ∑ j, Complex.normSq (A i j)) * ∑ i, ∑ j, Complex.normSq (B i j) := by
    simp only [Fintype.sum_prod_type, Matrix.kronecker, Matrix.kroneckerMap_apply,
      Complex.normSq_mul, Finset.sum_mul_sum]
  rw [h, Real.sqrt_mul (Finset.sum_nonneg fun i _ ↦
    Finset.sum_nonneg fun j _ ↦ Complex.normSq_nonneg (A i j))]

/-- The first variation of a sum of squared real components. Together with
2‖A‖ d‖A‖ = d‖A‖² this gives the normalized Frobenius pairing. -/
theorem Structax.SelectionLowRank.frobenius_differential {ι : Type*} [Fintype ι]
    (x dx : ι → ℝ) (t : ℝ) :
    (∑ i, (x i + t * dx i)^2) = (∑ i, x i^2) +
      2 * t * (∑ i, x i * dx i) + t^2 * (∑ i, dx i^2) := by
  simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- The linear term in a varied covariance factor is dS Sᴴ + S dSᴴ. -/
theorem Structax.SelectionLowRank.root_differential {m n : Type*} [Fintype n]
    (S dS : Matrix m n ℂ) :
    (S + dS) * (S + dS)ᴴ = S * Sᴴ + (dS * Sᴴ + S * dSᴴ) + dS * dSᴴ := by
  simp only [Matrix.conjTranspose_add, Matrix.add_mul, Matrix.mul_add]
  abel
