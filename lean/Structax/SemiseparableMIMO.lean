module

public import Structax.Semiseparable
public import Structax.PolarWY
public import Structax.Derivatives
public import Mathlib.LinearAlgebra.Matrix.Kronecker
public import Mathlib.LinearAlgebra.Matrix.Block
public import Mathlib.LinearAlgebra.Matrix.SchurComplement

public section

open scoped Matrix BigOperators

namespace Structax.SemiseparableMIMO

variable {R n r p q : Type*} [CommRing R]
variable [Fintype n] [Fintype r] [Fintype p] [Fintype q]

/-- Eliminating the two auxiliary generator states recovers the original system. -/
lemma augmented_solve (D : Matrix n n R) (U : Matrix n r R) (P : Matrix n p R)
    (L : Matrix r n R) (H : Matrix p n R) (x b : n → R) (l : r → R) (h : p → R)
    (hl : l = L *ᵥ x) (hh : h = H *ᵥ x)
    (hb : D *ᵥ x + U *ᵥ l + P *ᵥ h = b) :
    (D + U * L + P * H) *ᵥ x = b := by
  simpa [Matrix.add_mulVec, Matrix.mulVec_mulVec, hl, hh] using hb

/-- A solve in the rotated band returns the solution of the scalar Schur
system after discarding the auxiliary coordinates. -/
theorem augmented_qr_solve [DecidableEq n] [DecidableEq r]
    (D : Matrix n n R) (U : Matrix n r R) (L : Matrix r n R)
    (E E_inv : Matrix r r R) (S Q T : Matrix (n ⊕ r) (n ⊕ r) R)
    (x b : n → R) (y : r → R) (hE : E_inv * E = 1) (hQ : S * Q = 1)
    (hrot : Q * Matrix.fromBlocks D U L E = T)
    (hx : T *ᵥ Sum.elim x y = Q *ᵥ Sum.elim b 0) :
    (D - U * E_inv * L) *ᵥ x = b := by
  have hs : Matrix.fromBlocks D U L E *ᵥ Sum.elim x y = Sum.elim b 0 := by
    have ht := congrArg (fun v ↦ S *ᵥ v) hx
    rwa [← hrot, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, ← Matrix.mul_assoc, hQ,
      Matrix.one_mul, Matrix.one_mulVec] at ht
  rw [Matrix.fromBlocks_mulVec] at hs
  have h₁ := congrArg (fun v : n ⊕ r → R ↦ v ∘ Sum.inl) hs
  have h₂ := congrArg (fun v : n ⊕ r → R ↦ v ∘ Sum.inr) hs
  change D *ᵥ x + U *ᵥ y = b at h₁
  change L *ᵥ x + E *ᵥ y = 0 at h₂
  have hstate : E *ᵥ y = -(L *ᵥ x) := by
    calc
      _ = (L *ᵥ x + E *ᵥ y) - L *ᵥ x := by abel
      _ = _ := by rw [h₂, zero_sub]
  have hy : y = -(E_inv *ᵥ (L *ᵥ x)) := by
    rw [← Matrix.mulVec_neg, ← hstate, Matrix.mulVec_mulVec, hE, Matrix.one_mulVec]
  rw [Matrix.sub_mulVec, sub_eq_add_neg]
  simpa only [hy, Matrix.mulVec_neg, Matrix.mulVec_mulVec, Matrix.mul_assoc] using h₁

/-- Introducing a unit state block preserves the scalar Schur determinant. -/
lemma augmented_determinant [DecidableEq n] [DecidableEq r]
    (D : Matrix n n R) (U : Matrix n r R) (L : Matrix r n R) :
    (Matrix.fromBlocks D U (-L) 1).det = (D + U * L).det := by
  rw [Matrix.det_fromBlocks_one₂₂, Matrix.mul_neg, sub_neg_eq_add]

/-- Unit-determinant orthogonal row rotations preserve the determinant. -/
theorem orthogonal_determinant [DecidableEq n]
    (Q U M : Matrix n n R) (h : Q * M = U) (hQ : Q.det = 1) :
    M.det = U.det := by
  rw [← h, Matrix.det_mul, hQ, one_mul]

/-- Eliminating the unit-determinant state equations recovers the scalar
Schur complement. Interleaving the states and applying determinant-one row
rotations leaves its determinant equal to the product of the upper pivots. -/
theorem augmented_qr_determinant {a : Type*} [Fintype a] [LinearOrder a]
    [DecidableEq n] [DecidableEq r] (e : n ⊕ r ≃ a)
    (D : Matrix n n R) (U : Matrix n r R) (L : Matrix r n R)
    (E : Matrix r r R) [Invertible E] (Q T : Matrix a a R)
    (hE : E.det = 1) (hQ : Q.det = 1) (hT : T.IsUpperTriangular)
    (hrot : Q * Matrix.reindex e e (Matrix.fromBlocks D U L E) = T) :
    (D - U * ⅟E * L).det = ∏ i, T i i := by
  rw [← Matrix.det_of_isUpperTriangular hT, ← orthogonal_determinant _ _ _ hrot hQ,
    Matrix.det_reindex_self, Matrix.det_fromBlocks₂₂, hE, one_mul]

/-- The diagonal of an inverse is read from coordinate solves. -/
theorem inverse_diagonal [DecidableEq n] (M : Matrix n n R) (i : n) :
    (M *ᵥ Pi.single i 1) i = M i i := by
  simp [Matrix.mulVec, dotProduct, Pi.single_apply]

/-- Independent generator spaces add without cross terms. -/
theorem generator_sum (u v : r → R) (s t : p → R) :
    Sum.elim u s ⬝ᵥ Sum.elim v t = u ⬝ᵥ v + s ⬝ᵥ t := by
  simp [dotProduct, Fintype.sum_sum_type]

omit [CommRing R] [Fintype n] in
/-- Replacing an operator by its exact combined generators preserves every query. -/
theorem through_generators {α : Type*} (f : Matrix n n R → α)
    (A B : Matrix n n R) (h : A = B) : f A = f B := congrArg f h

omit [Fintype p] in
/-- Dense affine matrix steps form an associative operation, with their usual action. -/
theorem affine_prefix :
    let compose : (Matrix r r R × Matrix r p R) → (Matrix r r R × Matrix r p R) →
        (Matrix r r R × Matrix r p R) := fun x y ↦ (y.1 * x.1, y.1 * x.2 + y.2)
    (∀ x y z, compose (compose x y) z = compose x (compose y z)) ∧
      (∀ x y (s : Matrix r p R),
        (compose x y).1 * s + (compose x y).2 = y.1 * (x.1 * s + x.2) + y.2) := by
  dsimp only
  constructor
  · intro x y z
    apply Prod.ext <;> simp [Matrix.mul_add, Matrix.mul_assoc, add_assoc]
  · intro x y s
    simp [Matrix.mul_add, Matrix.mul_assoc, add_assoc]

omit [Fintype q] in
/-- Closing the feedback through the diagonal block gives the exact inverse recurrence. -/
theorem inverse_recurrence [DecidableEq p]
    (A : Matrix r r R) (B : Matrix r p R) (C : Matrix p r R)
    (D E : Matrix p p R) (hDE : D * E = 1) (s : Matrix r q R) (y : Matrix p q R) :
    let x := E * (y - C * s)
    C * s + D * x = y ∧
      A * s + B * x = (A - B * E * C) * s + B * E * y := by
  dsimp only
  constructor
  · rw [← Matrix.mul_assoc, hDE, Matrix.one_mul]
    abel
  · simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_assoc]
    abel

/-- A lower block triangle's determinant multiplies its diagonal-block determinants. -/
theorem block_determinant [DecidableEq n] [DecidableEq p]
    (A : Matrix n n R) (B : Matrix p n R) (D : Matrix p p R) :
    (Matrix.fromBlocks A 0 B D).det = A.det * D.det :=
  Matrix.det_fromBlocks_zero₁₂ A B D

omit [Fintype n] [Fintype p] in
/-- The diagonal of a lower block triangle concatenates its diagonal blocks. -/
theorem block_diagonal (A : Matrix n n R) (B : Matrix p n R) (D : Matrix p p R) :
    (Matrix.fromBlocks A 0 B D).diag = Sum.elim A.diag D.diag := by
  funext i
  cases i <;> rfl

/-- Inverses of the diagonal blocks are the diagonal blocks of the triangular inverse. -/
theorem block_inverse_diagonal [DecidableEq n] [DecidableEq p]
    (A E : Matrix n n R) (D F : Matrix p p R) (B : Matrix p n R)
    (hA : A * E = 1) (hD : D * F = 1) :
    Matrix.fromBlocks A 0 B D * Matrix.fromBlocks E 0 (-(F * B * E)) F = 1 := by
  rw [Matrix.fromBlocks_multiply]
  simp only [Matrix.mul_zero, Matrix.zero_mul, add_zero, zero_add, hA, hD,
    Matrix.mul_neg, ← Matrix.mul_assoc, Matrix.one_mul]
  simp

/-- Positive block determinant factors turn products into sums of logarithms. -/
theorem block_logdet {ι : Type*} [Fintype ι] (d : ι → ℝ) (h : ∀ i, 0 < d i) :
    Real.log (∏ i, d i) = ∑ i, Real.log (d i) :=
  Real.log_prod (fun i _ ↦ (h i).ne')

omit [Fintype q] in
/-- A diagonal-minus-low-rank transition acts through its narrow update coordinates. -/
lemma structured_transition [DecidableEq r]
    (w : r → R) (U : Matrix r p R) (V : Matrix p r R) (s : Matrix r q R) :
    (Matrix.diagonal w - U * V) * s = Matrix.diagonal w * s - U * (V * s) := by
  simp [Matrix.sub_mul, Matrix.mul_assoc]

omit [Fintype q] in
/-- Eliminating the unit-triangular update coordinates gives the compact chunk action.
The diagonal propagation need not be invertible or positive. -/
theorem ut_chunk_transition [DecidableEq p]
    (D : Matrix r r R) (U : Matrix r p R) (V : Matrix p r R)
    (T E : Matrix p p R) (hT : T * E = 1) (s : Matrix r q R)
    (b : Matrix p q R) :
    let z := E * (V * s + b)
    T * z = V * s + b ∧
      D * s - U * z = (D - U * E * V) * s - U * E * b := by
  dsimp only
  constructor
  · rw [← Matrix.mul_assoc, hT, Matrix.one_mul]
  · simp only [Matrix.mul_add, Matrix.sub_mul, Matrix.mul_assoc]
    abel

/-- Appending a Householder factor uses the existing compact WY identity. -/
lemma householder_recurrence {𝕜 : Type*} [RCLike 𝕜]
    [DecidableEq r] [DecidableEq p] [DecidableEq q]
    (U : Matrix r p 𝕜) (V : Matrix p r 𝕜) (T M : Matrix p p 𝕜)
    (u : Matrix r q 𝕜) (v : Matrix q r 𝕜) (hT : T * M = 1) :
    let next := Matrix.fromBlocks T (-(T * (V * u))) 0 1
    (1 - U * T * V) * (1 - u * v) =
      1 - Matrix.fromCols U u * next * Matrix.fromRows V v ∧
    next * Matrix.fromBlocks M (V * u) 0 1 = 1 :=
  Structax.PolarWY.wy_append U V T M u v hT

/-- Tensor generator pairings are products of the original pairings. -/
theorem hadamard_generators (u v : r → R) (s t : p → R) :
    (fun i : r × p ↦ u i.1 * s i.2) ⬝ᵥ (fun i : r × p ↦ v i.1 * t i.2) =
      (u ⬝ᵥ v) * (s ⬝ᵥ t) := by
  simp only [dotProduct, Fintype.sum_prod_type]
  rw [Finset.sum_mul]
  simp only [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  apply Finset.sum_congr rfl
  intro j _
  ring

/-- Tensor transition products preserve the separate generator products. -/
lemma hadamard_transitions (A B : Matrix r r R) (C D : Matrix p p R) :
    Matrix.kronecker (A * B) (C * D) =
      Matrix.kronecker A C * Matrix.kronecker B D :=
  Matrix.mul_kronecker_mul A B C D

omit [Fintype p] [Fintype q] in
/-- Concatenating skipped intervals contracts their transition products exactly. -/
theorem subsequence_contraction [DecidableEq r]
    (earlier later : List (Matrix r r R)) (u : Matrix q r R) (v : Matrix r p R) :
    u * (later ++ earlier).prod * v = u * later.prod * earlier.prod * v := by
  simp only [List.prod_append, Matrix.mul_assoc]

/-- Positive scalar Schur pivots determine the logarithmic determinant. -/
theorem logdet_pivots [DecidableEq n] (A : Matrix n n ℝ) (d : n → ℝ)
    (hdet : A.det = ∏ i, d i) (hpos : ∀ i, 0 < d i) :
    Real.log A.det = ∑ i, Real.log (d i) := by
  rw [hdet]
  exact Real.log_prod (fun i _ ↦ (hpos i).ne')

/-- The selected-inverse pairing for logdet is Jacobi's exact differential. -/
theorem logdet_derivative [DecidableEq n] (A H : Matrix n n ℂ)
    (hreal : A.det.im = 0) (hpos : 0 < A.det.re) :
    HasDerivAt (fun t : ℝ ↦ Real.log (A + t • H).det.re) (A⁻¹ * H).trace.re 0 :=
  Structax.Derivatives.logdet A H hreal hpos

end Structax.SemiseparableMIMO
