module

public import Structax.AlgebraExtra
public import Structax.Closure
public import Structax.InverseCancellation
public import Structax.KronMulti
public import Structax.TensorOps
public import Structax.Updates
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Mathlib.Order.Prod.Lex.Basic

public section

/-! # Coordinate semantics of typed open hypergraph contractions

The network rewrite contracts include the coordinate equalities for their
query branches.
-/

open scoped BigOperators Matrix Kronecker

namespace Structax.Hypergraph

variable {R I J K L M N : Type*}

/-- Regroup tensor coordinates along the Cartesian associator on both boundaries. -/
lemma tensor_assoc [Semigroup R] (A : Matrix I J R) (B : Matrix K L R) (C : Matrix M N R) :
    Matrix.reindex (Equiv.prodAssoc I K M) (Equiv.prodAssoc J L N) ((A ⊗ₖ B) ⊗ₖ C) =
      A ⊗ₖ (B ⊗ₖ C) := Matrix.kronecker_assoc A B C

/-- Transposition changes the boundary cut on each factor. -/
lemma tensor_transpose [Mul R] (A : Matrix I J R) (B : Matrix K L R) :
    (A ⊗ₖ B)ᵀ = Aᵀ ⊗ₖ Bᵀ := rfl

/-- Tensoring maps respects composition on finite coordinate spaces. -/
theorem monoidal_interchange [CommSemiring R] [Fintype J] [Fintype M]
    (A : Matrix I J R) (B : Matrix J K R) (C : Matrix L M R) (D : Matrix M N R) :
    (A * B) ⊗ₖ (C * D) = (A ⊗ₖ C) * (B ⊗ₖ D) :=
  Matrix.mul_kronecker_mul A B C D

/-- Reversing both tensor factors reverses their product diagram. -/
theorem tensor_adjoint [CommSemiring R] [StarRing R] (A : Matrix I J R) (B : Matrix K L R) :
    (A ⊗ₖ B)ᴴ = Aᴴ ⊗ₖ Bᴴ := Matrix.conjTranspose_kronecker A B

section Spider

variable [CommSemiring R] [DecidableEq I]

/-- The copy map sends a basis coordinate to two equal coordinates. -/
def copy : Matrix (I × I) I R :=
  (1 : Matrix (I × I) (I × I) R).submatrix (Equiv.refl _) (fun i ↦ (i, i))

lemma copy_comm (i j k : I) : (copy (R := R)) (i, j) k = copy (j, i) k := by
  simp [copy, Matrix.one_apply, and_comm]

/-- Either leg of a copy may be copied again, up to the Cartesian associator. -/
lemma copy_assoc [Fintype I] :
    ((copy (R := R) ⊗ₖ (1 : Matrix I I R)) * copy).submatrix
      (Equiv.prodAssoc I I I).symm id = ((1 : Matrix I I R) ⊗ₖ copy) * copy := by
  unfold copy
  rw [Matrix.mul_submatrix_one, Matrix.mul_submatrix_one]
  ext ⟨i, j, k⟩ l
  simp [Matrix.submatrix_apply, Matrix.one_apply, ← ite_and, and_assoc, and_comm]

/-- Fusing two weighted equality wires multiplies their coordinate weights. -/
theorem weighted_spider_fuse [Fintype I] (u v : I → R) :
    Matrix.diagonal u * Matrix.diagonal v = Matrix.diagonal (fun i ↦ u i * v i) :=
  Matrix.diagonal_mul_diagonal u v

/-- Merging just-copied coordinates gives back the original wire. -/
theorem copy_special [Fintype I] : (copy (R := R) (I := I))ᵀ * copy (R := R) (I := I) = 1 := by
  unfold copy
  rw [Matrix.mul_submatrix_one]
  ext i j
  simp [Matrix.submatrix_apply, Matrix.one_apply]

/-- Sliding a copy past a merge gives the same four-legged equality tensor. -/
lemma frobenius [Fintype I] (i j k l : I) :
    ∑ t, copy (R := R) (i, j) t * copy (k, l) t =
      ∑ t, copy (R := R) (i, t) k * copy (t, l) j := by
  classical
  by_cases hi : i = k <;> by_cases hj : j = k <;> by_cases hl : l = k <;>
    simp_all [copy, Matrix.one_apply, ite_and, eq_comm]

omit [DecidableEq I] in
/-- Capping the two ends of a bare equality wire counts its coordinates. -/
lemma spider_unit [Fintype I] :
    dotProduct (fun _ : I ↦ (1 : R)) (fun _ ↦ 1) = Fintype.card I := by
  simp [dotProduct]

/-- Summing the output leg leaves one copy of each input weight. -/
lemma spider_axis_sum [Fintype I] (w : I → R) (j : I) :
    ∑ i, Matrix.diagonal w i j = w j := by
  simp [Matrix.diagonal_apply]

theorem spider_trace [Fintype I] (w : I → R) :
    (Matrix.diagonal w).trace = ∑ i, w i := Matrix.trace_diagonal w

end Spider

/-- An internal rectangular isometry and its adjoint cancel inside a contraction. -/
lemma isometry_cancel [CommSemiring R] [StarRing R] [Fintype I] [Fintype J] [DecidableEq J]
    (Q : Matrix I J R) (h : Qᴴ * Q = 1) (A : Matrix K J R) (B : Matrix J L R) :
    A * Qᴴ * Q * B = A * B := by
  rw [Matrix.mul_assoc A, h, Matrix.mul_one]

lemma unitary_cancel [Field R] [StarRing R] [Fintype I] [DecidableEq I]
    (U : Matrix I I R) (h : Uᴴ * U = 1) : U * Uᴴ = 1 ∧ Uᴴ * U = 1 :=
  Structax.AlgebraExtra.unitary_cancel U h

/-- The batch and rank indices form one compound coordinate in the low-rank update. -/
lemma batch_sum_low_rank_eq_compound_bond [CommSemiring R] [StarRing R] [Fintype K] [Fintype L]
    (U : K → Matrix I L R) (V : K → Matrix J L R) :
    (∑ b, U b * (V b)ᴴ) =
      (Matrix.of fun i (p : K × L) ↦ U p.1 i p.2) *
      (Matrix.of fun j (p : K × L) ↦ V p.1 j p.2)ᴴ := by
  ext i j
  simp [Matrix.sum_apply, Matrix.mul_apply, Fintype.sum_prod_type, Matrix.conjTranspose_apply]

/-- The middle-factor pullback is adjoint to inserting its tangent in the primal diagram. -/
theorem hole_vjp_trace_identity [CommSemiring R] [StarRing R]
    [Fintype I] [Fintype J] [Fintype K] [Fintype L]
    (A : Matrix I J R) (dB : Matrix J K R) (C : Matrix K L R) (Y : Matrix I L R) :
    (Yᴴ * (A * dB * C)).trace = ((Aᴴ * Y * Cᴴ)ᴴ * dB).trace := by
  simp only [Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose]
  rw [← Matrix.mul_assoc Yᴴ, Matrix.trace_mul_comm _ C]
  simp only [Matrix.mul_assoc]

section Woodbury

variable {𝕜 : Type*} [RCLike 𝕜]
variable [Fintype I] [DecidableEq I] [Fintype J] [DecidableEq J]

/-- The sampler applies a single root to the draw. The orthogonal complement
and the thin coordinates have zero cross covariance even with a shared draw. -/
private lemma sample_update_root (A L : Matrix I I 𝕜)
    (U Q : Matrix I J 𝕜) (V : Matrix J I 𝕜) (R T : Matrix J J 𝕜)
    (hA : A = L * Lᴴ) (hL : IsUnit L.det) (hQ : Qᴴ * Q = 1)
    (hQR : L⁻¹ * U = Q * R) :
    let W := R * (V * (Lᴴ)⁻¹)
    let S := W * Q
    W = S * Qᴴ → T * Tᴴ = 1 + S →
    let F := L * (1 + Q * (T - 1) * Qᴴ)
    F * Fᴴ = A + U * V := by
  dsimp only
  intro hW hT
  let S := R * (V * (Lᴴ)⁻¹) * Q
  let P := 1 - Q * Qᴴ
  let B := L * P
  let D := L * Q * T * Qᴴ
  have hQ' : Q * Qᴴ * Q = Q := by rw [Matrix.mul_assoc, hQ, Matrix.mul_one]
  have hPQ : P * Q = 0 := by simp [P, Matrix.sub_mul, hQ']
  have hcross : B * Dᴴ = 0 := by
    simp only [B, D, Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose]
    rw [← Matrix.mul_assoc _ Q, Matrix.mul_assoc L P, hPQ, Matrix.mul_zero,
      Matrix.zero_mul]
  have hcross' : D * Bᴴ = 0 := by
    simpa using congrArg Matrix.conjTranspose hcross
  have hthin : D * Dᴴ = (L * Q * T) * (L * Q * T)ᴴ := by
    simp only [D, Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose]
    rw [Matrix.mul_assoc (L * Q * T), ← Matrix.mul_assoc Qᴴ Q, hQ, Matrix.one_mul]
  have hF : L * (1 + Q * (T - 1) * Qᴴ) = B + D := by
    simp only [B, D, P, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, Matrix.mul_add,
      Matrix.mul_assoc]
    abel
  have hU : U = L * Q * R := by
    rw [Matrix.mul_assoc, ← hQR, ← Matrix.mul_assoc, Matrix.mul_nonsing_inv _ hL,
      Matrix.one_mul]
  have hLV : R * V = S * Qᴴ * Lᴴ := by
    rw [← hW, Matrix.mul_assoc R, Matrix.mul_assoc V, Matrix.nonsing_inv_mul _, Matrix.mul_one]
    rw [Matrix.det_conjTranspose]
    exact hL.map (starRingEnd 𝕜)
  have hupdate : U * V = (L * Q) * S * (L * Q)ᴴ := by
    simp only [hU, Matrix.conjTranspose_mul, Matrix.mul_assoc]
    rw [hLV]
    simp only [Matrix.mul_assoc]
  rw [hF, Matrix.conjTranspose_add, Matrix.add_mul, Matrix.mul_add, Matrix.mul_add,
    hcross, hcross', add_zero, zero_add, hthin, hA, hupdate]
  exact Structax.Updates.sample_whitened L Q S T hQ' hT

/-- A weighted cut absorbs the base weight into `A` and the update weight into
`U`. Inversion and solve require an invertible base and core. A determinant
requires only an invertible base, and its finite log requires a nonzero core
determinant. Sampling uses the diagonal root and a checked whitened core. -/
lemma network_woodbury (A : Matrix I I 𝕜) (U : Matrix I J 𝕜) (V : Matrix J I 𝕜) :
    let X := A⁻¹ * U
    let C := 1 + V * X
    (IsUnit A → IsUnit C →
      (A + U * V)⁻¹ = A⁻¹ - X * C⁻¹ * V * A⁻¹ ∧
      ∀ y : I → 𝕜, (A + U * V)⁻¹ *ᵥ y =
        A⁻¹ *ᵥ y - X *ᵥ (C⁻¹ *ᵥ (V *ᵥ (A⁻¹ *ᵥ y)))) ∧
    (IsUnit A.det →
      (A + U * V).det = A.det * C.det ∧
      (A + U * V).det / (‖(A + U * V).det‖ : 𝕜) =
        (A.det / (‖A.det‖ : 𝕜)) * (C.det / (‖C.det‖ : 𝕜)) ∧
      (C.det ≠ 0 → Real.log ‖(A + U * V).det‖ =
        Real.log ‖A.det‖ + Real.log ‖C.det‖)) ∧
    (∀ (d : I → 𝕜) (Q : Matrix I J 𝕜) (R T : Matrix J J 𝕜),
      let L := Matrix.diagonal d
      A = L * Lᴴ → IsUnit L.det → Qᴴ * Q = 1 → L⁻¹ * U = Q * R →
      let W := R * (V * (Lᴴ)⁻¹)
      let S := W * Q
      W = S * Qᴴ → T * Tᴴ = 1 + S →
      let F := L * (1 + Q * (T - 1) * Qᴴ)
      F * Fᴴ = A + U * V) := by
  dsimp only
  refine ⟨?_, ?_, fun d Q R T ↦ sample_update_root A (Matrix.diagonal d) U Q V R T⟩
  · intro hA hC
    have h := Structax.Updates.woodbury A U (1 : Matrix J J 𝕜) V hA
      (by simpa only [Matrix.mul_one, Matrix.mul_assoc] using hC)
    have hinv : (A + U * V)⁻¹ = A⁻¹ - A⁻¹ * U * (1 + V * (A⁻¹ * U))⁻¹ * V * A⁻¹ := by
      simpa only [Matrix.mul_one, Matrix.mul_assoc] using h
    refine ⟨hinv, fun y ↦ ?_⟩
    simp only [hinv, Matrix.sub_mulVec, ← Matrix.mulVec_mulVec]
  · intro hA
    have hdet : (A + U * V).det = A.det * (1 + V * (A⁻¹ * U)).det := by
      simpa only [Matrix.mul_one, Matrix.mul_assoc] using
        Structax.Updates.matrix_determinant_lemma A U (1 : Matrix J J 𝕜) V hA
    refine ⟨hdet, ?_, ?_⟩
    · rw [hdet, norm_mul, RCLike.ofReal_mul, div_mul_div_comm]
    · intro hC
      rw [hdet, norm_mul, Real.log_mul (norm_ne_zero_iff.mpr hA.ne_zero)
        (norm_ne_zero_iff.mpr hC)]

end Woodbury

section Tensor

variable {𝕜 : Type*} [RCLike 𝕜]
variable [Fintype I] [DecidableEq I] [Fintype J] [DecidableEq J]

omit [Fintype I] [DecidableEq I] [Fintype J] [DecidableEq J] in
private lemma kronecker_upper_triangular [LinearOrder I] [LinearOrder J]
    (S : Matrix I I 𝕜) (T : Matrix J J 𝕜)
    (hS : S.IsUpperTriangular) (hT : T.IsUpperTriangular) :
    (Matrix.reindex toLex toLex (S ⊗ₖ T)).IsUpperTriangular := by
  intro i j h
  change j < i at h
  change S (ofLex i).1 (ofLex j).1 * T (ofLex i).2 (ofLex j).2 = 0
  rcases Prod.Lex.lt_iff.mp h with h | ⟨_, h⟩
  · rw [hS h, zero_mul]
  · rw [hT h, mul_zero]

private lemma kronecker_eigenvalue_products [LinearOrder I] [LinearOrder J]
    (A B₁ S : Matrix I I 𝕜) (B B₂ T : Matrix J J 𝕜)
    (h₁ : A = B₁ * S * B₁ᴴ) (h₂ : B = B₂ * T * B₂ᴴ)
    (hB₁ : B₁ᴴ * B₁ = 1) (hB₂ : B₂ᴴ * B₂ = 1)
    (hS : S.IsUpperTriangular) (hT : T.IsUpperTriangular) :
    (A ⊗ₖ B).charpoly = ∏ p : I × J, (Polynomial.X -
      Polynomial.C (S p.1 p.1 * T p.2 p.2)) := by
  have hQ : (B₁ ⊗ₖ B₂)ᴴ * (B₁ ⊗ₖ B₂) = 1 := by
    rw [Matrix.conjTranspose_kronecker, ← Matrix.mul_kronecker_mul, hB₁, hB₂,
      Matrix.one_kronecker_one]
  rw [h₁, h₂, Matrix.mul_kronecker_mul, Matrix.mul_kronecker_mul,
    ← Matrix.conjTranspose_kronecker, Matrix.charpoly_mul_comm, ← Matrix.mul_assoc,
    hQ, Matrix.one_mul, ← Matrix.charpoly_reindex toLex,
    Matrix.charpoly_of_isUpperTriangular _ (kronecker_upper_triangular S T hS hT)]
  exact ((toLex (α := I × J)).prod_comp
      (fun p ↦ Polynomial.X - Polynomial.C (S (ofLex p).1 (ofLex p).1 *
        T (ofLex p).2 (ofLex p).2))).symm

/-- Independent contractions multiply entrywise on product coordinates. A
common reindexing on both boundaries transports the inverse and preserves the
determinant and characteristic polynomial. The factor determinants and Schur
diagonals give the signed log determinant and eigenvalue products. -/
theorem network_kronecker [Fintype K] [DecidableEq K]
    (A : Matrix I I 𝕜) (B : Matrix J J 𝕜) (e : I × J ≃ K) :
    let P := A ⊗ₖ B
    let D := Matrix.reindex e e P
    (∀ i j, D i j = A (e.symm i).1 (e.symm j).1 * B (e.symm i).2 (e.symm j).2) ∧
    (∀ [Fintype L] [Fintype M] (u : I → I → L → 𝕜) (v : J → J → M → 𝕜),
      (∀ i j, A i j = ∑ a, u i j a) → (∀ i j, B i j = ∑ b, v i j b) →
      ∀ i j, D i j = ∑ p : L × M, u (e.symm i).1 (e.symm j).1 p.1 *
        v (e.symm i).2 (e.symm j).2 p.2) ∧
    P⁻¹ = A⁻¹ ⊗ₖ B⁻¹ ∧ D⁻¹ = Matrix.reindex e e P⁻¹ ∧
    D.det = P.det ∧ D.charpoly = P.charpoly ∧
    P.det = A.det ^ Fintype.card J * B.det ^ Fintype.card I ∧
    P.det / (‖P.det‖ : 𝕜) =
      (A.det / (‖A.det‖ : 𝕜)) ^ Fintype.card J *
      (B.det / (‖B.det‖ : 𝕜)) ^ Fintype.card I ∧
    (A.det ≠ 0 → B.det ≠ 0 → Real.log ‖P.det‖ =
      Fintype.card J * Real.log ‖A.det‖ + Fintype.card I * Real.log ‖B.det‖) ∧
    (∀ [LinearOrder I] [LinearOrder J]
      (Q S : Matrix I I 𝕜) (V T : Matrix J J 𝕜),
      A = Q * S * Qᴴ → B = V * T * Vᴴ →
      Qᴴ * Q = 1 → Vᴴ * V = 1 → S.IsUpperTriangular → T.IsUpperTriangular →
      P.charpoly = ∏ p : I × J, (Polynomial.X - Polynomial.C (S p.1 p.1 * T p.2 p.2))) := by
  dsimp only
  refine ⟨fun _ _ ↦ rfl, ?_, Matrix.inv_kronecker A B, Matrix.inv_reindex e e _,
    Matrix.det_reindex_self e _, Matrix.charpoly_reindex e _, Matrix.det_kronecker A B, ?_,
    Structax.Closure.logdet_kron A B, fun Q S V T ↦
      kronecker_eigenvalue_products A Q S B V T⟩
  · intro _ _ u v hA hB i j
    change A (e.symm i).1 (e.symm j).1 * B (e.symm i).2 (e.symm j).2 = _
    rw [hA, hB, Fintype.sum_prod_type, Finset.sum_mul]
    simp only [Finset.mul_sum]
  · rw [Matrix.det_kronecker, norm_mul, norm_pow, norm_pow, RCLike.ofReal_mul,
      RCLike.ofReal_pow, RCLike.ofReal_pow, div_pow, div_pow, div_mul_div_comm]

private lemma det_of_lex_upper_triangular [LinearOrder I] [LinearOrder J]
    (X : Matrix (I × J) (I × J) 𝕜)
    (h : (Matrix.reindex toLex toLex X).IsUpperTriangular) :
    X.det = ∏ i, X i i := by
  rw [← Matrix.det_reindex_self toLex, Matrix.det_of_isUpperTriangular h]
  exact ((toLex (α := I × J)).prod_comp (fun i ↦ X (ofLex i) (ofLex i))).symm

/-- Both shifted tensor cores intertwine with the product of the axis Schur
bases. This transports a solve from either core, and multiplication or addition
of the axis diagonals gives the corresponding determinant pivots. -/
lemma network_schur (A Q S : Matrix I I 𝕜) (B V T : Matrix J J 𝕜)
    (hA : A * Q = Q * S) (hB : B * V = V * T) (s w v : 𝕜) :
    let P := Q ⊗ₖ V
    let As := s • 1 + w • (A ⊗ₖ (1 : Matrix J J 𝕜)) + v • ((1 : Matrix I I 𝕜) ⊗ₖ B)
    let Ts := s • 1 + w • (S ⊗ₖ (1 : Matrix J J 𝕜)) + v • ((1 : Matrix I I 𝕜) ⊗ₖ T)
    let Ap := s • 1 + w • (A ⊗ₖ B)
    let Tp := s • 1 + w • (S ⊗ₖ T)
    (As * P = P * Ts ∧ Ap * P = P * Tp) ∧
    (∀ x b, (Ts *ᵥ x = b → As *ᵥ (P *ᵥ x) = P *ᵥ b) ∧
      (Tp *ᵥ x = b → Ap *ᵥ (P *ᵥ x) = P *ᵥ b)) ∧
    (Qᴴ * Q = 1 → Vᴴ * V = 1 → ∀ y,
      (As⁻¹ *ᵥ y = P *ᵥ (Ts⁻¹ *ᵥ (Pᴴ *ᵥ y))) ∧
      (Ap⁻¹ *ᵥ y = P *ᵥ (Tp⁻¹ *ᵥ (Pᴴ *ᵥ y)))) ∧
    (∀ [LinearOrder I] [LinearOrder J], S.IsUpperTriangular → T.IsUpperTriangular →
      Qᴴ * Q = 1 → Vᴴ * V = 1 →
      As.det = ∏ i : I × J, (s + w * S i.1 i.1 + v * T i.2 i.2)) ∧
    (∀ [LinearOrder I] [LinearOrder J], S.IsUpperTriangular → T.IsUpperTriangular →
      Qᴴ * Q = 1 → Vᴴ * V = 1 →
      Ap.det = ∏ i : I × J, (s + w * (S i.1 i.1 * T i.2 i.2))) := by
  dsimp only
  have hs := Structax.KronMulti.sum_intertwine A Q S B V T hA hB s w v
  have hp := Structax.KronMulti.product_intertwine A Q S B V T hA hB s w
  let P := Q ⊗ₖ V
  have hP (hQ : Qᴴ * Q = 1) (hV : Vᴴ * V = 1) : Pᴴ * P = 1 := by
    rw [Matrix.conjTranspose_kronecker, ← Matrix.mul_kronecker_mul, hQ, hV,
      Matrix.one_kronecker_one]
  have hdet (X Y : Matrix (I × J) (I × J) 𝕜) (hXY : X * P = P * Y)
      (hP : Pᴴ * P = 1) : X.det = Y.det := by
    apply mul_right_cancel₀ (show P.det ≠ 0 from by
      have h := congrArg Matrix.det hP
      rw [Matrix.det_mul, Matrix.det_one] at h
      exact right_ne_zero_of_mul_eq_one h)
    rw [← Matrix.det_mul, hXY, Matrix.det_mul, mul_comm]
  refine ⟨⟨hs, hp⟩, fun x b ↦ ⟨Structax.KronMulti.solve _ _ _ hs x b,
    Structax.KronMulti.solve _ _ _ hp x b⟩, ?_, ?_, ?_⟩
  · intro hQ hV y
    have h (X Y : Matrix (I × J) (I × J) 𝕜) (hXY : X * P = P * Y) :
        X⁻¹ *ᵥ y = P *ᵥ (Y⁻¹ *ᵥ (Pᴴ *ᵥ y)) := by
      have hP' := (Structax.AlgebraExtra.unitary_cancel P (hP hQ hV)).1
      have heq : X = P * Y * Pᴴ := by
        rw [← hXY, Matrix.mul_assoc, hP', Matrix.mul_one]
      have hi : P⁻¹ = Pᴴ := Matrix.inv_eq_left_inv (hP hQ hV)
      have hi' : (Pᴴ)⁻¹ = P := Matrix.inv_eq_left_inv hP'
      rw [heq, Matrix.mul_inv_rev, Matrix.mul_inv_rev, hi, hi']
      simp only [Matrix.mulVec_mulVec]
    exact ⟨h _ _ hs, h _ _ hp⟩
  · intro _ _ hS hT hQ hV
    rw [hdet _ _ hs (hP hQ hV), det_of_lex_upper_triangular]
    · simp only [Structax.KronMulti.sum_diagonal]
    · intro i j hij
      have hij' : ofLex i ≠ ofLex j := fun h ↦ (ne_of_gt hij) (ofLex.injective h)
      have h₁ := kronecker_upper_triangular S (1 : Matrix J J 𝕜) hS Matrix.blockTriangular_one hij
      have h₂ := kronecker_upper_triangular (1 : Matrix I I 𝕜) T Matrix.blockTriangular_one hT hij
      change (S ⊗ₖ (1 : Matrix J J 𝕜)) (ofLex i) (ofLex j) = 0 at h₁
      change ((1 : Matrix I I 𝕜) ⊗ₖ T) (ofLex i) (ofLex j) = 0 at h₂
      change (_ + _ + _ : Matrix (I × J) (I × J) 𝕜) (ofLex i) (ofLex j) = 0
      simp only [Matrix.add_apply, Matrix.smul_apply, h₁, h₂, Matrix.one_apply_ne hij',
        smul_zero, add_zero]
  · intro _ _ hS hT hQ hV
    rw [hdet _ _ hp (hP hQ hV), det_of_lex_upper_triangular]
    · simp only [Structax.KronMulti.product_diagonal]
    · intro i j hij
      have hij' : ofLex i ≠ ofLex j := fun h ↦ (ne_of_gt hij) (ofLex.injective h)
      have h := kronecker_upper_triangular S T hS hT hij
      change (S ⊗ₖ T) (ofLex i) (ofLex j) = 0 at h
      change (_ + _ : Matrix (I × J) (I × J) 𝕜) (ofLex i) (ofLex j) = 0
      simp only [Matrix.add_apply, Matrix.smul_apply, Matrix.one_apply_ne hij', h, smul_zero,
        add_zero]

/-- Applying or solving on Tucker data acts on the factors while retaining the
core. The solve branch uses the inverse of each Kronecker factor. -/
theorem network_tucker [Fintype K] [Fintype L]
    (A : Matrix I I 𝕜) (B : Matrix J J 𝕜)
    (U : Matrix I K 𝕜) (V : Matrix J L 𝕜) (G : K × L → 𝕜) :
    (A ⊗ₖ B) *ᵥ ((U ⊗ₖ V) *ᵥ G) = ((A * U) ⊗ₖ (B * V)) *ᵥ G ∧
    (A ⊗ₖ B)⁻¹ *ᵥ ((U ⊗ₖ V) *ᵥ G) = ((A⁻¹ * U) ⊗ₖ (B⁻¹ * V)) *ᵥ G ∧
    (IsUnit A → IsUnit B →
      (A ⊗ₖ B) *ᵥ (((A⁻¹ * U) ⊗ₖ (B⁻¹ * V)) *ᵥ G) = (U ⊗ₖ V) *ᵥ G) := by
  simp only [Matrix.mulVec_mulVec, Matrix.inv_kronecker, ← Matrix.mul_kronecker_mul, true_and]
  intro hA hB
  rw [← Matrix.mul_assoc A, ← Matrix.mul_assoc B,
    Matrix.mul_nonsing_inv A (A.isUnit_iff_isUnit_det.mp hA),
    Matrix.mul_nonsing_inv B (B.isUnit_iff_isUnit_det.mp hB),
    Matrix.one_mul, Matrix.one_mul]

end Tensor

/-- Substituting the matrix represented by the factorization preserves the solve,
determinant, and inverse diagonal. The inverse diagonal uses one solve per
coordinate, with the corresponding standard basis vector. -/
lemma network_factored_queries [Field R] [Fintype I] [DecidableEq I]
    (A F : Matrix I I R) (hF : F = A) :
    (∀ y, A⁻¹ *ᵥ y = F⁻¹ *ᵥ y) ∧ A.det = F.det ∧
    (∀ i, A⁻¹ i i = (F⁻¹ *ᵥ Pi.single i 1) i) := by
  subst F
  exact ⟨fun _ ↦ rfl, rfl, fun i ↦ (Structax.KronMulti.inverse_diagonal A i).symm⟩

/-- A bare wire identifies its two boundary coordinates. A stored weight and
the scalar network coefficient multiply that wire's matching entries. -/
lemma network_diagonal_wire [CommSemiring R] [DecidableEq I] (c : R) (w : I → R) :
    (Matrix.of fun i j : I ↦ if i = j then c * w i else 0) = c • Matrix.diagonal w ∧
    (Matrix.of fun i j : I ↦ if i = j then c else 0) = c • (1 : Matrix I I R) := by
  constructor <;> ext i j <;> by_cases h : i = j <;> simp [h]

/-- Adjacent inverse factors cancel under their invertibility check. A Hermitian
unitary cancels with itself, and a selection cancels its matching embedding
when the checked indices are distinct. -/
theorem network_inverse_cancellation [Fintype I] [DecidableEq I]
    [Fintype J] [DecidableEq J]
    (A : Matrix I I ℂ) (f : J → I) :
    (IsUnit A → A⁻¹ * A = 1 ∧ A * A⁻¹ = 1) ∧
    (Aᴴ = A → Aᴴ * A = 1 → A * A = 1) ∧
    (Function.Injective f →
      (Structax.selectionMatrix f : Matrix J I ℂ) *
        (Structax.selectionMatrix f : Matrix J I ℂ)ᴴ = 1) := by
  refine ⟨Structax.InverseCancellation.cancel_inverse_product A, ?_, ?_⟩
  · intro hA hU
    rwa [hA] at hU
  · intro hf
    ext i j
    by_cases h : i = j
    · subst j
      simp [Matrix.mul_apply, Matrix.conjTranspose_apply, Structax.selectionMatrix, eq_comm]
    · have hij : f i ≠ f j := fun h' ↦ h (hf h')
      simp [Matrix.mul_apply, Matrix.conjTranspose_apply, Structax.selectionMatrix, eq_comm, h, hij]

/-- A weighted star and its adjoint contract first in rank space. Taking the
trace of the normal map gives the squared Frobenius norm. For paired mode
columns the rank-space Gram is the entrywise product of the two smaller Grams. -/
theorem network_wire_gram [Fintype I] [Fintype J] [Fintype K] [DecidableEq K]
    (U : Matrix I K ℂ) (V : Matrix J K ℂ) (w : K → ℂ) :
    let D := Matrix.diagonal w
    let A := U * D * Vᴴ
    let G := Dᴴ * (Uᴴ * U) * D
    Aᴴ * A = V * G * Vᴴ ∧
    (Aᴴ * A).trace = (G * (Vᴴ * V)).trace ∧
    (∑ j, ∑ i, ‖A i j‖ ^ 2) = (G * (Vᴴ * V)).trace.re ∧
    (∀ r s : K, (∑ p : I × J, star (U p.1 r * V p.2 r) * (U p.1 s * V p.2 s)) =
      (Uᴴ * U) r s * (Vᴴ * V) r s) := by
  dsimp only
  have hGram : (U * Matrix.diagonal w * Vᴴ)ᴴ * (U * Matrix.diagonal w * Vᴴ) =
      V * (Matrix.diagonal w)ᴴ * (Uᴴ * U) * Matrix.diagonal w * Vᴴ := by
    simp only [Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose, Matrix.mul_assoc]
  have hTrace : ((U * Matrix.diagonal w * Vᴴ)ᴴ * (U * Matrix.diagonal w * Vᴴ)).trace =
      ((Matrix.diagonal w)ᴴ * (Uᴴ * U) * Matrix.diagonal w * (Vᴴ * V)).trace := by
    rw [hGram]
    simp only [Matrix.mul_assoc]
    rw [Matrix.trace_mul_comm V]
    simp only [Matrix.mul_assoc]
  refine ⟨by simpa only [Matrix.mul_assoc] using hGram, hTrace, ?_,
    Structax.TensorOps.cp_gram U V⟩
  rw [← hTrace]
  have hNorm (W : Matrix I J ℂ) : (∑ j, ∑ i, ‖W i j‖ ^ 2) = (Wᴴ * W).trace.re := by
    simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.conjTranspose_apply,
      Complex.re_sum, Complex.star_def, Complex.mul_re, Complex.conj_re, Complex.conj_im,
      Complex.sq_norm, Complex.normSq_apply, neg_mul, sub_neg_eq_add]
  exact hNorm _

private lemma weighted_gram_diagonal {P : Type*} [CommSemiring R] [StarRing R]
    [Fintype I] [DecidableEq I] (W : Matrix I P R) (w : I → R) (p : P) :
    (Wᴴ * Matrix.diagonal w * W) p p = ∑ i, w i * (star (W i p) * W i p) := by
  rw [Matrix.mul_apply]
  simp only [Matrix.mul_diagonal, Matrix.conjTranspose_apply]
  apply Finset.sum_congr rfl
  intro i _
  ac_rfl

/-- A diagonal Gram query is a weighted contraction of squared basis entries.
When there are outer tensor modes, their actions can first be absorbed into the
two basis factors, after which the same weighted contraction applies. -/
theorem network_wire_variance [CommSemiring R] [StarRing R]
    [Fintype I] [DecidableEq I] [Fintype J] [DecidableEq J] [Fintype K] [Fintype L]
    (A : Matrix I K R) (B : Matrix J L R) (w : I × J → R) :
    (∀ (W : Matrix (I × J) M R) m,
      (Wᴴ * Matrix.diagonal w * W) m m =
        ∑ ij, w ij * (star (W ij m) * W ij m)) ∧
    (∀ (U : Matrix K M R) (V : Matrix L N R) (m : M) (n : N),
      let T := (A ⊗ₖ B) * (U ⊗ₖ V)
      (Tᴴ * Matrix.diagonal w * T) (m, n) (m, n) =
        ∑ ij, w ij * (star ((A * U) ij.1 m) * (A * U) ij.1 m) *
          (star ((B * V) ij.2 n) * (B * V) ij.2 n)) := by
  refine ⟨fun W p ↦ weighted_gram_diagonal W w p, fun U V m n ↦ ?_⟩
  dsimp only
  rw [← monoidal_interchange, weighted_gram_diagonal]
  apply Finset.sum_congr rfl
  intro ⟨i, j⟩ _
  simp only [Matrix.kronecker_apply, star_mul]
  ac_rfl

end Structax.Hypergraph
