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

theorem spider_trace [Fintype I] (w : I → R) :
    (Matrix.diagonal w).trace = ∑ i, w i := Matrix.trace_diagonal w

end Spider

/-- An internal rectangular isometry and its adjoint cancel inside a contraction. -/
theorem isometry_cancel [CommSemiring R] [StarRing R] [Fintype I] [Fintype J] [DecidableEq J]
    (Q : Matrix I J R) (h : Qᴴ * Q = 1) (A : Matrix K J R) (B : Matrix J L R) :
    A * Qᴴ * Q * B = A * B := by
  rw [Matrix.mul_assoc A, h, Matrix.mul_one]

theorem unitary_cancel [Field R] [StarRing R] [Fintype I] [DecidableEq I]
    (U : Matrix I I R) (h : Uᴴ * U = 1) : U * Uᴴ = 1 ∧ Uᴴ * U = 1 :=
  Structax.AlgebraExtra.unitary_cancel U h

/-- The middle-factor pullback is adjoint to inserting its tangent in the primal diagram. -/
theorem hole_vjp_trace_identity [CommSemiring R] [StarRing R]
    [Fintype I] [Fintype J] [Fintype K] [Fintype L]
    (A : Matrix I J R) (dB : Matrix J K R) (C : Matrix K L R) (Y : Matrix I L R) :
    (Yᴴ * (A * dB * C)).trace = ((Aᴴ * Y * Cᴴ)ᴴ * dB).trace := by
  simp only [Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose]
  rw [← Matrix.mul_assoc Yᴴ, Matrix.trace_mul_comm _ C]
  simp only [Matrix.mul_assoc]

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
