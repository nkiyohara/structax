module

public import Structax.AlgebraExtra
public import Mathlib.LinearAlgebra.Matrix.Trace

public section

/-! # Coordinate semantics of typed open hypergraph contractions

The network rewrites `diagonal_wire_fusion` and `kronecker_factorization` cite
`weighted_spider_fuse` and `monoidal_interchange`, respectively.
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
lemma tensor_adjoint [CommSemiring R] [StarRing R] (A : Matrix I J R) (B : Matrix K L R) :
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
lemma copy_special [Fintype I] : (copy (R := R) (I := I))ᵀ * copy (R := R) (I := I) = 1 := by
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

lemma spider_trace [Fintype I] (w : I → R) :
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
lemma hole_vjp_trace_identity [CommSemiring R] [StarRing R]
    [Fintype I] [Fintype J] [Fintype K] [Fintype L]
    (A : Matrix I J R) (dB : Matrix J K R) (C : Matrix K L R) (Y : Matrix I L R) :
    (Yᴴ * (A * dB * C)).trace = ((Aᴴ * Y * Cᴴ)ᴴ * dB).trace := by
  simp only [Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose]
  rw [← Matrix.mul_assoc Yᴴ, Matrix.trace_mul_comm _ C]
  simp only [Matrix.mul_assoc]

end Structax.Hypergraph
