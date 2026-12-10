module

public import Mathlib.LinearAlgebra.Matrix.Kronecker
public import Mathlib.LinearAlgebra.Matrix.Permutation
public import Mathlib.LinearAlgebra.Matrix.PosDef
public import Mathlib.LinearAlgebra.Matrix.Trace

public section

/-! # Subsystem contractions and tensor unfoldings -/

open scoped BigOperators Kronecker Matrix

namespace Structax.TensorOps

variable {R I J K L M : Type*}

/-- The partial trace sums only entries with equal coordinates in the traced space. -/
def partialTrace [AddCommMonoid R] [Fintype J]
    (A : Matrix (I × J) (I × J) R) : Matrix I I R :=
  Matrix.of fun i j ↦ ∑ t, A (i, t) (j, t)

/-- Tracing the second space of a Kronecker product multiplies the first factor by
the ordinary trace of the second. -/
lemma partialTrace_kronecker [CommSemiring R] [Fintype J]
    (B : Matrix I I R) (C : Matrix J J R) :
    partialTrace (B ⊗ₖ C) = C.trace • B := by
  ext i j
  simp [partialTrace, Matrix.trace, Matrix.diag,
    Finset.mul_sum, mul_comm]

/-- Partial trace preserves sums. -/
lemma partialTrace_add [AddCommMonoid R] [Fintype J]
    (A B : Matrix (I × J) (I × J) R) :
    partialTrace (A + B) = partialTrace A + partialTrace B := by
  ext i j
  simp [partialTrace, Finset.sum_add_distrib]

/-- Partial trace preserves scalar multiples. -/
lemma partialTrace_smul [Semiring R] [Fintype J]
    (w : R) (A : Matrix (I × J) (I × J) R) :
    partialTrace (w • A) = w • partialTrace A := by
  ext i j
  simp [partialTrace, Finset.mul_sum]

/-- Taking the adjoint commutes with the subsystem contraction. -/
lemma partialTrace_conjTranspose [NonUnitalNonAssocSemiring R] [StarRing R] [Fintype J]
    (A : Matrix (I × J) (I × J) R) :
    partialTrace Aᴴ = (partialTrace A)ᴴ := by
  ext i j
  simp [partialTrace, Matrix.conjTranspose_apply, star_sum]

/-- In particular, the partial trace of a Hermitian matrix is Hermitian. -/
lemma partialTrace_hermitian [NonUnitalNonAssocSemiring R] [StarRing R] [Fintype J]
    (A : Matrix (I × J) (I × J) R) (h : A.IsHermitian) :
    (partialTrace A).IsHermitian := by
  rw [Matrix.IsHermitian, ← partialTrace_conjTranspose, h.eq]

/-- The trace is a sum of same-coordinate principal compressions. -/
theorem partialTrace_eq_sum [AddCommMonoid R] [Fintype J]
    (A : Matrix (I × J) (I × J) R) :
    partialTrace A = ∑ t : J, A.submatrix (fun i ↦ (i, t)) (fun i ↦ (i, t)) := by
  ext i j
  simp [partialTrace, Matrix.sum_apply]

/-- Taking the trace over the remaining coordinates completes the full trace. -/
theorem partialTrace_trace [AddCommMonoid R] [Fintype I] [Fintype J]
    (A : Matrix (I × J) (I × J) R) :
    (partialTrace A).trace = A.trace := by
  simp [Matrix.trace, Matrix.diag, partialTrace, Fintype.sum_prod_type]

/-- Each same-coordinate compression is positive semidefinite, and their sum is too. -/
lemma partialTrace_posSemidef [CommRing R] [PartialOrder R] [StarRing R] [AddLeftMono R]
    [Fintype J] (A : Matrix (I × J) (I × J) R) (h : A.PosSemidef) :
    (partialTrace A).PosSemidef := by
  rw [partialTrace_eq_sum]
  exact Matrix.posSemidef_sum _ fun _ _ ↦ h.submatrix _

/-- Nonempty traced spaces preserve strict positivity. -/
lemma partialTrace_posDef [CommRing R] [PartialOrder R] [StarRing R] [AddLeftMono R]
    [Fintype J] [Nonempty J] (A : Matrix (I × J) (I × J) R) (h : A.PosDef) :
    (partialTrace A).PosDef := by
  rw [partialTrace_eq_sum]
  exact Matrix.posDef_sum Finset.univ_nonempty fun _ _ ↦ h.submatrix fun _ _ hxy ↦
    congrArg Prod.fst hxy

/-- The Frobenius pairing with a reduced matrix equals the pairing with that
matrix tensored with the identity on the traced space. -/
lemma partialTrace_adjoint [CommSemiring R] [StarRing R]
    [Fintype I] [Fintype J] [DecidableEq J]
    (A : Matrix (I × J) (I × J) R) (B : Matrix I I R) :
    (∑ i, ∑ j, star (B i j) * partialTrace A i j) =
      ∑ x : I × J, ∑ y : I × J, star ((B ⊗ₖ (1 : Matrix J J R)) x y) * A x y := by
  simp only [Fintype.sum_prod_type, partialTrace, Matrix.of_apply, Finset.mul_sum,
    Matrix.kronecker_apply, Matrix.one_apply]
  simp only [mul_ite, mul_one, mul_zero, apply_ite star, star_zero, ite_mul, zero_mul,
    Finset.sum_ite_eq, Finset.mem_univ, ite_true]
  congr 1
  funext i
  rw [Finset.sum_comm]

/-- A traced physical mode of a tensor train contributes only its bond transfer
matrix, which can be absorbed into the adjacent core. -/
lemma partialTrace_bond [Semiring R] [Fintype J] [Fintype K]
    (X : I → I → Matrix L K R) (Y : J → J → Matrix K M R) (l : L) (r : M) :
    partialTrace (Matrix.of fun i j : I × J ↦ (X i.1 j.1 * Y i.2 j.2) l r) =
      Matrix.of fun i j ↦ (X i j * (∑ t, Y t t)) l r := by
  ext i j
  simp [partialTrace, Matrix.mul_sum, Matrix.sum_apply]

/-- After projecting the column modes of a CP tensor onto each rank coordinate,
the weighted row-mode expansion gives its unfolded action. -/
theorem cp_unfold [CommSemiring R] [Fintype J] [Fintype K]
    (U : Matrix I K R) (V : Matrix J K R) (w : K → R) (x : J → R) (i : I) :
    (Matrix.of (fun a b ↦ ∑ r, U a r * w r * V b r)).mulVec x i =
      ∑ r, U i r * (w r * ∑ j, V j r * x j) := by
  simp only [Matrix.mulVec, dotProduct, Matrix.of_apply, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  congr 1
  funext r
  congr 1
  funext j
  ac_rfl

/-- A single weighted rank wire contracts in rank space. A bare permutation
of the boundary coordinates acts by reindexing. -/
theorem spider_action [CommRing R] [Fintype J] [Fintype K] [DecidableEq J]
    (U : Matrix I K R) (V : Matrix J K R) (w : K → R) (x : J → R) :
    (∀ i, (Matrix.of (fun a b ↦ ∑ r, U a r * w r * V b r)).mulVec x i =
      ∑ r, U i r * (w r * ∑ j, V j r * x j)) ∧
    (∀ σ : Equiv.Perm J, (σ.permMatrix R).mulVec x = x ∘ σ) :=
  ⟨cp_unfold U V w x, fun σ ↦ Matrix.permMatrix_mulVec σ⟩

/-- The Gram matrix of paired mode columns is the entrywise product of their
Grams. Iterating this identity gives the CP rank-space Gram. -/
theorem cp_gram [CommSemiring R] [StarRing R] [Fintype I] [Fintype J]
    (U : Matrix I K R) (V : Matrix J K R) (r s : K) :
    (∑ i : I × J, star (U i.1 r * V i.2 r) * (U i.1 s * V i.2 s)) =
      (Uᴴ * U) r s * (Vᴴ * V) r s := by
  simp only [Fintype.sum_prod_type, Matrix.mul_apply, Matrix.conjTranspose_apply,
    Finset.sum_mul, Finset.mul_sum, star_mul]
  conv_rhs => rw [Finset.sum_comm]
  congr 1
  funext i
  congr 1
  funext j
  ac_rfl

/-- Sequential mode products on the row and column groups give the unfolding
with row factors on the left and transposed column factors on the right. -/
lemma tucker_unfold [CommSemiring R] [Fintype K] [Fintype L]
    (G : Matrix K L R) (U : Matrix I K R) (V : Matrix J L R) (i : I) (j : J) :
    (U * G * Vᵀ) i j = ∑ p, ∑ q, U i p * G p q * V j q := by
  simp only [Matrix.mul_apply, Matrix.transpose_apply, Finset.sum_mul]
  rw [Finset.sum_comm]

/-- Two successive products on one side of an unfolding agree with the
Kronecker action on those modes. -/
theorem tucker_mode_product [CommSemiring R] [Fintype K] [Fintype L]
    (G : Matrix (K × L) J R) (U : Matrix I K R) (V : Matrix M L R)
    (i : I) (m : M) (j : J) :
    ((U ⊗ₖ V) * G) (i, m) j = ∑ p, U i p * (∑ q, V m q * G (p, q) j) := by
  simp only [Matrix.mul_apply, Fintype.sum_prod_type, Matrix.kronecker_apply,
    Finset.mul_sum, mul_assoc]

/-- Orthonormal mode bases cancel in the normal equations of a Tucker unfolding. -/
theorem tucker_isometric_gram [Semiring R] [StarRing R]
    [Fintype I] [Fintype J] [Fintype K] [Fintype L] [DecidableEq K]
    (G : Matrix K L R) (U : Matrix I K R) (V : Matrix J L R) (hU : Uᴴ * U = 1) :
    (U * G * Vᴴ)ᴴ * (U * G * Vᴴ) = V * (Gᴴ * G) * Vᴴ := by
  simp only [Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose]
  calc
    V * (Gᴴ * Uᴴ) * (U * G * Vᴴ) = V * (Gᴴ * (Uᴴ * U) * G) * Vᴴ := by
      simp only [Matrix.mul_assoc]
    _ = _ := by rw [hU, Matrix.mul_one]

/-- With an isometry on both sides, the normal operator restricts to the core
normal operator on the right-hand range. -/
theorem tucker_isometric_restriction [Semiring R] [StarRing R]
    [Fintype I] [Fintype J] [Fintype K] [Fintype L] [DecidableEq K] [DecidableEq L]
    (G : Matrix K L R) (U : Matrix I K R) (V : Matrix J L R)
    (hU : Uᴴ * U = 1) (hV : Vᴴ * V = 1) :
    ((U * G * Vᴴ)ᴴ * (U * G * Vᴴ)) * V = V * (Gᴴ * G) := by
  rw [tucker_isometric_gram G U V hU, Matrix.mul_assoc, hV, Matrix.mul_one]

/-- The trace of the normal operator, hence the squared Frobenius norm,
is the corresponding trace of the core. -/
theorem tucker_isometric_frobenius [CommSemiring R] [StarRing R]
    [Fintype I] [Fintype J] [Fintype K] [Fintype L] [DecidableEq K] [DecidableEq L]
    (G : Matrix K L R) (U : Matrix I K R) (V : Matrix J L R)
    (hU : Uᴴ * U = 1) (hV : Vᴴ * V = 1) :
    ((U * G * Vᴴ)ᴴ * (U * G * Vᴴ)).trace = (Gᴴ * G).trace := by
  rw [tucker_isometric_gram G U V hU, Matrix.trace_mul_comm (V * (Gᴴ * G)),
    ← Matrix.mul_assoc, hV, Matrix.one_mul]

end Structax.TensorOps
