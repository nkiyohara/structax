module

public import Structax.SelectionLowRank
public import Structax.Closure
public import Structax.TensorOps

public section

open scoped Matrix ComplexOrder

variable {n I J T : Type*} [Fintype n] [DecidableEq n]

/-- A unitary eigenbasis preserves the Euclidean length of the spectrum. -/
theorem Structax.StructuredNorms.norm_unitary_eigen
    (Q : Matrix n n ℂ) (d : n → ℂ) (h : Qᴴ * Q = 1) :
    Structax.SelectionLowRank.frobenius (Q * Matrix.diagonal d * Qᴴ) =
      Real.sqrt (∑ i, ‖d i‖ ^ 2) :=
  (Structax.SelectionLowRank.frobenius_singular Q Q d h h).1

/-- Expand the squared norm of a weighted sum of flattened entries.
The second identity factors each Gram entry recursively over a Kronecker split. -/
theorem Structax.StructuredNorms.norm_kron_sum_gram [Fintype I] [Fintype J] [Fintype T]
    (U : Matrix I T ℂ) (V : Matrix J T ℂ) (w : T → ℂ) :
    (∑ i, ‖∑ t, w t * U i t‖ ^ 2) =
      (∑ s, ∑ t, star (w s) * w t * (Uᴴ * U) s t).re ∧
    (∀ s t, (∑ i : I × J, star (U i.1 s * V i.2 s) * (U i.1 t * V i.2 t)) =
      (Uᴴ * U) s t * (Vᴴ * V) s t) := by
  refine ⟨?_, Structax.TensorOps.cp_gram U V⟩
  have h (z : ℂ) : ‖z‖ ^ 2 = (star z * z).re := by
    simp [Complex.sq_norm, Complex.normSq_apply, Complex.mul_re]
  simp only [h, star_sum, Finset.sum_mul, Finset.mul_sum, star_mul,
    Matrix.mul_apply, Matrix.conjTranspose_apply, Complex.re_sum]
  conv_rhs => rw [Finset.sum_comm]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun t _ => Finset.sum_congr rfl fun i _ => ?_
  congr 1
  ring

/-- The positive determinant has phase one and its log magnitude is the log determinant. -/
theorem Structax.StructuredNorms.logdet_from_slogdet {R : Type*} [RCLike R]
    (A : Matrix n n R) (h : A.PosDef) :
    A.det / (‖A.det‖ : R) = 1 ∧ Real.log ‖A.det‖ = Real.log (RCLike.re A.det) := by
  obtain ⟨hp, hi⟩ := RCLike.pos_iff.mp h.det_pos
  have he : (RCLike.re A.det : R) = A.det := by
    apply RCLike.ext <;> simp [hi]
  have hn : ‖A.det‖ = RCLike.re A.det := by
    exact (congrArg norm he.symm).trans (by rw [RCLike.norm_ofReal, abs_of_pos hp])
  rw [hn, he, div_self h.det_pos.ne']
  exact ⟨rfl, rfl⟩

/-- Measuring a column after summing keeps all cancellations and bounds the
Frobenius norm from below, regardless of the signs of the summands. -/
theorem Structax.StructuredNorms.norm_sum_column_lower [Fintype I] [Fintype J]
    (A : Matrix I J ℂ) (j : J) :
    Real.sqrt (∑ i, Complex.normSq (A i j)) ≤
      Real.sqrt (∑ i, ∑ k, Complex.normSq (A i k)) := by
  classical
  apply Real.sqrt_le_sqrt
  exact Finset.sum_le_sum fun i _ => Finset.single_le_sum
    (f := fun k => Complex.normSq (A i k)) (fun _ _ => Complex.normSq_nonneg _)
    (Finset.mem_univ j)
