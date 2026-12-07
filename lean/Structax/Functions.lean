module

public import Mathlib.Algebra.Star.UnitaryStarAlgAut
public import Mathlib.LinearAlgebra.Lagrange
public import Mathlib.Tactic.LinearCombination
public import Mathlib.Analysis.Matrix.PosDef
public import Mathlib.LinearAlgebra.Matrix.Block
public import Mathlib.LinearAlgebra.Matrix.ConjTranspose

public section

/-! # Functions on a finite spectrum -/

open scoped Matrix ComplexOrder
open Polynomial

variable {𝕜 n : Type*} [Field 𝕜] [StarRing 𝕜] [Fintype n] [DecidableEq n]

/-- Interpolate on the distinct eigenvalues. Evaluating any polynomial that agrees
there with the scalar function gives the same matrix in the unitary eigenbasis. -/
theorem Structax.Functions.of_eigen (U : unitary (Matrix n n 𝕜))
    (d : n → 𝕜) (f : 𝕜 → 𝕜) :
    let A := (U : Matrix n n 𝕜) * Matrix.diagonal d * (U : Matrix n n 𝕜)ᴴ
    (∃ p : 𝕜[X], ∀ i, p.eval (d i) = f (d i)) ∧
      (∀ p : 𝕜[X], (∀ i, p.eval (d i) = f (d i)) →
        aeval A p = (U : Matrix n n 𝕜) * Matrix.diagonal (f ∘ d) * (U : Matrix n n 𝕜)ᴴ) := by
  classical
  constructor
  · refine ⟨Lagrange.interpolate (Finset.univ.image d) id f, fun i ↦ ?_⟩
    exact Lagrange.eval_interpolate_at_node f (fun _ _ _ _ h ↦ h) (by simp)
  · intro p hp
    let D := Matrix.diagonalAlgHom (n := n) (α := 𝕜) 𝕜
    let C := Unitary.conjStarAlgAut 𝕜 (Matrix n n 𝕜) U
    change aeval (C (D d)) p = C (D (f ∘ d))
    rw [aeval_algHom_apply C, aeval_algHom_apply D]
    have h : aeval d p = f ∘ d := by
      funext i
      simpa only [aeval_fn_apply, coe_aeval_eq_eval, Function.comp_apply] using hp i
    rw [h]

/-- A diagonal function of a unitary eigenbasis is normal. -/
theorem Structax.Functions.normal (U : unitary (Matrix n n 𝕜))
    (d : n → 𝕜) (f : 𝕜 → 𝕜) :
    IsStarNormal ((U : Matrix n n 𝕜) * Matrix.diagonal (f ∘ d) * (U : Matrix n n 𝕜)ᴴ) := by
  let C := Unitary.conjStarAlgAut 𝕜 (Matrix n n 𝕜) U
  change IsStarNormal (C (Matrix.diagonal (f ∘ d)))
  rw [isStarNormal_iff, ← map_star]
  apply Commute.map _ C
  rw [Matrix.star_eq_conjTranspose, Matrix.diagonal_conjTranspose]
  exact Matrix.commute_diagonal _ _

section Schur

variable {K : Type*} [RCLike K]

/-- A normal upper triangular Schur core is diagonal. Comparing the diagonal
of the two Gram matrices eliminates each strict upper row in order. -/
theorem Structax.Functions.normal_schur {k : ℕ} (T : Matrix (Fin k) (Fin k) K)
    (hT : T.IsUpperTriangular) (hn : T * Tᴴ = Tᴴ * T) :
    T = Matrix.diagonal T.diag := by
  have hz : ∀ i j : Fin k, i < j → T i j = 0 := by
    intro i
    induction i using WellFoundedLT.induction with
    | ind i ih =>
      intro j hij
      have hc : ∀ l : Fin k, l ≠ i → T l i = 0 := by
        intro l h
        rcases lt_or_gt_of_ne h with hl | hl
        · exact ih l hl i hl
        · exact hT hl
      have h := congrArg (fun M : Matrix (Fin k) (Fin k) K ↦ RCLike.re (M i i)) hn
      simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, RCLike.star_def,
        RCLike.mul_conj, RCLike.conj_mul, map_sum, ← RCLike.ofReal_pow, RCLike.ofReal_re] at h
      have hsingle : (∑ l : Fin k, ‖T l i‖ ^ 2) = ‖T i i‖ ^ 2 := by
        rw [Finset.sum_eq_single i]
        · intro l _ hl
          simp [hc l hl]
        · simp
      rw [hsingle, ← Finset.add_sum_erase _ _ (Finset.mem_univ i), add_eq_left] at h
      have hj := (Finset.sum_eq_zero_iff_of_nonneg (fun l (_ : l ∈ Finset.univ.erase i) ↦
        sq_nonneg ‖T i l‖)).mp h j (Finset.mem_erase.mpr ⟨hij.ne', Finset.mem_univ _⟩)
      exact norm_eq_zero.mp (sq_eq_zero_iff.mp hj)
  ext i j
  rcases lt_trichotomy i j with h | rfl | h
  · simp [Matrix.diagonal_apply_ne _ h.ne, hz i j h]
  · simp [Matrix.diag]
  · simp [Matrix.diagonal_apply_ne _ h.ne', hT h]

end Schur

omit [StarRing 𝕜] in
/-- Commutation of the Schur core with its function gives Parlett's recurrence.
The sum is over the entries strictly between the two diagonal blocks. -/
theorem Structax.Functions.schur_parlett (T F : Matrix n n 𝕜)
    (i j : n) (hij : i ≠ j) (h : Commute T F) :
    (T i i - T j j) * F i j =
      (F i i - F j j) * T i j +
      ∑ k ∈ (Finset.univ.erase i).erase j, (F i k * T k j - T i k * F k j) := by
  have e := congrFun (congrFun h.eq i) j
  simp only [Matrix.mul_apply] at e
  have hi : i ∈ (Finset.univ : Finset n) := Finset.mem_univ _
  have hj : j ∈ (Finset.univ : Finset n).erase i :=
    Finset.mem_erase.mpr ⟨hij.symm, Finset.mem_univ _⟩
  rw [← Finset.add_sum_erase _ _ hi, ← Finset.add_sum_erase _ _ hi,
    ← Finset.add_sum_erase _ _ hj, ← Finset.add_sum_erase _ _ hj] at e
  rw [Finset.sum_sub_distrib]
  linear_combination e

omit [StarRing 𝕜] in
/-- The off-diagonal block of a matrix power accumulates every insertion of
the perturbation by the product rule. -/
theorem Structax.Functions.frechet_block (A E : Matrix n n 𝕜) (k : ℕ) :
    let D := Nat.rec (0 : Matrix n n 𝕜) (fun j d ↦ d * A + A ^ j * E) k
    (Matrix.fromBlocks A E (0 : Matrix n n 𝕜) A) ^ k =
      Matrix.fromBlocks (A ^ k) D 0 (A ^ k) := by
  induction k with
  | zero => simp [Matrix.fromBlocks_one]
  | succ k ih =>
    rw [pow_succ, ih, Matrix.fromBlocks_multiply]
    simp [pow_succ, add_comm]

section Ritz

variable {K p : Type*} [RCLike K] [Fintype p] [DecidableEq p]

omit [DecidableEq n] [Fintype p] [DecidableEq p] in
/-- A Lanczos compression of a Hermitian matrix is Hermitian. -/
theorem Structax.Functions.lanczos_hermitian_domain (A : Matrix n n K) (Q : Matrix n p K)
    (hA : A.IsHermitian) : (Qᴴ * A * Q).IsHermitian :=
  Matrix.isHermitian_conjTranspose_mul_mul Q hA

omit [DecidableEq n] in
/-- A compression onto independent Lanczos vectors has positive spectrum
when the original matrix is positive definite. -/
theorem Structax.Functions.lanczos_positive_domain (A : Matrix n n K) (Q : Matrix n p K)
    (hA : A.PosDef) (hQ : Function.Injective Q.mulVec) :
    let h := hA.conjTranspose_mul_mul_same hQ
    ∀ i, 0 < h.isHermitian.eigenvalues i :=
  fun i ↦ (hA.conjTranspose_mul_mul_same hQ).eigenvalues_pos i

omit [DecidableEq n] in
/-- A compression of a positive semidefinite matrix has nonnegative spectrum. -/
theorem Structax.Functions.lanczos_nonnegative_domain (A : Matrix n n K) (Q : Matrix n p K)
    (hA : A.PosSemidef) :
    let h := hA.conjTranspose_mul_mul_same Q
    ∀ i, 0 ≤ h.isHermitian.eigenvalues i :=
  fun i ↦ (hA.conjTranspose_mul_mul_same Q).eigenvalues_nonneg i

/-- Invertibility excludes zero from the spectrum of the Hermitian operand. -/
theorem Structax.Functions.lanczos_nonzero_domain (A : Matrix p p K)
    (hA : A.IsHermitian) (hu : IsUnit A) (i : p) : hA.eigenvalues i ≠ 0 := by
  have hd := isUnit_iff_ne_zero.mp (A.isUnit_iff_isUnit_det.mp hu)
  rw [hA.det_eq_prod_eigenvalues, Finset.prod_ne_zero_iff] at hd
  exact fun h ↦ hd i (Finset.mem_univ _) (by simp [h])

end Ritz

/-- The quadrature for one sign probe uses the squared first-row components
of the Ritz eigenvectors, multiplied by the squared probe length. -/
theorem Structax.Functions.slq_trace (U : Matrix n n 𝕜) (d : n → 𝕜) (f : 𝕜 → 𝕜)
    (j : n) (normSquared : 𝕜) :
    normSquared * (U * Matrix.diagonal (f ∘ d) * Uᴴ) j j =
      normSquared * ∑ i, (U j i * star (U j i)) * f (d i) := by
  rw [Matrix.mul_apply]
  simp only [Matrix.mul_diagonal, Matrix.conjTranspose_apply, Function.comp_apply, mul_right_comm]

omit [StarRing 𝕜] in
/-- On an invariant Lanczos subspace, the projected polynomial action is
exact. This includes functions interpolated on the finite spectrum. -/
theorem Structax.Functions.lanczos_action {p : Type*} [Fintype p] [DecidableEq p]
    (A : Matrix n n 𝕜) (Q : Matrix n p 𝕜) (T : Matrix p p 𝕜)
    (h : A * Q = Q * T) (f : 𝕜[X]) :
    aeval A f * Q = Q * aeval T f := by
  have hp (k : ℕ) : A ^ k * Q = Q * T ^ k := by
    induction k with
    | zero => simp
    | succ k ih =>
      rw [pow_succ' A, Matrix.mul_assoc, ih, ← Matrix.mul_assoc, h, Matrix.mul_assoc, pow_succ' T]
  induction f using Polynomial.induction_on' with
  | add p q hp hq => simp [Matrix.add_mul, Matrix.mul_add, hp, hq]
  | monomial k r =>
    simp only [aeval_monomial, Algebra.algebraMap_eq_smul_one, Matrix.smul_mul, Matrix.mul_smul,
      Matrix.one_mul, hp]
