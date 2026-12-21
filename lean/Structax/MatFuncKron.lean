module

public import Structax.AlgebraExtra
public import Structax.Derivatives
public import Mathlib.Analysis.CStarAlgebra.Matrix
public import Mathlib.Analysis.Matrix.Order
public import Mathlib.Analysis.SpecialFunctions.ContinuousFunctionalCalculus.ExpLog.Basic
public import Mathlib.LinearAlgebra.Matrix.Block
public import Mathlib.LinearAlgebra.Matrix.Kronecker

public section

/-!
# Logarithms, pencils and inverse traces on tensor axes

The trace of the logarithm of a positive definite matrix is its log determinant. The
logarithm of a Kronecker product of positive definite factors is the Kronecker sum of
the factor logarithms. A definite pencil varies in its metric-orthonormal eigenbasis.
A triangular Schur core gives the trace of an inverse from its diagonal alone, and the
diagonal axes of a Kronecker product group the remaining axes into blocks.
-/

open scoped Matrix Kronecker ComplexOrder Topology

namespace Structax.MatFuncKron

open Structax (HasMatrixDerivAt)
open Structax.AlgebraExtra (apply_curve real_curve)

section Logarithm

variable {m n : Type*} [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n]

/-- The trace of the logarithm of a positive definite matrix is the log determinant.
The eigenvalues must be positive: for an indefinite matrix with a positive determinant the
right-hand side exists and the principal logarithm does not. -/
theorem trace_log {𝕜 : Type*} [RCLike 𝕜] (A : Matrix n n 𝕜) (hA : A.PosDef) :
    (cfc Real.log A).trace = ((Real.log (RCLike.re A.det) : ℝ) : 𝕜) := by
  have hdet : RCLike.re A.det = ∏ i, hA.isHermitian.eigenvalues i := by
    rw [hA.isHermitian.det_eq_prod_eigenvalues, ← RCLike.ofReal_prod, RCLike.ofReal_re]
  rw [hdet, Real.log_prod fun i _ ↦ (hA.eigenvalues_pos i).ne', hA.isHermitian.cfc_eq,
    Matrix.IsHermitian.cfc, Unitary.conjStarAlgAut_apply, Matrix.trace_mul_comm,
    ← Matrix.mul_assoc, Unitary.coe_star_mul_self, Matrix.one_mul, Matrix.trace_diagonal]
  simp

/-- The trace of the logarithm varies by `tr(A⁻¹ dA)` while the matrix stays positive
definite, and its reverse seed contracts the same inverse. -/
theorem trace_log_differential (A H : Matrix n n ℂ) (bar : ℝ)
    (h : ∀ᶠ t : ℝ in 𝓝 0, (A + t • H).PosDef) :
    HasDerivAt (fun t : ℝ ↦ (cfc Real.log (A + t • H)).trace.re) (A⁻¹ * H).trace.re 0 ∧
      HasDerivAt (fun t : ℝ ↦ bar * (cfc Real.log (A + t • H)).trace.re)
        (bar * (A⁻¹ * H).trace.re) 0 := by
  have hA : A.PosDef := by simpa using h.self_of_nhds
  obtain ⟨hre, him⟩ := Complex.pos_iff.mp hA.det_pos
  have hlog := (Structax.Derivatives.logdet A H him.symm hre).congr_of_eventuallyEq
    (f₁ := fun t : ℝ ↦ (cfc Real.log (A + t • H)).trace.re) (by
      filter_upwards [h] with t ht
      simpa using congrArg Complex.re (trace_log (A + t • H) ht))
  exact ⟨hlog, hlog.const_mul bar⟩

open scoped Matrix.Norms.L2Operator MatrixOrder in
/-- The logarithm of a Kronecker product of positive definite factors is the Kronecker sum
of their logarithms. Both factors must be positive definite: the product of two negative
definite factors is positive definite although neither factor has a principal logarithm. -/
theorem log_kronecker (A : Matrix m m ℂ) (B : Matrix n n ℂ) (hA : A.PosDef) (hB : B.PosDef) :
    cfc Real.log (A ⊗ₖ B) =
      cfc Real.log A ⊗ₖ (1 : Matrix n n ℂ) + (1 : Matrix m m ℂ) ⊗ₖ cfc Real.log B := by
  set S := cfc Real.log A ⊗ₖ (1 : Matrix n n ℂ) + (1 : Matrix m m ℂ) ⊗ₖ cfc Real.log B
  have hS : IsSelfAdjoint S := by
    have ha : (cfc Real.log A)ᴴ = cfc Real.log A := cfc_predicate (R := ℝ) Real.log A
    have hb : (cfc Real.log B)ᴴ = cfc Real.log B := cfc_predicate (R := ℝ) Real.log B
    change Sᴴ = S
    simp only [S, Matrix.conjTranspose_add, Matrix.conjTranspose_kronecker,
      Matrix.conjTranspose_one, ha, hb]
  have hexp : NormedSpace.exp S = A ⊗ₖ B := by
    rw [Structax.AlgebraExtra.exp_kronecker_sum]
    exact congrArg₂ (· ⊗ₖ ·) (CFC.exp_log A hA.isStrictlyPositive)
      (CFC.exp_log B hB.isStrictlyPositive)
  rw [← hexp]
  exact CFC.log_exp S hS

/-- The product logarithm varies by the Kronecker sum of the factor variations. The
tangent and the pullbacks of an action, a quadratic form and any selected entries
contract this variation, with the right-hand side cotangent through the adjoint. -/
theorem log_kronecker_differential {k : Type*} [Fintype k]
    (A : ℝ → Matrix m m ℂ) (B : ℝ → Matrix n n ℂ) (dA : Matrix m m ℂ) (dB : Matrix n n ℂ) (t : ℝ)
    (hA : ∀ᶠ u in 𝓝 t, (A u).PosDef) (hB : ∀ᶠ u in 𝓝 t, (B u).PosDef)
    (hdA : HasMatrixDerivAt (fun u ↦ cfc Real.log (A u)) dA t)
    (hdB : HasMatrixDerivAt (fun u ↦ cfc Real.log (B u)) dB t)
    (b : ℝ → m × n → ℂ) (db bar : m × n → ℂ) (hb : ∀ i, HasDerivAt (fun u ↦ b u i) (db i) t)
    (row col : k → m × n) (seed : k → ℂ) (z : ℂ) :
    let M := fun u ↦ cfc Real.log (A u ⊗ₖ B u)
    let D := dA ⊗ₖ (1 : Matrix n n ℂ) + (1 : Matrix m m ℂ) ⊗ₖ dB
    HasMatrixDerivAt M D t ∧
    (∀ i, HasDerivAt (fun u ↦ (M u *ᵥ b u) i) ((D *ᵥ b t + M t *ᵥ db) i) t) ∧
    RCLike.re (star bar ⬝ᵥ (D *ᵥ b t + M t *ᵥ db)) =
      RCLike.re (star bar ⬝ᵥ (D *ᵥ b t)) + RCLike.re (star ((M t)ᴴ *ᵥ bar) ⬝ᵥ db) ∧
    RCLike.re (star z * (star db ⬝ᵥ (M t *ᵥ b t) + star (b t) ⬝ᵥ (D *ᵥ b t) +
        star (b t) ⬝ᵥ (M t *ᵥ db))) =
      RCLike.re (star (star z • (M t *ᵥ b t) + z • ((M t)ᴴ *ᵥ b t)) ⬝ᵥ db) +
        RCLike.re (star z * (star (b t) ⬝ᵥ (D *ᵥ b t))) ∧
    HasDerivAt (fun u ↦ RCLike.re (∑ i, star (seed i) * M u (row i) (col i)))
      (RCLike.re (∑ i, star (seed i) * D (row i) (col i))) t := by
  dsimp only
  have hD : HasMatrixDerivAt (fun u ↦ cfc Real.log (A u ⊗ₖ B u))
      (dA ⊗ₖ (1 : Matrix n n ℂ) + (1 : Matrix m m ℂ) ⊗ₖ dB) t := by
    intro i j
    have h := ((hdA i.1 j.1).mul_const ((1 : Matrix n n ℂ) i.2 j.2)).add
      ((hdB i.2 j.2).const_mul ((1 : Matrix m m ℂ) i.1 j.1))
    refine h.congr_of_eventuallyEq ?_
    filter_upwards [hA, hB] with u hu hv
    rw [log_kronecker _ _ hu hv]
    rfl
  refine ⟨hD, apply_curve _ b _ db t hD hb, ?_, ?_,
    real_curve (Structax.Derivatives.selected_entries _ _ t hD row col seed).2⟩
  · rw [(Structax.Derivatives.apply_pullback _ _ (b t) db bar 0 0 0).1, map_add]
  · exact Structax.Derivatives.quad_pullback _ _ (b t) db z

end Logarithm

section Pencil

variable {𝕜 n : Type*} [RCLike 𝕜] [Fintype n] [DecidableEq n]

/-- Differentiating `K V = M V Λ` and `Vᴴ M V = I` fixes the velocities of a definite
pencil with distinct eigenvalues. With `P = Vᴴ dK V` and `Q = Vᴴ dM V` the eigenvalue
velocity is `Pᵢᵢ - λᵢ Qᵢᵢ`, the off-diagonal basis rotation is
`(Pᵢⱼ - λⱼ Qᵢⱼ) / (λⱼ - λᵢ)`, and the diagonal rotation has Hermitian part `-Qᵢᵢ / 2`. The
remaining imaginary part is the free column phase. -/
theorem metric_eigenpairs (K M dK dM V dV : Matrix n n 𝕜) (e de : n → ℝ)
    (hK : K.IsHermitian) (hM : M.IsHermitian)
    (pair : K * V = M * V * Matrix.diagonal fun i ↦ (e i : 𝕜))
    (unit : Vᴴ * M * V = 1)
    (dpair : dK * V + K * dV = dM * V * (Matrix.diagonal fun i ↦ (e i : 𝕜)) +
      M * dV * (Matrix.diagonal fun i ↦ (e i : 𝕜)) + M * V * Matrix.diagonal fun i ↦ (de i : 𝕜))
    (dunit : dVᴴ * M * V + Vᴴ * dM * V + Vᴴ * M * dV = 0)
    (simple : Function.Injective e) :
    let P := Vᴴ * dK * V
    let Q := Vᴴ * dM * V
    let R := Vᴴ * M * dV
    dV = V * R ∧ (∀ i, (de i : 𝕜) = P i i - e i * Q i i) ∧
      (∀ i j, i ≠ j → R i j = (P i j - e j * Q i j) / (e j - e i)) ∧
      ∀ i, R i i + star (R i i) = -Q i i := by
  intro P Q R
  have left : Vᴴ * K = (Matrix.diagonal fun i ↦ (e i : 𝕜)) * (Vᴴ * M) := by
    have h := congrArg Matrix.conjTranspose pair
    simp only [Matrix.conjTranspose_mul, hK.eq, hM.eq, Matrix.diagonal_conjTranspose] at h
    rw [h]
    congr 2
    funext i
    simp
  have eqn : P + (Matrix.diagonal fun i ↦ (e i : 𝕜)) * R =
      Q * (Matrix.diagonal fun i ↦ (e i : 𝕜)) + R * (Matrix.diagonal fun i ↦ (e i : 𝕜)) +
        Matrix.diagonal fun i ↦ (de i : 𝕜) := by
    have h := congrArg (Vᴴ * ·) dpair
    simp only [Matrix.mul_add] at h
    calc P + (Matrix.diagonal fun i ↦ (e i : 𝕜)) * R
        = Vᴴ * (dK * V) + Vᴴ * (K * dV) := by
          rw [← Matrix.mul_assoc Vᴴ K, left]
          simp only [P, R, Matrix.mul_assoc]
      _ = _ := by
          rw [h]
          simp only [Q, R, ← Matrix.mul_assoc]
          rw [unit, Matrix.one_mul]
  have entry (i j : n) : P i j + e i * R i j =
      Q i j * e j + R i j * e j + if i = j then (de i : 𝕜) else 0 := by
    have h := congrFun (congrFun eqn i) j
    simpa only [Matrix.add_apply, Matrix.diagonal_mul, Matrix.mul_diagonal,
      Matrix.diagonal_apply] using h
  refine ⟨?_, fun i ↦ ?_, fun i j hij ↦ ?_, fun i ↦ ?_⟩
  · have hright : V * (Vᴴ * M) = 1 := mul_eq_one_comm.mp unit
    rw [show R = Vᴴ * M * dV from rfl, ← Matrix.mul_assoc, hright, Matrix.one_mul]
  · have h := entry i i
    rw [ite_eq_left rfl] at h
    linear_combination -h
  · have h := entry i j
    rw [ite_eq_right hij] at h
    have gap : (e j : 𝕜) - e i ≠ 0 := by
      rw [← RCLike.ofReal_sub]
      exact RCLike.ofReal_ne_zero.mpr (sub_ne_zero.mpr (simple.ne hij.symm))
    rw [eq_div_iff gap]
    linear_combination -h
  · have h := congrFun (congrFun dunit i) i
    have hstar : dVᴴ * M * V = Rᴴ := by
      simp only [R, Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose, hM.eq,
        Matrix.mul_assoc]
    rw [hstar] at h
    simp only [Matrix.add_apply, Matrix.conjTranspose_apply, Matrix.zero_apply] at h
    change star (R i i) + Q i i + R i i = 0 at h
    linear_combination h

end Pencil

section InverseTrace

variable {𝕜 : Type*} [RCLike 𝕜]

/-- The diagonal of the inverse of a nonsingular triangular matrix is the reciprocal of
its diagonal. -/
private lemma triangular_inverse_diagonal {ι α : Type*} [Fintype ι] [DecidableEq ι] [LinearOrder α]
    (C : Matrix ι ι 𝕜) (b : ι → α) (hb : Function.Injective b) (hC : C.BlockTriangular b)
    (hdet : IsUnit C.det) (i : ι) : C⁻¹ i i = (C i i)⁻¹ := by
  let := C.invertibleOfIsUnitDet hdet
  have hinv : C⁻¹.BlockTriangular b := Matrix.blockTriangular_inv_of_blockTriangular hC
  have h := congrFun (congrFun (Matrix.mul_nonsing_inv C hdet) i) i
  rw [Matrix.mul_apply, Finset.sum_eq_single i, Matrix.one_apply_eq] at h
  · exact eq_inv_of_mul_eq_one_right h
  · intro j _ hj
    rcases lt_or_gt_of_ne (hb.ne hj) with hlt | hgt
    · rw [hC hlt, zero_mul]
    · rw [hinv hgt, mul_zero]
  · simp

variable {m n : Type*} [Fintype m] [LinearOrder m] [Fintype n] [LinearOrder n]

omit [Fintype m] [Fintype n] in
private lemma triangular_core (s : 𝕜) (T : Matrix m m 𝕜) (S : Matrix n n 𝕜)
    (hT : T.IsUpperTriangular) (hS : S.IsUpperTriangular) :
    (s • 1 + (T ⊗ₖ (1 : Matrix n n 𝕜) + (1 : Matrix m m 𝕜) ⊗ₖ S)).BlockTriangular
      (toLex : m × n → m ×ₗ n) := by
  rintro ⟨i, j⟩ ⟨p, q⟩ h
  rcases Prod.Lex.toLex_lt_toLex.mp h with h | ⟨h, h'⟩
  · simp [Matrix.one_apply, h.ne', hT h]
  · simp only at h h'
    subst h
    simp [h'.ne', hS h']

/-- The trace of the inverse of a shifted Kronecker sum is the sum of the reciprocal
Schur pivots `s + λᵢ + μⱼ`. Neither factor needs to be normal, and no eigenvector or entry
of the large matrix appears. Either index may itself be a product. -/
theorem inverse_kronecker_sum_trace (s : 𝕜) (A Q T : Matrix m m 𝕜) (B Z S : Matrix n n 𝕜)
    (hQ : Q * Qᴴ = 1) (hZ : Z * Zᴴ = 1) (hA : A = Q * T * Qᴴ) (hB : B = Z * S * Zᴴ)
    (hT : T.IsUpperTriangular) (hS : S.IsUpperTriangular)
    (pivots : ∀ i j, s + (T i i + S j j) ≠ 0) :
    ((s • 1 + (A ⊗ₖ (1 : Matrix n n 𝕜) + (1 : Matrix m m 𝕜) ⊗ₖ B))⁻¹).trace =
      ∑ i, ∑ j, (s + (T i i + S j j))⁻¹ := by
  set C := s • 1 + (T ⊗ₖ (1 : Matrix n n 𝕜) + (1 : Matrix m m 𝕜) ⊗ₖ S) with hCdef
  set W := Q ⊗ₖ Z with hWdef
  have hW : W * Wᴴ = 1 := by
    rw [hWdef, Matrix.conjTranspose_kronecker, ← Matrix.mul_kronecker_mul, hQ, hZ,
      Matrix.one_kronecker_one]
  have hW' : Wᴴ * W = 1 := mul_eq_one_comm.mp hW
  have hM : s • 1 + (A ⊗ₖ (1 : Matrix n n 𝕜) + (1 : Matrix m m 𝕜) ⊗ₖ B) = W * C * Wᴴ := by
    have h₁ : A ⊗ₖ (1 : Matrix n n 𝕜) = W * (T ⊗ₖ (1 : Matrix n n 𝕜)) * Wᴴ := by
      rw [hWdef, Matrix.conjTranspose_kronecker, ← Matrix.mul_kronecker_mul,
        ← Matrix.mul_kronecker_mul, Matrix.mul_one, hZ, hA]
    have h₂ : (1 : Matrix m m 𝕜) ⊗ₖ B = W * ((1 : Matrix m m 𝕜) ⊗ₖ S) * Wᴴ := by
      rw [hWdef, Matrix.conjTranspose_kronecker, ← Matrix.mul_kronecker_mul,
        ← Matrix.mul_kronecker_mul, Matrix.mul_one, hQ, hB]
    rw [h₁, h₂, hCdef]
    simp only [Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one,
      hW]
  have hC := triangular_core s T S hT hS
  have diag (i : m) (j : n) : C (i, j) (i, j) = s + (T i i + S j j) := by
    simp [hCdef]
  have hdet : IsUnit C.det := by
    have hlex : (C.submatrix ofLex ofLex : Matrix (m ×ₗ n) (m ×ₗ n) 𝕜).IsUpperTriangular :=
      fun _ _ h ↦ hC h
    rw [isUnit_iff_ne_zero, ← Matrix.det_submatrix_equiv_self (ofLex : m ×ₗ n ≃ m × n) C,
      Matrix.det_of_isUpperTriangular hlex]
    exact Finset.prod_ne_zero_iff.mpr fun i _ ↦ by
      rw [Matrix.submatrix_apply, diag (ofLex i).1 (ofLex i).2]
      exact pivots _ _
  have hinv : (W * C * Wᴴ)⁻¹ = W * C⁻¹ * Wᴴ := by
    apply Matrix.inv_eq_right_inv
    calc W * C * Wᴴ * (W * C⁻¹ * Wᴴ) = W * (C * (Wᴴ * W) * C⁻¹) * Wᴴ := by
          simp only [Matrix.mul_assoc]
      _ = 1 := by rw [hW', Matrix.mul_one, Matrix.mul_nonsing_inv C hdet, Matrix.mul_one, hW]
  rw [hM, hinv, Matrix.trace_mul_comm, ← Matrix.mul_assoc, hW', Matrix.one_mul, Matrix.trace,
    Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun i _ ↦ Finset.sum_congr rfl fun j _ ↦ ?_
  rw [Matrix.diag_apply, triangular_inverse_diagonal C toLex toLex.injective hC hdet, diag]

end InverseTrace

section Axes

variable {R m s n t : Type*} [Field R] [DecidableEq m] [DecidableEq s] [DecidableEq n]

/-- When one axis is diagonal in every Kronecker term, moving it to the front collects one
block per coordinate on that axis, on the product of the axes before and after it. A full
grid diagonal contributes its own entries to each block. Either side may be a product of
several axes, and several diagonal axes move by repeating the step. -/
theorem diagonal_axis_blockwise (f : Finset t) (w : t → R) (A : t → Matrix m m R) (d : t → s → R)
    (B : t → Matrix n n R) (e : m × s × n → R) :
    (∑ k ∈ f, w k • (A k ⊗ₖ (Matrix.diagonal (d k) ⊗ₖ B k))) + Matrix.diagonal e =
      (Matrix.blockDiagonal fun i ↦ (∑ k ∈ f, (w k * d k i) • (A k ⊗ₖ B k)) +
        Matrix.diagonal fun p : m × n ↦ e (p.1, i, p.2)).submatrix
        (fun p ↦ ((p.1, p.2.2), p.2.1)) (fun p ↦ ((p.1, p.2.2), p.2.1)) := by
  ext ⟨i, j, k⟩ ⟨p, q, r⟩
  by_cases h : j = q
  · subst q
    by_cases hi : i = p <;> by_cases hk : k = r <;>
      simp [Matrix.sum_apply, Matrix.submatrix_apply, Matrix.blockDiagonal_apply,
        hi, hk, mul_assoc, mul_left_comm]
  · simp [Matrix.sum_apply, Matrix.submatrix_apply, Matrix.blockDiagonal_apply, h]

end Axes

section Averaging

variable {𝕜 n : Type*} [RCLike 𝕜] [Fintype n] [DecidableEq n] [AddCommGroup n]

/-- Averaging the cyclic conjugates turns a diagonal into its mean times the identity and
keeps a positive definite sum positive definite, so the average of a Toeplitz term and the
mean of the diagonal give a positive definite circulant. -/
theorem cyclic_average (T : Matrix n n 𝕜) (d : n → 𝕜) (h : (T + Matrix.diagonal d).PosDef) :
    (∑ s, (T + Matrix.diagonal d).submatrix (· + s) (· + s)) =
        (∑ s, T.submatrix (· + s) (· + s)) + (∑ i, d i) • (1 : Matrix n n 𝕜) ∧
      (∑ s, (T + Matrix.diagonal d).submatrix (· + s) (· + s)).PosDef := by
  constructor
  · simp only [Matrix.submatrix_add, Pi.add_apply, Finset.sum_add_distrib]
    congr 1
    ext i j
    by_cases hij : i = j
    · subst hij
      simpa [Matrix.sum_apply, Matrix.diagonal_apply] using Equiv.sum_comp (Equiv.addLeft i) d
    · simp [Matrix.sum_apply, hij]
  · have : Nonempty n := ⟨0⟩
    exact Matrix.posDef_sum Finset.univ_nonempty fun s _ ↦
      h.submatrix (add_left_injective s)

end Averaging

end Structax.MatFuncKron
