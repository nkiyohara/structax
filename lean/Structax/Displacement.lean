module

public import Structax.FourierPhase
public import Mathlib.LinearAlgebra.Matrix.SchurComplement
public import Mathlib.LinearAlgebra.Matrix.Block
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Mathlib.LinearAlgebra.Matrix.Hermitian

public section

/-! # Displacement-structured Toeplitz and Cauchy-like factorizations -/

open scoped Matrix

variable {R m n r : Type*} [Field R] [StarRing R]
variable [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n] [Fintype r] [DecidableEq r]

omit [DecidableEq r] in
/-- An entry of a rectangular Cauchy-like matrix is determined by its two
displacement generators when the paired row and column nodes are distinct. -/
theorem Structax.Displacement.cauchy_entry
    (ω : m → R) (μ : n → R) (C : Matrix m n R) (U : Matrix m r R) (V : Matrix n r R)
    (hdisp : Matrix.diagonal ω * C - C * Matrix.diagonal μ = U * Vᴴ)
    (i : m) (j : n) (hsep : ω i - μ j ≠ 0) :
    C i j = (U * Vᴴ) i j / (ω i - μ j) := by
  have h := congrFun (congrFun hdisp i) j
  simp only [Matrix.sub_apply, Matrix.diagonal_mul, Matrix.mul_diagonal] at h
  have hfac : (ω i - μ j) * C i j = (U * Vᴴ) i j := by
    calc
      (ω i - μ j) * C i j = ω i * C i j - C i j * μ j := by ring
      _ = (U * Vᴴ) i j := h
  exact eq_div_of_mul_eq hsep (by rw [mul_comm]; exact hfac)

omit [DecidableEq r] in
/-- The paired coordinates of a square Cauchy-like matrix give its main diagonal. -/
lemma Structax.Displacement.cauchy_diagonal
    (ω μ : m → R) (C : Matrix m m R) (U V : Matrix m r R)
    (hdisp : Matrix.diagonal ω * C - C * Matrix.diagonal μ = U * Vᴴ)
    (i : m) (hsep : ω i - μ i ≠ 0) :
    C i i = (U * Vᴴ) i i / (ω i - μ i) :=
  Structax.Displacement.cauchy_entry ω μ C U V hdisp i i hsep

omit [DecidableEq r] in
/-- The trace of a Cauchy-like matrix sums its generator diagonal quotients. -/
theorem Structax.Displacement.cauchy_trace
    (ω μ : m → R) (C : Matrix m m R) (U V : Matrix m r R)
    (hdisp : Matrix.diagonal ω * C - C * Matrix.diagonal μ = U * Vᴴ)
    (hsep : ∀ i, ω i - μ i ≠ 0) :
    C.trace = ∑ i, (U * Vᴴ) i i / (ω i - μ i) := by
  rw [Matrix.trace]
  apply Finset.sum_congr rfl
  intro i _
  exact Structax.Displacement.cauchy_diagonal ω μ C U V hdisp i (hsep i)

omit [DecidableEq r] in
/-- The Heinig transformation `C = F T D₀⁻¹ Fᴴ` recovers `T = Fᴴ C F D₀` and maps a
Toeplitz-like shift displacement to a diagonal Cauchy-like displacement. -/
theorem Structax.Displacement.heinig
    (F T D0 Z1 Z2 : Matrix n n R) (G B : Matrix n r R)
    (hF : Fᴴ * F = 1) (hD0 : IsUnit D0)
    (hdisp : Z1 * T - T * Z2 = G * Bᴴ) :
    let C := F * T * D0⁻¹ * Fᴴ
    T = Fᴴ * C * F * D0 ∧
      (F * Z1 * Fᴴ) * C - C * (F * D0 * Z2 * D0⁻¹ * Fᴴ) =
        (F * G) * (F * D0⁻¹ᴴ * B)ᴴ := by
  dsimp only
  have hF' : F * Fᴴ = 1 := mul_eq_one_comm.mp hF
  have hDinv : D0⁻¹ * D0 = 1 := Matrix.nonsing_inv_mul _ (D0.isUnit_iff_isUnit_det.mp hD0)
  have hDmul : D0 * D0⁻¹ = 1 := Matrix.mul_nonsing_inv _ (D0.isUnit_iff_isUnit_det.mp hD0)
  refine ⟨?_, ?_⟩
  · calc
      T = 1 * T * 1 := by simp
      _ = (Fᴴ * F) * T * (D0⁻¹ * D0) := by rw [hF, hDinv]
      _ = Fᴴ * (F * T * 1 * D0⁻¹) * 1 * D0 := by simp [Matrix.mul_assoc]
      _ = Fᴴ * (F * T * D0⁻¹ * (Fᴴ * F)) * D0 := by rw [hF]; simp [Matrix.mul_assoc]
      _ = Fᴴ * (F * T * D0⁻¹ * Fᴴ) * F * D0 := by simp [Matrix.mul_assoc]
  · calc
      (F * Z1 * Fᴴ) * (F * T * D0⁻¹ * Fᴴ) -
          (F * T * D0⁻¹ * Fᴴ) * (F * D0 * Z2 * D0⁻¹ * Fᴴ)
        = F * Z1 * (Fᴴ * F) * T * D0⁻¹ * Fᴴ -
            F * T * D0⁻¹ * (Fᴴ * F) * D0 * Z2 * D0⁻¹ * Fᴴ := by simp [Matrix.mul_assoc]
      _ = F * Z1 * T * D0⁻¹ * Fᴴ - F * T * (D0⁻¹ * D0) * Z2 * D0⁻¹ * Fᴴ := by
            rw [hF]; simp [Matrix.mul_assoc]
      _ = F * (Z1 * T - T * Z2) * D0⁻¹ * Fᴴ := by
            rw [hDinv]; simp [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_assoc]
      _ = F * (G * Bᴴ) * D0⁻¹ * Fᴴ := by rw [hdisp]
      _ = (F * G) * (F * D0⁻¹ᴴ * B)ᴴ := by
            simp [Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose, Matrix.mul_assoc]

/-- The determinant of a unitary matrix has unit modulus: `star (det F) * det F = 1`. -/
lemma Structax.Displacement.fourier_det
    (F : Matrix n n R) (hF : Fᴴ * F = 1) :
    star F.det * F.det = 1 := by
  have h := congrArg Matrix.det hF
  rw [Matrix.det_mul, Matrix.det_conjTranspose, Matrix.det_one] at h
  exact h

/-- One generalized Schur reflection with parameter `γ` scales the hyperbolic norm
`star u * u - star v * v` by `1 - star γ * γ`. -/
theorem Structax.Displacement.generalized_schur
    (γ u v : R) :
    let u' := u - γ * v
    let v' := v - star γ * u
    star u' * u' - star v' * v' = (1 - star γ * γ) * (star u * u - star v * v) := by
  dsimp only
  simp only [star_sub, star_mul, star_star]
  ring

omit [DecidableEq r] in
/-- One step of pivoted GKO elimination factors the pivot block and preserves the
Cauchy-like displacement equation on the Schur complement with updated generators. -/
theorem Structax.Displacement.gko_lu
    (ω1 μ1 : m → R) (ω2 μ2 : n → R)
    (A : Matrix m m R) (B : Matrix m n R) (C : Matrix n m R) (D : Matrix n n R)
    (U1 : Matrix m r R) (U2 : Matrix n r R) (V1 : Matrix m r R) (V2 : Matrix n r R)
    (hA : IsUnit A)
    (h11 : Matrix.diagonal ω1 * A - A * Matrix.diagonal μ1 = U1 * V1ᴴ)
    (h12 : Matrix.diagonal ω1 * B - B * Matrix.diagonal μ2 = U1 * V2ᴴ)
    (h21 : Matrix.diagonal ω2 * C - C * Matrix.diagonal μ1 = U2 * V1ᴴ)
    (h22 : Matrix.diagonal ω2 * D - D * Matrix.diagonal μ2 = U2 * V2ᴴ) :
    let L := C * A⁻¹
    let U := A⁻¹ * B
    let S := D - C * A⁻¹ * B
    Matrix.fromBlocks A B C D =
        Matrix.fromBlocks (1 : Matrix m m R) 0 L 1 * Matrix.fromBlocks A B 0 S ∧
      Matrix.diagonal ω2 * S - S * Matrix.diagonal μ2 =
        (U2 - L * U1) * (V2ᴴ - V1ᴴ * U) := by
  dsimp only
  have hAinv : A⁻¹ * A = 1 := Matrix.nonsing_inv_mul _ (A.isUnit_iff_isUnit_det.mp hA)
  have hAmul : A * A⁻¹ = 1 := Matrix.mul_nonsing_inv _ (A.isUnit_iff_isUnit_det.mp hA)
  refine ⟨?_, ?_⟩
  · simp only [Matrix.fromBlocks_multiply, Matrix.one_mul, Matrix.mul_zero, Matrix.zero_mul,
      add_zero, Matrix.mul_assoc, hAinv, Matrix.mul_one, add_sub_cancel]
  · have hC : Matrix.diagonal ω2 * (C * A⁻¹ * B) =
        U2 * V1ᴴ * A⁻¹ * B + C * Matrix.diagonal μ1 * A⁻¹ * B := by
      have : Matrix.diagonal ω2 * C = U2 * V1ᴴ + C * Matrix.diagonal μ1 := eq_add_of_sub_eq h21
      calc
        Matrix.diagonal ω2 * (C * A⁻¹ * B)
          = (Matrix.diagonal ω2 * C) * A⁻¹ * B := by simp [Matrix.mul_assoc]
        _ = (U2 * V1ᴴ + C * Matrix.diagonal μ1) * A⁻¹ * B := by rw [this]
        _ = U2 * V1ᴴ * A⁻¹ * B + C * Matrix.diagonal μ1 * A⁻¹ * B := by
              simp [Matrix.add_mul, Matrix.mul_assoc]
    have hB : (C * A⁻¹ * B) * Matrix.diagonal μ2 =
        C * A⁻¹ * Matrix.diagonal ω1 * B - C * A⁻¹ * U1 * V2ᴴ := by
      have : B * Matrix.diagonal μ2 = Matrix.diagonal ω1 * B - U1 * V2ᴴ :=
        (sub_eq_of_eq_add' (eq_add_of_sub_eq h12)).symm
      calc
        (C * A⁻¹ * B) * Matrix.diagonal μ2
          = C * A⁻¹ * (B * Matrix.diagonal μ2) := by simp [Matrix.mul_assoc]
        _ = C * A⁻¹ * (Matrix.diagonal ω1 * B - U1 * V2ᴴ) := by rw [this]
        _ = C * A⁻¹ * Matrix.diagonal ω1 * B - C * A⁻¹ * U1 * V2ᴴ := by
              simp [Matrix.mul_sub, Matrix.mul_assoc]
    have hmid : C * Matrix.diagonal μ1 * A⁻¹ * B - C * A⁻¹ * Matrix.diagonal ω1 * B =
        -(C * A⁻¹ * U1 * V1ᴴ * A⁻¹ * B) := by
      have h1 : C * A⁻¹ * (A * Matrix.diagonal μ1) * A⁻¹ * B = C * Matrix.diagonal μ1 * A⁻¹ * B := by
        calc
          C * A⁻¹ * (A * Matrix.diagonal μ1) * A⁻¹ * B
            = C * (A⁻¹ * A) * Matrix.diagonal μ1 * A⁻¹ * B := by simp [Matrix.mul_assoc]
          _ = C * Matrix.diagonal μ1 * A⁻¹ * B := by rw [hAinv, Matrix.mul_one]
      have h2 : C * A⁻¹ * (Matrix.diagonal ω1 * A) * A⁻¹ * B = C * A⁻¹ * Matrix.diagonal ω1 * B := by
        calc
          C * A⁻¹ * (Matrix.diagonal ω1 * A) * A⁻¹ * B
            = C * A⁻¹ * Matrix.diagonal ω1 * (A * A⁻¹) * B := by simp [Matrix.mul_assoc]
          _ = C * A⁻¹ * Matrix.diagonal ω1 * B := by rw [hAmul, Matrix.mul_one]
      calc
        C * Matrix.diagonal μ1 * A⁻¹ * B - C * A⁻¹ * Matrix.diagonal ω1 * B
          = C * A⁻¹ * (A * Matrix.diagonal μ1 - Matrix.diagonal ω1 * A) * A⁻¹ * B := by
              simp only [Matrix.mul_sub, Matrix.sub_mul, h1, h2]
        _ = C * A⁻¹ * (-(Matrix.diagonal ω1 * A - A * Matrix.diagonal μ1)) * A⁻¹ * B := by
              rw [neg_sub]
        _ = -(C * A⁻¹ * U1 * V1ᴴ * A⁻¹ * B) := by
              rw [h11]; simp [Matrix.mul_neg, Matrix.neg_mul, Matrix.mul_assoc]
    calc
      Matrix.diagonal ω2 * (D - C * A⁻¹ * B) - (D - C * A⁻¹ * B) * Matrix.diagonal μ2
        = (Matrix.diagonal ω2 * D - D * Matrix.diagonal μ2) -
            (Matrix.diagonal ω2 * (C * A⁻¹ * B) - (C * A⁻¹ * B) * Matrix.diagonal μ2) := by
              simp [Matrix.mul_sub, Matrix.sub_mul]; abel
      _ = U2 * V2ᴴ -
            ((U2 * V1ᴴ * A⁻¹ * B + C * Matrix.diagonal μ1 * A⁻¹ * B) -
              (C * A⁻¹ * Matrix.diagonal ω1 * B - C * A⁻¹ * U1 * V2ᴴ)) := by
              rw [h22, hC, hB]
      _ = U2 * V2ᴴ - U2 * V1ᴴ * A⁻¹ * B - C * A⁻¹ * U1 * V2ᴴ -
            (C * Matrix.diagonal μ1 * A⁻¹ * B - C * A⁻¹ * Matrix.diagonal ω1 * B) := by abel
      _ = U2 * V2ᴴ - U2 * V1ᴴ * A⁻¹ * B - C * A⁻¹ * U1 * V2ᴴ +
            C * A⁻¹ * U1 * V1ᴴ * A⁻¹ * B := by rw [hmid, sub_neg_eq_add]
      _ = (U2 - C * A⁻¹ * U1) * (V2ᴴ - V1ᴴ * (A⁻¹ * B)) := by
            simp [Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_assoc]; abel

omit [StarRing R] in
/-- Solving a pivoted GKO factorization `P A = L U` applies the row permutation,
forward substitution, and back substitution in sequence. -/
theorem Structax.Displacement.gko_solve
    (P A L U : Matrix n n R) (b : n → R)
    (hP : IsUnit P) (hL : IsUnit L) (hU : IsUnit U) (hPA : P * A = L * U) :
    A *ᵥ (U⁻¹ *ᵥ (L⁻¹ *ᵥ (P *ᵥ b))) = b := by
  have hPinv : P⁻¹ * P = 1 := Matrix.nonsing_inv_mul _ (P.isUnit_iff_isUnit_det.mp hP)
  have hLmul : L * L⁻¹ = 1 := Matrix.mul_nonsing_inv _ (L.isUnit_iff_isUnit_det.mp hL)
  have hUmul : U * U⁻¹ = 1 := Matrix.mul_nonsing_inv _ (U.isUnit_iff_isUnit_det.mp hU)
  have hA : A = P⁻¹ * L * U := by
    calc
      A = (P⁻¹ * P) * A := by rw [hPinv, Matrix.one_mul]
      _ = P⁻¹ * (P * A) := by rw [Matrix.mul_assoc]
      _ = P⁻¹ * L * U := by rw [hPA, Matrix.mul_assoc]
  rw [hA, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec]
  simp only [Matrix.mul_assoc, hUmul, Matrix.mul_one]
  calc
    (P⁻¹ * (L * (L⁻¹ * P))) *ᵥ b = (P⁻¹ * ((L * L⁻¹) * P)) *ᵥ b := by simp [Matrix.mul_assoc]
    _ = (P⁻¹ * P) *ᵥ b := by rw [hLmul, Matrix.one_mul]
    _ = b := by rw [hPinv, Matrix.one_mulVec]

omit [StarRing R] in
/-- The determinant of a pivoted GKO factorization `P A = L U` multiplies the
permutation sign inverse by the upper triangular diagonal pivots. -/
theorem Structax.Displacement.gko_det [LinearOrder n]
    (P A L U : Matrix n n R)
    (hP : IsUnit P) (hPA : P * A = L * U)
    (hL : L.IsLowerTriangular) (hLdiag : ∀ i, L i i = 1)
    (hU : U.IsUpperTriangular) :
    A.det = P.det⁻¹ * ∏ i, U i i := by
  have hdet := congrArg Matrix.det hPA
  rw [Matrix.det_mul, Matrix.det_mul, Matrix.det_of_isLowerTriangular L hL,
    Matrix.det_of_isUpperTriangular hU] at hdet
  simp only [hLdiag, Finset.prod_const_one, one_mul] at hdet
  have hPdet : P.det ≠ 0 := (P.isUnit_iff_isUnit_det.mp hP).ne_zero
  calc
    A.det = P.det⁻¹ * (P.det * A.det) := by rw [← mul_assoc, inv_mul_cancel₀ hPdet, one_mul]
    _ = P.det⁻¹ * ∏ i, U i i := by rw [hdet]
