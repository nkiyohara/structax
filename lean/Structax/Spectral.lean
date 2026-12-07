module

public import Mathlib.Analysis.RCLike.Basic
public import Mathlib.Analysis.InnerProductSpace.SingularValues
public import Mathlib.Analysis.Matrix.Spectrum
public import Mathlib.LinearAlgebra.Matrix.Hermitian
public import Mathlib.LinearAlgebra.Matrix.Block
public import Mathlib.LinearAlgebra.Matrix.Kronecker
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse

public section

/-! # Diagonal spectra and isometries -/

open scoped Matrix Kronecker

/-- Every diagonal matrix commutes with its adjoint. -/
theorem Structax.Spectral.diagonal_normal {R n : Type*} [CommSemiring R] [StarAddMonoid R]
    [Fintype n] [DecidableEq n] (d : n → R) :
    Matrix.diagonal d * (Matrix.diagonal d)ᴴ = (Matrix.diagonal d)ᴴ * Matrix.diagonal d := by
  rw [Matrix.diagonal_conjTranspose]
  exact (Matrix.commute_diagonal _ _).eq

/-- A real diagonal matrix is Hermitian. -/
theorem Structax.Spectral.diagonal_hermitian {n : Type*} [DecidableEq n] (d : n → ℝ) :
    (Matrix.diagonal d).IsHermitian := by
  show (Matrix.diagonal d)ᴴ = Matrix.diagonal d
  simp

/-- The tensor product of two eigendecompositions has the tensor product basis
and the pairwise products of the eigenvalues. -/
theorem Structax.Spectral.eigen_kron {R m n : Type*} [CommRing R]
    [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n]
    (X : Matrix m m R) (Y : Matrix n n R) (a : m → R) (b : n → R) :
    (X * Matrix.diagonal a * X⁻¹) ⊗ₖ (Y * Matrix.diagonal b * Y⁻¹) =
      (X ⊗ₖ Y) * Matrix.diagonal (fun i ↦ a i.1 * b i.2) * (X ⊗ₖ Y)⁻¹ := by
  rw [Matrix.mul_kronecker_mul, Matrix.mul_kronecker_mul, Matrix.diagonal_kronecker_diagonal,
    Matrix.inv_kronecker]

/-- Tensor products of thin isometric forms pairwise multiply the diagonal entries
and tensor the left and right bases, preserving orthonormal columns. -/
theorem Structax.Spectral.isometric_kron {R l m n p q r : Type*}
    [CommSemiring R] [StarRing R] [Fintype l] [Fintype m] [Fintype n]
    [Fintype p] [Fintype q] [Fintype r] [DecidableEq m] [DecidableEq q]
    (X : Matrix l m R) (Y : Matrix n m R) (U : Matrix p q R) (V : Matrix r q R)
    (s : m → R) (t : q → R) (hX : Xᴴ * X = 1) (hY : Yᴴ * Y = 1)
    (hU : Uᴴ * U = 1) (hV : Vᴴ * V = 1) :
    (X * Matrix.diagonal s * Yᴴ) ⊗ₖ (U * Matrix.diagonal t * Vᴴ) =
      (X ⊗ₖ U) * Matrix.diagonal (fun i ↦ s i.1 * t i.2) * (Y ⊗ₖ V)ᴴ ∧
    (X ⊗ₖ U)ᴴ * (X ⊗ₖ U) = 1 ∧ (Y ⊗ₖ V)ᴴ * (Y ⊗ₖ V) = 1 := by
  refine ⟨?_, ?_, ?_⟩
  · rw [Matrix.mul_kronecker_mul, Matrix.mul_kronecker_mul, Matrix.diagonal_kronecker_diagonal,
      Matrix.conjTranspose_kronecker]
  · rw [Matrix.conjTranspose_kronecker, ← Matrix.mul_kronecker_mul, hX, hU,
      Matrix.one_kronecker_one]
  · rw [Matrix.conjTranspose_kronecker, ← Matrix.mul_kronecker_mul, hY, hV,
      Matrix.one_kronecker_one]

section Gram

open Polynomial

variable {𝕜 m n : Type*} [RCLike 𝕜]
  [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n]

/-- An isometric form preserves its core's squared singular spectrum, with extra zero modes. -/
theorem Structax.Spectral.svals_isometric {l : Type*} [Fintype l]
    (U : Matrix l n 𝕜) (C : Matrix n n 𝕜) (V : Matrix m n 𝕜)
    (hU : Uᴴ * U = 1) (hV : Vᴴ * V = 1) (h : Fintype.card n ≤ Fintype.card m) :
    let A := U * C * Vᴴ
    (Aᴴ * A).charpoly = X ^ (Fintype.card m - Fintype.card n) * (Cᴴ * C).charpoly := by
  dsimp
  have gram : (U * C * Vᴴ)ᴴ * (U * C * Vᴴ) = V * (Cᴴ * C * Vᴴ) := by
    simp only [Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose, Matrix.mul_assoc]
    rw [← Matrix.mul_assoc Uᴴ U, hU, Matrix.one_mul]
  rw [gram, Matrix.charpoly_mul_comm_of_le _ _ h, Matrix.mul_assoc _ Vᴴ V, hV, Matrix.mul_one]

/-- The Gram spectrum consists of the squared singular values, with zeros on a larger side. -/
theorem Structax.Spectral.eigvals_gram (A : Matrix m n 𝕜) :
    (∀ i : Fin (Fintype.card n),
      (Matrix.isHermitian_conjTranspose_mul_self A).eigenvalues₀ i =
        A.toEuclideanLin.singularValues i ^ 2) ∧
    (Fintype.card n ≤ Fintype.card m →
      (A * Aᴴ).charpoly = X ^ (Fintype.card m - Fintype.card n) * (Aᴴ * A).charpoly) := by
  refine ⟨?_, Matrix.charpoly_mul_comm_of_le A Aᴴ⟩
  intro i
  rw [Matrix.IsHermitian.eigenvalues₀, A.toEuclideanLin.sq_singularValues_fin
    finrank_euclideanSpace]
  simp only [Matrix.toLpLin_mul_same, Matrix.toEuclideanLin_conjTranspose_eq_adjoint]

end Gram

/-- Kronecker products preserve the four Moore–Penrose equations. -/
theorem Structax.Spectral.pinv_kron {R m n p q : Type*} [CommSemiring R] [StarRing R]
    [Fintype m] [Fintype n] [Fintype p] [Fintype q]
    (A : Matrix m n R) (B : Matrix p q R) (P : Matrix n m R) (Q : Matrix q p R)
    (hA : A * P * A = A) (hP : P * A * P = P)
    (hB : B * Q * B = B) (hQ : Q * B * Q = Q)
    (hAP : (A * P)ᴴ = A * P) (hPA : (P * A)ᴴ = P * A)
    (hBQ : (B * Q)ᴴ = B * Q) (hQB : (Q * B)ᴴ = Q * B) :
    let C := A ⊗ₖ B
    let S := P ⊗ₖ Q
    C * S * C = C ∧ S * C * S = S ∧ (C * S)ᴴ = C * S ∧ (S * C)ᴴ = S * C := by
  simp only [← Matrix.mul_kronecker_mul, Matrix.conjTranspose_kronecker,
    hA, hP, hB, hQ, hAP, hPA, hBQ, hQB, and_self]

section DirectSum

variable {R ι : Type*} {m n k : ι → Type*} [Semiring R] [StarRing R]
  [Fintype ι] [DecidableEq ι] [∀ i, Fintype (m i)] [∀ i, Fintype (n i)]
  [∀ i, Fintype (k i)] [∀ i, DecidableEq (k i)]

/-- The direct sum of Moore–Penrose inverses satisfies the Moore–Penrose equations
for the direct sum of the original matrices, including rectangular blocks. -/
theorem Structax.Spectral.pinv_direct_sum
    (A : ∀ i, Matrix (m i) (n i) R) (P : ∀ i, Matrix (n i) (m i) R)
    (hA : ∀ i, A i * P i * A i = A i) (hP : ∀ i, P i * A i * P i = P i)
    (hAP : ∀ i, (A i * P i)ᴴ = A i * P i) (hPA : ∀ i, (P i * A i)ᴴ = P i * A i) :
    let B := Matrix.blockDiagonal' A
    let Q := Matrix.blockDiagonal' P
    B * Q * B = B ∧ Q * B * Q = Q ∧ (B * Q)ᴴ = B * Q ∧ (Q * B)ᴴ = Q * B := by
  simp only [← Matrix.blockDiagonal'_mul, Matrix.blockDiagonal'_conjTranspose,
    hA, hP, hAP, hPA, and_self]

/-- Direct sums assemble thin isometric forms and preserve orthonormal columns. -/
theorem Structax.Spectral.isometric_direct_sum
    (U : ∀ i, Matrix (m i) (k i) R) (C : ∀ i, Matrix (k i) (k i) R)
    (V : ∀ i, Matrix (n i) (k i) R)
    (hU : ∀ i, (U i)ᴴ * U i = 1) (hV : ∀ i, (V i)ᴴ * V i = 1) :
    Matrix.blockDiagonal' (fun i ↦ U i * C i * (V i)ᴴ) =
      Matrix.blockDiagonal' U * Matrix.blockDiagonal' C * (Matrix.blockDiagonal' V)ᴴ ∧
    (Matrix.blockDiagonal' U)ᴴ * Matrix.blockDiagonal' U = 1 ∧
    (Matrix.blockDiagonal' V)ᴴ * Matrix.blockDiagonal' V = 1 := by
  have hU' : (fun i ↦ (U i)ᴴ * U i) = 1 := funext hU
  have hV' : (fun i ↦ (V i)ᴴ * V i) = 1 := funext hV
  simp only [Matrix.blockDiagonal'_conjTranspose, ← Matrix.blockDiagonal'_mul, hU', hV',
    Matrix.blockDiagonal'_one, and_self]

end DirectSum

section Pseudoinverse

variable {𝕜 m n k : Type*} [Field 𝕜] [StarRing 𝕜]
  [Fintype m] [Fintype n] [Fintype k] [DecidableEq k]

/-- The minimum-norm least-squares operator in thin isometric coordinates is
`V P Uᴴ`, where `P` satisfies the Moore–Penrose equations for the core. -/
theorem Structax.Spectral.lstsq_isometric
    (U : Matrix m k 𝕜) (V : Matrix n k 𝕜) (C P : Matrix k k 𝕜)
    (hU : Uᴴ * U = 1) (hV : Vᴴ * V = 1)
    (hC : C * P * C = C) (hP : P * C * P = P)
    (hCP : (C * P)ᴴ = C * P) (hPC : (P * C)ᴴ = P * C) (b : m → 𝕜) :
    let A := U * C * Vᴴ
    let B := V * P * Uᴴ
    A * B * A = A ∧ B * A * B = B ∧ (A * B)ᴴ = A * B ∧ (B * A)ᴴ = B * A ∧
      B *ᵥ b = V *ᵥ (P *ᵥ (Uᴴ *ᵥ b)) := by
  dsimp
  have h₁ : U * C * Vᴴ * (V * P * Uᴴ) = U * (C * P) * Uᴴ := by
    simp only [Matrix.mul_assoc]
    rw [← Matrix.mul_assoc Vᴴ V, hV, Matrix.one_mul]
  have h₂ : V * P * Uᴴ * (U * C * Vᴴ) = V * (P * C) * Vᴴ := by
    simp only [Matrix.mul_assoc]
    rw [← Matrix.mul_assoc Uᴴ U, hU, Matrix.one_mul]
  refine ⟨?_, ?_, ?_, ?_, by rw [Matrix.mulVec_mulVec, Matrix.mulVec_mulVec]⟩
  · rw [h₁]
    simp only [Matrix.mul_assoc]
    rw [← Matrix.mul_assoc Uᴴ U, hU, Matrix.one_mul, ← Matrix.mul_assoc C P,
      ← Matrix.mul_assoc (C * P) C, hC]
  · rw [h₂]
    simp only [Matrix.mul_assoc]
    rw [← Matrix.mul_assoc Vᴴ V, hV, Matrix.one_mul, ← Matrix.mul_assoc P C,
      ← Matrix.mul_assoc (P * C) P, hP]
  · rw [h₁, Matrix.conjTranspose_mul, Matrix.conjTranspose_mul U,
      Matrix.conjTranspose_conjTranspose, hCP]
    simp only [Matrix.mul_assoc]
  · rw [h₂, Matrix.conjTranspose_mul, Matrix.conjTranspose_mul V,
      Matrix.conjTranspose_conjTranspose, hPC]
    simp only [Matrix.mul_assoc]

/-- Subtracting the projector onto the kept right singular space projects onto the
kernel. A cutoff is represented by zeroing the dropped entries of `s`. -/
theorem Structax.Spectral.null_projector [DecidableEq n] [DecidableEq 𝕜]
    (U : Matrix m k 𝕜) (V : Matrix n k 𝕜) (s : k → 𝕜)
    (hU : Uᴴ * U = 1) (hV : Vᴴ * V = 1) :
    let A := U * Matrix.diagonal s * Vᴴ
    let P := V * Matrix.diagonal (fun i ↦ (s i)⁻¹) * Uᴴ
    let d : k → 𝕜 := fun i ↦ if s i = 0 then 0 else 1
    let Q := 1 - P * A
    Qᴴ = Q ∧ Q * Q = Q ∧
      (∀ b, Q *ᵥ b = b - V *ᵥ (Matrix.diagonal d *ᵥ (Vᴴ *ᵥ b))) ∧
      ∀ b, Q *ᵥ b = b ↔ A *ᵥ b = 0 := by
  classical
  dsimp
  set A := U * Matrix.diagonal s * Vᴴ
  set P := V * Matrix.diagonal (fun i ↦ (s i)⁻¹) * Uᴴ
  let d : k → 𝕜 := fun i ↦ if s i = 0 then 0 else 1
  have hd : (fun i ↦ (s i)⁻¹ * s i) = d := by
    funext i
    by_cases h : s i = 0 <;> simp [d, h]
  have hPA : P * A = V * Matrix.diagonal d * Vᴴ := by
    simp only [P, A, Matrix.mul_assoc]
    rw [← Matrix.mul_assoc Uᴴ U, hU, Matrix.one_mul, ← Matrix.mul_assoc (Matrix.diagonal _),
      Matrix.diagonal_mul_diagonal, hd]
  have hs : (fun i ↦ s i * d i) = s := by
    funext i
    by_cases h : s i = 0 <;> simp [d, h]
  have hA : A * (P * A) = A := by
    rw [hPA]
    simp only [A, Matrix.mul_assoc]
    rw [← Matrix.mul_assoc Vᴴ V, hV, Matrix.one_mul, ← Matrix.mul_assoc (Matrix.diagonal _),
      Matrix.diagonal_mul_diagonal, hs]
  have hstar : star d = d := by
    funext i
    by_cases h : s i = 0 <;> simp [d, h]
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [hPA, Matrix.conjTranspose_sub, Matrix.conjTranspose_one, Matrix.conjTranspose_mul,
      Matrix.conjTranspose_conjTranspose, Matrix.conjTranspose_mul, Matrix.diagonal_conjTranspose,
      hstar, Matrix.mul_assoc]
  · rw [sub_mul, one_mul, mul_sub, mul_one, Matrix.mul_assoc P A, hA, sub_self, sub_zero]
  · intro b
    rw [hPA, Matrix.sub_mulVec, Matrix.one_mulVec, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec]
  · intro b
    rw [Matrix.sub_mulVec, Matrix.one_mulVec, sub_eq_self]
    constructor
    · intro h
      calc
        A *ᵥ b = (A * (P * A)) *ᵥ b := by rw [hA]
        _ = 0 := by rw [← Matrix.mulVec_mulVec, h, Matrix.mulVec_zero]
    · intro h
      rw [← Matrix.mulVec_mulVec, h, Matrix.mulVec_zero]

end Pseudoinverse

section Projected

variable {K m n : Type*} [Field K] [StarRing K]
variable [Fintype m] [Fintype n] [DecidableEq n]

omit [StarRing K] [DecidableEq n] in
/-- A Schur core eigenvector lifts to an eigenvector of the original matrix. -/
theorem Structax.Spectral.eigenpairs_schur
    (A Q T : Matrix n n K) (h : A * Q = Q * T) (x : n → K) (e : K)
    (hx : T *ᵥ x = e • x) :
    A *ᵥ (Q *ᵥ x) = e • (Q *ᵥ x) := by
  rw [Matrix.mulVec_mulVec, h, ← Matrix.mulVec_mulVec, hx, Matrix.mulVec_smul]

omit [StarRing K] in
/-- The Lanczos residual for a Ritz pair is the last basis coupling times
the last Ritz coordinate. -/
theorem Structax.Spectral.lanczos_eigenpairs
    (A : Matrix m m K) (Q : Matrix m n K) (T : Matrix n n K)
    (r : m → K) (j : n) (x : n → K) (e : K)
    (hA : A * Q = Q * T + Matrix.of (fun i k ↦ if k = j then r i else 0))
    (hx : T *ᵥ x = e • x) :
    A *ᵥ (Q *ᵥ x) - e • (Q *ᵥ x) = x j • r := by
  rw [Matrix.mulVec_mulVec, hA, Matrix.add_mulVec, ← Matrix.mulVec_mulVec, hx,
    Matrix.mulVec_smul, add_sub_cancel_left]
  ext i
  simp [Matrix.mulVec, dotProduct, mul_comm]

/-- Rayleigh–Ritz on the locally optimal block trial space gives a residual
orthogonal to the full trial basis. -/
theorem Structax.Spectral.lobpcg_eigenpairs
    (A : Matrix m m K) (Q : Matrix m n K) (x : n → K) (e : K)
    (hQ : Qᴴ * Q = 1) (hx : (Qᴴ * A * Q) *ᵥ x = e • x) :
    Qᴴ *ᵥ (A *ᵥ (Q *ᵥ x) - e • (Q *ᵥ x)) = 0 := by
  rw [Matrix.mulVec_sub, Matrix.mulVec_smul]
  simp only [Matrix.mulVec_mulVec, ← Matrix.mul_assoc, hx, hQ, Matrix.one_mulVec, sub_self]

omit [StarRing K] [DecidableEq n] in
/-- In Arnoldi, the projected eigenpair residual is exactly the residual of
the basis relation applied to the projected eigenvector. -/
theorem Structax.Spectral.arnoldi_eigenpairs
    (A : Matrix m m K) (Q : Matrix m n K) (H : Matrix n n K)
    (x : n → K) (e : K) (hx : H *ᵥ x = e • x) :
    A *ᵥ (Q *ᵥ x) - e • (Q *ᵥ x) = (A * Q - Q * H) *ᵥ x := by
  rw [Matrix.sub_mulVec, ← Matrix.mulVec_mulVec x A Q, ← Matrix.mulVec_mulVec x Q H, hx, Matrix.mulVec_smul]

end Projected

/-- Similarity to a diagonal matrix gives exactly its diagonal spectrum,
including algebraic multiplicities through the characteristic polynomial. -/
theorem Structax.Spectral.eigvals_from_eigen {𝕜 n : Type*} [RCLike 𝕜]
    [Fintype n] [DecidableEq n] (X : Matrix n n 𝕜) (d : n → 𝕜) (hX : IsUnit X) :
    (X * Matrix.diagonal d * X⁻¹).charpoly = ∏ i, (Polynomial.X - Polynomial.C (d i)) := by
  rw [Matrix.charpoly_mul_comm, ← Matrix.mul_assoc,
    Matrix.nonsing_inv_mul X (X.isUnit_iff_isUnit_det.mp hX), Matrix.one_mul,
    Matrix.charpoly_diagonal]

/-- In a positive orthogonal spectral form, log determinant equals trace log.
The logarithmic quadrature of a projected matrix is its spectral measure
at the starting coordinate: squared eigenvector entries weight the logarithms. -/
theorem Structax.Spectral.logdet_slq {n : Type*} [Fintype n] [DecidableEq n]
    (Q : Matrix n n ℝ) (θ : n → ℝ) (j : n) (scale : ℝ)
    (hQ : Qᵀ * Q = 1) (hθ : ∀ i, 0 < θ i) :
    Real.log (Q * Matrix.diagonal θ * Qᵀ).det =
      (Q * Matrix.diagonal (Real.log ∘ θ) * Qᵀ).trace ∧
    scale * (Q * Matrix.diagonal (Real.log ∘ θ) * Qᵀ) j j =
      scale * ∑ i, Q j i ^ 2 * Real.log (θ i) := by
  constructor
  · have hd : (Q * Matrix.diagonal θ * Qᵀ).det = ∏ i, θ i := by
      rw [Matrix.det_mul_comm, ← Matrix.mul_assoc, hQ, Matrix.one_mul, Matrix.det_diagonal]
    rw [hd, Matrix.trace_mul_cycle, hQ, Matrix.one_mul, Matrix.trace_diagonal]
    exact Real.log_prod (fun i _ ↦ (hθ i).ne')
  · congr 1
    rw [Matrix.mul_apply]
    simp only [Matrix.mul_diagonal, Matrix.transpose_apply, Function.comp_apply]
    exact Finset.sum_congr rfl fun _ _ ↦ by ring

/-- A unitary eigen form has squared singular spectrum given by absolute eigenvalues squared. -/
theorem Structax.Spectral.svdvals_from_unitary_eigen {𝕜 n : Type*} [RCLike 𝕜]
    [Fintype n] [DecidableEq n] (U : Matrix n n 𝕜) (d : n → 𝕜)
    (hU : Uᴴ * U = 1) :
    ((U * Matrix.diagonal d * Uᴴ)ᴴ * (U * Matrix.diagonal d * Uᴴ)).charpoly =
      (Matrix.diagonal (fun i ↦ star (d i) * d i)).charpoly := by
  have h := Structax.Spectral.svals_isometric U (Matrix.diagonal d) U hU hU (le_refl _)
  simpa [Matrix.diagonal_conjTranspose, Matrix.diagonal_mul_diagonal] using h
