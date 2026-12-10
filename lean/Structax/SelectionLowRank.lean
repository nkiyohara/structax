module

public import Mathlib.Data.Matrix.ColumnRowPartitioned
public import Structax.Dense
public import Structax.Spectral
public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.CStarAlgebra.Matrix
public import Mathlib.LinearAlgebra.Matrix.Kronecker
public import Mathlib.LinearAlgebra.Matrix.Circulant
public import Structax.Toeplitz
public import Mathlib.Tactic

public section

open scoped Matrix


section Algebra
variable {R m n r s p q : Type*} [CommRing R]

/-- Selection is linear on each side, including scalar weights. -/
theorem Structax.SelectionLowRank.select_distributes [StarRing R] [Fintype m] [Fintype n]
    (L : Matrix p m R) (A B : Matrix m n R) (S : Matrix q n R) (u v : R) :
    L * (u • A + v • B) * Sᴴ = u • (L * A * Sᴴ) + v • (L * B * Sᴴ) := by
  simp [Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul]

/-- A selected low-rank product only selects the two outer factors. -/
theorem Structax.SelectionLowRank.select_lowrank [StarRing R] [Fintype m] [Fintype n]
    [Fintype r] [Fintype s] (L : Matrix p m R) (U : Matrix m r R) (C : Matrix r s R)
    (V : Matrix n s R) (S : Matrix q n R) :
    L * (U * C * Vᴴ) * Sᴴ = (L * U) * C * (S * V)ᴴ := by
  simp [Matrix.conjTranspose_mul, Matrix.mul_assoc]

/-- An injective principal selection has no off-diagonal collisions. -/
theorem Structax.SelectionLowRank.select_diagonal [DecidableEq m] [DecidableEq p]
    (d : m → R) (f : p → m) (hf : Function.Injective f) :
    (Matrix.diagonal d).submatrix f f = Matrix.diagonal (d ∘ f) := by
  ext i j
  by_cases h : i = j
  · subst j; simp
  · have hij : f i ≠ f j := fun e ↦ h (hf e)
    simp [Matrix.submatrix_apply, h, hij]

/-- Translating both indices preserves the diagonal offset of a stored slice. -/
theorem Structax.SelectionLowRank.slice_entries (start i j : ℤ) :
    (start + j) - (start + i) = j - i := by ring

/-- Thin QR factors move all non-isometric work into a small core. -/
theorem Structax.SelectionLowRank.thin_svd [StarRing R] [Fintype r] [Fintype s]
    [Fintype p] [Fintype q] (U : Matrix m r R) (V : Matrix n s R) (C : Matrix r s R)
    (Qu : Matrix m r R) (Qv : Matrix n s R) (Ru : Matrix r r R) (Rv : Matrix s s R)
    (X : Matrix r p R) (D : Matrix p q R) (Y : Matrix s q R)
    (hu : U = Qu * Ru) (hv : V = Qv * Rv) (hc : Ru * C * Rvᴴ = X * D * Yᴴ) :
    U * C * Vᴴ = (Qu * X) * D * (Qv * Y)ᴴ := by
  subst U; subst V
  simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc]
  have h := congrArg (fun M ↦ Qu * M * Qvᴴ) hc
  simpa only [Matrix.conjTranspose_mul, Matrix.mul_assoc] using h

/-- Horizontal and vertical concatenation multiply to the sum of their products. -/
theorem Structax.SelectionLowRank.concat_lowrank [Fintype r] [Fintype s]
    (U : Matrix m r R) (V : Matrix r n R) (X : Matrix m s R) (Y : Matrix s n R) :
    Matrix.fromCols U X * Matrix.fromRows V Y = U * V + X * Y := by
  exact Matrix.fromCols_mul_fromRows U X V Y

/-- A factored nonnegative diagonal gives the same Gram operator, including zero entries. -/
theorem Structax.SelectionLowRank.psd_diagonal [StarRing R] [Fintype n] [DecidableEq n]
    (B : Matrix m n R) (w t : n → R) (ht : ∀ i, t i * star (t i) = w i) :
    (B * Matrix.diagonal t) * (B * Matrix.diagonal t)ᴴ = B * Matrix.diagonal w * Bᴴ := by
  have h : Matrix.diagonal t * (Matrix.diagonal t)ᴴ = Matrix.diagonal w := by
    rw [Matrix.diagonal_conjTranspose, Matrix.diagonal_mul_diagonal]
    congr 1
    funext i
    exact ht i
  simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc]
  rw [← Matrix.mul_assoc (Matrix.diagonal t), h]

/-- The normal equation of a vertically stacked design has additive Gram and RHS terms. -/
theorem Structax.SelectionLowRank.ridge_normal [StarRing R] [Fintype m] [Fintype n] [Fintype r]
    (A : Matrix m n R) (D : Matrix r n R) (b : Matrix m p R) (c : Matrix r p R) :
    (Matrix.fromRows A D)ᴴ * Matrix.fromRows A D = Aᴴ * A + Dᴴ * D ∧
    (Matrix.fromRows A D)ᴴ * Matrix.fromRows b c = Aᴴ * b + Dᴴ * c := by
  simp [Matrix.conjTranspose_fromRows_eq_fromCols_conjTranspose, Matrix.fromCols_mul_fromRows]

/-- An invertible right scaling transports a normal-equation solution. Uniqueness
is supplied by the full-column-rank condition on the original design. -/
theorem Structax.SelectionLowRank.scaled_lstsq [StarRing R] [Fintype m] [Fintype n] [DecidableEq n]
    (A : Matrix m n R) (D E : Matrix n n R) (x : Matrix n p R) (b : Matrix m p R)
    (hDE : D * E = 1) (hx : Aᴴ * (A * x - b) = 0) :
    (A * D)ᴴ * ((A * D) * (E * x) - b) = 0 := by
  simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc]
  rw [← Matrix.mul_assoc D E, hDE, Matrix.one_mul, hx, Matrix.mul_zero]

/-- If a stacked root is QR, its Gram is RᴴR; no Gram is needed to compute R. -/
theorem Structax.SelectionLowRank.qr_root [StarRing R] [Fintype m] [Fintype r] [DecidableEq r]
    (S : Matrix m n R) (Q : Matrix m r R) (T : Matrix r n R)
    (hQ : Qᴴ * Q = 1) (hS : S = Q * T) :
    Sᴴ * S = Tᴴ * T := by
  subst S
  simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc]
  rw [← Matrix.mul_assoc Qᴴ Q, hQ, Matrix.one_mul]

/-- Reading a root returns a factor with the declared covariance. -/
theorem Structax.SelectionLowRank.root_read [StarRing R] [Fintype n]
    (A : Matrix m m R) (S : Matrix m n R) (h : A = S * Sᴴ) :
    S * Sᴴ = A := h.symm

/-- Zero-padding small Gram factors and compressing wide factors by the QR
of their adjoints both preserve the represented covariance. -/
theorem Structax.SelectionLowRank.stored_gram_root [StarRing R]
    [Fintype n] [Fintype s] [Fintype r] [DecidableEq r] (A : Matrix m n R) :
    (let S := Matrix.fromCols A (0 : Matrix m s R)
     S * Sᴴ = A * Aᴴ) ∧
    (∀ (Q : Matrix n r R) (T : Matrix r m R), Qᴴ * Q = 1 → Aᴴ = Q * T →
      Tᴴ * T = A * Aᴴ) := by
  constructor
  · simp [Matrix.conjTranspose_fromCols_eq_fromRows_conjTranspose,
      Matrix.fromCols_mul_fromRows]
  · intro Q T hQ hA
    simpa using (Structax.SelectionLowRank.qr_root Aᴴ Q T hQ hA).symm
end Algebra

namespace Structax.SelectionLowRank

section Norms
variable {m n r : Type*} [Fintype m] [Fintype n] [Fintype r]

/-- Frobenius norm is the Euclidean length of the entries. -/
noncomputable def frobenius (A : Matrix m n ℂ) : ℝ :=
  Real.sqrt (∑ i, ∑ j, Complex.normSq (A i j))

/-- Flattening the entries preserves the sum of squared magnitudes. -/
theorem frobenius_entries (A : Matrix m n ℂ) :
    frobenius A = Real.sqrt (∑ ij : m × n, ‖A ij.1 ij.2‖ ^ 2) := by
  simp only [frobenius, Fintype.sum_prod_type, Complex.sq_norm]

private theorem frobenius_grouped {ι : Type*} [Fintype ι] [DecidableEq ι]
    (slot : m × n → Option ι) (d : ι → ℂ) :
    frobenius (Matrix.of fun i j ↦ (slot (i, j)).elim 0 d) =
      Real.sqrt (∑ k : ι, (Real.sqrt (Finset.univ.filter fun ij ↦ slot ij = some k).card *
        ‖d k‖) ^ 2) := by
  classical
  rw [frobenius_entries]
  congr 1
  have h := Finset.sum_fiberwise (s := (Finset.univ : Finset (m × n))) slot
    (fun ij ↦ ‖(slot ij).elim 0 d‖ ^ 2)
  simp only [Matrix.of_apply]
  rw [← h, Fintype.sum_option]
  have hnone : (∑ ij ∈ Finset.univ.filter (fun ij ↦ slot ij = none),
      ‖(slot ij).elim 0 d‖ ^ 2) = 0 := by
    apply Finset.sum_eq_zero
    intro ij hij
    simp [(Finset.mem_filter.mp hij).2]
  rw [hnone, zero_add]
  apply Finset.sum_congr rfl
  intro k _
  rw [Finset.sum_congr rfl (fun ij hij ↦ show ‖(slot ij).elim 0 d‖ ^ 2 = ‖d k‖ ^ 2 by
    simp [(Finset.mem_filter.mp hij).2]),
    Finset.sum_const, nsmul_eq_mul, mul_pow, Real.sq_sqrt (Nat.cast_nonneg _)]

private theorem frobenius_circulant {G : Type*} [Fintype G] [AddGroup G] (c : G → ℂ) :
    frobenius (Matrix.circulant c) = Real.sqrt (Fintype.card G) * Real.sqrt (∑ k, ‖c k‖ ^ 2) := by
  unfold frobenius
  simp only [Matrix.circulant_apply, ← Complex.sq_norm]
  have h (i : G) : (∑ j, ‖c (i - j)‖ ^ 2) = ∑ k, ‖c k‖ ^ 2 := by
    exact Fintype.sum_equiv ((Equiv.neg G).trans (Equiv.addLeft i)) _ _
      (fun j ↦ by rw [sub_eq_add_neg]; rfl)
  simp only [h, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  rw [Real.sqrt_mul (Nat.cast_nonneg _)]

private def toeplitzOffsets (N : ℕ) :
    Fin N × Fin N ≃ (Σ d : Fin N, Fin (N - d.val)) ⊕
      (Σ d : Fin (N - 1), Fin (N - (d.val + 1))) where
  toFun ij :=
    if h : ij.2.val ≤ ij.1.val then
      .inl ⟨⟨ij.1.val - ij.2.val, by omega⟩, ⟨ij.2.val, by dsimp; omega⟩⟩
    else
      .inr ⟨⟨ij.2.val - ij.1.val - 1, by omega⟩, ⟨ij.1.val, by dsimp; omega⟩⟩
  invFun := Sum.elim
    (fun ⟨d, j⟩ ↦ (⟨j.val + d.val, by omega⟩, ⟨j.val, by omega⟩))
    (fun ⟨d, i⟩ ↦ (⟨i.val, by omega⟩, ⟨i.val + (d.val + 1), by omega⟩))
  left_inv := by
    rintro ⟨i, j⟩
    dsimp
    split <;> apply Prod.ext <;> apply Fin.ext <;> dsimp <;> omega
  right_inv := by
    rintro (⟨d, j⟩ | ⟨d, i⟩)
    · simp [show j.val ≤ j.val + d.val by omega]
      exact (Fin.heq_ext_iff (by omega)).mpr rfl
    · simp [show ¬ i.val + (d.val + 1) ≤ i.val by omega]
      exact (Fin.heq_ext_iff (by omega)).mpr rfl

private theorem frobenius_toeplitz (c : ℤ → ℂ) (N : ℕ) :
    frobenius (Structax.toeplitzMatrix c N) =
      Real.sqrt ((∑ d : Fin N, (Real.sqrt (N - d.val : ℕ) * ‖c d.val‖) ^ 2) +
        ∑ d : Fin (N - 1), (Real.sqrt (N - (d.val + 1) : ℕ) * ‖c (-((d.val : ℤ) + 1))‖) ^ 2) := by
  rw [frobenius_entries]
  congr 1
  let energy : ((Σ d : Fin N, Fin (N - d.val)) ⊕
      (Σ d : Fin (N - 1), Fin (N - (d.val + 1)))) → ℝ :=
    Sum.elim (fun p ↦ ‖c p.1.val‖ ^ 2) (fun p ↦ ‖c (-((p.1.val : ℤ) + 1))‖ ^ 2)
  calc
    _ = ∑ p, energy p := by
      apply Fintype.sum_equiv (toeplitzOffsets N)
      rintro ⟨i, j⟩
      simp only [toeplitzOffsets, Equiv.coe_fn_mk, Structax.toeplitzMatrix, Matrix.of_apply]
      split_ifs with h
      · dsimp [energy]
        rw [Int.ofNat_sub h]
      · dsimp [energy]
        congr 3
        omega
    _ = _ := by
      simp only [Fintype.sum_sum_type, Fintype.sum_sigma, energy, Sum.elim_inl, Sum.elim_inr,
        Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
        mul_pow, Real.sq_sqrt (Nat.cast_nonneg _)]

/-- Stored entries contribute once per occurrence. Unstored entries are zero,
and the periodic and nonperiodic diagonal multiplicities give the weighted lengths. -/
theorem frobenius_stored :
    (∀ {ι : Type*} [Fintype ι] [DecidableEq ι] (slot : m × n → Option ι) (d : ι → ℂ),
      frobenius (Matrix.of fun i j ↦ (slot (i, j)).elim 0 d) =
        Real.sqrt (∑ k : ι, (Real.sqrt (Finset.univ.filter fun ij ↦ slot ij = some k).card *
          ‖d k‖) ^ 2)) ∧
    (∀ {G : Type*} [Fintype G] [AddGroup G] (c : G → ℂ),
      frobenius (Matrix.circulant c) = Real.sqrt (Fintype.card G) * Real.sqrt (∑ k, ‖c k‖ ^ 2)) ∧
    (∀ (c : ℤ → ℂ) (N : ℕ), frobenius (Structax.toeplitzMatrix c N) =
      Real.sqrt ((∑ d : Fin N, (Real.sqrt (N - d.val : ℕ) * ‖c d.val‖) ^ 2) +
        ∑ d : Fin (N - 1), (Real.sqrt (N - (d.val + 1) : ℕ) * ‖c (-((d.val : ℤ) + 1))‖) ^ 2)) := by
  classical
  exact ⟨frobenius_grouped, frobenius_circulant, frobenius_toeplitz⟩

/-- Absolute scalar weights scale the Frobenius norm. -/
theorem frobenius_scale (A : Matrix m n ℂ) (s : ℂ) :
    frobenius (s • A) = ‖s‖ * frobenius A := by
  simp only [frobenius, Matrix.smul_apply, smul_eq_mul, Complex.normSq_mul, ← Finset.mul_sum]
  rw [Real.sqrt_mul (Complex.normSq_nonneg s), Complex.normSq_eq_norm_sq, Real.sqrt_sq (norm_nonneg s)]

private theorem frobenius_sq (A : Matrix m n ℂ) :
    frobenius A ^ 2 = ∑ i, ∑ j, Complex.normSq (A i j) :=
  Real.sq_sqrt (Finset.sum_nonneg fun i _ ↦ Finset.sum_nonneg fun j _ ↦ Complex.normSq_nonneg (A i j))

/-- Disjoint rectangular blocks contribute their squared Frobenius norms independently.
A block diagonal is obtained by setting the other blocks to zero. -/
theorem frobenius_blocks {p q : Type*} [Fintype p] [Fintype q]
    {rows : p → Type*} {cols : q → Type*} [∀ i, Fintype (rows i)] [∀ j, Fintype (cols j)]
    (A : ∀ i j, Matrix (rows i) (cols j) ℂ) :
    frobenius (Matrix.of fun i : (Σ i, rows i) ↦ fun j : (Σ j, cols j) ↦ A i.1 j.1 i.2 j.2) =
      Real.sqrt (∑ i, ∑ j, frobenius (A i j) ^ 2) := by
  simp only [frobenius_sq]
  simp only [frobenius, Fintype.sum_sigma, Matrix.of_apply]
  congr 1
  exact Finset.sum_congr rfl fun i _ ↦ Finset.sum_comm

private theorem frobenius_adjoint (A : Matrix m n ℂ) : frobenius Aᴴ = frobenius A := by
  simp only [frobenius, Matrix.conjTranspose_apply, Complex.star_def, Complex.normSq_conj]
  rw [Finset.sum_comm]

private theorem frobenius_gram (A : Matrix m n ℂ) :
    frobenius A = Real.sqrt (Aᴴ * A).trace.re := by
  simp only [frobenius, Matrix.trace, Complex.re_sum, Matrix.diag_apply, Matrix.mul_apply,
    Matrix.conjTranspose_apply, Complex.star_def, Complex.conj_mul', ← Complex.ofReal_pow,
    Complex.ofReal_re, Complex.sq_norm]
  rw [Finset.sum_comm]

private theorem frobenius_isometric_left [DecidableEq r] (U : Matrix m r ℂ)
    (C : Matrix r n ℂ) (hU : Uᴴ * U = 1) : frobenius (U * C) = frobenius C := by
  rw [frobenius_gram, frobenius_gram, qr_root (U * C) U C hU rfl]

/-- A column isometry has squared Frobenius norm equal to its number of columns.
A selection has one unit entry per row, including when indices repeat. -/
theorem frobenius_isometry [DecidableEq r] [DecidableEq n] :
    (∀ Q : Matrix m r ℂ, Qᴴ * Q = 1 → frobenius Q = Real.sqrt (Fintype.card r)) ∧
    (∀ f : m → n, frobenius (Matrix.of fun i j ↦ if j = f i then 1 else 0) =
      Real.sqrt (Fintype.card m)) ∧
    frobenius (0 : Matrix m n ℂ) = 0 := by
  refine ⟨?_, ?_, by simp [frobenius]⟩
  · intro Q hQ
    simp [frobenius_gram, hQ, Matrix.trace]
  · intro f
    simp [frobenius, apply_ite Complex.normSq]

private theorem frobenius_diagonal [DecidableEq r] (d : r → ℂ) :
    frobenius (Matrix.diagonal d) = Real.sqrt (∑ i, ‖d i‖ ^ 2) := by
  simp [frobenius, Matrix.diagonal, apply_ite Complex.normSq, Complex.sq_norm]

end Norms

section SpectralNorm
open scoped Matrix.Norms.L2Operator

variable {𝕜 m n r : Type*} [RCLike 𝕜] [Fintype m] [Fintype n] [Fintype r]

private theorem spectral_isometric_left [DecidableEq r] [DecidableEq n] (U : Matrix m r 𝕜)
    (C : Matrix r n 𝕜) (hU : Uᴴ * U = 1) : ‖U * C‖ = ‖C‖ := by
  have h := congrArg norm (qr_root (U * C) U C hU rfl)
  rw [Matrix.l2_opNorm_conjTranspose_mul_self, Matrix.l2_opNorm_conjTranspose_mul_self] at h
  nlinarith [norm_nonneg (U * C), norm_nonneg C]

/-- Thin orthonormal bases preserve both norms. The diagonal contributes the
Euclidean length and the largest magnitude, respectively, including empty cores. -/
theorem frobenius_singular [DecidableEq m] [DecidableEq n] [DecidableEq r]
    (U : Matrix m r ℂ) (V : Matrix n r ℂ) (d : r → ℂ) (hU : Uᴴ * U = 1) (hV : Vᴴ * V = 1) :
    frobenius (U * Matrix.diagonal d * Vᴴ) = Real.sqrt (∑ i, ‖d i‖ ^ 2) ∧
    ‖U * Matrix.diagonal d * Vᴴ‖ = ↑(Finset.univ.sup fun i ↦ ‖d i‖₊) := by
  rw [Matrix.mul_assoc]
  constructor
  · rw [frobenius_isometric_left U _ hU, ← frobenius_adjoint (Matrix.diagonal d * Vᴴ),
      Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose,
      frobenius_isometric_left V _ hV, frobenius_adjoint, frobenius_diagonal]
  · rw [spectral_isometric_left U _ hU, ← Matrix.l2_opNorm_conjTranspose (Matrix.diagonal d * Vᴴ),
      Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose,
      spectral_isometric_left V _ hV, Matrix.l2_opNorm_conjTranspose, Matrix.l2_opNorm_diagonal]
    rfl

/-- The induced Euclidean norm is the leading singular value, with zero for an empty matrix. -/
theorem spectral_leading [DecidableEq m] [DecidableEq n] (A : Matrix m n 𝕜) :
    ‖A‖ = A.toEuclideanLin.singularValues 0 ∧ (IsEmpty m ∨ IsEmpty n → ‖A‖ = 0) := by
  have empty_domain (h : IsEmpty n) : A = 0 := by
    let := h
    ext i j
    exact isEmptyElim j
  have empty_range (h : IsEmpty m) : A = 0 := by
    let := h
    ext i j
    exact isEmptyElim i
  refine ⟨?_, fun h ↦ by rw [h.elim empty_range empty_domain, norm_zero]⟩
  cases isEmpty_or_nonempty n with
  | inl hn => simp [empty_domain hn]
  | inr hn =>
    let H := Matrix.isHermitian_conjTranspose_mul_self A
    let e : Fin (Fintype.card n) ≃ n := Fintype.equivOfCardEq (Fintype.card_fin (Fintype.card n))
    let top : Fin (Fintype.card n) := ⟨0, Fintype.card_pos_iff.mpr hn⟩
    let d : n → 𝕜 := RCLike.ofReal ∘ H.eigenvalues
    have hd (i : n) : ‖d i‖ = A.toEuclideanLin.singularValues (e.symm i : ℕ) ^ 2 := by
      change ‖(RCLike.ofReal (H.eigenvalues₀ (e.symm i)) : 𝕜)‖ = _
      rw [(Structax.Spectral.eigvals_gram A).1 (e.symm i), RCLike.norm_ofReal, abs_of_nonneg (sq_nonneg _)]
    have hGram : ‖Aᴴ * A‖ = ‖d‖ := by
      conv_lhs => rw [H.spectral_theorem, Unitary.conjStarAlgAut_apply, ← Unitary.coe_star]
      simp only [d, CStarRing.norm_mul_coe_unitary,
        CStarRing.norm_coe_unitary_mul, Matrix.l2_opNorm_diagonal]
    have hTop : ‖d‖ = A.toEuclideanLin.singularValues 0 ^ 2 := by
      apply le_antisymm
      · refine (pi_norm_le_iff_of_nonneg (sq_nonneg _)).mpr fun i ↦ ?_
        rw [hd]
        exact pow_le_pow_left₀ (A.toEuclideanLin.singularValues_nonneg _)
          (A.toEuclideanLin.singularValues_antitone (Nat.zero_le _)) 2
      · simpa [hd, top] using norm_le_pi_norm d (e top)
    rw [hTop, Matrix.l2_opNorm_conjTranspose_mul_self] at hGram
    nlinarith [norm_nonneg A, A.toEuclideanLin.singularValues_nonneg 0]

end SpectralNorm

end Structax.SelectionLowRank

/-- The Frobenius norm of a complex Kronecker product is the product of the norms. -/
theorem Structax.SelectionLowRank.frobenius_kron {m n p q : Type*}
    [Fintype m] [Fintype n] [Fintype p] [Fintype q]
    (A : Matrix m n ℂ) (B : Matrix p q ℂ) :
    Structax.SelectionLowRank.frobenius (Matrix.kronecker A B) =
      Structax.SelectionLowRank.frobenius A * Structax.SelectionLowRank.frobenius B := by
  unfold Structax.SelectionLowRank.frobenius
  have h : (∑ i : m × p, ∑ j : n × q, Complex.normSq ((Matrix.kronecker A B) i j)) =
      (∑ i, ∑ j, Complex.normSq (A i j)) * ∑ i, ∑ j, Complex.normSq (B i j) := by
    simp only [Fintype.sum_prod_type, Matrix.kronecker, Matrix.kroneckerMap_apply,
      Complex.normSq_mul, Finset.sum_mul_sum]
  rw [h, Real.sqrt_mul (Finset.sum_nonneg fun i _ ↦
    Finset.sum_nonneg fun j _ ↦ Complex.normSq_nonneg (A i j))]

/-- At positive Frobenius norm, the directional derivative is the real trace
pairing divided by the norm. -/
theorem Structax.SelectionLowRank.frobenius_differential {m n : Type*} [Fintype m] [Fintype n]
    (A D : Matrix m n ℂ) (hA : 0 < frobenius A) :
    HasDerivAt (fun t : ℝ ↦ frobenius (A + t • D))
      ((Aᴴ * D).trace.re / frobenius A) 0 := by
  let energy (t : ℝ) := ∑ i, ∑ j, Complex.normSq ((A + t • D) i j)
  have entry (a d : ℂ) : HasDerivAt (fun t : ℝ ↦ Complex.normSq (a + t • d))
      (2 * (star a * d).re) 0 := by
    have hr : HasDerivAt (fun t : ℝ ↦ a.re + t * d.re) d.re 0 := by
      simpa using (HasDerivAt.const_add a.re ((hasDerivAt_id' (0 : ℝ)).mul_const d.re))
    have hi : HasDerivAt (fun t : ℝ ↦ a.im + t * d.im) d.im 0 := by
      simpa using (HasDerivAt.const_add a.im ((hasDerivAt_id' (0 : ℝ)).mul_const d.im))
    have hfun : (fun t : ℝ ↦ Complex.normSq (a + t • d)) =
        fun t ↦ (a.re + t * d.re) ^ 2 + (a.im + t * d.im) ^ 2 := by
      funext t
      simp [Complex.normSq_apply, Algebra.smul_def, Complex.mul_re, Complex.mul_im, pow_two]
    rw [hfun]
    apply HasDerivAt.congr_deriv (HasDerivAt.add (hr.pow 2) (hi.pow 2))
    simp [Complex.mul_re]
    ring
  have htrace : (Aᴴ * D).trace.re = ∑ i, ∑ j, (star (A i j) * D i j).re := by
    simp only [Matrix.trace, Complex.re_sum, Matrix.diag_apply, Matrix.mul_apply,
      Matrix.conjTranspose_apply]
    rw [Finset.sum_comm]
  have hd : HasDerivAt energy (2 * (Aᴴ * D).trace.re) 0 := by
    rw [htrace]
    simp only [Finset.mul_sum]
    refine HasDerivAt.fun_sum fun i _ ↦ HasDerivAt.fun_sum fun j _ ↦ ?_
    simpa only [Matrix.add_apply, Matrix.smul_apply] using entry (A i j) (D i j)
  have hzero : Real.sqrt (energy 0) = frobenius A := by simp [energy, frobenius]
  have he : energy 0 ≠ 0 := by
    intro h
    rw [h, Real.sqrt_zero] at hzero
    exact hA.ne hzero
  have h := hd.sqrt he
  rw [hzero] at h
  apply h.congr_deriv
  ring

/-- The linear term in a varied covariance factor is dS Sᴴ + S dSᴴ. -/
theorem Structax.SelectionLowRank.root_differential {m n : Type*} [Fintype n]
    (S dS : Matrix m n ℂ) :
    (S + dS) * (S + dS)ᴴ = S * Sᴴ + (dS * Sᴴ + S * dSᴴ) + dS * dSᴴ := by
  simp only [Matrix.conjTranspose_add, Matrix.add_mul, Matrix.mul_add]
  abel
