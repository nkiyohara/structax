module

public import Structax.Structured
public import Structax.PhiDeriv
public import Mathlib.Analysis.Normed.Algebra.Exponential
public import Mathlib.Analysis.Matrix.Normed
public import Mathlib.Analysis.Matrix.PosDef
public import Mathlib.Tactic.Ring
import Mathlib.Analysis.Calculus.Deriv.Prod

public section

open scoped Matrix Kronecker Matrix.Norms.Operator ComplexOrder

variable {R m n : Type*} [Field R] [StarRing R]
variable [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n]

/-- The adjoint cancels a square unitary on either side. -/
theorem Structax.AlgebraExtra.unitary_cancel (U : Matrix n n R) (hU : Uᴴ * U = 1) :
    U * Uᴴ = 1 ∧ Uᴴ * U = 1 :=
  ⟨mul_eq_one_comm.mp hU, hU⟩

/-- Unitary conjugation preserves products and scalar shifts. -/
theorem Structax.AlgebraExtra.unitary_shift (U A B : Matrix n n R)
    (hU : Uᴴ * U = 1) (w₁ w₂ : R) :
    (U * A * Uᴴ) * (U * B * Uᴴ) = U * (A * B) * Uᴴ ∧
    w₁ • (U * A * Uᴴ) + w₂ • (1 : Matrix n n R) =
      U * (w₁ • A + w₂ • (1 : Matrix n n R)) * Uᴴ := by
  constructor
  · calc
      _ = (U * A) * (Uᴴ * U) * B * Uᴴ := by simp only [Matrix.mul_assoc]
      _ = _ := by rw [hU, Matrix.mul_one, Matrix.mul_assoc U A B]
  · simp only [Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul,
      Matrix.mul_one, (Structax.AlgebraExtra.unitary_cancel U hU).1]

omit [DecidableEq m] in
/-- A common isometric basis transports sums and products. For a square
unitary basis, it also transports the inverse. -/
theorem Structax.AlgebraExtra.shared_basis (Q : Matrix m n R) (A B : Matrix n n R)
    (u v : R) (hQ : Qᴴ * Q = 1) :
    u • (Q * A * Qᴴ) + v • (Q * B * Qᴴ) = Q * (u • A + v • B) * Qᴴ ∧
    (Q * A * Qᴴ) * (Q * B * Qᴴ) = Q * (A * B) * Qᴴ ∧
    (∀ U : Matrix n n R, Uᴴ * U = 1 → (U * A * Uᴴ)⁻¹ = U * A⁻¹ * Uᴴ) := by
  refine ⟨?_, ?_, ?_⟩
  · simp only [Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul]
  · calc
      _ = (Q * A) * (Qᴴ * Q) * B * Qᴴ := by simp only [Matrix.mul_assoc]
      _ = _ := by rw [hQ, Matrix.mul_one, Matrix.mul_assoc Q A B]
  · intro U hU
    have hu : (Uᴴ)⁻¹ = U :=
      Matrix.inv_eq_left_inv (Structax.AlgebraExtra.unitary_cancel U hU).1
    have hv : U⁻¹ = Uᴴ := Matrix.inv_eq_left_inv hU
    rw [Matrix.mul_inv_rev, Matrix.mul_inv_rev, hu, hv, Matrix.mul_assoc]

private def kronLeft : Matrix m m ℂ →+* Matrix (m × n) (m × n) ℂ where
  toFun A := A ⊗ₖ (1 : Matrix n n ℂ)
  map_zero' := Matrix.zero_kronecker _
  map_one' := Matrix.one_kronecker_one
  map_add' A B := Matrix.add_kronecker A B _
  map_mul' A B := by rw [← Matrix.mul_kronecker_mul, Matrix.one_mul]

private def kronRight : Matrix n n ℂ →+* Matrix (m × n) (m × n) ℂ where
  toFun B := (1 : Matrix m m ℂ) ⊗ₖ B
  map_zero' := Matrix.kronecker_zero _
  map_one' := Matrix.one_kronecker_one
  map_add' A B := Matrix.kronecker_add _ A B
  map_mul' A B := by rw [← Matrix.mul_kronecker_mul, Matrix.one_mul]

private lemma continuous_kronLeft : Continuous (kronLeft (m := m) (n := n)) := by
  change Continuous (fun A : Matrix m m ℂ ↦ A ⊗ₖ (1 : Matrix n n ℂ))
  apply continuous_matrix
  intro i j
  change Continuous (fun A : Matrix m m ℂ ↦ A i.1 j.1 * (1 : Matrix n n ℂ) i.2 j.2)
  fun_prop

private lemma continuous_kronRight : Continuous (kronRight (m := m) (n := n)) := by
  change Continuous (fun B : Matrix n n ℂ ↦ (1 : Matrix m m ℂ) ⊗ₖ B)
  apply continuous_matrix
  intro i j
  change Continuous (fun B : Matrix n n ℂ ↦ (1 : Matrix m m ℂ) i.1 j.1 * B i.2 j.2)
  fun_prop

/-- The commuting Kronecker lifts exponentiate independently. -/
lemma Structax.AlgebraExtra.exp_kronecker_sum (A : Matrix m m ℂ) (B : Matrix n n ℂ) :
    NormedSpace.exp (A ⊗ₖ (1 : Matrix n n ℂ) + (1 : Matrix m m ℂ) ⊗ₖ B) =
      NormedSpace.exp A ⊗ₖ NormedSpace.exp B := by
  have h : Commute (kronLeft A) (kronRight B) := by
    change (A ⊗ₖ (1 : Matrix n n ℂ)) * ((1 : Matrix m m ℂ) ⊗ₖ B) =
      ((1 : Matrix m m ℂ) ⊗ₖ B) * (A ⊗ₖ (1 : Matrix n n ℂ))
    simp only [← Matrix.mul_kronecker_mul, Matrix.mul_one, Matrix.one_mul]
  change NormedSpace.exp (kronLeft A + kronRight B) = _
  calc
    _ = NormedSpace.exp (kronLeft A) * NormedSpace.exp (kronRight B) :=
      NormedSpace.exp_add_of_commute h
    _ = kronLeft (NormedSpace.exp A) * kronRight (NormedSpace.exp B) :=
      congrArg₂ (· * ·)
        (NormedSpace.map_exp (kronLeft (m := m) (n := n)) continuous_kronLeft A).symm
        (NormedSpace.map_exp (kronRight (m := m) (n := n)) continuous_kronRight B).symm
    _ = _ := by
      change (NormedSpace.exp A ⊗ₖ (1 : Matrix n n ℂ)) *
        ((1 : Matrix m m ℂ) ⊗ₖ NormedSpace.exp B) = _
      rw [← Matrix.mul_kronecker_mul, Matrix.mul_one, Matrix.one_mul]

/-- The phase cancels in the difference of two periodically picked coordinates. -/
theorem Structax.AlgebraExtra.subsample_circulant {α : Type*} (c : ℤ → α)
    (m d p i j : ℤ) (hd : 0 < d) :
    c (((d * i + p) - (d * j + p)) % (m * d)) = c (d * ((i - j) % m)) := by
  rw [show (d * i + p) - (d * j + p) = d * (i - j) by ring, mul_comm m d,
    Int.mul_emod_mul_of_pos _ _ hd]

/-- Fourier modes with different residues are orthogonal on the sampled lattice.
The phases and circulant eigenvalues in each residue group give an outer product. -/
theorem Structax.AlgebraExtra.periodic_fourier_blocks (m : ℕ) [NeZero m]
    {d : Type*} (v : ZMod m × d → ℂ) (i j : ZMod m × d) :
    (m : ℂ)⁻¹ * (∑ k : ZMod m,
      ZMod.stdAddChar ((i.1 - j.1) * k) * (v i * star (v j))) =
      if i.1 = j.1 then v i * star (v j) else 0 := by
  rw [← Finset.sum_mul, ← mul_assoc]
  have hm : (m : ℂ) ≠ 0 := by exact_mod_cast NeZero.ne m
  by_cases h : i.1 = j.1
  · simp [h, ZMod.card, hm]
  · have hz : ∑ k : ZMod m, ZMod.stdAddChar ((i.1 - j.1) * k) = 0 :=
      AddChar.sum_eq_zero_of_ne_one (ZMod.isPrimitive_stdAddChar m (sub_ne_zero.mpr h))
    simp [h, hz]

/-- Pushing a Gram update through its factor gives the inverse complement. -/
theorem Structax.AlgebraExtra.lowrank_inverse_complement
    {K : Type*} [RCLike K] (V : Matrix m n K) :
    1 - (1 + V * Vᴴ)⁻¹ = V * (1 + Vᴴ * V)⁻¹ * Vᴴ := by
  let A := 1 + V * Vᴴ
  let B := 1 + Vᴴ * V
  have hA : IsUnit A := (Matrix.PosDef.one.add_posSemidef
    (Matrix.posSemidef_self_mul_conjTranspose V)).isUnit
  have hB : IsUnit B := (Matrix.PosDef.one.add_posSemidef
    (Matrix.posSemidef_conjTranspose_mul_self V)).isUnit
  have hAd := A.isUnit_iff_isUnit_det.mp hA
  have hBd := B.isUnit_iff_isUnit_det.mp hB
  have hAV : A * V = V * B := by simp [A, B, Matrix.add_mul, Matrix.mul_add, Matrix.mul_assoc]
  have hpush : A⁻¹ * V = V * B⁻¹ := by
    calc
      _ = A⁻¹ * V * (B * B⁻¹) := by rw [Matrix.mul_nonsing_inv _ hBd, Matrix.mul_one]
      _ = A⁻¹ * (V * B) * B⁻¹ := by simp only [Matrix.mul_assoc]
      _ = V * B⁻¹ := by rw [← hAV, ← Matrix.mul_assoc A⁻¹, Matrix.nonsing_inv_mul _ hAd, Matrix.one_mul]
  change 1 - A⁻¹ = _
  calc
    1 - A⁻¹ = A⁻¹ * (A - 1) := by simp [mul_sub, Matrix.nonsing_inv_mul _ hAd]
    _ = (A⁻¹ * V) * Vᴴ := by simp [A, Matrix.mul_assoc]
    _ = _ := by rw [hpush]

namespace Structax.AlgebraExtra

open Structax (HasMatrixDerivAt)

omit [Fintype m] [DecidableEq m] [DecidableEq n] in
/-- Apply an entrywise differentiable matrix curve to a differentiable vector. -/
lemma apply_curve {K : Type*} [RCLike K] (A : ℝ → Matrix m n K) (b : ℝ → n → K)
    (D : Matrix m n K) (db : n → K) (t : ℝ)
    (hA : HasMatrixDerivAt A D t) (hb : ∀ j, HasDerivAt (fun u ↦ b u j) (db j) t) :
    ∀ i, HasDerivAt (fun u ↦ (A u *ᵥ b u) i) ((D *ᵥ b t + A t *ᵥ db) i) t := by
  intro i
  have hb' : HasMatrixDerivAt (fun u ↦ Matrix.replicateCol Unit (b u))
      (Matrix.replicateCol Unit db) t :=
    fun j _ ↦ hb j
  simpa only [← Matrix.replicateCol_mulVec, Matrix.add_apply, Matrix.replicateCol_apply,
    Pi.add_apply] using
    PhiDeriv.deriv_mul hA hb' i ()

/-- Taking the real part commutes with differentiation in a real direction. -/
lemma real_curve {K : Type*} [RCLike K] {f : ℝ → K} {df : K} {t : ℝ}
    (h : HasDerivAt f df t) : HasDerivAt (fun u ↦ RCLike.re (f u)) (RCLike.re df) t := by
  apply hasDerivAt_iff_tendsto_slope.mpr
  change Filter.Tendsto (slope ((RCLike.re : K → ℝ) ∘ f) t) _ _
  simpa only [RCLike.reCLM_apply] using
    ((RCLike.reCLM : K →L[ℝ] ℝ).hasFDerivAt.comp_hasDerivAt t h).tendsto_slope

omit [DecidableEq m] [DecidableEq n] in
/-- Entrywise differentiation implies differentiation in the matrix operator norm. -/
lemma matrix_hasDerivAt {K : Type*} [RCLike K] {A : ℝ → Matrix m n K}
    {D : Matrix m n K} {t : ℝ} (hA : HasMatrixDerivAt A D t) : HasDerivAt A D t := by
  have hpi : HasDerivAt (fun u : ℝ ↦ (A u : m → n → K)) (D : m → n → K) t :=
    hasDerivAt_pi.mpr fun i ↦ hasDerivAt_pi.mpr (hA i)
  exact hasDerivAt_iff_tendsto_slope.mpr hpi.tendsto_slope

omit [DecidableEq m] [DecidableEq n] in
/-- Differentiate individual entries by applying their continuous projections. -/
lemma matrix_entries_curve {K : Type*} [RCLike K] {A : ℝ → Matrix m n K}
    {D : Matrix m n K} {t : ℝ} (hA : HasDerivAt A D t) : HasMatrixDerivAt A D t := by
  intro i j
  let entry : Matrix m n K →L[ℝ] K :=
    ⟨Matrix.entryLinearMap ℝ K i j, continuous_id.matrix_elem i j⟩
  exact entry.hasFDerivAt.comp_hasDerivAt t hA

private lemma inverse_complement_curve {K : Type*} [RCLike K]
    (A : ℝ → Matrix m m K) (D : Matrix m m K) (t : ℝ)
    (hA : HasMatrixDerivAt A D t) (hunit : IsUnit (A t)) :
    HasMatrixDerivAt (fun u ↦ 1 - (A u)⁻¹) ((A t)⁻¹ * D * (A t)⁻¹) t := by
  obtain ⟨U, hU⟩ := hunit
  have hUder := hasFDerivAt_ringInverse (𝕜 := ℝ) U
  rw [hU] at hUder
  have hinv := matrix_entries_curve (hUder.comp_hasDerivAt t (matrix_hasDerivAt hA))
  have hu : (↑(U⁻¹) : Matrix m m K) = (A t)⁻¹ := by
    rw [← hU, Matrix.nonsing_inv_eq_ringInverse, Ring.inverse_unit]
  intro i j
  simpa only [Function.comp_apply, ← Matrix.nonsing_inv_eq_ringInverse, neg_apply,
    ContinuousLinearMap.mulLeftRight_apply, hu, neg_neg, Matrix.neg_apply, Matrix.sub_apply] using
    ((hinv i j).const_sub ((1 : Matrix m m K) i j))

omit [DecidableEq n] in
private lemma gram_complement_curve {K : Type*} [RCLike K]
    (V : ℝ → Matrix m n K) (dV : Matrix m n K) (t : ℝ)
    (hV : HasMatrixDerivAt V dV t) :
    let A := fun u ↦ 1 + V u * (V u)ᴴ
    let H := dV * (V t)ᴴ + V t * dVᴴ
    HasMatrixDerivAt (fun u ↦ 1 - (A u)⁻¹) ((A t)⁻¹ * H * (A t)⁻¹) t := by
  dsimp only
  apply inverse_complement_curve
  · intro i j
    exact (PhiDeriv.deriv_mul hV (fun a b ↦ (hV b a).star) i j).const_add
      ((1 : Matrix m m K) i j)
  · exact (Matrix.PosDef.one.add_posSemidef
      (Matrix.posSemidef_self_mul_conjTranspose (V t))).isUnit

omit [DecidableEq n] in
/-- The complement action holds the inverse fixed on either side of the Gram
direction. In reverse mode the left inverse acts by its adjoint on the seed. -/
theorem lowrank_complement_apply_differential {K : Type*} [RCLike K]
    (V : ℝ → Matrix m n K) (dV : Matrix m n K) (b : ℝ → m → K)
    (db bar : m → K) (t : ℝ) (hV : HasMatrixDerivAt V dV t)
    (hb : ∀ i, HasDerivAt (fun u ↦ b u i) (db i) t) :
    let A := fun u ↦ 1 + V u * (V u)ᴴ
    let C := fun u ↦ 1 - (A u)⁻¹
    let H := dV * (V t)ᴴ + V t * dVᴴ
    let x := (A t)⁻¹ *ᵥ b t
    let z := ((A t)⁻¹)ᴴ *ᵥ bar
    let δ := (A t)⁻¹ *ᵥ (H *ᵥ x) + C t *ᵥ db
    (∀ i, HasDerivAt (fun u ↦ (C u *ᵥ b u) i) (δ i) t) ∧
    RCLike.re (star bar ⬝ᵥ δ) =
      RCLike.re (star ((C t)ᴴ *ᵥ bar) ⬝ᵥ db) + RCLike.re (star z ⬝ᵥ (H *ᵥ x)) := by
  dsimp only
  constructor
  · simpa only [← Matrix.mulVec_mulVec] using
      apply_curve _ b _ db t (gram_complement_curve V dV t hV) hb
  · simp only [dotProduct_add, Matrix.star_mulVec, Matrix.dotProduct_mulVec,
      Matrix.conjTranspose_conjTranspose, map_add]
    exact add_comm _ _

omit [DecidableEq n] in
/-- A selected diagonal entry has the negative inverse variation. Its reverse
contraction sends the negative seed to the same selected inverse entries. -/
theorem lowrank_complement_diagonal_differential {K k : Type*} [RCLike K] [Fintype k]
    (V : ℝ → Matrix m n K) (dV : Matrix m n K) (t : ℝ) (hV : HasMatrixDerivAt V dV t)
    (row col : k → m) (bar : k → K) :
    let A := fun u ↦ 1 + V u * (V u)ᴴ
    let H := dV * (V t)ᴴ + V t * dVᴴ
    let D := (A t)⁻¹ * H * (A t)⁻¹
    (∀ i, HasDerivAt (fun u ↦ (1 - (A u)⁻¹) (row i) (col i)) (D (row i) (col i)) t) ∧
    HasDerivAt (fun u ↦ RCLike.re (∑ i, star (-bar i) * (A u)⁻¹ (row i) (col i)))
      (RCLike.re (∑ i, star (bar i) * D (row i) (col i))) t := by
  dsimp only
  have h := gram_complement_curve V dV t hV
  refine ⟨fun i ↦ h (row i) (col i), real_curve (HasDerivAt.fun_sum fun i _ ↦ ?_)⟩
  have hi := (h (row i) (col i)).const_sub ((1 : Matrix m m K) (row i) (col i))
  simpa only [Matrix.sub_apply, sub_sub_cancel, star_neg, neg_mul_neg] using
    hi.const_mul (star (-bar i))

end Structax.AlgebraExtra
