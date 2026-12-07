module

public import Mathlib.Analysis.RCLike.Basic
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Data.Fin.Rev
public import Mathlib.LinearAlgebra.Matrix.Hermitian
public import Mathlib.LinearAlgebra.Matrix.SchurComplement

public section

/-! # Toeplitz prediction, inverse and determinant -/

open scoped Matrix

/-- A Toeplitz matrix indexed by the signed offset from a column to a row. -/
@[expose] def Structax.toeplitzMatrix {R : Type*} (c : ℤ → R) (n : ℕ) :
    Matrix (Fin n) (Fin n) R :=
  Matrix.of fun i j ↦ c ((i.val : ℤ) - j.val)

open Structax (toeplitzMatrix)

private lemma toeplitz_reverse_action {𝕜 : Type*} [RCLike 𝕜] (c : ℤ → 𝕜)
    (h : ∀ j, c (-j) = star (c j)) {n : ℕ} (p : Fin n → 𝕜) (i : Fin n) :
    (toeplitzMatrix c n *ᵥ fun j ↦ star (p j.rev)) i =
      star ((toeplitzMatrix c n *ᵥ p) i.rev) := by
  simp only [Matrix.mulVec, dotProduct, star_sum, star_mul, toeplitzMatrix, Matrix.of_apply]
  refine Fintype.sum_equiv Fin.revPerm _ _ fun j ↦ ?_
  change c ((i.val : ℤ) - j.val) * star (p j.rev) =
    star (p j.rev) * star (c ((i.rev.val : ℤ) - j.rev.val))
  have hr : (i.val : ℤ) - j.val = -((i.rev.val : ℤ) - j.rev.val) := by
    simp only [Fin.val_rev]
    omega
  rw [hr, h, mul_comm]

/-- Levinson–Durbin extends the normalized prediction by adding a reflected
copy to the zero-padded prediction. The updated variance is
`δ (1 - γ γᴴ)` and the reflected prediction gives the scaled last inverse column. -/
theorem Structax.Structured.levinson {𝕜 : Type*} [RCLike 𝕜]
    (c : ℤ → 𝕜) (h : ∀ j, c (-j) = star (c j)) {n : ℕ} (p : Fin (n + 1) → 𝕜)
    (δ : ℝ) (hδ : δ ≠ 0) (hfirst : p 0 = 1)
    (hp : toeplitzMatrix c (n + 1) *ᵥ p = (δ : 𝕜) • Pi.single 0 1) :
    let T := toeplitzMatrix c (n + 2)
    let p₀ : Fin (n + 2) → 𝕜 := Fin.snoc p 0
    let p₁ : Fin (n + 2) → 𝕜 := fun i ↦ star (p₀ i.rev)
    let γ := -(T *ᵥ p₀) (Fin.last (n + 1)) / (δ : 𝕜)
    let p' := p₀ + γ • p₁
    let δ' := (δ : 𝕜) * (1 - γ * star γ)
    p' 0 = 1 ∧ T *ᵥ p' = δ' • Pi.single 0 1 ∧
      (IsUnit T → (fun i ↦ star (p' i.rev)) =
        δ' • (T⁻¹ *ᵥ Pi.single (Fin.last (n + 1)) 1)) := by
  dsimp only
  let T := toeplitzMatrix c (n + 2)
  let p₀ : Fin (n + 2) → 𝕜 := Fin.snoc p 0
  let p₁ : Fin (n + 2) → 𝕜 := fun i ↦ star (p₀ i.rev)
  let η := (T *ᵥ p₀) (Fin.last (n + 1))
  let γ := -η / (δ : 𝕜)
  let δ' := (δ : 𝕜) * (1 - γ * star γ)
  let e₀ : Fin (n + 2) → 𝕜 := Pi.single 0 1
  let e₁ : Fin (n + 2) → 𝕜 := Pi.single (Fin.last (n + 1)) 1
  have hlast : Fin.last (n + 1) ≠ 0 := by
    intro he
    have := congrArg Fin.val he
    simp at this
  have hx : T *ᵥ p₀ = (δ : 𝕜) • e₀ + η • e₁ := by
    funext i
    refine Fin.lastCases ?_ (fun j ↦ ?_) i
    · simp [η, e₀, e₁, Pi.smul_apply, hlast]
    · have hrow : (T *ᵥ p₀) j.castSucc = (toeplitzMatrix c (n + 1) *ᵥ p) j := by
        simp [T, p₀, Matrix.mulVec, dotProduct, Fin.sum_univ_castSucc, toeplitzMatrix]
      rw [hrow, hp]
      simp [e₀, e₁, Pi.single_apply, Pi.smul_apply, Fin.castSucc_ne_last,
        RCLike.real_smul_eq_coe_mul]
  have hy : T *ᵥ p₁ = star η • e₀ + (δ : 𝕜) • e₁ := by
    funext i
    change (T *ᵥ fun j ↦ star (p₀ j.rev)) i = _
    rw [toeplitz_reverse_action c h, hx]
    simp only [e₀, e₁, Pi.add_apply, Pi.smul_apply, smul_eq_mul, Pi.single_apply,
      star_add, star_mul, RCLike.star_def, RCLike.conj_ofReal,
      Fin.rev_eq_iff]
    simp only [Fin.rev_last, Fin.rev_zero]
    by_cases h₀ : i = 0
    · simp [h₀, Ne.symm hlast]
    · by_cases h₁ : i = Fin.last (n + 1)
      · simp [h₁]
      · simp [h₀, h₁]
  have hγ : γ * (δ : 𝕜) = -η := div_mul_cancel₀ _ (by exact_mod_cast hδ)
  have hγ' : (δ : 𝕜) * star γ = -star η := by
    simpa only [star_mul, star_neg, RCLike.star_def, RCLike.conj_ofReal] using congrArg star hγ
  have hδ' : δ' = (δ : 𝕜) + γ * star η := by
    dsimp only [δ']
    rw [mul_sub, mul_one, mul_left_comm _ γ, hγ', mul_neg, sub_neg_eq_add]
  have hstep : T *ᵥ (p₀ + γ • p₁) = δ' • e₀ := by
    rw [Matrix.mulVec_add, Matrix.mulVec_smul, hx, hy, smul_add, smul_smul, smul_smul,
      hδ', add_smul, hγ, neg_smul]
    abel
  refine ⟨?_, hstep, ?_⟩
  · change (p₀ + γ • p₁) 0 = 1
    simp [p₀, p₁, Pi.smul_apply, hfirst]
  · intro hT
    have hdstar : star δ' = δ' := by
      dsimp only [δ']
      rw [star_mul, star_sub, star_one, star_mul, star_star, RCLike.star_def, RCLike.conj_ofReal,
        mul_comm]
    have he : T *ᵥ (fun i ↦ star ((p₀ + γ • p₁) i.rev)) = δ' • e₁ := by
      funext i
      rw [toeplitz_reverse_action c h, hstep]
      by_cases hi : i = Fin.last (n + 1)
      · simpa [e₀, e₁, Pi.smul_apply, Pi.single_apply, Fin.rev_eq_iff, hi] using hdstar
      · simp [e₀, e₁, Pi.smul_apply, Fin.rev_eq_iff, hi]
    apply Matrix.mulVec_injective_of_isUnit hT
    rw [he, Matrix.mulVec_smul, Matrix.mulVec_mulVec,
      Matrix.mul_nonsing_inv T (T.isUnit_iff_isUnit_det.mp hT), Matrix.one_mulVec]

/-- Each Toeplitz prediction variance is the scalar Schur complement of the
previous leading block. Their product is the determinant. -/
theorem Structax.Structured.toeplitz_logdet {𝕜 : Type*} [RCLike 𝕜]
    (c : ℤ → 𝕜) (h : ∀ j, c (-j) = star (c j)) (n : ℕ) (δ : ℕ → ℝ)
    (hT : ∀ k < n, IsUnit (toeplitzMatrix c k))
    (hδ : ∀ k < n, 0 < δ k)
    (hvariance : ∀ k < n,
      let v : Matrix (Fin k) (Fin 1) 𝕜 := Matrix.of fun i _ ↦ c ((i.val : ℤ) - k)
      c 0 - (vᴴ * (toeplitzMatrix c k)⁻¹ * v) 0 0 = (δ k : 𝕜)) :
    (toeplitzMatrix c n).det = (↑(∏ k ∈ Finset.range n, δ k) : 𝕜) ∧
    Real.log (RCLike.re (toeplitzMatrix c n).det) =
      ∑ k ∈ Finset.range n, Real.log (δ k) := by
  have step (k : ℕ) (hk : k < n) :
      (toeplitzMatrix c (k + 1)).det = (toeplitzMatrix c k).det * (δ k : 𝕜) := by
    let T := toeplitzMatrix c k
    let v : Matrix (Fin k) (Fin 1) 𝕜 := Matrix.of fun i _ ↦ c ((i.val : ℤ) - k)
    let a : Matrix (Fin 1) (Fin 1) 𝕜 := Matrix.of fun _ _ ↦ c 0
    have hb : (toeplitzMatrix c (k + 1)).submatrix finSumFinEquiv finSumFinEquiv =
        Matrix.fromBlocks T v vᴴ a := by
      ext i j
      cases i with
      | inl i =>
        cases j with
        | inl j => rfl
        | inr j =>
          have hj : j = 0 := Subsingleton.elim _ _
          subst j
          rfl
      | inr i =>
        have hi : i = 0 := Subsingleton.elim _ _
        subst i
        cases j with
        | inl j =>
          change c ((k : ℤ) - j.val) = star (c ((j.val : ℤ) - k))
          rw [← h, neg_sub]
        | inr j =>
          have hj : j = 0 := Subsingleton.elim _ _
          subst j
          change c ((k : ℤ) - k) = c 0
          rw [sub_self]
    have : Invertible T := (hT k hk).nonempty_invertible.some
    rw [← Matrix.det_submatrix_equiv_self (finSumFinEquiv : Fin k ⊕ Fin 1 ≃ Fin (k + 1)),
      hb, Matrix.det_fromBlocks₁₁, Matrix.invOf_eq_nonsing_inv, Matrix.det_fin_one]
    exact congrArg (T.det * ·) (hvariance k hk)
  have hprod (k : ℕ) (hk : k ≤ n) :
      (toeplitzMatrix c k).det = (↑(∏ j ∈ Finset.range k, δ j) : 𝕜) := by
    induction k with
    | zero => simp
    | succ k ih =>
      rw [step k (by omega), ih (by omega), Finset.prod_range_succ, RCLike.ofReal_mul]
  rw [hprod n le_rfl, RCLike.ofReal_re]
  exact ⟨rfl, Real.log_prod (fun k hk ↦ (hδ k (Finset.mem_range.mp hk)).ne')⟩

/-- A lower triangular Toeplitz matrix specified by its first column. -/
@[expose] def Structax.lowerToeplitz {R : Type*} [Zero R] {n : ℕ} (p : Fin n → R) :
    Matrix (Fin n) (Fin n) R :=
  Matrix.of fun i j ↦ if j ≤ i then p ⟨i.val - j.val, Nat.lt_of_le_of_lt (Nat.sub_le ..) i.isLt⟩ else 0

open Structax (lowerToeplitz)

private lemma deleted_inverse {R : Type*} [Field R] {n : ℕ}
    (T X : Matrix (Fin (n + 1)) (Fin (n + 1)) R) (hTX : T * X = 1)
    (e : Fin (n + 1)) (f : Fin n → Fin (n + 1)) (hf : Function.Injective f)
    (he : ∀ i, f i ≠ e) (hx : X e e ≠ 0)
    (hsum : ∀ g : Fin (n + 1) → R, ∑ i, g i = g e + ∑ i, g (f i)) :
    (T.submatrix f f)⁻¹ =
      Matrix.of fun i j ↦ X (f i) (f j) - X (f i) e / X e e * X e (f j) := by
  apply Matrix.inv_eq_right_inv
  ext i j
  have hc : (∑ k : Fin n, T (f i) (f k) * X (f k) e) = -(T (f i) e * X e e) := by
    have h := congrFun (congrFun hTX (f i)) e
    rw [Matrix.mul_apply, hsum, Matrix.one_apply_ne (he i)] at h
    exact eq_neg_of_add_eq_zero_right h
  have hr := congrFun (congrFun hTX (f i)) (f j)
  rw [Matrix.mul_apply, hsum] at hr
  simp only [Matrix.one_apply, hf.eq_iff] at hr
  rw [Matrix.mul_apply, Matrix.one_apply]
  simp only [Matrix.submatrix_apply, Matrix.of_apply, mul_sub, Finset.sum_sub_distrib]
  simp_rw [div_eq_mul_inv, ← mul_assoc]
  rw [← Finset.sum_mul, ← Finset.sum_mul, hc, ← hr]
  field_simp
  ring

private lemma lower_first_col {R : Type*} [Zero R] {n : ℕ} (p : Fin (n + 1) → R) (i : Fin (n + 1)) :
    lowerToeplitz p i 0 = p i := by simp [lowerToeplitz]

private lemma lower_first_row_offdiag {R : Type*} [Zero R] {n : ℕ}
    (p : Fin (n + 1) → R) (i : Fin n) : lowerToeplitz p 0 i.succ = 0 := by
  simp [lowerToeplitz, not_le.mpr (Fin.succ_pos _)]

private lemma lower_gram_first_col {R : Type*} [Semiring R] [StarRing R] {n : ℕ}
    (p : Fin (n + 1) → R) (i : Fin (n + 1)) :
    (lowerToeplitz p * (lowerToeplitz p)ᴴ) i 0 = p i * star (p 0) := by
  rw [Matrix.mul_apply, Fin.sum_univ_succ]
  simp only [Matrix.conjTranspose_apply, lower_first_col, lower_first_row_offdiag,
    star_zero, mul_zero, Finset.sum_const_zero, add_zero]

private lemma lower_gram_succ {R : Type*} [Semiring R] [StarRing R] {n : ℕ}
    (p : Fin (n + 1) → R) (i j : Fin n) :
    (lowerToeplitz p * (lowerToeplitz p)ᴴ) i.succ j.succ =
      (lowerToeplitz p * (lowerToeplitz p)ᴴ) i.castSucc j.castSucc +
        p i.succ * star (p j.succ) := by
  have hshift (a b : Fin n) : lowerToeplitz p a.succ b.succ = lowerToeplitz p a.castSucc b.castSucc := by
    have hle : b.succ ≤ a.succ ↔ b.castSucc ≤ a.castSucc := by
      change b.val + 1 ≤ a.val + 1 ↔ b.val ≤ a.val
      omega
    simp [lowerToeplitz, hle, Nat.add_sub_add_right]
  have hlast (a : Fin n) : lowerToeplitz p a.castSucc (Fin.last n) = 0 := by
    have hle : ¬Fin.last n ≤ a.castSucc := Nat.not_le.mpr a.isLt
    simp [lowerToeplitz, hle]
  rw [Matrix.mul_apply, Fin.sum_univ_succ, Matrix.mul_apply, Fin.sum_univ_castSucc]
  simp only [Matrix.conjTranspose_apply, lower_first_col, hshift, hlast, zero_mul, add_comm,
    zero_add]

/-- The Gohberg–Semencul identity reconstructs the inverse from the normalized
first prediction column and its shifted, conjugate reversal. -/
theorem Structax.Structured.gohberg_semencul {𝕜 : Type*} [RCLike 𝕜] {n : ℕ}
    (c : ℤ → 𝕜) (hc : ∀ j, c (-j) = star (c j)) (p : Fin (n + 1) → 𝕜)
    (δ : ℝ) (hδ : δ ≠ 0) (hT : IsUnit (toeplitzMatrix c (n + 1)))
    (hfirst : p 0 = 1) (hp : toeplitzMatrix c (n + 1) *ᵥ p = (δ : 𝕜) • Pi.single 0 1) :
    let q : Fin (n + 1) → 𝕜 := Fin.cons 0 fun i ↦ star (p i.castSucc.rev)
    let L := lowerToeplitz p
    let M := lowerToeplitz q
    (toeplitzMatrix c (n + 1))⁻¹ = (δ : 𝕜)⁻¹ • (L * Lᴴ - M * Mᴴ) := by
  dsimp only
  let T := toeplitzMatrix c (n + 1)
  let X := T⁻¹
  let v : Fin (n + 1) → 𝕜 := fun i ↦ star (p i.rev)
  let q : Fin (n + 1) → 𝕜 := Fin.cons 0 fun i ↦ v i.castSucc
  let l := Fin.last n
  let d : 𝕜 := (δ : 𝕜)⁻¹
  have hd : d ≠ 0 := inv_ne_zero (by exact_mod_cast hδ)
  have hreal : star d = d := by simp [d, RCLike.star_def]
  have hTX : T * X = 1 := T.mul_nonsing_inv (T.isUnit_iff_isUnit_det.mp hT)
  have hherm : T.IsHermitian := by
    ext i j
    change star (c ((j.val : ℤ) - i.val)) = c ((i.val : ℤ) - j.val)
    rw [← hc, neg_sub]
  have hXh : Xᴴ = X := hherm.inv.eq
  have hcol (j : Fin (n + 1)) : T *ᵥ X.col j = Pi.single j 1 := by
    rw [← Matrix.mulVec_single_one, Matrix.mulVec_mulVec, hTX, Matrix.one_mulVec]
  have h0 : X.col 0 = d • p := by
    apply Matrix.mulVec_injective_of_isUnit hT
    rw [hcol, Matrix.mulVec_smul, hp, smul_smul]
    simp [d, hδ]
  have hv : T *ᵥ v = (δ : 𝕜) • Pi.single l 1 := by
    funext i
    change (T *ᵥ (fun j ↦ star (p j.rev))) i = _
    rw [toeplitz_reverse_action c hc, hp]
    by_cases hi : i = l <;> simp [l, Pi.smul_apply, Fin.rev_eq_iff, hi]
  have hl : X.col l = d • v := by
    apply Matrix.mulVec_injective_of_isUnit hT
    rw [hcol, Matrix.mulVec_smul, hv, smul_smul]
    simp [d, hδ]
  have h0' (i) : X i 0 = d * p i := congrFun h0 i
  have hl' (i) : X i l = d * v i := congrFun hl i
  have hlast : v l = 1 := by simp [v, l, hfirst]
  have hX0 : X 0 0 = d := by rw [h0', hfirst, mul_one]
  have hXl : X l l = d := by rw [hl', hlast, mul_one]
  have hminor : T.submatrix Fin.succ Fin.succ = T.submatrix Fin.castSucc Fin.castSucc := by
    ext i j
    change c (((i.val + 1 : ℕ) : ℤ) - ((j.val + 1 : ℕ) : ℤ)) = c ((i.val : ℤ) - j.val)
    congr 1
    push_cast
    ring
  have hborder (e : Fin (n + 1)) (w : Fin (n + 1) → 𝕜)
      (hcol : ∀ i, X i e = d * w i) (hee : X e e = d) (i j : Fin (n + 1)) :
      X i e / X e e * X e j = d * (w i * star (w j)) := by
    have hrow : X e j = star (X j e) := by
      exact (congrFun (congrFun hXh e) j).symm
    rw [hee, hrow, hcol i, hcol j, star_mul, hreal, mul_div_cancel_left₀ _ hd]
    ring
  have hstep (i j : Fin n) :
      X i.succ j.succ - X i.castSucc j.castSucc =
        d * (p i.succ * star (p j.succ) - q i.succ * star (q j.succ)) := by
    have hfirstCut := deleted_inverse T X hTX 0 Fin.succ (Fin.succ_injective n)
      Fin.succ_ne_zero (by rwa [hX0]) Fin.sum_univ_succ
    have hlastCut := deleted_inverse T X hTX l Fin.castSucc (Fin.castSucc_injective n)
      Fin.castSucc_ne_last (by rwa [hXl]) (fun g ↦ (Fin.sum_univ_castSucc g).trans (add_comm _ _))
    rw [hminor, hlastCut] at hfirstCut
    have h := congrFun (congrFun hfirstCut i) j
    simp only [Matrix.of_apply, hborder 0 p h0' hX0, hborder l v hl' hXl] at h
    change X i.succ j.succ - X i.castSucc j.castSucc =
      d * (p i.succ * star (p j.succ) - v i.castSucc * star (v j.castSucc))
    rw [mul_sub]
    exact (sub_eq_sub_iff_sub_eq_sub).mp h.symm
  let F := d • (lowerToeplitz p * (lowerToeplitz p)ᴴ - lowerToeplitz q * (lowerToeplitz q)ᴴ)
  have hFh : Fᴴ = F := by
    simp only [F, Matrix.conjTranspose_smul, Matrix.conjTranspose_sub, Matrix.conjTranspose_mul,
      Matrix.conjTranspose_conjTranspose, hreal]
  have hcol0 (i : Fin (n + 1)) : X i 0 = F i 0 := by
    simp only [F, Matrix.smul_apply, Matrix.sub_apply, smul_eq_mul, lower_gram_first_col,
      h0', hfirst, star_one, mul_one, q, Fin.cons_zero, star_zero, mul_zero, sub_zero]
  have hrow0 (j : Fin (n + 1)) : X 0 j = F 0 j := by
    have h := congrArg star (hcol0 j)
    change Xᴴ 0 j = Fᴴ 0 j at h
    rwa [hXh, hFh] at h
  have hmove (i j : Fin n) :
      F i.succ j.succ - F i.castSucc j.castSucc =
        d * (p i.succ * star (p j.succ) - q i.succ * star (q j.succ)) := by
    simp only [F, Matrix.smul_apply, Matrix.sub_apply, smul_eq_mul, lower_gram_succ]
    ring
  ext i j
  change X i j = F i j
  induction i using WellFoundedLT.induction generalizing j with
  | ind i ih =>
    cases i using Fin.cases with
    | zero => exact hrow0 j
    | succ i =>
      cases j using Fin.cases with
      | zero => exact hcol0 i.succ
      | succ j =>
        have h := (hstep i j).trans (hmove i j).symm
        rw [ih i.castSucc (by change i.val < i.val + 1; omega) j.castSucc] at h
        exact sub_left_inj.mp h
