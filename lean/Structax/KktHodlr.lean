module

public import Mathlib.LinearAlgebra.Matrix.SchurComplement
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
public import Mathlib.LinearAlgebra.Matrix.Block

public section

/-!
# Square constraints and two-sided hierarchical elimination

A saddle-point matrix with square invertible constraint blocks is block triangular
after exchanging its block columns, so the remaining diagonal block can be singular.
A pair of hierarchical siblings with independent upper and lower low-rank blocks is
eliminated through both inverse children and one small core.
-/

open scoped Matrix

namespace Structax.KktHodlr

section SquareConstraint

variable {R m n : Type*} [CommRing R]
variable [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n]

/-- Exchanging the block columns leaves a unit triangular multiplier and the direct sum
of the constraint blocks. Only the constraint block below or beside the remaining
diagonal block is inverted. That diagonal block is arbitrary. -/
theorem square_constraint_factor (C : Matrix m m R) (B : Matrix n n R) :
    (∀ A : Matrix m n R, IsUnit B →
      Matrix.fromBlocks A C B 0 =
        Matrix.fromBlocks 1 (A * B⁻¹) 0 1 * Matrix.fromBlocks C 0 0 B *
          Matrix.fromBlocks 0 1 1 0) ∧
    (∀ D : Matrix n m R, IsUnit C →
      Matrix.fromBlocks 0 C B D =
        Matrix.fromBlocks 1 0 (D * C⁻¹) 1 * Matrix.fromBlocks C 0 0 B *
          Matrix.fromBlocks 0 1 1 0) := by
  constructor
  · intro A hB
    have h := B.nonsing_inv_mul (B.isUnit_iff_isUnit_det.mp hB)
    simp [Matrix.fromBlocks_multiply, Matrix.mul_assoc, h]
  · intro D hC
    have h := C.nonsing_inv_mul (C.isUnit_iff_isUnit_det.mp hC)
    simp [Matrix.fromBlocks_multiply, Matrix.mul_assoc, h]

/-- Substitution solves the constraint for the first unknown and the stationarity
equation for the multiplier. -/
theorem square_constraint_solve (A : Matrix m n R) (C : Matrix m m R) (B : Matrix n n R)
    (b : m → R) (c : n → R) (hC : IsUnit C) (hB : IsUnit B) :
    let x := B⁻¹ *ᵥ c
    Matrix.fromBlocks A C B 0 *ᵥ Sum.elim x (C⁻¹ *ᵥ (b - A *ᵥ x)) = Sum.elim b c := by
  dsimp only
  simp [Matrix.fromBlocks_mulVec, Function.comp_def, Matrix.mulVec_mulVec,
    Matrix.mul_nonsing_inv _ (C.isUnit_iff_isUnit_det.mp hC),
    Matrix.mul_nonsing_inv _ (B.isUnit_iff_isUnit_det.mp hB), add_sub_cancel]

/-- The inverse has a zero diagonal block and the correction in the opposite one, for
either position of the structural zero. -/
theorem square_constraint_inverse (C : Matrix m m R) (B : Matrix n n R)
    (hC : IsUnit C) (hB : IsUnit B) :
    (∀ A : Matrix m n R,
      Matrix.fromBlocks A C B 0 * Matrix.fromBlocks 0 B⁻¹ C⁻¹ (-(C⁻¹ * A * B⁻¹)) = 1 ∧
      Matrix.fromBlocks 0 B⁻¹ C⁻¹ (-(C⁻¹ * A * B⁻¹)) * Matrix.fromBlocks A C B 0 = 1) ∧
    (∀ D : Matrix n m R,
      Matrix.fromBlocks 0 C B D * Matrix.fromBlocks (-(B⁻¹ * D * C⁻¹)) B⁻¹ C⁻¹ 0 = 1 ∧
      Matrix.fromBlocks (-(B⁻¹ * D * C⁻¹)) B⁻¹ C⁻¹ 0 * Matrix.fromBlocks 0 C B D = 1) := by
  have hB₁ := B.nonsing_inv_mul (B.isUnit_iff_isUnit_det.mp hB)
  have hB₂ := B.mul_nonsing_inv (B.isUnit_iff_isUnit_det.mp hB)
  have hC₁ := C.nonsing_inv_mul (C.isUnit_iff_isUnit_det.mp hC)
  have hC₂ := C.mul_nonsing_inv (C.isUnit_iff_isUnit_det.mp hC)
  constructor
  · intro A
    constructor
    · simp [Matrix.fromBlocks_multiply, ← Matrix.mul_assoc, hB₂, hC₂]
    · simp [Matrix.fromBlocks_multiply, Matrix.mul_assoc, hB₁, hC₁]
  · intro D
    constructor
    · simp [Matrix.fromBlocks_multiply, ← Matrix.mul_assoc, hB₂, hC₂]
    · simp [Matrix.fromBlocks_multiply, Matrix.mul_assoc, hB₁, hC₁]

/-- After the column exchange the determinant is the product of the constraint
determinants. The system is therefore regular exactly when both constraint blocks are,
so eliminating through them adds no premise. -/
theorem square_constraint_det (A : Matrix m n R) (C : Matrix m m R) (B : Matrix n n R) :
    ((Matrix.fromBlocks A C B 0).submatrix id (Equiv.sumComm m n)).det = C.det * B.det ∧
    (IsUnit ((Matrix.fromBlocks A C B 0).submatrix id (Equiv.sumComm m n)) ↔
      IsUnit C ∧ IsUnit B) := by
  have h : (Matrix.fromBlocks A C B 0).submatrix id (Equiv.sumComm m n) =
      Matrix.fromBlocks C A 0 B := by
    ext i j
    cases i <;> cases j <;> rfl
  have hdet : ((Matrix.fromBlocks A C B 0).submatrix id (Equiv.sumComm m n)).det =
      C.det * B.det := by rw [h, Matrix.det_fromBlocks_zero₂₁]
  refine ⟨hdet, ?_⟩
  rw [Matrix.isUnit_iff_isUnit_det, hdet, IsUnit.mul_iff, ← Matrix.isUnit_iff_isUnit_det,
    ← Matrix.isUnit_iff_isUnit_det]

end SquareConstraint

section Exchange

private lemma rotate_pow (N k : ℕ) (i : Fin (N + 1)) :
    (((finRotate (N + 1)) ^ k) i : ℕ) = ((i : ℕ) + k) % (N + 1) := by
  induction k with
  | zero => simp [Nat.mod_eq_of_lt i.isLt]
  | succ k ih =>
    rw [pow_succ', Equiv.Perm.mul_apply, finRotate_apply, Fin.val_add, ih, Fin.val_one']
    simp [← Nat.add_assoc]

private lemma exchange_sign (m n : ℕ) :
    Equiv.Perm.sign ((finAddFlip (m := m) (n := n)).trans (finCongr (Nat.add_comm n m))) =
      (-1) ^ (m * n) := by
  rcases Nat.eq_zero_or_pos (m + n) with h | h
  · obtain ⟨rfl, rfl⟩ : m = 0 ∧ n = 0 := by omega
    have e : (finAddFlip (m := 0) (n := 0)).trans (finCongr (Nat.add_comm 0 0)) = 1 := by
      ext i
      exact i.elim0
    rw [e]
    simp
  · have e : (finAddFlip (m := m) (n := n)).trans (finCongr (Nat.add_comm n m)) =
        finRotate (m + n) ^ n := by
      obtain ⟨N, hN⟩ : ∃ N, m + n = N + 1 := ⟨m + n - 1, by omega⟩
      have hr (i : Fin (m + n)) : ((finRotate (m + n) ^ n) i : ℕ) = ((i : ℕ) + n) % (m + n) := by
        generalize m + n = M at hN i
        subst hN
        exact rotate_pow N n i
      ext i
      rw [hr]
      refine Fin.addCases (fun k => ?_) (fun k => ?_) i
      · have hk := k.isLt
        simp [Nat.mod_eq_of_lt (show (k : ℕ) + n < m + n by omega)]
      · have hk := k.isLt
        have : m + (k : ℕ) + n = (k : ℕ) + (m + n) := by omega
        simp [this, Nat.mod_eq_of_lt (show (k : ℕ) < m + n by omega)]
    rw [e, map_pow, sign_finRotate, ← pow_mul]
    have hp : ((m + n - 1) * n) % 2 = (m * n) % 2 := by
      obtain ⟨N, rfl⟩ | rfl : (∃ N, n = N + 1) ∨ n = 0 := by
        cases n with
        | zero => exact Or.inr rfl
        | succ N => exact Or.inl ⟨N, rfl⟩
      · have : (m + (N + 1) - 1) * (N + 1) = m * (N + 1) + N * (N + 1) := by
          rw [show m + (N + 1) - 1 = m + N by omega, Nat.add_mul]
        rw [this, Nat.add_mod, (Nat.even_mul_succ_self N).two_dvd.modEq_zero_nat]
        simp
      · simp
    rw [Int.units_pow_eq_pow_mod_two, hp, ← Int.units_pow_eq_pow_mod_two]

private lemma exchange_det {R : Type*} [CommRing R] {m n : ℕ}
    (A : Matrix (Fin m) (Fin n) R) (C : Matrix (Fin m) (Fin m) R)
    (B : Matrix (Fin n) (Fin n) R) (D : Matrix (Fin n) (Fin m) R) :
    ((Matrix.fromBlocks A C B D).submatrix finSumFinEquiv.symm
      ((finCongr (Nat.add_comm m n)).trans finSumFinEquiv.symm)).det =
        (-1) ^ (m * n) * (Matrix.fromBlocks C A D B).det := by
  let e := (finAddFlip (m := m) (n := n)).trans (finCongr (Nat.add_comm n m))
  have h : (Matrix.fromBlocks A C B D).submatrix finSumFinEquiv.symm
      ((finCongr (Nat.add_comm m n)).trans finSumFinEquiv.symm) =
      ((Matrix.fromBlocks C A D B).submatrix finSumFinEquiv.symm
        finSumFinEquiv.symm).submatrix id e.symm := by
    ext i j
    obtain ⟨j, rfl⟩ := e.surjective j
    obtain ⟨i, rfl⟩ := finSumFinEquiv.surjective i
    obtain ⟨j, rfl⟩ := finSumFinEquiv.surjective j
    cases i <;> cases j <;> simp [e, finAddFlip]
  rw [h, Matrix.det_permute', Equiv.Perm.sign_symm, exchange_sign,
    Matrix.det_submatrix_equiv_self]
  push_cast
  rfl

/-- With the block columns in their stored order, exchanging n columns past m others
contributes the sign (−1)^{mn} to the determinant, for either position of the zero. -/
theorem square_constraint_signed_det {R : Type*} [CommRing R] {m n : ℕ}
    (C : Matrix (Fin m) (Fin m) R) (B : Matrix (Fin n) (Fin n) R) :
    (∀ A : Matrix (Fin m) (Fin n) R,
      ((Matrix.fromBlocks A C B 0).submatrix finSumFinEquiv.symm
        ((finCongr (Nat.add_comm m n)).trans finSumFinEquiv.symm)).det =
          (-1) ^ (m * n) * (C.det * B.det)) ∧
    (∀ D : Matrix (Fin n) (Fin m) R,
      ((Matrix.fromBlocks 0 C B D).submatrix finSumFinEquiv.symm
        ((finCongr (Nat.add_comm m n)).trans finSumFinEquiv.symm)).det =
          (-1) ^ (m * n) * (C.det * B.det)) :=
  ⟨fun A => by rw [exchange_det, Matrix.det_fromBlocks_zero₂₁],
    fun D => by rw [exchange_det, Matrix.det_fromBlocks_zero₁₂]⟩

end Exchange

section Siblings

variable {R m n p q : Type*} [CommRing R] [StarRing R]
variable [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n]
variable [Fintype p] [DecidableEq p] [Fintype q] [DecidableEq q]

/-- The core couples the two off-diagonal blocks through the inverse children. -/
def core (V₁ : Matrix m q R) (V₂ : Matrix n p R) (W₁ : Matrix m p R) (W₂ : Matrix n q R) :
    Matrix (p ⊕ q) (p ⊕ q) R :=
  Matrix.fromBlocks 1 (V₂ᴴ * W₂) (V₁ᴴ * W₁) 1

omit [DecidableEq m] [DecidableEq n] [Fintype p] [Fintype q] in
private lemma core_eq (V₁ : Matrix m q R) (V₂ : Matrix n p R)
    (W₁ : Matrix m p R) (W₂ : Matrix n q R) :
    core V₁ V₂ W₁ W₂ =
      1 + Matrix.fromBlocks 0 V₂ᴴ V₁ᴴ 0 * Matrix.fromBlocks W₁ 0 0 W₂ := by
  simp [core, Matrix.fromBlocks_multiply, ← Matrix.fromBlocks_one, Matrix.fromBlocks_add]

omit [DecidableEq p] [DecidableEq q] in
/-- Independent upper and lower low-rank blocks factor through the inverse children. -/
theorem sibling_factor (A₁ : Matrix m m R) (A₂ : Matrix n n R)
    (U₁ : Matrix m p R) (V₂ : Matrix n p R) (U₂ : Matrix n q R) (V₁ : Matrix m q R)
    (h₁ : IsUnit A₁) (h₂ : IsUnit A₂) :
    Matrix.fromBlocks A₁ (U₁ * V₂ᴴ) (U₂ * V₁ᴴ) A₂ =
      Matrix.fromBlocks A₁ 0 0 A₂ *
        (1 + Matrix.fromBlocks (A₁⁻¹ * U₁) 0 0 (A₂⁻¹ * U₂) *
          Matrix.fromBlocks 0 V₂ᴴ V₁ᴴ 0) := by
  have e₁ := A₁.mul_nonsing_inv (A₁.isUnit_iff_isUnit_det.mp h₁)
  have e₂ := A₂.mul_nonsing_inv (A₂.isUnit_iff_isUnit_det.mp h₂)
  simp [Matrix.fromBlocks_multiply, ← Matrix.fromBlocks_one, Matrix.fromBlocks_add,
    ← Matrix.mul_assoc, e₁, e₂]

/-- The determinant multiplies those of the children and of the core. With regular
children the parent is regular exactly when the core is. -/
theorem sibling_det (A₁ : Matrix m m R) (A₂ : Matrix n n R)
    (U₁ : Matrix m p R) (V₂ : Matrix n p R) (U₂ : Matrix n q R) (V₁ : Matrix m q R)
    (h₁ : IsUnit A₁) (h₂ : IsUnit A₂) :
    let M := Matrix.fromBlocks A₁ (U₁ * V₂ᴴ) (U₂ * V₁ᴴ) A₂
    let K := core V₁ V₂ (A₁⁻¹ * U₁) (A₂⁻¹ * U₂)
    M.det = A₁.det * A₂.det * K.det ∧ (IsUnit M ↔ IsUnit K) := by
  dsimp only
  have hdet : (Matrix.fromBlocks A₁ (U₁ * V₂ᴴ) (U₂ * V₁ᴴ) A₂).det =
      A₁.det * A₂.det * (core V₁ V₂ (A₁⁻¹ * U₁) (A₂⁻¹ * U₂)).det := by
    rw [sibling_factor A₁ A₂ U₁ V₂ U₂ V₁ h₁ h₂, Matrix.det_mul, Matrix.det_fromBlocks_zero₂₁,
      Matrix.det_one_add_mul_comm, core_eq]
  refine ⟨hdet, ?_⟩
  rw [Matrix.isUnit_iff_isUnit_det, hdet, IsUnit.mul_iff, Matrix.isUnit_iff_isUnit_det]
  exact ⟨And.right, And.intro
    ((A₁.isUnit_iff_isUnit_det.mp h₁).mul (A₂.isUnit_iff_isUnit_det.mp h₂))⟩

omit [StarRing R] in
private lemma woodbury_solve {k r : Type*} [Fintype k] [DecidableEq k] [Fintype r] [DecidableEq r]
    (D : Matrix k k R) (W : Matrix k r R) (V : Matrix r k R) (b : k → R)
    (hD : IsUnit D) (hK : IsUnit (1 + V * W)) :
    (D * (1 + W * V)) *ᵥ
      (D⁻¹ *ᵥ b - W *ᵥ ((1 + V * W)⁻¹ *ᵥ (V *ᵥ (D⁻¹ *ᵥ b)))) = b := by
  have eD := D.mul_nonsing_inv (D.isUnit_iff_isUnit_det.mp hD)
  have eK := (1 + V * W).mul_nonsing_inv ((1 + V * W).isUnit_iff_isUnit_det.mp hK)
  have key : (1 + W * V) * (1 - W * (1 + V * W)⁻¹ * V) = 1 := by
    have h : (1 + W * V) * W = W * (1 + V * W) := by
      simp only [Matrix.add_mul, Matrix.mul_add, Matrix.one_mul, Matrix.mul_one, Matrix.mul_assoc]
    calc
      (1 + W * V) * (1 - W * (1 + V * W)⁻¹ * V)
          = 1 + W * V - ((1 + W * V) * W) * (1 + V * W)⁻¹ * V := by
            rw [Matrix.mul_sub, Matrix.mul_one]
            simp only [Matrix.mul_assoc]
      _ = 1 := by
            rw [h, Matrix.mul_assoc W, eK, Matrix.mul_one, add_sub_cancel_right]
  have hx : D⁻¹ *ᵥ b - W *ᵥ ((1 + V * W)⁻¹ *ᵥ (V *ᵥ (D⁻¹ *ᵥ b))) =
      (1 - W * (1 + V * W)⁻¹ * V) *ᵥ (D⁻¹ *ᵥ b) := by
    rw [Matrix.sub_mulVec, Matrix.one_mulVec]
    simp only [Matrix.mulVec_mulVec, Matrix.mul_assoc]
  rw [hx, Matrix.mulVec_mulVec, Matrix.mul_assoc, key, Matrix.mul_one, Matrix.mulVec_mulVec, eD,
    Matrix.one_mulVec]

/-- Solve both children, solve the core for the interface coefficients, and subtract the
retained inverse images of the column bases. -/
theorem sibling_solve (A₁ : Matrix m m R) (A₂ : Matrix n n R)
    (U₁ : Matrix m p R) (V₂ : Matrix n p R) (U₂ : Matrix n q R) (V₁ : Matrix m q R)
    (b : m ⊕ n → R) (h₁ : IsUnit A₁) (h₂ : IsUnit A₂)
    (hK : IsUnit (core V₁ V₂ (A₁⁻¹ * U₁) (A₂⁻¹ * U₂))) :
    let W := Matrix.fromBlocks (A₁⁻¹ * U₁) 0 0 (A₂⁻¹ * U₂)
    let y := (Matrix.fromBlocks A₁ 0 0 A₂)⁻¹ *ᵥ b
    let t := (core V₁ V₂ (A₁⁻¹ * U₁) (A₂⁻¹ * U₂))⁻¹ *ᵥ (Matrix.fromBlocks 0 V₂ᴴ V₁ᴴ 0 *ᵥ y)
    Matrix.fromBlocks A₁ (U₁ * V₂ᴴ) (U₂ * V₁ᴴ) A₂ *ᵥ (y - W *ᵥ t) = b := by
  dsimp only
  have hD : IsUnit (Matrix.fromBlocks A₁ 0 0 A₂) := by
    rw [Matrix.isUnit_iff_isUnit_det, Matrix.det_fromBlocks_zero₂₁]
    exact (A₁.isUnit_iff_isUnit_det.mp h₁).mul (A₂.isUnit_iff_isUnit_det.mp h₂)
  rw [core_eq] at hK ⊢
  rw [sibling_factor A₁ A₂ U₁ V₂ U₂ V₁ h₁ h₂]
  exact woodbury_solve _ _ _ b hD hK

private lemma woodbury_adjoint_solve {k r : Type*} [Fintype k] [DecidableEq k] [Fintype r]
    [DecidableEq r] (D : Matrix k k R) (W : Matrix k r R) (V : Matrix r k R) (b : k → R)
    (hD : IsUnit D) (hK : IsUnit (1 + V * W)) :
    (D * (1 + W * V))ᴴ *ᵥ
      (Dᴴ⁻¹ *ᵥ (b - Vᴴ *ᵥ ((1 + V * W)ᴴ⁻¹ *ᵥ (Wᴴ *ᵥ b)))) = b := by
  have hD' : IsUnit Dᴴ.det := by
    rw [Matrix.det_conjTranspose]
    exact (D.isUnit_iff_isUnit_det.mp hD).map (starRingEnd R)
  have hK' : IsUnit (1 + Wᴴ * Vᴴ) := by
    rw [Matrix.isUnit_iff_isUnit_det]
    have h := (Matrix.isUnit_iff_isUnit_det _).mp hK
    have e : (1 + Wᴴ * Vᴴ) = (1 + V * W)ᴴ := by simp
    rw [e, Matrix.det_conjTranspose]
    exact h.map (starRingEnd R)
  have h := woodbury_solve (1 : Matrix k k R) Vᴴ Wᴴ b isUnit_one hK'
  simp only [Matrix.one_mul, inv_one, Matrix.one_mulVec] at h
  rw [Matrix.conjTranspose_mul, ← Matrix.mulVec_mulVec, Matrix.mulVec_mulVec _ Dᴴ,
    Matrix.mul_nonsing_inv _ hD', Matrix.one_mulVec]
  simpa using h

/-- The same children, bases and core solve the adjoint system in reverse order. -/
theorem sibling_adjoint_solve (A₁ : Matrix m m R) (A₂ : Matrix n n R)
    (U₁ : Matrix m p R) (V₂ : Matrix n p R) (U₂ : Matrix n q R) (V₁ : Matrix m q R)
    (b : m ⊕ n → R) (h₁ : IsUnit A₁) (h₂ : IsUnit A₂)
    (hK : IsUnit (core V₁ V₂ (A₁⁻¹ * U₁) (A₂⁻¹ * U₂))) :
    let W := Matrix.fromBlocks (A₁⁻¹ * U₁) 0 0 (A₂⁻¹ * U₂)
    let t := (core V₁ V₂ (A₁⁻¹ * U₁) (A₂⁻¹ * U₂))ᴴ⁻¹ *ᵥ (Wᴴ *ᵥ b)
    (Matrix.fromBlocks A₁ (U₁ * V₂ᴴ) (U₂ * V₁ᴴ) A₂)ᴴ *ᵥ
      ((Matrix.fromBlocks A₁ 0 0 A₂)ᴴ⁻¹ *ᵥ (b - (Matrix.fromBlocks 0 V₂ᴴ V₁ᴴ 0)ᴴ *ᵥ t)) = b := by
  dsimp only
  have hD : IsUnit (Matrix.fromBlocks A₁ 0 0 A₂) := by
    rw [Matrix.isUnit_iff_isUnit_det, Matrix.det_fromBlocks_zero₂₁]
    exact (A₁.isUnit_iff_isUnit_det.mp h₁).mul (A₂.isUnit_iff_isUnit_det.mp h₂)
  rw [core_eq] at hK ⊢
  rw [sibling_factor A₁ A₂ U₁ V₂ U₂ V₁ h₁ h₂]
  exact woodbury_adjoint_solve _ _ _ b hD hK

omit [Fintype p] [DecidableEq p] [Fintype q] [DecidableEq q] in
/-- A perturbation of the interface coefficients enters the core through both inverse
images, the row bases solved against the adjoint child and the column bases solved
against the child. Their sizes bound the growth that the determinant has to resolve. -/
theorem interface_error (A E : Matrix m m R) (U : Matrix m p R) (V : Matrix m q R)
    (W : Matrix m p R) (h : IsUnit A) (hW : (A + E) * W = U) :
    Vᴴ * (A⁻¹ * U) - Vᴴ * W = (Aᴴ⁻¹ * V)ᴴ * E * W := by
  have e := A.nonsing_inv_mul (A.isUnit_iff_isUnit_det.mp h)
  rw [← hW, Matrix.conjTranspose_mul, Matrix.conjTranspose_nonsing_inv,
    Matrix.conjTranspose_conjTranspose]
  simp only [Matrix.add_mul, Matrix.mul_add]
  rw [← Matrix.mul_assoc A⁻¹ A W, e, Matrix.one_mul, add_sub_cancel_left]
  simp only [Matrix.mul_assoc]

end Siblings

end Structax.KktHodlr
