module

public import Structax.PushThrough

public section

open scoped Matrix

namespace Structax.PushThrough

variable {K n r : Type*} [RCLike K]
variable [Fintype n] [DecidableEq n] [Fintype r] [DecidableEq r]

/-- Apply the reciprocal eigenvalues on the range and the reciprocal shift
on its orthogonal complement. -/
theorem shifted_inverse_split (U : Matrix n r K) (hU : Uᴴ * U = 1)
    (s : K) (d : r → K) (hs : s ≠ 0) (hd : ∀ j, s + d j ≠ 0) :
    (s • (1 : Matrix n n K) + U * Matrix.diagonal d * Uᴴ)⁻¹ =
      U * Matrix.diagonal (fun j ↦ (s + d j)⁻¹) * Uᴴ + s⁻¹ • (1 - U * Uᴴ) := by
  have split : Matrix.diagonal (fun j ↦ (s + d j)⁻¹ - s⁻¹) =
      Matrix.diagonal (fun j ↦ (s + d j)⁻¹) - s⁻¹ • (1 : Matrix r r K) := by
    ext i j
    by_cases hij : i = j
    · subst j
      simp
    · simp [hij]
  rw [shifted_inverse U hU s d hs hd, split, Matrix.mul_sub, Matrix.sub_mul,
    Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul, smul_sub]
  abel

/-- Every offset uses the corresponding row pair of the two summands. -/
theorem shifted_inverse_entry_split (U : Matrix n r K) (hU : Uᴴ * U = 1)
    (s : K) (d : r → K) (hs : s ≠ 0) (hd : ∀ j, s + d j ≠ 0) (i l : n) :
    (s • (1 : Matrix n n K) + U * Matrix.diagonal d * Uᴴ)⁻¹ i l =
      (∑ j, U i j * star (U l j) / (s + d j)) +
        ((if i = l then 1 else 0) - ∑ j, U i j * star (U l j)) / s := by
  rw [shifted_inverse_split U hU s d hs hd, Matrix.add_apply, Matrix.smul_apply,
    Matrix.sub_apply, Matrix.one_apply, Matrix.mul_apply]
  simp only [Matrix.mul_diagonal]
  simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, smul_eq_mul, div_eq_mul_inv]
  rw [mul_comm s⁻¹]
  congr 1
  apply Finset.sum_congr rfl
  intro j _
  ring

/-- The diagonal of the complement is the squared norm of a projected
coordinate vector, even at unit leverage. -/
theorem shifted_inverse_diagonal_split (U : Matrix n r K) (hU : Uᴴ * U = 1)
    (s : K) (d : r → K) (hs : s ≠ 0) (hd : ∀ j, s + d j ≠ 0) (i : n) :
    let Q := (1 : Matrix n n K) - U * Uᴴ
    (s • (1 : Matrix n n K) + U * Matrix.diagonal d * Uᴴ)⁻¹ i i =
      (∑ j, U i j * star (U i j) / (s + d j)) + (∑ l, star (Q l i) * Q l i) / s := by
  intro Q
  have proj : Qᴴ * Q = Q := by
    have hh : Qᴴ = Q := by
      simp only [Q, Matrix.conjTranspose_sub, Matrix.conjTranspose_one,
        Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose]
    rw [hh]
    have zero : Q * U = 0 := by
      rw [show Q = 1 - U * Uᴴ from rfl, Matrix.sub_mul, Matrix.one_mul,
        Matrix.mul_assoc, hU, Matrix.mul_one, sub_self]
    calc
      Q * Q = Q * (1 - U * Uᴴ) := rfl
      _ = Q := by rw [Matrix.mul_sub, Matrix.mul_one, ← Matrix.mul_assoc, zero,
        Matrix.zero_mul, sub_zero]
  have entry := congrArg (fun M : Matrix n n K ↦ M i i) proj
  change (Qᴴ * Q) i i = Q i i at entry
  rw [Matrix.mul_apply] at entry
  simp only [Matrix.conjTranspose_apply] at entry
  rw [shifted_inverse_entry_split U hU s d hs hd, entry]
  simp only [Q, Matrix.sub_apply, Matrix.one_apply, Matrix.mul_apply, Matrix.conjTranspose_apply]

end Structax.PushThrough
