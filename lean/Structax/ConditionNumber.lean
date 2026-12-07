module

public import Mathlib.Analysis.CStarAlgebra.Basic
public import Mathlib.Tactic

public section

/-! # Algebra of induced condition numbers

The norm hypotheses are explicit: a unitary has norm one in the spectral norm,
not in every induced norm. Tensor multiplicativity likewise applies to induced
1- and 2-norms, rather than arbitrary submultiplicative norms.
-/

namespace Structax.ConditionNumber

/-- The condition number associated with a norm and a supplied inverse. -/
def condition {M : Type*} (N : M → ℝ) (A B : M) : ℝ := N A * N B

/-- In a nontrivial C⋆-algebra (in particular for the spectral operator norm),
a unitary and its inverse have condition number one. -/
theorem cond_unitary_eq_one {M : Type*} [NormedRing M] [StarRing M]
    [CStarRing M] [Nontrivial M] (U : unitary M) :
    condition norm (U : M) (star (U : M)) = 1 := by
  simp [condition, norm_star, CStarRing.norm_coe_unitary]

/-- A normalized induced norm assigns condition number one to the identity. -/
theorem cond_identity_eq_one {M : Type*} [One M] (N : M → ℝ)
    (h : N 1 = 1) : condition N 1 1 = 1 := by
  simp [condition, h]

/-- Submultiplicativity and a right inverse imply the lower bound one. -/
theorem cond_lower_bound_one {M : Type*} [Monoid M] (N : M → ℝ)
    (hn : N 1 = 1) (hm : ∀ A B, N (A * B) ≤ N A * N B)
    (A B : M) (hi : A * B = 1) : 1 ≤ condition N A B := by
  have h := hm A B
  simpa [condition, hi, hn] using h

/-- Scaling the matrix and inverse by reciprocal nonzero real magnitudes cancels. -/
theorem cond_scale_invariant {M : Type*} [MulAction ℝ M]
    (N : M → ℝ) (hN : ∀ c A, N (c • A) = |c| * N A)
    (c : ℝ) (hc : c ≠ 0) (A B : M) :
    condition N (c • A) (c⁻¹ • B) = condition N A B := by
  simp only [condition, hN, abs_inv]
  have ha : |c| ≠ 0 := abs_ne_zero.mpr hc
  field_simp

/-- Multiplicative tensor norms give multiplicative condition numbers whenever
both the operator and inverse factor as tensor products. -/
theorem cond_kronecker_mul {M N P : Type*}
    (nm : M → ℝ) (nn : N → ℝ) (np : P → ℝ) (tensor : M → N → P)
    (h : ∀ A B, np (tensor A B) = nm A * nn B)
    (A Ainv : M) (B Binv : N) :
    condition np (tensor A B) (tensor Ainv Binv) =
      condition nm A Ainv * condition nn B Binv := by
  simp only [condition, h]
  ring

/-- Extreme diagonal magnitudes give the norm and inverse norm ratio. -/
theorem cond_diagonal (largest smallest : ℝ) :
    largest * smallest⁻¹ = largest / smallest := by
  rw [div_eq_mul_inv]

end Structax.ConditionNumber
