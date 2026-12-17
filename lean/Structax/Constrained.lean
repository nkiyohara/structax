module

public import Structax.Derivatives
public import Mathlib.LinearAlgebra.Matrix.PosDef
public import Mathlib.LinearAlgebra.Matrix.SchurComplement
public import Mathlib.Data.Matrix.ColumnRowPartitioned
import Mathlib.LinearAlgebra.Matrix.Trace
import Structax.PhiDeriv
import Mathlib.Analysis.Calculus.Deriv.Prod
import Mathlib.Analysis.InnerProductSpace.Calculus
import Mathlib.Analysis.SpecialFunctions.Log.Deriv

public section

/-!
# Solves and determinants on the kernel of a constraint

The columns of `Z` are an orthonormal basis of the kernel of a constraint `C`. The matrix
`Z (Zᴴ A Z)⁻¹ Zᴴ` answers every bordered system with blocks `A`, `Cᴴ`, `C` and `0`, and `A`
itself may be singular. A shift of the directions outside the kernel and a low-rank
anchor of the null space both leave this matrix and the determinant of `Zᴴ A Z` exact.
-/

open Matrix
open scoped Matrix ComplexOrder Topology

namespace Structax.Constrained

open Structax (HasMatrixDerivAt)
open Structax.PhiDeriv (deriv_mul)

variable {K n r k m p q : Type*} [Field K] [StarRing K]
variable [Fintype n] [DecidableEq n] [Fintype r] [DecidableEq r] [Fintype k] [DecidableEq k]
variable [Fintype m] [DecidableEq m]

/-- The inverse of `A` restricted to the range of `Z`. -/
@[expose] noncomputable def restrictedInverse (A : Matrix n n K) (Z : Matrix n k K) : Matrix n n K :=
  Z * (Zᴴ * A * Z)⁻¹ * Zᴴ

omit [DecidableEq n] in
private lemma compress (A : Matrix n n K) (Z : Matrix n k K) (hA : IsUnit (Zᴴ * A * Z).det) :
    Zᴴ * A * restrictedInverse A Z = Zᴴ := by
  rw [restrictedInverse, ← Matrix.mul_assoc, ← Matrix.mul_assoc, mul_nonsing_inv _ hA,
    Matrix.one_mul]

omit [DecidableEq n] [DecidableEq m] [Fintype m] in
private lemma annihilate (A : Matrix n n K) (Z : Matrix n k K) (C : Matrix m n K)
    (hCZ : C * Z = 0) : C * restrictedInverse A Z = 0 := by
  rw [restrictedInverse, ← Matrix.mul_assoc, ← Matrix.mul_assoc, hCZ, Matrix.zero_mul,
    Matrix.zero_mul]

omit [DecidableEq m] in
/-- The bordered system has one leading solution for compatible values `d`, for each
column. `P` is the pseudoinverse of `C`, whose rows may be redundant, and the values are
compatible exactly when `C P d = d`. The matrix `A` may be singular. -/
theorem bordered_solution (A : Matrix n n K) (C : Matrix m n K) (P : Matrix n m K)
    (Z : Matrix n k K) (hP : C * P * C = C) (hPC : (P * C)ᴴ = P * C) (hCZ : C * Z = 0)
    (hZ : P * C + Z * Zᴴ = 1) (hA : IsUnit (Zᴴ * A * Z).det)
    (b : Matrix n p K) (d : Matrix m p K) :
    let x := P * d + restrictedInverse A Z * (b - A * (P * d))
    ((∃ y : Matrix n p K, C * y = d) ↔ C * (P * d) = d) ∧
    (C * (P * d) = d → C * x = d ∧ A * x + Cᴴ * (Pᴴ * (b - A * x)) = b) ∧
    ∀ y l, C * (P * d) = d → C * y = d → A * y + Cᴴ * l = b → y = x := by
  intro x
  have hZC : Zᴴ * Cᴴ = 0 := by simpa using congrArg conjTranspose hCZ
  have hx : C * (P * d) = d → C * x = d := fun hd ↦ by
    rw [Matrix.mul_add, ← Matrix.mul_assoc C (restrictedInverse A Z), annihilate A Z C hCZ,
      Matrix.zero_mul, add_zero, hd]
  have hstat : Zᴴ * (b - A * x) = 0 := by
    have h : Zᴴ * (A * x) = Zᴴ * b := by
      calc
        _ = Zᴴ * A * (P * d) + Zᴴ * A * restrictedInverse A Z * (b - A * (P * d)) := by
          simp only [x, Matrix.mul_add, Matrix.mul_assoc]
        _ = _ := by
          rw [compress A Z hA, Matrix.mul_sub]
          simp only [Matrix.mul_assoc, add_sub_cancel]
    rw [Matrix.mul_sub, h, sub_self]
  have hsplit (u : Matrix n p K) : u = P * (C * u) + Z * (Zᴴ * u) := by
    rw [← Matrix.mul_assoc, ← Matrix.mul_assoc, ← Matrix.add_mul, hZ, Matrix.one_mul]
  refine ⟨⟨?_, fun h ↦ ⟨P * d, h⟩⟩, fun hd ↦ ⟨hx hd, ?_⟩, ?_⟩
  · rintro ⟨y, rfl⟩
    rw [← Matrix.mul_assoc, ← Matrix.mul_assoc, hP]
  · have h : Cᴴ * (Pᴴ * (b - A * x)) = b - A * x := by
      rw [← Matrix.mul_assoc, ← conjTranspose_mul, hPC, Matrix.mul_assoc]
      conv_rhs => rw [hsplit (b - A * x), hstat, Matrix.mul_zero, add_zero]
    rw [h, add_sub_cancel]
  · intro y l hd hy hl
    have hu : C * (y - x) = 0 := by rw [Matrix.mul_sub, hy, hx hd, sub_self]
    have hv : y - x = Z * (Zᴴ * (y - x)) := by
      conv_lhs => rw [hsplit (y - x), hu, Matrix.mul_zero, zero_add]
    have hw : Zᴴ * A * Z * (Zᴴ * (y - x)) = 0 := by
      have e : Zᴴ * (A * y) = Zᴴ * b := by
        rw [← hl, Matrix.mul_add, ← Matrix.mul_assoc Zᴴ Cᴴ, hZC, Matrix.zero_mul, add_zero]
      rw [Matrix.mul_sub, sub_eq_zero] at hstat
      rw [Matrix.mul_assoc (Zᴴ * A), ← hv, Matrix.mul_sub, Matrix.mul_assoc, Matrix.mul_assoc, e,
        hstat, sub_self]
    have hz : Zᴴ * (y - x) = 0 := by
      have h := congrArg ((Zᴴ * A * Z)⁻¹ * ·) hw
      simpa [nonsing_inv_mul_cancel_left _ _ hA] using h
    rw [hz, Matrix.mul_zero] at hv
    exact sub_eq_zero.mp hv

omit [StarRing K] in
/-- A trace against an inverse reads only the entries where the other factor is nonzero. -/
theorem selected_trace (A B S : Matrix n n K) (h : ∀ i j, B j i ≠ 0 → S i j = A⁻¹ i j) :
    (A⁻¹ * B).trace = (S * B).trace := by
  simp only [Matrix.trace, diag_apply, Matrix.mul_apply]
  refine Finset.sum_congr rfl fun i _ ↦ Finset.sum_congr rfl fun j _ ↦ ?_
  by_cases e : B j i = 0
  · simp [e]
  · rw [h i j e]

omit [DecidableEq n] in
/-- No direction is free when the kernel is trivial. -/
theorem empty_kernel [IsEmpty k] (A : Matrix n n K) (Z : Matrix n k K) :
    restrictedInverse A Z = 0 ∧ (Zᴴ * A * Z).det = 1 := by
  refine ⟨?_, det_isEmpty⟩
  ext i j
  simp [restrictedInverse, Matrix.mul_apply]

section Frame

omit [Fintype n] [DecidableEq r] [DecidableEq k] in
/-- An orthonormal splitting of the space into the range of `Q` and the range of `Z`. -/
private lemma frame_left (Q : Matrix n r K) (Z : Matrix n k K) (h : Q * Qᴴ + Z * Zᴴ = 1) :
    fromCols Q Z * fromRows Qᴴ Zᴴ = 1 := by
  rw [fromCols_mul_fromRows, h]

omit [DecidableEq n] [Fintype r] [Fintype k] in
private lemma frame_right (Q : Matrix n r K) (Z : Matrix n k K)
    (hQ : Qᴴ * Q = 1) (hZ : Zᴴ * Z = 1) (hQZ : Qᴴ * Z = 0) :
    fromRows Qᴴ Zᴴ * fromCols Q Z = 1 := by
  have hZQ : Zᴴ * Q = 0 := by simpa using congrArg conjTranspose hQZ
  rw [fromRows_mul_fromCols, hQ, hZ, hQZ, hZQ, fromBlocks_one]

variable (A : Matrix n n K) (Q : Matrix n r K) (Z : Matrix n k K)

/-- Shifting the removed directions by `γ` gives an invertible matrix whose inverse is the
restricted inverse on the kernel and `1 / γ` outside it. -/
theorem shifted_inverse (hQ : Qᴴ * Q = 1) (hZ : Zᴴ * Z = 1) (hQZ : Qᴴ * Z = 0)
    (h : Q * Qᴴ + Z * Zᴴ = 1) (hA : IsUnit (Zᴴ * A * Z).det) (γ : K) (hγ : γ ≠ 0) :
    let M := Z * Zᴴ * A * (Z * Zᴴ) + γ • (Q * Qᴴ)
    M * (restrictedInverse A Z + γ⁻¹ • (Q * Qᴴ)) = 1 ∧
      restrictedInverse A Z = Z * Zᴴ * M⁻¹ * (Z * Zᴴ) := by
  intro M
  have hZQ : Zᴴ * Q = 0 := by simpa using congrArg conjTranspose hQZ
  have hzx : Zᴴ * restrictedInverse A Z = (Zᴴ * A * Z)⁻¹ * Zᴴ := by
    rw [restrictedInverse, Matrix.mul_assoc Z, ← Matrix.mul_assoc Zᴴ, hZ, Matrix.one_mul]
  have hqx : Qᴴ * restrictedInverse A Z = 0 := annihilate A Z Qᴴ hQZ
  have hone : M * (restrictedInverse A Z + γ⁻¹ • (Q * Qᴴ)) = 1 := by
    have e₁ : Z * Zᴴ * A * (Z * Zᴴ) * restrictedInverse A Z = Z * Zᴴ := by
      calc
        _ = Z * (Zᴴ * A * Z * (Zᴴ * restrictedInverse A Z)) := by simp only [Matrix.mul_assoc]
        _ = _ := by rw [hzx, mul_nonsing_inv_cancel_left _ _ hA]
    have e₂ : Z * Zᴴ * A * (Z * Zᴴ) * (Q * Qᴴ) = 0 := by
      calc
        _ = Z * Zᴴ * A * Z * (Zᴴ * Q) * Qᴴ := by simp only [Matrix.mul_assoc]
        _ = _ := by rw [hZQ, Matrix.mul_zero, Matrix.zero_mul]
    have e₃ : Q * Qᴴ * restrictedInverse A Z = 0 := by
      rw [Matrix.mul_assoc, hqx, Matrix.mul_zero]
    have e₄ : Q * Qᴴ * (Q * Qᴴ) = Q * Qᴴ := by
      rw [Matrix.mul_assoc, ← Matrix.mul_assoc Qᴴ, hQ, Matrix.one_mul]
    simp only [M, Matrix.add_mul, Matrix.mul_add, Matrix.smul_mul, Matrix.mul_smul, e₁, e₂, e₃,
      e₄, smul_zero, add_zero, zero_add, smul_smul, inv_mul_cancel₀ hγ,
      one_smul]
    rw [add_comm, h]
  refine ⟨hone, ?_⟩
  rw [inv_eq_right_inv hone]
  have f₁ : Z * Zᴴ * restrictedInverse A Z * (Z * Zᴴ) = restrictedInverse A Z := by
    calc
      _ = Z * (Zᴴ * restrictedInverse A Z) * (Z * Zᴴ) := by simp only [Matrix.mul_assoc]
      _ = Z * (Zᴴ * A * Z)⁻¹ * (Zᴴ * Z) * Zᴴ := by rw [hzx]; simp only [Matrix.mul_assoc]
      _ = _ := by rw [hZ, Matrix.mul_one]; rfl
  have f₂ : Z * Zᴴ * (Q * Qᴴ) = 0 := by
    rw [Matrix.mul_assoc, ← Matrix.mul_assoc Zᴴ, hZQ, Matrix.zero_mul, Matrix.mul_zero]
  rw [Matrix.mul_add, Matrix.add_mul, f₁, Matrix.mul_smul, f₂, smul_zero, Matrix.zero_mul,
    add_zero]

/-- The shift multiplies the determinant on the kernel by `γ` once for each removed
direction. -/
theorem shifted_det (hQ : Qᴴ * Q = 1) (hZ : Zᴴ * Z = 1) (hQZ : Qᴴ * Z = 0)
    (h : Q * Qᴴ + Z * Zᴴ = 1) (γ : K) :
    (Z * Zᴴ * A * (Z * Zᴴ) + γ • (Q * Qᴴ)).det =
      γ ^ Fintype.card r * (Zᴴ * A * Z).det := by
  have e : Z * Zᴴ * A * (Z * Zᴴ) + γ • (Q * Qᴴ) =
      fromCols Q Z * fromBlocks (γ • (1 : Matrix r r K)) 0 0 (Zᴴ * A * Z) * fromRows Qᴴ Zᴴ := by
    rw [fromCols_mul_fromBlocks, fromCols_mul_fromRows]
    simp only [Matrix.mul_zero, add_zero, zero_add, Matrix.mul_smul, Matrix.mul_one,
      Matrix.smul_mul, Matrix.mul_assoc]
    rw [add_comm]
  rw [e, det_conj_of_mul_eq_one (frame_left Q Z h) (frame_right Q Z hQ hZ hQZ),
    det_fromBlocks_zero₂₁, det_smul, det_one, mul_one]

variable (E : Matrix n q K) [Fintype q] [DecidableEq q]

private lemma ground_restricted (G : Matrix n n K) (hZ : Zᴴ * Z = 1) (hQZ : Qᴴ * Z = 0)
    (h : Q * Qᴴ + Z * Zᴴ = 1) (hG : IsUnit G.det) (hS : IsUnit (Qᴴ * G⁻¹ * Q).det) :
    let N := G⁻¹ - G⁻¹ * Q * (Qᴴ * G⁻¹ * Q)⁻¹ * (Qᴴ * G⁻¹)
    Zᴴ * G * Z * (Zᴴ * N * Z) = 1 ∧ N = Z * (Zᴴ * N * Z) * Zᴴ := by
  intro N
  have hZQ : Zᴴ * Q = 0 := by simpa using congrArg conjTranspose hQZ
  have hl : Qᴴ * N = 0 := by
    have e : Qᴴ * N = Qᴴ * G⁻¹ -
        Qᴴ * G⁻¹ * Q * (Qᴴ * G⁻¹ * Q)⁻¹ * (Qᴴ * G⁻¹) := by
      simp only [N, Matrix.mul_sub, Matrix.mul_assoc]
    rw [e, mul_nonsing_inv _ hS, Matrix.one_mul, sub_self]
  have hr : N * Q = 0 := by
    have e : N * Q = G⁻¹ * Q -
        G⁻¹ * Q * ((Qᴴ * G⁻¹ * Q)⁻¹ * (Qᴴ * G⁻¹ * Q)) := by
      simp only [N, Matrix.sub_mul, Matrix.mul_assoc]
    rw [e, nonsing_inv_mul _ hS, Matrix.mul_one, sub_self]
  have hg : Zᴴ * (G * N) = Zᴴ := by
    have e : Zᴴ * (G * N) = Zᴴ * (G * G⁻¹) -
        Zᴴ * (G * G⁻¹) * Q * (Qᴴ * G⁻¹ * Q)⁻¹ * (Qᴴ * G⁻¹) := by
      simp only [N, Matrix.mul_sub, Matrix.mul_assoc]
    rw [e, mul_nonsing_inv _ hG, Matrix.mul_one, hZQ, Matrix.zero_mul, Matrix.zero_mul, sub_zero]
  have hzl : Z * Zᴴ * N = N := by
    have e := congrArg (· * N) h
    simpa [Matrix.add_mul, Matrix.mul_assoc, hl] using e
  have hzr : N * (Z * Zᴴ) = N := by
    have e := congrArg (N * ·) h
    simpa [Matrix.mul_add, ← Matrix.mul_assoc, hr] using e
  constructor
  · calc
      _ = Zᴴ * (G * (Z * Zᴴ * N)) * Z := by simp only [Matrix.mul_assoc]
      _ = _ := by rw [hzl, hg, hZ]
  · calc
      _ = Z * Zᴴ * N * (Z * Zᴴ) := by rw [hzl, hzr]
      _ = _ := by simp only [Matrix.mul_assoc]

/-- Anchor `A` by any columns `E` that make `G = A + E Eᴴ` invertible. Two small matrices
then impose the constraint and take the anchor out again, without an error from either. -/
theorem grounded_inverse (hZ : Zᴴ * Z = 1) (hQZ : Qᴴ * Z = 0)
    (h : Q * Qᴴ + Z * Zᴴ = 1) :
    let G := A + E * Eᴴ
    let S := Qᴴ * G⁻¹ * Q
    let N := G⁻¹ - G⁻¹ * Q * S⁻¹ * (Qᴴ * G⁻¹)
    let H := 1 - Eᴴ * (N * E)
    IsUnit G.det → IsUnit S.det → IsUnit H.det →
      IsUnit (Zᴴ * A * Z).det ∧
        restrictedInverse A Z = N + N * E * H⁻¹ * (Eᴴ * N) := by
  intro G S N H hG hS hH
  obtain ⟨hinv, hN⟩ := ground_restricted Q Z G hZ hQZ h hG hS
  change Zᴴ * G * Z * (Zᴴ * N * Z) = 1 at hinv
  change N = Z * (Zᴴ * N * Z) * Zᴴ at hN
  set W := Zᴴ * N * Z with hW
  have hA : Zᴴ * A * Z = Zᴴ * G * Z - Zᴴ * E * (Eᴴ * Z) := by
    simp only [G, Matrix.mul_add, Matrix.add_mul, Matrix.mul_assoc, add_sub_cancel_right]
  have hHW : Eᴴ * Z * (W * (Zᴴ * E)) = 1 - H := by
    simp only [H, sub_sub_cancel]
    conv_rhs => rw [hN]
    simp only [Matrix.mul_assoc]
  have hone : Zᴴ * A * Z * (W + W * (Zᴴ * E) * H⁻¹ * (Eᴴ * Z * W)) = 1 := by
    have e₁ : Zᴴ * G * Z * (W * (Zᴴ * E) * H⁻¹ * (Eᴴ * Z * W)) =
        Zᴴ * E * H⁻¹ * (Eᴴ * Z * W) := by
      calc
        _ = Zᴴ * G * Z * W * (Zᴴ * E * H⁻¹ * (Eᴴ * Z * W)) := by simp only [Matrix.mul_assoc]
        _ = _ := by rw [hinv, Matrix.one_mul]
    have e₂ : Zᴴ * E * (Eᴴ * Z) * (W * (Zᴴ * E) * H⁻¹ * (Eᴴ * Z * W)) =
        Zᴴ * E * H⁻¹ * (Eᴴ * Z * W) - Zᴴ * E * (Eᴴ * Z * W) := by
      calc
        _ = Zᴴ * E * (Eᴴ * Z * (W * (Zᴴ * E)) * H⁻¹) * (Eᴴ * Z * W) := by
          simp only [Matrix.mul_assoc]
        _ = _ := by
          rw [hHW, Matrix.sub_mul, Matrix.one_mul, mul_nonsing_inv _ hH, Matrix.mul_sub,
            Matrix.sub_mul, Matrix.mul_one]
    rw [hA, Matrix.sub_mul, Matrix.mul_add (Zᴴ * G * Z), Matrix.mul_add (Zᴴ * E * (Eᴴ * Z)),
      hinv, e₁, e₂]
    simp only [Matrix.mul_assoc]
    abel
  have hunit : IsUnit (Zᴴ * A * Z).det := by
    have e := congrArg det hone
    rw [det_mul, det_one] at e
    exact IsUnit.of_mul_eq_one _ e
  refine ⟨hunit, ?_⟩
  rw [restrictedInverse, inv_eq_right_inv hone]
  conv_rhs => rw [hN]
  simp only [Matrix.mul_add, Matrix.add_mul, Matrix.mul_assoc]

/-- The determinant on the kernel is a product over the anchored matrix and the two small
ones. -/
theorem grounded_det (hQ : Qᴴ * Q = 1) (hZ : Zᴴ * Z = 1) (hQZ : Qᴴ * Z = 0)
    (h : Q * Qᴴ + Z * Zᴴ = 1) :
    let G := A + E * Eᴴ
    let S := Qᴴ * G⁻¹ * Q
    let N := G⁻¹ - G⁻¹ * Q * S⁻¹ * (Qᴴ * G⁻¹)
    let H := 1 - Eᴴ * (N * E)
    IsUnit G.det → IsUnit S.det → (Zᴴ * A * Z).det = G.det * S.det * H.det := by
  intro G S N H hG hS
  obtain ⟨hinv, hN⟩ := ground_restricted Q Z G hZ hQZ h hG hS
  change Zᴴ * G * Z * (Zᴴ * N * Z) = 1 at hinv
  change N = Z * (Zᴴ * N * Z) * Zᴴ at hN
  have hZQ : Zᴴ * Q = 0 := by simpa using congrArg conjTranspose hQZ
  set W := Zᴴ * N * Z with hW
  have hsmall : (Zᴴ * A * Z).det = (Zᴴ * G * Z).det * H.det := by
    have e : Zᴴ * A * Z = Zᴴ * G * Z * (1 - W * (Zᴴ * E) * (Eᴴ * Z)) := by
      symm
      calc
        _ = Zᴴ * G * Z - Zᴴ * G * Z * W * (Zᴴ * E * (Eᴴ * Z)) := by
          rw [Matrix.mul_sub (Zᴴ * G * Z), Matrix.mul_one]
          simp only [Matrix.mul_assoc]
        _ = _ := by
          rw [hinv, Matrix.one_mul]
          simp only [G, Matrix.mul_add, Matrix.add_mul, Matrix.mul_assoc, add_sub_cancel_right]
    have f : H = 1 - Eᴴ * Z * (W * (Zᴴ * E)) := by
      simp only [H]
      conv_lhs => rw [hN]
      simp only [Matrix.mul_assoc]
    rw [e, det_mul, det_one_sub_mul_comm, ← f]
  have hcomp : G.det * S.det = (Zᴴ * G * Z).det := by
    have hl := frame_left Q Z h
    have hr := frame_right Q Z hQ hZ hQZ
    have e : fromRows Qᴴ Zᴴ * G * fromCols Q Z *
        fromBlocks S 0 (Zᴴ * G⁻¹ * Q) (1 : Matrix k k K) =
          fromBlocks 1 (Qᴴ * G * Z) 0 (Zᴴ * G * Z) := by
      rw [Matrix.mul_assoc _ (fromCols Q Z), fromCols_mul_fromBlocks]
      have c : Q * S + Z * (Zᴴ * G⁻¹ * Q) = G⁻¹ * Q := by
        have := congrArg (· * (G⁻¹ * Q)) h
        simpa [S, Matrix.add_mul, Matrix.mul_assoc] using this
      rw [c, Matrix.mul_zero, zero_add, Matrix.mul_one, Matrix.mul_assoc, Matrix.mul_fromCols,
        ← Matrix.mul_assoc G, mul_nonsing_inv _ hG, Matrix.one_mul, fromRows_mul_fromCols, hQ, hZQ]
      simp only [Matrix.mul_assoc]
    have d := congrArg det e
    rwa [det_mul, det_conj_of_mul_eq_one hr hl, det_fromBlocks_zero₁₂, det_fromBlocks_zero₂₁,
      det_one, det_one, mul_one, one_mul] at d
  rw [hsmall, hcomp]

omit [DecidableEq n] [StarRing K] in
private lemma trace_cycle {p : Type*} [Fintype p] (U : Matrix n p K) (R : Matrix p p K)
    (V : Matrix p n K) (B : Matrix n n K) :
    (U * R * V * B).trace = (R * (V * (B * U))).trace := by
  rw [Matrix.mul_assoc, Matrix.mul_assoc, trace_mul_comm]
  simp only [Matrix.mul_assoc]

/-- A trace against the restricted inverse needs the two small matrices and one action. -/
theorem grounded_trace (hZ : Zᴴ * Z = 1) (hQZ : Qᴴ * Z = 0)
    (h : Q * Qᴴ + Z * Zᴴ = 1) (B : Matrix n n K) :
    let G := A + E * Eᴴ
    let S := Qᴴ * G⁻¹ * Q
    let N := G⁻¹ - G⁻¹ * Q * S⁻¹ * (Qᴴ * G⁻¹)
    let H := 1 - Eᴴ * (N * E)
    IsUnit G.det → IsUnit S.det → IsUnit H.det →
      (restrictedInverse A Z * B).trace =
        (G⁻¹ * B).trace - (S⁻¹ * (Qᴴ * G⁻¹ * (B * (G⁻¹ * Q)))).trace +
          (H⁻¹ * (Eᴴ * N * (B * (N * E)))).trace := by
  intro G S N H hG hS hH
  have hN : (N * B).trace = (G⁻¹ * B).trace -
      (G⁻¹ * Q * S⁻¹ * (Qᴴ * G⁻¹) * B).trace := by
    rw [← trace_sub, ← Matrix.sub_mul]
  rw [(grounded_inverse A Q Z E hZ hQZ h hG hS hH).2, Matrix.add_mul, trace_add]
  change (N * B).trace + (N * E * H⁻¹ * (Eᴴ * N) * B).trace = _
  rw [hN, trace_cycle (G⁻¹ * Q), trace_cycle (N * E)]

end Frame

section Bordered

variable (A : Matrix n n K) (C : Matrix r n K) (Z : Matrix n k K)

/-- For `C` of full row rank, the bordered determinant is the one on the kernel times the
Gram determinant of the constraint, with one sign for each row. -/
theorem bordered_det (hZ : Zᴴ * Z = 1) (hCZ : C * Z = 0)
    (hC : IsUnit (C * Cᴴ).det) (h : Cᴴ * (C * Cᴴ)⁻¹ * C + Z * Zᴴ = 1) :
    (fromBlocks A Cᴴ C 0).det =
      (-1) ^ Fintype.card r * (Zᴴ * A * Z).det * (C * Cᴴ).det := by
  have hZC : Zᴴ * Cᴴ = 0 := by simpa using congrArg conjTranspose hCZ
  set P := Cᴴ * (C * Cᴴ)⁻¹ with hP
  have hCP : C * P = 1 := by rw [hP, ← Matrix.mul_assoc, mul_nonsing_inv _ hC]
  have hZP : Zᴴ * P = 0 := by rw [hP, ← Matrix.mul_assoc, hZC, Matrix.zero_mul]
  have hPC : (P * C)ᴴ = P * C := by
    rw [hP, conjTranspose_mul, conjTranspose_mul, conjTranspose_conjTranspose,
      conjTranspose_nonsing_inv, conjTranspose_mul, conjTranspose_conjTranspose, Matrix.mul_assoc]
  have hPP : Cᴴ * Pᴴ = P * C := by rw [← conjTranspose_mul, hPC]
  -- Row and column operations replace `A` by its compression and `Cᴴ C`.
  let M := Z * (Zᴴ * A * Z) * Zᴴ + Cᴴ * C
  have hred : (fromBlocks A Cᴴ C 0).det = (fromBlocks M Cᴴ C 0).det := by
    have e : fromBlocks M Cᴴ C 0 =
        fromBlocks (1 : Matrix n n K) (Cᴴ - A * P) 0 (1 : Matrix r r K) *
          fromBlocks A Cᴴ C 0 *
            fromBlocks (1 : Matrix n n K) 0 (-(Pᴴ * A * (Z * Zᴴ))) (1 : Matrix r r K) := by
      have a₁ : A * (P * C) = A - A * (Z * Zᴴ) := by
        rw [← eq_sub_iff_add_eq] at h
        rw [h, Matrix.mul_sub, Matrix.mul_one]
      have a₂ : Cᴴ * (Pᴴ * A * (Z * Zᴴ)) = A * (Z * Zᴴ) - Z * Zᴴ * A * (Z * Zᴴ) := by
        calc
          _ = Cᴴ * Pᴴ * (A * (Z * Zᴴ)) := by simp only [Matrix.mul_assoc]
          _ = _ := by
            rw [hPP, eq_sub_iff_add_eq.mpr h, Matrix.sub_mul, Matrix.one_mul]
            simp only [Matrix.mul_assoc]
      simp only [fromBlocks_multiply, Matrix.one_mul, Matrix.mul_one, Matrix.zero_mul,
        Matrix.mul_zero, add_zero, zero_add]
      congr 1
      rw [Matrix.mul_neg, a₂, Matrix.sub_mul, Matrix.mul_assoc A P C, a₁]
      simp only [M, Matrix.mul_assoc]
      abel
    rw [e, det_mul, det_mul, det_fromBlocks_zero₂₁, det_fromBlocks_zero₁₂]
    simp
  have hMP : M * P = Cᴴ := by
    simp only [M, Matrix.add_mul, Matrix.mul_assoc, hZP, hCP, Matrix.mul_zero, Matrix.mul_one,
      zero_add]
  have hsplit : (fromBlocks M Cᴴ C 0).det = M.det * (-1) ^ Fintype.card r := by
    have e : fromBlocks M Cᴴ C 0 * fromBlocks (1 : Matrix n n K) (-P) 0 (1 : Matrix r r K) =
        fromBlocks M 0 C (-1) := by
      simp [fromBlocks_multiply, hMP, hCP]
    have d := congrArg det e
    rw [det_mul, det_fromBlocks_zero₂₁, det_fromBlocks_zero₁₂, det_one, det_one, mul_one,
      mul_one, det_neg, det_one, mul_one] at d
    exact d
  have hM : M.det = (C * Cᴴ).det * (Zᴴ * A * Z).det := by
    have e : M = fromCols P Z * fromBlocks (C * Cᴴ * (C * Cᴴ)) 0 0 (Zᴴ * A * Z) *
        fromRows Pᴴ Zᴴ := by
      rw [fromCols_mul_fromBlocks, fromCols_mul_fromRows]
      have c : P * (C * Cᴴ * (C * Cᴴ)) * Pᴴ = Cᴴ * C := by
        have u : P * (C * Cᴴ) = Cᴴ := by rw [hP, nonsing_inv_mul_cancel_right _ _ hC]
        have v : C * Cᴴ * Pᴴ = C := by
          simpa [conjTranspose_mul] using congrArg conjTranspose u
        rw [← Matrix.mul_assoc, u, Matrix.mul_assoc, v]
      simp only [Matrix.mul_zero, add_zero, zero_add, c, M]
      rw [add_comm]
    have l : fromCols P Z * fromRows C Zᴴ = 1 := by rw [fromCols_mul_fromRows, h]
    have s : fromRows C Zᴴ * fromCols P Z = 1 := by
      rw [fromRows_mul_fromCols, hCP, hCZ, hZP, hZ, fromBlocks_one]
    have g : fromRows Pᴴ Zᴴ = fromBlocks (C * Cᴴ)⁻¹ 0 0 1 * fromRows C Zᴴ := by
      rw [fromBlocks_mul_fromRows]
      simp [hP, conjTranspose_mul, conjTranspose_nonsing_inv]
    rw [e, g, ← Matrix.mul_assoc, Matrix.mul_assoc (fromCols P Z), det_conj_of_mul_eq_one l s,
      fromBlocks_multiply]
    simp only [Matrix.mul_zero, Matrix.zero_mul, add_zero, zero_add, Matrix.mul_one,
      mul_nonsing_inv_cancel_right _ _ hC]
    rw [det_fromBlocks_zero₂₁]
  rw [hred, hsplit, hM]
  ring

private lemma bordered_inverse (hCZ : C * Z = 0) (hC : IsUnit (C * Cᴴ).det)
    (h : Cᴴ * (C * Cᴴ)⁻¹ * C + Z * Zᴴ = 1) (hA : IsUnit (Zᴴ * A * Z).det) :
    let P := Cᴴ * (C * Cᴴ)⁻¹
    let X := restrictedInverse A Z
    fromBlocks A Cᴴ C 0 *
      fromBlocks X ((1 - X * A) * P) (Pᴴ * (1 - A * X)) (-(Pᴴ * (A - A * X * A) * P)) = 1 := by
  intro P X
  have hCP : C * P = 1 := by simp only [P, ← Matrix.mul_assoc, mul_nonsing_inv _ hC]
  have hPC : Cᴴ * Pᴴ = P * C := by
    simp only [P, conjTranspose_mul, conjTranspose_conjTranspose, conjTranspose_nonsing_inv,
      Matrix.mul_assoc]
  have hCX : C * X = 0 := annihilate A Z C hCZ
  have hp : P * C = 1 - Z * Zᴴ := eq_sub_iff_add_eq.mpr h
  have hz : Z * Zᴴ * (A * X) = Z * Zᴴ := by
    rw [Matrix.mul_assoc, ← Matrix.mul_assoc Zᴴ, compress A Z hA]
  rw [fromBlocks_multiply, ← fromBlocks_one]
  congr 1
  · rw [← Matrix.mul_assoc, hPC, hp, Matrix.mul_sub, Matrix.mul_one, Matrix.sub_mul, hz,
      Matrix.one_mul]
    abel
  · rw [Matrix.mul_neg, ← Matrix.mul_assoc Cᴴ, ← Matrix.mul_assoc Cᴴ, hPC, hp,
      ← Matrix.mul_assoc, ← sub_eq_add_neg, ← Matrix.sub_mul]
    have e : A * (1 - X * A) - (1 - Z * Zᴴ) * (A - A * X * A) = 0 := by
      have f : Z * Zᴴ * (A * X * A) = Z * Zᴴ * A := by
        rw [← Matrix.mul_assoc, hz]
      simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, Matrix.one_mul, f]
      simp only [Matrix.mul_assoc]
      abel
    rw [e, Matrix.zero_mul]
  · rw [hCX, Matrix.zero_mul, add_zero]
  · rw [← Matrix.mul_assoc, Matrix.mul_sub, Matrix.mul_one, ← Matrix.mul_assoc C X, hCX,
      Matrix.zero_mul, sub_zero, hCP, Matrix.zero_mul, add_zero]

omit [DecidableEq m] in
/-- Anchor a singular block `A = G - E Eᴴ` of a bordered system by columns `E` that make
`G` invertible. The small system decides the second block row and takes `E` out again, so
neither `A` nor the corner `D` has to be invertible. -/
theorem anchored_solution {p q : Type*} [Fintype q] [DecidableEq q] (G : Matrix n n K)
    (E : Matrix n q K) (B : Matrix n m K) (C : Matrix m n K) (D : Matrix m m K)
    (b : Matrix n p K) (d y : Matrix m p K) (w : Matrix q p K) (hG : IsUnit G.det)
    (h : (fromBlocks D 0 0 1 - fromRows C Eᴴ * G⁻¹ * fromCols B E) * fromRows y w =
      fromRows d 0 - fromRows C Eᴴ * (G⁻¹ * b)) :
    let x := G⁻¹ * (b - fromCols B E * fromRows y w)
    (G - E * Eᴴ) * x + B * y = b ∧ C * x + D * y = d := by
  intro x
  have hx : G * x = b - (B * y + E * w) := by
    simp only [x, fromCols_mul_fromRows]
    rw [← Matrix.mul_assoc, mul_nonsing_inv _ hG, Matrix.one_mul]
  have e : fromRows (D * y) w = fromRows (d - C * x) (-(Eᴴ * x)) := by
    have e₁ : fromBlocks D 0 0 1 * fromRows y w = fromRows (D * y) w := by
      rw [fromBlocks_mul_fromRows]
      simp
    have e₂ : fromRows (d - C * x) (-(Eᴴ * x)) = fromRows d 0 - fromRows C Eᴴ * x := by
      rw [fromRows_mul]
      ext (i | i) j <;> simp
    rw [← e₁, e₂]
    simp only [x, Matrix.mul_sub]
    rw [Matrix.sub_mul, sub_eq_iff_eq_add] at h
    rw [h]
    simp only [Matrix.mul_assoc]
    abel
  obtain ⟨h₁, h₂⟩ := fromRows_inj e
  constructor
  · rw [Matrix.sub_mul, hx, h₂, Matrix.mul_neg, Matrix.mul_assoc]
    abel
  · rw [h₁]
    abel

/-- The determinant that belongs to `anchored_solution`. Eliminating the identity block of
the enlarged matrix gives the bordered one, and eliminating `G` gives the small one. -/
theorem anchored_det {q : Type*} [Fintype q] [DecidableEq q] (G : Matrix n n K)
    (E : Matrix n q K) (B : Matrix n m K) (C : Matrix m n K) (D : Matrix m m K)
    (hG : IsUnit G.det) :
    (fromBlocks (G - E * Eᴴ) B C D).det =
      G.det * (fromBlocks D 0 0 1 - fromRows C Eᴴ * G⁻¹ * fromCols B E).det := by
  let := invertibleOfIsUnitDet G hG
  have e : fromBlocks G (fromCols B E) (fromRows C Eᴴ) (fromBlocks D 0 0 1) =
      (fromBlocks (fromBlocks G B C D) (fromRows E 0) (fromCols Eᴴ 0)
        (1 : Matrix q q K)).submatrix (Equiv.sumAssoc n m q).symm (Equiv.sumAssoc n m q).symm := by
    ext (i | i | i) (j | j | j) <;> simp
  have s : fromBlocks G B C D - fromRows E 0 * fromCols Eᴴ 0 =
      fromBlocks (G - E * Eᴴ) B C D := by
    rw [fromRows_mul_fromCols]
    ext (i | i) (j | j) <;> simp
  have d := congrArg det e
  rw [det_submatrix_equiv_self, det_fromBlocks_one₂₂, s, det_fromBlocks₁₁,
    invOf_eq_nonsing_inv] at d
  exact d.symm

end Bordered

section Definite

variable {F : Type*} [RCLike F]

omit [DecidableEq n] in
/-- The restricted inverse of a Hermitian matrix is Hermitian. -/
theorem hermitian_restriction (A : Matrix n n K) (Z : Matrix n k K) (hA : A.IsHermitian) :
    (restrictedInverse A Z).IsHermitian :=
  isHermitian_mul_mul_conjTranspose Z (isHermitian_conjTranspose_mul_mul Z hA).inv

omit [DecidableEq n] in
/-- The restricted inverse of a positive semidefinite matrix is positive semidefinite. -/
theorem semidefinite_restriction (A : Matrix n n F) (Z : Matrix n k F) (hA : A.PosSemidef) :
    (restrictedInverse A Z).PosSemidef :=
  (hA.conjTranspose_mul_mul_same Z).inv.mul_mul_conjTranspose_same Z

omit [DecidableEq n] [DecidableEq r] in
/-- The shifted compression of a Hermitian matrix is Hermitian. -/
theorem hermitian_shift (A R : Matrix n n K) (Q : Matrix n r K) (hA : A.IsHermitian)
    (hR : R.IsHermitian) (γ : K) (hγ : IsSelfAdjoint γ) :
    (R * A * R + γ • (Q * Qᴴ)).IsHermitian := by
  have h := isHermitian_mul_mul_conjTranspose R hA
  rw [hR.eq] at h
  exact h.add ((isHermitian_mul_conjTranspose_self Q).smul hγ)

omit [DecidableEq r] in
/-- A positive shift of the removed directions makes a positive semidefinite matrix
positive definite when no null direction is left on the kernel. -/
theorem definite_shift (A R : Matrix n n F) (Q : Matrix n r F) (hA : A.PosSemidef)
    (hR : R.IsHermitian) (γ : F) (hγ : 0 ≤ γ)
    (hu : IsUnit (R * A * R + γ • (Q * Qᴴ))) : (R * A * R + γ • (Q * Qᴴ)).PosDef := by
  have h := hA.mul_mul_conjTranspose_same R
  rw [hR.eq] at h
  exact (h.add ((posSemidef_self_mul_conjTranspose Q).smul hγ)).posDef_iff_isUnit.mpr hu

omit [DecidableEq n] in
private lemma injective_of_isometry {q : Type*} [Fintype q] [DecidableEq q]
    {V : Matrix n q F} (hV : Vᴴ * V = 1) : Function.Injective V.mulVec := by
  intro x y e
  have := congrArg (Vᴴ *ᵥ ·) e
  simpa [mulVec_mulVec, hV] using this

/-- The last small matrix decides whether `A` is positive definite on the kernel. -/
theorem grounded_definite {q : Type*} [Fintype q] [DecidableEq q] (A : Matrix n n F)
    (Q : Matrix n r F) (Z : Matrix n k F) (E : Matrix n q F)
    (hQ : Qᴴ * Q = 1) (hZ : Zᴴ * Z = 1) (hQZ : Qᴴ * Z = 0) (h : Q * Qᴴ + Z * Zᴴ = 1) :
    let G := A + E * Eᴴ
    let S := Qᴴ * G⁻¹ * Q
    let N := G⁻¹ - G⁻¹ * Q * S⁻¹ * (Qᴴ * G⁻¹)
    G.PosDef → ((Zᴴ * A * Z).PosDef ↔ (1 - Eᴴ * (N * E)).PosDef) := by
  intro G S N hG
  have hS : IsUnit S.det := (isUnit_iff_isUnit_det S).mp
    (hG.inv.conjTranspose_mul_mul_same (injective_of_isometry hQ)).isUnit
  have hGd : IsUnit G.det := (isUnit_iff_isUnit_det G).mp hG.isUnit
  obtain ⟨hinv, hN⟩ := ground_restricted Q Z G hZ hQZ h hGd hS
  change Zᴴ * G * Z * (Zᴴ * N * Z) = 1 at hinv
  change N = Z * (Zᴴ * N * Z) * Zᴴ at hN
  have hM : (Zᴴ * G * Z).PosDef := hG.conjTranspose_mul_mul_same (injective_of_isometry hZ)
  have hMd : IsUnit (Zᴴ * G * Z).det := (isUnit_iff_isUnit_det _).mp hM.isUnit
  let : Invertible (Zᴴ * G * Z) := invertibleOfIsUnitDet _ hMd
  let : Invertible (1 : Matrix q q F) := invertibleOne
  have e₁ : Zᴴ * A * Z = Zᴴ * G * Z - Zᴴ * E * (1 : Matrix q q F)⁻¹ * (Zᴴ * E)ᴴ := by
    simp only [inv_one, Matrix.mul_one, conjTranspose_mul, conjTranspose_conjTranspose, G,
      Matrix.mul_add, Matrix.add_mul, Matrix.mul_assoc, add_sub_cancel_right]
  have e₂ : 1 - Eᴴ * (N * E) = 1 - (Zᴴ * E)ᴴ * (Zᴴ * G * Z)⁻¹ * (Zᴴ * E) := by
    rw [inv_eq_right_inv hinv]
    conv_lhs => rw [hN]
    simp only [conjTranspose_mul, conjTranspose_conjTranspose, Matrix.mul_assoc]
  have hdet := grounded_det A Q Z E hQ hZ hQZ h hGd hS
  change (Zᴴ * A * Z).det = G.det * S.det * (1 - Eᴴ * (N * E)).det at hdet
  have hunit : IsUnit (Zᴴ * A * Z) ↔ IsUnit (1 - Eᴴ * (N * E)) := by
    rw [isUnit_iff_isUnit_det, isUnit_iff_isUnit_det (1 - _), hdet, IsUnit.mul_iff, IsUnit.mul_iff]
    exact and_iff_right ⟨hGd, hS⟩
  have hsemi : (Zᴴ * A * Z).PosSemidef ↔ (1 - Eᴴ * (N * E)).PosSemidef := by
    rw [e₁, e₂, ← PosDef.fromBlocks₁₁ (Zᴴ * E) 1 hM,
      ← PosDef.fromBlocks₂₂ (Zᴴ * G * Z) (Zᴴ * E)
        (PosDef.one : (1 : Matrix q q F).PosDef)]
  exact ⟨fun p ↦ (hsemi.mp p.posSemidef).posDef_iff_isUnit.mpr (hunit.mp p.isUnit),
    fun p ↦ (hsemi.mpr p.posSemidef).posDef_iff_isUnit.mpr (hunit.mpr p.isUnit)⟩

end Definite

section Derivative

variable {F : Type*} [RCLike F]

omit [Fintype n] [DecidableEq n] [Fintype r] [DecidableEq r] in
private lemma deriv_adjoint {C : ℝ → Matrix r n F} {D : Matrix r n F} {t : ℝ}
    (h : HasMatrixDerivAt C D t) : HasMatrixDerivAt (fun u ↦ (C u)ᴴ) Dᴴ t :=
  fun i j ↦ (h j i).star

omit [DecidableEq n] [DecidableEq m] in
/-- Differentiating both block rows along a solution curve gives a bordered system for its
velocity, with the original coefficients. Its solution formula pairs a cotangent with one
adjoint solve. -/
theorem sensitivity (A : ℝ → Matrix n n F) (C : ℝ → Matrix m n F) (b x : ℝ → Matrix n p F)
    (d l : ℝ → Matrix m p F) (dA : Matrix n n F) (dC : Matrix m n F) (db dx : Matrix n p F)
    (dd dl : Matrix m p F) (t : ℝ) [Fintype p]
    (hA : HasMatrixDerivAt A dA t) (hC : HasMatrixDerivAt C dC t)
    (hb : HasMatrixDerivAt b db t) (hx : HasMatrixDerivAt x dx t)
    (hd : HasMatrixDerivAt d dd t) (hl : HasMatrixDerivAt l dl t)
    (first : ∀ u, A u * x u + (C u)ᴴ * l u = b u) (second : ∀ u, C u * x u = d u)
    (P : Matrix n m F) (X : Matrix n n F) (hX : X.IsHermitian) (hAt : (A t).IsHermitian)
    (bar : Matrix n p F) :
    let f := db - dA * x t - dCᴴ * l t
    let g := dd - dC * x t
    let y := X * bar
    (A t * dx + (C t)ᴴ * dl = f ∧ C t * dx = g) ∧
      (barᴴ * (P * g + X * (f - A t * (P * g)))).trace =
        (yᴴ * f).trace + ((Pᴴ * (bar - A t * y))ᴴ * g).trace := by
  intro f g y
  have unique {U V : ℝ → Matrix n p F} {D D' : Matrix n p F} (h : ∀ u, U u = V u)
      (hU : HasMatrixDerivAt U D t) (hV : HasMatrixDerivAt V D' t) : D = D' := by
    ext i j
    exact (hU i j).unique (by simpa only [h] using hV i j)
  have unique' {U V : ℝ → Matrix m p F} {D D' : Matrix m p F} (h : ∀ u, U u = V u)
      (hU : HasMatrixDerivAt U D t) (hV : HasMatrixDerivAt V D' t) : D = D' := by
    ext i j
    exact (hU i j).unique (by simpa only [h] using hV i j)
  have h₁ := unique first
    (Structax.PhiDeriv.deriv_add (deriv_mul hA hx) (deriv_mul (deriv_adjoint hC) hl)) hb
  have h₂ := unique' second (deriv_mul hC hx) hd
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · simp only [f, ← h₁]
    abel
  · simp only [g, ← h₂]
    abel
  · simp only [y, conjTranspose_mul, conjTranspose_sub, conjTranspose_conjTranspose, hX.eq,
      hAt.eq, Matrix.mul_add, Matrix.mul_sub, Matrix.sub_mul, trace_add, trace_sub,
      Matrix.mul_assoc]
    ring

/-- Jacobi's formula for the log magnitude along a differentiable curve. -/
private lemma log_det_curve {q : Type*} [Fintype q] [DecidableEq q]
    (A : ℝ → Matrix q q ℂ) (D : Matrix q q ℂ) (t : ℝ)
    (hA : HasMatrixDerivAt A D t) (h : (A t).det ≠ 0) :
    HasDerivAt (fun u ↦ Real.log ‖(A u).det‖) ((A t)⁻¹ * D).trace.re t := by
  let f : (q → q → ℂ) → ℝ := fun M ↦ Real.log ‖(of M).det‖
  let curve : ℝ → q → q → ℂ := A
  let change : q → q → ℂ := D
  have hdet : Differentiable ℝ (fun M : q → q → ℂ ↦ (of M).det) := by
    simp only [det_apply', of_apply]
    fun_prop
  have hf : DifferentiableAt ℝ f (curve t) :=
    ((hdet (curve t)).norm ℝ h).log (norm_ne_zero_iff.mpr h)
  have hcurve : HasDerivAt curve change t :=
    hasDerivAt_pi.mpr fun i ↦ hasDerivAt_pi.mpr fun j ↦ hA i j
  have hline : HasDerivAt (fun u : ℝ ↦ curve t + u • change) change 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const change).const_add (curve t)
  have hat : curve t + (0 : ℝ) • change = curve t := by rw [zero_smul, add_zero]
  have hvalue : fderiv ℝ f (curve t) change = ((A t)⁻¹ * D).trace.re :=
    (HasFDerivAt.comp_hasDerivAt_of_eq 0 hf.hasFDerivAt hline hat.symm).unique
      (Structax.Derivatives.slogdet (A t) D h).1
  rw [← hvalue]
  exact hf.hasFDerivAt.comp_hasDerivAt t hcurve

private lemma near_unit {q : Type*} [Fintype q] [DecidableEq q] {A : ℝ → Matrix q q ℂ}
    {D : Matrix q q ℂ} {t : ℝ} (hA : HasMatrixDerivAt A D t) (h : (A t).det ≠ 0) :
    ∀ᶠ u in 𝓝 t, (A u).det ≠ 0 := by
  have hij (i j : q) : ContinuousAt (fun u ↦ A u i j) t := (hA i j).continuousAt
  have hdet : ContinuousAt (fun u ↦ (A u).det) t := by
    simp only [det_apply']
    fun_prop
  exact hdet.eventually_ne h

omit [DecidableEq n] in
private lemma trace_blocks {q : Type*} [Fintype q] (A : Matrix n n ℂ) (B : Matrix n q ℂ)
    (C : Matrix q n ℂ) (D : Matrix q q ℂ) :
    (fromBlocks A B C D).trace = A.trace + D.trace := by
  simp [Matrix.trace, Fintype.sum_sum_type]

/-- The log determinant on a moving kernel. `Z u` is any orthonormal basis of the kernel of
`C u`, with no regularity in `u`. The second term is the turn of the kernel, and needs `A`
only through the directions that it couples to the kernel. -/
theorem restricted_det_differential (A : ℝ → Matrix n n ℂ) (C : ℝ → Matrix r n ℂ)
    (Z : ℝ → Matrix n k ℂ) (dA : Matrix n n ℂ) (dC : Matrix r n ℂ) (t bar : ℝ)
    (e : n ≃ r ⊕ k) (hA : HasMatrixDerivAt A dA t) (hC : HasMatrixDerivAt C dC t)
    (hZ : ∀ u, (Z u)ᴴ * Z u = 1) (hCZ : ∀ u, C u * Z u = 0)
    (hAt : (A t).IsHermitian) (hfull : IsUnit (C t * (C t)ᴴ).det)
    (hreg : IsUnit ((Z t)ᴴ * A t * Z t).det) :
    let P := (C t)ᴴ * (C t * (C t)ᴴ)⁻¹
    let X := restrictedInverse (A t) (Z t)
    HasDerivAt (fun u ↦ bar * Real.log ‖((Z u)ᴴ * A u * Z u).det‖)
      (bar * ((X * dA).trace.re - 2 * (dC * (X * (A t * P))).trace.re)) t := by
  intro P X
  apply HasDerivAt.const_mul
  have complete (u : ℝ) (h : IsUnit (C u * (C u)ᴴ).det) :
      (C u)ᴴ * (C u * (C u)ᴴ)⁻¹ * C u + Z u * (Z u)ᴴ = 1 := by
    have hZC : (Z u)ᴴ * (C u)ᴴ = 0 := by simpa using congrArg conjTranspose (hCZ u)
    have s : fromRows (C u) (Z u)ᴴ * fromCols ((C u)ᴴ * (C u * (C u)ᴴ)⁻¹) (Z u) = 1 := by
      rw [fromRows_mul_fromCols, hCZ u, hZ u, ← Matrix.mul_assoc, ← Matrix.mul_assoc, hZC,
        mul_nonsing_inv _ h, Matrix.zero_mul, fromBlocks_one]
    have s' := (mul_eq_one_comm_of_equiv e.symm).mp s
    rwa [fromCols_mul_fromRows] at s'
  have dK : HasMatrixDerivAt (fun u ↦ fromBlocks (A u) (C u)ᴴ (C u) (0 : Matrix r r ℂ))
      (fromBlocks dA dCᴴ dC 0) t := by
    rintro (i | i) (j | j)
    · exact hA i j
    · exact deriv_adjoint hC i j
    · exact hC i j
    · exact hasDerivAt_const t 0
  have dG := deriv_mul hC (deriv_adjoint hC)
  have hK : (fromBlocks (A t) (C t)ᴴ (C t) (0 : Matrix r r ℂ)).det ≠ 0 := by
    rw [bordered_det _ _ _ (hZ t) (hCZ t) hfull (complete t hfull)]
    exact mul_ne_zero (mul_ne_zero (pow_ne_zero _ (by simp)) hreg.ne_zero) hfull.ne_zero
  have heq : (fun u ↦ Real.log ‖((Z u)ᴴ * A u * Z u).det‖) =ᶠ[𝓝 t] fun u ↦
      Real.log ‖(fromBlocks (A u) (C u)ᴴ (C u) (0 : Matrix r r ℂ)).det‖ -
        Real.log ‖(C u * (C u)ᴴ).det‖ := by
    filter_upwards [near_unit dK hK, near_unit dG hfull.ne_zero] with u h₁ h₂
    have hu := bordered_det (A u) (C u) (Z u) (hZ u) (hCZ u) (isUnit_iff_ne_zero.mpr h₂)
      (complete u (isUnit_iff_ne_zero.mpr h₂))
    have h₃ : ((Z u)ᴴ * A u * Z u).det ≠ 0 := fun h ↦ h₁ (by rw [hu, h]; ring)
    rw [hu, norm_mul, norm_mul, norm_pow, norm_neg, norm_one, one_pow, one_mul,
      Real.log_mul (norm_ne_zero_iff.mpr h₃) (norm_ne_zero_iff.mpr h₂), add_sub_cancel_right]
  refine HasDerivAt.congr_of_eventuallyEq ?_ heq
  convert (log_det_curve _ _ t dK hK).sub (log_det_curve _ _ t dG hfull.ne_zero) using 1
  have hX : Xᴴ = X := (hermitian_restriction (A t) (Z t) hAt).eq
  have hinv := inv_eq_right_inv
    (bordered_inverse (A t) (C t) (Z t) (hCZ t) hfull (complete t hfull) hreg)
  have hconj (M : Matrix n r ℂ) (N : Matrix r n ℂ) : (Mᴴ * Nᴴ).trace.re = (N * M).trace.re := by
    rw [← conjTranspose_mul, trace_conjTranspose]
    simp
  have hgram : ((C t * (C t)ᴴ)⁻¹ * (dC * (C t)ᴴ + C t * dCᴴ)).trace.re =
      2 * (dC * P).trace.re := by
    have e₁ : ((C t * (C t)ᴴ)⁻¹ * (dC * (C t)ᴴ)).trace = (dC * P).trace := by
      rw [trace_mul_comm]
      simp only [P, Matrix.mul_assoc]
    have e₂ : (C t * (C t)ᴴ)⁻¹ * (C t * dCᴴ) = Pᴴ * dCᴴ := by
      simp only [P, conjTranspose_mul, conjTranspose_conjTranspose, conjTranspose_nonsing_inv,
        Matrix.mul_assoc]
    rw [Matrix.mul_add, trace_add, Complex.add_re, e₁, e₂, hconj]
    ring
  have hfirst : ((1 - X * A t) * P * dC).trace.re =
      (dC * P).trace.re - (dC * (X * (A t * P))).trace.re := by
    rw [trace_mul_comm, Matrix.sub_mul, Matrix.one_mul, Matrix.mul_sub, trace_sub, Complex.sub_re]
    simp only [Matrix.mul_assoc]
  have hsecond : (Pᴴ * (1 - A t * X) * dCᴴ).trace.re =
      (dC * P).trace.re - (dC * (X * (A t * P))).trace.re := by
    have e₁ : Pᴴ * (1 - A t * X) = ((1 - X * A t) * P)ᴴ := by
      rw [conjTranspose_mul (1 - X * A t) P, conjTranspose_sub, conjTranspose_mul X, hX, hAt.eq,
        conjTranspose_one]
    rw [e₁, hconj, ← hfirst, trace_mul_comm]
  change _ = ((fromBlocks (A t) (C t)ᴴ (C t) 0)⁻¹ * _).trace.re - _
  rw [hinv, hgram, fromBlocks_multiply, trace_blocks, trace_add, Matrix.mul_zero, add_zero,
    Complex.add_re, Complex.add_re, hfirst, hsecond]
  ring

omit [DecidableEq m] in
/-- The log determinant on a moving kernel when the constraint may have redundant rows.
`Q` is an orthonormal basis of the row space at `t`, so the rank there is the number of its
columns, and the dimension of the kernels keeps it nearby. The two equations for `P` hold
for the pseudoinverse of `C t`. Compressing the rows by `Qᴴ P` leaves every kernel near `t`
and gives a constraint of full row rank, whose derivative pairs with `C t` in the same way. -/
theorem restricted_det_constant_rank (A : ℝ → Matrix n n ℂ) (C : ℝ → Matrix m n ℂ)
    (Z : ℝ → Matrix n k ℂ) (Q : Matrix n r ℂ) (P : Matrix n m ℂ) (dA : Matrix n n ℂ)
    (dC : Matrix m n ℂ) (t bar : ℝ) (e : n ≃ r ⊕ k) (hA : HasMatrixDerivAt A dA t)
    (hC : HasMatrixDerivAt C dC t) (hZ : ∀ u, (Z u)ᴴ * Z u = 1) (hCZ : ∀ u, C u * Z u = 0)
    (hAt : (A t).IsHermitian) (hQ : Qᴴ * Q = 1) (hPC : P * C t = Q * Qᴴ)
    (hP : P * C t * P = P) (hreg : IsUnit ((Z t)ᴴ * A t * Z t).det) :
    let X := restrictedInverse (A t) (Z t)
    HasDerivAt (fun u ↦ bar * Real.log ‖((Z u)ᴴ * A u * Z u).det‖)
      (bar * ((X * dA).trace.re - 2 * (dC * (X * (A t * P))).trace.re)) t := by
  intro X
  have hrow : Qᴴ * P * C t = Qᴴ := by
    rw [Matrix.mul_assoc, hPC, ← Matrix.mul_assoc, hQ, Matrix.one_mul]
  have hD : HasMatrixDerivAt (fun u ↦ Qᴴ * P * C u) (Qᴴ * P * dC) t := by
    have h := deriv_mul (A := fun _ ↦ Qᴴ * P) (E := 0) (fun i j ↦ hasDerivAt_const t _) hC
    simpa only [Matrix.zero_mul, zero_add] using h
  have hgram : Qᴴ * P * C t * (Qᴴ * P * C t)ᴴ = 1 := by
    rw [hrow, conjTranspose_conjTranspose, hQ]
  have h := restricted_det_differential A (fun u ↦ Qᴴ * P * C u) Z dA (Qᴴ * P * dC) t bar e hA
    hD hZ (fun u ↦ by rw [Matrix.mul_assoc, hCZ, Matrix.mul_zero]) hAt
    (by rw [hgram, det_one]; exact isUnit_one) hreg
  simp only [hgram, inv_one, Matrix.mul_one] at h
  simp only [hrow, conjTranspose_conjTranspose] at h
  have htrace : (Qᴴ * P * dC * (X * (A t * Q))).trace = (dC * (X * (A t * P))).trace := by
    calc
      _ = (Qᴴ * (P * dC * (X * (A t * Q)))).trace := by simp only [Matrix.mul_assoc]
      _ = (P * (dC * (X * (A t * (Q * Qᴴ))))).trace := by
        rw [trace_mul_comm]
        simp only [Matrix.mul_assoc]
      _ = (dC * (X * (A t * (Q * Qᴴ * P)))).trace := by
        rw [trace_mul_comm]
        simp only [Matrix.mul_assoc]
      _ = _ := by rw [← hPC, hP]
  rwa [htrace] at h

end Derivative

end Structax.Constrained
