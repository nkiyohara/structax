module

public import Structax.Frechet

public section

open scoped Matrix
open Structax (HasMatrixDerivAt)
open Structax.Functions (newtonMatrix newtonVariation)

namespace Structax.PhiDeriv

/-- A scan returns both its observations and its last boundary. -/
def response {H Y : Type*} : List (H → H × Y) → H → List Y × H
  | [], h => ([], h)
  | step :: rest, h =>
    let next := step h
    let tail := response rest next.1
    (next.2 :: tail.1, tail.2)

/-- Carrying the terminal boundary into the next chunk preserves all observations
and the final state. This identity is independent of the transition representation. -/
theorem boundary_append {H Y : Type*} (first second : List (H → H × Y)) (h : H) :
    response (first ++ second) h =
      let left := response first h
      let right := response second left.2
      (left.1 ++ right.1, right.2) := by
  induction first generalizing h with
  | nil => rfl
  | cons step rest ih => simp [response, ih]

variable {K n m p q : Type*} [RCLike K]

lemma deriv_mul [Fintype m]
    {A : ℝ → Matrix n m K} {B : ℝ → Matrix m p K}
    {E : Matrix n m K} {F : Matrix m p K} {t : ℝ}
    (hA : HasMatrixDerivAt A E t) (hB : HasMatrixDerivAt B F t) :
    HasMatrixDerivAt (fun u ↦ A u * B u) (E * B t + A t * F) t := by
  intro i j
  simpa only [Matrix.mul_apply, Matrix.add_apply, Pi.mul_apply,
    Finset.sum_add_distrib, add_comm] using
    HasDerivAt.fun_sum fun k (_ : k ∈ Finset.univ) ↦ (hA i k).mul (hB k j)

lemma deriv_const (A : Matrix n m K) (t : ℝ) :
    HasMatrixDerivAt (fun _ : ℝ ↦ A) 0 t := fun i j ↦ hasDerivAt_const t (A i j)

lemma deriv_add {A B : ℝ → Matrix n m K} {E F : Matrix n m K} {t : ℝ}
    (hA : HasMatrixDerivAt A E t) (hB : HasMatrixDerivAt B F t) :
    HasMatrixDerivAt (fun u ↦ A u + B u) (E + F) t :=
  fun i j ↦ (hA i j).add (hB i j)

/-- The state and output of each affine recurrence step obey the full product
rule, including the incoming boundary. Iterating this identity differentiates
both sides of boundary_append; transposition gives its reverse recurrence. -/
theorem boundary_derivative [Fintype n] [Fintype m]
    (A : ℝ → Matrix n n K) (B : ℝ → Matrix n m K)
    (C : ℝ → Matrix q n K) (D : ℝ → Matrix q m K)
    (h : ℝ → Matrix n p K) (u : ℝ → Matrix m p K)
    (dA : Matrix n n K) (dB : Matrix n m K) (dC : Matrix q n K)
    (dD : Matrix q m K) (dh : Matrix n p K) (du : Matrix m p K) (t : ℝ)
    (ha : HasMatrixDerivAt A dA t) (hb : HasMatrixDerivAt B dB t)
    (hc : HasMatrixDerivAt C dC t) (hd : HasMatrixDerivAt D dD t)
    (hh : HasMatrixDerivAt h dh t) (hu : HasMatrixDerivAt u du t) :
    HasMatrixDerivAt (fun s ↦ A s * h s + B s * u s)
      (dA * h t + A t * dh + (dB * u t + B t * du)) t ∧
    HasMatrixDerivAt (fun s ↦ C s * h s + D s * u s)
      (dC * h t + C t * dh + (dD * u t + D t * du)) t :=
  ⟨deriv_add (deriv_mul ha hh) (deriv_mul hb hu),
   deriv_add (deriv_mul hc hh) (deriv_mul hd hu)⟩

variable [Fintype n] [DecidableEq n]

/-- Taylor coefficients for φ_k, in ascending Horner order. -/
noncomputable def phiCoefficients (k terms : ℕ) : List (K × K) :=
  (List.range terms).map fun j ↦ (0, ((j + k).factorial : K)⁻¹)

/-- Every finite Taylor φ action has exactly the upper-triangular Fréchet
variation. The k=0 case also applies to the nilpotent φ augmentation and to
each scaled exponential substep. No inverse of A is required. -/
theorem phi_frechet (A : ℝ → Matrix n n K) (E : Matrix n n K) (t : ℝ)
    (hA : HasMatrixDerivAt A E t) (k terms : ℕ) :
    HasMatrixDerivAt (fun u ↦ newtonMatrix (A u) (phiCoefficients k terms))
      (newtonVariation (A t) E (phiCoefficients k terms)) t ∧
    newtonMatrix (Matrix.fromBlocks (A t) E (0 : Matrix n n K) (A t))
      (phiCoefficients k terms) =
      Matrix.fromBlocks (newtonMatrix (A t) (phiCoefficients k terms))
        (newtonVariation (A t) E (phiCoefficients k terms)) 0
        (newtonMatrix (A t) (phiCoefficients k terms)) :=
  Structax.Functions.frechet_horner A E t hA (phiCoefficients k terms)

omit [DecidableEq n] in
/-- With Q held fixed, the projected action differentiates only its small
compression and the RHS. Hermite interpolation with repeated spectral nodes
represents the analytic Fréchet action on this subspace. No derivative of the
Lanczos basis, Ritz eigenvectors, or stopping decisions occurs in this formula. -/
theorem projected_frechet [Fintype m] [DecidableEq m]
    (Q : Matrix n m K) (A : ℝ → Matrix n n K) (b : ℝ → Matrix n p K)
    (E : Matrix n n K) (db : Matrix n p K) (t : ℝ)
    (hA : HasMatrixDerivAt A E t) (hb : HasMatrixDerivAt b db t) (cs : List (K × K)) :
    HasMatrixDerivAt
      (fun u ↦ Q * newtonMatrix (Qᴴ * A u * Q) cs * Qᴴ * b u)
      (Q * newtonVariation (Qᴴ * A t * Q) (Qᴴ * E * Q) cs * Qᴴ * b t +
       Q * newtonMatrix (Qᴴ * A t * Q) cs * Qᴴ * db) t := by
  have compression : HasMatrixDerivAt (fun u ↦ Qᴴ * A u * Q) (Qᴴ * E * Q) t := by
    simpa using deriv_mul (deriv_mul (deriv_const Qᴴ t) hA) (deriv_const Q t)
  have hf := Structax.Functions.newton_derivative _ _ t compression cs
  simpa using deriv_mul
    (deriv_mul (deriv_mul (deriv_const Q t) hf) (deriv_const Qᴴ t)) hb

end Structax.PhiDeriv
