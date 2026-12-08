module

public import Structax.Derivatives
public import Structax.Functions

public section

open scoped Matrix

namespace Structax.Functions

variable {K n : Type*} [Field K] [Fintype n] [DecidableEq n]

/-- Newton evaluation with the node and coefficient of each Horner step. -/
def newtonMatrix (A : Matrix n n K) : List (K × K) → Matrix n n K
  | [] => 0
  | (z, c) :: rest => (A - z • 1) * newtonMatrix A rest + c • 1

/-- The upper-right block recurrence, linear in the perturbation. -/
def newtonVariation (A E : Matrix n n K) : List (K × K) → Matrix n n K
  | [] => 0
  | (z, _) :: rest => (A - z • 1) * newtonVariation A E rest + E * newtonMatrix A rest

omit [Fintype n] in
lemma fromBlocks_shift (A E : Matrix n n K) (z : K) :
    Matrix.fromBlocks A E (0 : Matrix n n K) A - z • 1 =
      Matrix.fromBlocks (A - z • 1) E 0 (A - z • 1) := by
  ext i j
  cases i <;> cases j <;> simp [Matrix.fromBlocks, Matrix.one_apply]

lemma newton_block (A E : Matrix n n K) (cs : List (K × K)) :
    newtonMatrix (Matrix.fromBlocks A E (0 : Matrix n n K) A) cs =
      Matrix.fromBlocks (newtonMatrix A cs) (newtonVariation A E cs) 0
        (newtonMatrix A cs) := by
  induction cs with
  | nil => simp [newtonMatrix, newtonVariation, Matrix.fromBlocks_zero]
  | cons pair rest ih =>
    rcases pair with ⟨z, c⟩
    simp only [newtonMatrix, newtonVariation, fromBlocks_shift, ih, Matrix.fromBlocks_multiply,
      Matrix.mul_zero, Matrix.zero_mul, zero_add, add_zero]
    rw [← Matrix.fromBlocks_one, Matrix.fromBlocks_smul]
    simp only [smul_zero, Matrix.fromBlocks_add, add_zero]

end Structax.Functions

namespace Structax.Functions
variable {K n : Type*} [RCLike K] [Fintype n] [DecidableEq n]

lemma newton_derivative (A : ℝ → Matrix n n K) (E : Matrix n n K) (t : ℝ)
    (hA : Structax.HasMatrixDerivAt A E t) (cs : List (K × K)) :
    Structax.HasMatrixDerivAt (fun u ↦ newtonMatrix (A u) cs)
      (newtonVariation (A t) E cs) t := by
  induction cs with
  | nil => intro i j; exact hasDerivAt_const t 0
  | cons pair rest ih =>
    rcases pair with ⟨z, c⟩
    intro i j
    have h := (HasDerivAt.fun_sum fun k (_ : k ∈ Finset.univ) ↦
      ((hA i k).sub_const ((z • (1 : Matrix n n K)) i k)).mul (ih k j)).add_const
        ((c • (1 : Matrix n n K)) i j)
    simpa only [newtonMatrix, newtonVariation, Matrix.mul_apply, Matrix.sub_apply,
      Matrix.add_apply, Pi.mul_apply, Finset.sum_add_distrib, add_comm] using h

end Structax.Functions

open Structax.Functions
variable {K n : Type*} [RCLike K] [Fintype n] [DecidableEq n]

/-- Newton evaluation gives the Fréchet derivative along any differentiable
matrix curve. Its action is exactly the upper-right block evaluation, without
normality or diagonalizability assumptions. Analytic functions use a fixed
Hermite interpolant with sufficient multiplicities at the primal spectrum. -/
theorem Structax.Functions.frechet_horner (A : ℝ → Matrix n n K) (E : Matrix n n K) (t : ℝ)
    (hA : Structax.HasMatrixDerivAt A E t) (cs : List (K × K)) :
    Structax.HasMatrixDerivAt (fun u ↦ newtonMatrix (A u) cs)
      (newtonVariation (A t) E cs) t ∧
    newtonMatrix (Matrix.fromBlocks (A t) E (0 : Matrix n n K) (A t)) cs =
      Matrix.fromBlocks (newtonMatrix (A t) cs) (newtonVariation (A t) E cs) 0
        (newtonMatrix (A t) cs) :=
  ⟨newton_derivative A E t hA cs, newton_block (A t) E cs⟩
