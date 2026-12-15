module

public import Structax.IR.Joint
import all Structax.IR
import all Structax.IR.Kernel
import all Structax.IR.Woodbury
import all Structax.IR.LogDet
import all Structax.IR.Joint

@[expose] public section

/-!
# One factorization witness shared by several uses

A pivoted factorization of a square coefficient is a row map and two
triangular factors. It does not mention a right-hand side. Each substitution
through it supplies its own intermediate and solution, and a determinant
reduction reads only the factors. The frozen `PivotedSolve` bundles one
factorization with one substitution. The bundle splits definitionally, so
the existing Woodbury solve and both pairs consume the same contract as the
block elimination in `Structax.IR.Block`.
-/

namespace Structax.IR

variable {K : Type} [RCLike K] {r m : ℕ}

/-- Rows selected by partial pivoting and the packed lower and upper factors. -/
structure Factorization (r : ℕ) (K : Type) where
  rows : Equiv.Perm (Fin r)
  lower : Mat r r K
  upper : Mat r r K

/-- The forward and backward substitution results for one right-hand side. -/
structure Substitution (r m : ℕ) (K : Type) where
  intermediate : Mat r m K
  solution : Mat r m K

namespace Factorization

/-- The factorization of the gathered coefficient, independent of any use. -/
def Factors (f : Factorization r K) (a : Mat r r K) : Prop :=
  f.lower * f.upper = a.submatrix f.rows id

/-- Both triangular equations of one column. The RHS is gathered by the same rows. -/
def Substitutes (f : Factorization r K) (u : Substitution r m K) (b : Mat r m K)
    (j : Fin m) : Prop :=
  f.lower * col u.intermediate j = col (b.submatrix f.rows id) j ∧
    f.upper * col u.solution j = col u.intermediate j

/-- Unit lower and upper triangular factors with nonzero pivots. -/
def Regular (f : Factorization r K) : Prop :=
  f.lower.IsLowerTriangular ∧ (∀ i, f.lower i i = 1) ∧ f.upper.IsUpperTriangular ∧
    ∀ i, f.upper i i ≠ 0

/-- Pair the shared factors with one substitution. -/
def use (f : Factorization r K) (u : Substitution r m K) : PivotedSolve r m K :=
  ⟨f.rows, f.lower, f.upper, u.intermediate, u.solution⟩

/-- The frozen contract is exactly one factorization and one substitution. -/
lemma contracts_iff (f : Factorization r K) (u : Substitution r m K) (a : Mat r r K)
    (b : Mat r m K) (j : Fin m) :
    (f.use u).Contracts a b j ↔ f.Factors a ∧ f.Substitutes u b j := Iff.rfl

/-- Each substitution solves the original column through the shared factors. -/
theorem solve (f : Factorization r K) {a : Mat r r K} {b : Mat r m K}
    {u : Substitution r m K} {j : Fin m} (hf : f.Factors a) (hu : f.Substitutes u b j) :
    a * col u.solution j = col b j :=
  PivotedSolve.solve (f.use u) ⟨hf, hu⟩

private lemma sign_sq (σ : Equiv.Perm (Fin r)) :
    ((Equiv.Perm.sign σ : ℤ) : K) * ((Equiv.Perm.sign σ : ℤ) : K) = 1 := by
  rcases Int.units_eq_one_or (Equiv.Perm.sign σ) with s | s <;> simp [s]

/-- The determinant reads the row map and the pivots, never a substitution. -/
theorem det_eq (f : Factorization r K) {a : Mat r r K} (hf : f.Factors a) (hr : f.Regular) :
    a.det = ((Equiv.Perm.sign f.rows : ℤ) : K) * ∏ i, f.upper i i := by
  obtain ⟨hl, unit, hu, _⟩ := hr
  have e := congrArg Matrix.det hf
  rw [Matrix.det_mul, Matrix.det_of_isLowerTriangular _ hl, Matrix.det_of_isUpperTriangular hu,
    Matrix.det_permute] at e
  simp only [unit, Finset.prod_const_one, one_mul] at e
  rw [e, ← mul_assoc, sign_sq, one_mul]

lemma isUnit_det (f : Factorization r K) {a : Mat r r K} (hf : f.Factors a)
    (hr : f.Regular) : IsUnit a.det := by
  rw [f.det_eq hf hr, isUnit_iff_ne_zero]
  refine mul_ne_zero ?_ (Finset.prod_ne_zero_iff.mpr fun i _ => hr.2.2.2 i)
  intro zero
  have := sign_sq (K := K) f.rows
  rw [zero, zero_mul] at this
  exact zero_ne_one this

/-- Two right-hand sides with equal images under a regular factorization agree. -/
lemma cancel (f : Factorization r K) {a : Mat r r K} (hf : f.Factors a) (hr : f.Regular)
    {ι : Type} [Fintype ι] {x y : Matrix (Fin r) ι K} (h : a * x = a * y) : x = y := by
  have inv := Matrix.nonsing_inv_mul a (f.isUnit_det hf hr)
  calc x = (a⁻¹ * a) * x := by rw [inv, Matrix.one_mul]
    _ = (a⁻¹ * a) * y := by rw [Matrix.mul_assoc, h, ← Matrix.mul_assoc]
    _ = y := by rw [inv, Matrix.one_mul]

end Factorization

namespace Woodbury

variable {Γ Δ Ω : List Shape} {n : ℕ}

/-- The standalone Woodbury solve consumes the shared contract unchanged. -/
theorem shared (q : Query Γ n r m) (p : Plan Γ Δ Ω n r m) (accepted : check q p = true)
    (ρ : Env (Val K) Γ) (f : Factorization r K) (u : Substitution r m K) (t : Tests)
    (j : Fin m)
    (h : t.code = 0 → (∀ i, diagonal q ρ i ≠ 0) ∧
      f.Factors (p.prepare.run (initial q ρ) p.core) ∧
      f.Substitutes u (p.prepare.run (initial q ρ) p.projected) j) :
    Agrees q p ρ (f.use u) t j :=
  sound q p accepted ρ (f.use u) t j fun ok =>
    ⟨(h ok).1, (Factorization.contracts_iff f u _ _ j).mpr (h ok).2⟩

namespace Joint

/-- The determinant reductions read only the factorization witness. -/
lemma eval_use (d : Fin n → ℝ) (f : Factorization r ℝ) (u v : Substitution r m ℝ)
    (s : Scalar) : s.eval d (f.use u) = s.eval d (f.use v) := by
  induction s with
  | add x y hx hy => simp only [Scalar.eval, hx, hy]
  | mul x y hx hy => simp only [Scalar.eval, hx, hy]
  | _ => rfl

/-- Both outputs of a pair consume one factorization. The solve also needs a
substitution for each successful column. The log determinant needs none: its
conclusion holds for the same factors paired with any substitution. -/
theorem shared (method : Method) (q : Query Γ n r m) (p : Selected Γ Δ Ω n r m)
    (accepted : check method q p = true) (ρ : Env (Val ℝ) Γ) (f : Factorization r ℝ)
    (u : Substitution r m ℝ) (t : Observations m)
    (hs : ∀ j, code (.finiteSolve :: method.solveSites) (t.column j) = 0 →
      (∀ i, diagonal q ρ i ≠ 0) ∧ f.Factors (p.prepare.run (initial q ρ) p.core) ∧
        f.Substitutes u (p.prepare.run (initial q ρ) p.projected) j)
    (hd : code (.finiteLog :: method.logSites) t.scalar = 0 →
      FactorSpec method q p ρ (f.use u)) :
    Agrees method q p ρ (f.use u) t ∧
      ∀ v : Substitution r m ℝ, code p.gates.logdet.status t.scalar = 0 →
        p.gates.magnitude.eval (diagonal q ρ) (f.use v) = Real.log (coefficient q ρ).det := by
  have h := sound method q p accepted ρ (f.use u) t
    (fun j ok => ⟨(hs j ok).1, (Factorization.contracts_iff f u _ _ j).mpr (hs j ok).2⟩) hd
  refine ⟨h, fun v ok => ?_⟩
  rw [eval_use _ f v u]
  exact (h.2.2 ok).2.1

end Joint

end Woodbury

end Structax.IR
