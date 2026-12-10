module

public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Tactic.LinearCombination
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Polynomial
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.LinearAlgebra.Matrix.Charpoly.Coeff
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
public import Mathlib.Analysis.Calculus.Deriv.Star
public import Mathlib.Analysis.RCLike.Basic
public import Mathlib.LinearAlgebra.Matrix.Block
public import Mathlib.LinearAlgebra.Matrix.Hadamard
public import Mathlib.LinearAlgebra.Matrix.Trace

public section

/-! # Directional derivatives of elementary matrix queries -/

open scoped Matrix Polynomial Topology

variable {𝕜 m n : Type*} [RCLike 𝕜]

/-- A matrix curve has the given derivative in each entry. -/
@[expose] def Structax.HasMatrixDerivAt (A : ℝ → Matrix m n 𝕜)
    (D : Matrix m n 𝕜) (t : ℝ) : Prop :=
  ∀ i j, HasDerivAt (fun u ↦ A u i j) (D i j) t

open Structax (HasMatrixDerivAt)

private lemma matrixDeriv_mulVec [Fintype n] {A : ℝ → Matrix m n 𝕜} {b : ℝ → n → 𝕜}
    {dA : Matrix m n 𝕜} {db : n → 𝕜} {t : ℝ} (hA : HasMatrixDerivAt A dA t)
    (hb : ∀ j, HasDerivAt (fun s ↦ b s j) (db j) t) (i : m) :
    HasDerivAt (fun s ↦ (A s *ᵥ b s) i) ((dA *ᵥ b t + A t *ᵥ db) i) t := by
  simpa only [Matrix.mulVec, dotProduct, Pi.add_apply, Finset.sum_add_distrib, add_comm,
    Pi.mul_apply] using HasDerivAt.fun_sum fun j (_ : j ∈ Finset.univ) ↦ (hA i j).mul (hb j)

private lemma adjoint_application [Fintype m] [Fintype n]
    (A : Matrix m n 𝕜) (z : m → 𝕜) (b : n → 𝕜) :
    star z ⬝ᵥ (A *ᵥ b) = star (Aᴴ *ᵥ z) ⬝ᵥ b := by
  rw [Matrix.star_mulVec, Matrix.conjTranspose_conjTranspose, Matrix.dotProduct_mulVec]

private def affine (a da : 𝕜) (t : ℝ) : 𝕜 := a + t • da

private lemma hasDerivAt_affine (a da : 𝕜) : HasDerivAt (affine a da) da 0 := by
  change HasDerivAt (fun t : ℝ ↦ a + t • da) da 0
  simpa only [one_smul] using HasDerivAt.const_add a ((hasDerivAt_id' (0 : ℝ)).smul_const da)

@[local simp] private lemma affine_zero (a da : 𝕜) : affine a da 0 = a := by
  simp [affine]

/-- Along real directions, the derivative of application varies the matrix and vector once each. -/
theorem Structax.Derivatives.apply [Fintype n]
    (A dA : Matrix m n 𝕜) (b db : n → 𝕜) (i : m) :
    HasDerivAt
      (fun t : ℝ ↦ ((A + t • dA) *ᵥ (b + t • db)) i)
      ((dA *ᵥ b) i + (A *ᵥ db) i) 0 := by
  change HasDerivAt (fun t : ℝ ↦ ∑ j, affine (A i j) (dA i j) t * affine (b j) (db j) t)
    ((dA *ᵥ b) i + (A *ᵥ db) i) 0
  simpa only [affine_zero, Matrix.mulVec, dotProduct, Pi.mul_apply, Finset.sum_add_distrib, add_comm] using
    HasDerivAt.fun_sum fun j (_ : j ∈ Finset.univ) ↦
      (hasDerivAt_affine (A i j) (dA i j)).mul (hasDerivAt_affine (b j) (db j))

/-- The quadratic form varies both vector slots and the matrix slot, including complex conjugation. -/
theorem Structax.Derivatives.quad [Fintype n]
    (A dA : Matrix n n 𝕜) (b db : n → 𝕜) :
    HasDerivAt
      (fun t : ℝ ↦ star (b + t • db) ⬝ᵥ ((A + t • dA) *ᵥ (b + t • db)))
      (star db ⬝ᵥ (A *ᵥ b) + star b ⬝ᵥ (dA *ᵥ b) + star b ⬝ᵥ (A *ᵥ db)) 0 := by
  change HasDerivAt
    (fun t : ℝ ↦ ∑ i, star (affine (b i) (db i) t) * ((A + t • dA) *ᵥ (b + t • db)) i)
    _ 0
  simpa only [affine_zero, zero_smul, add_zero, dotProduct, mul_add, Finset.sum_add_distrib,
    add_assoc, add_comm, add_left_comm, Pi.star_apply, Pi.mul_apply] using
    HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) ↦
      (hasDerivAt_affine (b i) (db i)).star.mul (Structax.Derivatives.apply A dA b db i)

/-- The directional derivative of a diagonal is the diagonal of the direction. -/
theorem Structax.Derivatives.diag (A dA : Matrix n n 𝕜) (i : n) :
    HasDerivAt (fun t : ℝ ↦ (A + t • dA).diag i) (dA.diag i) 0 :=
  hasDerivAt_affine (A i i) (dA i i)

/-- Any fixed row and column selections, including rectangular offset diagonals,
commute with differentiation. Reverse mode pairs the same selected entries. -/
theorem Structax.Derivatives.selected_entries {k : Type*} [Fintype k]
    (A : ℝ → Matrix m n 𝕜) (dA : Matrix m n 𝕜) (t : ℝ)
    (hA : HasMatrixDerivAt A dA t) (row : k → m) (col : k → n) (bar : k → 𝕜) :
    (∀ i, HasDerivAt (fun s ↦ A s (row i) (col i)) (dA (row i) (col i)) t) ∧
    HasDerivAt (fun s ↦ ∑ i, star (bar i) * A s (row i) (col i))
      (∑ i, star (bar i) * dA (row i) (col i)) t := by
  exact ⟨fun i ↦ hA (row i) (col i), HasDerivAt.fun_sum fun i _ ↦
    (hA (row i) (col i)).const_mul (star (bar i))⟩

/-- The directional derivative of a trace is the trace of the direction. -/
theorem Structax.Derivatives.trace [Fintype n] (A dA : Matrix n n 𝕜) :
    HasDerivAt (fun t : ℝ ↦ (A + t • dA).trace) dA.trace 0 :=
  HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) ↦ Structax.Derivatives.diag A dA i

/-- The directional derivative of a trace is the trace of the direction. -/
theorem Structax.Derivatives.trace_curve [Fintype n] (A : ℝ → Matrix n n 𝕜)
    (dA : Matrix n n 𝕜) (t : ℝ) (hA : HasMatrixDerivAt A dA t) :
    HasDerivAt (fun s ↦ (A s).trace) dA.trace t :=
  HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) ↦ hA i i

/-- Dense entries are the actions on the standard basis, and contraction of
their derivatives with a fixed seed is the Frobenius pairing. -/
theorem Structax.Derivatives.dense_entries [Fintype m] [Fintype n] [DecidableEq n]
    (A : ℝ → Matrix m n 𝕜) (dA bar : Matrix m n 𝕜) (t : ℝ) (hA : HasMatrixDerivAt A dA t) :
    (∀ i j, HasDerivAt (fun s ↦ (A s *ᵥ Pi.single j 1) i) (dA i j) t) ∧
    HasDerivAt (fun s ↦ ∑ i, ∑ j, star (bar i j) * A s i j)
      (∑ i, ∑ j, star (bar i j) * dA i j) t := by
  constructor
  · intro i j
    simpa only [Matrix.mulVec_single_one, Matrix.col, Matrix.transpose_apply] using hA i j
  · exact HasDerivAt.fun_sum fun i _ ↦ HasDerivAt.fun_sum fun j _ ↦
      (hA i j).const_mul (star (bar i j))

/-- With the probes and projectors held fixed, differentiation passes through
the finite bilinear contraction. The pairs encode the chosen sketch and seed. -/
theorem Structax.Derivatives.held_probe_contraction {k : Type*}
    [Fintype k] [Fintype m] [Fintype n] (A : ℝ → Matrix m n 𝕜) (dA : Matrix m n 𝕜)
    (t : ℝ) (hA : HasMatrixDerivAt A dA t) (left : k → m → 𝕜) (right : k → n → 𝕜)
    (weight : k → 𝕜) :
    HasDerivAt (fun s ↦ ∑ i, weight i * (star (left i) ⬝ᵥ (A s *ᵥ right i)))
      (∑ i, weight i * (star (left i) ⬝ᵥ (dA *ᵥ right i))) t := by
  apply HasDerivAt.fun_sum
  intro i _
  apply HasDerivAt.const_mul
  have hconst : ∀ l, HasDerivAt (fun _ : ℝ ↦ right i l) ((0 : n → 𝕜) l) t :=
    fun l ↦ hasDerivAt_const t (right i l)
  apply HasDerivAt.fun_sum
  intro j _
  simpa only [Matrix.mulVec_zero, add_zero, Pi.star_apply] using
    (matrixDeriv_mulVec hA hconst j).const_mul (star (left i j))

private lemma matrixDeriv_mul {p : Type*} [Fintype n]
    {A : ℝ → Matrix m n 𝕜} {B : ℝ → Matrix n p 𝕜}
    {dA : Matrix m n 𝕜} {dB : Matrix n p 𝕜} {t : ℝ}
    (hA : HasMatrixDerivAt A dA t) (hB : HasMatrixDerivAt B dB t) :
    HasMatrixDerivAt (fun u ↦ A u * B u) (dA * B t + A t * dB) t := by
  intro i j
  simpa only [Matrix.mul_apply, Matrix.add_apply, Finset.sum_add_distrib, add_comm, Pi.mul_apply] using
    HasDerivAt.fun_sum fun k (_ : k ∈ Finset.univ) ↦ (hA i k).mul (hB k j)

private lemma matrixDeriv_adjoint {A : ℝ → Matrix m n 𝕜}
    {dA : Matrix m n 𝕜} {t : ℝ} (hA : HasMatrixDerivAt A dA t) :
    HasMatrixDerivAt (fun u ↦ (A u)ᴴ) dAᴴ t :=
  fun i j ↦ (hA j i).star

private lemma matrixDeriv_unique {A B : ℝ → Matrix m n 𝕜}
    {dA dB : Matrix m n 𝕜} {t : ℝ} (hA : HasMatrixDerivAt A dA t)
    (hB : HasMatrixDerivAt B dB t) (h : A =ᶠ[𝓝 t] B) : dA = dB := by
  ext i j
  have hEq : (fun u ↦ B u i j) =ᶠ[𝓝 t] (fun u ↦ A u i j) :=
    h.mono fun _ eq ↦ congrFun (congrFun eq.symm i) j
  exact ((hA i j).congr_of_eventuallyEq hEq).unique (hB i j)

private lemma inverse_direction [Fintype n] [DecidableEq n]
    {B C : ℝ → Matrix n n 𝕜} {dB dC : Matrix n n 𝕜} {t : ℝ}
    (hB : HasMatrixDerivAt B dB t) (hC : HasMatrixDerivAt C dC t)
    (hr : ∀ᶠ u in 𝓝 t, B u * C u = 1) (hl : C t * B t = 1) :
    dC = -(C t * dB * C t) := by
  have hz : HasMatrixDerivAt (fun _ ↦ (1 : Matrix n n 𝕜)) 0 t :=
    fun i j ↦ hasDerivAt_const t ((1 : Matrix n n 𝕜) i j)
  have h := matrixDeriv_unique (matrixDeriv_mul hB hC) hz hr
  have eq := congrArg (fun X ↦ C t * X) h
  simp only [Matrix.mul_add, ← Matrix.mul_assoc, hl, Matrix.one_mul, Matrix.mul_zero] at eq
  exact eq_neg_of_add_eq_zero_right eq

/-- A product varies one factor at a time. An inverse factor is varied by solving
on both sides of the change to its coefficient. -/
lemma Structax.Derivatives.nested_apply {p : Type*} [Fintype n] [DecidableEq n] [Fintype p]
    (A : ℝ → Matrix m n 𝕜) (B C : ℝ → Matrix n n 𝕜) (D : ℝ → Matrix n p 𝕜)
    (dA : Matrix m n 𝕜) (dB dC : Matrix n n 𝕜) (dD : Matrix n p 𝕜) (t : ℝ)
    (ha : HasMatrixDerivAt A dA t) (hb : HasMatrixDerivAt B dB t)
    (hc : HasMatrixDerivAt C dC t) (hd : HasMatrixDerivAt D dD t)
    (hr : ∀ᶠ u in 𝓝 t, B u * C u = 1) (hl : C t * B t = 1) :
    HasMatrixDerivAt (fun u ↦ A u * C u) (dA * C t + A t * -(C t * dB * C t)) t ∧
    HasMatrixDerivAt (fun u ↦ C u * D u) (-(C t * dB * C t) * D t + C t * dD) t := by
  rw [inverse_direction hb hc hr hl] at hc
  exact ⟨matrixDeriv_mul ha hc, matrixDeriv_mul hc hd⟩

/-- Both the ordinary application rule and its inverse-application refinement.
For a differentiable inverse curve C = B⁻¹, use the same frozen inverse to
solve for the variation with right-hand side db − dB x. -/
theorem Structax.Derivatives.apply_variation [Fintype n] [DecidableEq n]
    (A : ℝ → Matrix m n 𝕜) (B C : ℝ → Matrix n n 𝕜) (b : ℝ → n → 𝕜)
    (dA : Matrix m n 𝕜) (dB dC : Matrix n n 𝕜) (db : n → 𝕜) (t : ℝ)
    (ha : HasMatrixDerivAt A dA t) (hb : HasMatrixDerivAt B dB t)
    (hv : ∀ j, HasDerivAt (fun s ↦ b s j) (db j) t) :
    (∀ i, HasDerivAt (fun s ↦ (A s *ᵥ b s) i) ((dA *ᵥ b t + A t *ᵥ db) i) t) ∧
    (HasMatrixDerivAt C dC t → (∀ᶠ s in 𝓝 t, B s * C s = 1) → C t * B t = 1 →
      ∀ i, HasDerivAt (fun s ↦ (C s *ᵥ b s) i)
        ((C t *ᵥ (db - dB *ᵥ (C t *ᵥ b t))) i) t) := by
  refine ⟨matrixDeriv_mulVec ha hv, ?_⟩
  intro hc hr hl i
  rw [inverse_direction hb hc hr hl] at hc
  rw [Matrix.mulVec_sub, sub_eq_add_neg, add_comm]
  simpa only [Matrix.neg_mulVec, ← Matrix.mulVec_mulVec] using matrixDeriv_mulVec hc hv i

/-- Transposition in the complex pairing gives the RHS cotangent for ordinary
application and the negative coefficient contraction for an inverse solve. -/
theorem Structax.Derivatives.apply_pullback [Fintype m] [Fintype n]
    (A dA : Matrix m n 𝕜) (b db : n → 𝕜) (bar : m → 𝕜)
    (C dB : Matrix n n 𝕜) (z : n → 𝕜) :
    star bar ⬝ᵥ (dA *ᵥ b + A *ᵥ db) =
      star bar ⬝ᵥ (dA *ᵥ b) + star (Aᴴ *ᵥ bar) ⬝ᵥ db ∧
    star z ⬝ᵥ (C *ᵥ (db - dB *ᵥ (C *ᵥ b))) =
      star (Cᴴ *ᵥ z) ⬝ᵥ db - star (Cᴴ *ᵥ z) ⬝ᵥ (dB *ᵥ (C *ᵥ b)) := by
  constructor
  · rw [dotProduct_add, adjoint_application A]
  · rw [adjoint_application C, dotProduct_sub]

/-- The real pairing with a quadratic-form seed combines the two vector
contributions into the returned vector cotangent. -/
theorem Structax.Derivatives.quad_pullback [Fintype n]
    (A dA : Matrix n n 𝕜) (b db : n → 𝕜) (bar : 𝕜) :
    let x := A *ᵥ b
    let z := Aᴴ *ᵥ b
    RCLike.re (star bar * (star db ⬝ᵥ x + star b ⬝ᵥ (dA *ᵥ b) +
      star b ⬝ᵥ (A *ᵥ db))) =
    RCLike.re (star (star bar • x + bar • z) ⬝ᵥ db) +
      RCLike.re (star bar * (star b ⬝ᵥ (dA *ᵥ b))) := by
  dsimp only
  have hleft : RCLike.re (star bar * (star db ⬝ᵥ (A *ᵥ b))) =
      RCLike.re (bar * (star (A *ᵥ b) ⬝ᵥ db)) := by
    conv_lhs => rw [← RCLike.conj_re (star bar * _), ← RCLike.star_def]
    rw [star_mul, star_star, Matrix.star_dotProduct, star_star,
      mul_comm (star (A *ᵥ b) ⬝ᵥ db) bar]
  rw [adjoint_application A b db, star_add, star_smul, star_smul, star_star,
    add_dotProduct, smul_dotProduct, smul_dotProduct, smul_eq_mul, smul_eq_mul]
  simp only [mul_add, map_add, hleft]
  ring

/-- The trace contracts the entrywise variation of an inverse product. -/
theorem Structax.Derivatives.nested_trace [Fintype n] [DecidableEq n]
    (A B C : ℝ → Matrix n n 𝕜) (dA dB dC : Matrix n n 𝕜) (t : ℝ)
    (ha : HasMatrixDerivAt A dA t) (hb : HasMatrixDerivAt B dB t)
    (hc : HasMatrixDerivAt C dC t) (hr : ∀ᶠ u in 𝓝 t, B u * C u = 1)
    (hl : C t * B t = 1) :
    HasDerivAt (fun u ↦ (C u * A u).trace)
      ((-(C t * dB * C t) * A t + C t * dA).trace) t := by
  have h := (Structax.Derivatives.nested_apply A B C A dA dB dC dA t ha hb hc ha hr hl).2
  exact HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) ↦ h i i

/-- The trace of a composed operator is obtained from the diagonal components
of its basis-column actions. Their derivatives may come from any composition. -/
theorem Structax.Derivatives.trace_from_actions [Fintype n] [DecidableEq n]
    (A : ℝ → Matrix n n 𝕜) (dA : Matrix n n 𝕜) (t : ℝ)
    (hA : ∀ i, HasDerivAt (fun s ↦ (A s *ᵥ Pi.single i 1) i)
      ((dA *ᵥ Pi.single i 1) i) t) :
    HasDerivAt (fun s ↦ (A s).trace) (∑ i, (dA *ᵥ Pi.single i 1) i) t := by
  simpa only [Matrix.mulVec_single_one, Matrix.col, Matrix.transpose_apply, Matrix.trace, Matrix.diag] using
    HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) ↦ hA i

/-- Two functions represented in the same eigenbasis compose on the diagonal. -/
lemma Structax.Derivatives.function_chain [Fintype n] [DecidableEq n]
    (Q R : Matrix n n 𝕜) (x : n → 𝕜) (f g : 𝕜 → 𝕜)
    (diagonalized : (𝕜 → 𝕜) → Matrix n n 𝕜 → Matrix n n 𝕜)
    (h : ∀ k (y : n → 𝕜),
      diagonalized k (Q * Matrix.diagonal y * R) = Q * Matrix.diagonal (k ∘ y) * R) :
    diagonalized g (diagonalized f (Q * Matrix.diagonal x * R)) =
      Q * Matrix.diagonal ((g ∘ f) ∘ x) * R := by
  rw [h, h]
  rfl

/-- A list of scalar maps in one spectral frame is evaluated by mapping the
diagonal once. The action and trace contract the same final spectral values. -/
theorem Structax.Derivatives.normal_function_chain [Fintype n] [DecidableEq n]
    (Q R : Matrix n n 𝕜) (hRQ : R * Q = 1) (x b : n → 𝕜) (fs : List (𝕜 → 𝕜)) :
    let evaluate := fun f (A : Matrix n n 𝕜) ↦ Q * Matrix.diagonal (f ∘ (R * A * Q).diag) * R
    let A := fs.foldl (fun A f ↦ evaluate f A) (Q * Matrix.diagonal x * R)
    let values := fun i ↦ fs.foldl (fun a f ↦ f a) (x i)
    A *ᵥ b = Q *ᵥ (fun i ↦ values i * (R *ᵥ b) i) ∧ A.trace = ∑ i, values i := by
  dsimp only
  have frame (y : n → 𝕜) : R * (Q * Matrix.diagonal y * R) * Q = Matrix.diagonal y := by
    rw [← Matrix.mul_assoc R (Q * Matrix.diagonal y) R, ← Matrix.mul_assoc R Q,
      hRQ, Matrix.one_mul, Matrix.mul_assoc (Matrix.diagonal y) R, hRQ, Matrix.mul_one]
  have nested (fs : List (𝕜 → 𝕜)) (x : n → 𝕜) :
      fs.foldl (fun A f ↦ Q * Matrix.diagonal (f ∘ (R * A * Q).diag) * R)
          (Q * Matrix.diagonal x * R) =
        Q * Matrix.diagonal (fun i ↦ fs.foldl (fun a f ↦ f a) (x i)) * R := by
    induction fs generalizing x with
    | nil => rfl
    | cons f fs ih =>
      simpa only [List.foldl_cons, frame, Matrix.diag_diagonal, Function.comp_apply] using ih (f ∘ x)
  rw [nested]
  constructor
  · simp only [← Matrix.mulVec_mulVec]
    congr 1
    funext i
    exact Matrix.mulVec_diagonal _ _ i
  · rw [Matrix.trace_mul_comm, ← Matrix.mul_assoc R Q, hRQ, Matrix.one_mul,
      Matrix.trace_diagonal]

/-- A cyclic product with a diagonalized factor can be contracted in its basis. -/
lemma Structax.Derivatives.trace_function_product [Fintype n] [DecidableEq n]
    (Q R A : Matrix n n 𝕜) (y : n → 𝕜) :
    (Q * Matrix.diagonal y * R * A).trace = ∑ i, y i * (R * A * Q) i i := by
  calc
    _ = (Q * (Matrix.diagonal y * (R * A))).trace := by simp only [Matrix.mul_assoc]
    _ = (Matrix.diagonal y * (R * A) * Q).trace := Matrix.trace_mul_comm _ _
    _ = _ := by simp only [Matrix.mul_assoc, Matrix.trace, Matrix.diag, Matrix.diagonal_mul]

/-- A cyclic product with a diagonalized factor can be contracted in its basis. -/
theorem Structax.Derivatives.trace_cyclic_function_product [Fintype m] [Fintype n] [DecidableEq n]
    (Q R : Matrix n n 𝕜) (L : Matrix m n 𝕜) (S : Matrix n m 𝕜) (y : n → 𝕜) :
    (L * (Q * Matrix.diagonal y * R) * S).trace = ∑ i, y i * (R * (S * L) * Q) i i := by
  calc
    _ = (L * ((Q * Matrix.diagonal y * R) * S)).trace := by rw [Matrix.mul_assoc]
    _ = (Q * (Matrix.diagonal y * (R * (S * L)))).trace := by
      rw [Matrix.trace_mul_comm L]
      simp only [Matrix.mul_assoc]
    _ = (Matrix.diagonal y * (R * (S * L)) * Q).trace := Matrix.trace_mul_comm _ _
    _ = _ := by simp only [Matrix.mul_assoc, Matrix.trace, Matrix.diag, Matrix.diagonal_mul]

/-- A differentiable eigenvalue branch has derivative `z (dA) x`, using the
right eigenvector `x` and a left eigenvector row `z` normalized by `z x = 1`. -/
theorem Structax.Derivatives.eigvals [Fintype n]
    (A : ℝ → Matrix n n 𝕜) (x : ℝ → n → 𝕜) (e : ℝ → 𝕜) (t : ℝ)
    (dA : Matrix n n 𝕜) (dx z : n → 𝕜) (de : 𝕜)
    (hA : HasMatrixDerivAt A dA t) (hx : ∀ i, HasDerivAt (fun u ↦ x u i) (dx i) t)
    (he : HasDerivAt e de t)
    (hr : ∀ᶠ u in 𝓝 t, A u *ᵥ x u = e u • x u)
    (hl : z ᵥ* A t = e t • z) (hz : z ⬝ᵥ x t = 1) :
    HasDerivAt e (z ⬝ᵥ (dA *ᵥ x t)) t := by
  have hcol : ∀ i, HasDerivAt (fun u ↦ (A u *ᵥ x u) i)
      ((dA *ᵥ x t + A t *ᵥ dx) i) t := by
    intro i
    simpa only [Matrix.mulVec, dotProduct, Pi.add_apply, Finset.sum_add_distrib, add_comm,
      Pi.mul_apply] using
      HasDerivAt.fun_sum fun j (_ : j ∈ Finset.univ) ↦ (hA i j).mul (hx j)
  have hd : HasDerivAt (fun u ↦ z ⬝ᵥ (A u *ᵥ x u))
      (z ⬝ᵥ (dA *ᵥ x t) + z ⬝ᵥ (A t *ᵥ dx)) t := by
    simpa only [dotProduct, Pi.add_apply, mul_add, Finset.sum_add_distrib] using
      HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) ↦ (hcol i).const_mul (z i)
  have hdx : HasDerivAt (fun u ↦ z ⬝ᵥ x u) (z ⬝ᵥ dx) t :=
    HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) ↦ (hx i).const_mul (z i)
  have hEq : (fun u ↦ z ⬝ᵥ (A u *ᵥ x u)) =ᶠ[𝓝 t] (fun u ↦ e u * (z ⬝ᵥ x u)) :=
    hr.mono fun u h ↦ by
      change z ⬝ᵥ (A u *ᵥ x u) = _
      rw [h, dotProduct_smul, smul_eq_mul]
  have h := ((hd.congr_of_eventuallyEq hEq.symm).unique (he.mul hdx))
  rw [Matrix.dotProduct_mulVec z (A t) dx, hl, smul_dotProduct, smul_eq_mul, hz, mul_one] at h
  rwa [add_right_cancel h]

/-- For a differentiable singular-vector pair of unit length at the evaluation
point, the singular value varies by `Re(uᴴ (dA) v)`. -/
theorem Structax.Derivatives.svals [Fintype m] [Fintype n]
    (A : ℝ → Matrix m n 𝕜) (u : ℝ → m → 𝕜) (v : ℝ → n → 𝕜) (s : ℝ → ℝ) (t : ℝ)
    (dA : Matrix m n 𝕜) (du : m → 𝕜) (dv : n → 𝕜) (ds : ℝ)
    (hA : HasMatrixDerivAt A dA t) (hu : ∀ i, HasDerivAt (fun r ↦ u r i) (du i) t)
    (hv : ∀ j, HasDerivAt (fun r ↦ v r j) (dv j) t) (hs : HasDerivAt s ds t)
    (hpair : ∀ᶠ r in 𝓝 t,
      A r *ᵥ v r = (s r : 𝕜) • u r ∧ (A r)ᴴ *ᵥ u r = (s r : 𝕜) • v r)
    (hun : star (u t) ⬝ᵥ u t = 1) (hvn : star (v t) ⬝ᵥ v t = 1) :
    HasDerivAt s (RCLike.re (star (u t) ⬝ᵥ (dA *ᵥ v t))) t := by
  let B (r : ℝ) := Matrix.fromBlocks (0 : Matrix m m 𝕜) (A r) (A r)ᴴ (0 : Matrix n n 𝕜)
  let dB := Matrix.fromBlocks (0 : Matrix m m 𝕜) dA dAᴴ (0 : Matrix n n 𝕜)
  let x (r : ℝ) := Sum.elim (u r) (v r)
  let z := (2 : 𝕜)⁻¹ • star (x t)
  have hB : HasMatrixDerivAt B dB t := by
    intro i j
    cases i <;> cases j
    · exact hasDerivAt_const t 0
    · exact hA _ _
    · exact (hA _ _).star
    · exact hasDerivAt_const t 0
  have hx : ∀ i, HasDerivAt (fun r ↦ x r i) (Sum.elim du dv i) t := by
    intro i
    cases i
    · exact hu _
    · exact hv _
  have hr : ∀ᶠ r in 𝓝 t, B r *ᵥ x r = (s r : 𝕜) • x r :=
    hpair.mono fun r h ↦ by
      dsimp only [B]
      rw [Matrix.fromBlocks_mulVec]
      funext i
      cases i <;> simp [x, h.1, h.2, Pi.smul_apply, RCLike.real_smul_eq_coe_mul]
  have hb : (B t)ᴴ = B t := by simp [B, Matrix.fromBlocks_conjTranspose]
  have hl : z ᵥ* B t = (s t : 𝕜) • z := by
    have h := congrArg star hr.self_of_nhds
    rw [Matrix.star_mulVec, hb, star_smul, RCLike.star_def, RCLike.conj_ofReal] at h
    dsimp only [z]
    rw [Matrix.smul_vecMul, h, smul_comm]
  have hz : z ⬝ᵥ x t = 1 := by
    dsimp only [z]
    rw [smul_dotProduct, smul_eq_mul, dotProduct, Fintype.sum_sum_type]
    change (2 : 𝕜)⁻¹ * (star (u t) ⬝ᵥ u t + star (v t) ⬝ᵥ v t) = 1
    rw [hun, hvn]
    norm_num
  have hc : HasDerivAt (fun r ↦ (s r : 𝕜)) (ds : 𝕜) t := by
    simpa only [Function.comp_def, RCLike.ofRealCLM_apply] using
      (RCLike.ofRealCLM : ℝ →L[ℝ] 𝕜).hasFDerivAt.comp_hasDerivAt t hs
  have hd := Structax.Derivatives.eigvals B x (fun r ↦ (s r : 𝕜)) t dB
    (Sum.elim du dv) z (ds : 𝕜) hB hx hc hr hl hz
  have hcontract : z ⬝ᵥ (dB *ᵥ x t) =
      (2 : 𝕜)⁻¹ * (star (u t) ⬝ᵥ (dA *ᵥ v t) +
        star (star (u t) ⬝ᵥ (dA *ᵥ v t))) := by
    dsimp only [z, dB]
    rw [smul_dotProduct, smul_eq_mul, Matrix.fromBlocks_mulVec, dotProduct,
      Fintype.sum_sum_type]
    simp only [Matrix.zero_mulVec, zero_add, add_zero]
    change (2 : 𝕜)⁻¹ * (star (u t) ⬝ᵥ (dA *ᵥ v t) +
      star (v t) ⬝ᵥ (dAᴴ *ᵥ u t)) = _
    congr 2
    rw [Matrix.star_dotProduct, Matrix.star_mulVec, Matrix.conjTranspose_conjTranspose,
      Matrix.dotProduct_mulVec]
  rw [hcontract, RCLike.star_def, RCLike.add_conj]
    at hd
  have hreal (a : 𝕜) : (2 : 𝕜)⁻¹ * (2 * (RCLike.re a : 𝕜)) = RCLike.re a := by
    rw [← mul_assoc, inv_mul_cancel₀ (by norm_num), one_mul]
  rw [hreal] at hd
  simpa only [Function.comp_def, RCLike.reCLM_apply, RCLike.ofReal_re] using
    RCLike.reCLM.hasFDerivAt.comp_hasDerivAt t hd

section Pseudoinverse

variable [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n]

/-- The Moore–Penrose equations give the Golub–Pereyra derivative along a
differentiable pseudoinverse curve, as on a smooth constant-rank stratum. -/
theorem Structax.Derivatives.lstsq
    (A : ℝ → Matrix m n 𝕜) (P : ℝ → Matrix n m 𝕜) (t : ℝ)
    (H : Matrix m n 𝕜) (D : Matrix n m 𝕜)
    (hA : HasMatrixDerivAt A H t) (hP : HasMatrixDerivAt P D t)
    (hMP : ∀ᶠ u in 𝓝 t,
      A u * P u * A u = A u ∧ P u * A u * P u = P u ∧
      (A u * P u)ᴴ = A u * P u ∧ (P u * A u)ᴴ = P u * A u) :
    let a := A t
    let p := P t
    let d := -(p * H * p) + p * pᴴ * Hᴴ * (1 - a * p) + (1 - p * a) * Hᴴ * pᴴ * p
    HasMatrixDerivAt P d t ∧
      ∀ (b : ℝ → m → 𝕜) (db : m → 𝕜), (∀ i, HasDerivAt (fun u ↦ b u i) (db i) t) →
        ∀ i, HasDerivAt (fun u ↦ (P u *ᵥ b u) i) ((d *ᵥ b t + p *ᵥ db) i) t := by
  dsimp
  set a := A t
  set p := P t
  let M := 1 - a * p
  let N := 1 - p * a
  obtain ⟨hapa, hpap, hap, hpa⟩ := hMP.self_of_nhds
  change a * p * a = a at hapa
  change p * a * p = p at hpap
  change (a * p)ᴴ = a * p at hap
  change (p * a)ᴴ = p * a at hpa
  have hpap' : p * (a * p) = p := by rw [← Matrix.mul_assoc]; exact hpap
  have hpM : p * M = 0 := by simp only [M, Matrix.mul_sub, Matrix.mul_one, hpap', sub_self]
  have hNp : N * p = 0 := by simp only [N, Matrix.sub_mul, Matrix.one_mul, hpap, sub_self]
  have hMa : M * a = 0 := by simp only [M, Matrix.sub_mul, Matrix.one_mul, hapa, sub_self]
  have haN : a * N = 0 := by
    simp only [N, Matrix.mul_sub, Matrix.mul_one, ← Matrix.mul_assoc, hapa, sub_self]
  have hMh : Mᴴ = M := by simp only [M, Matrix.conjTranspose_sub, Matrix.conjTranspose_one, hap]
  have hNh : Nᴴ = N := by simp only [N, Matrix.conjTranspose_sub, Matrix.conjTranspose_one, hpa]
  have hahM : aᴴ * M = 0 := by
    simpa only [Matrix.conjTranspose_mul, hMh, Matrix.conjTranspose_zero] using
      congrArg Matrix.conjTranspose hMa
  have hNah : N * aᴴ = 0 := by
    simpa only [Matrix.conjTranspose_mul, hNh, Matrix.conjTranspose_zero] using
      congrArg Matrix.conjTranspose haN
  have hdAP := matrixDeriv_mul hA hP
  have hdPA := matrixDeriv_mul hP hA
  have hdPAP := matrixDeriv_unique (matrixDeriv_mul hdPA hP) hP (hMP.mono fun _ h ↦ h.2.1)
  change (D * a + p * H) * p + (p * a) * D = D at hdPAP
  have hleft : D * M = p * (a * (D * M)) := by
    have h := congrArg (· * M) hdPAP
    simp only [Matrix.add_mul, Matrix.mul_assoc, hpM, Matrix.mul_zero, zero_add] at h
    exact h.symm
  have hhermL := matrixDeriv_unique (matrixDeriv_adjoint hdAP) hdAP (hMP.mono fun _ h ↦ h.2.2.1)
  have hhermR := matrixDeriv_unique (matrixDeriv_adjoint hdPA) hdPA (hMP.mono fun _ h ↦ h.2.2.2)
  have hL : D * M = p * pᴴ * Hᴴ * M := by
    have h := congrArg (fun Z ↦ p * Z * M) hhermL
    change p * (H * p + a * D)ᴴ * M = p * (H * p + a * D) * M at h
    simp only [Matrix.conjTranspose_add, Matrix.conjTranspose_mul, Matrix.mul_add,
      Matrix.add_mul, Matrix.mul_assoc, hpM, hahM, Matrix.mul_zero, zero_add, add_zero] at h
    simpa only [Matrix.mul_assoc] using hleft.trans h.symm
  have hR : N * (D * (a * p)) = N * Hᴴ * pᴴ * p := by
    have h := congrArg (fun Z ↦ N * Z * p) hhermR
    change N * (D * a + p * H)ᴴ * p = N * (D * a + p * H) * p at h
    simp only [Matrix.conjTranspose_add, Matrix.conjTranspose_mul, Matrix.mul_add,
      ← Matrix.mul_assoc, hNah, hNp, Matrix.zero_mul, zero_add, add_zero] at h
    simpa only [Matrix.mul_assoc] using h.symm
  have hmiddle : (p * a) * (D * (a * p)) = -(p * H * p) := by
    have hPHP : (p * H) * (p * (a * p)) = p * H * p := by rw [hpap']
    have h := congrArg (· * (a * p)) hdPAP
    simp only [Matrix.add_mul] at h
    rw [Matrix.mul_assoc (D * a) p, hpap', Matrix.mul_assoc D a,
      Matrix.mul_assoc (p * H) p, hPHP, Matrix.mul_assoc (p * a) D] at h
    have hcancel : D * (a * p) + ((p * H) * p + (p * a) * (D * (a * p))) =
        D * (a * p) + 0 := by simpa only [add_zero, ← add_assoc] using h
    exact eq_neg_of_add_eq_zero_left (by simpa only [add_comm] using add_left_cancel hcancel)
  have hD : D = -(p * H * p) + p * pᴴ * Hᴴ * M + N * Hᴴ * pᴴ * p := by
    rw [← hL, ← hR, ← hmiddle]
    simp only [M, N, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, Matrix.one_mul, Matrix.mul_assoc]
    abel
  refine ⟨hD ▸ hP, ?_⟩
  intro b db hb i
  rw [← hD]
  change HasDerivAt (fun u ↦ (P u *ᵥ b u) i) ((D *ᵥ b t + P t *ᵥ db) i) t
  simpa only [Matrix.mulVec, dotProduct, Pi.add_apply, Finset.sum_add_distrib, add_comm,
    Pi.mul_apply] using
    HasDerivAt.fun_sum fun j (_ : j ∈ Finset.univ) ↦ (hP i j).mul (hb j)

/-- Differentiating `Q = I - A⁺ A` gives
`dQ = -A⁺ (dA) Q - Q (dA)ᴴ (A⁺)ᴴ` along a differentiable pseudoinverse curve. -/
theorem Structax.Derivatives.null_projector
    (A : ℝ → Matrix m n 𝕜) (P : ℝ → Matrix n m 𝕜) (t : ℝ)
    (H : Matrix m n 𝕜) (D : Matrix n m 𝕜)
    (hA : HasMatrixDerivAt A H t) (hP : HasMatrixDerivAt P D t)
    (hMP : ∀ᶠ u in 𝓝 t,
      A u * P u * A u = A u ∧ P u * A u * P u = P u ∧
      (A u * P u)ᴴ = A u * P u ∧ (P u * A u)ᴴ = P u * A u) :
    let Q := 1 - P t * A t
    HasMatrixDerivAt (fun u ↦ 1 - P u * A u)
      (-(P t * H * Q) - Q * Hᴴ * (P t)ᴴ) t := by
  dsimp
  set a := A t
  set p := P t
  let Q := 1 - p * a
  obtain ⟨hapa, hpap, _, hpa⟩ := hMP.self_of_nhds
  change a * p * a = a at hapa
  change p * a * p = p at hpap
  change (p * a)ᴴ = p * a at hpa
  have hMa : (1 - a * p) * a = 0 := by simp only [Matrix.sub_mul, Matrix.one_mul, hapa, sub_self]
  have hp : pᴴ * (p * a) = pᴴ := by
    rw [← hpa, ← Matrix.conjTranspose_mul]
    exact congrArg Matrix.conjTranspose hpap
  have hd : HasMatrixDerivAt (fun u ↦ P u * A u)
      ((-(p * H * p) + p * pᴴ * Hᴴ * (1 - a * p) + Q * Hᴴ * pᴴ * p) * a + p * H) t :=
    matrixDeriv_mul (Structax.Derivatives.lstsq A P t H D hA hP hMP).1 hA
  have he : (-(p * H * p) + p * pᴴ * Hᴴ * (1 - a * p) + Q * Hᴴ * pᴴ * p) * a + p * H =
      p * H * Q + Q * Hᴴ * pᴴ := by
    simp only [Matrix.add_mul, Matrix.neg_mul, Matrix.mul_assoc, hMa, Matrix.mul_zero, hp,
      add_zero]
    simp only [Q, Matrix.mul_sub, Matrix.mul_one, Matrix.sub_mul, Matrix.one_mul]
    abel
  rw [he] at hd
  intro i j
  change HasDerivAt (fun u ↦ ((1 - P u * A u) : Matrix n n 𝕜) i j)
    ((-(p * H * Q) - Q * Hᴴ * pᴴ) i j) t
  have hi : HasDerivAt (fun u ↦ (1 : Matrix n n 𝕜) i j - (P u * A u) i j)
      (0 - (p * H * Q + Q * Hᴴ * pᴴ) i j) t :=
    (hasDerivAt_const t ((1 : Matrix n n 𝕜) i j)).sub (hd i j)
  simpa only [Matrix.sub_apply, Matrix.neg_apply, Matrix.add_apply, zero_sub, neg_add,
    sub_eq_add_neg, zero_add] using hi

end Pseudoinverse

/-- Between a kept mode `a` and a dropped mode `b`, expand the derivative of
`f(Aᴴ A) Aᴴ` in their singular coordinates. Here `f(a²) = 1/a²`, `f(b²) = 0`,
and `p` and `q` are the two entries of the variation and its adjoint.
The right side uses the normalized denominator of the implemented formula. -/
lemma Structax.Derivatives.truncated_mixed_coefficients (a b p q : 𝕜)
    (ha : a ≠ 0) (hgap : a ^ 2 - b ^ 2 ≠ 0) :
    a⁻¹ ^ 2 * p + (a⁻¹ ^ 2 / (a ^ 2 - b ^ 2)) * (a * q + b * p) * b =
      let direct := a⁻¹ ^ 2 / ((1 - b / a) * (1 + b / a))
      direct * p + (direct * (b / a)) * q := by
  have hden : (1 - b / a) * (1 + b / a) = (a ^ 2 - b ^ 2) / a ^ 2 := by
    field_simp [ha]
    ring
  dsimp only
  rw [hden]
  field_simp [ha, hgap]
  ring

private lemma matrixDeriv_diag [DecidableEq n] {v : ℝ → n → 𝕜}
    {dv : n → 𝕜} {t : ℝ} (h : ∀ i, HasDerivAt (fun u ↦ v u i) (dv i) t) :
    HasMatrixDerivAt (fun u ↦ Matrix.diagonal (v u)) (Matrix.diagonal dv) t := by
  intro i j
  by_cases hij : i = j
  · subst j
    simpa only [Matrix.diagonal_apply_eq] using h i
  · simpa only [Matrix.diagonal_apply_ne _ hij] using (hasDerivAt_const t (0 : 𝕜))

/-- In the eigenbasis at the evaluation point, the derivative of a spectral
matrix function is the Hadamard product of the matrix direction and the
divided differences. The diagonalization is taken along a differentiable
unitary frame and the scalar derivatives are taken along its eigenvalue curves. -/
theorem Structax.Derivatives.function [Fintype n] [DecidableEq n] [DecidableEq 𝕜]
    (U : ℝ → Matrix n n 𝕜) (values : ℝ → n → 𝕜) (f : 𝕜 → 𝕜) (t : ℝ)
    (dU : Matrix n n 𝕜) (dvalues df : n → 𝕜)
    (hU : HasMatrixDerivAt U dU t) (hU₀ : U t = 1) (hunit : ∀ᶠ u in 𝓝 t, (U u)ᴴ * U u = 1)
    (hvalues : ∀ i, HasDerivAt (fun u ↦ values u i) (dvalues i) t)
    (hf : ∀ i, HasDerivAt (fun u ↦ f (values u i)) (df i * dvalues i) t) :
    let L := Matrix.diagonal (values t)
    let H := dU * L + Matrix.diagonal dvalues - L * dU
    let F := Matrix.of fun i j ↦ if values t i = values t j then df i
      else (f (values t i) - f (values t j)) / (values t i - values t j)
    HasMatrixDerivAt (fun u ↦ U u * Matrix.diagonal (values u) * (U u)ᴴ) H t ∧
    HasMatrixDerivAt (fun u ↦ U u * Matrix.diagonal (f ∘ values u) * (U u)ᴴ)
      (Matrix.hadamard F H) t := by
  dsimp only
  have hzero : HasMatrixDerivAt (fun _ ↦ (1 : Matrix n n 𝕜)) 0 t :=
    fun i j ↦ hasDerivAt_const t _
  have hskew := matrixDeriv_unique (matrixDeriv_mul (matrixDeriv_adjoint hU) hU) hzero hunit
  rw [hU₀, Matrix.conjTranspose_one, Matrix.mul_one, Matrix.one_mul, ← eq_neg_iff_add_eq_zero]
    at hskew
  have hs {v : ℝ → n → 𝕜} {dv : n → 𝕜} (h : ∀ i, HasDerivAt (fun u ↦ v u i) (dv i) t) :
      HasMatrixDerivAt (fun u ↦ U u * Matrix.diagonal (v u) * (U u)ᴴ)
        (dU * Matrix.diagonal (v t) + Matrix.diagonal dv - Matrix.diagonal (v t) * dU) t := by
    simpa only [hU₀, Matrix.conjTranspose_one, Matrix.mul_one, Matrix.one_mul, hskew,
      Matrix.mul_neg, sub_eq_add_neg] using
      matrixDeriv_mul (matrixDeriv_mul hU (matrixDeriv_diag h)) (matrixDeriv_adjoint hU)
  refine ⟨hs hvalues, ?_⟩
  have hmul :
      dU * Matrix.diagonal (f ∘ values t) + Matrix.diagonal (fun i ↦ df i * dvalues i) -
          Matrix.diagonal (f ∘ values t) * dU =
        Matrix.hadamard (Matrix.of fun i j ↦ if values t i = values t j then df i
          else (f (values t i) - f (values t j)) / (values t i - values t j))
          (dU * Matrix.diagonal (values t) + Matrix.diagonal dvalues - Matrix.diagonal (values t) * dU) := by
    ext i j
    simp only [Matrix.hadamard_apply, Matrix.of_apply, Matrix.sub_apply, Matrix.add_apply,
      Matrix.mul_diagonal, Matrix.diagonal_mul, Function.comp_apply]
    by_cases hij : i = j
    · subst j
      simp only [Matrix.diagonal_apply_eq, ite_true]
      ring
    · simp only [Matrix.diagonal_apply_ne _ hij, add_zero]
      by_cases h : values t i = values t j
      · simp [h, mul_comm]
      · rw [ite_eq_right h]
        field_simp [sub_ne_zero.mpr h]
        ring
  rw [← hmul]
  exact hs hf

/-- A fixed draw is multiplied by the derivative of the chosen sample factor. -/
theorem Structax.Derivatives.sample [Fintype n] (S : ℝ → Matrix m n 𝕜)
    (dS : Matrix m n 𝕜) (z : n → 𝕜) (t : ℝ)
    (h : ∀ i j, HasDerivAt (fun u ↦ S u i j) (dS i j) t) (i : m) :
    HasDerivAt (fun u ↦ (S u *ᵥ z) i) ((dS *ᵥ z) i) t := by
  exact HasDerivAt.fun_sum fun j (_ : j ∈ Finset.univ) ↦ (h i j).mul_const (z j)

private lemma jacobi [Fintype n] [DecidableEq n] (A H : Matrix n n ℂ)
    (hA : A.det ≠ 0) :
    HasDerivAt (fun t : ℝ ↦ (A + t • H).det) (A.det * (A⁻¹ * H).trace) 0 := by
  let M := A⁻¹ * H
  let p := Matrix.det (1 + (Polynomial.X : ℂ[X]) • M.map Polynomial.C)
  have heval (z : ℂ) : p.eval z = (1 + z • M).det := by
    change (Polynomial.evalRingHom z) (Matrix.det (1 + (Polynomial.X : ℂ[X]) •
      M.map Polynomial.C)) = _
    rw [RingHom.map_det]
    congr 1
    ext i j
    by_cases h : i = j <;>
      simp [Matrix.add_apply, Matrix.smul_apply, smul_eq_mul, h] <;> exact mul_comm _ _
  have hp : HasDerivAt (fun z : ℂ ↦ (1 + z • M).det) M.trace 0 := by
    have hp' : HasDerivAt (fun z : ℂ ↦ p.eval z) M.trace 0 := by
      simpa only [p, Matrix.derivative_det_one_add_X_smul] using p.hasDerivAt 0
    simpa only [heval] using hp'
  have hreal : HasDerivAt (fun t : ℝ ↦ ((t : ℂ))) 1 0 := by
    simpa only [Function.comp_def, Complex.ofRealCLM_apply, Complex.ofReal_one] using
      (Complex.ofRealCLM.hasFDerivAt.comp_hasDerivAt 0 (hasDerivAt_id' (0 : ℝ)))
  have hcurve (t : ℝ) : A + t • H = A * (1 + (t : ℂ) • M) := by
    rw [Matrix.mul_add, Matrix.mul_one, Matrix.mul_smul, Matrix.mul_nonsing_inv_cancel_left
      _ _ (isUnit_iff_ne_zero.mpr hA)]
    rfl
  simpa only [Function.comp_def, hcurve, Matrix.det_mul, mul_one, Complex.ofReal_zero, M]
    using (hp.comp_of_eq 0 hreal Complex.ofReal_zero).const_mul A.det

/-- Jacobi's formula for the real log determinant along an affine direction at a
matrix with positive real determinant. -/
theorem Structax.Derivatives.logdet [Fintype n] [DecidableEq n] (A H : Matrix n n ℂ)
    (hreal : A.det.im = 0) (hpos : 0 < A.det.re) :
    HasDerivAt (fun t : ℝ ↦ Real.log (A + t • H).det.re) (A⁻¹ * H).trace.re 0 := by
  have hA : A.det ≠ 0 := fun h ↦ hpos.ne' (by simp [h])
  have h := Complex.reCLM.hasFDerivAt.comp_hasDerivAt 0 (jacobi A H hA)
  simp only [Function.comp_def, Complex.reCLM_apply] at h
  simpa only [zero_smul, add_zero, Complex.mul_re, hreal, zero_mul, sub_zero,
    mul_div_cancel_left₀ _ hpos.ne'] using h.log (by simpa using hpos.ne')

private lemma log_norm_derivative {f : ℝ → ℂ} {a : ℂ}
    (hf : HasDerivAt f (f 0 * a) 0) (hz : f 0 ≠ 0) :
    HasDerivAt (fun t ↦ Real.log ‖f t‖) a.re 0 := by
  have hr := Complex.reCLM.hasFDerivAt.comp_hasDerivAt 0 hf
  have hi := Complex.imCLM.hasFDerivAt.comp_hasDerivAt 0 hf
  have h := (hr.pow 2).add (hi.pow 2)
  have hsq : HasDerivAt (fun t ↦ Complex.normSq (f t)) (2 * Complex.normSq (f 0) * a.re) 0 := by
    convert h using 1
    · funext t
      simp only [Function.comp_def, Complex.reCLM_apply, Complex.imCLM_apply, Complex.normSq_apply,
        Pi.add_apply, Pi.pow_apply]
      ring
    · simp only [Complex.reCLM_apply, Complex.imCLM_apply, Complex.mul_re, Complex.mul_im,
        Complex.normSq_apply, Nat.cast_ofNat, Function.comp_apply]
      ring
  have hlog := (hsq.log (Complex.normSq_pos.mpr hz).ne').const_mul (1 / 2 : ℝ)
  convert hlog using 1
  · funext t
    rw [Complex.normSq_eq_norm_sq, Real.log_pow]
    norm_num
    ring
  · field_simp [(Complex.normSq_pos.mpr hz).ne']

/-- Along a real direction the log magnitude derivative is the real trace and
the unit phase derivative is the phase times the imaginary trace times `i`. -/
theorem Structax.Derivatives.slogdet [Fintype n] [DecidableEq n] (A H : Matrix n n ℂ)
    (hA : A.det ≠ 0) :
    let d := fun t : ℝ ↦ (A + t • H).det
    let a := (A⁻¹ * H).trace
    HasDerivAt (fun t ↦ Real.log ‖d t‖) a.re 0 ∧
    HasDerivAt (fun t ↦ d t / (‖d t‖ : ℂ))
      ((A.det / (‖A.det‖ : ℂ)) * Complex.I * (a.im : ℂ)) 0 := by
  dsimp
  let d := fun t : ℝ ↦ (A + t • H).det
  let a := (A⁻¹ * H).trace
  have h0 : d 0 = A.det := by simp [d]
  have hd : HasDerivAt d (d 0 * a) 0 := h0.symm ▸ jacobi A H hA
  have hl := log_norm_derivative hd (h0 ▸ hA)
  refine ⟨hl, ?_⟩
  have he := (Real.hasDerivAt_exp (Real.log ‖d 0‖)).comp 0 hl
  have hn : HasDerivAt (fun t ↦ ‖d t‖) (‖d 0‖ * a.re) 0 := by
    have hnz : ∀ᶠ t in nhds (0 : ℝ), d t ≠ 0 :=
      hd.continuousAt.eventually_ne (h0 ▸ hA)
    rw [Real.exp_log (norm_pos_iff.mpr (h0 ▸ hA))] at he
    exact he.congr_of_eventuallyEq (hnz.mono fun t ht ↦
      (Real.exp_log (norm_pos_iff.mpr ht)).symm)
  have hc := Complex.ofRealCLM.hasFDerivAt.comp_hasDerivAt 0 hn
  simp only [Function.comp_def, Complex.ofRealCLM_apply] at hc
  have hnorm : (‖d 0‖ : ℂ) ≠ 0 := by simp [h0, hA]
  convert hd.div hc hnorm using 1
  rw [h0, Complex.ofReal_mul]
  change A.det / ↑‖A.det‖ * Complex.I * (a.im : ℂ) = _
  have ha : a - (a.re : ℂ) = Complex.I * (a.im : ℂ) := by
    linear_combination (Complex.re_add_im a).symm
  rw [mul_assoc, ← ha]
  field_simp [show (‖A.det‖ : ℂ) ≠ 0 by simp [hA]]

/-- The linearized eigenpair equations in the held eigenbasis determine the
eigenvalue diagonal and every off-diagonal rotation for a simple spectrum. -/
theorem Structax.Derivatives.eigenpairs [Fintype n] [DecidableEq n]
    (H Ω : Matrix n n 𝕜) (e de : n → 𝕜)
    (h : H + Matrix.diagonal e * Ω = Ω * Matrix.diagonal e + Matrix.diagonal de)
    (he : Function.Injective e) :
    (∀ i, de i = H i i) ∧ ∀ i j, i ≠ j → Ω i j = H i j / (e j - e i) := by
  constructor
  · intro i
    have hi := congrFun (congrFun h i) i
    simp only [Matrix.add_apply, Matrix.diagonal_mul, Matrix.mul_diagonal, Matrix.diagonal_apply_eq] at hi
    linear_combination -hi
  · intro i j hij
    have hi := congrFun (congrFun h i) j
    simp only [Matrix.add_apply, Matrix.diagonal_mul, Matrix.mul_diagonal,
      Matrix.diagonal_apply_ne _ hij, add_zero] at hi
    apply (eq_div_iff (sub_ne_zero.mpr (he.ne hij.symm))).2
    linear_combination -hi

/-- The two linearized singular-vector equations determine the rotations
coupled by the squared singular-value gap. -/
theorem Structax.Derivatives.singular_triplets
    (p q u v si sj : 𝕜) (h : sj ^ 2 - si ^ 2 ≠ 0)
    (h₁ : sj * u - si * v = p) (h₂ : sj * v - si * u = q) :
    u = (sj * p + si * q) / (sj ^ 2 - si ^ 2) ∧
    v = (si * p + sj * q) / (sj ^ 2 - si ^ 2) := by
  constructor <;> apply (eq_div_iff h).2
  · linear_combination sj * h₁ + si * h₂
  · linear_combination si * h₁ + sj * h₂

/-- Finite logarithmic Gauss quadrature varies both its weights and nodes.
A fixed Hermite interpolant matching log and its slope at the nodes gives
exactly the same derivative; no derivative of the eigensolver is required. -/
theorem Structax.Derivatives.log_gauss_quadrature {k : Type*} [Fintype k]
    (w θ : ℝ → k → ℝ) (dw dθ : k → ℝ) (t scale : ℝ) (p : ℝ → ℝ)
    (hw : ∀ i, HasDerivAt (fun u ↦ w u i) (dw i) t)
    (hθ : ∀ i, HasDerivAt (fun u ↦ θ u i) (dθ i) t)
    (hpos : ∀ i, 0 < θ t i)
    (hp : ∀ i, p (θ t i) = Real.log (θ t i))
    (hdp : ∀ i, HasDerivAt p ((θ t i)⁻¹) (θ t i)) :
    let derivative := scale * ∑ i : k, (dw i * Real.log (θ t i) + w t i * (dθ i / θ t i))
    HasDerivAt (fun u ↦ scale * ∑ i, w u i * Real.log (θ u i)) derivative t ∧
      HasDerivAt (fun u ↦ scale * ∑ i, w u i * p (θ u i)) derivative t := by
  dsimp only
  constructor
  · exact (HasDerivAt.fun_sum fun i _ ↦ (hw i).mul ((hθ i).log (hpos i).ne')).const_mul scale
  · apply HasDerivAt.const_mul
    apply HasDerivAt.fun_sum
    intro i _
    simpa only [Pi.mul_def, Function.comp_def, hp, div_eq_mul_inv, mul_comm ((θ t i)⁻¹) (dθ i)] using
      (hw i).mul ((hdp i).comp t (hθ i))
