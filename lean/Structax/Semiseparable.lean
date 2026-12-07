module

public import Structax.Structured
public import Mathlib.Analysis.SpecialFunctions.Log.Basic

public section

/-! # Semiseparable generators and triangular sweeps -/

open scoped Matrix BigOperators

/-- Diagonal state transitions compose associatively, and a composed step
acts on the state by applying the two steps in order. -/
theorem Structax.Semiseparable.affine_scan_assoc {R : Type*} [Semiring R] :
    let compose : R × R → R × R → R × R := fun x y ↦ (y.1 * x.1, y.1 * x.2 + y.2)
    (∀ x y z, compose (compose x y) z = compose x (compose y z)) ∧
      (∀ (x y : R × R) (s : R),
        (compose x y).1 * s + (compose x y).2 = y.1 * (x.1 * s + x.2) + y.2) := by
  dsimp only
  constructor
  · intro x y z
    apply Prod.ext <;> simp [mul_add, mul_assoc, add_assoc]
  · intro x y s
    simp [mul_add, mul_assoc, add_assoc]

/-- Mirroring the lower generator entries by conjugation gives a Hermitian
matrix if its stored diagonal is real. -/
theorem Structax.Semiseparable.hermitian_of_mirrored {R n : Type*}
    [AddMonoid R] [StarAddMonoid R] [LinearOrder n] (d : n → R) (g : n → n → R)
    (hd : ∀ i, star (d i) = d i) :
    (Matrix.of fun i j ↦ if i = j then d i else if j < i then g i j else star (g j i)).IsHermitian := by
  ext i j
  rcases lt_trichotomy i j with h | rfl | h
  · simp [Matrix.conjTranspose_apply, h, h.ne, h.ne', h.not_gt]
  · simp [Matrix.conjTranspose_apply, hd]
  · simp [Matrix.conjTranspose_apply, h, h.ne, h.ne', h.not_gt]

/-- Propagating one more column in a triangular solve adds its generator times
the solved coordinate before the transition to the next row. -/
theorem Structax.Semiseparable.triangular_solve {R b : Type*} [Field R] [Fintype b]
    (T : Matrix b b R) (u v s : b → R) (d y : R) (hd : d ≠ 0) :
    let x := (y - u ⬝ᵥ s) / d
    d * x + u ⬝ᵥ s = y ∧ T *ᵥ (s + x • v) = T *ᵥ s + x • (T *ᵥ v) := by
  dsimp only
  constructor
  · field_simp
    ring
  · rw [Matrix.mulVec_add, Matrix.mulVec_smul]

/-- Solving a local triangular block for both its right-hand sides and its
incoming state response eliminates the block. Its outgoing state is an affine
rank-sized recurrence, including the feedback through the solved response.
The identity applies to a tail block and to any number of right-hand sides. -/
theorem Structax.Semiseparable.chunked_triangular_solve {R b r k : Type*}
    [Ring R] [Fintype b] [Fintype r] [Fintype k]
    (L : Matrix b b R) (E W : Matrix b r R) (Y B : Matrix b k R)
    (V : Matrix r b R) (T : Matrix r r R) (H : Matrix r k R)
    (hY : L * Y = B) (hW : L * W = E) :
    let X := Y - W * H
    L * X + E * H = B ∧
      T * H + V * X = (T - V * W) * H + V * Y := by
  dsimp only
  constructor
  · rw [Matrix.mul_sub, ← Matrix.mul_assoc, hY, hW, sub_add_cancel]
  · simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_assoc]
    abel

/-- The Cholesky state update is the congruence of the old Gramian plus the
new generator's outer product. -/
theorem Structax.Semiseparable.cholesky {R b k c : Type*} [CommRing R] [StarRing R]
    [Fintype b] [Fintype k] [Fintype c]
    (T : Matrix c b R) (W : Matrix b k R) (w : Matrix b Unit R) :
    T * (W * Wᴴ + w * wᴴ) * Tᴴ = (T * W) * (T * W)ᴴ + (T * w) * (T * w)ᴴ := by
  simp only [Matrix.mul_add, Matrix.add_mul, Matrix.conjTranspose_mul, Matrix.mul_assoc]

@[expose] def Structax.semiseparableEntries {R n : Type*} [DecidableEq n]
    (d : n → R) (g : n → n → R) : Matrix n n R :=
  Matrix.of fun i j ↦ if i = j then d i else g i j

/-- The main diagonal is independent of the off-diagonal generators. -/
theorem Structax.Semiseparable.diagonal {R n : Type*} [DecidableEq n]
    (d : n → R) (g : n → n → R) : (Structax.semiseparableEntries d g).diag = d := by
  funext i
  simp [Structax.semiseparableEntries, Matrix.diag]

/-- The trace sums the stored main diagonal. -/
theorem Structax.Semiseparable.trace {R n : Type*} [AddCommMonoid R]
    [Fintype n] [DecidableEq n] (d : n → R) (g : n → n → R) :
    (Structax.semiseparableEntries d g).trace = ∑ i, d i := by
  rw [Matrix.trace, Structax.Semiseparable.diagonal]

/-- Either triangular orientation has determinant equal to the product of its pivots. -/
theorem Structax.Semiseparable.triangular_det {R n : Type*} [CommRing R]
    [Fintype n] [LinearOrder n] (d : n → R) (g : n → n → R)
    (h : (Structax.semiseparableEntries d g).IsLowerTriangular ∨
      (Structax.semiseparableEntries d g).IsUpperTriangular) :
    (Structax.semiseparableEntries d g).det = ∏ i, d i := by
  rw [Structax.Structured.banded_triangular_det _ h.symm]
  exact congrArg (fun v : n → R ↦ ∏ i, v i) (Structax.Semiseparable.diagonal d g)

/-- For positive real pivots the log determinant sums their logarithms. -/
theorem Structax.Semiseparable.triangular_logdet {n : Type*} [Fintype n] [LinearOrder n]
    (d : n → ℝ) (g : n → n → ℝ)
    (h : (Structax.semiseparableEntries d g).IsLowerTriangular ∨
      (Structax.semiseparableEntries d g).IsUpperTriangular)
    (hd : ∀ i, 0 < d i) :
    Real.log (Structax.semiseparableEntries d g).det = ∑ i, Real.log (d i) := by
  rw [Structax.Semiseparable.triangular_det d g h]
  exact Real.log_prod (fun i _ ↦ (hd i).ne')

/-- Each entry of the main inverse diagonal is the squared length of a column
of the inverse triangular root. -/
theorem Structax.Semiseparable.inverse_diagonal {R n : Type*} [Field R] [StarRing R]
    [Fintype n] [DecidableEq n] (L : Matrix n n R) (i : n) :
    (L * Lᴴ)⁻¹ i i = ∑ j, star (L⁻¹ j i) * L⁻¹ j i := by
  rw [Matrix.mul_inv_rev, ← Matrix.conjTranspose_nonsing_inv, Matrix.mul_apply]
  rfl

/-- Independent generator states add their contributions to the same entry. -/
theorem Structax.Semiseparable.add_banded {R a b n : Type*} [Semiring R]
    [Fintype a] [Fintype b] [DecidableEq n]
    (d e : n → R) (u : n → a → R) (v : n → a → R)
    (p : n → b → R) (q : n → b → R) :
    Structax.semiseparableEntries (d + e)
      (fun i j ↦ Sum.elim (u i) (p i) ⬝ᵥ Sum.elim (v j) (q j)) =
    Structax.semiseparableEntries d (fun i j ↦ u i ⬝ᵥ v j) +
      Structax.semiseparableEntries e (fun i j ↦ p i ⬝ᵥ q j) := by
  ext i j
  by_cases h : i = j <;> simp [Structax.semiseparableEntries, h, dotProduct, Fintype.sum_sum_type]

/-- The empty linear map is the identity on the zero-dimensional space. -/
theorem Structax.Semiseparable.empty_eq_identity {R : Type*} [Semiring R]
    (A : Matrix (Fin 0) (Fin 0) R) : A = 1 := by
  ext i
  exact i.elim0

/-- A diagonal-plus-generators representation absorbs a weighted diagonal shift
without modifying either strict-triangle state space. -/
theorem Structax.Semiseparable.absorb_diagonal {R n : Type*} [Field R] [DecidableEq n]
    (d e : n → R) (L U : Matrix n n R) (w : R) :
    w • (Matrix.diagonal d + L + U) + Matrix.diagonal e =
      Matrix.diagonal (fun i ↦ w * d i + e i) + w • L + w • U := by
  rw [smul_add, smul_add, ← Matrix.diagonal_smul, ← Matrix.diagonal_add]
  change Matrix.diagonal (fun i ↦ w * d i) + w • L + w • U + Matrix.diagonal e = _
  abel
