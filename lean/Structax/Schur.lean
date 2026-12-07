module

public import Mathlib.LinearAlgebra.Matrix.Kronecker
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
public import Mathlib.LinearAlgebra.Matrix.Hermitian

public section

/-! # Unitary reductions and Sylvester equations -/

open scoped Matrix Kronecker

variable {R m n : Type*} [Field R] [StarRing R]
variable [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n]

/-- The first column of a unitary similarity is a scalar pivot with zeros beneath
it when the leading basis vector is an eigenvector. -/
theorem Structax.Schur.schur (A Q : Matrix n n R) (hQ : Qᴴ * Q = 1)
    (j : n) (e : R) (h : A *ᵥ (fun i ↦ Q i j) = e • (fun i ↦ Q i j)) :
    ∀ i, (Qᴴ * A * Q) i j = if i = j then e else 0 := by
  change A *ᵥ Q.col j = e • Q.col j at h
  have hcol : (Qᴴ * A * Q).col j = e • (1 : Matrix n n R).col j := by
    rw [Matrix.mul_assoc, Matrix.col_mul_eq_mulVec_col, Matrix.col_mul_eq_mulVec_col (M := A),
      h, Matrix.mulVec_smul, ← Matrix.col_mul_eq_mulVec_col, hQ]
  intro i
  simpa [Matrix.col, Matrix.one_apply, eq_comm] using congrFun hcol i

/-- One Hessenberg reduction step fixes the preceding coordinate columns.
Reflecting column `j` to have support through `j + 1` preserves the zeros
already introduced to its left. -/
theorem Structax.Schur.hessenberg {k : ℕ} (A Q : Matrix (Fin k) (Fin k) R)
    (hQ : Qᴴ * Q = 1) (j : Fin k)
    (fixed : ∀ c ≤ j, Q.col c = (1 : Matrix (Fin k) (Fin k) R).col c)
    (earlier : ∀ c < j, ∀ i : Fin k, c.val + 1 < i.val → A i c = 0)
    (v : Fin k → R) (current : A.col j = Q *ᵥ v)
    (below : ∀ i : Fin k, j.val + 1 < i.val → v i = 0) :
    let H := Qᴴ * A * Q
    A = Q * H * Qᴴ ∧ ∀ c ≤ j, ∀ i : Fin k, c.val + 1 < i.val → H i c = 0 := by
  dsimp only
  have hg : Q * Qᴴ = 1 := mul_eq_one_comm.mp hQ
  refine ⟨?_, ?_⟩
  · simp only [← Matrix.mul_assoc, hg, Matrix.one_mul, Matrix.mul_assoc A, Matrix.mul_one]
  have adjointFixed (c : Fin k) (hc : c ≤ j) :
      Qᴴ.col c = (1 : Matrix (Fin k) (Fin k) R).col c := by
    calc
      Qᴴ.col c = Qᴴ *ᵥ (1 : Matrix (Fin k) (Fin k) R).col c := by
        rw [← Matrix.col_mul_eq_mulVec_col, Matrix.mul_one]
      _ = Qᴴ *ᵥ Q.col c := congrArg Qᴴ.mulVec (fixed c hc).symm
      _ = _ := by rw [← Matrix.col_mul_eq_mulVec_col, hQ]
  intro c hc i hi
  have colEq : (Qᴴ * A * Q).col c = (Qᴴ * A).col c := by
    rw [Matrix.col_mul_eq_mulVec_col, fixed c hc, ← Matrix.col_mul_eq_mulVec_col, Matrix.mul_one]
  change (Qᴴ * A * Q).col c i = 0
  rw [colEq]
  rcases lt_or_eq_of_le hc with hc | rfl
  · have unchanged : (Qᴴ * A).col c i = ((1 : Matrix (Fin k) (Fin k) R) * A).col c i := by
      change (Qᴴ * A) i c = ((1 : Matrix (Fin k) (Fin k) R) * A) i c
      simp only [Matrix.mul_apply]
      apply Finset.sum_congr rfl
      intro l _
      by_cases hl : l ≤ j
      · exact congrArg (fun x : R ↦ x * A l c) (congrFun (adjointFixed l hl) i)
      · have hz : A l c = 0 := earlier c hc l (by
          change c.val < j.val at hc
          change ¬l.val ≤ j.val at hl
          omega)
        rw [hz, mul_zero, mul_zero]
    rw [unchanged, Matrix.one_mul]
    exact earlier c hc i hi
  · rw [Matrix.col_mul_eq_mulVec_col, current, Matrix.mulVec_mulVec, hQ, Matrix.one_mulVec]
    exact below i hi

omit [StarRing R] in
/-- Transforming both axes by their Schur bases takes the solution of the
core Kronecker sum to a solution in the original coordinates. -/
theorem Structax.Schur.solve_sylvester_schur
    (A U : Matrix m m R) (B V : Matrix n n R)
    (S : Matrix m m R) (T : Matrix n n R)
    (hA : A * U = U * S) (hB : B * V = V * T)
    (x b : m × n → R) (h : (S ⊗ₖ 1 + 1 ⊗ₖ T) *ᵥ x = b) :
    (A ⊗ₖ 1 + 1 ⊗ₖ B) *ᵥ ((U ⊗ₖ V) *ᵥ x) = (U ⊗ₖ V) *ᵥ b := by
  rw [Matrix.mulVec_mulVec, ← h, Matrix.mulVec_mulVec]
  congr 1
  simp only [Matrix.add_mul, Matrix.mul_add, ← Matrix.mul_kronecker_mul,
    Matrix.one_mul, Matrix.mul_one, hA, hB]

/-- The same change of coordinates works with a Hessenberg axis. In that basis,
a block substitution needs the core equations only. -/
theorem Structax.Schur.solve_sylvester_hessenberg_schur
    (H U : Matrix m m R) (T V : Matrix n n R)
    (hU : Uᴴ * U = 1) (hV : Vᴴ * V = 1)
    (b : m × n → R) :
    let W := U ⊗ₖ V
    let K := H ⊗ₖ 1 + 1 ⊗ₖ T
    (W * K * Wᴴ)⁻¹ *ᵥ b = W *ᵥ (K⁻¹ *ᵥ (Wᴴ *ᵥ b)) := by
  dsimp only
  have hW : (U ⊗ₖ V)ᴴ * (U ⊗ₖ V) = 1 := by
    rw [Matrix.conjTranspose_kronecker, ← Matrix.mul_kronecker_mul, hU, hV,
      Matrix.one_kronecker_one]
  rw [Matrix.mul_inv_rev, Matrix.mul_inv_rev, Matrix.inv_eq_right_inv hW,
    Matrix.inv_eq_left_inv hW, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, Matrix.mul_assoc]

/-- The Schur basis on the row axis and its conjugate on the column axis transport
the Stein equation to the original coordinates. -/
theorem Structax.Schur.solve_stein_schur
    (F U T : Matrix n n R) (h : F * U = U * T)
    (y q : n × n → R)
    (hy : (1 - T ⊗ₖ T.map star) *ᵥ y = q) :
    (1 - F ⊗ₖ F.map star) *ᵥ ((U ⊗ₖ U.map star) *ᵥ y) =
      (U ⊗ₖ U.map star) *ᵥ q := by
  have hc := congrArg ((starRingEnd R).mapMatrix) h
  simp only [map_mul, RingHom.mapMatrix_apply] at hc
  change F.map star * U.map star = U.map star * T.map star at hc
  rw [Matrix.mulVec_mulVec, ← hy, Matrix.mulVec_mulVec]
  congr 1
  simp only [sub_mul, mul_sub, one_mul, mul_one, ← Matrix.mul_kronecker_mul, h, hc]

/-- The Kronecker Schur basis conjugates the entire Stein coefficient. -/
theorem Structax.Schur.stein_coefficient_schur (U T : Matrix n n R)
    (hU : U * Uᴴ = 1) :
    let A := U * T * Uᴴ
    let W := U ⊗ₖ U.map star
    1 - A ⊗ₖ A.map star = W * (1 - T ⊗ₖ T.map star) * Wᴴ := by
  dsimp only
  let f : Matrix n n R →+* Matrix n n R := (starRingEnd R).mapMatrix
  have hf (X Y : Matrix n n R) : (X * Y).map star = X.map star * Y.map star := f.map_mul X Y
  have hstar : (U * Uᴴ).map star = 1 := by rw [hU]; exact f.map_one
  have hmap (X : Matrix n n R) : (X.map star)ᴴ = Xᴴ.map star := by
    ext i j
    rfl
  have hW : (U ⊗ₖ U.map star) * (U ⊗ₖ U.map star)ᴴ = 1 := by
    rw [Matrix.conjTranspose_kronecker, ← Matrix.mul_kronecker_mul, hU,
      hmap, ← hf, hstar, Matrix.one_kronecker_one]
  rw [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, hW, Matrix.conjTranspose_kronecker,
    ← Matrix.mul_kronecker_mul, ← Matrix.mul_kronecker_mul, hf, hf, hmap]
