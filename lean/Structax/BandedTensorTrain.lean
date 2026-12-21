module

public import Mathlib.LinearAlgebra.Matrix.Hadamard
public import Mathlib.LinearAlgebra.Matrix.Kronecker
public import Mathlib.LinearAlgebra.Matrix.Permutation
public import Mathlib.LinearAlgebra.Matrix.SchurComplement

public section

/-!
# Pivoted selected inversion and Hadamard traces of tensor trains

Elimination with row swaps `P A = [1, 0; M, 1] [D, U; 0, S]` gives the inverse of a general
matrix from the inverse of its trailing matrix `S`. For a band, every sum in that
recurrence reads a fixed window of `S⁻¹`. The ring is only commutative, so it may hold
elements that square to zero. They carry the first and the mixed second variation.

The trace of an entrywise product of two tensor trains contracts one core of each train
at a time, through an environment that holds one bond of each.
-/

open scoped Matrix Kronecker

namespace Structax.BandedTensorTrain

section Takahashi

variable {R m n : Type*} [CommRing R]
variable [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n]

/-- One backward step of Takahashi's recurrence through a row swap `P`. No symmetry is
assumed, and the trailing inverse enters unchanged. -/
theorem pivoted_takahashi (A P : Matrix (m ⊕ n) (m ⊕ n) R) (D : Matrix m m R)
    (U : Matrix m n R) (M : Matrix n m R) (S : Matrix n n R)
    (hD : IsUnit D.det) (hS : IsUnit S.det)
    (h : P * A = Matrix.fromBlocks 1 0 M 1 * Matrix.fromBlocks D U 0 S) :
    A⁻¹ = Matrix.fromBlocks (D⁻¹ * (1 + U * S⁻¹ * M)) (-(D⁻¹ * U * S⁻¹)) (-(S⁻¹ * M)) S⁻¹ * P := by
  apply Matrix.inv_eq_left_inv
  have hDi : D⁻¹ * D = 1 := Matrix.nonsing_inv_mul D hD
  have hSi : S⁻¹ * S = 1 := Matrix.nonsing_inv_mul S hS
  rw [Matrix.mul_assoc, h, ← Matrix.mul_assoc, Matrix.fromBlocks_multiply,
    Matrix.fromBlocks_multiply, ← Matrix.fromBlocks_one]
  congr 1
  · simp [Matrix.mul_add, Matrix.mul_assoc, hDi]
  · simp [Matrix.mul_add, Matrix.mul_assoc, hSi]
  · simp
  · simp [hSi]

omit [DecidableEq m] [DecidableEq n] in
/-- A pivot row supported on `r` and multipliers supported on `c` read only the window
`r × c` of the trailing inverse. -/
theorem window_closure (Z : Matrix m n R) (u : m → R) (v : n → R) (r : Finset m) (c : Finset n)
    (hu : ∀ i ∉ r, u i = 0) (hv : ∀ j ∉ c, v j = 0) :
    (∀ j, (u ᵥ* Z) j = ∑ i ∈ r, u i * Z i j) ∧ (∀ i, (Z *ᵥ v) i = ∑ j ∈ c, Z i j * v j) ∧
      u ⬝ᵥ Z *ᵥ v = ∑ i ∈ r, ∑ j ∈ c, u i * (Z i j * v j) := by
  have row (j) : (u ᵥ* Z) j = ∑ i ∈ r, u i * Z i j :=
    (Finset.sum_subset r.subset_univ fun i _ hi ↦ by rw [hu i hi, zero_mul]).symm
  have column (i) : (Z *ᵥ v) i = ∑ j ∈ c, Z i j * v j :=
    (Finset.sum_subset c.subset_univ fun j _ hj ↦ by rw [hv j hj, mul_zero]).symm
  refine ⟨row, column, ?_⟩
  calc u ⬝ᵥ Z *ᵥ v = ∑ i ∈ r, u i * (Z *ᵥ v) i :=
        (Finset.sum_subset r.subset_univ fun i _ hi ↦ by rw [hu i hi, zero_mul]).symm
    _ = _ := by simp only [column, Finset.mul_sum]

omit [Fintype m] [DecidableEq m] in
/-- A later row swap leaves every other column of the inverse in place. -/
theorem settled_column (Z : Matrix m n R) (p q : n) (i : m) (j : n) (hp : j ≠ p) (hq : j ≠ q) :
    (Z * (Equiv.swap p q).permMatrix R) i j = Z i j := by
  rw [Equiv.Perm.permMatrix, PEquiv.mul_toMatrix_toPEquiv, Matrix.submatrix_apply,
    Equiv.symm_swap, Equiv.swap_apply_of_ne_of_ne hp hq, id]

/-- With `ε² = δ² = 0`, the inverse of `A + ε D + δ E` carries both first variations of the
inverse and the mixed second variation. -/
theorem jet_inverse (A D E : Matrix n n R) (ε δ : R) (hA : IsUnit A.det) (hε : ε * ε = 0)
    (hδ : δ * δ = 0) :
    (A + ε • D + δ • E)⁻¹ =
      A⁻¹ - ε • (A⁻¹ * D * A⁻¹) - δ • (A⁻¹ * E * A⁻¹) +
        (ε * δ) • (A⁻¹ * D * A⁻¹ * E * A⁻¹ + A⁻¹ * E * A⁻¹ * D * A⁻¹) := by
  apply Matrix.inv_eq_right_inv
  have hAi (B : Matrix n n R) : A * (A⁻¹ * B) = B := by
    rw [← Matrix.mul_assoc, Matrix.mul_nonsing_inv A hA, Matrix.one_mul]
  have hεδ : ε * δ * ε = 0 := by rw [mul_right_comm, hε, zero_mul]
  have hδε : ε * δ * δ = 0 := by rw [mul_assoc, hδ, mul_zero]
  simp only [Matrix.add_mul, Matrix.mul_add, Matrix.mul_sub, Matrix.smul_mul, Matrix.mul_smul,
    smul_add, smul_smul, Matrix.mul_assoc, hAi, Matrix.mul_nonsing_inv A hA, hε, hδ,
    hεδ, hδε, zero_smul, mul_comm δ ε]
  abel

omit [DecidableEq n] in
/-- The cotangent of a diagonal of `A⁻¹` is the variation of `A⁻¹` along the matrix `D`
that places the weights, so only its entries opposite the support of `V` are needed. The
second identity is the same statement for the mixed variation along `E`. -/
theorem selected_pairing (Z D E V : Matrix n n R) :
    (D * (Z * V * Z)).trace = ∑ i, ∑ j, (Z * D * Z) j i * V i j ∧
      (D * (Z * E * Z * V * Z + Z * V * Z * E * Z)).trace =
        ∑ i, ∑ j, (Z * D * Z * E * Z + Z * E * Z * D * Z) j i * V i j := by
  have pair (X : Matrix n n R) : (X * V).trace = ∑ i, ∑ j, X j i * V i j := by
    simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply]
    exact Finset.sum_comm
  have cycle (X Y : Matrix n n R) : (D * (X * V * Y)).trace = (Y * D * X * V).trace := by
    rw [← Matrix.mul_assoc, Matrix.trace_mul_comm]
    simp only [Matrix.mul_assoc]
  refine ⟨by rw [cycle, pair], ?_⟩
  rw [← pair, Matrix.mul_add, Matrix.add_mul, Matrix.trace_add, Matrix.trace_add, cycle,
    show Z * V * Z * E * Z = Z * V * (Z * E * Z) by simp only [Matrix.mul_assoc], cycle]
  simp only [Matrix.mul_assoc]

end Takahashi

section Hadamard

variable {R a b c d : Type*} [CommSemiring R]
variable [Fintype a] [Fintype b] [Fintype c] [Fintype d]

omit [Fintype b] [Fintype d] in
/-- Absorbing a mode into the environment of two bonds applies the transfer matrix
`∑ i, X i ⊗ Y i` on the paired bonds. -/
theorem hadamard_environment {m : Type*} [Fintype m] (E : Matrix a c R)
    (X : m → Matrix a b R) (Y : m → Matrix c d R) (j : b) (l : d) :
    (∑ i, (X i)ᵀ * E * Y i) j l =
      ((fun p : a × c ↦ E p.1 p.2) ᵥ* ∑ i, X i ⊗ₖ Y i) (j, l) := by
  simp only [Matrix.vecMul, dotProduct, Matrix.sum_apply, Matrix.mul_apply,
    Matrix.transpose_apply, Matrix.kroneckerMap_apply, Finset.sum_mul, Finset.mul_sum,
    Fintype.sum_prod_type]
  refine (Finset.sum_congr rfl fun i _ ↦ Finset.sum_comm).trans (Finset.sum_comm.trans ?_)
  refine Finset.sum_congr rfl fun p _ ↦ Finset.sum_comm.trans ?_
  exact Finset.sum_congr rfl fun q _ ↦ Finset.sum_congr rfl fun i _ ↦ by ring

private lemma sum_prod_ofFn {S : Type*} [Semiring S] :
    ∀ {k : ℕ} {n : Fin k → Type*} [∀ i, Fintype (n i)] (f : ∀ i, n i → S),
      ∑ x : ∀ i, n i, (List.ofFn fun i ↦ f i (x i)).prod =
        (List.ofFn fun i ↦ ∑ y, f i y).prod
  | 0, _, _, _ => by simp
  | k + 1, n, _, f => by
    rw [← (Fin.consEquiv n).sum_comp, Fintype.sum_prod_type]
    simp only [List.ofFn_succ, List.prod_cons, Fin.consEquiv_apply, Fin.cons_zero, Fin.cons_succ,
      ← Finset.mul_sum, ← Finset.sum_mul, sum_prod_ofFn fun i ↦ f i.succ]

private lemma prod_kronecker [DecidableEq a] [DecidableEq c] :
    ∀ {k : ℕ} (X : Fin k → Matrix a a R) (Y : Fin k → Matrix c c R),
      (List.ofFn fun i ↦ X i ⊗ₖ Y i).prod = (List.ofFn X).prod ⊗ₖ (List.ofFn Y).prod
  | 0, _, _ => by simp
  | k + 1, X, Y => by
    simp only [List.ofFn_succ, List.prod_cons, prod_kronecker (fun i ↦ X i.succ) fun i ↦ Y i.succ,
      Matrix.mul_kronecker_mul]

/-- The trace of the entrywise product of two tensor trains with any number of cores is a
product of one transfer matrix per mode. A shorter bond is padded with zeros, so each
train has one bond type. -/
theorem trace_hadamard [DecidableEq a] [DecidableEq c] {k : ℕ} {n : Fin k → Type*}
    [∀ i, Fintype (n i)] (X : ∀ i, n i → n i → Matrix a a R) (Y : ∀ i, n i → n i → Matrix c c R)
    (l r : a) (l' r' : c) :
    let A : Matrix (∀ i, n i) (∀ i, n i) R :=
      Matrix.of fun x y ↦ (List.ofFn fun i ↦ X i (x i) (y i)).prod l r
    let B : Matrix (∀ i, n i) (∀ i, n i) R :=
      Matrix.of fun x y ↦ (List.ofFn fun i ↦ Y i (x i) (y i)).prod l' r'
    (A ⊙ B).trace = (List.ofFn fun i ↦ ∑ x, X i x x ⊗ₖ Y i x x).prod (l, l') (r, r') := by
  intro A B
  rw [← sum_prod_ofFn fun i x ↦ X i x x ⊗ₖ Y i x x, Matrix.sum_apply]
  simp only [prod_kronecker, Matrix.kroneckerMap_apply]
  rfl

end Hadamard

end Structax.BandedTensorTrain
