module

public import Mathlib.Analysis.RCLike.Basic
public import Mathlib.Analysis.Matrix.Order
public import Mathlib.LinearAlgebra.Matrix.Rank
public import Mathlib.LinearAlgebra.SymplecticGroup

public section

/-!
# Changing the matrix cut of one tensor generator

A generator with distinct ports and no contractions or weights can be read at
its original cut or with its input and output ports exchanged. Its entries can
also be conjugated. Each law below states the property of the resulting matrix
directly. Rectangular isometries and row dominance only survive conjugation in
general. Rank itself is unchanged, so full row and column rank trade places
when the ports are exchanged.
-/

open scoped ComplexOrder Matrix
open Matrix

namespace Structax.TensorCut

/-- The flat offset of row `i`, column `j` is `j + n * i`. Quotient and remainder
recover both coordinates. The converse holds for every valid flat offset. -/
theorem row_major_reshape {m n : ℕ} {α : Type*} (A : Matrix (Fin m) (Fin n) α)
    (v : Fin (m * n) → α) :
    (∀ i j, A (finProdFinEquiv (i, j)).divNat (finProdFinEquiv (i, j)).modNat = A i j) ∧
    (∀ k : Fin (m * n), v (finProdFinEquiv (k.divNat, k.modNat)) = v k) := by
  constructor
  · intro i j
    have h := finProdFinEquiv.symm_apply_apply (i, j)
    rw [finProdFinEquiv_symm_apply] at h
    exact congrArg (fun p => A p.1 p.2) h
  · intro k
    rw [← finProdFinEquiv_symm_apply, Equiv.apply_symm_apply]

variable {𝕜 m n : Type*} [RCLike 𝕜]

theorem hermitian {A : Matrix n n 𝕜} (h : A.IsHermitian) :
    (A.map star).IsHermitian ∧ Aᵀ.IsHermitian ∧ Aᴴ.IsHermitian :=
  ⟨h.conjTranspose.transpose, h.transpose, h.conjTranspose⟩

theorem symmetric {A : Matrix n n 𝕜} (h : A.IsSymm) :
    (A.map star).IsSymm ∧ Aᵀ.IsSymm ∧ Aᴴ.IsSymm :=
  ⟨h.map star, h.transpose, h.conjTranspose⟩

theorem positive_definite {A : Matrix n n 𝕜} (h : A.PosDef) :
    (A.map star).PosDef ∧ Aᵀ.PosDef ∧ Aᴴ.PosDef :=
  ⟨h.conjTranspose.transpose, h.transpose, h.conjTranspose⟩

theorem positive_semidefinite {A : Matrix n n 𝕜} (h : A.PosSemidef) :
    (A.map star).PosSemidef ∧ Aᵀ.PosSemidef ∧ Aᴴ.PosSemidef :=
  ⟨h.conjTranspose.transpose, h.transpose, h.conjTranspose⟩

theorem positive_diagonal {A : Matrix n n 𝕜} (h : ∀ i, 0 < A i i) :
    (∀ i, 0 < A.map star i i) ∧ (∀ i, 0 < Aᵀ i i) ∧ (∀ i, 0 < Aᴴ i i) :=
  ⟨fun i => star_pos_iff.mpr (h i), h, fun i => star_pos_iff.mpr (h i)⟩

theorem skew_hermitian {A : Matrix n n 𝕜} (h : Aᴴ = -A) :
    (A.map star)ᴴ = -A.map star ∧ Aᵀᴴ = -Aᵀ ∧ Aᴴᴴ = -Aᴴ := by
  have ht : Aᵀᴴ = -Aᵀ := by rw [conjTranspose_transpose_eq_transpose_conjTranspose, h, transpose_neg]
  have hh : Aᴴᴴ = -Aᴴ := by rw [conjTranspose_conjTranspose, h, neg_neg]
  exact ⟨by rw [← conjTranspose_transpose, conjTranspose_transpose_eq_transpose_conjTranspose,
    hh, transpose_neg], ht, hh⟩

theorem rank [Fintype m] [Fintype n] (A : Matrix m n 𝕜) :
    (A.map star).rank = A.rank ∧ Aᵀ.rank = A.rank ∧ Aᴴ.rank = A.rank :=
  ⟨(rank_transpose Aᴴ).trans (rank_conjTranspose A), rank_transpose A, rank_conjTranspose A⟩

theorem diagonally_dominant [Fintype n] [DecidableEq n] {A : Matrix n n 𝕜}
    (h : ∀ i, (∑ j ∈ Finset.univ.erase i, ‖A i j‖) < ‖A i i‖) :
    ∀ i, (∑ j ∈ Finset.univ.erase i, ‖A.map star i j‖) < ‖A.map star i i‖ := by
  simpa only [map_apply, norm_star] using h

theorem normal [Fintype n] {A : Matrix n n 𝕜} (h : Aᴴ * A = A * Aᴴ) :
    (A.map star)ᴴ * A.map star = A.map star * (A.map star)ᴴ ∧
    Aᵀᴴ * Aᵀ = Aᵀ * Aᵀᴴ ∧ Aᴴᴴ * Aᴴ = Aᴴ * Aᴴᴴ := by
  have swap (B : Matrix n n 𝕜) (hb : Bᴴ * B = B * Bᴴ) : Bᵀᴴ * Bᵀ = Bᵀ * Bᵀᴴ := by
    rw [conjTranspose_transpose_eq_transpose_conjTranspose, ← transpose_mul, ← transpose_mul, hb]
  have hh : Aᴴᴴ * Aᴴ = Aᴴ * Aᴴᴴ := by rw [conjTranspose_conjTranspose, h]
  exact ⟨swap Aᴴ hh, swap A h, hh⟩

theorem invertible [Fintype n] [DecidableEq n] {A : Matrix n n 𝕜} (h : IsUnit A) :
    IsUnit (A.map star) ∧ IsUnit Aᵀ ∧ IsUnit Aᴴ := by
  rw [← conjTranspose_transpose, isUnit_transpose, isUnit_transpose, isUnit_conjTranspose]
  exact ⟨h, h, h⟩

theorem isometric [Fintype m] [DecidableEq n] {A : Matrix m n 𝕜} (h : Aᴴ * A = 1) :
    (A.map star)ᴴ * A.map star = 1 := by
  change Aᴴᵀᴴ * Aᴴᵀ = 1
  rw [conjTranspose_transpose_eq_transpose_conjTranspose, conjTranspose_conjTranspose,
    ← transpose_mul, h, transpose_one]

theorem unitary [Fintype n] [DecidableEq n] {A : Matrix n n 𝕜}
    (h : Aᴴ * A = 1 ∧ A * Aᴴ = 1) :
    ((A.map star)ᴴ * A.map star = 1 ∧ A.map star * (A.map star)ᴴ = 1) ∧
    (Aᵀᴴ * Aᵀ = 1 ∧ Aᵀ * Aᵀᴴ = 1) ∧ (Aᴴᴴ * Aᴴ = 1 ∧ Aᴴ * Aᴴᴴ = 1) := by
  have swap (B : Matrix n n 𝕜) (hb : Bᴴ * B = 1 ∧ B * Bᴴ = 1) :
      Bᵀᴴ * Bᵀ = 1 ∧ Bᵀ * Bᵀᴴ = 1 := by
    rw [conjTranspose_transpose_eq_transpose_conjTranspose, ← transpose_mul,
      ← transpose_mul, hb.1, hb.2, transpose_one]
    exact ⟨rfl, rfl⟩
  have hh : Aᴴᴴ * Aᴴ = 1 ∧ Aᴴ * Aᴴᴴ = 1 := by
    rw [conjTranspose_conjTranspose]
    exact h.symm
  exact ⟨swap Aᴴ hh, swap A h, hh⟩

theorem symplectic [Fintype n] [DecidableEq n] {A : Matrix (n ⊕ n) (n ⊕ n) ℝ}
    (h : A ∈ symplecticGroup n ℝ) :
    A.map star ∈ symplecticGroup n ℝ ∧ Aᵀ ∈ symplecticGroup n ℝ ∧ Aᴴ ∈ symplecticGroup n ℝ := by
  have ht := SymplecticGroup.transpose_mem h
  have hc : A.map star = A := by ext i j; simp
  have hh : Aᴴ = Aᵀ := by ext i j; simp
  rw [hc, hh]
  exact ⟨h, ht, ht⟩

end Structax.TensorCut
